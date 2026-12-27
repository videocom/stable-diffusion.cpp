#include "lsg_unet.h"

#include "cs_ops.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

// Graph for the folded weights written by convert_unet.py: norm affines are folded into the
// following linear, self-attention Q/K/V are one matrix and the cross-attention K/V of the audio
// are one matrix. The LayerNorms and the transformers' GroupNorm below have no affine of their own.
//
// Layouts (ggml ne order): features [W, H, C, F] with the frames as the convolution batch,
// tokens [C, S, F] with S = W*H, one sequence per frame.

namespace lsg {

    namespace {

        struct Builder {
            ggml_context* ctx;
            const Weights& w;
            const UNetOptions& opt;
            ggml_backend_t backend;
            ggml_tensor* mix;
            ggml_type hid = GGML_TYPE_F32;

            ggml_tensor* W(const std::string& name) const { return w.get(name); }

            // y = x W^T + b (+ residual) for x [in, ...] -> [out, ...], optionally through GEGLU.
            ggml_tensor* linear(ggml_tensor* x, const std::string& p, bool bias = true, ggml_tensor* residual = nullptr, bool geglu = false, ggml_type out_type = GGML_TYPE_F32) {
                ggml_tensor* wt = W(p + ".weight");
                ggml_tensor* b  = bias ? W(p + ".bias") : nullptr;
                if (opt.fused) {
                    ggml_tensor* t = cs_linear(ctx, x, wt, b, residual, geglu, residual ? residual->type : out_type);
                    if (ggml_backend_supports_op(backend, t)) {
                        return t;
                    }
                }
                GGML_ASSERT(x->type == GGML_TYPE_F32 && out_type == GGML_TYPE_F32);
                const int64_t ne1 = x->ne[1], ne2 = x->ne[2], ne3 = x->ne[3];
                x = ggml_reshape_2d(ctx, x, x->ne[0], ne1 * ne2 * ne3);
                x = ggml_mul_mat(ctx, wt, x);
                x = ggml_reshape_4d(ctx, x, x->ne[0], ne1, ne2, ne3);
                if (b) {
                    x = ggml_add(ctx, x, b);
                }
                if (geglu) {
                    x = ggml_geglu_erf_swapped(ctx, x);
                }
                return residual ? ggml_add(ctx, x, residual) : x;
            }

            ggml_tensor* conv_raw(ggml_tensor* x, const std::string& p, int stride, int pad) {
                ggml_tensor* wt = W(p + ".weight");
                return opt.direct_conv ? ggml_conv_2d_direct(ctx, wt, x, stride, stride, pad, pad, 1, 1)
                                       : ggml_conv_2d(ctx, wt, x, stride, stride, pad, pad, 1, 1);
            }

            ggml_tensor* add_channels(ggml_tensor* x, ggml_tensor* b) {
                return ggml_add(ctx, x, ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1));
            }

            ggml_tensor* conv(ggml_tensor* x, const std::string& p, int stride, int pad) {
                return add_channels(conv_raw(x, p, stride, pad), W(p + ".bias"));
            }

            // GroupNorm(32) of (x + in_bias) with every frame's statistics mixed from the frames by its row
            // of `mix`, then SiLU. From per-frame sums: mean = mix * m, variance = mix * E[x^2] - mean^2.
            ggml_tensor* norm_act(ggml_tensor* x, const std::string& p, ggml_tensor* in_bias = nullptr) {
                const float eps = 1e-5f;
                ggml_tensor* g  = W(p + ".weight");
                ggml_tensor* b  = W(p + ".bias");
                if (opt.fused) {
                    ggml_tensor* t = cs_group_norm(ctx, x, g, b, in_bias, 32, eps, true, false, mix);
                    if (ggml_backend_supports_op(backend, t)) {
                        return t;
                    }
                }
                if (in_bias) {
                    x = add_channels(x, in_bias);
                }
                const int64_t C = x->ne[2], F = x->ne[3], G = 32, Cg = C / G;
                const int64_t n = x->ne[0] * x->ne[1] * Cg;
                ggml_tensor* xr = ggml_reshape_2d(ctx, x, n, G * F);
                auto mixed      = [&](ggml_tensor* sums) {                                         // [1, G*F] -> [G, F]
                    sums = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, sums, G, F)));  // [F, G]
                    return ggml_scale(ctx, ggml_mul_mat(ctx, sums, mix), 1.0f / (float)n);
                };
                ggml_tensor* mean = mixed(ggml_sum_rows(ctx, xr));
                ggml_tensor* ex2  = mixed(ggml_sum_rows(ctx, ggml_sqr(ctx, xr)));
                ggml_tensor* var  = ggml_sub(ctx, ex2, ggml_sqr(ctx, mean));
                ggml_tensor* sd   = ggml_sqrt(ctx, ggml_scale_bias(ctx, var, 1.0f, eps));
                ggml_tensor* one  = ggml_reshape_3d(ctx, sd, 1, G, F);
                ggml_tensor* A    = ggml_div(ctx, ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, g, Cg, G, 1), Cg, G, F, 1), one);  // [Cg, G, F]
                ggml_tensor* B    = ggml_sub(ctx, ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, b, Cg, G, 1), Cg, G, F, 1),
                                             ggml_mul(ctx, A, ggml_reshape_3d(ctx, mean, 1, G, F)));
                x                 = ggml_mul(ctx, x, ggml_reshape_4d(ctx, A, 1, 1, C, F));
                x                 = ggml_add(ctx, x, ggml_reshape_4d(ctx, B, 1, 1, C, F));
                return ggml_silu(ctx, x);
            }

            ggml_tensor* attention(ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, int heads) {
                return lsg::attention(ctx, backend, q, k, v, heads, opt.flash_attn);
            }

            ggml_tensor* part(ggml_tensor* t, int64_t C, int i) { return lsg::part(ctx, t, C, i); }

            ggml_tensor* layer_norm(ggml_tensor* x) {
                if (opt.fused) {
                    ggml_tensor* t = cs_layer_norm(ctx, x, 1e-5f, hid);
                    if (ggml_backend_supports_op(backend, t)) {
                        return t;
                    }
                }
                GGML_ASSERT(x->type == GGML_TYPE_F32);
                return ggml_norm(ctx, x, 1e-5f);
            }

            // Half-precision hidden activations need a custom kernel for every operation that touches them.
            void pick_hidden_type() {
                hid = GGML_TYPE_F32;
                if (!opt.fused || !opt.act_f16) {
                    return;
                }
                ggml_tensor* x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 320, 64);
                ggml_tensor* wt = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 320, 320);
                if (ggml_backend_supports_op(backend, cs_layer_norm(ctx, x, 1e-5f, GGML_TYPE_F16)) &&
                    ggml_backend_supports_op(backend, cs_linear(ctx, x, wt, nullptr, x, false, GGML_TYPE_F16))) {
                    hid = GGML_TYPE_F16;
                }
            }

            ggml_tensor* resnet(ggml_tensor* x, ggml_tensor* emb_act, const std::string& p) {
                ggml_tensor* h = norm_act(x, p + ".norm1");
                ggml_tensor* t = linear(emb_act, p + ".time_emb_proj");
                h              = conv_raw(h, p + ".conv1", 1, 1);
                h              = norm_act(h, p + ".norm2", ggml_add(ctx, W(p + ".conv1.bias"), ggml_reshape_1d(ctx, t, t->ne[0])));
                h              = conv_raw(h, p + ".conv2", 1, 1);
                ggml_tensor* b = W(p + ".conv2.bias");
                if (w.has(p + ".conv_shortcut.weight")) {
                    x = conv_raw(x, p + ".conv_shortcut", 1, 0);
                    b = ggml_add(ctx, b, W(p + ".conv_shortcut.bias"));
                }
                if (opt.fused) {
                    ggml_tensor* sum = cs_add_bias(ctx, x, h, b);
                    if (ggml_backend_supports_op(backend, sum)) {
                        return sum;
                    }
                }
                return ggml_add(ctx, x, add_channels(h, b));
            }

            ggml_tensor* transformer(ggml_tensor* x, ggml_tensor* audio, const std::string& p) {
                const int64_t Wd = x->ne[0], H = x->ne[1], C = x->ne[2], F = x->ne[3], S = Wd * H;
                ggml_tensor* h = ggml_group_norm(ctx, x, 32, 1e-6f);
                h              = ggml_cont(ctx, ggml_permute(ctx, h, 1, 2, 0, 3));  // [C, W, H, F]
                h              = ggml_reshape_3d(ctx, h, C, S, F);
                h              = linear(h, p + ".proj_in", true, nullptr, false, hid);

                const std::string b = p + ".transformer_blocks.0";
                ggml_tensor* qkv    = linear(layer_norm(h), b + ".attn1.to_qkv");
                h                   = linear(attention(part(qkv, C, 0), part(qkv, C, 1), part(qkv, C, 2), 8), b + ".attn1.to_out.0", true, h);

                ggml_tensor* q  = linear(layer_norm(h), b + ".attn2.to_q");
                ggml_tensor* kv = linear(audio, b + ".attn2.to_kv", false);
                h               = linear(attention(q, part(kv, C, 0), part(kv, C, 1), 8), b + ".attn2.to_out.0", true, h);

                ggml_tensor* ff = linear(layer_norm(h), b + ".ff.net.0.proj", true, nullptr, true, hid);
                h               = linear(ff, b + ".ff.net.2", true, h);
                h               = linear(h, p + ".proj_out");
                h               = ggml_reshape_4d(ctx, h, C, Wd, H, F);
                h               = ggml_cont(ctx, ggml_permute(ctx, h, 2, 0, 1, 3));  // [W, H, C, F]
                return ggml_add(ctx, h, x);
            }

            ggml_tensor* unet(ggml_tensor* sample, ggml_tensor* t_proj, ggml_tensor* audio) {
                ggml_tensor* emb     = ggml_silu(ctx, linear(t_proj, "time_embedding.linear_1"));
                ggml_tensor* emb_act = ggml_silu(ctx, linear(emb, "time_embedding.linear_2"));

                ggml_tensor* x                  = conv(sample, "conv_in", 1, 1);
                std::vector<ggml_tensor*> skips = {x};
                for (int i = 0; i < 4; ++i) {
                    const std::string blk = "down_blocks." + std::to_string(i);
                    for (int j = 0; j < 2; ++j) {
                        const std::string js = std::to_string(j);
                        x                    = resnet(x, emb_act, blk + ".resnets." + js);
                        if (w.has(blk + ".attentions." + js + ".proj_in.weight")) {
                            x = transformer(x, audio, blk + ".attentions." + js);
                        }
                        skips.push_back(x);
                    }
                    if (i < 3) {
                        x = conv(x, blk + ".downsamplers.0.conv", 2, 1);
                        skips.push_back(x);
                    }
                }

                x = resnet(x, emb_act, "mid_block.resnets.0");
                x = transformer(x, audio, "mid_block.attentions.0");
                x = resnet(x, emb_act, "mid_block.resnets.1");

                for (int i = 0; i < 4; ++i) {
                    const std::string blk = "up_blocks." + std::to_string(i);
                    for (int j = 0; j < 3; ++j) {
                        const std::string js = std::to_string(j);
                        x                    = ggml_concat(ctx, x, skips.back(), 2);
                        skips.pop_back();
                        x = resnet(x, emb_act, blk + ".resnets." + js);
                        if (w.has(blk + ".attentions." + js + ".proj_in.weight")) {
                            x = transformer(x, audio, blk + ".attentions." + js);
                        }
                    }
                    if (i < 3) {
                        x = ggml_upscale(ctx, x, 2, GGML_SCALE_MODE_NEAREST);
                        x = conv(x, blk + ".upsamplers.0.conv", 1, 1);
                    }
                }
                x = norm_act(x, "conv_norm_out");
                return conv(x, "conv_out", 1, 1);
            }
        };

        // diffusers Timesteps(320, flip_sin_to_cos=True, downscale_freq_shift=0): [cos, sin].
        void timestep_proj(float t, float* out, int dim) {
            const int half = dim / 2;
            for (int i = 0; i < half; ++i) {
                const float freq = std::exp(-std::log(10000.0f) * (float)i / (float)half);
                out[i]           = std::cos(t * freq);
                out[i + half]    = std::sin(t * freq);
            }
        }

    }  // namespace

    bool UNet::load(const Device& dev, const std::string& path) {
        if (!w.load(path, dev.backend)) {
            return false;
        }
        if (!w.has("down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_qkv.weight")) {
            fprintf(stderr, "lsg: %s does not hold the folded UNet weights (convert_unet.py)\n", path.c_str());
            return false;
        }
        return true;
    }

    bool UNet::build(const Device& dev, const UNetOptions& opt) {
        g.free();
        in.free();
        in.begin(4);
        latents = in.add("latents", GGML_TYPE_F32, kLatent, kLatent, kChannels, kFrames);
        audio   = in.add("audio", GGML_TYPE_F32, kAudioDim, kAudioTokens, kFrames);
        t_proj  = in.add("t_proj", GGML_TYPE_F32, 320);
        mix     = in.add("mix", GGML_TYPE_F32, kFrames, kFrames);
        if (!in.alloc(dev.backend)) {
            return false;
        }
        timestep         = -1.0f;
        cs_cfg().acc_f16 = opt.acc_f16;

        g.begin(16384);
        Builder b{g.ctx, w, opt, dev.backend, mix};
        b.pick_hidden_type();
        hidden = b.hid;
        output = b.unet(latents, t_proj, audio);
        return g.finish(dev, {output}, "unet");
    }

    bool UNet::run(const Device& dev, const float* latents_data, const float* audio_data, float t, const float* mix_data, float* out) {
        if (t != timestep) {
            float proj[320];
            timestep_proj(t, proj, 320);
            ggml_backend_tensor_set(t_proj, proj, 0, sizeof(proj));
            timestep = t;
        }
        ggml_backend_tensor_set(latents, latents_data, 0, ggml_nbytes(latents));
        ggml_backend_tensor_set(audio, audio_data, 0, ggml_nbytes(audio));
        ggml_backend_tensor_set(mix, mix_data, 0, ggml_nbytes(mix));
        if (!g.compute(dev)) {
            return false;
        }
        ggml_backend_tensor_get(output, out, 0, ggml_nbytes(output));
        return true;
    }

    void UNet::free() {
        g.free();
        in.free();
        w.free();
    }

    void shot_weights(const float* masked, int frames, float* out) {
        const float threshold = 0.21f;
        const int cells       = 4 * 4 * 4;
        std::vector<float> coarse((size_t)frames * cells, 0.0f);
        for (int f = 0; f < frames; ++f) {
            for (int c = 0; c < 4; ++c) {
                for (int y = 0; y < 32; ++y) {
                    for (int x = 0; x < 32; ++x) {
                        coarse[(size_t)f * cells + c * 16 + (y / 8) * 4 + x / 8] += masked[(((size_t)f * 4 + c) * 32 + y) * 32 + x] / 64.0f;
                    }
                }
            }
        }
        std::vector<float> shot((size_t)frames, 0.0f);
        for (int f = 1; f < frames; ++f) {
            float sum = 0.0f;
            for (int i = 0; i < cells; ++i) {
                const float d = coarse[(size_t)f * cells + i] - coarse[(size_t)(f - 1) * cells + i];
                sum += d * d;
            }
            const float step = std::sqrt(sum / cells + 1e-8f);
            const float cut  = std::fmin(std::fmax((step - threshold) * 1e4f, 0.0f), 1.0f);
            shot[f]          = shot[f - 1] + cut;
        }
        for (int i = 0; i < frames; ++i) {
            float total = 0.0f;
            for (int j = 0; j < frames; ++j) {
                const float same    = std::fmin(std::fmax(1.0f - std::fabs(shot[i] - shot[j]), 0.0f), 1.0f);
                out[i * frames + j] = same;
                total += same;
            }
            for (int j = 0; j < frames; ++j) {
                out[i * frames + j] /= total;
            }
        }
    }

}  // namespace lsg
