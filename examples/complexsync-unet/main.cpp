// ComplexSync stage 3 UNet (LatentSync UNet3DConditionModel) on plain ggml.
//
// Benchmark only: builds one forward pass for a fixed 16-frame 64x64 latent window,
// checks it against a PyTorch reference and times repeated graph computes.
//
// Layouts (ggml ne order, lowest first):
//   video features  [W, H, C, F]   frames act as the conv batch
//   tokens          [C, S, F]      S = W*H, one sequence per frame
//   temporal tokens [C, F, S]      one 16-long sequence per spatial position

#include "cs_ops.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

enum class ConvMode { Im2col, Direct, Auto };

struct Options {
    std::string model_path;
    std::string io_path;
    std::string device;
    int warmup        = 5;
    int iters         = 50;
    bool flash_attn   = true;
    ConvMode conv_mode = ConvMode::Im2col;
    bool gn_permute   = false;
    bool list_only    = false;
    bool profile      = false;
    int fa_pad        = 0;  // pad FA head dims below this up to it (0 = off)
    bool f32_acc_attn = false;
    bool fused        = false;  // cs.* custom kernels (bias/residual/GEGLU in the GEMM epilogue)
    bool bench_linear = false;
    bool bench_x_f16  = false;
    bool act_f16      = false;
    bool rebuild      = false;  // run the graph once more from newly built tensors
};

struct GGUFFile {
    gguf_context* gguf = nullptr;
    ggml_context* meta = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    std::map<std::string, ggml_tensor*> tensors;

    bool load(const std::string& path, ggml_backend_t backend, bool weights = false) {
        gguf_init_params params = {true, &meta};
        gguf = gguf_init_from_file(path.c_str(), params);
        if (!gguf) {
            fprintf(stderr, "failed to open %s\n", path.c_str());
            return false;
        }
        buffer = ggml_backend_alloc_ctx_tensors(meta, backend);
        if (!buffer) {
            fprintf(stderr, "failed to allocate weights for %s\n", path.c_str());
            return false;
        }
        if (weights) {
            // Backends that compile the graph (OpenVINO) turn only weight buffers into constants.
            ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) {
            return false;
        }
        const size_t data_offset = gguf_get_data_offset(gguf);
        std::vector<uint8_t> staging;
        const int64_t n = gguf_get_n_tensors(gguf);
        for (int64_t i = 0; i < n; ++i) {
            const char* name = gguf_get_tensor_name(gguf, i);
            ggml_tensor* t   = ggml_get_tensor(meta, name);
            const size_t nbytes = ggml_nbytes(t);
            staging.resize(nbytes);
#ifdef _WIN32
            _fseeki64(f, (int64_t)(data_offset + gguf_get_tensor_offset(gguf, i)), SEEK_SET);
#else
            fseeko(f, (off_t)(data_offset + gguf_get_tensor_offset(gguf, i)), SEEK_SET);
#endif
            if (fread(staging.data(), 1, nbytes, f) != nbytes) {
                fprintf(stderr, "short read for %s\n", name);
                fclose(f);
                return false;
            }
            ggml_backend_tensor_set(t, staging.data(), 0, nbytes);
            tensors[name] = t;
        }
        fclose(f);
        return true;
    }

    ggml_tensor* get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            fprintf(stderr, "missing tensor %s\n", name.c_str());
            exit(1);
        }
        return it->second;
    }

    bool has(const std::string& name) const { return tensors.count(name) != 0; }
};

// Graph for the folded weights written by convert_stage3_gguf.py (stage3_unet_f16_folded.gguf):
// norm affines are folded into the following linear, self-attention Q/K/V are one matrix,
// cross-attention K/V are one matrix, and the temporal positional encoding is a per-frame
// QKV bias (to_qkv.bias_pe). The norms below therefore have no affine of their own.
struct Builder {
    ggml_context* ctx;
    const GGUFFile& w;
    const Options& opt;
    ggml_backend_t backend;
    ggml_tensor* motion = nullptr;  // [1] blend factor for motion modules
    float motion_value  = 1.0f;     // the same factor as a constant, for the fused path
    ggml_type hid       = GGML_TYPE_F32;  // activation type inside the transformer blocks
    bool seq_attn       = false;          // temporal attention runs as one custom op on the fused qkv
    ggml_context* aux   = nullptr;        // small derived constants, allocated after the graph is built
    std::vector<std::pair<ggml_tensor*, ggml_tensor*>> row_copies;  // (copy, source weight)

    ggml_tensor* W(const std::string& name) const { return w.get(name); }

    // y = alpha * (x W^T + b) + residual for x [in, ...] -> [out, ...]. b is the layer bias,
    // or bias_rows [out, P] where output row r adds row r % P. The native path is flattened
    // to one GEMM so ggml does not batch over the higher dims.
    ggml_tensor* linear(ggml_tensor* x, const std::string& p, bool bias = true, ggml_tensor* residual = nullptr,
                        ggml_tensor* bias_rows = nullptr, float alpha = 1.0f, bool geglu = false,
                        ggml_type out_type = GGML_TYPE_F32) {
        ggml_tensor* wt = W(p + ".weight");
        ggml_tensor* b  = bias_rows ? bias_rows : bias ? W(p + ".bias") : nullptr;
        if (opt.fused) {
            ggml_tensor* t = cs_linear(ctx, x, wt, b, residual, geglu, residual ? residual->type : out_type, alpha);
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
            x = ggml_geglu_erf_swapped(ctx, x);  // diffusers GEGLU: first half * gelu(second half)
        }
        if (alpha != 1.0f) {
            x = ggml_scale(ctx, x, alpha);
        }
        return residual ? ggml_add(ctx, x, residual) : x;
    }

    // The first `rows` rows of a 2-D weight as a tensor of its own, filled once the graph is built.
    // A view would do, but the OpenVINO backend cannot slice a weight.
    ggml_tensor* first_rows(ggml_tensor* w, int64_t rows) {
        for (const auto& rc : row_copies) {
            if (rc.second == w && rc.first->ne[1] == rows) {
                return rc.first;
            }
        }
        ggml_tensor* t = ggml_new_tensor_2d(aux, w->type, w->ne[0], rows);
        row_copies.push_back({t, w});
        return t;
    }

    bool use_direct(const ggml_tensor* wt) const {
        if (opt.conv_mode == ConvMode::Direct) return true;
        if (opt.conv_mode == ConvMode::Im2col) return false;
        return wt->ne[3] >= 16 && wt->ne[3] <= 640;  // auto: direct wins for the 320/640-channel convs
    }

    ggml_tensor* conv_raw(ggml_tensor* x, const std::string& p, int stride, int pad) {
        ggml_tensor* wt = W(p + ".weight");
        if (use_direct(wt)) {
            return ggml_conv_2d_direct(ctx, wt, x, stride, stride, pad, pad, 1, 1);
        }
        return ggml_conv_2d(ctx, wt, x, stride, stride, pad, pad, 1, 1);
    }

    // The conv bias plus an optional per-channel vector (time embedding), as one [C] tensor.
    ggml_tensor* conv_bias(const std::string& p, ggml_tensor* extra = nullptr) {
        ggml_tensor* b = W(p + ".bias");
        return extra ? ggml_add(ctx, b, extra) : b;
    }

    ggml_tensor* add_channels(ggml_tensor* x, ggml_tensor* b) {
        return ggml_add(ctx, x, ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1));
    }

    ggml_tensor* conv(ggml_tensor* x, const std::string& p, int stride, int pad, ggml_tensor* extra = nullptr) {
        return add_channels(conv_raw(x, p, stride, pad), conv_bias(p, extra));
    }

    // GroupNorm(32) over all frames of (x + in_bias), then an optional SiLU.
    ggml_tensor* norm_act(ggml_tensor* x, const std::string& p, float eps, bool silu, ggml_tensor* in_bias = nullptr) {
        if (opt.fused) {
            ggml_tensor* t = cs_group_norm(ctx, x, W(p + ".weight"), W(p + ".bias"), in_bias, 32, eps, silu, false);
            if (ggml_backend_supports_op(backend, t)) {
                return t;
            }
        }
        if (in_bias) {
            x = add_channels(x, in_bias);
        }
        x = group_norm_video(x, p, eps);
        return silu ? ggml_silu(ctx, x) : x;
    }

    // nn.GroupNorm(32) on the 5-D (b, c, f, h, w) tensor: statistics span all frames.
    // Computed as per-channel scale/shift from row sums so the big tensor is never permuted.
    ggml_tensor* group_norm_video(ggml_tensor* x, const std::string& p, float eps) {
        const int64_t C = x->ne[2], F = x->ne[3], G = 32, Cg = C / G;
        ggml_tensor* g = W(p + ".weight");
        ggml_tensor* b = W(p + ".bias");
        if (opt.gn_permute) {
            const int64_t Wd = x->ne[0], H = x->ne[1];
            ggml_tensor* t = ggml_cont(ctx, ggml_permute(ctx, x, 0, 1, 3, 2));  // [W, H, F, C]
            t = ggml_reshape_4d(ctx, t, Wd * H, F, C, 1);
            t = ggml_group_norm(ctx, t, (int)G, eps);
            t = ggml_reshape_4d(ctx, t, Wd, H, F, C);
            t = ggml_mul(ctx, t, ggml_reshape_4d(ctx, g, 1, 1, 1, C));
            t = ggml_add(ctx, t, ggml_reshape_4d(ctx, b, 1, 1, 1, C));
            return ggml_cont(ctx, ggml_permute(ctx, t, 0, 1, 3, 2));
        }
        const int64_t n = x->ne[0] * x->ne[1] * Cg;
        ggml_tensor* xr = ggml_reshape_2d(ctx, x, n, G * F);       // one row per (group, frame)
        ggml_tensor* s1 = ggml_sum_rows(ctx, xr);                   // [1, G*F]
        ggml_tensor* s2 = ggml_sum_rows(ctx, ggml_sqr(ctx, xr));
        auto over_frames = [&](ggml_tensor* s) {
            s = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, s, G, F)));  // [F, G]
            return ggml_scale(ctx, ggml_sum_rows(ctx, s), 1.0f / (float)(n * F));   // [1, G]
        };
        ggml_tensor* mean = over_frames(s1);
        ggml_tensor* ex2  = over_frames(s2);
        ggml_tensor* var  = ggml_sub(ctx, ex2, ggml_sqr(ctx, mean));
        ggml_tensor* sd   = ggml_sqrt(ctx, ggml_scale_bias(ctx, var, 1.0f, eps));
        ggml_tensor* A    = ggml_div(ctx, ggml_reshape_2d(ctx, g, Cg, G), sd);                         // [Cg, G]
        ggml_tensor* B    = ggml_sub(ctx, ggml_reshape_2d(ctx, b, Cg, G), ggml_mul(ctx, A, mean));      // [Cg, G]
        x = ggml_mul(ctx, x, ggml_reshape_4d(ctx, A, 1, 1, C, 1));
        return ggml_add(ctx, x, ggml_reshape_4d(ctx, B, 1, 1, C, 1));
    }

    // q, k, v: [d*heads, L, N] (possibly strided views) -> [d*heads, Lq, N]
    ggml_tensor* attention(ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, int heads) {
        const int64_t C = q->ne[0], Lq = q->ne[1], N = q->ne[2], Lk = k->ne[1];
        const int64_t d = C / heads;
        const float scale = 1.0f / std::sqrt((float)d);
        auto split = [&](ggml_tensor* t, int64_t L) {
            t = ggml_view_4d(ctx, t, d, heads, L, N, t->nb[0] * d, t->nb[1], t->nb[2], 0);
            return ggml_permute(ctx, t, 0, 2, 1, 3);  // [d, L, heads, N]
        };
        q = split(q, Lq);
        k = split(k, Lk);
        v = split(v, Lk);
        ggml_tensor* out = nullptr;
        if (opt.flash_attn) {
            const int64_t pad = d < opt.fa_pad ? opt.fa_pad - d : 0;
            ggml_tensor* qp  = pad ? ggml_pad(ctx, ggml_cont(ctx, q), (int)pad, 0, 0, 0) : q;
            ggml_tensor* k16 = ggml_cast(ctx, pad ? ggml_pad(ctx, ggml_cont(ctx, k), (int)pad, 0, 0, 0) : k, GGML_TYPE_F16);
            ggml_tensor* v16 = ggml_cast(ctx, pad ? ggml_pad(ctx, ggml_cont(ctx, v), (int)pad, 0, 0, 0) : v, GGML_TYPE_F16);
            out = ggml_flash_attn_ext(ctx, qp, k16, v16, nullptr, scale, 0.0f, 0.0f);  // [d+pad, heads, Lq, N]
            if (opt.f32_acc_attn) {
                ggml_prec_set_acc(out, GGML_PREC_F32);
            }
            if (!ggml_backend_supports_op(backend, out)) {
                // The OpenVINO backend only takes Q as a copy of a permute.
                out = ggml_flash_attn_ext(ctx, ggml_cast(ctx, qp, GGML_TYPE_F32), k16, v16, nullptr, scale, 0.0f, 0.0f);
            }
            if (!ggml_backend_supports_op(backend, out)) {
                out = nullptr;  // e.g. CUDA has no FA kernel for head size 160
            } else if (pad) {
                out = ggml_view_4d(ctx, out, d, heads, Lq, N, out->nb[1], out->nb[2], out->nb[3], 0);
                out = ggml_cont(ctx, out);
            }
        }
        if (!out) {
            ggml_tensor* kq = ggml_mul_mat(ctx, ggml_cont(ctx, k), ggml_cont(ctx, q));  // [Lk, Lq, heads, N]
            kq  = ggml_soft_max_ext(ctx, kq, nullptr, scale, 0.0f);
            ggml_tensor* vt = ggml_cont(ctx, ggml_permute(ctx, v, 1, 0, 2, 3));        // [Lk, d, heads, N]
            out = ggml_mul_mat(ctx, vt, kq);                                            // [d, Lq, heads, N]
            out = ggml_cont(ctx, ggml_permute(ctx, out, 0, 2, 1, 3));                   // [d, heads, Lq, N]
        }
        return ggml_reshape_3d(ctx, out, C, Lq, N);
    }

    // Views of a fused [3C, L, N] projection.
    ggml_tensor* part(ggml_tensor* t, int64_t C, int i) {
        return ggml_view_3d(ctx, t, C, t->ne[1], t->ne[2], t->nb[1], t->nb[2], (size_t)i * C * ggml_element_size(t));
    }

    ggml_tensor* feed_forward(ggml_tensor* x, const std::string& p, ggml_tensor* residual) {
        x = linear(x, p + ".net.0.proj", true, nullptr, nullptr, 1.0f, true, hid);
        return linear(x, p + ".net.2", true, residual);
    }

    // LayerNorm without affine (folded into the next linear). Keeps the hidden type.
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

    // Half-precision hidden activations need custom kernels for every op that touches them.
    void pick_hidden_type() {
        hid      = GGML_TYPE_F32;
        seq_attn = false;
        if (!opt.fused) {
            return;
        }
        if (opt.act_f16) {
            ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 320, 64);
            ggml_tensor* w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 320, 320);
            if (ggml_backend_supports_op(backend, cs_layer_norm(ctx, x, 1e-5f, GGML_TYPE_F16)) &&
                ggml_backend_supports_op(backend, cs_linear(ctx, x, w, nullptr, x, false, GGML_TYPE_F16))) {
                hid = GGML_TYPE_F16;
            }
        }
        ggml_tensor* qkv = ggml_new_tensor_3d(ctx, hid, 960, 16, 4);
        seq_attn         = ggml_backend_supports_op(backend, cs_seq_attn(ctx, qkv, 8, hid));
    }

    ggml_tensor* resnet(ggml_tensor* x, ggml_tensor* emb_act, const std::string& p) {
        ggml_tensor* h = norm_act(x, p + ".norm1", 1e-5f, true);
        ggml_tensor* t = linear(emb_act, p + ".time_emb_proj");
        h = conv_raw(h, p + ".conv1", 1, 1);
        h = norm_act(h, p + ".norm2", 1e-5f, true, conv_bias(p + ".conv1", ggml_reshape_1d(ctx, t, t->ne[0])));
        h = conv_raw(h, p + ".conv2", 1, 1);
        ggml_tensor* b = conv_bias(p + ".conv2");
        if (w.has(p + ".conv_shortcut.weight")) {
            x = conv_raw(x, p + ".conv_shortcut", 1, 0);
            b = ggml_add(ctx, b, W(p + ".conv_shortcut.bias"));
        }
        if (opt.fused) {
            ggml_tensor* t = cs_add_bias(ctx, x, h, b);
            if (ggml_backend_supports_op(backend, t)) {
                return t;
            }
        }
        return ggml_add(ctx, x, add_channels(h, b));
    }

    ggml_tensor* spatial_transformer(ggml_tensor* x, ggml_tensor* audio, const std::string& p) {
        const int64_t Wd = x->ne[0], H = x->ne[1], C = x->ne[2], F = x->ne[3], S = Wd * H;
        ggml_tensor* h = ggml_group_norm(ctx, x, 32, 1e-6f);
        h = ggml_cont(ctx, ggml_permute(ctx, h, 1, 2, 0, 3));  // [C, W, H, F]
        h = ggml_reshape_3d(ctx, h, C, S, F);
        h = linear(h, p + ".proj_in", true, nullptr, nullptr, 1.0f, false, hid);

        const std::string b = p + ".transformer_blocks.0";
        ggml_tensor* qkv = linear(layer_norm(h), b + ".attn1.to_qkv");
        h = linear(attention(part(qkv, C, 0), part(qkv, C, 1), part(qkv, C, 2), 8), b + ".attn1.to_out.0", true, h);

        ggml_tensor* q  = linear(layer_norm(h), b + ".attn2.to_q");
        ggml_tensor* kv = linear(audio, b + ".attn2.to_kv", false);
        h = linear(attention(q, part(kv, C, 0), part(kv, C, 1), 8), b + ".attn2.to_out.0", true, h);

        h = feed_forward(layer_norm(h), b + ".ff", h);
        h = linear(h, p + ".proj_out");
        h = ggml_reshape_4d(ctx, h, C, Wd, H, F);
        h = ggml_cont(ctx, ggml_permute(ctx, h, 2, 0, 1, 3));  // [W, H, C, F]
        return ggml_add(ctx, h, x);
    }

    // AnimateDiff VanillaTemporalModule blended by motion_switchs:
    // x*(1-m) + (x + delta)*m == x + m*delta.
    ggml_tensor* motion_module(ggml_tensor* x, const std::string& p) {
        const int64_t Wd = x->ne[0], H = x->ne[1], C = x->ne[2], F = x->ne[3], S = Wd * H;
        const std::string tt = p + ".temporal_transformer";
        ggml_tensor* h = ggml_group_norm(ctx, x, 32, 1e-6f);
        h = ggml_cont(ctx, ggml_permute(ctx, h, 2, 3, 0, 1));  // [C, F, W, H]
        h = ggml_reshape_3d(ctx, h, C, F, S);
        h = linear(h, tt + ".proj_in", true, nullptr, nullptr, 1.0f, false, hid);

        const std::string b = tt + ".transformer_blocks.0";
        for (int i = 0; i < 2; ++i) {
            const std::string a = b + ".attention_blocks." + std::to_string(i);
            ggml_tensor* bpe = W(a + ".to_qkv.bias_pe");
            ggml_tensor* qkv = linear(layer_norm(h), a + ".to_qkv", false, nullptr,
                                      first_rows(bpe, F), 1.0f, false,
                                      seq_attn ? hid : GGML_TYPE_F32);  // [3C, F, S]
            ggml_tensor* att = seq_attn ? cs_seq_attn(ctx, qkv, 8, hid)
                                        : attention(part(qkv, C, 0), part(qkv, C, 1), part(qkv, C, 2), 8);
            h = linear(att, a + ".to_out.0", true, h);
        }
        h = feed_forward(layer_norm(h), b + ".ff", h);
        if (opt.fused) {
            // The blend factor is folded into the GEMM epilogue, so the graph is built for this value.
            h = linear(h, tt + ".proj_out", true, nullptr, nullptr, motion_value);
        } else {
            h = linear(h, tt + ".proj_out");
            h = ggml_mul(ctx, h, motion);
        }
        h = ggml_reshape_4d(ctx, h, C, F, Wd, H);
        h = ggml_cont(ctx, ggml_permute(ctx, h, 2, 3, 0, 1));  // [W, H, C, F]
        return ggml_add(ctx, x, h);
    }

    ggml_tensor* unet(ggml_tensor* sample, ggml_tensor* t_proj, ggml_tensor* audio) {
        if (!w.has("down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_qkv.weight")) {
            fprintf(stderr, "this graph needs the folded weights (stage3_unet_f16_folded.gguf)\n");
            exit(1);
        }
        ggml_tensor* emb = linear(t_proj, "time_embedding.linear_1");
        emb = ggml_silu(ctx, emb);
        emb = linear(emb, "time_embedding.linear_2");
        ggml_tensor* emb_act = ggml_silu(ctx, emb);

        ggml_tensor* x = conv(sample, "conv_in", 1, 1);
        std::vector<ggml_tensor*> skips = {x};

        for (int i = 0; i < 4; ++i) {
            const std::string blk = "down_blocks." + std::to_string(i);
            for (int j = 0; j < 2; ++j) {
                const std::string js = std::to_string(j);
                x = resnet(x, emb_act, blk + ".resnets." + js);
                if (w.has(blk + ".attentions." + js + ".proj_in.weight")) {
                    x = spatial_transformer(x, audio, blk + ".attentions." + js);
                }
                if (w.has(blk + ".motion_modules." + js + ".temporal_transformer.proj_in.weight")) {
                    x = motion_module(x, blk + ".motion_modules." + js);
                }
                skips.push_back(x);
            }
            if (i < 3) {
                x = conv(x, blk + ".downsamplers.0.conv", 2, 1);
                skips.push_back(x);
            }
        }

        x = resnet(x, emb_act, "mid_block.resnets.0");
        x = spatial_transformer(x, audio, "mid_block.attentions.0");
        x = resnet(x, emb_act, "mid_block.resnets.1");

        for (int i = 0; i < 4; ++i) {
            const std::string blk = "up_blocks." + std::to_string(i);
            for (int j = 0; j < 3; ++j) {
                const std::string js = std::to_string(j);
                x = ggml_concat(ctx, x, skips.back(), 2);
                skips.pop_back();
                x = resnet(x, emb_act, blk + ".resnets." + js);
                if (w.has(blk + ".attentions." + js + ".proj_in.weight")) {
                    x = spatial_transformer(x, audio, blk + ".attentions." + js);
                }
                if (w.has(blk + ".motion_modules." + js + ".temporal_transformer.proj_in.weight")) {
                    x = motion_module(x, blk + ".motion_modules." + js);
                }
            }
            if (i < 3) {
                x = ggml_upscale(ctx, x, 2, GGML_SCALE_MODE_NEAREST);
                x = conv(x, blk + ".upsamplers.0.conv", 1, 1);
            }
        }

        x = norm_act(x, "conv_norm_out", 1e-5f, true);
        return conv(x, "conv_out", 1, 1);
    }
};

// diffusers Timesteps(320, flip_sin_to_cos=True, downscale_freq_shift=0): [cos, sin].
std::vector<float> timestep_proj(float t, int dim) {
    std::vector<float> out(dim);
    const int half = dim / 2;
    for (int i = 0; i < half; ++i) {
        const float freq = std::exp(-std::log(10000.0f) * (float)i / (float)half);
        out[i]        = std::cos(t * freq);
        out[i + half] = std::sin(t * freq);
    }
    return out;
}

std::vector<float> read_f32(ggml_tensor* t) {
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    return v;
}

double percentile(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    if (v.size() == 1) {
        return v[0];
    }
    const double pos = q * (double)(v.size() - 1);
    const size_t lo  = (size_t)pos;
    const size_t hi  = std::min(lo + 1, v.size() - 1);
    const double frac = pos - (double)lo;
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

void usage(const char* argv0) {
    fprintf(stderr,
            "usage: %s -m stage3_unet_f16_folded.gguf -i stage3_io.gguf [-d DEVICE] [--warmup N] [--iters N]\n"
            "          [--no-fa] [--fa-f32] [--conv im2col|direct|auto] [--gn-permute] [--profile] [--fa-pad 64] [--list]\n"
            "          [--fused] [--acc-f16] [--act-f16] [--no-staged] [--tile WG,BM,BN,BK[,WM,WN,OUT_ROWS]]\n"
            "          [--bench-linear [--bench-x-f16]] [--rebuild]\n",
            argv0);
}

double run_timed(ggml_backend_sched_t sched, ggml_backend_t backend, ggml_cgraph* gf) {
    ggml_backend_synchronize(backend);
    auto t0 = std::chrono::steady_clock::now();
    if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "graph compute failed\n");
        exit(1);
    }
    ggml_backend_synchronize(backend);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// Times native mul_mat(+bias, +GEGLU, +residual) against cs_linear on the UNet's GEMM shapes.
int bench_linear(const Options& opt, ggml_backend_t backend, ggml_backend_t cpu) {
    struct Shape {
        int64_t M, K, N;
        bool geglu, residual;
        const char* what;
    };
    const Shape shapes[] = {
        {65536, 320, 960, false, false, "qkv 64x64"},
        {65536, 320, 320, false, true, "out+res 64x64"},
        {65536, 320, 1280, true, false, "ff1 geglu 64x64"},
        {65536, 1280, 320, false, true, "ff2+res 64x64"},
        {16384, 640, 1920, false, false, "qkv 32x32"},
        {16384, 640, 640, false, true, "out+res 32x32"},
        {16384, 640, 2560, true, false, "ff1 geglu 32x32"},
        {16384, 2560, 640, false, true, "ff2+res 32x32"},
        {4096, 1280, 3840, false, false, "qkv 16x16"},
        {4096, 1280, 1280, false, true, "out+res 16x16"},
        {4096, 1280, 5120, true, false, "ff1 geglu 16x16"},
        {4096, 5120, 1280, false, true, "ff2+res 16x16"},
        {16384, 11520, 1280, false, false, "big K"},
    };
    const int rep = getenv("CS_BENCH_REP") ? atoi(getenv("CS_BENCH_REP")) : 8;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    printf("%-18s %6s %5s %5s | %9s %7s %8s | %9s %7s %8s\n", "shape", "M", "K", "N", "native_ms", "TFLOPS", "err", "fused_ms", "TFLOPS", "err");
    for (const Shape& s : shapes) {
        const int64_t Nw = s.geglu ? 2 * s.N : s.N;
        ggml_init_params ip = {ggml_tensor_overhead() * 16, nullptr, true};
        ggml_context* dctx = ggml_init(ip);
        const ggml_type xt = opt.bench_x_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
        ggml_tensor* x  = ggml_new_tensor_2d(dctx, xt, s.K, s.M);
        ggml_tensor* w  = ggml_new_tensor_2d(dctx, GGML_TYPE_F16, s.K, Nw);
        ggml_tensor* bb = ggml_new_tensor_1d(dctx, GGML_TYPE_F32, Nw);
        ggml_tensor* r  = ggml_new_tensor_2d(dctx, GGML_TYPE_F32, s.N, s.M);
        ggml_backend_buffer_t dbuf = ggml_backend_alloc_ctx_tensors(dctx, backend);
        // Host copies hold the values as the device sees them (fp16-rounded where stored as fp16).
        auto fill = [&](ggml_tensor* t, float scale) {
            std::vector<float> v(ggml_nelements(t));
            for (float& f : v) f = nd(rng) * scale;
            if (t->type == GGML_TYPE_F16) {
                std::vector<ggml_fp16_t> h(v.size());
                ggml_fp32_to_fp16_row(v.data(), h.data(), (int64_t)v.size());
                ggml_fp16_to_fp32_row(h.data(), v.data(), (int64_t)v.size());
                ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
            } else {
                ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
            }
            return v;
        };
        const std::vector<float> xh = fill(x, 1.0f);
        const std::vector<float> wh = fill(w, 1.0f / std::sqrt((float)s.K));
        const std::vector<float> bh = fill(bb, 0.1f);
        const std::vector<float> rh = fill(r, 1.0f);
        auto host_ref = [&](int64_t m, int64_t n) {
            auto dot = [&](int64_t row) {
                double acc = bh[row];
                for (int64_t k = 0; k < s.K; ++k) acc += (double)xh[m * s.K + k] * wh[row * s.K + k];
                return acc;
            };
            double v = dot(n);
            if (s.geglu) {
                const double g = dot(n + s.N);
                v *= 0.5 * g * (1.0 + std::erf(g / std::sqrt(2.0)));
            }
            if (s.residual) v += rh[m * s.N + n];
            return v;
        };

        double ms[2]       = {0, 0};
        std::vector<float> outs[2];
        for (int mode = 0; mode < 2; ++mode) {
            const int gsize = 1024;
            ggml_init_params gp = {ggml_tensor_overhead() * gsize + ggml_graph_overhead_custom(gsize, false), nullptr, true};
            ggml_context* gctx = ggml_init(gp);
            ggml_cgraph* gf = ggml_new_graph_custom(gctx, gsize, false);
            ggml_tensor* first = nullptr;
            for (int i = 0; i < rep; ++i) {
                ggml_tensor* y;
                if (mode == 1) {
                    y = cs_linear(gctx, x, w, bb, s.residual ? r : nullptr, s.geglu, GGML_TYPE_F32);
                    if (!ggml_backend_supports_op(backend, y)) {
                        fprintf(stderr, "cs_linear unsupported for %s\n", s.what);
                        return 1;
                    }
                } else {
                    y = ggml_add(gctx, ggml_mul_mat(gctx, w, x), bb);
                    if (s.geglu) y = ggml_geglu_erf_swapped(gctx, y);
                    if (s.residual) y = ggml_add(gctx, y, r);
                }
                ggml_set_output(y);
                ggml_build_forward_expand(gf, y);
                if (!first) first = y;
            }
            ggml_backend_t backends[2] = {backend, cpu};
            ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, gsize, false, false);
            if (!ggml_backend_sched_alloc_graph(sched, gf)) {
                fprintf(stderr, "alloc failed\n");
                return 1;
            }
            for (int i = 0; i < 3; ++i) run_timed(sched, backend, gf);
            std::vector<double> t;
            for (int i = 0; i < 10; ++i) t.push_back(run_timed(sched, backend, gf));
            ms[mode]   = percentile(t, 0.5) / rep;
            outs[mode] = read_f32(first);
            ggml_backend_sched_free(sched);
            ggml_free(gctx);
        }
        double err[2] = {0, 0};
        std::uniform_int_distribution<int64_t> pick_m(0, s.M - 1), pick_n(0, s.N - 1);
        for (int i = 0; i < 256; ++i) {
            const int64_t m = i == 0 ? s.M - 1 : pick_m(rng), n = i == 0 ? s.N - 1 : pick_n(rng);
            const double ref = host_ref(m, n);
            for (int j = 0; j < 2; ++j) {
                const double d = std::fabs(outs[j][m * s.N + n] - ref);
                err[j] = std::isfinite(d) ? std::max(err[j], d) : INFINITY;
            }
        }
        const double flop = 2.0 * s.M * s.K * Nw;
        printf("%-18s %6lld %5lld %5lld | %9.3f %7.1f %8.2g | %9.3f %7.1f %8.2g\n", s.what, (long long)s.M, (long long)s.K,
               (long long)Nw, ms[0], flop / ms[0] * 1e-9, err[0], ms[1], flop / ms[1] * 1e-9, err[1]);
        ggml_backend_buffer_free(dbuf);
        ggml_free(dctx);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                usage(argv[0]);
                exit(1);
            }
            return argv[++i];
        };
        if (a == "-m") opt.model_path = next();
        else if (a == "-i") opt.io_path = next();
        else if (a == "-d") opt.device = next();
        else if (a == "--warmup") opt.warmup = std::stoi(next());
        else if (a == "--iters") opt.iters = std::stoi(next());
        else if (a == "--no-fa") opt.flash_attn = false;
        else if (a == "--fa-f32") opt.f32_acc_attn = true;
        else if (a == "--conv") {
            const std::string m = next();
            opt.conv_mode = m == "direct" ? ConvMode::Direct : m == "auto" ? ConvMode::Auto : ConvMode::Im2col;
        }
        else if (a == "--gn-permute") opt.gn_permute = true;
        else if (a == "--list") opt.list_only = true;
        else if (a == "--profile") opt.profile = true;
        else if (a == "--fa-pad") opt.fa_pad = std::stoi(next());
        else if (a == "--fused") opt.fused = true;
        else if (a == "--acc-f16") cs_cfg().acc_f16 = true;
        else if (a == "--no-staged") cs_cfg().staged = false;
        else if (a == "--act-f16") opt.act_f16 = true;
        else if (a == "--rebuild") opt.rebuild = true;
        else if (a == "--tile") {
            cs_config& c = cs_cfg();
            if (sscanf(next().c_str(), "%d,%d,%d,%d,%d,%d,%d", &c.wg, &c.bm, &c.bn, &c.bk, &c.wm, &c.wn, &c.out_rows) < 4) {
                usage(argv[0]);
                return 1;
            }
        }
        else if (a == "--bench-linear") opt.bench_linear = true;
        else if (a == "--bench-x-f16") opt.bench_x_f16 = true;
        else {
            usage(argv[0]);
            return 1;
        }
    }

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        printf("device %zu: %s (%s)\n", i, ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
    }
    if (opt.list_only) {
        return 0;
    }

    ggml_backend_t backend = opt.device.empty() ? ggml_backend_init_best() : ggml_backend_init_by_name(opt.device.c_str(), nullptr);
    if (!backend) {
        fprintf(stderr, "failed to init backend %s\n", opt.device.c_str());
        return 1;
    }
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    // OpenVINO compiles the graph: it needs its mode for fixed-shape models, and it computes in
    // half precision, where the row sums of the default video GroupNorm overflow.
    using set_fixed_graphs_t = void (*)(ggml_backend_t, bool);
    if (auto set_fixed_graphs = (set_fixed_graphs_t)ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(ggml_backend_get_device(backend)), "ggml_backend_openvino_set_fixed_graphs")) {
        set_fixed_graphs(backend, true);
        opt.gn_permute = true;
    }
    const int n_kernels = cs_register_kernels(ggml_backend_get_device(backend));
    printf("backend %s, cs kernels %d, flash_attn %d (acc %s), conv %s\n", ggml_backend_name(backend), n_kernels,
           opt.flash_attn, opt.f32_acc_attn ? "f32" : "default",
           opt.conv_mode == ConvMode::Direct ? "direct" : opt.conv_mode == ConvMode::Auto ? "auto" : "im2col");
    printf("group norm (video) %s, fused %d, gemm acc %s\n", opt.gn_permute ? "permute" : "row sums", opt.fused,
           cs_cfg().acc_f16 ? "f16" : "f32");

    if (opt.bench_linear) {
        return bench_linear(opt, backend, cpu);
    }
    if (opt.model_path.empty() || opt.io_path.empty()) {
        usage(argv[0]);
        return 1;
    }

    GGUFFile weights, io;
    auto t_load = std::chrono::steady_clock::now();
    if (!weights.load(opt.model_path, backend, true) || !io.load(opt.io_path, backend)) {
        return 1;
    }
    printf("loaded %zu weight tensors (%.1f MiB) in %.1f s\n", weights.tensors.size(),
           ggml_backend_buffer_get_size(weights.buffer) / 1048576.0,
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count());

    ggml_tensor* sample_in = io.get("sample");  // [64, 64, 16, 13] in ne order = (13, 16, 64, 64)
    ggml_tensor* audio_src = io.get("audio");   // [384, 50, 16]
    ggml_tensor* ref       = io.get("reference");
    const int64_t Wd = sample_in->ne[0], H = sample_in->ne[1], F = sample_in->ne[2], Cin = sample_in->ne[3];

    // Inputs live in device memory so the timed region excludes host uploads.
    ggml_init_params ip = {ggml_tensor_overhead() * 8, nullptr, true};
    ggml_context* in_ctx = ggml_init(ip);
    ggml_tensor* sample = ggml_new_tensor_4d(in_ctx, GGML_TYPE_F32, Wd, H, F, Cin);
    ggml_set_name(sample, "sample");
    ggml_tensor* audio = ggml_new_tensor_3d(in_ctx, GGML_TYPE_F32, audio_src->ne[0], audio_src->ne[1], audio_src->ne[2]);
    ggml_set_name(audio, "audio");
    ggml_tensor* t_proj = ggml_new_tensor_1d(in_ctx, GGML_TYPE_F32, 320);
    ggml_set_name(t_proj, "t_proj");
    ggml_tensor* motion = ggml_new_tensor_1d(in_ctx, GGML_TYPE_F32, 1);
    ggml_set_name(motion, "motion");
    ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(in_ctx, backend);

    const std::vector<float> sample_h = read_f32(sample_in);
    const std::vector<float> audio_h  = read_f32(audio_src);
    const std::vector<float> t_h      = read_f32(io.get("timestep"));
    const std::vector<float> m_h      = read_f32(io.get("motion"));
    const std::vector<float> tproj_h  = timestep_proj(t_h[0], 320);
    printf("timestep %.1f motion %.1f\n", t_h[0], m_h[0]);
    ggml_backend_tensor_set(sample, sample_h.data(), 0, ggml_nbytes(sample));
    ggml_backend_tensor_set(audio, audio_h.data(), 0, ggml_nbytes(audio));
    ggml_backend_tensor_set(t_proj, tproj_h.data(), 0, ggml_nbytes(t_proj));
    ggml_backend_tensor_set(motion, m_h.data(), 0, ggml_nbytes(motion));

    const int graph_size = 32768;
    ggml_init_params cp = {ggml_tensor_overhead() * graph_size + ggml_graph_overhead_custom(graph_size, false), nullptr, true};
    ggml_context* ctx = ggml_init(cp);

    ggml_init_params ap = {ggml_tensor_overhead() * 256, nullptr, true};
    ggml_context* aux = ggml_init(ap);
    Builder b{ctx, weights, opt, backend, motion, m_h[0]};
    b.aux = aux;
    b.pick_hidden_type();
    printf("hidden activations %s\n", ggml_type_name(b.hid));
    auto build_graph = [&](ggml_context* c, ggml_tensor*& result) {
        b.ctx = c;
        ggml_tensor* x = ggml_cont(c, ggml_permute(c, sample, 0, 1, 3, 2));  // [W, H, C, F]
        result = b.unet(x, t_proj, audio);                                 // [W, H, 4, F]
        result = ggml_cont(c, ggml_permute(c, result, 0, 1, 3, 2));          // [W, H, F, 4] = torch (1, 4, 16, H, W)
        ggml_set_name(result, "sample_out");
        ggml_set_output(result);
        ggml_cgraph* g = ggml_new_graph_custom(c, graph_size, false);
        ggml_build_forward_expand(g, result);
        return g;
    };
    ggml_tensor* out = nullptr;
    ggml_cgraph* gf  = build_graph(ctx, out);
    int n_custom = 0;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        n_custom += ggml_graph_node(gf, i)->op == GGML_OP_CUSTOM;
    }
    printf("graph nodes %d (custom %d)\n", ggml_graph_n_nodes(gf), n_custom);

    ggml_backend_buffer_t aux_buf = nullptr;
    if (!b.row_copies.empty()) {
        aux_buf = ggml_backend_alloc_ctx_tensors(aux, backend);
        ggml_backend_buffer_set_usage(aux_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::vector<uint8_t> rows;
        for (const auto& rc : b.row_copies) {
            rows.resize(ggml_nbytes(rc.first));
            ggml_backend_tensor_get(rc.second, rows.data(), 0, rows.size());
            ggml_backend_tensor_set(rc.first, rows.data(), 0, rows.size());
        }
    }

    int unsupported = 0;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor* node = ggml_graph_node(gf, i);
        if (!ggml_backend_supports_op(backend, node)) {
            if (unsupported++ < 10) {
                fprintf(stderr, "unsupported op %s (%s) ne [%lld %lld %lld %lld]\n", ggml_op_desc(node), node->name,
                        (long long)node->ne[0], (long long)node->ne[1], (long long)node->ne[2], (long long)node->ne[3]);
            }
        }
    }
    if (unsupported) {
        fprintf(stderr, "%d unsupported nodes\n", unsupported);
        return 1;
    }

    ggml_backend_t backends[2] = {backend, cpu};
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, graph_size, false, false);
    if (!ggml_backend_sched_alloc_graph(sched, gf)) {
        fprintf(stderr, "failed to allocate compute graph\n");
        return 1;
    }
    printf("compute buffer %.1f MiB, splits %d\n", ggml_backend_sched_get_buffer_size(sched, backend) / 1048576.0,
           ggml_backend_sched_get_n_splits(sched));

    printf("first_call_ms %.1f\n", run_timed(sched, backend, gf));

    auto compare = [&](ggml_tensor* result) {
        const std::vector<float> got = read_f32(result);
        const std::vector<float> exp = read_f32(ref);
        double max_abs = 0, sum_abs = 0, ref_max = 0;
        size_t nan = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            if (!std::isfinite(got[i])) {
                ++nan;
                continue;
            }
            const double d = std::fabs((double)got[i] - exp[i]);
            max_abs = std::max(max_abs, d);
            sum_abs += d;
            ref_max = std::max(ref_max, (double)std::fabs(exp[i]));
        }
        printf("reference_max_abs %.6g\n", ref_max);
        printf("max_abs %.6g\n", max_abs);
        printf("mean_abs %.6g\n", sum_abs / (double)got.size());
        printf("non_finite %zu\n", nan);
    };
    compare(out);

    if (opt.profile) {
        // Node-by-node timing with a sync after each node: breaks backend fusion and adds
        // launch latency, so totals exceed a normal run. Use it for relative cost only.
        ggml_init_params pp = {ggml_graph_overhead_custom(1, false), nullptr, true};
        ggml_context* pctx = ggml_init(pp);
        ggml_cgraph* g1 = ggml_new_graph_custom(pctx, 1, false);
        std::map<std::string, std::pair<int, double>> by_op, by_shape;
        double total = 0;
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ggml_tensor* node = ggml_graph_node(gf, i);
            if (node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_VIEW ||
                node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE) {
                continue;
            }
            ggml_graph_clear(g1);
            ggml_graph_add_node(g1, node);
            ggml_backend_synchronize(backend);
            auto t0 = std::chrono::steady_clock::now();
            ggml_backend_graph_compute(backend, g1);
            ggml_backend_synchronize(backend);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            total += ms;
            std::string op = ggml_op_desc(node);
            if (const cs_linear_attr* la = cs_linear_get(node)) {
                op = (la->flags & CS_LINEAR_GEGLU) ? "cs.linear.geglu" : (la->flags & CS_LINEAR_RESIDUAL) ? "cs.linear.res" : "cs.linear";
            }
            auto& a = by_op[op];
            a.first++;
            a.second += ms;
            char key[256];
            const ggml_tensor* s0 = node->src[0];
            const ggml_tensor* s1 = node->src[1];
            snprintf(key, sizeof(key), "%s dst[%lld %lld %lld %lld] s0[%lld %lld %lld %lld] s1[%lld %lld %lld %lld]", op.c_str(),
                     (long long)node->ne[0], (long long)node->ne[1], (long long)node->ne[2], (long long)node->ne[3],
                     s0 ? (long long)s0->ne[0] : 0, s0 ? (long long)s0->ne[1] : 0, s0 ? (long long)s0->ne[2] : 0, s0 ? (long long)s0->ne[3] : 0,
                     s1 ? (long long)s1->ne[0] : 0, s1 ? (long long)s1->ne[1] : 0, s1 ? (long long)s1->ne[2] : 0, s1 ? (long long)s1->ne[3] : 0);
            auto& b2 = by_shape[key];
            b2.first++;
            b2.second += ms;
        }
        auto dump = [](const std::map<std::string, std::pair<int, double>>& m, size_t limit) {
            std::vector<std::pair<std::string, std::pair<int, double>>> v(m.begin(), m.end());
            std::sort(v.begin(), v.end(), [](auto& x, auto& y) { return x.second.second > y.second.second; });
            for (size_t i = 0; i < v.size() && i < limit; ++i) {
                printf("  %8.2f ms %5d x  %s\n", v[i].second.second, v[i].second.first, v[i].first.c_str());
            }
        };
        printf("profile total %.1f ms\nby op:\n", total);
        dump(by_op, 40);
        printf("top shapes:\n");
        dump(by_shape, 40);
        ggml_free(pctx);
        return 0;
    }

    for (int i = 0; i < opt.warmup; ++i) {
        run_timed(sched, backend, gf);
    }
    std::vector<double> times;
    for (int i = 0; i < opt.iters; ++i) {
        times.push_back(run_timed(sched, backend, gf));
    }
    printf("median_ms %.1f min_ms %.1f p90_ms %.1f max_ms %.1f (n=%d)\n", percentile(times, 0.5),
           *std::min_element(times.begin(), times.end()), percentile(times, 0.9),
           *std::max_element(times.begin(), times.end()), opt.iters);
    printf("calls_ms");
    for (double t : times) {
        printf(" %.1f", t);
    }
    printf("\n");
    printf("output of the last call:\n");
    compare(out);

    ggml_context* ctx2 = nullptr;
    if (opt.rebuild) {
        // What an engine that builds its graph for every call does. A backend that compiles graphs
        // has to recognize this one, or the call pays for a compilation.
        ctx2 = ggml_init(cp);
        ggml_tensor* out2 = nullptr;
        ggml_cgraph* gf2   = build_graph(ctx2, out2);
        ggml_backend_sched_reset(sched);
        if (!ggml_backend_sched_alloc_graph(sched, gf2)) {
            fprintf(stderr, "failed to allocate the rebuilt compute graph\n");
            return 1;
        }
        printf("rebuilt_first_call_ms %.1f\n", run_timed(sched, backend, gf2));
        printf("rebuilt_second_call_ms %.1f\n", run_timed(sched, backend, gf2));
        printf("output of the rebuilt graph:\n");
        compare(out2);
    }

    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(in_buf);
    ggml_backend_buffer_free(aux_buf);
    ggml_free(in_ctx);
    ggml_free(aux);
    ggml_free(ctx2);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    ggml_backend_free(backend);
    return 0;
}
