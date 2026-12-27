#include "lsg_whisper.h"

#include <cstdio>

namespace lsg {

    bool Whisper::load(const Device& dev, const std::string& path) {
        return w.load(path, dev.backend);
    }

    bool Whisper::build(const Device& dev, bool flash_attn) {
        g.free();
        in.free();
        in.begin(1);
        mel = in.add("mel", GGML_TYPE_F32, kFrames, kMels);
        if (!in.alloc(dev.backend)) {
            return false;
        }
        g.begin(1024);
        ggml_context* ctx = g.ctx;
        // A few of the encoder's values are in the hundreds, where sums in half precision lose too much.
        auto linear = [&](ggml_tensor* x, const std::string& p) {
            ggml_tensor* y = ggml_mul_mat(ctx, w.get(p + ".weight"), x);
            ggml_prec_set_acc(y, GGML_PREC_F32);
            return ggml_add(ctx, y, w.get(p + ".bias"));
        };
        // ggml_conv_1d with its products summed in single precision.
        auto conv = [&](ggml_tensor* x, const std::string& p, int stride) {
            ggml_tensor* k    = w.get(p + ".weight");
            ggml_tensor* bias = w.get(p + ".bias");
            ggml_tensor* cols = ggml_im2col(ctx, k, x, stride, 0, 1, 0, 1, 0, false, GGML_TYPE_F16);
            ggml_tensor* y    = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, cols, cols->ne[0], cols->ne[2] * cols->ne[1]),
                                             ggml_reshape_2d(ctx, k, k->ne[0] * k->ne[1], k->ne[2]));
            ggml_prec_set_acc(y, GGML_PREC_F32);
            y = ggml_reshape_3d(ctx, y, cols->ne[1], cols->ne[2], k->ne[2]);
            y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3));
            return ggml_gelu_erf(ctx, ggml_add(ctx, y, ggml_reshape_2d(ctx, bias, 1, bias->ne[0])));
        };

        ggml_tensor* x                   = conv(conv(mel, "conv1", 1), "conv2", 2);  // [1500, 384]
        x                                = ggml_cont(ctx, ggml_transpose(ctx, x));   // [384, 1500]
        x                                = ggml_add(ctx, x, w.get("positional_embedding"));
        std::vector<ggml_tensor*> states = {x};
        for (int b = 0; w.has("blocks." + std::to_string(b) + ".qkv.weight"); ++b) {
            const std::string p = "blocks." + std::to_string(b);
            ggml_tensor* qkv    = linear(ggml_norm(ctx, x, 1e-5f), p + ".qkv");
            qkv                 = ggml_reshape_3d(ctx, qkv, 3 * kDim, kTokens, 1);
            ggml_tensor* a      = attention(ctx, dev.backend, part(ctx, qkv, kDim, 0), part(ctx, qkv, kDim, 1), part(ctx, qkv, kDim, 2), 6, flash_attn, true);
            x                   = ggml_add(ctx, x, linear(ggml_reshape_2d(ctx, a, kDim, kTokens), p + ".out"));
            ggml_tensor* m      = ggml_gelu_erf(ctx, linear(ggml_norm(ctx, x, 1e-5f), p + ".mlp1"));
            x                   = ggml_add(ctx, x, linear(m, p + ".mlp2"));
            states.push_back(x);
        }
        if ((int)states.size() != kStates) {
            fprintf(stderr, "lsg: the audio encoder has %d blocks, %d are expected\n", (int)states.size() - 1, kStates - 1);
            return false;
        }
        output = ggml_reshape_3d(ctx, states[0], kDim, 1, kTokens);
        for (size_t i = 1; i < states.size(); ++i) {
            output = ggml_concat(ctx, output, ggml_reshape_3d(ctx, states[i], kDim, 1, kTokens), 1);
        }
        return g.finish(dev, {output}, "whisper");
    }

    bool Whisper::run(const Device& dev, const float* mel_data, float* out) {
        ggml_backend_tensor_set(mel, mel_data, 0, ggml_nbytes(mel));
        if (!g.compute(dev)) {
            return false;
        }
        ggml_backend_tensor_get(output, out, 0, ggml_nbytes(output));
        return true;
    }

    void Whisper::free() {
        g.free();
        in.free();
        w.free();
    }

}  // namespace lsg
