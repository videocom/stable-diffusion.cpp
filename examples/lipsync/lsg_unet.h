#pragma once

#include "lsg_core.h"

namespace lsg {

    struct UNetOptions {
        bool fused       = true;  // cs.* kernels where the device has them
        bool acc_f16     = true;  // half-precision accumulation in the fused matrix products
        bool act_f16     = true;  // half-precision activations inside the transformer blocks
        bool direct_conv = true;
        bool flash_attn  = true;
    };

    // The lip-sync UNet (LatentSync UNet3DConditionModel without its motion module) for one call of
    // F frames. The resnet norms take, for every frame, the statistics of the frames weighted by a
    // row of `mix` (F x F): all 1/F for LatentSync's own norms, the frames of the same shot for the
    // shot-aware student.
    struct UNet {
        static const int kLatent = 32, kFrames = 16, kChannels = 13, kAudioTokens = 50, kAudioDim = 384;

        Weights w;
        Inputs in;
        Graph g;
        ggml_tensor* latents = nullptr;  // [32, 32, 13, F]
        ggml_tensor* audio   = nullptr;  // [384, 50, F]
        ggml_tensor* t_proj  = nullptr;  // [320]
        ggml_tensor* mix     = nullptr;  // [F, F]
        ggml_tensor* output  = nullptr;  // [32, 32, 4, F]
        ggml_type hidden     = GGML_TYPE_F32;
        float timestep       = -1.0f;

        bool load(const Device& dev, const std::string& path);
        bool build(const Device& dev, const UNetOptions& opt);
        // latents (F, 13, 32, 32), audio (F, 50, 384), mix (F, F) -> out (F, 4, 32, 32). One timestep for all frames.
        bool run(const Device& dev, const float* latents_data, const float* audio_data, float t, const float* mix_data, float* out);
        void free();
    };

    // lipsync_distill/core.py shotWeights: from the masked-face latents of a call (F, 4, 32, 32) the
    // F x F table whose row i holds 1/n for the n frames of frame i's shot.
    void shot_weights(const float* masked, int frames, float* out);

}  // namespace lsg
