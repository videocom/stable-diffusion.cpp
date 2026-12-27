#pragma once

#include "lsg_core.h"

namespace lsg {

    // The audio encoder of the lip-sync bundle: Whisper tiny's encoder for one 30-second mel picture,
    // returning the embedding and the output of every block (convert_whisper.py writes its weights).
    struct Whisper {
        static const int kMels = 80, kFrames = 3000, kTokens = 1500, kStates = 5, kDim = 384;

        Weights w;
        Inputs in;
        Graph g;
        ggml_tensor* mel    = nullptr;  // [3000, 80]
        ggml_tensor* output = nullptr;  // [384, 5, 1500]

        bool load(const Device& dev, const std::string& path);
        bool build(const Device& dev, bool flash_attn = true);
        // mel (80, 3000) -> out (1500, 5, 384)
        bool run(const Device& dev, const float* mel_data, float* out);
        void free();
    };

}  // namespace lsg
