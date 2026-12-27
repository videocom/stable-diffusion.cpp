#pragma once

#include "lsg_core.h"

namespace lsg {

    // The reference fixer: the lip-synced window of the face and the same window of the source frame
    // in, the fixed window out (convert_fixer.py writes its weights). The window is 448x320 or the
    // same part of the face at another scale (336x240, 224x160); one weight file serves every size.
    struct Fixer {
        Weights w;
        Inputs in;
        Inputs tables;
        Graph g;
        int width = 0, height = 0;
        ggml_tensor* x      = nullptr;  // [W, H, 3], RGB 0..1
        ggml_tensor* ref    = nullptr;  // [W, H, 3]
        ggml_tensor* output = nullptr;  // [W, H, 3], not clamped
        std::map<std::string, ggml_tensor*> taps;

        bool load(const Device& dev, const std::string& path);
        // With keep_taps the intermediate results the reference file has are kept for reading.
        bool build(const Device& dev, int window_width, int window_height, bool keep_taps = false);
        // x, ref and out are (3, H, W) arrays.
        bool run(const Device& dev, const float* x_data, const float* ref_data, float* out);
        void free();
    };

}  // namespace lsg
