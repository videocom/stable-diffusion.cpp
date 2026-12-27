#pragma once

#include "lsg_core.h"

namespace lsg {

    // A network of convolutions read from a GGUF file whose metadata key "program" lists the layers
    // (see convert_small.py): the face detector, the TAESD encoder and the TAESD decoder.
    struct ConvNet {
        Weights w;
        Inputs in;
        Graph g;
        ggml_tensor* input  = nullptr;  // [W, H, C, N] single precision
        ggml_tensor* output = nullptr;
        std::string name;

        bool load(const Device& dev, const std::string& path, const char* what);
        bool build(const Device& dev, int width, int height, int channels, int batch, bool direct_conv = true);
        // in and out are planar pictures, N * C * H * W values each.
        bool run(const Device& dev, const float* in_data, float* out_data);
        size_t out_count() const { return output ? (size_t)ggml_nelements(output) : 0; }
        void free();
    };

}  // namespace lsg
