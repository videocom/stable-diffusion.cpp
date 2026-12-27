#pragma once

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

// Shared plumbing of the lip-sync pipeline on ggml: one device, weight files, host-written
// tensors and scheduled graphs.
//
// Layouts (ggml ne order, lowest first): pictures and feature maps are [W, H, C, N], which is
// the memory order of a (N, C, H, W) array.

namespace lsg {

    double now_ms();

    struct Device {
        ggml_backend_t backend = nullptr;
        ggml_backend_t cpu     = nullptr;
        int kernels            = 0;      // custom kernels registered for the device
        bool fused             = false;  // the device runs bias, skip and ReLU after a convolution as one pass

        bool open(const std::string& name);
        void close();
        void sync() const { ggml_backend_synchronize(backend); }
    };

    struct Weights {
        gguf_context* gguf           = nullptr;
        ggml_context* meta           = nullptr;
        ggml_backend_buffer_t buffer = nullptr;
        std::map<std::string, ggml_tensor*> tensors;

        bool load(const std::string& path, ggml_backend_t backend);
        ggml_tensor* get(const std::string& name) const;
        bool has(const std::string& name) const { return tensors.count(name) != 0; }
        std::string text(const char* key) const;
        size_t bytes() const { return buffer ? ggml_backend_buffer_get_size(buffer) : 0; }
        void free();
    };

    // Tensors the host writes, or constants derived at load time, kept on the device.
    struct Inputs {
        ggml_context* ctx            = nullptr;
        ggml_backend_buffer_t buffer = nullptr;

        void begin(int count);
        ggml_tensor* add(const char* name, ggml_type type, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1, int64_t ne3 = 1);
        bool alloc(ggml_backend_t backend, bool constants = false);
        void free();
    };

    struct Graph {
        ggml_context* ctx          = nullptr;
        ggml_cgraph* gf            = nullptr;
        ggml_backend_sched_t sched = nullptr;
        int size                   = 0;

        void begin(int nodes);
        bool finish(const Device& dev, const std::vector<ggml_tensor*>& outputs, const char* what);
        bool compute(const Device& dev);
        void free();
    };

    std::vector<float> read_f32(ggml_tensor* t);
    void write_f32(ggml_tensor* t, const float* data);

    // What follows a convolution: x [W, H, C, N] + bias [C] (+ skip), then a ReLU if asked. One pass
    // where the device has the kernel for it, the separate ggml operators otherwise.
    ggml_tensor* bias_act(ggml_context* ctx, const Device& dev, ggml_tensor* x, ggml_tensor* bias, ggml_tensor* skip, bool relu);

    // Multi-head attention. q, k, v: [d*heads, L, N] (possibly strided views) -> [d*heads, Lq, N].
    // With exact_sums the products are summed in single precision.
    ggml_tensor* attention(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, int heads, bool flash_attn, bool exact_sums = false);

    // Views of a fused projection [parts*C, L, N]: part i as [C, L, N].
    ggml_tensor* part(ggml_context* ctx, ggml_tensor* t, int64_t C, int i);

    // A tensor of a GGUF file in host memory, widened to single precision.
    struct HostTensor {
        int64_t ne[4] = {1, 1, 1, 1};
        std::vector<float> data;
    };
    bool read_host(const std::string& path, std::map<std::string, HostTensor>& out);

}  // namespace lsg
