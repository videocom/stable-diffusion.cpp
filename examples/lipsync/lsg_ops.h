#pragma once

#include "ggml-backend.h"
#include "ggml-ext.h"
#include "ggml.h"

#include <cstdint>

// Custom graph operators of the lip-sync networks. Kernels are registered per device; an operator
// without a kernel on the target device fails ggml_backend_supports_op.

struct lsg_bias_act_attr {
    uint32_t relu;  // 1: the sum goes through a ReLU
};

// What follows a convolution, in one pass: x [W, H, C, N] plus bias [C] for each channel, plus skip
// (of x's shape, or null), then a ReLU if asked. All f32.
struct ggml_tensor* lsg_bias_act(struct ggml_context* ctx, struct ggml_tensor* x, struct ggml_tensor* bias, struct ggml_tensor* skip, bool relu);
const lsg_bias_act_attr* lsg_bias_act_get(const struct ggml_tensor* node);
ggml_ext_op_t lsg_op_bias_act();
bool lsg_bias_act_supported(ggml_backend_t backend);

struct lsg_blur_attr {
    float sigma;
    uint32_t axis;  // 0: along W, 1: along H
    uint32_t radius;
};

// One pass of a Gaussian blur over x [W, H, C, 1] (f32), the edge repeated.
struct ggml_tensor* lsg_blur_axis(struct ggml_context* ctx, struct ggml_tensor* x, float sigma, int axis);
const lsg_blur_attr* lsg_blur_get(const struct ggml_tensor* node);
ggml_ext_op_t lsg_op_blur();

inline int lsg_blur_radius(float sigma) {
    const int r = (int)(3.0f * sigma + 0.5f);
    return r < 1 ? 1 : r;
}

inline struct ggml_tensor* lsg_blur(struct ggml_context* ctx, struct ggml_tensor* x, float sigma) {
    return lsg_blur_axis(ctx, lsg_blur_axis(ctx, x, sigma, 0), sigma, 1);
}

struct lsg_warp_attr {
    uint32_t scale;   // the maps show the window at 1/scale: 1, 2 or 4
    uint32_t rect_x;  // the corner of the rectangle the field covers, in window pixels
    uint32_t rect_y;
    uint32_t cubic;  // 0: bilinear, weighted by the share. 1: cubic, weighted by the best-share rule
    uint32_t conf;   // 1: one more channel, holding the share
};

// Reads maps [W, H, C, 1] at every cell of the rectangle plus an offset. flow [w, h, 2, 1] is that
// offset at 1/4 of the window in window pixels (channel 0 down, channel 1 right), share [w, h, 1, 1]
// what the result is weighted by; both are enlarged bilinearly to the maps' scale. The result is
// [W, H, C (+1), 1], zero outside the rectangle. All f32. Places beyond the maps read the edge.
struct ggml_tensor* lsg_warp(struct ggml_context* ctx, struct ggml_tensor* maps, struct ggml_tensor* flow, struct ggml_tensor* share, int scale, int rect_x, int rect_y, bool cubic, bool conf);
const lsg_warp_attr* lsg_warp_get(const struct ggml_tensor* node);
ggml_ext_op_t lsg_op_warp();

// Registers every kernel this build has for the device. Returns the number registered.
int lsg_register_kernels(ggml_backend_dev_t device);
