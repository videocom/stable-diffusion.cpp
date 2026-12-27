#pragma once

#include "ggml-backend.h"
#include "ggml-ext.h"
#include "ggml.h"

#include <cstdint>

// Custom graph operators for the ComplexSync UNet. Kernels are registered per device;
// an operator without a kernel on the target device fails ggml_backend_supports_op.

enum cs_linear_flags : uint32_t {
    CS_LINEAR_BIAS     = 1u,
    CS_LINEAR_RESIDUAL = 2u,
    CS_LINEAR_GEGLU    = 4u,
};

struct cs_linear_attr {
    uint32_t flags;
    uint32_t out_type;  // ggml_type; must equal the residual type when there is one
    float alpha;        // scales (x W^T + b) before the residual is added
};

// Inputs, in order: x [K, M1, M2, M3] (rows at one uniform stride), w [K, Nw] fp16,
// optional bias [Nw] f32, optional residual [N, M1, M2, M3] of the output type.
// N = Nw, or Nw / 2 with GEGLU (value rows first, gate rows second).
struct ggml_tensor* cs_linear(struct ggml_context* ctx, struct ggml_tensor* x, struct ggml_tensor* w,
                              struct ggml_tensor* bias, struct ggml_tensor* residual, bool geglu,
                              enum ggml_type out_type, float alpha = 1.0f);

const cs_linear_attr* cs_linear_get(const struct ggml_tensor* node);
ggml_ext_op_t cs_op_linear();

struct cs_layer_norm_attr {
    float eps;
    uint32_t out_type;  // ggml_type: F32 or F16
};

// LayerNorm without affine over the first dim of x [C, M1, M2, M3] (f32 or f16).
struct ggml_tensor* cs_layer_norm(struct ggml_context* ctx, struct ggml_tensor* x, float eps, enum ggml_type out_type);

const cs_layer_norm_attr* cs_layer_norm_get(const struct ggml_tensor* node);
ggml_ext_op_t cs_op_layer_norm();

enum cs_group_norm_flags : uint32_t {
    CS_GN_SILU      = 1u,
    CS_GN_PER_FRAME = 2u,  // statistics per frame instead of over all frames
    CS_GN_AFFINE    = 4u,
    CS_GN_IN_BIAS   = 8u,
    CS_GN_MIX       = 16u,  // frame f takes the statistics of the frames j weighted by mix[f][j]
};

struct cs_group_norm_attr {
    float eps;
    uint32_t groups;
    uint32_t flags;
};

// GroupNorm over x [W, H, C, F] (f32) with an optional SiLU. Inputs, in order: x, optional gamma and
// beta [C], optional in_bias [C]: a per-channel constant added to x before the norm (a conv bias),
// optional mix [F, F] (f32, rows sum to 1): row f weighs the frames whose statistics frame f takes.
struct ggml_tensor* cs_group_norm(struct ggml_context* ctx, struct ggml_tensor* x, struct ggml_tensor* gamma,
                                  struct ggml_tensor* beta, struct ggml_tensor* in_bias, int groups, float eps,
                                  bool silu, bool per_frame, struct ggml_tensor* mix = nullptr);

const cs_group_norm_attr* cs_group_norm_get(const struct ggml_tensor* node);
ggml_ext_op_t cs_op_group_norm();

// a + b + bias[c] for a, b [W, H, C, F] (f32) and bias [C].
struct ggml_tensor* cs_add_bias(struct ggml_context* ctx, struct ggml_tensor* a, struct ggml_tensor* b,
                                struct ggml_tensor* bias);
ggml_ext_op_t cs_op_add_bias();

struct cs_seq_attn_attr {
    uint32_t heads;
    uint32_t out_type;  // ggml_type: F32 or F16
};

// Self-attention over the L tokens of each sequence from a fused projection qkv [3C, L, B] (f32 or f16,
// q then k then v, heads contiguous) to [C, L, B]. Scores are scaled by 1 / sqrt(C / heads).
struct ggml_tensor* cs_seq_attn(struct ggml_context* ctx, struct ggml_tensor* qkv, int heads, enum ggml_type out_type);

const cs_seq_attn_attr* cs_seq_attn_get(const struct ggml_tensor* node);
ggml_ext_op_t cs_op_seq_attn();

// Rows of t as one matrix: true if dims 1..3 collapse into a single row stride.
bool cs_uniform_rows(const struct ggml_tensor* t, int64_t* rows, size_t* row_stride);

// Kernel tuning knobs (0 = automatic).
struct cs_config {
    bool acc_f16 = false;  // fp16 accumulation in the GEMMs
    bool staged  = true;   // Vulkan: shared-memory staged GEMM when accumulating in fp16
    int wg = 0, bm = 0, bn = 0, bk = 0;
    int wm = 0, wn = 0, out_rows = 0;  // staged GEMM only
};
cs_config& cs_cfg();

// Registers every kernel this build has for the device. Returns the number registered.
int cs_register_kernels(ggml_backend_dev_t device);
