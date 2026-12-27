#include "cs_ops.h"

#include <cstring>

#ifdef CS_VULKAN
int cs_register_vulkan_kernels(ggml_backend_dev_t device);
#endif
#ifdef CS_CUDA
int cs_register_cuda_kernels(ggml_backend_dev_t device);
#endif

cs_config& cs_cfg() {
    static cs_config c;
    return c;
}

bool cs_uniform_rows(const ggml_tensor* t, int64_t* rows, size_t* row_stride) {
    if (t->nb[0] != ggml_type_size(t->type)) {
        return false;
    }
    const size_t s = t->ne[1] > 1 ? t->nb[1] : (size_t)t->ne[0] * t->nb[0];
    if ((t->ne[2] > 1 && t->nb[2] != s * t->ne[1]) || (t->ne[3] > 1 && t->nb[3] != s * t->ne[1] * t->ne[2])) {
        return false;
    }
    *rows       = t->ne[1] * t->ne[2] * t->ne[3];
    *row_stride = s;
    return true;
}

static bool linear_infer(ggml_tensor* const* in, int n, const void* attributes, ggml_ext_tensor_desc* out) {
    const auto* a = static_cast<const cs_linear_attr*>(attributes);
    const int expected = 2 + ((a->flags & CS_LINEAR_BIAS) ? 1 : 0) + ((a->flags & CS_LINEAR_RESIDUAL) ? 1 : 0);
    if (n != expected) {
        return false;
    }
    const ggml_tensor* x = in[0];
    const ggml_tensor* w = in[1];
    if (w->ne[0] != x->ne[0] || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    const int64_t N = (a->flags & CS_LINEAR_GEGLU) ? w->ne[1] / 2 : w->ne[1];
    out->type  = (ggml_type)a->out_type;
    if (out->type != GGML_TYPE_F32 && out->type != GGML_TYPE_F16) {
        return false;
    }
    out->ne[0] = N;
    out->ne[1] = x->ne[1];
    out->ne[2] = x->ne[2];
    out->ne[3] = x->ne[3];
    if (a->flags & CS_LINEAR_RESIDUAL) {
        if (in[n - 1]->type != out->type) {
            return false;
        }
        for (int i = 0; i < 4; ++i) {
            if (in[n - 1]->ne[i] != out->ne[i]) {
                return false;
            }
        }
    }
    return true;
}

ggml_ext_op_t cs_op_linear() {
    static ggml_ext_op_t op = [] {
        ggml_ext_op_desc desc = {};
        desc.abi_version      = GGML_EXT_ABI_VERSION;
        desc.name             = "cs.linear";
        desc.attributes_size  = sizeof(cs_linear_attr);
        desc.infer            = linear_infer;
        return ggml_ext_register_op(&desc);
    }();
    return op;
}

const cs_linear_attr* cs_linear_get(const ggml_tensor* node) {
    if (ggml_ext_op_get(node) != cs_op_linear()) {
        return nullptr;
    }
    return static_cast<const cs_linear_attr*>(ggml_ext_op_attributes(node));
}

ggml_tensor* cs_linear(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, ggml_tensor* bias, ggml_tensor* residual,
                       bool geglu, ggml_type out_type, float alpha) {
    cs_linear_attr a = {};
    a.alpha          = alpha;
    a.out_type       = (uint32_t)out_type;
    ggml_tensor* in[4];
    int n   = 0;
    in[n++] = x;
    in[n++] = w;
    if (bias) {
        a.flags |= CS_LINEAR_BIAS;
        in[n++] = bias;
    }
    if (residual) {
        a.flags |= CS_LINEAR_RESIDUAL;
        in[n++] = residual;
    }
    if (geglu) {
        a.flags |= CS_LINEAR_GEGLU;
    }
    ggml_tensor* t = ggml_ext_op_create(ctx, cs_op_linear(), in, n, &a);
    GGML_ASSERT(t && "cs_linear: invalid operands");
    return t;
}

static bool layer_norm_infer(ggml_tensor* const* in, int n, const void* attributes, ggml_ext_tensor_desc* out) {
    const auto* a = static_cast<const cs_layer_norm_attr*>(attributes);
    if (n != 1 || (a->out_type != GGML_TYPE_F32 && a->out_type != GGML_TYPE_F16)) {
        return false;
    }
    out->type = (ggml_type)a->out_type;
    for (int i = 0; i < 4; ++i) {
        out->ne[i] = in[0]->ne[i];
    }
    return true;
}

ggml_ext_op_t cs_op_layer_norm() {
    static ggml_ext_op_t op = [] {
        ggml_ext_op_desc desc = {};
        desc.abi_version      = GGML_EXT_ABI_VERSION;
        desc.name             = "cs.layer_norm";
        desc.attributes_size  = sizeof(cs_layer_norm_attr);
        desc.infer            = layer_norm_infer;
        return ggml_ext_register_op(&desc);
    }();
    return op;
}

const cs_layer_norm_attr* cs_layer_norm_get(const ggml_tensor* node) {
    if (ggml_ext_op_get(node) != cs_op_layer_norm()) {
        return nullptr;
    }
    return static_cast<const cs_layer_norm_attr*>(ggml_ext_op_attributes(node));
}

ggml_tensor* cs_layer_norm(ggml_context* ctx, ggml_tensor* x, float eps, ggml_type out_type) {
    cs_layer_norm_attr a = {};
    a.eps                = eps;
    a.out_type           = (uint32_t)out_type;
    ggml_tensor* t       = ggml_ext_op_create(ctx, cs_op_layer_norm(), &x, 1, &a);
    GGML_ASSERT(t && "cs_layer_norm: invalid operands");
    return t;
}

static bool channel_vector(const ggml_tensor* t, int64_t C) {
    return t->type == GGML_TYPE_F32 && t->ne[0] == C && ggml_nelements(t) == C;
}

static bool group_norm_infer(ggml_tensor* const* in, int n, const void* attributes, ggml_ext_tensor_desc* out) {
    const auto* a = static_cast<const cs_group_norm_attr*>(attributes);
    const int vectors  = ((a->flags & CS_GN_AFFINE) ? 2 : 0) + ((a->flags & CS_GN_IN_BIAS) ? 1 : 0);
    const int expected = 1 + vectors + ((a->flags & CS_GN_MIX) ? 1 : 0);
    const ggml_tensor* x = in[0];
    if (n != expected || x->type != GGML_TYPE_F32 || a->groups == 0 || x->ne[2] % a->groups != 0) {
        return false;
    }
    for (int i = 1; i <= vectors; ++i) {
        if (!channel_vector(in[i], x->ne[2])) {
            return false;
        }
    }
    if (a->flags & CS_GN_MIX) {
        const ggml_tensor* mix = in[n - 1];
        if ((a->flags & CS_GN_PER_FRAME) || mix->type != GGML_TYPE_F32 || mix->ne[0] != x->ne[3] || mix->ne[1] != x->ne[3] ||
            ggml_nelements(mix) != x->ne[3] * x->ne[3] || !ggml_is_contiguous(mix)) {
            return false;
        }
    }
    out->type = GGML_TYPE_F32;
    for (int i = 0; i < 4; ++i) {
        out->ne[i] = x->ne[i];
    }
    return true;
}

ggml_ext_op_t cs_op_group_norm() {
    static ggml_ext_op_t op = [] {
        ggml_ext_op_desc desc = {};
        desc.abi_version      = GGML_EXT_ABI_VERSION;
        desc.name             = "cs.group_norm";
        desc.attributes_size  = sizeof(cs_group_norm_attr);
        desc.infer            = group_norm_infer;
        return ggml_ext_register_op(&desc);
    }();
    return op;
}

const cs_group_norm_attr* cs_group_norm_get(const ggml_tensor* node) {
    if (ggml_ext_op_get(node) != cs_op_group_norm()) {
        return nullptr;
    }
    return static_cast<const cs_group_norm_attr*>(ggml_ext_op_attributes(node));
}

ggml_tensor* cs_group_norm(ggml_context* ctx, ggml_tensor* x, ggml_tensor* gamma, ggml_tensor* beta, ggml_tensor* in_bias,
                           int groups, float eps, bool silu, bool per_frame, ggml_tensor* mix) {
    cs_group_norm_attr a = {};
    a.eps                = eps;
    a.groups             = (uint32_t)groups;
    a.flags              = (silu ? CS_GN_SILU : 0u) | (per_frame ? CS_GN_PER_FRAME : 0u);
    ggml_tensor* in[5];
    int n   = 0;
    in[n++] = x;
    if (gamma && beta) {
        a.flags |= CS_GN_AFFINE;
        in[n++] = gamma;
        in[n++] = beta;
    }
    if (in_bias) {
        a.flags |= CS_GN_IN_BIAS;
        in[n++] = in_bias;
    }
    if (mix) {
        a.flags |= CS_GN_MIX;
        in[n++] = mix;
    }
    ggml_tensor* t = ggml_ext_op_create(ctx, cs_op_group_norm(), in, n, &a);
    GGML_ASSERT(t && "cs_group_norm: invalid operands");
    return t;
}

static bool add_bias_infer(ggml_tensor* const* in, int n, const void*, ggml_ext_tensor_desc* out) {
    if (n != 3 || in[0]->type != GGML_TYPE_F32 || in[1]->type != GGML_TYPE_F32 || !ggml_are_same_shape(in[0], in[1]) ||
        !channel_vector(in[2], in[0]->ne[2])) {
        return false;
    }
    out->type = GGML_TYPE_F32;
    for (int i = 0; i < 4; ++i) {
        out->ne[i] = in[0]->ne[i];
    }
    return true;
}

ggml_ext_op_t cs_op_add_bias() {
    static ggml_ext_op_t op = [] {
        ggml_ext_op_desc desc = {};
        desc.abi_version      = GGML_EXT_ABI_VERSION;
        desc.name             = "cs.add_bias";
        desc.infer            = add_bias_infer;
        return ggml_ext_register_op(&desc);
    }();
    return op;
}

ggml_tensor* cs_add_bias(ggml_context* ctx, ggml_tensor* a, ggml_tensor* b, ggml_tensor* bias) {
    ggml_tensor* in[3] = {a, b, bias};
    ggml_tensor* t     = ggml_ext_op_create(ctx, cs_op_add_bias(), in, 3, nullptr);
    GGML_ASSERT(t && "cs_add_bias: invalid operands");
    return t;
}

static bool seq_attn_infer(ggml_tensor* const* in, int n, const void* attributes, ggml_ext_tensor_desc* out) {
    const auto* a = static_cast<const cs_seq_attn_attr*>(attributes);
    if (n != 1 || a->heads == 0 || in[0]->ne[0] % (3 * a->heads) != 0 || in[0]->ne[3] != 1 ||
        (a->out_type != GGML_TYPE_F32 && a->out_type != GGML_TYPE_F16)) {
        return false;
    }
    out->type  = (ggml_type)a->out_type;
    out->ne[0] = in[0]->ne[0] / 3;
    out->ne[1] = in[0]->ne[1];
    out->ne[2] = in[0]->ne[2];
    out->ne[3] = 1;
    return true;
}

ggml_ext_op_t cs_op_seq_attn() {
    static ggml_ext_op_t op = [] {
        ggml_ext_op_desc desc = {};
        desc.abi_version      = GGML_EXT_ABI_VERSION;
        desc.name             = "cs.seq_attn";
        desc.attributes_size  = sizeof(cs_seq_attn_attr);
        desc.infer            = seq_attn_infer;
        return ggml_ext_register_op(&desc);
    }();
    return op;
}

const cs_seq_attn_attr* cs_seq_attn_get(const ggml_tensor* node) {
    if (ggml_ext_op_get(node) != cs_op_seq_attn()) {
        return nullptr;
    }
    return static_cast<const cs_seq_attn_attr*>(ggml_ext_op_attributes(node));
}

ggml_tensor* cs_seq_attn(ggml_context* ctx, ggml_tensor* qkv, int heads, ggml_type out_type) {
    cs_seq_attn_attr a = {};
    a.heads            = (uint32_t)heads;
    a.out_type         = (uint32_t)out_type;
    ggml_tensor* t     = ggml_ext_op_create(ctx, cs_op_seq_attn(), &qkv, 1, &a);
    GGML_ASSERT(t && "cs_seq_attn: invalid operands");
    return t;
}

int cs_register_kernels(ggml_backend_dev_t device) {
    int n = 0;
#ifdef CS_VULKAN
    n += cs_register_vulkan_kernels(device);
#endif
#ifdef CS_CUDA
    n += cs_register_cuda_kernels(device);
#endif
    (void)device;
    return n;
}
