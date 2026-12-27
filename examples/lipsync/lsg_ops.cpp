#include "lsg_ops.h"

#ifdef CS_VULKAN
int lsg_register_vulkan_kernels(ggml_backend_dev_t device);
#endif

static bool plain_f32(const ggml_tensor* t) {
    return t->type == GGML_TYPE_F32 && t->ne[3] == 1;
}

static bool bias_act_infer(ggml_tensor* const* in, int n, const void*, ggml_ext_tensor_desc* out) {
    if ((n != 2 && n != 3) || in[0]->type != GGML_TYPE_F32 || in[1]->type != GGML_TYPE_F32 ||
        ggml_nelements(in[1]) != in[0]->ne[2]) {
        return false;
    }
    if (n == 3 && (in[2]->type != GGML_TYPE_F32 || !ggml_are_same_shape(in[0], in[2]))) {
        return false;
    }
    out->type = GGML_TYPE_F32;
    for (int i = 0; i < 4; ++i) {
        out->ne[i] = in[0]->ne[i];
    }
    return true;
}

ggml_ext_op_t lsg_op_bias_act() {
    static ggml_ext_op_t op = [] {
        ggml_ext_op_desc desc = {};
        desc.abi_version      = GGML_EXT_ABI_VERSION;
        desc.name             = "lsg.bias_act";
        desc.attributes_size  = sizeof(lsg_bias_act_attr);
        desc.infer            = bias_act_infer;
        return ggml_ext_register_op(&desc);
    }();
    return op;
}

const lsg_bias_act_attr* lsg_bias_act_get(const ggml_tensor* node) {
    if (ggml_ext_op_get(node) != lsg_op_bias_act()) {
        return nullptr;
    }
    return static_cast<const lsg_bias_act_attr*>(ggml_ext_op_attributes(node));
}

ggml_tensor* lsg_bias_act(ggml_context* ctx, ggml_tensor* x, ggml_tensor* bias, ggml_tensor* skip, bool relu) {
    lsg_bias_act_attr a = {};
    a.relu              = relu ? 1u : 0u;
    ggml_tensor* in[3]  = {x, bias, skip};
    ggml_tensor* t      = ggml_ext_op_create(ctx, lsg_op_bias_act(), in, skip ? 3 : 2, &a);
    GGML_ASSERT(t && "lsg_bias_act: invalid operands");
    return t;
}

bool lsg_bias_act_supported(ggml_backend_t backend) {
    ggml_init_params ip = {ggml_tensor_overhead() * 8 + 4096, nullptr, true};
    ggml_context* ctx   = ggml_init(ip);
    ggml_tensor* x      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, 4, 2, 1);
    ggml_tensor* bias   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
    const bool ok       = ggml_backend_supports_op(backend, lsg_bias_act(ctx, x, bias, nullptr, true));
    ggml_free(ctx);
    return ok;
}

static bool blur_infer(ggml_tensor* const* in, int n, const void* attributes, ggml_ext_tensor_desc* out) {
    const auto* a = static_cast<const lsg_blur_attr*>(attributes);
    if (n != 1 || !plain_f32(in[0]) || a->axis > 1 || !(a->sigma > 0.0f) || a->radius < 1) {
        return false;
    }
    out->type = GGML_TYPE_F32;
    for (int i = 0; i < 4; ++i) {
        out->ne[i] = in[0]->ne[i];
    }
    return true;
}

ggml_ext_op_t lsg_op_blur() {
    static ggml_ext_op_t op = [] {
        ggml_ext_op_desc desc = {};
        desc.abi_version      = GGML_EXT_ABI_VERSION;
        desc.name             = "lsg.blur";
        desc.attributes_size  = sizeof(lsg_blur_attr);
        desc.infer            = blur_infer;
        return ggml_ext_register_op(&desc);
    }();
    return op;
}

const lsg_blur_attr* lsg_blur_get(const ggml_tensor* node) {
    if (ggml_ext_op_get(node) != lsg_op_blur()) {
        return nullptr;
    }
    return static_cast<const lsg_blur_attr*>(ggml_ext_op_attributes(node));
}

ggml_tensor* lsg_blur_axis(ggml_context* ctx, ggml_tensor* x, float sigma, int axis) {
    lsg_blur_attr a = {};
    a.sigma         = sigma;
    a.axis          = (uint32_t)axis;
    a.radius        = (uint32_t)lsg_blur_radius(sigma);
    ggml_tensor* t  = ggml_ext_op_create(ctx, lsg_op_blur(), &x, 1, &a);
    GGML_ASSERT(t && "lsg_blur: invalid operands");
    return t;
}

static bool warp_infer(ggml_tensor* const* in, int n, const void* attributes, ggml_ext_tensor_desc* out) {
    const auto* a = static_cast<const lsg_warp_attr*>(attributes);
    if (n != 3 || !plain_f32(in[0]) || !plain_f32(in[1]) || !plain_f32(in[2])) {
        return false;
    }
    const ggml_tensor* maps  = in[0];
    const ggml_tensor* flow  = in[1];
    const ggml_tensor* share = in[2];
    if ((a->scale != 1 && a->scale != 2 && a->scale != 4) || flow->ne[2] != 2 || share->ne[2] != 1 ||
        flow->ne[0] != share->ne[0] || flow->ne[1] != share->ne[1] || a->rect_x % 4 || a->rect_y % 4) {
        return false;
    }
    if (a->rect_x + 4 * flow->ne[0] > maps->ne[0] * a->scale || a->rect_y + 4 * flow->ne[1] > maps->ne[1] * a->scale) {
        return false;
    }
    out->type  = GGML_TYPE_F32;
    out->ne[0] = maps->ne[0];
    out->ne[1] = maps->ne[1];
    out->ne[2] = maps->ne[2] + (a->conf ? 1 : 0);
    out->ne[3] = 1;
    return true;
}

ggml_ext_op_t lsg_op_warp() {
    static ggml_ext_op_t op = [] {
        ggml_ext_op_desc desc = {};
        desc.abi_version      = GGML_EXT_ABI_VERSION;
        desc.name             = "lsg.warp";
        desc.attributes_size  = sizeof(lsg_warp_attr);
        desc.infer            = warp_infer;
        return ggml_ext_register_op(&desc);
    }();
    return op;
}

const lsg_warp_attr* lsg_warp_get(const ggml_tensor* node) {
    if (ggml_ext_op_get(node) != lsg_op_warp()) {
        return nullptr;
    }
    return static_cast<const lsg_warp_attr*>(ggml_ext_op_attributes(node));
}

ggml_tensor* lsg_warp(ggml_context* ctx, ggml_tensor* maps, ggml_tensor* flow, ggml_tensor* share, int scale, int rect_x, int rect_y, bool cubic, bool conf) {
    lsg_warp_attr a    = {};
    a.scale            = (uint32_t)scale;
    a.rect_x           = (uint32_t)rect_x;
    a.rect_y           = (uint32_t)rect_y;
    a.cubic            = cubic ? 1u : 0u;
    a.conf             = conf ? 1u : 0u;
    ggml_tensor* in[3] = {maps, flow, share};
    ggml_tensor* t     = ggml_ext_op_create(ctx, lsg_op_warp(), in, 3, &a);
    GGML_ASSERT(t && "lsg_warp: invalid operands");
    return t;
}

int lsg_register_kernels(ggml_backend_dev_t device) {
    int n = 0;
#ifdef CS_VULKAN
    n += lsg_register_vulkan_kernels(device);
#endif
    (void)device;
    return n;
}
