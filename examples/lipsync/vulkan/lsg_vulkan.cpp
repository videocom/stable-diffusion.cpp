#include "../lsg_ops.h"
#include "ggml-ext-vulkan.h"

#include <cmath>
#include <cstdio>

#include "lsg_bias_act.h"
#include "lsg_blur.h"
#include "lsg_warp.h"

namespace {

    const ggml_ext_vulkan_api* api(ggml_backend_dev_t device) {
        auto query = reinterpret_cast<ggml_ext_vulkan_api_fn>(
            ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_ext_vulkan_v1"));
        return query ? query() : nullptr;
    }

    bool whole(const ggml_tensor* t) {
        return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
    }

    // Fills info for every binding. The kernels read their inputs while they write, so the output
    // must not share memory with one of them.
    bool buffers(const ggml_ext_vulkan_api* service, ggml_backend_t backend, const ggml_ext_vulkan_binding* b, ggml_ext_vulkan_buffer_info* info, int count, const char* what) {
        for (int k = 0; k < count; ++k) {
            if (!service->buffer_info(backend, b + k, info + k) || info[k].shader_offset % 4 != 0) {
                return false;
            }
        }
        const ggml_ext_vulkan_buffer_info& out = info[count - 1];
        for (int k = 0; k + 1 < count; ++k) {
            if (info[k].storage == out.storage && info[k].offset < out.offset + out.size &&
                out.offset < info[k].offset + info[k].size) {
                fprintf(stderr, "%s: the output shares memory with an input\n", what);
                return false;
            }
        }
        return true;
    }

    struct BiasActParams {
        uint32_t plane, channels, count, relu, skip, off_x, off_b, off_s, off_y;
    };

    bool bias_act_supports(ggml_backend_dev_t, const ggml_tensor* node, void*) {
        return lsg_bias_act_get(node) && whole(node->src[0]) && whole(node->src[1]) && (!node->src[2] || whole(node->src[2])) &&
               whole(node);
    }

    ggml_status bias_act_execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        const auto* service     = api(ggml_backend_get_device(e->backend));
        const ggml_tensor* node = nodes[0];
        const auto* a           = lsg_bias_act_get(node);
        if (!service || !a) {
            return GGML_STATUS_FAILED;
        }
        const ggml_tensor* x    = node->src[0];
        const ggml_tensor* skip = node->src[2];
        // the shader has a fixed set of bindings: without a skip, x stands in and is not read
        ggml_ext_vulkan_binding b[4] = {{x}, {node->src[1]}, {skip ? skip : x}, {node}};
        ggml_ext_vulkan_buffer_info info[4];
        if (!buffers(service, e->backend, b, info, 4, "lsg.bias_act")) {
            return GGML_STATUS_FAILED;
        }
        const BiasActParams p         = {(uint32_t)(x->ne[0] * x->ne[1]), (uint32_t)x->ne[2], (uint32_t)(x->ne[2] * x->ne[3]),
                                         a->relu, skip ? 1u : 0u, info[0].shader_offset / 4,
                                         info[1].shader_offset / 4, info[2].shader_offset / 4, info[3].shader_offset / 4};
        ggml_ext_vulkan_pipeline pipe = {};
        pipe.name                     = "lsg.bias_act";
        pipe.spirv                    = sd_vulkan_shaders::lsg_bias_act;
        pipe.spirv_size               = sizeof(sd_vulkan_shaders::lsg_bias_act);
        pipe.binding_count            = 4;
        pipe.push_constant_size       = sizeof(p);
        const uint32_t groups[3]      = {(p.plane + 127) / 128, p.count, 1};
        return service->dispatch(e->backend, &pipe, b, &p, groups);
    }

    struct BlurParams {
        uint32_t W, H, C, axis, off_x, off_y;
        int32_t radius;
        float falloff, norm;
    };

    bool blur_supports(ggml_backend_dev_t, const ggml_tensor* node, void*) {
        return lsg_blur_get(node) && whole(node->src[0]) && whole(node);
    }

    ggml_status blur_execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        const auto* service     = api(ggml_backend_get_device(e->backend));
        const ggml_tensor* node = nodes[0];
        const auto* a           = lsg_blur_get(node);
        if (!service || !a) {
            return GGML_STATUS_FAILED;
        }
        const ggml_tensor* x         = node->src[0];
        ggml_ext_vulkan_binding b[2] = {{x}, {node}};
        ggml_ext_vulkan_buffer_info info[2];
        if (!buffers(service, e->backend, b, info, 2, "lsg.blur")) {
            return GGML_STATUS_FAILED;
        }
        const float falloff = -1.0f / (2.0f * a->sigma * a->sigma);
        float sum           = 0.0f;
        for (int k = -(int)a->radius; k <= (int)a->radius; ++k) {
            sum += std::exp((float)(k * k) * falloff);
        }
        const BlurParams p            = {(uint32_t)x->ne[0], (uint32_t)x->ne[1], (uint32_t)x->ne[2],
                                         a->axis, info[0].shader_offset / 4, info[1].shader_offset / 4,
                                         (int32_t)a->radius, falloff, 1.0f / sum};
        ggml_ext_vulkan_pipeline pipe = {};
        pipe.name                     = "lsg.blur";
        pipe.spirv                    = sd_vulkan_shaders::lsg_blur;
        pipe.spirv_size               = sizeof(sd_vulkan_shaders::lsg_blur);
        pipe.binding_count            = 2;
        pipe.push_constant_size       = sizeof(p);
        const uint32_t groups[3]      = {(p.W + 7) / 8, (p.H * p.C + 7) / 8, 1};
        return service->dispatch(e->backend, &pipe, b, &p, groups);
    }

    struct WarpParams {
        uint32_t W, H, C, fw, fh, scale, rect_x, rect_y, cubic, conf, off_m, off_f, off_s, off_y;
    };

    bool warp_supports(ggml_backend_dev_t, const ggml_tensor* node, void*) {
        return lsg_warp_get(node) && whole(node->src[0]) && whole(node->src[1]) && whole(node->src[2]) && whole(node);
    }

    ggml_status warp_execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        const auto* service     = api(ggml_backend_get_device(e->backend));
        const ggml_tensor* node = nodes[0];
        const auto* a           = lsg_warp_get(node);
        if (!service || !a) {
            return GGML_STATUS_FAILED;
        }
        const ggml_tensor* maps      = node->src[0];
        const ggml_tensor* flow      = node->src[1];
        ggml_ext_vulkan_binding b[4] = {{maps}, {flow}, {node->src[2]}, {node}};
        ggml_ext_vulkan_buffer_info info[4];
        if (!buffers(service, e->backend, b, info, 4, "lsg.warp")) {
            return GGML_STATUS_FAILED;
        }
        const WarpParams p            = {(uint32_t)maps->ne[0], (uint32_t)maps->ne[1], (uint32_t)maps->ne[2],
                                         (uint32_t)flow->ne[0], (uint32_t)flow->ne[1], a->scale,
                                         a->rect_x, a->rect_y, a->cubic,
                                         a->conf, info[0].shader_offset / 4, info[1].shader_offset / 4,
                                         info[2].shader_offset / 4, info[3].shader_offset / 4};
        ggml_ext_vulkan_pipeline pipe = {};
        pipe.name                     = "lsg.warp";
        pipe.spirv                    = sd_vulkan_shaders::lsg_warp;
        pipe.spirv_size               = sizeof(sd_vulkan_shaders::lsg_warp);
        pipe.binding_count            = 4;
        pipe.push_constant_size       = sizeof(p);
        const uint32_t groups[3]      = {(p.W + 7) / 8, (p.H + 7) / 8, 1};
        return service->dispatch(e->backend, &pipe, b, &p, groups);
    }

}  // namespace

int lsg_register_vulkan_kernels(ggml_backend_dev_t device) {
    if (!api(device)) {
        return 0;
    }
    int n                     = 0;
    ggml_ext_kernel_desc desc = {};
    desc.abi_version          = GGML_EXT_ABI_VERSION;
    desc.op                   = GGML_OP_CUSTOM;
    desc.priority             = 100;

    desc.name      = "lsg.bias_act.vulkan";
    desc.custom_op = lsg_op_bias_act();
    desc.supports  = bias_act_supports;
    desc.execute   = bias_act_execute;
    n += ggml_ext_register_kernel(device, &desc) ? 1 : 0;

    desc.name      = "lsg.blur.vulkan";
    desc.custom_op = lsg_op_blur();
    desc.supports  = blur_supports;
    desc.execute   = blur_execute;
    n += ggml_ext_register_kernel(device, &desc) ? 1 : 0;

    desc.name      = "lsg.warp.vulkan";
    desc.custom_op = lsg_op_warp();
    desc.supports  = warp_supports;
    desc.execute   = warp_execute;
    n += ggml_ext_register_kernel(device, &desc) ? 1 : 0;
    return n;
}
