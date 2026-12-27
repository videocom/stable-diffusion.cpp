#include "../cs_ops.h"
#include "ggml-ext-vulkan.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "cs_gemm_xf_of_af.h"
#include "cs_gemm_xf_of_af_geglu.h"
#include "cs_gemm_xf_of_ah.h"
#include "cs_gemm_xf_of_ah_geglu.h"
#include "cs_gemm_xf_oh_af.h"
#include "cs_gemm_xf_oh_af_geglu.h"
#include "cs_gemm_xf_oh_ah.h"
#include "cs_gemm_xf_oh_ah_geglu.h"
#include "cs_gemm_xh_of_af.h"
#include "cs_gemm_xh_of_af_geglu.h"
#include "cs_gemm_xh_of_ah.h"
#include "cs_gemm_xh_of_ah_geglu.h"
#include "cs_gemm_xh_oh_af.h"
#include "cs_gemm_xh_oh_af_geglu.h"
#include "cs_gemm_xh_oh_ah.h"
#include "cs_gemm_xh_oh_ah_geglu.h"

#include "cs_gemm1_xf_of.h"
#include "cs_gemm1_xf_of_geglu.h"
#include "cs_gemm1_xf_oh.h"
#include "cs_gemm1_xf_oh_geglu.h"
#include "cs_gemm1_xh_of.h"
#include "cs_gemm1_xh_of_geglu.h"
#include "cs_gemm1_xh_oh.h"
#include "cs_gemm1_xh_oh_geglu.h"

#include "cs_layer_norm_xf_of.h"
#include "cs_layer_norm_xf_oh.h"
#include "cs_layer_norm_xh_of.h"
#include "cs_layer_norm_xh_oh.h"

#include "cs_add_bias.h"
#include "cs_seq_attn_xf_of.h"
#include "cs_seq_attn_xf_oh.h"
#include "cs_seq_attn_xh_of.h"
#include "cs_seq_attn_xh_oh.h"
#include "cs_gn_apply.h"
#include "cs_gn_finalize.h"
#include "cs_gn_stats.h"

namespace {

struct GemmParams {
    uint32_t M, N, K;
    uint32_t lda, ldw, ldr, ldd;
    uint32_t off_x, off_w, off_b, off_r, off_d;
    uint32_t flags;
    float alpha;
    uint32_t ldb;
    uint32_t bias_period;
};
static_assert(sizeof(GemmParams) == 64, "push constant layout");

struct Shader {
    const uint32_t* spirv;
    size_t size;
};

Shader gemm_shader(bool x_f32, bool out_f16, bool acc_f16, bool geglu) {
#define S(name) Shader{sd_vulkan_shaders::name, sizeof(sd_vulkan_shaders::name)}
    const int idx = (x_f32 ? 8 : 0) | (out_f16 ? 4 : 0) | (acc_f16 ? 2 : 0) | (geglu ? 1 : 0);
    static const Shader table[16] = {
        S(cs_gemm_xh_of_af), S(cs_gemm_xh_of_af_geglu), S(cs_gemm_xh_of_ah), S(cs_gemm_xh_of_ah_geglu),
        S(cs_gemm_xh_oh_af), S(cs_gemm_xh_oh_af_geglu), S(cs_gemm_xh_oh_ah), S(cs_gemm_xh_oh_ah_geglu),
        S(cs_gemm_xf_of_af), S(cs_gemm_xf_of_af_geglu), S(cs_gemm_xf_of_ah), S(cs_gemm_xf_of_ah_geglu),
        S(cs_gemm_xf_oh_af), S(cs_gemm_xf_oh_af_geglu), S(cs_gemm_xf_oh_ah), S(cs_gemm_xf_oh_ah_geglu),
    };
    return table[idx];
}

Shader staged_shader(bool x_f32, bool out_f16, bool geglu) {
    const int idx = (x_f32 ? 4 : 0) | (out_f16 ? 2 : 0) | (geglu ? 1 : 0);
    static const Shader table[8] = {
        S(cs_gemm1_xh_of), S(cs_gemm1_xh_of_geglu), S(cs_gemm1_xh_oh), S(cs_gemm1_xh_oh_geglu),
        S(cs_gemm1_xf_of), S(cs_gemm1_xf_of_geglu), S(cs_gemm1_xf_oh), S(cs_gemm1_xf_oh_geglu),
    };
    return table[idx];
}
#undef S

const ggml_ext_vulkan_api* api(ggml_backend_dev_t device) {
    auto query = reinterpret_cast<ggml_ext_vulkan_api_fn>(
        ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_ext_vulkan_v1"));
    return query ? query() : nullptr;
}

const ggml_ext_vulkan_compute_api* compute_api(ggml_backend_dev_t device) {
    auto query = reinterpret_cast<ggml_ext_vulkan_compute_api_fn>(
        ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_ext_vulkan_compute_v1"));
    return query ? query() : nullptr;
}

// Shared memory available to the staged GEMM, or 0 if the device cannot run it.
uint32_t staged_shared_memory(ggml_backend_dev_t device) {
    const auto* service = api(device);
    const auto* compute = compute_api(device);
    ggml_ext_vulkan_device_info info;
    ggml_ext_vulkan_compute_info cinfo;
    if (!service || !compute || !service->device_info(device, &info) || !compute->properties(device, &cinfo)) {
        return 0;
    }
    if (info.subgroup_size != 32 || !info.subgroup_size_control || !info.full_subgroups) {
        return 0;
    }
    ggml_ext_vulkan_matrix_properties prop;
    for (uint32_t i = 0; compute->matrix_properties(device, i, &prop); ++i) {
        if (!prop.flexible && !prop.workgroup_scope && prop.a == GGML_TYPE_F16 && prop.b == GGML_TYPE_F16 &&
            prop.accumulator == GGML_TYPE_F16 && prop.result == GGML_TYPE_F16 && prop.m == 16 && prop.n == 16 &&
            prop.k == 16) {
            return cinfo.shared_memory;
        }
    }
    return 0;
}

bool has_cm2_f16(ggml_backend_dev_t device) {
    const auto* compute = compute_api(device);
    if (!compute) {
        return false;
    }
    ggml_ext_vulkan_matrix_properties prop;
    for (uint32_t i = 0; compute->matrix_properties(device, i, &prop); ++i) {
        if (prop.flexible && prop.workgroup_scope && prop.a == GGML_TYPE_F16 && prop.b == GGML_TYPE_F16 &&
            prop.accumulator == GGML_TYPE_F32) {
            return true;
        }
    }
    return false;
}

size_t view_offset(const ggml_tensor* t) {
    size_t off = 0;
    while (t->view_src) {
        off += t->view_offs;
        t = t->view_src;
    }
    return off;
}

struct Linear {
    const ggml_tensor* x;
    const ggml_tensor* w;
    const ggml_tensor* bias;
    const ggml_tensor* res;
    const ggml_tensor* out;
    const cs_linear_attr* attr;
    int64_t M;
    size_t lda, ldr;
};

bool describe(const ggml_tensor* node, Linear& l) {
    l.attr = cs_linear_get(node);
    if (!l.attr) {
        return false;
    }
    int i  = 0;
    l.x    = node->src[i++];
    l.w    = node->src[i++];
    l.bias = (l.attr->flags & CS_LINEAR_BIAS) ? node->src[i++] : nullptr;
    l.res  = (l.attr->flags & CS_LINEAR_RESIDUAL) ? node->src[i++] : nullptr;
    l.out  = node;
    size_t sx = 0, sr = 0;
    int64_t rows = 0, rrows = 0;
    if (!cs_uniform_rows(l.x, &rows, &sx)) {
        return false;
    }
    l.M   = rows;
    l.lda = sx / ggml_type_size(l.x->type);
    l.ldr = 0;
    if (l.res) {
        if (!cs_uniform_rows(l.res, &rrows, &sr) || rrows != rows) {
            return false;
        }
        l.ldr = sr / ggml_type_size(l.res->type);
    }
    return true;
}

bool supports(ggml_backend_dev_t device, const ggml_tensor* node, void*) {
    Linear l;
    if (!describe(node, l) || !has_cm2_f16(device)) {
        return false;
    }
    if (l.x->type != GGML_TYPE_F16 && l.x->type != GGML_TYPE_F32) {
        return false;
    }
    if (l.x->type == GGML_TYPE_F32 && (l.lda % 4 != 0 || view_offset(l.x) % 16 != 0)) {
        return false;
    }
    if (l.w->type != GGML_TYPE_F16 || !ggml_is_contiguous(l.w)) {
        return false;
    }
    // bias [Nw] or [Nw, P]: output row r adds bias row r % P.
    if (l.bias && (l.bias->type != GGML_TYPE_F32 || l.bias->ne[0] != l.w->ne[1] || l.bias->ne[2] != 1 ||
                   l.bias->ne[3] != 1 || l.bias->nb[0] != 4 || l.bias->nb[1] % 4 != 0)) {
        return false;
    }
    if (!ggml_is_contiguous(node)) {
        return false;
    }
    return l.M <= 65535ll * 256 && l.w->ne[1] <= 65535ll * 64;
}

struct Tiles {
    uint32_t wg, bm, bn, bk;
};

Tiles pick_tiles(const Linear& l, bool geglu) {
    const cs_config& c = cs_cfg();
    Tiles t            = {256, 128, 128, 32};
    const int64_t N    = l.out->ne[0];
    if (N <= 64) {
        t.bn = 64;
    }
    if (geglu) {
        t.bn = 64;
    }
    if (l.M <= 1024) {
        t.bm = 64;
        t.wg = 128;
    }
    if (c.bm) t.bm = (uint32_t)c.bm;
    if (c.bn) t.bn = (uint32_t)c.bn;
    if (c.bk) t.bk = (uint32_t)c.bk;
    if (c.wg) t.wg = (uint32_t)c.wg;
    return t;
}

struct StagedTiles {
    uint32_t wg, bm, bn, bk, wm, wn, out_rows;
};



uint32_t staged_bytes(const StagedTiles& t) {
    const uint32_t pass = (t.bm + t.bn) * (t.bk + 8) / 4;
    const uint32_t out  = t.out_rows * (t.bn + 8) / 4;
    return 8 * (pass > out ? pass : out);
}

// The staged kernel addresses every buffer in 16-byte packets (4-element packets for bias, residual and
// output), so it needs packet-aligned offsets and strides. Fills q in those units.
bool staged_plan(ggml_backend_dev_t device, const Linear& l, const GemmParams& p, const ggml_ext_vulkan_buffer_info* info,
                 bool geglu, StagedTiles& t, GemmParams& q) {
    const uint32_t shared = staged_shared_memory(device);
    if (!shared) {
        return false;
    }
    const bool x_f32    = l.x->type == GGML_TYPE_F32;
    const uint32_t xp   = x_f32 ? 4 : 8;
    const uint32_t es   = (uint32_t)ggml_type_size(l.out->type);
    const uint32_t ldx  = (uint32_t)l.lda;
    const uint32_t ldb  = l.bias && l.bias->ne[1] > 1 ? (uint32_t)(l.bias->nb[1] / 4) : 0;
    if (p.K % 16 != 0 || p.N % 4 != 0 || ldx % xp != 0 || info[0].shader_offset % 16 != 0 ||
        info[1].shader_offset % 16 != 0 || info[4].shader_offset % (4 * es) != 0 ||
        (l.bias && (info[2].shader_offset % 16 != 0 || ldb % 4 != 0)) ||
        (l.res && (info[3].shader_offset % (4 * es) != 0 || l.ldr % 4 != 0))) {
        return false;
    }

    const cs_config& c = cs_cfg();
    t = {256, 128, 128, p.K % 32 == 0 ? 32u : 16u, 64, 32, 64};
    if (p.M <= 1024) {
        t.bm = 64;
        t.wm = 32;
        t.bn = geglu ? 128 : 64;
        t.wn = geglu ? 32 : 16;
    }
    if (c.wg) t.wg = (uint32_t)c.wg;
    if (c.bm) t.bm = (uint32_t)c.bm;
    if (c.bn) t.bn = (uint32_t)c.bn;
    if (c.bk) t.bk = (uint32_t)c.bk;
    if (c.wm) t.wm = (uint32_t)c.wm;
    if (c.wn) t.wn = (uint32_t)c.wn;
    t.out_rows = c.out_rows ? (uint32_t)c.out_rows : t.bm < 64 ? t.bm : 64;
    const uint32_t ng = (geglu ? t.bn / 2 : t.bn) / 4;
    if (t.bk % 16 != 0 || p.K % t.bk != 0 || t.wm % 16 != 0 || t.wn % 16 != 0 || t.bm % t.wm != 0 ||
        t.bn % t.wn != 0 || (t.bm / t.wm) * (t.bn / t.wn) > t.wg / 32 || t.wg % 32 != 0 || t.wg % ng != 0 ||
        t.out_rows % 16 != 0 || t.bm % t.out_rows != 0 || staged_bytes(t) > shared) {
        return false;
    }

    q             = p;
    q.off_x       = info[0].shader_offset / 16;
    q.lda         = ldx / xp;
    q.off_w       = info[1].shader_offset / 16;
    q.ldw         = p.K / 8;
    q.off_b       = info[2].shader_offset / 16;
    q.ldb         = ldb / 4;
    q.off_r       = info[3].shader_offset / (4 * es);
    q.ldr         = (uint32_t)l.ldr / 4;
    q.off_d       = info[4].shader_offset / (4 * es);
    q.ldd         = p.N / 4;
    return true;
}

ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
    const auto* service = api(ggml_backend_get_device(e->backend));
    Linear l;
    if (!service || !describe(nodes[0], l)) {
        return GGML_STATUS_FAILED;
    }
    // Timing aid: skip the dispatch so a run shows the cost of everything else.
    static const bool skip = getenv("CS_SKIP_LINEAR") != nullptr;
    if (skip) {
        return GGML_STATUS_SUCCESS;
    }
    const bool geglu   = (l.attr->flags & CS_LINEAR_GEGLU) != 0;
    const bool x_f32   = l.x->type == GGML_TYPE_F32;
    const bool out_f16 = l.out->type == GGML_TYPE_F16;
    const bool acc_f16 = cs_cfg().acc_f16;

    ggml_ext_vulkan_binding bindings[5] = {
        {l.x}, {l.w}, {l.bias ? l.bias : l.w}, {l.res ? l.res : l.out}, {l.out},
    };
    ggml_ext_vulkan_buffer_info info[5];
    for (int i = 0; i < 5; ++i) {
        if (!service->buffer_info(e->backend, bindings + i, info + i)) {
            return GGML_STATUS_FAILED;
        }
    }
    for (int i = 0; i < 4; ++i) {
        const bool overlap = info[i].storage == info[4].storage && info[i].offset < info[4].offset + info[4].size &&
                             info[4].offset < info[i].offset + info[i].size;
        if (overlap && !(i == 3 && !l.res)) {
            fprintf(stderr, "cs.linear: output overlaps input %d\n", i);
            return GGML_STATUS_FAILED;
        }
    }

    GemmParams p = {};
    p.M          = (uint32_t)l.M;
    p.N          = (uint32_t)l.out->ne[0];
    p.K          = (uint32_t)l.x->ne[0];
    p.lda        = (uint32_t)l.lda;
    p.ldw        = (uint32_t)l.w->ne[0];
    p.ldr        = (uint32_t)l.ldr;
    p.ldd        = (uint32_t)l.out->ne[0];
    if (x_f32) {
        if (info[0].shader_offset % 16 != 0) {
            fprintf(stderr, "cs.linear: f32 input misaligned (%u)\n", info[0].shader_offset);
            return GGML_STATUS_FAILED;
        }
        p.off_x = info[0].shader_offset / 16;
        p.lda /= 4;
    } else {
        p.off_x = info[0].shader_offset / 2;
    }
    p.off_w = info[1].shader_offset / 2;
    p.off_b = info[2].shader_offset / 4;
    p.off_r = info[3].shader_offset / (uint32_t)ggml_type_size(l.out->type);
    p.off_d = info[4].shader_offset / (uint32_t)ggml_type_size(l.out->type);
    p.flags = l.attr->flags & (CS_LINEAR_BIAS | CS_LINEAR_RESIDUAL);
    p.alpha = l.attr->alpha;
    p.ldb         = l.bias && l.bias->ne[1] > 1 ? (uint32_t)(l.bias->nb[1] / 4) : 0;
    p.bias_period = l.bias ? (uint32_t)l.bias->ne[1] : 1;

    if (acc_f16 && cs_cfg().staged) {
        StagedTiles st;
        GemmParams q;
        if (staged_plan(ggml_backend_get_device(e->backend), l, p, info, geglu, st, q)) {
            static const uint32_t debug   = getenv("CS_GEMM_DEBUG") ? (uint32_t)atoi(getenv("CS_GEMM_DEBUG")) : 0;
            const uint32_t constants[8]   = {st.wg, st.bm, st.bn, st.bk, st.wm, st.wn, st.out_rows, debug};
            const Shader s                = staged_shader(x_f32, out_f16, geglu);
            ggml_ext_vulkan_pipeline pipe = {};
            pipe.name                     = "cs.gemm.staged";
            pipe.spirv                    = s.spirv;
            pipe.spirv_size               = s.size;
            pipe.binding_count            = 5;
            pipe.push_constant_size       = sizeof(q);
            pipe.constants                = constants;
            pipe.constant_count           = 8;
            pipe.required_subgroup_size   = 32;
            pipe.full_subgroups           = true;
            const uint32_t nout           = geglu ? st.bn / 2 : st.bn;
            const uint32_t groups[3]      = {(p.N + nout - 1) / nout, (p.M + st.bm - 1) / st.bm, 1};
            return service->dispatch(e->backend, &pipe, bindings, &q, groups);
        }
    }

    const bool aligned = p.ldw % 8 == 0 && p.off_w % 8 == 0 && (x_f32 || (p.lda % 8 == 0 && p.off_x % 8 == 0));
    const Tiles t                   = pick_tiles(l, geglu);
    const uint32_t constants[5]     = {t.wg, t.bm, t.bn, t.bk, aligned ? 1u : 0u};
    const Shader s                  = gemm_shader(x_f32, out_f16, acc_f16, geglu);
    ggml_ext_vulkan_pipeline pipe   = {};
    pipe.name                       = "cs.gemm.cm2";
    pipe.spirv                      = s.spirv;
    pipe.spirv_size                 = s.size;
    pipe.binding_count              = 5;
    pipe.push_constant_size         = sizeof(p);
    pipe.constants                  = constants;
    pipe.constant_count             = 5;
    const uint32_t groups[3]        = {(p.N + t.bn - 1) / t.bn, (p.M + t.bm - 1) / t.bm, 1};
    return service->dispatch(e->backend, &pipe, bindings, &p, groups);
}

struct NormParams {
    uint32_t M, C4, ldx, ldy, off_x, off_y;
    float eps, inv_c;
};

// Subgroup size the row kernels run with, or 0 if the device lacks what they need.
uint32_t row_subgroup(ggml_backend_dev_t device) {
    const auto* service = api(device);
    const auto* compute = compute_api(device);
    ggml_ext_vulkan_device_info info;
    ggml_ext_vulkan_compute_info cinfo;
    if (!service || !compute || !service->device_info(device, &info) || !compute->properties(device, &cinfo)) {
        return 0;
    }
    if (!info.float16 || !info.subgroup_size_control || !info.full_subgroups || !cinfo.subgroup_arithmetic) {
        return 0;
    }
    return info.subgroup_size;
}

bool float_type(ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16;
}

bool norm_supports(ggml_backend_dev_t device, const ggml_tensor* node, void*) {
    const cs_layer_norm_attr* a = cs_layer_norm_get(node);
    if (!a || !row_subgroup(device)) {
        return false;
    }
    const ggml_tensor* x = node->src[0];
    int64_t rows = 0;
    size_t stride = 0;
    if (!float_type(x->type) || !float_type(node->type) || !cs_uniform_rows(x, &rows, &stride)) {
        return false;
    }
    return x->ne[0] % 4 == 0 && stride % (4 * ggml_type_size(x->type)) == 0 && ggml_is_contiguous(node);
}

ggml_status norm_execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
    ggml_backend_dev_t device = ggml_backend_get_device(e->backend);
    const auto* service       = api(device);
    const ggml_tensor* node   = nodes[0];
    const cs_layer_norm_attr* a = cs_layer_norm_get(node);
    const uint32_t sg         = row_subgroup(device);
    if (!service || !a || !sg) {
        return GGML_STATUS_FAILED;
    }
    const ggml_tensor* x = node->src[0];
    int64_t rows  = 0;
    size_t stride = 0;
    cs_uniform_rows(x, &rows, &stride);
    ggml_ext_vulkan_binding bindings[2] = {{x}, {node}};
    ggml_ext_vulkan_buffer_info info[2];
    for (int i = 0; i < 2; ++i) {
        if (!service->buffer_info(e->backend, bindings + i, info + i)) {
            return GGML_STATUS_FAILED;
        }
    }
    const uint32_t xs = 4 * (uint32_t)ggml_type_size(x->type);
    const uint32_t ys = 4 * (uint32_t)ggml_type_size(node->type);
    const bool overlap = info[0].storage == info[1].storage && info[0].offset < info[1].offset + info[1].size &&
                         info[1].offset < info[0].offset + info[0].size;
    if (overlap || info[0].shader_offset % xs != 0 || info[1].shader_offset % ys != 0) {
        fprintf(stderr, "cs.layer_norm: unsupported buffer layout\n");
        return GGML_STATUS_FAILED;
    }

    NormParams p = {};
    p.M          = (uint32_t)rows;
    p.C4         = (uint32_t)x->ne[0] / 4;
    p.ldx        = (uint32_t)(stride / xs);
    p.ldy        = p.C4;
    p.off_x      = info[0].shader_offset / xs;
    p.off_y      = info[1].shader_offset / ys;
    p.eps        = a->eps;
    p.inv_c      = 1.0f / (float)x->ne[0];

    // Keep enough workgroups to fill the device when there are few tokens.
    const uint32_t wg     = 8 * sg;
    uint32_t tokens       = 8;
    while (tokens > 1 && p.M / (8 * tokens) < 512) {
        tokens /= 2;
    }
    const uint32_t constants[3] = {wg, (p.C4 + sg - 1) / sg, tokens};
#define S(name) Shader{sd_vulkan_shaders::name, sizeof(sd_vulkan_shaders::name)}
    static const Shader table[4] = {S(cs_layer_norm_xf_of), S(cs_layer_norm_xf_oh), S(cs_layer_norm_xh_of),
                                    S(cs_layer_norm_xh_oh)};
#undef S
    const Shader s = table[(x->type == GGML_TYPE_F16 ? 2 : 0) | (node->type == GGML_TYPE_F16 ? 1 : 0)];
    ggml_ext_vulkan_pipeline pipe = {};
    pipe.name                     = "cs.layer_norm";
    pipe.spirv                    = s.spirv;
    pipe.spirv_size               = s.size;
    pipe.binding_count            = 2;
    pipe.push_constant_size       = sizeof(p);
    pipe.constants                = constants;
    pipe.constant_count           = 3;
    pipe.required_subgroup_size   = sg;
    pipe.full_subgroups           = true;
    const uint32_t groups[3]      = {(p.M + 8 * tokens - 1) / (8 * tokens), 1, 1};
    return service->dispatch(e->backend, &pipe, bindings, &p, groups);
}

struct GnStats {
    uint32_t planes, S4, off_x, off_s;
};
struct GnFinal {
    uint32_t C, F, Cg, flags;
    float n, eps;
    uint32_t off_s, off_g, off_b, off_ib, off_ab, off_mx;
};
struct GnApply {
    uint32_t packets, off_x, off_ab, off_y, silu;
};

size_t gn_table_bytes(const ggml_tensor* x) {
    return ((size_t)(x->ne[2] * x->ne[3]) * 8 + 63) / 64 * 64;
}

bool gn_supports(ggml_backend_dev_t device, const ggml_tensor* node, void*) {
    if (!cs_group_norm_get(node) || !row_subgroup(device)) {
        return false;
    }
    const ggml_tensor* x = node->src[0];
    return ggml_is_contiguous(x) && ggml_is_contiguous(node) && (x->ne[0] * x->ne[1]) % 4 == 0;
}

ggml_status gn_prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* workspace, void*) {
    *workspace = 2 * gn_table_bytes(nodes[0]->src[0]);
    return GGML_STATUS_SUCCESS;
}

void gn_destroy(void*, void*) {}

ggml_status gn_execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
    ggml_backend_dev_t device   = ggml_backend_get_device(e->backend);
    const auto* service         = api(device);
    const ggml_tensor* node     = nodes[0];
    const cs_group_norm_attr* a = cs_group_norm_get(node);
    const uint32_t sg           = row_subgroup(device);
    if (!service || !a || !sg || !e->workspace) {
        return GGML_STATUS_FAILED;
    }
    const ggml_tensor* x = node->src[0];
    int i                = 1;
    const ggml_tensor* gamma = (a->flags & CS_GN_AFFINE) ? node->src[i++] : x;
    const ggml_tensor* beta  = (a->flags & CS_GN_AFFINE) ? node->src[i++] : x;
    const ggml_tensor* ib    = (a->flags & CS_GN_IN_BIAS) ? node->src[i++] : x;
    const ggml_tensor* mix   = (a->flags & CS_GN_MIX) ? node->src[i++] : x;
    const size_t table       = gn_table_bytes(x);

    // 0 x, 1 gamma, 2 beta, 3 in_bias, 4 out, 5 plane sums, 6 scale and shift, 7 mix
    ggml_ext_vulkan_binding b[8] = {{x}, {gamma}, {beta}, {ib}, {node}, {nullptr, e->workspace, 0, table},
                                    {nullptr, e->workspace, table, table}, {mix}};
    ggml_ext_vulkan_buffer_info info[8];
    for (int k = 0; k < 8; ++k) {
        if (!service->buffer_info(e->backend, b + k, info + k)) {
            return GGML_STATUS_FAILED;
        }
    }
    const bool overlap = info[0].storage == info[4].storage && info[0].offset != info[4].offset &&
                         info[0].offset < info[4].offset + info[4].size && info[4].offset < info[0].offset + info[0].size;
    if (overlap || info[0].shader_offset % 16 != 0 || info[4].shader_offset % 16 != 0 || info[5].shader_offset % 8 != 0 ||
        info[6].shader_offset % 8 != 0) {
        fprintf(stderr, "cs.group_norm: unsupported buffer layout\n");
        return GGML_STATUS_FAILED;
    }
    const uint32_t C      = (uint32_t)x->ne[2];
    const uint32_t F      = (uint32_t)x->ne[3];
    const uint32_t S4     = (uint32_t)(x->ne[0] * x->ne[1] / 4);
    const uint32_t planes = C * F;
#define S(name) Shader{sd_vulkan_shaders::name, sizeof(sd_vulkan_shaders::name)}
    ggml_ext_vulkan_pipeline pipe = {};
    pipe.required_subgroup_size   = sg;
    pipe.full_subgroups           = true;

    {
        const uint32_t loads   = (S4 + sg - 1) / sg;
        const uint32_t ch      = loads < 8 ? loads : 8;
        uint32_t per_subgroup  = 1024 / S4;
        per_subgroup           = per_subgroup < 1 ? 1 : per_subgroup > 32 ? 32 : per_subgroup;
        const uint32_t constants[4] = {8 * sg, ch, (loads + ch - 1) / ch, per_subgroup};
        const GnStats ps            = {planes, S4, info[0].shader_offset / 16, info[5].shader_offset / 8};
        const Shader s              = S(cs_gn_stats);
        pipe.name                   = "cs.gn.stats";
        pipe.spirv                  = s.spirv;
        pipe.spirv_size             = s.size;
        pipe.binding_count          = 2;
        pipe.push_constant_size     = sizeof(ps);
        pipe.constants              = constants;
        pipe.constant_count         = 4;
        const ggml_ext_vulkan_binding bind[2] = {b[0], b[5]};
        const uint32_t groups[3]              = {(planes + 8 * per_subgroup - 1) / (8 * per_subgroup), 1, 1};
        if (service->dispatch(e->backend, &pipe, bind, &ps, groups) != GGML_STATUS_SUCCESS) {
            return GGML_STATUS_FAILED;
        }
    }
    {
        GnFinal pf = {};
        pf.C       = C;
        pf.F       = F;
        pf.Cg      = C / a->groups;
        pf.flags   = a->flags;
        pf.n       = (float)(x->ne[0] * x->ne[1]);
        pf.eps     = a->eps;
        pf.off_s   = info[5].shader_offset / 8;
        pf.off_g   = info[1].shader_offset / 4;
        pf.off_b   = info[2].shader_offset / 4;
        pf.off_ib  = info[3].shader_offset / 4;
        pf.off_ab  = info[6].shader_offset / 8;
        pf.off_mx  = info[7].shader_offset / 4;
        const Shader s                        = S(cs_gn_finalize);
        ggml_ext_vulkan_pipeline fin          = {};
        fin.name                              = "cs.gn.finalize";
        fin.spirv                             = s.spirv;
        fin.spirv_size                        = s.size;
        fin.binding_count                     = 6;
        fin.push_constant_size                = sizeof(pf);
        const ggml_ext_vulkan_binding bind[6] = {b[5], b[1], b[2], b[3], b[6], b[7]};
        const uint32_t groups[3]              = {(planes + 63) / 64, 1, 1};
        if (service->dispatch(e->backend, &fin, bind, &pf, groups) != GGML_STATUS_SUCCESS) {
            return GGML_STATUS_FAILED;
        }
    }
    const uint32_t constants[3] = {256, 4, S4};
    const GnApply pa            = {planes * S4, info[0].shader_offset / 16, info[6].shader_offset / 8,
                                   info[4].shader_offset / 16, (a->flags & CS_GN_SILU) ? 1u : 0u};
    const Shader s              = S(cs_gn_apply);
#undef S
    ggml_ext_vulkan_pipeline app          = {};
    app.name                              = "cs.gn.apply";
    app.spirv                             = s.spirv;
    app.spirv_size                        = s.size;
    app.binding_count                     = 3;
    app.push_constant_size                = sizeof(pa);
    app.constants                         = constants;
    app.constant_count                    = 3;
    const ggml_ext_vulkan_binding bind[3] = {b[0], b[6], b[4]};
    const uint32_t groups[3]              = {(pa.packets + 1023) / 1024, 1, 1};
    return service->dispatch(e->backend, &app, bind, &pa, groups);
}

struct AddParams {
    uint32_t packets, off_a, off_b, off_bias, off_y;
};

bool add_supports(ggml_backend_dev_t, const ggml_tensor* node, void*) {
    if (ggml_ext_op_get(node) != cs_op_add_bias()) {
        return false;
    }
    const ggml_tensor* a = node->src[0];
    return ggml_is_contiguous(a) && ggml_is_contiguous(node->src[1]) && ggml_is_contiguous(node->src[2]) &&
           ggml_is_contiguous(node) && (a->ne[0] * a->ne[1]) % 4 == 0;
}

ggml_status add_execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
    const auto* service     = api(ggml_backend_get_device(e->backend));
    const ggml_tensor* node = nodes[0];
    if (!service) {
        return GGML_STATUS_FAILED;
    }
    const ggml_tensor* a = node->src[0];
    ggml_ext_vulkan_binding b[4] = {{a}, {node->src[1]}, {node->src[2]}, {node}};
    ggml_ext_vulkan_buffer_info info[4];
    for (int k = 0; k < 4; ++k) {
        if (!service->buffer_info(e->backend, b + k, info + k)) {
            return GGML_STATUS_FAILED;
        }
    }
    // Writing over an operand in place is fine: every packet is read before it is written.
    for (int k = 0; k < 2; ++k) {
        const bool partial = info[k].storage == info[3].storage && info[k].offset != info[3].offset &&
                             info[k].offset < info[3].offset + info[3].size && info[3].offset < info[k].offset + info[k].size;
        if (partial || info[k].shader_offset % 16 != 0) {
            fprintf(stderr, "cs.add_bias: unsupported buffer layout\n");
            return GGML_STATUS_FAILED;
        }
    }
    if (info[3].shader_offset % 16 != 0) {
        return GGML_STATUS_FAILED;
    }
    const uint32_t S4           = (uint32_t)(a->ne[0] * a->ne[1] / 4);
    const uint32_t constants[4] = {256, 4, S4, (uint32_t)a->ne[2]};
    const AddParams p           = {(uint32_t)(ggml_nelements(a) / 4), info[0].shader_offset / 16, info[1].shader_offset / 16,
                                   info[2].shader_offset / 4, info[3].shader_offset / 16};
    ggml_ext_vulkan_pipeline pipe = {};
    pipe.name                     = "cs.add_bias";
    pipe.spirv                    = sd_vulkan_shaders::cs_add_bias;
    pipe.spirv_size               = sizeof(sd_vulkan_shaders::cs_add_bias);
    pipe.binding_count            = 4;
    pipe.push_constant_size       = sizeof(p);
    pipe.constants                = constants;
    pipe.constant_count           = 4;
    const uint32_t groups[3]      = {(p.packets + 1023) / 1024, 1, 1};
    return service->dispatch(e->backend, &pipe, b, &p, groups);
}

struct AttnParams {
    uint32_t C4, ldx, off_x, off_y;
    float scale;
};

// Heads per workgroup: the most whole heads whose q, k, v and scores fit in shared memory. 0 if none do.
uint32_t attn_heads_per_group(ggml_backend_dev_t device, const ggml_tensor* node) {
    const cs_seq_attn_attr* a = cs_seq_attn_get(node);
    const auto* service       = api(device);
    const auto* compute       = compute_api(device);
    ggml_ext_vulkan_device_info info;
    ggml_ext_vulkan_compute_info cinfo;
    if (!a || !service || !compute || !service->device_info(device, &info) || !compute->properties(device, &cinfo) ||
        !info.float16) {
        return 0;
    }
    const ggml_tensor* x = node->src[0];
    const uint64_t L     = (uint64_t)x->ne[1];
    const uint64_t d     = (uint64_t)x->ne[0] / 3 / a->heads;
    if (d % 4 != 0 || L == 0 || L > 32) {
        return 0;
    }
    for (uint32_t hc = a->heads; hc >= 1; --hc) {
        if (a->heads % hc == 0 && 3 * L * hc * d * 2 + hc * L * L * 4 <= cinfo.shared_memory) {
            return hc;
        }
    }
    return 0;
}

bool attn_supports(ggml_backend_dev_t device, const ggml_tensor* node, void*) {
    if (!cs_seq_attn_get(node)) {
        return false;
    }
    const ggml_tensor* x = node->src[0];
    int64_t rows  = 0;
    size_t stride = 0;
    return float_type(x->type) && cs_uniform_rows(x, &rows, &stride) && stride % (4 * ggml_type_size(x->type)) == 0 &&
           ggml_is_contiguous(node) && attn_heads_per_group(device, node) != 0;
}

ggml_status attn_execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
    ggml_backend_dev_t device   = ggml_backend_get_device(e->backend);
    const auto* service         = api(device);
    const ggml_tensor* node     = nodes[0];
    const cs_seq_attn_attr* a   = cs_seq_attn_get(node);
    const uint32_t hc           = attn_heads_per_group(device, node);
    if (!service || !a || !hc) {
        return GGML_STATUS_FAILED;
    }
    const ggml_tensor* x = node->src[0];
    int64_t rows  = 0;
    size_t stride = 0;
    cs_uniform_rows(x, &rows, &stride);
    ggml_ext_vulkan_binding b[2] = {{x}, {node}};
    ggml_ext_vulkan_buffer_info info[2];
    for (int k = 0; k < 2; ++k) {
        if (!service->buffer_info(e->backend, b + k, info + k)) {
            return GGML_STATUS_FAILED;
        }
    }
    const uint32_t xs  = 4 * (uint32_t)ggml_type_size(x->type);
    const uint32_t ys  = 4 * (uint32_t)ggml_type_size(node->type);
    const bool overlap = info[0].storage == info[1].storage && info[0].offset < info[1].offset + info[1].size &&
                         info[1].offset < info[0].offset + info[0].size;
    if (overlap || info[0].shader_offset % xs != 0 || info[1].shader_offset % ys != 0) {
        fprintf(stderr, "cs.seq_attn: unsupported buffer layout\n");
        return GGML_STATUS_FAILED;
    }
    const uint32_t C = (uint32_t)node->ne[0];
    const uint32_t d = C / a->heads;
    const uint32_t L = (uint32_t)x->ne[1];
    const AttnParams p = {C / 4, (uint32_t)(stride / xs), info[0].shader_offset / xs, info[1].shader_offset / ys,
                          1.0f / sqrtf((float)d)};
    const uint32_t constants[4] = {256, L, d / 4, hc};
#define S(name) Shader{sd_vulkan_shaders::name, sizeof(sd_vulkan_shaders::name)}
    static const Shader table[4] = {S(cs_seq_attn_xf_of), S(cs_seq_attn_xf_oh), S(cs_seq_attn_xh_of), S(cs_seq_attn_xh_oh)};
#undef S
    const Shader s = table[(x->type == GGML_TYPE_F16 ? 2 : 0) | (node->type == GGML_TYPE_F16 ? 1 : 0)];
    ggml_ext_vulkan_pipeline pipe = {};
    pipe.name                     = "cs.seq_attn";
    pipe.spirv                    = s.spirv;
    pipe.spirv_size               = s.size;
    pipe.binding_count            = 2;
    pipe.push_constant_size       = sizeof(p);
    pipe.constants                = constants;
    pipe.constant_count           = 4;
    const uint32_t groups[3]      = {a->heads / hc, (uint32_t)x->ne[2], 1};
    return service->dispatch(e->backend, &pipe, b, &p, groups);
}

}  // namespace

int cs_register_vulkan_kernels(ggml_backend_dev_t device) {
    if (!api(device)) {
        return 0;
    }
    int n = 0;
    ggml_ext_kernel_desc desc = {};
    desc.abi_version          = GGML_EXT_ABI_VERSION;
    desc.name                 = "cs.linear.vulkan.cm2";
    desc.op                   = GGML_OP_CUSTOM;
    desc.custom_op            = cs_op_linear();
    desc.priority             = 100;
    desc.supports             = supports;
    desc.execute              = execute;
    n += ggml_ext_register_kernel(device, &desc) ? 1 : 0;

    desc.name      = "cs.layer_norm.vulkan";
    desc.custom_op = cs_op_layer_norm();
    desc.supports  = norm_supports;
    desc.execute   = norm_execute;
    n += ggml_ext_register_kernel(device, &desc) ? 1 : 0;

    desc.name      = "cs.group_norm.vulkan";
    desc.custom_op = cs_op_group_norm();
    desc.supports  = gn_supports;
    desc.prepare   = gn_prepare;
    desc.destroy   = gn_destroy;
    desc.execute   = gn_execute;
    n += ggml_ext_register_kernel(device, &desc) ? 1 : 0;

    desc.name      = "cs.seq_attn.vulkan";
    desc.custom_op = cs_op_seq_attn();
    desc.supports  = attn_supports;
    desc.prepare   = nullptr;
    desc.destroy   = nullptr;
    desc.execute   = attn_execute;
    n += ggml_ext_register_kernel(device, &desc) ? 1 : 0;

    desc.name      = "cs.add_bias.vulkan";
    desc.custom_op = cs_op_add_bias();
    desc.supports  = add_supports;
    desc.prepare   = nullptr;
    desc.destroy   = nullptr;
    desc.execute   = add_execute;
    n += ggml_ext_register_kernel(device, &desc) ? 1 : 0;
    return n;
}
