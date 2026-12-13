#include "../cs_ops.h"

#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>

int cs_register_cuda_kernels(ggml_backend_dev_t device);

namespace {

constexpr size_t kLtWorkspace = 32u << 20;

int cuda_device(ggml_backend_dev_t device) {
    auto query = reinterpret_cast<ggml_ext_gpu_device_fn>(
        ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_ext_gpu_device_v1"));
    ggml_ext_gpu_device_info info = {};
    if (!query || !query(device, &info) || info.kind != GGML_EXT_GPU_CUDA) {
        return -1;
    }
    return info.device;
}

bool cuda_stream(ggml_backend_t backend, cudaStream_t* stream) {
    auto reg   = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto query = reinterpret_cast<ggml_ext_gpu_context_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_gpu_context_v1"));
    ggml_ext_gpu_context context;
    if (!query || !query(backend, &context) || context.kind != GGML_EXT_GPU_CUDA) {
        return false;
    }
    *stream = static_cast<cudaStream_t>(context.stream);
    return true;
}

cublasLtHandle_t lt_handle() {
    static cublasLtHandle_t handle = [] {
        cublasLtHandle_t h = nullptr;
        if (cublasLtCreate(&h) != CUBLAS_STATUS_SUCCESS) {
            h = nullptr;
        }
        return h;
    }();
    return handle;
}

struct Linear {
    const ggml_tensor* x;
    const ggml_tensor* w;
    const ggml_tensor* bias;
    const ggml_tensor* res;
    const ggml_tensor* out;
    const cs_linear_attr* attr;
    int64_t M, N, Nw, K;
    size_t lda, ldr;
    bool geglu;
};

bool describe(const ggml_tensor* node, Linear& l) {
    l.attr = cs_linear_get(node);
    if (!l.attr) {
        return false;
    }
    int i   = 0;
    l.x     = node->src[i++];
    l.w     = node->src[i++];
    l.bias  = (l.attr->flags & CS_LINEAR_BIAS) ? node->src[i++] : nullptr;
    l.res   = (l.attr->flags & CS_LINEAR_RESIDUAL) ? node->src[i++] : nullptr;
    l.out   = node;
    l.geglu = (l.attr->flags & CS_LINEAR_GEGLU) != 0;
    l.K     = l.x->ne[0];
    l.Nw    = l.w->ne[1];
    l.N     = node->ne[0];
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

// The cuBLASLt epilogue covers a 1-D bias and a residual (as C with beta = 1).
bool direct(const Linear& l) {
    if (cs_cfg().acc_f16 && l.out->type == GGML_TYPE_F32 && l.K > 320) {
        return false;  // fp16 accumulation needs an fp16 GEMM result; for K <= 320 fp32 is faster anyway
    }
    return !l.geglu && (!l.bias || l.bias->ne[1] == 1) && (l.attr->alpha == 1.0f || !l.bias);
}

bool supports(ggml_backend_dev_t device, const ggml_tensor* node, void*) {
    Linear l;
    if (cuda_device(device) < 0 || !lt_handle() || !describe(node, l)) {
        return false;
    }
    if ((l.x->type != GGML_TYPE_F16 && l.x->type != GGML_TYPE_F32) || l.w->type != GGML_TYPE_F16 || !ggml_is_contiguous(l.w)) {
        return false;
    }
    if (l.bias && (l.bias->type != GGML_TYPE_F32 || l.bias->ne[0] != l.Nw || l.bias->nb[0] != 4 || l.bias->nb[1] % 4 != 0 ||
                   l.bias->ne[2] != 1 || l.bias->ne[3] != 1)) {
        return false;
    }
    return ggml_is_contiguous(node) && l.lda % 8 == 0 && (!l.res || l.ldr % 8 == 0);
}

size_t x_bytes(const Linear& l) {
    return l.x->type == GGML_TYPE_F32 ? GGML_PAD((size_t)l.M * l.K * 2, 256) : 0;
}
size_t raw_bytes(const Linear& l) {
    return direct(l) ? 0 : GGML_PAD((size_t)l.M * l.Nw * 2, 256);
}

ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* workspace, void*) {
    Linear l;
    if (!describe(nodes[0], l)) {
        return GGML_STATUS_FAILED;
    }
    *workspace = x_bytes(l) + raw_bytes(l) + kLtWorkspace;
    return GGML_STATUS_SUCCESS;
}

void destroy(void*, void*) {}

__global__ void f32_rows_to_f16(const float* __restrict__ x, size_t ldx, half* __restrict__ y, int K, int M) {
    const int m = blockIdx.x;
    const float2* src = reinterpret_cast<const float2*>(x + (size_t)m * ldx);
    half2* dst        = reinterpret_cast<half2*>(y + (size_t)m * K);
    for (int i = blockIdx.y * blockDim.x + threadIdx.x; i < K / 2; i += gridDim.y * blockDim.x) {
        dst[i] = __float22half2_rn(src[i]);
    }
}

__device__ __forceinline__ float gelu_erf(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f));
}

// raw [M, Nw] fp16 (no bias) -> out [M, N] with bias rows, alpha, GEGLU and residual.
template <typename T>
__global__ void epilogue(const half* __restrict__ raw, int Nw, const float* __restrict__ bias, int ldb, int period,
                         const T* __restrict__ res, size_t ldr, T* __restrict__ out, int N, float alpha, bool geglu) {
    const int m = blockIdx.x;
    const float* b = bias ? bias + (size_t)(period > 1 ? m % period : 0) * ldb : nullptr;
    for (int n = blockIdx.y * blockDim.x + threadIdx.x; n < N; n += gridDim.y * blockDim.x) {
        float v = __half2float(raw[(size_t)m * Nw + n]) + (b ? b[n] : 0.0f);
        if (geglu) {
            const float g = __half2float(raw[(size_t)m * Nw + N + n]) + (b ? b[N + n] : 0.0f);
            v *= gelu_erf(g);
        }
        v *= alpha;
        if (res) {
            v += (float)res[(size_t)m * ldr + n];
        }
        out[(size_t)m * N + n] = (T)v;
    }
}

cudaDataType_t cuda_type(ggml_type t) {
    return t == GGML_TYPE_F16 ? CUDA_R_16F : CUDA_R_32F;
}

// D[N x M] (column-major, = row-major [M][N]) = W^T X^T (+ bias) (+ beta C).
bool lt_gemm(cudaStream_t stream, const half* w, const half* x, int64_t M, int64_t N, int64_t K, int64_t ldx,
             const float* bias, const void* c, cudaDataType_t c_type, int64_t ldc, void* d, cudaDataType_t d_type,
             int64_t ldd, float alpha, void* workspace) {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr, ld = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    bool ok = cublasLtMatmulDescCreate(&op, cs_cfg().acc_f16 && d_type == CUDA_R_16F ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F,
                                       cs_cfg().acc_f16 && d_type == CUDA_R_16F ? CUDA_R_16F : CUDA_R_32F) == CUBLAS_STATUS_SUCCESS;
    const bool f16_scale = cs_cfg().acc_f16 && d_type == CUDA_R_16F;
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    ok = ok && cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) == CUBLAS_STATUS_SUCCESS;
    ok = ok && cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) == CUBLAS_STATUS_SUCCESS;
    if (bias) {
        const cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
        const cudaDataType_t bt      = CUDA_R_32F;
        ok = ok && cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)) == CUBLAS_STATUS_SUCCESS;
        ok = ok && cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)) == CUBLAS_STATUS_SUCCESS;
        ok = ok && cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof(bt)) == CUBLAS_STATUS_SUCCESS;
    }
    ok = ok && cublasLtMatrixLayoutCreate(&la, CUDA_R_16F, K, N, K) == CUBLAS_STATUS_SUCCESS;
    ok = ok && cublasLtMatrixLayoutCreate(&lb, CUDA_R_16F, K, M, ldx) == CUBLAS_STATUS_SUCCESS;
    ok = ok && cublasLtMatrixLayoutCreate(&lc, c ? c_type : d_type, N, M, c ? ldc : ldd) == CUBLAS_STATUS_SUCCESS;
    ok = ok && cublasLtMatrixLayoutCreate(&ld, d_type, N, M, ldd) == CUBLAS_STATUS_SUCCESS;
    ok = ok && cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS;
    const size_t ws = kLtWorkspace;
    ok = ok && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)) == CUBLAS_STATUS_SUCCESS;
    cublasLtMatmulHeuristicResult_t heur = {};
    int found = 0;
    ok = ok && cublasLtMatmulAlgoGetHeuristic(lt_handle(), op, la, lb, lc, ld, pref, 1, &heur, &found) == CUBLAS_STATUS_SUCCESS && found > 0;
    if (ok) {
        const half alpha_h = __float2half(alpha), beta_h = __float2half(c ? 1.0f : 0.0f);
        const float beta   = c ? 1.0f : 0.0f;
        const void* pa     = f16_scale ? static_cast<const void*>(&alpha_h) : static_cast<const void*>(&alpha);
        const void* pb     = f16_scale ? static_cast<const void*>(&beta_h) : static_cast<const void*>(&beta);
        ok = cublasLtMatmul(lt_handle(), op, pa, w, la, x, lb, pb, c ? c : d, lc, d, ld, &heur.algo, workspace, ws, stream) ==
             CUBLAS_STATUS_SUCCESS;
    }
    if (!ok) {
        fprintf(stderr, "cs.linear cuBLASLt failed: M %lld N %lld K %lld found %d\n", (long long)M, (long long)N, (long long)K, found);
    }
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (ld) cublasLtMatrixLayoutDestroy(ld);
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (op) cublasLtMatmulDescDestroy(op);
    return ok;
}

ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
    Linear l;
    cudaStream_t stream;
    if (!describe(nodes[0], l) || !cuda_stream(e->backend, &stream) || !e->workspace) {
        fprintf(stderr, "cs.linear: no stream or workspace\n");
        return GGML_STATUS_FAILED;
    }
    char* ws      = static_cast<char*>(ggml_backend_buffer_get_base(e->workspace));
    half* xh      = reinterpret_cast<half*>(ws);
    half* raw     = reinterpret_cast<half*>(ws + x_bytes(l));
    void* lt_ws   = ws + x_bytes(l) + raw_bytes(l);
    const half* x = static_cast<const half*>(l.x->data);
    int64_t ldx   = (int64_t)l.lda;
    if (l.x->type == GGML_TYPE_F32) {
        const dim3 grid((unsigned)l.M, (unsigned)std::min<int64_t>((l.K / 2 + 255) / 256, 64));
        f32_rows_to_f16<<<grid, 256, 0, stream>>>(static_cast<const float*>(l.x->data), l.lda, xh, (int)l.K, (int)l.M);
        x   = xh;
        ldx = l.K;
    }
    const half* w = static_cast<const half*>(l.w->data);
    if (direct(l)) {
        if (!lt_gemm(stream, w, x, l.M, l.N, l.K, ldx, l.bias ? static_cast<const float*>(l.bias->data) : nullptr,
                     l.res ? l.res->data : nullptr, cuda_type(l.out->type), (int64_t)l.ldr, l.out->data,
                     cuda_type(l.out->type), l.N, l.attr->alpha, lt_ws)) {
            return GGML_STATUS_FAILED;
        }
        return cudaGetLastError() == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }
    if (!lt_gemm(stream, w, x, l.M, l.Nw, l.K, ldx, nullptr, nullptr, CUDA_R_16F, 0, raw, CUDA_R_16F, l.Nw, 1.0f, lt_ws)) {
        return GGML_STATUS_FAILED;
    }
    const float* b   = l.bias ? static_cast<const float*>(l.bias->data) : nullptr;
    const int ldb    = l.bias ? (int)(l.bias->nb[1] / 4) : 0;
    const int period = l.bias ? (int)l.bias->ne[1] : 1;
    const dim3 grid((unsigned)l.M, (unsigned)std::min<int64_t>((l.N + 255) / 256, 16));
    if (l.out->type == GGML_TYPE_F16) {
        epilogue<half><<<grid, 256, 0, stream>>>(raw, (int)l.Nw, b, ldb, period, l.res ? static_cast<const half*>(l.res->data) : nullptr,
                                                 l.ldr, static_cast<half*>(l.out->data), (int)l.N, l.attr->alpha, l.geglu);
    } else {
        epilogue<float><<<grid, 256, 0, stream>>>(raw, (int)l.Nw, b, ldb, period, l.res ? static_cast<const float*>(l.res->data) : nullptr,
                                                  l.ldr, static_cast<float*>(l.out->data), (int)l.N, l.attr->alpha, l.geglu);
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "cs.linear epilogue: %s\n", cudaGetErrorString(err));
        return GGML_STATUS_FAILED;
    }
    return GGML_STATUS_SUCCESS;
}

}  // namespace

int cs_register_cuda_kernels(ggml_backend_dev_t device) {
    if (cuda_device(device) < 0 || !lt_handle()) {
        return 0;
    }
    ggml_ext_kernel_desc desc = {};
    desc.abi_version          = GGML_EXT_ABI_VERSION;
    desc.name                 = "cs.linear.cuda.lt";
    desc.op                   = GGML_OP_CUSTOM;
    desc.custom_op            = cs_op_linear();
    desc.priority             = 100;
    desc.supports             = supports;
    desc.prepare              = prepare;
    desc.execute              = execute;
    desc.destroy              = destroy;
    return ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE) ? 1 : 0;
}
