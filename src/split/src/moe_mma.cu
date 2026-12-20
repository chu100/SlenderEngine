// The prompt path's routed experts on the tensor cores (moe_mma.cuh), in an object of their own so a change to them
// recompiles in seconds.
#include "kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "ggml.h"
#if FNX_HIP
// the tree's hip_compat/intrinsics.hpp names these as macros; ggml's HIP vendor header defines its own: it goes first, then ours return
#undef __vsubss4
#undef __vsub4
#undef __vcmpne4
#undef __shfl_sync
#undef __shfl_up_sync
#undef __shfl_xor_sync
#endif
#include "common.cuh"
#if FNX_HIP
#undef __shfl_sync
#undef __shfl_up_sync
#undef __shfl_xor_sync
#define __shfl_xor_sync(...) (::slender::hip_compat::shfl_xor_sync(__VA_ARGS__))
#define __shfl_up_sync(...) (::slender::hip_compat::shfl_up_sync(__VA_ARGS__))
#define __shfl_sync(...) (::slender::hip_compat::shfl_sync(__VA_ARGS__))
#undef cudaFuncSetAttribute
#endif

#include "fnx_ns.hpp"
namespace FNX_NS {

namespace {

void ck_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
__device__ __forceinline__ float silu_(float x) { return x / (1.0f + __expf(-x)); }

#include "moe_w.cuh"
#include "moe_mma.cuh"
#include "moe_mma_iq.cuh"

template <int TYPE>
void mma_launch(const MoeW& w, const BigJob* jobs, const int* njobs, int njobs_cap, const __half* x, float* out, cudaStream_t s) {
    constexpr size_t sm = mm_smem<MM_BM>();
    static_assert(sm <= 48 * 1024, "moe_mma: shared memory past the default limit");
    k_moe_mma<TYPE, MM_BM><<<dim3((w.nrows + MM_BM - 1) / MM_BM, njobs_cap), MM_THREADS, sm, s>>>(w, jobs, njobs, x, w.ncols, out);
}

void moe_mma(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const __half* x, float* out, void* st) {
    const MoeW w{(const char*) A.p, sa, A.row_bytes, A.n_out, A.n_in, A.ep};
    if (w.ncols % 32) throw std::runtime_error("moe_mma: columns not in units of 32");
    cudaStream_t s = (cudaStream_t) st;
    switch (A.type) {
        case T_Q4_K: mma_launch<GGML_TYPE_Q4_K>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_Q5_K: mma_launch<GGML_TYPE_Q5_K>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_Q4_1: mma_launch<GGML_TYPE_Q4_1>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_Q5_1: mma_launch<GGML_TYPE_Q5_1>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_Q8_0: mma_launch<GGML_TYPE_Q8_0>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_Q4_0: mma_launch<GGML_TYPE_Q4_0>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_IQ4_NL: mma_launch<GGML_TYPE_IQ4_NL>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_IQ4_XS: mma_launch<GGML_TYPE_IQ4_XS>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_IQ3_S: mma_launch<GGML_TYPE_IQ3_S>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_IQ3_XXS: mma_launch<GGML_TYPE_IQ3_XXS>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_IQ2_S: mma_launch<GGML_TYPE_IQ2_S>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_Q4_K_128: mma_launch<T_Q4_K_128>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_Q5_K_128: mma_launch<T_Q5_K_128>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_IQ4_XS_128: mma_launch<T_IQ4_XS_128>(w, jobs, njobs, njobs_cap, x, out, s); break;
        default: throw std::runtime_error("moe_mma: expert type " + std::to_string(A.type) + " not handled");
    }
    ck_launch("moe_mma");
}
}  // namespace
void moe_gate_up_mma(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const uint16_t* xh, float* gu, void* st) {
    moe_mma(A, sa, jobs, njobs, njobs_cap, reinterpret_cast<const __half*>(xh), gu, st);
}
void swiglu_h16(const float* gu, int ffs, int P, uint16_t* h16, void* st) {
    k_swiglu_h16<<<(unsigned) std::min<size_t>(4096, ((size_t) P * ffs + 255) / 256), 256, 0, (cudaStream_t) st>>>(gu, ffs, P, reinterpret_cast<__half*>(h16));
    ck_launch("swiglu_h16");
}
void moe_down_mma(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const uint16_t* h16, float* part, void* st) {
    moe_mma(A, sa, jobs, njobs, njobs_cap, reinterpret_cast<const __half*>(h16), part, st);
}

bool moe_imma_type_ok(uint32_t type) {
#if !FNX_HIP
    switch (type) {
        case T_Q4_K:
        case T_Q5_K:
        case T_Q8_0:
        case T_IQ4_XS:
        case T_Q4_0:
        case T_IQ4_NL:
        case T_Q4_1:
        case T_Q5_1:
            return true;
        default:
            return false;
    }
#else
    (void) type;
    return false;
#endif
}

void moe_mma_init_device(int dev) {
#if !FNX_HIP
    static bool done[16] = {};
    if (dev < 0 || dev >= 16 || done[dev]) return;
    auto prep = [&](auto fn, size_t sm) {
        if (sm > 48u * 1024u) {
            cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm));
        }
    };
    prep(k_moe_gu_swiglu_imma<GGML_TYPE_Q4_K>, imma_moe_smem_bytes<GGML_TYPE_Q4_K>());
    prep(k_moe_gu_swiglu_imma<GGML_TYPE_Q5_K>, imma_moe_smem_bytes<GGML_TYPE_Q5_K>());
    prep(k_moe_gu_swiglu_imma<GGML_TYPE_Q8_0>, imma_moe_smem_bytes<GGML_TYPE_Q8_0>());
    prep(k_moe_gu_swiglu_imma<GGML_TYPE_IQ4_XS>, imma_moe_smem_bytes<GGML_TYPE_IQ4_XS>());
    prep(k_moe_gu_swiglu_imma<GGML_TYPE_Q4_0>, imma_moe_smem_bytes<GGML_TYPE_Q4_0>());
    prep(k_moe_gu_swiglu_imma<GGML_TYPE_IQ4_NL>, imma_moe_smem_bytes<GGML_TYPE_IQ4_NL>());
    prep(k_moe_gu_swiglu_imma<GGML_TYPE_Q4_1>, imma_moe_smem_bytes<GGML_TYPE_Q4_1>());
    prep(k_moe_gu_swiglu_imma<GGML_TYPE_Q5_1>, imma_moe_smem_bytes<GGML_TYPE_Q5_1>());
    prep(k_moe_down_scatter_imma<GGML_TYPE_Q4_K>, imma_moe_smem_bytes<GGML_TYPE_Q4_K>());
    prep(k_moe_down_scatter_imma<GGML_TYPE_Q5_K>, imma_moe_smem_bytes<GGML_TYPE_Q5_K>());
    prep(k_moe_down_scatter_imma<GGML_TYPE_Q8_0>, imma_moe_smem_bytes<GGML_TYPE_Q8_0>());
    prep(k_moe_down_scatter_imma<GGML_TYPE_IQ4_XS>, imma_moe_smem_bytes<GGML_TYPE_IQ4_XS>());
    prep(k_moe_down_scatter_imma<GGML_TYPE_Q4_0>, imma_moe_smem_bytes<GGML_TYPE_Q4_0>());
    prep(k_moe_down_scatter_imma<GGML_TYPE_IQ4_NL>, imma_moe_smem_bytes<GGML_TYPE_IQ4_NL>());
    prep(k_moe_down_scatter_imma<GGML_TYPE_Q4_1>, imma_moe_smem_bytes<GGML_TYPE_Q4_1>());
    prep(k_moe_down_scatter_imma<GGML_TYPE_Q5_1>, imma_moe_smem_bytes<GGML_TYPE_Q5_1>());
    cudaGetLastError();
    done[dev] = true;
#else
    (void) dev;
#endif
}

void moe_gate_up_swiglu_imma(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap,
                             const int8_t* x_hi, const int8_t* x_lo, const float* x_d, const int32_t* x_s,
                             float* h_f32, void* st) {
#if !FNX_HIP
    const MoeW w{static_cast<const char*>(A.p), sa, A.row_bytes, A.n_out, A.n_in, A.ep};
    const int ffs = w.nrows >> 1;
    if (w.ncols % 32 != 0 || ffs % 32 != 0) throw std::runtime_error("moe_gate_up_swiglu_imma: bad geometry");
    cudaStream_t s = static_cast<cudaStream_t>(st);
    auto run = [&](auto tag) {
        constexpr int TYPE = decltype(tag)::value;
        constexpr size_t sm = imma_moe_smem_bytes<TYPE>();
        k_moe_gu_swiglu_imma<TYPE><<<dim3((ffs + IMMA_GU_OUT - 1) / IMMA_GU_OUT, njobs_cap), IMMA_THREADS, sm, s>>>(
            w, jobs, njobs, x_hi, x_lo, x_d, x_s, h_f32);
    };
    switch (A.type) {
        case T_Q4_K:   run(std::integral_constant<int, GGML_TYPE_Q4_K>{}); break;
        case T_Q5_K:   run(std::integral_constant<int, GGML_TYPE_Q5_K>{}); break;
        case T_Q8_0:   run(std::integral_constant<int, GGML_TYPE_Q8_0>{}); break;
        case T_IQ4_XS: run(std::integral_constant<int, GGML_TYPE_IQ4_XS>{}); break;
        case T_Q4_0:   run(std::integral_constant<int, GGML_TYPE_Q4_0>{}); break;
        case T_IQ4_NL: run(std::integral_constant<int, GGML_TYPE_IQ4_NL>{}); break;
        case T_Q4_1:   run(std::integral_constant<int, GGML_TYPE_Q4_1>{}); break;
        case T_Q5_1:   run(std::integral_constant<int, GGML_TYPE_Q5_1>{}); break;
        default: throw std::runtime_error("moe_gate_up_swiglu_imma: unsupported type " + std::to_string(A.type));
    }
    ck_launch("moe_gate_up_swiglu_imma");
#else
    (void) A; (void) sa; (void) jobs; (void) njobs; (void) njobs_cap;
    (void) x_hi; (void) x_lo; (void) x_d; (void) x_s; (void) h_f32; (void) st;
    throw std::runtime_error("moe_gate_up_swiglu_imma: CUDA only");
#endif
}

void moe_down_scatter_imma(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap,
                           const int8_t* h_hi, const int8_t* h_lo, const float* h_d, const int32_t* h_s,
                           const float* topw, int topk, float* bo_f, void* st) {
#if !FNX_HIP
    const MoeW w{static_cast<const char*>(A.p), sa, A.row_bytes, A.n_out, A.n_in, A.ep};
    if (w.ncols % 32 != 0) throw std::runtime_error("moe_down_scatter_imma: columns not in units of 32");
    cudaStream_t s = static_cast<cudaStream_t>(st);
    auto run = [&](auto tag) {
        constexpr int TYPE = decltype(tag)::value;
        constexpr size_t sm = imma_moe_smem_bytes<TYPE>();
        k_moe_down_scatter_imma<TYPE><<<dim3((w.nrows + IMMA_BN - 1) / IMMA_BN, njobs_cap), IMMA_THREADS, sm, s>>>(
            w, jobs, njobs, h_hi, h_lo, h_d, h_s, topw, topk, bo_f);
    };
    switch (A.type) {
        case T_Q4_K:   run(std::integral_constant<int, GGML_TYPE_Q4_K>{}); break;
        case T_Q5_K:   run(std::integral_constant<int, GGML_TYPE_Q5_K>{}); break;
        case T_Q8_0:   run(std::integral_constant<int, GGML_TYPE_Q8_0>{}); break;
        case T_IQ4_XS: run(std::integral_constant<int, GGML_TYPE_IQ4_XS>{}); break;
        case T_Q4_0:   run(std::integral_constant<int, GGML_TYPE_Q4_0>{}); break;
        case T_IQ4_NL: run(std::integral_constant<int, GGML_TYPE_IQ4_NL>{}); break;
        case T_Q4_1:   run(std::integral_constant<int, GGML_TYPE_Q4_1>{}); break;
        case T_Q5_1:   run(std::integral_constant<int, GGML_TYPE_Q5_1>{}); break;
        default: throw std::runtime_error("moe_down_scatter_imma: unsupported type " + std::to_string(A.type));
    }
    ck_launch("moe_down_scatter_imma");
#else
    (void) A; (void) sa; (void) jobs; (void) njobs; (void) njobs_cap;
    (void) h_hi; (void) h_lo; (void) h_d; (void) h_s; (void) topw; (void) topk; (void) bo_f; (void) st;
    throw std::runtime_error("moe_down_scatter_imma: CUDA only");
#endif
}

void moe_gate_up_swiglu_hmma(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap,
                             const uint16_t* xh, uint16_t* h16, void* st) {
#if !FNX_HIP
    const MoeW w{static_cast<const char*>(A.p), sa, A.row_bytes, A.n_out, A.n_in, A.ep};
    const int ffs = w.nrows >> 1;
    if (w.ncols % 32 != 0 || ffs % 32 != 0) throw std::runtime_error("moe_gate_up_swiglu_hmma: bad geometry");
    cudaStream_t s = static_cast<cudaStream_t>(st);
    constexpr size_t sm = mm_smem<MM_BM>();
    const __half* x = reinterpret_cast<const __half*>(xh);
    __half* h = reinterpret_cast<__half*>(h16);
    switch (A.type) {
        case T_IQ3_S:   k_moe_gu_swiglu_hmma<GGML_TYPE_IQ3_S><<<dim3(ffs / 32, njobs_cap), MM_THREADS, sm, s>>>(w, jobs, njobs, x, w.ncols, h); break;
        case T_IQ3_XXS: k_moe_gu_swiglu_hmma<GGML_TYPE_IQ3_XXS><<<dim3(ffs / 32, njobs_cap), MM_THREADS, sm, s>>>(w, jobs, njobs, x, w.ncols, h); break;
        case T_IQ2_S:   k_moe_gu_swiglu_hmma<GGML_TYPE_IQ2_S><<<dim3(ffs / 32, njobs_cap), MM_THREADS, sm, s>>>(w, jobs, njobs, x, w.ncols, h); break;
        default: throw std::runtime_error("moe_gate_up_swiglu_hmma: unsupported type " + std::to_string(A.type));
    }
    ck_launch("moe_gate_up_swiglu_hmma");
#else
    (void) A; (void) sa; (void) jobs; (void) njobs; (void) njobs_cap; (void) xh; (void) h16; (void) st;
    throw std::runtime_error("moe_gate_up_swiglu_hmma: CUDA only");
#endif
}

void moe_down_scatter_hmma(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap,
                           const uint16_t* h16, const float* topw, int topk, float* bo_f, void* st) {
#if !FNX_HIP
    const MoeW w{static_cast<const char*>(A.p), sa, A.row_bytes, A.n_out, A.n_in, A.ep};
    if (w.ncols % 32 != 0) throw std::runtime_error("moe_down_scatter_hmma: columns not in units of 32");
    cudaStream_t s = static_cast<cudaStream_t>(st);
    constexpr size_t sm = mm_smem<MM_BM>();
    const __half* h = reinterpret_cast<const __half*>(h16);
    switch (A.type) {
        case T_Q4_K:    k_moe_down_scatter_hmma<GGML_TYPE_Q4_K><<<dim3((w.nrows + MM_BM - 1) / MM_BM, njobs_cap), MM_THREADS, sm, s>>>(w, jobs, njobs, h, w.ncols, topw, topk, bo_f); break;
        case T_Q5_K:    k_moe_down_scatter_hmma<GGML_TYPE_Q5_K><<<dim3((w.nrows + MM_BM - 1) / MM_BM, njobs_cap), MM_THREADS, sm, s>>>(w, jobs, njobs, h, w.ncols, topw, topk, bo_f); break;
        case T_Q4_1:    k_moe_down_scatter_hmma<GGML_TYPE_Q4_1><<<dim3((w.nrows + MM_BM - 1) / MM_BM, njobs_cap), MM_THREADS, sm, s>>>(w, jobs, njobs, h, w.ncols, topw, topk, bo_f); break;
        case T_Q5_1:    k_moe_down_scatter_hmma<GGML_TYPE_Q5_1><<<dim3((w.nrows + MM_BM - 1) / MM_BM, njobs_cap), MM_THREADS, sm, s>>>(w, jobs, njobs, h, w.ncols, topw, topk, bo_f); break;
        case T_Q8_0:    k_moe_down_scatter_hmma<GGML_TYPE_Q8_0><<<dim3((w.nrows + MM_BM - 1) / MM_BM, njobs_cap), MM_THREADS, sm, s>>>(w, jobs, njobs, h, w.ncols, topw, topk, bo_f); break;
        case T_Q4_0:    k_moe_down_scatter_hmma<GGML_TYPE_Q4_0><<<dim3((w.nrows + MM_BM - 1) / MM_BM, njobs_cap), MM_THREADS, sm, s>>>(w, jobs, njobs, h, w.ncols, topw, topk, bo_f); break;
        case T_IQ4_NL:  k_moe_down_scatter_hmma<GGML_TYPE_IQ4_NL><<<dim3((w.nrows + MM_BM - 1) / MM_BM, njobs_cap), MM_THREADS, sm, s>>>(w, jobs, njobs, h, w.ncols, topw, topk, bo_f); break;
        case T_IQ4_XS:  k_moe_down_scatter_hmma<GGML_TYPE_IQ4_XS><<<dim3((w.nrows + MM_BM - 1) / MM_BM, njobs_cap), MM_THREADS, sm, s>>>(w, jobs, njobs, h, w.ncols, topw, topk, bo_f); break;
        case T_IQ3_S:   k_moe_down_scatter_hmma<GGML_TYPE_IQ3_S><<<dim3((w.nrows + MM_BM - 1) / MM_BM, njobs_cap), MM_THREADS, sm, s>>>(w, jobs, njobs, h, w.ncols, topw, topk, bo_f); break;
        case T_IQ3_XXS: k_moe_down_scatter_hmma<GGML_TYPE_IQ3_XXS><<<dim3((w.nrows + MM_BM - 1) / MM_BM, njobs_cap), MM_THREADS, sm, s>>>(w, jobs, njobs, h, w.ncols, topw, topk, bo_f); break;
        case T_IQ2_S:   k_moe_down_scatter_hmma<GGML_TYPE_IQ2_S><<<dim3((w.nrows + MM_BM - 1) / MM_BM, njobs_cap), MM_THREADS, sm, s>>>(w, jobs, njobs, h, w.ncols, topw, topk, bo_f); break;
        case T_Q4_K_128:   k_moe_down_scatter_hmma<T_Q4_K_128><<<dim3((w.nrows + MM_BM - 1) / MM_BM, njobs_cap), MM_THREADS, sm, s>>>(w, jobs, njobs, h, w.ncols, topw, topk, bo_f); break;
        case T_Q5_K_128:   k_moe_down_scatter_hmma<T_Q5_K_128><<<dim3((w.nrows + MM_BM - 1) / MM_BM, njobs_cap), MM_THREADS, sm, s>>>(w, jobs, njobs, h, w.ncols, topw, topk, bo_f); break;
        case T_IQ4_XS_128: k_moe_down_scatter_hmma<T_IQ4_XS_128><<<dim3((w.nrows + MM_BM - 1) / MM_BM, njobs_cap), MM_THREADS, sm, s>>>(w, jobs, njobs, h, w.ncols, topw, topk, bo_f); break;
        default: throw std::runtime_error("moe_down_scatter_hmma: unsupported type " + std::to_string(A.type));
    }
    ck_launch("moe_down_scatter_hmma");
#else
    (void) A; (void) sa; (void) jobs; (void) njobs; (void) njobs_cap; (void) h16; (void) topw; (void) topk; (void) bo_f; (void) st;
    throw std::runtime_error("moe_down_scatter_hmma: CUDA only");
#endif
}

}  // namespace fnx
