// fnx kernels. Quantized dot products come from ggml (vecdotq.cuh), the rest follows llama.cpp's qwen4exp graph
// (src/models/qwen4exp.cpp) operation by operation.
#include "kernels.hpp"
#include "card_cap.hpp"
#include "env.hpp"
#include "split_pdl.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>   // HIP: src/hip/mma.h (gfx12 WMMA)

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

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
#include "vecdotq.cuh"
#if FNX_HIP
#undef __shfl_sync
#undef __shfl_up_sync
#undef __shfl_xor_sync
#define __shfl_xor_sync(...) (::slender::hip_compat::shfl_xor_sync(__VA_ARGS__))
#define __shfl_up_sync(...) (::slender::hip_compat::shfl_up_sync(__VA_ARGS__))
#define __shfl_sync(...) (::slender::hip_compat::shfl_sync(__VA_ARGS__))
#undef cudaFuncSetAttribute   // ggml's maps it to hipFuncSetAttribute(const void*, ...); the tree's template takes the kernel
#endif
#include "iqdot_hip.cuh"   // HIP: the i-quant dots with a cheaper sign expansion (same integers as ggml's)

// compiled in parts (Makefile: build/kernels_pN.o with -DFNX_KPART=N), each with its share of the launchers below and
// so only the template kernels they instantiate: one file's ~700 kernels took ~7 minutes on one core
#ifndef FNX_KPART
#error "kernels.cu: compile with -DFNX_KPART=0..8 (one object per part)"
#endif

#include "fnx_ns.hpp"
namespace FNX_NS {

namespace {

void ck_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float silu_(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float bf(uint16_t h) { return __uint_as_float((unsigned) h << 16); }
__device__ __forceinline__ float f16(uint16_t h) { return __half2float(__ushort_as_half(h)); }

// block-wide sum for blockDim.x <= 1024; every thread gets the result
__device__ float block_sum(float v, float* sh) {
    v = wsum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = (blockDim.x + 31) >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float s = 0.f;
    for (int i = 0; i < nw; ++i) s += sh[i];
    return s;
}
__device__ float block_max(float v, float* sh) {
    v = wmax(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = (blockDim.x + 31) >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float s = -INFINITY;
    for (int i = 0; i < nw; ++i) s = fmaxf(s, sh[i]);
    return s;
}

// ---------------------------------------------------------------- q8_1 quantization (ggml's rounding)
}  // namespace
}  // namespace FNX_NS
namespace FNX_SHARED_NS {
// the split twins of q8_1 activation buffers: one registry for the engine (part 1 holds it so shared KPARTs share it)
struct Q8Twin {
    const char* q8;
    size_t bytes;
    int8_t* tq;
    float* td;
};
std::vector<Q8Twin>& q8_twins();
}  // namespace FNX_SHARED_NS
namespace FNX_NS {
#if FNX_USE_SHARED_KERNELS
using FNX_SHARED_NS::Q8Twin;
using FNX_SHARED_NS::q8_twins;
#endif
namespace {
// the twin of the q8_1 rows starting at y (rows of n columns), or nulls
void twin_of(const void* y, int n, int8_t*& tq, float*& td) {
    tq = nullptr;
    td = nullptr;
    for (const Q8Twin& w : q8_twins())
        if ((const char*) y >= w.q8 && (const char*) y < w.q8 + w.bytes) {
            const size_t off = (size_t) ((const char*) y - w.q8), rb = (size_t) (n / 32) * 36;
            if (off % rb) throw std::runtime_error("q8 twin: a q8_1 pointer between rows");
            const size_t r = off / rb;
            tq = w.tq + r * n;
            td = w.td + r * (n / 32);
            return;
        }
}

#if FNX_KPART == 0
template <bool PDL>
__global__ void k_quantize(const float* x, block_q8_1* q, int n, int8_t* tq, float* td) {
    const int row = blockIdx.y, b = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= n / 32) return;
    if constexpr (PDL) {
        fnx_pdl::pdl_wait();
        fnx_pdl::pdl_barrier_ptr(x);
    }
    const float xi = x[(size_t) row * n + b * 32 + lane];
    const float amax = wmax(fabsf(xi)), sum = wsum(xi);
    const float d = amax / 127.0f;
    const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
    block_q8_1& y = q[(size_t) row * (n / 32) + b];
    y.qs[lane] = qv;
    if (lane == 0) y.ds = make_half2(__float2half(d), __float2half(sum));
    if (tq) {
        tq[(size_t) row * n + b * 32 + lane] = qv;
        if (lane == 0) td[(size_t) row * (n / 32) + b] = __half2float(__float2half(d));
    }
    if constexpr (PDL) fnx_pdl::pdl_trigger();
}
#endif

// ---------------------------------------------------------------- jobs of quantized matrix x vectors
template <ggml_type type> __device__ __forceinline__ float vdot(const void* v, const block_q8_1* y, int kbx, int iqs) {
    if constexpr (type == GGML_TYPE_Q8_0) return vec_dot_q8_0_q8_1(v, y, kbx, iqs);
    else if constexpr (type == GGML_TYPE_Q4_K) return vec_dot_q4_K_q8_1(v, y, kbx, iqs);
    else if constexpr (type == GGML_TYPE_Q5_K) return vec_dot_q5_K_q8_1(v, y, kbx, iqs);
    else if constexpr (type == GGML_TYPE_Q4_1) return vec_dot_q4_1_q8_1(v, y, kbx, iqs);
    else if constexpr (type == GGML_TYPE_Q5_1) return vec_dot_q5_1_q8_1(v, y, kbx, iqs);
    else if constexpr (type == GGML_TYPE_Q4_0) return vec_dot_q4_0_q8_1(v, y, kbx, iqs);
    else if constexpr (type == GGML_TYPE_Q6_K) return vec_dot_q6_K_q8_1(v, y, kbx, iqs);
    else if constexpr (type == GGML_TYPE_IQ4_NL) return vec_dot_iq4_nl_q8_1(v, y, kbx, iqs);
    else if constexpr (type == GGML_TYPE_IQ4_XS) return vec_dot_iq4_xs_q8_1(v, y, kbx, iqs);
#if FNX_HIP
    else if constexpr (type == GGML_TYPE_IQ3_S) return fnx_vec_dot_iq3_s_q8_1(v, y, kbx, iqs);
#else
    else if constexpr (type == GGML_TYPE_IQ3_S) return vec_dot_iq3_s_q8_1(v, y, kbx, iqs);
#endif
#if FNX_HIP
    else if constexpr (type == GGML_TYPE_IQ3_XXS) return fnx_vec_dot_iq3_xxs_q8_1(v, y, kbx, iqs);
#else
    else if constexpr (type == GGML_TYPE_IQ3_XXS) return vec_dot_iq3_xxs_q8_1(v, y, kbx, iqs);
#endif
#if FNX_HIP
    else if constexpr (type == GGML_TYPE_IQ2_S) return fnx_vec_dot_iq2_s_q8_1(v, y, kbx, iqs);
#else
    else if constexpr (type == GGML_TYPE_IQ2_S) return vec_dot_iq2_s_q8_1(v, y, kbx, iqs);
#endif
    else return 0.0f;
}
template <ggml_type type> constexpr int vdr_of() {
    if constexpr (type == GGML_TYPE_Q8_0) return VDR_Q8_0_Q8_1_MMVQ;
    else if constexpr (type == GGML_TYPE_Q4_K) return VDR_Q4_K_Q8_1_MMVQ;
    else if constexpr (type == GGML_TYPE_Q5_K) return VDR_Q5_K_Q8_1_MMVQ;
    else if constexpr (type == GGML_TYPE_Q4_1) return VDR_Q4_1_Q8_1_MMVQ;
    else if constexpr (type == GGML_TYPE_Q5_1) return VDR_Q5_1_Q8_1_MMVQ;
    else if constexpr (type == GGML_TYPE_Q4_0) return VDR_Q4_0_Q8_1_MMVQ;
    else if constexpr (type == GGML_TYPE_Q6_K) return VDR_Q6_K_Q8_1_MMVQ;
    else if constexpr (type == GGML_TYPE_IQ4_NL) return VDR_IQ4_NL_Q8_1_MMVQ;
    else if constexpr (type == GGML_TYPE_IQ4_XS) return VDR_IQ4_XS_Q8_1_MMVQ;
    else if constexpr (type == GGML_TYPE_IQ3_S) return VDR_IQ3_S_Q8_1_MMVQ;
    else if constexpr (type == GGML_TYPE_IQ3_XXS) return VDR_IQ3_XXS_Q8_1_MMVQ;
    else return VDR_IQ2_S_Q8_1_MMVQ;
}

constexpr int MMVQ_THREADS = 128;

// G lanes per weight row; a block covers MMVQ_THREADS / G rows of one job
template <ggml_type type, int G>
__device__ __forceinline__ void mmvq_body(const char* __restrict__ wbase, size_t w_stride, size_t row_bytes,
                                          int nrows, int ncols, const Job* __restrict__ jobs,
                                          const int* __restrict__ njobs, int njobs_max,
                                          const block_q8_1* __restrict__ y, int y_stride,
                                          float* __restrict__ out, int out_stride) {
    const int ji = blockIdx.y;
    if (ji >= (njobs ? *njobs : njobs_max)) return;
    __shared__ Job jb;
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    constexpr int qk = ggml_cuda_type_traits<type>::qk, qi = ggml_cuda_type_traits<type>::qi, vdr = vdr_of<type>();
    constexpr int per_block = qi / vdr;                  // lanes that share one weight block
    static_assert(G >= per_block && G % per_block == 0, "G must cover a block");
    constexpr int bpi = G / per_block;                   // weight blocks a group advances per step
    const int gl = threadIdx.x % G, row = blockIdx.x * (MMVQ_THREADS / G) + threadIdx.x / G;
    const int bpr = ncols / qk, n = jb.n;
    const bool live = row < nrows;
    const char* wr = wbase + (size_t) jb.w * w_stride + (size_t) (live ? row : 0) * row_bytes;
    float tmp[MAXT] = {};
    if (live)
        for (int kbx = gl / per_block; kbx < bpr; kbx += bpi) {
            const int kby = kbx * (qk / QK8_1), kqs = vdr * (gl % per_block);
#pragma unroll
            for (int j = 0; j < MAXT; ++j) {
                if (j >= n) break;
                tmp[j] += vdot<type>(wr, y + (size_t) jb.y[j] * y_stride + kby, kbx, kqs);
            }
        }
#pragma unroll
    for (int j = 0; j < MAXT; ++j) {
        if (j >= n) break;
        float v = tmp[j];
#pragma unroll
        for (int o = G / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (live && gl == 0) out[(size_t) jb.out[j] * out_stride + row] = v;
    }
}

template <ggml_type type, int G>
__global__ void __launch_bounds__(MMVQ_THREADS, 4) k_mmvq(const char* __restrict__ wbase, size_t w_stride, size_t row_bytes,
                                                     int nrows, int ncols, const Job* __restrict__ jobs,
                                                     const int* __restrict__ njobs, int njobs_max,
                                                     const block_q8_1* __restrict__ y, int y_stride,
                                                     float* __restrict__ out, int out_stride) {
    mmvq_body<type, G>(wbase, w_stride, row_bytes, nrows, ncols, jobs, njobs, njobs_max, y, y_stride, out, out_stride);
}

template <ggml_type type, int G>
__global__ void __launch_bounds__(MMVQ_THREADS, 4) k_mmvq_pdl(const char* __restrict__ wbase, size_t w_stride, size_t row_bytes,
                                                         int nrows, int ncols, const Job* jobs,
                                                         const int* njobs, int njobs_max,
                                                         const block_q8_1* y, int y_stride,
                                                         float* out, int out_stride) {
    fnx_pdl::pdl_wait();
    fnx_pdl::pdl_barrier_ptr(jobs);
    fnx_pdl::pdl_barrier_ptr(njobs);
    fnx_pdl::pdl_barrier_ptr(y);
    mmvq_body<type, G>(wbase, w_stride, row_bytes, nrows, ncols, jobs, njobs, njobs_max, y, y_stride, out, out_stride);
    fnx_pdl::pdl_trigger();
}

#if (FNX_KPART == 0 || FNX_KPART == 5) && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
// System-scoped coherent peer mailbox load/store helpers for CUDA PLX P2P (sm_70+ / sm_86 / sm_89 / sm_120):
// bypasses L1 cache and maintains strict cross-device visibility.
__device__ __forceinline__ void peer_st_u64(unsigned long long* p, unsigned long long w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(p), "l"(w) : "memory");
#else
    *(volatile unsigned long long*) p = w;
#endif
}
__device__ __forceinline__ unsigned long long peer_ld_u64(const unsigned long long* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned long long w;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(w) : "l"(p) : "memory");
    return w;
#else
    return *(const volatile unsigned long long*) p;
#endif
}
__device__ __forceinline__ void peer_st_v4_u32(uint4* p, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *p = v;
#endif
}
__device__ __forceinline__ uint4 peer_ld_v4_u32(const uint4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint4 v;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
#else
    return *p;
#endif
}
__device__ __forceinline__ void peer_st_f32_sys(float* p, float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.relaxed.sys.global.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
#else
    *(volatile float*) p = v;
#endif
}
__device__ __forceinline__ float peer_ld_f32_sys(const float* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float v;
    asm volatile("ld.relaxed.sys.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
#else
    return *(const volatile float*) p;
#endif
}
__device__ __forceinline__ void peer_st_release_u32(unsigned* p, unsigned v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    __threadfence_system();
    *(volatile unsigned*) p = v;
#endif
}
__device__ __forceinline__ unsigned peer_ld_acquire_u32(const unsigned* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *(const volatile unsigned*) p;
#endif
}
__device__ __forceinline__ void peer_fence_acq_rel_sys() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("fence.acq_rel.sys;" ::: "memory");
#else
    __threadfence_system();
#endif
}
__device__ __forceinline__ void peer_st_relaxed_u32(unsigned* p, unsigned v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    *(volatile unsigned*) p = v;
#endif
}
__device__ __forceinline__ unsigned peer_ld_relaxed_u32(const unsigned* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *(const volatile unsigned*) p;
#endif
}
__device__ __forceinline__ int peer_step_dst(int g, int s) {
    if constexpr ((NCARD & (NCARD - 1)) == 0) return g ^ s;
    else return (g + s) % NCARD;
}
__device__ __forceinline__ unsigned local_atomic_add_acq_rel_gpu(unsigned* p, unsigned v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(p, v);
#endif
}
__device__ __forceinline__ void local_st_relaxed_gpu_u32(unsigned* p, unsigned v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    *(volatile unsigned*) p = v;
#endif
}
__device__ __forceinline__ void local_st_release_gpu_u32(unsigned* p, unsigned v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    __threadfence();
    *(volatile unsigned*) p = v;
#endif
}
__device__ __forceinline__ unsigned local_ld_acquire_gpu_u32(const unsigned* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    const unsigned v = *(const volatile unsigned*) p;
    __threadfence();
    return v;
#endif
}
__device__ __forceinline__ uint4 f4_to_u4(float4 f) {
    return make_uint4(__float_as_uint(f.x), __float_as_uint(f.y), __float_as_uint(f.z), __float_as_uint(f.w));
}
__device__ __forceinline__ float4 u4_to_f4(uint4 u) {
    return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
}

// Unified Ring::pk layout for CUDA PLX P2P (matches ring_pk_total_bytes() in kernels.hpp):
//   [0, RING_PK_BASE_BYTES): 2 sets x NCARD slots x MAXT x N x 4 B (full exact-FP32 payload capacity)
//   [RING_PK_BASE_BYTES, +RING_PK_FLAG_BYTES): 2 sets x NCARD x MAXT x 128 B cacheline-isolated doorbells
//   [+RING_PK_FLAG_BYTES, +RING_PK_SYNC_BYTES): 2 halves x 2 sets x 3 phases x (local_done, local_go) x 128 B
//   [+RING_PK_SYNC_BYTES, ...): MG11 sync_ext = prod_done[2], recv_ready[2], moe_tile_done[2][MAX_MOE_TILES] x 128 B
constexpr size_t RING_PK_BASE_BYTES = (size_t) 2 * NCARD * MAXT * (N / 2) * sizeof(unsigned long long);
constexpr size_t RING_PK_FLAG_STRIDE_U32 = 32u;  // 128-byte cacheline per flag/counter
constexpr size_t RING_PK_FLAG_BYTES = (size_t) 2 * NCARD * MAXT * RING_PK_FLAG_STRIDE_U32 * sizeof(unsigned);
constexpr size_t RING_PK_SYNC_BYTES = (size_t) 2 * 2 * 3 * 2 * RING_PK_FLAG_STRIDE_U32 * sizeof(unsigned);

struct ProdRing {
    int card;
    int call;
    void* pk;
    void* dst_pk[NCARD > 1 ? NCARD - 1 : 1];  // peer_pk pre-ordered in XOR step order s=1..NCARD-1 (const-indexed -> 0 B STACK!)
    const unsigned* tagp;
    unsigned* err;
};

template <typename FlagPtrFn>
__device__ __forceinline__ void peer_emit_doorbells_pr(const ProdRing& pr, int g, unsigned tag, FlagPtrFn flag_ptr) {
    if constexpr (NCARD == 2) {
        peer_st_release_u32(flag_ptr(pr.dst_pk[0], g), tag);
    } else {
        peer_fence_acq_rel_sys();
#pragma unroll
        for (int s = 0; s < NCARD - 1; ++s) {
            peer_st_relaxed_u32(flag_ptr(pr.dst_pk[s], g), tag);
        }
    }
}

inline int peer_hotspin_iters() {
    static const int n = [] {
        const long long v = env_int("FNX_PEER_HOTSPIN", FNX_QWEN4 ? 64 : 4);
        if (v < 0) throw std::runtime_error("FNX_PEER_HOTSPIN: want >= 0, got " + std::to_string(v));
        return (int) v;
    }();
    return n;
}
#endif

#if FNX_KPART == 0 || FNX_KPART == 2 || FNX_KPART == 6 || FNX_KPART == 7 || FNX_KPART == 8 || FNX_KPART == 9 || FNX_KPART == 10 || FNX_KPART == 11
#include "dense.cuh"
#endif
#if FNX_KPART == 0 || FNX_KPART == 2 || FNX_KPART == 8 || FNX_KPART == 9 || FNX_KPART == 10 || FNX_KPART == 11
#include "moe.cuh"
#endif
#if FNX_KPART == 2
#include "moe_q4k.cuh"
#endif

// ---------------------------------------------------------------- f32 matrix x vectors (router, alpha / beta, gates)
// y[t][row] = W[row] . x[t]: a warp per row (WPR = 1) or a block per row (WPR = 4 warps, the columns split), n = N
template <int T, int WPR, bool PDL>
__global__ void __launch_bounds__(256) k_gemv_f32(const float* __restrict__ W, const float* x, float* y,
                                                 int rows) {
    constexpr int NC = N / 4 / (32 * WPR);   // float4 chunks per lane
    static_assert(N % (4 * 32 * WPR) == 0, "chunks per lane");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = WPR == 1 ? blockIdx.x * 8 + warp : blockIdx.x;
    const int part = WPR == 1 ? 0 : warp;     // this warp's share of the columns
    if (row >= rows) return;
    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t) row * N) + part * NC * 32;
    float4 wv[NC];
#pragma unroll
    for (int i = 0; i < NC; ++i) wv[i] = __ldg(w4 + i * 32 + lane);
    if constexpr (PDL) {
        fnx_pdl::pdl_wait();
        fnx_pdl::pdl_barrier_ptr(x);
    }
    const float* __restrict__ xr = x;
    float* __restrict__ yr = y;
    float s[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float4* x4 = reinterpret_cast<const float4*>(xr + (size_t) t * N) + part * NC * 32;
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < NC; ++i) {
            const float4 b = x4[i * 32 + lane];
            a += wv[i].x * b.x + wv[i].y * b.y + wv[i].z * b.z + wv[i].w * b.w;
        }
        s[t] = wsum(a);
    }
    if (WPR == 1) {
        if (lane < T)
#pragma unroll
            for (int t = 0; t < T; ++t)
                if (t == lane) yr[(size_t) t * rows + row] = s[t];
        if constexpr (PDL) fnx_pdl::pdl_trigger();
        return;
    }
    __shared__ float red[T][WPR];
    if (lane == 0)
#pragma unroll
        for (int t = 0; t < T; ++t) red[t][warp] = s[t];
    __syncthreads();
    if (threadIdx.x < T) {
        float v = 0.f;
#pragma unroll
        for (int k = 0; k < WPR; ++k) v += red[threadIdx.x][k];
        yr[(size_t) threadIdx.x * rows + row] = v;
    }
    if constexpr (PDL) fnx_pdl::pdl_trigger();
}

// k_gemv_f32's block-per-row case in a block of Q8S_THREADS: uses all 8 warps when N is a multiple of 1024 (Qwen4 N=2048,
// 27B N=5120 -> 2x faster and half the wv regs), falling back to 4 warps when N is not (Flash-Next N=2560).
template <int T>
__device__ __forceinline__ void gemv4_block(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int rows,
                                            int row) {
    constexpr int WPR = (N % (4 * 32 * 8) == 0) ? 8 : 4, NC = N / 4 / (32 * WPR);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ float red[T][WPR];
    if (warp < WPR) {
        const float4* w4 = reinterpret_cast<const float4*>(W + (size_t) row * N) + warp * NC * 32;
        float4 wv[NC];
#pragma unroll
        for (int i = 0; i < NC; ++i) wv[i] = __ldg(w4 + i * 32 + lane);
#pragma unroll 1
        for (int t = 0; t < T; ++t) {
            const float4* x4 = reinterpret_cast<const float4*>(x + (size_t) t * N) + warp * NC * 32;
            float a = 0.f;
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const float4 b = x4[i * 32 + lane];
                a += wv[i].x * b.x + wv[i].y * b.y + wv[i].z * b.z + wv[i].w * b.w;
            }
            a = wsum(a);
            if (lane == 0) red[t][warp] = a;
        }
    }
    __syncthreads();
    if (threadIdx.x < T) {
        float v = 0.f;
#pragma unroll
        for (int k = 0; k < WPR; ++k) v += red[threadIdx.x][k];
        y[(size_t) threadIdx.x * rows + row] = v;
    }
}

#if FNX_KPART == 7
// a Q8_0 matrix (q8s) and a small f32 one (gemv_f32's block-per-row case) in one launch instead of two streams: the
// f32 rows' blocks first (short; they start at once), then the q8s blocks
template <int T, int R, bool SPLIT>
__global__ void __launch_bounds__(Q8S_THREADS, 2) k_q8s_ab(const Q8Segs g, int rows, int cols, const block_q8_1* __restrict__ y,
                                                       const int8_t* __restrict__ tq, const float* __restrict__ td, const float* __restrict__ W,
                                                       const float* __restrict__ x, float* __restrict__ yf, int rf) {
    if ((int) blockIdx.x < rf) gemv4_block<T>(W, x, yf, rf, blockIdx.x);
    else q8s_block<T, R, SPLIT, false>(g, rows, cols, y, tq, td, blockIdx.x - rf);
}

template <int T, int R, bool SPLIT>
__global__ void __launch_bounds__(Q8S_THREADS) k_q8s_ab_pdl(const Q8Segs g, int rows, int cols, const block_q8_1* y,
                                                           const int8_t* tq, const float* td, const float* __restrict__ W,
                                                           const float* x, float* yf, int rf) {
#if !defined(__HIPCC__) && (!defined(FNX_HIP) || !FNX_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    // Prefetch first K-tile of constant read-only weights into L1/L2 BEFORE griddepcontrol.wait (zero extra live regs!).
    {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        if ((int) blockIdx.x < rf) {
            if (warp < 4) {
                constexpr int NC = N / 4 / (32 * 4);
                const char* pw = reinterpret_cast<const char*>(
                    reinterpret_cast<const float4*>(W + (size_t) blockIdx.x * N) + warp * NC * 32 + lane);
                asm volatile("prefetch.global.L1 [%0];" :: "l"(pw));
            }
        } else {
            constexpr int Q8S_ROWS = Q8S_THREADS / 32 * R;
            const int row0 = ((int) blockIdx.x - rf) * Q8S_ROWS + warp * R;
            const int c = lane * 16;
            if (c < cols) {
                const int b = c >> 5, nb = cols >> 5;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int row = min(row0 + r, rows - 1);
                    const char* pq = reinterpret_cast<const char*>(g.q[0] + (size_t) row * cols + c);
                    const char* pd = reinterpret_cast<const char*>(g.d[0] + (size_t) row * nb + b);
                    asm volatile("prefetch.global.L1 [%0];" :: "l"(pq));
                    if ((lane & 1) == 0) asm volatile("prefetch.global.L1 [%0];" :: "l"(pd));
                }
            }
        }
    }
#endif
    fnx_pdl::pdl_wait();
    fnx_pdl::pdl_barrier_ptr(y);
    fnx_pdl::pdl_barrier_ptr(tq);
    fnx_pdl::pdl_barrier_ptr(td);
    fnx_pdl::pdl_barrier_ptr(x);
    if ((int) blockIdx.x < rf) gemv4_block<T>(W, x, yf, rf, blockIdx.x);
    else q8s_block<T, R, SPLIT, false>(g, rows, cols, y, tq, td, blockIdx.x - rf);
    fnx_pdl::pdl_trigger();
}
#endif

// ---------------------------------------------------------------- hyper-connection read
#if FNX_KPART == 0 || FNX_KPART == 3
#include "hc.cuh"
#endif

// ---------------------------------------------------------------- MoE routing, swiglu, combine
#if FNX_KPART == 0
__global__ void k_topk(const float* logits, int* topi, float* topw) {
    __shared__ float p[NEXP];
    __shared__ float sh[32];
    __shared__ int si[32];
    const int t = blockIdx.x, e = threadIdx.x;
    const float l = logits[(size_t) t * NEXP + e];
    const float m = block_max(l, sh);
    const float ex = __expf(l - m);
    const float z = block_sum(ex, sh);
    p[e] = ex / z;
    __syncthreads();
    float sel_sum = 0.f;
    for (int k = 0; k < TOPK; ++k) {
        // argmax of p over the block (ties: the lower index)
        float v = p[e];
        int idx = e;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        __syncthreads();
        if ((e & 31) == 0) { sh[e >> 5] = v; si[e >> 5] = idx; }
        __syncthreads();
        if (e == 0) {
            float bv = sh[0];
            int bi = si[0];
            for (int w = 1; w < NEXP / 32; ++w)
                if (sh[w] > bv || (sh[w] == bv && si[w] < bi)) { bv = sh[w]; bi = si[w]; }
            topi[t * TOPK + k] = bi;
            topw[t * TOPK + k] = bv;
            p[bi] = -1.0f;
        }
        __syncthreads();
    }
    if (e == 0) {
        for (int k = 0; k < TOPK; ++k) sel_sum += topw[t * TOPK + k];
        for (int k = 0; k < TOPK; ++k) topw[t * TOPK + k] /= sel_sum;
    }
}

// one thread: distinct experts in first-seen order, each with the tokens (and pairs) that picked it
__global__ void k_jobs(const int* topi, int T, Job* gu, Job* dn, int* njobs) {
    int nj = 0;
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < TOPK; ++k) {
            const int e = topi[t * TOPK + k], pair = t * TOPK + k;
            int j = 0;
            while (j < nj && gu[j].w != e) ++j;
            if (j == nj) { gu[j].w = e; gu[j].n = 0; dn[j].w = e; dn[j].n = 0; ++nj; }
            gu[j].y[gu[j].n] = t;
            gu[j].out[gu[j].n] = pair;
            ++gu[j].n;
            dn[j].y[dn[j].n] = pair;
            dn[j].out[dn[j].n] = pair;
            ++dn[j].n;
        }
    njobs[0] = nj;
    njobs[1] = nj;
}

__global__ void k_swiglu_q8(const float* g, const float* u, block_q8_1* q, int n) {
    const int row = blockIdx.y, b = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= n / 32) return;
    const size_t i = (size_t) row * n + b * 32 + lane;
    const float xi = silu_(g[i]) * u[i];
    const float amax = wmax(fabsf(xi)), sum = wsum(xi);
    const float d = amax / 127.0f;
    block_q8_1& y = q[(size_t) row * (n / 32) + b];
    y.qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
    if (lane == 0) y.ds = make_half2(__float2half(d), __float2half(sum));
}

__global__ void k_combine(const float* part, const float* topw, const float* sh, const float* sh_logit, float* out) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) s = fmaf(topw[t * TOPK + k], part[((size_t) t * TOPK + k) * N + i], s);
    out[(size_t) t * N + i] = s + sigm(sh_logit[t]) * sh[(size_t) t * N + i];
}

// ---------------------------------------------------------------- recurrent layer
__global__ void k_gdn_conv(const float* x, float* hist, const float* w, float* out, int ch, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float h0 = hist[0 * ch + c], h1 = hist[1 * ch + c], h2 = hist[2 * ch + c];
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int t = 0; t < T; ++t) {
        const float xt = x[(size_t) t * ch + c];
        out[(size_t) t * ch + c] = silu_(w0 * h0 + w1 * h1 + w2 * h2 + w3 * xt);
        h0 = h1;
        h1 = h2;
        h2 = xt;
    }
    hist[0 * ch + c] = h0;
    hist[1 * ch + c] = h1;
    hist[2 * ch + c] = h2;
}

// L2 norm of every q and k head: x / sqrt(sum x^2 + eps)
__global__ void k_gdn_qk_norm(float* conv, int nk, int ch, float eps) {
    const int t = blockIdx.y, h = blockIdx.x, i = threadIdx.x;   // 2 * nk heads of HS
    float* x = conv + (size_t) t * ch + h * HS;
    __shared__ float sh[32];
    const float v = x[i];
    const float ss = block_sum(v * v, sh);
    x[i] = v * rsqrtf(ss + eps);
}

__global__ void k_gdn_gates(const float* alpha, const float* beta_raw, const float* dt, const float* a, float* g, float* beta,
                            int nv, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nv * T) return;
    const int h = i % nv;
    const float x = alpha[i] + dt[h];
    const float sp = x > 20.0f ? x : log1pf(__expf(x));
    g[i] = sp * a[h];
    beta[i] = sigm(beta_raw[i]);
}

// one block per value head; thread (col, part) owns rows [part*32, part*32+32) of state column col.
// S is stored transposed: S_T[col][i] = S[i][col].
__global__ void __launch_bounds__(HS * 4) k_gdn_step(float* S, const float* conv, const float* g, const float* beta, float* o,
                                                    int nk, int nv, int ch, int T) {
    const int lv = blockIdx.x, kh = lv % nk, col = threadIdx.x >> 2, part = threadIdx.x & 3;
    float* st = S + ((size_t) lv * HS + col) * HS + part * 32;
    float s[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) s[r] = st[r];
    __shared__ float qs[HS], ks[HS];
    const float scale = rsqrtf((float) HS);
    for (int t = 0; t < T; ++t) {
        const float* row = conv + (size_t) t * ch;
        __syncthreads();
        if (threadIdx.x < HS) qs[threadIdx.x] = row[kh * HS + threadIdx.x];
        else if (threadIdx.x < 2 * HS) ks[threadIdx.x - HS] = row[nk * HS + kh * HS + threadIdx.x - HS];
        __syncthreads();
        const float gv = __expf(g[t * nv + lv]), bv = beta[t * nv + lv];
        const float vv = row[2 * nk * HS + lv * HS + col];
        float kv = 0.f;
#pragma unroll
        for (int r = 0; r < 32; ++r) kv += s[r] * ks[part * 32 + r];
        kv += __shfl_xor_sync(0xffffffffu, kv, 1);
        kv += __shfl_xor_sync(0xffffffffu, kv, 2);
        const float delta = (vv - gv * kv) * bv;
        float at = 0.f;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            s[r] = gv * s[r] + ks[part * 32 + r] * delta;
            at += s[r] * qs[part * 32 + r];
        }
        at += __shfl_xor_sync(0xffffffffu, at, 1);
        at += __shfl_xor_sync(0xffffffffu, at, 2);
        if (part == 0) o[(size_t) t * nv * HS + lv * HS + col] = at * scale;
    }
#pragma unroll
    for (int r = 0; r < 32; ++r) st[r] = s[r];
}

// rms_norm(o) * w * sigmoid(z), per value head
__global__ void k_gdn_out_norm(const float* o, const float* z, const float* w, float* y, int nv, float eps) {
    const int t = blockIdx.y, h = blockIdx.x, i = threadIdx.x;
    const size_t at = (size_t) t * nv * HS + h * HS + i;
    __shared__ float sh[32];
    const float v = o[at];
    const float ms = block_sum(v * v, sh) / (float) HS;
#if FNX_27B   // the 27B gates with silu(z), Flash-Next with sigmoid(z)
    y[at] = v * rsqrtf(ms + eps) * w[i] * z[at] * sigm(z[at]);
#else
    y[at] = v * rsqrtf(ms + eps) * w[i] * sigm(z[at]);
#endif
}
#endif

#if FNX_KPART == 4
#include "gdn_core.cuh"
#include "gdn_prompt.cuh"
#include "gdn_tc_prompt.cuh"
#endif

// ---------------------------------------------------------------- attention
#if FNX_KPART == 0 || FNX_KPART == 5
// per (t, head): RMS norm with the weight, then NEOX rotary on dims [0, NROT): pairs (i, i + NROT/2)
__device__ void norm_rope(float* x, const float* w, int pos, float eps, const Rope& base, float* sh) {
    const int i = threadIdx.x;   // HD threads
    const float v = x[i];
    const float ms = block_sum(v * v, sh) / (float) HD;
    const float y = v * rsqrtf(ms + eps) * w[i];
    __syncthreads();
    x[i] = y;
    __syncthreads();
    if (i < NROT / 2) {
        const float theta = (float) rope_pos(base, pos, i) * rope_unit_freq(base, i, NROT);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        sn *= base.mscale; cs *= base.mscale;
        const float x0 = x[i], x1 = x[i + NROT / 2];
        x[i] = x0 * cs - x1 * sn;
        x[i + NROT / 2] = x0 * sn + x1 * cs;
    }
}
constexpr int ATT_SPLITS = 16, ATT_CH = 32, ATT_QPK = NQH / NKVH, ATT_MAXH = ATT_QPK, ATT_OWN = NQH / NCARD;
constexpr int ATT_ROWS = 64;   // rows the attention's scratch and merge ring hold (a prompt group; windows use MAXT)
#endif

#if FNX_KPART == 5
__global__ void k_attn_prep(float* qg, float* k, const float* qn, const float* kn, int nq, int nkv, const int* pos0p, float eps, Rope base) {
    const int t = blockIdx.y, h = blockIdx.x, pos0 = *pos0p;
    __shared__ float sh[32];
    if (h < nq) norm_rope(qg + ((size_t) t * nq + h) * 2 * HD, qn, pos0 + t, eps, base, sh);
    else norm_rope(k + ((size_t) t * nkv + (h - nq)) * HD, kn, pos0 + t, eps, base, sh);
}

#include "qsa.cuh"

// split-K attention: block (split s, row t, local KV head kvl) takes positions [s * len, (s + 1) * len) of
// [0, pos0 + t] (len: the context over ATT_SPLITS, rounded up to ATT_CH) in chunks of ATT_CH, for the local q heads
// of that KV head, with an online softmax; it writes each head's running max, sum and HD accumulators. The combine
// (block per local head and row) weighs the splits by exp(max_s - max), divides, and applies sigmoid(gate).
struct AttPart {
    float m, z;
};

// positions <= p that card owns (block j on card kv_card(j)): its blocks before p's block whole, then p's up to p
__device__ __forceinline__ int kv_owned(int p, int card) {
    const int b = p / 4;
    const int blocks = (b + NCARD - 1 - card) / NCARD;   // blocks j < b with j % NCARD == card
    return blocks * 4 + (kv_card(b) == card ? p % 4 + 1 : 0);
}

template <bool PDL>
__global__ void __launch_bounds__(HD) k_attn_part(const float* qg, const __half* kc, const __half* vc, KvPages g, float* acc_out,
                                                  AttPart* mz_out, int nq, int q0, int nkv, int kv0, const int* pos0p,
                                                  const int* cells, const int* n_cells, int card, LaneRows lr) {
    if constexpr (PDL) {
        fnx_pdl::pdl_wait();
        fnx_pdl::pdl_barrier_ptr(qg);
        fnx_pdl::pdl_barrier_ptr(kc);
        fnx_pdl::pdl_barrier_ptr(vc);
        fnx_pdl::pdl_barrier_ptr(pos0p);
        fnx_pdl::pdl_barrier_ptr(cells);
        fnx_pdl::pdl_barrier_ptr(n_cells);
    }
    // t: the window's row; its position and pages: its lane's (lr), or the sequence's *pos0p + t
    const int s = blockIdx.x, t = blockIdx.y, kvl = blockIdx.z, i = threadIdx.x, lane = i & 31, warp = i >> 5;
    g = row_pages(g, lr, t);
    // the attended positions (local indices on this card): the selection's list, or every owned one up to the row's
    const int* list = cells && n_cells[t] >= 0 ? cells + (size_t) t * QSA_MAXSEL : nullptr;
    const int ctx = list ? n_cells[t] : (g.hshard ? (row_pos(lr, pos0p, t) + 1) : kv_owned(row_pos(lr, pos0p, t), card));
    // the local q heads of KV head kv0 + kvl: global heads [(kv0 + kvl) * QPK, + QPK) within [q0, q0 + nq)
    const int kvh = kv0 + kvl;
    const int g0 = max(q0, kvh * ATT_QPK), g1 = min(q0 + nq, (kvh + 1) * ATT_QPK);
    const int h0 = g0 - q0, nh = g1 - g0;
    const int len = ((ctx + ATT_SPLITS - 1) / ATT_SPLITS + ATT_CH - 1) / ATT_CH * ATT_CH;
    const int p0 = s * len, p1 = min(ctx, p0 + len);
    __shared__ float q[ATT_MAXH][HD];
    __shared__ float kk[ATT_CH][HD + 1];
    __shared__ float e[ATT_MAXH][ATT_CH];
    __shared__ float scale[ATT_MAXH];
    for (int k = i; k < nh * HD; k += HD) q[k / HD][k % HD] = qg[((size_t) t * nq + h0 + k / HD) * 2 * HD + k % HD];
    constexpr int HPW = (ATT_MAXH + HD / 32 - 1) / (HD / 32);   // heads per warp: warp w keeps heads w, w + 8
    float m[HPW], z[HPW];
#pragma unroll
    for (int k = 0; k < HPW; ++k) {
        m[k] = -INFINITY;
        z[k] = 0.f;
    }
    float acc[ATT_MAXH] = {};
    __syncthreads();
#pragma unroll 1
    for (int c0 = p0; c0 < p1; c0 += ATT_CH) {
        const int np = min(ATT_CH, p1 - c0);
        // the chunk's K rows into shared memory and this thread's dimension of its V rows into registers
        float vr[ATT_CH];
#pragma unroll
        for (int pp = 0; pp < ATT_CH; ++pp) {
            const int pos = pp < np ? (list ? list[c0 + pp] : c0 + pp) : 0;
            if (g.q8 == KV_NVFP4) {
                const size_t off = kv4_row(g, pos, kvh);
                kk[pp][i] = pp < np ? fnx_kv4_load1(reinterpret_cast<const uint8_t*>(kc) + off, i) : 0.f;
                vr[pp] = pp < np ? fnx_kv4_load1(reinterpret_cast<const uint8_t*>(vc) + off, i) : 0.f;
                continue;
            }
            if (g.q8 == KV_Q8) {
                const size_t r = kvq_row(g, pos) + (size_t) kvh * HD + i, sc = kvq_scale(g, pos) + ((size_t) kvh * HD + i) / KV8_GROUP;
                kk[pp][i] = pp < np ? reinterpret_cast<const int8_t*>(kc)[r] * __half2float(kc[sc]) : 0.f;
                vr[pp] = pp < np ? reinterpret_cast<const int8_t*>(vc)[r] * __half2float(vc[sc]) : 0.f;
                continue;
            }
            const size_t r = kvp_row(g, pos) + (size_t) kvh * HD + i;   // nkv == NKVH: a row holds both heads
            kk[pp][i] = pp < np ? __half2float(kc[r]) : 0.f;
            vr[pp] = pp < np ? __half2float(vc[r]) : 0.f;
        }
        __syncthreads();
        // head warp + 8 k: lane = position; its score, then the head's online-softmax step
#pragma unroll
        for (int k = 0; k < HPW; ++k) {
            const int hh = warp + k * (HD / 32);
            if (hh >= nh) break;
            float sacc = 0.f;
#pragma unroll 8
            for (int d = 0; d < HD; ++d) sacc = fmaf(q[hh][d], kk[lane][d], sacc);
            const float sv = lane < np ? sacc * rsqrtf((float) HD) : -INFINITY;
            const float mn = fmaxf(m[k], wmax(sv));
            const float w = sv == -INFINITY ? 0.f : __expf(sv - mn);
            const float sc = m[k] == -INFINITY ? 0.f : __expf(m[k] - mn);
            z[k] = z[k] * sc + wsum(w);
            m[k] = mn;
            e[hh][lane] = w;
            if (lane == 0) scale[hh] = sc;
        }
        __syncthreads();
#pragma unroll
        for (int hh = 0; hh < ATT_MAXH; ++hh)
            if (hh < nh) acc[hh] *= scale[hh];
#pragma unroll
        for (int pp = 0; pp < ATT_CH; ++pp)
#pragma unroll
            for (int hh = 0; hh < ATT_MAXH; ++hh)
                if (hh < nh) acc[hh] = fmaf(e[hh][pp], vr[pp], acc[hh]);
    }
#pragma unroll
    for (int hh = 0; hh < ATT_MAXH; ++hh) {
        if (hh >= nh) break;
        const size_t slot = ((size_t) t * nq + h0 + hh) * ATT_SPLITS + s;
        acc_out[slot * HD + i] = acc[hh];
    }
#pragma unroll
    for (int k = 0; k < HPW; ++k) {
        const int hh = warp + k * (HD / 32);
        if (hh < nh && lane == 0) mz_out[((size_t) t * nq + h0 + hh) * ATT_SPLITS + s] = AttPart{m[k], z[k]};
    }
    if constexpr (PDL) fnx_pdl::pdl_trigger();
}

// this card's splits of head h, row t, as one partial: part[(t * NQH + h) * (HD + 2)] = acc (HD), m, z
template <bool PDL>
__global__ void __launch_bounds__(HD) k_attn_local(const float* acc_in, const AttPart* mz_in, float* part) {
    if constexpr (PDL) {
        fnx_pdl::pdl_wait();
        fnx_pdl::pdl_barrier_ptr(acc_in);
        fnx_pdl::pdl_barrier_ptr(mz_in);
    }
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const size_t base = ((size_t) t * NQH + h) * ATT_SPLITS;
    float mx = -INFINITY;
#pragma unroll
    for (int s = 0; s < ATT_SPLITS; ++s) mx = fmaxf(mx, mz_in[base + s].m);
    float z = 0.f, acc = 0.f;
#pragma unroll
    for (int s = 0; s < ATT_SPLITS; ++s) {
        const AttPart p = mz_in[base + s];
        if (p.m == -INFINITY) continue;
        const float w = __expf(p.m - mx);
        z = fmaf(w, p.z, z);
        acc = fmaf(w, acc_in[(base + s) * HD + i], acc);
    }
    float* o = part + ((size_t) t * NQH + h) * (HD + 2);
    o[i] = acc;
    if (i == 0) {
        o[HD] = mx;
        o[HD + 1] = z;
    }
    if constexpr (PDL) fnx_pdl::pdl_trigger();
}

// Q-head-sharded local split combine + sigmoid gate (FNX_QSA_HSHARD=1): combines ATT_SPLITS directly into
// out[t][hl][i] for this card's ATT_OWN query heads with ZERO cross-card attention P2P exchange.
template <bool PDL>
__global__ void __launch_bounds__(HD) k_attn_local_gate(const float* acc_in, const AttPart* mz_in, const float* qg, float* out) {
    if constexpr (PDL) {
        fnx_pdl::pdl_wait();
        fnx_pdl::pdl_barrier_ptr(acc_in);
        fnx_pdl::pdl_barrier_ptr(mz_in);
        fnx_pdl::pdl_barrier_ptr(qg);
    }
    const int hl = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const size_t base = ((size_t) t * ATT_OWN + hl) * ATT_SPLITS;
    float mx = -INFINITY;
#pragma unroll
    for (int s = 0; s < ATT_SPLITS; ++s) mx = fmaxf(mx, mz_in[base + s].m);
    float z = 0.f, acc = 0.f;
#pragma unroll
    for (int s = 0; s < ATT_SPLITS; ++s) {
        const AttPart p = mz_in[base + s];
        if (p.m == -INFINITY) continue;
        const float w = __expf(p.m - mx);
        z = fmaf(w, p.z, z);
        acc = fmaf(w, acc_in[(base + s) * HD + i], acc);
    }
    out[((size_t) t * ATT_OWN + hl) * HD + i] = (acc / z) * sigm(qg[((size_t) t * ATT_OWN + hl) * 2 * HD + HD + i]);
    if constexpr (PDL) fnx_pdl::pdl_trigger();
}

// (m, z, a) merged with (m2, z2, a2): the softmax of the union of their positions
__device__ __forceinline__ void att_merge(float& m, float& z, float& a, float m2, float z2, float a2) {
    const float mn = fmaxf(m, m2);
    const float w1 = m == -INFINITY ? 0.f : __expf(m - mn), w2 = m2 == -INFINITY ? 0.f : __expf(m2 - mn);
    z = w1 * z + w2 * z2;
    a = w1 * a + w2 * a2;
    m = mn;
}

// the cards' partials reduced onto each head's card (chunk c: heads [ATT_OWN c, ATT_OWN (c + 1))) in NCARD - 1 hops on
// the ring: card g sends its partial of chunk g - 1 to g + 1; each card after merges its own into it and sends it on,
// until the chunk's card, which merges its own last and applies the gate: out[t][h - ATT_OWN g] for its heads. fp32 LL
// words, one receive slot per hop.
__global__ void __launch_bounds__(HD) k_att_merge(AttRing r, const float* qg, const float* part, float* out, int T,
                                                  const unsigned* tagp, int call) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card, i = threadIdx.x, hl = blockIdx.x, t = blockIdx.y;   // head hl of a chunk (0..ATT_OWN-1), row t
    constexpr int W = HD + 2;
    const size_t slot_sz = (size_t) ATT_ROWS * ATT_OWN * W, set_sz = (NCARD - 1) * slot_sz;
    unsigned long long* in = (unsigned long long*) r.in + (tag & 1) * set_sz;
    unsigned long long* nin = (unsigned long long*) r.next_in + (tag & 1) * set_sz;
    auto word = [&](unsigned long long* b, int step, int k) { return b + step * slot_sz + ((size_t) t * ATT_OWN + hl) * W + k; };
    auto mine = [&](int chunk, int k) { return part[((size_t) t * NQH + chunk * ATT_OWN + hl) * W + k]; };
    auto put = [&](unsigned long long* p, float v) {
        *(volatile unsigned long long*) p = (unsigned long long) __float_as_uint(v) | ((unsigned long long) tag << 32);
    };
    auto take = [&](const unsigned long long* p) {
        const long long t0 = clock64();
        unsigned long long w;
        for (;;) {
            w = *(const volatile unsigned long long*) p;
            if ((unsigned) (w >> 32) == tag) break;
            if (clock64() - t0 > 4000000000LL) { atomicOr(r.err, 1u); break; }
        }
        return __uint_as_float((unsigned) w);
    };
    // hop 1: my partial of chunk g - 1
    {
        const int c = (g + NCARD - 1) % NCARD;
        put(word(nin, 0, i), mine(c, i));
        if (i == 0) {
            put(word(nin, 0, HD), mine(c, HD));
            put(word(nin, 0, HD + 1), mine(c, HD + 1));
        }
    }
    // hop s + 1: chunk g - 1 - s from g - 1, merged with mine, on towards its card
#pragma unroll
    for (int s = 1; s < NCARD - 1; ++s) {
        const int c = (g + 2 * NCARD - 1 - s) % NCARD;
        float m = take(word(in, s - 1, HD)), z = take(word(in, s - 1, HD + 1)), a = take(word(in, s - 1, i));
        att_merge(m, z, a, mine(c, HD), mine(c, HD + 1), mine(c, i));
        put(word(nin, s, i), a);
        if (i == 0) {
            put(word(nin, s, HD), m);
            put(word(nin, s, HD + 1), z);
        }
    }
    // my chunk: the others' merged partial, then mine; the gate
    {
        float m = take(word(in, NCARD - 2, HD)), z = take(word(in, NCARD - 2, HD + 1)), a = take(word(in, NCARD - 2, i));
        att_merge(m, z, a, mine(g, HD), mine(g, HD + 1), mine(g, i));
        const int hg = g * ATT_OWN + hl;
        out[((size_t) t * ATT_OWN + hl) * HD + i] = a / z * sigm(qg[((size_t) t * NQH + hg) * 2 * HD + HD + i]);
    }
}
#endif

#if FNX_KPART == 5
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
// One-hop attention merge v2 (CUDA PLX P2P): packs all ATT_OWN heads of row `t` into ONE block (<<<T, HD>>>),
// pushing raw FP32 uint4 chunks at 100% thread utilization (on TP4 ATT_OWN=4: 4*64=256 threads = HD!) with
// parallel per-peer __threadfence_system() + st.release.sys doorbells and round-robin hot-spin bitmask wait.
// 0-ULP bit-exact with k_att_merge_a2a.
__global__ void __launch_bounds__(HD) k_att_merge_a2a_v2(AttRing r, const float* qg, const float* part, float* out, int T,
                                                         const unsigned* tagp, int call, int hotspin) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card, i = threadIdx.x, t = blockIdx.x;
    const int set = (int) (tag & 1u);
    constexpr int W_SRC = HD + 2;
    constexpr int W_PAD = (HD + 2 + 3) & ~3;  // 260 floats = 65 uint4s (16-byte aligned)
    constexpr int VECS_PER_HEAD = HD / 4;     // 64 uint4s per head
    constexpr size_t slot_f = (size_t) ATT_ROWS * ATT_OWN * W_PAD;
    constexpr size_t set_f = (size_t) (NCARD - 1) * slot_f;
    constexpr size_t payload_bytes = (size_t) 2 * set_f * sizeof(float);
    constexpr size_t flag_stride_u32 = 32u;   // 128-byte cacheline per flag
    constexpr size_t flag_bytes = (size_t) 2 * (NCARD - 1) * ATT_ROWS * flag_stride_u32 * sizeof(unsigned);
    constexpr size_t alloc_bytes = (size_t) 2 * (NCARD - 1) * ATT_ROWS * ATT_OWN * W_SRC * sizeof(unsigned long long);
    static_assert(payload_bytes + flag_bytes <= alloc_bytes, "att_merge_a2a_v2 fits inside AttRing::in");

    auto slot_of = [&](int sender, int owner) { return ((sender - owner - 1) % NCARD + NCARD) % NCARD; };
    auto mine_ptr = [&](int chunk, int hl) -> const float* {
        return part + ((size_t) t * NQH + chunk * ATT_OWN + hl) * W_SRC;
    };
    auto payload_ptr = [&](void* base, int sl, int hl) -> float* {
        return reinterpret_cast<float*>(base) + (size_t) set * set_f + (size_t) sl * slot_f + ((size_t) t * ATT_OWN + hl) * W_PAD;
    };
    auto flag_ptr = [&](void* base, int sl) -> unsigned* {
        const size_t idx = ((size_t) set * (NCARD - 1) + sl) * ATT_ROWS + t;
        return reinterpret_cast<unsigned*>(reinterpret_cast<char*>(base) + payload_bytes) + idx * flag_stride_u32;
    };

    // 1. Push all ATT_OWN heads' raw FP32 partials via 16-byte uint4 stores (100% lane utilization for ATT_OWN=4).
    for (int c = 0; c < NCARD; ++c) {
        if (c == g) continue;
        const int sl = slot_of(g, c);
        for (int idx = i; idx < ATT_OWN * VECS_PER_HEAD; idx += HD) {
            const int hl = idx / VECS_PER_HEAD;
            const int v = idx % VECS_PER_HEAD;
            const float* src_p = mine_ptr(c, hl);
            float* dst_p = payload_ptr(r.peer_in[c], sl, hl);
            uint4 u4;
            u4.x = __float_as_uint(src_p[v * 4 + 0]);
            u4.y = __float_as_uint(src_p[v * 4 + 1]);
            u4.z = __float_as_uint(src_p[v * 4 + 2]);
            u4.w = __float_as_uint(src_p[v * 4 + 3]);
            peer_st_v4_u32(reinterpret_cast<uint4*>(dst_p) + v, u4);
        }
        if (i < ATT_OWN) {
            const float* src_p = mine_ptr(c, i);
            float* dst_p = payload_ptr(r.peer_in[c], sl, i);
            peer_st_f32_sys(dst_p + HD, src_p[HD]);
            peer_st_f32_sys(dst_p + HD + 1, src_p[HD + 1]);
        }
    }

    // 2. Single block fence + release doorbell per peer, then round-robin hot-spin bitmask wait for all NCARD-1 peers.
    __syncthreads();
    if (i == 0) {
        __threadfence_system();
#pragma unroll
        for (int c = 0; c < NCARD; ++c) {
            if (c != g) peer_st_release_u32(flag_ptr(r.peer_in[c], slot_of(g, c)), tag);
        }
        const long long t0 = clock64();
        unsigned pending = ((1u << NCARD) - 1u) & ~(1u << g);
        int spin = 0;
        while (pending) {
#pragma unroll
            for (int src = 0; src < NCARD; ++src) {
                if ((pending & (1u << src)) && peer_ld_acquire_u32(flag_ptr(r.in, slot_of(src, g))) == tag) {
                    pending &= ~(1u << src);
                }
            }
            if (!pending) break;
            if (clock64() - t0 > 4000000000LL) {
                atomicOr(r.err, 1u);
                break;
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            if (++spin > hotspin) __nanosleep(32);
#endif
        }
    }
    __syncthreads();

    // 3. Merge all ATT_OWN heads in exact card order 0..NCARD-1 (0-ULP bit-exact with k_att_merge_a2a).
#pragma unroll
    for (int hl = 0; hl < ATT_OWN; ++hl) {
        const float* my_p = mine_ptr(g, hl);
        float m = 0.f, z = 0.f, a = 0.f;
#pragma unroll
        for (int src = 0; src < NCARD; ++src) {
            float m2, z2, a2;
            if (src == g) {
                m2 = my_p[HD]; z2 = my_p[HD + 1]; a2 = my_p[i];
            } else {
                const float* lp = payload_ptr(r.in, slot_of(src, g), hl);
                m2 = peer_ld_f32_sys(lp + HD);
                z2 = peer_ld_f32_sys(lp + HD + 1);
                a2 = peer_ld_f32_sys(lp + i);
            }
            if (src == 0) { m = m2; z = z2; a = a2; }
            else att_merge(m, z, a, m2, z2, a2);
        }
        const int hg = g * ATT_OWN + hl;
        out[((size_t) t * ATT_OWN + hl) * HD + i] = a / z * sigm(qg[((size_t) t * NQH + hg) * 2 * HD + HD + i]);
    }
}
#endif

// The same merge in ONE hop (NCARD > 2): card g pushes its partial of chunk c into owner c's receive slot (slot (g - c - 1) mod NCARD, one per
// sender, the ring's NCARD - 1 slots), then merges the chunk it owns: its own partial and the senders' in card order 0 .. NCARD - 1.
// A hop on HIP costs a cross-card flag round trip (13-20 us); the ring's NCARD - 1 of them were most of the merge's 360 us on four cards.
__global__ void __launch_bounds__(HD) k_att_merge_a2a(AttRing r, const float* qg, const float* part, float* out, int T,
                                                      const unsigned* tagp, int call) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card, i = threadIdx.x, hl = blockIdx.x, t = blockIdx.y;
    constexpr int W = HD + 2;
    const size_t slot_sz = (size_t) ATT_ROWS * ATT_OWN * W, set_sz = (NCARD - 1) * slot_sz;
    auto slot_of = [&](int sender, int owner) { return ((sender - owner - 1) % NCARD + NCARD) % NCARD; };   // 0 .. NCARD - 2 for sender != owner
    auto word = [&](unsigned long long* b, int step, int k) { return b + step * slot_sz + ((size_t) t * ATT_OWN + hl) * W + k; };
    auto mine = [&](int chunk, int k) { return part[((size_t) t * NQH + chunk * ATT_OWN + hl) * W + k]; };
    auto put = [&](unsigned long long* p, float v) {
        const unsigned long long w = (unsigned long long) __float_as_uint(v) | ((unsigned long long) tag << 32);
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        peer_st_u64(p, w);
#else
        *(volatile unsigned long long*) p = w;
#endif
    };
    auto take = [&](const unsigned long long* p) {
        const long long t0 = clock64();
        unsigned long long w;
        for (;;) {
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
            w = peer_ld_u64(p);
#else
            w = *(const volatile unsigned long long*) p;
#endif
            if ((unsigned) (w >> 32) == tag) break;
            if (clock64() - t0 > 4000000000LL) { atomicOr(r.err, 1u); break; }
        }
        return __uint_as_float((unsigned) w);
    };
    for (int c = 0; c < NCARD; ++c) {   // push my partial of every other card's chunk to its owner
        if (c == g) continue;
        unsigned long long* in_c = (unsigned long long*) r.peer_in[c] + (tag & 1) * set_sz;
        const int sl = slot_of(g, c);
        put(word(in_c, sl, i), mine(c, i));
        if (i == 0) {
            put(word(in_c, sl, HD), mine(c, HD));
            put(word(in_c, sl, HD + 1), mine(c, HD + 1));
        }
    }
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    __threadfence_system();
#endif
    unsigned long long* in = (unsigned long long*) r.in + (tag & 1) * set_sz;
    float m = 0.f, z = 0.f, a = 0.f;
    for (int src = 0; src < NCARD; ++src) {   // merge in card order: the same on whichever card owns the chunk
        float m2, z2, a2;
        if (src == g) m2 = mine(g, HD), z2 = mine(g, HD + 1), a2 = mine(g, i);
        else {
            const int sl = slot_of(src, g);
            m2 = take(word(in, sl, HD)), z2 = take(word(in, sl, HD + 1)), a2 = take(word(in, sl, i));
        }
        if (src == 0) m = m2, z = z2, a = a2;
        else att_merge(m, z, a, m2, z2, a2);
    }
    const int hg = g * ATT_OWN + hl;
    out[((size_t) t * ATT_OWN + hl) * HD + i] = a / z * sigm(qg[((size_t) t * NQH + hg) * 2 * HD + HD + i]);
}

__global__ void __launch_bounds__(HD) k_attn_combine(const float* qg, const float* acc_in, const AttPart* mz_in, float* out,
                                                     int nq) {
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const size_t base = ((size_t) t * nq + h) * ATT_SPLITS;
    float mx = -INFINITY;
#pragma unroll
    for (int s = 0; s < ATT_SPLITS; ++s) mx = fmaxf(mx, mz_in[base + s].m);
    float z = 0.f, acc = 0.f;
#pragma unroll
    for (int s = 0; s < ATT_SPLITS; ++s) {
        const AttPart p = mz_in[base + s];
        if (p.m == -INFINITY) continue;
        const float w = __expf(p.m - mx);
        z = fmaf(w, p.z, z);
        acc = fmaf(w, acc_in[(base + s) * HD + i], acc);
    }
    out[((size_t) t * nq + h) * HD + i] = acc / z * sigm(qg[((size_t) t * nq + h) * 2 * HD + HD + i]);
}

#include "attn_prompt.cuh"
#include "attn_prompt_i8.cuh"
#endif

#if FNX_KPART == 0
#include "topk.cuh"

// ---------------------------------------------------------------- PLE block
// part 1 per (row, stream): grouped norms of key and hidden, the gate, the gated value and its grouped norm
__global__ void __launch_bounds__(1024) k_ple_gate(const float* R, const float* key, const float* value, const float* nk,
                                                   const float* nq, const float* nc, float* gated, float* normd, float eps) {
    const int t = blockIdx.y, c = blockIdx.x;
    __shared__ float sh[32];
    float kk[3], qq[3], vv[3];
    float sk = 0.f, sq = 0.f;
    for (int r = 0; r < 3; ++r) {
        const int i = threadIdx.x + r * 1024;
        kk[r] = i < N ? key[(size_t) t * D + c * N + i] : 0.f;
        qq[r] = i < N ? R[(size_t) t * D + c * N + i] : 0.f;
        vv[r] = i < N ? value[(size_t) t * N + i] : 0.f;
        sk += kk[r] * kk[r];
        sq += qq[r] * qq[r];
    }
    const float rk = rsqrtf(block_sum(sk, sh) / (float) N + eps);
    const float rq = rsqrtf(block_sum(sq, sh) / (float) N + eps);
    float dot = 0.f;
    for (int r = 0; r < 3; ++r) {
        const int i = threadIdx.x + r * 1024;
        if (i < N) dot += (kk[r] * rk * nk[c * N + i]) * (qq[r] * rq * nq[c * N + i]);
    }
    const float s = block_sum(dot, sh) / sqrtf((float) N);
    const float gate = sigm((s > 0.f ? 1.f : (s < 0.f ? -1.f : 0.f)) * sqrtf(fmaxf(fabsf(s), 1e-6f)));
    float sg = 0.f;
    for (int r = 0; r < 3; ++r) {
        vv[r] *= gate;
        sg += vv[r] * vv[r];
    }
    const float rg = rsqrtf(block_sum(sg, sh) / (float) N + eps);
    for (int r = 0; r < 3; ++r) {
        const int i = threadIdx.x + r * 1024;
        if (i < N) {
            gated[(size_t) t * D + c * N + i] = vv[r];
            normd[(size_t) t * D + c * N + i] = vv[r] * rg * nc[c * N + i];
        }
    }
}

// part 2 per channel: the dilated causal conv over the history (9 rows) and this window, silu, residual update
// hsnap [MAXT][9][D]: the history kept when only the first n rows are (variant n - 1, n < T). Zero local arrays (0 B STACK).
__global__ void k_ple_conv(float* R, const float* gated, const float* normd, const float* w, float* hist, float* hsnap, int T) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= D) return;
    constexpr int H = 9;
    float h0 = hist[0 * D + ch], h1 = hist[1 * D + ch], h2 = hist[2 * D + ch];
    float h3 = hist[3 * D + ch], h4 = hist[4 * D + ch], h5 = hist[5 * D + ch];
    float h6 = hist[6 * D + ch], h7 = hist[7 * D + ch], h8 = hist[8 * D + ch];
    const float w0 = w[ch * 4 + 0], w1 = w[ch * 4 + 1], w2 = w[ch * 4 + 2], w3 = w[ch * 4 + 3];
    for (int t = 0; t < T; ++t) {
        const float xt = normd[(size_t) t * D + ch];
        const float s = w0 * h0 + w1 * h3 + w2 * h6 + w3 * xt;
        R[(size_t) t * D + ch] += gated[(size_t) t * D + ch] + silu_(s);
        h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = h7; h7 = h8; h8 = xt;
        if (t + 1 < T) {
            const size_t base = (size_t) t * H * D + ch;
            hsnap[base + 0 * D] = h0; hsnap[base + 1 * D] = h1; hsnap[base + 2 * D] = h2;
            hsnap[base + 3 * D] = h3; hsnap[base + 4 * D] = h4; hsnap[base + 5 * D] = h5;
            hsnap[base + 6 * D] = h6; hsnap[base + 7 * D] = h7; hsnap[base + 8 * D] = h8;
        }
    }
    hist[0 * D + ch] = h0; hist[1 * D + ch] = h1; hist[2 * D + ch] = h2;
    hist[3 * D + ch] = h3; hist[4 * D + ch] = h4; hist[5 * D + ch] = h5;
    hist[6 * D + ch] = h6; hist[7 * D + ch] = h7; hist[8 * D + ch] = h8;
}

// ---------------------------------------------------------------- ring sum (LL words: two fp16 values | tag << 32)
constexpr int RCH = N / NCARD + 1;     // words per slot row (more than a chunk's pairs)
constexpr int RSTEPS = NCARD - 1;      // receive slots: the reduce hops
constexpr int NP = N / 2;          // pairs per row
// fp32 words: one value | tag per word, pair i at words 2i, 2i + 1
__device__ __forceinline__ void rput32(unsigned long long* p, float2 v, unsigned tag, unsigned* err) {
    if (!(isfinite(v.x) && isfinite(v.y))) atomicOr(err, 2u);
    const unsigned long long t = (unsigned long long) tag << 32;
    *(volatile unsigned long long*) p = (unsigned long long) __float_as_uint(v.x) | t;
    *(volatile unsigned long long*) (p + 1) = (unsigned long long) __float_as_uint(v.y) | t;
}
__device__ __forceinline__ float rtake1(const unsigned long long* p, unsigned tag, unsigned* err) {
    const long long t0 = clock64();
    unsigned long long w;
    for (;;) {
        w = *(const volatile unsigned long long*) p;
        if ((unsigned) (w >> 32) == tag) break;
        if (clock64() - t0 > 4000000000LL) { atomicOr(err, 1u); break; }
    }
    return __uint_as_float((unsigned) w);
}
__device__ __forceinline__ void rput(unsigned long long* p, float2 v, unsigned tag, unsigned* err) {
    if (!(fabsf(v.x) <= RING_MAX && fabsf(v.y) <= RING_MAX)) atomicOr(err, 2u);   // out of range (or NaN)
    const __half2 h = __floats2half2_rn(v.x, v.y);
    *(volatile unsigned long long*) p = (unsigned long long) *reinterpret_cast<const unsigned*>(&h) | ((unsigned long long) tag << 32);
}
__device__ __forceinline__ float2 rtake(const unsigned long long* p, unsigned tag, unsigned* err) {
    const long long t0 = clock64();
    unsigned long long w;
    for (;;) {
        w = *(const volatile unsigned long long*) p;
        if ((unsigned) (w >> 32) == tag) break;
        if (clock64() - t0 > 4000000000LL) { atomicOr(err, 1u); break; }
    }
    const unsigned lo = (unsigned) w;
    return __half22float2(*reinterpret_cast<const __half2*>(&lo));
}
__device__ __forceinline__ int clo(int k) { return k * NP / NCARD; }   // in pairs
__device__ __forceinline__ int chi(int k) { return (k + 1) * NP / NCARD; }
__device__ __forceinline__ float2 add2(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }

// this card's addend for element (t, i): x, or the routed experts' weighted rows plus the gated shared row
__device__ __forceinline__ float ring_x(const float* x, const RingMoe& m, int T, int t, int i) {
    if (!m.part) return x[(size_t) t * N + i];
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) s = fmaf(m.topw[t * TOPK + k], m.part[((size_t) t * TOPK + k) * N + i], s);
    return fmaf(sigm(m.logits[(size_t) t * (NEXP + 1) + NEXP]), m.part[((size_t) T * TOPK + t) * N + i], s);
}
__device__ __forceinline__ float2 ring_x2(const float* x, const RingMoe& m, int T, int t, int p) {
    return make_float2(ring_x(x, m, T, t, 2 * p), ring_x(x, m, T, t, 2 * p + 1));
}

template <bool F32>
__global__ void k_ring(Ring r, float* x, int T, const unsigned* tagp, int call, RingMoe m) {
    constexpr int W = F32 ? 2 : 1;   // words per pair
    auto put = [&](unsigned long long* p, float2 v, unsigned tg) {
        if constexpr (F32) rput32(p, v, tg, r.err);
        else rput(p, v, tg, r.err);
    };
    auto take = [&](const unsigned long long* p, unsigned tg) {
        if constexpr (F32) return make_float2(rtake1(p, tg, r.err), rtake1(p + 1, tg, r.err));
        else return rtake(p, tg, r.err);
    };
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int n = gridDim.x * blockDim.x, tid = blockIdx.x * blockDim.x + threadIdx.x, g = r.card;
    // two buffer sets, alternating by tag: a card can start sum k+1 before a peer has drained sum k, never k+2
    const size_t in_set = (size_t) RSTEPS * r.rows * RCH * W, ag_set = (size_t) r.rows * N * W;
    unsigned long long* in = (unsigned long long*) r.in + (tag & 1) * in_set;
    unsigned long long* nin = (unsigned long long*) r.next_in + (tag & 1) * in_set;
    unsigned long long* ag = (unsigned long long*) r.ag + (tag & 1) * ag_set;
    unsigned long long* nag = (unsigned long long*) r.next_ag + (tag & 1) * ag_set;
    auto slot = [&](unsigned long long* b, int s, int t, int i) { return b + (((size_t) s * r.rows + t) * RCH + i) * W; };
    {   // step 0: my part of chunk g to g+1
        const int lo = clo(g), len = chi(g) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, i = e % len;
            put(slot(nin, 0, t, i), ring_x2(x, m, T, t, lo + i), tag);
        }
    }
#pragma unroll
    for (int s = 1; s < RSTEPS; ++s) {   // step s: chunk g-s arrived with s parts; add mine, on to g+1
        const int c = (g + NCARD - s) % NCARD, lo = clo(c), len = chi(c) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, i = e % len;
            const float2 a = take(slot(in, s - 1, t, i), tag);
            put(slot(nin, s, t, i), add2(a, ring_x2(x, m, T, t, lo + i)), tag);
        }
    }
    {   // step NCARD - 1: chunk g+1 with the other cards' parts; add mine: finished. Keep it, send it on
        const int c = (g + 1) % NCARD, lo = clo(c), len = chi(c) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, i = e % len;
            const float2 a = take(slot(in, RSTEPS - 1, t, i), tag);
            const float2 v = add2(a, ring_x2(x, m, T, t, lo + i));
            put(ag + ((size_t) t * NP + lo + i) * W, v, tag);
            put(nag + ((size_t) t * NP + lo + i) * W, v, tag);
        }
    }
#pragma unroll
    for (int f = 1; f < RSTEPS; ++f) {   // chunk g-f+1 arrived finished from g-1: forward it (none on two cards)
        const int c = (g + NCARD - f + 1) % NCARD, lo = clo(c), len = chi(c) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, i = e % len;
            put(nag + ((size_t) t * NP + lo + i) * W, take(ag + ((size_t) t * NP + lo + i) * W, tag), tag);
        }
    }
    // everything: written back into x
    for (int e = tid; e < T * NP; e += n) {
        const float2 v = take(ag + (size_t) e * W, tag);
        x[2 * e] = v.x;
        x[2 * e + 1] = v.y;
    }
}

// The window sum in ONE hop (NCARD > 2, fp16 words): every card writes its addend of every (row, pair) once, as a tagged word, into its own host
// mailbox ([2 sets][MAXT][NP] words, inside the ring's `in` buffer), then reads the other cards' words and adds all NCARD values in card order 0 ..
// NCARD - 1 in fp32 (its own addend rounded to fp16 first, as the others see it): every card gets the same sum, with one fp16 rounding per addend
// instead of the ring's NCARD - 1. A tagged word is its own valid flag, so there is no fence and no flag write; 2 (NCARD - 1) hops of a cross-card
// round trip (13-20 us each on HIP) become one.
__global__ void k_ring_a2a(Ring r, float* x, int T, const unsigned* tagp, int call, RingMoe m) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card, n = gridDim.x * blockDim.x, tid = blockIdx.x * blockDim.x + threadIdx.x;
    static_assert(NCARD < 3 || NP <= 2 * (NCARD - 1) * RCH, "the one-hop sum's mailbox (2 sets x MAXT x NP words) must fit the ring's receive buffer");
    const size_t set_sz = (size_t) MAXT * NP;
    unsigned long long* mine = (unsigned long long*) r.in + (tag & 1) * set_sz;
    for (int e = tid; e < T * NP; e += n) {
        if (*(volatile const unsigned*) r.err & 1u) return;   // a peer never came: do not wait out every element's timeout
        const int t = e / NP, p = e % NP;
        const float2 v = ring_x2(x, m, T, t, p);
        if (!(fabsf(v.x) <= RING_MAX && fabsf(v.y) <= RING_MAX)) atomicOr(r.err, 2u);   // out of range (or NaN)
        const __half2 h = __floats2half2_rn(v.x, v.y);
        *(volatile unsigned long long*) (mine + e) = (unsigned long long) *reinterpret_cast<const unsigned*>(&h) | ((unsigned long long) tag << 32);   // volatile: system-coherent, as the ring's words
        float2 sum = make_float2(0.f, 0.f);
#pragma unroll
        for (int src = 0; src < NCARD; ++src) {
            const float2 w = src == g ? __half22float2(h) : rtake((const unsigned long long*) r.peer_in[src] + (tag & 1) * set_sz + e, tag, r.err);
            sum = src == 0 ? w : add2(sum, w);
        }
        x[2 * e] = sum.x;
        x[2 * e + 1] = sum.y;
    }
}

// 3-card NUMA-aware socket-local hierarchical all-reduce (NCARD == 3, zero CUDA peer API calls, 0 spills):
//   - Phase 1: Socket-2 local reduce (local_leaf -> local_leader in Node-B RAM) while remote_root writes to Node-A RAM.
//   - Phase 2: 1 UPI round-trip (local_leader <-> remote_root in Node-A RAM) + local Socket-2 broadcast in Node-B RAM.
// All 3 cards observe bit-identical FP16-rounded final sums.
__global__ void __launch_bounds__(256) k_ring_hier3(Ring r, float* x, int T, const unsigned* tagp, int call, RingMoe m) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int n = gridDim.x * blockDim.x, tid = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t slot = (size_t) MAXT * NP;
    const size_t set_off = (size_t) (tag & 1u) * 2 * slot;
    unsigned long long* s2_in = (unsigned long long*) r.s2_local + set_off;
    unsigned long long* s2_out = s2_in + slot;
    unsigned long long* upi_r2l = (unsigned long long*) r.upi_xchg + set_off;
    unsigned long long* upi_l2r = upi_r2l + slot;
    const int role = r.hier3_role;
    for (int e = tid; e < T * NP; e += n) {
        if (*(volatile const unsigned*) r.err & 1u) return;
        const int t = e / NP, p = e % NP;
        const float2 v = ring_x2(x, m, T, t, p);
        if (!(fabsf(v.x) <= RING_MAX && fabsf(v.y) <= RING_MAX)) atomicOr(r.err, 2u);
        const __half2 h = __floats2half2_rn(v.x, v.y);
        const unsigned long long word =
            (unsigned long long) *reinterpret_cast<const unsigned*>(&h) | ((unsigned long long) tag << 32);
        float2 out_v;
        if (role == 1) {
            *(volatile unsigned long long*) (upi_r2l + e) = word;
            const float2 s2 = rtake(upi_l2r + e, tag, r.err);
            const float2 sum = add2(__half22float2(h), s2);
            out_v = __half22float2(__floats2half2_rn(sum.x, sum.y));
        } else if (role == 2) {
            const float2 leaf = rtake(s2_in + e, tag, r.err);
            const float2 s2 = add2(__half22float2(h), leaf);
            if (!(fabsf(s2.x) <= RING_MAX && fabsf(s2.y) <= RING_MAX)) atomicOr(r.err, 2u);
            const __half2 h_s2 = __floats2half2_rn(s2.x, s2.y);
            *(volatile unsigned long long*) (upi_l2r + e) =
                (unsigned long long) *reinterpret_cast<const unsigned*>(&h_s2) | ((unsigned long long) tag << 32);
            const float2 root = rtake(upi_r2l + e, tag, r.err);
            const float2 sum = add2(root, __half22float2(h_s2));
            const __half2 h_fin = __floats2half2_rn(sum.x, sum.y);
            *(volatile unsigned long long*) (s2_out + e) =
                (unsigned long long) *reinterpret_cast<const unsigned*>(&h_fin) | ((unsigned long long) tag << 32);
            out_v = __half22float2(h_fin);
        } else {
            *(volatile unsigned long long*) (s2_in + e) = word;
            out_v = rtake(s2_out + e, tag, r.err);
        }
        x[2 * e] = out_v.x;
        x[2 * e + 1] = out_v.y;
    }
}

__device__ __forceinline__ float2 rtake_peer(const unsigned long long* p, unsigned tag, unsigned* err) {
    const long long t0 = clock64();
    unsigned long long w;
    for (;;) {
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        w = peer_ld_u64(p);
#else
        w = *(const volatile unsigned long long*) p;
#endif
        if ((unsigned) (w >> 32) == tag) break;
        if (clock64() - t0 > 4000000000LL) { atomicOr(err, 1u); break; }
    }
    const unsigned lo = (unsigned) w;
    return __half22float2(*reinterpret_cast<const __half2*>(&lo));
}

// The window sum in ONE hop with the words PUSHED into the other cards' device memory (FNX_PEER): every card stores its tagged word of each (row, pair) into
// slot [source = this card] of every other card's mailbox (a posted remote store, no cache to go stale), then reads its own mailbox (local memory) for the
// others' words and adds all NCARD values in card order.
__global__ void k_ring_a2a_push(Ring r, float* x, int T, const unsigned* tagp, int call, RingMoe m) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card, n = gridDim.x * blockDim.x, tid = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t slot = (size_t) MAXT * NP, set_sz = (size_t) NCARD * slot;
    const size_t off = (size_t) (tag & 1) * set_sz;
    unsigned long long* mine = (unsigned long long*) r.pk + off;
    for (int e = tid; e < T * NP; e += n) {
        if (*(volatile const unsigned*) r.err & 1u) return;   // a peer never came: do not wait out every element's timeout
        const int t = e / NP, p = e % NP;
        const float2 v = ring_x2(x, m, T, t, p);
        if (!(fabsf(v.x) <= RING_MAX && fabsf(v.y) <= RING_MAX)) atomicOr(r.err, 2u);   // out of range (or NaN)
        const __half2 h = __floats2half2_rn(v.x, v.y);
        const unsigned long long word = (unsigned long long) *reinterpret_cast<const unsigned*>(&h) | ((unsigned long long) tag << 32);
#pragma unroll
        for (int d = 0; d < NCARD; ++d)
            if (d != g) {
                unsigned long long* dst = (unsigned long long*) r.peer_pk[d] + off + (size_t) g * slot + e;
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
                peer_st_u64(dst, word);
#else
                *(volatile unsigned long long*) dst = word;
#endif
            }
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        __threadfence_system();
#endif
        float2 sum = make_float2(0.f, 0.f);
#pragma unroll
        for (int src = 0; src < NCARD; ++src) {
            const float2 w = src == g ? __half22float2(h) : rtake_peer(mine + (size_t) src * slot + e, tag, r.err);
            sum = src == 0 ? w : add2(sum, w);
        }
        x[2 * e] = sum.x;
        x[2 * e + 1] = sum.y;
    }
}

#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
// Vectorized float4 pair (8 contiguous floats, 16-byte aligned at i = 8*v) local addend:
// 0-ULP bit-exact with 8 calls to ring_x (identical fmaf order k=0..TOPK-1 + shared gate),
// replacing 8*(TOPK+1) scalar loads and 8x sigm() with 2*(TOPK+1) float4 loads and 1x sigm().
__device__ __forceinline__ void ring_x8(const float* x, const RingMoe& m, int T, int t, int i, float4& a, float4& b) {
    if (!m.part) {
        const float* xp = x + (size_t) t * N + i;
        a = *reinterpret_cast<const float4*>(xp);
        b = *reinterpret_cast<const float4*>(xp + 4);
        return;
    }
    a = make_float4(0.f, 0.f, 0.f, 0.f);
    b = make_float4(0.f, 0.f, 0.f, 0.f);
    const float* topw_t = m.topw + t * TOPK;
    const float* part_t = m.part + (size_t) t * TOPK * N + i;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        const float w = topw_t[k];
        const float* pp = part_t + (size_t) k * N;
        const float4 p0 = *reinterpret_cast<const float4*>(pp);
        a.x = fmaf(w, p0.x, a.x);
        a.y = fmaf(w, p0.y, a.y);
        a.z = fmaf(w, p0.z, a.z);
        a.w = fmaf(w, p0.w, a.w);
        const float4 p1 = *reinterpret_cast<const float4*>(pp + 4);
        b.x = fmaf(w, p1.x, b.x);
        b.y = fmaf(w, p1.y, b.y);
        b.z = fmaf(w, p1.z, b.z);
        b.w = fmaf(w, p1.w, b.w);
    }
    const float sw = sigm(m.logits[(size_t) t * (NEXP + 1) + NEXP]);
    const float* sp = m.part + ((size_t) T * TOPK + t) * N + i;
    const float4 s0 = *reinterpret_cast<const float4*>(sp);
    a.x = fmaf(sw, s0.x, a.x);
    a.y = fmaf(sw, s0.y, a.y);
    a.z = fmaf(sw, s0.z, a.z);
    a.w = fmaf(sw, s0.w, a.w);
    const float4 s1 = *reinterpret_cast<const float4*>(sp + 4);
    b.x = fmaf(sw, s1.x, b.x);
    b.y = fmaf(sw, s1.y, b.y);
    b.z = fmaf(sw, s1.z, b.z);
    b.w = fmaf(sw, s1.w, b.w);
}

// Vectorized float4 (4 contiguous floats, 16-byte aligned at i = 4*v) local addend for exact-FP32 P2P:
// 0-ULP bit-exact with 4 calls to ring_x (identical fmaf order k=0..TOPK-1 + shared gate).
__device__ __forceinline__ float4 ring_x4(const float* x, const RingMoe& m, int T, int t, int i) {
    if (!m.part) return *reinterpret_cast<const float4*>(x + (size_t) t * N + i);
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    const float* topw_t = m.topw + t * TOPK;
    const float* part_t = m.part + (size_t) t * TOPK * N + i;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        const float w = topw_t[k];
        const float4 p0 = *reinterpret_cast<const float4*>(part_t + (size_t) k * N);
        a.x = fmaf(w, p0.x, a.x);
        a.y = fmaf(w, p0.y, a.y);
        a.z = fmaf(w, p0.z, a.z);
        a.w = fmaf(w, p0.w, a.w);
    }
    const float sw = sigm(m.logits[(size_t) t * (NEXP + 1) + NEXP]);
    const float4 s0 = *reinterpret_cast<const float4*>(m.part + ((size_t) T * TOPK + t) * N + i);
    a.x = fmaf(sw, s0.x, a.x);
    a.y = fmaf(sw, s0.y, a.y);
    a.z = fmaf(sw, s0.z, a.z);
    a.w = fmaf(sw, s0.w, a.w);
    return a;
}

__device__ __forceinline__ float4 add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
__device__ __forceinline__ uint4 pack_f32x8_to_u4(float2 s0, float2 s1, float2 s2, float2 s3, unsigned* err) {
    if (!(fabsf(s0.x) <= RING_MAX && fabsf(s0.y) <= RING_MAX &&
          fabsf(s1.x) <= RING_MAX && fabsf(s1.y) <= RING_MAX &&
          fabsf(s2.x) <= RING_MAX && fabsf(s2.y) <= RING_MAX &&
          fabsf(s3.x) <= RING_MAX && fabsf(s3.y) <= RING_MAX)) {
        atomicOr(err, 2u);
    }
    const __half2 h0 = __floats2half2_rn(s0.x, s0.y);
    const __half2 h1 = __floats2half2_rn(s1.x, s1.y);
    const __half2 h2 = __floats2half2_rn(s2.x, s2.y);
    const __half2 h3 = __floats2half2_rn(s3.x, s3.y);
    uint4 out;
    out.x = *reinterpret_cast<const unsigned*>(&h0);
    out.y = *reinterpret_cast<const unsigned*>(&h1);
    out.z = *reinterpret_cast<const unsigned*>(&h2);
    out.w = *reinterpret_cast<const unsigned*>(&h3);
    return out;
}

// Vectorized float4 local addend for 2-chunk packed MoE part (MG14):
//   half == 0: routed pairs [0..P) at m.part + (t*TOPK + k) * (N/2) + i_half
//   half == 1: routed pairs [0..P) at m.part + P * (N/2) + (t*TOPK + k) * (N/2) + i_half
//   shared expert: m.part + (P + t) * N + half * (N/2) + i_half
// 0-ULP bit-exact with ring_x4.
__device__ __forceinline__ float4 ring_x4_half(const RingMoe& m, int T, int t, int half, int i_half) {
    constexpr int NH = N / 2;
    const size_t P = (size_t) T * TOPK;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    const float* topw_t = m.topw + t * TOPK;
    const float* part_t = m.part + (size_t) half * P * NH + (size_t) t * TOPK * NH + i_half;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        const float w = topw_t[k];
        const float4 p0 = *reinterpret_cast<const float4*>(part_t + (size_t) k * NH);
        a.x = fmaf(w, p0.x, a.x);
        a.y = fmaf(w, p0.y, a.y);
        a.z = fmaf(w, p0.z, a.z);
        a.w = fmaf(w, p0.w, a.w);
    }
    const float sw = sigm(m.logits[(size_t) t * (NEXP + 1) + NEXP]);
    const float4 s0 = *reinterpret_cast<const float4*>(m.part + (P + (size_t) t) * N + (size_t) half * NH + i_half);
    a.x = fmaf(sw, s0.x, a.x);
    a.y = fmaf(sw, s0.y, a.y);
    a.z = fmaf(sw, s0.z, a.z);
    a.w = fmaf(sw, s0.w, a.w);
    return a;
}
// Emit peer doorbells with minimal fences:
//   - NCARD == 2 (1 peer): single st.release.sys (1 fence, ZERO CCTL.IVALL on send!).
//   - NCARD > 2  (3+ peers): ONE fence.acq_rel.sys followed by (NCARD-1) parallel st.relaxed.sys in XOR order.
template <typename FlagPtrFn>
__device__ __forceinline__ void peer_emit_doorbells(const Ring& r, int g, unsigned tag, FlagPtrFn flag_ptr) {
    if constexpr (NCARD == 2) {
        const int d = g ^ 1;
        peer_st_release_u32(flag_ptr(r.peer_pk[d], g), tag);
    } else {
        peer_fence_acq_rel_sys();
#pragma unroll
        for (int s = 1; s < NCARD; ++s) {
            const int d = peer_step_dst(g, s);
            peer_st_relaxed_u32(flag_ptr(r.peer_pk[d], g), tag);
        }
    }
}

// Single-CTA all-peers barrier (PTX 8.x sound):
//   bar.sync -> peer_emit_doorbells (1 fence total!) -> hot-spin ld.acquire.sys bitmask wait -> bar.sync.
// Zero local_done/local_go global atomics, 1 system fence total.
__device__ __forceinline__ void peer_a2a_barrier_1b(const Ring& r, int set, unsigned tag, int hotspin) {
    const int g = r.card;
    auto flag_ptr = [&](void* base, int src) -> unsigned* {
        return reinterpret_cast<unsigned*>(reinterpret_cast<char*>(base) + RING_PK_BASE_BYTES)
               + (((size_t) set * NCARD + (size_t) src) * MAXT) * RING_PK_FLAG_STRIDE_U32;
    };
    __syncthreads();
    if (threadIdx.x == 0) {
        peer_emit_doorbells(r, g, tag, flag_ptr);
        const long long t0 = clock64();
        unsigned pending = ((1u << NCARD) - 1u) & ~(1u << g);
        int spin = 0;
        while (pending) {
#pragma unroll
            for (int s = 1; s < NCARD; ++s) {
                const int src = peer_step_dst(g, s);
                if ((pending & (1u << src)) && peer_ld_acquire_u32(flag_ptr(r.pk, src)) == tag) {
                    pending &= ~(1u << src);
                }
            }
            if (!pending) break;
            if (clock64() - t0 > 4000000000LL) {
                atomicOr(r.err, 1u);
                break;
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            if (++spin > hotspin) __nanosleep(32);
#endif
        }
    }
    __syncthreads();
}

// Multi-CTA single-doorbell all-peers barrier (PTX 8.x mixed-scope transitivity sound):
//   Non-last CTAs synchronize with leader via atom.acq_rel.gpu (no per-CTA system fence).
//   Single leader CTA calls peer_emit_doorbells (1 fence total!), polls all peers via ld.acquire.sys,
//   and releases local_go via st.release.gpu.
__device__ __forceinline__ void peer_a2a_barrier_mc(const Ring& r, int set, unsigned tag, int hotspin) {
    const int g = r.card;
    auto flag_ptr = [&](void* base, int src) -> unsigned* {
        return reinterpret_cast<unsigned*>(reinterpret_cast<char*>(base) + RING_PK_BASE_BYTES)
               + (((size_t) set * NCARD + (size_t) src) * MAXT) * RING_PK_FLAG_STRIDE_U32;
    };
    unsigned* sync_base = reinterpret_cast<unsigned*>(reinterpret_cast<char*>(r.pk) + RING_PK_BASE_BYTES + RING_PK_FLAG_BYTES);
    unsigned* local_done = sync_base + (size_t) (set * 2 + 0) * RING_PK_FLAG_STRIDE_U32;
    unsigned* local_go = sync_base + (size_t) (set * 2 + 1) * RING_PK_FLAG_STRIDE_U32;

    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned arrived = local_atomic_add_acq_rel_gpu(local_done, 1u);
        if (arrived == (unsigned) (gridDim.x - 1)) {
            local_st_relaxed_gpu_u32(local_done, 0u);
            peer_emit_doorbells(r, g, tag, flag_ptr);
            const long long t0 = clock64();
            unsigned pending = ((1u << NCARD) - 1u) & ~(1u << g);
            int spin = 0;
            while (pending) {
#pragma unroll
                for (int s = 1; s < NCARD; ++s) {
                    const int src = peer_step_dst(g, s);
                    if ((pending & (1u << src)) && peer_ld_acquire_u32(flag_ptr(r.pk, src)) == tag) {
                        pending &= ~(1u << src);
                    }
                }
                if (!pending) break;
                if (clock64() - t0 > 4000000000LL) {
                    atomicOr(r.err, 1u);
                    break;
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                if (++spin > hotspin) __nanosleep(32);
#endif
            }
            local_st_release_gpu_u32(local_go, tag);
        } else {
            const long long t0 = clock64();
            int spin = 0;
            while (local_ld_acquire_gpu_u32(local_go) != tag) {
                if (clock64() - t0 > 4500000000LL) {
                    atomicOr(r.err, 1u);
                    break;
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                if (++spin > hotspin) __nanosleep(32);
#endif
            }
        }
    }
    __syncthreads();
}

// One-hop all-reduce v2 per-row fallback (CUDA PLX P2P, FP16-wire):
// Vectorized uint4 (8x FP16 = 16 B) XOR-staggered push + single-fence relaxed doorbells, 0-spill, 0-ULP bit-exact.
__global__ void __launch_bounds__(256)
k_ring_a2a_push_v2(Ring r, float* x, int T, const unsigned* tagp, int call, RingMoe m, int hotspin) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card;
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int set = (int) (tag & 1u);
    static_assert(N % 8 == 0, "N must be a multiple of 8 for uint4 FP16 P2P push");
    constexpr int NVEC = N / 8;  // 256 for Qwen4 N=2048 (1 iter), 320 for Flash-Next N=2560 (2 iters)
    constexpr int NITERS = (NVEC + 255) / 256;
    static_assert(NITERS <= 2, "NVEC must fit 2 iterations of 256 threads");
    constexpr size_t slot_v = (size_t) MAXT * NVEC;
    constexpr size_t set_v = (size_t) NCARD * slot_v;

    auto flag_ptr = [&](void* base, int src) -> unsigned* {
        return reinterpret_cast<unsigned*>(reinterpret_cast<char*>(base) + RING_PK_BASE_BYTES)
               + (((size_t) set * NCARD + (size_t) src) * MAXT + (size_t) t) * RING_PK_FLAG_STRIDE_U32;
    };

    auto pack_push = [&](int v, uint4& out_v) {
        if (v < NVEC) {
            float4 a, b;
            ring_x8(x, m, T, t, v * 8, a, b);
            out_v = pack_f32x8_to_u4(make_float2(a.x, a.y), make_float2(a.z, a.w),
                                     make_float2(b.x, b.y), make_float2(b.z, b.w), r.err);
            const size_t off_v = (size_t) set * set_v + (size_t) g * slot_v + (size_t) t * NVEC + (size_t) v;
#pragma unroll
            for (int s = 1; s < NCARD; ++s) {
                const int d = peer_step_dst(g, s);
                peer_st_v4_u32(reinterpret_cast<uint4*>(r.peer_pk[d]) + off_v, out_v);
            }
        }
    };

    uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
    pack_push(tid, v0);
    if constexpr (NITERS >= 2) pack_push(tid + 256, v1);

    __syncthreads();
    if (tid == 0) {
        peer_emit_doorbells(r, g, tag, flag_ptr);
        const long long t0 = clock64();
        unsigned pending = ((1u << NCARD) - 1u) & ~(1u << g);
        int spin = 0;
        while (pending) {
#pragma unroll
            for (int s = 1; s < NCARD; ++s) {
                const int src = peer_step_dst(g, s);
                if ((pending & (1u << src)) && peer_ld_acquire_u32(flag_ptr(r.pk, src)) == tag) {
                    pending &= ~(1u << src);
                }
            }
            if (!pending) break;
            if (clock64() - t0 > 4000000000LL) {
                atomicOr(r.err, 1u);
                break;
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            if (++spin > hotspin) __nanosleep(32);
#endif
        }
    }
    __syncthreads();
    if (*(const volatile unsigned*) r.err & 1u) return;

    const uint4* mine_set = reinterpret_cast<const uint4*>(r.pk) + (size_t) set * set_v;
    auto reduce_store = [&](int v, uint4 my_v) {
        if (v < NVEC) {
            float2 s0 = make_float2(0.f, 0.f), s1 = make_float2(0.f, 0.f);
            float2 s2 = make_float2(0.f, 0.f), s3 = make_float2(0.f, 0.f);
#pragma unroll
            for (int src = 0; src < NCARD; ++src) {
                const uint4 pk = (src == g) ? my_v
                                            : peer_ld_v4_u32(mine_set + (size_t) src * slot_v + (size_t) t * NVEC + (size_t) v);
                const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&pk.x));
                const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&pk.y));
                const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&pk.z));
                const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&pk.w));
                if (src == 0) { s0 = w0; s1 = w1; s2 = w2; s3 = w3; }
                else { s0 = add2(s0, w0); s1 = add2(s1, w1); s2 = add2(s2, w2); s3 = add2(s3, w3); }
            }
            float* dst = x + (size_t) t * N + (size_t) v * 8;
            *reinterpret_cast<float4*>(dst) = make_float4(s0.x, s0.y, s1.x, s1.y);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(s2.x, s2.y, s3.x, s3.y);
        }
    };
    reduce_store(tid, v0);
    if constexpr (NITERS >= 2) reduce_store(tid + 256, v1);
}

// Multi-CTA, single-doorbell, single-fence XOR all-reduce v2 for T=5..16 (CUDA PLX P2P, FP16-wire):
// Eliminates the T=9..16 48-doorbell storm and per-CTA/per-peer serial system fences; 0-spill, 0-ULP bit-exact.
__global__ void __launch_bounds__(256)
k_ring_a2a_push_v2_mc(Ring r, float* x, int T, const unsigned* tagp, int call, RingMoe m, int hotspin) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card;
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    const int set = (int) (tag & 1u);
    static_assert(N % 8 == 0, "N must be a multiple of 8 for uint4 FP16 P2P push");
    constexpr int NVEC = N / 8;
    constexpr size_t slot_v = (size_t) MAXT * NVEC;
    constexpr size_t set_v = (size_t) NCARD * slot_v;

    const int total = T * NVEC;
    uint4 my_v = make_uint4(0u, 0u, 0u, 0u);
    if (e < total) {
        const int t = e / NVEC;
        const int v = e - t * NVEC;
        float4 a, b;
        ring_x8(x, m, T, t, v * 8, a, b);
        my_v = pack_f32x8_to_u4(make_float2(a.x, a.y), make_float2(a.z, a.w),
                                make_float2(b.x, b.y), make_float2(b.z, b.w), r.err);
        const size_t off_v = (size_t) set * set_v + (size_t) g * slot_v + (size_t) e;
#pragma unroll
        for (int s = 1; s < NCARD; ++s) {
            const int d = peer_step_dst(g, s);
            peer_st_v4_u32(reinterpret_cast<uint4*>(r.peer_pk[d]) + off_v, my_v);
        }
    }

    peer_a2a_barrier_mc(r, set, tag, hotspin);
    if (*(const volatile unsigned*) r.err & 1u) return;

    if (e < total) {
        const uint4* mine_set = reinterpret_cast<const uint4*>(r.pk) + (size_t) set * set_v;
        float2 s0 = make_float2(0.f, 0.f), s1 = make_float2(0.f, 0.f);
        float2 s2 = make_float2(0.f, 0.f), s3 = make_float2(0.f, 0.f);
#pragma unroll
        for (int src = 0; src < NCARD; ++src) {
            const uint4 pk = (src == g) ? my_v
                                        : peer_ld_v4_u32(mine_set + (size_t) src * slot_v + (size_t) e);
            const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&pk.x));
            const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&pk.y));
            const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&pk.z));
            const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&pk.w));
            if (src == 0) { s0 = w0; s1 = w1; s2 = w2; s3 = w3; }
            else { s0 = add2(s0, w0); s1 = add2(s1, w1); s2 = add2(s2, w2); s3 = add2(s3, w3); }
        }
        float* dst = x + (size_t) e * 8;
        *reinterpret_cast<float4*>(dst) = make_float4(s0.x, s0.y, s1.x, s1.y);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(s2.x, s2.y, s3.x, s3.y);
    }
}

// Single-CTA, zero-spill, single-fence XOR all-reduce v2 for T=1..4 (CUDA PLX P2P, FP16-wire):
// Explicit scalar register slots (0 B STACK / 0 B LOCAL), vectorized ring_x8, zero local_done/local_go atomics,
// ONE send fence + XOR relaxed doorbells + ONE recv fence; 0-ULP bit-exact with k_ring_a2a_push_v2.
template <int MAX_IT>
__global__ void __launch_bounds__(1024)
k_ring_a2a_push_v2_1b(Ring r, float* x, int T, const unsigned* tagp, int call, RingMoe m, int hotspin) {
    static_assert(MAX_IT >= 1 && MAX_IT <= 3, "MAX_IT must be 1..3");
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card;
    const int tid = threadIdx.x;
    const int nth = blockDim.x;
    const int set = (int) (tag & 1u);
    static_assert(N % 8 == 0, "N must be a multiple of 8 for uint4 FP16 P2P push");
    constexpr int NVEC = N / 8;
    constexpr size_t slot_v = (size_t) MAXT * NVEC;
    constexpr size_t set_v = (size_t) NCARD * slot_v;
    const int total = T * NVEC;

    auto pack_push = [&](int e, uint4& out_v) {
        if (e < total) {
            const int t = e / NVEC;
            const int v = e - t * NVEC;
            float4 a, b;
            ring_x8(x, m, T, t, v * 8, a, b);
            out_v = pack_f32x8_to_u4(make_float2(a.x, a.y), make_float2(a.z, a.w),
                                     make_float2(b.x, b.y), make_float2(b.z, b.w), r.err);
            const size_t off_v = (size_t) set * set_v + (size_t) g * slot_v + (size_t) e;
#pragma unroll
            for (int s = 1; s < NCARD; ++s) {
                const int d = peer_step_dst(g, s);
                peer_st_v4_u32(reinterpret_cast<uint4*>(r.peer_pk[d]) + off_v, out_v);
            }
        }
    };

    uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 v2 = make_uint4(0u, 0u, 0u, 0u);
    pack_push(tid, v0);
    if constexpr (MAX_IT >= 2) pack_push(tid + nth, v1);
    if constexpr (MAX_IT >= 3) pack_push(tid + 2 * nth, v2);

    peer_a2a_barrier_1b(r, set, tag, hotspin);
    if (*(const volatile unsigned*) r.err & 1u) return;

    const uint4* mine_set = reinterpret_cast<const uint4*>(r.pk) + (size_t) set * set_v;
    auto reduce_store = [&](int e, uint4 my_v) {
        if (e < total) {
            float2 s0 = make_float2(0.f, 0.f), s1 = make_float2(0.f, 0.f);
            float2 s2 = make_float2(0.f, 0.f), s3 = make_float2(0.f, 0.f);
#pragma unroll
            for (int src = 0; src < NCARD; ++src) {
                const uint4 pk = (src == g) ? my_v
                                            : peer_ld_v4_u32(mine_set + (size_t) src * slot_v + (size_t) e);
                const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&pk.x));
                const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&pk.y));
                const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&pk.z));
                const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&pk.w));
                if (src == 0) { s0 = w0; s1 = w1; s2 = w2; s3 = w3; }
                else { s0 = add2(s0, w0); s1 = add2(s1, w1); s2 = add2(s2, w2); s3 = add2(s3, w3); }
            }
            float* dst = x + (size_t) e * 8;
            *reinterpret_cast<float4*>(dst) = make_float4(s0.x, s0.y, s1.x, s1.y);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(s2.x, s2.y, s3.x, s3.y);
        }
    };
    reduce_store(tid, v0);
    if constexpr (MAX_IT >= 2) reduce_store(tid + nth, v1);
    if constexpr (MAX_IT >= 3) reduce_store(tid + 2 * nth, v2);
}

// Exact-FP32 reduction across NCARD cards:
//   - NCARD == 4: balanced pairwise tree (v[p0] + v[p1]) + (v[q0] + v[q1]) — 0-ULP bit-identical across
//     flat 1-CTA (T<=2), flat multi-CTA, per-row fallback, and 3-phase PIX-RS/PXB-Exch/PIX-AG (T>=3),
//     giving zero speculative divergence between T=1/2 draft and T=7 verify + lower FP32 rounding error!
//   - NCARD != 4: deterministic card order 0..NCARD-1.
__device__ __forceinline__ float4 peer_reduce_f32(const Ring& r, const uint4* mine_set, size_t slot_v32, size_t idx, float4 my_f) {
    const int g = r.card;
    if constexpr (NCARD == 4) {
        const int p = (r.pix_peer >= 0) ? r.pix_peer : (g ^ 1);
        const int q = (r.pxb_peer >= 0) ? r.pxb_peer : (g ^ 2);
        const int o = 6 - g - p - q;
        const float4 fp = u4_to_f4(peer_ld_v4_u32(mine_set + (size_t) p * slot_v32 + idx));
        const float4 fq = u4_to_f4(peer_ld_v4_u32(mine_set + (size_t) q * slot_v32 + idx));
        const float4 fo = u4_to_f4(peer_ld_v4_u32(mine_set + (size_t) o * slot_v32 + idx));
        const float4 s_gp = (g < p) ? add4(my_f, fp) : add4(fp, my_f);
        const float4 s_qo = (q < o) ? add4(fq, fo) : add4(fo, fq);
        return (g < q) ? add4(s_gp, s_qo) : add4(s_qo, s_gp);
    } else {
        float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int src = 0; src < NCARD; ++src) {
            const float4 w = (src == g) ? my_f
                                        : u4_to_f4(peer_ld_v4_u32(mine_set + (size_t) src * slot_v32 + idx));
            sum = (src == 0) ? w : add4(sum, w);
        }
        return sum;
    }
}

// ---------------------------------------------------------------- Exact-FP32 PLX P2P AllReduce (0-spill, 0 FP16 rounding)
// Single-CTA, zero-spill, single-fence XOR Exact-FP32 AllReduce (T=1..2 on Qwen4: 1 float4/thread; MAX_IT=2 up to T=4).
// 0-ULP bit-exact across all cards and across all T=1..16 (matches k_ring_hier3_f32_mc bit-for-bit on NCARD==4).
template <int MAX_IT>
__global__ void __launch_bounds__(1024)
k_ring_a2a_f32_1b(Ring r, float* x, int T, const unsigned* tagp, int call, RingMoe m, int hotspin) {
    static_assert(MAX_IT >= 1 && MAX_IT <= 2, "MAX_IT must be 1..2");
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card;
    const int tid = threadIdx.x;
    const int nth = blockDim.x;
    const int set = (int) (tag & 1u);
    static_assert(N % 4 == 0, "N must be a multiple of 4 for float4 FP32 P2P push");
    constexpr int NVEC32 = N / 4;
    constexpr size_t slot_v32 = (size_t) MAXT * NVEC32;
    constexpr size_t set_v32 = (size_t) NCARD * slot_v32;
    static_assert((size_t) 2 * set_v32 * sizeof(uint4) == RING_PK_BASE_BYTES, "FP32 payload matches RING_PK_BASE_BYTES");
    const int total = T * NVEC32;

    auto load_push = [&](int e, float4& out_f) {
        if (e < total) {
            const int t = e / NVEC32;
            const int v = e - t * NVEC32;
            out_f = ring_x4(x, m, T, t, v * 4);
            if (!(isfinite(out_f.x) && isfinite(out_f.y) && isfinite(out_f.z) && isfinite(out_f.w))) {
                atomicOr(r.err, 2u);
            }
            const uint4 pk = f4_to_u4(out_f);
            const size_t off_v = (size_t) set * set_v32 + (size_t) g * slot_v32 + (size_t) e;
#pragma unroll
            for (int s = 1; s < NCARD; ++s) {
                const int d = peer_step_dst(g, s);
                peer_st_v4_u32(reinterpret_cast<uint4*>(r.peer_pk[d]) + off_v, pk);
            }
        }
    };

    float4 f0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 f1 = make_float4(0.f, 0.f, 0.f, 0.f);
    load_push(tid, f0);
    if constexpr (MAX_IT >= 2) load_push(tid + nth, f1);

    peer_a2a_barrier_1b(r, set, tag, hotspin);
    if (*(const volatile unsigned*) r.err & 1u) return;

    const uint4* mine_set = reinterpret_cast<const uint4*>(r.pk) + (size_t) set * set_v32;
    auto reduce_store = [&](int e, float4 my_f) {
        if (e < total) {
            *reinterpret_cast<float4*>(x + (size_t) e * 4) = peer_reduce_f32(r, mine_set, slot_v32, (size_t) e, my_f);
        }
    };
    reduce_store(tid, f0);
    if constexpr (MAX_IT >= 2) reduce_store(tid + nth, f1);
}

// Multi-CTA, single-doorbell, single-fence XOR Exact-FP32 AllReduce (1 float4/thread, 0-spill).
__global__ void __launch_bounds__(512)
k_ring_a2a_f32_mc(Ring r, float* x, int T, const unsigned* tagp, int call, RingMoe m, int hotspin) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card;
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    const int set = (int) (tag & 1u);
    static_assert(N % 4 == 0, "N must be a multiple of 4 for float4 FP32 P2P push");
    constexpr int NVEC32 = N / 4;
    constexpr size_t slot_v32 = (size_t) MAXT * NVEC32;
    constexpr size_t set_v32 = (size_t) NCARD * slot_v32;
    const int total = T * NVEC32;

    float4 my_f = make_float4(0.f, 0.f, 0.f, 0.f);
    if (e < total) {
        const int t = e / NVEC32;
        const int v = e - t * NVEC32;
        my_f = ring_x4(x, m, T, t, v * 4);
        if (!(isfinite(my_f.x) && isfinite(my_f.y) && isfinite(my_f.z) && isfinite(my_f.w))) {
            atomicOr(r.err, 2u);
        }
        const uint4 pk = f4_to_u4(my_f);
        const size_t off_v = (size_t) set * set_v32 + (size_t) g * slot_v32 + (size_t) e;
#pragma unroll
        for (int s = 1; s < NCARD; ++s) {
            const int d = peer_step_dst(g, s);
            peer_st_v4_u32(reinterpret_cast<uint4*>(r.peer_pk[d]) + off_v, pk);
        }
    }

    peer_a2a_barrier_mc(r, set, tag, hotspin);
    if (*(const volatile unsigned*) r.err & 1u) return;

    if (e < total) {
        const uint4* mine_set = reinterpret_cast<const uint4*>(r.pk) + (size_t) set * set_v32;
        *reinterpret_cast<float4*>(x + (size_t) e * 4) = peer_reduce_f32(r, mine_set, slot_v32, (size_t) e, my_f);
    }
}

// MG14: Disjoint half-vector flat exact-FP32 barrier & AllReduce for 2-chunk moe_down <-> ring_sum overlap (TP2 & TP4).
__device__ __forceinline__ void peer_a2a_barrier_mc_half(const Ring& r, int set, int half, unsigned tag, int hotspin) {
    const int g = r.card;
    auto flag_ptr = [&](void* base, int src) -> unsigned* {
        return reinterpret_cast<unsigned*>(reinterpret_cast<char*>(base) + RING_PK_BASE_BYTES)
               + (((size_t) set * NCARD + (size_t) src) * MAXT + (size_t) half) * RING_PK_FLAG_STRIDE_U32;
    };
    unsigned* sync_base = reinterpret_cast<unsigned*>(reinterpret_cast<char*>(r.pk) + RING_PK_BASE_BYTES + RING_PK_FLAG_BYTES)
                          + (size_t) half * 12u * RING_PK_FLAG_STRIDE_U32;
    unsigned* local_done = sync_base + (size_t) (set * 2 + 0) * RING_PK_FLAG_STRIDE_U32;
    unsigned* local_go = sync_base + (size_t) (set * 2 + 1) * RING_PK_FLAG_STRIDE_U32;

    __syncthreads();
    if (threadIdx.x == 0) {
        bool is_leader = (gridDim.x == 1);
        if (!is_leader) {
            const unsigned arrived = local_atomic_add_acq_rel_gpu(local_done, 1u);
            if (arrived == (unsigned) (gridDim.x - 1)) {
                local_st_relaxed_gpu_u32(local_done, 0u);
                is_leader = true;
            }
        }
        if (is_leader) {
            peer_emit_doorbells(r, g, tag, flag_ptr);
            const long long t0 = clock64();
            unsigned pending = ((1u << NCARD) - 1u) & ~(1u << g);
            int spin = 0;
            while (pending) {
#pragma unroll
                for (int s = 1; s < NCARD; ++s) {
                    const int src = peer_step_dst(g, s);
                    if ((pending & (1u << src)) && peer_ld_acquire_u32(flag_ptr(r.pk, src)) == tag) {
                        pending &= ~(1u << src);
                    }
                }
                if (!pending) break;
                if (clock64() - t0 > 4000000000LL) {
                    atomicOr(r.err, 1u);
                    break;
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                if (++spin > hotspin) __nanosleep(32);
#endif
            }
            if (gridDim.x > 1) local_st_release_gpu_u32(local_go, tag);
        } else {
            const long long t0 = clock64();
            int spin = 0;
            while (local_ld_acquire_gpu_u32(local_go) != tag) {
                if (clock64() - t0 > 4500000000LL) {
                    atomicOr(r.err, 1u);
                    break;
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                if (++spin > hotspin) __nanosleep(32);
#endif
            }
        }
    }
    __syncthreads();
}

__global__ void __launch_bounds__(512)
k_ring_a2a_f32_half_mc(Ring r, float* x, int T, const unsigned* tagp, int call, int half, RingMoe m, int hotspin) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card;
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    const int set = (int) (tag & 1u);
    static_assert(N % 8 == 0, "N must be a multiple of 8 for half-vector float4 FP32 P2P push");
    constexpr int NVEC32 = N / 4;
    constexpr int NVEC32_H = N / 8;
    constexpr size_t slot_v32 = (size_t) MAXT * NVEC32;
    constexpr size_t slot_v32_h = (size_t) MAXT * NVEC32_H;
    constexpr size_t set_v32 = (size_t) NCARD * slot_v32;
    const int total_h = T * NVEC32_H;
    const size_t e_slot = (size_t) half * slot_v32_h + (size_t) e;

    float4 my_f = make_float4(0.f, 0.f, 0.f, 0.f);
    int t_row = 0, v_col = 0;
    if (e < total_h) {
        t_row = e / NVEC32_H;
        v_col = e - t_row * NVEC32_H;
        my_f = ring_x4_half(m, T, t_row, half, v_col * 4);
        if (!(isfinite(my_f.x) && isfinite(my_f.y) && isfinite(my_f.z) && isfinite(my_f.w))) {
            atomicOr(r.err, 2u);
        }
        const uint4 pk = f4_to_u4(my_f);
        const size_t off_v = (size_t) set * set_v32 + (size_t) g * slot_v32 + e_slot;
#pragma unroll
        for (int s = 1; s < NCARD; ++s) {
            const int d = peer_step_dst(g, s);
            peer_st_v4_u32(reinterpret_cast<uint4*>(r.peer_pk[d]) + off_v, pk);
        }
    }

    peer_a2a_barrier_mc_half(r, set, half, tag, hotspin);
    if (*(const volatile unsigned*) r.err & 1u) return;

    if (e < total_h) {
        const uint4* mine_set = reinterpret_cast<const uint4*>(r.pk) + (size_t) set * set_v32;
        *reinterpret_cast<float4*>(x + (size_t) t_row * N + (size_t) half * (N / 2) + (size_t) v_col * 4) =
            peer_reduce_f32(r, mine_set, slot_v32, e_slot, my_f);
    }
}

// Per-row Exact-FP32 fallback (for huge N > 2560 at high T): single-fence XOR, 0-spill.
__global__ void __launch_bounds__(512)
k_ring_a2a_f32_row(Ring r, float* x, int T, const unsigned* tagp, int call, RingMoe m, int hotspin) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card;
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int set = (int) (tag & 1u);
    constexpr int NVEC32 = N / 4;
    constexpr int NITERS = (NVEC32 + 511) / 512;
    static_assert(NITERS <= 3, "NVEC32 must fit 3 iterations of 512 threads");
    constexpr size_t slot_v32 = (size_t) MAXT * NVEC32;
    constexpr size_t set_v32 = (size_t) NCARD * slot_v32;

    auto flag_ptr = [&](void* base, int src) -> unsigned* {
        return reinterpret_cast<unsigned*>(reinterpret_cast<char*>(base) + RING_PK_BASE_BYTES)
               + (((size_t) set * NCARD + (size_t) src) * MAXT + (size_t) t) * RING_PK_FLAG_STRIDE_U32;
    };

    auto load_push = [&](int v, float4& out_f) {
        if (v < NVEC32) {
            out_f = ring_x4(x, m, T, t, v * 4);
            if (!(isfinite(out_f.x) && isfinite(out_f.y) && isfinite(out_f.z) && isfinite(out_f.w))) {
                atomicOr(r.err, 2u);
            }
            const uint4 pk = f4_to_u4(out_f);
            const size_t off_v = (size_t) set * set_v32 + (size_t) g * slot_v32 + (size_t) t * NVEC32 + (size_t) v;
#pragma unroll
            for (int s = 1; s < NCARD; ++s) {
                const int d = peer_step_dst(g, s);
                peer_st_v4_u32(reinterpret_cast<uint4*>(r.peer_pk[d]) + off_v, pk);
            }
        }
    };

    float4 f0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 f1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 f2 = make_float4(0.f, 0.f, 0.f, 0.f);
    load_push(tid, f0);
    if constexpr (NITERS >= 2) load_push(tid + 512, f1);
    if constexpr (NITERS >= 3) load_push(tid + 1024, f2);

    __syncthreads();
    if (tid == 0) {
        peer_emit_doorbells(r, g, tag, flag_ptr);
        const long long t0 = clock64();
        unsigned pending = ((1u << NCARD) - 1u) & ~(1u << g);
        int spin = 0;
        while (pending) {
#pragma unroll
            for (int s = 1; s < NCARD; ++s) {
                const int src = peer_step_dst(g, s);
                if ((pending & (1u << src)) && peer_ld_acquire_u32(flag_ptr(r.pk, src)) == tag) {
                    pending &= ~(1u << src);
                }
            }
            if (!pending) break;
            if (clock64() - t0 > 4000000000LL) {
                atomicOr(r.err, 1u);
                break;
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            if (++spin > hotspin) __nanosleep(32);
#endif
        }
    }
    __syncthreads();
    if (*(const volatile unsigned*) r.err & 1u) return;

    const uint4* mine_set = reinterpret_cast<const uint4*>(r.pk) + (size_t) set * set_v32;
    auto reduce_store = [&](int v, float4 my_f) {
        if (v < NVEC32) {
            *reinterpret_cast<float4*>(x + (size_t) t * N + (size_t) v * 4) =
                peer_reduce_f32(r, mine_set, slot_v32, (size_t) t * NVEC32 + (size_t) v, my_f);
        }
    };
    reduce_store(tid, f0);
    if constexpr (NITERS >= 2) reduce_store(tid + 512, f1);
    if constexpr (NITERS >= 3) reduce_store(tid + 1024, f2);
}

#if FNX_NCARD == 4
// Single-fence single-peer multi-CTA phase barrier inside Ring::pk for 4-card hierarchical all-reduce.
__device__ __forceinline__ void hier_phase_barrier(const Ring& r, int set, int ph, int peer_id, unsigned tag, int hotspin) {
    auto flag_ptr = [&](void* base) -> unsigned* {
        return reinterpret_cast<unsigned*>(reinterpret_cast<char*>(base) + RING_PK_BASE_BYTES)
               + (((size_t) set * NCARD + (size_t) ph) * MAXT) * RING_PK_FLAG_STRIDE_U32;
    };
    unsigned* sync_base = reinterpret_cast<unsigned*>(reinterpret_cast<char*>(r.pk) + RING_PK_BASE_BYTES + RING_PK_FLAG_BYTES);
    unsigned* local_done = sync_base + (size_t) ((set * 3 + ph) * 2 + 0) * RING_PK_FLAG_STRIDE_U32;
    unsigned* local_go = sync_base + (size_t) ((set * 3 + ph) * 2 + 1) * RING_PK_FLAG_STRIDE_U32;

    __syncthreads();
    if (threadIdx.x == 0) {
        bool is_leader = (gridDim.x == 1);
        if (!is_leader) {
            const unsigned arrived = local_atomic_add_acq_rel_gpu(local_done, 1u);
            if (arrived == (unsigned) (gridDim.x - 1)) {
                local_st_relaxed_gpu_u32(local_done, 0u);
                is_leader = true;
            }
        }
        if (is_leader) {
            // Single-peer phase: st.release.sys is 1 release fence with ZERO CCTL.IVALL on send!
            peer_st_release_u32(flag_ptr(r.peer_pk[peer_id]), tag);
            const long long t0 = clock64();
            int spin = 0;
            while (peer_ld_acquire_u32(flag_ptr(r.pk)) != tag) {
                if (clock64() - t0 > 4000000000LL) {
                    atomicOr(r.err, 1u);
                    break;
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                if (++spin > hotspin) __nanosleep(32);
#endif
            }
            if (gridDim.x > 1) local_st_release_gpu_u32(local_go, tag);
        } else {
            const long long t0 = clock64();
            int spin = 0;
            while (local_ld_acquire_gpu_u32(local_go) != tag) {
                if (clock64() - t0 > 4500000000LL) {
                    atomicOr(r.err, 1u);
                    break;
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                if (++spin > hotspin) __nanosleep(32);
#endif
            }
        }
    }
    __syncthreads();
}

// Exact-FP32 3-phase PIX-RS / PXB-Exch / PIX-AG for NCARD == 4 (T >= 4, 2x2 PIX+PXB or 4x4 PEX88096 crossbar):
//   Phase 1 (PIX RS):   0.5 * 4 B/elem exact FP32 to pix_peer (p)
//   Phase 2 (PXB Exch): exact FP32 pair sum (ZERO intermediate FP16 rounding!), 0.5 * 4 B/elem to pxb_peer (q)
//   Phase 3 (PIX AG):   exact FP32 final sum -> store owned half to x + 0.5 * 4 B/elem to pix_peer (p)
// Total egress: 6 B/elem (same as flat FP16, half of flat FP32!), 0 FP16 rounding, 0-spill, 0-ULP identical across all 4 cards.
__global__ void __launch_bounds__(512)
k_ring_hier3_f32_mc(Ring r, float* x, int T, const unsigned* tagp, int call, RingMoe m, int hotspin) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card;
    const int p = (r.pix_peer >= 0) ? r.pix_peer : (g ^ 1);
    const int q = (r.pxb_peer >= 0) ? r.pxb_peer : (g ^ 2);
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    const int set = (int) (tag & 1u);
    static_assert(N % 8 == 0, "N must be a multiple of 8 so total = T*(N/4) is even");
    constexpr int NVEC32 = N / 4;
    constexpr size_t slot_v32 = (size_t) MAXT * NVEC32;
    constexpr size_t set_v32 = (size_t) NCARD * slot_v32;

    const int total = T * NVEC32;
    const int half = total >> 1;
    const bool is_lo = (g < p);
    const bool in_my_half = is_lo ? (e < half) : (e >= half);

    float4 my_f = make_float4(0.f, 0.f, 0.f, 0.f);
    if (e < total) {
        const int t = e / NVEC32;
        const int v = e - t * NVEC32;
        my_f = ring_x4(x, m, T, t, v * 4);
        if (!(isfinite(my_f.x) && isfinite(my_f.y) && isfinite(my_f.z) && isfinite(my_f.w))) {
            atomicOr(r.err, 2u);
        }
        if (!in_my_half) {
            uint4* dst0 = reinterpret_cast<uint4*>(r.peer_pk[p]) + (size_t) set * set_v32 + (size_t) e;
            peer_st_v4_u32(dst0, f4_to_u4(my_f));
        }
    }

    // Phase 1 barrier: PIX reduce-scatter (exact FP32, half vector per card).
    hier_phase_barrier(r, set, 0, p, tag, hotspin);
    if (*(const volatile unsigned*) r.err & 1u) return;

    float4 pair_f = make_float4(0.f, 0.f, 0.f, 0.f);
    if (e < total && in_my_half) {
        const uint4* mine_set = reinterpret_cast<const uint4*>(r.pk) + (size_t) set * set_v32;
        const float4 pix_f = u4_to_f4(peer_ld_v4_u32(mine_set + (size_t) e));
        pair_f = is_lo ? add4(my_f, pix_f) : add4(pix_f, my_f);
        uint4* dst1 = reinterpret_cast<uint4*>(r.peer_pk[q]) + (size_t) set * set_v32 + slot_v32 + (size_t) e;
        peer_st_v4_u32(dst1, f4_to_u4(pair_f));
    }

    // Phase 2 barrier: PXB half-vector exchange (exact FP32 pair sums, 0 FP16 rounding).
    hier_phase_barrier(r, set, 1, q, tag, hotspin);
    if (*(const volatile unsigned*) r.err & 1u) return;

    if (e < total && in_my_half) {
        const uint4* mine_set = reinterpret_cast<const uint4*>(r.pk) + (size_t) set * set_v32;
        const float4 other_f = u4_to_f4(peer_ld_v4_u32(mine_set + slot_v32 + (size_t) e));
        const float4 sum_f = (g < q) ? add4(pair_f, other_f) : add4(other_f, pair_f);
        *reinterpret_cast<float4*>(x + (size_t) e * 4) = sum_f;
        uint4* dst2 = reinterpret_cast<uint4*>(r.peer_pk[p]) + (size_t) set * set_v32 + (size_t) 2 * slot_v32 + (size_t) e;
        peer_st_v4_u32(dst2, f4_to_u4(sum_f));
    }

    // Phase 3 barrier: PIX exact FP32 all-gather.
    hier_phase_barrier(r, set, 2, p, tag, hotspin);
    if (*(const volatile unsigned*) r.err & 1u) return;

    if (e < total && !in_my_half) {
        const uint4* mine_set = reinterpret_cast<const uint4*>(r.pk) + (size_t) set * set_v32;
        const float4 sum_f = u4_to_f4(peer_ld_v4_u32(mine_set + (size_t) 2 * slot_v32 + (size_t) e));
        *reinterpret_cast<float4*>(x + (size_t) e * 4) = sum_f;
    }
}

// MG14: Disjoint half-vector 3-phase exact-FP32 barrier & AllReduce for 2-chunk moe_down <-> ring_sum overlap.
__device__ __forceinline__ void hier_phase_barrier_half(const Ring& r, int set, int ph, int half, int peer_id, unsigned tag, int hotspin) {
    auto flag_ptr = [&](void* base) -> unsigned* {
        return reinterpret_cast<unsigned*>(reinterpret_cast<char*>(base) + RING_PK_BASE_BYTES)
               + (((size_t) set * NCARD + (size_t) ph) * MAXT + (size_t) half) * RING_PK_FLAG_STRIDE_U32;
    };
    unsigned* sync_base = reinterpret_cast<unsigned*>(reinterpret_cast<char*>(r.pk) + RING_PK_BASE_BYTES + RING_PK_FLAG_BYTES)
                          + (size_t) half * 12u * RING_PK_FLAG_STRIDE_U32;
    unsigned* local_done = sync_base + (size_t) ((set * 3 + ph) * 2 + 0) * RING_PK_FLAG_STRIDE_U32;
    unsigned* local_go = sync_base + (size_t) ((set * 3 + ph) * 2 + 1) * RING_PK_FLAG_STRIDE_U32;

    __syncthreads();
    if (threadIdx.x == 0) {
        bool is_leader = (gridDim.x == 1);
        if (!is_leader) {
            const unsigned arrived = local_atomic_add_acq_rel_gpu(local_done, 1u);
            if (arrived == (unsigned) (gridDim.x - 1)) {
                local_st_relaxed_gpu_u32(local_done, 0u);
                is_leader = true;
            }
        }
        if (is_leader) {
            peer_st_release_u32(flag_ptr(r.peer_pk[peer_id]), tag);
            const long long t0 = clock64();
            int spin = 0;
            while (peer_ld_acquire_u32(flag_ptr(r.pk)) != tag) {
                if (clock64() - t0 > 4000000000LL) {
                    atomicOr(r.err, 1u);
                    break;
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                if (++spin > hotspin) __nanosleep(32);
#endif
            }
            if (gridDim.x > 1) local_st_release_gpu_u32(local_go, tag);
        } else {
            const long long t0 = clock64();
            int spin = 0;
            while (local_ld_acquire_gpu_u32(local_go) != tag) {
                if (clock64() - t0 > 4500000000LL) {
                    atomicOr(r.err, 1u);
                    break;
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                if (++spin > hotspin) __nanosleep(32);
#endif
            }
        }
    }
    __syncthreads();
}

__global__ void __launch_bounds__(512)
k_ring_hier3_f32_half_mc(Ring r, float* x, int T, const unsigned* tagp, int call, int half, RingMoe m, int hotspin) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card;
    const int p = (r.pix_peer >= 0) ? r.pix_peer : (g ^ 1);
    const int q = (r.pxb_peer >= 0) ? r.pxb_peer : (g ^ 2);
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    const int set = (int) (tag & 1u);
    static_assert(N % 16 == 0, "N must be a multiple of 16 so half-vector count is even");
    constexpr int NVEC32 = N / 4;
    constexpr int NVEC32_H = N / 8;
    constexpr size_t slot_v32 = (size_t) MAXT * NVEC32;
    constexpr size_t slot_v32_h = (size_t) MAXT * NVEC32_H;
    constexpr size_t set_v32 = (size_t) NCARD * slot_v32;

    const int total_h = T * NVEC32_H;
    const int half_e = total_h >> 1;
    const bool is_lo = (g < p);
    const bool in_my_half = is_lo ? (e < half_e) : (e >= half_e);
    const size_t e_slot = (size_t) half * slot_v32_h + (size_t) e;

    float4 my_f = make_float4(0.f, 0.f, 0.f, 0.f);
    int t_row = 0, v_col = 0;
    if (e < total_h) {
        t_row = e / NVEC32_H;
        v_col = e - t_row * NVEC32_H;
        my_f = ring_x4_half(m, T, t_row, half, v_col * 4);
        if (!(isfinite(my_f.x) && isfinite(my_f.y) && isfinite(my_f.z) && isfinite(my_f.w))) {
            atomicOr(r.err, 2u);
        }
        if (!in_my_half) {
            uint4* dst0 = reinterpret_cast<uint4*>(r.peer_pk[p]) + (size_t) set * set_v32 + e_slot;
            peer_st_v4_u32(dst0, f4_to_u4(my_f));
        }
    }

    hier_phase_barrier_half(r, set, 0, half, p, tag, hotspin);
    if (*(const volatile unsigned*) r.err & 1u) return;

    float4 pair_f = make_float4(0.f, 0.f, 0.f, 0.f);
    if (e < total_h && in_my_half) {
        const uint4* mine_set = reinterpret_cast<const uint4*>(r.pk) + (size_t) set * set_v32;
        const float4 pix_f = u4_to_f4(peer_ld_v4_u32(mine_set + e_slot));
        pair_f = is_lo ? add4(my_f, pix_f) : add4(pix_f, my_f);
        uint4* dst1 = reinterpret_cast<uint4*>(r.peer_pk[q]) + (size_t) set * set_v32 + slot_v32 + e_slot;
        peer_st_v4_u32(dst1, f4_to_u4(pair_f));
    }

    hier_phase_barrier_half(r, set, 1, half, q, tag, hotspin);
    if (*(const volatile unsigned*) r.err & 1u) return;

    if (e < total_h && in_my_half) {
        const uint4* mine_set = reinterpret_cast<const uint4*>(r.pk) + (size_t) set * set_v32;
        const float4 other_f = u4_to_f4(peer_ld_v4_u32(mine_set + slot_v32 + e_slot));
        const float4 sum_f = (g < q) ? add4(pair_f, other_f) : add4(other_f, pair_f);
        *reinterpret_cast<float4*>(x + (size_t) t_row * N + (size_t) half * (N / 2) + (size_t) v_col * 4) = sum_f;
        uint4* dst2 = reinterpret_cast<uint4*>(r.peer_pk[p]) + (size_t) set * set_v32 + (size_t) 2 * slot_v32 + e_slot;
        peer_st_v4_u32(dst2, f4_to_u4(sum_f));
    }

    hier_phase_barrier_half(r, set, 2, half, p, tag, hotspin);
    if (*(const volatile unsigned*) r.err & 1u) return;

    if (e < total_h && !in_my_half) {
        const uint4* mine_set = reinterpret_cast<const uint4*>(r.pk) + (size_t) set * set_v32;
        const float4 sum_f = u4_to_f4(peer_ld_v4_u32(mine_set + (size_t) 2 * slot_v32 + e_slot));
        *reinterpret_cast<float4*>(x + (size_t) t_row * N + (size_t) half * (N / 2) + (size_t) v_col * 4) = sum_f;
    }
}

// Mode 1 (SLENDER_TP4_HIER_AR=1, FP16-wire opt-in): 2-phase PIX-first pairwise all-reduce (-50% PXB traffic, 2 barriers).
__global__ void __launch_bounds__(256)
k_ring_hier2_v2_mc(Ring r, float* x, int T, const unsigned* tagp, int call, RingMoe m, int hotspin) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card;
    const int p = (r.pix_peer >= 0) ? r.pix_peer : (g ^ 1);
    const int q = (r.pxb_peer >= 0) ? r.pxb_peer : (g ^ 2);
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    const int set = (int) (tag & 1u);
    constexpr int NVEC = N / 8;
    constexpr size_t slot_v = (size_t) MAXT * NVEC;
    constexpr size_t set_v = (size_t) NCARD * slot_v;

    const int total = T * NVEC;
    uint4 my_v = make_uint4(0u, 0u, 0u, 0u);
    if (e < total) {
        const int t = e / NVEC;
        const int v = e - t * NVEC;
        float4 a, b;
        ring_x8(x, m, T, t, v * 8, a, b);
        my_v = pack_f32x8_to_u4(make_float2(a.x, a.y), make_float2(a.z, a.w),
                                make_float2(b.x, b.y), make_float2(b.z, b.w), r.err);
        uint4* dst0 = reinterpret_cast<uint4*>(r.peer_pk[p]) + (size_t) set * set_v + (size_t) e;
        peer_st_v4_u32(dst0, my_v);
    }

    hier_phase_barrier(r, set, 0, p, tag, hotspin);
    if (*(const volatile unsigned*) r.err & 1u) return;

    uint4 pair_v = make_uint4(0u, 0u, 0u, 0u);
    if (e < total) {
        const uint4* mine_set = reinterpret_cast<const uint4*>(r.pk) + (size_t) set * set_v;
        const uint4 pix_v = peer_ld_v4_u32(mine_set + (size_t) e);
        const uint4 lo_v = (g < p) ? my_v : pix_v;
        const uint4 hi_v = (g < p) ? pix_v : my_v;
        const float2 p0 = add2(__half22float2(*reinterpret_cast<const __half2*>(&lo_v.x)),
                               __half22float2(*reinterpret_cast<const __half2*>(&hi_v.x)));
        const float2 p1 = add2(__half22float2(*reinterpret_cast<const __half2*>(&lo_v.y)),
                               __half22float2(*reinterpret_cast<const __half2*>(&hi_v.y)));
        const float2 p2 = add2(__half22float2(*reinterpret_cast<const __half2*>(&lo_v.z)),
                               __half22float2(*reinterpret_cast<const __half2*>(&hi_v.z)));
        const float2 p3 = add2(__half22float2(*reinterpret_cast<const __half2*>(&lo_v.w)),
                               __half22float2(*reinterpret_cast<const __half2*>(&hi_v.w)));
        pair_v = pack_f32x8_to_u4(p0, p1, p2, p3, r.err);
        uint4* dst1 = reinterpret_cast<uint4*>(r.peer_pk[q]) + (size_t) set * set_v + slot_v + (size_t) e;
        peer_st_v4_u32(dst1, pair_v);
    }

    hier_phase_barrier(r, set, 1, q, tag, hotspin);
    if (*(const volatile unsigned*) r.err & 1u) return;

    if (e < total) {
        const uint4* mine_set = reinterpret_cast<const uint4*>(r.pk) + (size_t) set * set_v;
        const uint4 other_v = peer_ld_v4_u32(mine_set + slot_v + (size_t) e);
        const uint4 a_v = (g < q) ? pair_v : other_v;
        const uint4 b_v = (g < q) ? other_v : pair_v;
        const float2 s0 = add2(__half22float2(*reinterpret_cast<const __half2*>(&a_v.x)),
                               __half22float2(*reinterpret_cast<const __half2*>(&b_v.x)));
        const float2 s1 = add2(__half22float2(*reinterpret_cast<const __half2*>(&a_v.y)),
                               __half22float2(*reinterpret_cast<const __half2*>(&b_v.y)));
        const float2 s2 = add2(__half22float2(*reinterpret_cast<const __half2*>(&a_v.z)),
                               __half22float2(*reinterpret_cast<const __half2*>(&b_v.z)));
        const float2 s3 = add2(__half22float2(*reinterpret_cast<const __half2*>(&a_v.w)),
                               __half22float2(*reinterpret_cast<const __half2*>(&b_v.w)));
        float* dst = x + (size_t) e * 8;
        *reinterpret_cast<float4*>(dst) = make_float4(s0.x, s0.y, s1.x, s1.y);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(s2.x, s2.y, s3.x, s3.y);
    }
}

// Mode 2 (SLENDER_TP4_HIER_AR=2, FP16-wire opt-in): 3-phase PIX-RS / PXB-exch / PIX-AG (-75% PXB traffic, 3 barriers).
__global__ void __launch_bounds__(256)
k_ring_hier3_rs_ag_mc(Ring r, float* x, int T, const unsigned* tagp, int call, RingMoe m, int hotspin) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card;
    const int p = (r.pix_peer >= 0) ? r.pix_peer : (g ^ 1);
    const int q = (r.pxb_peer >= 0) ? r.pxb_peer : (g ^ 2);
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    const int set = (int) (tag & 1u);
    constexpr int NVEC = N / 8;
    constexpr size_t slot_v = (size_t) MAXT * NVEC;
    constexpr size_t set_v = (size_t) NCARD * slot_v;

    const int total = T * NVEC;
    const int half = total >> 1;
    const bool is_lo = (g < p);
    const int my_lo = is_lo ? 0 : half;
    const int pix_lo = is_lo ? half : 0;
    const bool in_my_half = is_lo ? (e < half) : (e >= half);

    uint4 my_v = make_uint4(0u, 0u, 0u, 0u);
    if (e < total) {
        const int t = e / NVEC;
        const int v = e - t * NVEC;
        float4 a, b;
        ring_x8(x, m, T, t, v * 8, a, b);
        my_v = pack_f32x8_to_u4(make_float2(a.x, a.y), make_float2(a.z, a.w),
                                make_float2(b.x, b.y), make_float2(b.z, b.w), r.err);
        if (!in_my_half) {
            uint4* dst0 = reinterpret_cast<uint4*>(r.peer_pk[p]) + (size_t) set * set_v + (size_t) e;
            peer_st_v4_u32(dst0, my_v);
        }
    }

    hier_phase_barrier(r, set, 0, p, tag, hotspin);
    if (*(const volatile unsigned*) r.err & 1u) return;

    uint4 pair_v = make_uint4(0u, 0u, 0u, 0u);
    if (e < total && in_my_half) {
        const uint4* mine_set = reinterpret_cast<const uint4*>(r.pk) + (size_t) set * set_v;
        const uint4 pix_v = peer_ld_v4_u32(mine_set + (size_t) e);
        const uint4 lo_v = is_lo ? my_v : pix_v;
        const uint4 hi_v = is_lo ? pix_v : my_v;
        const float2 p0 = add2(__half22float2(*reinterpret_cast<const __half2*>(&lo_v.x)),
                               __half22float2(*reinterpret_cast<const __half2*>(&hi_v.x)));
        const float2 p1 = add2(__half22float2(*reinterpret_cast<const __half2*>(&lo_v.y)),
                               __half22float2(*reinterpret_cast<const __half2*>(&hi_v.y)));
        const float2 p2 = add2(__half22float2(*reinterpret_cast<const __half2*>(&lo_v.z)),
                               __half22float2(*reinterpret_cast<const __half2*>(&hi_v.z)));
        const float2 p3 = add2(__half22float2(*reinterpret_cast<const __half2*>(&lo_v.w)),
                               __half22float2(*reinterpret_cast<const __half2*>(&hi_v.w)));
        pair_v = pack_f32x8_to_u4(p0, p1, p2, p3, r.err);
        uint4* dst1 = reinterpret_cast<uint4*>(r.peer_pk[q]) + (size_t) set * set_v + slot_v + (size_t) e;
        peer_st_v4_u32(dst1, pair_v);
    }

    hier_phase_barrier(r, set, 1, q, tag, hotspin);
    if (*(const volatile unsigned*) r.err & 1u) return;

    if (e < total && in_my_half) {
        const uint4* mine_set = reinterpret_cast<const uint4*>(r.pk) + (size_t) set * set_v;
        const uint4 other_v = peer_ld_v4_u32(mine_set + slot_v + (size_t) e);
        const uint4 a_v = (g < q) ? pair_v : other_v;
        const uint4 b_v = (g < q) ? other_v : pair_v;
        const float2 s0 = add2(__half22float2(*reinterpret_cast<const __half2*>(&a_v.x)),
                               __half22float2(*reinterpret_cast<const __half2*>(&b_v.x)));
        const float2 s1 = add2(__half22float2(*reinterpret_cast<const __half2*>(&a_v.y)),
                               __half22float2(*reinterpret_cast<const __half2*>(&b_v.y)));
        const float2 s2 = add2(__half22float2(*reinterpret_cast<const __half2*>(&a_v.z)),
                               __half22float2(*reinterpret_cast<const __half2*>(&b_v.z)));
        const float2 s3 = add2(__half22float2(*reinterpret_cast<const __half2*>(&a_v.w)),
                               __half22float2(*reinterpret_cast<const __half2*>(&b_v.w)));
        float* dst = x + (size_t) e * 8;
        *reinterpret_cast<float4*>(dst) = make_float4(s0.x, s0.y, s1.x, s1.y);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(s2.x, s2.y, s3.x, s3.y);
        uint4 u0, u1;
        u0.x = __float_as_uint(s0.x); u0.y = __float_as_uint(s0.y);
        u0.z = __float_as_uint(s1.x); u0.w = __float_as_uint(s1.y);
        u1.x = __float_as_uint(s2.x); u1.y = __float_as_uint(s2.y);
        u1.z = __float_as_uint(s3.x); u1.w = __float_as_uint(s3.y);
        uint4* dst2 = reinterpret_cast<uint4*>(r.peer_pk[p]) + (size_t) set * set_v + (size_t) 2 * slot_v + (size_t) (e - my_lo) * 2;
        peer_st_v4_u32(dst2 + 0, u0);
        peer_st_v4_u32(dst2 + 1, u1);
    }

    hier_phase_barrier(r, set, 2, p, tag, hotspin);
    if (*(const volatile unsigned*) r.err & 1u) return;

    if (e < total && !in_my_half) {
        const uint4* m2 = reinterpret_cast<const uint4*>(r.pk) + (size_t) set * set_v + (size_t) 2 * slot_v + (size_t) (e - pix_lo) * 2;
        const uint4 u0 = peer_ld_v4_u32(m2 + 0);
        const uint4 u1 = peer_ld_v4_u32(m2 + 1);
        float* dst = x + (size_t) e * 8;
        *reinterpret_cast<float4*>(dst) = make_float4(__uint_as_float(u0.x), __uint_as_float(u0.y), __uint_as_float(u0.z), __uint_as_float(u0.w));
        *reinterpret_cast<float4*>(dst + 4) = make_float4(__uint_as_float(u1.x), __uint_as_float(u1.y), __uint_as_float(u1.z), __uint_as_float(u1.w));
    }
}
#endif
#endif

// ---------------------------------------------------------------- argmax
// a float's bits made monotone as unsigned (larger float, larger key)
__device__ __forceinline__ unsigned fkey(float v) {
    const unsigned u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float fkey_inv(unsigned k) { return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k); }

constexpr int AM_BLOCKS = 16, AM_THREADS = 256;
// keys[t] = max over the row of (fkey(value) << 32 | ~index): the largest value, the lower index on a tie. A NaN or
// inf in the row sets err bit 16 (the key order would pick a NaN's token, or skip it, as if it were a logit)
template <bool PDL>
__global__ void __launch_bounds__(AM_THREADS) k_argmax(const float* logits, int rows, unsigned long long* keys, unsigned* err) {
    if constexpr (PDL) {
        fnx_pdl::pdl_wait();
        fnx_pdl::pdl_barrier_ptr(logits);
    }
    const int t = blockIdx.y, chunk = (rows + AM_BLOCKS - 1) / AM_BLOCKS, i0 = blockIdx.x * chunk, i1 = min(rows, i0 + chunk);
    const float* r = logits + (size_t) t * rows;
    unsigned long long best = 0;
    bool bad = false;
    for (int i = i0 + threadIdx.x; i < i1; i += AM_THREADS) {
        const float v = r[i];
        bad = bad || !isfinite(v);
        const unsigned long long k = (unsigned long long) fkey(v) << 32 | (unsigned) ~i;
        best = k > best ? k : best;
    }
    if (bad) atomicOr(err, 16u);
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const unsigned long long ok = __shfl_xor_sync(0xffffffffu, best, o);
        best = ok > best ? ok : best;
    }
    if ((threadIdx.x & 31) == 0) atomicMax(&keys[t], best);
    if constexpr (PDL) fnx_pdl::pdl_trigger();
}
// decodes the keys into (value, index + v0) and leaves them at zero for the next argmax
template <bool PDL>
__global__ void k_argmax_fin(unsigned long long* keys, int T, int v0, float* bv, int* bi) {
    const int t = threadIdx.x;
    if (t >= T) return;
    if constexpr (PDL) {
        fnx_pdl::pdl_wait();
        fnx_pdl::pdl_barrier_ptr(keys);
    }
    const unsigned long long k = keys[t];
    bv[t] = fkey_inv((unsigned) (k >> 32));
    bi[t] = (int) ~(unsigned) k + v0;
    keys[t] = 0ull;
    if constexpr (PDL) fnx_pdl::pdl_trigger();
}
#endif

}  // namespace

// ================================================================ launch wrappers
#if FNX_KPART == 0
void quantize_q8_1(const float* x, void* q, int n, int rows, void* st) {
    int8_t* tq;
    float* td;
    twin_of(q, n, tq, td);
    const dim3 grid((n / 32 + 7) / 8, rows);
    k_quantize<false><<<grid, 256, 0, (cudaStream_t) st>>>(x, (block_q8_1*) q, n, tq, td);
    ck_launch("quantize_q8_1");
}

#endif
#if FNX_KPART == 1
std::vector<Q8Twin>& q8_twins() {
    static std::vector<Q8Twin> v;
    return v;
}
void q8_twin(const void* q8, size_t bytes, int8_t* tq, float* td) { q8_twins().push_back({(const char*) q8, bytes, tq, td}); }
void q8_untwin(const void* q8) {
    auto& v = q8_twins();
    const auto it = std::find_if(v.begin(), v.end(), [&](const Q8Twin& w) { return w.q8 == (const char*) q8; });
    if (it == v.end()) throw std::runtime_error("q8_untwin: a buffer with no twin");
    v.erase(it);
}
namespace {
template <ggml_type type>
void mmvq_t(const DW& W, size_t w_stride, const Job* jobs, const int* njobs, int njobs_max, const void* y, float* out,
            int out_stride, cudaStream_t s) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk, per_block = ggml_cuda_type_traits<type>::qi / vdr_of<type>();
    const int lanes = (W.n_in / qk) * per_block;   // lanes that keep every block of a row busy
    int G = per_block;
    while (G < lanes && G < 32) G *= 2;
    const int ys = W.n_in / 32;
#define FNX_G(g) k_mmvq<type, g><<<dim3((W.n_out + MMVQ_THREADS / g - 1) / (MMVQ_THREADS / g), njobs_max), MMVQ_THREADS, 0, s>>>( \
        (const char*) W.p, w_stride, W.row_bytes, W.n_out, W.n_in, jobs, njobs, njobs_max, (const block_q8_1*) y, ys, out, out_stride)
    if constexpr (per_block <= 2) { if (G == 2) { FNX_G(2); return; } }
    if constexpr (per_block <= 4) { if (G == 4) { FNX_G(4); return; } }
    if constexpr (per_block <= 8) { if (G == 8) { FNX_G(8); return; } }
    if constexpr (per_block <= 16) { if (G == 16) { FNX_G(16); return; } }
    FNX_G(32);
#undef FNX_G
}
}  // namespace

void mmvq(const DW& W, size_t w_stride, const Job* jobs, const int* njobs, int njobs_max, const void* y, float* out,
          int out_stride, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    switch (W.type) {
        case T_Q8_0: mmvq_t<GGML_TYPE_Q8_0>(W, w_stride, jobs, njobs, njobs_max, y, out, out_stride, s); break;
        case T_Q4_K: mmvq_t<GGML_TYPE_Q4_K>(W, w_stride, jobs, njobs, njobs_max, y, out, out_stride, s); break;
        case T_Q5_K: mmvq_t<GGML_TYPE_Q5_K>(W, w_stride, jobs, njobs, njobs_max, y, out, out_stride, s); break;
        case T_Q4_1: mmvq_t<GGML_TYPE_Q4_1>(W, w_stride, jobs, njobs, njobs_max, y, out, out_stride, s); break;
        case T_Q5_1: mmvq_t<GGML_TYPE_Q5_1>(W, w_stride, jobs, njobs, njobs_max, y, out, out_stride, s); break;
        case T_Q6_K: mmvq_t<GGML_TYPE_Q6_K>(W, w_stride, jobs, njobs, njobs_max, y, out, out_stride, s); break;
        default: throw std::runtime_error("mmvq: weight type " + std::to_string(W.type) + " not handled");
    }
    ck_launch("mmvq");
}

namespace {
template <int T>
void gemv_f32_t(const float* W, const float* x, float* y, int rows, cudaStream_t s) {
    // a block per row while that still gives every SM a block or two; a warp per row beyond
    const bool use_pdl = fnx_pdl::pdl_scope() && fnx_pdl::pdl_supported();
    if (rows <= 160) {
        if (use_pdl) fnx_pdl::launch_pdl(k_gemv_f32<T, 4, true>, dim3(rows), dim3(128), 0, s, W, x, y, rows);
        else k_gemv_f32<T, 4, false><<<dim3(rows), 128, 0, s>>>(W, x, y, rows);
    } else {
        if (use_pdl) fnx_pdl::launch_pdl(k_gemv_f32<T, 1, true>, dim3((rows + 7) / 8), dim3(256), 0, s, W, x, y, rows);
        else k_gemv_f32<T, 1, false><<<dim3((rows + 7) / 8), 256, 0, s>>>(W, x, y, rows);
    }
}
}  // namespace

void gemv_f32(const float* W, const float* x, float* y, int rows, int n, int T, void* st) {
    if (n != N) throw std::runtime_error("gemv_f32: rows of N columns only");
    cudaStream_t s = (cudaStream_t) st;
    switch (T) {
        case 1: gemv_f32_t<1>(W, x, y, rows, s); break;
        case 2: gemv_f32_t<2>(W, x, y, rows, s); break;
        case 3: gemv_f32_t<3>(W, x, y, rows, s); break;
        case 4: gemv_f32_t<4>(W, x, y, rows, s); break;
        case 5: gemv_f32_t<5>(W, x, y, rows, s); break;
        case 6: gemv_f32_t<6>(W, x, y, rows, s); break;
        case 7: gemv_f32_t<7>(W, x, y, rows, s); break;
        case 8: gemv_f32_t<8>(W, x, y, rows, s); break;
        case 9: gemv_f32_t<9>(W, x, y, rows, s); break;
        case 10: gemv_f32_t<10>(W, x, y, rows, s); break;
        case 11: gemv_f32_t<11>(W, x, y, rows, s); break;
        case 12: gemv_f32_t<12>(W, x, y, rows, s); break;
        case 13: gemv_f32_t<13>(W, x, y, rows, s); break;
        case 14: gemv_f32_t<14>(W, x, y, rows, s); break;
        case 15: gemv_f32_t<15>(W, x, y, rows, s); break;
        case 16: gemv_f32_t<16>(W, x, y, rows, s); break;
        default: throw std::runtime_error("gemv_f32: T out of range");
    }
    ck_launch("gemv_f32");
}

#endif
#if FNX_KPART == 3
size_t hc_scratch_floats(int T) { return (size_t) H_NS * T * H_ROWS + (size_t) T * H_NS + (size_t) T * LR / 4 + (size_t) T * LR / 32 + 1; }

// MG08: FNX_HC_V3=1 (default on Qwen4 CUDA): 36-SM balanced (grid=sms*2=72 CTAs) L2::evict_first Q8S HC kernel.
// FNX_HC_V3=0 reverts to 64-CTA k_hc_v2; FNX_HC_V2=0 reverts to legacy 32-CTA k_hc for A/B testing.
bool hc_v3_on() {
#if FNX_QWEN4 && !FNX_HIP
    static const bool on = env_int("FNX_HC_V3", 1) != 0 && env_int("FNX_HC_V2", 1) != 0;
    return on;
#else
    return false;
#endif
}

// FNX_HC_V2=1 (default on Qwen4 CUDA): 64-block 256-thread coalesced 128B uint4 Q8S hyper-connection kernel.
// FNX_HC_V2=0 reverts to the legacy 32-block k_hc kernel for A/B parity testing.
bool hc_v2_on() {
#if FNX_QWEN4 && !FNX_HIP
    static const bool on = env_int("FNX_HC_V2", 1) != 0;
    return on;
#else
    return false;
#endif
}

// FNX_HC1=R: windows of up to R rows (at most 8) take k_hc's one-barrier form (default 3 on Flash-Next; on Qwen4:
// 2 with k_hc_v2/v3 where 64..72 blocks make 2 hot-spin barriers cheaper past T=2, or 8 with legacy k_hc).
int hc1_rows() {
    static const int rows = [] {
        const long long r = env_int("FNX_HC1", FNX_QWEN4 ? (hc_v2_on() ? 2 : 8) : 3);
        if (r < 0 || r > 8) throw std::runtime_error("FNX_HC1: 0 (off) .. 8 rows, got " + std::to_string(r));
        return (int) r;
    }();
    return rows;
}

int hc_blocks() {
#if FNX_QWEN4 && !FNX_HIP
    if (hc_v3_on()) return H3_BLOCKS;
    if (hc_v2_on()) return H2_BLOCKS;
#endif
    return H_BLOCKS;
}

// the read's grid on each card (0: hc_prepare not run there)
constexpr int HC_MAXDEV = 64;
int hc_grid_[HC_MAXDEV] = {};

int hc_dev() {
    int dev = -1;
    const cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess) throw std::runtime_error(std::string("hc: cudaGetDevice: ") + cudaGetErrorString(e));
    if (dev < 0 || dev >= HC_MAXDEV) throw std::runtime_error("hc: card " + std::to_string(dev) + " past the " + std::to_string(HC_MAXDEV) + " it tracks");
    return dev;
}

int hc_grid() {
    const int dev = hc_dev();
    if (!hc_grid_[dev]) throw std::runtime_error("hc_read: hc_prepare was not run on card " + std::to_string(dev));
    return hc_grid_[dev];
}

int hc_prepare(float* scratch, int cap) {
    const int dev = hc_dev();
    int sms = 0;
    const cudaError_t e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    if (e != cudaSuccess) throw std::runtime_error(std::string("hc_prepare: SM count: ") + cudaGetErrorString(e));
    if (sms <= 0) throw std::runtime_error("hc_prepare: card " + std::to_string(dev) + " reports " + std::to_string(sms) + " SMs");
    const int max_blocks = hc_blocks();
    if (cap < 0 || cap > max_blocks) throw std::runtime_error("hc_prepare: cap 1.." + std::to_string(max_blocks) + " (0: none), got " + std::to_string(cap));
#if FNX_QWEN4 && !FNX_HIP
    if (hc_v3_on()) {
        // k_hc_v3 (L2::evict_first ping-pong) serves T<=2; k_hc_v2 serves T>=3 (both use H3_BLOCKS == H2_BLOCKS == 64)
        int bv0 = 1, bv1 = 1, b0 = 1, b1 = 1, b2 = 1, b3 = 1;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bv0, k_hc_v3<2, true>, H3_DT, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bv1, k_hc_v3<2, false>, H3_DT, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b0, k_hc_v2<MAXT, false, false>, H2_DT, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b1, k_hc_v2<MAXT, false, true>, H2_DT, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b2, k_hc_v2<8, true, false>, H2_DT, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b3, k_hc_v2<8, true, true>, H2_DT, 0);
        const int bpsm = std::max(1, std::min({2, bv0, bv1, b0, b1, b2, b3}));
        hc_grid_[dev] = std::min(sms * bpsm, cap ? cap : H3_BLOCKS);
    } else if (hc_v2_on()) {
        int b0 = 1, b1 = 1, b2 = 1, b3 = 1;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b0, k_hc_v2<MAXT, false, false>, H2_DT, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b1, k_hc_v2<MAXT, false, true>, H2_DT, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b2, k_hc_v2<8, true, false>, H2_DT, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b3, k_hc_v2<8, true, true>, H2_DT, 0);
        const int bpsm = std::max(1, std::min({b0, b1, b2, b3}));
        hc_grid_[dev] = std::min(sms * bpsm, cap ? cap : H2_BLOCKS);
    } else
#endif
    {
        hc_grid_[dev] = std::min(sms, cap ? cap : H_BLOCKS);
    }
#if FNX_HIP
    // FNX_HC_GRID=n (screen): n blocks of the read resident at once instead of one per multiprocessor. An R9700 reports 32 (one per WGP of two CUs), so the 80 blocks of work
    // ran in 2-3 turns each; several blocks fit one WGP, and a barrier that waits too long sets err bit 4 rather than hang
    if (const long long g = env_int("FNX_HC_GRID", 0); g > 0) hc_grid_[dev] = (int) std::min<long long>(g, cap ? cap : H_BLOCKS);
#endif
    // a counter left by another grid sits mid-generation for this one: its next barrier would let blocks through early
    const unsigned zero = 0;
    const cudaError_t z = cudaMemcpy(scratch + hc_scratch_floats(MAXT) - 1, &zero, sizeof zero, cudaMemcpyHostToDevice);
    if (z != cudaSuccess) throw std::runtime_error(std::string("hc_prepare: the barrier counter: ") + cudaGetErrorString(z));
    return hc_grid_[dev];
}

void hc_read(float* R, const float* bo, const float* inj_prev, const float* w_norm, const Q8S& w_down, const Q8S& w_up,
             const uint16_t* w_inj, float eps, float* mixed, float* inject, float* scratch, unsigned* err, int T, void* st,
             void* q8) {
    HcArgs a{R, bo, inj_prev, w_norm, w_down, w_up, w_inj, eps, mixed, inject, nullptr, nullptr, nullptr, nullptr, nullptr, err,
             (block_q8_1*) q8};
    a.part = scratch;
    a.ssp = a.part + (size_t) H_NS * T * H_ROWS;
    a.loq = (int8_t*) (a.ssp + (size_t) T * H_NS);
    a.lod = a.ssp + (size_t) T * H_NS + (size_t) T * LR / 4;
    // the barrier's counter: the last float of a scratch sized for MAXT rows, so it stays put whatever T is
    a.bar = (unsigned*) (scratch + hc_scratch_floats(MAXT) - 1);
    if (q8) twin_of(q8, N, a.tq, a.td);
    cudaStream_t s = (cudaStream_t) st;
    const bool one = T <= hc1_rows();
    const int grid = hc_grid();
#if FNX_QWEN4 && !FNX_HIP
    if (hc_v3_on() && T <= 2) {
        switch (T) {
            case 1: hc_v3_launch<1>(a, s, one, grid); break;
            case 2: hc_v3_launch<2>(a, s, one, grid); break;
            default: throw std::runtime_error("hc_read: T out of range");
        }
        ck_launch("hc_read_v3");
        return;
    }
    if (hc_v2_on()) {
        switch (T) {
            case 1: hc_v2_launch<1>(a, s, one, grid); break;
            case 2: hc_v2_launch<2>(a, s, one, grid); break;
            case 3: hc_v2_launch<3>(a, s, one, grid); break;
            case 4: hc_v2_launch<4>(a, s, one, grid); break;
            case 5: hc_v2_launch<5>(a, s, one, grid); break;
            case 6: hc_v2_launch<6>(a, s, one, grid); break;
            case 7: hc_v2_launch<7>(a, s, one, grid); break;
            case 8: hc_v2_launch<8>(a, s, one, grid); break;
            case 9: hc_v2_launch<9>(a, s, one, grid); break;
            case 10: hc_v2_launch<10>(a, s, one, grid); break;
            case 11: hc_v2_launch<11>(a, s, one, grid); break;
            case 12: hc_v2_launch<12>(a, s, one, grid); break;
            case 13: hc_v2_launch<13>(a, s, one, grid); break;
            case 14: hc_v2_launch<14>(a, s, one, grid); break;
            case 15: hc_v2_launch<15>(a, s, one, grid); break;
            case 16: hc_v2_launch<16>(a, s, one, grid); break;
            default: throw std::runtime_error("hc_read: T out of range");
        }
        ck_launch("hc_read_v2");
        return;
    }
#endif
    switch (T) {
        case 1: hc_launch<1>(a, s, one, grid); break;
        case 2: hc_launch<2>(a, s, one, grid); break;
        case 3: hc_launch<3>(a, s, one, grid); break;
        case 4: hc_launch<4>(a, s, one, grid); break;
        case 5: hc_launch<5>(a, s, one, grid); break;
        case 6: hc_launch<6>(a, s, one, grid); break;
        case 7: hc_launch<7>(a, s, one, grid); break;
        case 8: hc_launch<8>(a, s, one, grid); break;
        case 9: hc_launch<9>(a, s, one, grid); break;
        case 10: hc_launch<10>(a, s, one, grid); break;
        case 11: hc_launch<11>(a, s, one, grid); break;
        case 12: hc_launch<12>(a, s, one, grid); break;
        case 13: hc_launch<13>(a, s, one, grid); break;
        case 14: hc_launch<14>(a, s, one, grid); break;
        case 15: hc_launch<15>(a, s, one, grid); break;
        case 16: hc_launch<16>(a, s, one, grid); break;
        default: throw std::runtime_error("hc_read: T out of range");
    }
    ck_launch("hc_read");
}

void hc_preset_barrier(float* scratch, unsigned barriers_left) {
    const unsigned g = (unsigned) hc_grid(), mod = hc_bar_mod(g);
    if (barriers_left == 0 || barriers_left > mod / g)
        throw std::runtime_error("hc_preset_barrier: barriers_left must be 1.." + std::to_string(mod / g));
    const unsigned v = mod - barriers_left * g;
    const cudaError_t e = cudaMemcpy(scratch + hc_scratch_floats(MAXT) - 1, &v, sizeof v, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) throw std::runtime_error(std::string("hc_preset_barrier: ") + cudaGetErrorString(e));
}

#endif
#if FNX_KPART == 0
void route(const float* logits, int T, int* topi, float* topw, Job* jobs_gu, Job* jobs_down, int* njobs, void* st) {
    k_topk<<<T, NEXP, 0, (cudaStream_t) st>>>(logits, topi, topw);
    k_jobs<<<1, 1, 0, (cudaStream_t) st>>>(topi, T, jobs_gu, jobs_down, njobs);
    ck_launch("route");
}

void swiglu_q8_1(const float* g, const float* u, void* q, int n, int rows, void* st) {
    k_swiglu_q8<<<dim3((n / 32 + 7) / 8, rows), 256, 0, (cudaStream_t) st>>>(g, u, (block_q8_1*) q, n);
    ck_launch("swiglu_q8_1");
}

void moe_combine(const float* part, const float* topw, const float* sh, const float* sh_logit, float* out, int T, void* st) {
    k_combine<<<dim3((N + 255) / 256, T), 256, 0, (cudaStream_t) st>>>(part, topw, sh, sh_logit, out);
    ck_launch("moe_combine");
}

void gdn_conv(const float* qkv, float* hist, const float* w, float* out, int ch, int T, void* st) {
    k_gdn_conv<<<(ch + 255) / 256, 256, 0, (cudaStream_t) st>>>(qkv, hist, w, out, ch, T);
    ck_launch("gdn_conv");
}
void gdn_qk_norm(float* conv, int nk, int ch, int T, void* st) {
    k_gdn_qk_norm<<<dim3(2 * nk, T), HS, 0, (cudaStream_t) st>>>(conv, nk, ch, 1e-6f);
    ck_launch("gdn_qk_norm");
}
void gdn_gates(const float* alpha, const float* beta_raw, const float* dt_bias, const float* ssm_a, float* g, float* beta, int nv,
               int T, void* st) {
    k_gdn_gates<<<(nv * T + 127) / 128, 128, 0, (cudaStream_t) st>>>(alpha, beta_raw, dt_bias, ssm_a, g, beta, nv, T);
    ck_launch("gdn_gates");
}
void gdn_step(float* S, const float* conv, const float* g, const float* beta, float* o, int nk, int nv, int ch, int T, void* st) {
    k_gdn_step<<<nv, HS * 4, 0, (cudaStream_t) st>>>(S, conv, g, beta, o, nk, nv, ch, T);
    ck_launch("gdn_step");
}
void gdn_out_norm(const float* o, const float* z, const float* w, float* y, int nv, int T, float eps, void* st) {
    k_gdn_out_norm<<<dim3(nv, T), HS, 0, (cudaStream_t) st>>>(o, z, w, y, nv, eps);
    ck_launch("gdn_out_norm");
}

#endif
#if FNX_KPART == 5
void attn_prep(float* qg, float* k, const float* q_norm, const float* k_norm, int nq, int nkv, const int* pos0, int T, float eps,
               Rope base, void* st) {
    k_attn_prep<<<dim3(nq + nkv, T), HD, 0, (cudaStream_t) st>>>(qg, k, q_norm, k_norm, nq, nkv, pos0, eps, base);
    ck_launch("attn_prep");
}
int qsa_maxsel() { return QSA_MAXSEL; }
// the raw-key ring holds a prompt chunk and the block before it (positions mod its rows): twice the chunk, 2048 at least
namespace {
int qsa_ring = 2048;
}
int qsa_ring_rows() { return qsa_ring; }
void set_prompt_rows(int rows) { qsa_ring = std::max(2048, 2 * rows); }

void qsa_index(const float* y, const float* qn, const float* kn, uint16_t* ring, uint16_t* pooled, const KvPages& g, float* q, const int* pos0, int T,
               float eps, Rope base, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    if (T + QSA_POOL - 1 > qsa_ring) throw std::runtime_error("qsa_index: more rows than the raw-key ring holds");
    __half* r = reinterpret_cast<__half*>(ring);
    __half* pl = reinterpret_cast<__half*>(pooled);
    k_idx_prep<<<dim3(T, QSA_HEADS + 1), QSA_DIM, 0, s>>>(y, qn, r, qsa_ring, q, pos0, eps, base);
    k_idx_pool<<<T, QSA_DIM, 0, s>>>(r, qsa_ring, kn, pl, g, pos0, eps, base);
    ck_launch("qsa_index");
}

void qsa_select(const float* q, const uint16_t* pooled, const KvPages& g, float* scores, int* cells, int* n_cells, int max_pools, const int* pos0, int T,
                int card, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    const __half* pl = reinterpret_cast<const __half*>(pooled);
    k_idx_score_tc<<<dim3((max_pools + QSC_KEYS - 1) / QSC_KEYS, (T + QSC_ROWS - 1) / QSC_ROWS), 256, 0, s>>>(q, pl, g, scores, max_pools,
                                                                                                         pos0, T);
    k_idx_select<<<T, QSA_SEL_THREADS, 0, s>>>(scores, cells, n_cells, max_pools, pos0, card, g.hshard, LaneRows{});
    ck_launch("qsa_select");
}

void qsa_select_lanes(const float* q, const uint16_t* pooled, const KvPages& g, float* scores, int* cells, int* n_cells, int max_pools,
                      const LaneRows& lr, int T, int card, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    if (!lr.pos || !lr.pt) throw std::runtime_error("qsa_select_lanes: no lane rows");
    static const bool dense_only = env_flag("FNX_QSA_DENSE");
    if (dense_only) {
        cudaMemsetAsync(n_cells, 0xff, (size_t) T * sizeof(int), s);   // checked by ck_launch below
        ck_launch("qsa_select_lanes");
        return;
    }
    const __half* pl = reinterpret_cast<const __half*>(pooled);
    k_idx_score<<<dim3((max_pools + 255) / 256, T), 256, 0, s>>>(q, pl, g, scores, max_pools, nullptr, lr);
    k_idx_select<<<T, QSA_SEL_THREADS, 0, s>>>(scores, cells, n_cells, max_pools, nullptr, card, g.hshard, lr);
    ck_launch("qsa_select_lanes");
}
int qsa_rows() { return QSA_ROWS; }

void qsa_proj(const uint16_t* wq, const uint16_t* wk, const float* x, float* y, int T, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    const int grid = (QSA_ROWS + 7) / 8;
#define FNX_QP(t) k_idx_proj<t><<<grid, 256, 0, s>>>(wq, wk, x, y)
    switch (T) {
        case 1: FNX_QP(1); break;
        case 2: FNX_QP(2); break;
        case 3: FNX_QP(3); break;
        case 4: FNX_QP(4); break;
        case 5: FNX_QP(5); break;
        case 6: FNX_QP(6); break;
        case 7: FNX_QP(7); break;
        case 8: FNX_QP(8); break;
        case 9: FNX_QP(9); break;
        case 10: FNX_QP(10); break;
        case 11: FNX_QP(11); break;
        case 12: FNX_QP(12); break;
        case 13: FNX_QP(13); break;
        case 14: FNX_QP(14); break;
        case 15: FNX_QP(15); break;
        case 16: FNX_QP(16); break;
        default: throw std::runtime_error("qsa: T out of range");
    }
#undef FNX_QP
    ck_launch("qsa proj");
}

void qsa(const uint16_t* wq, const uint16_t* wk, const float* x, float* y, const float* qn, const float* kn, uint16_t* ring,
         uint16_t* pooled, const KvPages& g, float* q, float* scores, int* cells, int* n_cells, int max_pools, const int* pos0, int T, float eps,
         Rope base, int card, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    if (wq) qsa_proj(wq, wk, x, y, T, st);
    __half* r = reinterpret_cast<__half*>(ring);
    __half* pl = reinterpret_cast<__half*>(pooled);
    if (T + QSA_POOL > qsa_ring) throw std::runtime_error("qsa: the ring is shorter than a window and a block");
    k_idx_prep_pool<<<dim3(T, QSA_HEADS + 2), QSA_DIM, 0, s>>>(y, qn, kn, r, qsa_ring, q, pl, g, pos0, eps, base);
    // FNX_QSA_DENSE=1 (for comparisons): no selection, every row attends every position
    static const bool dense_only = env_flag("FNX_QSA_DENSE");
    if (dense_only) {
        cudaMemsetAsync(n_cells, 0xff, (size_t) T * sizeof(int), s);   // checked by ck_launch below
        ck_launch("qsa");
        return;
    }
    k_idx_score<<<dim3((max_pools + 255) / 256, T), 256, 0, s>>>(q, pl, g, scores, max_pools, pos0, LaneRows{});
    k_idx_select<<<T, QSA_SEL_THREADS, 0, s>>>(scores, cells, n_cells, max_pools, pos0, card, g.hshard, LaneRows{});
    ck_launch("qsa");
}

size_t attn_scratch_floats(int) { return (size_t) ATT_ROWS * NQH * ATT_SPLITS * (HD + 2) + (size_t) ATT_ROWS * NQH * (HD + 2); }
size_t att_ring_words() { return (size_t) 2 * (NCARD - 1) * ATT_ROWS * ATT_OWN * (HD + 2); }
int attn_rows() { return ATT_ROWS; }
int kv_rows_per_card(int n_ctx) { return qsa_hshard() ? (n_ctx + 4) : ((n_ctx / 4 + NCARD - 1) / NCARD * 4 + 4); }

void attn(const float* qg, const uint16_t* kc16, const uint16_t* vc16, const KvPages& g, float* out, const AttRing& ar, const unsigned* tag,
          int call, const int* pos0, int T, float* scratch, void* st, const int* cells, const int* n_cells) {
    ring_call_check(call, "attn");
    float* acc = scratch;
    if (T > ATT_ROWS) throw std::runtime_error("attn: more rows than its buffers hold");
    AttPart* mz = reinterpret_cast<AttPart*>(scratch + (size_t) ATT_ROWS * NQH * ATT_SPLITS * HD);
    float* part = scratch + (size_t) ATT_ROWS * NQH * ATT_SPLITS * (HD + 2);
    const __half* kc = reinterpret_cast<const __half*>(kc16);
    const __half* vc = reinterpret_cast<const __half*>(vc16);
    cudaStream_t s = (cudaStream_t) st;
    if (g.hshard) {
        const int q0 = ar.card * ATT_OWN, kv0 = q0 / ATT_QPK, nkv = ((q0 + ATT_OWN - 1) / ATT_QPK) - kv0 + 1;
        k_attn_part<false><<<dim3(ATT_SPLITS, T, nkv), HD, 0, s>>>(qg, kc, vc, g, acc, mz, ATT_OWN, q0, nkv, kv0, pos0, cells, n_cells, ar.card, LaneRows{});
        k_attn_local_gate<false><<<dim3(ATT_OWN, T), HD, 0, s>>>(acc, mz, qg, out);
        ck_launch("attn (hshard)");
        return;
    }
    k_attn_part<false><<<dim3(ATT_SPLITS, T, NKVH), HD, 0, s>>>(qg, kc, vc, g, acc, mz, NQH, 0, NKVH, 0, pos0, cells, n_cells, ar.card, LaneRows{});
    k_attn_local<false><<<dim3(NQH, T), HD, 0, s>>>(acc, mz, part);
    if (ar.onehop) {
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        static const bool peer_v2 = env_int("FNX_PEER_V2", 1) != 0;
        if (ar.peer && peer_v2) k_att_merge_a2a_v2<<<T, HD, 0, s>>>(ar, qg, part, out, T, tag, call, peer_hotspin_iters());
        else k_att_merge_a2a<<<dim3(ATT_OWN, T), HD, 0, s>>>(ar, qg, part, out, T, tag, call);
#else
        k_att_merge_a2a<<<dim3(ATT_OWN, T), HD, 0, s>>>(ar, qg, part, out, T, tag, call);
#endif
    } else k_att_merge<<<dim3(ATT_OWN, T), HD, 0, s>>>(ar, qg, part, out, T, tag, call);
    ck_launch("attn");
}

void attn_part_lanes(const float* qg, const uint16_t* kc16, const uint16_t* vc16, const KvPages& g, const LaneRows& lr, int T,
                     float* scratch, void* st, const int* cells, const int* n_cells, int card) {
    if (T > ATT_ROWS) throw std::runtime_error("attn: more rows than its buffers hold");
    if (!lr.pos || !lr.pt) throw std::runtime_error("attn_part_lanes: no lane rows");
    AttPart* mz = reinterpret_cast<AttPart*>(scratch + (size_t) ATT_ROWS * NQH * ATT_SPLITS * HD);
    if (g.hshard) {
        const int q0 = card * ATT_OWN, kv0 = q0 / ATT_QPK, nkv = ((q0 + ATT_OWN - 1) / ATT_QPK) - kv0 + 1;
        k_attn_part<false><<<dim3(ATT_SPLITS, T, nkv), HD, 0, (cudaStream_t) st>>>(qg, reinterpret_cast<const __half*>(kc16),
                            reinterpret_cast<const __half*>(vc16), g, scratch, mz, ATT_OWN, q0,
                            nkv, kv0, nullptr, cells, n_cells, card, lr);
        ck_launch("attn lanes (hshard)");
        return;
    }
    k_attn_part<false><<<dim3(ATT_SPLITS, T, NKVH), HD, 0, (cudaStream_t) st>>>(qg, reinterpret_cast<const __half*>(kc16),
                        reinterpret_cast<const __half*>(vc16), g, scratch, mz, NQH, 0,
                        NKVH, 0, nullptr, cells, n_cells, card, lr);
    ck_launch("attn lanes");
}

void attn_finish(const float* qg, float* out, const AttRing& ar, const unsigned* tag, int call, int T, float* scratch, void* st) {
    ring_call_check(call, "attn_finish");
    AttPart* mz = reinterpret_cast<AttPart*>(scratch + (size_t) ATT_ROWS * NQH * ATT_SPLITS * HD);
    float* part = scratch + (size_t) ATT_ROWS * NQH * ATT_SPLITS * (HD + 2);
    cudaStream_t s = (cudaStream_t) st;
    if (qsa_hshard()) {
        k_attn_local_gate<false><<<dim3(ATT_OWN, T), HD, 0, s>>>(scratch, mz, qg, out);
        ck_launch("attn finish (hshard)");
        return;
    }
    k_attn_local<false><<<dim3(NQH, T), HD, 0, s>>>(scratch, mz, part);
    if (ar.onehop) {
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        static const bool peer_v2 = env_int("FNX_PEER_V2", 1) != 0;
        if (ar.peer && peer_v2) k_att_merge_a2a_v2<<<T, HD, 0, s>>>(ar, qg, part, out, T, tag, call, peer_hotspin_iters());
        else k_att_merge_a2a<<<dim3(ATT_OWN, T), HD, 0, s>>>(ar, qg, part, out, T, tag, call);
#else
        k_att_merge_a2a<<<dim3(ATT_OWN, T), HD, 0, s>>>(ar, qg, part, out, T, tag, call);
#endif
    } else k_att_merge<<<dim3(ATT_OWN, T), HD, 0, s>>>(ar, qg, part, out, T, tag, call);
    ck_launch("attn finish");
}

size_t attn_prompt_block_floats(int C) { return (size_t) C * ATT_OWN * AP_W; }

void attn_prompt(const float* qg, const uint16_t* kc, const uint16_t* vc, const KvPages& g, const int* pos0, const int* cells,
                 const int* n_cells, int card, int C, int r0, int T, float* part, void* st) {
    if (T == 0) return;   // an empty half of a one-row chunk
#if !FNX_HIP
    // FNX_PFX_ATTN_I8: the INT8 tensor-core kernel (attn_prompt_i8.cuh) on int8 K/V pages, on by default on NVIDIA sm_80+ for the IQ3_S-type files and off for the others (UD-Q4_K_XL lost agent-A8 and A10 with it); FNX_PFX_ATTN_I8=0/1 overrides; HIP and <sm_80 keep the f16 kernel
    static const int i8_env = (int) env_int("FNX_PFX_ATTN_I8", -1);
    const bool i8 = i8_env >= 0 ? i8_env != 0 : attn_i8_default();
    if (i8 && g.q8 == KV_Q8) {
        int dev = 0;
        cudaGetDevice(&dev);
        if (card_cap(dev).has_imma_s8()) {
            static std::atomic<bool> attr[64]{};
            if (dev >= 0 && dev < 64 && !attr[dev].load(std::memory_order_acquire)) {
                cudaFuncSetAttribute(k_pf_attn_i8<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);   // three blocks an SM
                cudaGetLastError();
                attr[dev].store(true, std::memory_order_release);
            }
            k_pf_attn_i8<false><<<dim3(T, NKVH), AI_THREADS, sizeof(AiSmem), (cudaStream_t) st>>>(qg, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc), g, pos0,
                                                                                                  cells, n_cells, card, C, r0, part);
            ck_launch("attn_prompt (int8)");
            return;
        }
    }
#endif
    k_pf_attn<false><<<dim3(T, NKVH), AP_THREADS, AP_SMEM, (cudaStream_t) st>>>(qg, reinterpret_cast<const __half*>(kc),
                                                                                reinterpret_cast<const __half*>(vc), g, pos0, cells, n_cells,
                                                                                card, C, r0, part);
    ck_launch("attn_prompt");
}

void attn_prompt_local(const float* qg, const uint16_t* kc, const uint16_t* vc, const KvPages& g, const int* pos0, const int* cells,
                       const int* n_cells, int card, int C, int r0, int T, float* out, void* st) {
    if (T == 0) return;
    const int q0 = card * ATT_OWN, kv0 = q0 / ATT_QPK, nkv = ((q0 + ATT_OWN - 1) / ATT_QPK) - kv0 + 1;
#if !FNX_HIP
    static const int i8_env = (int) env_int("FNX_PFX_ATTN_I8", -1);
    const bool i8 = i8_env >= 0 ? i8_env != 0 : attn_i8_default();
    if (i8 && g.q8 == KV_Q8) {
        int dev = 0;
        cudaGetDevice(&dev);
        if (card_cap(dev).has_imma_s8()) {
            static std::atomic<bool> attr_l[64]{};
            if (dev >= 0 && dev < 64 && !attr_l[dev].load(std::memory_order_acquire)) {
                cudaFuncSetAttribute(k_pf_attn_i8<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaGetLastError();
                attr_l[dev].store(true, std::memory_order_release);
            }
            k_pf_attn_i8<true><<<dim3(T, nkv), AI_THREADS, sizeof(AiSmem), (cudaStream_t) st>>>(qg, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc), g, pos0,
                                                                                                cells, n_cells, card, C, r0, out);
            ck_launch("attn_prompt_local (int8)");
            return;
        }
    }
#endif
    k_pf_attn<true><<<dim3(T, nkv), AP_THREADS, AP_SMEM, (cudaStream_t) st>>>(qg, reinterpret_cast<const __half*>(kc),
                                                                              reinterpret_cast<const __half*>(vc), g, pos0, cells, n_cells,
                                                                              card, C, r0, out);
    ck_launch("attn_prompt_local");
}

void attn_prompt_merge(const float* own, const float* recv, const float* qg, float* out, int C, int card, void* st) {
    k_pf_attn_merge<<<dim3(C, ATT_OWN), HD, 0, (cudaStream_t) st>>>(own, recv, qg, out, C, card);
    ck_launch("attn_prompt_merge");
}

#endif
#if FNX_KPART == 0
void ple_post(float* R, const float* key, const float* value, const float* nk, const float* nq, const float* nc, const float* convw,
              float* hist, float* hsnap, int T, float eps, void* st, float* scratch) {
    float* gated = scratch;   // gated, then normalized rows
    float* normd = scratch + (size_t) T * D;
    k_ple_gate<<<dim3(HC, T), 1024, 0, (cudaStream_t) st>>>(R, key, value, nk, nq, nc, gated, normd, eps);
    k_ple_conv<<<(D + 255) / 256, 256, 0, (cudaStream_t) st>>>(R, gated, normd, convw, hist, hsnap, T);
    ck_launch("ple_post");
}

// flags: [2 sets][kind: the reduce steps' (in), then the finished chunks' (ag)][block]; on n cards kinds 0..n-2 are in
// steps 0..n-2 and kinds n-1..2n-3 ag steps n-1..2n-3 (three cards: in step 0, in step 1, ag step 2, ag step 3)
constexpr int RB_BLOCKS = 240, RB_KINDS = 2 * NCARD - 2;
size_t ring_flag_words() { return (size_t) 2 * RB_KINDS * RB_BLOCKS; }

// block b's segment of a hop's chunk c: pairs [s0, s1) of the T * len (row, pair) elements, row-major
__device__ __forceinline__ void rb_seg(int T, int c, int& lo, int& len, int& s0, int& s1) {
    lo = clo(c);
    len = chi(c) - lo;
    const int n = T * len, seg = (n + gridDim.x - 1) / gridDim.x;
    s0 = min(n, (int) blockIdx.x * seg);
    s1 = min(n, s0 + seg);
}
__device__ __forceinline__ __half2 rb_pack(float2 v, unsigned* err) {
    if (!(fabsf(v.x) <= RING_MAX && fabsf(v.y) <= RING_MAX)) atomicOr(err, 2u);   // out of range (or NaN)
    return __floats2half2_rn(v.x, v.y);
}
// the block's writes, then its flag on the next card (one fence after the barrier covers the block's writes)
__device__ __forceinline__ void rb_signal(unsigned* flag, unsigned tag) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile unsigned*) flag = tag;
    }
}
__device__ __forceinline__ void rb_wait(const unsigned* flag, unsigned tag, unsigned* err) {
    if (threadIdx.x == 0) {
        const long long t0 = clock64();
        while (*(const volatile unsigned*) flag != tag)
            if (clock64() - t0 > 4000000000LL) { atomicOr(err, 1u); break; }
        __threadfence_system();
    }
    __syncthreads();
}
__device__ __forceinline__ float2 rb_load(const __half2* p) {
    const unsigned w = *reinterpret_cast<const volatile unsigned*>(p);   // FNX_HOSTRING: host memory, no cached read
    return __half22float2(*reinterpret_cast<const __half2*>(&w));
}

__global__ void k_ring_big(Ring r, float* x, int T, const unsigned* tagp, int call, RingMoe m) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card, set = tag & 1, b = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    const size_t in_set = (size_t) RSTEPS * r.rows * RCH, ag_set = (size_t) r.rows * NP;   // in half2 words
    __half2* in = reinterpret_cast<__half2*>(r.in) + set * 2 * in_set;
    __half2* nin = reinterpret_cast<__half2*>(r.next_in) + set * 2 * in_set;
    __half2* ag = reinterpret_cast<__half2*>(r.ag) + set * ag_set;
    __half2* nag = reinterpret_cast<__half2*>(r.next_ag) + set * ag_set;
    unsigned* fl = r.flags + (size_t) set * RB_KINDS * RB_BLOCKS;
    unsigned* nfl = r.next_flags + (size_t) set * RB_KINDS * RB_BLOCKS;
    auto slot = [&](__half2* base, int s, int t, int i) { return base + ((size_t) s * r.rows + t) * RCH + i; };
    int lo, len, s0, s1;
    {   // step 0: my part of chunk g to g+1
        rb_seg(T, g, lo, len, s0, s1);
        for (int e = s0 + tid; e < s1; e += nt) {
            const int t = e / len, i = e % len;
            *slot(nin, 0, t, i) = rb_pack(ring_x2(x, m, T, t, lo + i), r.err);
        }
        rb_signal(nfl + 0 * RB_BLOCKS + b, tag);
    }
    for (int s = 1; s < RSTEPS; ++s) {   // step s: chunk g-s arrived; add mine, on to g+1
        rb_seg(T, (g + NCARD - s) % NCARD, lo, len, s0, s1);
        rb_wait(fl + (s - 1) * RB_BLOCKS + b, tag, r.err);
        for (int e = s0 + tid; e < s1; e += nt) {
            const int t = e / len, i = e % len;
            *slot(nin, s, t, i) = rb_pack(add2(rb_load(slot(in, s - 1, t, i)), ring_x2(x, m, T, t, lo + i)), r.err);
        }
        rb_signal(nfl + s * RB_BLOCKS + b, tag);
    }
    {   // step NCARD - 1: chunk g+1 with the other cards' parts; add mine: finished. Keep it, send it on
        rb_seg(T, (g + 1) % NCARD, lo, len, s0, s1);
        rb_wait(fl + (RSTEPS - 1) * RB_BLOCKS + b, tag, r.err);
        for (int e = s0 + tid; e < s1; e += nt) {
            const int t = e / len, i = e % len;
            const __half2 v = rb_pack(add2(rb_load(slot(in, RSTEPS - 1, t, i)), ring_x2(x, m, T, t, lo + i)), r.err);
            ag[(size_t) t * NP + lo + i] = v;
            nag[(size_t) t * NP + lo + i] = v;
        }
        rb_signal(nfl + RSTEPS * RB_BLOCKS + b, tag);
    }
    for (int f = 1; f < RSTEPS; ++f) {   // step NCARD - 1 + f: chunk g-f+1 arrived finished from g-1: forward it
        rb_seg(T, (g + NCARD - f + 1) % NCARD, lo, len, s0, s1);
        rb_wait(fl + (RSTEPS - 1 + f) * RB_BLOCKS + b, tag, r.err);
        for (int e = s0 + tid; e < s1; e += nt) {
            const int t = e / len, i = e % len;
            const unsigned w = *reinterpret_cast<const volatile unsigned*>(ag + (size_t) t * NP + lo + i);
            nag[(size_t) t * NP + lo + i] = *reinterpret_cast<const __half2*>(&w);
        }
        rb_signal(nfl + (RSTEPS + f) * RB_BLOCKS + b, tag);
    }
    // the last chunk arrives (finished on two cards, forwarded on three: the previous card's last step); then
    // everything into x. Each block waits for its own segments: every block must see every chunk, so it waits on the
    // flags of the blocks that wrote them
    rb_wait(fl + (RB_KINDS - 1) * RB_BLOCKS + b, tag, r.err);
    __syncthreads();
}

// after k_ring_big on every block: all chunks are in ag (this card's own chunk g+1, chunk g from the finishing step's
// sender and the rest forwarded); a second launch reads them once every block of the first has passed its waits
__global__ void k_ring_big_out(Ring r, float* x, int T, const unsigned* tagp, int call) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int set = tag & 1;
    const __half2* ag = reinterpret_cast<const __half2*>(r.ag) + set * (size_t) r.rows * NP;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < T * NP; e += gridDim.x * blockDim.x) {
        const float2 v = rb_load(ag + e);
        x[2 * e] = v.x;
        x[2 * e + 1] = v.y;
    }
}

size_t ring_in_words(int rows) { return (size_t) 2 * RSTEPS * rows * RCH * 2; }
size_t ring_ag_words(int rows) { return (size_t) 2 * rows * N * 2; }

void ring_sum(const Ring& r, float* x, int T, const unsigned* tag, int call, void* st, const RingMoe& m) {
    ring_call_check(call, "ring_sum");
    if (T > r.rows) throw std::runtime_error("ring_sum: more rows than the ring's buffers hold");
    if (r.flags && T > MAXT) {
        if (r.f32) throw std::runtime_error("ring_sum: the chunk ring carries fp16 only");
        const int grid = std::min(RB_BLOCKS, std::max(4, (T * NP / NCARD + 255) / 256));
        k_ring_big<<<grid, 256, 0, (cudaStream_t) st>>>(r, x, T, tag, call, m);
        k_ring_big_out<<<grid, 256, 0, (cudaStream_t) st>>>(r, x, T, tag, call);
        ck_launch("ring_sum (chunk)");
        return;
    }
    int grid = std::max(4, std::min(T > MAXT ? 240 : 40, (T * NP / NCARD + 255) / 256));
#if FNX_HIP
    // FNX_RING_GRID=n (screen): the one-hop window sum on n blocks of 256 threads instead of at most 40; at 16 rows the 17 blocks left each thread 3-4 elements to push and then wait for
    // one after the other, a remote round trip each
    if (T <= MAXT) {
        static const int g = (int) env_int("FNX_RING_GRID", 0);
        if (g > 0) grid = std::min(g, (T * NP + 255) / 256);
    }
#endif
    if (r.peer && T <= MAXT) {
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        if (r.f32) {
            const int hs = peer_hotspin_iters();
            constexpr int NVEC32 = N / 4;
            const int total32 = T * NVEC32;
#if FNX_NCARD == 4
            static const int hier3_min_t = (int) env_int("FNX_HIER3_F32_MINT", 3);
            if ((r.hier_mode == 2 || (r.hier_mode < 0 && T >= hier3_min_t)) && total32 <= 16 * 512) {
                const int nth = total32 <= 4096 ? 256 : 512;
                const int nblk = (total32 + nth - 1) / nth;
                k_ring_hier3_f32_mc<<<nblk, nth, 0, (cudaStream_t) st>>>(r, x, T, tag, call, m, hs);
                ck_launch("ring_sum (hier3 exact-f32)");
                return;
            }
#endif
            if (total32 <= 1024) {
                const int nth = ((total32 + 31) / 32) * 32;
                k_ring_a2a_f32_1b<1><<<1, nth, 0, (cudaStream_t) st>>>(r, x, T, tag, call, m, hs);
            } else if (NCARD == 2 && T >= 12) {
                k_ring_a2a_f32_row<<<T, 512, 0, (cudaStream_t) st>>>(r, x, T, tag, call, m, hs);
            } else if (total32 <= 16 * 512) {
                const int nth = total32 <= 4096 ? 256 : 512;
                const int nblk = (total32 + nth - 1) / nth;
                k_ring_a2a_f32_mc<<<nblk, nth, 0, (cudaStream_t) st>>>(r, x, T, tag, call, m, hs);
            } else {
                k_ring_a2a_f32_row<<<T, 512, 0, (cudaStream_t) st>>>(r, x, T, tag, call, m, hs);
            }
            ck_launch("ring_sum (one hop, peer exact-f32)");
            return;
        }
        static const bool peer_v2 = env_int("FNX_PEER_V2", 1) != 0;
        if (peer_v2) {
            const int hs = peer_hotspin_iters();
            constexpr int NVEC = N / 8;
            const int total = T * NVEC;
#if FNX_NCARD == 4
            if (r.hier_mode > 0 && total <= 20 * 256) {
                const int nblk = (total + 255) / 256;
                const int nth = nblk == 1 ? ((total + 31) / 32) * 32 : 256;
                if (r.hier_mode == 1)
                    k_ring_hier2_v2_mc<<<nblk, nth, 0, (cudaStream_t) st>>>(r, x, T, tag, call, m, hs);
                else
                    k_ring_hier3_rs_ag_mc<<<nblk, nth, 0, (cudaStream_t) st>>>(r, x, T, tag, call, m, hs);
                ck_launch("ring_sum (hier PIX-first v2)");
                return;
            }
#endif
            if (T <= 2 && total <= 1024) {
                const int nth = ((total + 31) / 32) * 32;
                k_ring_a2a_push_v2_1b<1><<<1, nth, 0, (cudaStream_t) st>>>(r, x, T, tag, call, m, hs);
            } else if (NCARD == 2 && T >= 9) {
                // On TP2 (1 peer), per-row pipelining avoids global atomic barrier without any doorbell storm.
                k_ring_a2a_push_v2<<<T, 256, 0, (cudaStream_t) st>>>(r, x, T, tag, call, m, hs);
            } else if (total <= 20 * 256) {
                const int nblk = total <= 2048 ? 8 : (total + 255) / 256;
                const int nth = (((total + nblk - 1) / nblk + 31) / 32) * 32;
                k_ring_a2a_push_v2_mc<<<nblk, nth, 0, (cudaStream_t) st>>>(r, x, T, tag, call, m, hs);
            } else {
                k_ring_a2a_push_v2<<<T, 256, 0, (cudaStream_t) st>>>(r, x, T, tag, call, m, hs);
            }
            ck_launch("ring_sum (one hop, peer push v2)");
            return;
        }
        grid = std::min(64, std::max(4, (T * NP + 255) / 256));
#endif
        k_ring_a2a_push<<<grid, 256, 0, (cudaStream_t) st>>>(r, x, T, tag, call, m);
        ck_launch("ring_sum (one hop, peer push)");
        return;
    }
    if constexpr (NCARD == 3) {
        if (r.hier3_role != 0 && r.s2_local != nullptr && r.upi_xchg != nullptr && T <= MAXT && !r.f32) {
            k_ring_hier3<<<grid, 256, 0, (cudaStream_t) st>>>(r, x, T, tag, call, m);
            ck_launch("ring_sum (hier3 NUMA)");
            return;
        }
    }
    if (r.onehop && T <= MAXT) {
        k_ring_a2a<<<grid, 256, 0, (cudaStream_t) st>>>(r, x, T, tag, call, m);
        ck_launch("ring_sum (one hop)");
        return;
    }
    if (r.f32) k_ring<true><<<grid, 256, 0, (cudaStream_t) st>>>(r, x, T, tag, call, m);
    else k_ring<false><<<grid, 256, 0, (cudaStream_t) st>>>(r, x, T, tag, call, m);
    ck_launch("ring_sum");
}

void ring_sum_half(const Ring& r, float* x, int T, const unsigned* tag, int call, int half, void* st, const RingMoe& m) {
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    ring_call_check(call, "ring_sum_half");
    if (!r.peer || !r.f32 || T < 1 || T > MAXT || (half != 0 && half != 1) || !m.part)
        throw std::runtime_error("ring_sum_half: requires CUDA PLX P2P exact-FP32 ring with MoE part and half in {0, 1}");
    const int hs = peer_hotspin_iters();
    constexpr int NVEC32_H = N / 8;
    const int total_h = T * NVEC32_H;
    const int nth = 512;
    const int nblk = (total_h + nth - 1) / nth;
#if FNX_NCARD == 4
    static const int hier3_min_t = (int) env_int("FNX_HIER3_F32_MINT", 3);
    if (r.hier_mode == 2 || (r.hier_mode < 0 && T >= hier3_min_t)) {
        k_ring_hier3_f32_half_mc<<<nblk, nth, 0, (cudaStream_t) st>>>(r, x, T, tag, call, half, m, hs);
        ck_launch("ring_sum_half (hier3 exact-f32)");
        return;
    }
#endif
    k_ring_a2a_f32_half_mc<<<nblk, nth, 0, (cudaStream_t) st>>>(r, x, T, tag, call, half, m, hs);
    ck_launch("ring_sum_half (a2a exact-f32)");
#else
    (void) r; (void) x; (void) T; (void) tag; (void) call; (void) half; (void) st; (void) m;
    throw std::runtime_error("ring_sum_half: unsupported build configuration");
#endif
}

#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
namespace {
// Row-sharded exact FP32 router + 1-hop P2P AllGather (dedicated 33 KiB r.rtr_pk mailbox) + parallel Top-K & O(1) jobs.
// Each card owns R_SHARD = NEXP / NCARD expert rows (64 on TP4, 128 on TP2) + 1 shared-expert gate row in exact FP32.
// 0-ULP bit-exact with full FP32 router, 2x less VRAM & BW than replicated BF16, 0 B STACK.
template <int T>
__global__ void __launch_bounds__(RR_THREADS, 2) k_router_route_sharded(const float* __restrict__ W_shard, int r0,
                                                                     const float* __restrict__ x, float* __restrict__ logits,
                                                                     int* __restrict__ topi, float* __restrict__ topw,
                                                                     Job* __restrict__ gu, Job* __restrict__ dn,
                                                                     int* __restrict__ njobs, unsigned* __restrict__ counter,
                                                                     Ring r, const unsigned* __restrict__ tagp, int rtr_layer,
                                                                     int hotspin, const ExpertCache ec, int layer, int* list,
                                                                     const ShexpUp su) {
    static_assert(RR_THREADS == Q8S_THREADS, "the shared expert's q8s blocks in the router's launch");
    static_assert(NEXP % NCARD == 0 && (NEXP / NCARD) % 4 == 0, "sharded router expects NEXP divisible by 4 * NCARD");
    constexpr int NC = N / 4 / 32 / RR_WPR, L = NEXP + 1;
    constexpr int R_SHARD = NEXP / NCARD, RVEC = R_SHARD / 4;
    const int nrr = (int) gridDim.x - su.blocks;
    if ((int) blockIdx.x >= nrr) {
        shexp_up_block<T>(su, blockIdx.x - nrr);
        return;
    }
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31, rw = warp / RR_WPR, half = warp % RR_WPR;
    const int row = (int) blockIdx.x * RR_ROWS + rw;
    __shared__ float rsum[T][RR_THREADS / 32];
    if (row < R_SHARD + 1) {
        const float4* w4 = reinterpret_cast<const float4*>(W_shard + (size_t) row * N) + half * NC * 32;
        float4 wv[NC];
#pragma unroll
        for (int i = 0; i < NC; ++i) wv[i] = __ldg(w4 + i * 32 + lane);
#pragma unroll 1
        for (int t = 0; t < T; t += 2) {
            const bool two = t + 1 < T;
            const float4* x4 = reinterpret_cast<const float4*>(x + (size_t) t * N) + half * NC * 32;
            const float4* y4 = two ? x4 + N / 4 : x4;
            float a = 0.f, c = 0.f;
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const float4 b = x4[i * 32 + lane], d = y4[i * 32 + lane];
                a += wv[i].x * b.x + wv[i].y * b.y + wv[i].z * b.z + wv[i].w * b.w;
                c += wv[i].x * d.x + wv[i].y * d.y + wv[i].z * d.z + wv[i].w * d.w;
            }
            a = wsum(a);
            c = wsum(c);
            if (lane == 0) {
                rsum[t][warp] = a;
                if (two) rsum[t + 1][warp] = c;
            }
        }
    }
    __syncthreads();
    for (int q = e; q < T * RR_ROWS; q += RR_THREADS) {
        const int t = q / RR_ROWS, rr = q % RR_ROWS, srow = (int) blockIdx.x * RR_ROWS + rr;
        if (srow < R_SHARD + 1) {
            const int lrow = (srow < R_SHARD) ? (r0 + srow) : NEXP;
            logits[(size_t) t * L + lrow] = rsum[t][rr * RR_WPR] + rsum[t][rr * RR_WPR + 1];
        }
    }
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (e == 0) last = atomicAdd(counter, 1u) == (unsigned) nrr - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();

    // 1-hop P2P AllGather of T * R_SHARD FP32 logits (256 B/tok on TP4, 512 B/tok on TP2) via dedicated r.rtr_pk mailbox
    const int g = r.card;
    const int set = rtr_layer & 1;
    const unsigned rtag = (*tagp) * 256u + (unsigned) (180 + rtr_layer);
    constexpr size_t slot_v = (size_t) MAXT * RVEC;
    constexpr size_t set_v = (size_t) NCARD * slot_v;
    constexpr size_t payload_bytes = (size_t) 2 * set_v * sizeof(uint4);
    constexpr size_t flag_stride_u32 = 32u;
    auto flag_ptr = [&](void* base, int src) -> unsigned* {
        return reinterpret_cast<unsigned*>(reinterpret_cast<char*>(base) + payload_bytes)
               + ((size_t) set * NCARD + src) * flag_stride_u32;
    };
    const int total_v = T * RVEC;
    for (int idx = e; idx < total_v; idx += RR_THREADS) {
        const int t = idx / RVEC, v = idx % RVEC;
        const float* sp = logits + (size_t) t * L + r0 + v * 4;
        uint4 u4;
        u4.x = __float_as_uint(__ldcg(sp + 0));
        u4.y = __float_as_uint(__ldcg(sp + 1));
        u4.z = __float_as_uint(__ldcg(sp + 2));
        u4.w = __float_as_uint(__ldcg(sp + 3));
        const size_t off_v = (size_t) set * set_v + (size_t) g * slot_v + (size_t) t * RVEC + v;
#pragma unroll
        for (int d = 0; d < NCARD; ++d) {
            if (d != g) peer_st_v4_u32(reinterpret_cast<uint4*>(r.peer_rtr_pk[d]) + off_v, u4);
        }
    }
    __syncthreads();
    if (e == 0) {
        __threadfence_system();
#pragma unroll
        for (int d = 0; d < NCARD; ++d) {
            if (d != g) peer_st_release_u32(flag_ptr(r.peer_rtr_pk[d], g), rtag);
        }
        const long long t0 = clock64();
        unsigned pending = ((1u << NCARD) - 1u) & ~(1u << g);
        int spin = 0;
        while (pending) {
#pragma unroll
            for (int src = 0; src < NCARD; ++src) {
                if ((pending & (1u << src)) && peer_ld_acquire_u32(flag_ptr(r.rtr_pk, src)) == rtag) {
                    pending &= ~(1u << src);
                }
            }
            if (!pending) break;
            if (clock64() - t0 > 4000000000LL) {
                atomicOr(r.err, 1u);
                break;
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            if (++spin > hotspin) __nanosleep(32);
#endif
        }
    }
    __syncthreads();
    if (*(const volatile unsigned*) r.err & 1u) return;

    const uint4* mine_set = reinterpret_cast<const uint4*>(r.rtr_pk) + (size_t) set * set_v;
#pragma unroll
    for (int src = 0; src < NCARD; ++src) {
        if (src == g) continue;
        for (int idx = e; idx < total_v; idx += RR_THREADS) {
            const int t = idx / RVEC, v = idx % RVEC;
            const uint4 u4 = peer_ld_v4_u32(mine_set + (size_t) src * slot_v + (size_t) t * RVEC + v);
            float* dp = logits + (size_t) t * L + src * R_SHARD + v * 4;
            dp[0] = __uint_as_float(u4.x);
            dp[1] = __uint_as_float(u4.y);
            dp[2] = __uint_as_float(u4.z);
            dp[3] = __uint_as_float(u4.w);
        }
    }
    __threadfence();
    __syncthreads();
    router_select_and_build_jobs<T>(logits, topi, topw, gu, dn, njobs, counter, ec, layer, list);
}
}  // namespace
#endif

size_t rtr_mailbox_bytes() {
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    constexpr int R_SHARD = NEXP / NCARD, RVEC = R_SHARD / 4;
    constexpr size_t payload_bytes = (size_t) 2 * NCARD * MAXT * RVEC * sizeof(uint4);
    constexpr size_t flag_bytes = (size_t) 2 * NCARD * 32u * sizeof(unsigned);
    return payload_bytes + flag_bytes;
#else
    return 0;
#endif
}

void router_route_sharded(const float* W_shard, int r0, int nr, const float* x, float* logits, int T,
                          int* topi, float* topw, Job* jobs_gu, Job* jobs_dn, int* njobs,
                          const Ring& r, const unsigned* tag, int rtr_layer, void* st,
                          const ExpertCache* ec, int layer, int* list,
                          const Q8S* sh_gu, int sh_rows, const void* sh_y, float* sh_out) {
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    if (nr != NEXP / NCARD) throw std::runtime_error("router_route_sharded: unexpected shard row count");
    cudaStream_t s = (cudaStream_t) st;
    ShexpUp su;
    if (sh_gu) {
        if (sh_rows < 1 || sh_rows >= 4096) throw std::runtime_error("router_route_sharded: the shared gate|up takes 1..4095 rows");
        for (int k = 0; k < Q8S_SEGS; ++k) su.w.q[k] = sh_gu->q, su.w.d[k] = sh_gu->d, su.w.out[k] = sh_out, su.w.end[k] = sh_rows, su.w.stride[k] = sh_rows;
        su.rows = sh_rows, su.cols = N, su.blocks = (sh_rows + Q8S_THREADS / 32 - 1) / (Q8S_THREADS / 32);
        su.y = (const block_q8_1*) sh_y;
        int8_t* tq;
        float* td;
        twin_of(sh_y, N, tq, td);
        su.tq = tq, su.td = td;
    }
    const int grid = (nr + 1 + RR_ROWS - 1) / RR_ROWS + su.blocks;
    unsigned* counter = (unsigned*) (njobs + 1);
    const ExpertCache none{};
    const int hs = peer_hotspin_iters();
    if (ec && (layer < 0 || layer >= NL || !list)) throw std::runtime_error("router_route_sharded: a cache plan needs its layer and list");
#define FNX_RRS(t) case t: k_router_route_sharded<t><<<grid, RR_THREADS, 0, s>>>(W_shard, r0, x, logits, topi, topw, jobs_gu, jobs_dn, njobs, counter, r, tag, rtr_layer, hs, ec ? *ec : none, layer, list, su); break;
    switch (T) {
        FNX_RRS(1) FNX_RRS(2) FNX_RRS(3) FNX_RRS(4) FNX_RRS(5) FNX_RRS(6) FNX_RRS(7) FNX_RRS(8)
        FNX_RRS(9) FNX_RRS(10) FNX_RRS(11) FNX_RRS(12) FNX_RRS(13) FNX_RRS(14) FNX_RRS(15) FNX_RRS(16)
        default: throw std::runtime_error("router_route_sharded: T out of range");
    }
#undef FNX_RRS
    ck_launch("router_route_sharded");
#else
    (void) W_shard; (void) r0; (void) nr; (void) x; (void) logits; (void) T;
    (void) topi; (void) topw; (void) jobs_gu; (void) jobs_dn; (void) njobs;
    (void) r; (void) tag; (void) rtr_layer; (void) st; (void) ec; (void) layer;
    (void) list; (void) sh_gu; (void) sh_rows; (void) sh_y; (void) sh_out;
    throw std::runtime_error("router_route_sharded: unsupported build configuration");
#endif
}

#include "hc_sharded.cuh"

size_t hc_mailbox_bytes() {
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP && (FNX_NCARD == 2 || FNX_NCARD == 4)
    return HS_MAILBOX_BYTES;
#else
    return 0;
#endif
}

bool hc_down_shard_on(int T) {
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP && (FNX_NCARD == 2 || FNX_NCARD == 4)
    static const int mode = (int) env_int("FNX_HC_DOWN_SHARD", 1);
    if (mode == 0) return false;
    static const int max_t = (int) env_int("FNX_HC_DOWN_SHARD_MAXT", (NCARD == 4) ? 4 : 2);
    return T >= 1 && T <= max_t;
#else
    (void) T;
    return false;
#endif
}

void hc_read_sharded(float* R, const float* bo, const float* inj_prev, const float* w_norm, const Q8S& w_down,
                     const Q8S& w_up, const uint16_t* w_inj, float eps, float* mixed, float* inject, float* scratch,
                     const Ring& r, const unsigned* tag, int hc_call, int T, void* st, void* q8) {
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP && (FNX_NCARD == 2 || FNX_NCARD == 4)
    if (!r.peer || !r.hc_pk)
        throw std::runtime_error("hc_read_sharded: requires CUDA PLX P2P ring with hc_pk mailbox");
    HcArgs a{R, bo, inj_prev, w_norm, w_down, w_up, w_inj, eps, mixed, inject, nullptr, nullptr, nullptr, nullptr, nullptr,
             r.err, (block_q8_1*) q8};
    a.part = scratch;
    a.ssp = a.part + (size_t) H_NS * T * H_ROWS;
    a.loq = (int8_t*) (a.ssp + (size_t) T * H_NS);
    a.lod = a.ssp + (size_t) T * H_NS + (size_t) T * LR / 4;
    if (q8) twin_of(q8, N, a.tq, a.td);
    static int sh_grid[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    int grid = (dev >= 0 && dev < 64) ? sh_grid[dev] : 0;
    if (grid <= 0) {
        int sms = 0, bpsm1 = 1, bpsm2 = 1;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm1, k_hc_sharded<2>, HS_DT, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm2, k_hc_sharded_v2<MAXT>, HS_DT, 0);
        const int bpsm = std::max(1, std::min({2, bpsm1, bpsm2}));
        grid = std::min(std::max(1, sms * bpsm), HS_BLOCKS);
        if (dev >= 0 && dev < 64) sh_grid[dev] = grid;
    }
    const int hs = peer_hotspin_iters();
    cudaStream_t s = (cudaStream_t) st;
#define FNX_HCS1(t) case t: k_hc_sharded<t><<<grid, HS_DT, 0, s>>>(a, r, tag, hc_call, hs); break;
#define FNX_HCS2(t) case t: k_hc_sharded_v2<t><<<grid, HS_DT, 0, s>>>(a, r, tag, hc_call, hs); break;
    switch (T) {
        FNX_HCS1(1) FNX_HCS1(2)
        FNX_HCS2(3) FNX_HCS2(4) FNX_HCS2(5) FNX_HCS2(6) FNX_HCS2(7) FNX_HCS2(8)
        FNX_HCS2(9) FNX_HCS2(10) FNX_HCS2(11) FNX_HCS2(12) FNX_HCS2(13) FNX_HCS2(14) FNX_HCS2(15) FNX_HCS2(16)
        default: throw std::runtime_error("hc_read_sharded: T out of range");
    }
#undef FNX_HCS1
#undef FNX_HCS2
    ck_launch("hc_read_sharded");
#else
    (void) R; (void) bo; (void) inj_prev; (void) w_norm; (void) w_down; (void) w_up; (void) w_inj;
    (void) eps; (void) mixed; (void) inject; (void) scratch; (void) r; (void) tag; (void) hc_call;
    (void) T; (void) st; (void) q8;
    throw std::runtime_error("hc_read_sharded: unsupported build configuration");
#endif
}

void top_tokens(float* logits, int n, int T, int v0, const int* pen_tok, const int* pen_cnt, const int* pen_n, int pen_stride,
                const float* pen_par, float* out_v, int* out_i, unsigned* err, void* st) {
    if (n < TOPK_N) throw std::runtime_error("top_tokens: a vocabulary slice smaller than the candidates");
    k_topk_rows<<<T, TOPK_THREADS, 0, (cudaStream_t) st>>>(logits, n, v0, pen_tok, pen_cnt, pen_n, pen_stride, pen_par,
                                                         out_v, out_i, err);
    ck_launch("top_tokens");
}

void argmax(const float* logits, int rows, int T, int v0, float* best_v, int* best_i, unsigned long long* keys, unsigned* err, void* st) {
    k_argmax<false><<<dim3(AM_BLOCKS, T), AM_THREADS, 0, (cudaStream_t) st>>>(logits, rows, keys, err);
    k_argmax_fin<false><<<1, 32, 0, (cudaStream_t) st>>>(keys, T, v0, best_v, best_i);
    ck_launch("argmax");
}

namespace {
__global__ void k_penalize_row(float* L, int n, const int* pen, const float* par) {
    const int k = pen[0];
    const float repeat = par[0], freq = par[1], present = par[2];
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        const int j = pen[1 + i], cnt = pen[1 + k + i];
        if (j < 0 || j >= n || cnt <= 0) continue;
        float l = L[j];
        l = l <= 0.f ? l * repeat : l / repeat;
        L[j] = l - (float) cnt * freq - present;
    }
}
}  // namespace

void penalize_row(float* row, int n, const int* pen, const float* par, void* st) {
    k_penalize_row<<<1, 256, 0, (cudaStream_t) st>>>(row, n, pen, par);
    ck_launch("penalize_row");
}

namespace {
__global__ void k_copy_many(const CopyJob* jobs) {
    const CopyJob j = jobs[blockIdx.y];
    float4* d = reinterpret_cast<float4*>(j.dst);
    const float4* s = reinterpret_cast<const float4*>(j.src);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < j.bytes / 16; i += (size_t) gridDim.x * blockDim.x) d[i] = s[i];
}
}  // namespace

void copy_many(const CopyJob* jobs, int n, void* st) {
    if (n <= 0) return;
    k_copy_many<<<dim3(8, n), 256, 0, (cudaStream_t) st>>>(jobs);
    ck_launch("copy_many");
}
#endif

}  // namespace fnx

#if FNX_KPART == 0
namespace FNX_NS {
namespace {
template <bool PDL>
__global__ void k_hc_write(float* R, const float* bo, const float* inj) {
    const int t = blockIdx.y, e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= D) return;
    if constexpr (PDL) {
        fnx_pdl::pdl_wait();
        fnx_pdl::pdl_barrier_ptr(R);
        fnx_pdl::pdl_barrier_ptr(bo);
        fnx_pdl::pdl_barrier_ptr(inj);
    }
    const int c = e / N, i = e % N;
    R[(size_t) t * D + e] += bo[(size_t) t * N + i] * 2.0f / (1.0f + __expf(-inj[t * HC + c] / (float) HC));
    if constexpr (PDL) fnx_pdl::pdl_trigger();
}
}  // namespace
void hc_write(float* R, const float* bo, const float* inj, int T, void* st) {
    k_hc_write<false><<<dim3((D + 255) / 256, T), 256, 0, (cudaStream_t) st>>>(R, bo, inj);
    ck_launch("hc_write");
}
}  // namespace fnx

namespace FNX_NS {
namespace {
// row t (block y) of the window, if its position's block is this card's: both KV heads to the local index
__global__ void k_kv_append(const float* k, const float* v, __half* kc, __half* vc, KvPages g, int card, const int* pos0p) {
    const int t = blockIdx.y, p = *pos0p + t, j = p / 4;
    if (!g.hshard && kv_card(j) != card) return;
    const int r = g.hshard ? p : (kv_local_block(j) * 4 + p % 4);
    if (g.q8 == KV_NVFP4) {
        static_assert(HD == 256, "k_kv_append nvfp4 assumes HD == 256");
        const int i = threadIdx.x;
        uint8_t *k4 = reinterpret_cast<uint8_t*>(kc), *v4 = reinterpret_cast<uint8_t*>(vc);
#pragma unroll
        for (int kh = 0; kh < NKVH; ++kh) {
            const size_t off = kv4_row(g, r, kh);
            fnx_kv4_store_256(k4 + off, i, k[((size_t) t * NKVH + kh) * HD + i]);
            fnx_kv4_store_256(v4 + off, i, v[((size_t) t * NKVH + kh) * HD + i]);
        }
        return;
    }
    if (g.q8 == KV_Q8) {
        // a warp's 32 elements are one group: d = max |x| / 127, q = round(x / d) (llama.cpp's q8_0)
        static_assert(KV8_GROUP == 32, "a group per warp");
        int8_t *kq = reinterpret_cast<int8_t*>(kc), *vq = reinterpret_cast<int8_t*>(vc);
        const size_t at = kvq_row(g, r), sc = kvq_scale(g, r);
        for (int e = threadIdx.x; e < NKVH * HD; e += blockDim.x) {
            const float x[2] = {k[(size_t) t * NKVH * HD + e], v[(size_t) t * NKVH * HD + e]};
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const float d = wmax(fabsf(x[w])) / 127.f, id = d != 0.f ? 1.f / d : 0.f;
                (w ? vq : kq)[at + e] = (int8_t) roundf(x[w] * id);
                if ((e & 31) == 0) (w ? vc : kc)[sc + e / KV8_GROUP] = __float2half_rn(d);
            }
        }
        return;
    }
    const size_t at = kvp_row(g, r);
    for (int e = threadIdx.x; e < NKVH * HD; e += blockDim.x) {
        kc[at + e] = __float2half_rn(k[(size_t) t * NKVH * HD + e]);
        vc[at + e] = __float2half_rn(v[(size_t) t * NKVH * HD + e]);
    }
}

// k_attn_prep and k_kv_append in one launch: block (h, row t), HD threads; h < NQH: q head h normed and rotated; then
// the NKVH k heads, normed, rotated and appended; then the NKVH v heads, appended (a row whose position is another
// card's appends nothing). The same values as the two kernels
template <bool PDL>
__global__ void __launch_bounds__(HD) k_attn_prep_append(float* qg, float* k, const float* v, const float* qn, const float* kn, __half* kc,
                                                         __half* vc, KvPages g, int card, const int* pos0p, float eps, Rope base) {
    if constexpr (PDL) {
        fnx_pdl::pdl_wait();
        fnx_pdl::pdl_barrier_ptr(qg);
        fnx_pdl::pdl_barrier_ptr(k);
        fnx_pdl::pdl_barrier_ptr(v);
        fnx_pdl::pdl_barrier_ptr(pos0p);
    }
    const int t = blockIdx.y, h = blockIdx.x, i = threadIdx.x, p = *pos0p + t, j = p / 4;
    const int nq = g.hshard ? ATT_OWN : NQH;
    __shared__ float sh[32];
    if (h < nq) {
        norm_rope(qg + ((size_t) t * nq + h) * 2 * HD, qn, p, eps, base, sh);
        return;
    }
    const bool is_k = h < nq + NKVH;
    const int kh = h - nq - (is_k ? 0 : NKVH), e = kh * HD + i;
    float x;
    if (is_k) {
        float* kr = k + ((size_t) t * NKVH + kh) * HD;
        norm_rope(kr, kn, p, eps, base, sh);
        __syncthreads();
        x = kr[i];
    } else {
        x = v[(size_t) t * NKVH * HD + e];
    }
    if (!g.hshard && kv_card(j) != card) return;
    const int r = g.hshard ? p : (kv_local_block(j) * 4 + p % 4);
    __half* cache = is_k ? kc : vc;
    if (g.q8 == KV_NVFP4) {
        fnx_kv4_store_256(reinterpret_cast<uint8_t*>(cache) + kv4_row(g, r, kh), i, x);
        return;
    }
    if (g.q8 == KV_Q8) {
        static_assert(KV8_GROUP == 32 && HD % 32 == 0, "a group per warp");
        const float d = wmax(fabsf(x)) / 127.f, id = d != 0.f ? 1.f / d : 0.f;
        reinterpret_cast<int8_t*>(cache)[kvq_row(g, r) + e] = (int8_t) roundf(x * id);
        if ((e & 31) == 0) cache[kvq_scale(g, r) + e / KV8_GROUP] = __float2half_rn(d);
        return;
    }
    cache[kvp_row(g, r) + e] = __float2half_rn(x);
}
}  // namespace
namespace {
// FNX_PREFETCH_PROBE: guess[t][k], the top 10 of logits row t (NEXP each; ties: the lower index), a warp per row
__global__ void k_probe_guess(const float* logits, int T, int* guess) {
    const int t = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (t >= T) return;
    float v[NEXP / 32];
    for (int i = 0; i < NEXP / 32; ++i) v[i] = logits[(size_t) t * NEXP + lane + 32 * i];
    unsigned taken = 0;
    for (int k = 0; k < TOPK; ++k) {
        float bv = -INFINITY;
        int bi = NEXP;
        for (int i = 0; i < NEXP / 32; ++i)
            if (!(taken >> i & 1u) && v[i] > bv) bv = v[i], bi = lane + 32 * i;
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
        }
        if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
        if (lane == 0) guess[t * TOPK + k] = bi;
    }
}
// the window's distinct experts picked (topi) and guessed: cnt[0] += picked, cnt[1] += guessed, cnt[2] += both,
// cnt[3] += 1 (layer-windows); with the layer's slots (slot_of, before the window's cache plan) cnt[4] += picked and
// not in a slot, cnt[5] += those guessed, cnt[6] += guessed and neither picked nor in a slot (copies a prefetch wastes)
__global__ void k_probe_score(const int* topi, const int* guess, int T, const int* slot_of, unsigned long long* cnt) {
    __shared__ unsigned char a[NEXP], g[NEXP];
    for (int e = threadIdx.x; e < NEXP; e += blockDim.x) a[e] = g[e] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < T * TOPK; i += blockDim.x) {
        a[topi[i]] = 1;
        g[guess[i]] = 1;
    }
    __syncthreads();
    unsigned na = 0, ng = 0, nb = 0, nm = 0, nmg = 0, nw = 0;
    for (int e = threadIdx.x; e < NEXP; e += blockDim.x) {
        na += a[e];
        ng += g[e];
        nb += a[e] & g[e];
        if (slot_of && slot_of[e] < 0) {
            nm += a[e];
            nmg += a[e] & g[e];
            nw += g[e] & !a[e];
        }
    }
    atomicAdd(&cnt[0], (unsigned long long) na);
    atomicAdd(&cnt[1], (unsigned long long) ng);
    atomicAdd(&cnt[2], (unsigned long long) nb);
    if (threadIdx.x == 0) atomicAdd(&cnt[3], 1ull);
    atomicAdd(&cnt[4], (unsigned long long) nm);
    atomicAdd(&cnt[5], (unsigned long long) nmg);
    atomicAdd(&cnt[6], (unsigned long long) nw);
}
__global__ void k_route_count(const int* topi, int n, unsigned* cnt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&cnt[topi[i]], 1u);
}
__global__ void k_route_trace(const int* topi, int n, int layer, unsigned* trace, unsigned long long* len, unsigned long long cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned long long at = atomicAdd(len, 1ull);
    if (at < cap) trace[at] = (unsigned) layer << 16 | (unsigned) topi[i];
}
}  // namespace
namespace {
// the plan alone (cache_plan, moe.cuh), one warp
__global__ void __launch_bounds__(32) k_cache_plan(const Job* jobs, const int* njobs, int layer, ExpertCache ec, int* list) {
    cache_plan(jobs, njobs[0], layer, ec, list);
}
// the listed experts' matrices (gu_bytes and dn_bytes each, multiples of 16: the layer's) from their host copies to
// their slots in pool p
__global__ void __launch_bounds__(256) k_cache_copy(ExpertCache ec, int p, const int* list, size_t gu_bytes, size_t dn_bytes) {
    const int n = list[0];
    const size_t ug = gu_bytes / 16, per = ug + dn_bytes / 16;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < (size_t) n * per; i += (size_t) gridDim.x * blockDim.x) {
        const int k = (int) (i / per);
        const size_t o = i % per;
        const int g = list[1 + k];
        char* at = ec.pool[p] + (size_t) (ec.slot_of[g] - ec.s0[p]) * ec.slot_bytes[p];
        if (o < ug) reinterpret_cast<uint4*>(at)[o] = reinterpret_cast<const uint4*>(ec.host_gu[g])[o];
        else reinterpret_cast<uint4*>(at + ec.dn_off[p])[o - ug] = reinterpret_cast<const uint4*>(ec.host_dn[g])[o - ug];
    }
}
}  // namespace
void cache_copy(const ExpertCache& ec, int p, const int* list, void* st) {
    k_cache_copy<<<640, 256, 0, (cudaStream_t) st>>>(ec, p, list, ec.dn_off[p], ec.slot_bytes[p] - ec.dn_off[p]);
    ck_launch("cache_copy");
}
void moe_cache(int layer, size_t gu_stride, size_t dn_stride, const ExpertCache& ec, int* list, void* st, const Job* jobs, const int* njobs) {
    const int p = ec.pool_of[layer];
    if (gu_stride != ec.dn_off[p] || ec.dn_off[p] + dn_stride != ec.slot_bytes[p])
        throw std::runtime_error("moe_cache: the layer's experts are not its pool's size");
    if (jobs) k_cache_plan<<<1, 32, 0, (cudaStream_t) st>>>(jobs, njobs, layer, ec, list);
    k_cache_copy<<<160, 256, 0, (cudaStream_t) st>>>(ec, p, list, gu_stride, dn_stride);
    ck_launch("moe_cache");
}
namespace {
// the arena pool's slots [from, to) lent (their experts to RAM, the slots empty and ref 3), or [to, from) given back
// (empty, ref 0: the first misses take them); then lent[p] = to and the hand past the lent ones
__global__ void k_arena_slots(ExpertCache ec, int from, int to) {
    const int p = ec.arena_pool, s0 = ec.s0[p];
    const bool lend = to > from;
    for (int i = (lend ? from : to) + blockIdx.x * blockDim.x + threadIdx.x; i < (lend ? to : from); i += gridDim.x * blockDim.x) {
        const int s = s0 + i;
        if (const int o = ec.owner[s]; o >= 0) {
            ec.slot_of[o] = -1;
            ec.ep_gu[o] = ec.host_gu[o];
            ec.ep_dn[o] = ec.host_dn[o];
        }
        ec.owner[s] = -1;
        ec.ref[s] = lend ? 3 : 0;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ec.lent[p] = to;
        if (ec.hand[p] < s0 + to) ec.hand[p] = s0 + to;
    }
}
}  // namespace
void arena_slots(const ExpertCache& ec, int from, int to, void* st) {
    if (ec.arena_pool < 0 || from < 0 || to < 0 || from > ec.n[ec.arena_pool] || to > ec.n[ec.arena_pool])
        throw std::runtime_error("arena_slots: slots out of range");
    if (from == to) return;
    k_arena_slots<<<64, 256, 0, (cudaStream_t) st>>>(ec, from, to);
    ck_launch("arena_slots");
}
void route_trace(const int* topi, int n, int layer, unsigned* trace, unsigned long long* len, unsigned long long cap, void* st) {
    k_route_trace<<<(n + 255) / 256, 256, 0, (cudaStream_t) st>>>(topi, n, layer, trace, len, cap);
    ck_launch("route_trace");
}
void route_count(const int* topi, int n, unsigned* cnt, void* st) {
    k_route_count<<<(n + 255) / 256, 256, 0, (cudaStream_t) st>>>(topi, n, cnt);
    ck_launch("route_count");
}
void probe_guess(const float* logits, int T, int* guess, void* st) {
    k_probe_guess<<<1, 32 * MAXT, 0, (cudaStream_t) st>>>(logits, T, guess);
    ck_launch("probe_guess");
}
void probe_score(const int* topi, const int* guess, int T, const int* slot_of, unsigned long long* cnt, void* st) {
    k_probe_score<<<1, 128, 0, (cudaStream_t) st>>>(topi, guess, T, slot_of, cnt);
    ck_launch("probe_score");
}
// int8 K/V is prod's and the default; FNX_KV_FMT=nvfp4|int8|f16 (FNX_KV8=0: f16)
KvFmt kv_fmt() {
    static const KvFmt fmt = [] {
        if (const char* f = env_raw("FNX_KV_FMT"); f != nullptr && f[0] != '\0') {
            if (!std::strcmp(f, "nvfp4") || !std::strcmp(f, "fp4")) return KV_NVFP4;
            if (!std::strcmp(f, "int8") || !std::strcmp(f, "q8") || !std::strcmp(f, "q8_0")) return KV_Q8;
            if (!std::strcmp(f, "f16") || !std::strcmp(f, "fp16")) return KV_F16;
            throw std::runtime_error(std::string("FNX_KV_FMT: int8, f16, or nvfp4, not '") + f + "'");
        }
        const char* s = env_raw("FNX_KV8");
        if (s && std::strcmp(s, "0") && std::strcmp(s, "1")) throw std::runtime_error(std::string("FNX_KV8: 0 or 1, not '") + s + "'");
        return (!s || !std::strcmp(s, "1")) ? KV_Q8 : KV_F16;
    }();
    return fmt;
}
bool qsa_hshard() {
    static const bool on = [] {
        // Opt-in (FNX_QSA_HSHARD=1) on Qwen4 TP4: wins on short context (<= 8K, -0.66 ms/rd) by sharding wq 4x and
        // removing attention P2P merges, but replicates all KV positions (+1.1 GiB/card at 163K) and doubles per-card
        // QSA attention reads past 2K (NKVH=2 < NCARD=4). Default-OFF keeps 50K-163K prefill, decode, and VRAM optimal.
        const long long v = env_int("FNX_QSA_HSHARD", 0);
        if (v != 0 && v != 1) throw std::runtime_error("FNX_QSA_HSHARD: 0 or 1, got " + std::to_string(v));
        if (v && (NQH % NCARD != 0)) throw std::runtime_error("FNX_QSA_HSHARD requires NQH divisible by NCARD");
        return v != 0;
    }();
    return on;
}
void kv_append(const float* k, const float* v, uint16_t* kc, uint16_t* vc, const KvPages& g, int card, int T, const int* pos0, void* st) {
    k_kv_append<<<dim3(1, T), 256, 0, (cudaStream_t) st>>>(k, v, reinterpret_cast<__half*>(kc), reinterpret_cast<__half*>(vc), g, card,
                                                           pos0);
    ck_launch("kv_append");
}
void attn_prep_append(float* qg, float* k, const float* v, const float* q_norm, const float* k_norm, uint16_t* kc, uint16_t* vc,
                      const KvPages& g, int card, int T, const int* pos0, float eps, Rope base, void* st) {
    const int nq = g.hshard ? ATT_OWN : NQH;
    k_attn_prep_append<false><<<dim3(nq + 2 * NKVH, T), HD, 0, (cudaStream_t) st>>>(qg, k, v, q_norm, k_norm, reinterpret_cast<__half*>(kc),
                        reinterpret_cast<__half*>(vc), g, card, pos0, eps, base);
    ck_launch("attn_prep_append");
}
}  // namespace fnx
#endif

#if FNX_KPART == 4

namespace FNX_NS {
static std::atomic<bool> g_gdn_tc_default{true};
void gdn_tc_set_default(bool on) { g_gdn_tc_default = on; }
static std::atomic<bool> g_attn_i8_default{false};
void attn_i8_set_default(bool on) { g_attn_i8_default = on; }
bool attn_i8_default() { return g_attn_i8_default.load(); }
size_t gdn_scratch_floats(int nv) { return (size_t) MAXT * nv * HS + (size_t) nv * MAXT * GDN_Q + (size_t) MAXT * nv; }

void gdn_core(const float* qkvz, const float* ab, float* hist, const float* convw, const float* dt, const float* a, const float* nw,
              float* S, void* yq, const int* ctl, float* scratch, float* snap, float* hsnap, int nk, int nv, const int* vmap, int T,
              float eps, void* st, float* y32) {
    cudaStream_t s = (cudaStream_t) st;
    block_q8_1* y = (block_q8_1*) yq;
    int8_t* tq;
    float* td;
    twin_of(yq, nv * HS, tq, td);
#define FNX_GDN(t) k_gdn_core<t><<<nv * GDN_Q, GDN_THREADS, 0, s>>>(qkvz, ab, hist, convw, dt, a, nw, S, y, ctl, scratch, snap, hsnap, nk, nv, vmap, eps, tq, td, y32, GdnLanes{})
    switch (T) {
        case 1: FNX_GDN(1); break;
        case 2: FNX_GDN(2); break;
        case 3: FNX_GDN(3); break;
        case 4: FNX_GDN(4); break;
        case 5: FNX_GDN(5); break;
        case 6: FNX_GDN(6); break;
        case 7: FNX_GDN(7); break;
        case 8: FNX_GDN(8); break;
        case 9: FNX_GDN(9); break;
        case 10: FNX_GDN(10); break;
        case 11: FNX_GDN(11); break;
        case 12: FNX_GDN(12); break;
        case 13: FNX_GDN(13); break;
        case 14: FNX_GDN(14); break;
        case 15: FNX_GDN(15); break;
        case 16: FNX_GDN(16); break;
        default: throw std::runtime_error("gdn_core: T out of range");
    }
#undef FNX_GDN
    ck_launch("gdn_core");
}

void gdn_core_recover(const float* qkvz, const float* ab, float* hist, const float* convw, const float* dt, const float* a, const float* nw,
                      float* S, void* yq, const int* ctl, float* scratch,
                      float* rec_corr, float* rec_k_norm, float* rec_decay, float* hsnap,
                      int nk, int nv, const int* vmap, int T, float eps, void* st, float* y32) {
    cudaStream_t s = (cudaStream_t) st;
    block_q8_1* y = (block_q8_1*) yq;
    int8_t* tq;
    float* td;
    twin_of(yq, nv * HS, tq, td);
    const GdnRecoverSsm rec{rec_corr, rec_k_norm, rec_decay};
#define FNX_GDNR(t) k_gdn_core_typed<t, float><<<nv * GDN_Q, GDN_THREADS, 0, s>>>(qkvz, ab, hist, convw, dt, a, nw, S, y, ctl, scratch, rec, hsnap, nk, nv, vmap, eps, tq, td, y32)
    switch (T) {
        case 1: FNX_GDNR(1); break;
        case 2: FNX_GDNR(2); break;
        case 3: FNX_GDNR(3); break;
        case 4: FNX_GDNR(4); break;
        case 5: FNX_GDNR(5); break;
        case 6: FNX_GDNR(6); break;
        case 7: FNX_GDNR(7); break;
        case 8: FNX_GDNR(8); break;
        case 9: FNX_GDNR(9); break;
        case 10: FNX_GDNR(10); break;
        case 11: FNX_GDNR(11); break;
        case 12: FNX_GDNR(12); break;
        case 13: FNX_GDNR(13); break;
        case 14: FNX_GDNR(14); break;
        case 15: FNX_GDNR(15); break;
        case 16: FNX_GDNR(16); break;
        default: throw std::runtime_error("gdn_core_recover: T out of range");
    }
#undef FNX_GDNR
    ck_launch("gdn_core_recover");
}

void gdn_recover_ssm_commit_all(float* const* S_arr, const float* corr_all, const float* k_norm_all, const float* decay_all,
                                const int* vmap, int nk, int nv, int n_rec, int n_commit, void* st) {
    if (n_commit <= 0 || n_rec <= 0) return;
    gdn_recover_ssm_commit_all_kernel<float><<<dim3((unsigned) nv, (unsigned) (HS / 32), (unsigned) n_rec), 128, 0, (cudaStream_t) st>>>(
        S_arr, corr_all, k_norm_all, decay_all, vmap, nk, nv, n_commit);
    ck_launch("gdn_recover_ssm_commit_all");
}

void gdn_core_lanes(const float* qkvz, const float* ab, const float* convw, const float* dt, const float* a, const float* nw, void* yq,
                    float* scratch, int nk, int nv, const int* vmap, const GdnLanes& gl, int T, float eps, void* st, float* y32) {
    if (T < 1 || T > MAXT) throw std::runtime_error("gdn_core_lanes: T out of range");
    if (!gl.S || !gl.hist || !gl.ctl) throw std::runtime_error("gdn_core_lanes: no lane rows");
    int8_t* tq;
    float* td;
    twin_of(yq, nv * HS, tq, td);
    k_gdn_core<1><<<dim3(nv * GDN_Q, T), GDN_THREADS, 0, (cudaStream_t) st>>>(qkvz, ab, nullptr, convw, dt, a, nw, nullptr, (block_q8_1*) yq,
                                                                              nullptr, scratch, nullptr, nullptr, nk, nv, vmap, eps, tq, td,
                                                                              y32, gl);
    ck_launch("gdn_core_lanes");
}

void gdn_core_segs(const float* qkvz, const float* ab, const float* convw, const float* dt, const float* a, const float* nw, void* yq,
                   float* scratch, int nk, int nv, const int* vmap, const GdnLanes& gl, int nseg, int T, float eps, void* st, float* y32) {
    if (nseg < 1 || T < 1 || nseg * T > MAXT) throw std::runtime_error("gdn_core_segs: segments out of range");
    if (!gl.S || !gl.hist || !gl.ctl || !gl.row0 || !gl.snap || !gl.hsnap) throw std::runtime_error("gdn_core_segs: no segment rows");
    cudaStream_t s = (cudaStream_t) st;
    int8_t* tq;
    float* td;
    twin_of(yq, nv * HS, tq, td);
#define FNX_GDN(t) k_gdn_core<t><<<dim3(nv * GDN_Q, nseg), GDN_THREADS, 0, s>>>(qkvz, ab, nullptr, convw, dt, a, nw, nullptr, (block_q8_1*) yq, \
                                                                          nullptr, scratch, nullptr, nullptr, nk, nv, vmap, eps, tq, td, y32, gl)
    switch (T) {
        case 1: FNX_GDN(1); break;
        case 2: FNX_GDN(2); break;
        case 3: FNX_GDN(3); break;
        case 4: FNX_GDN(4); break;
        case 5: FNX_GDN(5); break;
        case 6: FNX_GDN(6); break;
        case 7: FNX_GDN(7); break;
        case 8: FNX_GDN(8); break;
        case 9: FNX_GDN(9); break;
        case 10: FNX_GDN(10); break;
        case 11: FNX_GDN(11); break;
        case 12: FNX_GDN(12); break;
        case 13: FNX_GDN(13); break;
        case 14: FNX_GDN(14); break;
        case 15: FNX_GDN(15); break;
        case 16: FNX_GDN(16); break;
        default: throw std::runtime_error("gdn_core_segs: T out of range");
    }
#undef FNX_GDN
    ck_launch("gdn_core_segs");
}

static void gdn_prompt_impl(const float* qkvz, const float* ab, float* hist, const float* convw, const float* dt, const float* a, const float* nw,
                       float* S, const int* ctl, int ng, int nk, int nv, const int* vmap, int C, float eps, float* xc, float* sq, float* y32,
                       float* chw, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    const int ch = (2 * nk + nv) * HS;
#if FNX_GDN_TC_ON
    // MG08: FNX_PF_GDN_WY=1 (default on CUDA sm_80+, ALL quant types including IQ!):
    // Zero-HBM fused conv1d+SiLU+L2 + exact 24-bit FP32 WY scan + DSMEM fused norm; k_gdn_pf_hist runs AFTER so hin is never clobbered!
    static const bool gdn_wy = fnx::env_int("FNX_PF_GDN_WY", 1) != 0;
    if (gdn_wy && gdn_wy_fused_run(qkvz, ab, hist, convw, dt, a, nw, S, ctl, nk, nv, vmap, C, eps, y32, s)) {
        k_gdn_pf_hist<<<(ch + 255) / 256, 256, 0, s>>>(qkvz, hist, ctl, ng, C, nk, nv);
        ck_launch("gdn_prompt");
        return;
    }
#endif
    k_gdn_pf_conv<<<dim3(C, 2 * nk + nv), HS, 0, s>>>(qkvz, hist, convw, ctl, xc, nk, nv);
    k_gdn_pf_hist<<<(ch + 255) / 256, 256, 0, s>>>(qkvz, hist, ctl, ng, C, nk, nv);
#if FNX_GDN_TC_ON
    // FNX_PFX_GDN_TC: legacy f16x3 TC scan fallback when FNX_PF_GDN_WY=0
    static const int gdn_tc_env = (int) fnx::env_int("FNX_PFX_GDN_TC", -1);   // -1: the file decides (gdn_tc_set_default)
    const bool gdn_tc = gdn_tc_env >= 0 ? gdn_tc_env != 0 : g_gdn_tc_default.load();
    if (gdn_tc && gdn_tc_run(xc, ab, dt, a, S, y32, nk, nv, vmap, C, s)) {
        k_gdn_pf_norm_own<<<dim3(C, nv), HS, 0, s>>>(qkvz, nw, y32, nk, nv, eps);
        ck_launch("gdn_prompt");
        return;
    }
#endif
    static const bool chunked = [] {
        const char* e = env_raw("FNX_PF_GDN_CHUNK");
        if (e && std::strcmp(e, "0") && std::strcmp(e, "1")) throw std::runtime_error(std::string("FNX_PF_GDN_CHUNK: 0 or 1, not '") + e + "'");
        return !e || !std::strcmp(e, "1");
    }();
    int dev = 0;
    cudaGetDevice(&dev);
#if FNX_HIP
    const bool chunk_smem_ok = chunked;
#else
    const bool chunk_smem_ok = chunked && (card_cap(dev).smem_optin >= GCH_REC_SMEM);
#endif
    if (chunk_smem_ok) {
        static std::atomic<bool> smem_set[64]{};
        if (dev >= 0 && dev < 64 && !smem_set[dev].load(std::memory_order_acquire)) {
            if (cudaFuncSetAttribute(k_gdn_ch_rec, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) GCH_REC_SMEM) != cudaSuccess)
                ck_launch("gdn_prompt: shared memory");
            smem_set[dev].store(true, std::memory_order_release);
        }
        // FNX_PF_GDN_CHECK=1 (debugging): the row-by-row kernel on the same inputs first, then how far the sub-chunk
        // path's outputs and end state are from its (largest difference over the largest value)
        static const bool check = env_raw("FNX_PF_GDN_CHECK") != nullptr;
        std::vector<float> y_ref, s_ref;
        const size_t ns = (size_t) nv * HS * HS, ny = (size_t) C * nv * HS;
        if (check) {
            float *s0, *yr;
            if (cudaMalloc(&s0, ns * 4) != cudaSuccess || cudaMalloc(&yr, ny * 4) != cudaSuccess) ck_launch("gdn check: alloc");
            cudaMemcpyAsync(s0, S, ns * 4, cudaMemcpyDeviceToDevice, s);
            k_gdn_pf_rec<<<nv * GDN_PF_Q, GDN_PF_THREADS, 0, s>>>(xc, ab, dt, a, S, yr, sq, nk, nv, vmap, C);
            y_ref.resize(ny), s_ref.resize(ns);
            cudaMemcpyAsync(y_ref.data(), yr, ny * 4, cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(s_ref.data(), S, ns * 4, cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(S, s0, ns * 4, cudaMemcpyDeviceToDevice, s);
            cudaStreamSynchronize(s);
            cudaFree(s0), cudaFree(yr);
        }
        k_gdn_ch_prep<<<dim3((C + GCH - 1) / GCH, nv), GCH_THREADS, 0, s>>>(xc, ab, dt, a, vmap, nk, nv, C, chw);
        k_gdn_ch_rec<<<nv * GCH_REC_BLOCKS_PER_HEAD, GCR_THREADS, GCH_REC_SMEM, s>>>(xc, chw, S, y32, nk, nv, vmap, C);
        if (check) {
            std::vector<float> y(ny), sn(ns);
            cudaMemcpyAsync(y.data(), y32, ny * 4, cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(sn.data(), S, ns * 4, cudaMemcpyDeviceToHost, s);
            cudaStreamSynchronize(s);
            auto rel = [](const std::vector<float>& r, const std::vector<float>& x) {
                double md = 0, mv = 0;
                for (size_t i = 0; i < r.size(); ++i) md = std::max(md, (double) std::fabs(r[i] - x[i])), mv = std::max(mv, (double) std::fabs(r[i]));
                return md / std::max(mv, 1e-30);
            };
            std::fprintf(stderr, "gdn check: C %d, outputs %.3g, end state %.3g (largest difference over largest value)\n", C,
                         rel(y_ref, y), rel(s_ref, sn));
        }
        k_gdn_pf_norm_own<<<dim3(C, nv), HS, 0, s>>>(qkvz, nw, y32, nk, nv, eps);
    } else {
        k_gdn_pf_rec<<<nv * GDN_PF_Q, GDN_PF_THREADS, 0, s>>>(xc, ab, dt, a, S, y32, sq, nk, nv, vmap, C);
        k_gdn_pf_norm<<<dim3(C, nv), HS, 0, s>>>(qkvz, nw, sq, y32, nk, nv, eps);
    }
    ck_launch("gdn_prompt");
}
// FNX_GDN_TIME=1 (measuring): CUDA events around every prompt GDN call of a card (conv, history, scan, norm), their GPU time summed per
// card and printed to stderr each time 36 x 32768 rows (a 32K prompt through the 36 recurrent layers) have gone through it (the events are read a call late, nothing waits on the GPU)
void gdn_prompt(const float* qkvz, const float* ab, float* hist, const float* convw, const float* dt, const float* a, const float* nw,
                float* S, const int* ctl, int ng, int nk, int nv, const int* vmap, int C, float eps, float* xc, float* sq, float* y32,
                float* chw, void* st) {
    static const bool timed = fnx::env_int("FNX_GDN_TIME", 0) != 0;
    if (!timed) {
        gdn_prompt_impl(qkvz, ab, hist, convw, dt, a, nw, S, ctl, ng, nk, nv, vmap, C, eps, xc, sq, y32, chw, st);
        return;
    }
    struct Rec { cudaEvent_t e0, e1; int rows; };
    struct Dev { std::vector<Rec> pend; double ms = 0; long rows = 0, calls = 0, since = 0; };
    static thread_local Dev devs[16];
    int dev = 0;
    cudaGetDevice(&dev);
    Dev& d = devs[dev & 15];
    cudaStream_t s = (cudaStream_t) st;
    Rec r{nullptr, nullptr, C};
    cudaEventCreate(&r.e0), cudaEventCreate(&r.e1);
    cudaEventRecord(r.e0, s);
    gdn_prompt_impl(qkvz, ab, hist, convw, dt, a, nw, S, ctl, ng, nk, nv, vmap, C, eps, xc, sq, y32, chw, st);
    cudaEventRecord(r.e1, s);
    d.pend.push_back(r);
    while (!d.pend.empty() && cudaEventQuery(d.pend.front().e1) == cudaSuccess) {
        Rec q = d.pend.front();
        d.pend.erase(d.pend.begin());
        float ms = 0;
        cudaEventElapsedTime(&ms, q.e0, q.e1);
        d.ms += ms, d.rows += q.rows, d.since += q.rows, ++d.calls;
        cudaEventDestroy(q.e0), cudaEventDestroy(q.e1);
        if (d.since >= 36L * 32768) {
            std::fprintf(stderr, "gdn time: card %d: %.1f ms GPU over %ld calls, %ld rows (%.4f ms a row)\n", dev, d.ms, d.calls, d.rows, d.ms / (double) d.rows);
            d.ms = 0, d.rows = d.calls = d.since = 0;
        }
    }
}

size_t gdn_prompt_work_floats(int C, int nv) { return (size_t) ((C + GCH - 1) / GCH) * nv * GCH_PREP_FLOATS; }
}  // namespace fnx
#endif

namespace FNX_NS {
#if FNX_KPART == 8
void router_route(const float* W, const float* x, float* logits, int T, int* topi, float* topw, Job* jobs_gu, Job* jobs_dn,
                  int* njobs, void* st, const ExpertCache* ec, int layer, int* list, const Q8S* sh_gu, int sh_rows, const void* sh_y,
                  float* sh_out, const uint16_t* W_bf16) {
    cudaStream_t s = (cudaStream_t) st;
    ShexpUp su;
    if (sh_gu) {
        if (sh_rows < 1 || sh_rows >= 4096) throw std::runtime_error("router_route: the shared gate|up takes 1..4095 rows");
        for (int k = 0; k < Q8S_SEGS; ++k) su.w.q[k] = sh_gu->q, su.w.d[k] = sh_gu->d, su.w.out[k] = sh_out, su.w.end[k] = sh_rows, su.w.stride[k] = sh_rows;
        su.rows = sh_rows, su.cols = N, su.blocks = (sh_rows + Q8S_THREADS / 32 - 1) / (Q8S_THREADS / 32);
        su.y = (const block_q8_1*) sh_y;
        int8_t* tq;
        float* td;
        twin_of(sh_y, N, tq, td);
        su.tq = tq, su.td = td;
    }
    const int grid = (NEXP + 1 + RR_ROWS - 1) / RR_ROWS + su.blocks;
    unsigned* counter = (unsigned*) (njobs + 1);
    const ExpertCache none{};
    if (ec && (layer < 0 || layer >= NL || !list)) throw std::runtime_error("router_route: a cache plan needs its layer and list");
#define FNX_RR(t) do { \
        if (W_bf16) k_router_route<t, true><<<grid, RR_THREADS, 0, s>>>(W_bf16, x, logits, topi, topw, jobs_gu, jobs_dn, njobs, counter, ec ? *ec : none, layer, list, su); \
        else k_router_route<t, false><<<grid, RR_THREADS, 0, s>>>(W, x, logits, topi, topw, jobs_gu, jobs_dn, njobs, counter, ec ? *ec : none, layer, list, su); \
    } while (0)
    switch (T) {
        case 1: FNX_RR(1); break;
        case 2: FNX_RR(2); break;
        case 3: FNX_RR(3); break;
        case 4: FNX_RR(4); break;
        case 5: FNX_RR(5); break;
        case 6: FNX_RR(6); break;
        case 7: FNX_RR(7); break;
        case 8: FNX_RR(8); break;
        case 9: FNX_RR(9); break;
        case 10: FNX_RR(10); break;
        case 11: FNX_RR(11); break;
        case 12: FNX_RR(12); break;
        case 13: FNX_RR(13); break;
        case 14: FNX_RR(14); break;
        case 15: FNX_RR(15); break;
        case 16: FNX_RR(16); break;
        default: throw std::runtime_error("router_route: T out of range");
    }
#undef FNX_RR
    ck_launch("router_route");
}

#endif
#if FNX_KPART == 2 || FNX_KPART == 9 || FNX_KPART == 10 || FNX_KPART == 11
void moe_gate_up_plain(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const void* xq, float* gu, void* st);
void moe_gate_up_iq_sd(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const void* xq, float* gu, void* st,
                       bool fuse_act);
void gu_q4k_launch_fn(int T, const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const void* y, float* out,
                      void* st, bool fuse_act = false);
void gu_q4k_big_launch_fn(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const void* y, float* out,
                          void* st);
#endif
#if FNX_KPART == 9
namespace {
void moe_mm(bool down, const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const void* in, void* out,
            void* st, int tt = 0, bool pre_hq = false) {
    const int T = tt ? tt : njobs_max / TOPK;   // the most rows a job has
    const MoeW w{(const char*) A.p, sa, A.row_bytes, A.n_out, A.n_in, A.ep};
    cudaStream_t s = (cudaStream_t) st;
    switch (A.type) {
        case T_Q4_K:
            if (down) moe_launch<GGML_TYPE_Q4_K>(down, w, jobs, njobs, njobs_max, in, (float*) out, s, T, pre_hq);
            else gu_q4k_launch_fn(T, A, sa, jobs, njobs, njobs_max, in, (float*) out, st, false);
            break;
        case T_Q5_K: moe_launch<GGML_TYPE_Q5_K>(down, w, jobs, njobs, njobs_max, in, (float*) out, s, T, pre_hq); break;
        case T_Q4_1: moe_launch<GGML_TYPE_Q4_1>(down, w, jobs, njobs, njobs_max, in, (float*) out, s, T, pre_hq); break;
        case T_Q5_1: moe_launch<GGML_TYPE_Q5_1>(down, w, jobs, njobs, njobs_max, in, (float*) out, s, T, pre_hq); break;
        case T_Q4_0: moe_launch<GGML_TYPE_Q4_0>(down, w, jobs, njobs, njobs_max, in, (float*) out, s, T, pre_hq); break;
        case T_Q8_0: moe_launch<GGML_TYPE_Q8_0>(down, w, jobs, njobs, njobs_max, in, (float*) out, s, T, pre_hq); break;
        case T_IQ4_NL: moe_launch<GGML_TYPE_IQ4_NL>(down, w, jobs, njobs, njobs_max, in, (float*) out, s, T, pre_hq); break;
        case T_IQ4_XS: moe_launch<GGML_TYPE_IQ4_XS>(down, w, jobs, njobs, njobs_max, in, (float*) out, s, T, pre_hq); break;
        case T_IQ3_S: moe_launch<GGML_TYPE_IQ3_S>(down, w, jobs, njobs, njobs_max, in, (float*) out, s, T, pre_hq); break;
        case T_IQ3_XXS: moe_launch<GGML_TYPE_IQ3_XXS>(down, w, jobs, njobs, njobs_max, in, (float*) out, s, T, pre_hq); break;
        case T_IQ2_S: moe_launch<GGML_TYPE_IQ2_S>(down, w, jobs, njobs, njobs_max, in, (float*) out, s, T, pre_hq); break;
        case T_Q4_K_128:
            if (!down) throw std::runtime_error("moe_gate_up: T_Q4_K_128 is down-only");
            moe_down_128_launch<T_Q4_K_128>(w, jobs, njobs, njobs_max, in, (float*) out, s, T, pre_hq);
            break;
        case T_Q5_K_128:
            if (!down) throw std::runtime_error("moe_gate_up: T_Q5_K_128 is down-only");
            moe_down_128_launch<T_Q5_K_128>(w, jobs, njobs, njobs_max, in, (float*) out, s, T, pre_hq);
            break;
        case T_IQ4_XS_128:
            if (!down) throw std::runtime_error("moe_gate_up: T_IQ4_XS_128 is down-only");
            moe_down_128_launch<T_IQ4_XS_128>(w, jobs, njobs, njobs_max, in, (float*) out, s, T, pre_hq);
            break;
        default: throw std::runtime_error("moe: expert type " + std::to_string(A.type) + " not handled");
    }
    ck_launch(down ? "moe_down" : "moe_gate_up");
}

__global__ void k_swiglu_stacked(const float* gu, block_q8_1* hq, int ffs, int8_t* tq, float* td) {
    const int t = blockIdx.y, b = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= ffs / 32) return;
    const float* g = gu + (size_t) t * 2 * ffs;
    const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
    const float amax = wmax(fabsf(xi)), sum = wsum(xi);
    const float d = amax / 127.0f;
    block_q8_1& y = hq[(size_t) t * (ffs / 32) + b];
    const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
    y.qs[lane] = qv;
    if (lane == 0) y.ds = make_half2(__float2half(d), __float2half(sum));
    if (tq) {
        tq[(size_t) t * ffs + b * 32 + lane] = qv;
        if (lane == 0) td[(size_t) t * (ffs / 32) + b] = __half2float(__float2half(d));
    }
}
}  // namespace

void moe_gate_up_plain(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const void* xq, float* gu, void* st) {
    moe_mm(false, A, sa, jobs, njobs, njobs_max, xq, gu, st);
}
void moe_gate_up_jobs(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_cap, const void* xq, float* gu, void* st) {
    moe_mm(false, A, sa, jobs, njobs, njobs_cap, xq, gu, st, MAXT);
}
void moe_down(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const float* gu, float* part, void* st, bool pre_hq) {
    moe_mm(true, A, sa, jobs, njobs, njobs_max, gu, part, st, 0, pre_hq);
}
void swiglu_stacked_q8_1(const float* gu, void* hq, int ffs, int T, void* st) {
    int8_t* tq;
    float* td;
    twin_of(hq, ffs, tq, td);
    k_swiglu_stacked<<<dim3((ffs / 32 + 7) / 8, T), 256, 0, (cudaStream_t) st>>>(gu, (block_q8_1*) hq, ffs, tq, td);
    ck_launch("swiglu_stacked_q8_1");
}
#endif
#if FNX_KPART == 11
void moe_gate_up_iq_sd(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const void* xq, float* gu, void* st,
                       bool fuse_act) {
    const MoeW w{(const char*) A.p, sa, A.row_bytes, A.n_out, A.n_in, A.ep};
    const int T = njobs_max / TOPK;
    cudaStream_t s = (cudaStream_t) st;
    const block_q8_1* y = (const block_q8_1*) xq;
    switch (A.type) {
        case T_IQ4_NL: gu_sd_launch<GGML_TYPE_IQ4_NL>(T, w, jobs, njobs, njobs_max, y, gu, s, fuse_act); break;
        case T_IQ4_XS: gu_sd_launch<GGML_TYPE_IQ4_XS>(T, w, jobs, njobs, njobs_max, y, gu, s, fuse_act); break;
        case T_IQ3_S: gu_sd_launch<GGML_TYPE_IQ3_S>(T, w, jobs, njobs, njobs_max, y, gu, s, fuse_act); break;
        case T_IQ3_XXS: gu_sd_launch<GGML_TYPE_IQ3_XXS>(T, w, jobs, njobs, njobs_max, y, gu, s, fuse_act); break;
        case T_IQ2_S: gu_sd_launch<GGML_TYPE_IQ2_S>(T, w, jobs, njobs, njobs_max, y, gu, s, fuse_act); break;
        default: throw std::runtime_error("moe_gate_up: unsupported IQ expert type " + std::to_string(A.type));
    }
    ck_launch(fuse_act ? "moe_gate_up (fused swiglu+q8_1)" : "moe_gate_up");
}
#endif
#if FNX_KPART == 2
void gu_q4k_launch_fn(int T, const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const void* y, float* out,
                      void* st, bool fuse_act) {
    const MoeW w{(const char*) A.p, sa, A.row_bytes, A.n_out, A.n_in, A.ep};
    gu_q4k_launch(T, w, jobs, njobs, njobs_max, (const block_q8_1*) y, out, (cudaStream_t) st, fuse_act);
}
void gu_q4k_big_launch_fn(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const void* y, float* out,
                          void* st) {
    const MoeW w{(const char*) A.p, sa, A.row_bytes, A.n_out, A.n_in, A.ep};
    gu_q4k_big_launch(w, jobs, njobs, njobs_cap, (const block_q8_1*) y, out, (cudaStream_t) st);
}
void moe_gate_up(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const void* xq, float* gu, void* st,
                 const Q8S* sh_down, int sh_ffs, const float* sh_gu, float* sh_out, bool fuse_act) {
    const int T = njobs_max / TOPK;
    cudaStream_t s = (cudaStream_t) st;
    if (sh_down) {
        if (sh_ffs < 32 || sh_ffs > SH_MAXF || sh_ffs % 32) throw std::runtime_error("moe_gate_up: the shared expert's FF slice");
        ShexpDown sd{};
        for (int k = 0; k < Q8S_SEGS; ++k) sd.w.q[k] = sh_down->q, sd.w.d[k] = sh_down->d, sd.w.out[k] = sh_out, sd.w.end[k] = N, sd.w.stride[k] = N;
        sd.rows = N, sd.ffs = sh_ffs, sd.gu = sh_gu;
        shexp_down_launch(sd, T, s);
    }
    if (!sh_down && !fuse_act) {
        moe_gate_up_plain(A, sa, jobs, njobs, njobs_max, xq, gu, st);
        return;
    }
    if (A.type == T_IQ4_NL || A.type == T_IQ4_XS || A.type == T_IQ3_S || A.type == T_IQ3_XXS || A.type == T_IQ2_S) {
        moe_gate_up_iq_sd(A, sa, jobs, njobs, njobs_max, xq, gu, st, fuse_act);
        return;
    }
    const MoeW w{(const char*) A.p, sa, A.row_bytes, A.n_out, A.n_in, A.ep};
    const block_q8_1* y = (const block_q8_1*) xq;
    switch (A.type) {
        case T_Q4_K: gu_q4k_launch(T, w, jobs, njobs, njobs_max, y, gu, s, fuse_act); break;
        case T_Q5_K: gu_sd_launch<GGML_TYPE_Q5_K>(T, w, jobs, njobs, njobs_max, y, gu, s, fuse_act); break;
        case T_Q4_1: gu_sd_launch<GGML_TYPE_Q4_1>(T, w, jobs, njobs, njobs_max, y, gu, s, fuse_act); break;
        case T_Q5_1: gu_sd_launch<GGML_TYPE_Q5_1>(T, w, jobs, njobs, njobs_max, y, gu, s, fuse_act); break;
        case T_Q4_0: gu_sd_launch<GGML_TYPE_Q4_0>(T, w, jobs, njobs, njobs_max, y, gu, s, fuse_act); break;
        case T_Q8_0: gu_sd_launch<GGML_TYPE_Q8_0>(T, w, jobs, njobs, njobs_max, y, gu, s, fuse_act); break;
        default: throw std::runtime_error("moe_gate_up: unsupported expert type " + std::to_string(A.type));
    }
    ck_launch(fuse_act ? "moe_gate_up (fused swiglu+q8_1)" : "moe_gate_up (with the shared expert)");
}
#endif
#if FNX_KPART == 10
namespace {
void moe_mm_big(bool down, const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const void* in, void* out,
                void* st) {
    const MoeW w{(const char*) A.p, sa, A.row_bytes, A.n_out, A.n_in, A.ep};
    cudaStream_t s = (cudaStream_t) st;
    switch (A.type) {
        case T_Q4_K:
            if (down) moe_launch_big<GGML_TYPE_Q4_K>(down, w, jobs, njobs, njobs_cap, in, (float*) out, s);
            else gu_q4k_big_launch_fn(A, sa, jobs, njobs, njobs_cap, in, (float*) out, st);
            break;
        case T_Q5_K: moe_launch_big<GGML_TYPE_Q5_K>(down, w, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_Q4_1: moe_launch_big<GGML_TYPE_Q4_1>(down, w, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_Q5_1: moe_launch_big<GGML_TYPE_Q5_1>(down, w, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_Q4_0: moe_launch_big<GGML_TYPE_Q4_0>(down, w, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_Q8_0: moe_launch_big<GGML_TYPE_Q8_0>(down, w, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_IQ4_NL: moe_launch_big<GGML_TYPE_IQ4_NL>(down, w, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_IQ4_XS: moe_launch_big<GGML_TYPE_IQ4_XS>(down, w, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_IQ3_S: moe_launch_big<GGML_TYPE_IQ3_S>(down, w, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_IQ3_XXS: moe_launch_big<GGML_TYPE_IQ3_XXS>(down, w, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_IQ2_S: moe_launch_big<GGML_TYPE_IQ2_S>(down, w, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_Q4_K_128:
            if (!down) throw std::runtime_error("moe_gate_up_big: T_Q4_K_128 is down-only");
            moe_down_big_128_launch<T_Q4_K_128>(w, jobs, njobs, njobs_cap, in, (float*) out, s);
            break;
        case T_Q5_K_128:
            if (!down) throw std::runtime_error("moe_gate_up_big: T_Q5_K_128 is down-only");
            moe_down_big_128_launch<T_Q5_K_128>(w, jobs, njobs, njobs_cap, in, (float*) out, s);
            break;
        case T_IQ4_XS_128:
            if (!down) throw std::runtime_error("moe_gate_up_big: T_IQ4_XS_128 is down-only");
            moe_down_big_128_launch<T_IQ4_XS_128>(w, jobs, njobs, njobs_cap, in, (float*) out, s);
            break;
        default: throw std::runtime_error("moe: expert type " + std::to_string(A.type) + " not handled");
    }
    ck_launch(down ? "moe_down (big jobs)" : "moe_gate_up (big jobs)");
}
}  // namespace

void moe_gate_up_big(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const void* xq, float* gu, void* st) {
    moe_mm_big(false, A, sa, jobs, njobs, njobs_cap, xq, gu, st);
}
void moe_down_big(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const float* gu, float* part, void* st) {
    moe_mm_big(true, A, sa, jobs, njobs, njobs_cap, gu, part, st);
}
#endif
}  // namespace fnx

namespace FNX_NS {
#if FNX_KPART == 6
namespace {
template <int T, int Q8S_R, bool SPLIT, bool SEG>
__global__ void __launch_bounds__(Q8S_THREADS) k_q8s_pdl(const Q8Segs g, int rows, int cols, const block_q8_1* y,
                                                        const int8_t* tq, const float* td) {
#if !defined(__HIPCC__) && (!defined(FNX_HIP) || !FNX_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    // Prefetch first K-tile of constant read-only weights into L1/L2 BEFORE griddepcontrol.wait (zero extra live regs!).
    {
        constexpr int Q8S_ROWS = Q8S_THREADS / 32 * Q8S_R;
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const int row0 = blockIdx.x * Q8S_ROWS + warp * Q8S_R;
        const int c = lane * 16;
        if (c < cols) {
            const int b = c >> 5, nb = cols >> 5;
#pragma unroll
            for (int r = 0; r < Q8S_R; ++r) {
                const int row = min(row0 + r, rows - 1);
                const int s = SEG ? q8s_seg(g, row) : 0;
                const int lr = SEG ? (row - q8s_pick(s, 0, g.end[0], g.end[1])) : row;
                const char* pq = reinterpret_cast<const char*>(q8s_pick(s, g.q[0], g.q[1], g.q[2]) + (size_t) lr * cols + c);
                const char* pd = reinterpret_cast<const char*>(q8s_pick(s, g.d[0], g.d[1], g.d[2]) + (size_t) lr * nb + b);
                asm volatile("prefetch.global.L1 [%0];" :: "l"(pq));
                if ((lane & 1) == 0) asm volatile("prefetch.global.L1 [%0];" :: "l"(pd));
            }
        }
    }
#endif
    fnx_pdl::pdl_wait();
    fnx_pdl::pdl_barrier_ptr(y);
    fnx_pdl::pdl_barrier_ptr(tq);
    fnx_pdl::pdl_barrier_ptr(td);
    q8s_block<T, Q8S_R, SPLIT, SEG>(g, rows, cols, y, tq, td, blockIdx.x);
    fnx_pdl::pdl_trigger();
}
template <int R, bool SPLIT, bool SEG>
void q8s_launch(const Q8Segs& g, int rows, int cols, const block_q8_1* y, const int8_t* tq, const float* td, int T, cudaStream_t s) {
    const dim3 grid((rows + Q8S_THREADS / 32 * R - 1) / (Q8S_THREADS / 32 * R));
    const bool use_pdl = fnx_pdl::pdl_scope() && fnx_pdl::pdl_supported();
#define FNX_Q8S(t) do { \
        if (use_pdl) fnx_pdl::launch_pdl(k_q8s_pdl<t, R, SPLIT, SEG>, grid, dim3(Q8S_THREADS), 0, s, g, rows, cols, y, tq, td); \
        else k_q8s<t, R, SPLIT, SEG><<<grid, Q8S_THREADS, 0, s>>>(g, rows, cols, y, tq, td); \
    } while (0)
    switch (T) {
        case 1: FNX_Q8S(1); break;
        case 2: FNX_Q8S(2); break;
        case 3: FNX_Q8S(3); break;
        case 4: FNX_Q8S(4); break;
        case 5: FNX_Q8S(5); break;
        case 6: FNX_Q8S(6); break;
        case 7: FNX_Q8S(7); break;
        case 8: FNX_Q8S(8); break;
        case 9: FNX_Q8S(9); break;
        case 10: FNX_Q8S(10); break;
        case 11: FNX_Q8S(11); break;
        case 12: FNX_Q8S(12); break;
        case 13: FNX_Q8S(13); break;
        case 14: FNX_Q8S(14); break;
        case 15: FNX_Q8S(15); break;
        case 16: FNX_Q8S(16); break;
        default: throw std::runtime_error("q8s_gemv: T out of range");
    }
#undef FNX_Q8S
}
template <int R, bool SEG>
void q8s_launch(const Q8Segs& g, int rows, int cols, const block_q8_1* y, int T, cudaStream_t s) {
    int8_t* tq;
    float* td;
    twin_of(y, cols, tq, td);
    if (tq) q8s_launch<R, true, SEG>(g, rows, cols, y, tq, td, T, s);
    else q8s_launch<R, false, SEG>(g, rows, cols, y, nullptr, nullptr, T, s);
}
template <bool SEG>
void q8s_run(const Q8Segs& g, int rows, int cols, const void* y, int T, void* st) {
    if (cols % 16) throw std::runtime_error("q8s_gemv: columns must be a multiple of 16");
    const block_q8_1* yq = (const block_q8_1*) y;
    cudaStream_t s = (cudaStream_t) st;
    // rows per warp: four for big matrices (activation loads shared by more rows), one when that leaves few blocks. The
    // segmented variant only for its one use, q/k/v (8192 rows and more): fewer kernels to compile
    if constexpr (SEG) {
#if FNX_QWEN4
        if (rows >= 8192) q8s_launch<4, SEG>(g, rows, cols, yq, T, s);
        else q8s_launch<2, SEG>(g, rows, cols, yq, T, s);
#else
        if (rows < 8192) throw std::runtime_error("q8s_gemv_segs: compiled for 8192 rows or more (q, k and v)");
        q8s_launch<4, SEG>(g, rows, cols, yq, T, s);
#endif
    } else {
#if FNX_27B
        // up to 4 rows by the window (the 27B's windows, bin/s27_run S27_BENCH=1: 1 row 19.4 -> 18.3 ms, 4 rows
        // 24.5 -> 22.3), past that by the matrix (5 to 16 rows: choosing by the window was no faster)
        if (T <= 2) q8s_launch<2, SEG>(g, rows, cols, yq, T, s);
        else if (T <= 4) q8s_launch<1, SEG>(g, rows, cols, yq, T, s);
        else if (rows >= 8192) q8s_launch<4, SEG>(g, rows, cols, yq, T, s);
        else if (rows >= 4096) q8s_launch<2, SEG>(g, rows, cols, yq, T, s);
        else q8s_launch<1, SEG>(g, rows, cols, yq, T, s);
#elif FNX_QWEN4
        if (rows >= 8192) q8s_launch<4, SEG>(g, rows, cols, yq, T, s);
        else if (rows >= 2048) q8s_launch<2, SEG>(g, rows, cols, yq, T, s);
        else q8s_launch<1, SEG>(g, rows, cols, yq, T, s);
#else
        if (rows >= 8192) q8s_launch<4, SEG>(g, rows, cols, yq, T, s);
        else if (rows >= 4096) q8s_launch<2, SEG>(g, rows, cols, yq, T, s);
        else q8s_launch<1, SEG>(g, rows, cols, yq, T, s);
#endif
    }
    ck_launch("q8s_gemv");
}
}  // namespace

void q8s_gemv(const Q8S& w, int rows, int cols, const void* y, float* out, int out_stride, int T, void* st) {
    Q8Segs g{};
    for (int s = 0; s < Q8S_SEGS; ++s) g.q[s] = w.q, g.d[s] = w.d, g.out[s] = out, g.end[s] = rows, g.stride[s] = out_stride;
    q8s_run<false>(g, rows, cols, y, T, st);
}

void q8s_gemv_segs(const Q8S* w, const int* rows, float* const* out, const int* out_stride, int n, int cols, const void* y, int T,
                   void* st) {
    if (n < 1 || n > Q8S_SEGS) throw std::runtime_error("q8s_gemv_segs: 1.." + std::to_string(Q8S_SEGS) + " matrices");
    Q8Segs g{};
    int end = 0;
    for (int s = 0; s < Q8S_SEGS; ++s) {
        const int k = std::min(s, n - 1);   // past n: the last segment again (no row reaches it)
        if (s < n) end += rows[s];
        g.q[s] = w[k].q, g.d[s] = w[k].d, g.out[s] = out[k], g.end[s] = end, g.stride[s] = out_stride[k];
    }
    q8s_run<true>(g, end, cols, y, T, st);
}

#endif
#if FNX_KPART == 7
namespace {
template <int R, bool SPLIT>
void q8s_ab_launch(const Q8Segs& g, int rows, int cols, const block_q8_1* y, const int8_t* tq, const float* td, const float* W,
                   const float* x, float* yf, int rf, int T, cudaStream_t s) {
    const dim3 grid(rf + (rows + Q8S_THREADS / 32 * R - 1) / (Q8S_THREADS / 32 * R));
    const bool use_pdl = fnx_pdl::pdl_scope() && fnx_pdl::pdl_supported();
#define FNX_QA(t) do { \
        if (use_pdl) fnx_pdl::launch_pdl(k_q8s_ab_pdl<t, R, SPLIT>, grid, dim3(Q8S_THREADS), 0, s, g, rows, cols, y, tq, td, W, x, yf, rf); \
        else k_q8s_ab<t, R, SPLIT><<<grid, Q8S_THREADS, 0, s>>>(g, rows, cols, y, tq, td, W, x, yf, rf); \
    } while (0)
    switch (T) {
        case 1: FNX_QA(1); break;
        case 2: FNX_QA(2); break;
        case 3: FNX_QA(3); break;
        case 4: FNX_QA(4); break;
        case 5: FNX_QA(5); break;
        case 6: FNX_QA(6); break;
        case 7: FNX_QA(7); break;
        case 8: FNX_QA(8); break;
        case 9: FNX_QA(9); break;
        case 10: FNX_QA(10); break;
        case 11: FNX_QA(11); break;
        case 12: FNX_QA(12); break;
        case 13: FNX_QA(13); break;
        case 14: FNX_QA(14); break;
        case 15: FNX_QA(15); break;
        case 16: FNX_QA(16); break;
        default: throw std::runtime_error("q8s_gemv_f32: T out of range");
    }
#undef FNX_QA
}
template <int R>
void q8s_ab_launch(const Q8Segs& g, int rows, int cols, const block_q8_1* y, const float* W, const float* x, float* yf, int rf, int T,
                   cudaStream_t s) {
    int8_t* tq;
    float* td;
    twin_of(y, cols, tq, td);
    if (tq) q8s_ab_launch<R, true>(g, rows, cols, y, tq, td, W, x, yf, rf, T, s);
    else q8s_ab_launch<R, false>(g, rows, cols, y, nullptr, nullptr, W, x, yf, rf, T, s);
}
}  // namespace

void q8s_gemv_f32(const Q8S& w, int rows, int cols, const void* y, float* out, const float* W, const float* x, float* yf, int rf, int T,
                  void* st) {
    if (cols % 16) throw std::runtime_error("q8s_gemv_f32: columns must be a multiple of 16");
    if (rf < 1 || rf > 160) throw std::runtime_error("q8s_gemv_f32: the f32 matrix takes 1..160 rows (a block a row)");
    Q8Segs g{};
    for (int s = 0; s < Q8S_SEGS; ++s) g.q[s] = w.q, g.d[s] = w.d, g.out[s] = out, g.end[s] = rows, g.stride[s] = rows;
    const block_q8_1* yq = (const block_q8_1*) y;
    cudaStream_t s = (cudaStream_t) st;
    // compiled for its one use, qkvz, as q8s_gemv alone would run them: 4096 to 8191 rows two a warp; the 27B's 8192
    // and more (on two cards) four
#if FNX_27B
    if (rows < 4096) throw std::runtime_error("q8s_gemv_f32: compiled for 4096 rows or more (qkvz)");
    if (rows >= 8192) q8s_ab_launch<4>(g, rows, cols, yq, W, x, yf, rf, T, s);
    else q8s_ab_launch<2>(g, rows, cols, yq, W, x, yf, rf, T, s);
#elif FNX_QWEN4
    if (rows >= 8192) throw std::runtime_error("q8s_gemv_f32: compiled for < 8192 rows (qkvz)");
    if (rows >= 2048) q8s_ab_launch<2>(g, rows, cols, yq, W, x, yf, rf, T, s);
    else q8s_ab_launch<1>(g, rows, cols, yq, W, x, yf, rf, T, s);
#else
    if (rows < 4096 || rows >= 8192) throw std::runtime_error("q8s_gemv_f32: compiled for 4096..8191 rows (qkvz)");
    q8s_ab_launch<2>(g, rows, cols, yq, W, x, yf, rf, T, s);
#endif
    ck_launch("q8s_gemv_f32");
}
#endif
}  // namespace fnx

#if FNX_KPART == 0
namespace FNX_NS {
namespace {
// one load per 32-byte sector (L2 fills sectors, not whole lines)
__global__ void k_l2_prefetch(const char* p, size_t sectors, unsigned* sink) {
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < sectors; i += (size_t) gridDim.x * blockDim.x) {
        unsigned v;
#if FNX_HIP
        v = __ldcg(reinterpret_cast<const unsigned*>(p + i * 32));
#else
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p + i * 32));
#endif
        acc ^= v;
    }
    if (acc == 0x9e3779b9u) *sink = acc;   // keeps the loads; never true in practice
}
}  // namespace
void l2_prefetch(const void* p, size_t bytes, void* st) {
    const size_t sectors = (bytes + 31) / 32;
    static unsigned* sink = nullptr;
    if (!sink && cudaMalloc(&sink, 4) != cudaSuccess) throw std::runtime_error("l2_prefetch: sink");
    k_l2_prefetch<<<(unsigned) std::min<size_t>(160, (sectors + 255) / 256), 256, 0, (cudaStream_t) st>>>((const char*) p, sectors, sink);
    ck_launch("l2_prefetch");
}
}  // namespace fnx

namespace FNX_NS {
namespace {
// y[r] = x[r] / sqrt(mean(x[r]^2) + eps) * w, a block per row
__global__ void k_rms_norm_rows(const float* x, const float* w, float* y, int n, float eps) {
    __shared__ float sh[32];
    const float* xr = x + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    const float r = rsqrtf(block_sum(s, sh) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[(size_t) blockIdx.x * n + i] = xr[i] * r * w[i];
}
// R[t][c][i] = h[t][c][i] + e[t][i]
__global__ void k_add_streams(const float* h, const float* e, float* R) {
    const int t = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= D) return;
    R[(size_t) t * D + j] = h[(size_t) t * D + j] + e[(size_t) t * N + j % N];
}
}  // namespace

void rms_norm_rows(const float* x, const float* w, float* y, int rows, int n, float eps, void* st) {
    k_rms_norm_rows<<<rows, 1024, 0, (cudaStream_t) st>>>(x, w, y, n, eps);
    ck_launch("rms_norm_rows");
}
void add_streams(const float* h, const float* e, float* R, int T, void* st) {
    k_add_streams<<<dim3((D + 255) / 256, T), 256, 0, (cudaStream_t) st>>>(h, e, R);
    ck_launch("add_streams");
}

#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
namespace {
ProdRing make_prod_ring(const Ring& r, const unsigned* tag, int call) {
    ProdRing pr{};
    pr.card = r.card;
    pr.call = call;
    pr.pk = r.pk;
    for (int s = 1; s < NCARD; ++s) {
        const int d = ((NCARD & (NCARD - 1)) == 0) ? (r.card ^ s) : ((r.card + s) % NCARD);
        pr.dst_pk[s - 1] = r.peer_pk[d];
    }
    pr.tagp = tag;
    pr.err = r.err;
    return pr;
}

template <int R, bool SPLIT>
void q8s_push_launch(const Q8Segs& g, int rows, int cols, const block_q8_1* y, const int8_t* tq, const float* td,
                     const ProdRing& pr, int T, cudaStream_t s) {
    const dim3 grid((rows + Q8S_THREADS / 32 * R - 1) / (Q8S_THREADS / 32 * R));
    const bool use_pdl = fnx_pdl::pdl_scope() && fnx_pdl::pdl_supported();
#define FNX_Q8SP(t) do { \
        if (use_pdl) fnx_pdl::launch_pdl(k_q8s_push_pdl<t, R, SPLIT>, grid, dim3(Q8S_THREADS), 0, s, g, rows, cols, y, tq, td, pr); \
        else k_q8s_push<t, R, SPLIT><<<grid, Q8S_THREADS, 0, s>>>(g, rows, cols, y, tq, td, pr); \
    } while (0)
    switch (T) {
        case 1: FNX_Q8SP(1); break;
        case 2: FNX_Q8SP(2); break;
        case 3: FNX_Q8SP(3); break;
        case 4: FNX_Q8SP(4); break;
        case 5: FNX_Q8SP(5); break;
        case 6: FNX_Q8SP(6); break;
        case 7: FNX_Q8SP(7); break;
        case 8: FNX_Q8SP(8); break;
        default: throw std::runtime_error("q8s_gemv_push: T out of range (1..8)");
    }
#undef FNX_Q8SP
}

template <int TYPE128>
void moe_down_128_push_launch(const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const void* in, float* out,
                              const RingMoe& m, const ProdRing& pr, cudaStream_t s, int T, bool pre_hq) {
    const int nb = w.ncols / DN_U;
    constexpr int RPB = DN_THREADS / 4;
    const dim3 grid(njobs_max, (w.nrows + RPB - 1) / RPB);
    const size_t smem = (size_t) T * nb * sizeof(block_q8_1);
    if (pre_hq) {
        k_moe_down_128_push<TYPE128, true><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out, T, m, pr, (const block_q8_1*) in);
    } else if (T >= 8) {
        k_moe_h<<<(njobs_max * nb + 7) / 8, 256, 0, s>>>((const float*) in, w.ncols, njobs_max);
        k_moe_down_128_push<TYPE128, true><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out, T, m, pr);
    } else {
        k_moe_down_128_push<TYPE128, false><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out, T, m, pr);
    }
}

template <ggml_type TA>
void moe_down_q256_push_launch(const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const void* in, float* out,
                               const RingMoe& m, const ProdRing& pr, cudaStream_t s, int T, bool pre_hq) {
    constexpr int G = down_q256_g<TA>();
    const int nb = w.ncols / DN_U;
    const size_t smem = (size_t) T * nb * sizeof(block_q8_1);
    const dim3 grid(njobs_max, (w.nrows + DN_THREADS / G - 1) / (DN_THREADS / G));
    if (pre_hq) {
#define FNX_DQ256PP(t) case t: k_moe_down_q256_push<TA, G, t, true><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out, m, pr); break;
        switch (T) {
            FNX_DQ256PP(1) FNX_DQ256PP(2) FNX_DQ256PP(3) FNX_DQ256PP(4)
            FNX_DQ256PP(5) FNX_DQ256PP(6) FNX_DQ256PP(7) FNX_DQ256PP(8)
            default: throw std::runtime_error("moe_down_q256_push (pre): T out of range (1..8)");
        }
#undef FNX_DQ256PP
    } else {
#define FNX_DQ256P0(t) case t: k_moe_down_q256_push<TA, G, t, false><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out, m, pr); break;
        switch (T) {
            FNX_DQ256P0(1) FNX_DQ256P0(2) FNX_DQ256P0(3) FNX_DQ256P0(4)
            FNX_DQ256P0(5) FNX_DQ256P0(6) FNX_DQ256P0(7) FNX_DQ256P0(8)
            default: throw std::runtime_error("moe_down_q256_push: T out of range (1..8)");
        }
#undef FNX_DQ256P0
    }
}

template <ggml_type TA>
void moe_down_unit_push_launch(const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const void* in, float* out,
                               const RingMoe& m, const ProdRing& pr, cudaStream_t s, int T, bool pre_hq) {
    const int nb = w.ncols / DN_U;
    const int rpb = DN_THREADS / nb, nh = njobs_max * nb;
    const dim3 grid(njobs_max, (w.nrows + rpb - 1) / rpb);
    const size_t hq_bytes = (size_t) T * nb * sizeof(block_q8_1);
    const size_t smem = (nb == 4) ? hq_bytes : (((hq_bytes + 15u) & ~15u) + sizeof(float) * T * DN_THREADS);
    if (pre_hq) {
        k_moe_down_push<TA, true><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out, T, m, pr, (const block_q8_1*) in);
    } else if (T >= 8) {
        k_moe_h<<<(nh + 7) / 8, 256, 0, s>>>((const float*) in, w.ncols, njobs_max);
        k_moe_down_push<TA, true><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out, T, m, pr);
    } else {
        k_moe_down_push<TA, false><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out, T, m, pr);
    }
}
}  // namespace

void q8s_gemv_push(const Q8S& w, int rows, int cols, const void* y, int T, const Ring& r, const unsigned* tag, int call, void* st) {
    ring_call_check(call, "q8s_gemv_push");
    if (rows != N || cols % 16 != 0) throw std::runtime_error("q8s_gemv_push: shape mismatch");
    Q8Segs g{};
    for (int s = 0; s < Q8S_SEGS; ++s) g.q[s] = w.q, g.d[s] = w.d, g.out[s] = nullptr, g.end[s] = rows, g.stride[s] = rows;
    int8_t* tq;
    float* td;
    twin_of(y, cols, tq, td);
    const ProdRing pr = make_prod_ring(r, tag, call);
    const block_q8_1* yq = (const block_q8_1*) y;
    cudaStream_t s = (cudaStream_t) st;
    if (tq) q8s_push_launch<2, true>(g, rows, cols, yq, tq, td, pr, T, s);
    else q8s_push_launch<2, false>(g, rows, cols, yq, nullptr, nullptr, pr, T, s);
    ck_launch("q8s_gemv_push");
}

bool moe_down_push_supported(const DW& A, int T) {
    if (T < 1 || T > 8 || A.n_out != N) return false;
    switch (A.type) {
        case T_Q4_K_128:
        case T_Q5_K_128:
        case T_IQ4_XS_128:
            return (A.n_in % 128 == 0) && (A.n_in / DN_U <= DN_MAXB);
        case T_Q4_K:
        case T_Q5_K:
        case T_IQ4_XS:
            return (A.n_in % 256 == 0) && (A.n_in / DN_U <= DN_MAXB);
        case T_Q8_0:
        case T_Q4_1:
        case T_Q5_1:
        case T_Q4_0:
            return (A.n_in == 128 || A.n_in == 256);
        default:
            return false;
    }
}

void moe_down_push(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const float* gu, float* part,
                   const Ring& r, const unsigned* tag, int call, const RingMoe& m, void* st, bool pre_hq) {
    ring_call_check(call, "moe_down_push");
    const int T = njobs_max / TOPK;
    const MoeW w{(const char*) A.p, sa, A.row_bytes, A.n_out, A.n_in, A.ep};
    const ProdRing pr = make_prod_ring(r, tag, call);
    cudaStream_t s = (cudaStream_t) st;
    switch (A.type) {
        case T_Q4_K_128:   moe_down_128_push_launch<T_Q4_K_128>(w, jobs, njobs, njobs_max, gu, part, m, pr, s, T, pre_hq); break;
        case T_Q5_K_128:   moe_down_128_push_launch<T_Q5_K_128>(w, jobs, njobs, njobs_max, gu, part, m, pr, s, T, pre_hq); break;
        case T_IQ4_XS_128: moe_down_128_push_launch<T_IQ4_XS_128>(w, jobs, njobs, njobs_max, gu, part, m, pr, s, T, pre_hq); break;
        case T_Q4_K:       moe_down_q256_push_launch<GGML_TYPE_Q4_K>(w, jobs, njobs, njobs_max, gu, part, m, pr, s, T, pre_hq); break;
        case T_Q5_K:       moe_down_q256_push_launch<GGML_TYPE_Q5_K>(w, jobs, njobs, njobs_max, gu, part, m, pr, s, T, pre_hq); break;
        case T_IQ4_XS:     moe_down_q256_push_launch<GGML_TYPE_IQ4_XS>(w, jobs, njobs, njobs_max, gu, part, m, pr, s, T, pre_hq); break;
        case T_Q8_0:       moe_down_unit_push_launch<GGML_TYPE_Q8_0>(w, jobs, njobs, njobs_max, gu, part, m, pr, s, T, pre_hq); break;
        case T_Q4_1:       moe_down_unit_push_launch<GGML_TYPE_Q4_1>(w, jobs, njobs, njobs_max, gu, part, m, pr, s, T, pre_hq); break;
        case T_Q5_1:       moe_down_unit_push_launch<GGML_TYPE_Q5_1>(w, jobs, njobs, njobs_max, gu, part, m, pr, s, T, pre_hq); break;
        case T_Q4_0:       moe_down_unit_push_launch<GGML_TYPE_Q4_0>(w, jobs, njobs, njobs_max, gu, part, m, pr, s, T, pre_hq); break;
        default: throw std::runtime_error("moe_down_push: unsupported expert type " + std::to_string(A.type));
    }
    ck_launch("moe_down_push");
}

void hc_read_fused_ring(float* R, float* bo, const float* inj_prev, const float* w_norm, const Q8S& w_down,
                        const Q8S& w_up, const uint16_t* w_inj, float eps, float* mixed, float* inject, float* scratch,
                        const Ring& r, const unsigned* tag, int call, int T, void* st, void* q8) {
    ring_call_check(call, "hc_read_fused_ring");
    HcArgs a{R, bo, inj_prev, w_norm, w_down, w_up, w_inj, eps, mixed, inject, nullptr, nullptr, nullptr, nullptr, nullptr, r.err,
             (block_q8_1*) q8};
    a.part = scratch;
    a.ssp = a.part + (size_t) H_NS * T * H_ROWS;
    a.loq = (int8_t*) (a.ssp + (size_t) T * H_NS);
    a.lod = a.ssp + (size_t) T * H_NS + (size_t) T * LR / 4;
    a.bar = (unsigned*) (scratch + hc_scratch_floats(MAXT) - 1);
    if (q8) twin_of(q8, N, a.tq, a.td);
    HcRing hr{r.card, r.pix_peer, r.pxb_peer, call, peer_hotspin_iters(), r.pk, tag, r.err, bo};
    cudaStream_t s = (cudaStream_t) st;
    const bool one = T <= hc1_rows();
    const int grid = hc_grid();
    if (hc_v3_on() && T <= 2) {
        switch (T) {
            case 1: hc_v3_ring_launch<1>(a, hr, s, one, grid); break;
            case 2: hc_v3_ring_launch<2>(a, hr, s, one, grid); break;
            default: throw std::runtime_error("hc_read_fused_ring (v3): T out of range");
        }
        ck_launch("hc_read_v3_ring");
        return;
    }
    switch (T) {
        case 1: hc_v2_ring_launch<1>(a, hr, s, one, grid); break;
        case 2: hc_v2_ring_launch<2>(a, hr, s, one, grid); break;
        case 3: hc_v2_ring_launch<3>(a, hr, s, one, grid); break;
        case 4: hc_v2_ring_launch<4>(a, hr, s, one, grid); break;
        case 5: hc_v2_ring_launch<5>(a, hr, s, one, grid); break;
        case 6: hc_v2_ring_launch<6>(a, hr, s, one, grid); break;
        case 7: hc_v2_ring_launch<7>(a, hr, s, one, grid); break;
        case 8: hc_v2_ring_launch<8>(a, hr, s, one, grid); break;
        default: throw std::runtime_error("hc_read_fused_ring (v2): T out of range (1..8)");
    }
    ck_launch("hc_read_v2_ring");
}
#endif

namespace {

__global__ void __launch_bounds__(256) k_swiglu_stacked_f32(const float* __restrict__ gu, float* __restrict__ out_h, int ffs, int T) {
    const int total = T * ffs;
    for (int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x); idx < total; idx += static_cast<int>(gridDim.x) * 256) {
        const int t = idx / ffs;
        const int i = idx % ffs;
        const float g = gu[static_cast<size_t>(t) * static_cast<size_t>(2 * ffs) + static_cast<size_t>(i)];
        const float u = gu[static_cast<size_t>(t) * static_cast<size_t>(2 * ffs) + static_cast<size_t>(ffs + i)];
        out_h[static_cast<size_t>(idx)] = (g / (1.0f + __expf(-g))) * u;
    }
}

__global__ void k_topk_stride_nexp1(const float* __restrict__ logits, int* __restrict__ topi, float* __restrict__ topw) {
    __shared__ float p[NEXP];
    __shared__ float sh[32];
    __shared__ int si[32];
    const int t = static_cast<int>(blockIdx.x), e = static_cast<int>(threadIdx.x);
    const float l = logits[static_cast<size_t>(t) * static_cast<size_t>(NEXP + 1) + static_cast<size_t>(e)];
    const float m = block_max(l, sh);
    const float ex = __expf(l - m);
    const float z = block_sum(ex, sh);
    p[e] = ex / z;
    __syncthreads();
    float sel_sum = 0.f;
    for (int k = 0; k < TOPK; ++k) {
        float v = p[e];
        int idx = e;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        __syncthreads();
        if ((e & 31) == 0) { sh[e >> 5] = v; si[e >> 5] = idx; }
        __syncthreads();
        if (e == 0) {
            float bv = sh[0];
            int bi = si[0];
            for (int w = 1; w < NEXP / 32; ++w)
                if (sh[w] > bv || (sh[w] == bv && si[w] < bi)) { bv = sh[w]; bi = si[w]; }
            topi[t * TOPK + k] = bi;
            topw[t * TOPK + k] = bv;
            p[bi] = -1.0f;
        }
        __syncthreads();
    }
    if (e == 0) {
        for (int k = 0; k < TOPK; ++k) sel_sum += topw[t * TOPK + k];
        for (int k = 0; k < TOPK; ++k) topw[t * TOPK + k] /= sel_sum;
    }
}

__global__ void k_jobs_zero_ctr(const int* __restrict__ topi, int T, Job* __restrict__ gu, Job* __restrict__ dn, int* __restrict__ njobs) {
    int nj = 0;
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < TOPK; ++k) {
            const int e = topi[t * TOPK + k], pair = t * TOPK + k;
            int j = 0;
            while (j < nj && gu[j].w != e) ++j;
            if (j == nj) { gu[j].w = e; gu[j].n = 0; dn[j].w = e; dn[j].n = 0; ++nj; }
            gu[j].y[gu[j].n] = t;
            gu[j].out[gu[j].n] = pair;
            ++gu[j].n;
            dn[j].y[dn[j].n] = pair;
            dn[j].out[dn[j].n] = pair;
            ++dn[j].n;
        }
    njobs[0] = nj;
    njobs[1] = 0;
}

template <bool X_F16, bool SWIGLU_GU>
__device__ __forceinline__ float read_moe_lora_x(const void* x, int row, int ldx, int in_dim, int i) {
    if constexpr (SWIGLU_GU) {
        const float* r = static_cast<const float*>(x) + static_cast<size_t>(row) * static_cast<size_t>(ldx);
        const float g = r[i];
        const float u = r[in_dim + i];
        return (g / (1.0f + __expf(-g))) * u;
    } else if constexpr (X_F16) {
        return __half2float(static_cast<const __half*>(x)[static_cast<size_t>(row) * static_cast<size_t>(ldx) + static_cast<size_t>(i)]);
    } else {
        return static_cast<const float*>(x)[static_cast<size_t>(row) * static_cast<size_t>(ldx) + static_cast<size_t>(i)];
    }
}

// 3D MoE LoRA over Job / BigJob lists: CUDA-graph-safe, STACK 0 / LOCAL 0 (zero local arrays).
template <typename JobT, bool X_F16, bool SWIGLU_GU>
__global__ void __launch_bounds__(256, 2) k_lora_moe_jobs_add(
    const void* __restrict__ x, const JobT* __restrict__ jobs, const int* __restrict__ njobs,
    const __half* __restrict__ A_all, const __half* __restrict__ B_T_all, const float* __restrict__ scales,
    int in_dim, int out_dim, int rank, int n_expert,
    float* __restrict__ y, int ldx, int ldy) {
    const int j = static_cast<int>(blockIdx.x);
    if (j >= njobs[0]) return;
    const JobT* job = jobs + j;
    const int e = job->w;
    const int n = job->n;
    if (n <= 0 || e < 0 || e >= n_expert) return;

    const __half* A_e = A_all + static_cast<size_t>(e) * static_cast<size_t>(rank) * static_cast<size_t>(in_dim);
    const __half* B_T_e = B_T_all + static_cast<size_t>(e) * static_cast<size_t>(rank) * static_cast<size_t>(out_dim);

    __shared__ float sh_h[16][32];
    __shared__ float sh_red[4][8];
    __shared__ int sh_xrow[16];
    __shared__ int sh_yrow[16];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int m0 = 0; m0 < n; m0 += 16) {
        const int nm = (n - m0) < 16 ? (n - m0) : 16;
        if (tid < nm) {
            sh_xrow[tid] = job->y[m0 + tid];
            sh_yrow[tid] = job->out[m0 + tid];
        }
        __syncthreads();

        for (int k0 = 0; k0 < rank; k0 += 32) {
            const int nk = (rank - k0) < 32 ? (rank - k0) : 32;

            // Phase A: compute sh_h[0..nm-1][0..nk-1] = scales[k] * dot(h, A_e[k]).
            if (nm * nk <= 8) {
                for (int m = 0; m < nm; ++m) {
                    const int xrow = sh_xrow[m];
                    for (int kb = 0; kb < nk; kb += 4) {
                        const int kc = (nk - kb) < 4 ? (nk - kb) : 4;
                        const __half* ab = A_e + static_cast<size_t>(k0 + kb) * static_cast<size_t>(in_dim);
                        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
                        for (int i = tid; i < in_dim; i += 256) {
                            const float xv = read_moe_lora_x<X_F16, SWIGLU_GU>(x, xrow, ldx, in_dim, i);
                            r0 = fmaf(xv, __half2float(ab[i]), r0);
                            if (kc > 1) r1 = fmaf(xv, __half2float(ab[static_cast<size_t>(in_dim) + i]), r1);
                            if (kc > 2) r2 = fmaf(xv, __half2float(ab[static_cast<size_t>(2 * in_dim) + i]), r2);
                            if (kc > 3) r3 = fmaf(xv, __half2float(ab[static_cast<size_t>(3 * in_dim) + i]), r3);
                        }
                        r0 = wsum(r0);
                        if (kc > 1) r1 = wsum(r1);
                        if (kc > 2) r2 = wsum(r2);
                        if (kc > 3) r3 = wsum(r3);
                        if (lane == 0) {
                            sh_red[0][warp] = r0;
                            if (kc > 1) sh_red[1][warp] = r1;
                            if (kc > 2) sh_red[2][warp] = r2;
                            if (kc > 3) sh_red[3][warp] = r3;
                        }
                        __syncthreads();
                        if (warp == 0 && lane < kc) {
                            const float sum = sh_red[lane][0] + sh_red[lane][1] + sh_red[lane][2] + sh_red[lane][3] +
                                              sh_red[lane][4] + sh_red[lane][5] + sh_red[lane][6] + sh_red[lane][7];
                            sh_h[m][kb + lane] = sum * scales[k0 + kb + lane];
                        }
                        __syncthreads();
                    }
                }
            } else {
                const int m_chunks = (nm + 3) >> 2;
                const int n_tasks = m_chunks * nk;
                for (int task = warp; task < n_tasks; task += 8) {
                    const int kl = task % nk;
                    const int mb = (task / nk) * 4;
                    const int mc = (nm - mb) < 4 ? (nm - mb) : 4;
                    const __half* ak = A_e + static_cast<size_t>(k0 + kl) * static_cast<size_t>(in_dim);
                    const float sc = scales[k0 + kl];
                    const int xr0 = sh_xrow[mb + 0];
                    const int xr1 = mc > 1 ? sh_xrow[mb + 1] : xr0;
                    const int xr2 = mc > 2 ? sh_xrow[mb + 2] : xr0;
                    const int xr3 = mc > 3 ? sh_xrow[mb + 3] : xr0;
                    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
                    for (int i = lane; i < in_dim; i += 32) {
                        const float av = __half2float(ak[i]);
                        r0 = fmaf(read_moe_lora_x<X_F16, SWIGLU_GU>(x, xr0, ldx, in_dim, i), av, r0);
                        if (mc > 1) r1 = fmaf(read_moe_lora_x<X_F16, SWIGLU_GU>(x, xr1, ldx, in_dim, i), av, r1);
                        if (mc > 2) r2 = fmaf(read_moe_lora_x<X_F16, SWIGLU_GU>(x, xr2, ldx, in_dim, i), av, r2);
                        if (mc > 3) r3 = fmaf(read_moe_lora_x<X_F16, SWIGLU_GU>(x, xr3, ldx, in_dim, i), av, r3);
                    }
                    r0 = wsum(r0);
                    if (mc > 1) r1 = wsum(r1);
                    if (mc > 2) r2 = wsum(r2);
                    if (mc > 3) r3 = wsum(r3);
                    if (lane == 0) {
                        sh_h[mb + 0][kl] = r0 * sc;
                        if (mc > 1) sh_h[mb + 1][kl] = r1 * sc;
                        if (mc > 2) sh_h[mb + 2][kl] = r2 * sc;
                        if (mc > 3) sh_h[mb + 3][kl] = r3 * sc;
                    }
                }
                __syncthreads();
            }

            // Phase B: read B_T_e[k, o] once per up to 8 rows and accumulate into y.
            for (int o = tid; o < out_dim; o += 256) {
                for (int mb = 0; mb < nm; mb += 8) {
                    const int mc = (nm - mb) < 8 ? (nm - mb) : 8;
                    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                    float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
                    for (int kl = 0; kl < nk; ++kl) {
                        const float bv = __half2float(B_T_e[static_cast<size_t>(k0 + kl) * static_cast<size_t>(out_dim) + static_cast<size_t>(o)]);
                        c0 = fmaf(sh_h[mb + 0][kl], bv, c0);
                        if (mc > 1) c1 = fmaf(sh_h[mb + 1][kl], bv, c1);
                        if (mc > 2) c2 = fmaf(sh_h[mb + 2][kl], bv, c2);
                        if (mc > 3) c3 = fmaf(sh_h[mb + 3][kl], bv, c3);
                        if (mc > 4) c4 = fmaf(sh_h[mb + 4][kl], bv, c4);
                        if (mc > 5) c5 = fmaf(sh_h[mb + 5][kl], bv, c5);
                        if (mc > 6) c6 = fmaf(sh_h[mb + 6][kl], bv, c6);
                        if (mc > 7) c7 = fmaf(sh_h[mb + 7][kl], bv, c7);
                    }
                    y[static_cast<size_t>(sh_yrow[mb + 0]) * static_cast<size_t>(ldy) + static_cast<size_t>(o)] += c0;
                    if (mc > 1) y[static_cast<size_t>(sh_yrow[mb + 1]) * static_cast<size_t>(ldy) + static_cast<size_t>(o)] += c1;
                    if (mc > 2) y[static_cast<size_t>(sh_yrow[mb + 2]) * static_cast<size_t>(ldy) + static_cast<size_t>(o)] += c2;
                    if (mc > 3) y[static_cast<size_t>(sh_yrow[mb + 3]) * static_cast<size_t>(ldy) + static_cast<size_t>(o)] += c3;
                    if (mc > 4) y[static_cast<size_t>(sh_yrow[mb + 4]) * static_cast<size_t>(ldy) + static_cast<size_t>(o)] += c4;
                    if (mc > 5) y[static_cast<size_t>(sh_yrow[mb + 5]) * static_cast<size_t>(ldy) + static_cast<size_t>(o)] += c5;
                    if (mc > 6) y[static_cast<size_t>(sh_yrow[mb + 6]) * static_cast<size_t>(ldy) + static_cast<size_t>(o)] += c6;
                    if (mc > 7) y[static_cast<size_t>(sh_yrow[mb + 7]) * static_cast<size_t>(ldy) + static_cast<size_t>(o)] += c7;
                }
            }
            if (k0 + 32 < rank || m0 + 16 < n) __syncthreads();
        }
    }
}

}  // namespace

void swiglu_stacked_f32(const float* gu, float* out_h, int ffs, int T, void* st) {
    if (T <= 0 || ffs <= 0) return;
    const int total = T * ffs;
    const unsigned blocks = static_cast<unsigned>((std::min)((total + 255) / 256, 4096));
    k_swiglu_stacked_f32<<<blocks, 256, 0, (cudaStream_t) st>>>(gu, out_h, ffs, T);
    ck_launch("swiglu_stacked_f32");
}

void route_from_logits(const float* logits, int T, int* topi, float* topw, Job* jobs_gu, Job* jobs_down, int* njobs, void* st) {
    k_topk_stride_nexp1<<<T, NEXP, 0, (cudaStream_t) st>>>(logits, topi, topw);
    k_jobs_zero_ctr<<<1, 1, 0, (cudaStream_t) st>>>(topi, T, jobs_gu, jobs_down, njobs);
    ck_launch("route_from_logits");
}

template <typename JobT>
void lora_moe_jobs_add(const void* x, bool x_is_f16, bool apply_swiglu_from_gu,
                       const JobT* jobs, const int* njobs, int njobs_cap,
                       const void* d_a, const void* d_b_t, const float* d_scales,
                       int in_dim, int out_dim, int rank, int n_expert,
                       float* y, int ldx, int ldy, void* st) {
    if (njobs_cap <= 0 || rank <= 0 || in_dim <= 0 || out_dim <= 0 || n_expert <= 0 ||
        !x || !jobs || !njobs || !d_a || !d_b_t || !d_scales || !y) {
        return;
    }
    const int sx = ldx > 0 ? ldx : (apply_swiglu_from_gu ? (2 * in_dim) : in_dim);
    const int sy = ldy > 0 ? ldy : out_dim;
    cudaStream_t s = static_cast<cudaStream_t>(st);
    const auto* a16 = static_cast<const __half*>(d_a);
    const auto* bt16 = static_cast<const __half*>(d_b_t);
    if (apply_swiglu_from_gu) {
        k_lora_moe_jobs_add<JobT, false, true><<<static_cast<unsigned>(njobs_cap), 256, 0, s>>>(
            x, jobs, njobs, a16, bt16, d_scales, in_dim, out_dim, rank, n_expert, y, sx, sy);
    } else if (x_is_f16) {
        k_lora_moe_jobs_add<JobT, true, false><<<static_cast<unsigned>(njobs_cap), 256, 0, s>>>(
            x, jobs, njobs, a16, bt16, d_scales, in_dim, out_dim, rank, n_expert, y, sx, sy);
    } else {
        k_lora_moe_jobs_add<JobT, false, false><<<static_cast<unsigned>(njobs_cap), 256, 0, s>>>(
            x, jobs, njobs, a16, bt16, d_scales, in_dim, out_dim, rank, n_expert, y, sx, sy);
    }
    ck_launch("lora_moe_jobs_add");
}

template void lora_moe_jobs_add<Job>(const void*, bool, bool, const Job*, const int*, int,
                                     const void*, const void*, const float*, int, int, int, int,
                                     float*, int, int, void*);
template void lora_moe_jobs_add<BigJob>(const void*, bool, bool, const BigJob*, const int*, int,
                                        const void*, const void*, const float*, int, int, int, int,
                                        float*, int, int, void*);
}  // namespace fnx
#endif
