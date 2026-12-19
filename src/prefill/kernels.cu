// src/prefill/kernels.cu - see include/slender/prefill/kernels.hpp.
#include "slender/prefill/kernels.hpp"
#include "slender/prefill/gdn_chunk.hpp"
#include "slender/prefill/gdn_probe.hpp"
#include "slender/kernels/gdn_bf16_ops.cuh"
#include "slender/kernels/mrope.hpp"
#include "slender/kernels/gfx_arch.hpp"
#include "slender/kernels/native_mmvq.hpp"
#include "slender/kernels/pdl.hpp"
#include "slender/kernels/router_top10.hpp"
#include "slender/core/emulate.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace slender::prefill {
// Overload defined in src/prefill/gdn_chunk.cu supporting BF16 initial/final state S.
void gdn_chunk_recurrence(float* state, const float* h, const float* gate, const float* beta, float* oc,
                          int64_t T, void* stream, bool state_bf16);

namespace {

bool g_prefill_gdn_state_bf16 = false;

__device__ __forceinline__ float pf_state_load(const float* state, size_t idx, bool state_bf16) {
    if (state_bf16) return slender::kernels::gdn_bf16_to_f32(reinterpret_cast<const uint16_t*>(state)[idx]);
    return state[idx];
}
__device__ __forceinline__ void pf_state_store(float* state, size_t idx, float v, bool state_bf16) {
    if (state_bf16) reinterpret_cast<uint16_t*>(state)[idx] = slender::kernels::gdn_f32_to_bf16(v);
    else state[idx] = v;
}

constexpr int HC = 4;
constexpr int S = 128, HK = 16;

struct PrefillGeom {
    int n_embd = 2560;
    int hc = 4;
    int hc_lr = 320;
    int ssm_k_heads = 16;
    int ssm_v_heads = 48;
    int ssm_conv_ch = 10240;
    int n_ff = 640;
    int n_head = 24;
    int n_expert_used = 10;
};
PrefillGeom g_geom{};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ uint16_t bf(float f) {
    uint32_t u = __float_as_uint(f);
    // a NaN stays a quiet NaN, as in bf16_bits.hpp: the rounding add would carry it into -0 or inf
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 64u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
// The BF16 GEMMs' second operand (SLENDER_PREFILL_BF16X2): what the BF16 image `hi` left out of f, itself in BF16.
// W.hi + W.lo carries ~16 mantissa bits of the activation - the decode path's FP32 x to within ~1e-5.
__device__ __forceinline__ uint16_t bf_lo(float f, uint16_t hi) { return bf(f - __uint_as_float((uint32_t) hi << 16)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint16_t hf(float f) { return __half_as_ushort(__float2half_rn(f)); }
// A SwiGLU product for an FP16 GEMM: saturated, so a token with a massive activation cannot turn into inf and then
// NaN in the down projection (decode's q8_1 has room to ~8e6; FP16 ends at 65504).  A NaN stays NaN (fminf/fmaxf
// would make it -65504 and hide where it came from); finite values below 65504 round exactly as before.
// SLENDER_F16_RANGE=1 (set_f16_range): what reaches FP16's range on this device - the largest |value| the activation
// images converted (hf_sat is their one funnel) and how many were beyond 65504 or NaN; W and Y are counted in gemm.cu.
// Off, the cost is one flag read per value.  The max is kept as float bits (positive floats order as unsigned ints),
// and a thread takes the atomic only when it beats the value it read, so the atomics stop once the max has settled.
#if defined(__HIPCC__)   // HIP only: the CUDA kernels stay exactly as they were (no flag read in hf_sat)
__device__ int g_f16_range_on = 0;
__device__ unsigned g_f16_range_max = 0;
__device__ unsigned long long g_f16_range_over = 0;
__device__ __forceinline__ void f16_range_note(float f) {
    const float a = fabsf(f);
    const unsigned bits = __float_as_uint(a);
    if (bits > g_f16_range_max) atomicMax(&g_f16_range_max, bits);
    if (a > 65504.0f || isnan(f)) atomicAdd(&g_f16_range_over, 1ull);
}
#endif
__device__ __forceinline__ uint16_t hf_sat(float f) {
#if defined(__HIPCC__)
    if (g_f16_range_on) f16_range_note(f);
#endif
    return hf(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f));
}

// Turing's FP16 image of the hyper-connection's xn16 (gemm.cu's bf16_to_f16_kernel applied to a BF16 value): the
// writers store what the BF16 tensor-core path would convert, so the GEMM reads it without a conversion pass
__device__ __forceinline__ uint16_t bf_to_hf_conv(uint16_t b) {
    float f = __uint_as_float((uint32_t) b << 16);
    if (f > 65504.0f && !isinf(f)) f = 65504.0f;
    else if (f < -65504.0f && !isinf(f)) f = -65504.0f;
    return __half_as_ushort(__float2half_rn(f));
}
// The prompt path's 16-bit activation image for the BF16-weight GEMMs: BF16, or FP16 where the GEMM library is fast
// only in FP16 (prompt_f16() in gemm.cu: rocBLAS on gfx103x).  Set once per device before the first prompt.
#if defined(__HIPCC__)   // HIP only (#835): the CUDA kernels stay exactly as they were, they never read the flag
__device__ int g_act_f16 = 0;
std::atomic<bool> g_act_f16_host{false};
__device__ __forceinline__ uint16_t act16(float f) { return g_act_f16 ? hf_sat(f) : bf(f); }
#else
__device__ __forceinline__ uint16_t act16(float f) { return bf(f); }
#endif
// block-wide sum for blockDim.x <= 1024, result broadcast
__device__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    float t = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
    if (w == 0) t = warp_sum(t);
    if (threadIdx.x == 0) sh[0] = t;
    __syncthreads();
    return sh[0];
}
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "prefill %s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}
unsigned blocks_for(int64_t n, int t = 256) { return (unsigned) ((n + t - 1) / t); }
#if !defined(__HIPCC__)
int cuda_device_cc() {
    static std::atomic<int> cc_of_dev[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return -1; }
    int cc = cc_of_dev[dev].load(std::memory_order_acquire);
    if (cc == 0) {
        int mj = 0, mn = 0;
        if (cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            cc = -1;
        } else {
            cc = slender::cc_major_of(mj) * 10 + slender::cc_minor_of(mn);
        }
        cc_of_dev[dev].store(cc, std::memory_order_release);
    }
    return cc;
}
bool is_ampere_ada_blackwell_desktop() {
    const int cc = cuda_device_cc();
    return cc == 120 || cc == 89 || cc == 86 || cc == 80 || cc == 90 || cc == 100 || cc == 103;
}
int cuda_device_sm_count() {
    static std::atomic<int> sm_of_dev[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 36; }
    int sm = sm_of_dev[dev].load(std::memory_order_acquire);
    if (sm == 0) {
        if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sm <= 0) {
            cudaGetLastError();
            sm = 36;
        }
        sm_of_dev[dev].store(sm, std::memory_order_release);
    }
    return sm;
}
int cuda_device_l2_bytes() {
    static std::atomic<int> l2_of_dev[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    int l2 = l2_of_dev[dev].load(std::memory_order_acquire);
    if (l2 == 0) {
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess || l2 <= 0) {
            cudaGetLastError();
            l2 = -1;
        }
        l2_of_dev[dev].store(l2, std::memory_order_release);
    }
    return l2 > 0 ? l2 : 0;
}
bool hc_pdl_ready(const void* kernel) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    static const bool env_on = [] {
        const char* v = std::getenv("SLENDER_PDL");
        if (v && v[0] && std::atoi(v) == 0) return false;
        const char* v2 = std::getenv("SLENDER_PF_HC_PDL");
        if (v2 && v2[0] && std::atoi(v2) == 0) return false;
        return true;
    }();
    if (!env_on) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    static std::atomic<int> cc90_dev[64]{};
    int ok = cc90_dev[dev].load(std::memory_order_acquire);
    if (ok == 0) {
        int major = 0;
        cudaFuncAttributes fa{};
        const bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          slender::cc_major_of(major) >= 9 &&
                          cudaFuncGetAttributes(&fa, kernel) == cudaSuccess &&
                          fa.binaryVersion >= 90;
        cudaGetLastError();
        ok = good ? 1 : 2;
        cc90_dev[dev].store(ok, std::memory_order_release);
    }
    return ok == 1;
#else
    (void) kernel;
    return false;
#endif
}
template <typename... KArgs, typename... Args>
void hc_launch_maybe_pdl(bool want_pdl, void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem,
                         cudaStream_t stream, Args&&... args) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    if (want_pdl && hc_pdl_ready((const void*) kernel)) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        (void) cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
        return;
    }
#else
    (void) want_pdl;
#endif
    kernel<<<grid, block, smem, stream>>>(std::forward<Args>(args)...);
}
__device__ __forceinline__ uint64_t hc_l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}
__device__ __forceinline__ uint64_t hc_l2_evict_last_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}
__device__ __forceinline__ void hc_st_cs_f4(float4* p, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
    *p = v;
#endif
}
__device__ __forceinline__ void hc_st_cs_u4(uint4* p, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *p = v;
#endif
}
__device__ __forceinline__ uint4 hc_ldg_pol_u4(const uint4* p, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(policy));
    return v;
#else
    (void) policy;
    return __ldg(p);
#endif
}
__device__ __forceinline__ uint2 hc_ldg_pol_u2(const uint2* p, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 v;
    asm("ld.global.nc.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
        : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(policy));
    return v;
#else
    (void) policy;
    return __ldg(p);
#endif
}
__device__ __forceinline__ uint16_t hc_ldg_pol_u16(const uint16_t* p, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint16_t v;
    asm("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;"
        : "=h"(v) : "l"(p), "l"(policy));
    return v;
#else
    (void) policy;
    return __ldg(p);
#endif
}
__device__ __forceinline__ float4 hc_ldg_evict_f4(const float4* p, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float4 v;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p), "l"(policy));
    return v;
#else
    (void) policy;
    return __ldg(p);
#endif
}
__device__ __forceinline__ uint4 hc_ldg_evict_u4(const uint4* p, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(policy));
    return v;
#else
    (void) policy;
    return __ldg(p);
#endif
}
__device__ __forceinline__ uint32_t hc_ldg_evict_u32(const uint32_t* p, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(v) : "l"(p), "l"(policy));
    return v;
#else
    (void) policy;
    return __ldg(p);
#endif
}
__device__ __forceinline__ uint16_t hc_ldg_evict_u16(const uint16_t* p, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint16_t v;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
        : "=h"(v) : "l"(p), "l"(policy));
    return v;
#else
    (void) policy;
    return __ldg(p);
#endif
}
#endif

// ---------------------------------------------------------------- hyper-connection
template <int N_T>
__global__ void gr_norm_kernel(const float* __restrict__ R, const float* __restrict__ w, float eps,
                               float* __restrict__ xn, uint16_t* __restrict__ xn16, uint16_t* __restrict__ xn16_lo,
                               int f16img) {
    __shared__ float sh[32];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int c = (int) (row % HC);
    const float* r = R + row * N_T;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < N_T; d += blockDim.x) ss += r[d] * r[d];
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N_T + eps);
    for (int d = threadIdx.x; d < N_T; d += blockDim.x) {
        const float v = r[d] * rs * w[c * N_T + d];
        xn[row * N_T + d] = v;
        const uint16_t h = act16(v);
        xn16[row * N_T + d] = f16img ? bf_to_hf_conv(h) : h;
        if (xn16_lo) xn16_lo[row * N_T + d] = bf_lo(v, h);
    }
}
// F-1: the row scale only (and the BF16 image); gr_mix_r_kernel recomputes r * rs * w itself, in the same order,
// so the FP32 copy of the normalized rows (T x D floats) is neither written nor read
template <int N_T>
__global__ void gr_norm_rs_kernel(const float* __restrict__ R, const float* __restrict__ w, float eps,
                                  float* __restrict__ rs_out, uint16_t* __restrict__ xn16,
                                  uint16_t* __restrict__ xn16_lo, int64_t ldx, int f16img) {
    __shared__ float sh[32];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int c = (int) (row % HC);
    const float* r = R + row * N_T;
    const int64_t xo = (row / HC) * ldx + (int64_t) c * N_T;   // the BF16 image's row (token stride ldx)
    float ss = 0.0f;
    for (int d = threadIdx.x; d < N_T; d += blockDim.x) ss += r[d] * r[d];
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N_T + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    for (int d = threadIdx.x; d < N_T; d += blockDim.x) {
        const float v = r[d] * rs * w[c * N_T + d];
        const uint16_t h = act16(v);
        xn16[xo + d] = f16img ? bf_to_hf_conv(h) : h;
        if (xn16_lo) xn16_lo[xo + d] = bf_lo(v, h);
    }
}
template <int N_T>
__global__ void gr_mix_r_kernel(const float* __restrict__ R, const float* __restrict__ rs, const float* __restrict__ w,
                                const float* __restrict__ g, float* __restrict__ mixed, uint16_t* __restrict__ mixed16,
                                int64_t T, uint16_t* __restrict__ mixed_h, uint16_t* __restrict__ mixed16_lo) {
    constexpr int D_T = N_T * HC;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N_T) return;
    const int64_t t = i / N_T, d = i % N_T;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j = t * D_T + c * N_T + d;
        const float x = R[j] * rs[t * HC + c] * w[c * N_T + d];   // gr_norm_kernel's value, bit for bit
        s = fmaf(x, sigm(g[j]), s);
    }
    s /= (float) HC;
    if (mixed) mixed[i] = s;
    if (mixed16) {
        const uint16_t h = act16(s);
        mixed16[i] = h;
        if (mixed16_lo) mixed16_lo[i] = bf_lo(s, h);
    }
    if (mixed_h) mixed_h[i] = hf(s);
}
// F-2: gr_write_kernel for one row (t, c), then gr_norm_rs_kernel's reduction over it with the next half's norm
// weights - the same thread-to-element mapping (256 threads, stride 256) and block_sum, so rs and the BF16 image are
// the same bits, and R is not read back
template <int N_T>
__global__ void __launch_bounds__(256) gr_write_norm_rs_kernel(float* __restrict__ R, const float* __restrict__ bo,
                                                               const float* __restrict__ inj, int64_t inj_ld,
                                                               const float* __restrict__ w, float eps,
                                                               float* __restrict__ rs_out, uint16_t* __restrict__ xn16,
                                                               uint16_t* __restrict__ xn16_lo, int64_t ldx, int f16img) {
    constexpr int GRW_PER = (N_T + 255) / 256;
    __shared__ float sh[32];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int64_t t = row / HC;
    const int c = (int) (row % HC);
    float* r = R + row * N_T;
    const int64_t xo = t * ldx + (int64_t) c * N_T;
    const float sc = 2.0f * sigm(inj[t * inj_ld + c] / (float) HC);
    float v[GRW_PER];
    float ss = 0.0f;
    int k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N_T; d += 256, ++k) {
        const float x = fmaf(bo[t * N_T + d], sc, r[d]);
        r[d] = x;
        v[k] = x;
        ss += x * x;
    }
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N_T + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N_T; d += 256, ++k) {
        const float x = v[k] * rs * w[c * N_T + d];
        const uint16_t h = act16(x);
        xn16[xo + d] = f16img ? bf_to_hf_conv(h) : h;
        if (xn16_lo) xn16_lo[xo + d] = bf_lo(x, h);
    }
}
#if defined(__HIPCC__)
// =================================================================================================
// Pillar A11 (HIP Wave32): 1-block-per-token fused HC write + RMSNorm + rs + next-half inject +
// optional FP32 MoE combine (0-ULP bit-identical R/rs/xn16 to gr_write_norm_rs_kernel + moe_combine).
// =================================================================================================
template <int N_T, int K_USED, bool FUSE_INJ, bool FUSE_COMBINE, bool HAS_WRITE = true>
__global__ void __launch_bounds__(256, 2) gr_write_norm_rs_tok_hip_kernel(
    float* __restrict__ R,
    const float* __restrict__ bo,
    const float* __restrict__ dm_ptr,
    const int32_t* __restrict__ slot,
    const float* __restrict__ moe_w,
    const float* __restrict__ shared,
    const float* __restrict__ sg,
    const float* __restrict__ inj, int64_t inj_ld,
    const float* __restrict__ w_norm,
    const uint16_t* __restrict__ w_inj,
    float eps,
    float* __restrict__ rs_out,
    uint16_t* __restrict__ xn16,
    uint16_t* __restrict__ xn16_lo,
    float* __restrict__ inj_out,
    int64_t ldx, int f16img) {
    static_assert((N_T & 3) == 0, "gr_write_norm_rs_tok_hip_kernel requires N_T % 4 == 0");
    static_assert(HAS_WRITE || !FUSE_COMBINE, "FUSE_COMBINE requires HAS_WRITE");
    constexpr int D_T = N_T * HC;
    constexpr int N4 = N_T / 4;
    constexpr int GRW_PER4 = (N4 + 255) / 256;
    __shared__ float sh[32];
    __shared__ __align__(16) float xs[N_T];
    __shared__ float s_sc[HAS_WRITE ? HC : 1];
    __shared__ int64_t s_row[FUSE_COMBINE ? K_USED : 1];
    __shared__ float s_w[FUSE_COMBINE ? K_USED : 1];
    __shared__ float s_sg;
    __shared__ float inj_sh[FUSE_INJ ? HC : 1][8];

    const int tid = threadIdx.x;
    const int64_t t = (int64_t) blockIdx.x;

    float4 bo_v[HAS_WRITE ? GRW_PER4 : 1];
    if constexpr (HAS_WRITE && !FUSE_COMBINE) {
        if (tid < HC) s_sc[tid] = 2.0f * sigm(inj[t * inj_ld + tid] / (float) HC);
        const float4* bo4 = reinterpret_cast<const float4*>(bo + t * N_T);
#pragma unroll
        for (int k = 0; k < GRW_PER4; ++k) {
            const int d4 = tid + k * 256;
            if (d4 < N4) bo_v[k] = __ldg(bo4 + d4);
        }
        __syncthreads();
    } else if constexpr (FUSE_COMBINE) {
        if (tid < HC) s_sc[tid] = 2.0f * sigm(inj[t * inj_ld + tid] / (float) HC);
        if (tid < K_USED) {
            s_row[tid] = (int64_t) slot[t * K_USED + tid];
            s_w[tid] = moe_w[t * K_USED + tid];
        }
        if (tid == 0) s_sg = sigm(sg[t]);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < GRW_PER4; ++k) bo_v[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        auto accum_expert = [&](int e) {
            const float we = s_w[e];
            const int64_t r = s_row[e];
            const float4* dm4 = reinterpret_cast<const float4*>(dm_ptr + r * N_T);
#pragma unroll
            for (int k = 0; k < GRW_PER4; ++k) {
                const int d4 = tid + k * 256;
                if (d4 < N4) {
                    const float4 v = __ldg(dm4 + d4);
                    bo_v[k].x = fmaf(we, v.x, bo_v[k].x);
                    bo_v[k].y = fmaf(we, v.y, bo_v[k].y);
                    bo_v[k].z = fmaf(we, v.z, bo_v[k].z);
                    bo_v[k].w = fmaf(we, v.w, bo_v[k].w);
                }
            }
        };
        if constexpr (GRW_PER4 <= 2) {
#pragma unroll
            for (int e = 0; e < K_USED; ++e) accum_expert(e);
        } else {
#pragma unroll 1
            for (int e = 0; e < K_USED; ++e) accum_expert(e);
        }
        const float g = s_sg;
        const float4* sh4 = reinterpret_cast<const float4*>(shared + t * N_T);
#pragma unroll
        for (int k = 0; k < GRW_PER4; ++k) {
            const int d4 = tid + k * 256;
            if (d4 < N4) {
                const float4 shv = __ldg(sh4 + d4);
                bo_v[k] = make_float4(bo_v[k].x + shv.x * g, bo_v[k].y + shv.y * g,
                                      bo_v[k].z + shv.z * g, bo_v[k].w + shv.w * g);
            }
        }
    }

    float inj_acc[FUSE_INJ ? HC : 1];
    if constexpr (FUSE_INJ) {
#pragma unroll
        for (int j = 0; j < HC; ++j) inj_acc[j] = 0.0f;
    }

#pragma unroll 1
    for (int c = 0; c < HC; ++c) {
        const int64_t row = t * HC + c;
        float4* r4 = reinterpret_cast<float4*>(R + row * N_T);
        const float4* w4 = reinterpret_cast<const float4*>(w_norm + (int64_t) c * N_T);
        const int64_t xo = t * ldx + (int64_t) c * N_T;
        uint2* x4 = reinterpret_cast<uint2*>(xn16 + xo);
        uint2* xlo4 = xn16_lo ? reinterpret_cast<uint2*>(xn16_lo + xo) : nullptr;
        if constexpr (HAS_WRITE) {
            const float sc = s_sc[c];
#pragma unroll
            for (int k = 0; k < GRW_PER4; ++k) {
                const int d4 = tid + k * 256;
                if (d4 < N4) {
                    const float4 rv = r4[d4];
                    const float4 xv = make_float4(fmaf(bo_v[k].x, sc, rv.x), fmaf(bo_v[k].y, sc, rv.y),
                                                  fmaf(bo_v[k].z, sc, rv.z), fmaf(bo_v[k].w, sc, rv.w));
                    r4[d4] = xv;
                    reinterpret_cast<float4*>(xs)[d4] = xv;
                }
            }
        } else {
#pragma unroll
            for (int k = 0; k < GRW_PER4; ++k) {
                const int d4 = tid + k * 256;
                if (d4 < N4) {
                    reinterpret_cast<float4*>(xs)[d4] = r4[d4];
                }
            }
        }
        __syncthreads();
        float ss = 0.0f;
#pragma unroll
        for (int d = tid; d < N_T; d += 256) ss += xs[d] * xs[d];
        const float rs = rsqrtf(block_sum(ss, sh) / (float) N_T + eps);
        if (tid == 0) rs_out[row] = rs;
#pragma unroll
        for (int k = 0; k < GRW_PER4; ++k) {
            const int d4 = tid + k * 256;
            if (d4 < N4) {
                const float4 xv = reinterpret_cast<const float4*>(xs)[d4];
                const float4 wv = __ldg(w4 + d4);
                const float y0 = xv.x * rs * wv.x, y1 = xv.y * rs * wv.y;
                const float y2 = xv.z * rs * wv.z, y3 = xv.w * rs * wv.w;
                const uint16_t h0 = act16(y0), h1 = act16(y1), h2 = act16(y2), h3 = act16(y3);
                const uint16_t o0 = f16img ? bf_to_hf_conv(h0) : h0;
                const uint16_t o1 = f16img ? bf_to_hf_conv(h1) : h1;
                const uint16_t o2 = f16img ? bf_to_hf_conv(h2) : h2;
                const uint16_t o3 = f16img ? bf_to_hf_conv(h3) : h3;
                x4[d4] = make_uint2((uint32_t) o0 | ((uint32_t) o1 << 16), (uint32_t) o2 | ((uint32_t) o3 << 16));
                if (xlo4) {
                    const uint16_t l0 = bf_lo(y0, h0), l1 = bf_lo(y1, h1), l2 = bf_lo(y2, h2), l3 = bf_lo(y3, h3);
                    xlo4[d4] = make_uint2((uint32_t) l0 | ((uint32_t) l1 << 16), (uint32_t) l2 | ((uint32_t) l3 << 16));
                }
                if constexpr (FUSE_INJ) {
                    const float fx0 = __uint_as_float((uint32_t) h0 << 16);
                    const float fx1 = __uint_as_float((uint32_t) h1 << 16);
                    const float fx2 = __uint_as_float((uint32_t) h2 << 16);
                    const float fx3 = __uint_as_float((uint32_t) h3 << 16);
#pragma unroll
                    for (int j = 0; j < HC; ++j) {
                        const uint2 wi2 = __ldg(reinterpret_cast<const uint2*>(w_inj + (int64_t) j * D_T + (int64_t) c * N_T) + d4);
                        inj_acc[j] = fmaf(fx0, __uint_as_float(wi2.x << 16), inj_acc[j]);
                        inj_acc[j] = fmaf(fx1, __uint_as_float(wi2.x & 0xffff0000u), inj_acc[j]);
                        inj_acc[j] = fmaf(fx2, __uint_as_float(wi2.y << 16), inj_acc[j]);
                        inj_acc[j] = fmaf(fx3, __uint_as_float(wi2.y & 0xffff0000u), inj_acc[j]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if constexpr (FUSE_INJ) {
#pragma unroll
        for (int j = 0; j < HC; ++j) {
            const float s = warp_sum(inj_acc[j]);
            if ((tid & 31) == 0) inj_sh[j][tid >> 5] = s;
        }
        __syncthreads();
        if (tid < HC) {
            float tot = 0.0f;
#pragma unroll
            for (int wi_idx = 0; wi_idx < 8; ++wi_idx) tot += inj_sh[tid][wi_idx];
            inj_out[t * HC + tid] = tot;
        }
    }
}
#endif
#if !defined(__HIPCC__)
// K9-C2 + F03 (SLENDER_PF_FUSE_COMBINE_WRITE / SLENDER_PF_FUSE_INJECT / SLENDER_PF_HC_STRIP):
// 1-block-per-token deterministic HC write (optional: HAS_WRITE=false runs norm+rs+inject only) + next norm.
// - Reads bo ONCE (instead of HC=4x) with L2::evict_first when HAS_WRITE && !FUSE_COMBINE.
// - Fuses moe_combine directly into bo_v[GRW_PER4] registers when FUSE_COMBINE=true (0 bo DRAM traffic; bit-exact
//   with moe_combine4_kernel + gr_write_norm_rs_kernel).
// - Fuses next-half HC inject dot product (xn16 @ w_inj^T) when FUSE_INJ=true (0 atomics, 0 memsets, 0 xn16 re-read).
// - Supports sm_90+ PDL chaining: preloads bo/inj before pdl_wait() (disjoint from prev strip's upmix), triggers
//   gr_down_silu via pdl_trigger() once R/rs/xn16/inj_out writes complete.
// Reloads xv from xs[N_T] (already in SMEM for exact scalar ss order) after block_sum to keep regs <= 64 and STACK:0.
template <int N_T, int K_USED, bool FUSE_INJ, bool FUSE_COMBINE, bool HAS_WRITE = true>
__global__ void __launch_bounds__(256, 4) gr_write_norm_rs_tok_kernel(
    float* R_,
    const float* bo_,
    const float* dm_ptr_,
    const int32_t* slot_,
    const float* moe_w_,
    const float* shared_,
    const float* sg_,
    const float* inj_, int64_t inj_ld,
    const float* __restrict__ w_norm,
    const uint16_t* __restrict__ w_inj,
    float eps,
    float* rs_out_,
    uint16_t* xn16_,
    uint16_t* xn16_lo_,
    float* inj_out_,
    int64_t ldx, int f16img) {
    static_assert((N_T & 3) == 0, "gr_write_norm_rs_tok_kernel requires N_T % 4 == 0");
    static_assert(HAS_WRITE || !FUSE_COMBINE, "FUSE_COMBINE requires HAS_WRITE");
    constexpr int D_T = N_T * HC;
    constexpr int N4 = N_T / 4;
    constexpr int GRW_PER4 = (N4 + 255) / 256;
    __shared__ float sh[32];
    __shared__ __align__(16) float xs[N_T];
    __shared__ float s_sc[HAS_WRITE ? HC : 1];
    __shared__ int64_t s_row[FUSE_COMBINE ? K_USED : 1];
    __shared__ float s_w[FUSE_COMBINE ? K_USED : 1];
    __shared__ float s_sg;
    __shared__ float inj_sh[FUSE_INJ ? HC : 1][8];

    const int tid = threadIdx.x;
    const int64_t t = (int64_t) blockIdx.x;

    // Preload strip-disjoint inputs (bo, prev inj) BEFORE pdl_wait() when HAS_WRITE && !FUSE_COMBINE
    // (safe across strip s-1 upmix -> strip s prep because bo/inj_prev are never written by strip s-1).
    float4 bo_v[HAS_WRITE ? GRW_PER4 : 1];
    if constexpr (HAS_WRITE && !FUSE_COMBINE) {
        if (tid < HC) s_sc[tid] = 2.0f * sigm(inj_[t * inj_ld + tid] / (float) HC);
        const uint64_t l2_ef = hc_l2_evict_first_policy();
        const float4* bo4 = reinterpret_cast<const float4*>(bo_ + t * N_T);
#pragma unroll
        for (int k = 0; k < GRW_PER4; ++k) {
            const int d4 = tid + k * 256;
            if (d4 < N4) bo_v[k] = hc_ldg_evict_f4(bo4 + d4, l2_ef);
        }
    }

    slender::kernels::pdl_wait();
    float* SLENDER_PDL_RESTRICT R = R_;
    float* SLENDER_PDL_RESTRICT rs_out = rs_out_;
    uint16_t* SLENDER_PDL_RESTRICT xn16 = xn16_;
    uint16_t* SLENDER_PDL_RESTRICT xn16_lo = xn16_lo_;
    float* SLENDER_PDL_RESTRICT inj_out = inj_out_;

    if constexpr (FUSE_COMBINE) {
        if (tid < HC) s_sc[tid] = 2.0f * sigm(inj_[t * inj_ld + tid] / (float) HC);
        if (tid < K_USED) {
            s_row[tid] = (int64_t) slot_[t * K_USED + tid];
            s_w[tid] = moe_w_[t * K_USED + tid];
        }
        if (tid == 0) s_sg = sigm(sg_[t]);
    }
    if constexpr (HAS_WRITE) __syncthreads();

    if constexpr (FUSE_COMBINE) {
#pragma unroll
        for (int k = 0; k < GRW_PER4; ++k) bo_v[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        auto accum_expert = [&](int e) {
            const float we = s_w[e];
            const int64_t r = s_row[e];
            const float4* dm4 = reinterpret_cast<const float4*>(dm_ptr_ + r * N_T);
#pragma unroll
            for (int k = 0; k < GRW_PER4; ++k) {
                const int d4 = tid + k * 256;
                if (d4 < N4) {
                    const float4 v = __ldg(dm4 + d4);
                    bo_v[k].x = fmaf(we, v.x, bo_v[k].x);
                    bo_v[k].y = fmaf(we, v.y, bo_v[k].y);
                    bo_v[k].z = fmaf(we, v.z, bo_v[k].z);
                    bo_v[k].w = fmaf(we, v.w, bo_v[k].w);
                }
            }
        };
        if constexpr (GRW_PER4 <= 2) {
#pragma unroll
            for (int e = 0; e < K_USED; ++e) accum_expert(e);
        } else {
#pragma unroll 1
            for (int e = 0; e < K_USED; ++e) accum_expert(e);
        }
        const float g = s_sg;
        const float4* sh4 = reinterpret_cast<const float4*>(shared_ + t * N_T);
#pragma unroll
        for (int k = 0; k < GRW_PER4; ++k) {
            const int d4 = tid + k * 256;
            if (d4 < N4) {
                const float4 shv = __ldg(sh4 + d4);
                bo_v[k] = make_float4(bo_v[k].x + shv.x * g, bo_v[k].y + shv.y * g,
                                      bo_v[k].z + shv.z * g, bo_v[k].w + shv.w * g);
            }
        }
    }

    float inj_acc[FUSE_INJ ? HC : 1];
    if constexpr (FUSE_INJ) {
#pragma unroll
        for (int j = 0; j < HC; ++j) inj_acc[j] = 0.0f;
    }

#pragma unroll 1
    for (int c = 0; c < HC; ++c) {
        const int64_t row = t * HC + c;
        float4* r4 = reinterpret_cast<float4*>(R + row * N_T);
        const float4* w4 = reinterpret_cast<const float4*>(w_norm + (int64_t) c * N_T);
        const int64_t xo = t * ldx + (int64_t) c * N_T;
        uint2* x4 = reinterpret_cast<uint2*>(xn16 + xo);
        uint2* xlo4 = xn16_lo ? reinterpret_cast<uint2*>(xn16_lo + xo) : nullptr;
        if constexpr (HAS_WRITE) {
            const float sc = s_sc[c];
#pragma unroll
            for (int k = 0; k < GRW_PER4; ++k) {
                const int d4 = tid + k * 256;
                if (d4 < N4) {
                    const float4 rv = r4[d4];
                    const float4 xv = make_float4(fmaf(bo_v[k].x, sc, rv.x), fmaf(bo_v[k].y, sc, rv.y),
                                                  fmaf(bo_v[k].z, sc, rv.z), fmaf(bo_v[k].w, sc, rv.w));
                    r4[d4] = xv;
                    reinterpret_cast<float4*>(xs)[d4] = xv;
                }
            }
        } else {
#pragma unroll
            for (int k = 0; k < GRW_PER4; ++k) {
                const int d4 = tid + k * 256;
                if (d4 < N4) {
                    reinterpret_cast<float4*>(xs)[d4] = r4[d4];
                }
            }
        }
        __syncthreads();
        float ss = 0.0f;
#pragma unroll
        for (int d = tid; d < N_T; d += 256) ss += xs[d] * xs[d];
        const float rs = rsqrtf(block_sum(ss, sh) / (float) N_T + eps);
        if (tid == 0) rs_out[row] = rs;
#pragma unroll
        for (int k = 0; k < GRW_PER4; ++k) {
            const int d4 = tid + k * 256;
            if (d4 < N4) {
                const float4 xv = reinterpret_cast<const float4*>(xs)[d4];
                const float4 wv = __ldg(w4 + d4);
                const float y0 = xv.x * rs * wv.x, y1 = xv.y * rs * wv.y;
                const float y2 = xv.z * rs * wv.z, y3 = xv.w * rs * wv.w;
                const uint16_t h0 = act16(y0), h1 = act16(y1), h2 = act16(y2), h3 = act16(y3);
                const uint16_t o0 = f16img ? bf_to_hf_conv(h0) : h0;
                const uint16_t o1 = f16img ? bf_to_hf_conv(h1) : h1;
                const uint16_t o2 = f16img ? bf_to_hf_conv(h2) : h2;
                const uint16_t o3 = f16img ? bf_to_hf_conv(h3) : h3;
                x4[d4] = make_uint2((uint32_t) o0 | ((uint32_t) o1 << 16), (uint32_t) o2 | ((uint32_t) o3 << 16));
                if (xlo4) {
                    const uint16_t l0 = bf_lo(y0, h0), l1 = bf_lo(y1, h1), l2 = bf_lo(y2, h2), l3 = bf_lo(y3, h3);
                    xlo4[d4] = make_uint2((uint32_t) l0 | ((uint32_t) l1 << 16), (uint32_t) l2 | ((uint32_t) l3 << 16));
                }
                if constexpr (FUSE_INJ) {
                    const float fx0 = __uint_as_float((uint32_t) h0 << 16);
                    const float fx1 = __uint_as_float((uint32_t) h1 << 16);
                    const float fx2 = __uint_as_float((uint32_t) h2 << 16);
                    const float fx3 = __uint_as_float((uint32_t) h3 << 16);
#pragma unroll
                    for (int j = 0; j < HC; ++j) {
                        const uint2 wi2 = __ldg(reinterpret_cast<const uint2*>(w_inj + (int64_t) j * D_T + (int64_t) c * N_T) + d4);
                        inj_acc[j] = fmaf(fx0, __uint_as_float(wi2.x << 16), inj_acc[j]);
                        inj_acc[j] = fmaf(fx1, __uint_as_float(wi2.x & 0xffff0000u), inj_acc[j]);
                        inj_acc[j] = fmaf(fx2, __uint_as_float(wi2.y << 16), inj_acc[j]);
                        inj_acc[j] = fmaf(fx3, __uint_as_float(wi2.y & 0xffff0000u), inj_acc[j]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if constexpr (FUSE_INJ) {
#pragma unroll
        for (int j = 0; j < HC; ++j) {
            const float s = warp_sum(inj_acc[j]);
            if ((tid & 31) == 0) inj_sh[j][tid >> 5] = s;
        }
        __syncthreads();
        if (tid < HC) {
            float tot = 0.0f;
#pragma unroll
            for (int wi_idx = 0; wi_idx < 8; ++wi_idx) tot += inj_sh[tid][wi_idx];
            inj_out[t * HC + tid] = tot;
        }
    }
    slender::kernels::pdl_trigger();
}
#endif
// S23 (opt-in SLENDER_CVEC_FUSE=1): a steered layer's FFN write, its control vector and the next half's norm in one
// pass over R (was gr_write + cvec_apply + gr_norm_rs: three).  The write is gr_write_kernel's, the vector
// cvec_kernel's (the same per-thread dot order over d = tid + 256 k, the same two-level xor reduction), the norm
// gr_norm_rs_kernel's (the same ss order and block_sum): the same bits.
template <int N_T>
__global__ void __launch_bounds__(256) gr_write_cvec_norm_rs_kernel(
    float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj, int64_t inj_ld,
    const float* __restrict__ v_l, const float* __restrict__ s_l, const int* __restrict__ on, int mode,
    const float* __restrict__ w, float eps, float* __restrict__ rs_out, uint16_t* __restrict__ xn16,
    uint16_t* __restrict__ xn16_lo, int64_t ldx, int f16img) {
    constexpr int GRW_PER = (N_T + 255) / 256;
    __shared__ float sh[32];
    __shared__ float part[8];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int64_t t = row / HC;
    const int c = (int) (row % HC);
    float* r = R + row * N_T;
    const float sc = 2.0f * sigm(inj[t * inj_ld + c] / (float) HC);
    const float s = *s_l;
    const bool steer = *on != 0 && s != 0.0f;
    float x[GRW_PER];
    float dot = 0.0f;
    int k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N_T; d += 256, ++k) {
        const float xv = fmaf(bo[t * N_T + d], sc, r[d]);
        x[k] = xv;
        if (steer && mode == 0) dot = fmaf(xv, v_l[d], dot);
    }
    if (steer && mode == 0) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = dot;
        __syncthreads();
        if (threadIdx.x < 32) {
            float p = threadIdx.x < 8 ? part[threadIdx.x] : 0.0f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
            if (threadIdx.x == 0) part[0] = p;
        }
        __syncthreads();
        dot = part[0] * s;
    }
    float ss = 0.0f;
    k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N_T; d += 256, ++k) {
        float xv = x[k];
        if (steer) xv = mode == 0 ? fmaf(-dot, v_l[d], xv) : xv + v_l[d];
        r[d] = xv;
        x[k] = xv;
        ss += xv * xv;
    }
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N_T + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N_T; d += 256, ++k) {
        const float y = x[k] * rs * w[c * N_T + d];
        const uint16_t h = act16(y);
        xn16[t * ldx + (int64_t) c * N_T + d] = f16img ? bf_to_hf_conv(h) : h;
        if (xn16_lo) xn16_lo[t * ldx + (int64_t) c * N_T + d] = bf_lo(y, h);
    }
}
__global__ void gr_silu_kernel(const float* __restrict__ lo, uint16_t* __restrict__ lo16, uint16_t* __restrict__ lo16_lo,
                               int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = lo[i] / (float) HC;
    const float v = x / (1.0f + __expf(-x));
    const uint16_t h = act16(v);
    lo16[i] = h;
    if (lo16_lo) lo16_lo[i] = bf_lo(v, h);
}
__global__ void gr_silu4_kernel(const float4* __restrict__ lo, uint2* __restrict__ lo16, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 a = lo[i];
    const float x0 = a.x / (float) HC, x1 = a.y / (float) HC, x2 = a.z / (float) HC, x3 = a.w / (float) HC;
    const uint16_t h0 = act16(x0 / (1.0f + __expf(-x0)));
    const uint16_t h1 = act16(x1 / (1.0f + __expf(-x1)));
    const uint16_t h2 = act16(x2 / (1.0f + __expf(-x2)));
    const uint16_t h3 = act16(x3 / (1.0f + __expf(-x3)));
    lo16[i] = make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16), (uint32_t) h2 | ((uint32_t) h3 << 16));
}
template <int N_T>
__global__ void gr_mix_kernel(const float* __restrict__ xn, const float* __restrict__ g, float* __restrict__ mixed,
                              uint16_t* __restrict__ mixed16, int64_t T, uint16_t* __restrict__ mixed_h,
                              uint16_t* __restrict__ mixed16_lo) {
    constexpr int D_T = N_T * HC;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N_T) return;
    const int64_t t = i / N_T, d = i % N_T;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j = t * D_T + c * N_T + d;
        s = fmaf(xn[j], sigm(g[j]), s);
    }
    s /= (float) HC;
    if (mixed) mixed[i] = s;
    if (mixed16) {
        const uint16_t h = act16(s);
        mixed16[i] = h;
        if (mixed16_lo) mixed16_lo[i] = bf_lo(s, h);
    }
    if (mixed_h) mixed_h[i] = hf(s);
}
template <int N_T>
__global__ void gr_write_kernel(float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj,
                                int64_t inj_ld, int64_t T) {
    constexpr int D_T = N_T * HC;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D_T) return;
    const int64_t t = i / D_T, c = (i % D_T) / N_T, d = i % N_T;
    R[i] = fmaf(bo[t * N_T + d], 2.0f * sigm(inj[t * inj_ld + c] / (float) HC), R[i]);
}
template <int N_T>
__global__ void gr_broadcast_kernel(const float* __restrict__ e, float* __restrict__ R, int64_t T) {
    constexpr int D_T = N_T * HC;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D_T) return;
    const int64_t t = i / D_T, d = i % N_T;
    R[i] = e[t * N_T + d];
}
__global__ void k_overlay_img_emb(float* __restrict__ R, const float* __restrict__ img, int64_t dst_row0,
                                  int64_t count, int64_t n_embd, int64_t hc) {
    const int64_t D = n_embd * hc;
    const int64_t total = count * D;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t r = i / D;
    const int64_t rem = i - r * D;
    const int64_t d = rem % n_embd;
    R[(dst_row0 + r) * D + rem] = img[r * n_embd + d];
}

// ---------------------------------------------------------------- GDN
template <int HV_T>
__global__ void gdn_gates_kernel(const float* __restrict__ ab, const float* __restrict__ dt,
                                 const float* __restrict__ ssm_a, float* __restrict__ gate, float* __restrict__ beta,
                                 int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * HV_T) return;
    const int64_t t = i / HV_T, h = i % HV_T;
    const float v = ab[t * 2 * HV_T + h] + dt[h];
    gate[i] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[h];
    beta[i] = sigm(ab[t * 2 * HV_T + HV_T + h]);
}
template <int HV_T>
__global__ void gdn_gates4_kernel(const float4* __restrict__ ab, const float4* __restrict__ dt,
                                  const float4* __restrict__ ssm_a, float4* __restrict__ gate,
                                  float4* __restrict__ beta, int64_t T) {
    static_assert((HV_T & 3) == 0, "gdn_gates4_kernel requires HV_T % 4 == 0");
    constexpr int HV4 = HV_T / 4;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * HV4) return;
    const int64_t t = i / HV4;
    const int h = (int) (i % HV4);
    const float4 a4 = ab[t * 2 * HV4 + h];
    const float4 b4 = ab[t * 2 * HV4 + HV4 + h];
    const float4 d4 = dt[h];
    const float4 s4 = ssm_a[h];
    auto gop = [](float a, float d, float s) -> float {
        const float v = a + d;
        return (v > 20.0f ? v : log1pf(__expf(v))) * s;
    };
    gate[i] = make_float4(gop(a4.x, d4.x, s4.x), gop(a4.y, d4.y, s4.y), gop(a4.z, d4.z, s4.z), gop(a4.w, d4.w, s4.w));
    beta[i] = make_float4(sigm(b4.x), sigm(b4.y), sigm(b4.z), sigm(b4.w));
}
// Out-of-line epilogues for prefill GDN conv kernels: separates epilogue register live ranges from the
// 4-tap conv loop to cut register pressure and local spills while preserving bit-identical arithmetic.
__device__ __noinline__ void gdn_prefill_conv_hist_epilogue(float* __restrict__ hist, int c,
                                                            float v0, float v1, float v2) {
    hist[c * 3] = v0;
    hist[c * 3 + 1] = v1;
    hist[c * 3 + 2] = v2;
}

#if defined(__HIPCC__)
__device__ __noinline__ void gdn_prefill_conv_l2_epilogue(float* __restrict__ h, int64_t t0, int64_t t1,
                                                          int c, int c_stride, float eps, float (*part)[4]) {
    for (int64_t tb = t0; tb < t1; tb += 16) {
        const int n = (int) (t1 - tb < 16 ? t1 - tb : 16);
        for (int j = 0; j < n; ++j) {   // (each thread reads back its own stored value)
            const float v = h[(tb + j) * (int64_t) c_stride + c];
            // gdn_l2_kernel as the compiler built it: the first xor step adds the partner's rounded square to an
            // unrounded own one (an fma), the other steps are plain adds - spelled out so no contraction can differ
            float sq = __fmaf_rn(v, v, __shfl_xor_sync(0xffffffffu, __fmul_rn(v, v), 16));
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, o));
            if ((threadIdx.x & 31) == 0) part[j][threadIdx.x >> 5] = sq;
        }
        __syncthreads();
        for (int j = 0; j < n; ++j) {
            const float ss = part[j][0] + part[j][1] + part[j][2] + part[j][3];
            h[(tb + j) * (int64_t) c_stride + c] = h[(tb + j) * (int64_t) c_stride + c] * rsqrtf(ss + eps);
        }
        __syncthreads();
    }
}
#endif

// one thread per channel, walks the chunk; then a second kernel normalises
template <int C_T>
__global__ void gdn_conv_kernel(float* __restrict__ hist, const float* __restrict__ qkv, const float* __restrict__ w,
                                float* __restrict__ h, int64_t T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C_T) return;
    float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2];
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int64_t t = 0; t < T; ++t) {
        const float x = qkv[t * C_T + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * C_T + c] = s / (1.0f + __expf(-s));
        v0 = v1; v1 = v2; v2 = x;
    }
    gdn_prefill_conv_hist_epilogue(hist, c, v0, v1, v2);
}
// C-3: the same 4-tap causal conv, tiled over tokens: thread (c, tile) reads its tile's 3 predecessors from the
// chunk (or the history before it) instead of carrying them - the conv reads inputs, not its own outputs, so the
// tiles are independent. The same expression per element (so the same bits); the history is written afterwards.
constexpr int CONV_TILE = 64;
template <int C_T>
__global__ void gdn_conv_tiled_kernel(const float* __restrict__ hist, const float* __restrict__ qkv,
                                      const float* __restrict__ w, float* __restrict__ h, int64_t T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C_T) return;
    const int64_t t0 = (int64_t) blockIdx.y * CONV_TILE;
    if (t0 >= T) return;
    const int64_t t1 = t0 + CONV_TILE < T ? t0 + CONV_TILE : T;
    auto input = [&](int64_t t) -> float { return t >= 0 ? qkv[t * C_T + c] : hist[c * 3 + (int) (t + 3)]; };
    float v0 = input(t0 - 3), v1 = input(t0 - 2), v2 = input(t0 - 1);
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int64_t t = t0; t < t1; ++t) {
        const float x = qkv[t * C_T + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * C_T + c] = s / (1.0f + __expf(-s));
        v0 = v1; v1 = v2; v2 = x;
    }
}
#if defined(__HIPCC__)
// Aurora (S23, opt-in SLENDER_GDN_CONVL2=1): gdn_conv_tiled_kernel with gdn_l2_kernel folded in.  A block's 128 threads
// are the 128 channels of one head, so for the q / k heads (block < 2 HK) the norm's sum of squares is the block's:
// the same warp_sum, the same four partials added in the same order, the same v * rsqrtf(ss + eps) on the same
// stored value - the same bits, without writing h and reading it back (16 tokens per round).
template <int C_T>
__global__ void __launch_bounds__(128) gdn_conv_l2_kernel(const float* __restrict__ hist, const float* __restrict__ qkv,
                                   const float* __restrict__ w, float* __restrict__ h, int64_t T, float eps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t t0 = (int64_t) blockIdx.y * CONV_TILE;
    if (t0 >= T) return;
    const int64_t t1 = t0 + CONV_TILE < T ? t0 + CONV_TILE : T;
    auto input = [&](int64_t t) -> float { return t >= 0 ? qkv[t * C_T + c] : hist[c * 3 + (int) (t + 3)]; };
    float v0 = input(t0 - 3), v1 = input(t0 - 2), v2 = input(t0 - 1);
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int64_t t = t0; t < t1; ++t) {   // gdn_conv_tiled_kernel's loop, verbatim
        const float x = qkv[t * C_T + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * C_T + c] = s / (1.0f + __expf(-s));
        v0 = v1; v1 = v2; v2 = x;
    }
    if (blockIdx.x >= 2 * HK) return;   // v channels: no norm
    __shared__ float part[16][4];
    gdn_prefill_conv_l2_epilogue(h, t0, t1, c, C_T, eps, part);
}
#else
// CUDA (SLENDER_GDN_CONVL2=1, sm_86/sm_89/sm_120 default on / =0 opt-out): single-pass 4-tap causal conv + SiLU + bit-exact
// q/k L2 norm in registers (never writes unnormalized h or runs gdn_l2_kernel). Walks token tiles in reverse so the
// tail of qkv just written by attn_qkv hits L2 first; processes 4 tokens/iter (4x MLP, 1 barrier per 4 tokens on Q/K
// heads via double-buffered 128-B SMEM, 0 barriers on V heads). Uses the exact __fmaf_rn / __fadd_rn warp reduction of
// gdn_l2_kernel so the outputs are bit-for-bit identical to gdn_conv_tiled_kernel + gdn_l2_kernel.
constexpr int CONV_L2_TILE = 128;
__device__ __forceinline__ float l2_warp_sq(float v) {
    float sq = __fmaf_rn(v, v, __shfl_xor_sync(0xffffffffu, __fmul_rn(v, v), 16));
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, o));
    return sq;
}
template <int C_T>
__global__ void __launch_bounds__(128, 8) gdn_conv_l2_reg_kernel(const float* __restrict__ hist,
                                                                 const float* __restrict__ qkv,
                                                                 const float* __restrict__ w,
                                                                 float* __restrict__ h,
                                                                 int64_t T, float eps) {
    const int tid = threadIdx.x;
    const int c = blockIdx.x * 128 + tid;
    const int64_t tile = (int64_t) (gridDim.y - 1 - blockIdx.y);
    const int64_t t0 = tile * CONV_L2_TILE;
    if (t0 >= T) return;
    const int64_t t1 = t0 + CONV_L2_TILE < T ? t0 + CONV_L2_TILE : T;
    auto input = [&](int64_t t) -> float { return t >= 0 ? qkv[t * C_T + c] : hist[c * 3 + (int) (t + 3)]; };
    float v0 = input(t0 - 3), v1 = input(t0 - 2), v2 = input(t0 - 1);
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    if (blockIdx.x >= 2 * HK) {
        int64_t t = t0;
        for (; t + 3 < t1; t += 4) {
            const float x0 = qkv[(t + 0) * C_T + c];
            const float x1 = qkv[(t + 1) * C_T + c];
            const float x2 = qkv[(t + 2) * C_T + c];
            const float x3 = qkv[(t + 3) * C_T + c];
            const float s0 = v0 * w0 + v1 * w1 + v2 * w2 + x0 * w3;
            const float s1 = v1 * w0 + v2 * w1 + x0 * w2 + x1 * w3;
            const float s2 = v2 * w0 + x0 * w1 + x1 * w2 + x2 * w3;
            const float s3 = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
            h[(t + 0) * C_T + c] = s0 / (1.0f + __expf(-s0));
            h[(t + 1) * C_T + c] = s1 / (1.0f + __expf(-s1));
            h[(t + 2) * C_T + c] = s2 / (1.0f + __expf(-s2));
            h[(t + 3) * C_T + c] = s3 / (1.0f + __expf(-s3));
            v0 = x1; v1 = x2; v2 = x3;
        }
        for (; t < t1; ++t) {
            const float x = qkv[t * C_T + c];
            const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
            h[t * C_T + c] = s / (1.0f + __expf(-s));
            v0 = v1; v1 = v2; v2 = x;
        }
        return;
    }
    __shared__ float part[2][4][4];
    const int lane = tid & 31, warp = tid >> 5;
    int buf = 0;
    int64_t t = t0;
    for (; t + 3 < t1; t += 4, buf ^= 1) {
        const float x0 = qkv[(t + 0) * C_T + c];
        const float x1 = qkv[(t + 1) * C_T + c];
        const float x2 = qkv[(t + 2) * C_T + c];
        const float x3 = qkv[(t + 3) * C_T + c];
        const float s0 = v0 * w0 + v1 * w1 + v2 * w2 + x0 * w3;
        const float s1 = v1 * w0 + v2 * w1 + x0 * w2 + x1 * w3;
        const float s2 = v2 * w0 + x0 * w1 + x1 * w2 + x2 * w3;
        const float s3 = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
        const float o0 = s0 / (1.0f + __expf(-s0));
        const float o1 = s1 / (1.0f + __expf(-s1));
        const float o2 = s2 / (1.0f + __expf(-s2));
        const float o3 = s3 / (1.0f + __expf(-s3));
        v0 = x1; v1 = x2; v2 = x3;
        const float q0 = l2_warp_sq(o0);
        const float q1 = l2_warp_sq(o1);
        const float q2 = l2_warp_sq(o2);
        const float q3 = l2_warp_sq(o3);
        if (lane == 0) {
            part[buf][0][warp] = q0;
            part[buf][1][warp] = q1;
            part[buf][2][warp] = q2;
            part[buf][3][warp] = q3;
        }
        __syncthreads();
        const float ss0 = part[buf][0][0] + part[buf][0][1] + part[buf][0][2] + part[buf][0][3];
        const float ss1 = part[buf][1][0] + part[buf][1][1] + part[buf][1][2] + part[buf][1][3];
        const float ss2 = part[buf][2][0] + part[buf][2][1] + part[buf][2][2] + part[buf][2][3];
        const float ss3 = part[buf][3][0] + part[buf][3][1] + part[buf][3][2] + part[buf][3][3];
        h[(t + 0) * C_T + c] = o0 * rsqrtf(ss0 + eps);
        h[(t + 1) * C_T + c] = o1 * rsqrtf(ss1 + eps);
        h[(t + 2) * C_T + c] = o2 * rsqrtf(ss2 + eps);
        h[(t + 3) * C_T + c] = o3 * rsqrtf(ss3 + eps);
    }
    for (; t < t1; ++t, buf ^= 1) {
        const float x = qkv[t * C_T + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        const float o = s / (1.0f + __expf(-s));
        v0 = v1; v1 = v2; v2 = x;
        const float q = l2_warp_sq(o);
        if (lane == 0) part[buf][0][warp] = q;
        __syncthreads();
        const float ss = part[buf][0][0] + part[buf][0][1] + part[buf][0][2] + part[buf][0][3];
        h[t * C_T + c] = o * rsqrtf(ss + eps);
    }
}
#endif
// SLENDER_GDN_CONVL2=2: the conv, SiLU and q / k L2 norm in ONE pass, a warp per (head, run of CONVW_TOK tokens): a lane owns
// four consecutive channels of the head's 128 (a float4 each way), walks the tokens keeping the three previous inputs in
// registers, and the head's sum of squares is one 5-step warp reduction a token - no shared memory, no barrier, h written
// once, normalised.  The conv + SiLU value is the expression of gdn_conv_tiled_kernel (same bits); the sum of squares is
// added in another order than gdn_l2_kernel's (FP32-level difference).  The first three inputs of a run are re-read from
// qkv (L2 hits; 3 / CONVW_TOK extra reads).  Bytes a token: 41 KB read, 41 KB written, against 114 KB for conv + l2.
constexpr int CONVW_TOK = 32;
template <int C_T>
__global__ void __launch_bounds__(128) gdn_conv_w_kernel(const float* __restrict__ hist, const float* __restrict__ qkv,
                                                         const float* __restrict__ w, float* __restrict__ h, int64_t T,
                                                         float eps) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t by = (int64_t) (gridDim.y - 1 - blockIdx.y);
    const int64_t tb = (by * 4 + warp) * CONVW_TOK;
    if (tb >= T) return;
    const int64_t te = tb + CONVW_TOK < T ? tb + CONVW_TOK : T;
    const int c0 = blockIdx.x * 128 + lane * 4;
    const bool norm = blockIdx.x < 2 * HK;   // q / k heads
    float wr[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k) wr[i][k] = w[(c0 + i) * 4 + k];
    float4 p0, p1, p2;   // inputs t - 3, t - 2, t - 1
    auto input = [&](int64_t t) -> float4 {
        if (t >= 0) return *reinterpret_cast<const float4*>(qkv + t * C_T + c0);
        return make_float4(hist[(c0 + 0) * 3 + (int) (t + 3)], hist[(c0 + 1) * 3 + (int) (t + 3)],
                           hist[(c0 + 2) * 3 + (int) (t + 3)], hist[(c0 + 3) * 3 + (int) (t + 3)]);
    };
    p0 = input(tb - 3); p1 = input(tb - 2); p2 = input(tb - 1);
#pragma unroll 4
    for (int64_t t = tb; t < te; ++t) {
        const float4 x = *reinterpret_cast<const float4*>(qkv + t * C_T + c0);
        const float xv[4] = {x.x, x.y, x.z, x.w}, a0[4] = {p0.x, p0.y, p0.z, p0.w}, a1[4] = {p1.x, p1.y, p1.z, p1.w},
                    a2[4] = {p2.x, p2.y, p2.z, p2.w};
        float o[4];
        float sq = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float s = a0[i] * wr[i][0] + a1[i] * wr[i][1] + a2[i] * wr[i][2] + xv[i] * wr[i][3];
            o[i] = s / (1.0f + __expf(-s));
            if (norm) sq = fmaf(o[i], o[i], sq);
        }
        if (norm) {
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
            const float rn = rsqrtf(sq + eps);
#pragma unroll
            for (int i = 0; i < 4; ++i) o[i] *= rn;
        }
        *reinterpret_cast<float4*>(h + t * C_T + c0) = make_float4(o[0], o[1], o[2], o[3]);
        p0 = p1; p1 = p2; p2 = x;
    }
}
// the history after the chunk: its last three inputs (the older history where the chunk is shorter than 3)
template <int C_T>
__global__ void gdn_conv_hist_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int64_t T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C_T) return;
    float v[3];
    for (int k = 0; k < 3; ++k) {
        const int64_t t = T - 3 + k;
        v[k] = t >= 0 ? qkv[t * C_T + c] : hist[c * 3 + (int) (t + 3)];
    }
    hist[c * 3] = v[0]; hist[c * 3 + 1] = v[1]; hist[c * 3 + 2] = v[2];
}
template <int C_T>
__global__ void gdn_l2_kernel(float* __restrict__ h, float eps) {
    // block (t, head) over the 32 q/k heads, 128 threads
    const int64_t t = blockIdx.y;
    const int head = blockIdx.x;
    float* x = h + t * C_T + head * S;
    const float v = x[threadIdx.x];
    float sq = warp_sum(v * v);
    __shared__ float part[4];
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
    __syncthreads();
    const float ss = part[0] + part[1] + part[2] + part[3];
    x[threadIdx.x] = v * rsqrtf(ss + eps);
}
constexpr int RG = 4, RPG = S / RG;
constexpr int CB = 32, NCB = S / CB;  // value columns per block kernel / blocks per head
// v100/gdn-chunk: Volta-only (sm_70), inside the experimental build.  Main's recurrence kernels above are
// untouched for every other architecture; the chain-split is dispatched only when the device is cc 7.0.
#if defined(SLENDER_EXPERIMENTAL_SM60)
// v100/gdn-chunk: the same recurrence with WARP-LOCAL reductions - no __syncthreads at all.  gdn_rec_cols_*'
// per-token shape is two cross-warp reductions (k^T W and q^T W) behind two barriers each (six barriers per
// token in the pipelined kernel); here a warp owns 8 columns and the 4 row-groups are lanes within the warp,
// so the reductions are __shfl's.  The arithmetic is the same expressions in the same order - the four
// row-group partials still sum as ((p0+p1)+p2)+p3 - so this kernel is BIT-EXACT against gdn_rec_cols_pipe
// (the parity test asserts it).  The state has the same (S, h_v, S) layout and the same j-fastest column.
template <int HV_T, int C_T>
__global__ void __launch_bounds__(S) gdn_rec_cols_warp_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                             const float* __restrict__ gate,
                                                             const float* __restrict__ beta,
                                                             float* __restrict__ oc_out, int64_t T,
                                                             bool state_bf16 = false) {
    const int head = blockIdx.x / NCB, cb = blockIdx.x % NCB;
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;   // warp w: columns w*8..w*8+7
    const int col = cb * CB + w * 8 + (l & 7);              // lane: column within the warp's 8
    const int rg = l >> 3;                                  // lane group: 4 row-groups of 32 rows
    const int qh = head % HK;
    float s[RPG];
    const size_t base_idx = ((size_t) (rg * RPG) * HV_T + head) * S + col;
    const size_t rs = (size_t) HV_T * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = pf_state_load(state, base_idx + r * rs, state_bf16);
    const unsigned full = 0xffffffffu;
    for (int64_t t = 0; t < T; ++t) {
        const float* ht = h + t * C_T;
        const float* krow = ht + HK * S + qh * S + rg * RPG;
        const float* qrow = ht + qh * S + rg * RPG;
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], krow[r], kv);
        // ((p0 + p1) + p2) + p3 over the row-groups, exactly as red[0]+red[1]+red[2]+red[3]
        float p0 = __shfl_sync(full, kv, (l & 7));
        float p1 = __shfl_sync(full, kv, (l & 7) + 8);
        float p2 = __shfl_sync(full, kv, (l & 7) + 16);
        float p3 = __shfl_sync(full, kv, (l & 7) + 24);
        const float kv_col = ((p0 + p1) + p2) + p3;
        const float g = __expf(gate[t * HV_T + head]);
        const float delta = (ht[2 * HK * S + head * S + col] - g * kv_col) * beta[t * HV_T + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], krow[r] * delta);
            o = fmaf(s[r], qrow[r], o);
        }
        float q0 = __shfl_sync(full, o, (l & 7));
        float q1 = __shfl_sync(full, o, (l & 7) + 8);
        float q2 = __shfl_sync(full, o, (l & 7) + 16);
        float q3 = __shfl_sync(full, o, (l & 7) + 24);
        oc_out[t * HV_T * S + head * S + col] = (((q0 + q1) + q2) + q3) * rsqrtf((float) S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) pf_state_store(state, base_idx + r * rs, s[r], state_bf16);
}
#endif
template <int HV_T, int C_T>
__global__ void __launch_bounds__(S * RG) gdn_rec_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                         const float* __restrict__ gate,
                                                         const float* __restrict__ beta, const float* __restrict__ z,
                                                         const float* __restrict__ gamma, float eps,
                                                         float* __restrict__ y, uint16_t* __restrict__ y16, int64_t T,
                                                         int64_t ld16, bool state_bf16 = false) {
    __shared__ float sk[S], sq[S], red[RG][S], wsum[16];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col;
    const int qh = head % HK;
    float s[RPG];
    const size_t base_idx = ((size_t) (rg * RPG) * HV_T + head) * S + col;
    const size_t rs = (size_t) HV_T * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = pf_state_load(state, base_idx + r * rs, state_bf16);
    const float g_col = gamma[col];
    for (int64_t t = 0; t < T; ++t) {
        const float* ht = h + t * C_T;
        __syncthreads();
        if (tid < S) { sq[tid] = ht[qh * S + tid]; sk[tid] = ht[HK * S + qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[t * HV_T + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][col] = kv;
        __syncthreads();
        const float kv_col = red[0][col] + red[1][col] + red[2][col] + red[3][col];
        const float delta = (ht[2 * HK * S + head * S + col] - g * kv_col) * beta[t * HV_T + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sp = 0.0f;
        if (rg == 0) {
            oc = (red[0][col] + red[1][col] + red[2][col] + red[3][col]) * rsqrtf((float) S);
            sp = oc * oc;
        }
        sp = warp_sum(sp);
        if ((tid & 31) == 0) wsum[tid >> 5] = sp;
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float v = oc * rsqrtf(ss / (float) S + eps) * g_col * sigm(z[t * HV_T * S + head * S + col]);
            y[t * HV_T * S + head * S + col] = v;
            y16[t * ld16 + head * S + col] = hf(v);
        }
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) pf_state_store(state, base_idx + r * rs, s[r], state_bf16);
}

// D-2: the recurrence with the value columns split over 4 blocks per head (4x the blocks of the kernel above, a
// quarter of its threads per __syncthreads), and the output norm - the only step that couples the head's columns -
// in its own kernel. Per column the same arithmetic in the same order (the 4 row-group partial sums added as
// red[0] + red[1] + red[2] + red[3]; the norm's warp sums over the same 32-column warps): the same bits.

template <int HV_T, int C_T>
__global__ void __launch_bounds__(CB * RG) gdn_rec_cols_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                                const float* __restrict__ gate,
                                                                const float* __restrict__ beta,
                                                                float* __restrict__ oc_out, int64_t T,
                                                                bool state_bf16 = false) {
    __shared__ float sk[S], sq[S], red[RG][CB];
    const int head = blockIdx.x / NCB, cb = blockIdx.x % NCB;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    const int qh = head % HK;
    float s[RPG];
    const size_t base_idx = ((size_t) (rg * RPG) * HV_T + head) * S + col;
    const size_t rs = (size_t) HV_T * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = pf_state_load(state, base_idx + r * rs, state_bf16);
    for (int64_t t = 0; t < T; ++t) {
        const float* ht = h + t * C_T;
        __syncthreads();
        if (tid < S) { sq[tid] = ht[qh * S + tid]; sk[tid] = ht[HK * S + qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[t * HV_T + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][c] = kv;
        __syncthreads();
        const float kv_col = red[0][c] + red[1][c] + red[2][c] + red[3][c];
        const float delta = (ht[2 * HK * S + head * S + col] - g * kv_col) * beta[t * HV_T + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][c] = o;
        __syncthreads();
        if (rg == 0) oc_out[t * HV_T * S + head * S + col] = (red[0][c] + red[1][c] + red[2][c] + red[3][c]) * rsqrtf((float) S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) pf_state_store(state, base_idx + r * rs, s[r], state_bf16);
}
// gdn_rec_cols_kernel with the next token's inputs (q/k rows, v, gate, beta) loaded into registers while this token
// computes (software pipelining).  The same arithmetic in the same order: the same bits, and the same CB-column split.
// SLENDER_GDN_PIPELINE=0: gdn_rec_cols_kernel.
template <int HV_T, int C_T>
__global__ void __launch_bounds__(CB * RG) gdn_rec_cols_pipe_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                                      const float* __restrict__ gate,
                                                                      const float* __restrict__ beta,
                                                                      float* __restrict__ oc_out, int64_t T,
                                                                      bool state_bf16 = false) {
    constexpr int NT = CB * RG, LPT = S / NT;   // threads, q/k rows loaded per thread
    __shared__ float sk[S], sq[S], red[RG][CB];
    const int head = blockIdx.x / NCB, cb = blockIdx.x % NCB;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    const int qh = head % HK;
    float s[RPG];
    const size_t base_idx = ((size_t) (rg * RPG) * HV_T + head) * S + col;
    const size_t rs = (size_t) HV_T * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = pf_state_load(state, base_idx + r * rs, state_bf16);
    float nq[LPT], nk[LPT], nv = 0.0f, ng = 0.0f, nb = 0.0f;
    auto fetch = [&](int64_t t) {
        const float* ht = h + t * C_T;
#pragma unroll
        for (int u = 0; u < LPT; ++u) { nq[u] = ht[qh * S + tid + u * NT]; nk[u] = ht[HK * S + qh * S + tid + u * NT]; }
        nv = ht[2 * HK * S + head * S + col];
        ng = gate[t * HV_T + head];
        nb = beta[t * HV_T + head];
    };
    if (T > 0) fetch(0);
    for (int64_t t = 0; t < T; ++t) {
        float cq[LPT], ck[LPT];
#pragma unroll
        for (int u = 0; u < LPT; ++u) { cq[u] = nq[u]; ck[u] = nk[u]; }
        const float cv = nv, cg = ng, cbt = nb;
        __syncthreads();
#pragma unroll
        for (int u = 0; u < LPT; ++u) { sq[tid + u * NT] = cq[u]; sk[tid + u * NT] = ck[u]; }
        __syncthreads();
        if (t + 1 < T) fetch(t + 1);
        const float g = __expf(cg);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][c] = kv;
        __syncthreads();
        const float kv_col = red[0][c] + red[1][c] + red[2][c] + red[3][c];
        const float delta = (cv - g * kv_col) * cbt;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][c] = o;
        __syncthreads();
        if (rg == 0) oc_out[t * HV_T * S + head * S + col] = (red[0][c] + red[1][c] + red[2][c] + red[3][c]) * rsqrtf((float) S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) pf_state_store(state, base_idx + r * rs, s[r], state_bf16);
}
// v100/gdn-chunk: gdn_rec_cols_pipe_kernel with the two 32-deep FMA chains (k^T W and q^T W) split into 4
// accumulators each.  The chain is the recurrence's per-token floor (a 32-step dependent FFMA chain is ~128
// cycles before the barriers); the split keeps the load pattern, the barriers and the (S, h_v, S) state
// layout untouched.  FP32-level, NOT bit-exact - the four partial sums group the 32 products differently -
// so it is opt-in by measured benefit (SLENDER_GDN_REC_WARP=2; gdn_chunk_parity bounds the error).
#if defined(SLENDER_EXPERIMENTAL_SM60)
template <int HV_T, int C_T>
__global__ void __launch_bounds__(CB * RG) gdn_rec_cols_pipe_fast_kernel(float* __restrict__ state,
                                                                        const float* __restrict__ h,
                                                                        const float* __restrict__ gate,
                                                                        const float* __restrict__ beta,
                                                                        float* __restrict__ oc_out, int64_t T,
                                                                        bool state_bf16 = false) {
    constexpr int NT = CB * RG, LPT = S / NT;
    __shared__ float sk[S], sq[S], red[RG][CB];
    const int head = blockIdx.x / NCB, cb = blockIdx.x % NCB;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    const int qh = head % HK;
    float s[RPG];
    const size_t base_idx = ((size_t) (rg * RPG) * HV_T + head) * S + col;
    const size_t rs = (size_t) HV_T * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = pf_state_load(state, base_idx + r * rs, state_bf16);
    float nq[LPT], nk[LPT], nv = 0.0f, ng = 0.0f, nb = 0.0f;
    auto fetch = [&](int64_t t) {
        const float* ht = h + t * C_T;
#pragma unroll
        for (int u = 0; u < LPT; ++u) { nq[u] = ht[qh * S + tid + u * NT]; nk[u] = ht[HK * S + qh * S + tid + u * NT]; }
        nv = ht[2 * HK * S + head * S + col];
        ng = gate[t * HV_T + head];
        nb = beta[t * HV_T + head];
    };
    if (T > 0) fetch(0);
    for (int64_t t = 0; t < T; ++t) {
        float cq[LPT], ck[LPT];
#pragma unroll
        for (int u = 0; u < LPT; ++u) { cq[u] = nq[u]; ck[u] = nk[u]; }
        const float cv = nv, cg = ng, cbt = nb;
        __syncthreads();
#pragma unroll
        for (int u = 0; u < LPT; ++u) { sq[tid + u * NT] = cq[u]; sk[tid + u * NT] = ck[u]; }
        __syncthreads();
        if (t + 1 < T) fetch(t + 1);
        const float g = __expf(cg);
        float kv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv[r & 3] = fmaf(s[r], sk[rg * RPG + r], kv[r & 3]);
        red[rg][c] = (kv[0] + kv[1]) + (kv[2] + kv[3]);
        __syncthreads();
        const float kv_col = red[0][c] + red[1][c] + red[2][c] + red[3][c];
        const float delta = (cv - g * kv_col) * cbt;
        float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o[r & 3] = fmaf(s[r], sq[rg * RPG + r], o[r & 3]);
        }
        __syncthreads();
        red[rg][c] = (o[0] + o[1]) + (o[2] + o[3]);
        __syncthreads();
        if (rg == 0) oc_out[t * HV_T * S + head * S + col] = (red[0][c] + red[1][c] + red[2][c] + red[3][c]) * rsqrtf((float) S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) pf_state_store(state, base_idx + r * rs, s[r], state_bf16);
}
#endif

#if !defined(__HIPCC__)
// The recurrence with one thread for the three value heads that share a key head (head % HK): column c of heads
// qh, qh + 16 and qh + 32, row group rg.  gdn_rec_cols_pipe_kernel spends its time in shared memory, not in
// arithmetic: every thread of a warp needs the same 32 q and k values per token (the k twice), and a warp receives one
// such broadcast value per clock however wide the load.  Here every q/k value a thread loads feeds three heads, and a
// token's k row goes into registers once for both of its uses.  The inputs come in blocks of GDN_TB tokens, copied to
// shared memory by cp.async while the block before computes (one token ahead is shorter than a load from L2 takes),
// and the two cross-row-group sums have their own arrays, so a token needs 2 __syncthreads instead of 5: the second
// one of a token orders every read of rkv before the next token's writes, the next token's first one every read of ro
// before the writes after it.  64 blocks instead of 192.  Per value head and column the same arithmetic in the same
// order: the same bits (src/prefill/gdn_rec_parity.cu checks them and times the variants: 1.41x on a 4080 Super).
// sm_80+ cards that hold its 64 blocks at once (gdn_keyhead_ok); SLENDER_GDN_KEYHEAD=0: gdn_rec_cols_pipe_kernel.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define SLENDER_GDN_CP_ASYNC 0   // Turing builds: plain copies (never launched there, see gdn_keyhead_ok)
#else
#define SLENDER_GDN_CP_ASYNC 1
#endif
__device__ __forceinline__ void gdn_cp4(float* smem, const float* gmem) {
#if SLENDER_GDN_CP_ASYNC
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem));
#else
    *smem = *gmem;
#endif
}
__device__ __forceinline__ void gdn_cp16(float* smem, const float* gmem) {
#if SLENDER_GDN_CP_ASYNC
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem));
#else
    *reinterpret_cast<float4*>(smem) = *reinterpret_cast<const float4*>(gmem);
#endif
}
__device__ __forceinline__ void gdn_cp_commit() {
#if SLENDER_GDN_CP_ASYNC
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void gdn_cp_wait_prev() {   // every group but the newest has landed
#if SLENDER_GDN_CP_ASYNC
    asm volatile("cp.async.wait_group 1;\n" ::);
#endif
}
constexpr int GDN_TB = 8;   // tokens per staged block
template <int HV_T, int C_T>
__global__ void __launch_bounds__(CB * RG) gdn_rec_kh_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                               const float* __restrict__ gate,
                                                               const float* __restrict__ beta,
                                                               float* __restrict__ oc_out, int64_t T,
                                                               bool state_bf16 = false) {
    constexpr int VPK = HV_T / HK;
    constexpr int TB = GDN_TB, NT = CB * RG, QKP = S / 4, VP = CB / 4;   // threads, 16-byte pieces of a q/k row, of v
    __shared__ __align__(16) float sq[2][TB][S];
    __shared__ __align__(16) float sk[2][TB][S];
    __shared__ __align__(16) float sv[2][TB][VPK][CB];
    __shared__ float sg[2][TB][VPK], sb[2][TB][VPK], rkv[VPK][RG][CB], ro[VPK][RG][CB];
    const int qh = blockIdx.x / NCB, cb = blockIdx.x % NCB;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    float s[VPK][RPG];
    const size_t rs = (size_t) HV_T * S;
#pragma unroll
    for (int j = 0; j < VPK; ++j) {
        const size_t base_idx = ((size_t) (rg * RPG) * HV_T + qh + j * HK) * S + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[j][r] = pf_state_load(state, base_idx + r * rs, state_bf16);
    }
    const int64_t nblk = (T + TB - 1) / TB;
    auto stage = [&](int64_t k) {   // tokens [k * TB, k * TB + TB) into buffer k & 1
        const int bb = (int) (k & 1);
        const int64_t t0 = k * TB;
        for (int p = tid; p < TB * 2 * QKP; p += NT) {
            const int i = p / (2 * QKP), w = p % (2 * QKP), isk = w / QKP, jj = (w % QKP) * 4;
            if (t0 + i < T)
                gdn_cp16(isk ? &sk[bb][i][jj] : &sq[bb][i][jj], h + (t0 + i) * C_T + (isk ? HK * S : 0) + qh * S + jj);
        }
        for (int p = tid; p < TB * VPK * VP; p += NT) {
            const int i = p / (VPK * VP), w = p % (VPK * VP), j = w / VP, jj = (w % VP) * 4;
            if (t0 + i < T)
                gdn_cp16(&sv[bb][i][j][jj], h + (t0 + i) * C_T + 2 * HK * S + (qh + j * HK) * S + cb * CB + jj);
        }
        for (int p = tid; p < 2 * TB * VPK; p += NT) {
            const int isb = p / (TB * VPK), w = p % (TB * VPK), i = w / VPK, j = w % VPK;
            if (t0 + i < T)
                gdn_cp4(isb ? &sb[bb][i][j] : &sg[bb][i][j], (isb ? beta : gate) + (t0 + i) * HV_T + qh + j * HK);
        }
    };
    if (nblk > 0) stage(0);
    gdn_cp_commit();
    for (int64_t k = 0; k < nblk; ++k) {
        // buffer (k + 1) & 1 was read by block k - 1, whose last token's second __syncthreads every thread has passed
        if (k + 1 < nblk) stage(k + 1);
        gdn_cp_commit();
        gdn_cp_wait_prev();
        __syncthreads();
        const int bb = (int) (k & 1);
        const int n = (int) ((T - k * TB) < TB ? (T - k * TB) : TB);
        for (int i = 0; i < n; ++i) {
            const int64_t t = k * TB + i;
            float kc[RPG];
#pragma unroll
            for (int r = 0; r < RPG; ++r) kc[r] = sk[bb][i][rg * RPG + r];
            float g[VPK], kv[VPK], delta[VPK], o[VPK];
#pragma unroll
            for (int j = 0; j < VPK; ++j) { g[j] = __expf(sg[bb][i][j]); kv[j] = 0.0f; o[j] = 0.0f; }
#pragma unroll
            for (int r = 0; r < RPG; ++r)
#pragma unroll
                for (int j = 0; j < VPK; ++j) kv[j] = fmaf(s[j][r], kc[r], kv[j]);
#pragma unroll
            for (int j = 0; j < VPK; ++j) rkv[j][rg][c] = kv[j];
            __syncthreads();
#pragma unroll
            for (int j = 0; j < VPK; ++j) {
                const float kv_col = rkv[j][0][c] + rkv[j][1][c] + rkv[j][2][c] + rkv[j][3][c];
                delta[j] = (sv[bb][i][j][c] - g[j] * kv_col) * sb[bb][i][j];
            }
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                const float qr = sq[bb][i][rg * RPG + r];
#pragma unroll
                for (int j = 0; j < VPK; ++j) {
                    s[j][r] = fmaf(g[j], s[j][r], kc[r] * delta[j]);
                    o[j] = fmaf(s[j][r], qr, o[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < VPK; ++j) ro[j][rg][c] = o[j];
            __syncthreads();
            if (rg < VPK)   // row group j writes head j's output
                oc_out[t * HV_T * S + (qh + rg * HK) * S + col] =
                    (ro[rg][0][c] + ro[rg][1][c] + ro[rg][2][c] + ro[rg][3][c]) * rsqrtf((float) S);
        }
    }
#pragma unroll
    for (int j = 0; j < VPK; ++j) {
        const size_t base_idx = ((size_t) (rg * RPG) * HV_T + qh + j * HK) * S + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) pf_state_store(state, base_idx + r * rs, s[j][r], state_bf16);
    }
}
// gdn_rec_kh_kernel where it pays: a CUDA card with cp.async (sm_80+) that holds all 64 of its blocks at once (each
// walks the whole chunk, so blocks left for a second wave would double the time).  The busiest SM sets the pace: from
// 64 SMs up this kernel has one block per SM, below that two on some SMs, while the kernel before has ceil(192 / SMs).
// With the engine's grids on fewer SMs (gdn_rec_parity --bench), on a 4080 SUPER / a 3090: 1.40-1.42x / 1.28-1.29x at
// 64 SMs and more, 1.02-1.04x / 1.03-1.06x at 48 to 63 (two blocks against four: a draw, slower on neither),
// 1.28-1.31x / 1.28-1.30x at 39 to 47, 1.53-1.57x / 1.54-1.55x at 32 to 38.  Per call, from the current device (a
// layer split can mix cards).
template <int HV_T, int C_T>
bool gdn_keyhead_ok_t() {
    static const bool off = [] { const char* v = std::getenv("SLENDER_GDN_KEYHEAD"); return v != nullptr && std::atoi(v) == 0; }();
    if (off) return false;
    static int known[64] = {};   // per device: 0 not asked yet, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (known[dev] == 0) {
        int major = 0, sms = 0, per_sm = 0;
        const bool yes = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                         cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && major >= 8 &&
                         cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, gdn_rec_kh_kernel<HV_T, C_T>, CB * RG, 0) ==
                             cudaSuccess &&
                         (int64_t) per_sm * sms >= (int64_t) HK * NCB;
        if (!yes) cudaGetLastError();
        known[dev] = yes ? 1 : 2;
    }
    return known[dev] == 1;
}
// SLENDER_GDN_CHUNKED=1 (opt-in): the recurrence in chunks of GCH tokens (the WY form of the gated delta rule, as
// flash-linear-attention computes it), all in FP32.  Per value head, with g_t = exp(gate_t), gamma_t the gate's sum
// from the chunk's start to t (inclusive) and S0 the state before the chunk:
//   A[t][i] = beta_t exp(gamma_t - gamma_i) k_t.k_i (i < t),   T = (I + A)^-1 (unit lower triangular),
//   Y_t = beta_t (v_t - exp(gamma_t) S0^T k_t),   D = T Y (the delta rule's corrections, one per token),
//   o_t = exp(gamma_t) S0^T q_t + sum_{i <= t} exp(gamma_t - gamma_i) (q_t.k_i) D_i,
//   S = exp(gamma_last) S0 + sum_t exp(gamma_last - gamma_t) k_t D_t^T,
// the same state and outputs as the token-by-token kernels up to FP32 rounding (another order of the sums).
// gdn_chunk_prep_kernel builds T, P = exp(gamma_t - gamma_i) q_t.k_i (i <= t) and gamma for every chunk of a
// super-block at once (a block per chunk and key head: its value heads share k and q); gdn_chunk_scan_kernel then
// walks the super-block's chunks per (value head, 16 columns): the state slice in registers, the products as small
// register-tiled matmuls from shared memory.  Every exponent is <= 0 (gates are negative), so nothing overflows.
// SLENDER_GDN_CHUNKED=1 takes prompt chunks of this many tokens and more: on an RTX 5090 the two launches cost more
// than they save below ~100 tokens (gdn_rec_parity --bench: 32 tokens 0.58x gdn_rec_kh_kernel, 96 1.03x, 128 1.20x,
// 512 1.67x, 2048+ 1.81x)
constexpr int64_t kGdnChunkedMin = 128;
constexpr int64_t kGdnTcMin = 128;        // SLENDER_GDN_TC: the two launches cost ~20 us; below this the kh kernel wins
constexpr int GCH = 32;            // tokens per chunk (the prep's solve is a lane per token)
constexpr int GSB = 2048;          // tokens per super-block: the prep's scratch is GSB / GCH chunks of T, P and gamma
constexpr int GDV = 16;            // value columns per scan block
constexpr int GKP = S + 4;         // the scan's padded q / k rows (8 rows of a warp land on 8 banks)
constexpr int GTP = GCH + 1;       // padded T / P rows
static_assert(GCH == 32, "gdn_chunk_prep_kernel: a lane per token of the chunk");
constexpr size_t kChunkPrepSmem = sizeof(float) * (2 * GCH * (S + 1) + 2 * GCH * GTP);   // A over k / q
template <int VPK_T>
constexpr size_t kChunkScanSmem_t = sizeof(float) * (3 * GCH * GKP + VPK_T * (S * GDV + 3 * GCH * GDV));

template <int HV_T, int C_T>
__global__ void __launch_bounds__(256) gdn_chunk_prep_kernel(const float* __restrict__ h, const float* __restrict__ gate,
                                                             const float* __restrict__ beta, float* __restrict__ tm,
                                                             float* __restrict__ pm, float* __restrict__ gm, int64_t t0,
                                                             int64_t T) {
    constexpr int VPK = HV_T / HK;
    static_assert(VPK * GCH * GTP <= 2 * GCH * (S + 1), "gdn_chunk_prep_kernel: A fits where k and q were");
    extern __shared__ __align__(16) float gsm[];
    float* sk = gsm;                       // [GCH][S + 1]
    float* sq = sk + GCH * (S + 1);        // [GCH][S + 1]
    float* skk = sq + GCH * (S + 1);       // [GCH][GTP]  k_t.k_i
    float* sqk = skk + GCH * GTP;          // [GCH][GTP]  q_t.k_i
    float* sa = gsm;                       // [VPK][GCH][GTP]  A, then T below the diagonal (over k and q:
                                           // read by then, so two blocks share an SM)
    const int qh = blockIdx.y, ch = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t tb = t0 + (int64_t) ch * GCH;
    const int n = (int) min((int64_t) GCH, T - tb);
    {   // k and q as float4, every load issued before the first store
        constexpr int NP = GCH * S / 4 / 256;   // float4 a thread, each of k and q
        float4 kv[NP], qv[NP];
#pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int p = tid + 256 * m, t = p / (S / 4), r = (p % (S / 4)) * 4;
            kv[m] = t < n ? *reinterpret_cast<const float4*>(h + (tb + t) * C_T + HK * S + qh * S + r) : make_float4(0.f, 0.f, 0.f, 0.f);
            qv[m] = t < n ? *reinterpret_cast<const float4*>(h + (tb + t) * C_T + qh * S + r) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int p = tid + 256 * m, t = p / (S / 4), r = (p % (S / 4)) * 4;
            float* dk = sk + t * (S + 1) + r;
            float* dq = sq + t * (S + 1) + r;
            dk[0] = kv[m].x; dk[1] = kv[m].y; dk[2] = kv[m].z; dk[3] = kv[m].w;
            dq[0] = qv[m].x; dq[1] = qv[m].y; dq[2] = qv[m].z; dq[3] = qv[m].w;
        }
    }
    __syncthreads();
    {   // lane i, rows warp + 8m: k_t.k_i and q_t.k_i on eight independent sums (rows 129 apart: 32 banks)
        constexpr int RW = GCH / 8;
        float kk[RW] = {}, qk[RW] = {};
        for (int r = 0; r < S; ++r) {
            const float ki = sk[lane * (S + 1) + r];
#pragma unroll
            for (int m = 0; m < RW; ++m) {
                kk[m] = fmaf(sk[(warp + 8 * m) * (S + 1) + r], ki, kk[m]);
                qk[m] = fmaf(sq[(warp + 8 * m) * (S + 1) + r], ki, qk[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < RW; ++m) {
            const int t = warp + 8 * m;
            skk[t * GTP + lane] = lane <= t ? kk[m] : 0.0f;
            sqk[t * GTP + lane] = lane <= t ? qk[m] : 0.0f;
        }
    }
    __syncthreads();
    if (warp >= VPK) return;
    const int vh = qh + warp * HK, i = lane;   // warp j: value head j of the key head; lane i: token i (column i)
    float* a = sa + warp * GCH * GTP;
    const float b = i < n ? beta[(tb + i) * HV_T + vh] : 0.0f;
    float gam = i < n ? gate[(tb + i) * HV_T + vh] : 0.0f;   // past the end: gate 0, beta 0 (no effect on S)
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float u = __shfl_up_sync(0xffffffffu, gam, o);
        if (lane >= o) gam += u;
    }
    for (int t = 0; t < GCH; ++t) {
        const float gt = __shfl_sync(0xffffffffu, gam, t), bt = __shfl_sync(0xffffffffu, b, t);
        a[t * GTP + i] = i < t ? bt * expf(gt - gam) * skk[t * GTP + i] : (i == t ? 1.0f : 0.0f);
    }
    __syncwarp();
    // T = (I + A)^-1 by forward substitution, row by row in place: T[t][i] = -sum_{k < t} A[t][k] T[k][i] over the
    // finished rows (diagonal 1, zeros above it: the terms k < i add an exact 0, so the same bits as summing from k = i)
    // - a trip the whole warp shares, so the loads go ahead of the sums
    for (int t = 1; t < GCH; ++t) {
        float v = 0.0f;
#pragma unroll 8
        for (int k = 0; k < t; ++k) v = fmaf(-a[t * GTP + k], a[k * GTP + i], v);
        __syncwarp();
        if (i < t) a[t * GTP + i] = v;
        __syncwarp();
    }
    float* T_ = tm + ((int64_t) ch * HV_T + vh) * GCH * GCH;
    float* P_ = pm + ((int64_t) ch * HV_T + vh) * GCH * GCH;
    for (int t = 0; t < GCH; ++t) {
        const float gt = __shfl_sync(0xffffffffu, gam, t);
        T_[t * GCH + i] = a[t * GTP + i];
        P_[t * GCH + i] = i <= t ? expf(gt - gam) * sqk[t * GTP + i] : 0.0f;
    }
    gm[((int64_t) ch * HV_T + vh) * GCH + i] = gam;
}

__device__ __forceinline__ void gdn_pf_l2(const float* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }
__device__ __forceinline__ void gdn_cp_wait_all() {
#if SLENDER_GDN_CP_ASYNC
    asm volatile("cp.async.wait_all;\n" ::);
#endif
}
// A block per (key head, 16 value columns): 128 threads for each of the key head's VPK value heads, which share the
// staged k and q rows.  128 blocks, one an SM, in one wave (each walks every chunk: a second wave would double the
// time).  A thread owns one token's row of the products (4 columns) and holds that token's T and P rows in registers,
// loaded at the chunk's start so they land during the first product; the next chunk's k (a second buffer), q (after
// this chunk's last read of q), v, gamma and beta load while this chunk computes.  Three barriers a chunk.
template <int HV_T, int C_T>
__global__ void __launch_bounds__(128 * (HV_T / HK)) gdn_chunk_scan_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                                   const float* __restrict__ beta, const float* __restrict__ tm,
                                                                   const float* __restrict__ pm, const float* __restrict__ gm,
                                                                   float* __restrict__ oc_out, int64_t t0, int nch, int64_t T,
                                                                   bool state_bf16 = false) {
    constexpr int VPK = HV_T / HK;
    extern __shared__ __align__(16) float gsm[];
    constexpr int NT = 128 * VPK, HEAD = S * GDV + 3 * GCH * GDV;   // threads; a head's shared floats
    float* kbuf = gsm;                     // [2][GCH][GKP]  k, double-buffered
    float* sq = kbuf + 2 * GCH * GKP;      // [GCH][GKP]
    const int qh = blockIdx.x, c0 = blockIdx.y * GDV, j = threadIdx.x / 128, tid = threadIdx.x % 128;
    const int vh = qh + j * HK;
    float* ss = sq + GCH * GKP + j * HEAD; // [S][GDV]  the state slice at the chunk's start
    float* sy = ss + S * GDV;              // [GCH][GDV]  Y
    float* sd = sy + GCH * GDV;            // [GCH][GDV]  D
    float* sdd = sd + GCH * GDV;           // [GCH][GDV]  exp(gamma_last - gamma_t) D
    const int rq = tid >> 2, vq = tid & 3;   // the update's tile: rows 4rq..4rq+3; both tiles: columns 4vq..4vq+3
    const int tt = tid >> 2, vv = 4 * vq;    // the products' tile: token tt
    const size_t rs = (size_t) HV_T * S;
    auto stage_kq = [&](int64_t c_t0, int n, float* dst, bool isq) {   // k or q rows of a chunk, cp.async
        for (int p = threadIdx.x; p < GCH * (S / 4); p += NT) {
            const int t = p / (S / 4), r = (p % (S / 4)) * 4;
            if (t < n) gdn_cp16(dst + t * GKP + r, h + (c_t0 + t) * C_T + (isq ? 0 : HK * S) + qh * S + r);
            else *reinterpret_cast<float4*>(dst + t * GKP + r) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    // this tile's v, gamma, beta and the chunk's last gamma (registers)
    auto load_vgb = [&](int ch, int64_t c_t0, int n, float4& v4, float& gam, float& bet, float& glast) {
        v4 = tt < n ? __ldg(reinterpret_cast<const float4*>(h + (c_t0 + tt) * C_T + 2 * HK * S + vh * S + c0 + vv))
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float* g = gm + ((int64_t) ch * HV_T + vh) * GCH;
        gam = __ldg(g + tt);
        glast = __ldg(g + GCH - 1);
        bet = tt < n ? __ldg(beta + (c_t0 + tt) * HV_T + vh) : 0.0f;
    };
    float s[4][4];
#pragma unroll
    for (int x = 0; x < 4; ++x) {
#pragma unroll
        for (int y = 0; y < 4; ++y)
            s[x][y] = pf_state_load(state, (size_t) (4 * rq + x) * rs + (size_t) vh * S + c0 + vv + y, state_bf16);
        *reinterpret_cast<float4*>(&ss[(4 * rq + x) * GDV + vv]) = make_float4(s[x][0], s[x][1], s[x][2], s[x][3]);
    }
    const float out_scale = rsqrtf((float) S);
    float4 v4;
    float gam, bet, glast;
    {
        const int n0 = (int) min((int64_t) GCH, T - t0);
        stage_kq(t0, n0, kbuf, false);
        stage_kq(t0, n0, sq, true);
        gdn_cp_commit();
        load_vgb(0, t0, n0, v4, gam, bet, glast);
        gdn_cp_wait_all();
        __syncthreads();
    }
    for (int ch = 0; ch < nch; ++ch) {
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        const bool more = ch + 1 < nch;
        const int64_t n_t0 = c_t0 + GCH;
        const int nn = more ? (int) min((int64_t) GCH, T - n_t0) : 0;
        const float* sk = kbuf + (ch & 1) * GCH * GKP;
        // this token's T and P rows into registers now: they land while the first product runs
        float tr[GCH], pr[GCH];
        {
            const float4* T4 = reinterpret_cast<const float4*>(tm + (((int64_t) ch * HV_T + vh) * GCH + tt) * GCH);
            const float4* P4 = reinterpret_cast<const float4*>(pm + (((int64_t) ch * HV_T + vh) * GCH + tt) * GCH);
#pragma unroll
            for (int i = 0; i < GCH / 4; ++i) {
                const float4 a = __ldg(T4 + i), b = __ldg(P4 + i);
                tr[4 * i] = a.x; tr[4 * i + 1] = a.y; tr[4 * i + 2] = a.z; tr[4 * i + 3] = a.w;
                pr[4 * i] = b.x; pr[4 * i + 1] = b.y; pr[4 * i + 2] = b.z; pr[4 * i + 3] = b.w;
            }
        }
        float4 nv4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float ngam = 0.0f, nbet = 0.0f, nglast = 0.0f;
        if (more) {   // the next chunk's v, gamma and beta; the one after into L2 (its k and q: after barrier A)
            load_vgb(ch + 1, n_t0, nn, nv4, ngam, nbet, nglast);
            const int64_t f_t0 = n_t0 + GCH;
            const int t = threadIdx.x >> 3, l = threadIdx.x & 7;
            if (t < GCH && f_t0 + t < T) gdn_pf_l2(h + (f_t0 + t) * C_T + (l < 4 ? HK * S : 0) + qh * S + 32 * (l & 3));
            if (tid < GCH) {
                gdn_pf_l2(tm + (((int64_t) (ch + 1) * HV_T + vh) * GCH + tid) * GCH);
                gdn_pf_l2(pm + (((int64_t) (ch + 1) * HV_T + vh) * GCH + tid) * GCH);
            }
        }
        // X = K S0 and Q S0 for token tt, then Y = beta (V - exp(gamma) X)
        float x[4] = {0.f, 0.f, 0.f, 0.f}, qs[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
        for (int r = 0; r < S; r += 4) {
            const float4 k4 = *reinterpret_cast<const float4*>(&sk[tt * GKP + r]);
            const float4 q4 = *reinterpret_cast<const float4*>(&sq[tt * GKP + r]);
            const float kk[4] = {k4.x, k4.y, k4.z, k4.w}, qq[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const float4 s4 = *reinterpret_cast<const float4*>(&ss[(r + jj) * GDV + vv]);
                x[0] = fmaf(kk[jj], s4.x, x[0]); x[1] = fmaf(kk[jj], s4.y, x[1]);
                x[2] = fmaf(kk[jj], s4.z, x[2]); x[3] = fmaf(kk[jj], s4.w, x[3]);
                qs[0] = fmaf(qq[jj], s4.x, qs[0]); qs[1] = fmaf(qq[jj], s4.y, qs[1]);
                qs[2] = fmaf(qq[jj], s4.z, qs[2]); qs[3] = fmaf(qq[jj], s4.w, qs[3]);
            }
        }
        const float e = expf(gam);
        *reinterpret_cast<float4*>(&sy[tt * GDV + vv]) = make_float4(bet * (v4.x - e * x[0]), bet * (v4.y - e * x[1]),
                                                                     bet * (v4.z - e * x[2]), bet * (v4.w - e * x[3]));
        __syncthreads();   // (A) Y complete; every read of q done
        if (more) {        // the next chunk's k into the other buffer, its q into the single q buffer
            stage_kq(n_t0, nn, kbuf + ((ch + 1) & 1) * GCH * GKP, false);
            stage_kq(n_t0, nn, sq, true);
            gdn_cp_commit();
        }
        // D = T Y (T is zero above its diagonal), and D decayed to the chunk's end for the update
        float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < GCH; ++i) {
            const float4 y4 = *reinterpret_cast<const float4*>(&sy[i * GDV + vv]);
            d[0] = fmaf(tr[i], y4.x, d[0]); d[1] = fmaf(tr[i], y4.y, d[1]);
            d[2] = fmaf(tr[i], y4.z, d[2]); d[3] = fmaf(tr[i], y4.w, d[3]);
        }
        const float f = expf(glast - gam);
        *reinterpret_cast<float4*>(&sd[tt * GDV + vv]) = make_float4(d[0], d[1], d[2], d[3]);
        *reinterpret_cast<float4*>(&sdd[tt * GDV + vv]) = make_float4(f * d[0], f * d[1], f * d[2], f * d[3]);
        __syncthreads();   // (B) D complete
        // o = exp(gamma) Q S0 + P D (P is zero above its diagonal), the output
        float o[4] = {e * qs[0], e * qs[1], e * qs[2], e * qs[3]};
#pragma unroll
        for (int i = 0; i < GCH; ++i) {
            const float4 d4 = *reinterpret_cast<const float4*>(&sd[i * GDV + vv]);
            o[0] = fmaf(pr[i], d4.x, o[0]); o[1] = fmaf(pr[i], d4.y, o[1]);
            o[2] = fmaf(pr[i], d4.z, o[2]); o[3] = fmaf(pr[i], d4.w, o[3]);
        }
        if (tt < n)
            *reinterpret_cast<float4*>(oc_out + (c_t0 + tt) * HV_T * S + vh * S + c0 + vv) =
                make_float4(o[0] * out_scale, o[1] * out_scale, o[2] * out_scale, o[3] * out_scale);
        // S = exp(gamma_last) S0 + K^T (decayed D)
        const float gL = expf(glast);
#pragma unroll
        for (int xx = 0; xx < 4; ++xx)
#pragma unroll
            for (int y = 0; y < 4; ++y) s[xx][y] *= gL;
#pragma unroll 4
        for (int t = 0; t < GCH; ++t) {
            const float4 k4 = *reinterpret_cast<const float4*>(&sk[t * GKP + 4 * rq]);
            const float4 d4 = *reinterpret_cast<const float4*>(&sdd[t * GDV + vv]);
            const float kx[4] = {k4.x, k4.y, k4.z, k4.w}, dy[4] = {d4.x, d4.y, d4.z, d4.w};
#pragma unroll
            for (int xx = 0; xx < 4; ++xx)
#pragma unroll
                for (int y = 0; y < 4; ++y) s[xx][y] = fmaf(kx[xx], dy[y], s[xx][y]);
        }
#pragma unroll
        for (int xx = 0; xx < 4; ++xx)
            *reinterpret_cast<float4*>(&ss[(4 * rq + xx) * GDV + vv]) = make_float4(s[xx][0], s[xx][1], s[xx][2], s[xx][3]);
        v4 = nv4; gam = ngam; bet = nbet; glast = nglast;
        gdn_cp_wait_all();
        __syncthreads();   // (C) the new ss, the next k and q landed; every read of sd, sdd and this k buffer done
    }
#pragma unroll
    for (int xx = 0; xx < 4; ++xx)
#pragma unroll
        for (int y = 0; y < 4; ++y)
            pf_state_store(state, (size_t) (4 * rq + xx) * rs + (size_t) vh * S + c0 + vv + y, s[xx][y], state_bf16);
}
// the same scan on the tensor cores (SLENDER_GDN_TC=1, gdn_rec_tc below); src/prefill/gdn_rec_parity.cu includes the
// same text verbatim for Flash-Next (HV=48, C=10240).
namespace tc48 {
constexpr int HV = 48, C = 10240, VPK = HV / HK;
#include "gdn_tc.cuh"
}  // namespace tc48

// Qwen4-35B-A3B (HV=32, C=8192, VPK=2) tensor-core GDN prep & scan, reusing tc48's helpers and scratch buffer.
__global__ void __launch_bounds__(256) gdn_tc_prep_32_kernel(const float* __restrict__ h, const float* __restrict__ gate,
                                                             const float* __restrict__ beta, uint16_t* __restrict__ ti,
                                                             float* __restrict__ te, float4* __restrict__ sc,
                                                             uint16_t* __restrict__ kq, uint16_t* __restrict__ pi,
                                                             int64_t t0, int64_t T) {
    constexpr int HV_T = 32, C_T = 8192, VPK = HV_T / HK;
    constexpr int GTC_KP = tc48::GTC_KP;
    extern __shared__ __align__(16) float gsm[];
    uint16_t* im = reinterpret_cast<uint16_t*>(gsm);
    float* skk = gsm + 4 * GCH * GTC_KP / 2;
    float* sqk = skk + GCH * GTP;
    float* sa = gsm;
    const int qh = blockIdx.y, ch = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t tb = t0 + (int64_t) ch * GCH;
    const int n = (int) min((int64_t) GCH, T - tb);
    const int j = warp % VPK, vh = qh + j * HK, i = lane;
    const bool pv = warp < 2 * VPK && i < n;
    const float b = pv ? beta[(tb + i) * HV_T + vh] : 0.0f;
    float gam = pv ? gate[(tb + i) * HV_T + vh] : 0.0f;
    {
        constexpr int NP = GCH * S / 4 / 256;
        float4 kv[NP], qv[NP];
#pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int p = tid + 256 * m, t = p / (S / 4), r = (p % (S / 4)) * 4;
            kv[m] = t < n ? *reinterpret_cast<const float4*>(h + (tb + t) * C_T + HK * S + qh * S + r) : make_float4(0.f, 0.f, 0.f, 0.f);
            qv[m] = t < n ? *reinterpret_cast<const float4*>(h + (tb + t) * C_T + qh * S + r) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        uint16_t* img = kq + ((size_t) ch * HK + qh) * 4 * GCH * S;
#pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int p = tid + 256 * m, t = p / (S / 4), r = (p % (S / 4)) * 4;
            const int o = t * GTC_KP + r;
            tc48::gtc_split_store4(im + o, im + GCH * GTC_KP + o, kv[m], 256.0f);
            tc48::gtc_split_store4(im + 2 * GCH * GTC_KP + o, im + 3 * GCH * GTC_KP + o, qv[m], 256.0f);
            tc48::gtc_split_store4(img + t * S + r, img + GCH * S + t * S + r, kv[m], 256.0f);
            tc48::gtc_split_store4(img + 2 * GCH * S + t * S + r, img + 3 * GCH * S + t * S + r, qv[m], 256.0f);
        }
    }
    __syncthreads();
    {
        const int pr = warp >> 2, mt = (warp >> 1) & 1, np = warp & 1;
        const uint16_t* ah_ = im + 2 * pr * GCH * GTC_KP + (16 * mt + (lane & 7) + 8 * ((lane >> 3) & 1)) * GTC_KP + 8 * (lane >> 4);
        const uint16_t* bh_ = im + (16 * np + 8 * (lane >> 4) + (lane & 7)) * GTC_KP + 8 * ((lane >> 3) & 1);
        float c[2][4] = {};
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk) {
            uint32_t ah[4], al[4], bh[4], bl[4];
            tc48::gtc_ldsm_x4(ah, ah_ + 16 * kk);
            tc48::gtc_ldsm_x4(al, ah_ + GCH * GTC_KP + 16 * kk);
            tc48::gtc_ldsm_x4(bh, bh_ + 16 * kk);
            tc48::gtc_ldsm_x4(bl, bh_ + GCH * GTC_KP + 16 * kk);
            tc48::gtc_mma3_f16(c[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
            tc48::gtc_mma3_f16(c[1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
        float* g = pr ? sqk : skk;
        const int gid = lane >> 2, tig = lane & 3;
#pragma unroll
        for (int jj = 0; jj < 2; ++jj)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int t = 16 * mt + gid + 8 * (q >> 1), ii = 16 * np + 8 * jj + 2 * tig + (q & 1);
                g[t * GTP + ii] = ii <= t ? c[jj][q] * tc48::gtc_pow2(-16) : 0.0f;
            }
    }
    __syncthreads();
    if (warp >= 2 * VPK) return;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float u = __shfl_up_sync(0xffffffffu, gam, o);
        if (lane >= o) gam += u;
    }
    if (warp >= VPK) {
        uint16_t* Ph = pi + ((int64_t) ch * HV_T + vh) * 2 * GCH * GCH;
        uint16_t* Pl = Ph + GCH * GCH;
#pragma unroll
        for (int t = 0; t < GCH; ++t) {
            const float gt = __shfl_sync(0xffffffffu, gam, t);
            const float p = (i <= t ? expf(gt - gam) * sqk[t * GTP + i] : 0.0f) * 256.0f;
            const __half hi = __float2half_rn(p);
            Ph[t * GCH + i] = __half_as_ushort(hi);
            Pl[t * GCH + i] = __half_as_ushort(__float2half_rn(p - __half2float(hi)));
        }
        const float gL = __shfl_sync(0xffffffffu, gam, GCH - 1);
        sc[((int64_t) ch * HV_T + vh) * GCH + i] = make_float4(b, expf(gam), expf(gL - gam), gam);
        return;
    }
    float* a = sa + j * GCH * GTP;
#pragma unroll
    for (int t = 0; t < GCH; ++t) {
        const float gt = __shfl_sync(0xffffffffu, gam, t), bt = __shfl_sync(0xffffffffu, b, t);
        a[t * GTP + i] = i < t ? bt * expf(gt - gam) * skk[t * GTP + i] : (i == t ? 1.0f : 0.0f);
    }
    __syncwarp();
    float tv[GCH];
    tv[0] = i == 0 ? 1.0f : 0.0f;
#pragma unroll
    for (int t = 1; t < GCH; ++t) {
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < t; ++k) v = fmaf(-a[t * GTP + k], tv[k], v);
        tv[t] = i < t ? v : (i == t ? 1.0f : 0.0f);
    }
    float mt4[4] = {};
#pragma unroll
    for (int t = 0; t < GCH; ++t) mt4[t & 3] = fmaxf(mt4[t & 3], fabsf(tv[t]));
    const int et = tc48::gtc_scale_exp(tc48::gtc_warp_max(fmaxf(fmaxf(mt4[0], mt4[1]), fmaxf(mt4[2], mt4[3]))));
    const float sT = tc48::gtc_pow2(et);
    uint16_t* Th = ti + ((int64_t) ch * HV_T + vh) * 2 * GCH * GCH;
    uint16_t* Tl = Th + GCH * GCH;
#pragma unroll
    for (int t = 0; t < GCH; ++t) {
        const float x = tv[t] * sT;
        const __half hi = __float2half_rn(x);
        Th[t * GCH + i] = __half_as_ushort(hi);
        Tl[t * GCH + i] = __half_as_ushort(__float2half_rn(x - __half2float(hi)));
    }
    if (i == 0) te[(int64_t) ch * HV_T + vh] = tc48::gtc_pow2(-et);
}

template <bool NORM, bool SPLIT = false, int NP = 3, int NTL = 1>
__global__ void __launch_bounds__((tc48::GTC_CW / NTL) * 32, (SPLIT && NTL == 2) ? 2 : 1)
gdn_tc_scan_32_kernel(float* __restrict__ state, const float* __restrict__ h, const uint16_t* __restrict__ tig_,
                      const float* __restrict__ teg, const float4* __restrict__ scg, const uint16_t* __restrict__ kqg,
                      const uint16_t* __restrict__ pig, float* __restrict__ oc_out, int64_t t0, int nch, int64_t T,
                      const float* __restrict__ zg = nullptr, const float* __restrict__ gamma = nullptr, float eps = 0.0f,
                      uint16_t* __restrict__ y16 = nullptr, int64_t ld16 = 0, bool state_bf16 = false) {
    constexpr int HV_T = 32, C_T = 8192;
    constexpr int GTC_KP = tc48::GTC_KP, GTC_VP = tc48::GTC_VP, GTC_VP_HALF = tc48::GTC_VP_HALF;
    constexpr int GTC_PP = tc48::GTC_PP, GTC_CW = tc48::GTC_CW;
    static_assert(!NORM || SPLIT, "gdn_tc_scan_32_kernel: the fused output norm is implemented for the split plan");
    static_assert(!NORM || NTL == 1, "gdn_tc_scan_32_kernel: the fused output norm needs a whole head in a block");
    static_assert(GTC_CW % NTL == 0, "gdn_tc_scan_32_kernel: tiles of whole warps");
    constexpr bool COMPACT = SPLIT && (NTL == 2);
    constexpr int NT = (GTC_CW / NTL) * 32;
    constexpr int NB_KQ = COMPACT ? 1 : 2;
    constexpr int NV = SPLIT ? 1 : 2;
    constexpr int VP = COMPACT ? GTC_VP_HALF : GTC_VP;
    extern __shared__ __align__(16) unsigned char gtc_sm[];
    uint16_t* kh = reinterpret_cast<uint16_t*>(gtc_sm);
    uint16_t* kl = kh + NB_KQ * GCH * GTC_KP;
    uint16_t* qh = kl + NB_KQ * GCH * GTC_KP;
    uint16_t* ql = qh + NB_KQ * GCH * GTC_KP;
    float* sv = reinterpret_cast<float*>(ql + NB_KQ * GCH * GTC_KP);
    uint16_t* th = COMPACT ? qh : reinterpret_cast<uint16_t*>(sv + NV * GCH * VP);
    uint16_t* tl = th + NV * GCH * GTC_PP;
    uint16_t* ph = tl + NV * GCH * GTC_PP;
    uint16_t* pl = ph + NV * GCH * GTC_PP;
    float4* sc = COMPACT ? reinterpret_cast<float4*>(sv + NV * GCH * VP)
                         : reinterpret_cast<float4*>(pl + NV * GCH * GTC_PP);
    float* ste = reinterpret_cast<float*>(sc + NB_KQ * GCH);
    float* rss = COMPACT ? nullptr : (ste + 2);
    const int vh = blockIdx.x / NTL, qhd = vh % HK, cb = (blockIdx.x % NTL) * (S / NTL);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const size_t rs = (size_t) HV_T * S;
    // parts: bit 0 = k hi/lo + scalars (bk); bit 1 = q hi/lo + ste (bk); bit 2 = v (bv); bit 3 = T hi/lo + P hi/lo (bv).
    auto stage = [&](int ch, int b, int parts) {
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        const int bk = COMPACT ? 0 : b;
        const int bv = SPLIT ? 0 : b;
        if (parts & 1) {
            const uint16_t* img = kqg + ((size_t) ch * HK + qhd) * 4 * GCH * S;
#pragma unroll
            for (int m = 0; m < 2 * GCH * S / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * S / 8), t = (pc % (GCH * S / 8)) / (S / 8), r = (pc % (S / 8)) * 8;
                uint16_t* dst = (im ? kl : kh) + (bk * GCH + t) * GTC_KP + r;
                gdn_cp16(reinterpret_cast<float*>(dst), reinterpret_cast<const float*>(img + (im * GCH + t) * S + r));
            }
            if (tid < GCH) gdn_cp16(reinterpret_cast<float*>(sc + bk * GCH + tid), reinterpret_cast<const float*>(scg + ((int64_t) ch * HV_T + vh) * GCH + tid));
        }
        if (parts & 2) {
            const uint16_t* img = kqg + ((size_t) ch * HK + qhd) * 4 * GCH * S + 2 * GCH * S;
#pragma unroll
            for (int m = 0; m < 2 * GCH * S / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * S / 8), t = (pc % (GCH * S / 8)) / (S / 8), r = (pc % (S / 8)) * 8;
                uint16_t* dst = (im ? ql : qh) + (bk * GCH + t) * GTC_KP + r;
                gdn_cp16(reinterpret_cast<float*>(dst), reinterpret_cast<const float*>(img + (im * GCH + t) * S + r));
            }
            if (tid == 0) gdn_cp4(ste + bk, teg + (int64_t) ch * HV_T + vh);
        }
        if (parts & 4) {
#pragma unroll
            for (int m = 0; m < GCH * (S / NTL) / 4 / NT; ++m) {
                const int p = tid + NT * m, t = p / (S / NTL / 4), r = (p % (S / NTL / 4)) * 4;
                float* dst = sv + (bv * GCH + t) * VP + r;
                if (t < n) gdn_cp16(dst, h + (c_t0 + t) * C_T + 2 * HK * S + vh * S + cb + r);
                else *reinterpret_cast<float4*>(dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        if (parts & 8) {
#pragma unroll
            for (int m = 0; m < 2 * GCH * GCH / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * GCH / 8), t = (pc % (GCH * GCH / 8)) / (GCH / 8), i = (pc % (GCH / 8)) * 8;
                const int64_t src = ((((int64_t) ch * HV_T + vh) * 2 + im) * GCH + t) * GCH + i;
                const int dst = (bv * GCH + t) * GTC_PP + i;
                gdn_cp16(reinterpret_cast<float*>((im ? tl : th) + dst), reinterpret_cast<const float*>(tig_ + src));
                gdn_cp16(reinterpret_cast<float*>((im ? pl : ph) + dst), reinterpret_cast<const float*>(pig + src));
            }
        }
        gdn_cp_commit();
    };
    const int c0 = 16 * warp;
    const int ca = cb + c0;
    float s[16][4];
    if (state_bf16) {
        const uint16_t* state16 = reinterpret_cast<const uint16_t*>(state);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint16_t* p = state16 + (size_t) (8 * j + 2 * tig) * rs + (size_t) vh * S + ca + gid;
            s[j][0] = slender::kernels::gdn_bf16_to_f32(p[0]);
            s[j][1] = slender::kernels::gdn_bf16_to_f32(p[rs]);
            s[j][2] = slender::kernels::gdn_bf16_to_f32(p[8]);
            s[j][3] = slender::kernels::gdn_bf16_to_f32(p[rs + 8]);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float* p = state + (size_t) (8 * j + 2 * tig) * rs + (size_t) vh * S + ca + gid;
            s[j][0] = p[0]; s[j][1] = p[rs]; s[j][2] = p[8]; s[j][3] = p[rs + 8];
        }
    }
    stage(0, 0, COMPACT ? (1 | 2 | 4) : (1 | 2 | 4 | 8));
    const float out_scale = rsqrtf((float) S);
    for (int ch = 0; ch < nch; ++ch) {
        const int b = COMPACT ? 0 : (ch & 1);
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        float m8[8] = {};
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) m8[(2 * j + (q >> 1)) & 7] = fmaxf(m8[(2 * j + (q >> 1)) & 7], fabsf(s[j][q]));
        const float m = fmaxf(fmaxf(fmaxf(m8[0], m8[1]), fmaxf(m8[2], m8[3])), fmaxf(fmaxf(m8[4], m8[5]), fmaxf(m8[6], m8[7])));
        const int es = tc48::gtc_scale_exp(tc48::gtc_warp_max(m));
        gdn_cp_wait_all();
        __syncthreads();
        if constexpr (!COMPACT) {
            if (ch + 1 < nch) stage(ch + 1, b ^ 1, SPLIT ? (1 | 2) : (1 | 2 | 4 | 8));
        }
        const uint16_t* bkh = kh + b * GCH * GTC_KP;
        const uint16_t* bkl = kl + b * GCH * GTC_KP;
        const uint16_t* bqh = qh + b * GCH * GTC_KP;
        const uint16_t* bql = ql + b * GCH * GTC_KP;
        const int bv = SPLIT ? 0 : b;
        const uint16_t* bth = th + bv * GCH * GTC_PP;
        const uint16_t* btl = tl + bv * GCH * GTC_PP;
        const uint16_t* bph = ph + bv * GCH * GTC_PP;
        const uint16_t* bpl = pl + bv * GCH * GTC_PP;
        const float* bsv = sv + bv * GCH * VP;
        const float4* bsc = sc + b * GCH;
        float xt[4][4] = {}, qs[4][4] = {};
        tc48::gtc_prod_state<(NP == 1 ? 1 : 3), (NP == 3 ? 3 : 1)>(s, tc48::gtc_pow2(es), bkh, bkl, bqh, bql, xt, qs);
        if constexpr (COMPACT) {
            __syncthreads();
            stage(ch, 0, 8);
        }
        const float eS = tc48::gtc_pow2(-(8 + es));
        float yt[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float4 s0 = tc48::gtc_lds128(bsc + 8 * nt + 2 * tig), s1 = tc48::gtc_lds128(bsc + 8 * nt + 2 * tig + 1);
            const float* v = bsv + (8 * nt + 2 * tig) * VP + c0 + gid;
            const float e0 = s0.y * eS, e1 = s1.y * eS;
            yt[nt][0] = s0.x * fmaf(-e0, xt[nt][0], v[0]);
            yt[nt][1] = s1.x * fmaf(-e1, xt[nt][1], v[VP]);
            yt[nt][2] = s0.x * fmaf(-e0, xt[nt][2], v[8]);
            yt[nt][3] = s1.x * fmaf(-e1, xt[nt][3], v[VP + 8]);
        }
        float my4[4] = {};
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) my4[q] = fmaxf(my4[q], fabsf(yt[nt][q]));
        const int ey = tc48::gtc_scale_exp(tc48::gtc_warp_max(fmaxf(fmaxf(my4[0], my4[1]), fmaxf(my4[2], my4[3]))));
        if constexpr (COMPACT) {
            gdn_cp_wait_all();
            __syncthreads();
        }
        float dt[4][4] = {};
        tc48::gtc_prod_dt<true, (NP == 1 ? 1 : 3)>(yt, tc48::gtc_pow2(ey), bth, btl, dt);
        const float sYT = tc48::gtc_pow2(-ey) * ste[b];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) dt[nt][q] *= sYT;
        float md4[4] = {};
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) md4[q] = fmaxf(md4[q], fabsf(dt[nt][q]));
        const int ed = tc48::gtc_scale_exp(tc48::gtc_warp_max(fmaxf(fmaxf(md4[0], md4[1]), fmaxf(md4[2], md4[3]))));
        const float sD = tc48::gtc_pow2(ed), sO = tc48::gtc_pow2(ed + 8), sOi = tc48::gtc_pow2(-(ed + 8)), eO = tc48::gtc_pow2(ed - es);
        float ot[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float e0 = tc48::gtc_lds128(bsc + 8 * nt + 2 * tig).y * eO, e1 = tc48::gtc_lds128(bsc + 8 * nt + 2 * tig + 1).y * eO;
            ot[nt][0] = qs[nt][0] * e0; ot[nt][1] = qs[nt][1] * e1; ot[nt][2] = qs[nt][2] * e0; ot[nt][3] = qs[nt][3] * e1;
        }
        tc48::gtc_prod_dt<true, (NP == 3 ? 3 : 1)>(dt, sD, bph, bpl, ot);
        float zr[4][4] = {}, gm2[2] = {};
        if constexpr (NORM) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int t = 8 * nt + 2 * tig + (q & 1);
                    if (t < n) zr[nt][q] = zg[(c_t0 + t) * rs + (size_t) vh * S + c0 + gid + 8 * (q >> 1)];
                }
            gm2[0] = gamma[c0 + gid]; gm2[1] = gamma[c0 + gid + 8];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int q = 0; q < 4; ++q) ot[nt][q] = (ot[nt][q] * sOi) * out_scale;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float ps = ot[nt][e] * ot[nt][e] + ot[nt][e + 2] * ot[nt][e + 2];
                    ps += __shfl_xor_sync(0xffffffffu, ps, 4);
                    ps += __shfl_xor_sync(0xffffffffu, ps, 8);
                    ps += __shfl_xor_sync(0xffffffffu, ps, 16);
                    if (gid == 0) rss[warp * GCH + 8 * nt + 2 * tig + e] = ps;
                }
        } else {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int t = 8 * nt + 2 * tig + (q & 1);
                    if (t < n) oc_out[(c_t0 + t) * rs + (size_t) vh * S + ca + gid + 8 * (q >> 1)] = (ot[nt][q] * sOi) * out_scale;
                }
        }
        if constexpr (COMPACT) {
            if (ch + 1 < nch) {
                __syncthreads();
                stage(ch + 1, 0, 2 | 4);
            }
        } else if constexpr (SPLIT) {
            __syncthreads();
            if (ch + 1 < nch) stage(ch + 1, 0, 4 | 8);
        }
        if constexpr (NORM) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int t = 8 * nt + 2 * tig + e;
                    if (t >= n) continue;
                    float ss = 0.0f;
#pragma unroll
                    for (int w = 0; w < GTC_CW; ++w) ss += rss[w * GCH + t];
                    const float rn = rsqrtf(ss / (float) S + eps);
#pragma unroll
                    for (int hc = 0; hc < 2; ++hc) {
                        const int col = c0 + gid + 8 * hc;
                        const float zz = zr[nt][e + 2 * hc];
                        const float v = ot[nt][e + 2 * hc] * rn * gm2[hc] * (1.0f / (1.0f + __expf(-zz)));
                        y16[(c_t0 + t) * ld16 + (size_t) vh * S + col] = __half_as_ushort(__float2half_rn(v));
                    }
                }
        }
        const float sPre = tc48::gtc_lds128(bsc + GCH - 1).y * sO;
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[j][q] *= sPre;
        float dd[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float f0 = tc48::gtc_lds128(bsc + 8 * nt + 2 * tig).z * sD, f1 = tc48::gtc_lds128(bsc + 8 * nt + 2 * tig + 1).z * sD;
            dd[nt][0] = dt[nt][0] * f0; dd[nt][1] = dt[nt][1] * f1; dd[nt][2] = dt[nt][2] * f0; dd[nt][3] = dt[nt][3] * f1;
        }
        tc48::gtc_update_state<(NP == 1 ? 1 : 3)>(s, dd, bkh, bkl);
        if constexpr (COMPACT) {
            if (ch + 1 < nch) {
                __syncthreads();
                stage(ch + 1, 0, 1);
            }
        }
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[j][q] *= sOi;
    }
    if (state_bf16) {
        uint16_t* state16 = reinterpret_cast<uint16_t*>(state);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint16_t* p = state16 + (size_t) (8 * j + 2 * tig) * rs + (size_t) vh * S + ca + gid;
            p[0] = slender::kernels::gdn_f32_to_bf16(s[j][0]);
            p[rs] = slender::kernels::gdn_f32_to_bf16(s[j][1]);
            p[8] = slender::kernels::gdn_f32_to_bf16(s[j][2]);
            p[rs + 8] = slender::kernels::gdn_f32_to_bf16(s[j][3]);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            float* p = state + (size_t) (8 * j + 2 * tig) * rs + (size_t) vh * S + ca + gid;
            p[0] = s[j][0]; p[rs] = s[j][1]; p[8] = s[j][2]; p[rs + 8] = s[j][3];
        }
    }
}

// The scratch, one a device: allocated on first use at its largest (GSB / GCH chunks of T, P and gamma for max HV=48:
// 25.6 MB) and kept (a device runs its prompt on one stream).  A stream-ordered allocation and free per call, even from
// a pool that keeps its memory, cost host time the GPU waited for (a 2K prompt's recurrence took 78 ms against 34 ms
// for gdn_rec_kh_kernel).
float* gdn_chunk_scratch() {
    static float* bufs[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return nullptr; }
    if (bufs[dev] == nullptr) {
        const size_t n = (size_t) (GSB / GCH) * 48 * (2 * GCH * GCH + GCH);
        if (cudaMalloc((void**) &bufs[dev], n * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            bufs[dev] = nullptr;
        }
    }
    return bufs[dev];
}

// The whole recurrence of T tokens in super-blocks of GSB: a prep and a scan launch each, the scratch (T, P and gamma
// of a super-block's chunks) from gdn_chunk_scratch.
// y: the [T][HV][S] output.  An error return means nothing was launched (the caller takes another kernel): the scratch
// could not be had, or the card has fewer than 128 SMs (a second wave of the scan would double it) or too little
// shared memory for it (Turing).
template <int HV_T, int C_T>
cudaError_t gdn_rec_chunked_t(float* state, const float* h, const float* gate, const float* beta, float* y, int64_t T,
                              cudaStream_t s, bool state_bf16 = false) {
    constexpr int VPK = HV_T / HK;
    constexpr size_t scan_smem = kChunkScanSmem_t<VPK>;
    if (T <= 0) return cudaSuccess;
    {   // sm_80+ (cp.async), the scan's 128 blocks one an SM in one wave, and its shared memory (else: another kernel)
        int dev = 0, major = 0, sms = 0, smem = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
            cudaGetLastError();
            return cudaErrorNotSupported;
        }
        static const bool any_sms_env = [] { const char* v = std::getenv("SLENDER_GDN_CHUNKED"); return v != nullptr && std::atoi(v) >= 2; }();
        const GdnProbe* pr = gdn_probe_get();   // tests only: the same as =2, per call
        const bool any_sms = any_sms_env || (pr != nullptr && pr->any_sms);
        if (slender::cc_major_of(major) < 8 || (!any_sms && sms < HK * (S / GDV)) || (size_t) slender::smem_optin_of(smem) < scan_smem)
            return cudaErrorNotSupported;
    }
    float* scratch = gdn_chunk_scratch();
    if (scratch == nullptr) return cudaErrorMemoryAllocation;
    int64_t gsb = GSB;
    if (const GdnProbe* pr = gdn_probe_get())
        if (pr->gsb >= GCH && pr->gsb < GSB) gsb = (pr->gsb / GCH) * GCH;
    const int nb = (int) ((std::min<int64_t>(gsb, T) + GCH - 1) / GCH);
    const size_t tsz = (size_t) nb * HV_T * GCH * GCH;
    float *tm = scratch, *pm = tm + tsz, *gm = pm + tsz;
    {   // once a device
        static bool attrs[64] = {};
        int dev = 0;
        cudaGetDevice(&dev);
        if (dev >= 0 && dev < 64 && !attrs[dev]) {
            cudaFuncSetAttribute(gdn_chunk_prep_kernel<HV_T, C_T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kChunkPrepSmem);
            cudaFuncSetAttribute(gdn_chunk_scan_kernel<HV_T, C_T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) scan_smem);
            attrs[dev] = true;
        }
    }
    for (int64_t t0 = 0; t0 < T; t0 += gsb) {
        const int nch = (int) ((std::min<int64_t>(gsb, T - t0) + GCH - 1) / GCH);
        gdn_chunk_prep_kernel<HV_T, C_T><<<dim3((unsigned) nch, HK), 256, kChunkPrepSmem, s>>>(h, gate, beta, tm, pm, gm, t0, T);
        gdn_chunk_scan_kernel<HV_T, C_T><<<dim3(HK, S / GDV), 128 * VPK, scan_smem, s>>>(state, h, beta, tm, pm, gm, y, t0, nch, T, state_bf16);
    }
    return cudaSuccess;   // launch errors surface at the caller's check; an error above means nothing ran
}
cudaError_t gdn_rec_chunked(float* state, const float* h, const float* gate, const float* beta, float* y, int64_t T,
                            cudaStream_t s, bool state_bf16 = false) {
    if (g_geom.ssm_v_heads == 48 && g_geom.ssm_conv_ch == 10240)
        return gdn_rec_chunked_t<48, 10240>(state, h, gate, beta, y, T, s, state_bf16);
    if (g_geom.ssm_v_heads == 32 && g_geom.ssm_conv_ch == 8192)
        return gdn_rec_chunked_t<32, 8192>(state, h, gate, beta, y, T, s, state_bf16);
    return cudaErrorNotSupported;
}
// SLENDER_GDN_TC=1: gdn_rec_chunked with the scan on the tensor cores (gdn_tc_scan_kernel, gdn_tc.cuh) and the prep
// that also writes its f16 images (gdn_tc_prep_kernel, scratch gdn_tc_scratch), HV blocks of 256 threads in one wave.
// An error return means nothing was launched: the card is below sm_80, has fewer than HV SMs, or too little shared memory.
// value tiles a head for the split tensor-core scan: SLENDER_GDN_TC_TILES=1|2|4 (or the probe's tc_tiles) asks; automatic otherwise
int gdn_tc_tiles() {
    const GdnProbe* pr = gdn_probe_get();
    if (pr != nullptr && pr->tc_tiles > 0) return pr->tc_tiles >= 4 ? 4 : pr->tc_tiles >= 2 ? 2 : 1;
    static const int e = [] { const char* v = std::getenv("SLENDER_GDN_TC_TILES"); return v ? std::atoi(v) : 0; }();
    if (e > 0) return e >= 4 ? 4 : e >= 2 ? 2 : 1;
    // automatic: choose 4 / 2 / 1 tiles based on SM count and value-head count:
    // - sms >= 2*HV: NTL=4 (8c transposed, 4 warps/CTA; split 86 KiB on >=4*HV SMs, compact 40.5 KiB @ 2 CTAs/SM on >=2*HV SMs) on sm_89/sm_120,
    //                or NTL=2 (16c compact) otherwise — halves per-SM state work in 1 wave.
    // - 24 <= sms < HV: NTL=2 (16c compact 44 KiB @ 2 CTAs/SM) breaks the 2-wave tail cliff (e.g. HV=48 on 36-SM 5060 Ti: -6.2%).
    // - HV <= sms < 2*HV: NTL=1 already runs in 1 wave with 1x Q/K/T/g traffic (e.g. HV=32 on 36-SM 5060 Ti: 192 vs 225 ms).
    static int sms_of[64] = {};
    static int cc_of_dev[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 1; }
    if (sms_of[dev] == 0) {
        int n = 0, mj = 0, mn = 0;
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) { cudaGetLastError(); n = 1; }
        if (cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            cc_of_dev[dev] = -1;
        } else {
            cc_of_dev[dev] = slender::cc_major_of(mj) * 10 + slender::cc_minor_of(mn);
        }
        sms_of[dev] = n;
    }
    const int hv = g_geom.ssm_v_heads;
    static const int tiles4_env = [] {
        const char* v = std::getenv("SLENDER_GDN_TC_TILES4");
        return (v == nullptr || v[0] == '\0') ? -1 : (v[0] != '0' ? 1 : 0);
    }();
    const int sms = sms_of[dev];
    const bool tiles4 = tiles4_env >= 0 ? (tiles4_env != 0) : (cc_of_dev[dev] == 120 || cc_of_dev[dev] == 89);
    if (tiles4 && sms >= 2 * hv) return 4;
    // On 36-SM GPUs (sms <= 44) with HV == 32 (hv <= sms <= 44): NTL=1 runs 32 CTAs in 1 clean wave
    // with fused output norm (tcl == 1 -> tcnp != nullptr) and 1x Q/K/T/g traffic, avoiding the 64-CTA
    // 2-wave tail + separate norm kernel. On >44-SM GPUs (e.g. 60-SM RTX 4070 Ti) or when 24 <= sms < hv
    // (e.g. HV=48 on 36-SM RTX 5060 Ti), NTL=2 (2 CTAs/SM) breaks the wave cliff.
    if (sms >= 24 && (sms > 44 || sms < hv)) return 2;
    return 1;
}
int gdn_tc_8c_mode() {
    // -1 = auto, 0 = off (16-col/warp), 1 = force 8c compact, 2 = force 8c split (86 KiB)
    static const int env = [] {
        const char* v = std::getenv("SLENDER_GDN_TC_8C");
        if (v == nullptr || v[0] == '\0') v = std::getenv("SLENDER_GDN_TC_8C");
        return (v == nullptr || v[0] == '\0') ? -1 : std::atoi(v);
    }();
    return env;
}
// the output norm's operands, when the split scan fuses it (see gdn_tc_scan_kernel NORM)
struct GdnTcNorm {
    const float* z;
    const float* gamma;
    float eps;
    uint16_t* y16;
    int64_t ld16;
};
cudaError_t gdn_rec_tc(float* state, const float* h, const float* gate, const float* beta, float* y, int64_t T,
                       cudaStream_t s, bool split = false, int np = 3, const GdnTcNorm* nm = nullptr, int tiles = 1,
                       bool state_bf16 = false) {
    if (T <= 0) return cudaSuccess;
    const bool is48 = (g_geom.ssm_v_heads == 48 && g_geom.ssm_conv_ch == 10240);
    const bool is32 = (g_geom.ssm_v_heads == 32 && g_geom.ssm_conv_ch == 8192);
    if (!is48 && !is32) return cudaErrorNotSupported;
    const int hv = g_geom.ssm_v_heads;
    int dev_sms = 0;
    const int mode_8c = gdn_tc_8c_mode();
    const bool align8 = (reinterpret_cast<uintptr_t>(y) & 7u) == 0;
    bool use_8c4_split = false;
    bool use_8c4_compact = false;
    bool use_8c2_compact = false;
    {
        int dev = 0, major = 0, sms = 0, smem = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
            cudaGetLastError();
            return cudaErrorNotSupported;
        }
        dev_sms = sms;
        const GdnProbe* pr = gdn_probe_get();
        static const bool tc_any_sms_env = [] {
            const char* v = std::getenv("SLENDER_GDN_TC_ANY_SMS");
            if (v == nullptr || v[0] == '\0') v = std::getenv("SLENDER_GDN_TC_ANY_SMS");
            return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
        }();
        const bool any_sms = tc_any_sms_env || (pr != nullptr && pr->any_sms);
        if (split && !nm && np == 3 && align8 && mode_8c != 0) {
            if (tiles == 4) {
                if (mode_8c == 2 || (mode_8c < 0 && dev_sms >= 4 * hv)) use_8c4_split = true;
                else use_8c4_compact = true;
            } else if (tiles == 2 && mode_8c == 1) {
                use_8c2_compact = true;
            }
        }
        const size_t need_smem =
            use_8c4_split ? tc48::kTcScan8cSmemSplit<4>
            : use_8c4_compact ? tc48::kTcScan8cSmemCompact<4>
            : use_8c2_compact ? tc48::kTcScan8cSmemCompact<2>
            : (split ? (tiles == 2 && !nm ? tc48::kTcScanSmemSplit2
                                          : (nm ? tc48::kTcScanSmemSplitNorm : tc48::kTcScanSmemSplit))
                     : tc48::kTcScanSmem<false>);
        if (slender::cc_major_of(major) < 8 || (!any_sms && sms < hv) ||
            (size_t) slender::smem_optin_of(smem) < need_smem)
            return cudaErrorNotSupported;
    }
    if (use_8c4_split || use_8c4_compact || use_8c2_compact) {
        static int bin80_ok[64] = {};   // 0 = unchecked, 1 = ok, -1 = binary lacks sm_80+ code
        int dev = -1;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return cudaErrorNotSupported; }
        if (bin80_ok[dev] == 0) {
            cudaFuncAttributes fa{};
            if (cudaFuncGetAttributes(&fa, tc48::gdn_tc_scan_8c_kernel<4, true, 48, 10240>) == cudaSuccess && fa.binaryVersion >= 80)
                bin80_ok[dev] = 1;
            else { cudaGetLastError(); bin80_ok[dev] = -1; }
        }
        if (bin80_ok[dev] < 0) return cudaErrorNotSupported;
    }
    const tc48::GtcScratch sc = tc48::gdn_tc_scratch();
    if (sc.ti == nullptr) return cudaErrorMemoryAllocation;
    if (is48) {
        {   // once a device
            static bool attrs[3][64] = {};
            const int ai = nm && split ? 2 : (split ? 1 : 0);
            int dev = 0;
            cudaGetDevice(&dev);
            if (dev >= 0 && dev < 64 && !attrs[ai][dev]) {
                if (split) {
                    cudaFuncSetAttribute(tc48::gdn_tc_scan_kernel<false, true, 3, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tc48::kTcScanSmemSplit2);
                    cudaFuncSetAttribute(tc48::gdn_tc_scan_kernel<false, true, 2, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tc48::kTcScanSmemSplit2);
                    cudaFuncSetAttribute(tc48::gdn_tc_scan_kernel<false, true, 1, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tc48::kTcScanSmemSplit2);
                    cudaFuncSetAttribute(tc48::gdn_tc_scan_kernel<false, true, 3, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(tc48::gdn_tc_scan_kernel<false, true, 2, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(tc48::gdn_tc_scan_kernel<false, true, 1, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(tc48::gdn_tc_scan_8c_kernel<4, false, 48, 10240>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tc48::kTcScan8cSmemSplit<4>);
                    cudaFuncSetAttribute(tc48::gdn_tc_scan_8c_kernel<4, true, 48, 10240>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tc48::kTcScan8cSmemCompact<4>);
                    cudaFuncSetAttribute(tc48::gdn_tc_scan_8c_kernel<4, true, 48, 10240>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(tc48::gdn_tc_scan_8c_kernel<2, true, 48, 10240>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tc48::kTcScan8cSmemCompact<2>);
                    cudaFuncSetAttribute(tc48::gdn_tc_scan_8c_kernel<2, true, 48, 10240>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                }
                if (ai == 2) {
                    cudaFuncSetAttribute(tc48::gdn_tc_scan_kernel<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tc48::kTcScanSmemSplitNorm);
                    cudaFuncSetAttribute(tc48::gdn_tc_scan_kernel<true, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tc48::kTcScanSmemSplitNorm);
                    cudaFuncSetAttribute(tc48::gdn_tc_scan_kernel<true, true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tc48::kTcScanSmemSplitNorm);
                } else if (split) {
                    cudaFuncSetAttribute(tc48::gdn_tc_scan_kernel<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tc48::kTcScanSmemSplit);
                    cudaFuncSetAttribute(tc48::gdn_tc_scan_kernel<false, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tc48::kTcScanSmemSplit);
                    cudaFuncSetAttribute(tc48::gdn_tc_scan_kernel<false, true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tc48::kTcScanSmemSplit);
                } else {
                    cudaFuncSetAttribute(tc48::gdn_tc_scan_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tc48::kTcScanSmem<false>);
                }
                attrs[ai][dev] = true;
            }
        }
        for (int64_t t0 = 0; t0 < T; t0 += GSB) {
            const int nch = (int) ((std::min<int64_t>(GSB, T - t0) + GCH - 1) / GCH);
            tc48::gdn_tc_prep_kernel<<<dim3((unsigned) nch, HK), 256, tc48::kTcPrepSmem, s>>>(h, gate, beta, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, t0, T);
            if (use_8c4_split) {
                tc48::gdn_tc_scan_8c_kernel<4, false, 48, 10240><<<48 * 4, (tc48::GTC_CW8 / 4) * 32, tc48::kTcScan8cSmemSplit<4>, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T, state_bf16);
            } else if (use_8c4_compact) {
                tc48::gdn_tc_scan_8c_kernel<4, true, 48, 10240><<<48 * 4, (tc48::GTC_CW8 / 4) * 32, tc48::kTcScan8cSmemCompact<4>, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T, state_bf16);
            } else if (use_8c2_compact) {
                tc48::gdn_tc_scan_8c_kernel<2, true, 48, 10240><<<48 * 2, (tc48::GTC_CW8 / 2) * 32, tc48::kTcScan8cSmemCompact<2>, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T, state_bf16);
            } else if (tiles >= 2 && split && !nm) {
#define SLENDER_TCT48(NPV) tc48::gdn_tc_scan_kernel<false, true, NPV, 2><<<48 * 2, tc48::GTC_CW * 16, tc48::kTcScanSmemSplit2, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T, nullptr, nullptr, 0.0f, nullptr, 0, state_bf16)
                if (np == 2) SLENDER_TCT48(2);
                else if (np == 1) SLENDER_TCT48(1);
                else SLENDER_TCT48(3);
#undef SLENDER_TCT48
            } else if (nm && split) {
#define SLENDER_TCN48(NPV) tc48::gdn_tc_scan_kernel<true, true, NPV><<<48, tc48::GTC_CW * 32, tc48::kTcScanSmemSplitNorm, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T, nm->z, nm->gamma, nm->eps, nm->y16, nm->ld16, state_bf16)
                if (np == 2) SLENDER_TCN48(2);
                else if (np == 1) SLENDER_TCN48(1);
                else SLENDER_TCN48(3);
#undef SLENDER_TCN48
            } else if (split && np == 2)
                tc48::gdn_tc_scan_kernel<false, true, 2><<<48, tc48::GTC_CW * 32, tc48::kTcScanSmemSplit, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T, nullptr, nullptr, 0.0f, nullptr, 0, state_bf16);
            else if (split && np == 1)
                tc48::gdn_tc_scan_kernel<false, true, 1><<<48, tc48::GTC_CW * 32, tc48::kTcScanSmemSplit, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T, nullptr, nullptr, 0.0f, nullptr, 0, state_bf16);
            else if (split)
                tc48::gdn_tc_scan_kernel<false, true><<<48, tc48::GTC_CW * 32, tc48::kTcScanSmemSplit, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T, nullptr, nullptr, 0.0f, nullptr, 0, state_bf16);
            else
                tc48::gdn_tc_scan_kernel<false><<<48, tc48::GTC_CW * 32, tc48::kTcScanSmem<false>, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T, nullptr, nullptr, 0.0f, nullptr, 0, state_bf16);
        }
    } else {
        {   // once a device
            static bool attrs32[3][64] = {};
            const int ai = nm && split ? 2 : (split ? 1 : 0);
            int dev = 0;
            cudaGetDevice(&dev);
            if (dev >= 0 && dev < 64 && !attrs32[ai][dev]) {
                if (split) {
                    cudaFuncSetAttribute(gdn_tc_scan_32_kernel<false, true, 3, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tc48::kTcScanSmemSplit2);
                    cudaFuncSetAttribute(gdn_tc_scan_32_kernel<false, true, 2, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tc48::kTcScanSmemSplit2);
                    cudaFuncSetAttribute(gdn_tc_scan_32_kernel<false, true, 1, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tc48::kTcScanSmemSplit2);
                    cudaFuncSetAttribute(gdn_tc_scan_32_kernel<false, true, 3, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(gdn_tc_scan_32_kernel<false, true, 2, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(gdn_tc_scan_32_kernel<false, true, 1, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(tc48::gdn_tc_scan_8c_kernel<4, false, 32, 8192>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tc48::kTcScan8cSmemSplit<4>);
                    cudaFuncSetAttribute(tc48::gdn_tc_scan_8c_kernel<4, true, 32, 8192>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tc48::kTcScan8cSmemCompact<4>);
                    cudaFuncSetAttribute(tc48::gdn_tc_scan_8c_kernel<4, true, 32, 8192>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(tc48::gdn_tc_scan_8c_kernel<2, true, 32, 8192>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tc48::kTcScan8cSmemCompact<2>);
                    cudaFuncSetAttribute(tc48::gdn_tc_scan_8c_kernel<2, true, 32, 8192>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                }
                if (ai == 2) {
                    cudaFuncSetAttribute(gdn_tc_scan_32_kernel<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tc48::kTcScanSmemSplitNorm);
                    cudaFuncSetAttribute(gdn_tc_scan_32_kernel<true, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tc48::kTcScanSmemSplitNorm);
                    cudaFuncSetAttribute(gdn_tc_scan_32_kernel<true, true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tc48::kTcScanSmemSplitNorm);
                } else if (split) {
                    cudaFuncSetAttribute(gdn_tc_scan_32_kernel<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tc48::kTcScanSmemSplit);
                    cudaFuncSetAttribute(gdn_tc_scan_32_kernel<false, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tc48::kTcScanSmemSplit);
                    cudaFuncSetAttribute(gdn_tc_scan_32_kernel<false, true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tc48::kTcScanSmemSplit);
                } else {
                    cudaFuncSetAttribute(gdn_tc_scan_32_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tc48::kTcScanSmem<false>);
                }
                attrs32[ai][dev] = true;
            }
        }
        for (int64_t t0 = 0; t0 < T; t0 += GSB) {
            const int nch = (int) ((std::min<int64_t>(GSB, T - t0) + GCH - 1) / GCH);
            gdn_tc_prep_32_kernel<<<dim3((unsigned) nch, HK), 256, tc48::kTcPrepSmem, s>>>(h, gate, beta, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, t0, T);
            if (use_8c4_split) {
                tc48::gdn_tc_scan_8c_kernel<4, false, 32, 8192><<<32 * 4, (tc48::GTC_CW8 / 4) * 32, tc48::kTcScan8cSmemSplit<4>, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T, state_bf16);
            } else if (use_8c4_compact) {
                tc48::gdn_tc_scan_8c_kernel<4, true, 32, 8192><<<32 * 4, (tc48::GTC_CW8 / 4) * 32, tc48::kTcScan8cSmemCompact<4>, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T, state_bf16);
            } else if (use_8c2_compact) {
                tc48::gdn_tc_scan_8c_kernel<2, true, 32, 8192><<<32 * 2, (tc48::GTC_CW8 / 2) * 32, tc48::kTcScan8cSmemCompact<2>, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T, state_bf16);
            } else if (tiles >= 2 && split && !nm) {
#define SLENDER_TCT32(NPV) gdn_tc_scan_32_kernel<false, true, NPV, 2><<<32 * 2, tc48::GTC_CW * 16, tc48::kTcScanSmemSplit2, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T, nullptr, nullptr, 0.0f, nullptr, 0, state_bf16)
                if (np == 2) SLENDER_TCT32(2);
                else if (np == 1) SLENDER_TCT32(1);
                else SLENDER_TCT32(3);
#undef SLENDER_TCT32
            } else if (nm && split) {
#define SLENDER_TCN32(NPV) gdn_tc_scan_32_kernel<true, true, NPV><<<32, tc48::GTC_CW * 32, tc48::kTcScanSmemSplitNorm, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T, nm->z, nm->gamma, nm->eps, nm->y16, nm->ld16, state_bf16)
                if (np == 2) SLENDER_TCN32(2);
                else if (np == 1) SLENDER_TCN32(1);
                else SLENDER_TCN32(3);
#undef SLENDER_TCN32
            } else if (split && np == 2)
                gdn_tc_scan_32_kernel<false, true, 2><<<32, tc48::GTC_CW * 32, tc48::kTcScanSmemSplit, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T, nullptr, nullptr, 0.0f, nullptr, 0, state_bf16);
            else if (split && np == 1)
                gdn_tc_scan_32_kernel<false, true, 1><<<32, tc48::GTC_CW * 32, tc48::kTcScanSmemSplit, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T, nullptr, nullptr, 0.0f, nullptr, 0, state_bf16);
            else if (split)
                gdn_tc_scan_32_kernel<false, true><<<32, tc48::GTC_CW * 32, tc48::kTcScanSmemSplit, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T, nullptr, nullptr, 0.0f, nullptr, 0, state_bf16);
            else
                gdn_tc_scan_32_kernel<false><<<32, tc48::GTC_CW * 32, tc48::kTcScanSmem<false>, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T, nullptr, nullptr, 0.0f, nullptr, 0, state_bf16);
        }
    }
    return cudaSuccess;
}
// Why gdn_rec_chunked (tc false) or gdn_rec_tc (tc true) launched nothing, in words: the same tests asked again.  Only
// the gdn_probe.hpp `reason` uses it (a test says what it timed); the dispatch itself never calls it.
const char* gdn_chunk_why(bool tc, cudaError_t e, bool any_sms, bool split = false) {
    static thread_local char buf[200];
    if (e == cudaErrorMemoryAllocation) return "scratch allocation failed";
    int dev = 0, major = 0, sms = 0, smem = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
        cudaGetLastError();
        return "device attributes unavailable";
    }
    const int cc = slender::cc_major_of(major);
    const size_t chunk_smem = (g_geom.ssm_v_heads == 32) ? kChunkScanSmem_t<2> : kChunkScanSmem_t<3>;
    const size_t need = tc ? (split ? tc48::kTcScanSmemSplit : (size_t) tc48::kTcScanSmem<false>) : chunk_smem;
    const int sm_need = tc ? g_geom.ssm_v_heads : HK * (S / GDV);
    if (cc < 8) std::snprintf(buf, sizeof buf, "compute capability %d < 8 (cp.async)", cc);
    else if (!tc && !any_sms && sms < sm_need)
        std::snprintf(buf, sizeof buf, "%d SMs < %d: the scan would run in several waves (SLENDER_GDN_CHUNKED=2 bypasses)", sms, sm_need);
    else if (tc && !any_sms && sms < sm_need) std::snprintf(buf, sizeof buf, "%d SMs < %d (one block per value head)", sms, sm_need);
    else if ((size_t) slender::smem_optin_of(smem) < need)
        std::snprintf(buf, sizeof buf, "shared memory per block %d B < %zu B needed", slender::smem_optin_of(smem), need);
    else std::snprintf(buf, sizeof buf, "not supported (%s)", cudaGetErrorString(e));
    return buf;
}
#endif
#if defined(__HIPCC__)   // the Aurora (gfx11) recurrence kernels: AMD builds only
// 1-cycle RDNA2/3/4 DPP xor-shuffle (0 ds_bpermute on gfx103x/11xx/12xx; wave shuffle fallback on gfx906).
template <int O>
__device__ __forceinline__ float gdn_dpp_xor_f32(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(SLENDER_HIP_GFX906) && \
    (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
     defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
    int bits = __float_as_int(v);
    asm volatile("" : "+v"(bits));
    int out = bits;
    if constexpr (O == 1) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x0b1, 0xf, 0xf, true);
    } else if constexpr (O == 2) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x04e, 0xf, 0xf, true);
    } else if constexpr (O == 4) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x164, 0xf, 0xf, true);
    } else if constexpr (O == 8) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x168, 0xf, 0xf, true);
    } else if constexpr (O == 16) {
        out = __builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xfedcba98u, false, false);
    }
    asm volatile("" : "+v"(out));
    return __int_as_float(out);
#else
    return __shfl_xor_sync(0xffffffffu, v, O);
#endif
}

// Exact bit-identical 4-group sum ((a0 + a1) + a2) + a3 across g = lane >> 3 in {0, 1, 2, 3}
// using 3 register-file DPP/permlanex16 ops instead of 4 slow LDS ds_bpermute instructions.
__device__ __forceinline__ float gdn_quad_sum_exact(float v, int g, int src0) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(SLENDER_HIP_GFX906) && \
    (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
     defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
    (void) src0;
    const float vx8 = gdn_dpp_xor_f32<8>(v);
    const float vx16 = gdn_dpp_xor_f32<16>(v);
    const float vx24 = gdn_dpp_xor_f32<16>(vx8);
    const float a0 = (g == 0) ? v : (g == 1) ? vx8 : (g == 2) ? vx16 : vx24;
    const float a1 = (g == 0) ? vx8 : (g == 1) ? v : (g == 2) ? vx24 : vx16;
    const float a2 = (g == 0) ? vx16 : (g == 1) ? vx24 : (g == 2) ? v : vx8;
    const float a3 = (g == 0) ? vx24 : (g == 1) ? vx16 : (g == 2) ? vx8 : v;
    return ((a0 + a1) + a2) + a3;
#else
    (void) g;
    const float p0 = __shfl_sync(0xffffffffu, v, src0), p1 = __shfl_sync(0xffffffffu, v, src0 + 8),
                p2 = __shfl_sync(0xffffffffu, v, src0 + 16), p3 = __shfl_sync(0xffffffffu, v, src0 + 24);
    return p0 + p1 + p2 + p3;
#endif
}

// Same exact sum ((a0 + a1) + a2) + a3 when only lane group g == 0 consumes the result (zero selects).
__device__ __forceinline__ float gdn_quad_sum_g0_exact(float v, int src0) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(SLENDER_HIP_GFX906) && \
    (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
     defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
    (void) src0;
    const float vx8 = gdn_dpp_xor_f32<8>(v);
    const float vx16 = gdn_dpp_xor_f32<16>(v);
    const float vx24 = gdn_dpp_xor_f32<16>(vx8);
    return ((v + vx8) + vx16) + vx24;
#else
    const float p0 = __shfl_sync(0xffffffffu, v, src0), p1 = __shfl_sync(0xffffffffu, v, src0 + 8),
                p2 = __shfl_sync(0xffffffffu, v, src0 + 16), p3 = __shfl_sync(0xffffffffu, v, src0 + 24);
    return p0 + p1 + p2 + p3;
#endif
}
// Aurora (S23): the recurrence with the column-split grid of gdn_rec_cols_pipe_kernel (four 32-column blocks per value
// head) but FOUR LANES per column, lane g holding the column's state rows 32g .. 32g + 31 in registers - exactly the
// row group the old kernel's thread (col, rg = g) held - so a token needs no __syncthreads: the four kv / o partials
// meet through wave shuffles and are added in the old order red[0] + red[1] + red[2] + red[3] (the same bits;
// tests/hip/gdn_rec_head.cpp).  The q/k rows, v, gate and beta are staged in LDS HT tokens at a time, the next chunk
// loaded into registers while this one computes, and a token's k and q rows are read into registers before its
// products (one LDS latency per token, not one per load).  The old kernels took ~4 barriers per token and ~3.5 us
// per token and layer on the Radeon 8060S; the output norm runs after it in gdn_out_norm_warp_kernel.
// SLENDER_GDN_HEAD=0: the old kernels.
constexpr int HT = 4;                           // tokens per staged chunk (LDS ~10 KB: all 192 blocks resident)
constexpr int QCB = 32;                         // columns per block
constexpr int QTH = QCB * 4;                    // threads per block: 4 lanes per column
constexpr int QRS = 36;                         // staged row-group stride (32 rows + 4 pad: the 4 groups' reads
                                                // land in different LDS banks)
constexpr int QPF = HT * 2 * S / 4 / QTH;       // float4 of q/k each thread prefetches per chunk (2)
template <int HV_T, int C_T>
__global__ void __launch_bounds__(QTH) gdn_rec_quad_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                           const float* __restrict__ gate, const float* __restrict__ beta,
                                                           float* __restrict__ oc_out, int64_t T,
                                                           bool state_bf16 = false) {
    __shared__ __align__(16) float sqk[2][HT][2][4 * QRS];   // [buffer][token][q | k][group][row (padded)]
    __shared__ float sgb[2][2][HT];                         // [buffer][gate | beta][token]
    __shared__ float sv[2][HT][QCB];                        // [buffer][token][column] v
    const int head = blockIdx.x / (S / QCB), cb = blockIdx.x % (S / QCB);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int g = lane >> 3, cl = wave * 8 + (lane & 7), col = cb * QCB + cl;   // row group, column in block / head
    const int qh = head % HK;
    float s[32];
    {
        const size_t base_idx = ((size_t) (g * 32) * HV_T + head) * S + col;
#pragma unroll
        for (int r = 0; r < 32; ++r) s[r] = pf_state_load(state, base_idx + (size_t) r * HV_T * S, state_bf16);
    }
    float4 pf[QPF];
    float pv[HT], pgb = 0.0f;
    // chunk c's inputs into registers: q/k (float4 i of the chunk's [token][q|k][S/4] block), the column's v (lanes of
    // group 0) and gate (threads 0..HT-1) / beta (HT..2HT-1) of token `tid % HT`
    auto fetch = [&](int64_t c) {
        const int64_t t0 = c * HT;
#pragma unroll
        for (int u = 0; u < QPF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int64_t t = t0 + tt;
            pf[u] = t < T ? *reinterpret_cast<const float4*>(h + t * C_T + part * HK * S + qh * S + r4 * 4)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) {
                const int64_t t = t0 + tt;
                pv[tt] = t < T ? h[t * C_T + 2 * HK * S + head * S + col] : 0.0f;
            }
        }
        if (tid < 2 * HT) {
            const int64_t t = t0 + (tid % HT);
            pgb = t < T ? (tid < HT ? gate : beta)[t * HV_T + head] : 0.0f;
        }
    };
    const float rs_s = rsqrtf((float) S);
    const int src0 = lane & 7;                       // lane of group 0 for this column; group j is src0 + 8 j
    const int64_t nch = (T + HT - 1) / HT;
    if (nch > 0) fetch(0);
    for (int64_t c = 0; c < nch; ++c) {
        const int b = (int) (c & 1);
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) sv[b][tt][cl] = pv[tt];
        }
#pragma unroll
        for (int u = 0; u < QPF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int row = r4 * 4;
            *reinterpret_cast<float4*>(&sqk[b][tt][part][(row >> 5) * QRS + (row & 31)]) = pf[u];
        }
        if (tid < 2 * HT) sgb[b][tid / HT][tid % HT] = pgb;
        __syncthreads();                               // chunk c staged (buffer b was last read two chunks ago)
        if (c + 1 < nch) fetch(c + 1);
        const int64_t t0 = c * HT;
        const int nt = (int) (T - t0 < HT ? T - t0 : HT);
        for (int tt = 0; tt < nt; ++tt) {
            float k[32], q[32];
            {
                const float4* k4 = reinterpret_cast<const float4*>(&sqk[b][tt][1][g * QRS]);
                const float4* q4 = reinterpret_cast<const float4*>(&sqk[b][tt][0][g * QRS]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 kk = k4[j], qq = q4[j];
                    k[4 * j] = kk.x; k[4 * j + 1] = kk.y; k[4 * j + 2] = kk.z; k[4 * j + 3] = kk.w;
                    q[4 * j] = qq.x; q[4 * j + 1] = qq.y; q[4 * j + 2] = qq.z; q[4 * j + 3] = qq.w;
                }
            }
            const float g_exp = __expf(sgb[b][0][tt]);
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) kv = fmaf(s[r], k[r], kv);
            const float kv_col = gdn_quad_sum_exact(kv, g, src0);
            const float cvt = sv[b][tt][cl], cbt = sgb[b][1][tt];
            const float delta = (cvt - g_exp * kv_col) * cbt;
            float o = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                s[r] = fmaf(g_exp, s[r], k[r] * delta);
                o = fmaf(s[r], q[r], o);
            }
            const float o_sum = gdn_quad_sum_g0_exact(o, src0);
            if (g == 0) oc_out[(t0 + tt) * HV_T * S + head * S + col] = o_sum * rs_s;
        }
    }
    {
        const size_t base_idx = ((size_t) (g * 32) * HV_T + head) * S + col;
#pragma unroll
        for (int r = 0; r < 32; ++r) pf_state_store(state, base_idx + (size_t) r * HV_T * S, s[r], state_bf16);
    }
}
// Aurora (S23, opt-in SLENDER_GDN_PP=1): gdn_rec_quad_kernel with the same arithmetic in the same order, two changes in
// how it is compiled.  (1) The VGPR count: the 32 state-row addresses of the first loads were kept live across the
// whole walk to be reused by the final stores (64 VGPRs, 196 in all = 7 waves a SIMD for the 192 blocks of 4 waves
// that need 9.6): the stores' lane offset goes through an asm so the addresses are made again, 133 VGPRs, all blocks
// resident.  (2) A full chunk's four tokens run with the state alternating between two register sets (the update
// writes the other set), so the compiler emits no 32 register copies after the update.
template <int HV_T, int C_T>
__global__ void __launch_bounds__(QTH) gdn_rec_quad_pp_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                           const float* __restrict__ gate, const float* __restrict__ beta,
                                                           float* __restrict__ oc_out, int64_t T,
                                                           bool state_bf16 = false) {
    __shared__ __align__(16) float sqk[2][HT][2][4 * QRS];   // [buffer][token][q | k][group][row (padded)]
    __shared__ float sgb[2][2][HT];                         // [buffer][gate | beta][token]
    __shared__ float sv[2][HT][QCB];                        // [buffer][token][column] v
    const int head = blockIdx.x / (S / QCB), cb = blockIdx.x % (S / QCB);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int g = lane >> 3, cl = wave * 8 + (lane & 7), col = cb * QCB + cl;   // row group, column in block / head
    const int qh = head % HK;
    float s[32];
    {
        const size_t head_off = (size_t) head * S;
        const uint32_t voff = (uint32_t) ((g * 32) * HV_T * S + col);
#pragma unroll
        for (int r = 0; r < 32; ++r) s[r] = pf_state_load(state, head_off + (size_t) r * HV_T * S + voff, state_bf16);
    }
    float4 pf[QPF];
    float pv[HT], pgb = 0.0f;
    // chunk c's inputs into registers: q/k (float4 i of the chunk's [token][q|k][S/4] block), the column's v (lanes of
    // group 0) and gate (threads 0..HT-1) / beta (HT..2HT-1) of token `tid % HT`
    auto fetch = [&](int64_t c) {
        const int64_t t0 = c * HT;
#pragma unroll
        for (int u = 0; u < QPF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int64_t t = t0 + tt;
            pf[u] = t < T ? *reinterpret_cast<const float4*>(h + t * C_T + part * HK * S + qh * S + r4 * 4)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) {
                const int64_t t = t0 + tt;
                pv[tt] = t < T ? h[t * C_T + 2 * HK * S + head * S + col] : 0.0f;
            }
        }
        if (tid < 2 * HT) {
            const int64_t t = t0 + (tid % HT);
            pgb = t < T ? (tid < HT ? gate : beta)[t * HV_T + head] : 0.0f;
        }
    };
    const float rs_s = rsqrtf((float) S);
    const int src0 = lane & 7;                       // lane of group 0 for this column; group j is src0 + 8 j
    const int64_t nch = (T + HT - 1) / HT;
    if (nch > 0) fetch(0);
    for (int64_t c = 0; c < nch; ++c) {
        const int b = (int) (c & 1);
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) sv[b][tt][cl] = pv[tt];
        }
#pragma unroll
        for (int u = 0; u < QPF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int row = r4 * 4;
            *reinterpret_cast<float4*>(&sqk[b][tt][part][(row >> 5) * QRS + (row & 31)]) = pf[u];
        }
        if (tid < 2 * HT) sgb[b][tid / HT][tid % HT] = pgb;
        __syncthreads();                               // chunk c staged (buffer b was last read two chunks ago)
        if (c + 1 < nch) fetch(c + 1);
        const int64_t t0 = c * HT;
        const int nt = (int) (T - t0 < HT ? T - t0 : HT);
        auto token = [&](int tt, float (&sin)[32], float (&sout)[32]) {
            float k[32], q[32];
            {
                const float4* k4 = reinterpret_cast<const float4*>(&sqk[b][tt][1][g * QRS]);
                const float4* q4 = reinterpret_cast<const float4*>(&sqk[b][tt][0][g * QRS]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 kk = k4[j], qq = q4[j];
                    k[4 * j] = kk.x; k[4 * j + 1] = kk.y; k[4 * j + 2] = kk.z; k[4 * j + 3] = kk.w;
                    q[4 * j] = qq.x; q[4 * j + 1] = qq.y; q[4 * j + 2] = qq.z; q[4 * j + 3] = qq.w;
                }
            }
            const float g_exp = __expf(sgb[b][0][tt]);
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) kv = fmaf(sin[r], k[r], kv);
            const float kv_col = gdn_quad_sum_exact(kv, g, src0);
            const float cvt = sv[b][tt][cl], cbt = sgb[b][1][tt];
            const float delta = (cvt - g_exp * kv_col) * cbt;
            float o = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                sout[r] = fmaf(g_exp, sin[r], k[r] * delta);
                o = fmaf(sout[r], q[r], o);
            }
            const float o_sum = gdn_quad_sum_g0_exact(o, src0);
            if (g == 0) oc_out[(t0 + tt) * HV_T * S + head * S + col] = o_sum * rs_s;
        };
        if (nt == HT) {   // the state alternates between two register sets: no copy after the update
            float s2[32];
            token(0, s, s2);
            token(1, s2, s);
            token(2, s, s2);
            token(3, s2, s);
        } else {
            for (int tt = 0; tt < nt; ++tt) {
                float s2[32];
                token(tt, s, s2);
#pragma unroll
                for (int r = 0; r < 32; ++r) s[r] = s2[r];
            }
        }
    }
    {
        const size_t head_off = (size_t) head * S;
        uint32_t voff = (uint32_t) ((g * 32) * HV_T * S + col);
        asm volatile("" : "+v"(voff));   // (so the loads' 32 addresses are not kept alive across the whole loop)
#pragma unroll
        for (int r = 0; r < 32; ++r) pf_state_store(state, head_off + (size_t) r * HV_T * S + voff, s[r], state_bf16);
    }
}

// Aurora (S23, opt-in SLENDER_GDN_PP=2): gdn_rec_quad_kernel with two columns per lane (a wave: 4 row groups x 8 lanes x
// 2 columns = 16 columns; a block of 4 waves 64 columns, 96 blocks).  A lane's two columns share the k / q rows it
// reads from shared memory (half the LDS reads and shuffles per column, the kernel's limit) and give each wave two
// independent dependency chains; the 384 waves fit in one round at 230 VGPRs.  Per column the same arithmetic in
// the same order (the same bits as gdn_rec_quad_kernel).  The store of the state goes through an asm for the reason
// given at gdn_rec_quad_pp_kernel.

// ---- C2: two columns per lane (a wave: 4 row groups x 8 lanes x 2 columns = 16 columns; a block of 4 waves 64
// columns).  A lane's two columns share the k / q rows it reads from LDS (half the LDS reads and shuffles per column
// and two independent dependency chains in each wave).  Per column the same arithmetic in the same order.
constexpr int C2CB = 64;                          // columns per block
constexpr int C2PF = HT * 2 * S / 4 / QTH;        // float4 of q/k each thread prefetches per chunk (2)
template <int HV_T, int C_T>
__global__ void __launch_bounds__(QTH) gdn_rec_quad2c_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                             const float* __restrict__ gate, const float* __restrict__ beta,
                                                             float* __restrict__ oc_out, int64_t T,
                                                             bool state_bf16 = false) {
    __shared__ __align__(16) float sqk[2][HT][2][4 * QRS];
    __shared__ float sgb[2][2][HT];
    __shared__ float sv[2][HT][C2CB];
    const int head = blockIdx.x / (S / C2CB), cb = blockIdx.x % (S / C2CB);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int g = lane >> 3, cl0 = wave * 16 + (lane & 7), cl1 = cl0 + 8;   // the lane's two columns in the block
    const int col0 = cb * C2CB + cl0, col1 = cb * C2CB + cl1;
    const int qh = head % HK;
    float s0[32], s1[32];
    {
        const size_t head_off = (size_t) head * S;
        const uint32_t voff = (uint32_t) ((g * 32) * HV_T * S);
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            s0[r] = pf_state_load(state, head_off + (size_t) r * HV_T * S + voff + col0, state_bf16);
            s1[r] = pf_state_load(state, head_off + (size_t) r * HV_T * S + voff + col1, state_bf16);
        }
    }
    float4 pf[C2PF];
    float pv[2][HT], pgb = 0.0f;
    auto fetch = [&](int64_t c) {
        const int64_t t0 = c * HT;
#pragma unroll
        for (int u = 0; u < C2PF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int64_t t = t0 + tt;
            pf[u] = t < T ? *reinterpret_cast<const float4*>(h + t * C_T + part * HK * S + qh * S + r4 * 4)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) {
                const int64_t t = t0 + tt;
                pv[0][tt] = t < T ? h[t * C_T + 2 * HK * S + head * S + col0] : 0.0f;
                pv[1][tt] = t < T ? h[t * C_T + 2 * HK * S + head * S + col1] : 0.0f;
            }
        }
        if (tid < 2 * HT) {
            const int64_t t = t0 + (tid % HT);
            pgb = t < T ? (tid < HT ? gate : beta)[t * HV_T + head] : 0.0f;
        }
    };
    const float rs_s = rsqrtf((float) S);
    const int src0 = lane & 7;
    const int64_t nch = (T + HT - 1) / HT;
    if (nch > 0) fetch(0);
    for (int64_t c = 0; c < nch; ++c) {
        const int b = (int) (c & 1);
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) { sv[b][tt][cl0] = pv[0][tt]; sv[b][tt][cl1] = pv[1][tt]; }
        }
#pragma unroll
        for (int u = 0; u < C2PF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int row = r4 * 4;
            *reinterpret_cast<float4*>(&sqk[b][tt][part][(row >> 5) * QRS + (row & 31)]) = pf[u];
        }
        if (tid < 2 * HT) sgb[b][tid / HT][tid % HT] = pgb;
        __syncthreads();
        if (c + 1 < nch) fetch(c + 1);
        const int64_t t0 = c * HT;
        const int nt = (int) (T - t0 < HT ? T - t0 : HT);
        for (int tt = 0; tt < nt; ++tt) {
            float k[32], q[32];
            {
                const float4* k4 = reinterpret_cast<const float4*>(&sqk[b][tt][1][g * QRS]);
                const float4* q4 = reinterpret_cast<const float4*>(&sqk[b][tt][0][g * QRS]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 kk = k4[j], qq = q4[j];
                    k[4 * j] = kk.x; k[4 * j + 1] = kk.y; k[4 * j + 2] = kk.z; k[4 * j + 3] = kk.w;
                    q[4 * j] = qq.x; q[4 * j + 1] = qq.y; q[4 * j + 2] = qq.z; q[4 * j + 3] = qq.w;
                }
            }
            const float g_exp = __expf(sgb[b][0][tt]);
            float kv0 = 0.0f, kv1 = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) { kv0 = fmaf(s0[r], k[r], kv0); kv1 = fmaf(s1[r], k[r], kv1); }
            const float kvc0 = gdn_quad_sum_exact(kv0, g, src0);
            const float kvc1 = gdn_quad_sum_exact(kv1, g, src0);
            const float cbt = sgb[b][1][tt];
            const float d0 = (sv[b][tt][cl0] - g_exp * kvc0) * cbt, d1 = (sv[b][tt][cl1] - g_exp * kvc1) * cbt;
            float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                s0[r] = fmaf(g_exp, s0[r], k[r] * d0);
                s1[r] = fmaf(g_exp, s1[r], k[r] * d1);
                o0 = fmaf(s0[r], q[r], o0);
                o1 = fmaf(s1[r], q[r], o1);
            }
            const float os0 = gdn_quad_sum_g0_exact(o0, src0);
            const float os1 = gdn_quad_sum_g0_exact(o1, src0);
            if (g == 0) {
                oc_out[(t0 + tt) * HV_T * S + head * S + col0] = os0 * rs_s;
                oc_out[(t0 + tt) * HV_T * S + head * S + col1] = os1 * rs_s;
            }
        }
    }
    {
        const size_t head_off = (size_t) head * S;
        uint32_t voff = (uint32_t) ((g * 32) * HV_T * S);
        asm volatile("" : "+v"(voff));
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            pf_state_store(state, head_off + (size_t) r * HV_T * S + voff + col0, s0[r], state_bf16);
            pf_state_store(state, head_off + (size_t) r * HV_T * S + voff + col1, s1[r], state_bf16);
        }
    }
}

// gdn_out_norm_kernel's body over a grid-stride walk of the (token, head) rows: the old kernel launched a 128-thread
// block per row (T * HV blocks; ~45 GB/s on the 8060S).  The same code per row (the same compiled arithmetic: a wave
// per row with four values per lane rounded differently in its first xor step).
template <bool WY, int HV_T>
__global__ void __launch_bounds__(S) gdn_out_norm_loop_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                              float eps, float* __restrict__ y, uint16_t* __restrict__ y16,
                                                              int64_t rows, int64_t ld16) {
    __shared__ float wsum[4];
    const int col = threadIdx.x;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const size_t at = (size_t) row * S + col;
        const float oc = y[at];
        // (warp_sum as the compiler built it: the first xor step adds the partner's rounded square to an unrounded own
        // one, an fma; spelled out so neither instance's contraction can differ; 1-cycle RDNA DPP preserves exact bits)
        float sp = __fmaf_rn(oc, oc, gdn_dpp_xor_f32<16>(__fmul_rn(oc, oc)));
        sp = __fadd_rn(sp, gdn_dpp_xor_f32<8>(sp));
        sp = __fadd_rn(sp, gdn_dpp_xor_f32<4>(sp));
        sp = __fadd_rn(sp, gdn_dpp_xor_f32<2>(sp));
        sp = __fadd_rn(sp, gdn_dpp_xor_f32<1>(sp));
        __syncthreads();                               // the previous row's sums are read
        if ((col & 31) == 0) wsum[col >> 5] = sp;
        __syncthreads();
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float bp = oc * rsqrtf(ss / (float) S + eps) * gamma[col], sg = sigm(z[at]);
        const size_t o16 = (size_t) (row / HV_T) * ld16 + (size_t) (row % HV_T) * S + col;
        if constexpr (WY) {
            const float v = bp * sg;
            y[at] = v;
            y16[o16] = hf(v);
        } else {
            // SLENDER_GDN_NOY=1: nothing reads the FP32 result (403 MB per 16K chunk).  The FP16 value is what the
            // compiler makes of hf(v) next to the store: v_fma_mixlo_f16, the product rounded to FP16 once
            unsigned r;
            asm("v_fma_mixlo_f16 %0, %1, %2, 0" : "=v"(r) : "v"(sg), "v"(bp));
            y16[o16] = (uint16_t) r;
        }
    }
}
// SLENDER_GDN_CHUNKED=1 on the gfx11 matrix cores: the recurrence in chunks of 16 tokens (the WY form of the CUDA
// chunked path above), FP16 operands and FP32 accumulation, the output norm fused.  Per value head, gamma_t the
// gate's sum from the chunk's start to t (inclusive; the code's sg) and S0 the state before the chunk:
//   A[t][i] = beta_t exp(gamma_t - gamma_i) k_t.k_i (i < t),  T = (I + A)^-1,  P[t][i] = exp(gamma_t - gamma_i) q_t.k_i (i <= t),
//   Y = beta (V - exp(gamma) K S0),  D = T Y,  o = exp(gamma) Q S0 + P D,
//   S = exp(gamma_last) S0 + K^T (exp(gamma_last - gamma) D).
// gdn_wmma_prep_kernel computes T and P of every chunk at once (they do not depend on the state); gdn_wmma_scan_kernel
// walks the chunks, a block per value head and a wave per 16 value columns, the state in the waves' WMMA accumulators
// (FP32), each product a 16 x 16 x 16 WMMA: k, q, T, P, D and the state as an operand are rounded to FP16 (relative
// 2^-11), so the output differs from the FP32 kernels by more than their rounding (tests/hip/gdn_chunked.cpp holds it
// to the bounds of its Error::ok).  The norm and the z gate run in the scan.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define SLENDER_GDN_WMMA 1   // device pass with the gfx11 WMMA intrinsic (the list of gfx_arch_is_gfx11_wmma)
#endif
constexpr int GW_CK = 16;          // tokens per chunk (a WMMA tile)
constexpr int GW_NW = S / 16;      // the scan's waves per block: one per 16 value columns
constexpr int GW_KP = S + 8;       // the scan's padded FP16 k / q rows
constexpr int GW_AHEAD = 3;        // the scan warms the cache this many chunks ahead
constexpr int64_t kGdnWmmaMin = 64;   // SLENDER_GDN_CHUNKED=1 takes prompt chunks of this many tokens and more
// gfx12: the chunked kernels are faster than the sequential ones at every call length from 64 tokens up (1.7x to 2.5x on the
// layer), but the prompt-speed gain depends on the prompt: IQ3_S on an R9700, +3.9% at 4K, +5.0% at 8K (median of 7 pairs: borderline), +6.9% at 16K, +10.1% at
// 32K.  It first started at 12000 tokens for the old +5% bar; the owner then chose every gain (2026-10-30), and the final gate
// with the start at 64 measured +1.7% to +3.2% at 1-3K, +3.5% at 4K, +4.7% at 16K, +6.1% at 32K (20 pairs), KL 0.0025 mean /
// 0.0381 max, 55 of 61 tasks, a 30-minute soak clean.  So gfx12 takes it from the same 64 tokens as gfx11.
constexpr int64_t kGdnW12MinT = kGdnWmmaMin;
typedef _Float16 gw_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 gw_h8 __attribute__((ext_vector_type(8)));
typedef _Float16 gw_h2 __attribute__((ext_vector_type(2)));
typedef float gw_f8 __attribute__((ext_vector_type(8)));
typedef float gw_f4 __attribute__((ext_vector_type(4)));   // (HIP's float4 copies through memcpy, which kept a staged
                                                           // copy in scratch: a store that waits for the load)
__device__ __forceinline__ gw_f8 gw_mma(gw_h16 a, gw_h16 b, gw_f8 c) {
#if defined(SLENDER_GDN_WMMA)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b; (void) c;
    __builtin_trap();   // not a gfx11 device pass: the runtime gate never launches it
#endif
}
// An accumulator tile (lane l: rows 2v + (l >> 4) for v = 0..7, column l & 15) as a B operand (lane l: column l & 15,
// rows 0..15, both halves of the wave alike): pairs of rows rounded to FP16 and packed, the other half's pairs fetched
// across (permlanex16), then interleaved by a byte permute whose selector depends on the lane's half (gw_sel).
struct GwSel { unsigned even, odd; };
__device__ __forceinline__ GwSel gw_sel(int hi) { return hi ? GwSel{0x01000504u, 0x03020706u} : GwSel{0x05040100u, 0x07060302u}; }
__device__ __forceinline__ gw_h16 gw_acc_to_b(gw_f8 x, GwSel ps) {
    unsigned wd[8];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const gw_h2 p = {(_Float16) x[2 * m], (_Float16) x[2 * m + 1]};
        const unsigned own = __builtin_bit_cast(unsigned, p);
#if defined(SLENDER_GDN_WMMA)
        const unsigned other = __builtin_amdgcn_permlanex16(own, own, 0x76543210u, 0xfedcba98u, false, false);
#else
        const unsigned other = own;
#endif
        wd[2 * m] = __builtin_amdgcn_perm(other, own, ps.even);
        wd[2 * m + 1] = __builtin_amdgcn_perm(other, own, ps.odd);
    }
    return __builtin_bit_cast(gw_h16, wd);
}
__device__ __forceinline__ gw_h16 gw_ld(const _Float16* p) {   // 32 bytes of LDS, 16-byte aligned
    const uint4 a = *reinterpret_cast<const uint4*>(p), b = *reinterpret_cast<const uint4*>(p + 8);
    const uint4 ab[2] = {a, b};
    return __builtin_bit_cast(gw_h16, ab);
}
// The wave's own LDS writes complete (read back across its lanes).  A gfx11 instruction: gfx12 device passes never run these kernels.
__device__ __forceinline__ void gw_lds_wait() {
#if defined(SLENDER_GDN_WMMA)
    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
}
// A barrier over LDS only.  __syncthreads() is a workgroup fence over all memory, which on gfx11 also waits for every
// global load in flight: the scan's loads of the next chunk would have to land before each barrier.
__device__ __forceinline__ void gw_lds_barrier() {
#if defined(SLENDER_GDN_WMMA)
    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();   // the gfx11-only instruction must not reach a gfx12 device pass
#endif
}

// A block per (key head, chunk) - the grid's x the key head, so the blocks in flight read the same token rows (blocks
// that walked the key heads' slices of far-apart rows took 14 ms against 2.2 ms for 16K tokens on gfx1151) - and a wave per value head of the key head.
// T then P, FP16 row-major (1 KB), at tp[(chunk * HV + value head) * 512].
namespace w12_48 {
constexpr int HV = 48, C = 10240, GW_VPK = HV / HK;
__global__ void __launch_bounds__(32 * GW_VPK) gdn_wmma_prep_kernel(const float* __restrict__ h, const float* __restrict__ gate,
                                                                 const float* __restrict__ beta, _Float16* __restrict__ tp,
                                                                 int64_t T) {
    __shared__ float sa[GW_VPK][GW_CK * GW_CK], sg[GW_VPK][GW_CK], sb[GW_VPK][GW_CK];
    const int qh = blockIdx.x, ch = blockIdx.y, w = threadIdx.x >> 5, l = threadIdx.x & 31, c = l & 15, hi = l >> 4;
    const int vh = qh + w * HK;
    const int64_t t0 = (int64_t) ch * GW_CK;
    gw_f8 kk = {}, qk = {};   // k_t.k_i and q_t.k_i (lane: column i = c, rows t = 2v + hi)
    {
        const bool ok = t0 + c < T;   // past the end: zero rows
        const float* ht = h + (ok ? t0 + c : 0) * C;
#pragma unroll
        for (int j = 0; j < S / 16; ++j) {
            gw_h16 ka, qa;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const gw_f4 k4 = *reinterpret_cast<const gw_f4*>(ht + HK * S + qh * S + 16 * j + 4 * i);
                const gw_f4 q4 = *reinterpret_cast<const gw_f4*>(ht + qh * S + 16 * j + 4 * i);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    ka[4 * i + e] = (_Float16) (ok ? k4[e] : 0.0f);
                    qa[4 * i + e] = (_Float16) (ok ? q4[e] : 0.0f);
                }
            }
            kk = gw_mma(ka, ka, kk);   // B = K^T: lane i holds column i of K^T, row i of K - the A operand itself
            qk = gw_mma(qa, ka, qk);
        }
    }
    if (l < GW_CK) {   // past the end: gate 0, beta 0
        const bool ok = t0 + l < T;
        float g = ok ? gate[(t0 + l) * HV + vh] : 0.0f;
#pragma unroll
        for (int o = 1; o < GW_CK; o <<= 1) {
            const float u = __shfl_up(g, o, GW_CK);
            if (l >= o) g += u;
        }
        sg[w][l] = g;
        sb[w][l] = ok ? beta[(t0 + l) * HV + vh] : 0.0f;
    }
    gw_lds_wait();   // the wave's own LDS writes, read across its lanes
    _Float16* out = tp + ((int64_t) ch * HV + vh) * (2 * GW_CK * GW_CK);
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int t = 2 * v + hi;
        sa[w][t * GW_CK + c] = c < t ? sb[w][t] * __expf(sg[w][t] - sg[w][c]) * kk[v] : 0.0f;
        out[GW_CK * GW_CK + t * GW_CK + c] = (_Float16) (c <= t ? __expf(sg[w][t] - sg[w][c]) * qk[v] : 0.0f);
    }
    gw_lds_wait();
    if (l < GW_CK) {   // lane c: column c of T = (I + A)^-1 by forward substitution
        float tc[GW_CK];
#pragma unroll
        for (int t = 0; t < GW_CK; ++t) {
            float v = t == c ? 1.0f : 0.0f;
#pragma unroll
            for (int k = 0; k < t; ++k) v = fmaf(-sa[w][t * GW_CK + k], tc[k], v);
            tc[t] = v;
            out[t * GW_CK + c] = (_Float16) v;
        }
    }
}

struct GwChunk {
    gw_f4 k0, k1, q0, q1, v0, v1;
    float g, b;
    unsigned tp;
};
__device__ __forceinline__ void gw_load(GwChunk& in, const float* __restrict__ h, const float* __restrict__ gate,
                                        const float* __restrict__ beta, const unsigned* __restrict__ tp, int64_t t0,
                                        int64_t T, int vh, int qh) {
    const int t = threadIdx.x >> 4, r = (threadIdx.x & 15) * 8;
    const float* ht = h + std::min<int64_t>(t0 + t, T - 1) * C;
    in.tp = tp[((t0 / GW_CK) * HV + vh) * (GW_CK * GW_CK) + threadIdx.x];
    in.k0 = *reinterpret_cast<const gw_f4*>(ht + HK * S + qh * S + r);
    in.k1 = *reinterpret_cast<const gw_f4*>(ht + HK * S + qh * S + r + 4);
    in.q0 = *reinterpret_cast<const gw_f4*>(ht + qh * S + r);
    in.q1 = *reinterpret_cast<const gw_f4*>(ht + qh * S + r + 4);
    in.v0 = *reinterpret_cast<const gw_f4*>(ht + 2 * HK * S + vh * S + r);
    in.v1 = *reinterpret_cast<const gw_f4*>(ht + 2 * HK * S + vh * S + r + 4);
    if (threadIdx.x < GW_CK) {
        const int64_t tl = std::min<int64_t>(t0 + threadIdx.x, T - 1);
        in.g = gate[tl * HV + vh];
        in.b = beta[tl * HV + vh];
    }
}
__device__ __forceinline__ unsigned gw_touch(const float* __restrict__ h, const float* __restrict__ z, int64_t t0,
                                             int64_t T, int vh, int qh) {
    const int t = threadIdx.x >> 4, part = threadIdx.x & 15, kind = part >> 2;
    if (t0 + t >= T) return 0u;
    const float* p = kind == 0 ? h + (t0 + t) * C + HK * S + qh * S
                   : kind == 1 ? h + (t0 + t) * C + qh * S
                   : kind == 2 ? h + (t0 + t) * C + 2 * HK * S + vh * S
                               : z + (t0 + t) * HV * S + vh * S;
    return __float_as_uint(p[32 * (part & 3)]);
}
__global__ void __launch_bounds__(GW_NW * 32) gdn_wmma_scan_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                                   const float* __restrict__ gate, const float* __restrict__ beta,
                                                                   const float* __restrict__ z, const float* __restrict__ gamma,
                                                                   const unsigned* __restrict__ tp, float eps,
                                                                   uint16_t* __restrict__ y16, int64_t T, int64_t ld16) {
    __shared__ __attribute__((aligned(16))) _Float16 sk[GW_CK * GW_KP], sq[GW_CK * GW_KP], skt[S * GW_CK],
        stp[2 * GW_CK * GW_CK];
    __shared__ __attribute__((aligned(16))) float sv[GW_CK * S], so[GW_CK * S], sn[GW_CK * GW_NW];
    __shared__ float sg[GW_CK], sb[GW_CK], sgam[S];
    const _Float16 *st_ = stp, *sp_ = stp + GW_CK * GW_CK;   // T, P
    const int vh = blockIdx.x, qh = vh % HK, w = threadIdx.x >> 5, l = threadIdx.x & 31, c = l & 15, hi = l >> 4;
    const int col = 16 * w + c;                                       // this lane's column in the products
    const int st = threadIdx.x >> 4, sr = (threadIdx.x & 15) * 8;    // this thread's staging slice
    const size_t rs = (size_t) HV * S;
    const GwSel ps = gw_sel(hi);
    gw_f8 s[S / 16];   // the state: rows 16j + 2v + hi, column col
#pragma unroll
    for (int j = 0; j < S / 16; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v) s[j][v] = state[(size_t) (16 * j + 2 * v + hi) * rs + (size_t) vh * S + col];
    if (threadIdx.x < S) sgam[threadIdx.x] = gamma[threadIdx.x];
    const float out_scale = rsqrtf((float) S);
    GwChunk cur;
    gw_load(cur, h, gate, beta, tp, 0, T, vh, qh);
    unsigned touched = 0;
    gw_f4 z0 = {}, z1 = {};   // the z slice of the chunk whose output rows are stored next
    auto store_rows = [&](int64_t c0) {   // the output rows of the chunk at c0 (its norm in so): z gate, FP16
        if (c0 + st >= T) return;
        const float* o = &so[st * S + sr];
        gw_h8 r;
#pragma unroll
        for (int i = 0; i < 8; ++i) r[i] = (_Float16) (o[i] * sigm(i < 4 ? z0[i] : z1[i - 4]));
        *reinterpret_cast<uint4*>(y16 + (c0 + st) * ld16 + vh * S + sr) = __builtin_bit_cast(uint4, r);
    };
    for (int64_t t0 = 0; t0 < T; t0 += GW_CK) {
        {   // stage this chunk
            gw_h8 kh, qq;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                kh[i] = (_Float16) (i < 4 ? cur.k0[i] : cur.k1[i - 4]);
                qq[i] = (_Float16) (i < 4 ? cur.q0[i] : cur.q1[i - 4]);
                skt[(sr + i) * GW_CK + st] = kh[i];
            }
            *reinterpret_cast<uint4*>(&sk[st * GW_KP + sr]) = __builtin_bit_cast(uint4, kh);
            *reinterpret_cast<uint4*>(&sq[st * GW_KP + sr]) = __builtin_bit_cast(uint4, qq);
            *reinterpret_cast<gw_f4*>(&sv[st * S + sr]) = cur.v0;
            *reinterpret_cast<gw_f4*>(&sv[st * S + sr + 4]) = cur.v1;
            reinterpret_cast<unsigned*>(stp)[threadIdx.x] = cur.tp;
            if (threadIdx.x < GW_CK) {   // past the end: gate 0, beta 0
                const bool ok = t0 + l < T;
                float g = ok ? cur.g : 0.0f;
#pragma unroll
                for (int o = 1; o < GW_CK; o <<= 1) {
                    const float u = __shfl_up(g, o, GW_CK);
                    if (l >= o) g += u;
                }
                sg[l] = g;
                sb[l] = ok ? cur.b : 0.0f;
            }
        }
        if (t0 + GW_CK < T) gw_load(cur, h, gate, beta, tp, t0 + GW_CK, T, vh, qh);   // lands during this chunk
        const unsigned touch_now = gw_touch(h, z, t0 + GW_AHEAD * GW_CK, T, vh, qh);
        gw_lds_barrier();   // (1) this chunk staged; the previous chunk's norm in so
        if (t0 > 0) store_rows(t0 - GW_CK);
        __asm__ volatile("" ::"v"(touched));   // the previous touch, consumed here
        touched = touch_now;
        {   // this chunk's z slice, for its output rows after barrier (1) of the next chunk
            const int64_t tz = std::min<int64_t>(t0 + st, T - 1);
            z0 = *reinterpret_cast<const gw_f4*>(z + tz * HV * S + vh * S + sr);
            z1 = *reinterpret_cast<const gw_f4*>(z + tz * HV * S + vh * S + sr + 4);
        }
        gw_f8 x = {}, qs = {};   // K S0 and Q S0, this wave's columns
#pragma unroll
        for (int j = 0; j < S / 16; ++j) {
            const gw_h16 b = gw_acc_to_b(s[j], ps);
            x = gw_mma(gw_ld(sk + c * GW_KP + 16 * j), b, x);
            qs = gw_mma(gw_ld(sq + c * GW_KP + 16 * j), b, qs);
        }
        gw_f8 y;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 2 * v + hi;
            y[v] = sb[t] * (sv[t * S + col] - __expf(sg[t]) * x[v]);
        }
        const gw_f8 d = gw_mma(gw_ld(st_ + c * GW_CK), gw_acc_to_b(y, ps), gw_f8{});
        gw_f8 o;
#pragma unroll
        for (int v = 0; v < 8; ++v) o[v] = __expf(sg[2 * v + hi]) * qs[v];
        o = gw_mma(gw_ld(sp_ + c * GW_CK), gw_acc_to_b(d, ps), o);
#pragma unroll
        for (int v = 0; v < 8; ++v) {   // the wave's 16 columns of o^2 per token, then the 8 waves' through LDS
            o[v] *= out_scale;
            float p = o[v] * o[v];
#pragma unroll
            for (int m = 1; m < 16; m <<= 1) p += __shfl_xor(p, m);
            if (c == 0) sn[(2 * v + hi) * GW_NW + w] = p;
        }
        const float gl = sg[GW_CK - 1];
        gw_f8 dd;
#pragma unroll
        for (int v = 0; v < 8; ++v) dd[v] = __expf(gl - sg[2 * v + hi]) * d[v];
        const gw_h16 db = gw_acc_to_b(dd, ps);
        const float eg = __expf(gl);
#pragma unroll
        for (int j = 0; j < S / 16; ++j) s[j] = gw_mma(gw_ld(skt + (16 * j + c) * GW_CK), db, s[j] * eg);
        gw_lds_barrier();   // (2) the sums of o^2
        const float g_col = sgam[col];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 2 * v + hi;
            const gw_f4 n0 = *reinterpret_cast<const gw_f4*>(&sn[t * GW_NW]), n1 = *reinterpret_cast<const gw_f4*>(&sn[t * GW_NW + 4]);
            const float ss = n0[0] + n0[1] + n0[2] + n0[3] + n1[0] + n1[1] + n1[2] + n1[3];
            so[t * S + col] = o[v] * rsqrtf(ss * (1.0f / S) + eps) * g_col;
        }
    }
    __asm__ volatile("" ::"v"(touched));
    gw_lds_barrier();
    store_rows((T - 1) / GW_CK * GW_CK);
    __asm__ volatile("" : "+s"(state));   // the state's addresses recomputed here, not kept (spilled) since the start
#pragma unroll
    for (int j = 0; j < S / 16; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v) state[(size_t) (16 * j + 2 * v + hi) * rs + (size_t) vh * S + col] = s[j][v];
}
#include "gdn_wmma12.inc"
}  // namespace w12_48
#if !defined(SLENDER_HIP_GFX906)
// RDNA 2 (gfx103x) chunked WY GDN recurrence accelerated with native __builtin_amdgcn_fdot2 (2x FP32 throughput,
// exact FP32 state & accumulation, power-of-2 scaled FP16 operands to prevent overflow/underflow).
// Supports both HV=32 (C=8192) and HV=48 (C=10240) when SLENDER_GDN_CHUNKED=1 on gfx103x.
__device__ __forceinline__ float gdn_rdna2_fdot2_u32(uint32_t a_bits, uint32_t b_bits, float c) {
    gw_h2 a, b;
    __builtin_memcpy(&a, &a_bits, sizeof(a));
    __builtin_memcpy(&b, &b_bits, sizeof(b));
#if (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
     defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_fdot2)
    return __builtin_amdgcn_fdot2(a, b, c, false);
#else
    return fmaf(static_cast<float>(a[1]), static_cast<float>(b[1]),
                fmaf(static_cast<float>(a[0]), static_cast<float>(b[0]), c));
#endif
}

__device__ __forceinline__ uint32_t gdn_pack_f16x2(float a, float b) {
    const gw_h2 p = {static_cast<_Float16>(a), static_cast<_Float16>(b)};
    uint32_t u;
    __builtin_memcpy(&u, &p, sizeof(u));
    return u;
}

__device__ __forceinline__ void gdn_rdna2_pow2_scale(float amax, float& scale, float& inv_scale) {
    if (amax == 0.0f) {
        scale = 0.0f;
        inv_scale = 0.0f;
    } else if (amax >= 0x1p-120f && amax <= 0x1p120f) {
        const uint32_t eb = __float_as_uint(amax) & 0x7F800000u;
        scale = __uint_as_float(eb);
        inv_scale = __uint_as_float((254u << 23) - eb);
    } else {
        scale = 1.0f;
        inv_scale = 1.0f;
    }
}

template <int HV_T, int C_T>
__global__ void __launch_bounds__(128) gdn_rdna2_prep_kernel(const float* __restrict__ h,
                                                             const float* __restrict__ gate,
                                                             const float* __restrict__ beta,
                                                             _Float16* __restrict__ tp, int64_t T) {
    constexpr int VPK = HV_T / HK;
    constexpr int KP2 = S / 2 + 2;  // 66 uint32_t (0 LDS bank conflicts)
    __shared__ uint32_t sk[GW_CK][KP2];
    __shared__ uint32_t sq[GW_CK][KP2];
    __shared__ float skk[GW_CK * GW_CK];
    __shared__ float sqk[GW_CK * GW_CK];
    __shared__ float sa[VPK][GW_CK * GW_CK];
    __shared__ float sg[VPK][GW_CK];
    __shared__ float sb[VPK][GW_CK];

    const int qh = blockIdx.x, ch = blockIdx.y;
    const int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const int64_t t0 = (int64_t) ch * GW_CK;

    for (int idx = tid; idx < GW_CK * (S / 4); idx += 128) {
        const int t = idx >> 5, r4 = idx & 31;
        const bool ok = t0 + t < T;
        const float* ht = h + (ok ? t0 + t : 0) * C_T;
        const float4 k4 = ok ? *reinterpret_cast<const float4*>(ht + HK * S + qh * S + r4 * 4)
                             : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 q4 = ok ? *reinterpret_cast<const float4*>(ht + qh * S + r4 * 4)
                             : make_float4(0.f, 0.f, 0.f, 0.f);
        sk[t][2 * r4 + 0] = gdn_pack_f16x2(k4.x, k4.y);
        sk[t][2 * r4 + 1] = gdn_pack_f16x2(k4.z, k4.w);
        sq[t][2 * r4 + 0] = gdn_pack_f16x2(q4.x, q4.y);
        sq[t][2 * r4 + 1] = gdn_pack_f16x2(q4.z, q4.w);
    }
    __syncthreads();

    for (int e = tid; e < GW_CK * GW_CK; e += 128) {
        const int t = e >> 4, i = e & 15;
        if (i <= t) {
            float dkk = 0.0f, dqk = 0.0f;
            const uint32_t* kt = sk[t];
            const uint32_t* ki = sk[i];
            const uint32_t* qt = sq[t];
#pragma unroll 8
            for (int p = 0; p < S / 2; ++p) {
                const uint32_t kb = ki[p];
                dkk = gdn_rdna2_fdot2_u32(kt[p], kb, dkk);
                dqk = gdn_rdna2_fdot2_u32(qt[p], kb, dqk);
            }
            skk[e] = dkk;
            sqk[e] = dqk;
        } else {
            skk[e] = 0.0f;
            sqk[e] = 0.0f;
        }
    }
    __syncthreads();

    if (w >= VPK) return;
    const int vh = qh + w * HK;
    if (l < GW_CK) {
        const bool ok = t0 + l < T;
        float g = ok ? gate[(t0 + l) * HV_T + vh] : 0.0f;
#pragma unroll
        for (int o = 1; o < GW_CK; o <<= 1) {
            const float u = __shfl_up(g, o, GW_CK);
            if (l >= o) g += u;
        }
        sg[w][l] = g;
        sb[w][l] = ok ? beta[(t0 + l) * HV_T + vh] : 0.0f;
    }
    __syncwarp();
    _Float16* out = tp + ((int64_t) ch * HV_T + vh) * (2 * GW_CK * GW_CK);
    for (int e = l; e < GW_CK * GW_CK; e += 32) {
        const int t = e >> 4, i = e & 15;
        sa[w][e] = (i < t) ? (sb[w][t] * __expf(sg[w][t] - sg[w][i]) * skk[e]) : 0.0f;
        out[GW_CK * GW_CK + e] = static_cast<_Float16>((i <= t) ? (__expf(sg[w][t] - sg[w][i]) * sqk[e]) : 0.0f);
    }
    __syncwarp();
    if (l < GW_CK) {
        float tc[GW_CK];
#pragma unroll
        for (int t = 0; t < GW_CK; ++t) {
            float v = (t == l) ? 1.0f : 0.0f;
#pragma unroll
            for (int k = 0; k < t; ++k) v = fmaf(-sa[w][t * GW_CK + k], tc[k], v);
            tc[t] = v;
            out[t * GW_CK + l] = static_cast<_Float16>(v);
        }
    }
}

template <int HV_T, int C_T>
__global__ void __launch_bounds__(256, 2) gdn_rdna2_scan_kernel(float* __restrict__ state,
                                                                const float* __restrict__ h,
                                                                const float* __restrict__ gate,
                                                                const float* __restrict__ beta,
                                                                const float* __restrict__ z,
                                                                const float* __restrict__ gamma,
                                                                const _Float16* __restrict__ tp,
                                                                float eps, uint16_t* __restrict__ y16,
                                                                int64_t T, int64_t ld16) {
    constexpr int KP2 = S / 2 + 2;  // 66 uint32_t (0 bank conflicts)
    __shared__ __align__(16) uint32_t sk[GW_CK][KP2];          //  4,224 B
    __shared__ __align__(16) uint32_t sq[GW_CK][KP2];          //  4,224 B
    __shared__ __align__(16) uint32_t skt[S][GW_CK / 2];       //  4,096 B
    __shared__ __align__(16) _Float16 stp[2 * GW_CK * GW_CK];  //  1,024 B
    __shared__ __align__(16) float sv[GW_CK * S];              //  8,192 B
    __shared__ float sn[GW_CK * 8];                            //    512 B
    __shared__ float sg[GW_CK], sb[GW_CK], sgam[S];            //    640 B -> ~22.4 KiB (2 blocks/CU)

    const int vh = blockIdx.x, qh = vh % HK;
    const int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const int c = l & 15, hi = l >> 4;
    const int col = 16 * w + c;
    const int r_base = hi * 64;
    const size_t rs = (size_t) HV_T * S;

    float s[64];
#pragma unroll
    for (int r = 0; r < 64; ++r) {
        s[r] = state[(size_t) (r_base + r) * rs + (size_t) vh * S + col];
    }
    if (tid < S) sgam[tid] = gamma[tid];
    const float out_scale = rsqrtf((float) S);
    const _Float16* st_ = stp;
    const _Float16* sp_ = stp + GW_CK * GW_CK;

    for (int64_t t0 = 0; t0 < T; t0 += GW_CK) {
        const int ch = (int) (t0 / GW_CK);
        {
            const int st = tid >> 4;
            const int sr = (tid & 15) * 8;
            const bool ok = t0 + st < T;
            const float* ht = h + (ok ? t0 + st : 0) * C_T;
            const float4 k0 = ok ? *reinterpret_cast<const float4*>(ht + HK * S + qh * S + sr)
                                 : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 k1 = ok ? *reinterpret_cast<const float4*>(ht + HK * S + qh * S + sr + 4)
                                 : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 q0 = ok ? *reinterpret_cast<const float4*>(ht + qh * S + sr)
                                 : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 q1 = ok ? *reinterpret_cast<const float4*>(ht + qh * S + sr + 4)
                                 : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 v0 = ok ? *reinterpret_cast<const float4*>(ht + 2 * HK * S + vh * S + sr)
                                 : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 v1 = ok ? *reinterpret_cast<const float4*>(ht + 2 * HK * S + vh * S + sr + 4)
                                 : make_float4(0.f, 0.f, 0.f, 0.f);
            const int p0 = sr >> 1;
            sk[st][p0 + 0] = gdn_pack_f16x2(k0.x, k0.y);
            sk[st][p0 + 1] = gdn_pack_f16x2(k0.z, k0.w);
            sk[st][p0 + 2] = gdn_pack_f16x2(k1.x, k1.y);
            sk[st][p0 + 3] = gdn_pack_f16x2(k1.z, k1.w);
            sq[st][p0 + 0] = gdn_pack_f16x2(q0.x, q0.y);
            sq[st][p0 + 1] = gdn_pack_f16x2(q0.z, q0.w);
            sq[st][p0 + 2] = gdn_pack_f16x2(q1.x, q1.y);
            sq[st][p0 + 3] = gdn_pack_f16x2(q1.z, q1.w);
            *reinterpret_cast<float4*>(&sv[st * S + sr]) = v0;
            *reinterpret_cast<float4*>(&sv[st * S + sr + 4]) = v1;
            reinterpret_cast<uint32_t*>(stp)[tid] =
                reinterpret_cast<const uint32_t*>(tp + ((int64_t) ch * HV_T + vh) * (2 * GW_CK * GW_CK))[tid];
            if (tid < GW_CK) {
                const bool gok = t0 + tid < T;
                float g = gok ? gate[(t0 + tid) * HV_T + vh] : 0.0f;
#pragma unroll
                for (int o = 1; o < GW_CK; o <<= 1) {
                    const float u = __shfl_up(g, o, GW_CK);
                    if (tid >= o) g += u;
                }
                sg[tid] = g;
                sb[tid] = gok ? beta[(t0 + tid) * HV_T + vh] : 0.0f;
            }
        }
        __syncthreads();
        for (int idx = tid; idx < S * (GW_CK / 2); idx += 256) {
            const int r = idx >> 3, tp2 = idx & 7;
            const int r2 = r >> 1, rhi = r & 1;
            const uint32_t w0 = sk[2 * tp2 + 0][r2];
            const uint32_t w1 = sk[2 * tp2 + 1][r2];
            const uint16_t h0 = static_cast<uint16_t>(rhi ? (w0 >> 16) : (w0 & 0xFFFFu));
            const uint16_t h1 = static_cast<uint16_t>(rhi ? (w1 >> 16) : (w1 & 0xFFFFu));
            skt[r][tp2] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
        }
        __syncthreads();

        float smax = 0.0f;
#pragma unroll
        for (int r = 0; r < 64; ++r) smax = fmaxf(smax, fabsf(s[r]));
        smax = fmaxf(smax, gdn_dpp_xor_f32<16>(smax));
        float scale_s, inv_scale_s;
        gdn_rdna2_pow2_scale(smax, scale_s, inv_scale_s);
        uint32_t sp[32];
#pragma unroll
        for (int p = 0; p < 32; ++p) {
            sp[p] = gdn_pack_f16x2(s[2 * p] * inv_scale_s, s[2 * p + 1] * inv_scale_s);
        }
        const int p_off = hi * 32;
        float x[GW_CK], qs[GW_CK];
#pragma unroll
        for (int t = 0; t < GW_CK; ++t) {
            float dx = 0.0f, dq = 0.0f;
            const uint32_t* kt = &sk[t][p_off];
            const uint32_t* qt = &sq[t][p_off];
#pragma unroll 8
            for (int p = 0; p < 32; ++p) {
                dx = gdn_rdna2_fdot2_u32(kt[p], sp[p], dx);
                dq = gdn_rdna2_fdot2_u32(qt[p], sp[p], dq);
            }
            x[t] = (dx + gdn_dpp_xor_f32<16>(dx)) * scale_s;
            qs[t] = (dq + gdn_dpp_xor_f32<16>(dq)) * scale_s;
        }

        float yv[GW_CK], dv[GW_CK], ov[GW_CK];
#pragma unroll
        for (int t = 0; t < GW_CK; ++t) {
            yv[t] = sb[t] * (sv[t * S + col] - __expf(sg[t]) * x[t]);
        }
#pragma unroll
        for (int t = 0; t < GW_CK; ++t) {
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i <= t; ++i) d = fmaf(static_cast<float>(st_[t * GW_CK + i]), yv[i], d);
            dv[t] = d;
        }
        const float gl = sg[GW_CK - 1];
        float ddv[GW_CK];
        float dmax = 0.0f;
#pragma unroll
        for (int t = 0; t < GW_CK; ++t) {
            float o = __expf(sg[t]) * qs[t];
#pragma unroll
            for (int i = 0; i <= t; ++i) o = fmaf(static_cast<float>(sp_[t * GW_CK + i]), dv[i], o);
            ov[t] = o * out_scale;
            const float dd = __expf(gl - sg[t]) * dv[t];
            ddv[t] = dd;
            dmax = fmaxf(dmax, fabsf(dd));
        }

#pragma unroll
        for (int t = 0; t < GW_CK; ++t) {
            float p = ov[t] * ov[t];
            p += gdn_dpp_xor_f32<8>(p);
            p += gdn_dpp_xor_f32<4>(p);
            p += gdn_dpp_xor_f32<2>(p);
            p += gdn_dpp_xor_f32<1>(p);
            if (c == 0 && hi == 0) sn[t * 8 + w] = p;
        }

        float scale_d, inv_scale_d;
        gdn_rdna2_pow2_scale(dmax, scale_d, inv_scale_d);
        uint32_t ddp[GW_CK / 2];
#pragma unroll
        for (int p = 0; p < GW_CK / 2; ++p) {
            ddp[p] = gdn_pack_f16x2(ddv[2 * p] * inv_scale_d, ddv[2 * p + 1] * inv_scale_d);
        }
        const float eg = __expf(gl);
#pragma unroll 4
        for (int r = 0; r < 64; ++r) {
            float upd = 0.0f;
            const uint32_t* kr = skt[r_base + r];
#pragma unroll
            for (int p = 0; p < GW_CK / 2; ++p) {
                upd = gdn_rdna2_fdot2_u32(kr[p], ddp[p], upd);
            }
            s[r] = fmaf(eg, s[r], upd * scale_d);
        }
        __syncthreads();

        if (hi == 0) {
            const float g_col = sgam[col];
#pragma unroll
            for (int t = 0; t < GW_CK; ++t) {
                if (t0 + t < T) {
                    const float4 n0 = *reinterpret_cast<const float4*>(&sn[t * 8]);
                    const float4 n1 = *reinterpret_cast<const float4*>(&sn[t * 8 + 4]);
                    const float ss = n0.x + n0.y + n0.z + n0.w + n1.x + n1.y + n1.z + n1.w;
                    const float norm_o = ov[t] * rsqrtf(ss * (1.0f / S) + eps) * g_col;
                    const float zv = z[(t0 + t) * HV_T * S + vh * S + col];
                    y16[(t0 + t) * ld16 + vh * S + col] = hf(norm_o * sigm(zv));
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 64; ++r) {
        state[(size_t) (r_base + r) * rs + (size_t) vh * S + col] = s[r];
    }
}
#endif  // !defined(SLENDER_HIP_GFX906)

// The opt-in chunked recurrence on gfx11, gfx12, and gfx103x (SLENDER_GDN_CHUNKED=1): false (nothing launched) on another part.
bool gdn_rec_wmma(float* state, const float* h, const float* gate, const float* beta, const float* z, const float* gamma,
                  float eps, float* y, uint16_t* y16, int64_t T, cudaStream_t s, int64_t ld16) {
    const bool is48 = (g_geom.ssm_v_heads == 48 && g_geom.ssm_conv_ch == 10240);
    const bool is32 = (g_geom.ssm_v_heads == 32 && g_geom.ssm_conv_ch == 8192);
    if (!is48 && !is32) return false;
    if (T < kGdnWmmaMin || ld16 % 8 != 0) return false;   // the rows are stored 16 bytes at a time
    static thread_local int last_device = -1;
    static thread_local bool gfx11 = false, gfx12 = false, gfx103 = false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (dev != last_device) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return false;
        gfx11 = slender::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName);
        gfx12 = slender::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName);
        gfx103 = slender::kernels::gfx_arch_is_gfx103(p.gcnArchName);
        last_device = dev;
    }
    const int64_t nch = (T + GW_CK - 1) / GW_CK;
    _Float16* tp = reinterpret_cast<_Float16*>(y);
#if !defined(SLENDER_HIP_GFX906)
    if (gfx103) {
        if (is32) {
            gdn_rdna2_prep_kernel<32, 8192><<<dim3(HK, (unsigned) nch), 128, 0, s>>>(h, gate, beta, tp, T);
            gdn_rdna2_scan_kernel<32, 8192><<<32, 256, 0, s>>>(state, h, gate, beta, z, gamma, tp, eps, y16, T, ld16);
        } else {
            gdn_rdna2_prep_kernel<48, 10240><<<dim3(HK, (unsigned) nch), 128, 0, s>>>(h, gate, beta, tp, T);
            gdn_rdna2_scan_kernel<48, 10240><<<48, 256, 0, s>>>(state, h, gate, beta, z, gamma, tp, eps, y16, T, ld16);
        }
        return true;
    }
#endif
    if (!is48 || (!gfx11 && !gfx12)) return false;
    if (gfx12 && T < kGdnW12MinT) return false;
    if (gfx12) {
        w12_48::gdn_w12_prep_kernel<false><<<dim3(HK, (unsigned) nch), 32 * w12_48::GW_VPK, 0, s>>>(h, nullptr, gate, beta, tp, T);
        static const bool lb = [] { const char* v = std::getenv("SLENDER_GDN_W12_LB"); return v == nullptr || std::atoi(v) != 0; }();
        if (lb)
            w12_48::gdn_w12_scan_kernel<true, false><<<48, GW_NW * 32, 0, s>>>(state, h, nullptr, gate, beta, z, gamma,
                                                                               reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
        else
            w12_48::gdn_w12_scan_kernel<false, false><<<48, GW_NW * 32, 0, s>>>(state, h, nullptr, gate, beta, z, gamma,
                                                                                reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
        return true;
    }
    w12_48::gdn_wmma_prep_kernel<<<dim3(HK, (unsigned) nch), 32 * w12_48::GW_VPK, 0, s>>>(h, gate, beta, tp, T);
    w12_48::gdn_wmma_scan_kernel<<<48, GW_NW * 32, 0, s>>>(state, h, gate, beta, z, gamma, reinterpret_cast<const unsigned*>(tp),
                                                           eps, y16, T, ld16);
    return true;
}
bool gdn_fused_impl(float* history, const float* qkv, const float* conv_w, float* hbuf, float* state, const float* gate,
                    const float* beta, const float* z, const float* gamma, float eps, float l2eps, float* y, uint16_t* y16,
                    int64_t T, void* stream, int64_t ld16) {
    if (g_geom.ssm_v_heads != 48 || g_geom.ssm_conv_ch != 10240) return false;
    static const bool on = [] {
        const char* c = std::getenv("SLENDER_GDN_CHUNKED");
        const char* f = std::getenv("SLENDER_GDN_FUSE");
        return c != nullptr && std::atoi(c) != 0 && (f == nullptr || std::atoi(f) != 0);
    }();
    if (!on || T < kGdnWmmaMin) return false;
    if (ld16 <= 0) ld16 = (int64_t) 48 * S;
    if (ld16 % 8 != 0) return false;
    static thread_local int last_device = -1;
    static thread_local bool gfx12 = false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (dev != last_device) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return false;
        gfx12 = slender::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName);
        last_device = dev;
    }
    if (!gfx12 || T < kGdnW12MinT) return false;
    cudaStream_t s = (cudaStream_t) stream;
    const int64_t nch = (T + GW_CK - 1) / GW_CK;
    _Float16* tp = reinterpret_cast<_Float16*>(y);
    _Float16* h16 = reinterpret_cast<_Float16*>(hbuf);   // the FP32 h buffer holds the FP16 one
    w12_48::gdn_conv_l2_h16_kernel<<<dim3(10240 / 128, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE)), 128, 0, s>>>(history, qkv, conv_w, h16, T, l2eps);
    gdn_conv_hist_kernel<10240><<<10240 / 128, 128, 0, s>>>(history, qkv, T);
    w12_48::gdn_w12_prep_kernel<true><<<dim3(HK, (unsigned) nch), 32 * w12_48::GW_VPK, 0, s>>>(nullptr, h16, gate, beta, tp, T);
    static const bool lb = [] { const char* v = std::getenv("SLENDER_GDN_W12_LB"); return v == nullptr || std::atoi(v) != 0; }();
    if (lb)
        w12_48::gdn_w12_scan_kernel<true, true><<<48, GW_NW * 32, 0, s>>>(state, nullptr, h16, gate, beta, z, gamma,
                                                                          reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
    else
        w12_48::gdn_w12_scan_kernel<false, true><<<48, GW_NW * 32, 0, s>>>(state, nullptr, h16, gate, beta, z, gamma,
                                                                           reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
    check("gdn_conv_recurrence_fused");
    return true;
}
namespace tc48 {
constexpr int GCH = 32, GSB = 2048, GTP = GCH + 1;
#include "gdn_tc.cuh"
}  // namespace tc48
#endif   // __HIPCC__

// ---- Pillar 04: Exact 24-Bit IEEE-754 FP32 WY-Chunked GDN Dispatcher (CUDA sm_86/89/120 & HIP gfx103x) ----
// Dispatches automatically when hardware tc_f16_f32 / fp32 <= 2.5 (consumer GeForce & RDNA2); keeps f16x3 on
// datacenter sm_80/sm_90/sm_100. Controlled by SLENDER_GDN_FP32_WY=0/1 (fallback SLENDER_GDN_FP32_WY).
bool gdn_fp32_wy_hw_default() {
    static int cached[64] = {};   // 0 = unknown, 1 = no, 2 = yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (cached[dev] == 0) {
        bool ok = false;
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
#if defined(__HIPCC__)
#if !defined(SLENDER_HIP_GFX906)
            ok = slender::kernels::gfx_arch_is_gfx103(p.gcnArchName) ||
                 slender::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName) ||
                 slender::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName);
#endif
#else
            const int cc = slender::cc_major_of(p.major) * 10 + slender::cc_minor_of(p.minor);
            // Consumer GeForce Ampere/Ada/Blackwell: FP16->FP32 TC is 2x FP32 (<= 2.5x), so f16x3 is 1.5x slower than FP32!
            ok = (cc == 86 || cc == 89 || cc == 120 || cc == 121);
#endif
        } else {
            cudaGetLastError();
        }
        cached[dev] = ok ? 2 : 1;
    }
    return cached[dev] == 2;
}

int gdn_fp32_wy_mode() {
    const char* v = std::getenv("SLENDER_GDN_FP32_WY");
    if (v == nullptr || v[0] == '\0') v = std::getenv("SLENDER_GDN_FP32_WY");
    if (v != nullptr && v[0] != '\0') return std::atoi(v);
    return gdn_fp32_wy_hw_default() ? 1 : 0;
}

bool gdn_fp32_wy_enabled() {
    return gdn_fp32_wy_mode() != 0;
}

template <int HV_T, int C_T, bool FUSED_CONV>
bool gdn_fp32_wy_launch(float* history, const float* h_or_qkv, const float* conv_w, float* hbuf, float l2eps,
                        float* state, const float* gate, const float* beta, const float* z, const float* gamma,
                        float eps, float* y, uint16_t* y16, int64_t T, cudaStream_t s, int64_t ld16,
                        bool with_out, bool state_bf16) {
    if (T <= 0) return true;
    if (ld16 <= 0) ld16 = (int64_t) HV_T * S;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }

#if !defined(__HIPCC__)
    int major = 0, minor = 0, sms = 0, smem_optin = 0, l2_bytes = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    (void) cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev);
    const int cc = slender::cc_major_of(major) * 10 + slender::cc_minor_of(minor);
    if (cc < 80 || (size_t) slender::smem_optin_of(smem_optin) < tc48::kTcScanFusedSmem) return false;

    static bool attr_done[64] = {};
    static bool dsmem_bin_ok[64] = {};
    if (!attr_done[dev]) {
        auto cfg_fn = [](const void* fn, size_t sm) {
            cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm));
            cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        };
        // Fused TC-WY (Pillar F05: Zero-DSMEM double-buffered NTL=2/NTL=4 + NTL=1 + legacy DSMEM fallback)
        cfg_fn((const void*) tc48::gdn_tc_prep_fused_kernel<HV_T, C_T, FUSED_CONV>, tc48::kTcPrepFusedSmem);
        cfg_fn((const void*) tc48::gdn_tc_scan_fused_ntl1_kernel<HV_T, C_T, FUSED_CONV, true, 3>, tc48::kTcScanFusedNtl1Smem);
        cfg_fn((const void*) tc48::gdn_tc_scan_fused_ntl1_kernel<HV_T, C_T, FUSED_CONV, false, 3>, tc48::kTcScanFusedNtl1Smem);
        cfg_fn((const void*) tc48::gdn_tc_scan_fused_ntl1_kernel<HV_T, C_T, FUSED_CONV, true, 2>, tc48::kTcScanFusedNtl1Smem);
        cfg_fn((const void*) tc48::gdn_tc_scan_db_ntl2_kernel<HV_T, C_T, FUSED_CONV, true>, tc48::kTcScanDbNtl2Smem);
        cfg_fn((const void*) tc48::gdn_tc_scan_db_ntl2_kernel<HV_T, C_T, FUSED_CONV, false>, tc48::kTcScanDbNtl2Smem);
        cfg_fn((const void*) tc48::gdn_tc_scan_db_ntl4_kernel<HV_T, C_T, FUSED_CONV, true>, tc48::kTcScanDbNtl4Smem);
        cfg_fn((const void*) tc48::gdn_tc_scan_db_ntl4_kernel<HV_T, C_T, FUSED_CONV, false>, tc48::kTcScanDbNtl4Smem);
        cfg_fn((const void*) tc48::gdn_tc_scan_fused_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormNone, 3>, tc48::kTcScanFusedSmem);
        cfg_fn((const void*) tc48::gdn_tc_scan_fused_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormSb, 3>, tc48::kTcScanFusedSmem);
        cfg_fn((const void*) tc48::gdn_tc_scan_fused_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormDsmem, 3>, tc48::kTcScanFusedSmem);
        cfg_fn((const void*) tc48::gdn_tc_scan_fused_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormDsmem, 2>, tc48::kTcScanFusedSmem);
        // Pure 24-bit FP32 SIMT WY (mode=2)
        cfg_fn((const void*) tc48::gdn_fp32_wy_persistent_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormNone>, tc48::kGwyScanSmemFull);
        cfg_fn((const void*) tc48::gdn_fp32_wy_persistent_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormL2>, tc48::kGwyScanSmemFull);
        cfg_fn((const void*) tc48::gdn_fp32_wy_persistent_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormDsmem>, tc48::kGwyScanSmemFull);
        cfg_fn((const void*) tc48::gdn_fp32_wy_prep_sb_kernel<HV_T, C_T, FUSED_CONV, false>, tc48::kGwyPrepSmemFull);
        cfg_fn((const void*) tc48::gdn_fp32_wy_scan_sb_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormNone, false>, tc48::kGwyScanSmemFull);
        cfg_fn((const void*) tc48::gdn_fp32_wy_scan_sb_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormSb, false>, tc48::kGwyScanSmemFull);
        cfg_fn((const void*) tc48::gdn_fp32_wy_scan_sb_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormDsmem, false>, tc48::kGwyScanSmemFull);
        cudaFuncAttributes fa{};
        if (cc >= 90 &&
            cudaFuncGetAttributes(&fa, tc48::gdn_tc_scan_fused_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormDsmem>) == cudaSuccess &&
            fa.binaryVersion >= 90) {
            dsmem_bin_ok[dev] = true;
        }
        cudaGetLastError();
        attr_done[dev] = true;
    }

    const bool use_dsmem = with_out && dsmem_bin_ok[dev];
    const int n_scan = HV_T * 2;
    if (gdn_fp32_wy_mode() != 2) {
        // Pillar F05 (default mode=1 on CUDA): SM-Aware Double-Buffered Zero-DSMEM + Pipelined DSMEM WY GDN Prefill!
        //   - Zero-HBM Fused Conv1D + Exact 22-bit f16x3 HMMA (both BF16 & strict FP32 state)
        //   - L2-sized super-blocks (sb_ch=16 on 32 MiB L2, sb_ch=32 on 48 MiB L2; VRAM-safe fallback)
        //   - SM-aware dispatch:
        //       * sms >= 1.5*HV_T (60-SM 4070 Ti, 82-SM 3090, 128-SM 4090, 170-SM 5090):
        //           Zero-DSMEM double-buffered NTL=4 (128 CTAs, 8c movmatrix -> eliminates 47% idle SMs on 4070 Ti!)
        //       * sms < 1.5*HV_T with DSMEM (36-SM 5060 Ti sm_120):
        //           Upgraded NTL=2 DSMEM (2 CTAs/SM = 1 wave, 0 oc_out HBM writes, T/P & K overlapped, -1 barrier!)
        //       * sms < 1.5*HV_T without DSMEM (small sm_80/86/89 GPUs):
        //           Zero-DSMEM double-buffered NTL=2 (or NTL=1 fallback)
        //       * SLENDER_GDN_NTL=1/2/4/-1 & SLENDER_GDN_SB_CH overrides for clean A/B
        static const int env_sb = [] {
            const char* v = std::getenv("SLENDER_GDN_SB_CH");
            return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 0;
        }();
        static const int env_np = [] {
            const char* v = std::getenv("SLENDER_GDN_TC_NP");
            return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 3;
        }();
        static const int env_ntl = [] {
            const char* v = std::getenv("SLENDER_GDN_NTL");
            return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 0;
        }();
        const size_t smem_avail = static_cast<size_t>(slender::smem_optin_of(smem_optin));
        const bool ntl1_ok = (sms >= HV_T) && (smem_avail >= tc48::kTcScanFusedNtl1Smem);
        const bool db_ntl2_ok = (smem_avail >= tc48::kTcScanDbNtl2Smem);
        const bool db_ntl4_ok = (smem_avail >= tc48::kTcScanDbNtl4Smem);

        int sel_ntl = 0;  // 1=ntl1, 2=db_ntl2, 4=db_ntl4, -1=NTL=2 DSMEM / compact
        if (env_ntl == -1) {
            sel_ntl = -1;
        } else if (env_ntl == 1 && ntl1_ok) {
            sel_ntl = 1;
        } else if (env_ntl == 2 && db_ntl2_ok) {
            sel_ntl = 2;
        } else if (env_ntl == 4 && db_ntl4_ok) {
            sel_ntl = 4;
        } else {
            if (sms >= HV_T + (HV_T >> 1) && db_ntl4_ok) {
                sel_ntl = 4;
            } else if (use_dsmem) {
                sel_ntl = -1;
            } else if (db_ntl2_ok) {
                sel_ntl = 2;
            } else if (ntl1_ok) {
                sel_ntl = 1;
            } else {
                sel_ntl = -1;
            }
        }
        (void) hbuf;

        int sb_ch = env_sb;
        if (sb_ch <= 0) {
            if (l2_bytes >= 44 * 1024 * 1024)      sb_ch = (HV_T <= 32) ? 32 : 24;
            else if (l2_bytes >= 8 * 1024 * 1024)  sb_ch = 16;
            else                                    sb_ch = 8;
        }
        if (sb_ch < 1) sb_ch = 1;
        if (sb_ch > tc48::GTCF_SB_MAX_CH_L2) sb_ch = tc48::GTCF_SB_MAX_CH_L2;
        tc48::GtcFusedScratch tsc = tc48::gdn_tc_fused_scratch_sized(HV_T, sb_ch);
        if (tsc.kq == nullptr && sb_ch > 16) {
            sb_ch = 16;
            tsc = tc48::gdn_tc_fused_scratch_sized(HV_T, sb_ch);
        }
        if (tsc.kq == nullptr && sb_ch > 8) {
            sb_ch = 8;
            tsc = tc48::gdn_tc_fused_scratch_sized(HV_T, sb_ch);
        }
        if (tsc.kq == nullptr) return false;

        const int64_t sb_tok = (int64_t) sb_ch * tc48::GWY_CH;
        for (int64_t t0 = 0; t0 < T; t0 += sb_tok) {
            const int64_t ntok = std::min<int64_t>(sb_tok, T - t0);
            const int nch_sb = static_cast<int>((ntok + tc48::GWY_CH - 1) / tc48::GWY_CH);
            tc48::gdn_tc_prep_fused_kernel<HV_T, C_T, FUSED_CONV>
                <<<dim3(static_cast<unsigned>(nch_sb), HK), 256, tc48::kTcPrepFusedSmem, s>>>(
                    h_or_qkv, conv_w, history, l2eps, gate, beta,
                    tsc.ti, tsc.te, tsc.sc, tsc.kq, tsc.pi, t0, T);
            if (sel_ntl == 4) {
                if (with_out) {
                    tc48::gdn_tc_scan_db_ntl4_kernel<HV_T, C_T, FUSED_CONV, true>
                        <<<static_cast<unsigned>(HV_T * 4), 128, tc48::kTcScanDbNtl4Smem, s>>>(
                            state, h_or_qkv, conv_w, history, tsc.ti, tsc.te, tsc.sc, tsc.kq, tsc.pi,
                            y, tsc.rss_g, t0, nch_sb, T, state_bf16);
                    const unsigned n_norm_blk = std::min<unsigned>(
                        static_cast<unsigned>(sms * 8), static_cast<unsigned>((ntok * HV_T + 3) / 4));
                    tc48::gdn_tc_norm_sb_kernel<HV_T, 4>
                        <<<n_norm_blk, 128, 0, s>>>(y, tsc.rss_g, z, gamma, eps, y16, ld16, t0, ntok);
                } else {
                    tc48::gdn_tc_scan_db_ntl4_kernel<HV_T, C_T, FUSED_CONV, false>
                        <<<static_cast<unsigned>(HV_T * 4), 128, tc48::kTcScanDbNtl4Smem, s>>>(
                            state, h_or_qkv, conv_w, history, tsc.ti, tsc.te, tsc.sc, tsc.kq, tsc.pi,
                            y, tsc.rss_g, t0, nch_sb, T, state_bf16);
                }
            } else if (sel_ntl == 2) {
                if (with_out) {
                    tc48::gdn_tc_scan_db_ntl2_kernel<HV_T, C_T, FUSED_CONV, true>
                        <<<static_cast<unsigned>(HV_T * 2), 128, tc48::kTcScanDbNtl2Smem, s>>>(
                            state, h_or_qkv, conv_w, history, tsc.ti, tsc.te, tsc.sc, tsc.kq, tsc.pi,
                            y, tsc.rss_g, t0, nch_sb, T, state_bf16);
                    const unsigned n_norm_blk = std::min<unsigned>(
                        static_cast<unsigned>(sms * 8), static_cast<unsigned>((ntok * HV_T + 3) / 4));
                    tc48::gdn_tc_norm_sb_kernel<HV_T, 2>
                        <<<n_norm_blk, 128, 0, s>>>(y, tsc.rss_g, z, gamma, eps, y16, ld16, t0, ntok);
                } else {
                    tc48::gdn_tc_scan_db_ntl2_kernel<HV_T, C_T, FUSED_CONV, false>
                        <<<static_cast<unsigned>(HV_T * 2), 128, tc48::kTcScanDbNtl2Smem, s>>>(
                            state, h_or_qkv, conv_w, history, tsc.ti, tsc.te, tsc.sc, tsc.kq, tsc.pi,
                            y, tsc.rss_g, t0, nch_sb, T, state_bf16);
                }
            } else if (sel_ntl == 1) {
                if (with_out) {
                    if (env_np == 2) {
                        tc48::gdn_tc_scan_fused_ntl1_kernel<HV_T, C_T, FUSED_CONV, true, 2>
                            <<<HV_T, 256, tc48::kTcScanFusedNtl1Smem, s>>>(
                                state, h_or_qkv, conv_w, history, tsc.ti, tsc.te, tsc.sc, tsc.kq, tsc.pi,
                                y, z, gamma, eps, y16, ld16, t0, nch_sb, T, state_bf16);
                    } else {
                        tc48::gdn_tc_scan_fused_ntl1_kernel<HV_T, C_T, FUSED_CONV, true, 3>
                            <<<HV_T, 256, tc48::kTcScanFusedNtl1Smem, s>>>(
                                state, h_or_qkv, conv_w, history, tsc.ti, tsc.te, tsc.sc, tsc.kq, tsc.pi,
                                y, z, gamma, eps, y16, ld16, t0, nch_sb, T, state_bf16);
                    }
                } else {
                    tc48::gdn_tc_scan_fused_ntl1_kernel<HV_T, C_T, FUSED_CONV, false, 3>
                        <<<HV_T, 256, tc48::kTcScanFusedNtl1Smem, s>>>(
                            state, h_or_qkv, conv_w, history, tsc.ti, tsc.te, tsc.sc, tsc.kq, tsc.pi,
                            y, z, gamma, eps, y16, ld16, t0, nch_sb, T, state_bf16);
                }
            } else if (use_dsmem) {
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = dim3(static_cast<unsigned>(n_scan), 1, 1);
                cfg.blockDim = dim3(128, 1, 1);
                cfg.dynamicSmemBytes = tc48::kTcScanFusedSmem;
                cfg.stream = s;
                cudaLaunchAttribute attr[1];
                attr[0].id = cudaLaunchAttributeClusterDimension;
                attr[0].val.clusterDim.x = 2;
                attr[0].val.clusterDim.y = 1;
                attr[0].val.clusterDim.z = 1;
                cfg.attrs = attr;
                cfg.numAttrs = 1;
                if (env_np == 2) {
                    cudaLaunchKernelEx(
                        &cfg, tc48::gdn_tc_scan_fused_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormDsmem, 2>,
                        state, h_or_qkv, conv_w, history, tsc.ti, tsc.te, tsc.sc, tsc.kq, tsc.pi,
                        y, z, gamma, eps, y16, ld16, tsc.rss_g, t0, nch_sb, T, state_bf16);
                } else {
                    cudaLaunchKernelEx(
                        &cfg, tc48::gdn_tc_scan_fused_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormDsmem, 3>,
                        state, h_or_qkv, conv_w, history, tsc.ti, tsc.te, tsc.sc, tsc.kq, tsc.pi,
                        y, z, gamma, eps, y16, ld16, tsc.rss_g, t0, nch_sb, T, state_bf16);
                }
            } else if (with_out) {
                tc48::gdn_tc_scan_fused_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormSb>
                    <<<n_scan, 128, tc48::kTcScanFusedSmem, s>>>(
                        state, h_or_qkv, conv_w, history, tsc.ti, tsc.te, tsc.sc, tsc.kq, tsc.pi,
                        y, z, gamma, eps, y16, ld16, tsc.rss_g, t0, nch_sb, T, state_bf16);
                const unsigned n_norm_blk = std::min<unsigned>(256u, static_cast<unsigned>((ntok * HV_T + 3) / 4));
                tc48::gdn_fp32_wy_norm_sb_kernel<HV_T>
                    <<<n_norm_blk, 128, 0, s>>>(
                        y, tsc.rss_g, z, gamma, eps, y16, ld16, t0, ntok);
            } else {
                tc48::gdn_tc_scan_fused_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormNone>
                    <<<n_scan, 128, tc48::kTcScanFusedSmem, s>>>(
                        state, h_or_qkv, conv_w, history, tsc.ti, tsc.te, tsc.sc, tsc.kq, tsc.pi,
                        y, z, gamma, eps, y16, ld16, tsc.rss_g, t0, nch_sb, T, state_bf16);
            }
        }
        if constexpr (FUSED_CONV) {
            gdn_conv_hist_kernel<C_T><<<C_T / 128, 128, 0, s>>>(history, h_or_qkv, T);
        }
        return true;
    }

    const tc48::GwyScratch sc = tc48::gdn_fp32_wy_scratch();
    if (sc.kq == nullptr) return false;
    int max_cta = 0;
    if (use_dsmem) {
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_cta, tc48::gdn_fp32_wy_persistent_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormDsmem>,
            128, tc48::kGwyScanSmemFull);
    } else if (with_out) {
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_cta, tc48::gdn_fp32_wy_persistent_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormL2>,
            128, tc48::kGwyScanSmemFull);
    } else {
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_cta, tc48::gdn_fp32_wy_persistent_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormNone>,
            128, tc48::kGwyScanSmemFull);
    }
    cudaGetLastError();

    const int cap = max_cta * sms;
    const int nch_total = static_cast<int>((T + tc48::GWY_CH - 1) / tc48::GWY_CH);

    static const int ring_env = [] {
        const char* v = std::getenv("SLENDER_GDN_FP32_WY_RING");
        return (v == nullptr || v[0] == '\0') ? -1 : (std::atoi(v) != 0 ? 1 : 0);
    }();
    // Persistent ring is optimal when >=16 spare CTAs (>=8 SMs) feed prep (e.g. 60-SM 4070 Ti);
    // on 36-SM cards (only 8 spare CTAs / 4 SMs), L2-resident 8-chunk (5.1 MiB) super-block lets prep use all 36 SMs!
    const bool use_ring = (ring_env > 0) ? (cap >= n_scan + 2)
                                         : (ring_env == 0 ? false : (cap >= n_scan + 16));

    if (use_ring) {
        // Persistent Producer-Consumer Ring (prep || scan, 100% deadlock-free because all n_prep + n_scan CTAs are co-resident!).
        int n_prep = 2;
        if (cap >= n_scan + 16) n_prep = 16;
        else if (cap >= n_scan + 8) n_prep = 8;
        else if (cap >= n_scan + 4) n_prep = 4;
        const int grid_x = n_prep + n_scan;
        if (use_dsmem) {
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = dim3(static_cast<unsigned>(grid_x), 1, 1);
            cfg.blockDim = dim3(128, 1, 1);
            cfg.dynamicSmemBytes = tc48::kGwyScanSmemFull;
            cfg.stream = s;
            cudaLaunchAttribute attr[1];
            attr[0].id = cudaLaunchAttributeClusterDimension;
            attr[0].val.clusterDim.x = 2;
            attr[0].val.clusterDim.y = 1;
            attr[0].val.clusterDim.z = 1;
            cfg.attrs = attr;
            cfg.numAttrs = 1;
            cudaLaunchKernelEx(
                &cfg, tc48::gdn_fp32_wy_persistent_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormDsmem>,
                state, h_or_qkv, conv_w, history, l2eps, gate, beta,
                sc.kq, sc.tp_t, sc.tp_p, sc.sc, sc.ready, sc.done,
                y, z, gamma, eps, y16, ld16, sc.rss_g, sc.rss_flag, int64_t{0},
                n_prep, nch_total, T, state_bf16);
        } else if (with_out) {
            const int64_t epoch = tc48::gdn_fp32_wy_next_epoch(dev, nch_total);
            tc48::gdn_fp32_wy_persistent_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormL2>
                <<<grid_x, 128, tc48::kGwyScanSmemFull, s>>>(
                    state, h_or_qkv, conv_w, history, l2eps, gate, beta,
                    sc.kq, sc.tp_t, sc.tp_p, sc.sc, sc.ready, sc.done,
                    y, z, gamma, eps, y16, ld16, sc.rss_g, sc.rss_flag, epoch,
                    n_prep, nch_total, T, state_bf16);
        } else {
            tc48::gdn_fp32_wy_persistent_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormNone>
                <<<grid_x, 128, tc48::kGwyScanSmemFull, s>>>(
                    state, h_or_qkv, conv_w, history, l2eps, gate, beta,
                    sc.kq, sc.tp_t, sc.tp_p, sc.sc, sc.ready, sc.done,
                    y, z, gamma, eps, y16, ld16, sc.rss_g, sc.rss_flag, int64_t{0},
                    n_prep, nch_total, T, state_bf16);
        }
    } else {
        // L2-resident 256-token (8-chunk, ~5.1 MiB << 32 MiB L2) super-block: full-GPU prep || L2-hot scan!
        constexpr int64_t kSbTok = (int64_t) tc48::GWY_SB_CH * tc48::GWY_CH;
        for (int64_t t0 = 0; t0 < T; t0 += kSbTok) {
            const int64_t ntok = std::min<int64_t>(kSbTok, T - t0);
            const int nch_sb = static_cast<int>((ntok + tc48::GWY_CH - 1) / tc48::GWY_CH);
            tc48::gdn_fp32_wy_prep_sb_kernel<HV_T, C_T, FUSED_CONV, false>
                <<<dim3(static_cast<unsigned>(nch_sb), HK), 128, tc48::kGwyPrepSmemFull, s>>>(
                    h_or_qkv, conv_w, history, l2eps, gate, beta,
                    sc.kq, sc.tp_t, sc.tp_p, sc.sc, t0, T);
            if (use_dsmem) {
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = dim3(static_cast<unsigned>(n_scan), 1, 1);
                cfg.blockDim = dim3(128, 1, 1);
                cfg.dynamicSmemBytes = tc48::kGwyScanSmemFull;
                cfg.stream = s;
                cudaLaunchAttribute attr[1];
                attr[0].id = cudaLaunchAttributeClusterDimension;
                attr[0].val.clusterDim.x = 2;
                attr[0].val.clusterDim.y = 1;
                attr[0].val.clusterDim.z = 1;
                cfg.attrs = attr;
                cfg.numAttrs = 1;
                cudaLaunchKernelEx(
                    &cfg, tc48::gdn_fp32_wy_scan_sb_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormDsmem, false>,
                    state, h_or_qkv, conv_w, history, sc.kq, sc.tp_t, sc.tp_p, sc.sc,
                    y, z, gamma, eps, y16, ld16, sc.rss_g, t0, nch_sb, T, state_bf16);
            } else if (with_out) {
                tc48::gdn_fp32_wy_scan_sb_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormSb, false>
                    <<<n_scan, 128, tc48::kGwyScanSmemFull, s>>>(
                        state, h_or_qkv, conv_w, history, sc.kq, sc.tp_t, sc.tp_p, sc.sc,
                        y, z, gamma, eps, y16, ld16, sc.rss_g, t0, nch_sb, T, state_bf16);
                const unsigned n_norm_blk = std::min<unsigned>(256u, static_cast<unsigned>((ntok * HV_T + 3) / 4));
                tc48::gdn_fp32_wy_norm_sb_kernel<HV_T>
                    <<<n_norm_blk, 128, 0, s>>>(
                        y, sc.rss_g, z, gamma, eps, y16, ld16, t0, ntok);
            } else {
                tc48::gdn_fp32_wy_scan_sb_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormNone, false>
                    <<<n_scan, 128, tc48::kGwyScanSmemFull, s>>>(
                        state, h_or_qkv, conv_w, history, sc.kq, sc.tp_t, sc.tp_p, sc.sc,
                        y, z, gamma, eps, y16, ld16, sc.rss_g, t0, nch_sb, T, state_bf16);
            }
        }
    }
    if constexpr (FUSED_CONV) {
        gdn_conv_hist_kernel<C_T><<<C_T / 128, 128, 0, s>>>(history, h_or_qkv, T);
    }
    return true;
#else
#if defined(SLENDER_HIP_GFX906)
    (void) history; (void) h_or_qkv; (void) conv_w; (void) hbuf; (void) l2eps; (void) state; (void) gate; (void) beta;
    (void) z; (void) gamma; (void) eps; (void) y; (void) y16; (void) s; (void) with_out; (void) state_bf16;
    return false;
#else
    // HIP RDNA2/3/4 (gfx103x / gfx11xx / gfx12xx):
    //   mode=1 (default, Pillar A14):
    //     - RDNA2 (gfx103x): IC-Hot Super-Block Deferred-Scale KH4C engine (0 hbuf/y HBM traffic, -25% VALU
    //       via exact deferred scale alpha, 2x fewer LDS ds_read_b128, 100% 1-cycle DPP, 0 B spills) + norm8_sb_flat!
    //     - RDNA3/4 (gfx11xx/gfx12xx): Exact 22-bit f16x3 WMMA CH=32 WY super-block (0 B spills) + norm8_sb!
    //   mode=4 (opt-in): Force Key-Head-Shared Exact 24-bit FP32 CH=32 WY on any RDNA2/3/4 GPU.
    //   mode=3 (A/B baseline): Legacy 1-token serial 128-WG Q/K-conv + kh2c_vconv + out_norm_fast.
    //   mode=2 (A/B fallback): Legacy NTL=4 Exact FP32 WY super-block.
    const char* st_env = std::getenv("SLENDER_GDN_STAGE_TIMING");
    const bool stage_timing = (st_env != nullptr && st_env[0] == '1');
    const int wy_mode = gdn_fp32_wy_mode();
    if (wy_mode == 3) {
        constexpr int VPK_T = HV_T / HK;
        cudaEvent_t e0{}, e1{}, e2{}, e3{}, e4{};
        if (stage_timing) {
            (void) cudaEventCreate(&e0); (void) cudaEventCreate(&e1); (void) cudaEventCreate(&e2);
            (void) cudaEventCreate(&e3); (void) cudaEventCreate(&e4);
            (void) cudaEventRecord(e0, s);
        }
        if constexpr (FUSED_CONV) {
            if (hbuf == nullptr) return false;
            const unsigned n_y = static_cast<unsigned>((T + 127) / 128);
            tc48::gdn_conv_qk_only_kernel<C_T>
                <<<dim3(2 * HK, n_y), 128, 0, s>>>(history, h_or_qkv, conv_w, hbuf, T, l2eps);
            if (stage_timing) (void) cudaEventRecord(e1, s);
            tc48::gdn_rec_kh2c_vconv_kernel<HV_T, C_T, true>
                <<<HK * 8, VPK_T * 32, 0, s>>>(
                    state, hbuf, h_or_qkv, conv_w, history, gate, beta, y, T, state_bf16);
        } else {
            if (stage_timing) (void) cudaEventRecord(e1, s);
            tc48::gdn_rec_kh2c_vconv_kernel<HV_T, C_T, false>
                <<<HK * 8, VPK_T * 32, 0, s>>>(
                    state, h_or_qkv, h_or_qkv, nullptr, nullptr, gate, beta, y, T, state_bf16);
        }
        if (stage_timing) (void) cudaEventRecord(e2, s);
        if (with_out) {
            const unsigned n_norm_blk = std::min<unsigned>(224u, static_cast<unsigned>((T * HV_T + 3) / 4));
            tc48::gdn_out_norm_fast_kernel<HV_T>
                <<<n_norm_blk, 128, 0, s>>>(y, z, gamma, eps, y16, ld16, T);
        }
        if (stage_timing) (void) cudaEventRecord(e3, s);
        if constexpr (FUSED_CONV) {
            gdn_conv_hist_kernel<C_T><<<C_T / 128, 128, 0, s>>>(history, h_or_qkv, T);
        }
        if (stage_timing) {
            (void) cudaEventRecord(e4, s);
            (void) cudaEventSynchronize(e4);
            float t_conv = 0, t_rec = 0, t_norm = 0, t_hist = 0, t_tot = 0;
            (void) cudaEventElapsedTime(&t_conv, e0, e1);
            (void) cudaEventElapsedTime(&t_rec, e1, e2);
            (void) cudaEventElapsedTime(&t_norm, e2, e3);
            (void) cudaEventElapsedTime(&t_hist, e3, e4);
            (void) cudaEventElapsedTime(&t_tot, e0, e4);
            std::fprintf(stderr, "GDN_STAGE mode=3 T=%lld conv_qk=%.3f ms kh2c=%.3f ms norm=%.3f ms hist=%.3f ms tot=%.3f ms\n",
                         (long long) T, t_conv, t_rec, t_norm, t_hist, t_tot);
            (void) cudaEventDestroy(e0); (void) cudaEventDestroy(e1); (void) cudaEventDestroy(e2);
            (void) cudaEventDestroy(e3); (void) cudaEventDestroy(e4);
        }
        return true;
    }
    if (wy_mode == 2) {
        const tc48::GwyScratch sc = tc48::gdn_fp32_wy_scratch();
        if (sc.kq == nullptr) return false;
        constexpr int64_t kSbTok = (int64_t) tc48::GWY_SB_CH * tc48::GWY_CH;
        const int n_scan = HV_T * 4;
        for (int64_t t0 = 0; t0 < T; t0 += kSbTok) {
            const int64_t ntok = std::min<int64_t>(kSbTok, T - t0);
            const int nch_sb = static_cast<int>((ntok + tc48::GWY_CH - 1) / tc48::GWY_CH);
            tc48::gdn_fp32_wy_prep_sb_kernel<HV_T, C_T, FUSED_CONV, /*COMPACT_PREP=*/true>
                <<<dim3(static_cast<unsigned>(nch_sb), HK), 128, tc48::kGwyPrepSmemCompact, s>>>(
                    h_or_qkv, conv_w, history, l2eps, gate, beta,
                    sc.kq, sc.tp_t, sc.tp_p, sc.sc, t0, T);
            if (with_out) {
                tc48::gdn_fp32_wy_scan_ntl4_sb_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormSb>
                    <<<n_scan, 128, tc48::kGwyScanNtl4Smem, s>>>(
                        state, h_or_qkv, conv_w, history, sc.kq, sc.tp_t, sc.tp_p, sc.sc,
                        y, sc.rss_g, t0, nch_sb, T, state_bf16);
                const unsigned n_norm_blk = std::min<unsigned>(112u, static_cast<unsigned>((ntok * HV_T + 3) / 4));
                tc48::gdn_fp32_wy_norm4_sb_kernel<HV_T>
                    <<<n_norm_blk, 128, 0, s>>>(
                        y, sc.rss_g, z, gamma, eps, y16, ld16, t0, ntok);
            } else {
                tc48::gdn_fp32_wy_scan_ntl4_sb_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormNone>
                    <<<n_scan, 128, tc48::kGwyScanNtl4Smem, s>>>(
                        state, h_or_qkv, conv_w, history, sc.kq, sc.tp_t, sc.tp_p, sc.sc,
                        y, sc.rss_g, t0, nch_sb, T, state_bf16);
            }
        }
        if constexpr (FUSED_CONV) {
            gdn_conv_hist_kernel<C_T><<<C_T / 128, 128, 0, s>>>(history, h_or_qkv, T);
        }
        return true;
    }

    static int cached_cus[64] = {};
    static int cached_wmma[64] = {};   // 0=unknown, 1=no, 2=yes
    if (cached_wmma[dev] == 0) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
            cached_cus[dev] = p.multiProcessorCount > 0 ? p.multiProcessorCount : 28;
            const bool is_w = slender::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName) ||
                              slender::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName);
            cached_wmma[dev] = is_w ? 2 : 1;
        } else {
            (void) cudaGetLastError();
            cached_cus[dev] = 28;
            cached_wmma[dev] = 1;
        }
    }
    const bool use_wmma = (wy_mode != 4) && (cached_wmma[dev] == 2);
    const unsigned norm_cap = static_cast<unsigned>(cached_cus[dev] * 8);
    constexpr int VPK_T = HV_T / HK;

    // RDNA2 (gfx103x) default path (wy_mode == 1 && !use_wmma): IC-Hot Super-Block Deferred-Scale KH4C engine!
    if (wy_mode == 1 && !use_wmma) {
        const unsigned n_kh = static_cast<unsigned>(HK * 8);
        const unsigned t_kh = static_cast<unsigned>(VPK_T * 32);
        if constexpr (!FUSED_CONV) {
            // Unfused recurrence (gdn_recurrence): read Q/K/V directly from h_or_qkv in a single pass!
            if (with_out) {
                const char* sb_env = std::getenv("SLENDER_GDN_SB_TOK");
                int want_sb = (sb_env != nullptr && sb_env[0] != '\0') ? std::atoi(sb_env) : 512;
                tc48::GwyHipKhScratch sc = tc48::gdn_hip_kh_scratch_sized(want_sb);
                if (sc.rss_g == nullptr) return false;
                for (int64_t t0 = 0; t0 < T; t0 += sc.sb_tok) {
                    const int64_t ntok = std::min<int64_t>(sc.sb_tok, T - t0);
                    tc48::gdn_hip_rec_kh4c_sb_kernel<HV_T, C_T, false, tc48::kGwyNormSb>
                        <<<n_kh, t_kh, 0, s>>>(
                            state, h_or_qkv, h_or_qkv, nullptr, nullptr, gate, beta,
                            y, sc.rss_g, t0, ntok, T, state_bf16);
                    const unsigned n_norm_blk = std::min<unsigned>(norm_cap, static_cast<unsigned>((ntok * HV_T + 3) / 4));
                    tc48::gdn_hip_norm8_sb_flat_kernel<HV_T>
                        <<<n_norm_blk, 128, 0, s>>>(
                            y, sc.rss_g, z, gamma, eps, y16, ld16, t0, ntok);
                }
            } else {
                tc48::gdn_hip_rec_kh4c_sb_kernel<HV_T, C_T, false, tc48::kGwyNormNone>
                    <<<n_kh, t_kh, 0, s>>>(
                        state, h_or_qkv, h_or_qkv, nullptr, nullptr, gate, beta,
                        y, nullptr, 0, T, T, state_bf16);
            }
            return true;
        } else {
            const char* sb_env = std::getenv("SLENDER_GDN_SB_TOK");
            int want_sb = (sb_env != nullptr && sb_env[0] != '\0') ? std::atoi(sb_env) : 512;
            if (want_sb < 64) want_sb = 512;
            if (want_sb > 1024) want_sb = 1024;
            tc48::GwyHipKhScratch sc = tc48::gdn_hip_kh_scratch_sized(want_sb);
            if (sc.sb_qk == nullptr && want_sb > 256) sc = tc48::gdn_hip_kh_scratch_sized(256);
            if (sc.sb_qk == nullptr) return false;

            float sum_conv = 0.0f, sum_rec = 0.0f, sum_norm = 0.0f, sum_hist = 0.0f;
            cudaEvent_t ev0{}, ev1{}, ev2{}, ev3{};
            if (stage_timing) {
                (void) cudaEventCreate(&ev0); (void) cudaEventCreate(&ev1);
                (void) cudaEventCreate(&ev2); (void) cudaEventCreate(&ev3);
            }

            for (int64_t t0 = 0; t0 < T; t0 += sc.sb_tok) {
                const int64_t ntok = std::min<int64_t>(sc.sb_tok, T - t0);
                const unsigned n_y = static_cast<unsigned>((ntok + 63) / 64);
                if (stage_timing) (void) cudaEventRecord(ev0, s);
                tc48::gdn_hip_conv_qk_sb_kernel<C_T>
                    <<<dim3(2 * HK, n_y), 128, 0, s>>>(history, h_or_qkv, conv_w, sc.sb_qk, t0, ntok, T, l2eps);
                if (stage_timing) (void) cudaEventRecord(ev1, s);
                if (with_out) {
                    tc48::gdn_hip_rec_kh4c_sb_kernel<HV_T, C_T, true, tc48::kGwyNormSb>
                        <<<n_kh, t_kh, 0, s>>>(
                            state, sc.sb_qk, h_or_qkv, conv_w, history, gate, beta,
                            y, sc.rss_g, t0, ntok, T, state_bf16);
                    if (stage_timing) (void) cudaEventRecord(ev2, s);
                    const unsigned n_norm_blk = std::min<unsigned>(norm_cap, static_cast<unsigned>((ntok * HV_T + 3) / 4));
                    tc48::gdn_hip_norm8_sb_flat_kernel<HV_T>
                        <<<n_norm_blk, 128, 0, s>>>(
                            y, sc.rss_g, z, gamma, eps, y16, ld16, t0, ntok);
                    if (stage_timing) (void) cudaEventRecord(ev3, s);
                } else {
                    tc48::gdn_hip_rec_kh4c_sb_kernel<HV_T, C_T, true, tc48::kGwyNormNone>
                        <<<n_kh, t_kh, 0, s>>>(
                            state, sc.sb_qk, h_or_qkv, conv_w, history, gate, beta,
                            y, nullptr, t0, ntok, T, state_bf16);
                    if (stage_timing) { (void) cudaEventRecord(ev2, s); (void) cudaEventRecord(ev3, s); }
                }
                if (stage_timing) {
                    (void) cudaEventSynchronize(ev3);
                    float a = 0, b = 0, c = 0;
                    (void) cudaEventElapsedTime(&a, ev0, ev1);
                    (void) cudaEventElapsedTime(&b, ev1, ev2);
                    (void) cudaEventElapsedTime(&c, ev2, ev3);
                    sum_conv += a; sum_rec += b; sum_norm += c;
                }
            }
            if (stage_timing) (void) cudaEventRecord(ev0, s);
            gdn_conv_hist_kernel<C_T><<<C_T / 128, 128, 0, s>>>(history, h_or_qkv, T);
            if (stage_timing) {
                (void) cudaEventRecord(ev1, s);
                (void) cudaEventSynchronize(ev1);
                (void) cudaEventElapsedTime(&sum_hist, ev0, ev1);
                std::fprintf(stderr, "GDN_STAGE mode=1_kh4c sb_tok=%d T=%lld conv_qk=%.3f ms kh4c=%.3f ms norm=%.3f ms hist=%.3f ms sum=%.3f ms\n",
                             sc.sb_tok, (long long) T, sum_conv, sum_rec, sum_norm, sum_hist,
                             sum_conv + sum_rec + sum_norm + sum_hist);
                (void) cudaEventDestroy(ev0); (void) cudaEventDestroy(ev1);
                (void) cudaEventDestroy(ev2); (void) cudaEventDestroy(ev3);
            }
            return true;
        }
    }

    // RDNA3/4 (gfx11xx/gfx12xx) WMMA CH=32 WY (mode=1) or opt-in FP32 CH=32 WY (mode=4):
    const char* sb_env = std::getenv("SLENDER_GDN_SB_CH");
    int want_sb = (sb_env != nullptr && sb_env[0] != '\0') ? std::atoi(sb_env) : 8;
    if (want_sb <= 0) want_sb = 8;
    if (want_sb > 16) want_sb = 16;
    tc48::GwyHipScratch sc = tc48::gdn_hip_wy_scratch_sized(want_sb);
    if (sc.kq == nullptr && want_sb > 8) sc = tc48::gdn_hip_wy_scratch_sized(8);
    if (sc.kq == nullptr) return false;

    const int64_t sb_tok = static_cast<int64_t>(sc.sb_ch) * tc48::GWY_CH;
    const unsigned n_scan_wmma = static_cast<unsigned>(HV_T * 8);
    const unsigned n_scan_kh = static_cast<unsigned>(HK * 8);
    const unsigned t_scan_kh = static_cast<unsigned>(VPK_T * 32);

    float sum_prep = 0.0f, sum_scan = 0.0f, sum_norm = 0.0f, sum_hist = 0.0f;
    cudaEvent_t ev0{}, ev1{}, ev2{}, ev3{};
    if (stage_timing) {
        (void) cudaEventCreate(&ev0); (void) cudaEventCreate(&ev1);
        (void) cudaEventCreate(&ev2); (void) cudaEventCreate(&ev3);
    }

    for (int64_t t0 = 0; t0 < T; t0 += sb_tok) {
        const int64_t ntok = std::min<int64_t>(sb_tok, T - t0);
        const int nch_sb = static_cast<int>((ntok + tc48::GWY_CH - 1) / tc48::GWY_CH);
        if (stage_timing) (void) cudaEventRecord(ev0, s);
        tc48::gdn_fp32_wy_prep_sb_kernel<HV_T, C_T, FUSED_CONV, /*COMPACT_PREP=*/true>
            <<<dim3(static_cast<unsigned>(nch_sb), HK), 128, tc48::kGwyPrepSmemCompact, s>>>(
                h_or_qkv, conv_w, history, l2eps, gate, beta,
                sc.kq, sc.tp_t, sc.tp_p, sc.sc, t0, T);
        if (stage_timing) (void) cudaEventRecord(ev1, s);
        if (with_out) {
            if (use_wmma) {
                tc48::gdn_hip_wy_scan_ntl8_wmma_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormSb>
                    <<<n_scan_wmma, 32, 0, s>>>(
                        state, h_or_qkv, conv_w, history, sc.kq, sc.tp_t, sc.tp_p, sc.sc,
                        y, sc.rss_g, t0, nch_sb, T, state_bf16);
            } else {
                tc48::gdn_hip_wy_scan_kh_fp32_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormSb>
                    <<<n_scan_kh, t_scan_kh, 0, s>>>(
                        state, h_or_qkv, conv_w, history, sc.kq, sc.tp_t, sc.tp_p, sc.sc,
                        y, sc.rss_g, t0, nch_sb, T, state_bf16);
            }
            if (stage_timing) (void) cudaEventRecord(ev2, s);
            const unsigned n_norm_blk = std::min<unsigned>(norm_cap, static_cast<unsigned>((ntok * HV_T + 3) / 4));
            tc48::gdn_hip_wy_norm8_sb_kernel<HV_T>
                <<<n_norm_blk, 128, 0, s>>>(
                    y, sc.rss_g, z, gamma, eps, y16, ld16, t0, ntok);
            if (stage_timing) (void) cudaEventRecord(ev3, s);
        } else {
            if (use_wmma) {
                tc48::gdn_hip_wy_scan_ntl8_wmma_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormNone>
                    <<<n_scan_wmma, 32, 0, s>>>(
                        state, h_or_qkv, conv_w, history, sc.kq, sc.tp_t, sc.tp_p, sc.sc,
                        y, sc.rss_g, t0, nch_sb, T, state_bf16);
            } else {
                tc48::gdn_hip_wy_scan_kh_fp32_kernel<HV_T, C_T, FUSED_CONV, tc48::kGwyNormNone>
                    <<<n_scan_kh, t_scan_kh, 0, s>>>(
                        state, h_or_qkv, conv_w, history, sc.kq, sc.tp_t, sc.tp_p, sc.sc,
                        y, sc.rss_g, t0, nch_sb, T, state_bf16);
            }
            if (stage_timing) { (void) cudaEventRecord(ev2, s); (void) cudaEventRecord(ev3, s); }
        }
        if (stage_timing) {
            (void) cudaEventSynchronize(ev3);
            float a = 0, b = 0, c = 0;
            (void) cudaEventElapsedTime(&a, ev0, ev1);
            (void) cudaEventElapsedTime(&b, ev1, ev2);
            (void) cudaEventElapsedTime(&c, ev2, ev3);
            sum_prep += a; sum_scan += b; sum_norm += c;
        }
    }
    if (stage_timing) (void) cudaEventRecord(ev0, s);
    if constexpr (FUSED_CONV) {
        gdn_conv_hist_kernel<C_T><<<C_T / 128, 128, 0, s>>>(history, h_or_qkv, T);
    }
    if (stage_timing) {
        (void) cudaEventRecord(ev1, s);
        (void) cudaEventSynchronize(ev1);
        (void) cudaEventElapsedTime(&sum_hist, ev0, ev1);
        std::fprintf(stderr, "GDN_STAGE mode=%d sb_ch=%d T=%lld prep=%.3f ms scan=%.3f ms norm=%.3f ms hist=%.3f ms sum=%.3f ms\n",
                     wy_mode, sc.sb_ch, (long long) T, sum_prep, sum_scan, sum_norm, sum_hist,
                     sum_prep + sum_scan + sum_norm + sum_hist);
        (void) cudaEventDestroy(ev0); (void) cudaEventDestroy(ev1);
        (void) cudaEventDestroy(ev2); (void) cudaEventDestroy(ev3);
    }
    return true;
#endif
#endif
}
template <int HV_T>
__global__ void __launch_bounds__(S) gdn_out_norm_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                         float eps, float* __restrict__ y, uint16_t* __restrict__ y16,
                                                         int64_t ld16) {
    __shared__ float wsum[4];
    const int64_t t = blockIdx.x;
    const int head = blockIdx.y, col = threadIdx.x;
    const size_t at = (size_t) t * HV_T * S + (size_t) head * S + col;
    const float oc = y[at];
    float sp = warp_sum(oc * oc);
    if ((col & 31) == 0) wsum[col >> 5] = sp;
    __syncthreads();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float v = oc * rsqrtf(ss / (float) S + eps) * gamma[col] * sigm(z[t * HV_T * S + head * S + col]);
    y16[(size_t) t * ld16 + (size_t) head * S + col] = hf(v);   // (the FP32 normalized value is not stored: nothing reads it)
}
#if !defined(__HIPCC__)
// 1 warp per (token, head) row, 4 warps (4 consecutive heads) per 128-thread block: zero __syncthreads(), zero SMEM,
// 4x fewer blocks, 4x ILP, identical 32-lane warp_sum quarters + left-to-right sum order (bitwise parity with gdn_out_norm_kernel).
template <int HV_T>
__global__ void __launch_bounds__(S) gdn_out_norm_warp4_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                               float eps, const float* __restrict__ y,
                                                               uint16_t* __restrict__ y16, int64_t ld16) {
    static_assert(S == 128 && (HV_T % 4) == 0, "gdn_out_norm_warp4_kernel: S=128 and HV%4==0");
    const int64_t t = blockIdx.x;
    const int head = (int) blockIdx.y * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const size_t base = (size_t) t * HV_T * S + (size_t) head * S + lane;
    const float o0 = y[base];
    const float o1 = y[base + 32];
    const float o2 = y[base + 64];
    const float o3 = y[base + 96];
    const float z0 = z[base];
    const float z1 = z[base + 32];
    const float z2 = z[base + 64];
    const float z3 = z[base + 96];
    const float sp0 = warp_sum(o0 * o0);
    const float sp1 = warp_sum(o1 * o1);
    const float sp2 = warp_sum(o2 * o2);
    const float sp3 = warp_sum(o3 * o3);
    const float ss = sp0 + sp1 + sp2 + sp3;
    const float rn = rsqrtf(ss / (float) S + eps);
    const size_t o16 = (size_t) t * ld16 + (size_t) head * S + lane;
    y16[o16]      = hf(o0 * rn * gamma[lane]      * sigm(z0));
    y16[o16 + 32] = hf(o1 * rn * gamma[lane + 32] * sigm(z1));
    y16[o16 + 64] = hf(o2 * rn * gamma[lane + 64] * sigm(z2));
    y16[o16 + 96] = hf(o3 * rn * gamma[lane + 96] * sigm(z3));
}
static bool gdn_norm_warp_ok() {
    static const int env = [] {
        const char* v = std::getenv("SLENDER_GDN_NORM_WARP");
        return (v == nullptr || v[0] == '\0') ? -1 : (v[0] != '0' ? 1 : 0);
    }();
    if (env >= 0) return env != 0;
    return cuda_device_cc() >= 80;
}
#endif

// ---------------------------------------------------------------- MoE
template <int REG, int K_USED>
__global__ void route_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ wout,
                             int64_t T) {
    const int64_t t = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    const float* lg = logits + t * (REG * 32);
    float v[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) v[i] = lg[lane + i * 32];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) mx = fmaxf(mx, v[i]);
    mx = warp_max(mx);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) { v[i] = expf(v[i] - mx); sum += v[i]; }
    const float rcp = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < REG; ++i) { v[i] *= rcp; if (isnan(v[i])) v[i] = -FLT_MAX; }
    float selected = 0.0f, selected_sum = 0.0f;
    int sel_id = 0;
#pragma unroll
    for (int rank = 0; rank < K_USED; ++rank) {
        float best = v[0];
        int ex = lane;
#pragma unroll
        for (int i = 1; i < REG; ++i) if (v[i] > best) { best = v[i]; ex = lane + i * 32; }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, m);
            const int oi = __shfl_xor_sync(0xffffffffu, ex, m);
            if (ob > best || (ob == best && oi < ex)) { best = ob; ex = oi; }
        }
        if ((ex & 31) == lane) {
            // Constant-index unrolled select keeps v[REG] 100% in registers (dynamic v[ex/32] forced local-memory spill)
            const int idx = ex >> 5;
#pragma unroll
            for (int i = 0; i < REG; ++i) if (i == idx) v[i] = -INFINITY;
            selected_sum += best;
        }
        if (rank == lane) { selected = best; sel_id = ex; }
    }
    selected_sum = fmaxf(warp_sum(selected_sum), 6.103515625e-5f);
    if (lane < K_USED) {
        ids[t * K_USED + lane] = sel_id;
        wout[t * K_USED + lane] = selected / selected_sum;
    }
}
// Slender blob: gate/up codes [2*FF][N/4 B], down codes [N][FF/4 B], gate/up scales [2*FF][N/64] f16, down scales [N][FF/64] f16
template <bool HALF, int N_T, int FF_T>
__global__ void blob_dequant_kernel(const uint8_t* __restrict__ blob, uint16_t* __restrict__ gu16,
                                    uint16_t* __restrict__ d16) {
    constexpr int FF2_T = 2 * FF_T, GU_B = N_T / 4, D_B = FF_T / 4, GU_S = N_T / 64, D_S = FF_T / 64;
    constexpr size_t O_D_CODES = (size_t) FF2_T * GU_B, O_GU_SC = O_D_CODES + (size_t) N_T * D_B,
                     O_D_SC = O_GU_SC + (size_t) FF2_T * GU_S * 2;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one thread per 4 weights (one code byte)
    const int64_t n_gu = (int64_t) FF2_T * GU_B, n_d = (int64_t) N_T * D_B;
    if (i < n_gu) {
        const int64_t row = i / GU_B, byte = i % GU_B;
        const uint8_t c = blob[row * GU_B + byte];
        const uint8_t* sp = blob + O_GU_SC + (size_t) (row * GU_S + (byte * 4) / 64) * 2;
        const float d = __half2float(__ushort_as_half((uint16_t) (sp[0] | (sp[1] << 8))));
        uint16_t* o = gu16 + row * N_T + byte * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) { const float v = (float) (((c >> (2 * k)) & 3) - 1) * d; o[k] = HALF ? hf(v) : bf(v); }
    } else if (i < n_gu + n_d) {
        const int64_t j = i - n_gu, row = j / D_B, byte = j % D_B;
        const uint8_t c = blob[O_D_CODES + row * D_B + byte];
        const uint8_t* sp = blob + O_D_SC + (size_t) (row * D_S + (byte * 4) / 64) * 2;
        const float d = __half2float(__ushort_as_half((uint16_t) (sp[0] | (sp[1] << 8))));
        uint16_t* o = d16 + row * FF_T + byte * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) { const float v = (float) (((c >> (2 * k)) & 3) - 1) * d; o[k] = HALF ? hf(v) : bf(v); }
    }
}
template <int FF_T>
__global__ void swiglu_il_kernel(const float* __restrict__ gu, uint16_t* __restrict__ h16, int64_t n) {
    constexpr int FF2_T = 2 * FF_T;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * FF_T) return;
    const int64_t r = i / FF_T, k = i % FF_T;
    const float g = gu[r * FF2_T + 2 * k], u = gu[r * FF2_T + 2 * k + 1];
    h16[i] = hf_sat(g / (1.0f + __expf(-g)) * u);
}
// The Volta prompt experts (gemm_iq_f16_grouped): SwiGLU of the gate/up product's rows (gate 0..n_ff, up n_ff..2 n_ff,
// or interleaved) to the FP16 input of the down product, saturated as swiglu_il_kernel
__global__ void swiglu_split_f16_kernel(const float* __restrict__ gu, uint16_t* __restrict__ h16, int64_t rows, int n_ff,
                                        bool interleaved) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n_ff) return;
    const int64_t r = i / n_ff, k = i % n_ff;
    const float* row = gu + r * 2 * n_ff;
    const float g = interleaved ? row[2 * k] : row[k], u = interleaved ? row[2 * k + 1] : row[n_ff + k];
    h16[i] = hf_sat(g / (1.0f + __expf(-g)) * u);
}
__global__ void swiglu_pair_kernel(const float* __restrict__ g, const float* __restrict__ u, uint16_t* __restrict__ h16,
                                   int64_t total) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float a = g[i];
    h16[i] = hf_sat(a / (1.0f + __expf(-a)) * u[i]);
}
__global__ void swiglu_pair4_kernel(const float4* __restrict__ g, const float4* __restrict__ u,
                                    uint2* __restrict__ h16, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 gv = g[i], uv = u[i];
    const uint16_t o0 = hf_sat(gv.x / (1.0f + __expf(-gv.x)) * uv.x);
    const uint16_t o1 = hf_sat(gv.y / (1.0f + __expf(-gv.y)) * uv.y);
    const uint16_t o2 = hf_sat(gv.z / (1.0f + __expf(-gv.z)) * uv.z);
    const uint16_t o3 = hf_sat(gv.w / (1.0f + __expf(-gv.w)) * uv.w);
    h16[i] = make_uint2((uint32_t) o0 | ((uint32_t) o1 << 16), (uint32_t) o2 | ((uint32_t) o3 << 16));
}
__global__ void gather_rows16_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ src,
                                     uint16_t* __restrict__ dst, int64_t n, int64_t width) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one uint4 (8 bf16)
    const int64_t per = width / 8;
    if (i >= n * per) return;
    const int64_t r = i / per, j = i % per;
    reinterpret_cast<uint4*>(dst)[r * per + j] = reinterpret_cast<const uint4*>(x)[(int64_t) src[r] * per + j];
}
template <int N_T, int K_USED>
__global__ void moe_combine_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                   const float* __restrict__ w, const float* __restrict__ shared,
                                   const float* __restrict__ sg, float* __restrict__ bo, int64_t T,
                                   const float* __restrict__ row_sd) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N_T) return;
    const int64_t t = i / N_T, d = i % N_T;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < K_USED; ++k) {
        const int64_t r = slot[t * K_USED + k];
        const float v = row_sd ? Dm[r * N_T + d] * row_sd[r] : Dm[r * N_T + d];   // the product scale_down_rows stored
        s = fmaf(w[t * K_USED + k], v, s);
    }
    bo[i] = s + shared[i] * sigm(sg[t]);
}
__global__ void moe_combine_dyn_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                       const float* __restrict__ w, const float* __restrict__ shared,
                                       const float* __restrict__ sg, float* __restrict__ bo, int64_t T,
                                       const float* __restrict__ row_sd, int n_embd, int k_used) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * n_embd) return;
    const int64_t t = i / n_embd, d = i % n_embd;
    float s = 0.0f;
    for (int k = 0; k < k_used; ++k) {
        const int64_t r = slot[t * k_used + k];
        const float v = row_sd ? Dm[r * n_embd + d] * row_sd[r] : Dm[r * n_embd + d];
        s = fmaf(w[t * k_used + k], v, s);
    }
    bo[i] = s + shared[i] * sigm(sg[t]);
}

// W (X5): four columns per thread, one float4 load per slot; the per-element expression and the k order are unchanged
// (bitwise equal to moe_combine_kernel). Needs 16-byte aligned Dm / shared / bo (N * 4 bytes per row is a multiple of 16).
template <int N_T, int K_USED>
__global__ void moe_combine4_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                    const float* __restrict__ w, const float4* __restrict__ shared,
                                    const float* __restrict__ sg, float4* __restrict__ bo, int64_t T,
                                    const float* __restrict__ row_sd) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // float4 index
    if (i >= T * (N_T / 4)) return;
    const int64_t t = i / (N_T / 4), d = (i % (N_T / 4)) * 4;
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v[K_USED];
    float ww[K_USED];
#pragma unroll
    for (int k = 0; k < K_USED; ++k) {
        ww[k] = w[t * K_USED + k];
        const int64_t r = slot[t * K_USED + k];
        v[k] = *reinterpret_cast<const float4*>(Dm + r * N_T + d);
        if (row_sd) {   // NVFP4 in MMQ: the row's s_down, as moe_combine_kernel applies it
            const float sd = row_sd[r];
            v[k] = make_float4(v[k].x * sd, v[k].y * sd, v[k].z * sd, v[k].w * sd);
        }
    }
#pragma unroll
    for (int k = 0; k < K_USED; ++k) {
        s.x = fmaf(ww[k], v[k].x, s.x); s.y = fmaf(ww[k], v[k].y, s.y);
        s.z = fmaf(ww[k], v[k].z, s.z); s.w = fmaf(ww[k], v[k].w, s.w);
    }
    const float g = sigm(sg[t]);
    const float4 sh = shared[i];
    bo[i] = make_float4(s.x + sh.x * g, s.y + sh.y * g, s.z + sh.z * g, s.w + sh.w * g);
}

template <int N_T>
__global__ void moe_shared_init_kernel(const float* __restrict__ shared, const float* __restrict__ sg,
                                       float* __restrict__ acc, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N_T) return;
    acc[i] = shared[i] * sigm(sg[i / N_T]);
}
// grid (n_u, ceil(N / 256)): one token of the group per block row, its rows summed in order
template <int N_T>
__global__ void moe_scatter_add_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ u_tok,
                                       const int32_t* __restrict__ u_off, const int32_t* __restrict__ u_rows,
                                       const float* __restrict__ u_w, float* __restrict__ acc) {
    const int64_t u = blockIdx.x;
    const int64_t d = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (d >= N_T) return;
    float s = 0.0f;
    for (int32_t j = u_off[u]; j < u_off[u + 1]; ++j) s = fmaf(u_w[j], Dm[(int64_t) u_rows[j] * N_T + d], s);
    acc[(int64_t) u_tok[u] * N_T + d] += s;
}
template <int N_T>
__global__ void moe_rows_scatter_add_kernel(float* __restrict__ acc, const float* __restrict__ rows,
                                            const int32_t* __restrict__ tok, const float* __restrict__ row_w,
                                            int64_t n_rows) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows * N_T) return;
    const int64_t r = i / N_T, d = i % N_T;
    atomicAdd(acc + (int64_t) tok[r] * N_T + d, row_w[r] * rows[i]);
}
__global__ void moe_rows_scatter_add_dyn_kernel(float* __restrict__ acc, const float* __restrict__ rows,
                                                const int32_t* __restrict__ tok, const float* __restrict__ row_w,
                                                int64_t n_rows, int n_embd) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows * n_embd) return;
    const int64_t r = i / n_embd, d = i % n_embd;
    atomicAdd(acc + (int64_t) tok[r] * n_embd + d, row_w[r] * rows[i]);
}

// ---- Layer-major GPU-side deterministic routing + float4 direct scatter-add (SLENDER_LM_GPU_ROUTE=1)
inline int lm_route_tile_count(int64_t rows) {
    int b = (int) ((rows + 1023) / 1024);
    if (b < 1) b = 1;
    if (b > 128) b = 128;
    return b;
}

__device__ __forceinline__ void lm_route_tile_range(int b, int B, int64_t rows, int64_t& i0, int64_t& i1) {
    const int64_t chunk = (rows + (int64_t) B - 1) / (int64_t) B;
    i0 = (int64_t) b * chunk;
    i1 = i0 + chunk;
    if (i0 > rows) i0 = rows;
    if (i1 > rows) i1 = rows;
}

// Phase 1a: per-tile shared histogram into block_hist[B * NE].
// Out-of-range detection is completed without global atomics or memset in lm_scan_hist_kernel (total_valid != rows).
__global__ void __launch_bounds__(256) lm_hist_tiles_kernel(const int32_t* __restrict__ ids, int64_t rows,
                                                            int32_t NE, int B, int32_t* __restrict__ block_hist) {
    extern __shared__ int32_t sh[];
    const int b = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    for (int e = tid; e <= NE; e += (int) blockDim.x) sh[e] = 0;
    __syncthreads();

    int64_t i0 = 0, i1 = 0;
    lm_route_tile_range(b, B, rows, i0, i1);
    for (int64_t i = i0 + tid; i < i1; i += (int64_t) blockDim.x) {
        const int32_t e = ids[i];
        if ((uint32_t) e < (uint32_t) NE) atomicAdd(&sh[e], 1);
        else atomicOr(&sh[NE], 1);
    }
    __syncthreads();

    int32_t* dst = block_hist + (size_t) b * (size_t) NE;
    for (int e = tid; e < NE; e += (int) blockDim.x) dst[e] = sh[e];
}

// Phase 1b: running exclusive prefix across tiles b=0..B-1 -> cnt_out[e], block-wide exclusive scan -> expert_off[e],
// add expert_off[e] into block_hist[b * NE + e], and set cnt_out[NE] = (total_valid != rows ? 1 : 0).
__global__ void __launch_bounds__(1024) lm_scan_hist_kernel(int32_t* __restrict__ block_hist,
                                                            int32_t* __restrict__ cnt_out,
                                                            int32_t NE, int B, int64_t rows) {
    const int tid = (int) threadIdx.x;
    int32_t total_e = 0;
    if (tid < NE) {
        for (int b = 0; b < B; ++b) {
            const size_t idx = (size_t) b * (size_t) NE + (size_t) tid;
            const int32_t c = block_hist[idx];
            block_hist[idx] = total_e;
            total_e += c;
        }
        cnt_out[tid] = total_e;
    }

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    __shared__ int32_t s_scan[1024];
    s_scan[tid] = (tid < NE) ? total_e : 0;
    __syncthreads();
    for (int step = 1; step < NE; step <<= 1) {
        const int32_t add = (tid >= step && tid < NE) ? s_scan[tid - step] : 0;
        __syncthreads();
        if (tid < NE) s_scan[tid] += add;
        __syncthreads();
    }
    const int32_t expert_off = (tid > 0 && tid < NE) ? s_scan[tid - 1] : 0;
    if (tid == 0) {
        const int32_t total_valid = (NE > 0) ? s_scan[NE - 1] : 0;
        cnt_out[NE] = ((int64_t) total_valid != rows) ? 1 : 0;
    }
#else
    __shared__ int32_t warp_tot[32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = (int) (blockDim.x >> 5);
    int32_t inc = total_e;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int32_t u = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= off) inc += u;
    }
    if (lane == 31) warp_tot[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        int32_t wv = (lane < nwarps) ? warp_tot[lane] : 0;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int32_t u = __shfl_up_sync(0xffffffffu, wv, off);
            if (lane >= off) wv += u;
        }
        if (lane < nwarps) warp_tot[lane] = wv;
    }
    __syncthreads();
    const int32_t warp_base = (warp > 0) ? warp_tot[warp - 1] : 0;
    const int32_t expert_off = warp_base + inc - total_e;
    if (tid == 0) {
        const int32_t total_valid = (nwarps > 0) ? warp_tot[nwarps - 1] : 0;
        cnt_out[NE] = ((int64_t) total_valid != rows) ? 1 : 0;
    }
#endif

    if (tid < NE) {
        for (int b = 0; b < B; ++b) {
            block_hist[(size_t) b * (size_t) NE + (size_t) tid] += expert_off;
        }
    }
}

// Phase 2a: deterministic per-tile warp scatter (1 warp/CTA, zero global atomics, exact ascending index order).
// Writes row_tok[pos] = (int32_t)(idx / K) and slot_sorted[idx] = pos (bit-for-bit identical to host counting sort).
template <int K_T>
__global__ void lm_scatter_det_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ block_hist,
                                      int64_t rows, int32_t K_dyn, int32_t NE, int B,
                                      int32_t* __restrict__ row_tok, int32_t* __restrict__ slot_sorted) {
    extern __shared__ int32_t smem_off[];
    const int b = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    const int32_t* bh = block_hist + (size_t) b * (size_t) NE;
    for (int e = lane; e < NE; e += 32) smem_off[e] = bh[e];
    __syncthreads();

    int64_t i0 = 0, i1 = 0;
    lm_route_tile_range(b, B, rows, i0, i1);
    for (int64_t p = i0; p < i1; p += 32) {
        const int64_t idx = p + lane;
        const bool in_bounds = (idx < i1);
        const int32_t e = in_bounds ? ids[idx] : -1;
        const bool valid = in_bounds && ((uint32_t) e < (uint32_t) NE);
        const int32_t key = valid ? e : -1;

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
        __shared__ int32_t s_key[32];
        s_key[lane] = key;
        __syncthreads();
        uint32_t m = 0u;
        for (int s = 0; s < 32; ++s) {
            if (s_key[s] == key) m |= (1u << s);
        }
        __syncthreads();
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        const uint32_t m = __match_any_sync(0xffffffffu, key);
#else
        uint32_t m = 0u;
        for (int s = 0; s < 32; ++s) {
            const int32_t other = __shfl_sync(0xffffffffu, key, s, 32);
            if (other == key) m |= (1u << s);
        }
#endif

        int32_t r = 0, cnt = 0, base = 0;
        if (valid) {
            r = __popc(m & ((1u << lane) - 1u));
            cnt = __popc(m);
            base = smem_off[e];
            const int32_t pos = base + r;
            int32_t tok = 0;
            if constexpr (K_T > 0) {
                tok = (int32_t) ((uint32_t) idx / (uint32_t) K_T);
            } else {
                tok = (int32_t) (idx / (int64_t) K_dyn);
            }
            row_tok[pos] = tok;
            slot_sorted[idx] = pos;
        }
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
        __syncthreads();
        if (valid && r == 0) smem_off[e] = base + cnt;
        __syncthreads();
#else
        __syncwarp(0xffffffffu);
        if (valid && r == 0) smem_off[e] = base + cnt;
        __syncwarp(0xffffffffu);
#endif
    }
}

__device__ __forceinline__ void lm_cswap(int32_t& s0, float& w0, int32_t& s1, float& w1) {
    if (s0 > s1) {
        const int32_t ts = s0; s0 = s1; s1 = ts;
        const float tw = w0; w0 = w1; w1 = tw;
    }
}

// Phase 2b: per-token ascending sort of (slot_sorted, w_sorted) in scalar registers (STACK 0 / LOCAL 0).
template <int K_T>
__global__ void __launch_bounds__(256) lm_sort_token_slots_kernel(int32_t* __restrict__ slot_sorted,
                                                                  const float* __restrict__ w_in,
                                                                  float* __restrict__ w_sorted, int64_t Sn) {
    const int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= Sn) return;
    int32_t* sp = slot_sorted + t * K_T;
    const float* wi = w_in + t * K_T;
    float* wo = w_sorted + t * K_T;

    if constexpr (K_T == 8) {
        int32_t s0 = sp[0], s1 = sp[1], s2 = sp[2], s3 = sp[3], s4 = sp[4], s5 = sp[5], s6 = sp[6], s7 = sp[7];
        float w0 = wi[0], w1 = wi[1], w2 = wi[2], w3 = wi[3], w4 = wi[4], w5 = wi[5], w6 = wi[6], w7 = wi[7];
        // Optimal 19-comparator sorting network (Zero-One verified)
        lm_cswap(s0, w0, s1, w1); lm_cswap(s2, w2, s3, w3); lm_cswap(s4, w4, s5, w5); lm_cswap(s6, w6, s7, w7);
        lm_cswap(s0, w0, s2, w2); lm_cswap(s1, w1, s3, w3); lm_cswap(s4, w4, s6, w6); lm_cswap(s5, w5, s7, w7);
        lm_cswap(s1, w1, s2, w2); lm_cswap(s5, w5, s6, w6);
        lm_cswap(s0, w0, s4, w4); lm_cswap(s2, w2, s6, w6); lm_cswap(s2, w2, s4, w4);
        lm_cswap(s1, w1, s5, w5); lm_cswap(s3, w3, s7, w7); lm_cswap(s3, w3, s5, w5);
        lm_cswap(s1, w1, s2, w2); lm_cswap(s3, w3, s4, w4); lm_cswap(s5, w5, s6, w6);
        sp[0] = s0; sp[1] = s1; sp[2] = s2; sp[3] = s3; sp[4] = s4; sp[5] = s5; sp[6] = s6; sp[7] = s7;
        wo[0] = w0; wo[1] = w1; wo[2] = w2; wo[3] = w3; wo[4] = w4; wo[5] = w5; wo[6] = w6; wo[7] = w7;
    } else if constexpr (K_T == 10) {
        int32_t s0 = sp[0], s1 = sp[1], s2 = sp[2], s3 = sp[3], s4 = sp[4];
        int32_t s5 = sp[5], s6 = sp[6], s7 = sp[7], s8 = sp[8], s9 = sp[9];
        float w0 = wi[0], w1 = wi[1], w2 = wi[2], w3 = wi[3], w4 = wi[4];
        float w5 = wi[5], w6 = wi[6], w7 = wi[7], w8 = wi[8], w9 = wi[9];
        // Optimal 29-comparator sorting network (Zero-One verified)
        lm_cswap(s4, w4, s9, w9); lm_cswap(s3, w3, s8, w8); lm_cswap(s2, w2, s7, w7); lm_cswap(s1, w1, s6, w6); lm_cswap(s0, w0, s5, w5);
        lm_cswap(s1, w1, s4, w4); lm_cswap(s6, w6, s9, w9); lm_cswap(s0, w0, s3, w3); lm_cswap(s5, w5, s8, w8);
        lm_cswap(s0, w0, s2, w2); lm_cswap(s3, w3, s6, w6); lm_cswap(s7, w7, s9, w9);
        lm_cswap(s0, w0, s1, w1); lm_cswap(s2, w2, s4, w4); lm_cswap(s5, w5, s7, w7); lm_cswap(s8, w8, s9, w9);
        lm_cswap(s1, w1, s2, w2); lm_cswap(s4, w4, s6, w6); lm_cswap(s7, w7, s8, w8); lm_cswap(s3, w3, s5, w5);
        lm_cswap(s2, w2, s5, w5); lm_cswap(s6, w6, s8, w8); lm_cswap(s1, w1, s3, w3); lm_cswap(s4, w4, s7, w7);
        lm_cswap(s2, w2, s3, w3); lm_cswap(s6, w6, s7, w7);
        lm_cswap(s3, w3, s4, w4); lm_cswap(s5, w5, s6, w6);
        lm_cswap(s4, w4, s5, w5);
        sp[0] = s0; sp[1] = s1; sp[2] = s2; sp[3] = s3; sp[4] = s4;
        sp[5] = s5; sp[6] = s6; sp[7] = s7; sp[8] = s8; sp[9] = s9;
        wo[0] = w0; wo[1] = w1; wo[2] = w2; wo[3] = w3; wo[4] = w4;
        wo[5] = w5; wo[6] = w6; wo[7] = w7; wo[8] = w8; wo[9] = w9;
    }
}

// Generic K <= 16 fallback using shared memory (zero local arrays -> STACK 0 / LOCAL 0).
__global__ void __launch_bounds__(128) lm_sort_token_slots_dyn_kernel(int32_t* __restrict__ slot_sorted,
                                                                      const float* __restrict__ w_in,
                                                                      float* __restrict__ w_sorted,
                                                                      int64_t Sn, int32_t K) {
    __shared__ int32_t sh_s[128 * 16];
    __shared__ float sh_w[128 * 16];
    const int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= Sn) return;
    int32_t* ls = sh_s + (int) threadIdx.x * 16;
    float* lw = sh_w + (int) threadIdx.x * 16;
    int32_t* sp = slot_sorted + t * K;
    const float* wi = w_in + t * K;
    float* wo = w_sorted + t * K;
    for (int k = 0; k < K; ++k) {
        ls[k] = sp[k];
        lw[k] = wi[k];
    }
    for (int i = 1; i < K; ++i) {
        const int32_t ks = ls[i];
        const float kw = lw[i];
        int j = i - 1;
        while (j >= 0 && ls[j] > ks) {
            ls[j + 1] = ls[j];
            lw[j + 1] = lw[j];
            --j;
        }
        ls[j + 1] = ks;
        lw[j + 1] = kw;
    }
    for (int k = 0; k < K; ++k) {
        sp[k] = ls[k];
        wo[k] = lw[k];
    }
}

// Direct float4-vectorized scatter-add for group [r0, r1): 1 CTA per token, 256 threads.
// Compacts hits in ascending order from slot_sorted/w_sorted and accumulates via component-wise fmaf from 0.0f,
// producing 0-ULP bit-identical results to moe_scatter_add_kernel.
template <int N_T, int K_T>
__global__ void __launch_bounds__(256) moe_scatter_add_direct_kernel(const float* __restrict__ Dm,
                                                                     const int32_t* __restrict__ slot_sorted,
                                                                     const float* __restrict__ w_sorted,
                                                                     int32_t r0, int32_t r1,
                                                                     float* __restrict__ acc) {
    __shared__ int32_t sh_r[K_T];
    __shared__ float sh_w[K_T];
    __shared__ int32_t sh_nhit;
    const int64_t t = (int64_t) blockIdx.x;
    const int tid = (int) threadIdx.x;

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    if (tid == 0) {
        int32_t nh = 0;
        for (int k = 0; k < K_T; ++k) {
            const int32_t s = slot_sorted[t * K_T + k];
            if (s >= r0 && s < r1) {
                sh_r[nh] = s - r0;
                sh_w[nh] = w_sorted[t * K_T + k];
                ++nh;
            }
        }
        sh_nhit = nh;
    }
#else
    if (tid < 32) {
        int32_t s = -1;
        bool hit = false;
        if (tid < K_T) {
            s = slot_sorted[t * K_T + tid];
            hit = (s >= r0 && s < r1);
        }
        const uint32_t mask = (uint32_t) __ballot_sync(0xffffffffu, hit);
        if (tid == 0) sh_nhit = __popc(mask);
        if (hit) {
            const int32_t idx = __popc(mask & ((1u << tid) - 1u));
            sh_r[idx] = s - r0;
            sh_w[idx] = w_sorted[t * K_T + tid];
        }
    }
#endif
    __syncthreads();
    const int32_t n_hit = sh_nhit;
    if (n_hit == 0) return;

    constexpr int N4 = N_T / 4;
    const float4* __restrict__ Dm4 = reinterpret_cast<const float4*>(Dm);
    float4* __restrict__ acc4 = reinterpret_cast<float4*>(acc + t * N_T);
    for (int c = tid; c < N4; c += 256) {
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = 0; i < n_hit; ++i) {
            const float w = sh_w[i];
            const float4 dv = Dm4[(int64_t) sh_r[i] * N4 + c];
            s.x = fmaf(w, dv.x, s.x);
            s.y = fmaf(w, dv.y, s.y);
            s.z = fmaf(w, dv.z, s.z);
            s.w = fmaf(w, dv.w, s.w);
        }
        float4 a = acc4[c];
        a.x += s.x;
        a.y += s.y;
        a.z += s.z;
        a.w += s.w;
        acc4[c] = a;
    }
}

// Generic scalar fallback for moe_scatter_add_direct (any N, K <= 16, or unaligned pointers).
__global__ void __launch_bounds__(256) moe_scatter_add_direct_dyn_kernel(const float* __restrict__ Dm,
                                                                         const int32_t* __restrict__ slot_sorted,
                                                                         const float* __restrict__ w_sorted,
                                                                         int32_t n_embd, int32_t K,
                                                                         int32_t r0, int32_t r1,
                                                                         float* __restrict__ acc) {
    __shared__ int32_t sh_r[16];
    __shared__ float sh_w[16];
    __shared__ int32_t sh_nhit;
    const int64_t t = (int64_t) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        int32_t nh = 0;
        for (int k = 0; k < K; ++k) {
            const int32_t s = slot_sorted[t * K + k];
            if (s >= r0 && s < r1) {
                sh_r[nh] = s - r0;
                sh_w[nh] = w_sorted[t * K + k];
                ++nh;
            }
        }
        sh_nhit = nh;
    }
    __syncthreads();
    const int32_t n_hit = sh_nhit;
    if (n_hit == 0) return;

    float* acc_t = acc + t * (int64_t) n_embd;
    for (int d = tid; d < n_embd; d += 256) {
        float s = 0.0f;
        for (int i = 0; i < n_hit; ++i) s = fmaf(sh_w[i], Dm[(int64_t) sh_r[i] * n_embd + d], s);
        acc_t[d] += s;
    }
}

// ---------------------------------------------------------------- QSA helpers
__global__ void rms_rows_kernel(float* __restrict__ x, const float* __restrict__ w, int64_t cols, int64_t ld, float eps) {
    __shared__ float sh[32];
    float* r = x + (int64_t) blockIdx.x * ld;
    float ss = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) ss += r[c] * r[c];
    const float s = rsqrtf(block_sum(ss, sh) / (float) cols + eps);
    __syncthreads();
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) r[c] = s * r[c] * w[c];
}
// TAB (#280, SLENDER_ROPE_TABLE=1): the angles from the session's float64 table.  The host launches <false> whenever
// no table applies - the default - so the default kernel is 0.1.31's code exactly (the table read is not in it;
// with it merely skipped at run time, the compiled default path changed its results).
template <bool TAB>
__global__ void rope_kernel(float* __restrict__ x, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
                            float theta_scale, float freq_scale, float corr_low, float corr_high,
                            float ext_factor, float mscale, const int32_t* __restrict__ mtab,
                            slender::kernels::RopeTab rt) {
    const int64_t row = blockIdx.x;             // t * heads + h
    const int pair = threadIdx.x;               // 0..31
    const int64_t t = row / heads, h = row % heads;
    float* p = x + t * ld + h * dim;
    float c, s;
    if (!(TAB && slender::kernels::rope_tab_cs(rt, slender::kernels::mrope_pos(mtab, (int) (pos0 + t), pair), pair, c,
                                              s))) {
        const float theta_extrap =
            (float) slender::kernels::mrope_pos(mtab, (int) (pos0 + t), pair) * powf(theta_scale, (float) pair);
        slender::kernels::rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale,
                                           pair, c, s);
    }
    const float a = p[pair], b = p[pair + 32];
    p[pair] = a * c - b * s;
    p[pair + 32] = a * s + b * c;
}
// SLENDER_QSA_FUSE_NR (default on, =0 runs the chain below as before): rms_rows_kernel + rope_kernel (+ split_q_kernel for
// the query) in ONE pass over a head's row.  The same arithmetic in the same order as the pair: the sum of squares goes
// through the same block_sum, the scaled value is (s * x) * w as a float (the pair stored it and reloaded it), and a
// rotated pair is rotated with rope_kernel's own expressions.  What changes is the traffic: the q chain read and wrote
// the 24 heads' rows four times (split, norm read, norm write, rope read/write), this reads the source once and writes
// the result once, and the rope runs in the block that already holds the row instead of 32-thread blocks.
// Idea: halo-box/strix-llama.cpp #213 ("fused RMS norm + multi-section RoPE", MIT, The ggml authors); the kernel is ours.
// in[t * in_ts + h * in_hs + d] -> out[t * out_ts + h * dim + d]; in and out may be the same buffer (a block reads its whole
// row before it writes).  dim <= 256 and >= 64; the first 64 dims are rotated (pair, pair + 32).
template <bool TAB>
__global__ void __launch_bounds__(256) rms_rope_rows_kernel(const float* in, int64_t in_ts, int64_t in_hs, float* out,
                                                            int64_t out_ts, const float* __restrict__ w, int64_t heads,
                                                            int64_t dim, float eps, int64_t pos0, float theta_scale,
                                                            float freq_scale, float corr_low, float corr_high,
                                                            float ext_factor, float mscale, const int32_t* __restrict__ mtab,
                                                            slender::kernels::RopeTab rt) {
    __shared__ float sh[32];
    __shared__ float sv[256];
    const int64_t row = blockIdx.x;             // t * heads + h
    const int64_t t = row / heads, h = row % heads;
    const int tid = threadIdx.x;
    const float x = tid < dim ? in[t * in_ts + h * in_hs + tid] : 0.0f;
    // rms_rows_kernel: ss += r[c] * r[c] from 0, one column a thread (dim <= 256) = the rounded square.  The empty asm makes the
    // square a value the compiler cannot fold into the first add of block_sum's butterfly (it did: fma(x, x, other lane's
    // square) is another rounding than the sum of two rounded squares; hip_qsa_nr_parity found it on gfx1151, and __fmul_rn
    // does not stop it: it compiles to the same v_fmac).
    float ss = x * x;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(ss));
#endif
    const float sc = rsqrtf(block_sum(ss, sh) / (float) dim + eps);
    if (tid < dim) sv[tid] = sc * x * w[tid];
    __syncthreads();
    float* o = out + t * out_ts + h * dim;
    if (tid < 32) {                             // rope_kernel: one thread a (pair, pair + 32)
        const int pair = tid;
        float c, s;
        if (!(TAB && slender::kernels::rope_tab_cs(rt, slender::kernels::mrope_pos(mtab, (int) (pos0 + t), pair), pair, c,
                                                  s))) {
            const float theta_extrap =
                (float) slender::kernels::mrope_pos(mtab, (int) (pos0 + t), pair) * powf(theta_scale, (float) pair);
            slender::kernels::rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale,
                                               pair, c, s);
        }
        const float a = sv[pair], b = sv[pair + 32];
        o[pair] = a * c - b * s;
        o[pair + 32] = a * s + b * c;
    } else if (tid >= 64 && tid < dim) {
        o[tid] = sv[tid];
    }
}
// SLENDER_PF_QSA_FUSE_NR (default 1, =0 disables): single-launch fused QSA prefill norm + partial RoPE for Q (with
// split_q), K, and Indexer Q. One block per token for T >= 256 computes the rotary cos/sin table once per token and
// reuses norm weights in registers across all heads; one block per (token, head) for T < 256 keeps small-T occupancy.
template <bool TAB>
__global__ void __launch_bounds__(256) qsa_norm_rope_prefill_tok_kernel(
    const float* __restrict__ q_full, float* __restrict__ q_out, const float* __restrict__ wq, int64_t n_q_heads,
    float* __restrict__ k_io, const float* __restrict__ wk, int64_t n_kv_heads, int64_t head_dim,
    float* __restrict__ q_idx_io, const float* __restrict__ wiq, int64_t n_idx_heads, int64_t idx_head_dim,
    int rotary_dim, float eps, int64_t pos0, float theta_scale, float freq_scale, float corr_low, float corr_high,
    float ext_factor, float mscale, const int32_t* __restrict__ mtab, slender::kernels::RopeTab rt) {
    __shared__ float sh[32];
    __shared__ float sv[128];
    const int64_t t = blockIdx.x;
    const int tid = threadIdx.x;
    const int half_r = rotary_dim >> 1;

    float rc = 1.0f, rs = 0.0f;
    if (tid < half_r) {
        const int pair = tid;
        if (!(TAB && slender::kernels::rope_tab_cs(rt, slender::kernels::mrope_pos(mtab, (int) (pos0 + t), pair), pair,
                                                  rc, rs))) {
            const float theta_extrap =
                (float) slender::kernels::mrope_pos(mtab, (int) (pos0 + t), pair) * powf(theta_scale, (float) pair);
            slender::kernels::rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale,
                                               pair, rc, rs);
        }
    }

    if (k_io != nullptr && wk != nullptr && n_kv_heads > 0) {
        const float w_d = tid < head_dim ? wk[tid] : 0.0f;
        const int64_t base = t * n_kv_heads * head_dim;
        for (int64_t h = 0; h < n_kv_heads; ++h) {
            float* row_p = k_io + base + h * head_dim;
            const float x = tid < head_dim ? row_p[tid] : 0.0f;
            float ss = x * x;
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(ss));
#endif
            const float sc = rsqrtf(block_sum(ss, sh) / (float) head_dim + eps);
            const float y = tid < head_dim ? (sc * x * w_d) : 0.0f;
            if (tid < rotary_dim) sv[tid] = y;
            else if (tid < head_dim) row_p[tid] = y;
            __syncthreads();
            if (tid < half_r) {
                const float a = sv[tid], b = sv[tid + half_r];
                row_p[tid] = a * rc - b * rs;
                row_p[tid + half_r] = a * rs + b * rc;
            }
        }
    }

    if (q_full != nullptr && q_out != nullptr && wq != nullptr && n_q_heads > 0) {
        const float w_d = tid < head_dim ? wq[tid] : 0.0f;
        const int64_t qf_base = t * n_q_heads * (2 * head_dim);
        const int64_t qo_base = t * n_q_heads * head_dim;
        for (int64_t h = 0; h < n_q_heads; ++h) {
            const float* in_p = q_full + qf_base + h * (2 * head_dim);
            float* out_p = q_out + qo_base + h * head_dim;
            const float x = tid < head_dim ? in_p[tid] : 0.0f;
            float ss = x * x;
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(ss));
#endif
            const float sc = rsqrtf(block_sum(ss, sh) / (float) head_dim + eps);
            const float y = tid < head_dim ? (sc * x * w_d) : 0.0f;
            if (tid < rotary_dim) sv[tid] = y;
            else if (tid < head_dim) out_p[tid] = y;
            __syncthreads();
            if (tid < half_r) {
                const float a = sv[tid], b = sv[tid + half_r];
                out_p[tid] = a * rc - b * rs;
                out_p[tid + half_r] = a * rs + b * rc;
            }
        }
    }

    if (q_idx_io != nullptr && wiq != nullptr && n_idx_heads > 0) {
        const float w_d = tid < idx_head_dim ? wiq[tid] : 0.0f;
        const int64_t base = t * n_idx_heads * idx_head_dim;
        for (int64_t h = 0; h < n_idx_heads; ++h) {
            float* row_p = q_idx_io + base + h * idx_head_dim;
            const float x = tid < idx_head_dim ? row_p[tid] : 0.0f;
            float ss = x * x;
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(ss));
#endif
            const float sc = rsqrtf(block_sum(ss, sh) / (float) idx_head_dim + eps);
            const float y = tid < idx_head_dim ? (sc * x * w_d) : 0.0f;
            if (tid < rotary_dim) sv[tid] = y;
            else if (tid < idx_head_dim) row_p[tid] = y;
            __syncthreads();
            if (tid < half_r) {
                const float a = sv[tid], b = sv[tid + half_r];
                row_p[tid] = a * rc - b * rs;
                row_p[tid + half_r] = a * rs + b * rc;
            }
        }
    }
}

template <bool TAB>
__global__ void __launch_bounds__(256) qsa_norm_rope_prefill_head_kernel(
    const float* __restrict__ q_full, float* __restrict__ q_out, const float* __restrict__ wq, int64_t n_q_active,
    float* __restrict__ k_io, const float* __restrict__ wk, int64_t n_k_active, int64_t head_dim,
    float* __restrict__ q_idx_io, const float* __restrict__ wiq, int64_t n_idx_active, int64_t idx_head_dim,
    int rotary_dim, float eps, int64_t pos0, float theta_scale, float freq_scale, float corr_low, float corr_high,
    float ext_factor, float mscale, const int32_t* __restrict__ mtab, slender::kernels::RopeTab rt) {
    __shared__ float sh[32];
    __shared__ float sv[128];
    const int64_t t = blockIdx.x;
    const int64_t g = blockIdx.y;
    const int tid = threadIdx.x;
    const int half_r = rotary_dim >> 1;

    const float* in_p = nullptr;
    float* out_p = nullptr;
    const float* w_p = nullptr;
    int64_t dim = 0;
    if (g < n_q_active) {
        const int64_t h = g;
        in_p = q_full + t * n_q_active * (2 * head_dim) + h * (2 * head_dim);
        out_p = q_out + t * n_q_active * head_dim + h * head_dim;
        w_p = wq;
        dim = head_dim;
    } else if (g < n_q_active + n_k_active) {
        const int64_t h = g - n_q_active;
        float* kp = k_io + t * n_k_active * head_dim + h * head_dim;
        in_p = kp;
        out_p = kp;
        w_p = wk;
        dim = head_dim;
    } else {
        const int64_t h = g - n_q_active - n_k_active;
        float* ip = q_idx_io + t * n_idx_active * idx_head_dim + h * idx_head_dim;
        in_p = ip;
        out_p = ip;
        w_p = wiq;
        dim = idx_head_dim;
    }

    const float x = tid < dim ? in_p[tid] : 0.0f;
    float ss = x * x;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(ss));
#endif
    const float sc = rsqrtf(block_sum(ss, sh) / (float) dim + eps);
    const float y = tid < dim ? (sc * x * w_p[tid]) : 0.0f;
    if (tid < rotary_dim) sv[tid] = y;
    else if (tid < dim) out_p[tid] = y;
    __syncthreads();
    if (tid < half_r) {
        const int pair = tid;
        float c, s;
        if (!(TAB && slender::kernels::rope_tab_cs(rt, slender::kernels::mrope_pos(mtab, (int) (pos0 + t), pair), pair,
                                                  c, s))) {
            const float theta_extrap =
                (float) slender::kernels::mrope_pos(mtab, (int) (pos0 + t), pair) * powf(theta_scale, (float) pair);
            slender::kernels::rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale,
                                               pair, c, s);
        }
        const float a = sv[pair], b = sv[pair + half_r];
        out_p[pair] = a * c - b * s;
        out_p[pair + half_r] = a * s + b * c;
    }
}
template <int NH_T>
__global__ void split_q_kernel(const float* __restrict__ qf, float* __restrict__ q, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * NH_T * 256) return;
    const int64_t t = i / (NH_T * 256), h = (i / 256) % NH_T, d = i % 256;
    q[i] = qf[t * NH_T * 512 + h * 512 + d];
}
template <int NH_T>
__global__ void gate_attn_kernel(const float* __restrict__ a, const float* __restrict__ qf, uint16_t* __restrict__ o16,
                                 int64_t T, int64_t ld16) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * NH_T * 256) return;
    const int64_t t = i / (NH_T * 256), h = (i / 256) % NH_T, d = i % 256;
    o16[t * ld16 + h * 256 + d] = hf(a[i] * (1.0f / (1.0f + expf(-qf[t * NH_T * 512 + h * 512 + 256 + d]))));
}

// one block per (token, kv head, 64-value group); 64 threads. KV streaming: the pool page only if the block is
// resident (table >= 0), and the host copy and the prompt path's staging pool (both identity layout) when given.
__global__ void kv_append_kernel(const float* __restrict__ K, const float* __restrict__ V, int64_t pos0,
                                 const int32_t* __restrict__ table, int64_t page_size, uint16_t* k_pool,
                                 uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
                                 slender::kernels::KvHostPools host, slender::kernels::KvHostPools stage) {
    const int64_t t = blockIdx.x;
    const int kvh = blockIdx.y, g = blockIdx.z >> 1;
    const bool is_v = (blockIdx.z & 1) != 0;
    const int d = g * 64 + threadIdx.x;
    const float x = (is_v ? V : K)[t * 512 + kvh * 256 + d];
    const int64_t pos = pos0 + t;
    const int64_t page = table[pos / page_size];
    const int64_t row = (page * 2 + kvh) * page_size + pos % page_size;
    const int64_t row_id = ((pos / page_size) * 2 + kvh) * page_size + pos % page_size;
    if (k_pool != nullptr) {
        const uint16_t h = hf(x);
        if (page >= 0) (is_v ? v_pool : k_pool)[row * 256 + d] = h;
        if (host.k_pool != nullptr) (is_v ? host.v_pool : host.k_pool)[row_id * 256 + d] = h;
        if (stage.k_pool != nullptr) (is_v ? stage.v_pool : stage.k_pool)[row_id * 256 + d] = h;
        return;
    }
    float a = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    __shared__ float wm[2];
    if ((threadIdx.x & 31) == 0) wm[threadIdx.x >> 5] = a;
    __syncthreads();
    const float amax = fmaxf(wm[0], wm[1]);
    const uint16_t sb = hf(amax / 127.0f);
    const float sf = __half2float(__ushort_as_half(sb));
    int q = 0;
    if (sf > 0.0f) { q = __float2int_rn(x / sf); q = q < -127 ? -127 : (q > 127 ? 127 : q); }
    if (page >= 0) {
        (is_v ? v_q : k_q)[row * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? v_scale : k_scale)[row * 4 + g] = sb;
    }
    if (host.k_q != nullptr) {
        (is_v ? host.v_q : host.k_q)[row_id * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? host.v_scale : host.k_scale)[row_id * 4 + g] = sb;
    }
    if (stage.k_q != nullptr) {
        (is_v ? stage.v_q : stage.k_q)[row_id * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? stage.v_scale : stage.k_scale)[row_id * 4 + g] = sb;
    }
}
__global__ void to_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
#if defined(__HIPCC__)
        y[i] = hf_sat(x[i]);   // saturated and counted like every other FP16 image (the hc / embedding image on gfx103x)
#else
        y[i] = hf(x[i]);       // CUDA: as it was
#endif
}
__global__ void round_f16_kernel(const float* __restrict__ x, float* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = __half2float(__float2half_rn(x[i]));
}
__global__ void to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, uint16_t* __restrict__ ylo,
                               int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const uint16_t h = act16(x[i]);
        y[i] = h;
        if (ylo) ylo[i] = bf_lo(x[i], h);
    }
}

// S23 (opt-in SLENDER_HC_UPMIX=1, gfx11): the hyper-connection read's up projection with gr_mix_r as its epilogue.  The
// up GEMM's FP32 output `gated` (T x 10240: 671 MB per 16K chunk) is never written or read back: a block computes a
// tile of 64 tokens x 64 columns for all 4 streams on the matrix cores (BF16 in, FP32 accumulate over K = 320; the
// lo16 and w_up tiles staged in LDS), and each lane already holds the 4 streams' values of its (token, column) - the
// mix (x_c = R * rs * w, sum of x_c * sigmoid(gated_c), / 4) runs in registers, in gr_mix_r_kernel's order.  The
// GEMM sums K in another order than hipBLASLt: rounding-level, hence opt-in and quality-gated.
#if defined(__HIPCC__)
// =================================================================================================
// Pillar A11 (HIP Wave32): Native RDNA2 (v_dot2_f32_f16) & RDNA3/4 (WMMA BF16) Fused HC Prefill
//   - gr_down_silu / gr_down_silu_q8_0 (AoS Q8_0, SoA Q8S, BF16 -> fused SiLU -> lo16)
//   - gr_upmix / gr_upmix_q8_0         (AoS Q8_0, SoA Q8S, BF16 -> fused gr_mix_r -> mixed/16/h)
// Eliminates hc_bf16_view lazy hipMalloc + 80x dequants + m.gated + gr_mix_r HBM roundtrips.
// =================================================================================================
#if (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__)) && \
    __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32)
#define SLENDER_HC_HIP_W11 1
#else
#define SLENDER_HC_HIP_W11 0
#endif

#if (defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12)
#define SLENDER_HC_HIP_W12 1
#else
#define SLENDER_HC_HIP_W12 0
#endif

#define SLENDER_HC_HIP_WMMA (SLENDER_HC_HIP_W11 || SLENDER_HC_HIP_W12)

typedef _Float16 hc_f16x2 __attribute__((ext_vector_type(2)));
#if SLENDER_HC_HIP_W11
constexpr int kHcWmmaKL = 16;
#else
constexpr int kHcWmmaKL = 8;
#endif
typedef __bf16 hc_wbf_t __attribute__((ext_vector_type(kHcWmmaKL)));
typedef float hc_wf8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float hc_fdot2_u32(uint32_t a_bits, uint32_t b_bits, float c) {
    hc_f16x2 a, b;
    __builtin_memcpy(&a, &a_bits, sizeof(a));
    __builtin_memcpy(&b, &b_bits, sizeof(b));
#if (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
     defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_fdot2)
    return __builtin_amdgcn_fdot2(a, b, c, false);
#else
    return fmaf(static_cast<float>(a[1]), static_cast<float>(b[1]),
                fmaf(static_cast<float>(a[0]), static_cast<float>(b[0]), c));
#endif
}

__device__ __forceinline__ uint32_t hc_bf16x2_to_f16x2_u32(uint32_t b2) {
    float f0 = __uint_as_float(b2 << 16);
    float f1 = __uint_as_float(b2 & 0xFFFF0000u);
    f0 = fminf(fmaxf(f0, -65504.0f), 65504.0f);
    f1 = fminf(fmaxf(f1, -65504.0f), 65504.0f);
    const hc_f16x2 h = {static_cast<_Float16>(f0), static_cast<_Float16>(f1)};
    uint32_t u;
    __builtin_memcpy(&u, &h, sizeof(u));
    return u;
}

// 0-ULP exact int8 [-128, 127] -> FP16 pair unpack (Q8_0 scale d is applied in FP32 after the 32-elem block dot).
__device__ __forceinline__ void hc_q8_u32_to_raw_f16x2(uint32_t w, uint32_t& out0, uint32_t& out1) {
    const hc_f16x2 h0 = {
        static_cast<_Float16>(static_cast<int8_t>(w & 0xFFu)),
        static_cast<_Float16>(static_cast<int8_t>((w >> 8) & 0xFFu)),
    };
    const hc_f16x2 h1 = {
        static_cast<_Float16>(static_cast<int8_t>((w >> 16) & 0xFFu)),
        static_cast<_Float16>(static_cast<int8_t>(w >> 24)),
    };
    __builtin_memcpy(&out0, &h0, sizeof(out0));
    __builtin_memcpy(&out1, &h1, sizeof(out1));
}

__device__ __forceinline__ void hc_q8_u32_to_bf16x2(uint32_t w, float d_f, uint32_t& out0, uint32_t& out1) {
    const uint16_t b0 = bf(d_f * static_cast<float>(static_cast<int8_t>(w & 0xFFu)));
    const uint16_t b1 = bf(d_f * static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)));
    const uint16_t b2 = bf(d_f * static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)));
    const uint16_t b3 = bf(d_f * static_cast<float>(static_cast<int8_t>(w >> 24)));
    out0 = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
    out1 = static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16);
}

// 4-byte-aligned loader for 16 int8 codes (half=0 or half=1) + fp16 scale d of a 34-byte AoS block_q8_0.
// Requires K_T % 64 == 0 so row stride (K_T/32)*34 is a multiple of 4 bytes and base is 4-byte aligned.
template <int K_T>
__device__ __forceinline__ void hc_load_q8_half_aos(const uint8_t* base, int64_t row, int blk, int half,
                                                    uint16_t& d_bits, uint4& q4) {
    static_assert((K_T % 64) == 0, "hc_load_q8_half_aos requires K_T % 64 == 0");
    constexpr size_t kRowBytes = static_cast<size_t>(K_T / 32) * 34u;
    const uint8_t* bp = base + static_cast<size_t>(row) * kRowBytes + static_cast<size_t>(blk) * 34u;
    d_bits = __ldg(reinterpret_cast<const uint16_t*>(bp));
    if ((blk & 1) != 0) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(bp + 2 + half * 16);
        q4 = make_uint4(__ldg(p + 0), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
    } else if (half == 0) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(bp);
        const uint32_t w0 = __ldg(p + 0);
        const uint32_t w1 = __ldg(p + 1);
        const uint32_t w2 = __ldg(p + 2);
        const uint32_t w3 = __ldg(p + 3);
        const uint32_t w4 = __ldg(p + 4);
        q4 = make_uint4((w0 >> 16) | (w1 << 16), (w1 >> 16) | (w2 << 16),
                        (w2 >> 16) | (w3 << 16), (w3 >> 16) | (w4 << 16));
    } else {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(bp + 16);
        const uint32_t w0 = __ldg(p + 0);
        const uint32_t w1 = __ldg(p + 1);
        const uint32_t w2 = __ldg(p + 2);
        const uint32_t w3 = __ldg(p + 3);
        const uint32_t w4 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(bp + 32)));
        q4 = make_uint4((w0 >> 16) | (w1 << 16), (w1 >> 16) | (w2 << 16),
                        (w2 >> 16) | (w3 << 16), (w3 >> 16) | (w4 << 16));
    }
}

__device__ __forceinline__ hc_wf8_t hc_wmma_bf16(const uint16_t* a_ptr, const uint16_t* b_ptr, hc_wf8_t c) {
#if SLENDER_HC_HIP_W11
    hc_wbf_t af, bf_v;
    __builtin_memcpy(&af, a_ptr, sizeof(af));
    __builtin_memcpy(&bf_v, b_ptr, sizeof(bf_v));
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf_v, c);
#elif SLENDER_HC_HIP_W12
    hc_wbf_t af, bf_v;
    __builtin_memcpy(&af, a_ptr, sizeof(af));
    __builtin_memcpy(&bf_v, b_ptr, sizeof(bf_v));
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf_v, c);
#else
    (void) a_ptr; (void) b_ptr;
    return c;
#endif
}

// =================================================================================================
// Kernel 1 (RDNA2 Wave32 fdot2): gr_down_silu_rdna2_hip_kernel
//   BM = 64, BN = 64, BK = 32 (1 Q8_0 block), 128 threads (4 wave32s, 8x4 outputs/thread = 32 acc).
//   Double-buffered 0-bank-conflict LDS: sA[2][16][68] + sB[2][16][68] = 17,408 B (3 blocks/CU).
//   Inner loop: 3 ds_read_b128 -> 32 v_dot2_f32_f16 (64 FLOPs) -> 100% VALU compute-bound, 0 spills.
// =================================================================================================
template <int N_T, int LR_T, bool W_Q8_0, bool W_Q8S, bool SPLIT_K>
__global__ void __launch_bounds__(128, 3) gr_down_silu_rdna2_hip_kernel(
    const uint16_t* __restrict__ xn16,
    const void* __restrict__ wd_raw,
    uint16_t* __restrict__ lo16,
    float* __restrict__ split_buf,
    int64_t T, int64_t ldx, int split_k,
    const uint16_t* __restrict__ wd_d) {
    constexpr int D_T = N_T * HC;
    constexpr int kBM = 64, kBN = 64, kBK = 32, kBK2 = 16, kPad = 68;
    constexpr int kTotalBlks = D_T / kBK;

    __shared__ __align__(16) uint32_t sA[2][kBK2][kPad];
    __shared__ __align__(16) uint32_t sB[2][kBK2][kPad];
    __shared__ __align__(16) float sD[W_Q8_0 ? 2 : 1][W_Q8_0 ? kBN : 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int bn = static_cast<int>(blockIdx.x) * kBN;
    const int64_t bm = static_cast<int64_t>(blockIdx.y) * kBM;
    const int sk_id = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;

    const int blks_per_split = SPLIT_K ? (kTotalBlks / split_k) : kTotalBlks;
    const int blk0 = sk_id * blks_per_split;
    const int blk1 = blk0 + blks_per_split;

    // 4 wave32s: 2 along M (32 rows/wave) x 2 along N (32 cols/wave).
    // Within wave32: lm = lane >> 3 (0..3, 8 rows/lane as 2x4), ln = lane & 7 (0..7, 4 cols/lane).
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int lm = lane >> 3;
    const int ln = lane & 7;
    const int m_off0 = wm * 32 + lm * 4;
    const int m_off1 = m_off0 + 16;
    const int n_off = wn * 32 + ln * 4;

    // Loader mapping: 128 threads -> 64 rows x 2 halves (16 elements per thread per K-block).
    const int lr = tid >> 1;   // 0..63
    const int lh = tid & 1;    // 0 or 1
    const int64_t ga_row = bm + lr;
    const bool valid_a = (ga_row < T);
    const uint16_t* a_row_ptr = valid_a ? (xn16 + ga_row * ldx + lh * 16) : nullptr;
    const int64_t gb_row = bn + lr;

    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    }

    struct RawTile {
        uint4 a0, a1;
        uint4 b0;
        uint4 b1;
        uint16_t d_bits;
    };

    auto fetch_tile = [&](int blk) -> RawTile {
        RawTile r{};
        const int k0 = blk * kBK;
        if (valid_a) {
            const uint4* ap = reinterpret_cast<const uint4*>(a_row_ptr + k0);
            r.a0 = __ldg(ap + 0);
            r.a1 = __ldg(ap + 1);
        } else {
            r.a0 = make_uint4(0u, 0u, 0u, 0u);
            r.a1 = make_uint4(0u, 0u, 0u, 0u);
        }
        if constexpr (!W_Q8_0) {
            const uint4* bp = reinterpret_cast<const uint4*>(
                static_cast<const uint16_t*>(wd_raw) + static_cast<size_t>(gb_row) * D_T + k0 + lh * 16);
            r.b0 = __ldg(bp + 0);
            r.b1 = __ldg(bp + 1);
            r.d_bits = 0u;
        } else if constexpr (W_Q8S) {
            const int8_t* qp = static_cast<const int8_t*>(wd_raw) + static_cast<size_t>(gb_row) * D_T + k0 + lh * 16;
            r.b0 = __ldg(reinterpret_cast<const uint4*>(qp));
            r.d_bits = (lh == 0) ? __ldg(wd_d + static_cast<size_t>(gb_row) * kTotalBlks + blk) : 0u;
        } else {
            hc_load_q8_half_aos<D_T>(static_cast<const uint8_t*>(wd_raw), gb_row, blk, lh, r.d_bits, r.b0);
        }
        return r;
    };

    auto store_lds = [&](int buf, const RawTile& r) {
        const int k2 = lh * 8;
        sA[buf][k2 + 0][lr] = hc_bf16x2_to_f16x2_u32(r.a0.x);
        sA[buf][k2 + 1][lr] = hc_bf16x2_to_f16x2_u32(r.a0.y);
        sA[buf][k2 + 2][lr] = hc_bf16x2_to_f16x2_u32(r.a0.z);
        sA[buf][k2 + 3][lr] = hc_bf16x2_to_f16x2_u32(r.a0.w);
        sA[buf][k2 + 4][lr] = hc_bf16x2_to_f16x2_u32(r.a1.x);
        sA[buf][k2 + 5][lr] = hc_bf16x2_to_f16x2_u32(r.a1.y);
        sA[buf][k2 + 6][lr] = hc_bf16x2_to_f16x2_u32(r.a1.z);
        sA[buf][k2 + 7][lr] = hc_bf16x2_to_f16x2_u32(r.a1.w);
        if constexpr (!W_Q8_0) {
            sB[buf][k2 + 0][lr] = hc_bf16x2_to_f16x2_u32(r.b0.x);
            sB[buf][k2 + 1][lr] = hc_bf16x2_to_f16x2_u32(r.b0.y);
            sB[buf][k2 + 2][lr] = hc_bf16x2_to_f16x2_u32(r.b0.z);
            sB[buf][k2 + 3][lr] = hc_bf16x2_to_f16x2_u32(r.b0.w);
            sB[buf][k2 + 4][lr] = hc_bf16x2_to_f16x2_u32(r.b1.x);
            sB[buf][k2 + 5][lr] = hc_bf16x2_to_f16x2_u32(r.b1.y);
            sB[buf][k2 + 6][lr] = hc_bf16x2_to_f16x2_u32(r.b1.z);
            sB[buf][k2 + 7][lr] = hc_bf16x2_to_f16x2_u32(r.b1.w);
        } else {
            if (lh == 0) sD[buf][lr] = __half2float(__ushort_as_half(r.d_bits));
            uint32_t u0, u1;
            hc_q8_u32_to_raw_f16x2(r.b0.x, u0, u1); sB[buf][k2 + 0][lr] = u0; sB[buf][k2 + 1][lr] = u1;
            hc_q8_u32_to_raw_f16x2(r.b0.y, u0, u1); sB[buf][k2 + 2][lr] = u0; sB[buf][k2 + 3][lr] = u1;
            hc_q8_u32_to_raw_f16x2(r.b0.z, u0, u1); sB[buf][k2 + 4][lr] = u0; sB[buf][k2 + 5][lr] = u1;
            hc_q8_u32_to_raw_f16x2(r.b0.w, u0, u1); sB[buf][k2 + 6][lr] = u0; sB[buf][k2 + 7][lr] = u1;
        }
    };

    if (blk0 < blk1) {
        store_lds(0, fetch_tile(blk0));
    }
    __syncthreads();

    int buf = 0;
    for (int blk = blk0; blk < blk1; ++blk) {
        RawTile nxt{};
        const bool has_next = (blk + 1 < blk1);
        if (has_next) nxt = fetch_tile(blk + 1);

        if constexpr (!W_Q8_0) {
#pragma unroll 1
            for (int kk = 0; kk < kBK2; ++kk) {
                const uint4 a0 = *reinterpret_cast<const uint4*>(&sA[buf][kk][m_off0]);
                const uint4 a1 = *reinterpret_cast<const uint4*>(&sA[buf][kk][m_off1]);
                const uint4 b0 = *reinterpret_cast<const uint4*>(&sB[buf][kk][n_off]);
                const uint32_t av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                const uint32_t bv[4] = {b0.x, b0.y, b0.z, b0.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc[i][j] = hc_fdot2_u32(av[i], bv[j], acc[i][j]);
                    }
                }
            }
        } else {
            float bacc[8][4];
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) bacc[i][j] = 0.0f;
#pragma unroll 1
            for (int kk = 0; kk < kBK2; ++kk) {
                const uint4 a0 = *reinterpret_cast<const uint4*>(&sA[buf][kk][m_off0]);
                const uint4 a1 = *reinterpret_cast<const uint4*>(&sA[buf][kk][m_off1]);
                const uint4 b0 = *reinterpret_cast<const uint4*>(&sB[buf][kk][n_off]);
                const uint32_t av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                const uint32_t bv[4] = {b0.x, b0.y, b0.z, b0.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        bacc[i][j] = hc_fdot2_u32(av[i], bv[j], bacc[i][j]);
                    }
                }
            }
            const float4 d4 = *reinterpret_cast<const float4*>(&sD[buf][n_off]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i][0] = fmaf(d4.x, bacc[i][0], acc[i][0]);
                acc[i][1] = fmaf(d4.y, bacc[i][1], acc[i][1]);
                acc[i][2] = fmaf(d4.z, bacc[i][2], acc[i][2]);
                acc[i][3] = fmaf(d4.w, bacc[i][3], acc[i][3]);
            }
        }

        if (has_next) {
            buf ^= 1;
            store_lds(buf, nxt);
            __syncthreads();
        }
    }

    const int64_t m_base[2] = {bm + m_off0, bm + m_off1};
    const int col0 = bn + n_off;
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int ii = 0; ii < 4; ++ii) {
            const int64_t row = m_base[im] + ii;
            if (row >= T) continue;
            const int i = im * 4 + ii;
            if constexpr (SPLIT_K) {
                float* dst = split_buf + (static_cast<size_t>(sk_id) * static_cast<size_t>(T) + static_cast<size_t>(row)) * LR_T + col0;
                *reinterpret_cast<float4*>(dst) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            } else {
                const float x0 = acc[i][0] / static_cast<float>(HC);
                const float x1 = acc[i][1] / static_cast<float>(HC);
                const float x2 = acc[i][2] / static_cast<float>(HC);
                const float x3 = acc[i][3] / static_cast<float>(HC);
                const uint16_t h0 = act16(x0 / (1.0f + __expf(-x0)));
                const uint16_t h1 = act16(x1 / (1.0f + __expf(-x1)));
                const uint16_t h2 = act16(x2 / (1.0f + __expf(-x2)));
                const uint16_t h3 = act16(x3 / (1.0f + __expf(-x3)));
                uint2* dst = reinterpret_cast<uint2*>(lo16 + static_cast<size_t>(row) * LR_T + col0);
                *dst = make_uint2(static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                                  static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
            }
        }
    }
}

// =================================================================================================
// Kernel 1b (RDNA3/4 WMMA BF16): gr_down_silu_wmma_hip_kernel
//   BM = 64, BN = 64, BK = 32, 128 threads (4 wave32s, 2x2 16x16 WMMA tiles/wave).
// =================================================================================================
template <int N_T, int LR_T, bool W_Q8_0, bool W_Q8S, bool SPLIT_K>
__global__ void __launch_bounds__(128, 3) gr_down_silu_wmma_hip_kernel(
    const uint16_t* __restrict__ xn16,
    const void* __restrict__ wd_raw,
    uint16_t* __restrict__ lo16,
    float* __restrict__ split_buf,
    int64_t T, int64_t ldx, int split_k,
    const uint16_t* __restrict__ wd_d) {
#if SLENDER_HC_HIP_WMMA
    constexpr int D_T = N_T * HC;
    constexpr int kBM = 64, kBN = 64, kBK = 32, kStr = kBK + 8;
    constexpr int kTotalBlks = D_T / kBK;

    __shared__ __align__(16) uint16_t sA[2][kBM][kStr];
    __shared__ __align__(16) uint16_t sB[2][kBN][kStr];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
#if SLENDER_HC_HIP_W11
    const int k_sub = 0;
#else
    const int k_sub = hi * 8;
#endif

    const int bn = static_cast<int>(blockIdx.x) * kBN;
    const int64_t bm = static_cast<int64_t>(blockIdx.y) * kBM;
    const int sk_id = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
    const int blks_per_split = SPLIT_K ? (kTotalBlks / split_k) : kTotalBlks;
    const int blk0 = sk_id * blks_per_split;
    const int blk1 = blk0 + blks_per_split;

    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int lr = tid >> 1;
    const int lh = tid & 1;
    const int64_t ga_row = bm + lr;
    const bool valid_a = (ga_row < T);
    const int64_t gb_row = bn + lr;

    hc_wf8_t acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[i][j] = hc_wf8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto stage = [&](int buf, int blk) {
        const int k0 = blk * kBK;
        if (valid_a) {
            const uint4* ap = reinterpret_cast<const uint4*>(xn16 + ga_row * ldx + k0 + lh * 16);
            *reinterpret_cast<uint4*>(&sA[buf][lr][lh * 16 + 0]) = __ldg(ap + 0);
            *reinterpret_cast<uint4*>(&sA[buf][lr][lh * 16 + 8]) = __ldg(ap + 1);
        } else {
            *reinterpret_cast<uint4*>(&sA[buf][lr][lh * 16 + 0]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sA[buf][lr][lh * 16 + 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if constexpr (!W_Q8_0) {
            const uint4* bp = reinterpret_cast<const uint4*>(
                static_cast<const uint16_t*>(wd_raw) + static_cast<size_t>(gb_row) * D_T + k0 + lh * 16);
            *reinterpret_cast<uint4*>(&sB[buf][lr][lh * 16 + 0]) = __ldg(bp + 0);
            *reinterpret_cast<uint4*>(&sB[buf][lr][lh * 16 + 8]) = __ldg(bp + 1);
        } else {
            uint16_t d_bits = 0u;
            uint4 q4{};
            if constexpr (W_Q8S) {
                const int8_t* qp = static_cast<const int8_t*>(wd_raw) + static_cast<size_t>(gb_row) * D_T + k0 + lh * 16;
                q4 = __ldg(reinterpret_cast<const uint4*>(qp));
                d_bits = __ldg(wd_d + static_cast<size_t>(gb_row) * kTotalBlks + blk);
            } else {
                hc_load_q8_half_aos<D_T>(static_cast<const uint8_t*>(wd_raw), gb_row, blk, lh, d_bits, q4);
            }
            const float d_f = __half2float(__ushort_as_half(d_bits));
            uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
            hc_q8_u32_to_bf16x2(q4.x, d_f, u0, u1);
            hc_q8_u32_to_bf16x2(q4.y, d_f, u2, u3);
            hc_q8_u32_to_bf16x2(q4.z, d_f, u4, u5);
            hc_q8_u32_to_bf16x2(q4.w, d_f, u6, u7);
            *reinterpret_cast<uint4*>(&sB[buf][lr][lh * 16 + 0]) = make_uint4(u0, u1, u2, u3);
            *reinterpret_cast<uint4*>(&sB[buf][lr][lh * 16 + 8]) = make_uint4(u4, u5, u6, u7);
        }
    };

    if (blk0 < blk1) stage(0, blk0);
    __syncthreads();
    int buf = 0;
    for (int blk = blk0; blk < blk1; ++blk) {
        const int nxt = buf ^ 1;
        if (blk + 1 < blk1) stage(nxt, blk + 1);
#pragma unroll
        for (int ks = 0; ks < kBK; ks += 16) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const uint16_t* ap = &sA[buf][wm * 32 + mt * 16 + l16][ks + k_sub];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const uint16_t* bp = &sB[buf][wn * 32 + nt * 16 + l16][ks + k_sub];
                    acc[mt][nt] = hc_wmma_bf16(ap, bp, acc[mt][nt]);
                }
            }
        }
        if (blk + 1 < blk1) {
            __syncthreads();
            buf = nxt;
        }
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col = bn + wn * 32 + nt * 16 + l16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#if SLENDER_HC_HIP_W11
                const int64_t row = bm + wm * 32 + mt * 16 + 2 * i + hi;
#else
                const int64_t row = bm + wm * 32 + mt * 16 + hi * 8 + i;
#endif
                if (row >= T) continue;
                const float v = acc[mt][nt][i];
                if constexpr (SPLIT_K) {
                    split_buf[(static_cast<size_t>(sk_id) * static_cast<size_t>(T) + static_cast<size_t>(row)) * LR_T + col] = v;
                } else {
                    const float x = v / static_cast<float>(HC);
                    lo16[static_cast<size_t>(row) * LR_T + col] = act16(x / (1.0f + __expf(-x)));
                }
            }
        }
    }
#else
    (void) xn16; (void) wd_raw; (void) lo16; (void) split_buf; (void) T; (void) ldx; (void) split_k; (void) wd_d;
#endif
}

__global__ void __launch_bounds__(256) gr_silu_splitk_reduce_hip_kernel(
    const float* __restrict__ split_buf, uint16_t* __restrict__ lo16, int64_t n4, int split_k) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4* p0 = reinterpret_cast<const float4*>(split_buf);
    float4 s = __ldg(p0 + i);
#pragma unroll 1
    for (int k = 1; k < split_k; ++k) {
        const float4 v = __ldg(p0 + static_cast<size_t>(k) * static_cast<size_t>(n4) + i);
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    const float x0 = s.x / static_cast<float>(HC);
    const float x1 = s.y / static_cast<float>(HC);
    const float x2 = s.z / static_cast<float>(HC);
    const float x3 = s.w / static_cast<float>(HC);
    const uint16_t h0 = act16(x0 / (1.0f + __expf(-x0)));
    const uint16_t h1 = act16(x1 / (1.0f + __expf(-x1)));
    const uint16_t h2 = act16(x2 / (1.0f + __expf(-x2)));
    const uint16_t h3 = act16(x3 / (1.0f + __expf(-x3)));
    reinterpret_cast<uint2*>(lo16)[i] =
        make_uint2(static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                   static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
}

// =================================================================================================
// Kernel 2 (RDNA2 Wave32 fdot2): gr_upmix_rdna2_hip_kernel
//   BM = 64 tokens x BD = 32 cols x HC = 4 streams, BK = 32 (1 Q8_0 block), 256 threads (8 wave32s).
//   Each thread owns 4 tokens x 4 streams x 2 contiguous D cols = 32 acc VGPRs.
//   Double-buffered 0-bank-conflict LDS: sA[2][16][68] + sB[2][16][2][64] = 25,088 B (2 blocks/CU).
//   Inner loop: 3 ds_read_b128 -> 32 v_dot2_f32_f16 (64 FLOPs) -> 100% VALU compute-bound, 0 spills.
//   Epilogue: 128B coalesced float2 R & w_norm loads, exact gr_mix_r order, 0 m.gated traffic!
// =================================================================================================
template <int N_T, int LR_T, bool W_Q8_0, bool W_Q8S>
__global__ void __launch_bounds__(256, 2) gr_upmix_rdna2_hip_kernel(
    const uint16_t* __restrict__ lo16,
    const void* __restrict__ wu_raw,
    const float* __restrict__ R,
    const float* __restrict__ rs,
    const float* __restrict__ w,
    float* __restrict__ mixed,
    uint16_t* __restrict__ mixed16,
    uint16_t* __restrict__ mixed_h,
    int64_t T,
    const uint16_t* __restrict__ wu_d) {
    constexpr int D_T = N_T * HC;
    constexpr int kBM = 64, kBD = 32, kBK = 32, kBK2 = 16, kAPad = 68;
    constexpr int kTotalBlks = LR_T / kBK;

    __shared__ __align__(16) uint32_t sA[2][kBK2][kAPad];
    __shared__ __align__(16) uint32_t sB[2][kBK2][2][64];
    __shared__ __align__(16) float sD[W_Q8_0 ? 2 : 1][W_Q8_0 ? 2 : 1][W_Q8_0 ? 64 : 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Column-tile fastest so concurrent WGs share lo16 and R rows in L2/Infinity Cache.
    const int d0 = static_cast<int>(blockIdx.x) * kBD;
    const int64_t t0 = static_cast<int64_t>(blockIdx.y) * kBM;

    // 8 wave32s along M (8 tokens/wave); within wave: lm = lane >> 4 (0..1, 4 tokens), ld = lane & 15 (0..15, 2 cols).
    const int lm = lane >> 4;
    const int ld = lane & 15;
    const int m_off = warp * 8 + lm * 4;
    const int d_col = d0 + ld * 2;

    // Loader A: 256 threads -> 64 rows x 4 quarters (8 BF16 = 1 uint4 per thread).
    const int ar = tid >> 2;   // 0..63
    const int aq = tid & 3;    // 0..3
    const int64_t ga_row = t0 + ar;
    const bool valid_a = (ga_row < T);
    const uint16_t* a_row_ptr = valid_a ? (lo16 + ga_row * LR_T + aq * 8) : nullptr;

    // Loader B: 256 threads -> 128 weight rows (4 streams x 32 cols) x 2 halves (16 elements per thread).
    const int br = tid >> 1;      // 0..127
    const int bh = tid & 1;       // 0 or 1
    const int c_b = br >> 5;      // 0..3
    const int dd_b = br & 31;     // 0..31
    const int half_c = c_b >> 1;  // 0 (c=0,1) or 1 (c=2,3)
    const int b_slot = (dd_b >> 1) * 4 + (c_b & 1) * 2 + (dd_b & 1);
    const int64_t gb_row = static_cast<int64_t>(c_b) * N_T + d0 + dd_b;

    float acc[4][4][2];
#pragma unroll
    for (int tm = 0; tm < 4; ++tm)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            acc[tm][c][0] = 0.0f;
            acc[tm][c][1] = 0.0f;
        }

    struct RawTile {
        uint4 a;
        uint4 b0, b1;
        uint16_t d_bits;
    };

    auto fetch_tile = [&](int blk) -> RawTile {
        RawTile r{};
        const int k0 = blk * kBK;
        r.a = valid_a ? __ldg(reinterpret_cast<const uint4*>(a_row_ptr + k0)) : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (!W_Q8_0) {
            const uint4* bp = reinterpret_cast<const uint4*>(
                static_cast<const uint16_t*>(wu_raw) + static_cast<size_t>(gb_row) * LR_T + k0 + bh * 16);
            r.b0 = __ldg(bp + 0);
            r.b1 = __ldg(bp + 1);
            r.d_bits = 0u;
        } else if constexpr (W_Q8S) {
            const int8_t* qp = static_cast<const int8_t*>(wu_raw) + static_cast<size_t>(gb_row) * LR_T + k0 + bh * 16;
            r.b0 = __ldg(reinterpret_cast<const uint4*>(qp));
            r.d_bits = (bh == 0) ? __ldg(wu_d + static_cast<size_t>(gb_row) * kTotalBlks + blk) : 0u;
        } else {
            hc_load_q8_half_aos<LR_T>(static_cast<const uint8_t*>(wu_raw), gb_row, blk, bh, r.d_bits, r.b0);
        }
        return r;
    };

    auto store_lds = [&](int buf, const RawTile& r) {
        const int ak2 = aq * 4;
        sA[buf][ak2 + 0][ar] = hc_bf16x2_to_f16x2_u32(r.a.x);
        sA[buf][ak2 + 1][ar] = hc_bf16x2_to_f16x2_u32(r.a.y);
        sA[buf][ak2 + 2][ar] = hc_bf16x2_to_f16x2_u32(r.a.z);
        sA[buf][ak2 + 3][ar] = hc_bf16x2_to_f16x2_u32(r.a.w);
        const int bk2 = bh * 8;
        if constexpr (!W_Q8_0) {
            sB[buf][bk2 + 0][half_c][b_slot] = hc_bf16x2_to_f16x2_u32(r.b0.x);
            sB[buf][bk2 + 1][half_c][b_slot] = hc_bf16x2_to_f16x2_u32(r.b0.y);
            sB[buf][bk2 + 2][half_c][b_slot] = hc_bf16x2_to_f16x2_u32(r.b0.z);
            sB[buf][bk2 + 3][half_c][b_slot] = hc_bf16x2_to_f16x2_u32(r.b0.w);
            sB[buf][bk2 + 4][half_c][b_slot] = hc_bf16x2_to_f16x2_u32(r.b1.x);
            sB[buf][bk2 + 5][half_c][b_slot] = hc_bf16x2_to_f16x2_u32(r.b1.y);
            sB[buf][bk2 + 6][half_c][b_slot] = hc_bf16x2_to_f16x2_u32(r.b1.z);
            sB[buf][bk2 + 7][half_c][b_slot] = hc_bf16x2_to_f16x2_u32(r.b1.w);
        } else {
            if (bh == 0) sD[buf][half_c][b_slot] = __half2float(__ushort_as_half(r.d_bits));
            uint32_t u0, u1;
            hc_q8_u32_to_raw_f16x2(r.b0.x, u0, u1); sB[buf][bk2 + 0][half_c][b_slot] = u0; sB[buf][bk2 + 1][half_c][b_slot] = u1;
            hc_q8_u32_to_raw_f16x2(r.b0.y, u0, u1); sB[buf][bk2 + 2][half_c][b_slot] = u0; sB[buf][bk2 + 3][half_c][b_slot] = u1;
            hc_q8_u32_to_raw_f16x2(r.b0.z, u0, u1); sB[buf][bk2 + 4][half_c][b_slot] = u0; sB[buf][bk2 + 5][half_c][b_slot] = u1;
            hc_q8_u32_to_raw_f16x2(r.b0.w, u0, u1); sB[buf][bk2 + 6][half_c][b_slot] = u0; sB[buf][bk2 + 7][half_c][b_slot] = u1;
        }
    };

    store_lds(0, fetch_tile(0));
    __syncthreads();

    int buf = 0;
    for (int blk = 0; blk < kTotalBlks; ++blk) {
        RawTile nxt{};
        const bool has_next = (blk + 1 < kTotalBlks);
        if (has_next) nxt = fetch_tile(blk + 1);

        if constexpr (!W_Q8_0) {
#pragma unroll 1
            for (int kk = 0; kk < kBK2; ++kk) {
                const uint4 a4 = *reinterpret_cast<const uint4*>(&sA[buf][kk][m_off]);
                const uint4 b01 = *reinterpret_cast<const uint4*>(&sB[buf][kk][0][ld * 4]);
                const uint4 b23 = *reinterpret_cast<const uint4*>(&sB[buf][kk][1][ld * 4]);
                const uint32_t av[4] = {a4.x, a4.y, a4.z, a4.w};
#pragma unroll
                for (int tm = 0; tm < 4; ++tm) {
                    const uint32_t a = av[tm];
                    acc[tm][0][0] = hc_fdot2_u32(a, b01.x, acc[tm][0][0]);
                    acc[tm][0][1] = hc_fdot2_u32(a, b01.y, acc[tm][0][1]);
                    acc[tm][1][0] = hc_fdot2_u32(a, b01.z, acc[tm][1][0]);
                    acc[tm][1][1] = hc_fdot2_u32(a, b01.w, acc[tm][1][1]);
                    acc[tm][2][0] = hc_fdot2_u32(a, b23.x, acc[tm][2][0]);
                    acc[tm][2][1] = hc_fdot2_u32(a, b23.y, acc[tm][2][1]);
                    acc[tm][3][0] = hc_fdot2_u32(a, b23.z, acc[tm][3][0]);
                    acc[tm][3][1] = hc_fdot2_u32(a, b23.w, acc[tm][3][1]);
                }
            }
        } else {
            float bacc[4][4][2];
#pragma unroll
            for (int tm = 0; tm < 4; ++tm)
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    bacc[tm][c][0] = 0.0f;
                    bacc[tm][c][1] = 0.0f;
                }
#pragma unroll 1
            for (int kk = 0; kk < kBK2; ++kk) {
                const uint4 a4 = *reinterpret_cast<const uint4*>(&sA[buf][kk][m_off]);
                const uint4 b01 = *reinterpret_cast<const uint4*>(&sB[buf][kk][0][ld * 4]);
                const uint4 b23 = *reinterpret_cast<const uint4*>(&sB[buf][kk][1][ld * 4]);
                const uint32_t av[4] = {a4.x, a4.y, a4.z, a4.w};
#pragma unroll
                for (int tm = 0; tm < 4; ++tm) {
                    const uint32_t a = av[tm];
                    bacc[tm][0][0] = hc_fdot2_u32(a, b01.x, bacc[tm][0][0]);
                    bacc[tm][0][1] = hc_fdot2_u32(a, b01.y, bacc[tm][0][1]);
                    bacc[tm][1][0] = hc_fdot2_u32(a, b01.z, bacc[tm][1][0]);
                    bacc[tm][1][1] = hc_fdot2_u32(a, b01.w, bacc[tm][1][1]);
                    bacc[tm][2][0] = hc_fdot2_u32(a, b23.x, bacc[tm][2][0]);
                    bacc[tm][2][1] = hc_fdot2_u32(a, b23.y, bacc[tm][2][1]);
                    bacc[tm][3][0] = hc_fdot2_u32(a, b23.z, bacc[tm][3][0]);
                    bacc[tm][3][1] = hc_fdot2_u32(a, b23.w, bacc[tm][3][1]);
                }
            }
            const float4 d01 = *reinterpret_cast<const float4*>(&sD[buf][0][ld * 4]);
            const float4 d23 = *reinterpret_cast<const float4*>(&sD[buf][1][ld * 4]);
#pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                acc[tm][0][0] = fmaf(d01.x, bacc[tm][0][0], acc[tm][0][0]);
                acc[tm][0][1] = fmaf(d01.y, bacc[tm][0][1], acc[tm][0][1]);
                acc[tm][1][0] = fmaf(d01.z, bacc[tm][1][0], acc[tm][1][0]);
                acc[tm][1][1] = fmaf(d01.w, bacc[tm][1][1], acc[tm][1][1]);
                acc[tm][2][0] = fmaf(d23.x, bacc[tm][2][0], acc[tm][2][0]);
                acc[tm][2][1] = fmaf(d23.y, bacc[tm][2][1], acc[tm][2][1]);
                acc[tm][3][0] = fmaf(d23.z, bacc[tm][3][0], acc[tm][3][0]);
                acc[tm][3][1] = fmaf(d23.w, bacc[tm][3][1], acc[tm][3][1]);
            }
        }

        if (has_next) {
            buf ^= 1;
            store_lds(buf, nxt);
            __syncthreads();
        }
    }

    // Epilogue: 128B coalesced float2 R & w_norm loads in exact gr_mix_r_kernel order.
    float2 wn[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        wn[c] = __ldg(reinterpret_cast<const float2*>(w + static_cast<size_t>(c) * N_T + d_col));
    }
#pragma unroll
    for (int tm = 0; tm < 4; ++tm) {
        const int64_t t = t0 + m_off + tm;
        if (t >= T) continue;
        const float4 rsv = __ldg(reinterpret_cast<const float4*>(rs + static_cast<size_t>(t) * HC));
        const float rsc[4] = {rsv.x, rsv.y, rsv.z, rsv.w};
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float2 rv = __ldg(reinterpret_cast<const float2*>(
                R + static_cast<size_t>(t) * D_T + static_cast<size_t>(c) * N_T + d_col));
            const float x0 = rv.x * rsc[c] * wn[c].x;
            const float x1 = rv.y * rsc[c] * wn[c].y;
            s0 = fmaf(x0, sigm(acc[tm][c][0]), s0);
            s1 = fmaf(x1, sigm(acc[tm][c][1]), s1);
        }
        s0 /= static_cast<float>(HC);
        s1 /= static_cast<float>(HC);
        const size_t out_idx = static_cast<size_t>(t) * N_T + d_col;
        if (mixed) *reinterpret_cast<float2*>(mixed + out_idx) = make_float2(s0, s1);
        if (mixed16) {
            const uint16_t h0 = act16(s0), h1 = act16(s1);
            *reinterpret_cast<uint32_t*>(mixed16 + out_idx) =
                static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
        }
        if (mixed_h) {
            const uint16_t f0 = hf(s0), f1 = hf(s1);
            *reinterpret_cast<uint32_t*>(mixed_h + out_idx) =
                static_cast<uint32_t>(f0) | (static_cast<uint32_t>(f1) << 16);
        }
    }
}

// =================================================================================================
// Kernel 2b (RDNA3/4 WMMA BF16): gr_upmix_wmma_hip_kernel
//   Supports gfx11 & gfx12 WMMA with BF16, AoS Q8_0, and SoA Q8S weights (zero hc_bf16_view!).
// =================================================================================================
constexpr int UM_T = 256, UM_D = 16;
template <int N_T, int LR_T, bool W_Q8_0, bool W_Q8S>
__global__ void __launch_bounds__(512) gr_upmix_wmma_hip_kernel(
    const uint16_t* __restrict__ lo16,
    const void* __restrict__ wu_raw,
    const float* __restrict__ R,
    const float* __restrict__ rs,
    const float* __restrict__ w,
    float* __restrict__ mixed,
    uint16_t* __restrict__ mixed16,
    uint16_t* __restrict__ mixed_h,
    int64_t T,
    const uint16_t* __restrict__ wu_d) {
#if SLENDER_HC_HIP_WMMA
    constexpr int D_T = N_T * HC, UM_LD = LR_T + 8;
    constexpr int kTotalBlks = LR_T / 32;
    __shared__ __align__(16) uint16_t sB[HC * UM_D][UM_LD];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
#if SLENDER_HC_HIP_W11
    const int k_sub = 0;
#else
    const int k_sub = hi * 8;
#endif
    const int64_t t0 = static_cast<int64_t>(blockIdx.y) * UM_T + 16 * wave;
    const int d0 = static_cast<int>(blockIdx.x) * UM_D;
    if constexpr (!W_Q8_0) {
        const uint16_t* wu = static_cast<const uint16_t*>(wu_raw);
        for (int i = tid; i < HC * UM_D * (LR_T / 8); i += 512) {
            const int rr = i / (LR_T / 8), q = i % (LR_T / 8);
            const int c = rr / UM_D, dd = rr % UM_D;
            *reinterpret_cast<uint4*>(&sB[rr][8 * q]) =
                __ldg(reinterpret_cast<const uint4*>(wu + static_cast<size_t>(c * N_T + d0 + dd) * LR_T + 8 * q));
        }
    } else {
        for (int i = tid; i < HC * UM_D * kTotalBlks * 2; i += 512) {
            const int bh = i & 1;
            const int blk = (i >> 1) % kTotalBlks;
            const int rr = (i >> 1) / kTotalBlks;
            const int c = rr / UM_D, dd = rr % UM_D;
            const int64_t row = static_cast<int64_t>(c) * N_T + d0 + dd;
            uint16_t d_bits = 0u;
            uint4 q4{};
            if constexpr (W_Q8S) {
                const int8_t* qp = static_cast<const int8_t*>(wu_raw) + static_cast<size_t>(row) * LR_T + blk * 32 + bh * 16;
                q4 = __ldg(reinterpret_cast<const uint4*>(qp));
                d_bits = __ldg(wu_d + static_cast<size_t>(row) * kTotalBlks + blk);
            } else {
                hc_load_q8_half_aos<LR_T>(static_cast<const uint8_t*>(wu_raw), row, blk, bh, d_bits, q4);
            }
            const float d_f = __half2float(__ushort_as_half(d_bits));
            uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
            hc_q8_u32_to_bf16x2(q4.x, d_f, u0, u1);
            hc_q8_u32_to_bf16x2(q4.y, d_f, u2, u3);
            hc_q8_u32_to_bf16x2(q4.z, d_f, u4, u5);
            hc_q8_u32_to_bf16x2(q4.w, d_f, u6, u7);
            *reinterpret_cast<uint4*>(&sB[rr][blk * 32 + bh * 16 + 0]) = make_uint4(u0, u1, u2, u3);
            *reinterpret_cast<uint4*>(&sB[rr][blk * 32 + bh * 16 + 8]) = make_uint4(u4, u5, u6, u7);
        }
    }
    __syncthreads();
    if (t0 >= T) return;
    const int64_t ta = (t0 + l16 < T) ? (t0 + l16) : (T - 1);
    const uint16_t* arow = lo16 + ta * LR_T;
    hc_wf8_t acc[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) acc[c] = hc_wf8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int ks = 0; ks < LR_T; ks += 16) {
        const uint16_t* ap = arow + ks + k_sub;
#pragma unroll
        for (int c = 0; c < HC; ++c) acc[c] = hc_wmma_bf16(ap, &sB[c * UM_D + l16][ks + k_sub], acc[c]);
    }
    const int d = d0 + l16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#if SLENDER_HC_HIP_W11
        const int64_t t = t0 + 2 * i + hi;
#else
        const int64_t t = t0 + hi * 8 + i;
#endif
        if (t >= T) continue;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const float x = R[t * D_T + c * N_T + d] * rs[t * HC + c] * w[c * N_T + d];
            s = fmaf(x, sigm(acc[c][i]), s);
        }
        s /= static_cast<float>(HC);
        if (mixed) mixed[t * N_T + d] = s;
        if (mixed16) mixed16[t * N_T + d] = act16(s);
        if (mixed_h) mixed_h[t * N_T + d] = hf(s);
    }
#else
    (void) lo16; (void) wu_raw; (void) R; (void) rs; (void) w;
    (void) mixed; (void) mixed16; (void) mixed_h; (void) T; (void) wu_d;
#endif
}

// Host-side HIP architecture & CU-count queries (cached per device).
// Returns: 0 = unsupported (e.g. gfx906), 1 = RDNA2 (gfx103x fdot2), 2 = RDNA3 (gfx11 WMMA), 3 = RDNA4 (gfx12 WMMA).
static int hip_hc_arch() {
#if defined(SLENDER_HIP_GFX906)
    return 0;
#else
    static std::atomic<int> arch_dev[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    int cached = arch_dev[dev].load(std::memory_order_acquire);
    if (cached == 0) {
        cudaDeviceProp p{};
        int res = -1;
        if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
            if (slender::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName)) res = 3;
            else if (slender::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName)) res = 2;
            else if (slender::kernels::gfx_arch_is_gfx103(p.gcnArchName)) res = 1;
        }
        cudaGetLastError();
        cached = (res > 0) ? res : -1;
        arch_dev[dev].store(cached, std::memory_order_release);
    }
    return cached > 0 ? cached : 0;
#endif
}

static int hip_device_cu_count() {
    static std::atomic<int> cu_dev[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 28; }
    int cu = cu_dev[dev].load(std::memory_order_acquire);
    if (cu == 0) {
        if (cudaDeviceGetAttribute(&cu, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || cu <= 0) {
            cudaGetLastError();
            cu = 28;
        }
        cu_dev[dev].store(cu, std::memory_order_release);
    }
    return cu;
}

static int hip_hc_down_pick_split_k(int64_t T, int64_t LR_val, int64_t split_buf_floats, int bm) {
    if (split_buf_floats <= 0) return 1;
    const int64_t m_tiles = (T + bm - 1) / bm;
    const int64_t n_tiles = LR_val / 64;
    const int64_t base_wgs = m_tiles * n_tiles;
    const int target_wgs = hip_device_cu_count() * 3;
    int sk = 1;
    for (int cand : {16, 8, 4, 2}) {
        if (base_wgs * (cand / 2) < target_wgs && (int64_t) cand * T * LR_val <= split_buf_floats) {
            sk = cand;
            break;
        }
    }
    return sk;
}
#endif
#if !defined(__HIPCC__)
// S23 on CUDA (sm_80+; opt-in SLENDER_HC_UPMIX=1, see hc_upmix in prefill.cpp): the hyper-connection read's up
// projection (lo16 x w_up^T, BF16 in, FP32 accumulate over K = LR_T) with gr_mix_r as its epilogue, so `gated`
// (T x D FP32) is neither written by the GEMM nor read back by the mix - gr_mix_r
// reads R and `gated` at ~96% of the bandwidth already, so only fewer bytes make the read faster.  A block: 128 tokens
// x 32 columns x the 4 streams (128 output columns), K staged in 32-deep slices (cp.async, double-buffered), 8 warps of
// 32 tokens x 16 columns x 4 streams on mma.m16n8k16 (ldmatrix); a lane then holds its (token, column) pairs for all 4
// streams, and the mix runs in registers in gr_mix_r_kernel's order (x_c = R * rs * w; s = fmaf(x_c, sigm(g_c), s);
// s / 4) with the BF16 / FP16 images.  The epilogue's R rows are asked into L2 at the start.  With cuBLAS's up GEMM
// summing K in the same order (CUDA 13.3 on an RTX 5090 from 33 tokens: gr_upmix_parity) `mixed` is the default pair's
// bits.
constexpr int UC_BM = 128, UC_BD = 32;   // tokens, columns a stream
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800   // cp.async, bf16 mma: the kernel is empty before sm_80
constexpr int UC_KC = 32, UC_LD = UC_KC + 8;   // k a slice, a staged row
__device__ __forceinline__ void uc_cp16(void* s, const void* g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(s)), "l"(g));
}
__device__ __forceinline__ void uc_cp16_evict(void* s, const void* g, uint64_t policy) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"((unsigned) __cvta_generic_to_shared(s)), "l"(g), "l"(policy));
}
__device__ __forceinline__ void uc_ldm4(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void uc_mma(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Bit-identical to slender::kernels::bf16_from_f32 (ggml_compute_fp32_to_bf16 RNE + NaN quieting),
// matching fused_gr.cu::gr_dequant_q8_0_kernel with 0 ULP difference.
__device__ __forceinline__ uint16_t uc_bf16_from_f32(float f) {
    uint32_t i = __float_as_uint(f);
    if ((i & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((i >> 16) | 64u);
    i = (i + ((i >> 16) & 1u) + 0x7FFFu) & 0xFFFF0000u;
    return (uint16_t) (i >> 16);
}
// Dequantize half (16 elements, h in {0, 1}) of one 34-byte GGML Q8_0 block directly into 16B-aligned SMEM `dst`
// using L2::evict_first weight loads so R and xn16 remain L2-resident across HC strips.
// Caller ensures `bp` is 2-byte aligned (every Q8_0 block offset `b * 34` is even when base is 2-byte aligned).
// Uses hardware `cvt.rn.bf16x2.f32` (`__float22bfloat162_rn`), which is 0-ULP bit-identical to `bf16_from_f32`
// for all finite `d * (float)q` products while cutting inner-loop ALU by ~12x vs scalar software RNE.
__device__ __forceinline__ void uc_dequant_q8_16(uint16_t* dst, const uint8_t* bp, int h, uint64_t l2_ef) {
    const float d = __half2float(__ushort_as_half(hc_ldg_evict_u16(reinterpret_cast<const uint16_t*>(bp), l2_ef)));
    const uint8_t* qp = bp + 2 + h * 16;
    uint32_t packed[8];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    auto pack2 = [d](uint16_t qpair) -> uint32_t {
        const float f0 = d * (float) (int8_t) (uint8_t) (qpair & 0xFFu);
        const float f1 = d * (float) (int8_t) (uint8_t) (qpair >> 8);
        uint32_t out;
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(f0), "f"(f1));
        return out;
    };
    if (((uintptr_t) qp & 3u) == 0) {
        const uint32_t* q4 = reinterpret_cast<const uint32_t*>(qp);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t qw = hc_ldg_evict_u32(q4 + j, l2_ef);
            packed[2 * j + 0] = pack2((uint16_t) (qw & 0xFFFFu));
            packed[2 * j + 1] = pack2((uint16_t) (qw >> 16));
        }
    } else {
        const uint16_t* q2 = reinterpret_cast<const uint16_t*>(qp);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            packed[j] = pack2(hc_ldg_evict_u16(q2 + j, l2_ef));
        }
    }
#else
    (void) l2_ef;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint16_t qpair = __ldg(reinterpret_cast<const uint16_t*>(qp + 2 * j));
        const int8_t q0 = (int8_t) (uint8_t) (qpair & 0xFFu);
        const int8_t q1 = (int8_t) (uint8_t) (qpair >> 8);
        const uint32_t b0 = (uint32_t) uc_bf16_from_f32(d * (float) q0);
        const uint32_t b1 = (uint32_t) uc_bf16_from_f32(d * (float) q1);
        packed[j] = b0 | (b1 << 16);
    }
#endif
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
    dst4[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
}
// S05 + F03: 0-ULP bit-identical Q8S (in-place SoA) 16-element converter from pre-loaded (uint4 qv, uint16_t d_bits).
__device__ __forceinline__ void uc_dequant_q8s_16_regs(uint16_t* dst, uint4 qv, uint16_t d_bits) {
    const float d = __half2float(__ushort_as_half(d_bits));
    const uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
    uint32_t packed[8];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    auto pack2 = [d](uint16_t qpair) -> uint32_t {
        const float f0 = d * (float) (int8_t) (uint8_t) (qpair & 0xFFu);
        const float f1 = d * (float) (int8_t) (uint8_t) (qpair >> 8);
        uint32_t out;
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(f0), "f"(f1));
        return out;
    };
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        packed[2 * j + 0] = pack2((uint16_t) (words[j] & 0xFFFFu));
        packed[2 * j + 1] = pack2((uint16_t) (words[j] >> 16));
    }
#else
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t w0 = words[j];
        const uint32_t b0 = (uint32_t) uc_bf16_from_f32(d * (float) (int8_t) (uint8_t) (w0 & 0xFFu));
        const uint32_t b1 = (uint32_t) uc_bf16_from_f32(d * (float) (int8_t) (uint8_t) ((w0 >> 8) & 0xFFu));
        const uint32_t b2 = (uint32_t) uc_bf16_from_f32(d * (float) (int8_t) (uint8_t) ((w0 >> 16) & 0xFFu));
        const uint32_t b3 = (uint32_t) uc_bf16_from_f32(d * (float) (int8_t) (uint8_t) (w0 >> 24));
        packed[2 * j + 0] = b0 | (b1 << 16);
        packed[2 * j + 1] = b2 | (b3 << 16);
    }
#endif
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
    dst4[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
}
__device__ __forceinline__ void uc_dequant_q8s_16(uint16_t* dst, const int8_t* qp, uint16_t d_bits, uint64_t l2_pol) {
    const uint4 qv = hc_ldg_pol_u4(reinterpret_cast<const uint4*>(qp), l2_pol);
    uc_dequant_q8s_16_regs(dst, qv, d_bits);
}
// S05 + F03: 0-ULP bit-identical Q8S 8-element converter from pre-loaded (uint2 qv, uint16_t d_bits) -> 1 uint4 SMEM store.
__device__ __forceinline__ void uc_dequant_q8s_8_regs(uint16_t* dst, uint2 qv, uint16_t d_bits) {
    const float d = __half2float(__ushort_as_half(d_bits));
    uint32_t p0, p1, p2, p3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    auto pack2 = [d](uint16_t qpair) -> uint32_t {
        const float f0 = d * (float) (int8_t) (uint8_t) (qpair & 0xFFu);
        const float f1 = d * (float) (int8_t) (uint8_t) (qpair >> 8);
        uint32_t out;
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(f0), "f"(f1));
        return out;
    };
    p0 = pack2((uint16_t) (qv.x & 0xFFFFu));
    p1 = pack2((uint16_t) (qv.x >> 16));
    p2 = pack2((uint16_t) (qv.y & 0xFFFFu));
    p3 = pack2((uint16_t) (qv.y >> 16));
#else
    auto pack2 = [d](uint16_t qpair) -> uint32_t {
        const uint32_t b0 = (uint32_t) uc_bf16_from_f32(d * (float) (int8_t) (uint8_t) (qpair & 0xFFu));
        const uint32_t b1 = (uint32_t) uc_bf16_from_f32(d * (float) (int8_t) (uint8_t) (qpair >> 8));
        return b0 | (b1 << 16);
    };
    p0 = pack2((uint16_t) (qv.x & 0xFFFFu));
    p1 = pack2((uint16_t) (qv.x >> 16));
    p2 = pack2((uint16_t) (qv.y & 0xFFFFu));
    p3 = pack2((uint16_t) (qv.y >> 16));
#endif
    *reinterpret_cast<uint4*>(dst) = make_uint4(p0, p1, p2, p3);
}
__device__ __forceinline__ void uc_dequant_q8s_8(uint16_t* dst, const int8_t* qp, uint16_t d_bits, uint64_t l2_pol) {
    const uint2 qv = hc_ldg_pol_u2(reinterpret_cast<const uint2*>(qp), l2_pol);
    uc_dequant_q8s_8_regs(dst, qv, d_bits);
}
__device__ __forceinline__ void uc_dequant_q8_8(uint16_t* dst, const uint8_t* bp, int q, uint64_t l2_pol) {
    const uint16_t d_bits = hc_ldg_pol_u16(reinterpret_cast<const uint16_t*>(bp), l2_pol);
    const uint8_t* qp = bp + 2 + q * 8;
    uint2 qv;
    if (((uintptr_t) qp & 3u) == 0) {
        const uint32_t* q4 = reinterpret_cast<const uint32_t*>(qp);
        qv.x = hc_ldg_evict_u32(q4 + 0, l2_pol);
        qv.y = hc_ldg_evict_u32(q4 + 1, l2_pol);
    } else {
        const uint16_t* q2 = reinterpret_cast<const uint16_t*>(qp);
        qv.x = (uint32_t) hc_ldg_pol_u16(q2 + 0, l2_pol) | ((uint32_t) hc_ldg_pol_u16(q2 + 1, l2_pol) << 16);
        qv.y = (uint32_t) hc_ldg_pol_u16(q2 + 2, l2_pol) | ((uint32_t) hc_ldg_pol_u16(q2 + 3, l2_pol) << 16);
    }
    uc_dequant_q8s_8_regs(dst, qv, d_bits);
}
// S05: 0-ULP bit-identical Q8S 8-element unpack to BF16-rounded FP32 registers.
__device__ __forceinline__ void uc_unpack_q8s_8_as_bf16_f32(const int8_t* qp, uint16_t d_bits, float (&f)[8]) {
    const float d = __half2float(__ushort_as_half(d_bits));
    const uint2 qv = __ldg(reinterpret_cast<const uint2*>(qp));
    const uint32_t words[2] = {qv.x, qv.y};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint32_t w0 = words[j];
        f[4 * j + 0] = __uint_as_float((uint32_t) uc_bf16_from_f32(d * (float) (int8_t) (uint8_t) (w0 & 0xFFu)) << 16);
        f[4 * j + 1] = __uint_as_float((uint32_t) uc_bf16_from_f32(d * (float) (int8_t) (uint8_t) ((w0 >> 8) & 0xFFu)) << 16);
        f[4 * j + 2] = __uint_as_float((uint32_t) uc_bf16_from_f32(d * (float) (int8_t) (uint8_t) ((w0 >> 16) & 0xFFu)) << 16);
        f[4 * j + 3] = __uint_as_float((uint32_t) uc_bf16_from_f32(d * (float) (int8_t) (uint8_t) (w0 >> 24)) << 16);
    }
}
// Dequantize 8 elements of one 34-byte GGML Q8_0 block into BF16-rounded FP32 registers (0-ULP identical to
// gr_dequant_q8_0_kernel + uc_unpack_bf16x8).
__device__ __forceinline__ void uc_unpack_q8_8_as_bf16_f32(const uint8_t* bp, int sub8, float (&f)[8]) {
    const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(bp))));
    const uint8_t* qp = bp + 2 + sub8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint16_t qpair = __ldg(reinterpret_cast<const uint16_t*>(qp + 2 * j));
        const int8_t q0 = (int8_t) (uint8_t) (qpair & 0xFFu);
        const int8_t q1 = (int8_t) (uint8_t) (qpair >> 8);
        f[2 * j + 0] = __uint_as_float((uint32_t) uc_bf16_from_f32(d * (float) q0) << 16);
        f[2 * j + 1] = __uint_as_float((uint32_t) uc_bf16_from_f32(d * (float) q1) << 16);
    }
}
#endif
template <int N_T, int LR_T, bool W_Q8_0 = false, bool W_Q8S = false, int BM_T = UC_BM>
__global__ void __launch_bounds__(256, 2) gr_upmix_cuda_kernel(const uint16_t* lo16_,
                                                              const void* __restrict__ wu_raw,
                                                              const float* R_, const float* rs_,
                                                              const float* __restrict__ w, float* mixed_,
                                                              uint16_t* mixed16_,
                                                              uint16_t* mixed_h_,
                                                              int64_t T,
                                                              const uint16_t* __restrict__ wu_d = nullptr,
                                                              int evict_w = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int D_T = N_T * HC;
    constexpr int MT = BM_T / 64;
    constexpr int SA_ITERS = (BM_T * (UC_KC / 8)) / 256;
    constexpr int SR_ITERS = (BM_T * (UC_BD / 4)) / 256;
    static_assert(HC == 4 && (BM_T == 128 || BM_T == 64) && UC_BD == 32 && UC_KC == 32 &&
                      (N_T % UC_BD) == 0 && (LR_T % UC_KC) == 0,
                  "gr_upmix_cuda_kernel geometry");
    constexpr size_t kGBytes = sizeof(uint16_t) * ((size_t) BM_T + (size_t) HC * UC_BD) * UC_LD;
    constexpr size_t kEpRawBytes = sizeof(float) * ((size_t) BM_T * UC_BD + (size_t) BM_T * HC + (size_t) HC * UC_BD);
    static_assert(kGBytes >= kEpRawBytes, "ep half-buffer must fit inside g half-buffer");
    union UpSmem {
        struct {
            __align__(16) uint16_t sA[BM_T][UC_LD];
            __align__(16) uint16_t sB[HC * UC_BD][UC_LD];
        } g[2];
        struct {
            __align__(16) float sR[BM_T][UC_BD];           // XOR-swizzled float4: q ^ (r & 7)
            __align__(16) float sRs[BM_T][HC];
            __align__(16) float sW[HC][UC_BD];
            __align__(16) uint8_t pad_[kGBytes - kEpRawBytes > 0 ? (kGBytes - kEpRawBytes) : 16];
        } ep[2];
        struct {
            __align__(16) float sF[BM_T][UC_BD];           // XOR-swizzled float4: q ^ (r & 7)
            __align__(16) uint16_t sO[2][BM_T][UC_BD];     // XOR-swizzled uint4: q ^ (r & 3)
        } out;
    };
    static_assert(sizeof(UpSmem) == 2 * kGBytes,
                  "ep/out must fit inside g[2] with zero extra SMEM");
    __shared__ UpSmem sm;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 1, wn = warp & 1;
    // blocks column-tile fastest: the blocks in flight share a token tile (its lo16 rows stay in L2, the epilogue's R
    // reads run along rows)
    const int64_t t0 = (int64_t) blockIdx.y * BM_T;
    const int d0 = blockIdx.x * UC_BD;
    auto w_policy = [&]() -> uint64_t {
        return evict_w ? hc_l2_evict_first_policy() : hc_l2_evict_last_policy();
    };

    auto stage_B = [&](int kc, int buf) {
        const uint64_t w_pol = w_policy();
        if constexpr (!W_Q8_0) {
            const uint16_t* wu = static_cast<const uint16_t*>(wu_raw);
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int i = tid + k * 256;
                const int r = i >> 2, q = i & 3;
                uc_cp16_evict(&sm.g[buf].sB[r][q * 8],
                              wu + ((int64_t) (r >> 5) * N_T + d0 + (r & 31)) * LR_T + kc * UC_KC + q * 8, w_pol);
            }
        } else {
            static_assert(HC * UC_BD == 128 && UC_KC == 32, "gr_upmix_cuda_kernel Q8_0 expects 128 rows x 32 K");
            const int r = tid >> 1;
            const int h = tid & 1;
            const int64_t w_row = (int64_t) (r >> 5) * N_T + d0 + (r & 31);
            if constexpr (W_Q8S) {
                const int8_t* wu_q = static_cast<const int8_t*>(wu_raw);
                const uint16_t d_bits = hc_ldg_pol_u16(wu_d + w_row * (LR_T / 32) + kc, w_pol);
                uc_dequant_q8s_16(&sm.g[buf].sB[r][h * 16], wu_q + w_row * LR_T + kc * 32 + h * 16, d_bits, w_pol);
            } else {
                const uint8_t* wu_q8 = static_cast<const uint8_t*>(wu_raw);
                const uint8_t* bp = wu_q8 + (w_row * (LR_T / 32) + kc) * 34;
                uc_dequant_q8_16(&sm.g[buf].sB[r][h * 16], bp, h, w_pol);
            }
        }
    };

    // F03 sm_90+ PDL: preload constant w_up K-slice 0 BEFORE pdl_wait() so weight DMA overlaps gr_down_silu!
    stage_B(0, 0);
    slender::kernels::pdl_wait();

    const uint16_t* SLENDER_PDL_RESTRICT lo16 = lo16_;
    const float* SLENDER_PDL_RESTRICT R = R_;
    const float* SLENDER_PDL_RESTRICT rs = rs_;
    float* SLENDER_PDL_RESTRICT mixed = mixed_;
    uint16_t* SLENDER_PDL_RESTRICT mixed16 = mixed16_;
    uint16_t* SLENDER_PDL_RESTRICT mixed_h = mixed_h_;

    auto stage_A = [&](int kc, int buf) {
#pragma unroll
        for (int k = 0; k < SA_ITERS; ++k) {
            const int i = tid + k * 256;
            const int r = i >> 2, q = i & 3;
            const int64_t t = t0 + r < T ? t0 + r : T - 1;   // the last tile's missing rows read a real row, unused
            uc_cp16(&sm.g[buf].sA[r][q * 8], lo16 + t * LR_T + kc * UC_KC + q * 8);
        }
    };
    auto stage_R = [&](int c, int buf) {
        const uint64_t l2_ef = hc_l2_evict_first_policy();
#pragma unroll
        for (int k = 0; k < SR_ITERS; ++k) {
            const int i = tid + k * 256;
            const int r = i >> 3, q = i & 7;
            const int64_t t = t0 + r < T ? t0 + r : T - 1;
            uc_cp16_evict(&sm.ep[buf].sR[r][(q ^ (r & 7)) << 2], R + t * D_T + c * N_T + d0 + (q << 2), l2_ef);
        }
    };
    auto stage_rs_w = [&](int buf) {
        if (tid < BM_T) {
            const int64_t t = t0 + tid < T ? t0 + tid : T - 1;
            uc_cp16(&sm.ep[buf].sRs[tid][0], rs + t * HC);
        } else if (tid < BM_T + HC * (UC_BD / 4)) {
            const int j = tid - BM_T;
            const int c = j >> 3, q = j & 7;
            uc_cp16(&sm.ep[buf].sW[c][q << 2], w + c * N_T + d0 + (q << 2));
        }
    };

    stage_A(0, 0);
    asm volatile("cp.async.commit_group;\n" ::);

    float acc[MT][HC][2][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int c = 0; c < HC; ++c)
#pragma unroll
            for (int s = 0; s < 2; ++s)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[mt][c][s][i] = 0.0f;
    constexpr int NK = LR_T / UC_KC;
    constexpr int INIT_BUF = ((NK - 1) & 1) ^ 1;
    for (int kc = 0; kc < NK; ++kc) {
        const int buf = kc & 1;
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        [[maybe_unused]] uint4 qv_next;
        [[maybe_unused]] uint16_t d_next = 0;
        if (kc + 1 < NK) {
            stage_A(kc + 1, buf ^ 1);
            if constexpr (!W_Q8_0) stage_B(kc + 1, buf ^ 1);
            asm volatile("cp.async.commit_group;\n" ::);
            if constexpr (W_Q8_0 && W_Q8S) {
                // Non-blocking Q8S weight prefetch overlapped behind all 32 HMMAs on `buf`!
                const uint64_t w_pol = w_policy();
                const int r = tid >> 1, h = tid & 1;
                const int64_t w_row = (int64_t) (r >> 5) * N_T + d0 + (r & 31);
                const int8_t* wu_q = static_cast<const int8_t*>(wu_raw);
                qv_next = hc_ldg_pol_u4(reinterpret_cast<const uint4*>(wu_q + w_row * LR_T + (kc + 1) * 32 + h * 16), w_pol);
                d_next = hc_ldg_pol_u16(wu_d + w_row * (LR_T / 32) + (kc + 1), w_pol);
            } else if constexpr (W_Q8_0) {
                stage_B(kc + 1, buf ^ 1);
            }
        } else {
            // Overlap coalesced cp.async of R[c=0], rs, and w into the free half-buffer with the final GEMM K-slice
            stage_R(0, buf ^ 1);
            stage_rs_w(buf ^ 1);
            asm volatile("cp.async.commit_group;\n" ::);
        }
#pragma unroll
        for (int ks = 0; ks < UC_KC / 16; ++ks) {
            unsigned a[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                uc_ldm4(a[mt], &sm.g[buf].sA[wm * (MT * 16) + mt * 16 + (lane & 15)][ks * 16 + (lane >> 4) * 8]);
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                unsigned b[4];   // b[0..1]: columns 0-7 of this warp's 16, b[2..3]: 8-15 (k 0-7, 8-15 each)
                uc_ldm4(b, &sm.g[buf].sB[c * UC_BD + wn * 16 + (lane & 7) + ((lane >> 4) << 3)][ks * 16 + ((lane >> 3) & 1) * 8]);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    uc_mma(acc[mt][c][0], a[mt], b[0], b[1]);
                    uc_mma(acc[mt][c][1], a[mt], b[2], b[3]);
                }
            }
        }
        if constexpr (W_Q8_0 && W_Q8S) {
            if (kc + 1 < NK) {
                const int r = tid >> 1, h = tid & 1;
                uc_dequant_q8s_16_regs(&sm.g[buf ^ 1].sB[r][h * 16], qv_next, d_next);
            }
        }
    }
    // Stream-pipelined epilogue: double-buffer R[c] via 128B-coalesced cp.async.cg, keeping exact gr_mix_r_kernel order
    float smv[MT][2][2][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int s = 0; s < 2; ++s) { smv[mt][h][s][0] = 0.0f; smv[mt][h][s][1] = 0.0f; }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int rbuf = INIT_BUF ^ (c & 1);
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        if (c + 1 < HC) {
            stage_R(c + 1, rbuf ^ 1);
            asm volatile("cp.async.commit_group;\n" ::);
        }
        float2 w2_reg[2];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int col = wn * 16 + s * 8 + (lane & 3) * 2;
            w2_reg[s] = *reinterpret_cast<const float2*>(&sm.ep[INIT_BUF].sW[c][col]);
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = wm * (MT * 16) + mt * 16 + (lane >> 2) + h * 8;
                const float rsc = sm.ep[INIT_BUF].sRs[r][c];
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int col = wn * 16 + s * 8 + (lane & 3) * 2;
                    const int sw_col = (((col >> 2) ^ (r & 7)) << 2) | (col & 3);
                    const float2 r2 = *reinterpret_cast<const float2*>(&sm.ep[rbuf].sR[r][sw_col]);
                    const float x0 = r2.x * rsc * w2_reg[s].x, x1 = r2.y * rsc * w2_reg[s].y;   // gr_mix_r_kernel's order
                    smv[mt][h][s][0] = fmaf(x0, sigm(acc[mt][c][s][h * 2 + 0]), smv[mt][h][s][0]);
                    smv[mt][h][s][1] = fmaf(x1, sigm(acc[mt][c][s][h * 2 + 1]), smv[mt][h][s][1]);
                }
            }
    }
    __syncthreads();   // every read of ep[] before reusing SMEM for coalesced out[]
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = wm * (MT * 16) + mt * 16 + (lane >> 2) + h * 8;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int col = wn * 16 + s * 8 + (lane & 3) * 2;
                const float v0 = smv[mt][h][s][0] / (float) HC;
                const float v1 = smv[mt][h][s][1] / (float) HC;
                if (mixed) {
                    const int sw_f = (((col >> 2) ^ (r & 7)) << 2) | (col & 3);
                    *reinterpret_cast<float2*>(&sm.out.sF[r][sw_f]) = make_float2(v0, v1);
                }
                if (mixed16) {
                    const int sw_o = (((col >> 3) ^ (r & 3)) << 3) | (col & 7);
                    *reinterpret_cast<uint32_t*>(&sm.out.sO[0][r][sw_o]) =
                        (uint32_t) act16(v0) | ((uint32_t) act16(v1) << 16);
                }
                if (mixed_h) {
                    const int sw_o = (((col >> 3) ^ (r & 3)) << 3) | (col & 7);
                    *reinterpret_cast<uint32_t*>(&sm.out.sO[1][r][sw_o]) =
                        (uint32_t) hf(v0) | ((uint32_t) hf(v1) << 16);
                }
            }
        }
    __syncthreads();
    if (mixed) {
#pragma unroll
        for (int k = 0; k < SR_ITERS; ++k) {
            const int i = tid + k * 256;
            const int r = i >> 3, q = i & 7;
            const int64_t t = t0 + r;
            if (t < T) {
                hc_st_cs_f4(reinterpret_cast<float4*>(mixed + t * N_T + d0 + (q << 2)),
                            *reinterpret_cast<const float4*>(&sm.out.sF[r][(q ^ (r & 7)) << 2]));
            }
        }
    }
    if (mixed16 || mixed_h) {
#pragma unroll
        for (int k = 0; k < SA_ITERS; ++k) {
            const int i = tid + k * 256;
            const int r = i >> 2, q = i & 3;
            const int64_t t = t0 + r;
            if (t < T) {
                const int sw_o = (q ^ (r & 3)) << 3;
                if (mixed16)
                    hc_st_cs_u4(reinterpret_cast<uint4*>(mixed16 + t * N_T + d0 + (q << 3)),
                                *reinterpret_cast<const uint4*>(&sm.out.sO[0][r][sw_o]));
                if (mixed_h)
                    hc_st_cs_u4(reinterpret_cast<uint4*>(mixed_h + t * N_T + d0 + (q << 3)),
                                *reinterpret_cast<const uint4*>(&sm.out.sO[1][r][sw_o]));
            }
        }
    }
    slender::kernels::pdl_trigger();
#else
    (void) lo16_; (void) wu_raw; (void) R_; (void) rs_; (void) w;
    (void) mixed_; (void) mixed16_; (void) mixed_h_; (void) T; (void) wu_d; (void) evict_w;
#endif
}

// ========================================================================================================
// F03: Lossless BF16 / Q8S / Q8_0 HC Down Projection + Fused SiLU (gr_down_silu_cuda_kernel)
// - 3-stage cp.async pipeline (wait_group 1, 2 K-slices in flight), STACK:0 LOCAL:0!
// - DN_BM=128 (256 threads = 8 warps, 45 KiB SMEM, 2 CTAs/SM) for T > 64: cuts w_down L2 reads and
//   per-thread Q8S dequant work in HALF (only 8 int8s/thread overlapped 100% behind 16 HMMAs)!
// - DN_BM=64 (128 threads = 4 warps, 30 KiB SMEM, 3 CTAs/SM) for T <= 64 (sm_86 6 MiB L2 strips).
// - Reads L2-hot xn16[0..nr] via cp.async.cg, loads w_down with L2::evict_last on >=24 MiB L2 or
//   L2::evict_first on <24 MiB L2 (sm_86), preloads w_down K-slice 0 before sm_90+ pdl_wait().
// ========================================================================================================
template <int N_T, int LR_T, bool W_Q8_0, bool W_Q8S, bool SPLIT_K_OUT, int DN_BM = 128>
__global__ void __launch_bounds__(DN_BM == 128 ? 256 : 128, 2) gr_down_silu_cuda_kernel(
    const uint16_t* xn16_, const void* __restrict__ wd_raw, uint16_t* lo16_, float* partials_,
    int64_t T, int64_t ldx, int split_k, const uint16_t* __restrict__ wd_d = nullptr, int evict_w = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int D_T = N_T * HC;
    constexpr int DN_BN = 64, DN_BK = 32, DN_LD = DN_BK + 8, STAGES = 3;
    constexpr int NTH = (DN_BM == 128) ? 256 : 128;
    constexpr int NK = D_T / DN_BK;
    static_assert((DN_BM == 128 || DN_BM == 64) && (D_T % DN_BK) == 0 && (LR_T % DN_BN) == 0 && HC == 4,
                  "gr_down_silu geometry");
    struct DownSmem {
        __align__(16) uint16_t sA[STAGES][DN_BM][DN_LD];
        __align__(16) uint16_t sB[STAGES][DN_BN][DN_LD];
    };
    __shared__ DownSmem sm;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;
    const int n0 = (int) blockIdx.x * DN_BN;
    const int64_t t0 = (int64_t) blockIdx.y * DN_BM;
    const int ks = SPLIT_K_OUT ? (int) blockIdx.z : 0;
    const int kc_per = SPLIT_K_OUT ? (NK / split_k) : NK;
    const int kc_beg = ks * kc_per;
    const uint64_t w_pol = evict_w ? hc_l2_evict_first_policy() : hc_l2_evict_last_policy();

    auto stage_B = [&](int kc, int buf) {
        if constexpr (!W_Q8_0) {
            const uint16_t* wd = static_cast<const uint16_t*>(wd_raw);
            constexpr int SB_ITERS = (DN_BN * (DN_BK / 8)) / NTH;
#pragma unroll
            for (int p = 0; p < SB_ITERS; ++p) {
                const int i = tid + p * NTH;
                const int r = i >> 2, q = i & 3;
                uc_cp16_evict(&sm.sB[buf][r][q * 8],
                              wd + (int64_t) (n0 + r) * D_T + (int64_t) kc * DN_BK + q * 8, w_pol);
            }
        } else if constexpr (DN_BM == 128) {
            // 256 threads cover 64 rows x 32 cols -> 8 elements per thread!
            const int r = tid >> 2;
            const int q = tid & 3;
            const int64_t w_row = (int64_t) n0 + r;
            if constexpr (W_Q8S) {
                const int8_t* wd_q = static_cast<const int8_t*>(wd_raw);
                const uint16_t d_bits = hc_ldg_pol_u16(wd_d + w_row * NK + kc, w_pol);
                uc_dequant_q8s_8(&sm.sB[buf][r][q * 8], wd_q + w_row * D_T + (int64_t) kc * DN_BK + q * 8,
                                 d_bits, w_pol);
            } else {
                const uint8_t* wd_q8 = static_cast<const uint8_t*>(wd_raw);
                const uint8_t* bp = wd_q8 + (w_row * NK + kc) * 34;
                uc_dequant_q8_8(&sm.sB[buf][r][q * 8], bp, q, w_pol);
            }
        } else {
            // 128 threads cover 64 rows x 32 cols -> 16 elements per thread
            const int r = tid >> 1;
            const int h = tid & 1;
            const int64_t w_row = (int64_t) n0 + r;
            if constexpr (W_Q8S) {
                const int8_t* wd_q = static_cast<const int8_t*>(wd_raw);
                const uint16_t d_bits = hc_ldg_pol_u16(wd_d + w_row * NK + kc, w_pol);
                uc_dequant_q8s_16(&sm.sB[buf][r][h * 16], wd_q + w_row * D_T + (int64_t) kc * DN_BK + h * 16,
                                  d_bits, w_pol);
            } else {
                const uint8_t* wd_q8 = static_cast<const uint8_t*>(wd_raw);
                const uint8_t* bp = wd_q8 + (w_row * NK + kc) * 34;
                uc_dequant_q8_16(&sm.sB[buf][r][h * 16], bp, h, w_pol);
            }
        }
    };

    // F03 sm_90+ PDL: preload constant w_down K-slice kc_beg BEFORE pdl_wait()!
    stage_B(kc_beg, 0);
    slender::kernels::pdl_wait();

    const uint16_t* SLENDER_PDL_RESTRICT xn16 = xn16_;
    uint16_t* SLENDER_PDL_RESTRICT lo16 = lo16_;
    float* SLENDER_PDL_RESTRICT partials = partials_;

    auto stage_A = [&](int kc, int buf) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int i = tid + p * NTH;
            const int r = i >> 2, q = i & 3;
            const int64_t t = (t0 + r < T) ? (t0 + r) : (T - 1);
            uc_cp16(&sm.sA[buf][r][q * 8], xn16 + t * ldx + (int64_t) kc * DN_BK + q * 8);
        }
    };

    // 3-stage prologue: prime stages 0 and 1 (up to 2 cp.async groups in flight)
    stage_A(kc_beg, 0);
    asm volatile("cp.async.commit_group;\n" ::);
    if (kc_per > 1) {
        stage_A(kc_beg + 1, 1);
        if constexpr (!W_Q8_0) stage_B(kc_beg + 1, 1);
        asm volatile("cp.async.commit_group;\n" ::);
        if constexpr (W_Q8_0) stage_B(kc_beg + 1, 1);
    }

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;

    int buf = 0;
    for (int iter = 0; iter < kc_per; ++iter) {
        const int kc = kc_beg + iter;
        const int next2 = (buf == 0) ? 2 : (buf - 1);   // (iter + 2) % 3 == (iter - 1) % 3
        if (iter + 1 < kc_per) {
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        [[maybe_unused]] uint2 qv2_next = make_uint2(0, 0);
        [[maybe_unused]] uint4 qv4_next = make_uint4(0, 0, 0, 0);
        [[maybe_unused]] uint16_t d_next = 0;
        if (iter + 2 < kc_per) {
            stage_A(kc + 2, next2);
            if constexpr (!W_Q8_0) stage_B(kc + 2, next2);
            asm volatile("cp.async.commit_group;\n" ::);
            if constexpr (W_Q8_0 && W_Q8S) {
                const int8_t* wd_q = static_cast<const int8_t*>(wd_raw);
                if constexpr (DN_BM == 128) {
                    const int r = tid >> 2, q = tid & 3;
                    const int64_t w_row = (int64_t) n0 + r;
                    qv2_next = hc_ldg_pol_u2(
                        reinterpret_cast<const uint2*>(wd_q + w_row * D_T + (int64_t) (kc + 2) * DN_BK + q * 8), w_pol);
                    d_next = hc_ldg_pol_u16(wd_d + w_row * NK + (kc + 2), w_pol);
                } else {
                    const int r = tid >> 1, h = tid & 1;
                    const int64_t w_row = (int64_t) n0 + r;
                    qv4_next = hc_ldg_pol_u4(
                        reinterpret_cast<const uint4*>(wd_q + w_row * D_T + (int64_t) (kc + 2) * DN_BK + h * 16), w_pol);
                    d_next = hc_ldg_pol_u16(wd_d + w_row * NK + (kc + 2), w_pol);
                }
            } else if constexpr (W_Q8_0) {
                stage_B(kc + 2, next2);
            }
        }
#pragma unroll
        for (int ks16 = 0; ks16 < 2; ++ks16) {
            unsigned a[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                uc_ldm4(a[mt], &sm.sA[buf][wm * 32 + mt * 16 + (lane & 15)][ks16 * 16 + (lane >> 4) * 8]);
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                unsigned b[4];
                uc_ldm4(b, &sm.sB[buf][wn * 32 + hf * 16 + (lane & 7) + ((lane >> 4) << 3)][ks16 * 16 + ((lane >> 3) & 1) * 8]);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    uc_mma(acc[mt][hf * 2 + 0], a[mt], b[0], b[1]);
                    uc_mma(acc[mt][hf * 2 + 1], a[mt], b[2], b[3]);
                }
            }
        }
        if constexpr (W_Q8_0 && W_Q8S) {
            if (iter + 2 < kc_per) {
                if constexpr (DN_BM == 128) {
                    const int r = tid >> 2, q = tid & 3;
                    uc_dequant_q8s_8_regs(&sm.sB[next2][r][q * 8], qv2_next, d_next);
                } else {
                    const int r = tid >> 1, h = tid & 1;
                    uc_dequant_q8s_16_regs(&sm.sB[next2][r][h * 16], qv4_next, d_next);
                }
            }
        }
        buf = (buf == 2) ? 0 : (buf + 1);
    }

    if constexpr (SPLIT_K_OUT) {
        float* dst = partials + (int64_t) ks * T * LR_T;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int64_t t = t0 + wm * 32 + mt * 16 + (lane >> 2) + h * 8;
                if (t < T) {
#pragma unroll
                    for (int n8 = 0; n8 < 4; ++n8) {
                        const int col = n0 + wn * 32 + n8 * 8 + (lane & 3) * 2;
                        *reinterpret_cast<float2*>(dst + t * LR_T + col) =
                            make_float2(acc[mt][n8][h * 2 + 0], acc[mt][n8][h * 2 + 1]);
                    }
                }
            }
    } else {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int64_t t = t0 + wm * 32 + mt * 16 + (lane >> 2) + h * 8;
                if (t < T) {
#pragma unroll
                    for (int n8 = 0; n8 < 4; ++n8) {
                        const int col = n0 + wn * 32 + n8 * 8 + (lane & 3) * 2;
                        const float x0 = acc[mt][n8][h * 2 + 0] / (float) HC;
                        const float x1 = acc[mt][n8][h * 2 + 1] / (float) HC;
                        const uint16_t b0 = act16(x0 / (1.0f + __expf(-x0)));
                        const uint16_t b1 = act16(x1 / (1.0f + __expf(-x1)));
                        *reinterpret_cast<uint32_t*>(lo16 + t * LR_T + col) =
                            (uint32_t) b0 | ((uint32_t) b1 << 16);
                    }
                }
            }
    }
    slender::kernels::pdl_trigger();
#else
    (void) xn16_; (void) wd_raw; (void) lo16_; (void) partials_;
    (void) T; (void) ldx; (void) split_k; (void) wd_d; (void) evict_w;
#endif
}

__global__ void __launch_bounds__(256) gr_silu_splitk_reduce_kernel(
    const float* partials_, uint16_t* lo16_, int64_t n4, int split_k) {
    slender::kernels::pdl_wait();
    const float4* SLENDER_PDL_RESTRICT p4 = reinterpret_cast<const float4*>(partials_);
    uint2* SLENDER_PDL_RESTRICT out4 = reinterpret_cast<uint2*>(lo16_);
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const uint64_t l2_ef = hc_l2_evict_first_policy();
        float4 s = hc_ldg_evict_f4(p4 + i, l2_ef);
        for (int ks = 1; ks < split_k; ++ks) {
            const float4 v = hc_ldg_evict_f4(p4 + (int64_t) ks * n4 + i, l2_ef);
            s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
        }
        const float x0 = s.x / (float) HC, x1 = s.y / (float) HC;
        const float x2 = s.z / (float) HC, x3 = s.w / (float) HC;
        const uint16_t h0 = act16(x0 / (1.0f + __expf(-x0)));
        const uint16_t h1 = act16(x1 / (1.0f + __expf(-x1)));
        const uint16_t h2 = act16(x2 / (1.0f + __expf(-x2)));
        const uint16_t h3 = act16(x3 / (1.0f + __expf(-x3)));
        out4[i] = make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16), (uint32_t) h2 | ((uint32_t) h3 << 16));
    }
    slender::kernels::pdl_trigger();
}

// SM80+ 4-warp register-preloaded small-M up+gate+mix for prefill (`2 <= T <= 32`):
// grid = N_T (one column d per CTA), block = 128 (4 warps = 1/stream), s_lo[32][LR_T] in SMEM,
// register-preloaded W_up, writes mixed/mixed16/mixed_h directly without materializing [T, 4*N_T].
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ __forceinline__ void uc_unpack_bf16x8(uint4 v, float (&f)[8]) {
    f[0] = __uint_as_float(v.x << 16);
    f[1] = __uint_as_float(v.x & 0xffff0000u);
    f[2] = __uint_as_float(v.y << 16);
    f[3] = __uint_as_float(v.y & 0xffff0000u);
    f[4] = __uint_as_float(v.z << 16);
    f[5] = __uint_as_float(v.z & 0xffff0000u);
    f[6] = __uint_as_float(v.w << 16);
    f[7] = __uint_as_float(v.w & 0xffff0000u);
}
__device__ __forceinline__ float uc_dot_bf16x8(const float (&wf)[8], uint4 x) {
    float acc = 0.0f;
    acc = fmaf(wf[0], __uint_as_float(x.x << 16), acc);
    acc = fmaf(wf[1], __uint_as_float(x.x & 0xffff0000u), acc);
    acc = fmaf(wf[2], __uint_as_float(x.y << 16), acc);
    acc = fmaf(wf[3], __uint_as_float(x.y & 0xffff0000u), acc);
    acc = fmaf(wf[4], __uint_as_float(x.z << 16), acc);
    acc = fmaf(wf[5], __uint_as_float(x.z & 0xffff0000u), acc);
    acc = fmaf(wf[6], __uint_as_float(x.w << 16), acc);
    acc = fmaf(wf[7], __uint_as_float(x.w & 0xffff0000u), acc);
    return acc;
}
#endif
template <int N_T, int LR_T, bool W_Q8_0 = false, bool W_Q8S = false>
__global__ void __launch_bounds__(128) gr_upmix_smallm_cuda_kernel(
    const uint16_t* lo16_, const void* __restrict__ wu_raw,
    const float* R_, const float* rs_, const float* __restrict__ w,
    float* mixed_, uint16_t* mixed16_, uint16_t* mixed_h_,
    int64_t T, const uint16_t* __restrict__ wu_d = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int D_T = N_T * HC;
    constexpr int kMaxSmallT = 32;
    static_assert(LR_T == 256 || LR_T == 320, "gr_upmix_smallm_cuda_kernel: LR must be 256 or 320");
    __shared__ __align__(16) uint16_t s_lo[kMaxSmallT][LR_T];
    __shared__ float s_x[kMaxSmallT][HC];
    __shared__ float s_sig[kMaxSmallT][HC];

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int c = tid >> 5;
    const int d = (int) blockIdx.x;
    const int n_tok = (int) T;

    [[maybe_unused]] uint4 raw_a = make_uint4(0, 0, 0, 0);
    [[maybe_unused]] uint4 raw_b = make_uint4(0, 0, 0, 0);
    float wa[8];
    [[maybe_unused]] float wb[8];
    // Preload constant w_up with L2::evict_first BEFORE pdl_wait()
    {
        const uint64_t l2_ef = hc_l2_evict_first_policy();
        if constexpr (!W_Q8_0) {
            const uint16_t* wu = static_cast<const uint16_t*>(wu_raw);
            const uint4* w4 = reinterpret_cast<const uint4*>(wu + ((int64_t) c * N_T + d) * LR_T);
            raw_a = hc_ldg_evict_u4(w4 + lane, l2_ef);
            if constexpr (LR_T > 256) {
                if (lane < LR_T / 8 - 32) raw_b = hc_ldg_evict_u4(w4 + 32 + lane, l2_ef);
            }
        } else {
            const int64_t w_row = (int64_t) c * N_T + d;
            const int64_t row_blk0 = w_row * (LR_T / 32);
            if constexpr (W_Q8S) {
                const int8_t* wu_q = static_cast<const int8_t*>(wu_raw);
                uc_unpack_q8s_8_as_bf16_f32(wu_q + w_row * LR_T + lane * 8,
                                            hc_ldg_evict_u16(wu_d + row_blk0 + (lane >> 2), l2_ef), wa);
                if constexpr (LR_T > 256) {
                    if (lane < LR_T / 8 - 32) {
                        uc_unpack_q8s_8_as_bf16_f32(wu_q + w_row * LR_T + (32 + lane) * 8,
                                                    hc_ldg_evict_u16(wu_d + row_blk0 + 8 + (lane >> 2), l2_ef), wb);
                    }
                }
            } else {
                const uint8_t* wu_q8 = static_cast<const uint8_t*>(wu_raw);
                const uint8_t* bp_a = wu_q8 + (row_blk0 + (lane >> 2)) * 34;
                uc_unpack_q8_8_as_bf16_f32(bp_a, (lane & 3) * 8, wa);
                if constexpr (LR_T > 256) {
                    if (lane < LR_T / 8 - 32) {
                        const uint8_t* bp_b = wu_q8 + (row_blk0 + 8 + (lane >> 2)) * 34;
                        uc_unpack_q8_8_as_bf16_f32(bp_b, (lane & 3) * 8, wb);
                    }
                }
            }
        }
    }
    const float wn = __ldg(w + c * N_T + d);

    slender::kernels::pdl_wait();
    const uint16_t* SLENDER_PDL_RESTRICT lo16 = lo16_;
    const float* SLENDER_PDL_RESTRICT R = R_;
    const float* SLENDER_PDL_RESTRICT rs = rs_;
    float* SLENDER_PDL_RESTRICT mixed = mixed_;
    uint16_t* SLENDER_PDL_RESTRICT mixed16 = mixed16_;
    uint16_t* SLENDER_PDL_RESTRICT mixed_h = mixed_h_;

    constexpr int kChunksPerTok = LR_T / 8;
    const int total_chunks = n_tok * kChunksPerTok;
    for (int idx = tid; idx < total_chunks; idx += 128) {
        const int tk = idx / kChunksPerTok;
        const int q = idx - tk * kChunksPerTok;
        uc_cp16(&s_lo[tk][q * 8], lo16 + (int64_t) tk * LR_T + q * 8);
    }
    asm volatile("cp.async.commit_group;\n" ::);

    float rv = 0.0f, rsc = 0.0f;
    if (lane < n_tok) {
        rv = R[(int64_t) lane * D_T + c * N_T + d];
        rsc = rs[(int64_t) lane * HC + c];
    }

    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();

    if constexpr (!W_Q8_0) {
        uc_unpack_bf16x8(raw_a, wa);
        if constexpr (LR_T > 256) uc_unpack_bf16x8(raw_b, wb);
    }

    float mine = 0.0f;
    for (int k = 0; k < n_tok; ++k) {
        const uint4 xa = *reinterpret_cast<const uint4*>(&s_lo[k][lane * 8]);
        float acc = uc_dot_bf16x8(wa, xa);
        if constexpr (LR_T > 256) {
            if (lane < LR_T / 8 - 32) {
                const uint4 xb = *reinterpret_cast<const uint4*>(&s_lo[k][(32 + lane) * 8]);
                acc += uc_dot_bf16x8(wb, xb);
            }
        }
        acc = warp_sum(acc);
        if (lane == k) mine = acc;
    }

    if (lane < n_tok) {
        s_x[lane][c] = rv * rsc * wn;
        s_sig[lane][c] = sigm(mine);
    }
    __syncthreads();

    if (tid < n_tok) {
        float sm = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) sm = fmaf(s_x[tid][cc], s_sig[tid][cc], sm);
        sm /= (float) HC;
        const int64_t out_idx = (int64_t) tid * N_T + d;
        if (mixed) mixed[out_idx] = sm;
        if (mixed16) mixed16[out_idx] = act16(sm);
        if (mixed_h) mixed_h[out_idx] = hf(sm);
    }
    slender::kernels::pdl_trigger();
#else
    (void) lo16_; (void) wu_raw; (void) R_; (void) rs_; (void) w;
    (void) mixed_; (void) mixed16_; (void) mixed_h_; (void) T; (void) wu_d;
#endif
}
template <int N_T>
__global__ void __launch_bounds__(256) bf16_dot_rows_kernel(const uint16_t* __restrict__ x16,
                                                            const uint16_t* __restrict__ w16,
                                                            float* __restrict__ y, int64_t T) {
    static_assert((N_T & 7) == 0, "bf16_dot_rows_kernel requires N_T to be a multiple of 8");
    constexpr int N8 = N_T / 8;
    __shared__ __align__(16) uint4 sw[N8];
    const int tid = threadIdx.x;
    const uint4* w4 = reinterpret_cast<const uint4*>(w16);
    for (int i = tid; i < N8; i += 256) sw[i] = w4[i];
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int64_t t = (int64_t) blockIdx.x * 8 + warp;
    if (t >= T) return;
    const uint4* xr = reinterpret_cast<const uint4*>(x16 + t * N_T);
    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
    for (int i = lane; i < N8; i += 32) {
        const uint4 xv = xr[i];
        const uint4 wv = sw[i];
        acc0 = fmaf(__uint_as_float(xv.x << 16), __uint_as_float(wv.x << 16), acc0);
        acc1 = fmaf(__uint_as_float(xv.x & 0xffff0000u), __uint_as_float(wv.x & 0xffff0000u), acc1);
        acc0 = fmaf(__uint_as_float(xv.y << 16), __uint_as_float(wv.y << 16), acc0);
        acc1 = fmaf(__uint_as_float(xv.y & 0xffff0000u), __uint_as_float(wv.y & 0xffff0000u), acc1);
        acc0 = fmaf(__uint_as_float(xv.z << 16), __uint_as_float(wv.z << 16), acc0);
        acc1 = fmaf(__uint_as_float(xv.z & 0xffff0000u), __uint_as_float(wv.z & 0xffff0000u), acc1);
        acc0 = fmaf(__uint_as_float(xv.w << 16), __uint_as_float(wv.w << 16), acc0);
        acc1 = fmaf(__uint_as_float(xv.w & 0xffff0000u), __uint_as_float(wv.w & 0xffff0000u), acc1);
    }
    const float sum = warp_sum(acc0 + acc1);
    if (lane == 0) y[t] = sum;
}
#endif
}  // namespace

void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const slender::kernels::KvHostPools* host, const slender::kernels::KvHostPools* stage) {
    if (T <= 0) return;
    kv_append_kernel<<<dim3((unsigned) T, 2, 8), 64, 0, (cudaStream_t) stream>>>(
        K, V, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale,
        host ? *host : slender::kernels::KvHostPools{}, stage ? *stage : slender::kernels::KvHostPools{});
    check("kv_append");
}
void set_act_f16(bool on) {
#if !defined(__HIPCC__)
    (void) on;   // CUDA: the activation image is always BF16
    return;
#else
    g_act_f16_host.store(on, std::memory_order_release);
    const int v = on ? 1 : 0;
    if (cudaMemcpyToSymbol(g_act_f16, &v, sizeof v) != cudaSuccess) {
        std::fprintf(stderr, "prefill: setting the FP16 activation image failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        std::exit(1);
    }
#endif
}
void set_f16_range(bool on) {
#if defined(__HIPCC__)
    const int v = on ? 1 : 0;
    if (cudaMemcpyToSymbol(g_f16_range_on, &v, sizeof v) != cudaSuccess) {
        std::fprintf(stderr, "prefill: setting the FP16 range check failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        std::exit(1);
    }
#else
    (void) on;
#endif
}
bool f16_range_read(float& max_abs, unsigned long long& over, bool reset) {
#if !defined(__HIPCC__)
    (void) max_abs; (void) over; (void) reset;
    return false;
#else
    unsigned bits = 0; unsigned long long o = 0;
    if (cudaMemcpyFromSymbol(&bits, g_f16_range_max, sizeof bits) != cudaSuccess ||
        cudaMemcpyFromSymbol(&o, g_f16_range_over, sizeof o) != cudaSuccess) { cudaGetLastError(); return false; }
    union { unsigned u; float f; } c; c.u = bits; max_abs = c.f; over = o;
    if (reset) {
        const unsigned z = 0; const unsigned long long zz = 0;
        cudaMemcpyToSymbol(g_f16_range_max, &z, sizeof z); cudaMemcpyToSymbol(g_f16_range_over, &zz, sizeof zz);
    }
    return true;
#endif
}
void to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_f16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("to_f16");
}
void round_f16(const float* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    round_f16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("round_f16");
}
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo) {
    if (n <= 0) return;
    to_bf16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (cudaStream_t) stream>>>(x, y, ylo, n);
    check("to_bf16");
}

void set_prefill_geom(int n_embd, int hc, int hc_lr, int ssm_k_heads, int ssm_v_heads, int ssm_conv_ch, int n_ff,
                      int n_head, int n_expert_used) {
    g_geom.n_embd = n_embd > 0 ? n_embd : 2560;
    g_geom.hc = hc > 0 ? hc : 4;
    g_geom.hc_lr = hc_lr > 0 ? hc_lr : 320;
    g_geom.ssm_k_heads = ssm_k_heads > 0 ? ssm_k_heads : 16;
    g_geom.ssm_v_heads = ssm_v_heads > 0 ? ssm_v_heads : 48;
    g_geom.ssm_conv_ch = ssm_conv_ch > 0 ? ssm_conv_ch : 10240;
    g_geom.n_ff = n_ff > 0 ? n_ff : 640;
    g_geom.n_head = n_head > 0 ? n_head : 24;
    g_geom.n_expert_used = n_expert_used > 0 ? n_expert_used : (g_geom.n_embd == 2048 ? 8 : 10);
}
void set_prefill_geom(int n_embd, int hc, int hc_lr, int ssm_k_heads, int ssm_v_heads, int ssm_conv_ch, int n_ff,
                      int n_head) {
    set_prefill_geom(n_embd, hc, hc_lr, ssm_k_heads, ssm_v_heads, ssm_conv_ch, n_ff, n_head, 0);
}

void gr_norm(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, int64_t T, void* stream,
             uint16_t* xn16_lo, bool f16img) {
    const int f = f16img ? 1 : 0;
    if (g_geom.n_embd == 2048)
        gr_norm_kernel<2048><<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(R, w_norm, eps, xn, xn16, xn16_lo, f);
    else
        gr_norm_kernel<2560><<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(R, w_norm, eps, xn, xn16, xn16_lo, f);
    check("gr_norm");
}
void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream,
                uint16_t* xn16_lo, int64_t ldx, bool f16img) {
    const int64_t d_stride = ldx > 0 ? ldx : (int64_t) g_geom.n_embd * HC;
    const int f = f16img ? 1 : 0;
    if (g_geom.n_embd == 2048)
        gr_norm_rs_kernel<2048><<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(R, w_norm, eps, rs, xn16, xn16_lo, d_stride, f);
    else
        gr_norm_rs_kernel<2560><<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(R, w_norm, eps, rs, xn16, xn16_lo, d_stride, f);
    check("gr_norm_rs");
}
void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16,
              int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    if (g_geom.n_embd == 2048)
        gr_mix_r_kernel<2048><<<blocks_for(T * 2048), 256, 0, (cudaStream_t) stream>>>(R, rs, w_norm, gated, mixed, mixed16, T,
                                                                                       mixed_h, mixed16_lo);
    else
        gr_mix_r_kernel<2560><<<blocks_for(T * 2560), 256, 0, (cudaStream_t) stream>>>(R, rs, w_norm, gated, mixed, mixed16, T,
                                                                                       mixed_h, mixed16_lo);
    check("gr_mix_r");
}
bool gr_upmix(const uint16_t* lo16, const uint16_t* w_up, const float* R, const float* rs, const float* w_norm,
              float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream, bool pdl_wait_prev) {
    const bool is2560 = (g_geom.n_embd == 2560 && g_geom.hc_lr == 320);
    const bool is2048 = (g_geom.n_embd == 2048 && g_geom.hc_lr == 256);
    if (!is2560 && !is2048) return false;
#if defined(__HIPCC__)
    (void) pdl_wait_prev;
    const int arch = hip_hc_arch();
    if (arch <= 0 || T <= 0 || g_act_f16_host.load(std::memory_order_acquire)) return false;
    if (lo16 == nullptr || w_up == nullptr || R == nullptr || rs == nullptr || w_norm == nullptr) return false;
    if ((((uintptr_t) lo16 | (uintptr_t) w_up | (uintptr_t) R | (uintptr_t) rs | (uintptr_t) w_norm) & 15u) != 0) return false;
    if ((mixed && (((uintptr_t) mixed) & 7u) != 0) || (mixed16 && (((uintptr_t) mixed16) & 3u) != 0) ||
        (mixed_h && (((uintptr_t) mixed_h) & 3u) != 0)) return false;
    const uint16_t* null_d = nullptr;
    if (arch >= 2) {
        if (is2048)
            gr_upmix_wmma_hip_kernel<2048, 256, false, false><<<dim3(2048 / UM_D, (unsigned) ((T + UM_T - 1) / UM_T)), 512, 0, (cudaStream_t) stream>>>(
                lo16, (const void*) w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T, null_d);
        else
            gr_upmix_wmma_hip_kernel<2560, 320, false, false><<<dim3(2560 / UM_D, (unsigned) ((T + UM_T - 1) / UM_T)), 512, 0, (cudaStream_t) stream>>>(
                lo16, (const void*) w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T, null_d);
    } else {
        const dim3 grid((unsigned) (g_geom.n_embd / 32), (unsigned) ((T + 63) / 64));
        if (is2048)
            gr_upmix_rdna2_hip_kernel<2048, 256, false, false><<<grid, 256, 0, (cudaStream_t) stream>>>(
                lo16, (const void*) w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T, null_d);
        else
            gr_upmix_rdna2_hip_kernel<2560, 320, false, false><<<grid, 256, 0, (cudaStream_t) stream>>>(
                lo16, (const void*) w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T, null_d);
    }
    check("gr_upmix");
    return true;
#else
    static std::atomic<int> ok_dev[64]{};   // per device: 0 not asked yet, 1 sm_80+, 2 no
    int dev = 0;
    if (T <= 0 || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int ok = ok_dev[dev].load(std::memory_order_acquire);
    if (ok == 0) {
        int major = 0;
        cudaFuncAttributes fa{};
        const bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          slender::cc_major_of(major) >= 8 &&
                          cudaFuncGetAttributes(&fa, gr_upmix_cuda_kernel<2048, 256>) == cudaSuccess &&
                          fa.binaryVersion >= 80;
        if (good) {
            cudaFuncSetAttribute(gr_upmix_cuda_kernel<2048, 256>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(gr_upmix_cuda_kernel<2048, 256, false, false, 64>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(gr_upmix_cuda_kernel<2560, 320>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(gr_upmix_cuda_kernel<2560, 320, false, false, 64>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
        }
        cudaGetLastError();
        ok = good ? 1 : 2;
        ok_dev[dev].store(ok, std::memory_order_release);
    }
    if (ok != 1) return false;
    static const bool smallm_on = [] {
        const char* v = std::getenv("SLENDER_GR_UP_SMALLM");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    cudaStream_t st = (cudaStream_t) stream;
    const uint16_t* null_d = nullptr;
    if (smallm_on && T >= 2 && T <= 32) {
        if ((((uintptr_t) lo16 | (uintptr_t) w_up) & 15u) != 0) return false;
        if (is2048)
            hc_launch_maybe_pdl(pdl_wait_prev, gr_upmix_smallm_cuda_kernel<2048, 256>, dim3(2048), dim3(128), 0, st,
                                lo16, (const void*) w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T, null_d);
        else
            hc_launch_maybe_pdl(pdl_wait_prev, gr_upmix_smallm_cuda_kernel<2560, 320>, dim3(2560), dim3(128), 0, st,
                                lo16, (const void*) w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T, null_d);
        check("gr_upmix");
        return true;
    }
    if ((((uintptr_t) lo16 | (uintptr_t) w_up | (uintptr_t) R | (uintptr_t) rs | (uintptr_t) w_norm |
          (uintptr_t) mixed | (uintptr_t) mixed16 | (uintptr_t) mixed_h) & 15u) != 0) return false;
    const int evict_w = (cuda_device_l2_bytes() < 24 * 1024 * 1024) ? 1 : 0;
    if (T <= 64) {
        if (is2048)
            hc_launch_maybe_pdl(pdl_wait_prev, gr_upmix_cuda_kernel<2048, 256, false, false, 64>,
                                dim3(2048 / UC_BD, 1u), dim3(256), 0, st,
                                lo16, (const void*) w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T, null_d, evict_w);
        else
            hc_launch_maybe_pdl(pdl_wait_prev, gr_upmix_cuda_kernel<2560, 320, false, false, 64>,
                                dim3(2560 / UC_BD, 1u), dim3(256), 0, st,
                                lo16, (const void*) w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T, null_d, evict_w);
    } else {
        if (is2048)
            hc_launch_maybe_pdl(pdl_wait_prev, gr_upmix_cuda_kernel<2048, 256>,
                                dim3(2048 / UC_BD, (unsigned) ((T + UC_BM - 1) / UC_BM)), dim3(256), 0, st,
                                lo16, (const void*) w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T, null_d, evict_w);
        else
            hc_launch_maybe_pdl(pdl_wait_prev, gr_upmix_cuda_kernel<2560, 320>,
                                dim3(2560 / UC_BD, (unsigned) ((T + UC_BM - 1) / UC_BM)), dim3(256), 0, st,
                                lo16, (const void*) w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T, null_d, evict_w);
    }
    check("gr_upmix");
    return true;
#endif
}
bool gr_upmix_q8_0(const uint16_t* lo16, const void* w_up_q8_0, const float* R, const float* rs, const float* w_norm,
                   float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream, bool pdl_wait_prev) {
#if defined(__HIPCC__)
    (void) pdl_wait_prev;
    static const bool upmix_q8_on = [] {
        const char* v = std::getenv("SLENDER_PF_UPMIX_Q8");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    const int arch = hip_hc_arch();
    if (!upmix_q8_on || arch <= 0 || T <= 0 || g_act_f16_host.load(std::memory_order_acquire)) return false;
    if (lo16 == nullptr || w_up_q8_0 == nullptr || R == nullptr || rs == nullptr || w_norm == nullptr) return false;
    if (((uintptr_t) w_up_q8_0 & 3u) != 0) return false;
    if ((((uintptr_t) lo16 | (uintptr_t) R | (uintptr_t) rs | (uintptr_t) w_norm) & 15u) != 0) return false;
    if ((mixed && (((uintptr_t) mixed) & 7u) != 0) || (mixed16 && (((uintptr_t) mixed16) & 3u) != 0) ||
        (mixed_h && (((uintptr_t) mixed_h) & 3u) != 0)) return false;
    const bool is2560 = (g_geom.n_embd == 2560 && g_geom.hc_lr == 320);
    const bool is2048 = (g_geom.n_embd == 2048 && g_geom.hc_lr == 256);
    if (!is2560 && !is2048) return false;
    slender::kernels::Q8SoaView soa{};
    const bool is_soa = slender::kernels::native_q8_0_soa_lookup(w_up_q8_0, soa) &&
                        soa.n_in == (int) g_geom.hc_lr && soa.n_out == (int) (HC * g_geom.n_embd) &&
                        (((uintptr_t) soa.qs) & 15u) == 0;
    const uint16_t* null_d = nullptr;
    if (arch >= 2) {
        const dim3 grid((unsigned) (g_geom.n_embd / UM_D), (unsigned) ((T + UM_T - 1) / UM_T));
        if (is_soa) {
            if (is2048)
                gr_upmix_wmma_hip_kernel<2048, 256, true, true><<<grid, 512, 0, (cudaStream_t) stream>>>(
                    lo16, (const void*) soa.qs, R, rs, w_norm, mixed, mixed16, mixed_h, T, soa.d);
            else
                gr_upmix_wmma_hip_kernel<2560, 320, true, true><<<grid, 512, 0, (cudaStream_t) stream>>>(
                    lo16, (const void*) soa.qs, R, rs, w_norm, mixed, mixed16, mixed_h, T, soa.d);
        } else {
            if (is2048)
                gr_upmix_wmma_hip_kernel<2048, 256, true, false><<<grid, 512, 0, (cudaStream_t) stream>>>(
                    lo16, w_up_q8_0, R, rs, w_norm, mixed, mixed16, mixed_h, T, null_d);
            else
                gr_upmix_wmma_hip_kernel<2560, 320, true, false><<<grid, 512, 0, (cudaStream_t) stream>>>(
                    lo16, w_up_q8_0, R, rs, w_norm, mixed, mixed16, mixed_h, T, null_d);
        }
    } else {
        const dim3 grid((unsigned) (g_geom.n_embd / 32), (unsigned) ((T + 63) / 64));
        if (is_soa) {
            if (is2048)
                gr_upmix_rdna2_hip_kernel<2048, 256, true, true><<<grid, 256, 0, (cudaStream_t) stream>>>(
                    lo16, (const void*) soa.qs, R, rs, w_norm, mixed, mixed16, mixed_h, T, soa.d);
            else
                gr_upmix_rdna2_hip_kernel<2560, 320, true, true><<<grid, 256, 0, (cudaStream_t) stream>>>(
                    lo16, (const void*) soa.qs, R, rs, w_norm, mixed, mixed16, mixed_h, T, soa.d);
        } else {
            if (is2048)
                gr_upmix_rdna2_hip_kernel<2048, 256, true, false><<<grid, 256, 0, (cudaStream_t) stream>>>(
                    lo16, w_up_q8_0, R, rs, w_norm, mixed, mixed16, mixed_h, T, null_d);
            else
                gr_upmix_rdna2_hip_kernel<2560, 320, true, false><<<grid, 256, 0, (cudaStream_t) stream>>>(
                    lo16, w_up_q8_0, R, rs, w_norm, mixed, mixed16, mixed_h, T, null_d);
        }
    }
    check("gr_upmix_q8_0");
    return true;
#else
    static const bool upmix_q8_on = [] {
        const char* v = std::getenv("SLENDER_PF_UPMIX_Q8");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    if (!upmix_q8_on || w_up_q8_0 == nullptr || ((uintptr_t) w_up_q8_0 & 1u) != 0) return false;
    const bool is2560 = (g_geom.n_embd == 2560 && g_geom.hc_lr == 320);
    const bool is2048 = (g_geom.n_embd == 2048 && g_geom.hc_lr == 256);
    if (!is2560 && !is2048) return false;
    static std::atomic<int> ok_dev[64]{};   // per device: 0 not asked yet, 1 sm_80+, 2 no
    int dev = 0;
    if (T <= 0 || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int ok = ok_dev[dev].load(std::memory_order_acquire);
    if (ok == 0) {
        int major = 0;
        cudaFuncAttributes fa{};
        const bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          slender::cc_major_of(major) >= 8 &&
                          cudaFuncGetAttributes(&fa, gr_upmix_cuda_kernel<2048, 256, true>) == cudaSuccess &&
                          fa.binaryVersion >= 80;
        if (good) {
            cudaFuncSetAttribute(gr_upmix_cuda_kernel<2048, 256, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(gr_upmix_cuda_kernel<2048, 256, true, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(gr_upmix_cuda_kernel<2048, 256, true, false, 64>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(gr_upmix_cuda_kernel<2048, 256, true, true, 64>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(gr_upmix_cuda_kernel<2560, 320, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(gr_upmix_cuda_kernel<2560, 320, true, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(gr_upmix_cuda_kernel<2560, 320, true, false, 64>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(gr_upmix_cuda_kernel<2560, 320, true, true, 64>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
        }
        cudaGetLastError();
        ok = good ? 1 : 2;
        ok_dev[dev].store(ok, std::memory_order_release);
    }
    if (ok != 1) return false;
    slender::kernels::Q8SoaView soa{};
    const bool is_soa = slender::kernels::native_q8_0_soa_lookup(w_up_q8_0, soa) &&
                        soa.n_in == (int) g_geom.hc_lr && soa.n_out == (int) (HC * g_geom.n_embd);
    static const bool smallm_on = [] {
        const char* v = std::getenv("SLENDER_GR_UP_SMALLM");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    cudaStream_t st = (cudaStream_t) stream;
    const uint16_t* null_d = nullptr;
    if (smallm_on && T >= 2 && T <= 32) {
        if (((uintptr_t) lo16 & 15u) != 0) return false;
        if (is_soa) {
            if (is2048)
                hc_launch_maybe_pdl(pdl_wait_prev, gr_upmix_smallm_cuda_kernel<2048, 256, true, true>,
                                    dim3(2048), dim3(128), 0, st,
                                    lo16, (const void*) soa.qs, R, rs, w_norm, mixed, mixed16, mixed_h, T, soa.d);
            else
                hc_launch_maybe_pdl(pdl_wait_prev, gr_upmix_smallm_cuda_kernel<2560, 320, true, true>,
                                    dim3(2560), dim3(128), 0, st,
                                    lo16, (const void*) soa.qs, R, rs, w_norm, mixed, mixed16, mixed_h, T, soa.d);
        } else {
            if (is2048)
                hc_launch_maybe_pdl(pdl_wait_prev, gr_upmix_smallm_cuda_kernel<2048, 256, true>,
                                    dim3(2048), dim3(128), 0, st,
                                    lo16, w_up_q8_0, R, rs, w_norm, mixed, mixed16, mixed_h, T, null_d);
            else
                hc_launch_maybe_pdl(pdl_wait_prev, gr_upmix_smallm_cuda_kernel<2560, 320, true>,
                                    dim3(2560), dim3(128), 0, st,
                                    lo16, w_up_q8_0, R, rs, w_norm, mixed, mixed16, mixed_h, T, null_d);
        }
        check("gr_upmix_q8_0");
        return true;
    }
    if ((((uintptr_t) lo16 | (uintptr_t) R | (uintptr_t) rs | (uintptr_t) w_norm |
          (uintptr_t) mixed | (uintptr_t) mixed16 | (uintptr_t) mixed_h) & 15u) != 0) return false;
    const int evict_w = (cuda_device_l2_bytes() < 24 * 1024 * 1024) ? 1 : 0;
    if (T <= 64) {
        if (is_soa) {
            if (is2048)
                hc_launch_maybe_pdl(pdl_wait_prev, gr_upmix_cuda_kernel<2048, 256, true, true, 64>,
                                    dim3(2048 / UC_BD, 1u), dim3(256), 0, st,
                                    lo16, (const void*) soa.qs, R, rs, w_norm, mixed, mixed16, mixed_h, T, soa.d, evict_w);
            else
                hc_launch_maybe_pdl(pdl_wait_prev, gr_upmix_cuda_kernel<2560, 320, true, true, 64>,
                                    dim3(2560 / UC_BD, 1u), dim3(256), 0, st,
                                    lo16, (const void*) soa.qs, R, rs, w_norm, mixed, mixed16, mixed_h, T, soa.d, evict_w);
        } else {
            if (is2048)
                hc_launch_maybe_pdl(pdl_wait_prev, gr_upmix_cuda_kernel<2048, 256, true, false, 64>,
                                    dim3(2048 / UC_BD, 1u), dim3(256), 0, st,
                                    lo16, w_up_q8_0, R, rs, w_norm, mixed, mixed16, mixed_h, T, null_d, evict_w);
            else
                hc_launch_maybe_pdl(pdl_wait_prev, gr_upmix_cuda_kernel<2560, 320, true, false, 64>,
                                    dim3(2560 / UC_BD, 1u), dim3(256), 0, st,
                                    lo16, w_up_q8_0, R, rs, w_norm, mixed, mixed16, mixed_h, T, null_d, evict_w);
        }
    } else if (is_soa) {
        if (is2048)
            hc_launch_maybe_pdl(pdl_wait_prev, gr_upmix_cuda_kernel<2048, 256, true, true>,
                                dim3(2048 / UC_BD, (unsigned) ((T + UC_BM - 1) / UC_BM)), dim3(256), 0, st,
                                lo16, (const void*) soa.qs, R, rs, w_norm, mixed, mixed16, mixed_h, T, soa.d, evict_w);
        else
            hc_launch_maybe_pdl(pdl_wait_prev, gr_upmix_cuda_kernel<2560, 320, true, true>,
                                dim3(2560 / UC_BD, (unsigned) ((T + UC_BM - 1) / UC_BM)), dim3(256), 0, st,
                                lo16, (const void*) soa.qs, R, rs, w_norm, mixed, mixed16, mixed_h, T, soa.d, evict_w);
    } else {
        if (is2048)
            hc_launch_maybe_pdl(pdl_wait_prev, gr_upmix_cuda_kernel<2048, 256, true>,
                                dim3(2048 / UC_BD, (unsigned) ((T + UC_BM - 1) / UC_BM)), dim3(256), 0, st,
                                lo16, w_up_q8_0, R, rs, w_norm, mixed, mixed16, mixed_h, T, null_d, evict_w);
        else
            hc_launch_maybe_pdl(pdl_wait_prev, gr_upmix_cuda_kernel<2560, 320, true>,
                                dim3(2560 / UC_BD, (unsigned) ((T + UC_BM - 1) / UC_BM)), dim3(256), 0, st,
                                lo16, w_up_q8_0, R, rs, w_norm, mixed, mixed16, mixed_h, T, null_d, evict_w);
    }
    check("gr_upmix_q8_0");
    return true;
#endif
}
int64_t pf_hc_strip_tokens() {
#if defined(__HIPCC__)
    static const int env_val = [] {
        const char* v = std::getenv("SLENDER_PF_HC_STRIP");
        if (v == nullptr || v[0] == '\0') return -1;   // unset -> default ON on RDNA2/3/4
        return std::atoi(v);
    }();
    if (env_val == 0) return 0;
    const int arch = hip_hc_arch();
    if (arch <= 0) return 0;
    if (env_val >= 32) return (int64_t) ((env_val / 32) * 32);
    // 256 tokens pins R_strip (8 MiB) + xn16_strip (4 MiB) + w_down/w_up (4.25 MiB) inside RX 6600's 32 MiB IC;
    // >=60 CUs (RX 6800/6900/7900/9070, 64-128 MiB IC) use 512 tokens.
    return hip_device_cu_count() >= 60 ? 512 : 256;
#else
    static const int env_val = [] {
        const char* v = std::getenv("SLENDER_PF_HC_STRIP");
        if (v == nullptr || v[0] == '\0') return -1;   // unset -> default ON on sm_80+
        return std::atoi(v);
    }();
    if (env_val == 0) return 0;
    const int cc = cuda_device_cc();
    if (cc < 80) return 0;
    if (env_val >= 32) return (int64_t) ((env_val / 32) * 32);
    const int l2_bytes = cuda_device_l2_bytes();
    const int l2_mib = l2_bytes / (1024 * 1024);
    if (l2_mib >= 60) return 512;   // 64-96 MiB L2 (RTX 4090 / 5090 / B200)
    if (l2_mib >= 44) return 384;   // 48 MiB L2 (RTX 4070 Ti / 4080)
    if (l2_mib >= 24) return 256;   // 32 MiB L2 (RTX 5060 Ti / 5070 / 4060 Ti / A100)
    if (l2_mib >= 12) return 128;   // 16-20 MiB L2
    return 64;                      // 4-6 MiB L2 (Ampere sm_86 RTX 30xx / A4000 / A6000)
#endif
}
bool gr_strip_prep_inject(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next,
                          const uint16_t* w_inj_next, float eps, float* rs, uint16_t* xn16, float* inj_next_out,
                          int64_t T, void* stream, bool pdl_wait_prev, int64_t ldx) {
#if defined(__HIPCC__)
    (void) pdl_wait_prev;
    if (hip_hc_arch() <= 0 || g_act_f16_host.load(std::memory_order_acquire)) return false;
    if (T <= 0 || R == nullptr || w_norm_next == nullptr || rs == nullptr || xn16 == nullptr) return false;
    if (g_geom.n_embd != 2048 && g_geom.n_embd != 2560) return false;
    const bool has_write = (bo != nullptr);
    const bool has_inj = (w_inj_next != nullptr && inj_next_out != nullptr);
    if (has_write && inj == nullptr) return false;
    const int64_t eff_ldx = ldx > 0 ? ldx : (int64_t) g_geom.n_embd * HC;
    if ((eff_ldx & 3) != 0 || (((uintptr_t) R | (uintptr_t) w_norm_next) & 15u) != 0 ||
        (has_write && (((uintptr_t) bo) & 15u) != 0) ||
        (((uintptr_t) xn16) & 7u) != 0 || (has_inj && (((uintptr_t) w_inj_next) & 7u) != 0)) {
        return false;
    }
    cudaStream_t st = (cudaStream_t) stream;
    if (g_geom.n_embd == 2048) {
        if (has_write && has_inj)
            gr_write_norm_rs_tok_hip_kernel<2048, 8, true, false, true><<<(unsigned) T, 256, 0, st>>>(
                R, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, w_inj_next,
                eps, rs, xn16, nullptr, inj_next_out, eff_ldx, 0);
        else if (has_write)
            gr_write_norm_rs_tok_hip_kernel<2048, 8, false, false, true><<<(unsigned) T, 256, 0, st>>>(
                R, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, nullptr,
                eps, rs, xn16, nullptr, nullptr, eff_ldx, 0);
        else if (has_inj)
            gr_write_norm_rs_tok_hip_kernel<2048, 8, true, false, false><<<(unsigned) T, 256, 0, st>>>(
                R, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, inj_ld, w_norm_next, w_inj_next,
                eps, rs, xn16, nullptr, inj_next_out, eff_ldx, 0);
        else
            gr_write_norm_rs_tok_hip_kernel<2048, 8, false, false, false><<<(unsigned) T, 256, 0, st>>>(
                R, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, inj_ld, w_norm_next, nullptr,
                eps, rs, xn16, nullptr, nullptr, eff_ldx, 0);
    } else {
        if (has_write && has_inj)
            gr_write_norm_rs_tok_hip_kernel<2560, 10, true, false, true><<<(unsigned) T, 256, 0, st>>>(
                R, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, w_inj_next,
                eps, rs, xn16, nullptr, inj_next_out, eff_ldx, 0);
        else if (has_write)
            gr_write_norm_rs_tok_hip_kernel<2560, 10, false, false, true><<<(unsigned) T, 256, 0, st>>>(
                R, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, nullptr,
                eps, rs, xn16, nullptr, nullptr, eff_ldx, 0);
        else if (has_inj)
            gr_write_norm_rs_tok_hip_kernel<2560, 10, true, false, false><<<(unsigned) T, 256, 0, st>>>(
                R, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, inj_ld, w_norm_next, w_inj_next,
                eps, rs, xn16, nullptr, inj_next_out, eff_ldx, 0);
        else
            gr_write_norm_rs_tok_hip_kernel<2560, 10, false, false, false><<<(unsigned) T, 256, 0, st>>>(
                R, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, inj_ld, w_norm_next, nullptr,
                eps, rs, xn16, nullptr, nullptr, eff_ldx, 0);
    }
    check("gr_strip_prep_inject");
    return true;
#else
    if (T <= 0 || R == nullptr || w_norm_next == nullptr || rs == nullptr || xn16 == nullptr) return false;
    if (g_geom.n_embd != 2048 && g_geom.n_embd != 2560) return false;
    const bool has_write = (bo != nullptr);
    const bool has_inj = (w_inj_next != nullptr && inj_next_out != nullptr);
    if (has_write && inj == nullptr) return false;
    const int64_t eff_ldx = ldx > 0 ? ldx : (int64_t) g_geom.n_embd * HC;
    if ((eff_ldx & 3) != 0 || (((uintptr_t) R | (uintptr_t) w_norm_next) & 15u) != 0 ||
        (has_write && (((uintptr_t) bo) & 15u) != 0) ||
        (((uintptr_t) xn16) & 7u) != 0 || (has_inj && (((uintptr_t) w_inj_next) & 7u) != 0)) {
        return false;
    }
    cudaStream_t st = (cudaStream_t) stream;
    const float* null_f = nullptr;
    const int32_t* null_i = nullptr;
    uint16_t* null_u16 = nullptr;
    const int f0 = 0;
    if (g_geom.n_embd == 2048) {
        if (has_write && has_inj)
            hc_launch_maybe_pdl(pdl_wait_prev, gr_write_norm_rs_tok_kernel<2048, 8, true, false, true>,
                                dim3((unsigned) T), dim3(256), 0, st,
                                R, bo, null_f, null_i, null_f, null_f, null_f, inj, inj_ld, w_norm_next, w_inj_next,
                                eps, rs, xn16, null_u16, inj_next_out, eff_ldx, f0);
        else if (has_write)
            hc_launch_maybe_pdl(pdl_wait_prev, gr_write_norm_rs_tok_kernel<2048, 8, false, false, true>,
                                dim3((unsigned) T), dim3(256), 0, st,
                                R, bo, null_f, null_i, null_f, null_f, null_f, inj, inj_ld, w_norm_next,
                                (const uint16_t*) nullptr, eps, rs, xn16, null_u16, (float*) nullptr, eff_ldx, f0);
        else if (has_inj)
            hc_launch_maybe_pdl(pdl_wait_prev, gr_write_norm_rs_tok_kernel<2048, 8, true, false, false>,
                                dim3((unsigned) T), dim3(256), 0, st,
                                R, null_f, null_f, null_i, null_f, null_f, null_f, null_f, inj_ld, w_norm_next,
                                w_inj_next, eps, rs, xn16, null_u16, inj_next_out, eff_ldx, f0);
        else
            hc_launch_maybe_pdl(pdl_wait_prev, gr_write_norm_rs_tok_kernel<2048, 8, false, false, false>,
                                dim3((unsigned) T), dim3(256), 0, st,
                                R, null_f, null_f, null_i, null_f, null_f, null_f, null_f, inj_ld, w_norm_next,
                                (const uint16_t*) nullptr, eps, rs, xn16, null_u16, (float*) nullptr, eff_ldx, f0);
    } else {
        if (has_write && has_inj)
            hc_launch_maybe_pdl(pdl_wait_prev, gr_write_norm_rs_tok_kernel<2560, 10, true, false, true>,
                                dim3((unsigned) T), dim3(256), 0, st,
                                R, bo, null_f, null_i, null_f, null_f, null_f, inj, inj_ld, w_norm_next, w_inj_next,
                                eps, rs, xn16, null_u16, inj_next_out, eff_ldx, f0);
        else if (has_write)
            hc_launch_maybe_pdl(pdl_wait_prev, gr_write_norm_rs_tok_kernel<2560, 10, false, false, true>,
                                dim3((unsigned) T), dim3(256), 0, st,
                                R, bo, null_f, null_i, null_f, null_f, null_f, inj, inj_ld, w_norm_next,
                                (const uint16_t*) nullptr, eps, rs, xn16, null_u16, (float*) nullptr, eff_ldx, f0);
        else if (has_inj)
            hc_launch_maybe_pdl(pdl_wait_prev, gr_write_norm_rs_tok_kernel<2560, 10, true, false, false>,
                                dim3((unsigned) T), dim3(256), 0, st,
                                R, null_f, null_f, null_i, null_f, null_f, null_f, null_f, inj_ld, w_norm_next,
                                w_inj_next, eps, rs, xn16, null_u16, inj_next_out, eff_ldx, f0);
        else
            hc_launch_maybe_pdl(pdl_wait_prev, gr_write_norm_rs_tok_kernel<2560, 10, false, false, false>,
                                dim3((unsigned) T), dim3(256), 0, st,
                                R, null_f, null_f, null_i, null_f, null_f, null_f, null_f, inj_ld, w_norm_next,
                                (const uint16_t*) nullptr, eps, rs, xn16, null_u16, (float*) nullptr, eff_ldx, f0);
    }
    check("gr_strip_prep_inject");
    return true;
#endif
}
#if !defined(__HIPCC__)
static int hc_down_pick_split_k(int64_t T, int64_t LR_val, int64_t split_buf_floats, int bm) {
    if (split_buf_floats <= 0) return 1;
    const int64_t m_tiles = (T + bm - 1) / bm;
    const int64_t n_tiles = LR_val / 64;
    const int64_t base_ctas = m_tiles * n_tiles;
    const int target_ctas = cuda_device_sm_count() * 2;
    int sk = 1;
    for (int cand : {16, 8, 4, 2}) {
        if (base_ctas * (cand / 2) < target_ctas && (int64_t) cand * T * LR_val <= split_buf_floats) {
            sk = cand;
            break;
        }
    }
    return sk;
}
static bool hc_down_sm80_ok() {
    static std::atomic<int> ok_dev[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int ok = ok_dev[dev].load(std::memory_order_acquire);
    if (ok == 0) {
        int major = 0;
        cudaFuncAttributes fa{};
        const bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          slender::cc_major_of(major) >= 8 &&
                          cudaFuncGetAttributes(&fa, gr_down_silu_cuda_kernel<2048, 256, false, false, false, 128>) == cudaSuccess &&
                          fa.binaryVersion >= 80;
        if (good) {
            auto max_smem = [](const void* fn) {
                cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            };
            max_smem((const void*) gr_down_silu_cuda_kernel<2048, 256, false, false, true, 128>);
            max_smem((const void*) gr_down_silu_cuda_kernel<2048, 256, false, false, false, 128>);
            max_smem((const void*) gr_down_silu_cuda_kernel<2048, 256, true, true, true, 128>);
            max_smem((const void*) gr_down_silu_cuda_kernel<2048, 256, true, true, false, 128>);
            max_smem((const void*) gr_down_silu_cuda_kernel<2048, 256, true, false, true, 128>);
            max_smem((const void*) gr_down_silu_cuda_kernel<2048, 256, true, false, false, 128>);
            max_smem((const void*) gr_down_silu_cuda_kernel<2560, 320, false, false, true, 128>);
            max_smem((const void*) gr_down_silu_cuda_kernel<2560, 320, false, false, false, 128>);
            max_smem((const void*) gr_down_silu_cuda_kernel<2560, 320, true, true, true, 128>);
            max_smem((const void*) gr_down_silu_cuda_kernel<2560, 320, true, true, false, 128>);
            max_smem((const void*) gr_down_silu_cuda_kernel<2560, 320, true, false, true, 128>);
            max_smem((const void*) gr_down_silu_cuda_kernel<2560, 320, true, false, false, 128>);
            max_smem((const void*) gr_down_silu_cuda_kernel<2048, 256, false, false, true, 64>);
            max_smem((const void*) gr_down_silu_cuda_kernel<2048, 256, true, true, true, 64>);
            max_smem((const void*) gr_down_silu_cuda_kernel<2048, 256, true, false, true, 64>);
            max_smem((const void*) gr_down_silu_cuda_kernel<2560, 320, false, false, true, 64>);
            max_smem((const void*) gr_down_silu_cuda_kernel<2560, 320, true, true, true, 64>);
            max_smem((const void*) gr_down_silu_cuda_kernel<2560, 320, true, false, true, 64>);
        }
        cudaGetLastError();
        ok = good ? 1 : 2;
        ok_dev[dev].store(ok, std::memory_order_release);
    }
    return ok == 1;
}
#endif
bool gr_down_silu(const uint16_t* xn16, const uint16_t* w_down, uint16_t* lo16, float* split_buf,
                  int64_t split_buf_floats, int64_t T, void* stream, bool pdl_wait_prev, int64_t ldx) {
#if defined(__HIPCC__)
    (void) pdl_wait_prev;
    const int arch = hip_hc_arch();
    if (arch <= 0 || g_act_f16_host.load(std::memory_order_acquire)) return false;
    const bool is2560 = (g_geom.n_embd == 2560 && g_geom.hc_lr == 320);
    const bool is2048 = (g_geom.n_embd == 2048 && g_geom.hc_lr == 256);
    if ((!is2560 && !is2048) || T <= 0 || xn16 == nullptr || w_down == nullptr || lo16 == nullptr) return false;
    const int64_t eff_ldx = ldx > 0 ? ldx : (int64_t) g_geom.n_embd * HC;
    if ((eff_ldx & 7) != 0 || (((uintptr_t) xn16 | (uintptr_t) w_down) & 15u) != 0 ||
        (((uintptr_t) lo16) & 7u) != 0) return false;
    const int64_t lr = g_geom.hc_lr;
    const int split_k = (split_buf != nullptr && (((uintptr_t) split_buf) & 15u) == 0)
                            ? hip_hc_down_pick_split_k(T, lr, split_buf_floats, 64)
                            : 1;
    cudaStream_t st = (cudaStream_t) stream;
    const dim3 grid((unsigned) (lr / 64), (unsigned) ((T + 63) / 64), (unsigned) split_k);
    const uint16_t* null_d = nullptr;
    if (arch >= 2) {
        if (split_k > 1) {
            if (is2048)
                gr_down_silu_wmma_hip_kernel<2048, 256, false, false, true><<<grid, 128, 0, st>>>(
                    xn16, (const void*) w_down, lo16, split_buf, T, eff_ldx, split_k, null_d);
            else
                gr_down_silu_wmma_hip_kernel<2560, 320, false, false, true><<<grid, 128, 0, st>>>(
                    xn16, (const void*) w_down, lo16, split_buf, T, eff_ldx, split_k, null_d);
            const int64_t n4 = (T * lr) / 4;
            gr_silu_splitk_reduce_hip_kernel<<<blocks_for(n4, 256), 256, 0, st>>>(split_buf, lo16, n4, split_k);
        } else {
            if (is2048)
                gr_down_silu_wmma_hip_kernel<2048, 256, false, false, false><<<grid, 128, 0, st>>>(
                    xn16, (const void*) w_down, lo16, nullptr, T, eff_ldx, 1, null_d);
            else
                gr_down_silu_wmma_hip_kernel<2560, 320, false, false, false><<<grid, 128, 0, st>>>(
                    xn16, (const void*) w_down, lo16, nullptr, T, eff_ldx, 1, null_d);
        }
    } else {
        if (split_k > 1) {
            if (is2048)
                gr_down_silu_rdna2_hip_kernel<2048, 256, false, false, true><<<grid, 128, 0, st>>>(
                    xn16, (const void*) w_down, lo16, split_buf, T, eff_ldx, split_k, null_d);
            else
                gr_down_silu_rdna2_hip_kernel<2560, 320, false, false, true><<<grid, 128, 0, st>>>(
                    xn16, (const void*) w_down, lo16, split_buf, T, eff_ldx, split_k, null_d);
            const int64_t n4 = (T * lr) / 4;
            gr_silu_splitk_reduce_hip_kernel<<<blocks_for(n4, 256), 256, 0, st>>>(split_buf, lo16, n4, split_k);
        } else {
            if (is2048)
                gr_down_silu_rdna2_hip_kernel<2048, 256, false, false, false><<<grid, 128, 0, st>>>(
                    xn16, (const void*) w_down, lo16, nullptr, T, eff_ldx, 1, null_d);
            else
                gr_down_silu_rdna2_hip_kernel<2560, 320, false, false, false><<<grid, 128, 0, st>>>(
                    xn16, (const void*) w_down, lo16, nullptr, T, eff_ldx, 1, null_d);
        }
    }
    check("gr_down_silu");
    return true;
#else
    const bool is2560 = (g_geom.n_embd == 2560 && g_geom.hc_lr == 320);
    const bool is2048 = (g_geom.n_embd == 2048 && g_geom.hc_lr == 256);
    if ((!is2560 && !is2048) || T <= 0 || xn16 == nullptr || w_down == nullptr || lo16 == nullptr) return false;
    const int64_t eff_ldx = ldx > 0 ? ldx : (int64_t) g_geom.n_embd * HC;
    if ((eff_ldx & 7) != 0 || (((uintptr_t) xn16 | (uintptr_t) w_down | (uintptr_t) lo16) & 15u) != 0) return false;
    if (!hc_down_sm80_ok()) return false;
    const int64_t lr = g_geom.hc_lr;
    const bool use64 = (T <= 64);
    const int bm = use64 ? 64 : 128;
    const int nth = use64 ? 128 : 256;
    const int split_k = (split_buf != nullptr && (((uintptr_t) split_buf) & 15u) == 0)
                            ? hc_down_pick_split_k(T, lr, split_buf_floats, bm)
                            : 1;
    cudaStream_t st = (cudaStream_t) stream;
    const dim3 grid((unsigned) (lr / 64), (unsigned) ((T + bm - 1) / bm), (unsigned) split_k);
    const uint16_t* null_d = nullptr;
    const int evict_w = (cuda_device_l2_bytes() < 24 * 1024 * 1024) ? 1 : 0;
    if (split_k > 1) {
        if (use64) {
            if (is2048)
                hc_launch_maybe_pdl(pdl_wait_prev, gr_down_silu_cuda_kernel<2048, 256, false, false, true, 64>,
                                    grid, dim3(nth), 0, st,
                                    xn16, (const void*) w_down, lo16, split_buf, T, eff_ldx, split_k, null_d, evict_w);
            else
                hc_launch_maybe_pdl(pdl_wait_prev, gr_down_silu_cuda_kernel<2560, 320, false, false, true, 64>,
                                    grid, dim3(nth), 0, st,
                                    xn16, (const void*) w_down, lo16, split_buf, T, eff_ldx, split_k, null_d, evict_w);
        } else {
            if (is2048)
                hc_launch_maybe_pdl(pdl_wait_prev, gr_down_silu_cuda_kernel<2048, 256, false, false, true, 128>,
                                    grid, dim3(nth), 0, st,
                                    xn16, (const void*) w_down, lo16, split_buf, T, eff_ldx, split_k, null_d, evict_w);
            else
                hc_launch_maybe_pdl(pdl_wait_prev, gr_down_silu_cuda_kernel<2560, 320, false, false, true, 128>,
                                    grid, dim3(nth), 0, st,
                                    xn16, (const void*) w_down, lo16, split_buf, T, eff_ldx, split_k, null_d, evict_w);
        }
        const int64_t n4 = (T * lr) / 4;
        hc_launch_maybe_pdl(true, gr_silu_splitk_reduce_kernel,
                            dim3(blocks_for(n4, 256)), dim3(256), 0, st,
                            (const float*) split_buf, lo16, n4, split_k);
    } else {
        float* null_p = nullptr;
        if (use64) {
            if (is2048)
                hc_launch_maybe_pdl(pdl_wait_prev, gr_down_silu_cuda_kernel<2048, 256, false, false, false, 64>,
                                    grid, dim3(nth), 0, st,
                                    xn16, (const void*) w_down, lo16, null_p, T, eff_ldx, 1, null_d, evict_w);
            else
                hc_launch_maybe_pdl(pdl_wait_prev, gr_down_silu_cuda_kernel<2560, 320, false, false, false, 64>,
                                    grid, dim3(nth), 0, st,
                                    xn16, (const void*) w_down, lo16, null_p, T, eff_ldx, 1, null_d, evict_w);
        } else {
            if (is2048)
                hc_launch_maybe_pdl(pdl_wait_prev, gr_down_silu_cuda_kernel<2048, 256, false, false, false, 128>,
                                    grid, dim3(nth), 0, st,
                                    xn16, (const void*) w_down, lo16, null_p, T, eff_ldx, 1, null_d, evict_w);
            else
                hc_launch_maybe_pdl(pdl_wait_prev, gr_down_silu_cuda_kernel<2560, 320, false, false, false, 128>,
                                    grid, dim3(nth), 0, st,
                                    xn16, (const void*) w_down, lo16, null_p, T, eff_ldx, 1, null_d, evict_w);
        }
    }
    check("gr_down_silu");
    return true;
#endif
}
bool gr_down_silu_q8_0(const uint16_t* xn16, const void* w_down_q8_0, uint16_t* lo16, float* split_buf,
                       int64_t split_buf_floats, int64_t T, void* stream, bool pdl_wait_prev, int64_t ldx) {
#if defined(__HIPCC__)
    (void) pdl_wait_prev;
    const int arch = hip_hc_arch();
    if (arch <= 0 || g_act_f16_host.load(std::memory_order_acquire)) return false;
    const bool is2560 = (g_geom.n_embd == 2560 && g_geom.hc_lr == 320);
    const bool is2048 = (g_geom.n_embd == 2048 && g_geom.hc_lr == 256);
    if ((!is2560 && !is2048) || T <= 0 || xn16 == nullptr || w_down_q8_0 == nullptr || lo16 == nullptr) return false;
    if (((uintptr_t) w_down_q8_0 & 3u) != 0) return false;
    const int64_t eff_ldx = ldx > 0 ? ldx : (int64_t) g_geom.n_embd * HC;
    if ((eff_ldx & 7) != 0 || (((uintptr_t) xn16) & 15u) != 0 || (((uintptr_t) lo16) & 7u) != 0) return false;
    const int64_t lr = g_geom.hc_lr;
    const int64_t d_tot = (int64_t) g_geom.n_embd * HC;
    slender::kernels::Q8SoaView soa{};
    const bool is_soa = slender::kernels::native_q8_0_soa_lookup(w_down_q8_0, soa) &&
                        soa.n_in == (int) d_tot && soa.n_out == (int) lr &&
                        (((uintptr_t) soa.qs) & 15u) == 0;
    const int split_k = (split_buf != nullptr && (((uintptr_t) split_buf) & 15u) == 0)
                            ? hip_hc_down_pick_split_k(T, lr, split_buf_floats, 64)
                            : 1;
    cudaStream_t st = (cudaStream_t) stream;
    const dim3 grid((unsigned) (lr / 64), (unsigned) ((T + 63) / 64), (unsigned) split_k);
    const uint16_t* null_d = nullptr;
    auto launch_down = [&](auto fn, const void* w_ptr, const uint16_t* d_ptr, float* sb, int sk) {
        fn<<<grid, 128, 0, st>>>(xn16, w_ptr, lo16, sb, T, eff_ldx, sk, d_ptr);
    };
    const void* w_arg = is_soa ? (const void*) soa.qs : w_down_q8_0;
    const uint16_t* d_arg = is_soa ? soa.d : null_d;
    if (arch >= 2) {
        if (split_k > 1) {
            if (is_soa) {
                if (is2048) launch_down(gr_down_silu_wmma_hip_kernel<2048, 256, true, true, true>, w_arg, d_arg, split_buf, split_k);
                else launch_down(gr_down_silu_wmma_hip_kernel<2560, 320, true, true, true>, w_arg, d_arg, split_buf, split_k);
            } else {
                if (is2048) launch_down(gr_down_silu_wmma_hip_kernel<2048, 256, true, false, true>, w_arg, d_arg, split_buf, split_k);
                else launch_down(gr_down_silu_wmma_hip_kernel<2560, 320, true, false, true>, w_arg, d_arg, split_buf, split_k);
            }
            const int64_t n4 = (T * lr) / 4;
            gr_silu_splitk_reduce_hip_kernel<<<blocks_for(n4, 256), 256, 0, st>>>(split_buf, lo16, n4, split_k);
        } else {
            if (is_soa) {
                if (is2048) launch_down(gr_down_silu_wmma_hip_kernel<2048, 256, true, true, false>, w_arg, d_arg, nullptr, 1);
                else launch_down(gr_down_silu_wmma_hip_kernel<2560, 320, true, true, false>, w_arg, d_arg, nullptr, 1);
            } else {
                if (is2048) launch_down(gr_down_silu_wmma_hip_kernel<2048, 256, true, false, false>, w_arg, d_arg, nullptr, 1);
                else launch_down(gr_down_silu_wmma_hip_kernel<2560, 320, true, false, false>, w_arg, d_arg, nullptr, 1);
            }
        }
    } else {
        if (split_k > 1) {
            if (is_soa) {
                if (is2048) launch_down(gr_down_silu_rdna2_hip_kernel<2048, 256, true, true, true>, w_arg, d_arg, split_buf, split_k);
                else launch_down(gr_down_silu_rdna2_hip_kernel<2560, 320, true, true, true>, w_arg, d_arg, split_buf, split_k);
            } else {
                if (is2048) launch_down(gr_down_silu_rdna2_hip_kernel<2048, 256, true, false, true>, w_arg, d_arg, split_buf, split_k);
                else launch_down(gr_down_silu_rdna2_hip_kernel<2560, 320, true, false, true>, w_arg, d_arg, split_buf, split_k);
            }
            const int64_t n4 = (T * lr) / 4;
            gr_silu_splitk_reduce_hip_kernel<<<blocks_for(n4, 256), 256, 0, st>>>(split_buf, lo16, n4, split_k);
        } else {
            if (is_soa) {
                if (is2048) launch_down(gr_down_silu_rdna2_hip_kernel<2048, 256, true, true, false>, w_arg, d_arg, nullptr, 1);
                else launch_down(gr_down_silu_rdna2_hip_kernel<2560, 320, true, true, false>, w_arg, d_arg, nullptr, 1);
            } else {
                if (is2048) launch_down(gr_down_silu_rdna2_hip_kernel<2048, 256, true, false, false>, w_arg, d_arg, nullptr, 1);
                else launch_down(gr_down_silu_rdna2_hip_kernel<2560, 320, true, false, false>, w_arg, d_arg, nullptr, 1);
            }
        }
    }
    check("gr_down_silu_q8_0");
    return true;
#else
    const bool is2560 = (g_geom.n_embd == 2560 && g_geom.hc_lr == 320);
    const bool is2048 = (g_geom.n_embd == 2048 && g_geom.hc_lr == 256);
    if ((!is2560 && !is2048) || T <= 0 || xn16 == nullptr || w_down_q8_0 == nullptr || lo16 == nullptr) return false;
    if (((uintptr_t) w_down_q8_0 & 1u) != 0) return false;
    const int64_t eff_ldx = ldx > 0 ? ldx : (int64_t) g_geom.n_embd * HC;
    if ((eff_ldx & 7) != 0 || (((uintptr_t) xn16 | (uintptr_t) lo16) & 15u) != 0) return false;
    if (!hc_down_sm80_ok()) return false;
    const int64_t lr = g_geom.hc_lr;
    const int64_t d_tot = (int64_t) g_geom.n_embd * HC;
    slender::kernels::Q8SoaView soa{};
    const bool is_soa = slender::kernels::native_q8_0_soa_lookup(w_down_q8_0, soa) &&
                        soa.n_in == (int) d_tot && soa.n_out == (int) lr;
    const bool use64 = (T <= 64);
    const int bm = use64 ? 64 : 128;
    const int nth = use64 ? 128 : 256;
    const int split_k = (split_buf != nullptr && (((uintptr_t) split_buf) & 15u) == 0)
                            ? hc_down_pick_split_k(T, lr, split_buf_floats, bm)
                            : 1;
    cudaStream_t st = (cudaStream_t) stream;
    const dim3 grid((unsigned) (lr / 64), (unsigned) ((T + bm - 1) / bm), (unsigned) split_k);
    const uint16_t* null_d = nullptr;
    const int evict_w = (cuda_device_l2_bytes() < 24 * 1024 * 1024) ? 1 : 0;
    if (split_k > 1) {
        if (use64) {
            if (is_soa) {
                if (is2048)
                    hc_launch_maybe_pdl(pdl_wait_prev, gr_down_silu_cuda_kernel<2048, 256, true, true, true, 64>,
                                        grid, dim3(nth), 0, st,
                                        xn16, (const void*) soa.qs, lo16, split_buf, T, eff_ldx, split_k, soa.d, evict_w);
                else
                    hc_launch_maybe_pdl(pdl_wait_prev, gr_down_silu_cuda_kernel<2560, 320, true, true, true, 64>,
                                        grid, dim3(nth), 0, st,
                                        xn16, (const void*) soa.qs, lo16, split_buf, T, eff_ldx, split_k, soa.d, evict_w);
            } else {
                if (is2048)
                    hc_launch_maybe_pdl(pdl_wait_prev, gr_down_silu_cuda_kernel<2048, 256, true, false, true, 64>,
                                        grid, dim3(nth), 0, st,
                                        xn16, w_down_q8_0, lo16, split_buf, T, eff_ldx, split_k, null_d, evict_w);
                else
                    hc_launch_maybe_pdl(pdl_wait_prev, gr_down_silu_cuda_kernel<2560, 320, true, false, true, 64>,
                                        grid, dim3(nth), 0, st,
                                        xn16, w_down_q8_0, lo16, split_buf, T, eff_ldx, split_k, null_d, evict_w);
            }
        } else if (is_soa) {
            if (is2048)
                hc_launch_maybe_pdl(pdl_wait_prev, gr_down_silu_cuda_kernel<2048, 256, true, true, true, 128>,
                                    grid, dim3(nth), 0, st,
                                    xn16, (const void*) soa.qs, lo16, split_buf, T, eff_ldx, split_k, soa.d, evict_w);
            else
                hc_launch_maybe_pdl(pdl_wait_prev, gr_down_silu_cuda_kernel<2560, 320, true, true, true, 128>,
                                    grid, dim3(nth), 0, st,
                                    xn16, (const void*) soa.qs, lo16, split_buf, T, eff_ldx, split_k, soa.d, evict_w);
        } else {
            if (is2048)
                hc_launch_maybe_pdl(pdl_wait_prev, gr_down_silu_cuda_kernel<2048, 256, true, false, true, 128>,
                                    grid, dim3(nth), 0, st,
                                    xn16, w_down_q8_0, lo16, split_buf, T, eff_ldx, split_k, null_d, evict_w);
            else
                hc_launch_maybe_pdl(pdl_wait_prev, gr_down_silu_cuda_kernel<2560, 320, true, false, true, 128>,
                                    grid, dim3(nth), 0, st,
                                    xn16, w_down_q8_0, lo16, split_buf, T, eff_ldx, split_k, null_d, evict_w);
        }
        const int64_t n4 = (T * lr) / 4;
        hc_launch_maybe_pdl(true, gr_silu_splitk_reduce_kernel,
                            dim3(blocks_for(n4, 256)), dim3(256), 0, st,
                            (const float*) split_buf, lo16, n4, split_k);
    } else {
        float* null_p = nullptr;
        if (use64) {
            if (is_soa) {
                if (is2048)
                    hc_launch_maybe_pdl(pdl_wait_prev, gr_down_silu_cuda_kernel<2048, 256, true, true, false, 64>,
                                        grid, dim3(nth), 0, st,
                                        xn16, (const void*) soa.qs, lo16, null_p, T, eff_ldx, 1, soa.d, evict_w);
                else
                    hc_launch_maybe_pdl(pdl_wait_prev, gr_down_silu_cuda_kernel<2560, 320, true, true, false, 64>,
                                        grid, dim3(nth), 0, st,
                                        xn16, (const void*) soa.qs, lo16, null_p, T, eff_ldx, 1, soa.d, evict_w);
            } else {
                if (is2048)
                    hc_launch_maybe_pdl(pdl_wait_prev, gr_down_silu_cuda_kernel<2048, 256, true, false, false, 64>,
                                        grid, dim3(nth), 0, st,
                                        xn16, w_down_q8_0, lo16, null_p, T, eff_ldx, 1, null_d, evict_w);
                else
                    hc_launch_maybe_pdl(pdl_wait_prev, gr_down_silu_cuda_kernel<2560, 320, true, false, false, 64>,
                                        grid, dim3(nth), 0, st,
                                        xn16, w_down_q8_0, lo16, null_p, T, eff_ldx, 1, null_d, evict_w);
            }
        } else if (is_soa) {
            if (is2048)
                hc_launch_maybe_pdl(pdl_wait_prev, gr_down_silu_cuda_kernel<2048, 256, true, true, false, 128>,
                                    grid, dim3(nth), 0, st,
                                    xn16, (const void*) soa.qs, lo16, null_p, T, eff_ldx, 1, soa.d, evict_w);
            else
                hc_launch_maybe_pdl(pdl_wait_prev, gr_down_silu_cuda_kernel<2560, 320, true, true, false, 128>,
                                    grid, dim3(nth), 0, st,
                                    xn16, (const void*) soa.qs, lo16, null_p, T, eff_ldx, 1, soa.d, evict_w);
        } else {
            if (is2048)
                hc_launch_maybe_pdl(pdl_wait_prev, gr_down_silu_cuda_kernel<2048, 256, true, false, false, 128>,
                                    grid, dim3(nth), 0, st,
                                    xn16, w_down_q8_0, lo16, null_p, T, eff_ldx, 1, null_d, evict_w);
            else
                hc_launch_maybe_pdl(pdl_wait_prev, gr_down_silu_cuda_kernel<2560, 320, true, false, false, 128>,
                                    grid, dim3(nth), 0, st,
                                    xn16, w_down_q8_0, lo16, null_p, T, eff_ldx, 1, null_d, evict_w);
        }
    }
    check("gr_down_silu_q8_0");
    return true;
#endif
}
bool pf_fuse_combine_write_on() {
#if defined(__HIPCC__)
    static const int env = [] {
        const char* v = std::getenv("SLENDER_PF_FUSE_COMBINE_WRITE");
        return v && v[0] ? (v[0] != '0' ? 1 : 0) : -1;
    }();
    return env >= 0 ? (env != 0) : (hip_hc_arch() > 0);
#else
    static const int env = [] {
        const char* v = std::getenv("SLENDER_PF_FUSE_COMBINE_WRITE");
        return v && v[0] ? (v[0] != '0' ? 1 : 0) : -1;
    }();
    return env >= 0 ? (env != 0) : is_ampere_ada_blackwell_desktop();
#endif
}
void gr_write_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next, float eps,
                      float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx, bool f16img) {
    if (T <= 0) return;
    const int64_t d_stride = ldx > 0 ? ldx : (int64_t) g_geom.n_embd * HC;
    const int f = f16img ? 1 : 0;
#if defined(__HIPCC__)
    if (pf_fuse_combine_write_on() && T >= 64 && (d_stride & 3) == 0 &&
        (g_geom.n_embd == 2048 || g_geom.n_embd == 2560) &&
        (((uintptr_t) R | (uintptr_t) bo | (uintptr_t) w_norm_next) & 15u) == 0 &&
        (((uintptr_t) xn16) & 7u) == 0 &&
        (xn16_lo == nullptr || (((uintptr_t) xn16_lo) & 7u) == 0)) {
        if (g_geom.n_embd == 2048)
            gr_write_norm_rs_tok_hip_kernel<2048, 8, false, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
                R, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, nullptr,
                eps, rs, xn16, xn16_lo, nullptr, d_stride, f);
        else
            gr_write_norm_rs_tok_hip_kernel<2560, 10, false, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
                R, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, nullptr,
                eps, rs, xn16, xn16_lo, nullptr, d_stride, f);
        check("gr_write_norm_rs_tok");
        return;
    }
#else
    if (pf_fuse_combine_write_on() && T >= 64 && (d_stride & 3) == 0 &&
        (g_geom.n_embd == 2048 || g_geom.n_embd == 2560) &&
        (((uintptr_t) R | (uintptr_t) bo | (uintptr_t) w_norm_next) & 15u) == 0 &&
        (((uintptr_t) xn16) & 7u) == 0 &&
        (xn16_lo == nullptr || (((uintptr_t) xn16_lo) & 7u) == 0)) {
        if (g_geom.n_embd == 2048)
            gr_write_norm_rs_tok_kernel<2048, 8, false, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
                R, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, nullptr,
                eps, rs, xn16, xn16_lo, nullptr, d_stride, f);
        else
            gr_write_norm_rs_tok_kernel<2560, 10, false, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
                R, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, nullptr,
                eps, rs, xn16, xn16_lo, nullptr, d_stride, f);
        check("gr_write_norm_rs_tok");
        return;
    }
#endif
    if (g_geom.n_embd == 2048)
        gr_write_norm_rs_kernel<2048><<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(R, bo, inj, inj_ld, w_norm_next, eps,
                                                                                              rs, xn16, xn16_lo, d_stride, f);
    else
        gr_write_norm_rs_kernel<2560><<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(R, bo, inj, inj_ld, w_norm_next, eps,
                                                                                              rs, xn16, xn16_lo, d_stride, f);
    check("gr_write_norm_rs");
}
bool gr_write_norm_rs_inject(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next,
                             const uint16_t* w_inj_next, float eps, float* rs, uint16_t* xn16, float* inj_next_out,
                             int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx, bool f16img) {
#if defined(__HIPCC__)
    if (hip_hc_arch() <= 0 || g_act_f16_host.load(std::memory_order_acquire)) return false;
    if (T <= 0 || w_inj_next == nullptr || inj_next_out == nullptr || f16img || xn16_lo != nullptr) return false;
    if (g_geom.n_embd != 2048 && g_geom.n_embd != 2560) return false;
    const int64_t eff_ldx = ldx > 0 ? ldx : (int64_t) g_geom.n_embd * HC;
    if ((eff_ldx & 3) != 0 || (((uintptr_t) R | (uintptr_t) bo | (uintptr_t) w_norm_next) & 15u) != 0 ||
        (((uintptr_t) xn16 | (uintptr_t) w_inj_next) & 7u) != 0) return false;
    if (g_geom.n_embd == 2048)
        gr_write_norm_rs_tok_hip_kernel<2048, 8, true, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, w_inj_next,
            eps, rs, xn16, nullptr, inj_next_out, eff_ldx, 0);
    else
        gr_write_norm_rs_tok_hip_kernel<2560, 10, true, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, w_inj_next,
            eps, rs, xn16, nullptr, inj_next_out, eff_ldx, 0);
    check("gr_write_norm_rs_inject");
    return true;
#else
    if (T <= 0 || w_inj_next == nullptr || inj_next_out == nullptr || f16img || xn16_lo != nullptr) return false;
    if (g_geom.n_embd != 2048 && g_geom.n_embd != 2560) return false;
    const int64_t eff_ldx = ldx > 0 ? ldx : (int64_t) g_geom.n_embd * HC;
    if ((eff_ldx & 3) != 0 || (((uintptr_t) R | (uintptr_t) bo | (uintptr_t) w_norm_next) & 15u) != 0 ||
        (((uintptr_t) xn16 | (uintptr_t) w_inj_next) & 7u) != 0) return false;
    if (g_geom.n_embd == 2048)
        gr_write_norm_rs_tok_kernel<2048, 8, true, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, w_inj_next,
            eps, rs, xn16, nullptr, inj_next_out, eff_ldx, 0);
    else
        gr_write_norm_rs_tok_kernel<2560, 10, true, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, w_inj_next,
            eps, rs, xn16, nullptr, inj_next_out, eff_ldx, 0);
    check("gr_write_norm_rs_inject");
    return true;
#endif
}
bool gr_combine_f32_write_norm_rs(float* R, const float* Dm, const int32_t* slot, const float* w, const float* shared,
                                  const float* sg, const float* inj, int64_t inj_ld, const float* w_norm_next,
                                  float eps, float* rs, uint16_t* xn16, int64_t T, void* stream,
                                  uint16_t* xn16_lo, int64_t ldx, bool f16img) {
#if defined(__HIPCC__)
    if (hip_hc_arch() <= 0 || T <= 0) return false;
    const int n_embd = g_geom.n_embd;
    const int k_used = g_geom.n_expert_used;
    if ((n_embd != 2048 && n_embd != 2560) || (k_used != 8 && k_used != 10)) return false;
    const int64_t eff_ldx = ldx > 0 ? ldx : (int64_t) n_embd * HC;
    if ((eff_ldx & 3) != 0 ||
        (((uintptr_t) R | (uintptr_t) Dm | (uintptr_t) shared | (uintptr_t) w_norm_next) & 15u) != 0 ||
        (((uintptr_t) xn16) & 7u) != 0 || (xn16_lo != nullptr && (((uintptr_t) xn16_lo) & 7u) != 0)) return false;
    const int f = f16img ? 1 : 0;
    if (n_embd == 2048 && k_used == 8)
        gr_write_norm_rs_tok_hip_kernel<2048, 8, false, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, nullptr,
            eps, rs, xn16, xn16_lo, nullptr, eff_ldx, f);
    else if (n_embd == 2048 && k_used == 10)
        gr_write_norm_rs_tok_hip_kernel<2048, 10, false, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, nullptr,
            eps, rs, xn16, xn16_lo, nullptr, eff_ldx, f);
    else if (n_embd == 2560 && k_used == 10)
        gr_write_norm_rs_tok_hip_kernel<2560, 10, false, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, nullptr,
            eps, rs, xn16, xn16_lo, nullptr, eff_ldx, f);
    else
        gr_write_norm_rs_tok_hip_kernel<2560, 8, false, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, nullptr,
            eps, rs, xn16, xn16_lo, nullptr, eff_ldx, f);
    check("gr_combine_f32_write_norm_rs");
    return true;
#else
    if (T <= 0) return false;
    const int n_embd = g_geom.n_embd;
    const int k_used = g_geom.n_expert_used;
    if ((n_embd != 2048 && n_embd != 2560) || (k_used != 8 && k_used != 10)) return false;
    const int64_t eff_ldx = ldx > 0 ? ldx : (int64_t) n_embd * HC;
    if ((eff_ldx & 3) != 0 ||
        (((uintptr_t) R | (uintptr_t) Dm | (uintptr_t) shared | (uintptr_t) w_norm_next) & 15u) != 0 ||
        (((uintptr_t) xn16) & 7u) != 0 || (xn16_lo != nullptr && (((uintptr_t) xn16_lo) & 7u) != 0)) return false;
    const int f = f16img ? 1 : 0;
    if (n_embd == 2048 && k_used == 8)
        gr_write_norm_rs_tok_kernel<2048, 8, false, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, nullptr,
            eps, rs, xn16, xn16_lo, nullptr, eff_ldx, f);
    else if (n_embd == 2048 && k_used == 10)
        gr_write_norm_rs_tok_kernel<2048, 10, false, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, nullptr,
            eps, rs, xn16, xn16_lo, nullptr, eff_ldx, f);
    else if (n_embd == 2560 && k_used == 10)
        gr_write_norm_rs_tok_kernel<2560, 10, false, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, nullptr,
            eps, rs, xn16, xn16_lo, nullptr, eff_ldx, f);
    else
        gr_write_norm_rs_tok_kernel<2560, 8, false, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, nullptr,
            eps, rs, xn16, xn16_lo, nullptr, eff_ldx, f);
    check("gr_combine_f32_write_norm_rs");
    return true;
#endif
}
bool gr_combine_f32_write_norm_rs_inject(float* R, const float* Dm, const int32_t* slot, const float* w,
                                         const float* shared, const float* sg, const float* inj, int64_t inj_ld,
                                         const float* w_norm_next, const uint16_t* w_inj_next, float eps, float* rs,
                                         uint16_t* xn16, float* inj_next_out, int64_t T, void* stream,
                                         uint16_t* xn16_lo, int64_t ldx, bool f16img) {
#if defined(__HIPCC__)
    if (hip_hc_arch() <= 0 || g_act_f16_host.load(std::memory_order_acquire)) return false;
    if (T <= 0 || w_inj_next == nullptr || inj_next_out == nullptr || f16img || xn16_lo != nullptr) return false;
    const int n_embd = g_geom.n_embd;
    const int k_used = g_geom.n_expert_used;
    if ((n_embd != 2048 && n_embd != 2560) || (k_used != 8 && k_used != 10)) return false;
    const int64_t eff_ldx = ldx > 0 ? ldx : (int64_t) n_embd * HC;
    if ((eff_ldx & 3) != 0 ||
        (((uintptr_t) R | (uintptr_t) Dm | (uintptr_t) shared | (uintptr_t) w_norm_next) & 15u) != 0 ||
        (((uintptr_t) xn16 | (uintptr_t) w_inj_next) & 7u) != 0) return false;
    if (n_embd == 2048 && k_used == 8)
        gr_write_norm_rs_tok_hip_kernel<2048, 8, true, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next,
            eps, rs, xn16, nullptr, inj_next_out, eff_ldx, 0);
    else if (n_embd == 2048 && k_used == 10)
        gr_write_norm_rs_tok_hip_kernel<2048, 10, true, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next,
            eps, rs, xn16, nullptr, inj_next_out, eff_ldx, 0);
    else if (n_embd == 2560 && k_used == 10)
        gr_write_norm_rs_tok_hip_kernel<2560, 10, true, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next,
            eps, rs, xn16, nullptr, inj_next_out, eff_ldx, 0);
    else
        gr_write_norm_rs_tok_hip_kernel<2560, 8, true, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next,
            eps, rs, xn16, nullptr, inj_next_out, eff_ldx, 0);
    check("gr_combine_f32_write_norm_rs_inject");
    return true;
#else
    if (T <= 0 || w_inj_next == nullptr || inj_next_out == nullptr || f16img || xn16_lo != nullptr) return false;
    const int n_embd = g_geom.n_embd;
    const int k_used = g_geom.n_expert_used;
    if ((n_embd != 2048 && n_embd != 2560) || (k_used != 8 && k_used != 10)) return false;
    const int64_t eff_ldx = ldx > 0 ? ldx : (int64_t) n_embd * HC;
    if ((eff_ldx & 3) != 0 ||
        (((uintptr_t) R | (uintptr_t) Dm | (uintptr_t) shared | (uintptr_t) w_norm_next) & 15u) != 0 ||
        (((uintptr_t) xn16 | (uintptr_t) w_inj_next) & 7u) != 0) return false;
    if (n_embd == 2048 && k_used == 8)
        gr_write_norm_rs_tok_kernel<2048, 8, true, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next,
            eps, rs, xn16, nullptr, inj_next_out, eff_ldx, 0);
    else if (n_embd == 2048 && k_used == 10)
        gr_write_norm_rs_tok_kernel<2048, 10, true, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next,
            eps, rs, xn16, nullptr, inj_next_out, eff_ldx, 0);
    else if (n_embd == 2560 && k_used == 10)
        gr_write_norm_rs_tok_kernel<2560, 10, true, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next,
            eps, rs, xn16, nullptr, inj_next_out, eff_ldx, 0);
    else
        gr_write_norm_rs_tok_kernel<2560, 8, true, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next,
            eps, rs, xn16, nullptr, inj_next_out, eff_ldx, 0);
    check("gr_combine_f32_write_norm_rs_inject");
    return true;
#endif
}
void gr_write_cvec_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* v_l,
                           const float* s_l, const int* on, int mode, const float* w_norm_next, float eps, float* rs,
                           uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx, bool f16img) {
    const int64_t d_stride = ldx > 0 ? ldx : (int64_t) g_geom.n_embd * HC;
    const int f = f16img ? 1 : 0;
    if (g_geom.n_embd == 2048)
        gr_write_cvec_norm_rs_kernel<2048><<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(
            R, bo, inj, inj_ld, v_l, s_l, on, mode, w_norm_next, eps, rs, xn16, xn16_lo, d_stride, f);
    else
        gr_write_cvec_norm_rs_kernel<2560><<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(
            R, bo, inj, inj_ld, v_l, s_l, on, mode, w_norm_next, eps, rs, xn16, xn16_lo, d_stride, f);
    check("gr_write_cvec_norm_rs");
}
void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo) {
    if (T <= 0) return;
    const int64_t n = T * (int64_t) g_geom.hc_lr;
    if (!lo16_lo && (g_geom.hc_lr & 3) == 0 && (((uintptr_t) lo) & 15u) == 0 && (((uintptr_t) lo16) & 7u) == 0) {
        const int64_t n4 = n / 4;
        gr_silu4_kernel<<<blocks_for(n4), 256, 0, (cudaStream_t) stream>>>(
            reinterpret_cast<const float4*>(lo), reinterpret_cast<uint2*>(lo16), n4);
        check("gr_silu");
        return;
    }
    gr_silu_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(lo, lo16, lo16_lo, n);
    check("gr_silu");
}
void gr_mix(const float* xn, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream,
            uint16_t* mixed_h, uint16_t* mixed16_lo) {
    if (g_geom.n_embd == 2048)
        gr_mix_kernel<2048><<<blocks_for(T * 2048), 256, 0, (cudaStream_t) stream>>>(xn, gated, mixed, mixed16, T, mixed_h, mixed16_lo);
    else
        gr_mix_kernel<2560><<<blocks_for(T * 2560), 256, 0, (cudaStream_t) stream>>>(xn, gated, mixed, mixed16, T, mixed_h, mixed16_lo);
    check("gr_mix");
}
void gr_write(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream) {
    if (g_geom.n_embd == 2048)
        gr_write_kernel<2048><<<blocks_for(T * 2048 * HC), 256, 0, (cudaStream_t) stream>>>(R, bo, inj, inj_ld, T);
    else
        gr_write_kernel<2560><<<blocks_for(T * 2560 * HC), 256, 0, (cudaStream_t) stream>>>(R, bo, inj, inj_ld, T);
    check("gr_write");
}
void gr_broadcast(const float* e, float* R, int64_t T, void* stream) {
    if (g_geom.n_embd == 2048)
        gr_broadcast_kernel<2048><<<blocks_for(T * 2048 * HC), 256, 0, (cudaStream_t) stream>>>(e, R, T);
    else
        gr_broadcast_kernel<2560><<<blocks_for(T * 2560 * HC), 256, 0, (cudaStream_t) stream>>>(e, R, T);
    check("gr_broadcast");
}
void overlay_img_emb(float* R, const float* img, int64_t dst_row0, int64_t count, int64_t n_embd, int64_t hc,
                     void* stream) {
    if (count <= 0 || n_embd <= 0 || hc <= 0) return;
    const int64_t total = count * n_embd * hc;
    k_overlay_img_emb<<<blocks_for(total), 256, 0, (cudaStream_t) stream>>>(R, img, dst_row0, count, n_embd, hc);
    check("overlay_img_emb");
}
void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream) {
    if (T <= 0) return;
    if ((((uintptr_t) ab | (uintptr_t) dt | (uintptr_t) ssm_a | (uintptr_t) gate | (uintptr_t) beta) & 15u) == 0) {
        if (g_geom.ssm_v_heads == 32)
            gdn_gates4_kernel<32><<<blocks_for(T * (32 / 4)), 256, 0, (cudaStream_t) stream>>>(
                reinterpret_cast<const float4*>(ab), reinterpret_cast<const float4*>(dt),
                reinterpret_cast<const float4*>(ssm_a), reinterpret_cast<float4*>(gate),
                reinterpret_cast<float4*>(beta), T);
        else
            gdn_gates4_kernel<48><<<blocks_for(T * (48 / 4)), 256, 0, (cudaStream_t) stream>>>(
                reinterpret_cast<const float4*>(ab), reinterpret_cast<const float4*>(dt),
                reinterpret_cast<const float4*>(ssm_a), reinterpret_cast<float4*>(gate),
                reinterpret_cast<float4*>(beta), T);
        check("gdn_gates");
        return;
    }
    if (g_geom.ssm_v_heads == 32)
        gdn_gates_kernel<32><<<blocks_for(T * 32), 256, 0, (cudaStream_t) stream>>>(ab, dt, ssm_a, gate, beta, T);
    else
        gdn_gates_kernel<48><<<blocks_for(T * 48), 256, 0, (cudaStream_t) stream>>>(ab, dt, ssm_a, gate, beta, T);
    check("gdn_gates");
}
namespace {
template <int C_T>
void gdn_conv_t(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, float eps, void* stream) {
    static const bool serial = std::getenv("SLENDER_GDN_CONV_SERIAL") != nullptr;   // the old walk (A/B)
    if (serial || T <= CONV_TILE) {
        gdn_conv_kernel<C_T><<<C_T / 128, 128, 0, (cudaStream_t) stream>>>(history, qkv, conv_w, h, T);
    } else {
        static const int env_mode = [] {
            const char* v = std::getenv("SLENDER_GDN_CONVL2");
            return v && v[0] ? std::atoi(v) : -1;
        }();
        int fused_mode = env_mode;
        if (fused_mode < 0) {
#if !defined(__HIPCC__)
            fused_mode = is_ampere_ada_blackwell_desktop() ? 1 : 0;
#else
            fused_mode = 0;
#endif
        }
        const bool fused = fused_mode != 0;
        if (fused_mode >= 2) {
            gdn_conv_w_kernel<C_T><<<dim3(C_T / 128, (unsigned) ((T + 4 * CONVW_TOK - 1) / (4 * CONVW_TOK))), 128, 0,
                                     (cudaStream_t) stream>>>(history, qkv, conv_w, h, T, eps);
            gdn_conv_hist_kernel<C_T><<<C_T / 128, 128, 0, (cudaStream_t) stream>>>(history, qkv, T);
            check("gdn_conv");
            return;
        }
        if (fused) {
#if !defined(__HIPCC__)
            gdn_conv_l2_reg_kernel<C_T><<<dim3(C_T / 128, (unsigned) ((T + CONV_L2_TILE - 1) / CONV_L2_TILE)), 128, 0,
                                          (cudaStream_t) stream>>>(history, qkv, conv_w, h, T, eps);
#else
            gdn_conv_l2_kernel<C_T><<<dim3(C_T / 128, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE)), 128, 0,
                                      (cudaStream_t) stream>>>(history, qkv, conv_w, h, T, eps);
#endif
            gdn_conv_hist_kernel<C_T><<<C_T / 128, 128, 0, (cudaStream_t) stream>>>(history, qkv, T);
            check("gdn_conv");
            return;
        }
        gdn_conv_tiled_kernel<C_T><<<dim3(C_T / 128, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE)), 128, 0,
                                     (cudaStream_t) stream>>>(history, qkv, conv_w, h, T);
        gdn_conv_hist_kernel<C_T><<<C_T / 128, 128, 0, (cudaStream_t) stream>>>(history, qkv, T);
    }
    gdn_l2_kernel<C_T><<<dim3(2 * HK, (unsigned) T), S, 0, (cudaStream_t) stream>>>(h, eps);
    check("gdn_conv");
}
}  // namespace
void gdn_conv(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, float eps, void* stream) {
    if (g_geom.ssm_conv_ch == 8192)
        gdn_conv_t<8192>(history, qkv, conv_w, h, T, eps, stream);
    else
        gdn_conv_t<10240>(history, qkv, conv_w, h, T, eps, stream);
}
// The recurrence dispatch, shared by the two entry points below so the state-only form cannot drift from the full
// one.  `with_out` false runs exactly the same kernels minus the output normalization (the CUDA-only KVA path).
template <int HV_T, int C_T>
static void gdn_recurrence_impl_t(int variant, float* state, const float* h, const float* gate, const float* beta,
                                  const float* z, const float* gamma, float eps, float* y, uint16_t* y16, int64_t T,
                                  void* stream, int64_t ld16, bool with_out, bool state_bf16) {
    if (ld16 <= 0) ld16 = (int64_t) HV_T * S;
    static const bool serial = std::getenv("SLENDER_GDN_REC_HEADS") != nullptr;   // the one-block-per-head kernel (A/B)
#if defined(__HIPCC__)
    if (variant == 0 || variant == 1) {
        static const bool chunked = [] { const char* v = std::getenv("SLENDER_GDN_CHUNKED"); return v != nullptr && std::atoi(v) != 0; }();
        const char* wy_env = std::getenv("SLENDER_GDN_FP32_WY");
        const bool wy_forced = (wy_env != nullptr && wy_env[0] != '\0' && std::atoi(wy_env) != 0);
        if ((chunked || wy_forced) && !serial && T >= 32 && gdn_fp32_wy_enabled()) {
            if (gdn_fp32_wy_launch<HV_T, C_T, false>(nullptr, h, nullptr, nullptr, 0.0f, state, gate, beta, z, gamma, eps, y, y16,
                                                     T, (cudaStream_t) stream, ld16, with_out, state_bf16)) {
                check("gdn_recurrence (fp32_wy)");
                return;
            }
        }
        if (with_out && !state_bf16 && chunked && !serial && gdn_rec_wmma(state, h, gate, beta, z, gamma, eps, y, y16, T, (cudaStream_t) stream, ld16)) {
            check("gdn_recurrence (chunked, WMMA)");
            return;
        }
    }
    if (variant == 3) {   // diagnostics: the quad recurrence + the old norm kernel
        if (T > 0) {
            gdn_rec_quad_kernel<HV_T, C_T><<<HV_T * (S / QCB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T, state_bf16);
            if (with_out)
                gdn_out_norm_kernel<HV_T><<<dim3((unsigned) T, HV_T), S, 0, (cudaStream_t) stream>>>(z, gamma, eps, y, y16, ld16);
        }
        return;
    }
    if (variant == 4 || variant == 5) {   // diagnostics: the quad recurrence's PP / two-column kernels + the norm
        if (T > 0) {
            if (variant == 5)
                gdn_rec_quad2c_kernel<HV_T, C_T><<<HV_T * (S / C2CB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T, state_bf16);
            else
                gdn_rec_quad_pp_kernel<HV_T, C_T><<<HV_T * (S / QCB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T, state_bf16);
            if (with_out)
                gdn_out_norm_loop_kernel<true, HV_T><<<(unsigned) std::min<int64_t>(T * HV_T, 4096), S, 0, (cudaStream_t) stream>>>(
                    z, gamma, eps, y, y16, T * HV_T, ld16);
        }
        check("gdn_recurrence (quad pp)");
        return;
    }
    if (variant == 1) {
        if (T > 0) {
            static const int pp = [] { const char* v = std::getenv("SLENDER_GDN_PP"); return v ? std::atoi(v) : 0; }();
            if (pp == 2)
                gdn_rec_quad2c_kernel<HV_T, C_T><<<HV_T * (S / C2CB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T, state_bf16);
            else if (pp)
                gdn_rec_quad_pp_kernel<HV_T, C_T><<<HV_T * (S / QCB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T, state_bf16);
            else
                gdn_rec_quad_kernel<HV_T, C_T><<<HV_T * (S / QCB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T, state_bf16);
            static const bool noy = [] { const char* v = std::getenv("SLENDER_GDN_NOY"); return v && std::atoi(v) != 0; }();
            if (with_out && noy)
                gdn_out_norm_loop_kernel<false, HV_T><<<(unsigned) std::min<int64_t>(T * HV_T, 4096), S, 0, (cudaStream_t) stream>>>(
                    z, gamma, eps, y, y16, T * HV_T, ld16);
            else if (with_out)
                gdn_out_norm_loop_kernel<true, HV_T><<<(unsigned) std::min<int64_t>(T * HV_T, 4096), S, 0, (cudaStream_t) stream>>>(
                    z, gamma, eps, y, y16, T * HV_T, ld16);
        }
        check("gdn_recurrence (quad)");
        return;
    }
#else
    (void) variant;   // the quad recurrence kernels are AMD-only
#endif
#if !defined(__HIPCC__)
    const char* chunk_v = std::getenv("SLENDER_GDN_CHUNK");
    const int chunk_env = chunk_v && *chunk_v ? std::atoi(chunk_v) : -1;
    const bool volta_chunk_48 = !serial && T >= 64 && (HV_T == 48 && C_T == 10240) &&
                                (gdn_chunk_volta_enabled() || (chunk_env > 0 && !gdn_chunk_turing_enabled()));
#if defined(SLENDER_EXPERIMENTAL_SM60)
    static std::atomic<int8_t> volta_rec_ok[64]{};
    int vdev = 0;
    if (cudaGetDevice(&vdev) != cudaSuccess || vdev < 0 || vdev >= 64) {
        (void) cudaGetLastError();
        vdev = 0;
    }
    int8_t vok = volta_rec_ok[vdev].load(std::memory_order_acquire);
    if (vok == 0) {
        vok = gdn_chunk_available() ? 1 : -1;
        volta_rec_ok[vdev].store(vok, std::memory_order_release);
    }
    const char* warp_v = std::getenv("SLENDER_GDN_REC_WARP");
    const int warp_env = warp_v && *warp_v ? std::atoi(warp_v) : 0;
    const bool warp_rec = !serial && !volta_chunk_48 && T > 0 && vok > 0 && warp_env != 0;
#endif
    if (volta_chunk_48) {
        const int64_t T64 = T - T % 64;
        gdn_chunk_recurrence(state, h, gate, beta, y, T64, stream, state_bf16);
        if (T > T64)
            gdn_rec_cols_pipe_kernel<HV_T, C_T><<<HV_T * NCB, dim3(CB, RG), 0, (cudaStream_t) stream>>>(
                state, h + T64 * C_T, gate + T64 * HV_T, beta + T64 * HV_T, y + T64 * (size_t) HV_T * S, T - T64, state_bf16);
        if (with_out) {
            if (gdn_norm_warp_ok())
                gdn_out_norm_warp4_kernel<HV_T><<<dim3((unsigned) T, HV_T / 4), S, 0, (cudaStream_t) stream>>>(z, gamma, eps, y, y16, ld16);
            else
                gdn_out_norm_kernel<HV_T><<<dim3((unsigned) T, HV_T), S, 0, (cudaStream_t) stream>>>(z, gamma, eps, y, y16, ld16);
        }
    }
#if defined(SLENDER_EXPERIMENTAL_SM60)
    else if (warp_rec) {
        if (warp_env == 2)
            gdn_rec_cols_pipe_fast_kernel<HV_T, C_T><<<HV_T * NCB, dim3(CB, RG), 0, (cudaStream_t) stream>>>(state, h, gate, beta,
                                                                                                             y, T, state_bf16);
        else
            gdn_rec_cols_warp_kernel<HV_T, C_T><<<HV_T * NCB, S, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T, state_bf16);
        if (with_out) {
            if (gdn_norm_warp_ok())
                gdn_out_norm_warp4_kernel<HV_T><<<dim3((unsigned) T, HV_T / 4), S, 0, (cudaStream_t) stream>>>(z, gamma, eps, y, y16, ld16);
            else
                gdn_out_norm_kernel<HV_T><<<dim3((unsigned) T, HV_T), S, 0, (cudaStream_t) stream>>>(z, gamma, eps, y, y16, ld16);
        }
    }
#endif
    else
#endif
    if ((serial && with_out) || T <= 0 || variant == 2) {   // the fused kernel needs z/gamma: only with the output
        gdn_rec_kernel<HV_T, C_T><<<HV_T, dim3(S, RG), 0, (cudaStream_t) stream>>>(state, h, gate, beta, z, gamma, eps, y, y16, T, ld16, state_bf16);
    } else {
        static const bool pipe = [] { const char* v = std::getenv("SLENDER_GDN_PIPELINE"); return v == nullptr || std::atoi(v) != 0; }();
        bool normed_any = false;   // the tensor-core scan wrote y16 (the norm kernel below is skipped)
#if !defined(__HIPCC__)
        static const bool chunked = [] { const char* v = std::getenv("SLENDER_GDN_CHUNKED"); return v != nullptr && std::atoi(v) != 0; }();
        static const bool tc = [] { const char* v = std::getenv("SLENDER_GDN_TC"); return v != nullptr && std::atoi(v) != 0; }();
        GdnProbe* pr = gdn_probe_get();
        const int force = pr ? pr->force : (int) kGdnAuto;
        int sel = kGdnNone, wanted = force;
        bool normed = false;   // the scan wrote y16 itself
        const char* why = "";
        const cudaStream_t cs = (cudaStream_t) stream;
        static const bool tc_fuse = [] { const char* v = std::getenv("SLENDER_GDN_TC_FUSE"); return v == nullptr || std::atoi(v) != 0; }();
        const GdnTcNorm tcn = {z, gamma, eps, y16, ld16};
        const int tcl = gdn_tc_tiles();
        const GdnTcNorm* tcnp = with_out && tc_fuse && tcl == 1 ? &tcn : nullptr;   // 2 tiles a head: the norm kernel (a head's norm spans both)
        if (force != kGdnAuto) {
            if (force == kGdnTc || force == kGdnTcSplit || force == kGdnTcS2 || force == kGdnTcS1) {
                const bool sp = force != kGdnTc;
                const int np = force == kGdnTcS2 ? 2 : force == kGdnTcS1 ? 1 : 3;
                cudaError_t e = T >= kGdnTcMin ? gdn_rec_tc(state, h, gate, beta, y, T, cs, sp, np, sp ? tcnp : nullptr, sp ? tcl : 1, state_bf16) : cudaErrorInvalidValue;
                if (e == cudaSuccess) { sel = force; normed = sp && tcnp != nullptr; }
                else why = T < kGdnTcMin ? "T below the tc minimum (128)" : gdn_chunk_why(true, e, false, sp);
            } else if (force == kGdnChunked) {
                cudaError_t e = T >= kGdnChunkedMin ? gdn_rec_chunked(state, h, gate, beta, y, T, cs, state_bf16) : cudaErrorInvalidValue;
                if (e == cudaSuccess) sel = kGdnChunked;
                else why = T < kGdnChunkedMin ? "T below the chunked minimum (128)" : gdn_chunk_why(false, e, pr->any_sms);
            } else if (force == kGdnKeyHead) {
                if (gdn_keyhead_ok_t<HV_T, C_T>()) {
                    gdn_rec_kh_kernel<HV_T, C_T><<<HK * NCB, dim3(CB, RG), 0, cs>>>(state, h, gate, beta, y, T, state_bf16);
                    sel = kGdnKeyHead;
                } else why = "keyhead kernel not eligible here (needs sm_80+ with all 64 blocks resident, or SLENDER_GDN_KEYHEAD=0 is set)";
            } else if (force == kGdnPipe) {
                gdn_rec_cols_pipe_kernel<HV_T, C_T><<<HV_T * NCB, dim3(CB, RG), 0, cs>>>(state, h, gate, beta, y, T, state_bf16);
                sel = kGdnPipe;
            } else if (force == kGdnCols) {
                gdn_rec_cols_kernel<HV_T, C_T><<<HV_T * NCB, dim3(CB, RG), 0, cs>>>(state, h, gate, beta, y, T, state_bf16);
                sel = kGdnCols;
            } else why = "unknown path";
        } else {
            if (chunk_env != 0 && gdn_fp32_wy_enabled() && T >= 32) {
                if (gdn_fp32_wy_launch<HV_T, C_T, false>(nullptr, h, nullptr, nullptr, 0.0f, state, gate, beta, z, gamma, eps,
                                                         y, y16, T, cs, ld16, with_out, state_bf16)) {
                    sel = kGdnTcSplit;
                    wanted = kGdnTcSplit;
                    normed = with_out;
                }
            }
            if (sel == kGdnNone && tc && T >= kGdnTcMin) {
                wanted = kGdnTc;
                cudaError_t e = gdn_rec_tc(state, h, gate, beta, y, T, cs, false, 3, nullptr, 1, state_bf16);
                if (e == cudaSuccess) sel = kGdnTc;
                else {   // the 99-KB cards (sm_86 / 89 / 120): the single-buffered v / T / P plan
                    if (pr) why = gdn_chunk_why(true, e, false);
                    // NP = split-FP16 TC MMA pass count (3 = full f16x3 on all 5 products, default on sm_80+ for 0-ULP
                    // accuracy; SMEM is identical across NP in {1,2,3}: 97,808 B split / 98,832 B split+norm / 44,048 B 2-tile).
                    static const int tc_np = [] {
                        const char* v = std::getenv("SLENDER_GDN_TC_NP");
                        if (v == nullptr || v[0] == '\0') v = std::getenv("SLENDER_GDN_TC_NP");
                        const int x = (v != nullptr && v[0] != '\0') ? std::atoi(v) : 3;
                        return x == 1 || x == 2 ? x : 3;
                    }();
                    e = gdn_rec_tc(state, h, gate, beta, y, T, cs, true, tc_np, tcnp, tcl, state_bf16);
                    if (e == cudaSuccess) { sel = kGdnTcSplit; why = ""; normed = tcnp != nullptr; }
                }
            }
            if (sel == kGdnNone && chunked && T >= kGdnChunkedMin) {
                if (wanted == kGdnAuto) wanted = kGdnChunked;
                const cudaError_t e = gdn_rec_chunked(state, h, gate, beta, y, T, cs, state_bf16);
                if (e == cudaSuccess) sel = kGdnChunked;
                else if (pr && wanted == kGdnChunked) why = gdn_chunk_why(false, e, false);
            }
            if (sel == kGdnNone && T >= 32 && (gdn_chunk_turing_enabled() || gdn_chunk_volta_enabled())) {
                const int64_t T32 = T - (T % 32);
                if (gdn_chunk32_recurrence(state, h, gate, beta, y, T32, HV_T, C_T, cs, state_bf16)) {
                    if (T > T32) {
                        gdn_rec_cols_pipe_kernel<HV_T, C_T><<<HV_T * NCB, dim3(CB, RG), 0, cs>>>(
                            state, h + T32 * C_T, gate + T32 * HV_T, beta + T32 * HV_T, y + T32 * (size_t) HV_T * S,
                            T - T32, state_bf16);
                    }
                    sel = kGdnChunked;
                }
            }
            if (sel == kGdnNone) {
                if (pipe && gdn_keyhead_ok_t<HV_T, C_T>()) {   // the value heads of a key head in one thread (same bits)
                    gdn_rec_kh_kernel<HV_T, C_T><<<HK * NCB, dim3(CB, RG), 0, cs>>>(state, h, gate, beta, y, T, state_bf16);
                    sel = kGdnKeyHead;
                } else if (pipe) {   // the software-pipelined loads (same bits)
                    gdn_rec_cols_pipe_kernel<HV_T, C_T><<<HV_T * NCB, dim3(CB, RG), 0, cs>>>(state, h, gate, beta, y, T, state_bf16);
                    sel = kGdnPipe;
                } else {
                    gdn_rec_cols_kernel<HV_T, C_T><<<HV_T * NCB, dim3(CB, RG), 0, cs>>>(state, h, gate, beta, y, T, state_bf16);
                    sel = kGdnCols;
                }
                if (wanted == kGdnAuto) wanted = sel;
            }
        }
        if (pr) { pr->selected = sel; pr->wanted = wanted == kGdnAuto ? sel : wanted; pr->reason = why; ++pr->calls; }
        normed_any = normed;
        if (sel == kGdnNone) { check("gdn_recurrence (forced path not eligible: nothing launched)"); return; }
#else
        if (pipe)   // the software-pipelined loads (same bits)
            gdn_rec_cols_pipe_kernel<HV_T, C_T><<<HV_T * NCB, dim3(CB, RG), 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T, state_bf16);
        else
            gdn_rec_cols_kernel<HV_T, C_T><<<HV_T * NCB, dim3(CB, RG), 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T, state_bf16);
#endif
        if (with_out && !normed_any) {
#if !defined(__HIPCC__)
            if (gdn_norm_warp_ok())
                gdn_out_norm_warp4_kernel<HV_T><<<dim3((unsigned) T, HV_T / 4), S, 0, (cudaStream_t) stream>>>(z, gamma, eps, y, y16, ld16);
            else
#endif
                gdn_out_norm_kernel<HV_T><<<dim3((unsigned) T, HV_T), S, 0, (cudaStream_t) stream>>>(z, gamma, eps, y, y16, ld16);
        }
    }
    check("gdn_recurrence");
}
static void gdn_recurrence_impl(int variant, float* state, const float* h, const float* gate, const float* beta,
                                const float* z, const float* gamma, float eps, float* y, uint16_t* y16, int64_t T,
                                void* stream, int64_t ld16, bool with_out, bool state_bf16) {
    if (g_geom.ssm_v_heads == 32 && g_geom.ssm_conv_ch == 8192)
        gdn_recurrence_impl_t<32, 8192>(variant, state, h, gate, beta, z, gamma, eps, y, y16, T, stream, ld16, with_out, state_bf16);
    else
        gdn_recurrence_impl_t<48, 10240>(variant, state, h, gate, beta, z, gamma, eps, y, y16, T, stream, ld16, with_out, state_bf16);
}
void set_prefill_gdn_state_bf16(bool enabled) { g_prefill_gdn_state_bf16 = enabled; }
bool prefill_gdn_state_bf16() { return g_prefill_gdn_state_bf16; }
void gdn_recurrence_variant(int variant, float* state, const float* h, const float* gate, const float* beta,
                            const float* z, const float* gamma, float eps, float* y, uint16_t* y16, int64_t T,
                            void* stream, int64_t ld16) {
    gdn_recurrence_impl(variant, state, h, gate, beta, z, gamma, eps, y, y16, T, stream, ld16, /*with_out=*/true,
                        g_prefill_gdn_state_bf16);
}
void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z,
                    const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream, int64_t ld16,
                    bool state_bf16) {
    // Aurora (S23): four lanes per column + the grid-stride norm, the same bits (tests/hip/gdn_rec_head.cpp);
    // SLENDER_GDN_HEAD=1 (on by default on gfx1151; off with SLENDER_GDN_HEAD=0 or SLENDER_GDN_REC_HEADS) takes them
    // (AMD builds only; the arch defaults set SLENDER_GDN_HEAD=1 on gfx1151 and leave other cards on the earlier kernels)
    static const bool head = [] { const char* v = std::getenv("SLENDER_GDN_HEAD"); return v != nullptr && std::atoi(v) != 0; }();
    static const bool serial = std::getenv("SLENDER_GDN_REC_HEADS") != nullptr;
    gdn_recurrence_impl(head && !serial ? 1 : 0, state, h, gate, beta, z, gamma, eps, y, y16, T, stream, ld16, true,
                        state_bf16);
}
void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z,
                    const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream, int64_t ld16) {
    gdn_recurrence(state, h, gate, beta, z, gamma, eps, y, y16, T, stream, ld16, g_prefill_gdn_state_bf16);
}
/// KVA: the same recurrence, bit for bit, without the output normalisation (its readers - the output projection
/// and the gated residual write - have no consumer when only the state advances).  `y` is still the scratch the
/// recurrence kernels write; `z`/`gamma` are not read.
bool gdn_conv_recurrence_fused_will_run(int64_t T, int64_t ld16, bool state_bf16) {
    (void) ld16; (void) state_bf16;
    if (T < 32 || !gdn_fp32_wy_enabled()) return false;
    return (g_geom.ssm_v_heads == 32 && g_geom.ssm_conv_ch == 8192) ||
           (g_geom.ssm_v_heads == 48 && g_geom.ssm_conv_ch == 10240);
}
bool gdn_conv_recurrence_fused_ex(float* history, const float* qkv, const float* conv_w, float* hbuf, float* state,
                                  const float* gate, const float* beta, const float* z, const float* gamma, float eps,
                                  float l2eps, float* y, uint16_t* y16, int64_t T, void* stream, int64_t ld16,
                                  bool state_bf16) {
    if (T >= 32 && gdn_fp32_wy_enabled()) {
        bool ok = false;
        if (g_geom.ssm_v_heads == 32 && g_geom.ssm_conv_ch == 8192) {
            ok = gdn_fp32_wy_launch<32, 8192, true>(history, qkv, conv_w, hbuf, l2eps, state, gate, beta, z, gamma, eps,
                                                    y, y16, T, (cudaStream_t) stream, ld16, /*with_out=*/true, state_bf16);
        } else if (g_geom.ssm_v_heads == 48 && g_geom.ssm_conv_ch == 10240) {
            ok = gdn_fp32_wy_launch<48, 10240, true>(history, qkv, conv_w, hbuf, l2eps, state, gate, beta, z, gamma, eps,
                                                     y, y16, T, (cudaStream_t) stream, ld16, /*with_out=*/true, state_bf16);
        }
        if (ok) {
            check("gdn_conv_recurrence_fused (fp32_wy)");
            return true;
        }
    }
#if defined(__HIPCC__)
    if (state_bf16) return false;
    return gdn_fused_impl(history, qkv, conv_w, hbuf, state, gate, beta, z, gamma, eps, l2eps, y, y16, T, stream, ld16);
#else
    (void) history; (void) qkv; (void) conv_w; (void) hbuf; (void) state; (void) gate; (void) beta; (void) z; (void) gamma; (void) eps;
    (void) l2eps; (void) y; (void) y16; (void) T; (void) stream; (void) ld16;
    return false;
#endif
}
bool gdn_conv_recurrence_fused(float* history, const float* qkv, const float* conv_w, float* hbuf, float* state, const float* gate,
                               const float* beta, const float* z, const float* gamma, float eps, float l2eps, float* y,
                               uint16_t* y16, int64_t T, void* stream, int64_t ld16) {
    return gdn_conv_recurrence_fused_ex(history, qkv, conv_w, hbuf, state, gate, beta, z, gamma, eps, l2eps, y, y16, T,
                                        stream, ld16, g_prefill_gdn_state_bf16);
}
void gdn_recurrence_state_only(float* state, const float* h, const float* gate, const float* beta, float* y,
                               int64_t T, void* stream, bool state_bf16) {
    static const bool head = [] { const char* v = std::getenv("SLENDER_GDN_HEAD"); return v != nullptr && std::atoi(v) != 0; }();
    static const bool serial = std::getenv("SLENDER_GDN_REC_HEADS") != nullptr;
    gdn_recurrence_impl(head && !serial ? 1 : 0, state, h, gate, beta, nullptr, nullptr, 0.0f, y, nullptr, T,
                        stream, 0, /*with_out=*/false, state_bf16);
}
void gdn_recurrence_state_only(float* state, const float* h, const float* gate, const float* beta, float* y,
                               int64_t T, void* stream) {
    gdn_recurrence_state_only(state, h, gate, beta, y, T, stream, g_prefill_gdn_state_bf16);
}
void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, void* stream) {
    const int k = g_geom.n_expert_used;
    if (n_expert == 512 && k == 10)
        route_kernel<16, 10><<<(unsigned) ((T + 7) / 8), 256, 0, (cudaStream_t) stream>>>(logits, ids, weights, T);
    else if (n_expert == 256 && k == 10)
        route_kernel<8, 10><<<(unsigned) ((T + 7) / 8), 256, 0, (cudaStream_t) stream>>>(logits, ids, weights, T);
    else if (n_expert == 256 && k == 8)
        route_kernel<8, 8><<<(unsigned) ((T + 7) / 8), 256, 0, (cudaStream_t) stream>>>(logits, ids, weights, T);
    else if (n_expert == 512 && k == 8)
        route_kernel<16, 8><<<(unsigned) ((T + 7) / 8), 256, 0, (cudaStream_t) stream>>>(logits, ids, weights, T);
    else
        slender::kernels::router_top10(logits, (int) T, (int) n_expert, k, ids, weights, stream);
    check("route");
}
void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    if (g_geom.n_embd == 2048 && g_geom.n_ff == 512)
        blob_dequant_kernel<false, 2048, 512><<<blocks_for(1024LL * 512 + 2048LL * 128), 256, 0, (cudaStream_t) stream>>>(blob, gu16, down16);
    else
        blob_dequant_kernel<false, 2560, 640><<<blocks_for(1280LL * 640 + 2560LL * 160), 256, 0, (cudaStream_t) stream>>>(blob, gu16, down16);
    check("blob_dequant");
}
void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    if (g_geom.n_embd == 2048 && g_geom.n_ff == 512)
        blob_dequant_kernel<true, 2048, 512><<<blocks_for(1024LL * 512 + 2048LL * 128), 256, 0, (cudaStream_t) stream>>>(blob, gu16, down16);
    else
        blob_dequant_kernel<true, 2560, 640><<<blocks_for(1280LL * 640 + 2560LL * 160), 256, 0, (cudaStream_t) stream>>>(blob, gu16, down16);
    check("blob_dequant_f16");
}
void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream) {
    if (n <= 0) return;
    if (g_geom.n_ff == 512)
        swiglu_il_kernel<512><<<blocks_for(n * 512), 256, 0, (cudaStream_t) stream>>>(gu, h16, n);
    else if (g_geom.n_ff == 640)
        swiglu_il_kernel<640><<<blocks_for(n * 640), 256, 0, (cudaStream_t) stream>>>(gu, h16, n);
    else
        swiglu_split_f16_kernel<<<blocks_for(n * g_geom.n_ff), 256, 0, (cudaStream_t) stream>>>(gu, h16, n, g_geom.n_ff, true);
    check("swiglu_interleaved");
}
void swiglu_split_f16(const float* gu, uint16_t* h16, int64_t rows, int n_ff, bool interleaved, void* stream) {
    if (rows <= 0) return;
    swiglu_split_f16_kernel<<<blocks_for(rows * n_ff), 256, 0, (cudaStream_t) stream>>>(gu, h16, rows, n_ff, interleaved);
    check("swiglu_split_f16");
}
void swiglu_pair(const float* g, const float* u, uint16_t* h16, int64_t n, void* stream) {
    const int64_t total = n * (int64_t) g_geom.n_ff;
    if (total <= 0) return;
    if ((g_geom.n_ff & 3) == 0 && (((uintptr_t) g | (uintptr_t) u) & 15u) == 0 && (((uintptr_t) h16) & 7u) == 0) {
        const int64_t n4 = total / 4;
        swiglu_pair4_kernel<<<blocks_for(n4), 256, 0, (cudaStream_t) stream>>>(
            reinterpret_cast<const float4*>(g), reinterpret_cast<const float4*>(u),
            reinterpret_cast<uint2*>(h16), n4);
        check("swiglu_pair");
        return;
    }
    swiglu_pair_kernel<<<blocks_for(total), 256, 0, (cudaStream_t) stream>>>(g, u, h16, total);
    check("swiglu_pair");
}
bool bf16_dot_rows(const uint16_t* x16, const uint16_t* w16, float* y, int64_t T, void* stream) {
#if defined(__HIPCC__)
    (void) x16; (void) w16; (void) y; (void) T; (void) stream;
    return false;
#else
    if (T <= 0 || (g_geom.n_embd != 2048 && g_geom.n_embd != 2560) ||
        (((uintptr_t) x16 | (uintptr_t) w16) & 15u) != 0) return false;
    if (g_geom.n_embd == 2048)
        bf16_dot_rows_kernel<2048><<<(unsigned) ((T + 7) / 8), 256, 0, (cudaStream_t) stream>>>(x16, w16, y, T);
    else
        bf16_dot_rows_kernel<2560><<<(unsigned) ((T + 7) / 8), 256, 0, (cudaStream_t) stream>>>(x16, w16, y, T);
    check("bf16_dot_rows");
    return true;
#endif
}
namespace {
__global__ void copy_i32_kernel(int32_t* __restrict__ dst, const int32_t* __restrict__ src, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}
}  // namespace
namespace {
__global__ void copy_f4_kernel(float4* __restrict__ dst, const float4* __restrict__ src, int64_t n4) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}
}  // namespace
void copy_f32_wide(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t n4 = n / 4, b = std::min<int64_t>((n4 + 255) / 256, 4096);
    if (n4 > 0) copy_f4_kernel<<<(unsigned) b, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const float4*) src, n4);
    if (n % 4) copy_i32((int32_t*) dst + n4 * 4, (const int32_t*) src + n4 * 4, n % 4, stream);
    check("copy_f32_wide");
}
void copy_i32(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t b = (n + 255) / 256;
    copy_i32_kernel<<<(unsigned) (b < 256 ? b : 256), 256, 0, (cudaStream_t) stream>>>(dst, src, n);
    check("copy_i32");
}
void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream) {
    if (n <= 0) return;
    gather_rows16_kernel<<<blocks_for(n * (width / 8)), 256, 0, (cudaStream_t) stream>>>(x16, src, dst16, n, width);
    check("gather_rows16");
}
namespace {
template <int N_T, int K_USED>
__global__ void moe_combine_peer_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                        const float* __restrict__ w, const float* __restrict__ shared,
                                        const float* __restrict__ sg, const float* __restrict__ peer, int64_t rows_local,
                                        float* __restrict__ bo, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N_T) return;
    const int64_t t = i / N_T, d = i % N_T;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < K_USED; ++k) {
        const int32_t r = slot[t * K_USED + k];
        if (r < rows_local) s = fmaf(w[t * K_USED + k], Dm[(int64_t) r * N_T + d], s);
    }
    bo[i] = (s + peer[i]) + shared[i] * sigm(sg[t]);
}
__global__ void moe_combine_peer_dyn_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                            const float* __restrict__ w, const float* __restrict__ shared,
                                            const float* __restrict__ sg, const float* __restrict__ peer, int64_t rows_local,
                                            float* __restrict__ bo, int64_t T, int n_embd, int k_used) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * n_embd) return;
    const int64_t t = i / n_embd, d = i % n_embd;
    float s = 0.0f;
    for (int k = 0; k < k_used; ++k) {
        const int32_t r = slot[t * k_used + k];
        if (r < rows_local) s = fmaf(w[t * k_used + k], Dm[(int64_t) r * n_embd + d], s);
    }
    bo[i] = (s + peer[i]) + shared[i] * sigm(sg[t]);
}
template <int N_T, int K_USED>
__global__ void peer_scatter_add_kernel(float* __restrict__ sum, const float* __restrict__ rows,
                                        const float* __restrict__ wk, const int32_t* __restrict__ pair, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * N_T) return;
    const int64_t r = i / N_T, d = i % N_T;
    const int32_t p = pair[r];
    float* o = sum + (int64_t) (p / K_USED) * N_T + d;
    *o = fmaf(wk[p], rows[i], *o);
}
__global__ void peer_scatter_add_dyn_kernel(float* __restrict__ sum, const float* __restrict__ rows,
                                            const float* __restrict__ wk, const int32_t* __restrict__ pair, int64_t n,
                                            int n_embd, int k_used) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * n_embd) return;
    const int64_t r = i / n_embd, d = i % n_embd;
    const int32_t p = pair[r];
    float* o = sum + (int64_t) (p / k_used) * n_embd + d;
    *o = fmaf(wk[p], rows[i], *o);
}
template <int N_T, int K_USED>
__global__ void moe_combine_peer16_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                          const float* __restrict__ w, const float* __restrict__ shared,
                                          const float* __restrict__ sg, const uint16_t* __restrict__ peer16,
                                          int64_t rows_local, float* __restrict__ bo, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N_T) return;
    const int64_t t = i / N_T, d = i % N_T;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < K_USED; ++k) {
        const int32_t r = slot[t * K_USED + k];
        if (r < rows_local) s = fmaf(w[t * K_USED + k], Dm[(int64_t) r * N_T + d], s);
    }
    bo[i] = (s + __half2float(__ushort_as_half(peer16[i]))) + shared[i] * sigm(sg[t]);
}
__global__ void moe_combine_peer16_dyn_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                              const float* __restrict__ w, const float* __restrict__ shared,
                                              const float* __restrict__ sg, const uint16_t* __restrict__ peer16,
                                              int64_t rows_local, float* __restrict__ bo, int64_t T, int n_embd,
                                              int k_used) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * n_embd) return;
    const int64_t t = i / n_embd, d = i % n_embd;
    float s = 0.0f;
    for (int k = 0; k < k_used; ++k) {
        const int32_t r = slot[t * k_used + k];
        if (r < rows_local) s = fmaf(w[t * k_used + k], Dm[(int64_t) r * n_embd + d], s);
    }
    bo[i] = (s + __half2float(__ushort_as_half(peer16[i]))) + shared[i] * sigm(sg[t]);
}
template <int N_T>
__global__ void peer_gather_add_kernel(float* __restrict__ sum, const float* __restrict__ rows, int64_t r0,
                                       const float* __restrict__ wk, const int32_t* __restrict__ pair,
                                       const int32_t* __restrict__ tok, const int32_t* __restrict__ start,
                                       const int32_t* __restrict__ list) {
    const int64_t d = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= N_T) return;
    const int b = blockIdx.y;
    float* o = sum + (int64_t) tok[b] * N_T + d;
    float s = *o;
    for (int i = start[b]; i < start[b + 1]; ++i) {
        const int r = list[i];
        s = fmaf(wk[pair[r]], rows[(r - r0) * N_T + d], s);
    }
    *o = s;
}
__global__ void sums_to_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = hf_sat(x[i]);
}
__global__ void f16_to_f32_wide_kernel(float4* __restrict__ dst, const uint4* __restrict__ src, int64_t n8) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // eight values
    if (i >= n8) return;
    const uint4 v = src[i];
    const __half2* h = reinterpret_cast<const __half2*>(&v);
    const float2 a = __half22float2(h[0]), b = __half22float2(h[1]), c = __half22float2(h[2]), e = __half22float2(h[3]);
    dst[2 * i] = make_float4(a.x, a.y, b.x, b.y);
    dst[2 * i + 1] = make_float4(c.x, c.y, e.x, e.y);
}
}  // namespace
void moe_combine_peer16(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg,
                        const uint16_t* peer16, int64_t rows_local, float* bo, int64_t T, void* stream) {
    const int n = g_geom.n_embd, k = g_geom.n_expert_used;
    if (n == 2560 && k == 10)
        moe_combine_peer16_kernel<2560, 10><<<blocks_for(T * 2560), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, peer16, rows_local, bo, T);
    else if (n == 2048 && k == 8)
        moe_combine_peer16_kernel<2048, 8><<<blocks_for(T * 2048), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, peer16, rows_local, bo, T);
    else
        moe_combine_peer16_dyn_kernel<<<blocks_for(T * n), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, peer16, rows_local, bo, T, n, k);
    check("moe_combine_peer16");
}
void peer_gather_add(float* sum, const float* rows, int64_t r0, const float* wk, const int32_t* pair, const int32_t* tok,
                     const int32_t* start, const int32_t* list, int64_t n_tok, void* stream) {
    if (n_tok <= 0) return;
    if (g_geom.n_embd == 2048)
        peer_gather_add_kernel<2048><<<dim3((unsigned) ((2048 + 255) / 256), (unsigned) n_tok), 256, 0, (cudaStream_t) stream>>>(
            sum, rows, r0, wk, pair, tok, start, list);
    else
        peer_gather_add_kernel<2560><<<dim3((unsigned) ((2560 + 255) / 256), (unsigned) n_tok), 256, 0, (cudaStream_t) stream>>>(
            sum, rows, r0, wk, pair, tok, start, list);
    check("peer_gather_add");
}
void sums_to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    sums_to_f16_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("sums_to_f16");
}
void f16_to_f32_wide(float* dst, const uint16_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    f16_to_f32_wide_kernel<<<blocks_for(n / 8), 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<float4*>(dst),
                                                                                    reinterpret_cast<const uint4*>(src), n / 8);
    check("f16_to_f32_wide");
}
void moe_combine_peer(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg,
                      const float* peer, int64_t rows_local, float* bo, int64_t T, void* stream) {
    const int n = g_geom.n_embd, k = g_geom.n_expert_used;
    if (n == 2560 && k == 10)
        moe_combine_peer_kernel<2560, 10><<<blocks_for(T * 2560), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, peer, rows_local, bo, T);
    else if (n == 2048 && k == 8)
        moe_combine_peer_kernel<2048, 8><<<blocks_for(T * 2048), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, peer, rows_local, bo, T);
    else
        moe_combine_peer_dyn_kernel<<<blocks_for(T * n), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, peer, rows_local, bo, T, n, k);
    check("moe_combine_peer");
}
void peer_scatter_add(float* sum, const float* rows, const float* wk, const int32_t* pair, int64_t n, void* stream) {
    if (n <= 0) return;
    const int ne = g_geom.n_embd, k = g_geom.n_expert_used;
    if (ne == 2560 && k == 10)
        peer_scatter_add_kernel<2560, 10><<<blocks_for(n * 2560), 256, 0, (cudaStream_t) stream>>>(sum, rows, wk, pair, n);
    else if (ne == 2048 && k == 8)
        peer_scatter_add_kernel<2048, 8><<<blocks_for(n * 2048), 256, 0, (cudaStream_t) stream>>>(sum, rows, wk, pair, n);
    else
        peer_scatter_add_dyn_kernel<<<blocks_for(n * ne), 256, 0, (cudaStream_t) stream>>>(sum, rows, wk, pair, n, ne, k);
    check("peer_scatter_add");
}
void moe_combine(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo,
                 int64_t T, void* stream, const float* row_sd) {
    const int n = g_geom.n_embd, k = g_geom.n_expert_used;
#ifndef SLENDER_W_NO_COMB
    if (((reinterpret_cast<uintptr_t>(Dm) | reinterpret_cast<uintptr_t>(shared) | reinterpret_cast<uintptr_t>(bo)) & 15) == 0) {
        if (n == 2560 && k == 10) {
            moe_combine4_kernel<2560, 10><<<blocks_for(T * (2560 / 4)), 256, 0, (cudaStream_t) stream>>>(
                Dm, slot, w, reinterpret_cast<const float4*>(shared), sg, reinterpret_cast<float4*>(bo), T, row_sd);
            check("moe_combine");
            return;
        }
        if (n == 2048 && k == 8) {
            moe_combine4_kernel<2048, 8><<<blocks_for(T * (2048 / 4)), 256, 0, (cudaStream_t) stream>>>(
                Dm, slot, w, reinterpret_cast<const float4*>(shared), sg, reinterpret_cast<float4*>(bo), T, row_sd);
            check("moe_combine");
            return;
        }
        if (n == 2560 && k == 8) {
            moe_combine4_kernel<2560, 8><<<blocks_for(T * (2560 / 4)), 256, 0, (cudaStream_t) stream>>>(
                Dm, slot, w, reinterpret_cast<const float4*>(shared), sg, reinterpret_cast<float4*>(bo), T, row_sd);
            check("moe_combine");
            return;
        }
        if (n == 2048 && k == 10) {
            moe_combine4_kernel<2048, 10><<<blocks_for(T * (2048 / 4)), 256, 0, (cudaStream_t) stream>>>(
                Dm, slot, w, reinterpret_cast<const float4*>(shared), sg, reinterpret_cast<float4*>(bo), T, row_sd);
            check("moe_combine");
            return;
        }
    }
#endif
    if (n == 2560 && k == 10)
        moe_combine_kernel<2560, 10><<<blocks_for(T * 2560), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, bo, T, row_sd);
    else if (n == 2048 && k == 8)
        moe_combine_kernel<2048, 8><<<blocks_for(T * 2048), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, bo, T, row_sd);
    else
        moe_combine_dyn_kernel<<<blocks_for(T * n), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, bo, T, row_sd, n, k);
    check("moe_combine");
}
void moe_shared_init(const float* shared, const float* sg, float* acc, int64_t T, void* stream) {
    if (T <= 0) return;
    if (g_geom.n_embd == 2048)
        moe_shared_init_kernel<2048><<<blocks_for(T * 2048), 256, 0, (cudaStream_t) stream>>>(shared, sg, acc, T);
    else
        moe_shared_init_kernel<2560><<<blocks_for(T * 2560), 256, 0, (cudaStream_t) stream>>>(shared, sg, acc, T);
    check("moe_shared_init");
}
void moe_scatter_add(const float* Dm, const int32_t* u_tok, const int32_t* u_off, const int32_t* u_rows,
                     const float* u_w, int64_t n_u, float* acc, void* stream) {
    if (n_u <= 0) return;
    if (g_geom.n_embd == 2048) {
        const dim3 grid((unsigned) n_u, (unsigned) ((2048 + 255) / 256));
        moe_scatter_add_kernel<2048><<<grid, 256, 0, (cudaStream_t) stream>>>(Dm, u_tok, u_off, u_rows, u_w, acc);
    } else {
        const dim3 grid((unsigned) n_u, (unsigned) ((2560 + 255) / 256));
        moe_scatter_add_kernel<2560><<<grid, 256, 0, (cudaStream_t) stream>>>(Dm, u_tok, u_off, u_rows, u_w, acc);
    }
    check("moe_scatter_add");
}
void moe_rows_scatter_add(float* acc, const float* rows, const int32_t* tok, const float* row_w, int64_t n_rows,
                          void* stream) {
    if (n_rows <= 0) return;
    const int n = g_geom.n_embd;
    if (n == 2048)
        moe_rows_scatter_add_kernel<2048><<<blocks_for(n_rows * 2048), 256, 0, (cudaStream_t) stream>>>(acc, rows, tok, row_w, n_rows);
    else if (n == 2560)
        moe_rows_scatter_add_kernel<2560><<<blocks_for(n_rows * 2560), 256, 0, (cudaStream_t) stream>>>(acc, rows, tok, row_w, n_rows);
    else
        moe_rows_scatter_add_dyn_kernel<<<blocks_for(n_rows * n), 256, 0, (cudaStream_t) stream>>>(acc, rows, tok, row_w, n_rows, n);
    check("moe_rows_scatter_add");
}
void lm_route_hist_scan(const int32_t* ids, int64_t rows, int32_t n_expert,
                        int32_t* block_hist, int32_t* cnt_out, void* stream) {
    if (n_expert <= 0 || n_expert > 1024) return;
    const cudaStream_t cs = (cudaStream_t) stream;
    const int B = lm_route_tile_count(rows);
    const size_t hist_smem = (size_t) (n_expert + 1) * sizeof(int32_t);
    lm_hist_tiles_kernel<<<(unsigned) B, 256, hist_smem, cs>>>(ids, rows, n_expert, B, block_hist);
    int scan_threads = ((n_expert + 31) / 32) * 32;
    if (scan_threads < 32) scan_threads = 32;
    lm_scan_hist_kernel<<<1, (unsigned) scan_threads, 0, cs>>>(block_hist, cnt_out, n_expert, B, rows);
    check("lm_route_hist_scan");
}
void lm_route_scatter_sort(const int32_t* ids, const float* w, const int32_t* block_hist,
                           int64_t Sn, int32_t K, int32_t n_expert,
                           int32_t* row_tok, int32_t* slot_sorted, float* w_sorted, void* stream) {
    if (Sn <= 0 || K <= 0 || K > 16 || n_expert <= 0 || n_expert > 1024) return;
    const cudaStream_t cs = (cudaStream_t) stream;
    const int64_t rows = Sn * (int64_t) K;
    const int B = lm_route_tile_count(rows);
    const size_t sc_smem = (size_t) n_expert * sizeof(int32_t);
    if (K == 8) {
        lm_scatter_det_kernel<8><<<(unsigned) B, 32, sc_smem, cs>>>(ids, block_hist, rows, K, n_expert, B, row_tok, slot_sorted);
        lm_sort_token_slots_kernel<8><<<blocks_for(Sn, 256), 256, 0, cs>>>(slot_sorted, w, w_sorted, Sn);
    } else if (K == 10) {
        lm_scatter_det_kernel<10><<<(unsigned) B, 32, sc_smem, cs>>>(ids, block_hist, rows, K, n_expert, B, row_tok, slot_sorted);
        lm_sort_token_slots_kernel<10><<<blocks_for(Sn, 256), 256, 0, cs>>>(slot_sorted, w, w_sorted, Sn);
    } else {
        lm_scatter_det_kernel<0><<<(unsigned) B, 32, sc_smem, cs>>>(ids, block_hist, rows, K, n_expert, B, row_tok, slot_sorted);
        lm_sort_token_slots_dyn_kernel<<<blocks_for(Sn, 128), 128, 0, cs>>>(slot_sorted, w, w_sorted, Sn, K);
    }
    check("lm_route_scatter_sort");
}
void moe_scatter_add_direct(const float* Dm, const int32_t* slot_sorted, const float* w_sorted,
                            int64_t Sn, int32_t K, int32_t r0, int32_t r1, float* acc, void* stream) {
    if (Sn <= 0 || r1 <= r0 || K <= 0 || K > 16) return;
    const cudaStream_t cs = (cudaStream_t) stream;
    const int n = g_geom.n_embd;
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(Dm) | reinterpret_cast<uintptr_t>(acc)) & 15u) == 0);
    if (aligned16 && n == 2560 && K == 10) {
        moe_scatter_add_direct_kernel<2560, 10><<<(unsigned) Sn, 256, 0, cs>>>(Dm, slot_sorted, w_sorted, r0, r1, acc);
    } else if (aligned16 && n == 2048 && K == 8) {
        moe_scatter_add_direct_kernel<2048, 8><<<(unsigned) Sn, 256, 0, cs>>>(Dm, slot_sorted, w_sorted, r0, r1, acc);
    } else if (aligned16 && n == 2560 && K == 8) {
        moe_scatter_add_direct_kernel<2560, 8><<<(unsigned) Sn, 256, 0, cs>>>(Dm, slot_sorted, w_sorted, r0, r1, acc);
    } else if (aligned16 && n == 2048 && K == 10) {
        moe_scatter_add_direct_kernel<2048, 10><<<(unsigned) Sn, 256, 0, cs>>>(Dm, slot_sorted, w_sorted, r0, r1, acc);
    } else {
        moe_scatter_add_direct_dyn_kernel<<<(unsigned) Sn, 256, 0, cs>>>(Dm, slot_sorted, w_sorted, n, K, r0, r1, acc);
    }
    check("moe_scatter_add_direct");
}
void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream) {
    if (rows <= 0) return;
    rms_rows_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, w, cols, ld, eps);
    check("rms_rows");
}
void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
          const slender::kernels::RopeScaling& scaling, void* stream) {
    // The engine validates the resolved config at startup with the same rule (generate.cpp), so this only
    // fires for a caller that bypassed it; the prompt path has no error return here, so it stops the process.
    if (const char* why = slender::kernels::rope_scaling_invalid(scaling)) {
        std::fprintf(stderr, "prefill rope: invalid rope scaling: %s\n", why);
        std::exit(1);
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / 64.0f);
    const slender::kernels::RopeKernelArgs k = scaling.kernel_args(64);   // none: the identity constants
    const slender::kernels::RopeTab rt = slender::kernels::rope_table_for(scaling);
    if (rt.cos != nullptr)
        rope_kernel<true><<<(unsigned) (T * heads), 32, 0, (cudaStream_t) stream>>>(
            x, heads, dim, ld, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
            slender::kernels::mrope_table(), rt);
    else
        rope_kernel<false><<<(unsigned) (T * heads), 32, 0, (cudaStream_t) stream>>>(
            x, heads, dim, ld, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
            slender::kernels::mrope_table(), rt);
    check("rope");
}
void rms_rope_rows(const float* in, int64_t in_ts, int64_t in_hs, float* out, int64_t out_ts, const float* w, int64_t T,
                   int64_t heads, int64_t dim, float eps, int64_t pos0, const slender::kernels::RopeScaling& scaling,
                   void* stream) {
    if (T <= 0) return;
    if (dim < 64 || dim > 256) {
        std::fprintf(stderr, "prefill rms_rope_rows: dim %lld is outside 64..256\n", (long long) dim);
        std::exit(1);
    }
    if (const char* why = slender::kernels::rope_scaling_invalid(scaling)) {
        std::fprintf(stderr, "prefill rope: invalid rope scaling: %s\n", why);
        std::exit(1);
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / 64.0f);
    const slender::kernels::RopeKernelArgs k = scaling.kernel_args(64);
    const slender::kernels::RopeTab rt = slender::kernels::rope_table_for(scaling);
    if (rt.cos != nullptr)
        rms_rope_rows_kernel<true><<<(unsigned) (T * heads), 256, 0, (cudaStream_t) stream>>>(
            in, in_ts, in_hs, out, out_ts, w, heads, dim, eps, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
            k.ext_factor, k.attn_factor, slender::kernels::mrope_table(), rt);
    else
        rms_rope_rows_kernel<false><<<(unsigned) (T * heads), 256, 0, (cudaStream_t) stream>>>(
            in, in_ts, in_hs, out, out_ts, w, heads, dim, eps, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
            k.ext_factor, k.attn_factor, slender::kernels::mrope_table(), rt);
    check("rms_rope_rows");
}
void qsa_norm_rope_prefill(const float* q_full, float* q_out, const float* wq, int64_t n_q_heads,
                           float* k_io, const float* wk, int64_t n_kv_heads, int64_t head_dim,
                           float* q_idx_io, const float* wiq, int64_t n_idx_heads, int64_t idx_head_dim,
                           int64_t rotary_dim, int64_t T, float eps, int64_t pos0,
                           const slender::kernels::RopeScaling& scaling, void* stream) {
    if (T <= 0) return;
    const int64_t n_q_active = (q_full != nullptr && q_out != nullptr && wq != nullptr && n_q_heads > 0) ? n_q_heads : 0;
    const int64_t n_k_active = (k_io != nullptr && wk != nullptr && n_kv_heads > 0) ? n_kv_heads : 0;
    const int64_t n_idx_active = (q_idx_io != nullptr && wiq != nullptr && n_idx_heads > 0) ? n_idx_heads : 0;
    const int64_t total_heads = n_q_active + n_k_active + n_idx_active;
    if (total_heads <= 0) return;
    if (rotary_dim <= 0 || (rotary_dim & 1) != 0 || rotary_dim > 128 ||
        ((n_q_active > 0 || n_k_active > 0) && (head_dim < rotary_dim || head_dim > 256)) ||
        (n_idx_active > 0 && (idx_head_dim < rotary_dim || idx_head_dim > 256))) {
        std::fprintf(stderr, "prefill qsa_norm_rope_prefill: unsupported dims (head_dim=%lld idx_head_dim=%lld rotary_dim=%lld)\n",
                     (long long) head_dim, (long long) idx_head_dim, (long long) rotary_dim);
        std::exit(1);
    }
    if (const char* why = slender::kernels::rope_scaling_invalid(scaling)) {
        std::fprintf(stderr, "prefill rope: invalid rope scaling: %s\n", why);
        std::exit(1);
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / (float) rotary_dim);
    const slender::kernels::RopeKernelArgs k = scaling.kernel_args((int) rotary_dim);
    const slender::kernels::RopeTab rt = slender::kernels::rope_table_for(scaling);
    const bool use_tab = (rt.cos != nullptr && rotary_dim == 64);
    if (T >= 256) {
        if (use_tab)
            qsa_norm_rope_prefill_tok_kernel<true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
                q_full, q_out, wq, n_q_active, k_io, wk, n_k_active, head_dim, q_idx_io, wiq, n_idx_active,
                idx_head_dim, (int) rotary_dim, eps, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
                k.ext_factor, k.attn_factor, slender::kernels::mrope_table(), rt);
        else
            qsa_norm_rope_prefill_tok_kernel<false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
                q_full, q_out, wq, n_q_active, k_io, wk, n_k_active, head_dim, q_idx_io, wiq, n_idx_active,
                idx_head_dim, (int) rotary_dim, eps, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
                k.ext_factor, k.attn_factor, slender::kernels::mrope_table(), rt);
    } else {
        const dim3 grid((unsigned) T, (unsigned) total_heads);
        if (use_tab)
            qsa_norm_rope_prefill_head_kernel<true><<<grid, 256, 0, (cudaStream_t) stream>>>(
                q_full, q_out, wq, n_q_active, k_io, wk, n_k_active, head_dim, q_idx_io, wiq, n_idx_active,
                idx_head_dim, (int) rotary_dim, eps, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
                k.ext_factor, k.attn_factor, slender::kernels::mrope_table(), rt);
        else
            qsa_norm_rope_prefill_head_kernel<false><<<grid, 256, 0, (cudaStream_t) stream>>>(
                q_full, q_out, wq, n_q_active, k_io, wk, n_k_active, head_dim, q_idx_io, wiq, n_idx_active,
                idx_head_dim, (int) rotary_dim, eps, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
                k.ext_factor, k.attn_factor, slender::kernels::mrope_table(), rt);
    }
    check("qsa_norm_rope_prefill");
}
void split_q(const float* q_full, float* q, int64_t T, void* stream) {
    if (g_geom.n_head == 16)
        split_q_kernel<16><<<blocks_for(T * 16 * 256), 256, 0, (cudaStream_t) stream>>>(q_full, q, T);
    else
        split_q_kernel<24><<<blocks_for(T * 24 * 256), 256, 0, (cudaStream_t) stream>>>(q_full, q, T);
    check("split_q");
}
void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream, int64_t ld16) {
    if (g_geom.n_head == 16)
        gate_attn_kernel<16><<<blocks_for(T * 16 * 256), 256, 0, (cudaStream_t) stream>>>(attn, q_full, out16, T,
                                                                                           ld16 > 0 ? ld16 : 16 * 256);
    else
        gate_attn_kernel<24><<<blocks_for(T * 24 * 256), 256, 0, (cudaStream_t) stream>>>(attn, q_full, out16, T,
                                                                                           ld16 > 0 ? ld16 : 24 * 256);
    check("gate_attn");
}

}  // namespace slender::prefill
