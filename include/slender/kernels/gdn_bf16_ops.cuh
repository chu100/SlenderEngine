// include/slender/kernels/gdn_bf16_ops.cuh - Shared CUDA/HIP device helpers for BF16/FP32 GDN recurrent state.
//
// Keeps all GDN recurrence arithmetic (dot products, decay, outer-product updates, RMS norm) strictly in FP32
// while reading/writing the recurrent state S[K=128, H, V=128] in either FP32 (float) or BF16 (uint16_t /
// __nv_bfloat16) via 16-byte uint4 vectorized transactions, L2 prefetching, and barrier-free warp reductions.
//
// Compatible with CUDA sm_89, sm_120 (and sm_70/sm_75 fallback) as well as ROCm/HIP (__HIPCC__).
// Uses only portable sm_80+ PTX / intrinsics (no SM100-only tensor-memory or fused-f32x2 instructions).
#pragma once

#include <cuda_runtime.h>
#if !defined(__HIPCC__)
#include <cuda_bf16.h>
#endif

#include <cstdint>

namespace slender::kernels {

// ---------------------------------------------------------------------------
// Scalar and packed 2x BF16 <-> FP32 conversions (round-to-nearest-even)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float gdn_bf16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint16_t gdn_f32_to_bf16(float x) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    union {
        __nv_bfloat16 b;
        uint16_t u;
    } cv;
    cv.b = __float2bfloat16_rn(x);
    return cv.u;
#else
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);  // quiet NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
#endif
}

__device__ __forceinline__ float2 gdn_bf162_to_f32x2(uint32_t packed) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    union {
        __nv_bfloat162 b2;
        uint32_t u;
    } cv;
    cv.u = packed;
    return __bfloat1622float2(cv.b2);
#else
    return make_float2(__uint_as_float((packed & 0xffffu) << 16),
                       __uint_as_float(packed & 0xffff0000u));
#endif
}

__device__ __forceinline__ uint32_t gdn_f32x2_to_bf162(float a, float b) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    union {
        __nv_bfloat162 b2;
        uint32_t u;
    } cv;
    cv.b2 = __float22bfloat162_rn(make_float2(a, b));
    return cv.u;
#else
    return static_cast<uint32_t>(gdn_f32_to_bf16(a)) |
           (static_cast<uint32_t>(gdn_f32_to_bf16(b)) << 16);
#endif
}

// ---------------------------------------------------------------------------
// L2 prefetch helper (sm_80+ CUDA PTX, no-op on HIP / older CUDA)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void prefetch_l2_gdn(const void* ptr) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr));
#else
    (void) ptr;
#endif
}

// ---------------------------------------------------------------------------
// Vectorized 16-byte (uint4) 8x BF16 <-> 8x FP32 register loads & stores
// ---------------------------------------------------------------------------

__device__ __forceinline__ void gdn_load_bf16x8(const void* ptr, float (&dst)[8]) {
    const uint4 v = *reinterpret_cast<const uint4*>(ptr);
    const float2 f0 = gdn_bf162_to_f32x2(v.x);
    const float2 f1 = gdn_bf162_to_f32x2(v.y);
    const float2 f2 = gdn_bf162_to_f32x2(v.z);
    const float2 f3 = gdn_bf162_to_f32x2(v.w);
    dst[0] = f0.x; dst[1] = f0.y;
    dst[2] = f1.x; dst[3] = f1.y;
    dst[4] = f2.x; dst[5] = f2.y;
    dst[6] = f3.x; dst[7] = f3.y;
}

__device__ __forceinline__ void gdn_ldg_bf16x8(const void* ptr, float (&dst)[8]) {
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(ptr));
    const float2 f0 = gdn_bf162_to_f32x2(v.x);
    const float2 f1 = gdn_bf162_to_f32x2(v.y);
    const float2 f2 = gdn_bf162_to_f32x2(v.z);
    const float2 f3 = gdn_bf162_to_f32x2(v.w);
    dst[0] = f0.x; dst[1] = f0.y;
    dst[2] = f1.x; dst[3] = f1.y;
    dst[4] = f2.x; dst[5] = f2.y;
    dst[6] = f3.x; dst[7] = f3.y;
}

__device__ __forceinline__ void gdn_store_bf16x8(void* ptr, const float (&src)[8]) {
    uint4 out;
    out.x = gdn_f32x2_to_bf162(src[0], src[1]);
    out.y = gdn_f32x2_to_bf162(src[2], src[3]);
    out.z = gdn_f32x2_to_bf162(src[4], src[5]);
    out.w = gdn_f32x2_to_bf162(src[6], src[7]);
    *reinterpret_cast<uint4*>(ptr) = out;
}

__device__ __forceinline__ void gdn_load_bf16x4(const void* ptr, float (&dst)[4]) {
    const uint2 v = *reinterpret_cast<const uint2*>(ptr);
    const float2 f0 = gdn_bf162_to_f32x2(v.x);
    const float2 f1 = gdn_bf162_to_f32x2(v.y);
    dst[0] = f0.x; dst[1] = f0.y;
    dst[2] = f1.x; dst[3] = f1.y;
}

__device__ __forceinline__ void gdn_store_bf16x4(void* ptr, const float (&src)[4]) {
    uint2 out;
    out.x = gdn_f32x2_to_bf162(src[0], src[1]);
    out.y = gdn_f32x2_to_bf162(src[2], src[3]);
    *reinterpret_cast<uint2*>(ptr) = out;
}

// ---------------------------------------------------------------------------
// Templated StateT (float | uint16_t | __nv_bfloat16) scalar & vector helpers
// ---------------------------------------------------------------------------

template <typename StateT>
__device__ __forceinline__ float gdn_state_load(const StateT* ptr);

template <>
__device__ __forceinline__ float gdn_state_load<float>(const float* ptr) {
    return *ptr;
}

template <>
__device__ __forceinline__ float gdn_state_load<uint16_t>(const uint16_t* ptr) {
    return gdn_bf16_to_f32(*ptr);
}

#if !defined(__HIPCC__)
template <>
__device__ __forceinline__ float gdn_state_load<__nv_bfloat16>(const __nv_bfloat16* ptr) {
    return gdn_bf16_to_f32(*reinterpret_cast<const uint16_t*>(ptr));
}
#endif

template <typename StateT>
__device__ __forceinline__ float gdn_state_ldg(const StateT* ptr);

template <>
__device__ __forceinline__ float gdn_state_ldg<float>(const float* ptr) {
    return __ldg(ptr);
}

template <>
__device__ __forceinline__ float gdn_state_ldg<uint16_t>(const uint16_t* ptr) {
    return gdn_bf16_to_f32(__ldg(ptr));
}

#if !defined(__HIPCC__)
template <>
__device__ __forceinline__ float gdn_state_ldg<__nv_bfloat16>(const __nv_bfloat16* ptr) {
    return gdn_bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(ptr)));
}
#endif

template <typename StateT>
__device__ __forceinline__ void gdn_state_store(StateT* ptr, float v);

template <>
__device__ __forceinline__ void gdn_state_store<float>(float* ptr, float v) {
    *ptr = v;
}

template <>
__device__ __forceinline__ void gdn_state_store<uint16_t>(uint16_t* ptr, float v) {
    *ptr = gdn_f32_to_bf16(v);
}

#if !defined(__HIPCC__)
template <>
__device__ __forceinline__ void gdn_state_store<__nv_bfloat16>(__nv_bfloat16* ptr, float v) {
    *reinterpret_cast<uint16_t*>(ptr) = gdn_f32_to_bf16(v);
}
#endif

// Vectorized 8-element load/store: two float4 (32 B) for FP32, single uint4 (16 B) for BF16.
template <typename StateT>
__device__ __forceinline__ void gdn_state_load8(const StateT* ptr, float (&dst)[8]) {
    if constexpr (sizeof(StateT) == 4) {
        const float4 a = *reinterpret_cast<const float4*>(ptr);
        const float4 b = *reinterpret_cast<const float4*>(ptr + 4);
        dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
        dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
    } else {
        gdn_load_bf16x8(ptr, dst);
    }
}

template <typename StateT>
__device__ __forceinline__ void gdn_state_ldg8(const StateT* ptr, float (&dst)[8]) {
    if constexpr (sizeof(StateT) == 4) {
        const float4 a = __ldg(reinterpret_cast<const float4*>(ptr));
        const float4 b = __ldg(reinterpret_cast<const float4*>(ptr + 4));
        dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
        dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
    } else {
        gdn_ldg_bf16x8(ptr, dst);
    }
}

template <typename StateT>
__device__ __forceinline__ void gdn_state_store8(StateT* ptr, const float (&src)[8]) {
    if constexpr (sizeof(StateT) == 4) {
        *reinterpret_cast<float4*>(ptr) = make_float4(src[0], src[1], src[2], src[3]);
        *reinterpret_cast<float4*>(ptr + 4) = make_float4(src[4], src[5], src[6], src[7]);
    } else {
        gdn_store_bf16x8(ptr, src);
    }
}

// ---------------------------------------------------------------------------
// 9-shuffle warp reduce_scatter helper (for kQkWidth=192 / V=128 decode)
// ---------------------------------------------------------------------------
//
// Given 8 per-lane FP32 partial accumulators `val[0..7]` across all 32 lanes of a warp
// (e.g., 32 lanes partitioning K=128 at 4 rows/lane or kQkWidth=192 at 6 rows/lane, each
// holding 8 columns of V=128), reduces all 8 sums across the 32 lanes and scatters them
// so that lane `l` receives the complete 32-lane sum of `val[l & 7]` in exactly 9 shuffles
// (4 + 2 + 1 + 1 + 1 = 9 vs naive 8 * 5 = 40 shuffles), with zero shared memory and zero
// extra __syncthreads().
template <int GROUP_LANES = 32>
__device__ __forceinline__ float gdn_warp_reduce_scatter_8(const float (&val)[8], int lane) {
    static_assert(GROUP_LANES == 8 || GROUP_LANES == 16 || GROUP_LANES == 32,
                  "gdn_warp_reduce_scatter_8 supports 8, 16, or 32 lanes");
    constexpr unsigned kMask = 0xffffffffu;

    // Stage 1 (xor 4): 4 shuffles -> 4 live values per lane
    const int b2 = (lane >> 2) & 1;
    float a[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float send = b2 ? val[i] : val[i + 4];
        const float keep = b2 ? val[i + 4] : val[i];
        a[i] = keep + __shfl_xor_sync(kMask, send, 4);
    }

    // Stage 2 (xor 2): 2 shuffles -> 2 live values per lane
    const int b1 = (lane >> 1) & 1;
    float b[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float send = b1 ? a[i] : a[i + 2];
        const float keep = b1 ? a[i + 2] : a[i];
        b[i] = keep + __shfl_xor_sync(kMask, send, 2);
    }

    // Stage 3 (xor 1): 1 shuffle -> 1 live value per lane (complete 8-lane sum for val[lane & 7])
    const int b0 = lane & 1;
    float c = (b0 ? b[1] : b[0]) + __shfl_xor_sync(kMask, b0 ? b[0] : b[1], 1);

    // Stage 4 (xor 8): +1 shuffle -> 16-lane sum (total 8 shuffles)
    if constexpr (GROUP_LANES >= 16) {
        c += __shfl_xor_sync(kMask, c, 8);
    }
    // Stage 5 (xor 16): +1 shuffle -> 32-lane sum (total 9 shuffles)
    if constexpr (GROUP_LANES >= 32) {
        c += __shfl_xor_sync(kMask, c, 16);
    }
    return c;
}

/// Companion all-gather within each 8-lane group: broadcasts lane `(lane & ~7) + j`'s scalar into `out[j]`.
__device__ __forceinline__ void gdn_warp_allgather_8(float my_val, int lane, float (&out)[8]) {
    const int base = lane & ~7;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        out[j] = __shfl_sync(0xffffffffu, my_val, base + j);
    }
}

/// 16-lane half-warp sum reduction (4 shuffles, no __syncthreads(), safe on wave32 and wave64).
__device__ __forceinline__ float gdn_halfwarp_reduce_sum(float v) {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

}  // namespace slender::kernels
