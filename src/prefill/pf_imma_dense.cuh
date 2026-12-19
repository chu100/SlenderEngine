// src/prefill/pf_imma_dense.cuh - F04: Universal sm_80+ 16-bit-exact 2-pass INT8 IMMA Dense GEMM Engine.
//
// Lossless 2-pass activation decomposition per 256-element super-chunk (ported from MG06):
//   s = amax_256 / 126.0f
//   a_hi = clamp(rintf(x / s), -126, 126)               (int8_t)
//   a_lo = rintf((x - a_hi * s) * (256.0f / s))         (int8_t; +128 carries +1 into a_hi, a_lo = -128)
//   => x_hat = (s / 256.0f) * (256 * a_hi + a_lo), exact 15+ bit signed mantissa (max rel err <= 1.85e-5 vs FP64, 0-KL).
//
// Covers all Unsloth Dynamic (UD) dense quant types on universal sm_80/86/89/120 with STACK:0 LOCAL:0:
//   - Q8_0 (type 8) + S05 in-place SoA Q8S (aligned 16B cp.async.cg, 0 extra VRAM)
//   - Q4_K (type 12), Q5_K (type 13), IQ4_XS (type 23): pure-int32 SB-256 IMAD + exact a_s min cancellation
//   - Q6_K (type 14): pure-int32 SB-256 IMAD via sm_80+ ldmatrix.x2 + mma.m16n8k16
//   - Multi-segment (1..3) fused launches sharing (a_hi, a_lo, a_d, a_s) for QKV / QKVZ / shared-expert Gate+Up
//   - Fused BF16 2-pass quantize + skinny inject dot product for Hyper-Connection hc_down + hc_inject
//   - Strictly row-count-independent deterministic K-accumulation (0-ULP identical across all chunk sizes).
#pragma once

#if !defined(__HIPCC__)

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace slender::prefill::imma_dense {

constexpr int kBK = 64;
constexpr float kInv256 = 1.0f / 256.0f;
constexpr int kAsStride = 12;   // 48B per row (16B aligned for cp.async.cg, 0 LDS.128 bank conflicts)

// IQ4_NL / IQ4_XS codebook packed in 4 little-endian uint32 immediates
constexpr uint32_t kIq4nlW0 = 0xBFAD9881u;
constexpr uint32_t kIq4nlW1 = 0xF6EADDCFu;
constexpr uint32_t kIq4nlW2 = 0x26190D01u;
constexpr uint32_t kIq4nlW3 = 0x71594535u;

static_assert(32 * 128 * 127 * 256 + 32 * 128 * 127 < 2147483647, "(ih << 8) + il fits strictly inside int32");

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
#else
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}

__device__ __forceinline__ void cp_async8_ca(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_addr(dst)), "l"(src));
#else
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(src);
#endif
}

__device__ __forceinline__ void cp_async4_ca(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_addr(dst)), "l"(src));
#else
    *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(src);
#endif
}

__device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
#else
    r0 = r1 = 0;
    (void) addr;
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
#else
    r0 = r1 = r2 = r3 = 0;
    (void) addr;
#endif
}

__device__ __forceinline__ void mma_s8_k32_zero(int& d0, int& d1, int& d2, int& d3,
                                                uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int z = 0;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z));
#else
    d0 = d1 = d2 = d3 = 0;
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

__device__ __forceinline__ void mma_s8_k16_zero(int& d0, int& d1, int& d2, int& d3,
                                                uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int z = 0;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "r"(a0), "r"(a1), "r"(b0), "r"(z));
#else
    d0 = d1 = d2 = d3 = 0;
    (void) a0; (void) a1; (void) b0;
#endif
}

__device__ __forceinline__ int sw64(int row, int byte) {
    return (row << 6) + (byte ^ ((row & 6) << 3));
}

__device__ __forceinline__ uint32_t ld16_g(const uint8_t* p) {
    return static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p)));
}

__device__ __forceinline__ uint32_t ld32_b2_g(const uint8_t* p) {
    return ld16_g(p) | (ld16_g(p + 2) << 16);
}

__device__ __forceinline__ uint2 iq4nl_lut8(uint32_t q4_bytes) {
    const uint32_t sel = 0x32103210u | ((q4_bytes & 0x88888888u) >> 1);
    const uint32_t lo0 = __byte_perm(kIq4nlW0, kIq4nlW1, q4_bytes);
    const uint32_t hi0 = __byte_perm(kIq4nlW2, kIq4nlW3, q4_bytes);
    const uint32_t t0 = __byte_perm(lo0, hi0, sel);
    const uint32_t lo1 = __byte_perm(kIq4nlW0, kIq4nlW1, q4_bytes >> 16);
    const uint32_t hi1 = __byte_perm(kIq4nlW2, kIq4nlW3, q4_bytes >> 16);
    const uint32_t t1 = __byte_perm(lo1, hi1, sel >> 16);
    return make_uint2(__byte_perm(t0, t1, 0x6420), __byte_perm(t0, t1, 0x7531));
}

__device__ __forceinline__ void scale_min_k4(int sb, uint4 hd, int& sc, int& mn) {
    const uint32_t s0 = hd.y;
    const uint32_t s1 = hd.z;
    const uint32_t s2 = hd.w;
    if (sb < 4) {
        const int sh = sb * 8;
        sc = static_cast<int>((s0 >> sh) & 63u);
        mn = static_cast<int>((s1 >> sh) & 63u);
    } else {
        const int sl = sb - 4;
        const int sh = sl * 8;
        sc = static_cast<int>(((s2 >> sh) & 0xFu) | (((s0 >> (sh + 6)) & 3u) << 4));
        mn = static_cast<int>(((s2 >> (sh + 4)) & 0xFu) | (((s1 >> (sh + 6)) & 3u) << 4));
    }
}

__device__ __forceinline__ void quant_elem_2pass(float v, float s, float inv_s, float inv_s_lo,
                                                 int& qh_i, int& ql_i) {
    int qh = __float2int_rn(v * inv_s);
    qh = max(-126, min(126, qh));
    const float rem = fmaf(static_cast<float>(-qh), s, v);
    int ql = __float2int_rn(rem * inv_s_lo);
    if (ql >= 128) {
        qh += 1;
        ql = -128;
    } else if (ql < -128) {
        ql = -128;
    }
    qh_i = qh;
    ql_i = ql;
}

template <int MODE>
__device__ __forceinline__ float4 load_src4(const void* src, int t, int ldx, int col) {
    if constexpr (MODE == 0) {
        return *reinterpret_cast<const float4*>(static_cast<const float*>(src) + static_cast<size_t>(t) * ldx + col);
    } else if constexpr (MODE == 1) {
        const uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const __half*>(src) + static_cast<size_t>(t) * ldx + col);
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        return make_float4(f01.x, f01.y, f23.x, f23.y);
    } else {
        // MODE == 2: BF16
        const uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(src) + static_cast<size_t>(t) * ldx + col);
        return make_float4(__uint_as_float((raw.x & 0xFFFFu) << 16),
                           __uint_as_float(raw.x & 0xFFFF0000u),
                           __uint_as_float((raw.y & 0xFFFFu) << 16),
                           __uint_as_float(raw.y & 0xFFFF0000u));
    }
}

// Per-256-element 2-pass activation quantizer (1 warp = 1 super-chunk of up to 256 elements):
//   MODE 0: FP32 [T, ldx], MODE 1: FP16 [T, ldx], MODE 2: BF16 [T, ldx].
template <int MODE, bool NEED_SUM>
__global__ void __launch_bounds__(256)
k_quant_2pass(const void* __restrict__ src, int8_t* __restrict__ a_hi, int8_t* __restrict__ a_lo,
              float* __restrict__ a_d, int32_t* __restrict__ a_s, int C, int K, int ldx) {
    const int nb256 = (K + 255) >> 8;
    const int nb32 = K >> 5;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    int t, g;
    if (nb256 == 1) {
        t = static_cast<int>(blockIdx.x) * 8 + warp;
        g = 0;
    } else if (nb256 == 2) {
        t = static_cast<int>(blockIdx.x) * 4 + (warp >> 1);
        g = warp & 1;
    } else if (nb256 <= 4) {
        t = static_cast<int>(blockIdx.x) * 2 + (warp >> 2);
        g = warp & 3;
    } else {
        t = static_cast<int>(blockIdx.x);
        g = static_cast<int>(blockIdx.y) * 8 + warp;
    }
    if (t >= C || g >= nb256) return;

    const int col0 = (g << 8) + (lane << 2);
    const int col1 = col0 + 128;
    const bool act0 = (col0 < K);
    const bool act1 = (col1 < K);

    const float4 fv0 = act0 ? load_src4<MODE>(src, t, ldx, col0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 fv1 = act1 ? load_src4<MODE>(src, t, ldx, col1) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float amax = fmaxf(fmaxf(fabsf(fv0.x), fabsf(fv0.y)), fmaxf(fabsf(fv0.z), fabsf(fv0.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(fv1.x), fabsf(fv1.y)), fmaxf(fabsf(fv1.z), fabsf(fv1.w))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    const float s = amax * (1.0f / 126.0f);
    const float inv_s = (amax > 0.0f) ? (126.0f / amax) : 0.0f;
    const float inv_s_lo = (amax > 0.0f) ? (126.0f * 256.0f / amax) : 0.0f;

    if (lane == 0) a_d[static_cast<size_t>(t) * nb256 + g] = s;

    auto pack_store = [&](const float4& fv, int col, int sb_idx, bool active) {
        int s32 = 0;
        if (active) {
            int h0, l0, h1, l1, h2, l2, h3, l3;
            quant_elem_2pass(fv.x, s, inv_s, inv_s_lo, h0, l0);
            quant_elem_2pass(fv.y, s, inv_s, inv_s_lo, h1, l1);
            quant_elem_2pass(fv.z, s, inv_s, inv_s_lo, h2, l2);
            quant_elem_2pass(fv.w, s, inv_s, inv_s_lo, h3, l3);
            const uint32_t ph = static_cast<uint32_t>(static_cast<uint8_t>(h0)) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(h1)) << 8) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(h2)) << 16) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(h3)) << 24);
            const uint32_t pl = static_cast<uint32_t>(static_cast<uint8_t>(l0)) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(l1)) << 8) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(l2)) << 16) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(l3)) << 24);
            const size_t off = static_cast<size_t>(t) * K + col;
            *reinterpret_cast<uint32_t*>(a_hi + off) = ph;
            *reinterpret_cast<uint32_t*>(a_lo + off) = pl;
            if constexpr (NEED_SUM) {
                s32 = ((h0 + h1 + h2 + h3) << 8) + (l0 + l1 + l2 + l3);
            }
        }
        if constexpr (NEED_SUM) {
            s32 += __shfl_xor_sync(0xFFFFFFFFu, s32, 4);
            s32 += __shfl_xor_sync(0xFFFFFFFFu, s32, 2);
            s32 += __shfl_xor_sync(0xFFFFFFFFu, s32, 1);
            if ((lane & 7) == 0 && active) {
                a_s[static_cast<size_t>(t) * nb32 + sb_idx] = s32;
            }
        }
    };

    pack_store(fv0, col0, g * 8 + (lane >> 3), act0);
    pack_store(fv1, col1, g * 8 + 4 + (lane >> 3), act1);
}

// Fused 1-pass HBM reader over BF16 X[T, ldx]: computes 2-pass (a_hi, a_lo, a_d) AND skinny BF16 inject dot products.
template <int N_INJ>
__global__ void __launch_bounds__(256)
k_quant_2pass_bf16_inject(const uint16_t* __restrict__ x_bf16, int8_t* __restrict__ a_hi,
                          int8_t* __restrict__ a_lo, float* __restrict__ a_d,
                          const uint16_t* __restrict__ w_inj, float* __restrict__ y_inj,
                          int T, int K, int ldx, int ldy_inj) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb256 = (K + 255) >> 8;

    float acc[N_INJ];
#pragma unroll
    for (int n = 0; n < N_INJ; ++n) acc[n] = 0.0f;

    for (int g = warp; g < nb256; g += 8) {
        const int col0 = (g << 8) + (lane << 2);
        const int col1 = col0 + 128;
        const bool act0 = (col0 < K);
        const bool act1 = (col1 < K);

        const float4 fv0 = act0 ? load_src4<2>(x_bf16, t, ldx, col0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 fv1 = act1 ? load_src4<2>(x_bf16, t, ldx, col1) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        float amax = fmaxf(fmaxf(fabsf(fv0.x), fabsf(fv0.y)), fmaxf(fabsf(fv0.z), fabsf(fv0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(fv1.x), fabsf(fv1.y)), fmaxf(fabsf(fv1.z), fabsf(fv1.w))));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

        const float s = amax * (1.0f / 126.0f);
        const float inv_s = (amax > 0.0f) ? (126.0f / amax) : 0.0f;
        const float inv_s_lo = (amax > 0.0f) ? (126.0f * 256.0f / amax) : 0.0f;
        if (lane == 0) a_d[static_cast<size_t>(t) * nb256 + g] = s;

        auto do_half = [&](const float4& fv, int col, bool active) {
            if (!active) return;
            int h0, l0, h1, l1, h2, l2, h3, l3;
            quant_elem_2pass(fv.x, s, inv_s, inv_s_lo, h0, l0);
            quant_elem_2pass(fv.y, s, inv_s, inv_s_lo, h1, l1);
            quant_elem_2pass(fv.z, s, inv_s, inv_s_lo, h2, l2);
            quant_elem_2pass(fv.w, s, inv_s, inv_s_lo, h3, l3);
            const size_t off = static_cast<size_t>(t) * K + col;
            *reinterpret_cast<uint32_t*>(a_hi + off) =
                static_cast<uint32_t>(static_cast<uint8_t>(h0)) |
                (static_cast<uint32_t>(static_cast<uint8_t>(h1)) << 8) |
                (static_cast<uint32_t>(static_cast<uint8_t>(h2)) << 16) |
                (static_cast<uint32_t>(static_cast<uint8_t>(h3)) << 24);
            *reinterpret_cast<uint32_t*>(a_lo + off) =
                static_cast<uint32_t>(static_cast<uint8_t>(l0)) |
                (static_cast<uint32_t>(static_cast<uint8_t>(l1)) << 8) |
                (static_cast<uint32_t>(static_cast<uint8_t>(l2)) << 16) |
                (static_cast<uint32_t>(static_cast<uint8_t>(l3)) << 24);
#pragma unroll
            for (int n = 0; n < N_INJ; ++n) {
                const uint2 wraw = __ldg(reinterpret_cast<const uint2*>(w_inj + static_cast<size_t>(n) * K + col));
                acc[n] = fmaf(fv.x, __uint_as_float((wraw.x & 0xFFFFu) << 16), acc[n]);
                acc[n] = fmaf(fv.y, __uint_as_float(wraw.x & 0xFFFF0000u), acc[n]);
                acc[n] = fmaf(fv.z, __uint_as_float((wraw.y & 0xFFFFu) << 16), acc[n]);
                acc[n] = fmaf(fv.w, __uint_as_float(wraw.y & 0xFFFF0000u), acc[n]);
            }
        };
        do_half(fv0, col0, act0);
        do_half(fv1, col1, act1);
    }

    __shared__ float sm[N_INJ][8];
#pragma unroll
    for (int n = 0; n < N_INJ; ++n) {
        float v = acc[n];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) sm[n][warp] = v;
    }
    __syncthreads();
    if (tid < N_INJ) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += sm[tid][w];
        y_inj[static_cast<size_t>(t) * ldy_inj + tid] = sum;
    }
}

struct Act2Pass {
    int8_t* a_hi = nullptr;
    int8_t* a_lo = nullptr;
    float* a_d = nullptr;
    int32_t* a_s = nullptr;
};

inline size_t align256(size_t n) { return (n + 255u) & ~static_cast<size_t>(255u); }

inline size_t act_bytes(int C, int K, bool need_sum = false) {
    const size_t q = align256(static_cast<size_t>(C) * static_cast<size_t>(K));
    const size_t d = align256(static_cast<size_t>(C) * static_cast<size_t>((K + 255) >> 8) * sizeof(float));
    const size_t s = need_sum ? align256(static_cast<size_t>(C) * static_cast<size_t>(K >> 5) * sizeof(int32_t)) : 0u;
    return 2u * q + d + s;
}

inline Act2Pass act_view(void* buf, int C, int K, bool need_sum = false) {
    const size_t q = align256(static_cast<size_t>(C) * static_cast<size_t>(K));
    const size_t d = align256(static_cast<size_t>(C) * static_cast<size_t>((K + 255) >> 8) * sizeof(float));
    uint8_t* p = static_cast<uint8_t*>(buf);
    Act2Pass v;
    v.a_hi = reinterpret_cast<int8_t*>(p);
    v.a_lo = reinterpret_cast<int8_t*>(p + q);
    v.a_d = reinterpret_cast<float*>(p + 2u * q);
    v.a_s = need_sum ? reinterpret_cast<int32_t*>(p + 2u * q + d) : nullptr;
    return v;
}

template <int MODE, bool NEED_SUM = false>
inline void launch_quant_2pass(const void* src, const Act2Pass& act, int C, int K, int ldx, cudaStream_t s) {
    if (C <= 0 || K <= 0) return;
    const int nb256 = (K + 255) >> 8;
    const int rows_per_blk = (nb256 == 1) ? 8 : (nb256 == 2) ? 4 : (nb256 <= 4) ? 2 : 1;
    const dim3 grid(static_cast<unsigned>((C + rows_per_blk - 1) / rows_per_blk),
                    static_cast<unsigned>((nb256 > 4) ? ((nb256 + 7) / 8) : 1));
    k_quant_2pass<MODE, NEED_SUM><<<grid, 256, 0, s>>>(src, act.a_hi, act.a_lo, act.a_d, act.a_s, C, K, ldx);
}

inline void launch_quant_2pass_bf16_inject(const uint16_t* x_bf16, const Act2Pass& act, const uint16_t* w_inj,
                                           float* y_inj, int T, int N_inj, int K, int ldx, int ldy_inj,
                                           cudaStream_t s) {
    if (T <= 0 || K <= 0) return;
    switch (N_inj) {
        case 1:
            k_quant_2pass_bf16_inject<1><<<static_cast<unsigned>(T), 256, 0, s>>>(
                x_bf16, act.a_hi, act.a_lo, act.a_d, w_inj, y_inj, T, K, ldx, ldy_inj);
            break;
        case 2:
            k_quant_2pass_bf16_inject<2><<<static_cast<unsigned>(T), 256, 0, s>>>(
                x_bf16, act.a_hi, act.a_lo, act.a_d, w_inj, y_inj, T, K, ldx, ldy_inj);
            break;
        case 3:
            k_quant_2pass_bf16_inject<3><<<static_cast<unsigned>(T), 256, 0, s>>>(
                x_bf16, act.a_hi, act.a_lo, act.a_d, w_inj, y_inj, T, K, ldx, ldy_inj);
            break;
        case 4:
            k_quant_2pass_bf16_inject<4><<<static_cast<unsigned>(T), 256, 0, s>>>(
                x_bf16, act.a_hi, act.a_lo, act.a_d, w_inj, y_inj, T, K, ldx, ldy_inj);
            break;
        default:
            break;
    }
}

// ========================================================================================================
// 1. Q8S (S05 SoA) & AOS Q8_0 2-Pass IMMA Multi-Segment Dense GEMM (1..3 segments)
// ========================================================================================================

struct Q8MultiArgs {
    const void* w_ptr[3];        // SoA: int8_t* w_q; AOS: const uint8_t* blocks
    const uint16_t* w_d[3];      // SoA only: half scales (nullptr for AOS)
    float* out[3];
    int rows[3];
    int ldo[3];
    int nt_end[3];
    const int8_t* a_hi;
    const int8_t* a_lo;
    const float* a_d;
    int C, cols, num_segs;
};

template <int MT, int NR>
__device__ __forceinline__ void q8_sub_step(int s, uint32_t ahi_base, uint32_t alo_base, uint32_t bq_base,
                                            const __half* bd_st,
                                            int warp_m, int warp_n, int tig,
                                            int a_row, int a_col, int b_row, int b_col,
                                            float (&sub_acc)[MT][NR][4]) {
    uint32_t b0[NR], b1[NR];
    const int k_off = s * 32;
#pragma unroll
    for (int r = 0; r < NR; r += 2) {
        const int br = warp_n * (NR * 8) + r * 8 + b_row;
        const int bc = k_off + b_col;
        ldmatrix_x4(b0[r], b1[r], b0[r + 1], b1[r + 1], bq_base + static_cast<uint32_t>(sw64(br, bc)));
    }

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int ar = warp_m * (MT * 16) + mt * 16 + a_row;
        const int ac = k_off + a_col;
        const uint32_t off_a = static_cast<uint32_t>(sw64(ar, ac));
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, ahi_base + off_a);
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const int brow = warp_n * (NR * 8) + r * 8 + 2 * tig;
            const uint2 raw = *reinterpret_cast<const uint2*>(bd_st + brow * 2);
            const __half2 h0 = *reinterpret_cast<const __half2*>(&raw.x);
            const __half2 h1 = *reinterpret_cast<const __half2*>(&raw.y);
            const float bdx = (s == 0) ? __low2float(h0) : __high2float(h0);
            const float bdy = (s == 0) ? __low2float(h1) : __high2float(h1);
            int ih0, ih1, ih2, ih3;
            mma_s8_k32_zero(ih0, ih1, ih2, ih3, a0, a1, a2, a3, b0[r], b1[r]);
            sub_acc[mt][r][0] = fmaf(bdx, __int2float_rn(ih0 << 8), sub_acc[mt][r][0]);
            sub_acc[mt][r][1] = fmaf(bdy, __int2float_rn(ih1 << 8), sub_acc[mt][r][1]);
            sub_acc[mt][r][2] = fmaf(bdx, __int2float_rn(ih2 << 8), sub_acc[mt][r][2]);
            sub_acc[mt][r][3] = fmaf(bdy, __int2float_rn(ih3 << 8), sub_acc[mt][r][3]);
        }
        ldmatrix_x4(a0, a1, a2, a3, alo_base + off_a);
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const int brow = warp_n * (NR * 8) + r * 8 + 2 * tig;
            const uint2 raw = *reinterpret_cast<const uint2*>(bd_st + brow * 2);
            const __half2 h0 = *reinterpret_cast<const __half2*>(&raw.x);
            const __half2 h1 = *reinterpret_cast<const __half2*>(&raw.y);
            const float bdx = (s == 0) ? __low2float(h0) : __high2float(h0);
            const float bdy = (s == 0) ? __low2float(h1) : __high2float(h1);
            int il0, il1, il2, il3;
            mma_s8_k32_zero(il0, il1, il2, il3, a0, a1, a2, a3, b0[r], b1[r]);
            sub_acc[mt][r][0] = fmaf(bdx, __int2float_rn(il0), sub_acc[mt][r][0]);
            sub_acc[mt][r][1] = fmaf(bdy, __int2float_rn(il1), sub_acc[mt][r][1]);
            sub_acc[mt][r][2] = fmaf(bdx, __int2float_rn(il2), sub_acc[mt][r][2]);
            sub_acc[mt][r][3] = fmaf(bdy, __int2float_rn(il3), sub_acc[mt][r][3]);
        }
    }
}

template <int BM, int BN>
constexpr size_t q8_imma_smem_bytes() {
    return 2u * (static_cast<size_t>(BM) * kBK * 2u +
                 static_cast<size_t>(BN) * kBK +
                 static_cast<size_t>(BN) * sizeof(__half2));
}

static_assert(q8_imma_smem_bytes<64, 64>() == 25088u, "64x64 Q8 2-pass IMMA SMEM = 24.5 KiB (3 CTAs/SM)");
static_assert(q8_imma_smem_bytes<128, 64>() == 41472u, "128x64 Q8 2-pass IMMA SMEM = 40.5 KiB (2 CTAs/SM)");

template <int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS, bool IS_SOA, bool K_DIV64>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32, MIN_BLOCKS)
k_q8_imma_2pass_multi(const Q8MultiArgs p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kThreads = WARPS_M * WARPS_N * 32;
    constexpr int MT = BM / (WARPS_M * 16);
    constexpr int NR = BN / (WARPS_N * 8);
    static_assert(MT * WARPS_M * 16 == BM && NR * WARPS_N * 8 == BN && (NR % 2 == 0), "tile warp geometry");

    extern __shared__ __align__(128) uint8_t pf_imma_smem[];
    constexpr size_t kAStage = static_cast<size_t>(BM) * kBK;
    constexpr size_t kBStage = static_cast<size_t>(BN) * kBK;
    constexpr size_t kBdStage = static_cast<size_t>(BN);

    uint8_t* s_ahi = pf_imma_smem;
    uint8_t* s_alo = s_ahi + 2u * kAStage;
    uint8_t* s_bq = s_alo + 2u * kAStage;
    __half2* s_bd = reinterpret_cast<__half2*>(s_bq + 2u * kBStage);

    // 2D L2-friendly CTA swizzle across combined N-tiles
    const int n_tiles = p.nt_end[p.num_segs - 1];
    const int t_tiles = (p.C + BM - 1) / BM;
    constexpr int kG = 8;
    const int gsz = kG * t_tiles;
    const int grp = static_cast<int>(blockIdx.x) / gsz;
    const int rem = static_cast<int>(blockIdx.x) - grp * gsz;
    const int rg = ((grp + 1) * kG <= n_tiles) ? kG : (n_tiles - grp * kG);
    const int nt_global = grp * kG + rem % rg;
    const int tt = rem / rg;

    int seg = 0;
    int nt_base = 0;
    if (p.num_segs > 1 && nt_global >= p.nt_end[0]) {
        seg = 1;
        nt_base = p.nt_end[0];
        if (p.num_segs > 2 && nt_global >= p.nt_end[1]) {
            seg = 2;
            nt_base = p.nt_end[1];
        }
    }
    const int nt = nt_global - nt_base;
    const int rows = p.rows[seg];
    const int ldo = p.ldo[seg];
    float* const out = p.out[seg];
    const void* const w_ptr = p.w_ptr[seg];
    const uint16_t* const w_d = p.w_d[seg];

    const int n0 = nt * BN;
    const int t0 = tt * BM;
    const int cols = p.cols;
    const int C = p.C;
    const int nb32 = cols >> 5;
    const int nb256 = (cols + 255) >> 8;
    const int nkt = (cols + kBK - 1) >> 6;
    const size_t aos_row_bytes = static_cast<size_t>(nb32) * 34u;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp / WARPS_N;
    const int warp_n = warp % WARPS_N;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int b_row = (lane & 7) + ((lane >> 4) << 3);
    const int b_col = ((lane >> 3) & 1) * 16;

    auto load_stage = [&](int st, int kt) {
        const int k0 = kt * kBK;
        const int k0_blk = kt * 2;
        const bool has_s1 = K_DIV64 || (k0 + 32 < cols);
        uint8_t* ahi_st = s_ahi + st * kAStage;
        uint8_t* alo_st = s_alo + st * kAStage;
        uint8_t* bq_st = s_bq + st * kBStage;
        __half2* bd_st = s_bd + st * kBdStage;

        constexpr int kAChunks = BM * 4;
#pragma unroll
        for (int i = tid; i < kAChunks; i += kThreads) {
            const int r = i >> 2;
            const int c16 = i & 3;
            if (K_DIV64 || c16 < 2 || has_s1) {
                const int tr = (t0 + r < C) ? (t0 + r) : (C - 1);
                const size_t goff = static_cast<size_t>(tr) * cols + k0 + c16 * 16;
                const int soff = sw64(r, c16 * 16);
                cp_async16_cg(ahi_st + soff, p.a_hi + goff);
                cp_async16_cg(alo_st + soff, p.a_lo + goff);
            }
        }
        if constexpr (IS_SOA) {
            const int8_t* const w_q = static_cast<const int8_t*>(w_ptr);
            constexpr int kBChunks = BN * 4;
#pragma unroll
            for (int i = tid; i < kBChunks; i += kThreads) {
                const int r = i >> 2;
                const int c16 = i & 3;
                if (K_DIV64 || c16 < 2 || has_s1) {
                    const int gr = (n0 + r < rows) ? (n0 + r) : (rows - 1);
                    const size_t goff = static_cast<size_t>(gr) * cols + k0 + c16 * 16;
                    const int soff = sw64(r, c16 * 16);
                    cp_async16_cg(bq_st + soff, w_q + goff);
                }
            }
            if (tid < BN) {
                const int gr = (n0 + tid < rows) ? (n0 + tid) : (rows - 1);
                const size_t boff = static_cast<size_t>(gr) * nb32 + k0_blk;
                if constexpr (K_DIV64) {
                    cp_async4_ca(bd_st + tid, w_d + boff);
                } else {
                    const uint16_t d0 = __ldg(w_d + boff);
                    const uint16_t d1 = has_s1 ? __ldg(w_d + boff + 1) : 0u;
                    const uint32_t pk = static_cast<uint32_t>(d0) | (static_cast<uint32_t>(d1) << 16);
                    bd_st[tid] = *reinterpret_cast<const __half2*>(&pk);
                }
            }
        } else {
            // AOS Q8_0 (34 B/block): 256 threads load 64 rows x 4 chunks of 16B = 256 chunks (1 chunk/thread!)
            const uint8_t* const wb = static_cast<const uint8_t*>(w_ptr);
            const int r = tid >> 2;
            const int c16 = tid & 3;
            const int s = c16 >> 1;
            const int half = c16 & 1;
            if (K_DIV64 || s == 0 || has_s1) {
                const int gr = (n0 + r < rows) ? (n0 + r) : (rows - 1);
                const uint8_t* bp = wb + static_cast<size_t>(gr) * aos_row_bytes + static_cast<size_t>(k0_blk + s) * 34u;
                const uint8_t* qs = bp + 2 + half * 16;
                uint32_t* dst = reinterpret_cast<uint32_t*>(bq_st + sw64(r, c16 * 16));
                dst[0] = ld32_b2_g(qs + 0);
                dst[1] = ld32_b2_g(qs + 4);
                dst[2] = ld32_b2_g(qs + 8);
                dst[3] = ld32_b2_g(qs + 12);
                if (c16 == 0) {
                    const uint16_t d0 = static_cast<uint16_t>(ld16_g(bp));
                    const uint16_t d1 = has_s1 ? static_cast<uint16_t>(ld16_g(bp + 34)) : 0u;
                    const uint32_t pk = static_cast<uint32_t>(d0) | (static_cast<uint32_t>(d1) << 16);
                    bd_st[r] = *reinterpret_cast<const __half2*>(&pk);
                }
            }
        }
    };

    float acc[MT][NR][4];
    float sub_acc[MT][NR][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            acc[mt][r][0] = acc[mt][r][1] = acc[mt][r][2] = acc[mt][r][3] = 0.0f;
            sub_acc[mt][r][0] = sub_acc[mt][r][1] = sub_acc[mt][r][2] = sub_acc[mt][r][3] = 0.0f;
        }

    load_stage(0, 0);
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    for (int kt = 0; kt < nkt; ++kt) {
        const int st = kt & 1;
        const bool has_next = (kt + 1 < nkt);
        if (has_next) {
            load_stage(st ^ 1, kt + 1);
            cp_commit();
        }

        const uint32_t ahi_addr = smem_addr(s_ahi + st * kAStage);
        const uint32_t alo_addr = smem_addr(s_alo + st * kAStage);
        const uint32_t bq_addr = smem_addr(s_bq + st * kBStage);
        const __half* bd_st = reinterpret_cast<const __half*>(s_bd + st * kBdStage);
        const int nsub = (K_DIV64 || (kt * kBK + 32 < cols)) ? 2 : 1;

#pragma unroll 1
        for (int s = 0; s < nsub; ++s) {
            q8_sub_step<MT, NR>(s, ahi_addr, alo_addr, bq_addr, bd_st,
                                warp_m, warp_n, tig, a_row, a_col, b_row, b_col, sub_acc);
        }

        if (((kt & 3) == 3) || !has_next) {
            const int g = kt >> 2;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int ta = t0 + warp_m * (MT * 16) + mt * 16 + group;
                const int tb = ta + 8;
                const float ad0 = __ldg(p.a_d + static_cast<size_t>(ta < C ? ta : (C - 1)) * nb256 + g) * kInv256;
                const float ad1 = __ldg(p.a_d + static_cast<size_t>(tb < C ? tb : (C - 1)) * nb256 + g) * kInv256;
#pragma unroll
                for (int r = 0; r < NR; ++r) {
                    acc[mt][r][0] = fmaf(ad0, sub_acc[mt][r][0], acc[mt][r][0]);
                    acc[mt][r][1] = fmaf(ad0, sub_acc[mt][r][1], acc[mt][r][1]);
                    acc[mt][r][2] = fmaf(ad1, sub_acc[mt][r][2], acc[mt][r][2]);
                    acc[mt][r][3] = fmaf(ad1, sub_acc[mt][r][3], acc[mt][r][3]);
                    sub_acc[mt][r][0] = sub_acc[mt][r][1] = sub_acc[mt][r][2] = sub_acc[mt][r][3] = 0.0f;
                }
            }
        }

        if (has_next) {
            cp_wait<0>();
            __syncthreads();
        }
    }

    const bool aligned_row = ((ldo & 1) == 0) && ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int ta = t0 + warp_m * (MT * 16) + mt * 16 + group;
        const int tb = ta + 8;
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const int col = n0 + warp_n * (NR * 8) + r * 8 + 2 * tig;
            if (col >= rows) continue;
            const bool has_next_col = (col + 1 < rows);
            const bool use_f2 = aligned_row && has_next_col;
            if (ta < C) {
                float* dst = out + static_cast<size_t>(ta) * ldo + col;
                if (use_f2) *reinterpret_cast<float2*>(dst) = make_float2(acc[mt][r][0], acc[mt][r][1]);
                else { dst[0] = acc[mt][r][0]; if (has_next_col) dst[1] = acc[mt][r][1]; }
            }
            if (tb < C) {
                float* dst = out + static_cast<size_t>(tb) * ldo + col;
                if (use_f2) *reinterpret_cast<float2*>(dst) = make_float2(acc[mt][r][2], acc[mt][r][3]);
                else { dst[0] = acc[mt][r][2]; if (has_next_col) dst[1] = acc[mt][r][3]; }
            }
        }
    }
#else
    (void) p;
#endif
}

template <bool IS_SOA, bool K_DIV64>
inline void launch_q8_imma_multi_k(const Q8MultiArgs& p, cudaStream_t s) {
    const int n_tiles = p.nt_end[p.num_segs - 1];
    if constexpr (IS_SOA) {
        if (p.C >= 128 && n_tiles >= 4) {
            constexpr size_t kSm = q8_imma_smem_bytes<128, 64>();
            const int grid = n_tiles * ((p.C + 127) / 128);
            k_q8_imma_2pass_multi<128, 64, 4, 2, 2, true, K_DIV64><<<grid, 256, kSm, s>>>(p);
            return;
        }
    }
    constexpr size_t kSm = q8_imma_smem_bytes<64, 64>();
    const int grid = n_tiles * ((p.C + 63) / 64);
    k_q8_imma_2pass_multi<64, 64, 2, 4, 3, IS_SOA, K_DIV64><<<grid, 256, kSm, s>>>(p);
}

template <bool IS_SOA>
inline void launch_q8_imma_multi(const Q8MultiArgs& p, cudaStream_t s) {
    if (p.C <= 0 || p.cols <= 0 || p.num_segs <= 0) return;
    if ((p.cols & 63) == 0) launch_q8_imma_multi_k<IS_SOA, true>(p, s);
    else launch_q8_imma_multi_k<IS_SOA, false>(p, s);
}

// ========================================================================================================
// 2. Superblock-256 K-Quant & IQ4_XS 2-Pass IMMA Multi-Segment Dense GEMM (Q4_K=12, Q5_K=13, Q6_K=14, IQ4_XS=23)
// ========================================================================================================

struct KqMultiArgs {
    const void* w_ptr[3];
    float* out[3];
    int rows[3];
    int ldo[3];
    int nt_end[3];
    const int8_t* a_hi;
    const int8_t* a_lo;
    const float* a_d;
    const int32_t* a_s;   // nullptr for Q6_K / IQ4_XS
    int C, cols, num_segs;
};

template <int TYPE>
__host__ __device__ constexpr bool kq_has_min() { return TYPE == 12 || TYPE == 13; }

template <int TYPE>
__host__ __device__ constexpr size_t kq_block_bytes() {
    return (TYPE == 12) ? 144u : (TYPE == 13) ? 176u : (TYPE == 14) ? 210u : 136u;
}

template <int TYPE, int BM, int BN>
__host__ __device__ constexpr size_t kq_imma_smem_bytes() {
    constexpr size_t kA = 2u * static_cast<size_t>(BM) * kBK * 2u;   // 2 stages of (ahi + alo)
    if constexpr (TYPE == 14) {
        // Q6_K: s_ql[BN][80] + s_qh[BN][48] + s_ad[BM] + s_dw[BN] + s_sc[16][BN]
        return kA + static_cast<size_t>(BN) * 80u + static_cast<size_t>(BN) * 48u +
               static_cast<size_t>(BM) * sizeof(float) + static_cast<size_t>(BN) * sizeof(float) +
               16u * static_cast<size_t>(BN);
    } else {
        // Q4_K / Q5_K / IQ4_XS: 2 stages of s_w[BN][48] + optional s_qh[BN][48] + s_ad[BM] + optional s_as[BM][12]
        // + s_dw[BN] + optional s_dmw[BN] + optional s_m_u2[BN] + s_sc[8][BN]
        return kA + 2u * static_cast<size_t>(BN) * 48u +
               ((TYPE == 13) ? (static_cast<size_t>(BN) * 48u) : 0u) +
               static_cast<size_t>(BM) * sizeof(float) +
               (kq_has_min<TYPE>() ? (static_cast<size_t>(BM) * static_cast<size_t>(kAsStride) * sizeof(int32_t)) : 0u) +
               static_cast<size_t>(BN) * sizeof(float) * (kq_has_min<TYPE>() ? 2u : 1u) +
               (kq_has_min<TYPE>() ? (static_cast<size_t>(BN) * sizeof(uint2)) : 0u) +
               8u * static_cast<size_t>(BN);
    }
}

static_assert(kq_imma_smem_bytes<12, 64, 64>() <= 49152u, "Q4_K 64x64 fits <= 48 KiB");
static_assert(kq_imma_smem_bytes<13, 64, 64>() <= 49152u, "Q5_K 64x64 fits <= 48 KiB");
static_assert(kq_imma_smem_bytes<14, 64, 64>() <= 49152u, "Q6_K 64x64 fits <= 48 KiB");
static_assert(kq_imma_smem_bytes<23, 64, 64>() <= 49152u, "IQ4_XS 64x64 fits <= 48 KiB");
static_assert(kq_imma_smem_bytes<12, 128, 64>() <= 49152u, "Q4_K 128x64 fits <= 48 KiB");
static_assert(kq_imma_smem_bytes<14, 128, 64>() <= 49152u, "Q6_K 128x64 fits <= 48 KiB");
static_assert(kq_imma_smem_bytes<23, 128, 64>() <= 49152u, "IQ4_XS 128x64 fits <= 48 KiB");

template <int TYPE, int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32, MIN_BLOCKS)
k_kq_imma_2pass_multi(const KqMultiArgs p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kThreads = WARPS_M * WARPS_N * 32;
    constexpr int MT = BM / (WARPS_M * 16);
    constexpr int NR = BN / (WARPS_N * 8);
    constexpr bool kHasMin = kq_has_min<TYPE>();
    constexpr size_t kSbBytes = kq_block_bytes<TYPE>();
    static_assert(MT * WARPS_M * 16 == BM && NR * WARPS_N * 8 == BN && BN == 64 && kThreads == 256, "geometry");

    extern __shared__ __align__(128) uint8_t kq_smem[];
    constexpr size_t kAStage = static_cast<size_t>(BM) * kBK;
    uint8_t* s_ahi = kq_smem;
    uint8_t* s_alo = s_ahi + 2u * kAStage;

    // 2D L2-friendly CTA swizzle across combined N-tiles
    const int n_tiles = p.nt_end[p.num_segs - 1];
    const int t_tiles = (p.C + BM - 1) / BM;
    constexpr int kG = 8;
    const int gsz = kG * t_tiles;
    const int grp = static_cast<int>(blockIdx.x) / gsz;
    const int rem = static_cast<int>(blockIdx.x) - grp * gsz;
    const int rg = ((grp + 1) * kG <= n_tiles) ? kG : (n_tiles - grp * kG);
    const int nt_global = grp * kG + rem % rg;
    const int tt = rem / rg;

    int seg = 0;
    int nt_base = 0;
    if (p.num_segs > 1 && nt_global >= p.nt_end[0]) {
        seg = 1;
        nt_base = p.nt_end[0];
        if (p.num_segs > 2 && nt_global >= p.nt_end[1]) {
            seg = 2;
            nt_base = p.nt_end[1];
        }
    }
    const int nt = nt_global - nt_base;
    const int rows = p.rows[seg];
    const int ldo = p.ldo[seg];
    float* const out = p.out[seg];
    const uint8_t* const wb = static_cast<const uint8_t*>(p.w_ptr[seg]);

    const int n0 = nt * BN;
    const int t0 = tt * BM;
    const int cols = p.cols;
    const int C = p.C;
    const int nb256 = cols >> 8;
    const int nb32 = cols >> 5;
    const size_t row_bytes = static_cast<size_t>(nb256) * kSbBytes;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp / WARPS_N;
    const int warp_n = warp % WARPS_N;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;

    auto row_clamped = [&](int r) -> int {
        const int gr = n0 + r;
        return (gr < rows) ? gr : (rows - 1);
    };

    auto load_a = [&](int st, int k0) {
        uint8_t* ahi_st = s_ahi + st * kAStage;
        uint8_t* alo_st = s_alo + st * kAStage;
        constexpr int kAChunks = BM * 4;
#pragma unroll
        for (int i = tid; i < kAChunks; i += kThreads) {
            const int r = i >> 2;
            const int c16 = i & 3;
            const int tr = (t0 + r < C) ? (t0 + r) : (C - 1);
            const size_t goff = static_cast<size_t>(tr) * cols + k0 + c16 * 16;
            const int soff = sw64(r, c16 * 16);
            cp_async16_cg(ahi_st + soff, p.a_hi + goff);
            cp_async16_cg(alo_st + soff, p.a_lo + goff);
        }
    };

    float acc[MT][NR][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int r = 0; r < NR; ++r)
            acc[mt][r][0] = acc[mt][r][1] = acc[mt][r][2] = acc[mt][r][3] = 0.0f;

    if constexpr (TYPE == 14) {
        // Q6_K: 16 sub-blocks of 16 elements per 256 cols, pure int32 IMAD via sm_80+ ldmatrix.x2 + mma.m16n8k16!
        uint8_t* p_cur = s_alo + 2u * kAStage;
        uint8_t* s_ql = p_cur;
        p_cur += static_cast<size_t>(BN) * 80u;
        uint8_t* s_qh = p_cur;
        p_cur += static_cast<size_t>(BN) * 48u;
        float* s_ad = reinterpret_cast<float*>(p_cur);
        p_cur += static_cast<size_t>(BM) * sizeof(float);
        float* s_dw = reinterpret_cast<float*>(p_cur);
        p_cur += static_cast<size_t>(BN) * sizeof(float);
        int8_t* s_sc = reinterpret_cast<int8_t*>(p_cur);

        for (int sb_idx = 0; sb_idx < nb256; ++sb_idx) {
            const int k_sb = sb_idx << 8;
            const size_t sb_off = static_cast<size_t>(sb_idx) * 210u;

            // Load s_ad[BM] + weight d & 16 int8 scales concurrently
            if (tid < BM) {
                const int tr = (t0 + tid < C) ? (t0 + tid) : (C - 1);
                s_ad[tid] = __ldg(p.a_d + static_cast<size_t>(tr) * nb256 + sb_idx);
            }
            if (tid >= 128 && tid < 192) {
                const int r = tid - 128;
                const uint8_t* b = wb + static_cast<size_t>(row_clamped(r)) * row_bytes + sb_off;
                s_dw[r] = __half2float(__ushort_as_half(static_cast<uint16_t>(ld16_g(b + 208))));
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t sc4 = ld32_b2_g(b + 192 + 4 * i);
                    s_sc[(4 * i + 0) * BN + r] = static_cast<int8_t>(sc4 & 0xFFu);
                    s_sc[(4 * i + 1) * BN + r] = static_cast<int8_t>((sc4 >> 8) & 0xFFu);
                    s_sc[(4 * i + 2) * BN + r] = static_cast<int8_t>((sc4 >> 16) & 0xFFu);
                    s_sc[(4 * i + 3) * BN + r] = static_cast<int8_t>(sc4 >> 24);
                }
            }

            float sb_acc[MT][NR][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int r = 0; r < NR; ++r) {
                    sb_acc[mt][r][0] = sb_acc[mt][r][1] = sb_acc[mt][r][2] = sb_acc[mt][r][3] = 0.0f;
                }

            // Two 128-element halves per 256-col superblock
            for (int half = 0; half < 2; ++half) {
                // Load ql[64B] + qh[32B] for all 64 rows (256 threads = 4 threads/row -> 16B ql + 8B qh each!)
                {
                    const int r = tid >> 2;
                    const int c = tid & 3;
                    const uint8_t* b = wb + static_cast<size_t>(row_clamped(r)) * row_bytes + sb_off;
                    const uint8_t* ql_p = b + half * 64 + c * 16;
                    uint32_t* ql_dst = reinterpret_cast<uint32_t*>(s_ql + r * 80 + c * 16);
                    ql_dst[0] = ld32_b2_g(ql_p + 0);
                    ql_dst[1] = ld32_b2_g(ql_p + 4);
                    ql_dst[2] = ld32_b2_g(ql_p + 8);
                    ql_dst[3] = ld32_b2_g(ql_p + 12);
                    const uint8_t* qh_p = b + 128 + half * 32 + c * 8;
                    uint32_t* qh_dst = reinterpret_cast<uint32_t*>(s_qh + r * 48 + c * 8);
                    qh_dst[0] = ld32_b2_g(qh_p + 0);
                    qh_dst[1] = ld32_b2_g(qh_p + 4);
                }
                load_a(0, k_sb + half * 128);
                cp_commit();
                cp_wait<0>();
                __syncthreads();

                // 2 stages of 64 cols (j_in_half = 0, 1)
                for (int jh = 0; jh < 2; ++jh) {
                    const int st = jh;
                    if (jh == 0) {
                        load_a(1, k_sb + half * 128 + 64);
                        cp_commit();
                    }
                    const uint32_t ahi_addr = smem_addr(s_ahi + st * kAStage);
                    const uint32_t alo_addr = smem_addr(s_alo + st * kAStage);

#pragma unroll 1
                    for (int s = 0; s < 2; ++s) {
                        const int q = jh * 2 + s;          // 0..3 within this 128-col half
                        const int sh4 = (q & 2) << 1;      // 0 or 4
                        const int sh2 = 2 * q;             // 0, 2, 4, 6
#pragma unroll 1
                        for (int h16 = 0; h16 < 2; ++h16) {
                            const int s16_idx = half * 8 + q * 2 + h16;
                            const int8_t* sc_row = s_sc + s16_idx * BN;
                            uint32_t b0[NR];
#pragma unroll
                            for (int r = 0; r < NR; ++r) {
                                const int wrow = warp_n * (NR * 8) + r * 8 + group;
                                const uint32_t wl = *reinterpret_cast<const uint32_t*>(s_ql + wrow * 80 + 32 * (q & 1) + 16 * h16 + 4 * tig);
                                const uint32_t wh = *reinterpret_cast<const uint32_t*>(s_qh + wrow * 48 + 16 * h16 + 4 * tig);
                                const uint32_t lo = (wl >> sh4) & 0x0F0F0F0Fu;
                                const uint32_t hi = ((wh >> sh2) & 0x03030303u) << 4;
                                b0[r] = __vsub4(lo | hi, 0x20202020u);
                            }
#pragma unroll
                            for (int mt = 0; mt < MT; ++mt) {
                                const int ar = warp_m * (MT * 16) + mt * 16 + a_row;
                                const uint32_t off_a = static_cast<uint32_t>(sw64(ar, s * 32 + h16 * 16));
                                uint32_t a0, a1;
                                ldmatrix_x2(a0, a1, ahi_addr + off_a);
#pragma unroll
                                for (int r = 0; r < NR; ++r) {
                                    const uint16_t pair = *reinterpret_cast<const uint16_t*>(sc_row + warp_n * (NR * 8) + r * 8 + 2 * tig);
                                    const float scx = static_cast<float>(static_cast<int8_t>(pair & 0xFFu));
                                    const float scy = static_cast<float>(static_cast<int8_t>(pair >> 8));
                                    int ih0, ih1, ih2, ih3;
                                    mma_s8_k16_zero(ih0, ih1, ih2, ih3, a0, a1, b0[r]);
                                    sb_acc[mt][r][0] = fmaf(scx, __int2float_rn(ih0 << 8), sb_acc[mt][r][0]);
                                    sb_acc[mt][r][1] = fmaf(scy, __int2float_rn(ih1 << 8), sb_acc[mt][r][1]);
                                    sb_acc[mt][r][2] = fmaf(scx, __int2float_rn(ih2 << 8), sb_acc[mt][r][2]);
                                    sb_acc[mt][r][3] = fmaf(scy, __int2float_rn(ih3 << 8), sb_acc[mt][r][3]);
                                }
                                ldmatrix_x2(a0, a1, alo_addr + off_a);
#pragma unroll
                                for (int r = 0; r < NR; ++r) {
                                    const uint16_t pair = *reinterpret_cast<const uint16_t*>(sc_row + warp_n * (NR * 8) + r * 8 + 2 * tig);
                                    const float scx = static_cast<float>(static_cast<int8_t>(pair & 0xFFu));
                                    const float scy = static_cast<float>(static_cast<int8_t>(pair >> 8));
                                    int il0, il1, il2, il3;
                                    mma_s8_k16_zero(il0, il1, il2, il3, a0, a1, b0[r]);
                                    sb_acc[mt][r][0] = fmaf(scx, __int2float_rn(il0), sb_acc[mt][r][0]);
                                    sb_acc[mt][r][1] = fmaf(scy, __int2float_rn(il1), sb_acc[mt][r][1]);
                                    sb_acc[mt][r][2] = fmaf(scx, __int2float_rn(il2), sb_acc[mt][r][2]);
                                    sb_acc[mt][r][3] = fmaf(scy, __int2float_rn(il3), sb_acc[mt][r][3]);
                                }
                            }
                        }
                    }
                    if (jh == 0) {
                        cp_wait<0>();
                        __syncthreads();
                    }
                }
                if (half == 0) __syncthreads();
            }

            // Single FP32 flush ONCE per 256 cols!
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int m0 = warp_m * (MT * 16) + mt * 16;
                const float ad0 = s_ad[m0 + group] * kInv256;
                const float ad1 = s_ad[m0 + group + 8] * kInv256;
#pragma unroll
                for (int r = 0; r < NR; ++r) {
                    const float2 d2 = *reinterpret_cast<const float2*>(s_dw + warp_n * (NR * 8) + r * 8 + 2 * tig);
                    acc[mt][r][0] = fmaf(ad0 * d2.x, sb_acc[mt][r][0], acc[mt][r][0]);
                    acc[mt][r][1] = fmaf(ad0 * d2.y, sb_acc[mt][r][1], acc[mt][r][1]);
                    acc[mt][r][2] = fmaf(ad1 * d2.x, sb_acc[mt][r][2], acc[mt][r][2]);
                    acc[mt][r][3] = fmaf(ad1 * d2.y, sb_acc[mt][r][3], acc[mt][r][3]);
                }
            }
            if (sb_idx + 1 < nb256) __syncthreads();
        }
    } else {
        // Q4_K (12), Q5_K (13), IQ4_XS (23): 8 sub-blocks of 32 elements per 256 cols, pure int32 IMAD!
        constexpr size_t kWStage = static_cast<size_t>(BN) * 48u;
        uint8_t* p_cur = s_alo + 2u * kAStage;
        uint8_t* s_w = p_cur;
        p_cur += 2u * kWStage;
        uint8_t* s_qh = (TYPE == 13) ? p_cur : nullptr;
        if constexpr (TYPE == 13) p_cur += static_cast<size_t>(BN) * 48u;
        float* s_ad = reinterpret_cast<float*>(p_cur);
        p_cur += static_cast<size_t>(BM) * sizeof(float);
        int32_t* s_as256 = kHasMin ? reinterpret_cast<int32_t*>(p_cur) : nullptr;
        if constexpr (kHasMin) p_cur += static_cast<size_t>(BM) * static_cast<size_t>(kAsStride) * sizeof(int32_t);
        float* s_dw = reinterpret_cast<float*>(p_cur);
        p_cur += static_cast<size_t>(BN) * sizeof(float);
        float* s_dmw = kHasMin ? reinterpret_cast<float*>(p_cur) : nullptr;
        if constexpr (kHasMin) p_cur += static_cast<size_t>(BN) * sizeof(float);
        uint2* s_m_u2 = kHasMin ? reinterpret_cast<uint2*>(p_cur) : nullptr;
        if constexpr (kHasMin) p_cur += static_cast<size_t>(BN) * sizeof(uint2);
        int8_t* s_sc = reinterpret_cast<int8_t*>(p_cur);

        auto load_qs = [&](int st, int sb_idx, int j) {
            uint8_t* qs_st = s_w + st * kWStage;
            if constexpr (TYPE == 12 || TYPE == 13) {
                constexpr int kQsOff = (TYPE == 12) ? 16 : 48;
                const size_t sb_off = static_cast<size_t>(sb_idx) * kSbBytes + static_cast<size_t>(kQsOff + 32 * j);
                if (tid < 128) {
                    const int r = tid >> 1;
                    const int c = tid & 1;
                    const uint8_t* src = wb + static_cast<size_t>(row_clamped(r)) * row_bytes + sb_off + c * 16;
                    cp_async16_cg(qs_st + r * 48 + c * 16, src);
                }
            } else {
                // IQ4_XS (136 B, 8-byte aligned)
                const size_t sb_off = static_cast<size_t>(sb_idx) * 136u + static_cast<size_t>(8 + 32 * j);
                const int r = tid >> 2;
                const int c = tid & 3;
                const uint8_t* src = wb + static_cast<size_t>(row_clamped(r)) * row_bytes + sb_off + c * 8;
                cp_async8_ca(qs_st + r * 48 + c * 8, src);
            }
        };

        for (int sb_idx = 0; sb_idx < nb256; ++sb_idx) {
            const int k_sb = sb_idx << 8;
            const size_t sb_off = static_cast<size_t>(sb_idx) * kSbBytes;

            // Load per-256 activation scales + block sums + weight headers concurrently!
            if (tid < BM) {
                const int tr = (t0 + tid < C) ? (t0 + tid) : (C - 1);
                s_ad[tid] = __ldg(p.a_d + static_cast<size_t>(tr) * nb256 + sb_idx);
            }
            if constexpr (kHasMin) {
                constexpr int kAsChunks = BM * 2;
#pragma unroll
                for (int i = tid; i < kAsChunks; i += kThreads) {
                    const int r = i >> 1;
                    const int c = i & 1;
                    const int tr = (t0 + r < C) ? (t0 + r) : (C - 1);
                    cp_async16_cg(s_as256 + r * kAsStride + c * 4, p.a_s + static_cast<size_t>(tr) * nb32 + sb_idx * 8 + c * 4);
                }
            }
            if constexpr (TYPE == 12 || TYPE == 13) {
                if (tid < BN) {
                    const uint8_t* b = wb + static_cast<size_t>(row_clamped(tid)) * row_bytes + sb_off;
                    const uint4 hd = *reinterpret_cast<const uint4*>(b);
                    s_dw[tid] = __half2float(__ushort_as_half(static_cast<uint16_t>(hd.x & 0xFFFFu)));
                    s_dmw[tid] = -__half2float(__ushort_as_half(static_cast<uint16_t>(hd.x >> 16)));
                    uint32_t m_lo = 0u, m_hi = 0u;
#pragma unroll
                    for (int sb = 0; sb < 8; ++sb) {
                        int sc, mn;
                        scale_min_k4(sb, hd, sc, mn);
                        s_sc[sb * BN + tid] = static_cast<int8_t>(sc);
                        if (sb < 4) m_lo |= static_cast<uint32_t>(mn & 0xFF) << (sb * 8);
                        else m_hi |= static_cast<uint32_t>(mn & 0xFF) << ((sb - 4) * 8);
                    }
                    s_m_u2[tid] = make_uint2(m_lo, m_hi);
                }
                if constexpr (TYPE == 13) {
                    if (tid >= 128) {
                        const int idx = tid - 128;
                        const int r = idx >> 1;
                        const int c = idx & 1;
                        const uint8_t* b = wb + static_cast<size_t>(row_clamped(r)) * row_bytes + sb_off;
                        cp_async16_cg(s_qh + r * 48 + c * 16, b + 16 + c * 16);
                    }
                }
            } else {
                // IQ4_XS
                if (tid < BN) {
                    const uint8_t* b = wb + static_cast<size_t>(row_clamped(tid)) * row_bytes + sb_off;
                    const uint32_t hd0 = ld32_b2_g(b);
                    const uint32_t hd1 = ld32_b2_g(b + 4);
                    s_dw[tid] = __half2float(__ushort_as_half(static_cast<uint16_t>(hd0 & 0xFFFFu)));
                    const uint32_t sh = hd0 >> 16;
#pragma unroll
                    for (int ib = 0; ib < 8; ++ib) {
                        const uint32_t sl = (hd1 >> (8 * (ib >> 1))) & 0xFFu;
                        const int ls = static_cast<int>(((sl >> (4 * (ib & 1))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4));
                        s_sc[ib * BN + tid] = static_cast<int8_t>(ls - 32);
                    }
                }
            }

            float sb_acc[MT][NR][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int r = 0; r < NR; ++r) {
                    sb_acc[mt][r][0] = sb_acc[mt][r][1] = sb_acc[mt][r][2] = sb_acc[mt][r][3] = 0.0f;
                }

            load_a(0, k_sb);
            load_qs(0, sb_idx, 0);
            cp_commit();
            cp_wait<0>();
            __syncthreads();

#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const int st = j & 1;
                if (j + 1 < 4) {
                    load_a(st ^ 1, k_sb + (j + 1) * 64);
                    load_qs(st ^ 1, sb_idx, j + 1);
                    cp_commit();
                }

                const uint32_t ahi_addr = smem_addr(s_ahi + st * kAStage);
                const uint32_t alo_addr = smem_addr(s_alo + st * kAStage);
                const uint8_t* w_st = s_w + st * kWStage;

#pragma unroll 1
                for (int s = 0; s < 2; ++s) {
                    const int sb_in = 2 * j + s;
                    const int8_t* sc_row = s_sc + sb_in * BN;
                    uint32_t b0[NR], b1[NR];
#pragma unroll
                    for (int r = 0; r < NR; ++r) {
                        const int wrow = warp_n * (NR * 8) + r * 8 + group;
                        const uint8_t* blk = w_st + wrow * 48;
                        if constexpr (TYPE == 12) {
                            const uint32_t raw0 = *reinterpret_cast<const uint32_t*>(blk + 4 * tig);
                            const uint32_t raw1 = *reinterpret_cast<const uint32_t*>(blk + 16 + 4 * tig);
                            const int sh = s * 4;
                            b0[r] = (raw0 >> sh) & 0x0F0F0F0Fu;
                            b1[r] = (raw1 >> sh) & 0x0F0F0F0Fu;
                        } else if constexpr (TYPE == 13) {
                            const uint8_t* qhp = s_qh + wrow * 48;
                            const uint32_t qh0 = *reinterpret_cast<const uint32_t*>(qhp + 4 * tig);
                            const uint32_t qh1 = *reinterpret_cast<const uint32_t*>(qhp + 16 + 4 * tig);
                            const uint32_t raw0 = *reinterpret_cast<const uint32_t*>(blk + 4 * tig);
                            const uint32_t raw1 = *reinterpret_cast<const uint32_t*>(blk + 16 + 4 * tig);
                            const int sh = s * 4;
                            b0[r] = ((raw0 >> sh) & 0x0F0F0F0Fu) | (((qh0 >> sb_in) & 0x01010101u) << 4);
                            b1[r] = ((raw1 >> sh) & 0x0F0F0F0Fu) | (((qh1 >> sb_in) & 0x01010101u) << 4);
                        } else {
                            const uint32_t raw = *reinterpret_cast<const uint32_t*>(blk + s * 16 + 4 * tig);
                            const uint2 lu = iq4nl_lut8(raw);
                            b0[r] = lu.x;
                            b1[r] = lu.y;
                        }
                    }
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        const int ar = warp_m * (MT * 16) + mt * 16 + a_row;
                        const uint32_t off_a = static_cast<uint32_t>(sw64(ar, s * 32 + a_col));
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, ahi_addr + off_a);
#pragma unroll
                        for (int r = 0; r < NR; ++r) {
                            const uint16_t pair = *reinterpret_cast<const uint16_t*>(sc_row + warp_n * (NR * 8) + r * 8 + 2 * tig);
                            const float scx = static_cast<float>(static_cast<int8_t>(pair & 0xFFu));
                            const float scy = static_cast<float>(static_cast<int8_t>(pair >> 8));
                            int ih0, ih1, ih2, ih3;
                            mma_s8_k32_zero(ih0, ih1, ih2, ih3, a0, a1, a2, a3, b0[r], b1[r]);
                            sb_acc[mt][r][0] = fmaf(scx, __int2float_rn(ih0 << 8), sb_acc[mt][r][0]);
                            sb_acc[mt][r][1] = fmaf(scy, __int2float_rn(ih1 << 8), sb_acc[mt][r][1]);
                            sb_acc[mt][r][2] = fmaf(scx, __int2float_rn(ih2 << 8), sb_acc[mt][r][2]);
                            sb_acc[mt][r][3] = fmaf(scy, __int2float_rn(ih3 << 8), sb_acc[mt][r][3]);
                        }
                        ldmatrix_x4(a0, a1, a2, a3, alo_addr + off_a);
#pragma unroll
                        for (int r = 0; r < NR; ++r) {
                            const uint16_t pair = *reinterpret_cast<const uint16_t*>(sc_row + warp_n * (NR * 8) + r * 8 + 2 * tig);
                            const float scx = static_cast<float>(static_cast<int8_t>(pair & 0xFFu));
                            const float scy = static_cast<float>(static_cast<int8_t>(pair >> 8));
                            int il0, il1, il2, il3;
                            mma_s8_k32_zero(il0, il1, il2, il3, a0, a1, a2, a3, b0[r], b1[r]);
                            sb_acc[mt][r][0] = fmaf(scx, __int2float_rn(il0), sb_acc[mt][r][0]);
                            sb_acc[mt][r][1] = fmaf(scy, __int2float_rn(il1), sb_acc[mt][r][1]);
                            sb_acc[mt][r][2] = fmaf(scx, __int2float_rn(il2), sb_acc[mt][r][2]);
                            sb_acc[mt][r][3] = fmaf(scy, __int2float_rn(il3), sb_acc[mt][r][3]);
                        }
                    }
                }

                if (j + 1 < 4) {
                    cp_wait<0>();
                    __syncthreads();
                }
            }

            // Single FP32 flush ONCE per 256 cols!
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int m0 = warp_m * (MT * 16) + mt * 16;
                const float ad0 = s_ad[m0 + group] * kInv256;
                const float ad1 = s_ad[m0 + group + 8] * kInv256;
                int4 s0a{}, s0b{}, s1a{}, s1b{};
                if constexpr (kHasMin) {
                    const int32_t* as0p = s_as256 + (m0 + group) * kAsStride;
                    const int32_t* as1p = s_as256 + (m0 + group + 8) * kAsStride;
                    s0a = *reinterpret_cast<const int4*>(as0p);
                    s0b = *reinterpret_cast<const int4*>(as0p + 4);
                    s1a = *reinterpret_cast<const int4*>(as1p);
                    s1b = *reinterpret_cast<const int4*>(as1p + 4);
                }
#pragma unroll
                for (int r = 0; r < NR; ++r) {
                    const int col_w = warp_n * (NR * 8) + r * 8 + 2 * tig;
                    const float2 d2 = *reinterpret_cast<const float2*>(s_dw + col_w);
                    float m0f = 0.0f, m1f = 0.0f, m2f = 0.0f, m3f = 0.0f;
                    if constexpr (kHasMin) {
                        const float2 dm2 = *reinterpret_cast<const float2*>(s_dmw + col_w);
                        const uint2 mx = s_m_u2[col_w];
                        const uint2 my = s_m_u2[col_w + 1];
                        auto dot_m = [](uint2 mv, int4 a, int4 b) -> int {
                            return static_cast<int>(mv.x & 0xFFu) * a.x +
                                   static_cast<int>((mv.x >> 8) & 0xFFu) * a.y +
                                   static_cast<int>((mv.x >> 16) & 0xFFu) * a.z +
                                   static_cast<int>(mv.x >> 24) * a.w +
                                   static_cast<int>(mv.y & 0xFFu) * b.x +
                                   static_cast<int>((mv.y >> 8) & 0xFFu) * b.y +
                                   static_cast<int>((mv.y >> 16) & 0xFFu) * b.z +
                                   static_cast<int>(mv.y >> 24) * b.w;
                        };
                        m0f = dm2.x * __int2float_rn(dot_m(mx, s0a, s0b));
                        m1f = dm2.y * __int2float_rn(dot_m(my, s0a, s0b));
                        m2f = dm2.x * __int2float_rn(dot_m(mx, s1a, s1b));
                        m3f = dm2.y * __int2float_rn(dot_m(my, s1a, s1b));
                    }
                    acc[mt][r][0] = fmaf(ad0, fmaf(d2.x, sb_acc[mt][r][0], m0f), acc[mt][r][0]);
                    acc[mt][r][1] = fmaf(ad0, fmaf(d2.y, sb_acc[mt][r][1], m1f), acc[mt][r][1]);
                    acc[mt][r][2] = fmaf(ad1, fmaf(d2.x, sb_acc[mt][r][2], m2f), acc[mt][r][2]);
                    acc[mt][r][3] = fmaf(ad1, fmaf(d2.y, sb_acc[mt][r][3], m3f), acc[mt][r][3]);
                }
            }
            if (sb_idx + 1 < nb256) __syncthreads();
        }
    }

    const bool aligned_row = ((ldo & 1) == 0) && ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int ta = t0 + warp_m * (MT * 16) + mt * 16 + group;
        const int tb = ta + 8;
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const int col = n0 + warp_n * (NR * 8) + r * 8 + 2 * tig;
            if (col >= rows) continue;
            const bool has_next_col = (col + 1 < rows);
            const bool use_f2 = aligned_row && has_next_col;
            if (ta < C) {
                float* dst = out + static_cast<size_t>(ta) * ldo + col;
                if (use_f2) *reinterpret_cast<float2*>(dst) = make_float2(acc[mt][r][0], acc[mt][r][1]);
                else { dst[0] = acc[mt][r][0]; if (has_next_col) dst[1] = acc[mt][r][1]; }
            }
            if (tb < C) {
                float* dst = out + static_cast<size_t>(tb) * ldo + col;
                if (use_f2) *reinterpret_cast<float2*>(dst) = make_float2(acc[mt][r][2], acc[mt][r][3]);
                else { dst[0] = acc[mt][r][2]; if (has_next_col) dst[1] = acc[mt][r][3]; }
            }
        }
    }
#else
    (void) p;
#endif
}

template <int TYPE>
inline bool setup_kq_128x64_optin() {
    static int cache[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        cudaGetLastError();
        return false;
    }
    if (cache[dev] != 0) return cache[dev] == 2;
    constexpr size_t kSm = kq_imma_smem_bytes<TYPE, 128, 64>();
    bool ok = true;
    if constexpr (kSm > 49152u) {
        if (cudaFuncSetAttribute(k_kq_imma_2pass_multi<TYPE, 128, 64, 4, 2, 2>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSm)) != cudaSuccess) {
            cudaGetLastError();
            ok = false;
        }
    }
    cache[dev] = ok ? 2 : 1;
    return ok;
}

template <int TYPE>
inline void launch_kq_imma_multi_t(const KqMultiArgs& p, cudaStream_t s) {
    const int n_tiles = p.nt_end[p.num_segs - 1];
    if constexpr (TYPE != 13) {
        if (p.C >= 128 && n_tiles >= 4 && setup_kq_128x64_optin<TYPE>()) {
            constexpr size_t kSm = kq_imma_smem_bytes<TYPE, 128, 64>();
            const int grid = n_tiles * ((p.C + 127) / 128);
            k_kq_imma_2pass_multi<TYPE, 128, 64, 4, 2, 2><<<grid, 256, kSm, s>>>(p);
            return;
        }
    }
    constexpr size_t kSm = kq_imma_smem_bytes<TYPE, 64, 64>();
    const int grid = n_tiles * ((p.C + 63) / 64);
    k_kq_imma_2pass_multi<TYPE, 64, 64, 2, 4, 2><<<grid, 256, kSm, s>>>(p);
}

inline bool kq_type_supported(int ggml_type) {
    return ggml_type == 12 || ggml_type == 13 || ggml_type == 14 || ggml_type == 23;
}

inline void launch_kq_imma_multi(int ggml_type, const KqMultiArgs& p, cudaStream_t s) {
    if (p.C <= 0 || p.cols <= 0 || p.num_segs <= 0) return;
    switch (ggml_type) {
        case 12: launch_kq_imma_multi_t<12>(p, s); break;
        case 13: launch_kq_imma_multi_t<13>(p, s); break;
        case 14: launch_kq_imma_multi_t<14>(p, s); break;
        case 23: launch_kq_imma_multi_t<23>(p, s); break;
        default: break;
    }
}

inline bool device_supports_imma(int dev = -1) {
    static int cache[16] = {};   // 0=unknown, 1=no, 2=yes
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
    }
    if (dev < 0 || dev >= 16) return false;
    if (cache[dev] != 0) return cache[dev] == 2;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        cudaGetLastError();
        cache[dev] = 1;
        return false;
    }
    // Verify compiled PTX/SASS supports sm_80+ mma.m16n8k32
    cudaFuncAttributes fa{};
    const bool ok = (major >= 8) &&
                    (cudaFuncGetAttributes(&fa, k_q8_imma_2pass_multi<64, 64, 2, 4, 3, true, true>) == cudaSuccess) &&
                    (fa.ptxVersion >= 75);
    if (!ok) cudaGetLastError();
    cache[dev] = ok ? 2 : 1;
    return ok;
}

}  // namespace slender::prefill::imma_dense

#endif  // !defined(__HIPCC__)
