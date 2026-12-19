// src/kernels/cuda/qsa_wht_indexer.cuh - Device primitives for Wave-1 Pillar L01:
//   1. Exact 7-stage orthonormal 128-pt Walsh-Hadamard Transform in FP64 (packing) & FP32 (query prologue)
//   2. Outward-rounded FP64 residual norm rho8_up >= ||H_128 * k - scale * q8||_2
//   3. Incremental WHT-128 block packing (called from both pack kernel and native_qsa_indexer.cu)
//   4. Exact IEEE-754 order_key, monotonic 8-bit bin8, and 0-ULP FP32 warp dot matching qsa_select.cu
#pragma once

#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace slender::kernels::wht128 {

constexpr int kDim = 128;
constexpr int kHeads = 4;
constexpr int kBlockR = 4;
constexpr int kHistBins = 1024;
constexpr int kCandCap = 3072;

// 1 / sqrt(128) in IEEE-754 binary64 and binary32.
constexpr double kInvSqrt128 = 0.0883883476483184429873706224604178051090240478515625;
constexpr float kInvSqrt128F = 0.0883883476f;

// Upper bound on ||q8||_2 for any q8 in [-127, 127]^128: sqrt(128 * 127^2) = 1436.840979... < 1436.85f.
constexpr float kMaxQ8NormUpF = 1436.85f;

// Conservative upper bound on 7-stage FP64 WHT relative L2 rounding error (<= 10 * 2^-53 < 2^-48).
constexpr double kWhtFp64RelErr = 0x1.0p-48;

// Conservative upper bound on 7-stage FP32 WHT relative L2 rounding error (<= 10 * 2^-24 < 2^-20).
constexpr float kWhtFp32RelErrF = 0x1.0p-20f;

// Conservative upper bound on qsa_block_scores FP32 warp-dot relative error (depth <= 9 -> gamma_16 < 2^-18).
constexpr float kOracleFp32RelErrF = 0x1.0p-18f;

__device__ __forceinline__ float pos_inf_f() { return __int_as_float(0x7f800000); }
__device__ __forceinline__ float qnan_f() { return __int_as_float(0x7fc00000); }

/// Bit-identical to qsa_select.cu::order_key (NaN -> 0u, -0.0f -> +0.0f -> 0x80000000u, +Inf -> 0xff800000u).
__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

/// Outward-rounded 16-bit non-negative float encoding (8 exponent bits + 8 mantissa bits = 0.39% step!).
/// Strictly order-preserving on [0, +Inf]: `(uint32_t)pack_lo16_rd(s) << 15 <= s <= (uint32_t)pack_hi16_ru(s) << 15`.
/// Universal bad/NaN enclosure: lo16 = 0x0000u, hi16 = 0xffffu.
__device__ __forceinline__ uint16_t pack_lo16_rd(float s) {
    if (!(s == s) || s <= 0.0f) return 0x0000u;
    const uint32_t u = __float_as_uint(s);
    if ((u & 0x7f800000u) == 0x7f800000u) return 0xff00u;
    return static_cast<uint16_t>(u >> 15);
}

__device__ __forceinline__ uint16_t pack_hi16_ru(float s) {
    if (!(s == s)) return 0xffffu;
    if (s <= 0.0f) return 0x0000u;
    const uint32_t u = __float_as_uint(s);
    if ((u & 0x7f800000u) == 0x7f800000u) return 0xffffu;
    const uint32_t r = (u + 0x7fffu) >> 15;
    return static_cast<uint16_t>(r > 0xffffu ? 0xffffu : r);
}

/// Strictly order-preserving 10-bit bucket [0..1023] directly from uint16_t non-negative float key:
///   0x0000             -> 0         (NaN / 0.0f)
///   0x0001 .. 0x79ff   -> 1         (0 < s < 2^-5)
///   0x7a00 .. 0x88ff   -> 2..961    (15 exponents [2^-5, 2^10) x 64 mantissa steps = 1.56% width!)
///   0x8900 .. 0xfffe   -> 962..991  (>= 2^10, finite / +Inf_lo)
///   0xffff             -> 1023      (+Inf / bad_hi)
__device__ __forceinline__ int bin1024_of_u16(uint16_t k16) {
    if (k16 == 0u) return 0;
    if (k16 < 0x7a00u) return 1;
    if (k16 < 0x8900u) return 2 + static_cast<int>((k16 - 0x7a00u) >> 2);
    if (k16 == 0xffffu) return 1023;
    return 962 + static_cast<int>((k16 - 0x8900u) >> 10);
}

__device__ __forceinline__ float warp_sum32_f32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

#if !defined(__HIPCC__)

__device__ __forceinline__ float warp_sum32_f32_ru(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = __fadd_ru(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

__device__ __forceinline__ float warp_max32_f32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float y = __shfl_xor_sync(0xffffffffu, v, o);
        if (y > v) v = y;
    }
    return v;
}

__device__ __forceinline__ double warp_sum32_f64_ru(double v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = __dadd_ru(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

__device__ __forceinline__ double warp_max32_f64(double v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const double y = __shfl_xor_sync(0xffffffffu, v, o);
        if (y > v) v = y;
    }
    return v;
}

/// Fast full-rate 7-stage orthonormal 128-point WHT in FP32 (0 SMEM, zero FP64).
__device__ __forceinline__ void warp_wht128_f32(float& u0, float& u1, float& u2, float& u3, int lane) {
    const float a0 = u0 + u1, a1 = u0 - u1;
    const float a2 = u2 + u3, a3 = u2 - u3;
    u0 = a0 + a2;
    u1 = a1 + a3;
    u2 = a0 - a2;
    u3 = a1 - a3;
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const float o0 = __shfl_xor_sync(0xffffffffu, u0, mask);
        const float o1 = __shfl_xor_sync(0xffffffffu, u1, mask);
        const float o2 = __shfl_xor_sync(0xffffffffu, u2, mask);
        const float o3 = __shfl_xor_sync(0xffffffffu, u3, mask);
        if (lane & mask) {
            u0 = o0 - u0;
            u1 = o1 - u1;
            u2 = o2 - u2;
            u3 = o3 - u3;
        } else {
            u0 = u0 + o0;
            u1 = u1 + o1;
            u2 = u2 + o2;
            u3 = u3 + o3;
        }
    }
    u0 *= kInvSqrt128F;
    u1 *= kInvSqrt128F;
    u2 *= kInvSqrt128F;
    u3 *= kInvSqrt128F;
}

/// Exact 7-stage orthonormal 128-point Walsh-Hadamard Transform in FP64 (0 SMEM).
/// Lane `lane` (0..31) holds elements [4*lane, 4*lane+1, 4*lane+2, 4*lane+3].
__device__ __forceinline__ void warp_wht128_f64(double& u0, double& u1, double& u2, double& u3, int lane) {
    const double a0 = u0 + u1, a1 = u0 - u1;
    const double a2 = u2 + u3, a3 = u2 - u3;
    u0 = a0 + a2;
    u1 = a1 + a3;
    u2 = a0 - a2;
    u3 = a1 - a3;
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const double o0 = __shfl_xor_sync(0xffffffffu, u0, mask);
        const double o1 = __shfl_xor_sync(0xffffffffu, u1, mask);
        const double o2 = __shfl_xor_sync(0xffffffffu, u2, mask);
        const double o3 = __shfl_xor_sync(0xffffffffu, u3, mask);
        if (lane & mask) {
            u0 = o0 - u0;
            u1 = o1 - u1;
            u2 = o2 - u2;
            u3 = o3 - u3;
        } else {
            u0 = u0 + o0;
            u1 = u1 + o1;
            u2 = u2 + o2;
            u3 = u3 + o3;
        }
    }
    u0 *= kInvSqrt128;
    u1 *= kInvSqrt128;
    u2 *= kInvSqrt128;
    u3 *= kInvSqrt128;
}

__device__ __forceinline__ int quant_i8_sym_f32(float val, float inv_s) {
    int q = __float2int_rn(val * inv_s);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return q;
}

__device__ __forceinline__ int quant_i8_sym(double val, double inv_s) {
    int q = static_cast<int>(llrint(val * inv_s));
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return q;
}

__device__ __forceinline__ uint32_t pack_i8x4(int q0, int q1, int q2, int q3) {
    const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)));
    const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1)));
    const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2)));
    const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3)));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

/// Pack one 128-d FP32 key vector (4 elements per lane in `v`) into WHT-128 INT8 plane row `blk`.
/// Computes exact FP64 outward-rounded `rho8_up >= ||H_128 * k - scale * q8||_2`.
/// Non-finite / overflowing keys emit `scale = 0.0f, rho8_up = +Inf` (exact fallback sentinel).
__device__ __forceinline__ void pack_wht128_block_warp(float4 v, int8_t* __restrict__ wht_q8,
                                                       float* __restrict__ wht_meta, int64_t blk, int lane) {
    const bool fin = isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w);
    const bool all_fin = __all_sync(0xffffffffu, fin);
    uint32_t* dst_q8 = reinterpret_cast<uint32_t*>(wht_q8 + blk * kDim);
    float2* dst_meta = reinterpret_cast<float2*>(wht_meta) + blk;
    if (!all_fin) {
        dst_q8[lane] = 0u;
        if (lane == 0) *dst_meta = make_float2(0.0f, pos_inf_f());
        return;
    }

    const double x0 = static_cast<double>(v.x);
    const double x1 = static_cast<double>(v.y);
    const double x2 = static_cast<double>(v.z);
    const double x3 = static_cast<double>(v.w);

    double ksq = __dadd_ru(__dadd_ru(__dmul_ru(x0, x0), __dmul_ru(x1, x1)),
                           __dadd_ru(__dmul_ru(x2, x2), __dmul_ru(x3, x3)));
    ksq = warp_sum32_f64_ru(ksq);
    if (ksq == 0.0) {
        dst_q8[lane] = 0u;
        if (lane == 0) *dst_meta = make_float2(0.0f, 0.0f);
        return;
    }
    const double kn_up = __dsqrt_ru(ksq);
    if (!(kn_up <= static_cast<double>(FLT_MAX))) {
        dst_q8[lane] = 0u;
        if (lane == 0) *dst_meta = make_float2(0.0f, pos_inf_f());
        return;
    }

    double u0 = x0, u1 = x1, u2 = x2, u3 = x3;
    warp_wht128_f64(u0, u1, u2, u3, lane);

    double amax = fmax(fmax(fabs(u0), fabs(u1)), fmax(fabs(u2), fabs(u3)));
    amax = warp_max32_f64(amax);
    const float scale = __double2float_rn(amax / 127.0);
    if (!(scale > 0.0f) || !(scale <= FLT_MAX)) {
        dst_q8[lane] = 0u;
        if (lane == 0) {
            const float rho_sub = (amax <= static_cast<double>(FLT_MAX)) ? __double2float_ru(kn_up) : pos_inf_f();
            *dst_meta = make_float2(0.0f, rho_sub);
        }
        return;
    }

    const double sd = static_cast<double>(scale);
    const double inv_s = 1.0 / sd;
    const int q0 = quant_i8_sym(u0, inv_s);
    const int q1 = quant_i8_sym(u1, inv_s);
    const int q2 = quant_i8_sym(u2, inv_s);
    const int q3 = quant_i8_sym(u3, inv_s);
    dst_q8[lane] = pack_i8x4(q0, q1, q2, q3);

    const double p0 = sd * static_cast<double>(q0);
    const double p1 = sd * static_cast<double>(q1);
    const double p2 = sd * static_cast<double>(q2);
    const double p3 = sd * static_cast<double>(q3);
    const double r0 = fmax(fabs(__dsub_ru(u0, p0)), fabs(__dsub_rd(u0, p0)));
    const double r1 = fmax(fabs(__dsub_ru(u1, p1)), fabs(__dsub_rd(u1, p1)));
    const double r2 = fmax(fabs(__dsub_ru(u2, p2)), fabs(__dsub_rd(u2, p2)));
    const double r3 = fmax(fabs(__dsub_ru(u3, p3)), fabs(__dsub_rd(u3, p3)));
    double rsq = __dadd_ru(__dadd_ru(__dmul_ru(r0, r0), __dmul_ru(r1, r1)),
                           __dadd_ru(__dmul_ru(r2, r2), __dmul_ru(r3, r3)));
    rsq = warp_sum32_f64_ru(rsq);
    if (lane == 0) {
        const double rho_q = __dsqrt_ru(rsq);
        const double rho_tot = __dadd_ru(rho_q, __dmul_ru(kn_up, kWhtFp64RelErr));
        float rho_f = __double2float_ru(rho_tot);
        if (!(rho_f <= FLT_MAX)) rho_f = pos_inf_f();
        *dst_meta = make_float2(scale, rho_f);
    }
}

/// Streaming evict-first 16-byte global load (`L2::evict_first` equivalent on sm_80+).
__device__ __forceinline__ uint4 ld_cs_u4(const void* ptr) {
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    return __ldcs(p);
}

#endif  // !__HIPCC__

/// Exact FP32 warp score matching `qsa_select.cu::block_scores_kernel` BIT-FOR-BIT (0-ULP).
__device__ __forceinline__ float exact_fp32_score_warp(const float* __restrict__ k_ptr,
                                                       const float* __restrict__ sQ, int lane) {
    const float4 k4 = *reinterpret_cast<const float4*>(k_ptr + lane * 4);
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(sQ + h * kDim + lane * 4);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
        d = warp_sum32_f32(d);
        score += d > 0.0f ? d : 0.0f;
    }
    return score;
}

}  // namespace slender::kernels::wht128
