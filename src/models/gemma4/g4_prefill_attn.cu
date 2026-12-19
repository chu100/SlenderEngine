// src/models/gemma4/g4_prefill_attn.cu - Queue 10 Milestone 5 (M5):
// Standalone Tensor-Core FlashAttention-2 Prefill module for Gemma 4 26B-A4B.
//
// Kernels:
//   1. `prefill_derive_k16`:   Vectorized coalesced derivation K = rope(V * k_norm) -> [n_kv][n_total][hd] __half
//                              for global `k_eq_v` layers (all 4 KvType: F32, F16, Fp8, Q8_0).
//   2. `prefill_qkv_prep`:     Single-launch fused per-head Q/K/V RMSNorm + 2-table NEOX RoPE + FP16 chunk staging
//                              + safe KV cache commit (defers SWA ring commit when it would clobber live past slots).
//   3. `prefill_kv_commit_swa`:Commits final min(n_tok, kv.cap) SWA chunk rows into typed KV ring cache.
//   4. `prefill_attn_fa2`:     Tensor-Core FlashAttention-2 (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32)
//                              with double-buffered cp.async tiles (zero extra raw SMEM buffer so F32/F16/Fp8/Q8_0
//                              all fit <= 85 KiB SMEM on both sm_89 and sm_120), online base-2 FP32 softmax,
//                              scale = 1.0, and longest-causal-tile-first scheduling across KV heads.

#include "g4_prefill_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "g4_common.hpp"
#include "g4_kv.hpp"
#include "slender/core/emulate.hpp"
#include "slender/core/tc_sm75.hpp"

namespace slender::models::gemma4::gpu {

#define G4PF_CK(x)                                                                                                     \
    do {                                                                                                               \
        const cudaError_t e_ = (x);                                                                                    \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "g4_prefill: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__,          \
                         __LINE__);                                                                                    \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

namespace {

constexpr float kLog2e = 1.4426950408889634f;
constexpr int kKeys = 16;

// ---- Shared device helpers ----------------------------------------------------------------------------------------

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ void rope_cs(const float2* __restrict__ lo, const float2* __restrict__ hi,
                                        int n_pairs, int pos, int pair_idx, float& cs, float& sn) {
    const float2 a = lo[(size_t) (pos & 255) * (size_t) n_pairs + (size_t) pair_idx];
    const float2 b = hi[(size_t) (pos >> 8) * (size_t) n_pairs + (size_t) pair_idx];
    cs = fmaf(a.x, b.x, -a.y * b.y);
    sn = fmaf(a.x, b.y,  a.y * b.x);
}

template <KvType T>
__device__ __forceinline__ constexpr size_t kv_slice256_bytes() {
    if constexpr (T == KvType::F32) return 256u * 4u;
    else if constexpr (T == KvType::F16) return 256u * 2u;
    else if constexpr (T == KvType::Fp8) return 256u * 1u;
    else return 8u * kQ8BlockBytes;
}

template <KvType T>
__device__ __forceinline__ constexpr size_t kv_row_bytes_dev(int hd) {
    if constexpr (T == KvType::F32) return (size_t) hd * 4u;
    else if constexpr (T == KvType::F16) return (size_t) hd * 2u;
    else if constexpr (T == KvType::Fp8) return (size_t) hd * 1u;
    else return (size_t) (hd / kQ8Block) * kQ8BlockBytes;
}

/// Coalesced warp load of 256 elements (8 contiguous dims per lane: `lane*8 .. lane*8 + 7`).
template <KvType T>
__device__ __forceinline__ void kv_load_slice256(const uint8_t* __restrict__ slice_ptr, int lane, float out[8]) {
    if constexpr (T == KvType::F32) {
        const float4* p4 = reinterpret_cast<const float4*>(slice_ptr + (size_t) lane * 32u);
        const float4 a = p4[0];
        const float4 b = p4[1];
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
        out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
    } else if constexpr (T == KvType::F16) {
        const uint4 raw = *reinterpret_cast<const uint4*>(slice_ptr + (size_t) lane * 16u);
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        const float2 f45 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
        const float2 f67 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
        out[0] = f01.x; out[1] = f01.y;
        out[2] = f23.x; out[3] = f23.y;
        out[4] = f45.x; out[5] = f45.y;
        out[6] = f67.x; out[7] = f67.y;
    } else if constexpr (T == KvType::Fp8) {
        const uint2 raw = *reinterpret_cast<const uint2*>(slice_ptr + (size_t) lane * 8u);
        const __half2_raw h01 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (raw.x & 0xffffu), __NV_E4M3);
        const __half2_raw h23 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (raw.x >> 16), __NV_E4M3);
        const __half2_raw h45 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (raw.y & 0xffffu), __NV_E4M3);
        const __half2_raw h67 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (raw.y >> 16), __NV_E4M3);
        const float2 f01 = __half22float2(__half2(h01));
        const float2 f23 = __half22float2(__half2(h23));
        const float2 f45 = __half22float2(__half2(h45));
        const float2 f67 = __half22float2(__half2(h67));
        out[0] = f01.x; out[1] = f01.y;
        out[2] = f23.x; out[3] = f23.y;
        out[4] = f45.x; out[5] = f45.y;
        out[6] = f67.x; out[7] = f67.y;
    } else {
        const int blk = lane >> 2;
        const int sub = lane & 3;
        const uint8_t* bp = slice_ptr + (size_t) blk * kQ8BlockBytes;
        const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(bp);
        const float d = __half2float(__ushort_as_half(d_bits));
        const uint16_t* qp = reinterpret_cast<const uint16_t*>(bp + 2u + (size_t) sub * 8u);
        const uint16_t q01 = qp[0];
        const uint16_t q23 = qp[1];
        const uint16_t q45 = qp[2];
        const uint16_t q67 = qp[3];
        out[0] = d * (float) (int8_t) (q01 & 0xffu);
        out[1] = d * (float) (int8_t) (q01 >> 8);
        out[2] = d * (float) (int8_t) (q23 & 0xffu);
        out[3] = d * (float) (int8_t) (q23 >> 8);
        out[4] = d * (float) (int8_t) (q45 & 0xffu);
        out[5] = d * (float) (int8_t) (q45 >> 8);
        out[6] = d * (float) (int8_t) (q67 & 0xffu);
        out[7] = d * (float) (int8_t) (q67 >> 8);
    }
}

/// Pack 8 floats -> 8 __half stored as one 16-byte `uint4`.
__device__ __forceinline__ uint4 pack8_f32_to_f16(const float v[8]) {
    const __half2 h0 = __floats2half2_rn(v[0], v[1]);
    const __half2 h1 = __floats2half2_rn(v[2], v[3]);
    const __half2 h2 = __floats2half2_rn(v[4], v[5]);
    const __half2 h3 = __floats2half2_rn(v[6], v[7]);
    return make_uint4(*reinterpret_cast<const unsigned*>(&h0),
                      *reinterpret_cast<const unsigned*>(&h1),
                      *reinterpret_cast<const unsigned*>(&h2),
                      *reinterpret_cast<const unsigned*>(&h3));
}

/// Load 2 consecutive elements at dim `d` (even, `0..254`) of a 256-dim typed KV slice in exact FP32.
template <KvType T>
__device__ __forceinline__ float2 kv_load_2_f32(const uint8_t* __restrict__ slice_ptr, int d) {
    if constexpr (T == KvType::F32) {
        return *reinterpret_cast<const float2*>(slice_ptr + (size_t) d * 4u);
    } else if constexpr (T == KvType::F16) {
        return __half22float2(*reinterpret_cast<const __half2*>(slice_ptr + (size_t) d * 2u));
    } else if constexpr (T == KvType::Fp8) {
        const uint16_t raw = *reinterpret_cast<const uint16_t*>(slice_ptr + (size_t) d);
        const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) raw, __NV_E4M3);
        return __half22float2(__half2(hr));
    } else {
        const int blk = d >> 5;
        const int off = d & 31;
        const uint8_t* bp = slice_ptr + (size_t) blk * kQ8BlockBytes;
        const float scale = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
        const uint16_t q01 = *reinterpret_cast<const uint16_t*>(bp + 2u + (size_t) off);
        return make_float2(scale * (float) (int8_t) (q01 & 0xffu), scale * (float) (int8_t) (q01 >> 8));
    }
}

/// Load 8 elements at group index `c` (dims `8*c .. 8*c + 7`) of one typed KV row and return packed FP16 `uint4`.
template <KvType T>
__device__ __forceinline__ uint4 kv_load_8_as_f16(const uint8_t* __restrict__ row_ptr, int c) {
    if constexpr (T == KvType::F16) {
        return reinterpret_cast<const uint4*>(row_ptr)[c];
    } else if constexpr (T == KvType::F32) {
        const float4* p4 = reinterpret_cast<const float4*>(row_ptr) + 2 * c;
        const float4 a = p4[0];
        const float4 b = p4[1];
        const __half2 h0 = __floats2half2_rn(a.x, a.y);
        const __half2 h1 = __floats2half2_rn(a.z, a.w);
        const __half2 h2 = __floats2half2_rn(b.x, b.y);
        const __half2 h3 = __floats2half2_rn(b.z, b.w);
        return make_uint4(*reinterpret_cast<const unsigned*>(&h0),
                          *reinterpret_cast<const unsigned*>(&h1),
                          *reinterpret_cast<const unsigned*>(&h2),
                          *reinterpret_cast<const unsigned*>(&h3));
    } else if constexpr (T == KvType::Fp8) {
        const uint2 raw = reinterpret_cast<const uint2*>(row_ptr)[c];
        const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (raw.x & 0xffffu), __NV_E4M3);
        const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (raw.x >> 16), __NV_E4M3);
        const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (raw.y & 0xffffu), __NV_E4M3);
        const __half2_raw h3 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (raw.y >> 16), __NV_E4M3);
        return make_uint4(*reinterpret_cast<const unsigned*>(&h0),
                          *reinterpret_cast<const unsigned*>(&h1),
                          *reinterpret_cast<const unsigned*>(&h2),
                          *reinterpret_cast<const unsigned*>(&h3));
    } else {
        const int blk = c >> 2;
        const int sub = c & 3;
        const uint8_t* bp = row_ptr + (size_t) blk * kQ8BlockBytes;
        const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
        const uint16_t* qp = reinterpret_cast<const uint16_t*>(bp + 2u + (size_t) sub * 8u);
        const uint16_t q01 = qp[0];
        const uint16_t q23 = qp[1];
        const uint16_t q45 = qp[2];
        const uint16_t q67 = qp[3];
        const __half2 h0 = __floats2half2_rn(d * (float) (int8_t) (q01 & 0xffu), d * (float) (int8_t) (q01 >> 8));
        const __half2 h1 = __floats2half2_rn(d * (float) (int8_t) (q23 & 0xffu), d * (float) (int8_t) (q23 >> 8));
        const __half2 h2 = __floats2half2_rn(d * (float) (int8_t) (q45 & 0xffu), d * (float) (int8_t) (q45 >> 8));
        const __half2 h3 = __floats2half2_rn(d * (float) (int8_t) (q67 & 0xffu), d * (float) (int8_t) (q67 >> 8));
        return make_uint4(*reinterpret_cast<const unsigned*>(&h0),
                          *reinterpret_cast<const unsigned*>(&h1),
                          *reinterpret_cast<const unsigned*>(&h2),
                          *reinterpret_cast<const unsigned*>(&h3));
    }
}

/// Bulk-store one head row (`D` floats in `s_src`) into a typed KV cache cell at row index `row` (`h * cap + slot`).
/// Must be called by all 128 threads of a 4-warp CTA.
template <KvType T>
__device__ __forceinline__ void kv_store_row_128(void* __restrict__ dst, size_t row, const float* __restrict__ s_src,
                                                 int D, int tid, int warp, int lane) {
    if constexpr (T == KvType::Q8_0) {
        const int n_blk = D / kQ8Block;
        for (int blk = warp; blk < n_blk; blk += 4) {
            const float x = s_src[blk * kQ8Block + lane];
            const float amax = warp_max_f32(fabsf(x));
            const float inv = (amax == 0.0f) ? 0.0f : (127.0f / amax);
            const int8_t q = (int8_t) __float2int_rn(x * inv);
            uint8_t* p = reinterpret_cast<uint8_t*>(dst) + (row * (size_t) n_blk + (size_t) blk) * kQ8BlockBytes;
            reinterpret_cast<int8_t*>(p + 2)[lane] = q;
            if (lane == 0) *reinterpret_cast<uint16_t*>(p) = (uint16_t) __half_as_ushort(__float2half_rn(amax / 127.0f));
        }
    } else {
        for (int i = tid; i < D; i += 128) {
            kv_set(T, dst, row * (size_t) D + (size_t) i, s_src[i]);
        }
    }
}

// ---- Kernel 1: prefill_derive_k16 ---------------------------------------------------------------------------------

template <KvType T>
__global__ __launch_bounds__(128, 4) void k_prefill_derive_k16_512(
    const G4KvLayer kv, int n_total, const float* __restrict__ k_norm,
    const float2* __restrict__ rope_lo, const float2* __restrict__ rope_hi, int rope_pairs,
    __half* __restrict__ k16_buf) {
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int p = (int) blockIdx.x * 4 + warp;
    const int h = (int) blockIdx.y;
    if (p >= n_total || h >= kv.n_kv) return;

    const int cell = kv.ring ? (p % kv.cap) : p;
    const size_t row_idx = (size_t) h * (size_t) kv.cap + (size_t) cell;
    constexpr size_t kHalfBytes = kv_slice256_bytes<T>();
    const uint8_t* row_ptr = reinterpret_cast<const uint8_t*>(kv.v) + row_idx * (2u * kHalfBytes);

    float vlo[8], vhi[8];
    kv_load_slice256<T>(row_ptr, lane, vlo);
    kv_load_slice256<T>(row_ptr + kHalfBytes, lane, vhi);

    const int d0 = lane * 8;
    const float4 kn_lo0 = *reinterpret_cast<const float4*>(k_norm + d0);
    const float4 kn_lo1 = *reinterpret_cast<const float4*>(k_norm + d0 + 4);
    const float4 kn_hi0 = *reinterpret_cast<const float4*>(k_norm + 256 + d0);
    const float4 kn_hi1 = *reinterpret_cast<const float4*>(k_norm + 256 + d0 + 4);

    float klo[8], khi[8];
    klo[0] = vlo[0] * kn_lo0.x; klo[1] = vlo[1] * kn_lo0.y; klo[2] = vlo[2] * kn_lo0.z; klo[3] = vlo[3] * kn_lo0.w;
    klo[4] = vlo[4] * kn_lo1.x; klo[5] = vlo[5] * kn_lo1.y; klo[6] = vlo[6] * kn_lo1.z; klo[7] = vlo[7] * kn_lo1.w;
    khi[0] = vhi[0] * kn_hi0.x; khi[1] = vhi[1] * kn_hi0.y; khi[2] = vhi[2] * kn_hi0.z; khi[3] = vhi[3] * kn_hi0.w;
    khi[4] = vhi[4] * kn_hi1.x; khi[5] = vhi[5] * kn_hi1.y; khi[6] = vhi[6] * kn_hi1.z; khi[7] = vhi[7] * kn_hi1.w;

    if (rope_lo != nullptr && rope_hi != nullptr && d0 < rope_pairs) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int d = d0 + k;
            if (d < rope_pairs) {
                float cs, sn;
                rope_cs(rope_lo, rope_hi, rope_pairs, p, d, cs, sn);
                const float a = klo[k];
                const float b = khi[k];
                klo[k] = fmaf(a, cs, -b * sn);
                khi[k] = fmaf(a, sn,  b * cs);
            }
        }
    }

    __half* dst = k16_buf + ((size_t) h * (size_t) n_total + (size_t) p) * 512u;
    *reinterpret_cast<uint4*>(dst + d0) = pack8_f32_to_f16(klo);
    *reinterpret_cast<uint4*>(dst + 256 + d0) = pack8_f32_to_f16(khi);
}

template <KvType T>
__global__ __launch_bounds__(128, 4) void k_prefill_derive_k16_generic(
    const G4KvLayer kv, int n_total, const float* __restrict__ k_norm,
    const float2* __restrict__ rope_lo, const float2* __restrict__ rope_hi, int rope_pairs,
    __half* __restrict__ k16_buf) {
    const int p = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    if (p >= n_total || h >= kv.n_kv) return;

    const int D = kv.hd;
    const int half = D >> 1;
    const int cell = kv.ring ? (p % kv.cap) : p;
    const size_t at = ((size_t) h * (size_t) kv.cap + (size_t) cell) * (size_t) D;
    __half* dst = k16_buf + ((size_t) h * (size_t) n_total + (size_t) p) * (size_t) D;

    for (int i = (int) threadIdx.x; i < half; i += 128) {
        const float a = kv_get(T, kv.v, at + (size_t) i) * k_norm[i];
        const float b = kv_get(T, kv.v, at + (size_t) (i + half)) * k_norm[i + half];
        float ka = a, kb = b;
        if (rope_lo != nullptr && rope_hi != nullptr && i < rope_pairs) {
            float cs, sn;
            rope_cs(rope_lo, rope_hi, rope_pairs, p, i, cs, sn);
            ka = fmaf(a, cs, -b * sn);
            kb = fmaf(a, sn,  b * cs);
        }
        dst[i] = __float2half_rn(ka);
        dst[i + half] = __float2half_rn(kb);
    }
}

// ---- Kernel 2: prefill_qkv_prep -----------------------------------------------------------------------------------

template <KvType T, bool KEQV>
__global__ __launch_bounds__(128, 4) void k_prefill_qkv_prep(
    float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    int n_tok, int pos0, int H, int HKV, int D,
    const float2* __restrict__ rope_lo, const float2* __restrict__ rope_hi, int rope_pairs,
    float eps, const G4KvLayer kv,
    __half* __restrict__ q16_out, __half* __restrict__ k16_chunk, __half* __restrict__ v16_chunk,
    bool commit_kv) {
    __shared__ float s0[kMaxHead];
    __shared__ float s1[KEQV ? 1 : kMaxHead];
    __shared__ float sh0[4];
    __shared__ float sh1[4];

    const int t = (int) blockIdx.x;
    const int blk_h = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pos = pos0 + t;
    const int half = D >> 1;

    if (blk_h < H) {
        // ---- Q head: RMSNorm(q_norm) + 2-table NEOX RoPE -> q16_out ([n_tok][H][D]) ----
        const int h = blk_h;
        float* qh = q + ((size_t) t * (size_t) H + (size_t) h) * (size_t) D;
        float sum_sq = 0.0f;
        for (int i = tid; i < D; i += 128) {
            const float x = qh[i];
            s0[i] = x;
            sum_sq = fmaf(x, x, sum_sq);
        }
        sum_sq = warp_sum_f32(sum_sq);
        if (lane == 0) sh0[warp] = sum_sq;
        __syncthreads();
        const float r = rsqrtf(((sh0[0] + sh0[1]) + (sh0[2] + sh0[3])) / (float) D + eps);
        for (int i = tid; i < D; i += 128) s0[i] = s0[i] * r * q_norm[i];
        __syncthreads();

        __half* q16_h = q16_out ? (q16_out + ((size_t) t * (size_t) H + (size_t) h) * (size_t) D) : nullptr;
        for (int i = tid; i < half; i += 128) {
            const float a = s0[i];
            const float b = s0[i + half];
            float qa = a, qb = b;
            if (rope_lo != nullptr && rope_hi != nullptr && i < rope_pairs) {
                float cs, sn;
                rope_cs(rope_lo, rope_hi, rope_pairs, pos, i, cs, sn);
                qa = fmaf(a, cs, -b * sn);
                qb = fmaf(a, sn,  b * cs);
            }
            if (q16_h != nullptr) {
                q16_h[i] = __float2half_rn(qa);
                q16_h[i + half] = __float2half_rn(qb);
            } else {
                qh[i] = qa;
                qh[i + half] = qb;
            }
        }
        return;
    }

    // ---- K/V head ----
    const int h = blk_h - H;
    if (h >= HKV) return;

    if constexpr (KEQV) {
        // Global k_eq_v: V = RMSNorm(k_proj) without weights -> store directly into kv.v
        const float* kh = k + ((size_t) t * (size_t) HKV + (size_t) h) * (size_t) D;
        float sum_sq = 0.0f;
        for (int i = tid; i < D; i += 128) {
            const float x = kh[i];
            s0[i] = x;
            sum_sq = fmaf(x, x, sum_sq);
        }
        sum_sq = warp_sum_f32(sum_sq);
        if (lane == 0) sh0[warp] = sum_sq;
        __syncthreads();
        const float r = rsqrtf(((sh0[0] + sh0[1]) + (sh0[2] + sh0[3])) / (float) D + eps);
        for (int i = tid; i < D; i += 128) s0[i] *= r;
        __syncthreads();

        if (kv.v != nullptr && (!kv.ring || t >= n_tok - kv.cap)) {
            const int slot = kv.ring ? (pos % kv.cap) : pos;
            const size_t row = (size_t) h * (size_t) kv.cap + (size_t) slot;
            kv_store_row_128<T>(kv.v, row, s0, D, tid, warp, lane);
        }
    } else {
        // SWA: K = rope(RMSNorm(k) * k_norm), V = RMSNorm(v)
        const float* kh = k + ((size_t) t * (size_t) HKV + (size_t) h) * (size_t) D;
        const float* vh = v + ((size_t) t * (size_t) HKV + (size_t) h) * (size_t) D;
        float sk = 0.0f, sv = 0.0f;
        for (int i = tid; i < D; i += 128) {
            const float xk = kh[i];
            const float xv = vh[i];
            s0[i] = xk;
            s1[i] = xv;
            sk = fmaf(xk, xk, sk);
            sv = fmaf(xv, xv, sv);
        }
        sk = warp_sum_f32(sk);
        sv = warp_sum_f32(sv);
        if (lane == 0) {
            sh0[warp] = sk;
            sh1[warp] = sv;
        }
        __syncthreads();
        const float rk = rsqrtf(((sh0[0] + sh0[1]) + (sh0[2] + sh0[3])) / (float) D + eps);
        const float rv = rsqrtf(((sh1[0] + sh1[1]) + (sh1[2] + sh1[3])) / (float) D + eps);
        for (int i = tid; i < D; i += 128) {
            s0[i] = s0[i] * rk * k_norm[i];
            s1[i] = s1[i] * rv;
        }
        __syncthreads();

        if (rope_lo != nullptr && rope_hi != nullptr) {
            for (int i = tid; i < rope_pairs; i += 128) {
                float cs, sn;
                rope_cs(rope_lo, rope_hi, rope_pairs, pos, i, cs, sn);
                const float a = s0[i];
                const float b = s0[i + half];
                s0[i] = fmaf(a, cs, -b * sn);
                s0[i + half] = fmaf(a, sn, b * cs);
            }
            __syncthreads();
        }

        // Write chunk-local contiguous FP16 K/V ([HKV][n_tok][D])
        if (k16_chunk != nullptr) {
            __half* dst_k = k16_chunk + ((size_t) h * (size_t) n_tok + (size_t) t) * (size_t) D;
            for (int i = tid; i < D; i += 128) dst_k[i] = __float2half_rn(s0[i]);
        }
        if (v16_chunk != nullptr) {
            __half* dst_v = v16_chunk + ((size_t) h * (size_t) n_tok + (size_t) t) * (size_t) D;
            for (int i = tid; i < D; i += 128) dst_v[i] = __float2half_rn(s1[i]);
        }

        // Commit into KV ring cache when safe (does not clobber live past ring slots needed by FA2)
        if (commit_kv && (!kv.ring || t >= n_tok - kv.cap)) {
            const int slot = kv.ring ? (pos % kv.cap) : pos;
            const size_t row = (size_t) h * (size_t) kv.cap + (size_t) slot;
            if (kv.k != nullptr) kv_store_row_128<T>(kv.k, row, s0, D, tid, warp, lane);
            if (kv.v != nullptr) kv_store_row_128<T>(kv.v, row, s1, D, tid, warp, lane);
        }
    }
}

// ---- Kernel 3: prefill_kv_commit_swa ------------------------------------------------------------------------------

template <KvType T>
__global__ __launch_bounds__(128, 4) void k_prefill_kv_commit_swa(
    const G4KvLayer kv, const __half* __restrict__ k16_chunk, const __half* __restrict__ v16_chunk,
    int n_tok, int pos0, int t_start) {
    __shared__ float s_buf[kMaxHead];

    const int idx = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int D = kv.hd;
    const int t = t_start + idx;
    if (t >= n_tok || h >= kv.n_kv) return;

    const int pos = pos0 + t;
    const int slot = kv.ring ? (pos % kv.cap) : pos;
    const size_t row = (size_t) h * (size_t) kv.cap + (size_t) slot;

    if constexpr (T == KvType::F16) {
        const size_t n_u4 = (size_t) D / 8u;
        if (kv.k != nullptr && k16_chunk != nullptr) {
            const uint4* src = reinterpret_cast<const uint4*>(k16_chunk + ((size_t) h * (size_t) n_tok + (size_t) t) * (size_t) D);
            uint4* dst = reinterpret_cast<uint4*>(reinterpret_cast<__half*>(kv.k) + row * (size_t) D);
            for (size_t c = (size_t) tid; c < n_u4; c += 128u) dst[c] = src[c];
        }
        if (kv.v != nullptr && v16_chunk != nullptr) {
            const uint4* src = reinterpret_cast<const uint4*>(v16_chunk + ((size_t) h * (size_t) n_tok + (size_t) t) * (size_t) D);
            uint4* dst = reinterpret_cast<uint4*>(reinterpret_cast<__half*>(kv.v) + row * (size_t) D);
            for (size_t c = (size_t) tid; c < n_u4; c += 128u) dst[c] = src[c];
        }
        return;
    }

    if (kv.k != nullptr && k16_chunk != nullptr) {
        const __half* src = k16_chunk + ((size_t) h * (size_t) n_tok + (size_t) t) * (size_t) D;
        for (int i = tid; i < D; i += 128) s_buf[i] = __half2float(src[i]);
        __syncthreads();
        kv_store_row_128<T>(kv.k, row, s_buf, D, tid, warp, lane);
        __syncthreads();
    }
    if (kv.v != nullptr && v16_chunk != nullptr) {
        const __half* src = v16_chunk + ((size_t) h * (size_t) n_tok + (size_t) t) * (size_t) D;
        for (int i = tid; i < D; i += 128) s_buf[i] = __half2float(src[i]);
        __syncthreads();
        kv_store_row_128<T>(kv.v, row, s_buf, D, tid, warp, lane);
    }
}

// ---- Kernel 4: Tensor-Core FlashAttention-2 Prefill ---------------------------------------------------------------

template <int HD, int RG, int NS>
struct Fa2Cfg {
    static constexpr int DS = NS;               // head-dim slices per row group
    static constexpr int SW = HD / DS;          // dims per warp slice
    static constexpr int kThreads = RG * DS * 32;
    static constexpr int kRows = 16 * RG;       // total (head, pos) rows per CTA
    static constexpr int kLd = HD + 8;          // halves per SMEM tile row (bank-conflict-free ldmatrix, 16B aligned)
    static constexpr int kSLd = kKeys + 4;      // floats per score-exchange row (20 floats)
    static constexpr size_t kTileBytes = 4u * (size_t) kKeys * (size_t) kLd * sizeof(__half);   // 2 stages x (K + V)
    static constexpr size_t kScoreBytes = (DS > 1) ? ((size_t) RG * (size_t) DS * 16u * (size_t) kSLd * sizeof(float)) : 0u;
    static constexpr size_t kSmemBytes = kTileBytes + kScoreBytes;
};

static_assert(Fa2Cfg<256, 4, 2>::kSmemBytes <= 96u * 1024u, "HD=256 FA2 SMEM must fit <= 96 KiB");
static_assert(Fa2Cfg<512, 4, 4>::kSmemBytes <= 96u * 1024u, "HD=512 FA2 SMEM must fit <= 96 KiB");

// Single-buffered Turing (sm_75) FA2 config: fits <= 60 KiB SMEM for both HD=256 (26.5 KiB) and HD=512 (52.5 KiB).
template <int HD, int RG, int NS>
struct Fa2CfgSm75 {
    static constexpr int DS = NS;
    static constexpr int SW = HD / DS;
    static constexpr int kThreads = RG * DS * 32;
    static constexpr int kRows = 16 * RG;
    static constexpr int kLd = HD + 8;
    static constexpr int kSLd = kKeys + 4;
    static constexpr size_t kTileBytes = 2u * (size_t) kKeys * (size_t) kLd * sizeof(__half);   // 1 stage x (K + V)
    static constexpr size_t kScoreBytes = (DS > 1) ? ((size_t) RG * (size_t) DS * 16u * (size_t) kSLd * sizeof(float)) : 0u;
    static constexpr size_t kSmemBytes = kTileBytes + kScoreBytes;
};

static_assert(Fa2CfgSm75<256, 4, 2>::kSmemBytes <= 48u * 1024u, "HD=256 sm_75 FA2 SMEM must fit <= 48 KiB");
static_assert(Fa2CfgSm75<512, 4, 4>::kSmemBytes <= 60u * 1024u, "HD=512 sm_75 FA2 SMEM must fit <= 60 KiB");

struct Fa2Args {
    G4KvLayer kv;
    const __half* q16;
    const __half* k16;   // k16_buf ([n_kv][pos0+n_tok][HD]) for k_eq_v (or nullptr when fused), or k16_chunk for SWA
    const __half* v16;   // v16_chunk ([n_kv][n_tok][HD]) for SWA, nullptr for k_eq_v
    float* att_out;
    const float* k_norm;     // non-null for fused on-the-fly k_eq_v K = rope(V * k_norm)
    const float2* rope_lo;
    const float2* rope_hi;
    int rope_pairs;
    int n_tok;
    int pos0;
    int H;
    int window;
    bool swa;
    int n_spans;
    int span_start[kMaxFa2ImageSpans];
    int span_end[kMaxFa2ImageSpans];
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750

__device__ __forceinline__ unsigned smem_u32(const void* p) {
    return (unsigned) __cvta_generic_to_shared(p);
}

__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_u32(p)));
}

__device__ __forceinline__ void mma16816_sm75(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[2]), "r"(a[3]), "r"(b1));
}

__device__ __forceinline__ void bar_sync(int id, int threads) {
    asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(threads) : "memory");
}

__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}

__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}

__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

// Turing (sm_75) single-buffered FP16 Tensor-Core FlashAttention-2 (m16n8k8 x2, no cp.async, <= 52.5 KiB SMEM).
template <int HD, int RG, int NS, KvType T, bool KEQV, bool FUSED_KEQV = false, bool HAS_SPANS = false>
__global__ void __launch_bounds__(Fa2CfgSm75<HD, RG, NS>::kThreads, (HD == 256 ? 2 : 1))
k_prefill_attn_fa2_sm75(const Fa2Args a) {
    using C = Fa2CfgSm75<HD, RG, NS>;
    constexpr int KS = C::SW / 16;
    constexpr int NT = C::SW / 8;
    constexpr int kChunksPerRow = HD / 8;

    extern __shared__ __align__(16) uint8_t sm[];
    __half* Kt = reinterpret_cast<__half*>(sm);
    __half* Vt = Kt + (size_t) kKeys * (size_t) C::kLd;
    float* Sx = reinterpret_cast<float*>(sm + C::kTileBytes);

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rg = warp / C::DS;
    const int ds = warp % C::DS;
    const int g = lane >> 2;
    const int tq = lane & 3;

    const int n_kv = a.kv.n_kv;
    const int G = a.H / n_kv;
    const int P = C::kRows / G;

    const int cta = (int) blockIdx.y * (int) gridDim.x + (int) blockIdx.x;
    const int pos_blk = (int) gridDim.x - 1 - (cta / n_kv);
    const int h = cta % n_kv;

    const int first = pos_blk * P;
    const int last = min(first + P, a.n_tok) - 1;
    int kmax = a.pos0 + last;
    if constexpr (HAS_SPANS) {
        const int q_lo = a.pos0 + first;
        const int q_hi = a.pos0 + last;
        for (int sp = 0; sp < a.n_spans; ++sp) {
            const int ss = a.span_start[sp];
            const int se = a.span_end[sp];
            if (q_lo < se && q_hi >= ss) {
                kmax = max(kmax, se - 1);
            }
        }
        kmax = min(kmax, a.pos0 + a.n_tok - 1);
    }
    const int kmin = (a.swa && a.window > 0) ? max(0, a.pos0 + first - a.window + 1) : 0;

    unsigned qf[KS][4];
    int rpos[2];
    int rhi[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int rr = rg * 16 + g + 8 * e;
        const int row = first + rr % P;
        const int rrow_e = (row <= last) ? row : last;
        const int rhead_e = h * G + rr / P;
        const int p_e = a.pos0 + rrow_e;
        rpos[e] = p_e;
        int hi_e = p_e;
        if constexpr (HAS_SPANS) {
            for (int sp = 0; sp < a.n_spans; ++sp) {
                if (p_e >= a.span_start[sp] && p_e < a.span_end[sp]) {
                    hi_e = min(a.span_end[sp] - 1, a.pos0 + a.n_tok - 1);
                    break;
                }
            }
        }
        rhi[e] = hi_e;
        const __half* q_ptr = a.q16 + ((size_t) rrow_e * (size_t) a.H + (size_t) rhead_e) * (size_t) HD +
                              (size_t) (ds * C::SW + 2 * tq);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            qf[ks][e]     = *reinterpret_cast<const unsigned*>(q_ptr + ks * 16);
            qf[ks][e + 2] = *reinterpret_cast<const unsigned*>(q_ptr + ks * 16 + 8);
        }
    }

    const int t0 = kmin / kKeys;
    const int t1 = kmax / kKeys;
    const int n_total = a.pos0 + a.n_tok;
    const size_t kv_row_b = kv_row_bytes_dev<T>(HD);

    float o[NT][4];
#pragma unroll
    for (int dt = 0; dt < NT; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};

    for (int tile = t0; tile <= t1; ++tile) {
        constexpr int kPerMat = kKeys * kChunksPerRow;
        if constexpr (FUSED_KEQV && KEQV && HD == 512) {
            const int j = tid >> 5;
            const int ln = tid & 31;
            const int key = tile * kKeys + j;
            const bool ok = (key >= kmin && key <= kmax);
            const int d0 = ln * 8;
            __half* vt_lo = Vt + (size_t) j * (size_t) C::kLd + d0;
            __half* vt_hi = vt_lo + 256;
            __half* kt_lo = Kt + (size_t) j * (size_t) C::kLd + d0;
            __half* kt_hi = kt_lo + 256;
            if (ok) {
                const int cell = a.kv.ring ? (key % a.kv.cap) : key;
                const size_t row_idx = (size_t) h * (size_t) a.kv.cap + (size_t) cell;
                constexpr size_t kHalfBytes = kv_slice256_bytes<T>();
                const uint8_t* row_ptr = reinterpret_cast<const uint8_t*>(a.kv.v) + row_idx * (2u * kHalfBytes);

                const bool do_rope = (a.rope_lo != nullptr && a.rope_hi != nullptr && d0 < a.rope_pairs);
                __half2* vt_lo2 = reinterpret_cast<__half2*>(vt_lo);
                __half2* vt_hi2 = reinterpret_cast<__half2*>(vt_hi);
                __half2* kt_lo2 = reinterpret_cast<__half2*>(kt_lo);
                __half2* kt_hi2 = reinterpret_cast<__half2*>(kt_hi);
#pragma unroll 1
                for (int q = 0; q < 4; ++q) {
                    const int d = d0 + q * 2;
                    const float2 f_lo = kv_load_2_f32<T>(row_ptr, d);
                    const float2 f_hi = kv_load_2_f32<T>(row_ptr + kHalfBytes, d);
                    vt_lo2[q] = __floats2half2_rn(f_lo.x, f_lo.y);
                    vt_hi2[q] = __floats2half2_rn(f_hi.x, f_hi.y);
                    const float2 kn_lo = *reinterpret_cast<const float2*>(a.k_norm + d);
                    const float2 kn_hi = *reinterpret_cast<const float2*>(a.k_norm + 256 + d);
                    float a0 = f_lo.x * kn_lo.x;
                    float a1 = f_lo.y * kn_lo.y;
                    float b0 = f_hi.x * kn_hi.x;
                    float b1 = f_hi.y * kn_hi.y;
                    if (do_rope) {
                        if (d < a.rope_pairs) {
                            float cs, sn;
                            rope_cs(a.rope_lo, a.rope_hi, a.rope_pairs, key, d, cs, sn);
                            const float ka = fmaf(a0, cs, -b0 * sn);
                            const float kb = fmaf(a0, sn,  b0 * cs);
                            a0 = ka;
                            b0 = kb;
                        }
                        if (d + 1 < a.rope_pairs) {
                            float cs, sn;
                            rope_cs(a.rope_lo, a.rope_hi, a.rope_pairs, key, d + 1, cs, sn);
                            const float ka = fmaf(a1, cs, -b1 * sn);
                            const float kb = fmaf(a1, sn,  b1 * cs);
                            a1 = ka;
                            b1 = kb;
                        }
                    }
                    kt_lo2[q] = __floats2half2_rn(a0, a1);
                    kt_hi2[q] = __floats2half2_rn(b0, b1);
                }
            } else {
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(vt_lo) = z4;
                *reinterpret_cast<uint4*>(vt_hi) = z4;
                *reinterpret_cast<uint4*>(kt_lo) = z4;
                *reinterpret_cast<uint4*>(kt_hi) = z4;
            }
        } else if constexpr (KEQV) {
#pragma unroll 1
            for (int i = tid; i < kPerMat; i += C::kThreads) {
                const int j = i / kChunksPerRow;
                const int c = i - j * kChunksPerRow;
                const int key = tile * kKeys + j;
                const bool ok = (key >= kmin && key <= kmax);
                uint4 kpack = make_uint4(0u, 0u, 0u, 0u);
                uint4 vpack = make_uint4(0u, 0u, 0u, 0u);
                if (ok) {
                    kpack = *reinterpret_cast<const uint4*>(
                        a.k16 + ((size_t) h * (size_t) n_total + (size_t) key) * (size_t) HD + 8 * c);
                    const int cell = a.kv.ring ? (key % a.kv.cap) : key;
                    const uint8_t* vrow = reinterpret_cast<const uint8_t*>(a.kv.v) +
                                          ((size_t) h * (size_t) a.kv.cap + (size_t) cell) * kv_row_b;
                    vpack = kv_load_8_as_f16<T>(vrow, c);
                }
                *reinterpret_cast<uint4*>(Kt + (size_t) j * (size_t) C::kLd + 8 * c) = kpack;
                *reinterpret_cast<uint4*>(Vt + (size_t) j * (size_t) C::kLd + 8 * c) = vpack;
            }
        } else {
#pragma unroll 1
            for (int i = tid; i < 2 * kPerMat; i += C::kThreads) {
                const bool isv = (i >= kPerMat);
                const int rem = isv ? (i - kPerMat) : i;
                const int j = rem / kChunksPerRow;
                const int c = rem - j * kChunksPerRow;
                const int key = tile * kKeys + j;
                const bool ok = (key >= kmin && key <= kmax);
                uint4 pack = make_uint4(0u, 0u, 0u, 0u);
                if (ok) {
                    const bool from_chunk = (key >= a.pos0) && (isv ? (a.v16 != nullptr) : (a.k16 != nullptr));
                    if (from_chunk) {
                        const __half* base = isv ? a.v16 : a.k16;
                        pack = *reinterpret_cast<const uint4*>(
                            base + ((size_t) h * (size_t) a.n_tok + (size_t) (key - a.pos0)) * (size_t) HD + 8 * c);
                    } else {
                        const int cell = a.kv.ring ? (key % a.kv.cap) : key;
                        const void* base = isv ? a.kv.v : a.kv.k;
                        const uint8_t* row_ptr = reinterpret_cast<const uint8_t*>(base) +
                                                 ((size_t) h * (size_t) a.kv.cap + (size_t) cell) * kv_row_b;
                        pack = kv_load_8_as_f16<T>(row_ptr, c);
                    }
                }
                *reinterpret_cast<uint4*>((isv ? Vt : Kt) + (size_t) j * (size_t) C::kLd + 8 * c) = pack;
            }
        }
        __syncthreads();

        float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            unsigned b0, b1, b2, b3;
            ldsm_x4(b0, b1, b2, b3,
                    Kt + (size_t) ((lane & 7) + ((lane >> 4) << 3)) * (size_t) C::kLd +
                        (size_t) (ds * C::SW + ks * 16 + ((lane >> 3) & 1) * 8));
            mma16816_sm75(s[0], qf[ks], b0, b1);
            mma16816_sm75(s[1], qf[ks], b2, b3);
        }

        if constexpr (C::DS > 1) {
            float* sx_own = Sx + (size_t) (rg * C::DS + ds) * 16u * (size_t) C::kSLd;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                *reinterpret_cast<float2*>(sx_own + (size_t) g * (size_t) C::kSLd + nt * 8 + 2 * tq) =
                    make_float2(s[nt][0], s[nt][1]);
                *reinterpret_cast<float2*>(sx_own + (size_t) (g + 8) * (size_t) C::kSLd + nt * 8 + 2 * tq) =
                    make_float2(s[nt][2], s[nt][3]);
            }
            bar_sync(1 + rg, C::DS * 32);
        }

        unsigned pa[4];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int rlo_e = (a.swa && a.window > 0) ? max(0, rpos[e] - a.window + 1) : 0;
            float v[2][2];
            float mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    float x = s[nt][2 * e + c];
                    if constexpr (C::DS > 1) {
                        const float* sx_grp = Sx + (size_t) rg * (size_t) C::DS * 16u * (size_t) C::kSLd;
                        const size_t off = (size_t) (g + 8 * e) * (size_t) C::kSLd + (size_t) (nt * 8 + 2 * tq + c);
                        x = sx_grp[off];
#pragma unroll
                        for (int d = 1; d < C::DS; ++d) x += sx_grp[(size_t) d * 16u * (size_t) C::kSLd + off];
                    }
                    const int key = tile * kKeys + nt * 8 + 2 * tq + c;
                    const bool ok = (key >= rlo_e && key <= rhi[e]);
                    v[nt][c] = ok ? (x * kLog2e) : -INFINITY;
                    mx = fmaxf(mx, v[nt][c]);
                }
            }
            mx = quad_max(mx);
            const float mn = fmaxf(m[e], mx);
            const float corr = (m[e] == -INFINITY || mn == -INFINITY) ? 1.0f : exp2f(m[e] - mn);
            const float p00 = (v[0][0] == -INFINITY) ? 0.0f : exp2f(v[0][0] - mn);
            const float p01 = (v[0][1] == -INFINITY) ? 0.0f : exp2f(v[0][1] - mn);
            const float p10 = (v[1][0] == -INFINITY) ? 0.0f : exp2f(v[1][0] - mn);
            const float p11 = (v[1][1] == -INFINITY) ? 0.0f : exp2f(v[1][1] - mn);
            pa[e]     = pack_h2(p00, p01);
            pa[e + 2] = pack_h2(p10, p11);
            l[e] = l[e] * corr + (p00 + p01 + p10 + p11);
            m[e] = mn;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                o[dt][2 * e] *= corr;
                o[dt][2 * e + 1] *= corr;
            }
        }

#pragma unroll
        for (int dt = 0; dt < NT; dt += 2) {
            unsigned b0, b1, b2, b3;
            ldsm_x4_t(b0, b1, b2, b3,
                      Vt + (size_t) (lane & 15) * (size_t) C::kLd +
                          (size_t) (ds * C::SW + dt * 8 + (lane >> 4) * 8));
            mma16816_sm75(o[dt], pa, b0, b1);
            mma16816_sm75(o[dt + 1], pa, b2, b3);
        }
        __syncthreads();
    }

#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = quad_sum(l[e]);
        const int rr = rg * 16 + g + 8 * e;
        const int row = first + rr % P;
        if (row > last) continue;
        const int rhead_e = h * G + rr / P;
        const float inv = (L > 0.0f) ? (1.0f / L) : 0.0f;
        float* out = a.att_out + ((size_t) row * (size_t) a.H + (size_t) rhead_e) * (size_t) HD +
                     (size_t) (ds * C::SW + 2 * tq);
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            *reinterpret_cast<float2*>(out + dt * 8) = make_float2(o[dt][2 * e] * inv, o[dt][2 * e + 1] * inv);
        }
    }
}

#else

template <int HD, int RG, int NS, KvType T, bool KEQV, bool FUSED_KEQV = false, bool HAS_SPANS = false>
__global__ void k_prefill_attn_fa2_sm75(const Fa2Args) {}

#endif

// Portable SIMT fallback for GTX 16xx (sm_75 without Tensor Cores), < sm_75, or SLENDER_NO_TC=1 (zero MMA, ~2 KiB SMEM).
template <int HD, KvType T, bool KEQV, bool FUSED_KEQV = false, bool HAS_SPANS = false>
__global__ void __launch_bounds__(128) k_prefill_attn_fa2_simt(const Fa2Args a) {
    constexpr int kElems = HD / 128;   // 2 for HD=256, 4 for HD=512
    constexpr int kHalf = HD / 2;
    __shared__ float s_red[4];

    const int row = (int) blockIdx.x;
    const int qh = (int) blockIdx.y;
    if (row >= a.n_tok || qh >= a.H) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int G = a.H / a.kv.n_kv;
    const int h = qh / G;
    const int pos = a.pos0 + row;
    const int n_total = a.pos0 + a.n_tok;

    int rhi = pos;
    if constexpr (HAS_SPANS) {
        for (int sp = 0; sp < a.n_spans; ++sp) {
            if (pos >= a.span_start[sp] && pos < a.span_end[sp]) {
                rhi = min(a.span_end[sp] - 1, n_total - 1);
                break;
            }
        }
    }
    const int rlo = (a.swa && a.window > 0) ? max(0, pos - a.window + 1) : 0;

    const __half* q_ptr = a.q16 + ((size_t) row * (size_t) a.H + (size_t) qh) * (size_t) HD;
    float qv[kElems], ov[kElems];
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
        qv[i] = __half2float(q_ptr[tid + i * 128]);
        ov[i] = 0.0f;
    }

    float m = -INFINITY;
    float l = 0.0f;

    for (int key = rlo; key <= rhi; ++key) {
        const int cell = a.kv.ring ? (key % a.kv.cap) : key;
        const size_t kv_base = ((size_t) h * (size_t) a.kv.cap + (size_t) cell) * (size_t) HD;
        float kv_v[kElems], kv_k[kElems];

        if constexpr (FUSED_KEQV && KEQV) {
            constexpr int kPairs = kHalf / 128;   // 1 for HD=256, 2 for HD=512
#pragma unroll
            for (int p = 0; p < kPairs; ++p) {
                const int d = tid + p * 128;
                const float v0 = kv_get(T, a.kv.v, kv_base + (size_t) d);
                const float v1 = kv_get(T, a.kv.v, kv_base + (size_t) (d + kHalf));
                kv_v[p] = v0;
                kv_v[p + kPairs] = v1;
                float a0 = v0 * a.k_norm[d];
                float b0 = v1 * a.k_norm[d + kHalf];
                if (a.rope_lo != nullptr && a.rope_hi != nullptr && d < a.rope_pairs) {
                    float cs, sn;
                    rope_cs(a.rope_lo, a.rope_hi, a.rope_pairs, key, d, cs, sn);
                    const float ka = fmaf(a0, cs, -b0 * sn);
                    const float kb = fmaf(a0, sn,  b0 * cs);
                    a0 = ka;
                    b0 = kb;
                }
                kv_k[p] = a0;
                kv_k[p + kPairs] = b0;
            }
        } else if constexpr (KEQV) {
            const __half* k_ptr = a.k16 + ((size_t) h * (size_t) n_total + (size_t) key) * (size_t) HD;
#pragma unroll
            for (int i = 0; i < kElems; ++i) {
                const int d = tid + i * 128;
                kv_k[i] = __half2float(k_ptr[d]);
                kv_v[i] = kv_get(T, a.kv.v, kv_base + (size_t) d);
            }
        } else {
            const bool k_from_chunk = (key >= a.pos0) && (a.k16 != nullptr);
            const bool v_from_chunk = (key >= a.pos0) && (a.v16 != nullptr);
            const __half* kc_ptr = k_from_chunk ? (a.k16 + ((size_t) h * (size_t) a.n_tok + (size_t) (key - a.pos0)) * (size_t) HD) : nullptr;
            const __half* vc_ptr = v_from_chunk ? (a.v16 + ((size_t) h * (size_t) a.n_tok + (size_t) (key - a.pos0)) * (size_t) HD) : nullptr;
#pragma unroll
            for (int i = 0; i < kElems; ++i) {
                const int d = tid + i * 128;
                kv_k[i] = k_from_chunk ? __half2float(kc_ptr[d]) : kv_get(T, a.kv.k, kv_base + (size_t) d);
                kv_v[i] = v_from_chunk ? __half2float(vc_ptr[d]) : kv_get(T, a.kv.v, kv_base + (size_t) d);
            }
        }

        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < kElems; ++i) dot = fmaf(qv[i], kv_k[i], dot);
        dot = warp_sum_f32(dot);
        if (lane == 0) s_red[warp] = dot;
        __syncthreads();
        const float sc = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) * kLog2e;
        const float mn = fmaxf(m, sc);
        const float corr = (m == -INFINITY) ? 0.0f : exp2f(m - mn);
        const float p = exp2f(sc - mn);
        l = l * corr + p;
        m = mn;
#pragma unroll
        for (int i = 0; i < kElems; ++i) ov[i] = fmaf(p, kv_v[i], ov[i] * corr);
        __syncthreads();
    }

    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* out = a.att_out + ((size_t) row * (size_t) a.H + (size_t) qh) * (size_t) HD;
#pragma unroll
    for (int i = 0; i < kElems; ++i) out[tid + i * 128] = ov[i] * inv;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ void mma16816(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(ok ? 16 : 0));
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_wait_0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

template <int HD, int RG, int NS, KvType T, bool KEQV, bool FUSED_KEQV = false, bool HAS_SPANS = false>
__global__ void __launch_bounds__(Fa2Cfg<HD, RG, NS>::kThreads, (HD == 256 ? 2 : 1))
k_prefill_attn_fa2(const Fa2Args a) {
    using C = Fa2Cfg<HD, RG, NS>;
    constexpr int KS = C::SW / 16;   // 16-dim K steps per slice
    constexpr int NT = C::SW / 8;    // 8-dim V output tiles per slice
    constexpr int kChunksPerRow = HD / 8;

    extern __shared__ __align__(16) uint8_t sm[];
    __half* sm_tiles = reinterpret_cast<__half*>(sm);
    float* Sx = reinterpret_cast<float*>(sm + C::kTileBytes);

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rg = warp / C::DS;
    const int ds = warp % C::DS;
    const int g = lane >> 2;
    const int tq = lane & 3;

    const int n_kv = a.kv.n_kv;
    const int G = a.H / n_kv;
    const int P = C::kRows / G;

    // Interleaved reversed scheduling: longest causal tiles launch FIRST across all KV heads,
    // eliminating tail waves on both 60-SM sm_89 and 36-SM sm_120 while preserving L2 KV reuse.
    const int cta = (int) blockIdx.y * (int) gridDim.x + (int) blockIdx.x;
    const int pos_blk = (int) gridDim.x - 1 - (cta / n_kv);
    const int h = cta % n_kv;

    const int first = pos_blk * P;
    const int last = min(first + P, a.n_tok) - 1;
    int kmax = a.pos0 + last;
    if constexpr (HAS_SPANS) {
        const int q_lo = a.pos0 + first;
        const int q_hi = a.pos0 + last;
        for (int sp = 0; sp < a.n_spans; ++sp) {
            const int ss = a.span_start[sp];
            const int se = a.span_end[sp];
            if (q_lo < se && q_hi >= ss) {
                kmax = max(kmax, se - 1);
            }
        }
        kmax = min(kmax, a.pos0 + a.n_tok - 1);
    }
    const int kmin = (a.swa && a.window > 0) ? max(0, a.pos0 + first - a.window + 1) : 0;

    // Load Q fragments directly from FP16 `q16` ([n_tok][H][HD]) into MMA A registers.
    // Recompute rrow/rhead/rok in epilogue instead of keeping 6 extra regs live across the tile loop.
    unsigned qf[KS][4];
    int rpos[2];
    int rhi[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int rr = rg * 16 + g + 8 * e;
        const int row = first + rr % P;
        const int rrow_e = (row <= last) ? row : last;
        const int rhead_e = h * G + rr / P;
        const int p_e = a.pos0 + rrow_e;
        rpos[e] = p_e;
        int hi_e = p_e;
        if constexpr (HAS_SPANS) {
            for (int sp = 0; sp < a.n_spans; ++sp) {
                if (p_e >= a.span_start[sp] && p_e < a.span_end[sp]) {
                    hi_e = min(a.span_end[sp] - 1, a.pos0 + a.n_tok - 1);
                    break;
                }
            }
        }
        rhi[e] = hi_e;
        const __half* q_ptr = a.q16 + ((size_t) rrow_e * (size_t) a.H + (size_t) rhead_e) * (size_t) HD +
                              (size_t) (ds * C::SW + 2 * tq);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            qf[ks][e]     = *reinterpret_cast<const unsigned*>(q_ptr + ks * 16);
            qf[ks][e + 2] = *reinterpret_cast<const unsigned*>(q_ptr + ks * 16 + 8);
        }
    }

    const int t0 = kmin / kKeys;
    const int t1 = kmax / kKeys;
    const int n_total = a.pos0 + a.n_tok;

    // Double-buffered tile loader into SMEM stage `buf` (Kt[buf], Vt[buf]).
    const size_t kv_row_b = kv_row_bytes_dev<T>(HD);
    const auto stage_tile = [&](int tile, int buf) {
        __half* kt = sm_tiles + (size_t) buf * 2u * (size_t) kKeys * (size_t) C::kLd;
        __half* vt = kt + (size_t) kKeys * (size_t) C::kLd;
        constexpr int kPerMat = kKeys * kChunksPerRow;

        if constexpr (FUSED_KEQV && KEQV && HD == 512) {
            // Fused on-the-fly global k_eq_v (HD=512, 512 threads = 16 warps = 1 warp per key row):
            // 1 coalesced read of `kv.v` produces BOTH `vt` and `kt = rope(V * k_norm)` (0-ULP identical to
            // `k_prefill_derive_k16_512`), eliminating `d_k16_full` (100-300 MiB VRAM) and O(N^2) re-derivation!
            // Processes 2 dims per iteration to keep temporary live regs minimal (0 bytes local spill).
            const int j = tid >> 5;
            const int ln = tid & 31;
            const int key = tile * kKeys + j;
            const bool ok = (key >= kmin && key <= kmax);
            const int d0 = ln * 8;
            __half* vt_lo = vt + (size_t) j * (size_t) C::kLd + d0;
            __half* vt_hi = vt_lo + 256;
            __half* kt_lo = kt + (size_t) j * (size_t) C::kLd + d0;
            __half* kt_hi = kt_lo + 256;
            if (ok) {
                const int cell = a.kv.ring ? (key % a.kv.cap) : key;
                const size_t row_idx = (size_t) h * (size_t) a.kv.cap + (size_t) cell;
                constexpr size_t kHalfBytes = kv_slice256_bytes<T>();
                const uint8_t* row_ptr = reinterpret_cast<const uint8_t*>(a.kv.v) + row_idx * (2u * kHalfBytes);

                const bool do_rope = (a.rope_lo != nullptr && a.rope_hi != nullptr && d0 < a.rope_pairs);
                __half2* vt_lo2 = reinterpret_cast<__half2*>(vt_lo);
                __half2* vt_hi2 = reinterpret_cast<__half2*>(vt_hi);
                __half2* kt_lo2 = reinterpret_cast<__half2*>(kt_lo);
                __half2* kt_hi2 = reinterpret_cast<__half2*>(kt_hi);
#pragma unroll 1
                for (int q = 0; q < 4; ++q) {
                    const int d = d0 + q * 2;
                    const float2 f_lo = kv_load_2_f32<T>(row_ptr, d);
                    const float2 f_hi = kv_load_2_f32<T>(row_ptr + kHalfBytes, d);
                    vt_lo2[q] = __floats2half2_rn(f_lo.x, f_lo.y);
                    vt_hi2[q] = __floats2half2_rn(f_hi.x, f_hi.y);
                    const float2 kn_lo = *reinterpret_cast<const float2*>(a.k_norm + d);
                    const float2 kn_hi = *reinterpret_cast<const float2*>(a.k_norm + 256 + d);
                    float a0 = f_lo.x * kn_lo.x;
                    float a1 = f_lo.y * kn_lo.y;
                    float b0 = f_hi.x * kn_hi.x;
                    float b1 = f_hi.y * kn_hi.y;
                    if (do_rope) {
                        if (d < a.rope_pairs) {
                            float cs, sn;
                            rope_cs(a.rope_lo, a.rope_hi, a.rope_pairs, key, d, cs, sn);
                            const float ka = fmaf(a0, cs, -b0 * sn);
                            const float kb = fmaf(a0, sn,  b0 * cs);
                            a0 = ka;
                            b0 = kb;
                        }
                        if (d + 1 < a.rope_pairs) {
                            float cs, sn;
                            rope_cs(a.rope_lo, a.rope_hi, a.rope_pairs, key, d + 1, cs, sn);
                            const float ka = fmaf(a1, cs, -b1 * sn);
                            const float kb = fmaf(a1, sn,  b1 * cs);
                            a1 = ka;
                            b1 = kb;
                        }
                    }
                    kt_lo2[q] = __floats2half2_rn(a0, a1);
                    kt_hi2[q] = __floats2half2_rn(b0, b1);
                }
            } else {
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(vt_lo) = z4;
                *reinterpret_cast<uint4*>(vt_hi) = z4;
                *reinterpret_cast<uint4*>(kt_lo) = z4;
                *reinterpret_cast<uint4*>(kt_hi) = z4;
            }
        } else if constexpr (KEQV) {
            // Global k_eq_v: K is always contiguous FP16 in `a.k16` ([n_kv][n_total][HD]); V is in `a.kv.v`.
            if constexpr (T == KvType::F16) {
#pragma unroll 1
                for (int i = tid; i < 2 * kPerMat; i += C::kThreads) {
                    const bool isv = (i >= kPerMat);
                    const int rem = isv ? (i - kPerMat) : i;
                    const int j = rem / kChunksPerRow;
                    const int c = rem - j * kChunksPerRow;
                    const int key = tile * kKeys + j;
                    const bool ok = (key >= kmin && key <= kmax);
                    if (!isv) {
                        const __half* src = a.k16 + ((size_t) h * (size_t) n_total + (size_t) (ok ? key : 0)) * (size_t) HD + 8 * c;
                        cp16(kt + (size_t) j * (size_t) C::kLd + 8 * c, src, ok);
                    } else {
                        const int cell = ok ? (a.kv.ring ? (key % a.kv.cap) : key) : 0;
                        const __half* src = reinterpret_cast<const __half*>(a.kv.v) +
                                            ((size_t) h * (size_t) a.kv.cap + (size_t) cell) * (size_t) HD + 8 * c;
                        cp16(vt + (size_t) j * (size_t) C::kLd + 8 * c, src, ok);
                    }
                }
            } else {
                // K via cp.async, V via coalesced vectorized convert -> SMEM `vt`
#pragma unroll 1
                for (int i = tid; i < kPerMat; i += C::kThreads) {
                    const int j = i / kChunksPerRow;
                    const int c = i - j * kChunksPerRow;
                    const int key = tile * kKeys + j;
                    const bool ok = (key >= kmin && key <= kmax);
                    const __half* ksrc = a.k16 + ((size_t) h * (size_t) n_total + (size_t) (ok ? key : 0)) * (size_t) HD + 8 * c;
                    cp16(kt + (size_t) j * (size_t) C::kLd + 8 * c, ksrc, ok);

                    uint4 vpack = make_uint4(0u, 0u, 0u, 0u);
                    if (ok) {
                        const int cell = a.kv.ring ? (key % a.kv.cap) : key;
                        const uint8_t* vrow = reinterpret_cast<const uint8_t*>(a.kv.v) +
                                              ((size_t) h * (size_t) a.kv.cap + (size_t) cell) * kv_row_b;
                        vpack = kv_load_8_as_f16<T>(vrow, c);
                    }
                    *reinterpret_cast<uint4*>(vt + (size_t) j * (size_t) C::kLd + 8 * c) = vpack;
                }
            }
        } else {
            // SWA / separate K and V: keys < pos0 from `kv.k`/`kv.v`, keys >= pos0 from `k16_chunk`/`v16_chunk` (if provided).
            const bool all_chunk = (tile * kKeys >= a.pos0) && (a.k16 != nullptr) && (a.v16 != nullptr);
            if (all_chunk || T == KvType::F16) {
#pragma unroll 1
                for (int i = tid; i < 2 * kPerMat; i += C::kThreads) {
                    const bool isv = (i >= kPerMat);
                    const int rem = isv ? (i - kPerMat) : i;
                    const int j = rem / kChunksPerRow;
                    const int c = rem - j * kChunksPerRow;
                    const int key = tile * kKeys + j;
                    const bool ok = (key >= kmin && key <= kmax);
                    const bool from_chunk = ok && (key >= a.pos0) && (isv ? (a.v16 != nullptr) : (a.k16 != nullptr));
                    const __half* src = nullptr;
                    if (from_chunk) {
                        const __half* base = isv ? a.v16 : a.k16;
                        src = base + ((size_t) h * (size_t) a.n_tok + (size_t) (key - a.pos0)) * (size_t) HD + 8 * c;
                    } else {
                        const int cell = ok ? (a.kv.ring ? (key % a.kv.cap) : key) : 0;
                        const void* base = isv ? a.kv.v : a.kv.k;
                        src = reinterpret_cast<const __half*>(base) +
                              ((size_t) h * (size_t) a.kv.cap + (size_t) cell) * (size_t) HD + 8 * c;
                    }
                    cp16((isv ? vt : kt) + (size_t) j * (size_t) C::kLd + 8 * c, src, ok);
                }
            } else {
#pragma unroll 1
                for (int i = tid; i < 2 * kPerMat; i += C::kThreads) {
                    const bool isv = (i >= kPerMat);
                    const int rem = isv ? (i - kPerMat) : i;
                    const int j = rem / kChunksPerRow;
                    const int c = rem - j * kChunksPerRow;
                    const int key = tile * kKeys + j;
                    const bool ok = (key >= kmin && key <= kmax);
                    uint4 pack = make_uint4(0u, 0u, 0u, 0u);
                    if (ok) {
                        const bool from_chunk = (key >= a.pos0) && (isv ? (a.v16 != nullptr) : (a.k16 != nullptr));
                        if (from_chunk) {
                            const __half* base = isv ? a.v16 : a.k16;
                            pack = *reinterpret_cast<const uint4*>(
                                base + ((size_t) h * (size_t) a.n_tok + (size_t) (key - a.pos0)) * (size_t) HD + 8 * c);
                        } else {
                            const int cell = a.kv.ring ? (key % a.kv.cap) : key;
                            const void* base = isv ? a.kv.v : a.kv.k;
                            const uint8_t* row_ptr = reinterpret_cast<const uint8_t*>(base) +
                                                     ((size_t) h * (size_t) a.kv.cap + (size_t) cell) * kv_row_b;
                            pack = kv_load_8_as_f16<T>(row_ptr, c);
                        }
                    }
                    *reinterpret_cast<uint4*>((isv ? vt : kt) + (size_t) j * (size_t) C::kLd + 8 * c) = pack;
                }
            }
        }
    };

    float o[NT][4];
#pragma unroll
    for (int dt = 0; dt < NT; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};

    // Prologue: prime stage 0
    stage_tile(t0, 0);
    if constexpr (!FUSED_KEQV) cp_commit();

    for (int tile = t0; tile <= t1; ++tile) {
        const int buf = (tile - t0) & 1;
        if constexpr (!FUSED_KEQV) cp_wait_0();
        __syncthreads();

        // Prefetch next tile into `buf ^ 1` while computing MMA on `buf` (1 __syncthreads() per tile).
        if (tile < t1) {
            stage_tile(tile + 1, buf ^ 1);
            if constexpr (!FUSED_KEQV) cp_commit();
        }

        const __half* Kt = sm_tiles + (size_t) buf * 2u * (size_t) kKeys * (size_t) C::kLd;
        const __half* Vt = Kt + (size_t) kKeys * (size_t) C::kLd;

        // Q * K^T partial scores for this slice
        float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            unsigned b0, b1, b2, b3;
            ldsm_x4(b0, b1, b2, b3,
                    Kt + (size_t) ((lane & 7) + ((lane >> 4) << 3)) * (size_t) C::kLd +
                        (size_t) (ds * C::SW + ks * 16 + ((lane >> 3) & 1) * 8));
            mma16816(s[0], qf[ks], b0, b1);
            mma16816(s[1], qf[ks], b2, b3);
        }

        // Cross-slice score reduction (exact ascending slice order)
        if constexpr (C::DS > 1) {
            float* sx_own = Sx + (size_t) (rg * C::DS + ds) * 16u * (size_t) C::kSLd;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                *reinterpret_cast<float2*>(sx_own + (size_t) g * (size_t) C::kSLd + nt * 8 + 2 * tq) =
                    make_float2(s[nt][0], s[nt][1]);
                *reinterpret_cast<float2*>(sx_own + (size_t) (g + 8) * (size_t) C::kSLd + nt * 8 + 2 * tq) =
                    make_float2(s[nt][2], s[nt][3]);
            }
            bar_sync(1 + rg, C::DS * 32);
        }

        // Online base-2 FP32 softmax (scale = 1.0), packing `pa` directly per row to minimize register pressure
        unsigned pa[4];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int rlo_e = (a.swa && a.window > 0) ? max(0, rpos[e] - a.window + 1) : 0;
            float v[2][2];
            float mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    float x = s[nt][2 * e + c];
                    if constexpr (C::DS > 1) {
                        const float* sx_grp = Sx + (size_t) rg * (size_t) C::DS * 16u * (size_t) C::kSLd;
                        const size_t off = (size_t) (g + 8 * e) * (size_t) C::kSLd + (size_t) (nt * 8 + 2 * tq + c);
                        x = sx_grp[off];
#pragma unroll
                        for (int d = 1; d < C::DS; ++d) x += sx_grp[(size_t) d * 16u * (size_t) C::kSLd + off];
                    }
                    const int key = tile * kKeys + nt * 8 + 2 * tq + c;
                    const bool ok = (key >= rlo_e && key <= rhi[e]);
                    v[nt][c] = ok ? (x * kLog2e) : -INFINITY;
                    mx = fmaxf(mx, v[nt][c]);
                }
            }
            mx = quad_max(mx);
            const float mn = fmaxf(m[e], mx);
            const float corr = (m[e] == -INFINITY || mn == -INFINITY) ? 1.0f : exp2f(m[e] - mn);
            const float p00 = (v[0][0] == -INFINITY) ? 0.0f : exp2f(v[0][0] - mn);
            const float p01 = (v[0][1] == -INFINITY) ? 0.0f : exp2f(v[0][1] - mn);
            const float p10 = (v[1][0] == -INFINITY) ? 0.0f : exp2f(v[1][0] - mn);
            const float p11 = (v[1][1] == -INFINITY) ? 0.0f : exp2f(v[1][1] - mn);
            pa[e]     = pack_h2(p00, p01);
            pa[e + 2] = pack_h2(p10, p11);
            l[e] = l[e] * corr + (p00 + p01 + p10 + p11);
            m[e] = mn;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                o[dt][2 * e] *= corr;
                o[dt][2 * e + 1] *= corr;
            }
        }

        // P * V accumulation into FP32 output registers
#pragma unroll
        for (int dt = 0; dt < NT; dt += 2) {
            unsigned b0, b1, b2, b3;
            ldsm_x4_t(b0, b1, b2, b3,
                      Vt + (size_t) (lane & 15) * (size_t) C::kLd +
                          (size_t) (ds * C::SW + dt * 8 + (lane >> 4) * 8));
            mma16816(o[dt], pa, b0, b1);
            mma16816(o[dt + 1], pa, b2, b3);
        }
    }

    // Epilogue: normalize and store FP32 `att_out` ([n_tok][H][HD])
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = quad_sum(l[e]);
        const int rr = rg * 16 + g + 8 * e;
        const int row = first + rr % P;
        if (row > last) continue;
        const int rhead_e = h * G + rr / P;
        const float inv = (L > 0.0f) ? (1.0f / L) : 0.0f;
        float* out = a.att_out + ((size_t) row * (size_t) a.H + (size_t) rhead_e) * (size_t) HD +
                     (size_t) (ds * C::SW + 2 * tq);
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            *reinterpret_cast<float2*>(out + dt * 8) = make_float2(o[dt][2 * e] * inv, o[dt][2 * e + 1] * inv);
        }
    }
}

#else

template <int HD, int RG, int NS, KvType T, bool KEQV, bool FUSED_KEQV = false, bool HAS_SPANS = false>
__global__ void k_prefill_attn_fa2(const Fa2Args) {}

#endif

// Per-device FA2 path: 3 = sm_80+ double-buffered cp.async+m16n8k16, 2 = sm_75 single-buffered m16n8k8 x2, 1 = portable SIMT.
int fa2_arch_tier(int dev, size_t sm80_smem) {
#if defined(SLENDER_USE_HIP)
    return 1;   // the portable SIMT path: both tensor-core tiers are NVIDIA assembly
#endif
    static int tier_cc[64] = {};   // 0 unknown, 1 SIMT, 2 sm_75 TC, 3 sm_80+ TC
    static int optin_smem[64] = {};
    if (dev < 0 || dev >= 64) return 1;
    if (tier_cc[dev] == 0) {
        int t = 1;
        int smem = 49152;
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            const int maj = slender::cc_major_of(prop.major);
            const int minr = slender::cc_minor_of(prop.minor);
            const int cc = maj * 10 + minr;
            int raw_smem = 0;
            if (cudaDeviceGetAttribute(&raw_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && raw_smem > 0) {
                smem = slender::smem_optin_of(raw_smem);
            } else {
                (void) cudaGetLastError();
                smem = slender::smem_optin_of(49152);
            }
            if (!slender::core::tc_disabled_by_env()) {
                if (maj >= 8) t = 3;
                else if (cc == 75 && !slender::core::is_turing_non_tc_name(prop.name)) t = 2;
            }
        } else {
            (void) cudaGetLastError();
        }
        optin_smem[dev] = smem;
        tier_cc[dev] = t;
    }
    if (tier_cc[dev] == 3 && (size_t) optin_smem[dev] >= sm80_smem) return 3;
    if (tier_cc[dev] >= 2) return 2;
    return 1;
}

template <int HD, int RG, int NS, KvType T, bool KEQV, bool FUSED_KEQV = false, bool HAS_SPANS = false>
void launch_fa2_typed(const Fa2Args& a, cudaStream_t st) {
    int dev = 0;
    G4PF_CK(cudaGetDevice(&dev));
    const int tier = fa2_arch_tier(dev, Fa2Cfg<HD, RG, NS>::kSmemBytes);

    if (tier == 3) {
        using C = Fa2Cfg<HD, RG, NS>;
        const int G = a.H / a.kv.n_kv;
        const int P = C::kRows / G;
        const dim3 grid((unsigned) ((a.n_tok + P - 1) / P), (unsigned) a.kv.n_kv);
        static bool sized80[64] = {};
        if (dev >= 0 && dev < 64 && !sized80[dev]) {
            if constexpr (C::kSmemBytes > 48u * 1024u) {
                G4PF_CK(cudaFuncSetAttribute(k_prefill_attn_fa2<HD, RG, NS, T, KEQV, FUSED_KEQV, HAS_SPANS>,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int) C::kSmemBytes));
            }
            sized80[dev] = true;
        }
        k_prefill_attn_fa2<HD, RG, NS, T, KEQV, FUSED_KEQV, HAS_SPANS><<<grid, C::kThreads, C::kSmemBytes, st>>>(a);
    } else if (tier == 2) {
        using C75 = Fa2CfgSm75<HD, RG, NS>;
        const int G = a.H / a.kv.n_kv;
        const int P = C75::kRows / G;
        const dim3 grid((unsigned) ((a.n_tok + P - 1) / P), (unsigned) a.kv.n_kv);
        static bool sized75[64] = {};
        if (dev >= 0 && dev < 64 && !sized75[dev]) {
            if constexpr (C75::kSmemBytes > 48u * 1024u) {
                G4PF_CK(cudaFuncSetAttribute(k_prefill_attn_fa2_sm75<HD, RG, NS, T, KEQV, FUSED_KEQV, HAS_SPANS>,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int) C75::kSmemBytes));
            }
            sized75[dev] = true;
        }
        k_prefill_attn_fa2_sm75<HD, RG, NS, T, KEQV, FUSED_KEQV, HAS_SPANS><<<grid, C75::kThreads, C75::kSmemBytes, st>>>(a);
    } else {
        const dim3 grid((unsigned) a.n_tok, (unsigned) a.H);
        k_prefill_attn_fa2_simt<HD, T, KEQV, FUSED_KEQV, HAS_SPANS><<<grid, 128, 0, st>>>(a);
    }
    G4PF_CK(cudaGetLastError());
}

template <int HD, int RG, int NS, bool KEQV, bool FUSED_KEQV = false, bool HAS_SPANS = false>
void dispatch_fa2_kvtype(const Fa2Args& a, cudaStream_t st) {
    switch (a.kv.type) {
    case KvType::F32:  launch_fa2_typed<HD, RG, NS, KvType::F32,  KEQV, FUSED_KEQV, HAS_SPANS>(a, st); break;
    case KvType::F16:  launch_fa2_typed<HD, RG, NS, KvType::F16,  KEQV, FUSED_KEQV, HAS_SPANS>(a, st); break;
    case KvType::Fp8:  launch_fa2_typed<HD, RG, NS, KvType::Fp8,  KEQV, FUSED_KEQV, HAS_SPANS>(a, st); break;
    case KvType::Q8_0: launch_fa2_typed<HD, RG, NS, KvType::Q8_0, KEQV, FUSED_KEQV, HAS_SPANS>(a, st); break;
    }
}

}  // namespace

// ---- Public API ---------------------------------------------------------------------------------------------------

void prefill_derive_k16(const G4KvLayer& kv, int n_total, const float* k_norm,
                        const float2* rope_lo, const float2* rope_hi, int rope_pairs,
                        void* k16_buf, void* stream) {
    if (n_total <= 0 || kv.n_kv <= 0) return;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    __half* dst = reinterpret_cast<__half*>(k16_buf);
    if (kv.hd == 512) {
        const dim3 grid((unsigned) ((n_total + 3) / 4), (unsigned) kv.n_kv);
        switch (kv.type) {
        case KvType::F32:
            k_prefill_derive_k16_512<KvType::F32><<<grid, 128, 0, st>>>(kv, n_total, k_norm, rope_lo, rope_hi, rope_pairs, dst);
            break;
        case KvType::F16:
            k_prefill_derive_k16_512<KvType::F16><<<grid, 128, 0, st>>>(kv, n_total, k_norm, rope_lo, rope_hi, rope_pairs, dst);
            break;
        case KvType::Fp8:
            k_prefill_derive_k16_512<KvType::Fp8><<<grid, 128, 0, st>>>(kv, n_total, k_norm, rope_lo, rope_hi, rope_pairs, dst);
            break;
        case KvType::Q8_0:
            k_prefill_derive_k16_512<KvType::Q8_0><<<grid, 128, 0, st>>>(kv, n_total, k_norm, rope_lo, rope_hi, rope_pairs, dst);
            break;
        }
    } else {
        const dim3 grid((unsigned) n_total, (unsigned) kv.n_kv);
        switch (kv.type) {
        case KvType::F32:
            k_prefill_derive_k16_generic<KvType::F32><<<grid, 128, 0, st>>>(kv, n_total, k_norm, rope_lo, rope_hi, rope_pairs, dst);
            break;
        case KvType::F16:
            k_prefill_derive_k16_generic<KvType::F16><<<grid, 128, 0, st>>>(kv, n_total, k_norm, rope_lo, rope_hi, rope_pairs, dst);
            break;
        case KvType::Fp8:
            k_prefill_derive_k16_generic<KvType::Fp8><<<grid, 128, 0, st>>>(kv, n_total, k_norm, rope_lo, rope_hi, rope_pairs, dst);
            break;
        case KvType::Q8_0:
            k_prefill_derive_k16_generic<KvType::Q8_0><<<grid, 128, 0, st>>>(kv, n_total, k_norm, rope_lo, rope_hi, rope_pairs, dst);
            break;
        }
    }
    G4PF_CK(cudaGetLastError());
}

void prefill_qkv_prep(float* q, float* k, float* v,
                      const float* q_norm, const float* k_norm,
                      int n_tok, int pos0, int H, int HKV, int D,
                      const float2* rope_lo, const float2* rope_hi, int rope_pairs,
                      bool k_eq_v, float eps,
                      const G4KvLayer& kv,
                      void* q16_out, void* k16_chunk, void* v16_chunk,
                      void* stream) {
    if (n_tok <= 0) return;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const dim3 grid((unsigned) n_tok, (unsigned) (H + HKV));
    __half* q16 = reinterpret_cast<__half*>(q16_out);
    __half* k16 = reinterpret_cast<__half*>(k16_chunk);
    __half* v16 = reinterpret_cast<__half*>(v16_chunk);

    // For SWA ring layers, defer KV ring commit if writing [pos0, pos0 + n_tok) would overwrite live past slots
    // needed by `prefill_attn_fa2` (which then commits automatically after attention finishes).
    const bool commit_kv = k_eq_v || !kv.ring || (pos0 == 0) || (pos0 + n_tok <= kv.cap) ||
                           (k16 == nullptr) || (v16 == nullptr);

    if (k_eq_v) {
        switch (kv.type) {
        case KvType::F32:
            k_prefill_qkv_prep<KvType::F32, true><<<grid, 128, 0, st>>>(
                q, k, v, q_norm, k_norm, n_tok, pos0, H, HKV, D, rope_lo, rope_hi, rope_pairs, eps, kv, q16, k16, v16, commit_kv);
            break;
        case KvType::F16:
            k_prefill_qkv_prep<KvType::F16, true><<<grid, 128, 0, st>>>(
                q, k, v, q_norm, k_norm, n_tok, pos0, H, HKV, D, rope_lo, rope_hi, rope_pairs, eps, kv, q16, k16, v16, commit_kv);
            break;
        case KvType::Fp8:
            k_prefill_qkv_prep<KvType::Fp8, true><<<grid, 128, 0, st>>>(
                q, k, v, q_norm, k_norm, n_tok, pos0, H, HKV, D, rope_lo, rope_hi, rope_pairs, eps, kv, q16, k16, v16, commit_kv);
            break;
        case KvType::Q8_0:
            k_prefill_qkv_prep<KvType::Q8_0, true><<<grid, 128, 0, st>>>(
                q, k, v, q_norm, k_norm, n_tok, pos0, H, HKV, D, rope_lo, rope_hi, rope_pairs, eps, kv, q16, k16, v16, commit_kv);
            break;
        }
    } else {
        switch (kv.type) {
        case KvType::F32:
            k_prefill_qkv_prep<KvType::F32, false><<<grid, 128, 0, st>>>(
                q, k, v, q_norm, k_norm, n_tok, pos0, H, HKV, D, rope_lo, rope_hi, rope_pairs, eps, kv, q16, k16, v16, commit_kv);
            break;
        case KvType::F16:
            k_prefill_qkv_prep<KvType::F16, false><<<grid, 128, 0, st>>>(
                q, k, v, q_norm, k_norm, n_tok, pos0, H, HKV, D, rope_lo, rope_hi, rope_pairs, eps, kv, q16, k16, v16, commit_kv);
            break;
        case KvType::Fp8:
            k_prefill_qkv_prep<KvType::Fp8, false><<<grid, 128, 0, st>>>(
                q, k, v, q_norm, k_norm, n_tok, pos0, H, HKV, D, rope_lo, rope_hi, rope_pairs, eps, kv, q16, k16, v16, commit_kv);
            break;
        case KvType::Q8_0:
            k_prefill_qkv_prep<KvType::Q8_0, false><<<grid, 128, 0, st>>>(
                q, k, v, q_norm, k_norm, n_tok, pos0, H, HKV, D, rope_lo, rope_hi, rope_pairs, eps, kv, q16, k16, v16, commit_kv);
            break;
        }
    }
    G4PF_CK(cudaGetLastError());
}

void prefill_kv_commit_swa(const G4KvLayer& kv, const void* k16_chunk, const void* v16_chunk,
                           int n_tok, int pos0, void* stream) {
    if (n_tok <= 0 || kv.cap <= 0 || kv.n_kv <= 0) return;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const int n_copy = (std::min)(n_tok, kv.cap);
    const int t_start = n_tok - n_copy;
    const dim3 grid((unsigned) n_copy, (unsigned) kv.n_kv);
    const __half* k16 = reinterpret_cast<const __half*>(k16_chunk);
    const __half* v16 = reinterpret_cast<const __half*>(v16_chunk);

    switch (kv.type) {
    case KvType::F32:  k_prefill_kv_commit_swa<KvType::F32><<<grid, 128, 0, st>>>(kv, k16, v16, n_tok, pos0, t_start); break;
    case KvType::F16:  k_prefill_kv_commit_swa<KvType::F16><<<grid, 128, 0, st>>>(kv, k16, v16, n_tok, pos0, t_start); break;
    case KvType::Fp8:  k_prefill_kv_commit_swa<KvType::Fp8><<<grid, 128, 0, st>>>(kv, k16, v16, n_tok, pos0, t_start); break;
    case KvType::Q8_0: k_prefill_kv_commit_swa<KvType::Q8_0><<<grid, 128, 0, st>>>(kv, k16, v16, n_tok, pos0, t_start); break;
    }
    G4PF_CK(cudaGetLastError());
}

void prefill_attn_fa2(const G4KvLayer& kv, const void* q16, const void* k16_all_or_chunk, const void* v16_chunk,
                      float* att_out, int n_tok, int pos0, int H, int D, int window, bool swa, bool k_eq_v,
                      void* stream,
                      const float* k_norm,
                      const float2* rope_lo, const float2* rope_hi, int rope_pairs,
                      const G4ImageSpan* image_spans, int n_image_spans) {
    if (n_tok <= 0) return;
    if ((D != 256 && D != 512) || kv.n_kv <= 0 || H % kv.n_kv != 0) {
        std::fprintf(stderr, "g4_prefill: unsupported FA2 shape (H=%d, n_kv=%d, D=%d)\n", H, kv.n_kv, D);
        std::exit(1);
    }

    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    Fa2Args a{};
    a.kv = kv;
    a.q16 = reinterpret_cast<const __half*>(q16);
    a.k16 = reinterpret_cast<const __half*>(k16_all_or_chunk);
    a.v16 = reinterpret_cast<const __half*>(v16_chunk);
    a.att_out = att_out;
    a.k_norm = k_norm;
    a.rope_lo = rope_lo;
    a.rope_hi = rope_hi;
    a.rope_pairs = rope_pairs;
    a.n_tok = n_tok;
    a.pos0 = pos0;
    a.H = H;
    a.window = window;
    a.swa = swa;
    a.n_spans = 0;

    // Gemma 4 bidirectional vision attention applies ONLY to SWA window layers (D == 256, !k_eq_v).
    // Global k_eq_v layers (D == 512) and text-only prompts always take the zero-overhead causal path.
    if (swa && !k_eq_v && D == 256 && image_spans != nullptr && n_image_spans > 0) {
        const int q_lo = pos0;
        const int q_hi = pos0 + n_tok;
        for (int i = 0; i < n_image_spans && a.n_spans < kMaxFa2ImageSpans; ++i) {
            const int ss = image_spans[i].start;
            const int se = image_spans[i].end;
            if (se > ss && ss < q_hi && se > q_lo) {
                a.span_start[a.n_spans] = ss;
                a.span_end[a.n_spans] = se;
                ++a.n_spans;
            }
        }
    }

    if (D == 256) {
        if (k_eq_v) {
            dispatch_fa2_kvtype<256, 4, 2, true, false, false>(a, st);
        } else if (a.n_spans > 0) {
            dispatch_fa2_kvtype<256, 4, 2, false, false, true>(a, st);
        } else {
            dispatch_fa2_kvtype<256, 4, 2, false, false, false>(a, st);
        }
    } else {
        if (k_eq_v) {
            if (k16_all_or_chunk == nullptr && k_norm != nullptr) {
                dispatch_fa2_kvtype<512, 4, 4, true, true, false>(a, st);
            } else {
                dispatch_fa2_kvtype<512, 4, 4, true, false, false>(a, st);
            }
        } else {
            dispatch_fa2_kvtype<512, 4, 4, false, false, false>(a, st);
        }
    }

    // Complete deferred SWA ring commit after FA2 has finished reading live past ring slots.
    if (swa && !k_eq_v && kv.ring && pos0 > 0 && (pos0 + n_tok > kv.cap) &&
        k16_all_or_chunk != nullptr && v16_chunk != nullptr && (kv.k != nullptr || kv.v != nullptr)) {
        prefill_kv_commit_swa(kv, k16_all_or_chunk, v16_chunk, n_tok, pos0, stream);
    }
}

}  // namespace slender::models::gemma4::gpu
