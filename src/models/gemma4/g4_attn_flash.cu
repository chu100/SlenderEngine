// src/models/gemma4/g4_attn_flash.cu - Queue 10 Milestone 3 (M3):
// Coalesced GQA Split-K FlashDecoding + In-Register Fused `k_eq_v` + 2-Table `G4RopeTab` (zero trig/pow).
//
// Eliminates:
//   - 16-CTA uncoalesced `k_attn_exact_dev` and its 48 KiB SMEM ceiling at pos >= 12,160
//   - broken serial `attn_split` with per-step cudaMalloc/cudaFree
//   - O(N) `k_derive_range` kernel and 256 MiB - 1 GiB FP32 `kderived` allocation on the fast path
//
// Targets both RTX 4070 Ti (sm_89, 60 SMs, 12 GB) and RTX 5060 Ti (sm_120, 36 SMs, 16 GB):
//   - SWA (hd=256, n_head=16, n_kv=8, gqa=2): 8x8 = 64 CTAs, 2 GQA heads/CTA, 8 warps/CTA
//   - Global k_eq_v (hd=512, n_head=16, n_kv=2, gqa=8): 8x{16,32,64} = 128-512 CTAs, 2 GQA heads/CTA,
//     1 single coalesced read of `kv.v` per key produces BOTH in-register K = rope(V * k_norm) and V,
//     with NEOX partner (d, d+256) co-located in the SAME lane (zero cross-lane shuffle!).
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "g4_fast.hpp"

namespace strata::models::gemma4::gpu {

#define FLCK(x)                                                                                                        \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "g4_flash: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

namespace {

constexpr int kSwaSplits = 8;

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ void rope_cs(const float2* __restrict__ lo, const float2* __restrict__ hi,
                                        int n_pairs, int pos, int pair_idx, float& cs, float& sn) {
    const float2 a = lo[(pos & 255) * n_pairs + pair_idx];
    const float2 b = hi[(pos >> 8) * n_pairs + pair_idx];
    cs = fmaf(a.x, b.x, -a.y * b.y);
    sn = fmaf(a.x, b.y,  a.y * b.x);
}

/// Bytes per 256-dim slice of one KV head row for type `T`.
template <KvType T>
__device__ __forceinline__ constexpr size_t kv_slice256_bytes() {
    if constexpr (T == KvType::F32) return 256u * 4u;        // 1024 B
    else if constexpr (T == KvType::F16) return 256u * 2u;   // 512 B
    else if constexpr (T == KvType::Fp8) return 256u * 1u;   // 256 B
    else return 8u * kQ8BlockBytes;                          // 272 B (8 x 34 B)
}

/// Coalesced warp load of 256 elements (8 contiguous dims per lane: dims `lane*8 .. lane*8 + 7`).
/// For Q8_0: 4 lanes per 32-element block (`blk = lane >> 2`, `sub = lane & 3`), 2-byte aligned loads only.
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
        // Q8_0: 8 blocks x 34 B = 272 B (2-byte aligned). 4 lanes per block, 8 int8s per lane.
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

template <KvType T>
__device__ __forceinline__ void kv_load_256(const void* __restrict__ base, size_t row_idx, int lane, float out[8]) {
    constexpr size_t kRowBytes = kv_slice256_bytes<T>();
    const uint8_t* row_ptr = reinterpret_cast<const uint8_t*>(base) + row_idx * kRowBytes;
    kv_load_slice256<T>(row_ptr, lane, out);
}

template <KvType T>
__device__ __forceinline__ void kv_load_512_halves(const void* __restrict__ base, size_t row_idx, int lane,
                                                   float vlo[8], float vhi[8]) {
    constexpr size_t kHalfBytes = kv_slice256_bytes<T>();
    const uint8_t* row_ptr = reinterpret_cast<const uint8_t*>(base) + row_idx * (2u * kHalfBytes);
    kv_load_slice256<T>(row_ptr, lane, vlo);
    kv_load_slice256<T>(row_ptr + kHalfBytes, lane, vhi);
}

// ---- Kernel 1: SWA Split-K FlashDecoding (hd = 256, separate K/V, 2 GQA heads/CTA) --------------------------------

template <KvType T>
__global__ __launch_bounds__(256, 4) void k_flash_swa_dev(const G4KvLayer kv, const float* __restrict__ q,
                                                          float* __restrict__ part, int n_head, int window,
                                                          int n_splits, const G4StepArgs* __restrict__ d_args,
                                                          int pos_arg) {
    constexpr int D = 256;
    constexpr size_t kPartStride = (size_t) (D + 2);

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int gqa = n_head / kv.n_kv;
    const int groups_per_kv = (gqa + 1) >> 1;
    const int kvh = (int) blockIdx.x / groups_per_kv;
    const int grp = (int) blockIdx.x % groups_per_kv;
    const int h0 = kvh * gqa + grp * 2;
    const int h1 = h0 + 1;
    const bool has_h1 = (grp * 2 + 1) < gqa;
    const int split = (int) blockIdx.y;

    const int pos = d_args ? d_args->pos : pos_arg;
    const int p0 = pos - window + 1 > 0 ? (pos - window + 1) : 0;
    const int n = pos - p0 + 1;
    const int j_beg = (int) (((int64_t) n * split) / n_splits);
    const int j_end = (int) (((int64_t) n * (split + 1)) / n_splits);

    if (j_beg >= j_end) {
        if (tid == 0) {
            float* p_h0 = part + ((size_t) h0 * (size_t) n_splits + (size_t) split) * kPartStride;
            p_h0[0] = -INFINITY;
            p_h0[1] = 0.0f;
            if (has_h1) {
                float* p_h1 = part + ((size_t) h1 * (size_t) n_splits + (size_t) split) * kPartStride;
                p_h1[0] = -INFINITY;
                p_h1[1] = 0.0f;
            }
        }
        return;
    }

    // Load both GQA query heads into registers (16 regs/lane)
    float q0[8], q1[8];
    {
        const float4* pq0 = reinterpret_cast<const float4*>(q + (size_t) h0 * D + (size_t) lane * 8u);
        const float4 a0 = pq0[0];
        const float4 b0 = pq0[1];
        q0[0] = a0.x; q0[1] = a0.y; q0[2] = a0.z; q0[3] = a0.w;
        q0[4] = b0.x; q0[5] = b0.y; q0[6] = b0.z; q0[7] = b0.w;
        if (has_h1) {
            const float4* pq1 = reinterpret_cast<const float4*>(q + (size_t) h1 * D + (size_t) lane * 8u);
            const float4 a1 = pq1[0];
            const float4 b1 = pq1[1];
            q1[0] = a1.x; q1[1] = a1.y; q1[2] = a1.z; q1[3] = a1.w;
            q1[4] = b1.x; q1[5] = b1.y; q1[6] = b1.z; q1[7] = b1.w;
        }
    }

    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float o0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float o1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const size_t head_base = (size_t) kvh * (size_t) kv.cap;
    for (int j = j_beg + warp; j < j_end; j += 8) {
        const int cell = (p0 + j) % kv.cap;
        const size_t row_idx = head_base + (size_t) cell;
        float kr[8];
        kv_load_256<T>(kv.k, row_idx, lane, kr);
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            s0 = fmaf(q0[k], kr[k], s0);
            if (has_h1) s1 = fmaf(q1[k], kr[k], s1);
        }
        s0 = warp_sum_f32(s0);
        if (has_h1) s1 = warp_sum_f32(s1);

        float vr[8];
        kv_load_256<T>(kv.v, row_idx, lane, vr);

        {
            const float m_new = fmaxf(m0, s0);
            const float alpha = (l0 > 0.0f) ? expf(m0 - m_new) : 0.0f;
            const float p = expf(s0 - m_new);
            l0 = fmaf(l0, alpha, p);
            m0 = m_new;
#pragma unroll
            for (int k = 0; k < 8; ++k) o0[k] = fmaf(o0[k], alpha, p * vr[k]);
        }
        if (has_h1) {
            const float m_new = fmaxf(m1, s1);
            const float alpha = (l1 > 0.0f) ? expf(m1 - m_new) : 0.0f;
            const float p = expf(s1 - m_new);
            l1 = fmaf(l1, alpha, p);
            m1 = m_new;
#pragma unroll
            for (int k = 0; k < 8; ++k) o1[k] = fmaf(o1[k], alpha, p * vr[k]);
        }
    }

    // Cross-warp merge inside CTA (8.1 KiB SMEM, exact warp order w = 0..7, 1 head at a time)
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_alpha[8];
    __shared__ float sm_o[8][D];

    // Head 0
    {
        if (lane == 0) {
            sm_m[warp] = m0;
            sm_l[warp] = l0;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) sm_o[warp][lane * 8 + k] = o0[k];
        __syncthreads();
        float* p_h0 = part + ((size_t) h0 * (size_t) n_splits + (size_t) split) * kPartStride;
        if (tid == 0) {
            float M = -INFINITY;
#pragma unroll
            for (int w = 0; w < 8; ++w)
                if (sm_l[w] > 0.0f) M = fmaxf(M, sm_m[w]);
            float L = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (sm_l[w] > 0.0f) {
                    const float a = expf(sm_m[w] - M);
                    sm_alpha[w] = a;
                    L += a * sm_l[w];
                } else {
                    sm_alpha[w] = 0.0f;
                }
            }
            p_h0[0] = M;
            p_h0[1] = L;
        }
        __syncthreads();
        float acc = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) acc = fmaf(sm_alpha[w], sm_o[w][tid], acc);
        p_h0[2 + tid] = acc;
    }

    // Head 1
    if (has_h1) {
        __syncthreads();
        if (lane == 0) {
            sm_m[warp] = m1;
            sm_l[warp] = l1;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) sm_o[warp][lane * 8 + k] = o1[k];
        __syncthreads();
        float* p_h1 = part + ((size_t) h1 * (size_t) n_splits + (size_t) split) * kPartStride;
        if (tid == 0) {
            float M = -INFINITY;
#pragma unroll
            for (int w = 0; w < 8; ++w)
                if (sm_l[w] > 0.0f) M = fmaxf(M, sm_m[w]);
            float L = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (sm_l[w] > 0.0f) {
                    const float a = expf(sm_m[w] - M);
                    sm_alpha[w] = a;
                    L += a * sm_l[w];
                } else {
                    sm_alpha[w] = 0.0f;
                }
            }
            p_h1[0] = M;
            p_h1[1] = L;
        }
        __syncthreads();
        float acc = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) acc = fmaf(sm_alpha[w], sm_o[w][tid], acc);
        p_h1[2 + tid] = acc;
    }
}

// ---- Kernel 2: Global k_eq_v Split-K FlashDecoding (hd = 512, in-register K = rope(V * k_norm)) -------------------

template <KvType T>
__global__ __launch_bounds__(256, 3) void k_flash_global_keqv_dev(
    const G4KvLayer kv, const float* __restrict__ q, const float* __restrict__ k_norm,
    const float2* __restrict__ rope_lo, const float2* __restrict__ rope_hi, int n_pairs,
    float* __restrict__ part, int n_head, int n_splits, const G4StepArgs* __restrict__ d_args, int pos_arg) {
    constexpr int D = 512;
    constexpr size_t kPartStride = (size_t) (D + 2);

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int gqa = n_head / kv.n_kv;
    const int groups_per_kv = (gqa + 1) >> 1;
    const int kvh = (int) blockIdx.x / groups_per_kv;
    const int grp = (int) blockIdx.x % groups_per_kv;
    const int h0 = kvh * gqa + grp * 2;
    const int h1 = h0 + 1;
    const bool has_h1 = (grp * 2 + 1) < gqa;
    const int split = (int) blockIdx.y;

    const int pos = d_args ? d_args->pos : pos_arg;
    const int n = pos + 1;
    const int j_beg = (int) (((int64_t) n * split) / n_splits);
    const int j_end = (int) (((int64_t) n * (split + 1)) / n_splits);

    if (j_beg >= j_end) {
        if (tid == 0) {
            float* p_h0 = part + ((size_t) h0 * (size_t) n_splits + (size_t) split) * kPartStride;
            p_h0[0] = -INFINITY;
            p_h0[1] = 0.0f;
            if (has_h1) {
                float* p_h1 = part + ((size_t) h1 * (size_t) n_splits + (size_t) split) * kPartStride;
                p_h1[0] = -INFINITY;
                p_h1[1] = 0.0f;
            }
        }
        return;
    }

    // Union SMEM (16.1 KiB total): bank-conflict-free transposed q/k_norm during key loop,
    // then cross-warp merge buffer (1 head at a time) after key loop.
    __shared__ union {
        struct {
            float q_lo[2][256];
            float q_hi[2][256];
            float kn_lo[256];
            float kn_hi[256];
        } prep;
        struct {
            float m[8];
            float l[8];
            float o[8][D];
        } merge;
    } smem;
    __shared__ float sm_alpha[8];

    // Stage q and k_norm in lane-major transposed layout [k][lane] -> 0 bank conflicts on inner-loop reads.
    // For non-rotated dims (tid >= n_pairs), pre-multiply k_norm into q so 75% of lanes skip kn loads & FMULs!
    {
        const int dst = (tid & 7) * 32 + (tid >> 3);
        const float kn0 = k_norm[tid];
        const float kn1 = k_norm[tid + 256];
        const float q0_a = q[(size_t) h0 * D + (size_t) tid];
        const float q0_b = q[(size_t) h0 * D + (size_t) (tid + 256)];
        const float q1_a = has_h1 ? q[(size_t) h1 * D + (size_t) tid] : 0.0f;
        const float q1_b = has_h1 ? q[(size_t) h1 * D + (size_t) (tid + 256)] : 0.0f;
        if (tid < n_pairs) {
            smem.prep.kn_lo[dst] = kn0;
            smem.prep.kn_hi[dst] = kn1;
            smem.prep.q_lo[0][dst] = q0_a;
            smem.prep.q_hi[0][dst] = q0_b;
            if (has_h1) {
                smem.prep.q_lo[1][dst] = q1_a;
                smem.prep.q_hi[1][dst] = q1_b;
            }
        } else {
            smem.prep.q_lo[0][dst] = q0_a * kn0;
            smem.prep.q_hi[0][dst] = q0_b * kn1;
            if (has_h1) {
                smem.prep.q_lo[1][dst] = q1_a * kn0;
                smem.prep.q_hi[1][dst] = q1_b * kn1;
            }
        }
    }
    __syncthreads();

    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float o0_lo[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float o0_hi[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float o1_lo[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float o1_hi[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const bool all_turn = (lane * 8 + 7) < n_pairs;
    const bool part_turn = !all_turn && (lane * 8 < n_pairs);
    const size_t head_base = (size_t) kvh * (size_t) kv.cap;

    for (int j = j_beg + warp; j < j_end; j += 8) {
        const int cell = kv.ring ? (j % kv.cap) : j;
        const size_t row_idx = head_base + (size_t) cell;

        // ONE coalesced read of kv.v (dims 0..255 into vlo, NEOX partners 256..511 into vhi)
        float vlo[8], vhi[8];
        kv_load_512_halves<T>(kv.v, row_idx, lane, vlo, vhi);

        float s0 = 0.0f, s1 = 0.0f;
        if (all_turn) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                float cs, sn;
                rope_cs(rope_lo, rope_hi, n_pairs, j, lane * 8 + k, cs, sn);
                const int idx = k * 32 + lane;
                const float a = vlo[k] * smem.prep.kn_lo[idx];
                const float b = vhi[k] * smem.prep.kn_hi[idx];
                const float ka = fmaf(a, cs, -b * sn);
                const float kb = fmaf(a, sn,  b * cs);
                s0 = fmaf(smem.prep.q_lo[0][idx], ka, s0);
                s0 = fmaf(smem.prep.q_hi[0][idx], kb, s0);
                if (has_h1) {
                    s1 = fmaf(smem.prep.q_lo[1][idx], ka, s1);
                    s1 = fmaf(smem.prep.q_hi[1][idx], kb, s1);
                }
            }
        } else if (part_turn) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int d = lane * 8 + k;
                const int idx = k * 32 + lane;
                if (d < n_pairs) {
                    float cs, sn;
                    rope_cs(rope_lo, rope_hi, n_pairs, j, d, cs, sn);
                    const float a = vlo[k] * smem.prep.kn_lo[idx];
                    const float b = vhi[k] * smem.prep.kn_hi[idx];
                    const float ka = fmaf(a, cs, -b * sn);
                    const float kb = fmaf(a, sn,  b * cs);
                    s0 = fmaf(smem.prep.q_lo[0][idx], ka, s0);
                    s0 = fmaf(smem.prep.q_hi[0][idx], kb, s0);
                    if (has_h1) {
                        s1 = fmaf(smem.prep.q_lo[1][idx], ka, s1);
                        s1 = fmaf(smem.prep.q_hi[1][idx], kb, s1);
                    }
                } else {
                    s0 = fmaf(smem.prep.q_lo[0][idx], vlo[k], s0);
                    s0 = fmaf(smem.prep.q_hi[0][idx], vhi[k], s0);
                    if (has_h1) {
                        s1 = fmaf(smem.prep.q_lo[1][idx], vlo[k], s1);
                        s1 = fmaf(smem.prep.q_hi[1][idx], vhi[k], s1);
                    }
                }
            }
        } else {
            // Non-rotated dims (lanes 8..31 for Gemma 4): k_norm already folded into q_lo/q_hi!
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int idx = k * 32 + lane;
                s0 = fmaf(smem.prep.q_lo[0][idx], vlo[k], s0);
                s0 = fmaf(smem.prep.q_hi[0][idx], vhi[k], s0);
                if (has_h1) {
                    s1 = fmaf(smem.prep.q_lo[1][idx], vlo[k], s1);
                    s1 = fmaf(smem.prep.q_hi[1][idx], vhi[k], s1);
                }
            }
        }

        s0 = warp_sum_f32(s0);
        if (has_h1) s1 = warp_sum_f32(s1);

        // Online softmax update head 0 using the ALREADY-LOADED vlo/vhi (zero second memory read!)
        {
            const float m_new = fmaxf(m0, s0);
            const float alpha = (l0 > 0.0f) ? expf(m0 - m_new) : 0.0f;
            const float p = expf(s0 - m_new);
            l0 = fmaf(l0, alpha, p);
            m0 = m_new;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                o0_lo[k] = fmaf(o0_lo[k], alpha, p * vlo[k]);
                o0_hi[k] = fmaf(o0_hi[k], alpha, p * vhi[k]);
            }
        }
        if (has_h1) {
            const float m_new = fmaxf(m1, s1);
            const float alpha = (l1 > 0.0f) ? expf(m1 - m_new) : 0.0f;
            const float p = expf(s1 - m_new);
            l1 = fmaf(l1, alpha, p);
            m1 = m_new;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                o1_lo[k] = fmaf(o1_lo[k], alpha, p * vlo[k]);
                o1_hi[k] = fmaf(o1_hi[k], alpha, p * vhi[k]);
            }
        }
    }

    // All warps done reading smem.prep -> safe to switch union to smem.merge
    __syncthreads();

    // Head 0 cross-warp merge
    {
        if (lane == 0) {
            smem.merge.m[warp] = m0;
            smem.merge.l[warp] = l0;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            smem.merge.o[warp][lane * 8 + k] = o0_lo[k];
            smem.merge.o[warp][256 + lane * 8 + k] = o0_hi[k];
        }
        __syncthreads();
        float* p_h0 = part + ((size_t) h0 * (size_t) n_splits + (size_t) split) * kPartStride;
        if (tid == 0) {
            float M = -INFINITY;
#pragma unroll
            for (int w = 0; w < 8; ++w)
                if (smem.merge.l[w] > 0.0f) M = fmaxf(M, smem.merge.m[w]);
            float L = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (smem.merge.l[w] > 0.0f) {
                    const float a = expf(smem.merge.m[w] - M);
                    sm_alpha[w] = a;
                    L += a * smem.merge.l[w];
                } else {
                    sm_alpha[w] = 0.0f;
                }
            }
            p_h0[0] = M;
            p_h0[1] = L;
        }
        __syncthreads();
        float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float a = sm_alpha[w];
            acc0 = fmaf(a, smem.merge.o[w][tid], acc0);
            acc1 = fmaf(a, smem.merge.o[w][256 + tid], acc1);
        }
        p_h0[2 + tid] = acc0;
        p_h0[2 + 256 + tid] = acc1;
    }

    // Head 1 cross-warp merge
    if (has_h1) {
        __syncthreads();
        if (lane == 0) {
            smem.merge.m[warp] = m1;
            smem.merge.l[warp] = l1;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            smem.merge.o[warp][lane * 8 + k] = o1_lo[k];
            smem.merge.o[warp][256 + lane * 8 + k] = o1_hi[k];
        }
        __syncthreads();
        float* p_h1 = part + ((size_t) h1 * (size_t) n_splits + (size_t) split) * kPartStride;
        if (tid == 0) {
            float M = -INFINITY;
#pragma unroll
            for (int w = 0; w < 8; ++w)
                if (smem.merge.l[w] > 0.0f) M = fmaxf(M, smem.merge.m[w]);
            float L = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (smem.merge.l[w] > 0.0f) {
                    const float a = expf(smem.merge.m[w] - M);
                    sm_alpha[w] = a;
                    L += a * smem.merge.l[w];
                } else {
                    sm_alpha[w] = 0.0f;
                }
            }
            p_h1[0] = M;
            p_h1[1] = L;
        }
        __syncthreads();
        float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float a = sm_alpha[w];
            acc0 = fmaf(a, smem.merge.o[w][tid], acc0);
            acc1 = fmaf(a, smem.merge.o[w][256 + tid], acc1);
        }
        p_h1[2 + tid] = acc0;
        p_h1[2 + 256 + tid] = acc1;
    }
}

// ---- Kernel 3: Split-K Combine (exact ascending split order s = 0..n_splits-1) ------------------------------------

__global__ __launch_bounds__(256, 4) void k_flash_combine_dev(const float* __restrict__ part,
                                                              float* __restrict__ out, int n_splits, int D) {
    __shared__ float sm_alpha[kMaxFlashSplits];
    __shared__ float sm_inv_L;

    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const size_t stride = (size_t) (D + 2);
    const float* part_h = part + (size_t) h * (size_t) n_splits * stride;

    if (tid == 0) {
        float M = -INFINITY;
        for (int s = 0; s < n_splits; ++s) {
            const float ls = part_h[(size_t) s * stride + 1];
            if (ls > 0.0f) M = fmaxf(M, part_h[(size_t) s * stride + 0]);
        }
        float L = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const float ls = part_h[(size_t) s * stride + 1];
            if (ls > 0.0f) {
                const float a = expf(part_h[(size_t) s * stride + 0] - M);
                sm_alpha[s] = a;
                L += a * ls;
            } else {
                sm_alpha[s] = 0.0f;
            }
        }
        sm_inv_L = (L > 0.0f) ? (1.0f / L) : 0.0f;
    }
    __syncthreads();

    const float inv_L = sm_inv_L;
    for (int d = tid; d < D; d += 256) {
        float acc = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const float a = sm_alpha[s];
            if (a != 0.0f) acc = fmaf(a, part_h[(size_t) s * stride + 2 + (size_t) d], acc);
        }
        out[(size_t) h * (size_t) D + (size_t) d] = acc * inv_L;
    }
}

// ---- M6: Batched Multi-Row FlashDecoding (`grid.z = T`, causal `[p0(pos0+t)..pos0+t]`, 0-ULP row-invariant) ------

template <KvType T>
__global__ __launch_bounds__(256, 4) void k_flash_swa_batch(const G4KvLayer kv, const float* __restrict__ q,
                                                            float* __restrict__ part, int n_head, int window,
                                                            int n_splits, const G4StepArgs* __restrict__ d_args,
                                                            int pos0) {
    constexpr int D = 256;
    constexpr size_t kPartStride = (size_t) (D + 2);

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int gqa = n_head / kv.n_kv;
    const int groups_per_kv = (gqa + 1) >> 1;
    const int kvh = (int) blockIdx.x / groups_per_kv;
    const int grp = (int) blockIdx.x % groups_per_kv;
    const int h0 = kvh * gqa + grp * 2;
    const int h1 = h0 + 1;
    const bool has_h1 = (grp * 2 + 1) < gqa;
    const int split = (int) blockIdx.y;
    const int tok = (int) blockIdx.z;

    const float* qt = q + (size_t) tok * (size_t) n_head * (size_t) D;
    float* part_t = part + (size_t) tok * (size_t) n_head * (size_t) n_splits * kPartStride;

    const int pos = (d_args ? d_args->pos : pos0) + tok;
    const int p0 = pos - window + 1 > 0 ? (pos - window + 1) : 0;
    const int n = pos - p0 + 1;
    const int j_beg = (int) (((int64_t) n * split) / n_splits);
    const int j_end = (int) (((int64_t) n * (split + 1)) / n_splits);

    if (j_beg >= j_end) {
        if (tid == 0) {
            float* p_h0 = part_t + ((size_t) h0 * (size_t) n_splits + (size_t) split) * kPartStride;
            p_h0[0] = -INFINITY;
            p_h0[1] = 0.0f;
            if (has_h1) {
                float* p_h1 = part_t + ((size_t) h1 * (size_t) n_splits + (size_t) split) * kPartStride;
                p_h1[0] = -INFINITY;
                p_h1[1] = 0.0f;
            }
        }
        return;
    }

    float q0[8], q1[8];
    {
        const float4* pq0 = reinterpret_cast<const float4*>(qt + (size_t) h0 * D + (size_t) lane * 8u);
        const float4 a0 = pq0[0];
        const float4 b0 = pq0[1];
        q0[0] = a0.x; q0[1] = a0.y; q0[2] = a0.z; q0[3] = a0.w;
        q0[4] = b0.x; q0[5] = b0.y; q0[6] = b0.z; q0[7] = b0.w;
        if (has_h1) {
            const float4* pq1 = reinterpret_cast<const float4*>(qt + (size_t) h1 * D + (size_t) lane * 8u);
            const float4 a1 = pq1[0];
            const float4 b1 = pq1[1];
            q1[0] = a1.x; q1[1] = a1.y; q1[2] = a1.z; q1[3] = a1.w;
            q1[4] = b1.x; q1[5] = b1.y; q1[6] = b1.z; q1[7] = b1.w;
        }
    }

    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float o0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float o1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const size_t head_base = (size_t) kvh * (size_t) kv.cap;
    for (int j = j_beg + warp; j < j_end; j += 8) {
        const int cell = (p0 + j) % kv.cap;
        const size_t row_idx = head_base + (size_t) cell;
        float kr[8];
        kv_load_256<T>(kv.k, row_idx, lane, kr);
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            s0 = fmaf(q0[k], kr[k], s0);
            if (has_h1) s1 = fmaf(q1[k], kr[k], s1);
        }
        s0 = warp_sum_f32(s0);
        if (has_h1) s1 = warp_sum_f32(s1);

        float vr[8];
        kv_load_256<T>(kv.v, row_idx, lane, vr);

        {
            const float m_new = fmaxf(m0, s0);
            const float alpha = (l0 > 0.0f) ? expf(m0 - m_new) : 0.0f;
            const float p = expf(s0 - m_new);
            l0 = fmaf(l0, alpha, p);
            m0 = m_new;
#pragma unroll
            for (int k = 0; k < 8; ++k) o0[k] = fmaf(o0[k], alpha, p * vr[k]);
        }
        if (has_h1) {
            const float m_new = fmaxf(m1, s1);
            const float alpha = (l1 > 0.0f) ? expf(m1 - m_new) : 0.0f;
            const float p = expf(s1 - m_new);
            l1 = fmaf(l1, alpha, p);
            m1 = m_new;
#pragma unroll
            for (int k = 0; k < 8; ++k) o1[k] = fmaf(o1[k], alpha, p * vr[k]);
        }
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_alpha[8];
    __shared__ float sm_o[8][D];

    {
        if (lane == 0) {
            sm_m[warp] = m0;
            sm_l[warp] = l0;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) sm_o[warp][lane * 8 + k] = o0[k];
        __syncthreads();
        float* p_h0 = part_t + ((size_t) h0 * (size_t) n_splits + (size_t) split) * kPartStride;
        if (tid == 0) {
            float M = -INFINITY;
#pragma unroll
            for (int w = 0; w < 8; ++w)
                if (sm_l[w] > 0.0f) M = fmaxf(M, sm_m[w]);
            float L = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (sm_l[w] > 0.0f) {
                    const float a = expf(sm_m[w] - M);
                    sm_alpha[w] = a;
                    L += a * sm_l[w];
                } else {
                    sm_alpha[w] = 0.0f;
                }
            }
            p_h0[0] = M;
            p_h0[1] = L;
        }
        __syncthreads();
        float acc = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) acc = fmaf(sm_alpha[w], sm_o[w][tid], acc);
        p_h0[2 + tid] = acc;
    }

    if (has_h1) {
        __syncthreads();
        if (lane == 0) {
            sm_m[warp] = m1;
            sm_l[warp] = l1;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) sm_o[warp][lane * 8 + k] = o1[k];
        __syncthreads();
        float* p_h1 = part_t + ((size_t) h1 * (size_t) n_splits + (size_t) split) * kPartStride;
        if (tid == 0) {
            float M = -INFINITY;
#pragma unroll
            for (int w = 0; w < 8; ++w)
                if (sm_l[w] > 0.0f) M = fmaxf(M, sm_m[w]);
            float L = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (sm_l[w] > 0.0f) {
                    const float a = expf(sm_m[w] - M);
                    sm_alpha[w] = a;
                    L += a * sm_l[w];
                } else {
                    sm_alpha[w] = 0.0f;
                }
            }
            p_h1[0] = M;
            p_h1[1] = L;
        }
        __syncthreads();
        float acc = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) acc = fmaf(sm_alpha[w], sm_o[w][tid], acc);
        p_h1[2 + tid] = acc;
    }
}

template <KvType T>
__global__ __launch_bounds__(256, 3) void k_flash_global_keqv_batch(
    const G4KvLayer kv, const float* __restrict__ q, const float* __restrict__ k_norm,
    const float2* __restrict__ rope_lo, const float2* __restrict__ rope_hi, int n_pairs,
    float* __restrict__ part, int n_head, int n_splits, const G4StepArgs* __restrict__ d_args, int pos0) {
    constexpr int D = 512;
    constexpr size_t kPartStride = (size_t) (D + 2);

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int gqa = n_head / kv.n_kv;
    const int groups_per_kv = (gqa + 1) >> 1;
    const int kvh = (int) blockIdx.x / groups_per_kv;
    const int grp = (int) blockIdx.x % groups_per_kv;
    const int h0 = kvh * gqa + grp * 2;
    const int h1 = h0 + 1;
    const bool has_h1 = (grp * 2 + 1) < gqa;
    const int split = (int) blockIdx.y;
    const int tok = (int) blockIdx.z;

    const float* qt = q + (size_t) tok * (size_t) n_head * (size_t) D;
    float* part_t = part + (size_t) tok * (size_t) n_head * (size_t) n_splits * kPartStride;

    const int pos = (d_args ? d_args->pos : pos0) + tok;
    const int n = pos + 1;
    const int j_beg = (int) (((int64_t) n * split) / n_splits);
    const int j_end = (int) (((int64_t) n * (split + 1)) / n_splits);

    if (j_beg >= j_end) {
        if (tid == 0) {
            float* p_h0 = part_t + ((size_t) h0 * (size_t) n_splits + (size_t) split) * kPartStride;
            p_h0[0] = -INFINITY;
            p_h0[1] = 0.0f;
            if (has_h1) {
                float* p_h1 = part_t + ((size_t) h1 * (size_t) n_splits + (size_t) split) * kPartStride;
                p_h1[0] = -INFINITY;
                p_h1[1] = 0.0f;
            }
        }
        return;
    }

    __shared__ union {
        struct {
            float q_lo[2][256];
            float q_hi[2][256];
            float kn_lo[256];
            float kn_hi[256];
        } prep;
        struct {
            float m[8];
            float l[8];
            float o[8][D];
        } merge;
    } smem;
    __shared__ float sm_alpha[8];

    {
        const int dst = (tid & 7) * 32 + (tid >> 3);
        const float kn0 = k_norm[tid];
        const float kn1 = k_norm[tid + 256];
        const float q0_a = qt[(size_t) h0 * D + (size_t) tid];
        const float q0_b = qt[(size_t) h0 * D + (size_t) (tid + 256)];
        const float q1_a = has_h1 ? qt[(size_t) h1 * D + (size_t) tid] : 0.0f;
        const float q1_b = has_h1 ? qt[(size_t) h1 * D + (size_t) (tid + 256)] : 0.0f;
        if (tid < n_pairs) {
            smem.prep.kn_lo[dst] = kn0;
            smem.prep.kn_hi[dst] = kn1;
            smem.prep.q_lo[0][dst] = q0_a;
            smem.prep.q_hi[0][dst] = q0_b;
            if (has_h1) {
                smem.prep.q_lo[1][dst] = q1_a;
                smem.prep.q_hi[1][dst] = q1_b;
            }
        } else {
            smem.prep.q_lo[0][dst] = q0_a * kn0;
            smem.prep.q_hi[0][dst] = q0_b * kn1;
            if (has_h1) {
                smem.prep.q_lo[1][dst] = q1_a * kn0;
                smem.prep.q_hi[1][dst] = q1_b * kn1;
            }
        }
    }
    __syncthreads();

    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float o0_lo[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float o0_hi[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float o1_lo[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float o1_hi[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const bool all_turn = (lane * 8 + 7) < n_pairs;
    const bool part_turn = !all_turn && (lane * 8 < n_pairs);
    const size_t head_base = (size_t) kvh * (size_t) kv.cap;

    for (int j = j_beg + warp; j < j_end; j += 8) {
        const int cell = kv.ring ? (j % kv.cap) : j;
        const size_t row_idx = head_base + (size_t) cell;

        float vlo[8], vhi[8];
        kv_load_512_halves<T>(kv.v, row_idx, lane, vlo, vhi);

        float s0 = 0.0f, s1 = 0.0f;
        if (all_turn) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                float cs, sn;
                rope_cs(rope_lo, rope_hi, n_pairs, j, lane * 8 + k, cs, sn);
                const int idx = k * 32 + lane;
                const float a = vlo[k] * smem.prep.kn_lo[idx];
                const float b = vhi[k] * smem.prep.kn_hi[idx];
                const float ka = fmaf(a, cs, -b * sn);
                const float kb = fmaf(a, sn,  b * cs);
                s0 = fmaf(smem.prep.q_lo[0][idx], ka, s0);
                s0 = fmaf(smem.prep.q_hi[0][idx], kb, s0);
                if (has_h1) {
                    s1 = fmaf(smem.prep.q_lo[1][idx], ka, s1);
                    s1 = fmaf(smem.prep.q_hi[1][idx], kb, s1);
                }
            }
        } else if (part_turn) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int d = lane * 8 + k;
                const int idx = k * 32 + lane;
                if (d < n_pairs) {
                    float cs, sn;
                    rope_cs(rope_lo, rope_hi, n_pairs, j, d, cs, sn);
                    const float a = vlo[k] * smem.prep.kn_lo[idx];
                    const float b = vhi[k] * smem.prep.kn_hi[idx];
                    const float ka = fmaf(a, cs, -b * sn);
                    const float kb = fmaf(a, sn,  b * cs);
                    s0 = fmaf(smem.prep.q_lo[0][idx], ka, s0);
                    s0 = fmaf(smem.prep.q_hi[0][idx], kb, s0);
                    if (has_h1) {
                        s1 = fmaf(smem.prep.q_lo[1][idx], ka, s1);
                        s1 = fmaf(smem.prep.q_hi[1][idx], kb, s1);
                    }
                } else {
                    s0 = fmaf(smem.prep.q_lo[0][idx], vlo[k], s0);
                    s0 = fmaf(smem.prep.q_hi[0][idx], vhi[k], s0);
                    if (has_h1) {
                        s1 = fmaf(smem.prep.q_lo[1][idx], vlo[k], s1);
                        s1 = fmaf(smem.prep.q_hi[1][idx], vhi[k], s1);
                    }
                }
            }
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int idx = k * 32 + lane;
                s0 = fmaf(smem.prep.q_lo[0][idx], vlo[k], s0);
                s0 = fmaf(smem.prep.q_hi[0][idx], vhi[k], s0);
                if (has_h1) {
                    s1 = fmaf(smem.prep.q_lo[1][idx], vlo[k], s1);
                    s1 = fmaf(smem.prep.q_hi[1][idx], vhi[k], s1);
                }
            }
        }

        s0 = warp_sum_f32(s0);
        if (has_h1) s1 = warp_sum_f32(s1);

        {
            const float m_new = fmaxf(m0, s0);
            const float alpha = (l0 > 0.0f) ? expf(m0 - m_new) : 0.0f;
            const float p = expf(s0 - m_new);
            l0 = fmaf(l0, alpha, p);
            m0 = m_new;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                o0_lo[k] = fmaf(o0_lo[k], alpha, p * vlo[k]);
                o0_hi[k] = fmaf(o0_hi[k], alpha, p * vhi[k]);
            }
        }
        if (has_h1) {
            const float m_new = fmaxf(m1, s1);
            const float alpha = (l1 > 0.0f) ? expf(m1 - m_new) : 0.0f;
            const float p = expf(s1 - m_new);
            l1 = fmaf(l1, alpha, p);
            m1 = m_new;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                o1_lo[k] = fmaf(o1_lo[k], alpha, p * vlo[k]);
                o1_hi[k] = fmaf(o1_hi[k], alpha, p * vhi[k]);
            }
        }
    }

    __syncthreads();

    {
        if (lane == 0) {
            smem.merge.m[warp] = m0;
            smem.merge.l[warp] = l0;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            smem.merge.o[warp][lane * 8 + k] = o0_lo[k];
            smem.merge.o[warp][256 + lane * 8 + k] = o0_hi[k];
        }
        __syncthreads();
        float* p_h0 = part_t + ((size_t) h0 * (size_t) n_splits + (size_t) split) * kPartStride;
        if (tid == 0) {
            float M = -INFINITY;
#pragma unroll
            for (int w = 0; w < 8; ++w)
                if (smem.merge.l[w] > 0.0f) M = fmaxf(M, smem.merge.m[w]);
            float L = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (smem.merge.l[w] > 0.0f) {
                    const float a = expf(smem.merge.m[w] - M);
                    sm_alpha[w] = a;
                    L += a * smem.merge.l[w];
                } else {
                    sm_alpha[w] = 0.0f;
                }
            }
            p_h0[0] = M;
            p_h0[1] = L;
        }
        __syncthreads();
        float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float a = sm_alpha[w];
            acc0 = fmaf(a, smem.merge.o[w][tid], acc0);
            acc1 = fmaf(a, smem.merge.o[w][256 + tid], acc1);
        }
        p_h0[2 + tid] = acc0;
        p_h0[2 + 256 + tid] = acc1;
    }

    if (has_h1) {
        __syncthreads();
        if (lane == 0) {
            smem.merge.m[warp] = m1;
            smem.merge.l[warp] = l1;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            smem.merge.o[warp][lane * 8 + k] = o1_lo[k];
            smem.merge.o[warp][256 + lane * 8 + k] = o1_hi[k];
        }
        __syncthreads();
        float* p_h1 = part_t + ((size_t) h1 * (size_t) n_splits + (size_t) split) * kPartStride;
        if (tid == 0) {
            float M = -INFINITY;
#pragma unroll
            for (int w = 0; w < 8; ++w)
                if (smem.merge.l[w] > 0.0f) M = fmaxf(M, smem.merge.m[w]);
            float L = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (smem.merge.l[w] > 0.0f) {
                    const float a = expf(smem.merge.m[w] - M);
                    sm_alpha[w] = a;
                    L += a * smem.merge.l[w];
                } else {
                    sm_alpha[w] = 0.0f;
                }
            }
            p_h1[0] = M;
            p_h1[1] = L;
        }
        __syncthreads();
        float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float a = sm_alpha[w];
            acc0 = fmaf(a, smem.merge.o[w][tid], acc0);
            acc1 = fmaf(a, smem.merge.o[w][256 + tid], acc1);
        }
        p_h1[2 + tid] = acc0;
        p_h1[2 + 256 + tid] = acc1;
    }
}

__global__ __launch_bounds__(256, 4) void k_flash_combine_batch(const float* __restrict__ part,
                                                                float* __restrict__ out, int n_head,
                                                                int n_splits, int D) {
    __shared__ float sm_alpha[kMaxFlashSplits];
    __shared__ float sm_inv_L;

    const int h = (int) blockIdx.x;
    const int tok = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const size_t stride = (size_t) (D + 2);
    const float* part_ht = part + ((size_t) tok * (size_t) n_head + (size_t) h) * (size_t) n_splits * stride;
    float* out_ht = out + ((size_t) tok * (size_t) n_head + (size_t) h) * (size_t) D;

    if (tid == 0) {
        float M = -INFINITY;
        for (int s = 0; s < n_splits; ++s) {
            const float ls = part_ht[(size_t) s * stride + 1];
            if (ls > 0.0f) M = fmaxf(M, part_ht[(size_t) s * stride + 0]);
        }
        float L = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const float ls = part_ht[(size_t) s * stride + 1];
            if (ls > 0.0f) {
                const float a = expf(part_ht[(size_t) s * stride + 0] - M);
                sm_alpha[s] = a;
                L += a * ls;
            } else {
                sm_alpha[s] = 0.0f;
            }
        }
        sm_inv_L = (L > 0.0f) ? (1.0f / L) : 0.0f;
    }
    __syncthreads();

    const float inv_L = sm_inv_L;
    for (int d = tid; d < D; d += 256) {
        float acc = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const float a = sm_alpha[s];
            if (a != 0.0f) acc = fmaf(a, part_ht[(size_t) s * stride + 2 + (size_t) d], acc);
        }
        out_ht[(size_t) d] = acc * inv_L;
    }
}

int choose_global_splits(int n_bucket) {
    if (n_bucket <= 2048) return 16;
    if (n_bucket <= 16384) return 32;
    return 64;
}

}  // namespace

// ---- Host APIs ----------------------------------------------------------------------------------------------------

G4RopeTab rope_tab_build(const G4Rope& rope, int ctx) {
    G4RopeTab tab;
    tab.n_rot = rope.n_rot;
    const int half = rope.n_rot / 2;
    std::vector<float> h_factor;
    int n_pairs = half;
    if (!rope.pairs_from_n_rot && rope.factor != nullptr && rope.n_factor > 0) {
        const int nf = std::min(half, rope.n_factor);
        h_factor.resize((size_t) nf);
        cudaPointerAttributes attr{};
        const cudaError_t ae = cudaPointerGetAttributes(&attr, rope.factor);
        if (ae == cudaSuccess && attr.type == cudaMemoryTypeDevice) {
            FLCK(cudaMemcpy(h_factor.data(), rope.factor, (size_t) nf * sizeof(float), cudaMemcpyDeviceToHost));
        } else {
            (void) cudaGetLastError();
            std::memcpy(h_factor.data(), rope.factor, (size_t) nf * sizeof(float));
        }
        n_pairs = 0;
        for (int i = 0; i < nf; ++i)
            if (h_factor[(size_t) i] < 1e20f) ++n_pairs;
        for (int i = 0; i < nf; ++i) {
            const bool active = h_factor[(size_t) i] < 1e20f;
            if (active != (i < n_pairs)) {
                std::fprintf(stderr, "g4_flash: non-contiguous rope_freqs mask at pair %d\n", i);
                std::exit(1);
            }
        }
    }
    tab.n_pairs = n_pairs;
    tab.n_hi = std::max(1, (ctx + 255) / 256);
    if (n_pairs <= 0) return tab;

    std::vector<double> freqs((size_t) n_pairs);
    for (int p = 0; p < n_pairs; ++p) {
        const double ff = (!h_factor.empty() && p < (int) h_factor.size()) ? (double) h_factor[(size_t) p] : 1.0;
        freqs[(size_t) p] = std::pow((double) rope.base, -2.0 * (double) p / (double) rope.n_rot) / ff;
    }

    std::vector<float2> h_lo((size_t) 256 * (size_t) n_pairs);
    for (int lo = 0; lo < 256; ++lo) {
        for (int p = 0; p < n_pairs; ++p) {
            const double th = (double) lo * freqs[(size_t) p];
            h_lo[(size_t) lo * (size_t) n_pairs + (size_t) p] =
                make_float2((float) std::cos(th), (float) std::sin(th));
        }
    }

    std::vector<float2> h_hi((size_t) tab.n_hi * (size_t) n_pairs);
    for (int hi = 0; hi < tab.n_hi; ++hi) {
        const double base_pos = (double) hi * 256.0;
        for (int p = 0; p < n_pairs; ++p) {
            const double th = base_pos * freqs[(size_t) p];
            h_hi[(size_t) hi * (size_t) n_pairs + (size_t) p] =
                make_float2((float) std::cos(th), (float) std::sin(th));
        }
    }

    FLCK(cudaMalloc(&tab.lo, h_lo.size() * sizeof(float2)));
    FLCK(cudaMalloc(&tab.hi, h_hi.size() * sizeof(float2)));
    FLCK(cudaMemcpy(tab.lo, h_lo.data(), h_lo.size() * sizeof(float2), cudaMemcpyHostToDevice));
    FLCK(cudaMemcpy(tab.hi, h_hi.data(), h_hi.size() * sizeof(float2), cudaMemcpyHostToDevice));
    return tab;
}

void rope_tab_free(G4RopeTab& tab) {
    if (tab.lo) cudaFree(tab.lo);
    if (tab.hi) cudaFree(tab.hi);
    tab = G4RopeTab{};
}

void attn_flash_swa_dev(const G4KvLayer& kv, const float* q, float* out, float* part, int n_head, int D, int window,
                        const G4StepArgs* d_args, int pos_arg, void* stream) {
    if (D != 256) {
        std::fprintf(stderr, "g4_flash: attn_flash_swa_dev requires D=256 (got %d)\n", D);
        std::exit(1);
    }
    const int gqa = n_head / kv.n_kv;
    const int groups_per_kv = (gqa + 1) >> 1;
    const dim3 grid((unsigned) (kv.n_kv * groups_per_kv), (unsigned) kSwaSplits);
    const cudaStream_t s = (cudaStream_t) stream;
    switch (kv.type) {
    case KvType::F32:
        k_flash_swa_dev<KvType::F32><<<grid, 256, 0, s>>>(kv, q, part, n_head, window, kSwaSplits, d_args, pos_arg);
        break;
    case KvType::F16:
        k_flash_swa_dev<KvType::F16><<<grid, 256, 0, s>>>(kv, q, part, n_head, window, kSwaSplits, d_args, pos_arg);
        break;
    case KvType::Fp8:
        k_flash_swa_dev<KvType::Fp8><<<grid, 256, 0, s>>>(kv, q, part, n_head, window, kSwaSplits, d_args, pos_arg);
        break;
    case KvType::Q8_0:
        k_flash_swa_dev<KvType::Q8_0><<<grid, 256, 0, s>>>(kv, q, part, n_head, window, kSwaSplits, d_args, pos_arg);
        break;
    }
    k_flash_combine_dev<<<(unsigned) n_head, 256, 0, s>>>(part, out, kSwaSplits, D);
    FLCK(cudaGetLastError());
}

void attn_flash_global_keqv_dev(const G4KvLayer& kv, const float* q, const float* k_norm, const G4RopeTab& rtab,
                                float* out, float* part, int n_head, int D, const G4StepArgs* d_args, int pos_arg,
                                int n_bucket, void* stream) {
    if (D != 512) {
        std::fprintf(stderr, "g4_flash: attn_flash_global_keqv_dev requires D=512 (got %d)\n", D);
        std::exit(1);
    }
    const int n_splits = choose_global_splits(n_bucket);
    const int gqa = n_head / kv.n_kv;
    const int groups_per_kv = (gqa + 1) >> 1;
    const dim3 grid((unsigned) (kv.n_kv * groups_per_kv), (unsigned) n_splits);
    const cudaStream_t s = (cudaStream_t) stream;
    switch (kv.type) {
    case KvType::F32:
        k_flash_global_keqv_dev<KvType::F32><<<grid, 256, 0, s>>>(
            kv, q, k_norm, rtab.lo, rtab.hi, rtab.n_pairs, part, n_head, n_splits, d_args, pos_arg);
        break;
    case KvType::F16:
        k_flash_global_keqv_dev<KvType::F16><<<grid, 256, 0, s>>>(
            kv, q, k_norm, rtab.lo, rtab.hi, rtab.n_pairs, part, n_head, n_splits, d_args, pos_arg);
        break;
    case KvType::Fp8:
        k_flash_global_keqv_dev<KvType::Fp8><<<grid, 256, 0, s>>>(
            kv, q, k_norm, rtab.lo, rtab.hi, rtab.n_pairs, part, n_head, n_splits, d_args, pos_arg);
        break;
    case KvType::Q8_0:
        k_flash_global_keqv_dev<KvType::Q8_0><<<grid, 256, 0, s>>>(
            kv, q, k_norm, rtab.lo, rtab.hi, rtab.n_pairs, part, n_head, n_splits, d_args, pos_arg);
        break;
    }
    k_flash_combine_dev<<<(unsigned) n_head, 256, 0, s>>>(part, out, n_splits, D);
    FLCK(cudaGetLastError());
}

void attn_flash_swa_batch(const G4KvLayer& kv, const float* q, float* out, float* part, int n_head, int D, int window,
                          int pos0, int T, void* stream, const G4StepArgs* d_args) {
    if (T <= 0) return;
    if (T == 1) {
        attn_flash_swa_dev(kv, q, out, part, n_head, D, window, d_args, pos0, stream);
        return;
    }
    if (D != 256) {
        std::fprintf(stderr, "g4_flash: attn_flash_swa_batch requires D=256 (got %d)\n", D);
        std::exit(1);
    }
    const int gqa = n_head / kv.n_kv;
    const int groups_per_kv = (gqa + 1) >> 1;
    const dim3 grid((unsigned) (kv.n_kv * groups_per_kv), (unsigned) kSwaSplits, (unsigned) T);
    const cudaStream_t s = (cudaStream_t) stream;
    switch (kv.type) {
    case KvType::F32:
        k_flash_swa_batch<KvType::F32><<<grid, 256, 0, s>>>(kv, q, part, n_head, window, kSwaSplits, d_args, pos0);
        break;
    case KvType::F16:
        k_flash_swa_batch<KvType::F16><<<grid, 256, 0, s>>>(kv, q, part, n_head, window, kSwaSplits, d_args, pos0);
        break;
    case KvType::Fp8:
        k_flash_swa_batch<KvType::Fp8><<<grid, 256, 0, s>>>(kv, q, part, n_head, window, kSwaSplits, d_args, pos0);
        break;
    case KvType::Q8_0:
        k_flash_swa_batch<KvType::Q8_0><<<grid, 256, 0, s>>>(kv, q, part, n_head, window, kSwaSplits, d_args, pos0);
        break;
    }
    k_flash_combine_batch<<<dim3((unsigned) n_head, (unsigned) T), 256, 0, s>>>(part, out, n_head, kSwaSplits, D);
    FLCK(cudaGetLastError());
}

void attn_flash_global_keqv_batch(const G4KvLayer& kv, const float* q, const float* k_norm, const G4RopeTab& rtab,
                                  float* out, float* part, int n_head, int D, int pos0, int T, void* stream,
                                  const G4StepArgs* d_args, int n_bucket) {
    if (T <= 0) return;
    if (T == 1) {
        attn_flash_global_keqv_dev(kv, q, k_norm, rtab, out, part, n_head, D, d_args, pos0,
                                   n_bucket > 0 ? n_bucket : (pos0 + 1), stream);
        return;
    }
    if (D != 512) {
        std::fprintf(stderr, "g4_flash: attn_flash_global_keqv_batch requires D=512 (got %d)\n", D);
        std::exit(1);
    }
    const int n_splits = choose_global_splits(n_bucket > 0 ? n_bucket : (pos0 + T));
    const int gqa = n_head / kv.n_kv;
    const int groups_per_kv = (gqa + 1) >> 1;
    const dim3 grid((unsigned) (kv.n_kv * groups_per_kv), (unsigned) n_splits, (unsigned) T);
    const cudaStream_t s = (cudaStream_t) stream;
    switch (kv.type) {
    case KvType::F32:
        k_flash_global_keqv_batch<KvType::F32><<<grid, 256, 0, s>>>(
            kv, q, k_norm, rtab.lo, rtab.hi, rtab.n_pairs, part, n_head, n_splits, d_args, pos0);
        break;
    case KvType::F16:
        k_flash_global_keqv_batch<KvType::F16><<<grid, 256, 0, s>>>(
            kv, q, k_norm, rtab.lo, rtab.hi, rtab.n_pairs, part, n_head, n_splits, d_args, pos0);
        break;
    case KvType::Fp8:
        k_flash_global_keqv_batch<KvType::Fp8><<<grid, 256, 0, s>>>(
            kv, q, k_norm, rtab.lo, rtab.hi, rtab.n_pairs, part, n_head, n_splits, d_args, pos0);
        break;
    case KvType::Q8_0:
        k_flash_global_keqv_batch<KvType::Q8_0><<<grid, 256, 0, s>>>(
            kv, q, k_norm, rtab.lo, rtab.hi, rtab.n_pairs, part, n_head, n_splits, d_args, pos0);
        break;
    }
    k_flash_combine_batch<<<dim3((unsigned) n_head, (unsigned) T), 256, 0, s>>>(part, out, n_head, n_splits, D);
    FLCK(cudaGetLastError());
}

}  // namespace strata::models::gemma4::gpu
