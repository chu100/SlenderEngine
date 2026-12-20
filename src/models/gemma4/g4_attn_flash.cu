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
#include "slender/core/emulate.hpp"

namespace slender::models::gemma4::gpu {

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
__host__ __device__ __forceinline__ constexpr size_t kv_slice256_bytes() {   // __host__: HIP checks the callers below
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

// ---- Kernel 2b: 8-Head Global k_eq_v Tensor-Core Split-K FlashDecoding (1x KV HBM read across all G=8 GQA heads) ---
// Uses sm_80+ mma.sync.aligned.m16n8k16 (4 slice-warps = 128 threads/CTA, 2 CTAs/SM) with two-term FP16 Q (qf+ql)
// and derived K (Kt+Kl) for full FP32 Q.K precision, packing all 8 GQA heads (and up to 2 tokens in batch verify)
// into one 16-row MMA tile so `kv.v` is read ONCE at near-peak HBM bandwidth (~350+ GB/s).

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ unsigned fl_smem_u32(const void* p) {
    return (unsigned) __cvta_generic_to_shared(p);
}

__device__ __forceinline__ void fl_ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(fl_smem_u32(p)));
}

__device__ __forceinline__ void fl_ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(fl_smem_u32(p)));
}

__device__ __forceinline__ void fl_mma16816(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned fl_pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}

__device__ __forceinline__ uint4 fl_pack8_f32_to_f16(const float v[8]) {
    const __half2 h0 = __floats2half2_rn(v[0], v[1]);
    const __half2 h1 = __floats2half2_rn(v[2], v[3]);
    const __half2 h2 = __floats2half2_rn(v[4], v[5]);
    const __half2 h3 = __floats2half2_rn(v[6], v[7]);
    return make_uint4(*reinterpret_cast<const unsigned*>(&h0),
                      *reinterpret_cast<const unsigned*>(&h1),
                      *reinterpret_cast<const unsigned*>(&h2),
                      *reinterpret_cast<const unsigned*>(&h3));
}

__device__ __forceinline__ void fl_pack8_two_term(const float v[8], uint4& hi_out, uint4& lo_out) {
    const __half2 h0 = __floats2half2_rn(v[0], v[1]);
    const __half2 h1 = __floats2half2_rn(v[2], v[3]);
    const __half2 h2 = __floats2half2_rn(v[4], v[5]);
    const __half2 h3 = __floats2half2_rn(v[6], v[7]);
    hi_out = make_uint4(*reinterpret_cast<const unsigned*>(&h0),
                        *reinterpret_cast<const unsigned*>(&h1),
                        *reinterpret_cast<const unsigned*>(&h2),
                        *reinterpret_cast<const unsigned*>(&h3));
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    const float2 f2 = __half22float2(h2);
    const float2 f3 = __half22float2(h3);
    const __half2 l0 = __floats2half2_rn(v[0] - f0.x, v[1] - f0.y);
    const __half2 l1 = __floats2half2_rn(v[2] - f1.x, v[3] - f1.y);
    const __half2 l2 = __floats2half2_rn(v[4] - f2.x, v[5] - f2.y);
    const __half2 l3 = __floats2half2_rn(v[6] - f3.x, v[7] - f3.y);
    lo_out = make_uint4(*reinterpret_cast<const unsigned*>(&l0),
                        *reinterpret_cast<const unsigned*>(&l1),
                        *reinterpret_cast<const unsigned*>(&l2),
                        *reinterpret_cast<const unsigned*>(&l3));
}

__device__ __forceinline__ void fl_pack4_two_term(const float v[4], uint2& hi_out, uint2& lo_out) {
    const __half2 h0 = __floats2half2_rn(v[0], v[1]);
    const __half2 h1 = __floats2half2_rn(v[2], v[3]);
    hi_out = make_uint2(*reinterpret_cast<const unsigned*>(&h0),
                        *reinterpret_cast<const unsigned*>(&h1));
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    const __half2 l0 = __floats2half2_rn(v[0] - f0.x, v[1] - f0.y);
    const __half2 l1 = __floats2half2_rn(v[2] - f1.x, v[3] - f1.y);
    lo_out = make_uint2(*reinterpret_cast<const unsigned*>(&l0),
                        *reinterpret_cast<const unsigned*>(&l1));
}

template <KvType T>
__device__ __forceinline__ void fl_unpack4_raw_f32(const uint8_t* __restrict__ row, int d, float out[4]) {
    if constexpr (T == KvType::F32) {
        const float4 a = *reinterpret_cast<const float4*>(row + (size_t) d * 4u);
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    } else if constexpr (T == KvType::F16) {
        const uint2 r = *reinterpret_cast<const uint2*>(row + (size_t) d * 2u);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&r.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&r.y));
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    } else if constexpr (T == KvType::Fp8) {
        const uint32_t r = *reinterpret_cast<const uint32_t*>(row + (size_t) d);
        const __half2_raw a0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (r & 0xffffu), __NV_E4M3);
        const __half2_raw a1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (r >> 16), __NV_E4M3);
        const float2 f0 = __half22float2(__half2(a0));
        const float2 f1 = __half22float2(__half2(a1));
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    } else {
        const int blk = d >> 5;
        const int sub = (d >> 2) & 7;
        const uint8_t* bp = row + (size_t) blk * kQ8BlockBytes;
        const float sc = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
        const uint16_t* qp = reinterpret_cast<const uint16_t*>(bp + 2u + (size_t) sub * 4u);
        const uint16_t q0 = qp[0], q1 = qp[1];
        out[0] = sc * (float) (int8_t) (q0 & 0xffu); out[1] = sc * (float) (int8_t) (q0 >> 8);
        out[2] = sc * (float) (int8_t) (q1 & 0xffu); out[3] = sc * (float) (int8_t) (q1 >> 8);
    }
}

__device__ __forceinline__ float fl_quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}

__device__ __forceinline__ float fl_quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

__device__ __forceinline__ float fl_exp2f(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void fl_cp16(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(fl_smem_u32(dst)), "l"(src), "r"(ok ? 16 : 0));
}

__device__ __forceinline__ void fl_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

__device__ __forceinline__ void fl_cp_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}

template <KvType T>
__device__ __forceinline__ void fl_unpack8_raw_f32(const uint8_t* __restrict__ row, int d, float out[8]) {
    if constexpr (T == KvType::F32) {
        const float4 a0 = *reinterpret_cast<const float4*>(row + (size_t) d * 4u);
        const float4 a1 = *reinterpret_cast<const float4*>(row + (size_t) (d + 4) * 4u);
        out[0] = a0.x; out[1] = a0.y; out[2] = a0.z; out[3] = a0.w;
        out[4] = a1.x; out[5] = a1.y; out[6] = a1.z; out[7] = a1.w;
    } else if constexpr (T == KvType::F16) {
        const uint4 r = *reinterpret_cast<const uint4*>(row + (size_t) d * 2u);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&r.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&r.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&r.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&r.w));
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
    } else if constexpr (T == KvType::Fp8) {
        const uint2 r = *reinterpret_cast<const uint2*>(row + (size_t) d);
        const __half2_raw a0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (r.x & 0xffffu), __NV_E4M3);
        const __half2_raw a1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (r.x >> 16), __NV_E4M3);
        const __half2_raw a2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (r.y & 0xffffu), __NV_E4M3);
        const __half2_raw a3 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (r.y >> 16), __NV_E4M3);
        const float2 f0 = __half22float2(__half2(a0));
        const float2 f1 = __half22float2(__half2(a1));
        const float2 f2 = __half22float2(__half2(a2));
        const float2 f3 = __half22float2(__half2(a3));
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
    } else {
        const int blk = d >> 5;
        const int sub = (d >> 3) & 3;
        const uint8_t* bp = row + (size_t) blk * kQ8BlockBytes;
        const float sc = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
        const uint16_t* qp = reinterpret_cast<const uint16_t*>(bp + 2u + (size_t) sub * 8u);
        const uint16_t q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];
        out[0] = sc * (float) (int8_t) (q0 & 0xffu); out[1] = sc * (float) (int8_t) (q0 >> 8);
        out[2] = sc * (float) (int8_t) (q1 & 0xffu); out[3] = sc * (float) (int8_t) (q1 >> 8);
        out[4] = sc * (float) (int8_t) (q2 & 0xffu); out[5] = sc * (float) (int8_t) (q2 >> 8);
        out[6] = sc * (float) (int8_t) (q3 & 0xffu); out[7] = sc * (float) (int8_t) (q3 >> 8);
    }
}

template <KvType T>
__device__ __forceinline__ uint4 fl_unpack8_raw_f16(const uint8_t* __restrict__ row, int d) {
    if constexpr (T == KvType::Fp8) {
        const uint2 r = *reinterpret_cast<const uint2*>(row + (size_t) d);
        const __half2_raw a0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (r.x & 0xffffu), __NV_E4M3);
        const __half2_raw a1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (r.x >> 16), __NV_E4M3);
        const __half2_raw a2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (r.y & 0xffffu), __NV_E4M3);
        const __half2_raw a3 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (r.y >> 16), __NV_E4M3);
        return make_uint4(*reinterpret_cast<const unsigned*>(&a0), *reinterpret_cast<const unsigned*>(&a1),
                          *reinterpret_cast<const unsigned*>(&a2), *reinterpret_cast<const unsigned*>(&a3));
    } else {
        float v[8];
        fl_unpack8_raw_f32<T>(row, d, v);
        return fl_pack8_f32_to_f16(v);
    }
}

#endif

constexpr int kMma8hKeys = 16;
constexpr int kMma8hLd = 512 + 8;         // 520 halves/row for Vt (16B aligned, bank-conflict-free ldmatrix)
constexpr int kMma8hRotLd = 128 + 8;      // 136 halves/row for rotated K dims (0..63 and 256..319)
constexpr int kMma8hSLd = kMma8hKeys + 4; // 20 floats/row

template <KvType T>
__host__ __device__ constexpr size_t mma8h_raw_row_bytes() {
    return 2u * kv_slice256_bytes<T>();   // Fp8: 512, Q8_0: 544, F16: 1024, F32: 2048 (all multiples of 16B)
}

template <KvType T>
__host__ __device__ constexpr size_t mma8h_smem_bytes() {
    constexpr size_t kVtBytes = (size_t) kMma8hKeys * (size_t) kMma8hLd * sizeof(__half);        // 16,640 B
    constexpr size_t kRotBytes = (size_t) kMma8hKeys * (size_t) kMma8hRotLd * sizeof(__half);   // 4,352 B
    constexpr size_t kSxBytes = 4u * 16u * (size_t) kMma8hSLd * sizeof(float);                  // 5,120 B
    if constexpr (T == KvType::F16) {
        // Direct double-buffered Vt[2] via cp.async: 33,280 + 8,704 + 5,120 = 47,104 B (< 48 KiB -> 2 CTAs/SM!)
        return 2u * kVtBytes + 2u * kRotBytes + kSxBytes;
    } else {
        // Double-buffered raw[2] via cp.async + Vt + Kt_rot + Kl_rot + Sx:
        // Fp8: 46,848 B (< 48 KiB -> 2 CTAs/SM!), Q8_0: 47,872 B (< 48 KiB -> 2 CTAs/SM!), F32: 96,000 B (1 CTA/SM)
        constexpr size_t kRawStage = (size_t) kMma8hKeys * mma8h_raw_row_bytes<T>();
        return 2u * kRawStage + kVtBytes + 2u * kRotBytes + kSxBytes;
    }
}

template <KvType T, bool BATCHED>
__device__ __forceinline__ void flash_global_keqv_8h_core(
    const G4KvLayer kv, const float* __restrict__ q, const float* __restrict__ k_norm,
    const float2* __restrict__ rope_lo, const float2* __restrict__ rope_hi, int n_pairs,
    float* __restrict__ part, int n_head, int n_splits, const G4StepArgs* __restrict__ d_args, int pos_arg, int n_tok,
    int tok_off = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int D = 512;
    constexpr int DS = 4;
    constexpr int SW = D / DS;            // 128 dims per slice-warp
    constexpr int KS = SW / 16;           // 8 K-steps per slice
    constexpr int NT = SW / 8;            // 16 output tiles per slice
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    constexpr size_t kPartStride = (size_t) (D + 2);
    constexpr size_t kRawRow = mma8h_raw_row_bytes<T>();
    constexpr size_t kRawStage = (size_t) kMma8hKeys * kRawRow;
    constexpr size_t kVtElems = (size_t) kMma8hKeys * (size_t) kMma8hLd;
    constexpr size_t kRotElems = (size_t) kMma8hKeys * (size_t) kMma8hRotLd;
    constexpr bool kDirectVt = (T == KvType::F16);

    extern __shared__ __align__(16) uint8_t sm[];
    uint8_t* raw_sm = sm;
    __half* vt_base = reinterpret_cast<__half*>(kDirectVt ? sm : (sm + 2u * kRawStage));
    __half* kt_rot = vt_base + (kDirectVt ? (2u * kVtElems) : kVtElems);
    __half* kl_rot = kt_rot + kRotElems;
    float* sx_base = reinterpret_cast<float*>(kl_rot + kRotElems);

    const int tid = (int) threadIdx.x;
    const int ds = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;              // 0..7 -> head index within 8-head group
    const int tq = lane & 3;              // 0..3 -> quad lane

    const int gqa = n_head / kv.n_kv;
    const int groups_per_kv = (gqa + 7) >> 3;
    const int kvh = (int) blockIdx.x / groups_per_kv;
    const int grp = (int) blockIdx.x % groups_per_kv;
    const int h_base = kvh * gqa + grp * 8;
    const int rem_h = gqa - grp * 8;
    const int n_h = rem_h < 8 ? rem_h : 8;
    const int split = (int) blockIdx.y;

    const int pos0 = (d_args ? d_args->pos : pos_arg) + tok_off;
    const int tok0 = BATCHED ? ((int) blockIdx.z * 2) : 0;
    const int tok1 = tok0 + 1;
    const bool has_t1 = BATCHED && (tok1 < n_tok);

    const int rhi_tok[2] = {pos0 + tok0, has_t1 ? (pos0 + tok1) : (pos0 + tok0)};
    const int n_max = (has_t1 ? rhi_tok[1] : rhi_tok[0]) + 1;
    const int j_beg = (int) (((int64_t) n_max * split) / n_splits);
    const int j_end = (int) (((int64_t) n_max * (split + 1)) / n_splits);

    if (j_beg >= j_end) {
        if (tid < n_h) {
            float* p0 = part + (((size_t) tok0 * (size_t) n_head + (size_t) (h_base + tid)) * (size_t) n_splits +
                                (size_t) split) * kPartStride;
            p0[0] = -INFINITY;
            p0[1] = 0.0f;
            if (has_t1) {
                float* p1 = part + (((size_t) tok1 * (size_t) n_head + (size_t) (h_base + tid)) * (size_t) n_splits +
                                    (size_t) split) * kPartStride;
                p1[0] = -INFINITY;
                p1[1] = 0.0f;
            }
        }
        return;
    }

    const bool rok[2] = {(g < n_h), (has_t1 && g < n_h)};
    const int rtok[2] = {tok0, has_t1 ? tok1 : tok0};
    const int rhead = h_base + (g < n_h ? g : 0);

    // Load two-term FP16 query fragments (qf + ql). For non-rotated dims ((d & 255) >= 64 -> 75% of all dims),
    // fold k_norm into Q ONCE here so inner loop reads Vt directly with zero k_norm/Kt/Kl work!
    unsigned qf[KS][4], ql[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int e = r & 1;
            const int d = ds * SW + ks * 16 + 2 * tq + (r >> 1) * 8;
            if (rok[e]) {
                float2 v = *reinterpret_cast<const float2*>(
                    q + ((size_t) rtok[e] * (size_t) n_head + (size_t) rhead) * (size_t) D + (size_t) d);
                if ((d & 255) >= 64) {
                    const float2 kn = *reinterpret_cast<const float2*>(k_norm + d);
                    v.x *= kn.x;
                    v.y *= kn.y;
                }
                const __half2 hi = __floats2half2_rn(v.x, v.y);
                qf[ks][r] = *reinterpret_cast<const unsigned*>(&hi);
                const float2 hf = __half22float2(hi);
                ql[ks][r] = fl_pack_h2(v.x - hf.x, v.y - hf.y);
            } else {
                qf[ks][r] = 0u;
                ql[ks][r] = 0u;
            }
        }
    }

    const bool slice_has_rot = (ds == 0 || ds == 2);
    const int rot_base = (ds == 2) ? 64 : 0;

    // Preload k_norm for this thread's 8 rotated pairs (all 128 threads active: 16 keys x 8 threads/key!)
    const int j_rot = tid >> 3;           // 0..15
    const int d_rot = (tid & 7) * 8;      // 0, 8, 16, ..., 56
    const float4 kn_lo0 = *reinterpret_cast<const float4*>(k_norm + d_rot);
    const float4 kn_lo1 = *reinterpret_cast<const float4*>(k_norm + d_rot + 4);
    const float4 kn_hi0 = *reinterpret_cast<const float4*>(k_norm + 256 + d_rot);
    const float4 kn_hi1 = *reinterpret_cast<const float4*>(k_norm + 256 + d_rot + 4);

    float o[NT][4];
#pragma unroll
    for (int dt = 0; dt < NT; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};

    float* sx_own = sx_base + (size_t) ds * 16u * (size_t) kMma8hSLd;
    const size_t head_base = (size_t) kvh * (size_t) kv.cap;
    const uint8_t* kv_bytes = reinterpret_cast<const uint8_t*>(kv.v);

    // Async cp.async double-buffered raw KV stage (zero register pressure, 100% HBM-compute overlap!)
    auto stage_tile = [&](int jt, int buf) {
        constexpr int kPerRow = (int) (kRawRow / 16u);
        constexpr int kTotal = kMma8hKeys * kPerRow;
        if constexpr (kDirectVt) {
            __half* vt_dst = vt_base + (size_t) buf * kVtElems;
#pragma unroll
            for (int i = tid; i < kTotal; i += 128) {
                const int j = i / kPerRow;
                const int c = i - j * kPerRow;
                const int key = jt + j;
                const bool ok = (key < j_end);
                const int cell = ok ? (kv.ring ? (key % kv.cap) : key) : 0;
                const uint8_t* src = kv_bytes + (head_base + (size_t) cell) * kRawRow + (size_t) c * 16u;
                fl_cp16(vt_dst + (size_t) j * (size_t) kMma8hLd + (size_t) c * 8u, src, ok);
            }
        } else {
            uint8_t* raw_dst = raw_sm + (size_t) buf * kRawStage;
            for (int i = tid; i < kTotal; i += 128) {
                const int j = i / kPerRow;
                const int c = i - j * kPerRow;
                const int key = jt + j;
                const bool ok = (key < j_end);
                const int cell = ok ? (kv.ring ? (key % kv.cap) : key) : 0;
                const uint8_t* src = kv_bytes + (head_base + (size_t) cell) * kRawRow + (size_t) c * 16u;
                fl_cp16(raw_dst + (size_t) j * kRawRow + (size_t) c * 16u, src, ok);
            }
        }
    };

    stage_tile(j_beg, 0);
    fl_cp_commit();

    int tile_idx = 0;
    for (int j_tile = j_beg; j_tile < j_end; j_tile += kMma8hKeys, ++tile_idx) {
        const int buf = tile_idx & 1;
        fl_cp_wait_all();
        __syncthreads();  // tile `buf` raw bytes ready AND all warps finished previous tile's Vt/Kt/Kl/Sx

        __half* Vt = kDirectVt ? (vt_base + (size_t) buf * kVtElems) : vt_base;
        const uint8_t* raw_buf = raw_sm + (size_t) buf * kRawStage;

        // 1. Unpack raw_buf -> Vt (all 128 threads uniform, 8 items/thread; skipped for F16!)
        if constexpr (!kDirectVt) {
#pragma unroll
            for (int it = tid; it < kMma8hKeys * 64; it += 128) {
                const int j = it >> 6;
                const int d = (it & 63) * 8;
                *reinterpret_cast<uint4*>(Vt + (size_t) j * (size_t) kMma8hLd + (size_t) d) =
                    fl_unpack8_raw_f16<T>(raw_buf + (size_t) j * kRawRow, d);
            }
        }

        // 2. Derive Kt_rot + Kl_rot for 64 rotated pairs (ALL 128 threads active, 1 key x 8 pairs/thread!)
        {
            const int key_rot = j_tile + j_rot;
            float vlo[8], vhi[8];
            if constexpr (kDirectVt) {
                const uint8_t* vrow = reinterpret_cast<const uint8_t*>(Vt + (size_t) j_rot * (size_t) kMma8hLd);
                fl_unpack8_raw_f32<KvType::F16>(vrow, d_rot, vlo);
                fl_unpack8_raw_f32<KvType::F16>(vrow, 256 + d_rot, vhi);
            } else {
                const uint8_t* rrow = raw_buf + (size_t) j_rot * kRawRow;
                fl_unpack8_raw_f32<T>(rrow, d_rot, vlo);
                fl_unpack8_raw_f32<T>(rrow, 256 + d_rot, vhi);
            }

            float klo[8], khi[8];
            klo[0] = vlo[0] * kn_lo0.x; klo[1] = vlo[1] * kn_lo0.y; klo[2] = vlo[2] * kn_lo0.z; klo[3] = vlo[3] * kn_lo0.w;
            klo[4] = vlo[4] * kn_lo1.x; klo[5] = vlo[5] * kn_lo1.y; klo[6] = vlo[6] * kn_lo1.z; klo[7] = vlo[7] * kn_lo1.w;
            khi[0] = vhi[0] * kn_hi0.x; khi[1] = vhi[1] * kn_hi0.y; khi[2] = vhi[2] * kn_hi0.z; khi[3] = vhi[3] * kn_hi0.w;
            khi[4] = vhi[4] * kn_hi1.x; khi[5] = vhi[5] * kn_hi1.y; khi[6] = vhi[6] * kn_hi1.z; khi[7] = vhi[7] * kn_hi1.w;

            if (key_rot < j_end && rope_lo != nullptr && rope_hi != nullptr) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int d = d_rot + k;
                    if (d < n_pairs) {
                        float cs, sn;
                        rope_cs(rope_lo, rope_hi, n_pairs, key_rot, d, cs, sn);
                        const float a0 = klo[k];
                        const float b0 = khi[k];
                        klo[k] = fmaf(a0, cs, -b0 * sn);
                        khi[k] = fmaf(a0, sn,  b0 * cs);
                    }
                }
            }

            uint4 kth_lo, ktl_lo, kth_hi, ktl_hi;
            fl_pack8_two_term(klo, kth_lo, ktl_lo);
            fl_pack8_two_term(khi, kth_hi, ktl_hi);
            const size_t r_off = (size_t) j_rot * (size_t) kMma8hRotLd + (size_t) d_rot;
            *reinterpret_cast<uint4*>(kt_rot + r_off) = kth_lo;
            *reinterpret_cast<uint4*>(kt_rot + r_off + 64) = kth_hi;
            *reinterpret_cast<uint4*>(kl_rot + r_off) = ktl_lo;
            *reinterpret_cast<uint4*>(kl_rot + r_off + 64) = ktl_hi;
        }

        // Launch async fetch of tile + 1 into `buf ^ 1` NOW so HBM runs in parallel with all MMA below!
        if (j_tile + kMma8hKeys < j_end) {
            stage_tile(j_tile + kMma8hKeys, buf ^ 1);
        }
        fl_cp_commit();
        __syncthreads();

        // 3. Tensor-Core Q * K^T: rotated 25% reads kt_rot + kl_rot; non-rotated 75% reads Vt directly!
        float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        const int row_l = (lane & 7) + ((lane >> 4) << 3);
        const int col_l = ((lane >> 3) & 1) * 8;
        if (slice_has_rot) {
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                unsigned b0, b1, b2, b3;
                const size_t r_off = (size_t) row_l * (size_t) kMma8hRotLd + (size_t) (rot_base + ks * 16 + col_l);
                fl_ldsm_x4(b0, b1, b2, b3, kt_rot + r_off);
                fl_mma16816(s[0], qf[ks], b0, b1);
                fl_mma16816(s[1], qf[ks], b2, b3);
                fl_mma16816(s[0], ql[ks], b0, b1);
                fl_mma16816(s[1], ql[ks], b2, b3);
                fl_ldsm_x4(b0, b1, b2, b3, kl_rot + r_off);
                fl_mma16816(s[0], qf[ks], b0, b1);
                fl_mma16816(s[1], qf[ks], b2, b3);
            }
#pragma unroll
            for (int ks = 4; ks < KS; ++ks) {
                unsigned b0, b1, b2, b3;
                const size_t v_off = (size_t) row_l * (size_t) kMma8hLd + (size_t) (ds * SW + ks * 16 + col_l);
                fl_ldsm_x4(b0, b1, b2, b3, Vt + v_off);
                fl_mma16816(s[0], qf[ks], b0, b1);
                fl_mma16816(s[1], qf[ks], b2, b3);
                fl_mma16816(s[0], ql[ks], b0, b1);
                fl_mma16816(s[1], ql[ks], b2, b3);
            }
        } else {
#pragma unroll
            for (int ks = 0; ks < KS; ++ks) {
                unsigned b0, b1, b2, b3;
                const size_t v_off = (size_t) row_l * (size_t) kMma8hLd + (size_t) (ds * SW + ks * 16 + col_l);
                fl_ldsm_x4(b0, b1, b2, b3, Vt + v_off);
                fl_mma16816(s[0], qf[ks], b0, b1);
                fl_mma16816(s[1], qf[ks], b2, b3);
                fl_mma16816(s[0], ql[ks], b0, b1);
                fl_mma16816(s[1], ql[ks], b2, b3);
            }
        }

        // Write slice partial scores to dedicated sx_base (no extra barrier before write!)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            *reinterpret_cast<float2*>(sx_own + (size_t) g * (size_t) kMma8hSLd + nt * 8 + 2 * tq) =
                make_float2(s[nt][0], s[nt][1]);
            *reinterpret_cast<float2*>(sx_own + (size_t) (g + 8) * (size_t) kMma8hSLd + nt * 8 + 2 * tq) =
                make_float2(s[nt][2], s[nt][3]);
        }
        __syncthreads();

        // 4. Cross-slice score reduction + online base-2 FP32 softmax
        unsigned pa[4];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[2][2];
            float mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const size_t off = (size_t) (g + 8 * e) * (size_t) kMma8hSLd + (size_t) (nt * 8 + 2 * tq + c);
                    const float x = (sx_base[off] + sx_base[1u * 16u * kMma8hSLd + off]) +
                                    (sx_base[2u * 16u * kMma8hSLd + off] + sx_base[3u * 16u * kMma8hSLd + off]);
                    const int key = j_tile + nt * 8 + 2 * tq + c;
                    const bool ok = (key < j_end) && (key <= rhi_tok[e]);
                    v[nt][c] = ok ? (x * kLog2e) : -INFINITY;
                    mx = fmaxf(mx, v[nt][c]);
                }
            }
            mx = fl_quad_max(mx);
            const float mn = fmaxf(m[e], mx);
            const float corr = (m[e] == -INFINITY || mn == -INFINITY) ? 1.0f : fl_exp2f(m[e] - mn);
            const float p00 = (v[0][0] == -INFINITY) ? 0.0f : fl_exp2f(v[0][0] - mn);
            const float p01 = (v[0][1] == -INFINITY) ? 0.0f : fl_exp2f(v[0][1] - mn);
            const float p10 = (v[1][0] == -INFINITY) ? 0.0f : fl_exp2f(v[1][0] - mn);
            const float p11 = (v[1][1] == -INFINITY) ? 0.0f : fl_exp2f(v[1][1] - mn);
            pa[e]     = fl_pack_h2(p00, p01);
            pa[e + 2] = fl_pack_h2(p10, p11);
            l[e] = l[e] * corr + ((p00 + p01) + (p10 + p11));
            m[e] = mn;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                o[dt][2 * e] *= corr;
                o[dt][2 * e + 1] *= corr;
            }
        }

        // 5. Tensor-Core P * V accumulation into FP32 output registers
#pragma unroll
        for (int dt = 0; dt < NT; dt += 2) {
            unsigned b0, b1, b2, b3;
            fl_ldsm_x4_t(b0, b1, b2, b3,
                         Vt + (size_t) (lane & 15) * (size_t) kMma8hLd +
                              (size_t) (ds * SW + dt * 8 + (lane >> 4) * 8));
            fl_mma16816(o[dt], pa, b0, b1);
            fl_mma16816(o[dt + 1], pa, b2, b3);
        }
    }

    // Epilogue: each slice-warp owns disjoint dims -> write directly to `part` (m converted back to natural log!)
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = fl_quad_sum(l[e]);
        if (!rok[e]) continue;
        float* p_h = part + (((size_t) rtok[e] * (size_t) n_head + (size_t) rhead) * (size_t) n_splits +
                             (size_t) split) * kPartStride;
        if (ds == 0 && tq == 0) {
            p_h[0] = (m[e] == -INFINITY) ? -INFINITY : (m[e] * kLn2);
            p_h[1] = L;
        }
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            *reinterpret_cast<float2*>(p_h + 2 + ds * SW + dt * 8 + 2 * tq) =
                make_float2(o[dt][2 * e], o[dt][2 * e + 1]);
        }
    }
#endif
}

template <KvType T>
__global__ __launch_bounds__(128, 2) void k_flash_global_keqv_8h_dev(
    const G4KvLayer kv, const float* __restrict__ q, const float* __restrict__ k_norm,
    const float2* __restrict__ rope_lo, const float2* __restrict__ rope_hi, int n_pairs,
    float* __restrict__ part, int n_head, int n_splits, const G4StepArgs* __restrict__ d_args, int pos_arg,
    int tok_off = 0) {
    flash_global_keqv_8h_core<T, false>(kv, q, k_norm, rope_lo, rope_hi, n_pairs, part, n_head, n_splits, d_args,
                                        pos_arg, 1, tok_off);
}

template <KvType T>
__global__ __launch_bounds__(128, 2) void k_flash_global_keqv_8h_batch(
    const G4KvLayer kv, const float* __restrict__ q, const float* __restrict__ k_norm,
    const float2* __restrict__ rope_lo, const float2* __restrict__ rope_hi, int n_pairs,
    float* __restrict__ part, int n_head, int n_splits, const G4StepArgs* __restrict__ d_args, int pos0, int n_tok,
    int tok_off = 0) {
    flash_global_keqv_8h_core<T, true>(kv, q, k_norm, rope_lo, rope_hi, n_pairs, part, n_head, n_splits, d_args, pos0,
                                       n_tok, tok_off);
}

template <KvType T>
void launch_global_keqv_8h_dev_t(const G4KvLayer& kv, const float* q, const float* k_norm, const G4RopeTab& rtab,
                                 float* part, int n_head, int n_splits, const G4StepArgs* d_args, int pos_arg,
                                 dim3 grid, cudaStream_t s, int tok_off = 0) {
    constexpr size_t kSmem = mma8h_smem_bytes<T>();
    if constexpr (kSmem > 49152u) {
        static bool attr_set = false;
        if (!attr_set) {
            FLCK(cudaFuncSetAttribute(k_flash_global_keqv_8h_dev<T>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      (int) kSmem));
            attr_set = true;
        }
    }
    k_flash_global_keqv_8h_dev<T><<<grid, 128, kSmem, s>>>(
        kv, q, k_norm, rtab.lo, rtab.hi, rtab.n_pairs, part, n_head, n_splits, d_args, pos_arg, tok_off);
}

template <KvType T>
void launch_global_keqv_8h_batch_t(const G4KvLayer& kv, const float* q, const float* k_norm, const G4RopeTab& rtab,
                                   float* part, int n_head, int n_splits, const G4StepArgs* d_args, int pos0, int n_tok,
                                   dim3 grid, cudaStream_t s, int tok_off = 0) {
    constexpr size_t kSmem = mma8h_smem_bytes<T>();
    if constexpr (kSmem > 49152u) {
        static bool attr_set = false;
        if (!attr_set) {
            FLCK(cudaFuncSetAttribute(k_flash_global_keqv_8h_batch<T>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      (int) kSmem));
            attr_set = true;
        }
    }
    k_flash_global_keqv_8h_batch<T><<<grid, 128, kSmem, s>>>(
        kv, q, k_norm, rtab.lo, rtab.hi, rtab.n_pairs, part, n_head, n_splits, d_args, pos0, n_tok, tok_off);
}

// ---- Kernel 2c: 4-Token x 8-Head Shared-KV Global k_eq_v Tensor-Core Split-K FlashDecoding -------------------------
// 256 threads = 2 token-pairs (tp = 0..1) x 4 dim-slices (ds = 0..3), sharing ONE double-buffered KV staging + unpack
// + RoPE derivation pass across up to 4 query tokens (32 query rows) per CTA.  Halves global KV HBM traffic for T=3..4
// (1x KV pass vs 2x with NQ=2) and reduces T=5..8 from 3-4x to 2x while keeping identical per-thread register count
// (STACK:0 LOCAL:0) and 1 CTA/SM = 8 warps/SM full occupancy.

template <KvType T>
__host__ __device__ constexpr size_t mma8h_nq4_smem_bytes() {
    constexpr size_t kVtBytes = (size_t) kMma8hKeys * (size_t) kMma8hLd * sizeof(__half);        // 16,640 B
    constexpr size_t kRotBytes = (size_t) kMma8hKeys * (size_t) kMma8hRotLd * sizeof(__half);   // 4,352 B
    constexpr size_t kSxBytes = 2u * 4u * 16u * (size_t) kMma8hSLd * sizeof(float);             // 10,240 B
    if constexpr (T == KvType::F16) {
        // 33,280 + 8,704 + 10,240 = 52,224 B
        return 2u * kVtBytes + 2u * kRotBytes + kSxBytes;
    } else if constexpr (T == KvType::F32) {
        // F32 aliases Sx (8,192 B with stride 16) over kt_rot + kl_rot (8,704 B): 65,536 + 16,640 + 8,704 = 90,880 B
        constexpr size_t kRawStage = (size_t) kMma8hKeys * mma8h_raw_row_bytes<T>();
        return 2u * kRawStage + kVtBytes + 2u * kRotBytes;
    } else {
        // Fp8: 51,968 B, Q8_0: 52,992 B
        constexpr size_t kRawStage = (size_t) kMma8hKeys * mma8h_raw_row_bytes<T>();
        return 2u * kRawStage + kVtBytes + 2u * kRotBytes + kSxBytes;
    }
}

template <KvType T>
__global__ __launch_bounds__(256, 1) void k_flash_global_keqv_8h_batch4(
    const G4KvLayer kv, const float* __restrict__ q, const float* __restrict__ k_norm,
    const float2* __restrict__ rope_lo, const float2* __restrict__ rope_hi, int n_pairs,
    float* __restrict__ part, int n_head, int n_splits, const G4StepArgs* __restrict__ d_args, int pos_arg, int n_tok,
    int tok_off = 0) {
#if !defined(SLENDER_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int D = 512;
    constexpr int DS = 4;
    constexpr int SW = D / DS;            // 128 dims per slice-warp
    constexpr int KS = SW / 16;           // 8 K-steps per slice
    constexpr int NT = SW / 8;            // 16 output tiles per slice
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    constexpr size_t kPartStride = (size_t) (D + 2);
    constexpr size_t kRawRow = mma8h_raw_row_bytes<T>();
    constexpr size_t kRawStage = (size_t) kMma8hKeys * kRawRow;
    constexpr size_t kVtElems = (size_t) kMma8hKeys * (size_t) kMma8hLd;
    constexpr size_t kRotElems = (size_t) kMma8hKeys * (size_t) kMma8hRotLd;
    constexpr bool kDirectVt = (T == KvType::F16);
    constexpr bool kAliasSx = (T == KvType::F32);
    constexpr int kSLd = kAliasSx ? kMma8hKeys : kMma8hSLd;

    extern __shared__ __align__(16) uint8_t sm[];
    uint8_t* raw_sm = sm;
    __half* vt_base = reinterpret_cast<__half*>(kDirectVt ? sm : (sm + 2u * kRawStage));
    __half* kt_rot = vt_base + (kDirectVt ? (2u * kVtElems) : kVtElems);
    __half* kl_rot = kt_rot + kRotElems;
    float* sx_base = kAliasSx ? reinterpret_cast<float*>(kt_rot) : reinterpret_cast<float*>(kl_rot + kRotElems);

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;            // 0..7
    const int tp = warp >> 2;             // 0..1 -> token-pair index (0: {tok0,tok1}, 1: {tok2,tok3})
    const int ds = warp & 3;              // 0..3 -> dim-slice index
    const int lane = tid & 31;
    const int g = lane >> 2;              // 0..7 -> head index within 8-head group
    const int tq = lane & 3;              // 0..3 -> quad lane

    const int gqa = n_head / kv.n_kv;
    const int groups_per_kv = (gqa + 7) >> 3;
    const int kvh = (int) blockIdx.x / groups_per_kv;
    const int grp = (int) blockIdx.x % groups_per_kv;
    const int h_base = kvh * gqa + grp * 8;
    const int rem_h = gqa - grp * 8;
    const int n_h = rem_h < 8 ? rem_h : 8;
    const int split = (int) blockIdx.y;

    const int pos0 = (d_args ? d_args->pos : pos_arg) + tok_off;
    const int tok_base = (int) blockIdx.z * 4;
    const int n_tok_cta = (n_tok - tok_base) < 4 ? (n_tok - tok_base) : 4;
    const int tok_last = tok_base + (n_tok_cta > 0 ? (n_tok_cta - 1) : 0);
    const int n_max = pos0 + tok_last + 1;
    const int j_beg = (int) (((int64_t) n_max * split) / n_splits);
    const int j_end = (int) (((int64_t) n_max * (split + 1)) / n_splits);

    if (j_beg >= j_end) {
        if (tid < n_h) {
            for (int t = 0; t < n_tok_cta; ++t) {
                float* pt = part + (((size_t) (tok_base + t) * (size_t) n_head + (size_t) (h_base + tid)) *
                                    (size_t) n_splits + (size_t) split) * kPartStride;
                pt[0] = -INFINITY;
                pt[1] = 0.0f;
            }
        }
        return;
    }

    const int tok0 = tok_base + tp * 2;
    const int tok1 = tok0 + 1;
    const bool has_t0 = (tok0 < n_tok);
    const bool has_t1 = (tok1 < n_tok);
    const int rhi_tok[2] = {pos0 + tok0, has_t1 ? (pos0 + tok1) : (pos0 + tok0)};
    const bool rok[2] = {(has_t0 && g < n_h), (has_t1 && g < n_h)};
    const int rtok[2] = {has_t0 ? tok0 : tok_base, has_t1 ? tok1 : (has_t0 ? tok0 : tok_base)};
    const int rhead = h_base + (g < n_h ? g : 0);

    // Load two-term FP16 query fragments (qf + ql) for this warp's token-pair.
    unsigned qf[KS][4], ql[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int e = r & 1;
            const int d = ds * SW + ks * 16 + 2 * tq + (r >> 1) * 8;
            if (rok[e]) {
                float2 v = *reinterpret_cast<const float2*>(
                    q + ((size_t) rtok[e] * (size_t) n_head + (size_t) rhead) * (size_t) D + (size_t) d);
                if ((d & 255) >= 64) {
                    const float2 kn = *reinterpret_cast<const float2*>(k_norm + d);
                    v.x *= kn.x;
                    v.y *= kn.y;
                }
                const __half2 hi = __floats2half2_rn(v.x, v.y);
                qf[ks][r] = *reinterpret_cast<const unsigned*>(&hi);
                const float2 hf = __half22float2(hi);
                ql[ks][r] = fl_pack_h2(v.x - hf.x, v.y - hf.y);
            } else {
                qf[ks][r] = 0u;
                ql[ks][r] = 0u;
            }
        }
    }

    const bool slice_has_rot = (ds == 0 || ds == 2);
    const int rot_base = (ds == 2) ? 64 : 0;

    // Preload k_norm for this thread's 4 rotated pairs (all 256 threads active: 16 keys x 16 threads/key!)
    const int j_rot = tid >> 4;           // 0..15
    const int d_rot = (tid & 15) * 4;     // 0, 4, 8, ..., 60
    const float4 kn_lo = *reinterpret_cast<const float4*>(k_norm + d_rot);
    const float4 kn_hi = *reinterpret_cast<const float4*>(k_norm + 256 + d_rot);

    float o[NT][4];
#pragma unroll
    for (int dt = 0; dt < NT; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};

    float* sx_tp = sx_base + (size_t) tp * 4u * 16u * (size_t) kSLd;
    float* sx_own = sx_tp + (size_t) ds * 16u * (size_t) kSLd;
    const size_t head_base = (size_t) kvh * (size_t) kv.cap;
    const uint8_t* kv_bytes = reinterpret_cast<const uint8_t*>(kv.v);

    // Async cp.async double-buffered raw KV stage across all 256 threads
    auto stage_tile = [&](int jt, int buf) {
        constexpr int kPerRow = (int) (kRawRow / 16u);
        constexpr int kTotal = kMma8hKeys * kPerRow;
        if constexpr (kDirectVt) {
            __half* vt_dst = vt_base + (size_t) buf * kVtElems;
#pragma unroll
            for (int i = tid; i < kTotal; i += 256) {
                const int j = i / kPerRow;
                const int c = i - j * kPerRow;
                const int key = jt + j;
                const bool ok = (key < j_end);
                const int cell = ok ? (kv.ring ? (key % kv.cap) : key) : 0;
                const uint8_t* src = kv_bytes + (head_base + (size_t) cell) * kRawRow + (size_t) c * 16u;
                fl_cp16(vt_dst + (size_t) j * (size_t) kMma8hLd + (size_t) c * 8u, src, ok);
            }
        } else {
            uint8_t* raw_dst = raw_sm + (size_t) buf * kRawStage;
            for (int i = tid; i < kTotal; i += 256) {
                const int j = i / kPerRow;
                const int c = i - j * kPerRow;
                const int key = jt + j;
                const bool ok = (key < j_end);
                const int cell = ok ? (kv.ring ? (key % kv.cap) : key) : 0;
                const uint8_t* src = kv_bytes + (head_base + (size_t) cell) * kRawRow + (size_t) c * 16u;
                fl_cp16(raw_dst + (size_t) j * kRawRow + (size_t) c * 16u, src, ok);
            }
        }
    };

    stage_tile(j_beg, 0);
    fl_cp_commit();

    int tile_idx = 0;
    for (int j_tile = j_beg; j_tile < j_end; j_tile += kMma8hKeys, ++tile_idx) {
        const int buf = tile_idx & 1;
        fl_cp_wait_all();
        __syncthreads();  // tile `buf` raw bytes ready AND all 8 warps finished previous tile's Vt/Kt/Kl/Sx

        __half* Vt = kDirectVt ? (vt_base + (size_t) buf * kVtElems) : vt_base;
        const uint8_t* raw_buf = raw_sm + (size_t) buf * kRawStage;

        // 1. Unpack raw_buf -> Vt across all 256 threads (4 items/thread; skipped for F16!)
        if constexpr (!kDirectVt) {
#pragma unroll
            for (int it = tid; it < kMma8hKeys * 64; it += 256) {
                const int j = it >> 6;
                const int d = (it & 63) * 8;
                *reinterpret_cast<uint4*>(Vt + (size_t) j * (size_t) kMma8hLd + (size_t) d) =
                    fl_unpack8_raw_f16<T>(raw_buf + (size_t) j * kRawRow, d);
            }
        }

        // 2. Derive Kt_rot + Kl_rot for 64 rotated pairs (ALL 256 threads active, 1 key x 4 pairs/thread!)
        {
            const int key_rot = j_tile + j_rot;
            float vlo[4], vhi[4];
            if constexpr (kDirectVt) {
                const uint8_t* vrow = reinterpret_cast<const uint8_t*>(Vt + (size_t) j_rot * (size_t) kMma8hLd);
                fl_unpack4_raw_f32<KvType::F16>(vrow, d_rot, vlo);
                fl_unpack4_raw_f32<KvType::F16>(vrow, 256 + d_rot, vhi);
            } else {
                const uint8_t* rrow = raw_buf + (size_t) j_rot * kRawRow;
                fl_unpack4_raw_f32<T>(rrow, d_rot, vlo);
                fl_unpack4_raw_f32<T>(rrow, 256 + d_rot, vhi);
            }

            float klo[4], khi[4];
            klo[0] = vlo[0] * kn_lo.x; klo[1] = vlo[1] * kn_lo.y; klo[2] = vlo[2] * kn_lo.z; klo[3] = vlo[3] * kn_lo.w;
            khi[0] = vhi[0] * kn_hi.x; khi[1] = vhi[1] * kn_hi.y; khi[2] = vhi[2] * kn_hi.z; khi[3] = vhi[3] * kn_hi.w;

            if (key_rot < j_end && rope_lo != nullptr && rope_hi != nullptr) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int d = d_rot + k;
                    if (d < n_pairs) {
                        float cs, sn;
                        rope_cs(rope_lo, rope_hi, n_pairs, key_rot, d, cs, sn);
                        const float a0 = klo[k];
                        const float b0 = khi[k];
                        klo[k] = fmaf(a0, cs, -b0 * sn);
                        khi[k] = fmaf(a0, sn,  b0 * cs);
                    }
                }
            }

            uint2 kth_lo, ktl_lo, kth_hi, ktl_hi;
            fl_pack4_two_term(klo, kth_lo, ktl_lo);
            fl_pack4_two_term(khi, kth_hi, ktl_hi);
            const size_t r_off = (size_t) j_rot * (size_t) kMma8hRotLd + (size_t) d_rot;
            *reinterpret_cast<uint2*>(kt_rot + r_off) = kth_lo;
            *reinterpret_cast<uint2*>(kt_rot + r_off + 64) = kth_hi;
            *reinterpret_cast<uint2*>(kl_rot + r_off) = ktl_lo;
            *reinterpret_cast<uint2*>(kl_rot + r_off + 64) = ktl_hi;
        }

        // Launch async fetch of tile + 1 into `buf ^ 1` NOW so HBM runs in parallel with all MMA below!
        if (j_tile + kMma8hKeys < j_end) {
            stage_tile(j_tile + kMma8hKeys, buf ^ 1);
        }
        fl_cp_commit();
        __syncthreads();

        // 3. Tensor-Core Q * K^T for both token-pairs concurrently against shared Vt / kt_rot / kl_rot!
        float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        const int row_l = (lane & 7) + ((lane >> 4) << 3);
        const int col_l = ((lane >> 3) & 1) * 8;
        if (slice_has_rot) {
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                unsigned b0, b1, b2, b3;
                const size_t r_off = (size_t) row_l * (size_t) kMma8hRotLd + (size_t) (rot_base + ks * 16 + col_l);
                fl_ldsm_x4(b0, b1, b2, b3, kt_rot + r_off);
                fl_mma16816(s[0], qf[ks], b0, b1);
                fl_mma16816(s[1], qf[ks], b2, b3);
                fl_mma16816(s[0], ql[ks], b0, b1);
                fl_mma16816(s[1], ql[ks], b2, b3);
                fl_ldsm_x4(b0, b1, b2, b3, kl_rot + r_off);
                fl_mma16816(s[0], qf[ks], b0, b1);
                fl_mma16816(s[1], qf[ks], b2, b3);
            }
#pragma unroll
            for (int ks = 4; ks < KS; ++ks) {
                unsigned b0, b1, b2, b3;
                const size_t v_off = (size_t) row_l * (size_t) kMma8hLd + (size_t) (ds * SW + ks * 16 + col_l);
                fl_ldsm_x4(b0, b1, b2, b3, Vt + v_off);
                fl_mma16816(s[0], qf[ks], b0, b1);
                fl_mma16816(s[1], qf[ks], b2, b3);
                fl_mma16816(s[0], ql[ks], b0, b1);
                fl_mma16816(s[1], ql[ks], b2, b3);
            }
        } else {
#pragma unroll
            for (int ks = 0; ks < KS; ++ks) {
                unsigned b0, b1, b2, b3;
                const size_t v_off = (size_t) row_l * (size_t) kMma8hLd + (size_t) (ds * SW + ks * 16 + col_l);
                fl_ldsm_x4(b0, b1, b2, b3, Vt + v_off);
                fl_mma16816(s[0], qf[ks], b0, b1);
                fl_mma16816(s[1], qf[ks], b2, b3);
                fl_mma16816(s[0], ql[ks], b0, b1);
                fl_mma16816(s[1], ql[ks], b2, b3);
            }
        }

        if constexpr (kAliasSx) {
            __syncthreads();  // all warps finished reading kt_rot / kl_rot before sx_base aliases them
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            *reinterpret_cast<float2*>(sx_own + (size_t) g * (size_t) kSLd + nt * 8 + 2 * tq) =
                make_float2(s[nt][0], s[nt][1]);
            *reinterpret_cast<float2*>(sx_own + (size_t) (g + 8) * (size_t) kSLd + nt * 8 + 2 * tq) =
                make_float2(s[nt][2], s[nt][3]);
        }
        __syncthreads();

        // 4. Cross-slice score reduction (per token-pair) + online base-2 FP32 softmax
        unsigned pa[4];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[2][2];
            float mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const size_t off = (size_t) (g + 8 * e) * (size_t) kSLd + (size_t) (nt * 8 + 2 * tq + c);
                    const float x = (sx_tp[off] + sx_tp[1u * 16u * kSLd + off]) +
                                    (sx_tp[2u * 16u * kSLd + off] + sx_tp[3u * 16u * kSLd + off]);
                    const int key = j_tile + nt * 8 + 2 * tq + c;
                    const bool ok = (key < j_end) && (key <= rhi_tok[e]);
                    v[nt][c] = ok ? (x * kLog2e) : -INFINITY;
                    mx = fmaxf(mx, v[nt][c]);
                }
            }
            mx = fl_quad_max(mx);
            const float mn = fmaxf(m[e], mx);
            const float corr = (m[e] == -INFINITY || mn == -INFINITY) ? 1.0f : fl_exp2f(m[e] - mn);
            const float p00 = (v[0][0] == -INFINITY) ? 0.0f : fl_exp2f(v[0][0] - mn);
            const float p01 = (v[0][1] == -INFINITY) ? 0.0f : fl_exp2f(v[0][1] - mn);
            const float p10 = (v[1][0] == -INFINITY) ? 0.0f : fl_exp2f(v[1][0] - mn);
            const float p11 = (v[1][1] == -INFINITY) ? 0.0f : fl_exp2f(v[1][1] - mn);
            pa[e]     = fl_pack_h2(p00, p01);
            pa[e + 2] = fl_pack_h2(p10, p11);
            l[e] = l[e] * corr + ((p00 + p01) + (p10 + p11));
            m[e] = mn;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                o[dt][2 * e] *= corr;
                o[dt][2 * e + 1] *= corr;
            }
        }

        // 5. Tensor-Core P * V accumulation into FP32 output registers
#pragma unroll
        for (int dt = 0; dt < NT; dt += 2) {
            unsigned b0, b1, b2, b3;
            fl_ldsm_x4_t(b0, b1, b2, b3,
                         Vt + (size_t) (lane & 15) * (size_t) kMma8hLd +
                              (size_t) (ds * SW + dt * 8 + (lane >> 4) * 8));
            fl_mma16816(o[dt], pa, b0, b1);
            fl_mma16816(o[dt + 1], pa, b2, b3);
        }
    }

    // Epilogue: each (tp, ds) warp owns disjoint (token-pair, dim-slice) -> write directly to `part`
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = fl_quad_sum(l[e]);
        if (!rok[e]) continue;
        float* p_h = part + (((size_t) rtok[e] * (size_t) n_head + (size_t) rhead) * (size_t) n_splits +
                             (size_t) split) * kPartStride;
        if (ds == 0 && tq == 0) {
            p_h[0] = (m[e] == -INFINITY) ? -INFINITY : (m[e] * kLn2);
            p_h[1] = L;
        }
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            *reinterpret_cast<float2*>(p_h + 2 + ds * SW + dt * 8 + 2 * tq) =
                make_float2(o[dt][2 * e], o[dt][2 * e + 1]);
        }
    }
#endif
}

template <KvType T>
void launch_global_keqv_8h_batch4_t(const G4KvLayer& kv, const float* q, const float* k_norm, const G4RopeTab& rtab,
                                    float* part, int n_head, int n_splits, const G4StepArgs* d_args, int pos0,
                                    int n_tok, dim3 grid, cudaStream_t s, int tok_off = 0) {
    constexpr size_t kSmem = mma8h_nq4_smem_bytes<T>();
    if constexpr (kSmem > 49152u) {
        static bool attr_set = false;
        if (!attr_set) {
            FLCK(cudaFuncSetAttribute(k_flash_global_keqv_8h_batch4<T>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      (int) kSmem));
            attr_set = true;
        }
    }
    k_flash_global_keqv_8h_batch4<T><<<grid, 256, kSmem, s>>>(
        kv, q, k_norm, rtab.lo, rtab.hi, rtab.n_pairs, part, n_head, n_splits, d_args, pos0, n_tok, tok_off);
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

int choose_global_splits_8h(int n_bucket, int grid_x) {
    static const int sm_count = []() {
        int dev = 0, sms = 36;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        }
        return sms > 0 ? sms : 36;
    }();
    // 2 CTAs/SM -> 1 full wave = 2 * sm_count CTAs across grid_x * n_splits.
    // A single exact full wave keeps every SM saturated with zero wave-tail quantization and minimal combine cost.
    const int gx = grid_x > 0 ? grid_x : 1;
    const int wave = (std::max)(1, (2 * sm_count + gx - 1) / gx);
    int target = wave;
    if (n_bucket <= 512) {
        target = (std::max)(1, (sm_count + gx - 1) / gx);
    }
    return (std::min)(kMaxFlashSplits, (std::max)(1, target));
}

int choose_global_splits_8h_nq4(int n_bucket, int grid_x) {
    static const int sm_count = []() {
        int dev = 0, sms = 36;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        }
        return sms > 0 ? sms : 36;
    }();
    // 256 threads/CTA -> 1 CTA/SM = 8 warps/SM; 1 full wave = sm_count CTAs across grid_x * n_splits.
    const int gx = grid_x > 0 ? grid_x : 1;
    int target = (std::max)(1, (sm_count + gx - 1) / gx);
    if (n_bucket <= 512) {
        target = (std::max)(1, (sm_count / 2 + gx - 1) / gx);
    }
    return (std::min)(kMaxFlashSplits, (std::max)(1, target));
}

bool use_global_keqv_8h_nq4() {
#if defined(SLENDER_USE_HIP)
    return false;
#else
    const char* v = std::getenv("SLENDER_G4_GLOBAL_NQ4");
    return !(v && v[0] == '0' && v[1] == '\0');
#endif
}

bool use_global_keqv_8h() {
    static const bool env_ok = []() {
        const char* v = std::getenv("SLENDER_G4_ATTN_8H");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    if (!env_ok) return false;
#if defined(SLENDER_USE_HIP)
    return false;   // NVIDIA assembly; HIP reports the gfx major as the compute capability
#endif
    static int dev_ok[64] = {};   // 0 unknown, 1 no (< sm_80), 2 yes (sm_80+)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (dev_ok[dev] == 0) {
        int major = 0;
        const bool ok = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
                        (slender::cc_major_of(major) >= 8);
        if (!ok) (void) cudaGetLastError();
        dev_ok[dev] = ok ? 2 : 1;
    }
    return dev_ok[dev] == 2;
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
        const int nf = (std::min)(half, rope.n_factor);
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
    tab.n_hi = (std::max)(1, (ctx + 255) / 256);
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
    const int gqa = n_head / kv.n_kv;
    const cudaStream_t s = (cudaStream_t) stream;
    if (use_global_keqv_8h() && rtab.n_pairs <= 64) {
        const int groups_per_kv = (gqa + 7) >> 3;
        const int grid_x = kv.n_kv * groups_per_kv;
        const int n_splits = choose_global_splits_8h(n_bucket, grid_x);
        const dim3 grid((unsigned) grid_x, (unsigned) n_splits);
        switch (kv.type) {
        case KvType::F32:
            launch_global_keqv_8h_dev_t<KvType::F32>(kv, q, k_norm, rtab, part, n_head, n_splits, d_args, pos_arg, grid, s);
            break;
        case KvType::F16:
            launch_global_keqv_8h_dev_t<KvType::F16>(kv, q, k_norm, rtab, part, n_head, n_splits, d_args, pos_arg, grid, s);
            break;
        case KvType::Fp8:
            launch_global_keqv_8h_dev_t<KvType::Fp8>(kv, q, k_norm, rtab, part, n_head, n_splits, d_args, pos_arg, grid, s);
            break;
        case KvType::Q8_0:
            launch_global_keqv_8h_dev_t<KvType::Q8_0>(kv, q, k_norm, rtab, part, n_head, n_splits, d_args, pos_arg, grid, s);
            break;
        }
        k_flash_combine_dev<<<(unsigned) n_head, 256, 0, s>>>(part, out, n_splits, D);
        FLCK(cudaGetLastError());
        return;
    }
    const int n_splits = choose_global_splits(n_bucket);
    const int groups_per_kv = (gqa + 1) >> 1;
    const dim3 grid((unsigned) (kv.n_kv * groups_per_kv), (unsigned) n_splits);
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
    const int gqa = n_head / kv.n_kv;
    const cudaStream_t s = (cudaStream_t) stream;
    if (use_global_keqv_8h() && rtab.n_pairs <= 64) {
        const int groups_per_kv = (gqa + 7) >> 3;
        const int grid_x = kv.n_kv * groups_per_kv;
        if (T >= 3 && use_global_keqv_8h_nq4() && !(T == 5 && kv.type == KvType::F16)) {
            const int nb = n_bucket > 0 ? n_bucket : (pos0 + T);
            const size_t q_tok_stride = (size_t) n_head * (size_t) D;
            for (int t0 = 0; t0 < T;) {
                const int rem = T - t0;
                const float* qt = q + (size_t) t0 * q_tok_stride;
                float* ot = out + (size_t) t0 * q_tok_stride;
                if (rem >= 3) {
                    const int cnt = rem < 4 ? rem : 4;
                    const int n_splits = choose_global_splits_8h_nq4(nb, grid_x);
                    const dim3 grid((unsigned) grid_x, (unsigned) n_splits, 1u);
                    switch (kv.type) {
                    case KvType::F32:
                        launch_global_keqv_8h_batch4_t<KvType::F32>(kv, qt, k_norm, rtab, part, n_head, n_splits, d_args, pos0, cnt, grid, s, t0);
                        break;
                    case KvType::F16:
                        launch_global_keqv_8h_batch4_t<KvType::F16>(kv, qt, k_norm, rtab, part, n_head, n_splits, d_args, pos0, cnt, grid, s, t0);
                        break;
                    case KvType::Fp8:
                        launch_global_keqv_8h_batch4_t<KvType::Fp8>(kv, qt, k_norm, rtab, part, n_head, n_splits, d_args, pos0, cnt, grid, s, t0);
                        break;
                    case KvType::Q8_0:
                        launch_global_keqv_8h_batch4_t<KvType::Q8_0>(kv, qt, k_norm, rtab, part, n_head, n_splits, d_args, pos0, cnt, grid, s, t0);
                        break;
                    }
                    k_flash_combine_batch<<<dim3((unsigned) n_head, (unsigned) cnt), 256, 0, s>>>(part, ot, n_head, n_splits, D);
                    t0 += cnt;
                } else if (rem == 2) {
                    const int n_splits = choose_global_splits_8h(nb, grid_x);
                    const dim3 grid((unsigned) grid_x, (unsigned) n_splits, 1u);
                    switch (kv.type) {
                    case KvType::F32:
                        launch_global_keqv_8h_batch_t<KvType::F32>(kv, qt, k_norm, rtab, part, n_head, n_splits, d_args, pos0, 2, grid, s, t0);
                        break;
                    case KvType::F16:
                        launch_global_keqv_8h_batch_t<KvType::F16>(kv, qt, k_norm, rtab, part, n_head, n_splits, d_args, pos0, 2, grid, s, t0);
                        break;
                    case KvType::Fp8:
                        launch_global_keqv_8h_batch_t<KvType::Fp8>(kv, qt, k_norm, rtab, part, n_head, n_splits, d_args, pos0, 2, grid, s, t0);
                        break;
                    case KvType::Q8_0:
                        launch_global_keqv_8h_batch_t<KvType::Q8_0>(kv, qt, k_norm, rtab, part, n_head, n_splits, d_args, pos0, 2, grid, s, t0);
                        break;
                    }
                    k_flash_combine_batch<<<dim3((unsigned) n_head, 2u), 256, 0, s>>>(part, ot, n_head, n_splits, D);
                    t0 += 2;
                } else {
                    const int n_splits = choose_global_splits_8h(nb, grid_x);
                    const dim3 grid((unsigned) grid_x, (unsigned) n_splits);
                    switch (kv.type) {
                    case KvType::F32:
                        launch_global_keqv_8h_dev_t<KvType::F32>(kv, qt, k_norm, rtab, part, n_head, n_splits, d_args, pos0, grid, s, t0);
                        break;
                    case KvType::F16:
                        launch_global_keqv_8h_dev_t<KvType::F16>(kv, qt, k_norm, rtab, part, n_head, n_splits, d_args, pos0, grid, s, t0);
                        break;
                    case KvType::Fp8:
                        launch_global_keqv_8h_dev_t<KvType::Fp8>(kv, qt, k_norm, rtab, part, n_head, n_splits, d_args, pos0, grid, s, t0);
                        break;
                    case KvType::Q8_0:
                        launch_global_keqv_8h_dev_t<KvType::Q8_0>(kv, qt, k_norm, rtab, part, n_head, n_splits, d_args, pos0, grid, s, t0);
                        break;
                    }
                    k_flash_combine_dev<<<(unsigned) n_head, 256, 0, s>>>(part, ot, n_splits, D);
                    t0 += 1;
                }
            }
            FLCK(cudaGetLastError());
            return;
        }
        const int grid_z = (T + 1) / 2;
        const int n_splits = choose_global_splits_8h(n_bucket > 0 ? n_bucket : (pos0 + T), grid_x * grid_z);
        const dim3 grid((unsigned) grid_x, (unsigned) n_splits, (unsigned) grid_z);
        switch (kv.type) {
        case KvType::F32:
            launch_global_keqv_8h_batch_t<KvType::F32>(kv, q, k_norm, rtab, part, n_head, n_splits, d_args, pos0, T, grid, s);
            break;
        case KvType::F16:
            launch_global_keqv_8h_batch_t<KvType::F16>(kv, q, k_norm, rtab, part, n_head, n_splits, d_args, pos0, T, grid, s);
            break;
        case KvType::Fp8:
            launch_global_keqv_8h_batch_t<KvType::Fp8>(kv, q, k_norm, rtab, part, n_head, n_splits, d_args, pos0, T, grid, s);
            break;
        case KvType::Q8_0:
            launch_global_keqv_8h_batch_t<KvType::Q8_0>(kv, q, k_norm, rtab, part, n_head, n_splits, d_args, pos0, T, grid, s);
            break;
        }
        k_flash_combine_batch<<<dim3((unsigned) n_head, (unsigned) T), 256, 0, s>>>(part, out, n_head, n_splits, D);
        FLCK(cudaGetLastError());
        return;
    }
    const int n_splits = choose_global_splits(n_bucket > 0 ? n_bucket : (pos0 + T));
    const int groups_per_kv = (gqa + 1) >> 1;
    const dim3 grid((unsigned) (kv.n_kv * groups_per_kv), (unsigned) n_splits, (unsigned) T);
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

}  // namespace slender::models::gemma4::gpu
