// src/kernels/cuda/dense_i8_tc.cu - Clean-room MIT INT8 Tensor Core dense decode GEMM (sm_80+: Ampere..Blackwell).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Slender / SlenderEngine contributors
//
// Derived strictly from NVIDIA PTX ISA mma.sync.aligned.m16n8k32 / m16n8k16 (.s32.s8.s8.s32) and cp.async.cg
// over standard GGUF block layouts (Q8_0=8, Q2_K=10, Q3_K=11, Q4_K=12, Q5_K=13, Q6_K=14, IQ4_NL=20, IQ4_XS=23):
//   - Exact INT32 dot products per block (zero lossy weight/scale truncation; IQ3_XXS / IQ3_S excluded).
//   - Q8_0: single-pass K=512 cp.async.cg (40 shared-expert down_proj layers, 0-ULP identical to K_CHUNK=256),
//     double-buffered K_CHUNK=256 cp.async.cg (single-output + fused 1..3-segment multi-output for GDN QKV+Z,
//     QSA Q+K+V / K+V, and shared-expert gate+up), plus non-cp.async SMEM fallback.
//   - Q6_K: double-buffered 128-bit cp.async.cg (BM=16 / BM=32 / BM=64 via dense_q6k_cpasync.cuh) for large-vocab
//     Q6_K LM heads (248,320 rows) and dense projections.
//   - K-quants & IQ4: high-occupancy 8-warp K-split INT8 TC decode kernel.
#include "slender/kernels/dense_i8_tc.hpp"
#include "slender/kernels/native_mmvq.hpp"
#include "slender/kernels/window_limits.hpp"
#include "slender/kernels/pdl.hpp"
#include "slender/core/defaults_026.hpp"
#include "slender/core/emulate.hpp"
#include "slender/platform/slender_env.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace slender::kernels {
namespace {

constexpr int kTypeQ8_0   = 8;
constexpr int kTypeQ2_K   = 10;
constexpr int kTypeQ3_K   = 11;
constexpr int kTypeQ4_K   = 12;
constexpr int kTypeQ5_K   = 13;
constexpr int kTypeQ6_K   = 14;
constexpr int kTypeIQ4_NL = 20;
constexpr int kTypeIQ4_XS = 23;

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

struct DenseQ8MultiArgs {
    const uint8_t* w0;
    float* y0;
    int n_out0;
    const uint8_t* w1;
    float* y1;
    int n_out1;
    int tile1;
    const uint8_t* w2;
    float* y2;
    int n_out2;
    int tile2;
    int n_segs;
};

#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define SLENDER_DENSE_I8_SM80 1
#else
#define SLENDER_DENSE_I8_SM80 0
#endif

// Standard IQ4_NL / IQ4_XS non-linear int8 codebook packed as 4 little-endian uint32 immediates:
//   {-127, -104, -83, -65}, {-49, -35, -22, -10}, {1, 13, 25, 38}, {53, 69, 89, 113}
constexpr uint32_t kIq4NlW0 = 0xBFAD9881u;
constexpr uint32_t kIq4NlW1 = 0xF6EADDCFu;
constexpr uint32_t kIq4NlW2 = 0x26190D01u;
constexpr uint32_t kIq4NlW3 = 0x71594535u;

#if SLENDER_DENSE_I8_SM80

// 2-byte-aligned SMEM loads for GGUF formats whose block stride is 2 mod 4 (Q8_0=34B, Q3_K=110B, Q6_K=210B, IQ4_NL=18B).
__device__ __forceinline__ uint32_t smem_ld32_b2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
}

__device__ __forceinline__ float smem_ld_fp16_b2(const uint8_t* p) {
    const uint16_t bits = *reinterpret_cast<const uint16_t*>(p);
    return __half2float(__ushort_as_half(bits));
}

// Fast 16-entry signed int8 LUT via __byte_perm: maps 4 low nibbles -> .x and 4 high nibbles -> .y.
__device__ __forceinline__ uint2 iq4nl_lut8(uint32_t q4_bytes) {
    const uint32_t sel = 0x32103210u | ((q4_bytes & 0x88888888u) >> 1);
    const uint32_t lo0 = __byte_perm(kIq4NlW0, kIq4NlW1, q4_bytes);
    const uint32_t hi0 = __byte_perm(kIq4NlW2, kIq4NlW3, q4_bytes);
    const uint32_t t0 = __byte_perm(lo0, hi0, sel);
    const uint32_t lo1 = __byte_perm(kIq4NlW0, kIq4NlW1, q4_bytes >> 16);
    const uint32_t hi1 = __byte_perm(kIq4NlW2, kIq4NlW3, q4_bytes >> 16);
    const uint32_t t1 = __byte_perm(lo1, hi1, sel >> 16);
    return make_uint2(__byte_perm(t0, t1, 0x6420), __byte_perm(t0, t1, 0x7531));
}

// Decode Q3_K signed 6-bit scale (us - 32) at sub-block index is in 0..15.
__device__ __forceinline__ int decode_q3k_scale(const uint8_t* scales, int is) {
    const int us = is < 4  ? ((scales[is] & 0xF) | (((scales[is + 8] >> 0) & 3) << 4)) :
                   is < 8  ? ((scales[is] & 0xF) | (((scales[is + 4] >> 2) & 3) << 4)) :
                   is < 12 ? ((scales[is - 8] >> 4) | (((scales[is] >> 4) & 3) << 4)) :
                             ((scales[is - 8] >> 4) | (((scales[is - 4] >> 6) & 3) << 4));
    return us - 32;
}

// Decode Q4_K / Q5_K 6-bit scale and min for sub-block sb in 0..7.
__device__ __forceinline__ void decode_k4_scale_min(const uint8_t* scales, int sb, float& sc, float& mn) {
    uint8_t s, m;
    if (sb < 4) {
        s = scales[sb] & 63u;
        m = scales[sb + 4] & 63u;
    } else {
        s = (scales[sb + 4] & 0x0Fu) | ((scales[sb - 4] >> 6) << 4);
        m = (scales[sb + 4] >> 4) | ((scales[sb] >> 6) << 4);
    }
    sc = (float) s;
    mn = (float) m;
}

__device__ __forceinline__ void mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_s8_m16n8k16(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

#endif  // SLENDER_DENSE_I8_SM80

__device__ __host__ constexpr size_t row_bytes_of(int ggml_type, int n_in) {
    switch (ggml_type) {
        case kTypeQ8_0:   return (size_t) (n_in >> 5) * 34u;
        case kTypeQ2_K:   return (size_t) (n_in >> 8) * 84u;
        case kTypeQ3_K:   return (size_t) (n_in >> 8) * 110u;
        case kTypeQ4_K:   return (size_t) (n_in >> 8) * 144u;
        case kTypeQ5_K:   return (size_t) (n_in >> 8) * 176u;
        case kTypeQ6_K:   return (size_t) (n_in >> 8) * 210u;
        case kTypeIQ4_NL: return (size_t) (n_in >> 5) * 18u;
        case kTypeIQ4_XS: return (size_t) (n_in >> 8) * 136u;
        default: return 0u;
    }
}

template <int GTYPE>
__device__ __host__ constexpr size_t chunk_bytes_of() {
    if constexpr (GTYPE == kTypeQ8_0) return 272u;
    else if constexpr (GTYPE == kTypeQ2_K) return 84u;
    else if constexpr (GTYPE == kTypeQ3_K) return 110u;
    else if constexpr (GTYPE == kTypeQ4_K) return 144u;
    else if constexpr (GTYPE == kTypeQ5_K) return 176u;
    else if constexpr (GTYPE == kTypeQ6_K) return 210u;
    else if constexpr (GTYPE == kTypeIQ4_NL) return 144u;
    else if constexpr (GTYPE == kTypeIQ4_XS) return 136u;
    else return 0u;
}

template <int GTYPE>
__device__ __host__ constexpr int chunk_u32_of() {
    return (int) ((chunk_bytes_of<GTYPE>() + 3u) >> 2);
}

// ---- High-Occupancy 8-Warp K-Split Decode Kernel (BM=16, 256 threads) ----
// Exact INT32 TC dot product for Q8_0 (non-256-multiple fallback), Q2_K, Q3_K, Q4_K, Q5_K, Q6_K (fallback),
// IQ4_NL, and IQ4_XS. Uses a shared union for activation staging and epilogue KW reduction to keep SMEM <= 20 KiB.
template <int GTYPE, int NTILES>
__global__ void __launch_bounds__(256) dense_i8_tc_decode_ksplit_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if SLENDER_DENSE_I8_SM80
    constexpr int MAX_T = NTILES * 8;
    constexpr int MAX_U32 = chunk_u32_of<GTYPE>();
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..7 -> sub-block b = warp within each K=256 chunk
    const int lane = tid & 31;
    const int g = lane >> 2;     // 0..7
    const int tig = lane & 3;    // 0..3

    const int r_base = (int) blockIdx.x * 16;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const int t_off = (int) blockIdx.y * MAX_T;
    if (t_off >= T) return;
    xq += (size_t) t_off * (size_t) nb32;
    y += (size_t) t_off * (size_t) n_out;
    T = (MAX_T < (T - t_off)) ? MAX_T : (T - t_off);
    const size_t rbytes = row_bytes_of(GTYPE, n_in);
    constexpr size_t kChunkBytes = chunk_bytes_of<GTYPE>();
    constexpr int kXsMul = (GTYPE == kTypeQ2_K) ? 2 : 1;
    constexpr bool kNeedXs = (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K || GTYPE == kTypeQ2_K);

    __shared__ alignas(16) uint32_t s_w[16][MAX_U32];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[MAX_T * 256];
            float dx[MAX_T * 8];
            float xs[kNeedXs ? (MAX_T * 8 * kXsMul) : 1];
        } x;
        float red[8][MAX_T][16];
    } u;

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(s_w[g]);
    const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(s_w[8 + g]);

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        const int nb_here = (8 < (nb32 - k_blk0)) ? 8 : (nb32 - k_blk0);
        const int n_bytes = (GTYPE == kTypeQ8_0) ? (nb_here * 34) :
                            (GTYPE == kTypeIQ4_NL) ? (nb_here * 18) : (int) kChunkBytes;
        const int full_u32 = n_bytes >> 2;
        const bool has_tail2 = (n_bytes & 2) != 0;
        const size_t blk_off = (GTYPE == kTypeQ8_0) ? ((size_t) k_blk0 * 34u) :
                               (GTYPE == kTypeIQ4_NL) ? ((size_t) k_blk0 * 18u) :
                               ((size_t) (k_blk0 >> 3) * kChunkBytes);

        if (tid < MAX_T * 8) {
            const int t = tid >> 3;
            const int b = tid & 7;
            if (t < T && b < nb_here) {
                const Q81Block& blk = xq[(size_t) t * (size_t) nb32 + (size_t) (k_blk0 + b)];
                const float dx = __low2float(blk.ds);
                u.x.dx[tid] = dx;
                const uint32_t* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
                const uint32_t x0 = src32[0], x1 = src32[1], x2 = src32[2], x3 = src32[3];
                const uint32_t x4 = src32[4], x5 = src32[5], x6 = src32[6], x7 = src32[7];
                if constexpr (kNeedXs) {
                    int qsum0 = __dp4a(0x01010101, (int) x0, 0);
                    qsum0 = __dp4a(0x01010101, (int) x1, qsum0);
                    qsum0 = __dp4a(0x01010101, (int) x2, qsum0);
                    qsum0 = __dp4a(0x01010101, (int) x3, qsum0);
                    int qsum1 = __dp4a(0x01010101, (int) x4, 0);
                    qsum1 = __dp4a(0x01010101, (int) x5, qsum1);
                    qsum1 = __dp4a(0x01010101, (int) x6, qsum1);
                    qsum1 = __dp4a(0x01010101, (int) x7, qsum1);
                    if constexpr (GTYPE == kTypeQ2_K) {
                        u.x.xs[tid * 2 + 0] = dx * (float) qsum0;
                        u.x.xs[tid * 2 + 1] = dx * (float) qsum1;
                    } else {
                        u.x.xs[tid] = dx * (float) (qsum0 + qsum1);
                    }
                }
                uint4* dst4 = reinterpret_cast<uint4*>(u.x.xq + tid * 32);
                dst4[0] = make_uint4(x0, x1, x2, x3);
                dst4[1] = make_uint4(x4, x5, x6, x7);
            } else {
                u.x.dx[tid] = 0.0f;
                if constexpr (GTYPE == kTypeQ2_K) {
                    u.x.xs[tid * 2 + 0] = 0.0f;
                    u.x.xs[tid * 2 + 1] = 0.0f;
                } else if constexpr (kNeedXs) {
                    u.x.xs[tid] = 0.0f;
                }
                uint4* dst4 = reinterpret_cast<uint4*>(u.x.xq + tid * 32);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int lr = warp * 2 + rr;
            if (r_base + lr < n_out) {
                const uint8_t* p = weights + (size_t) (r_base + lr) * rbytes + blk_off;
                if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K || GTYPE == kTypeQ2_K) {
                    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(p);
                    for (int iw = lane; iw < full_u32; iw += 32) s_w[lr][iw] = __ldg(p32 + iw);
                } else {
                    const bool al4 = (((uintptr_t) p & 3u) == 0u);
                    for (int iw = lane; iw < full_u32; iw += 32) {
                        if (al4) {
                            s_w[lr][iw] = __ldg(reinterpret_cast<const uint32_t*>(p) + iw);
                        } else {
                            const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p + iw * 4);
                            s_w[lr][iw] = (uint32_t) __ldg(p16) | ((uint32_t) __ldg(p16 + 1) << 16);
                        }
                    }
                    if (has_tail2 && lane == 0) {
                        s_w[lr][full_u32] = (uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p + full_u32 * 4));
                    }
                }
            }
        }
        __syncthreads();

        const int b = warp;
        if (b < nb_here) {
            if constexpr (GTYPE == kTypeQ8_0) {
                const uint8_t* p0 = blk0 + b * 34;
                const uint8_t* p1 = blk1 + b * 34;
                const float dw0 = v0 ? smem_ld_fp16_b2(p0) : 0.0f;
                const float dw1 = v1 ? smem_ld_fp16_b2(p1) : 0.0f;
                const uint32_t a0 = v0 ? smem_ld32_b2(p0 + 2 + tig * 4) : 0u;
                const uint32_t a2 = v0 ? smem_ld32_b2(p0 + 18 + tig * 4) : 0u;
                const uint32_t a1 = v1 ? smem_ld32_b2(p1 + 2 + tig * 4) : 0u;
                const uint32_t a3 = v1 ? smem_ld32_b2(p1 + 18 + tig * 4) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(u.x.xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(u.x.xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * u.x.dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * u.x.dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * u.x.dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * u.x.dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            } else if constexpr (GTYPE == kTypeQ4_K) {
                const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
                const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                if (v0) decode_k4_scale_min(blk0 + 4, b, s0, mn0);
                if (v1) decode_k4_scale_min(blk1 + 4, b, s1, mn1);
                const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
                const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
                const int j = b >> 1, hi = b & 1;
                const uint32_t raw0_lo = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + tig * 4) : 0u;
                const uint32_t raw0_hi = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + 16 + tig * 4) : 0u;
                const uint32_t raw1_lo = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + tig * 4) : 0u;
                const uint32_t raw1_hi = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + 16 + tig * 4) : 0u;
                const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
                const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
                const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
                const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(u.x.xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(u.x.xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(ds0 * u.x.dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, u.x.xs[t0 * 8 + b], acc[nt][0]));
                    acc[nt][1] = fmaf(ds0 * u.x.dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, u.x.xs[t1 * 8 + b], acc[nt][1]));
                    acc[nt][2] = fmaf(ds1 * u.x.dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, u.x.xs[t0 * 8 + b], acc[nt][2]));
                    acc[nt][3] = fmaf(ds1 * u.x.dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, u.x.xs[t1 * 8 + b], acc[nt][3]));
                }
            } else if constexpr (GTYPE == kTypeQ5_K) {
                const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
                const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                if (v0) decode_k4_scale_min(blk0 + 4, b, s0, mn0);
                if (v1) decode_k4_scale_min(blk1 + 4, b, s1, mn1);
                const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
                const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
                const int j = b >> 1, hi = b & 1;
                const uint32_t qh0_lo = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + tig * 4) : 0u;
                const uint32_t qh0_hi = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 32 + tig * 4) : 0u;
                const uint32_t qh1_lo = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + tig * 4) : 0u;
                const uint32_t qh1_hi = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 32 + tig * 4) : 0u;
                const uint32_t raw0_lo = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 48 + 32 * j + tig * 4) : 0u;
                const uint32_t raw0_hi = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 48 + 32 * j + 16 + tig * 4) : 0u;
                const uint32_t raw1_lo = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 48 + 32 * j + tig * 4) : 0u;
                const uint32_t raw1_hi = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 48 + 32 * j + 16 + tig * 4) : 0u;
                const uint32_t q4_0l = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
                const uint32_t q4_0h = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
                const uint32_t q4_1l = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
                const uint32_t q4_1h = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
                const uint32_t a0 = q4_0l | (((qh0_lo >> b) & 0x01010101u) << 4);
                const uint32_t a2 = q4_0h | (((qh0_hi >> b) & 0x01010101u) << 4);
                const uint32_t a1 = q4_1l | (((qh1_lo >> b) & 0x01010101u) << 4);
                const uint32_t a3 = q4_1h | (((qh1_hi >> b) & 0x01010101u) << 4);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(u.x.xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(u.x.xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(ds0 * u.x.dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, u.x.xs[t0 * 8 + b], acc[nt][0]));
                    acc[nt][1] = fmaf(ds0 * u.x.dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, u.x.xs[t1 * 8 + b], acc[nt][1]));
                    acc[nt][2] = fmaf(ds1 * u.x.dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, u.x.xs[t0 * 8 + b], acc[nt][2]));
                    acc[nt][3] = fmaf(ds1 * u.x.dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, u.x.xs[t1 * 8 + b], acc[nt][3]));
                }
            } else if constexpr (GTYPE == kTypeQ6_K) {
                const float d0_all = v0 ? smem_ld_fp16_b2(blk0 + 208) : 0.0f;
                const float d1_all = v1 ? smem_ld_fp16_b2(blk1 + 208) : 0.0f;
                const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192);
                const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192);
                const int n = b >> 2;
                const int qid = b & 3;
                const int ql_off = 64 * n + ((qid & 1) ? 32 : 0);
#pragma unroll
                for (int half16 = 0; half16 < 2; ++half16) {
                    const int l0 = half16 * 16;
                    const int sub = 2 * b + half16;
                    const float dw0 = v0 ? (d0_all * (float) sc0_p[sub]) : 0.0f;
                    const float dw1 = v1 ? (d1_all * (float) sc1_p[sub]) : 0.0f;
                    const uint32_t qh0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 128 + 32 * n + l0 + tig * 4) : 0u;
                    const uint32_t qh1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 128 + 32 * n + l0 + tig * 4) : 0u;
                    const uint32_t src0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + ql_off + l0 + tig * 4) : 0u;
                    const uint32_t src1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + ql_off + l0 + tig * 4) : 0u;
                    const uint32_t lo0 = (qid < 2) ? (src0 & 0x0F0F0F0Fu) : ((src0 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t lo1 = (qid < 2) ? (src1 & 0x0F0F0F0Fu) : ((src1 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t a0 = __vsub4(lo0 | (((qh0 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                    const uint32_t a1 = __vsub4(lo1 | (((qh1 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                            u.x.xq + (tg * 8 + b) * 32 + l0 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0);
                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(dw0 * u.x.dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                        acc[nt][1] = fmaf(dw0 * u.x.dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                        acc[nt][2] = fmaf(dw1 * u.x.dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                        acc[nt][3] = fmaf(dw1 * u.x.dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                    }
                }
            } else if constexpr (GTYPE == kTypeIQ4_XS) {
                const float d0_all = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                const float d1_all = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                const uint16_t sh0 = v0 ? *reinterpret_cast<const uint16_t*>(blk0 + 2) : 0u;
                const uint16_t sh1 = v1 ? *reinterpret_cast<const uint16_t*>(blk1 + 2) : 0u;
                const uint32_t sl0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 4) : 0u;
                const uint32_t sl1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 4) : 0u;
                const int ls0 = (int) (((sl0 >> (4 * b)) & 0x0Fu) | (((sh0 >> (2 * b)) & 3u) << 4)) - 32;
                const int ls1 = (int) (((sl1 >> (4 * b)) & 0x0Fu) | (((sh1 >> (2 * b)) & 3u) << 4)) - 32;
                const float dw0 = v0 ? (d0_all * (float) ls0) : 0.0f;
                const float dw1 = v1 ? (d1_all * (float) ls1) : 0.0f;
                const uint32_t raw0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 8 + b * 16 + tig * 4) : 0u;
                const uint32_t raw1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 8 + b * 16 + tig * 4) : 0u;
                const uint2 w0_lh = iq4nl_lut8(raw0);
                const uint2 w1_lh = iq4nl_lut8(raw1);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(u.x.xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(u.x.xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, w0_lh.x, w1_lh.x, w0_lh.y, w1_lh.y, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * u.x.dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * u.x.dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * u.x.dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * u.x.dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            } else if constexpr (GTYPE == kTypeIQ4_NL) {
                const uint8_t* p0 = blk0 + b * 18;
                const uint8_t* p1 = blk1 + b * 18;
                const float dw0 = v0 ? smem_ld_fp16_b2(p0) : 0.0f;
                const float dw1 = v1 ? smem_ld_fp16_b2(p1) : 0.0f;
                const uint32_t raw0 = v0 ? smem_ld32_b2(p0 + 2 + tig * 4) : 0u;
                const uint32_t raw1 = v1 ? smem_ld32_b2(p1 + 2 + tig * 4) : 0u;
                const uint2 w0_lh = iq4nl_lut8(raw0);
                const uint2 w1_lh = iq4nl_lut8(raw1);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(u.x.xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(u.x.xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, w0_lh.x, w1_lh.x, w0_lh.y, w1_lh.y, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * u.x.dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * u.x.dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * u.x.dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * u.x.dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            } else if constexpr (GTYPE == kTypeQ2_K) {
                const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0 + 80) : __floats2half2_rn(0.0f, 0.0f);
                const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1 + 80) : __floats2half2_rn(0.0f, 0.0f);
                const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
                const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
                const int n = b >> 2, shift = 2 * (b & 3);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint8_t sc0 = v0 ? blk0[2 * b + h] : 0u;
                    const uint8_t sc1 = v1 ? blk1[2 * b + h] : 0u;
                    const float ds0 = d0_all * (float) (sc0 & 0x0Fu), ms0 = m0_all * (float) (sc0 >> 4);
                    const float ds1 = d1_all * (float) (sc1 & 0x0Fu), ms1 = m1_all * (float) (sc1 >> 4);
                    const uint32_t q0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * n + h * 16 + tig * 4) : 0u;
                    const uint32_t q1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * n + h * 16 + tig * 4) : 0u;
                    const uint32_t a0 = (q0 >> shift) & 0x03030303u;
                    const uint32_t a1 = (q1 >> shift) & 0x03030303u;
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(u.x.xq + (tg * 8 + b) * 32 + h * 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0);
                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(ds0 * u.x.dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, u.x.xs[(t0 * 8 + b) * 2 + h], acc[nt][0]));
                        acc[nt][1] = fmaf(ds0 * u.x.dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, u.x.xs[(t1 * 8 + b) * 2 + h], acc[nt][1]));
                        acc[nt][2] = fmaf(ds1 * u.x.dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, u.x.xs[(t0 * 8 + b) * 2 + h], acc[nt][2]));
                        acc[nt][3] = fmaf(ds1 * u.x.dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, u.x.xs[(t1 * 8 + b) * 2 + h], acc[nt][3]));
                    }
                }
            } else if constexpr (GTYPE == kTypeQ3_K) {
                const float d0_all = v0 ? smem_ld_fp16_b2(blk0 + 108) : 0.0f;
                const float d1_all = v1 ? smem_ld_fp16_b2(blk1 + 108) : 0.0f;
                const int n = b >> 2, shift = 2 * (b & 3);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float dw0 = v0 ? (d0_all * (float) decode_q3k_scale(blk0 + 96, 2 * b + h)) : 0.0f;
                    const float dw1 = v1 ? (d1_all * (float) decode_q3k_scale(blk1 + 96, 2 * b + h)) : 0.0f;
                    const uint32_t ql0 = v0 ? ((smem_ld32_b2(blk0 + 32 + 32 * n + h * 16 + tig * 4) >> shift) & 0x03030303u) : 0u;
                    const uint32_t ql1 = v1 ? ((smem_ld32_b2(blk1 + 32 + 32 * n + h * 16 + tig * 4) >> shift) & 0x03030303u) : 0u;
                    const uint32_t mh0 = v0 ? (((smem_ld32_b2(blk0 + h * 16 + tig * 4) >> b) & 0x01010101u) << 2) : 0u;
                    const uint32_t mh1 = v1 ? (((smem_ld32_b2(blk1 + h * 16 + tig * 4) >> b) & 0x01010101u) << 2) : 0u;
                    const uint32_t a0 = v0 ? (uint32_t) __vsub4((int) (ql0 | mh0), 0x04040404) : 0u;
                    const uint32_t a1 = v1 ? (uint32_t) __vsub4((int) (ql1 | mh1), 0x04040404) : 0u;
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(u.x.xq + (tg * 8 + b) * 32 + h * 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0);
                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(dw0 * u.x.dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                        acc[nt][1] = fmaf(dw0 * u.x.dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                        acc[nt][2] = fmaf(dw1 * u.x.dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                        acc[nt][3] = fmaf(dw1 * u.x.dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[warp][t0][g] = acc[nt][0];
        u.red[warp][t1][g] = acc[nt][1];
        u.red[warp][t0][8 + g] = acc[nt][2];
        u.red[warp][t1][8 + g] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int row = r_base + lr;
        if (row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += u.red[w][tk][lr];
            y[(size_t) tk * (size_t) n_out + (size_t) row] = sum;
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

// ---- Coalesced uint4 SMEM-staged Q8_0 INT8 Tensor Core Kernel (BM=16, K_CHUNK=256) ----
template <int KW, int TW, int NTILES>
__global__ void __launch_bounds__(256) dense_i8_tc_q8_smem_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if SLENDER_DENSE_I8_SM80
    static_assert(KW * TW == 8, "8 warps per CTA");
    static_assert((8 % KW) == 0, "KW divides 8 Q8_0 blocks per 256-col chunk");
    constexpr int B_PER_W = 8 / KW;
    constexpr int BN_W = NTILES * 8;
    constexpr int BN = TW * BN_W;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int kw = (TW == 1) ? warp : (warp / TW);
    const int tw = (TW == 1) ? 0 : (warp % TW);

    const int m0 = (int) blockIdx.x * 16;
    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) nb32 * 34u;

    __shared__ alignas(16) uint8_t s_w[16 * 272];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * 256];
            float dx[BN * 8];
        } x;
        float red[KW * BN * 16];
    } u;

    const int tok_base = tw * BN_W;
    const int8_t* my_xq = u.x.xq + tok_base * 256;
    const float* my_dx = u.x.dx + tok_base * 8;
    const int b_start = kw * B_PER_W;

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int w_row = tid >> 4;
    const int w_vec = tid & 15;
    const bool w_ok = (m0 + w_row) < n_out;
    const bool w16_ok = (tid < 16) && ((m0 + tid) < n_out);

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        if (w_ok) {
            const uint8_t* src = weights + (size_t) (m0 + w_row) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + w_row * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src) + w_vec);
        }
        if (w16_ok) {
            const uint8_t* src = weights + (size_t) (m0 + tid) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + tid * 272)[16] = __ldg(reinterpret_cast<const uint4*>(src) + 16);
        }

        for (int idx = tid; idx < BN * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            if (tk < T) {
                const Q81Block& blk = xq[(size_t) tk * (size_t) nb32 + (size_t) (k_blk0 + b)];
                u.x.dx[idx] = __low2float(blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + idx * 32);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.x.dx[idx] = 0.0f;
                uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + idx * 32);
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (tok_base < T) {
#pragma unroll
            for (int bi = 0; bi < B_PER_W; ++bi) {
                const int b = b_start + bi;
                const uint8_t* blk0 = s_w + g * 272 + b * 34;
                const uint8_t* blk1 = s_w + (g + 8) * 272 + b * 34;
                const float dw0 = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                const float dw1 = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                const uint32_t a0 = v0 ? smem_ld32_b2(blk0 + 2 + tig * 4) : 0u;
                const uint32_t a2 = v0 ? smem_ld32_b2(blk0 + 2 + 16 + tig * 4) : 0u;
                const uint32_t a1 = v1 ? smem_ld32_b2(blk1 + 2 + tig * 4) : 0u;
                const uint32_t a3 = v1 ? smem_ld32_b2(blk1 + 2 + 16 + tig * 4) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * my_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * my_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * my_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * my_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = tok_base + nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[(kw * BN + t0) * 16 + g] = acc[nt][0];
        u.red[(kw * BN + t1) * 16 + g] = acc[nt][1];
        u.red[(kw * BN + t0) * 16 + 8 + g] = acc[nt][2];
        u.red[(kw * BN + t1) * 16 + 8 + g] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int row = m0 + lr;
        if (row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < KW; ++k) sum += u.red[(k * BN + tk) * 16 + lr];
            y[(size_t) tk * (size_t) n_out + (size_t) row] = sum;
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

// ---- Fused 1..3-Segment SMEM-staged Q8_0 INT8 TC Kernel (non-cp.async fallback, 0-ULP identical) ----
template <int KW, int TW, int NTILES>
__global__ void __launch_bounds__(256) dense_i8_tc_q8_multi_smem_kernel(
    DenseQ8MultiArgs args, const Q81Block* __restrict__ xq, int n_in, int T) {
#if SLENDER_DENSE_I8_SM80
    static_assert(KW * TW == 8, "8 warps per CTA");
    static_assert((8 % KW) == 0, "KW divides 8 Q8_0 blocks per 256-col chunk");
    constexpr int B_PER_W = 8 / KW;
    constexpr int BN_W = NTILES * 8;
    constexpr int BN = TW * BN_W;

    const int bx = (int) blockIdx.x;
    const uint8_t* __restrict__ weights = args.w0;
    float* __restrict__ y = args.y0;
    int n_out = args.n_out0;
    int m0 = bx * 16;
    if (args.n_segs > 2 && bx >= args.tile2) {
        weights = args.w2;
        y = args.y2;
        n_out = args.n_out2;
        m0 = (bx - args.tile2) * 16;
    } else if (args.n_segs > 1 && bx >= args.tile1) {
        weights = args.w1;
        y = args.y1;
        n_out = args.n_out1;
        m0 = (bx - args.tile1) * 16;
    }

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int kw = (TW == 1) ? warp : (warp / TW);
    const int tw = (TW == 1) ? 0 : (warp % TW);

    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) nb32 * 34u;

    __shared__ alignas(16) uint8_t s_w[16 * 272];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * 256];
            float dx[BN * 8];
        } x;
        float red[KW * BN * 16];
    } u;

    const int tok_base = tw * BN_W;
    const int8_t* my_xq = u.x.xq + tok_base * 256;
    const float* my_dx = u.x.dx + tok_base * 8;
    const int b_start = kw * B_PER_W;

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int w_row = tid >> 4;
    const int w_vec = tid & 15;
    const bool w_ok = (m0 + w_row) < n_out;
    const bool w16_ok = (tid < 16) && ((m0 + tid) < n_out);

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        if (w_ok) {
            const uint8_t* src = weights + (size_t) (m0 + w_row) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + w_row * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src) + w_vec);
        }
        if (w16_ok) {
            const uint8_t* src = weights + (size_t) (m0 + tid) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + tid * 272)[16] = __ldg(reinterpret_cast<const uint4*>(src) + 16);
        }

        for (int idx = tid; idx < BN * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            if (tk < T) {
                const Q81Block& blk = xq[(size_t) tk * (size_t) nb32 + (size_t) (k_blk0 + b)];
                u.x.dx[idx] = __low2float(blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + idx * 32);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.x.dx[idx] = 0.0f;
                uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + idx * 32);
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (tok_base < T) {
#pragma unroll
            for (int bi = 0; bi < B_PER_W; ++bi) {
                const int b = b_start + bi;
                const uint8_t* blk0 = s_w + g * 272 + b * 34;
                const uint8_t* blk1 = s_w + (g + 8) * 272 + b * 34;
                const float dw0 = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                const float dw1 = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                const uint32_t a0 = v0 ? smem_ld32_b2(blk0 + 2 + tig * 4) : 0u;
                const uint32_t a2 = v0 ? smem_ld32_b2(blk0 + 2 + 16 + tig * 4) : 0u;
                const uint32_t a1 = v1 ? smem_ld32_b2(blk1 + 2 + tig * 4) : 0u;
                const uint32_t a3 = v1 ? smem_ld32_b2(blk1 + 2 + 16 + tig * 4) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * my_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * my_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * my_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * my_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = tok_base + nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[(kw * BN + t0) * 16 + g] = acc[nt][0];
        u.red[(kw * BN + t1) * 16 + g] = acc[nt][1];
        u.red[(kw * BN + t0) * 16 + 8 + g] = acc[nt][2];
        u.red[(kw * BN + t1) * 16 + 8 + g] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int row = m0 + lr;
        if (row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < KW; ++k) sum += u.red[(k * BN + tk) * 16 + lr];
            y[(size_t) tk * (size_t) n_out + (size_t) row] = sum;
        }
    }
#else
    (void) args; (void) xq; (void) n_in; (void) T;
#endif
}

// ---- Single-Pass K=512 cp.async.cg Q8_0 INT8 Tensor Core Kernel (40 shared-expert down_proj layers) ----
// Loads all 512 cols (16 Q8_0 blocks = 544 B/row, BN x 576 B activations) in ONE cp.async.cg batch (13.3 KiB SMEM
// at T<=8 -> 6 CTAs/SM), eliminating the K-chunk loop and 3/5 barriers. Evaluates b = kw then b = 8 + kw in exact
// order -> 0-ULP bitwise identical to dense_i8_tc_q8_cpasync_kernel and dense_i8_tc_q8_smem_kernel.
template <int KW, int TW, int NTILES, bool UsePdl>
__global__ void __launch_bounds__(256) dense_i8_tc_q8_k512_cpasync_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* xq_, float* y_,
    int n_out, int T) {
#if SLENDER_DENSE_I8_SM80
    static_assert(KW * TW == 8, "8 warps per CTA");
    static_assert((8 % KW) == 0, "KW divides 8");
    constexpr int B_PER_W = 8 / KW;
    constexpr int BN_W = NTILES * 8;
    constexpr int BN = TW * BN_W;
    constexpr int XSEG = 36;   // 576 / 16 = 36 uint4 segments per 16-block Q8_1 row

    const Q81Block* SLENDER_PDL_RESTRICT xq = xq_;
    float* SLENDER_PDL_RESTRICT y = y_;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int kw = (TW == 1) ? warp : (warp / TW);
    const int tw = (TW == 1) ? 0 : (warp % TW);

    const int m0 = (int) blockIdx.x * 16;
    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    __shared__ alignas(16) uint8_t sw[16][544];
    __shared__ union {
        alignas(16) uint8_t sx[BN][576];
        float red[KW * BN * 16];
    } u;

    auto stage_w = [&]() {
        // 16 rows x 34 uint4 (544 B) = 544 segments across 256 threads (3 iterations max).
        for (int i = tid; i < 16 * 34; i += 256) {
            const int lr = i / 34;
            const int seg = i - lr * 34;
            const bool ok = (m0 + lr) < n_out;
            const uint8_t* src = weights + (size_t) (ok ? (m0 + lr) : 0) * 544u + (size_t) seg * 16u;
            const unsigned smem = (unsigned) __cvta_generic_to_shared(&sw[lr][seg * 16]);
            const int z = ok ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem), "l"(src), "r"(z) : "memory");
        }
    };

    const uint8_t* const x_bytes = reinterpret_cast<const uint8_t*>(xq);
    auto stage_x = [&]() {
        for (int i = tid; i < BN * XSEG; i += 256) {
            const int tk = i / XSEG;
            const int seg = i - tk * XSEG;
            const bool ok = tk < T;
            const uint8_t* src = x_bytes + (size_t) (ok ? tk : 0) * 576u + (size_t) seg * 16u;
            const unsigned smem = (unsigned) __cvta_generic_to_shared(&u.sx[tk][seg * 16]);
            const int z = ok ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem), "l"(src), "r"(z) : "memory");
        }
    };

    if constexpr (UsePdl) {
        stage_w();
        asm volatile("cp.async.commit_group;" ::: "memory");
        pdl_wait();
        pdl_trigger();
        stage_x();
        asm volatile("cp.async.commit_group;" ::: "memory");
    } else {
        stage_w();
        stage_x();
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    const int tok_base = tw * BN_W;
    const int b_start = kw * B_PER_W;
    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    if (tok_base < T) {
#pragma unroll
        for (int ch = 0; ch < 2; ++ch) {
#pragma unroll
            for (int bi = 0; bi < B_PER_W; ++bi) {
                const int b = ch * 8 + b_start + bi;
                const uint8_t* blk0 = sw[g] + b * 34;
                const uint8_t* blk1 = sw[g + 8] + b * 34;
                const float dw0 = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                const float dw1 = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                const uint32_t a0 = v0 ? smem_ld32_b2(blk0 + 2 + tig * 4) : 0u;
                const uint32_t a2 = v0 ? smem_ld32_b2(blk0 + 18 + tig * 4) : 0u;
                const uint32_t a1 = v1 ? smem_ld32_b2(blk1 + 2 + tig * 4) : 0u;
                const uint32_t a3 = v1 ? smem_ld32_b2(blk1 + 18 + tig * 4) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = tok_base + nt * 8 + g;
                    const uint8_t* xb = u.sx[tg] + b * 36 + 4;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = tok_base + nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    const float dx0 = smem_ld_fp16_b2(u.sx[t0] + b * 36);
                    const float dx1 = smem_ld_fp16_b2(u.sx[t1] + b * 36);
                    acc[nt][0] = fmaf(dw0 * dx0, (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * dx1, (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * dx0, (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * dx1, (float) d[3], acc[nt][3]);
                }
            }
        }
    }
    __syncthreads();

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = tok_base + nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[(kw * BN + t0) * 16 + g] = acc[nt][0];
        u.red[(kw * BN + t1) * 16 + g] = acc[nt][1];
        u.red[(kw * BN + t0) * 16 + 8 + g] = acc[nt][2];
        u.red[(kw * BN + t1) * 16 + 8 + g] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int row = m0 + lr;
        if (row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < KW; ++k) sum += u.red[(k * BN + tk) * 16 + lr];
            y[(size_t) tk * (size_t) n_out + (size_t) row] = sum;
        }
    }
#else
    (void) weights; (void) xq_; (void) y_; (void) n_out; (void) T;
#endif
}

// ---- Double-Buffered cp.async.cg Q8_0 INT8 Tensor Core Kernel (BM=16, K_CHUNK=256, T=1..64) ----
template <int KW, int TW, int NTILES, bool UsePdl>
__global__ void __launch_bounds__(256) dense_i8_tc_q8_cpasync_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* xq_, float* y_,
    int n_in, int n_out, int T) {
#if SLENDER_DENSE_I8_SM80
    static_assert(KW * TW == 8, "8 warps per CTA");
    static_assert((8 % KW) == 0, "KW divides 8 Q8_0 blocks per 256-col chunk");
    constexpr int B_PER_W = 8 / KW;
    constexpr int BN_W = NTILES * 8;
    constexpr int BN = TW * BN_W;
    constexpr int XSEG = 18;   // 288 / 16 = 18 uint4 segments per 8-block Q8_1 row

    const Q81Block* SLENDER_PDL_RESTRICT xq = xq_;
    float* SLENDER_PDL_RESTRICT y = y_;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int kw = (TW == 1) ? warp : (warp / TW);
    const int tw = (TW == 1) ? 0 : (warp % TW);

    const int m0 = (int) blockIdx.x * 16;
    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int chunks = n_in >> 8;
    const size_t rbytes = (size_t) chunks * 272u;

    __shared__ alignas(16) uint8_t sw[2][16][272];
    __shared__ union {
        alignas(16) uint8_t sx[2][BN][288];
        float red[KW * BN * 16];
    } u;

    const int w_row = tid >> 4;
    const int w_seg = tid & 15;
    const bool w_ok = (m0 + w_row) < n_out;
    const bool w16_ok = (tid < 16) && ((m0 + tid) < n_out);
    const uint8_t* const w_base0 = weights + (size_t) (w_ok ? (m0 + w_row) : 0) * rbytes + (size_t) w_seg * 16u;
    const uint8_t* const w_base1 = weights + (size_t) (w16_ok ? (m0 + tid) : 0) * rbytes + 256u;
    const int w_z0 = w_ok ? 16 : 0;
    const int w_z1 = w16_ok ? 16 : 0;

    auto stage_w = [&](int chunk, int slot) {
        const size_t coff = (size_t) chunk * 272u;
        const unsigned smem0 = (unsigned) __cvta_generic_to_shared(&sw[slot][w_row][w_seg * 16]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem0), "l"(w_base0 + coff), "r"(w_z0) : "memory");
        if (tid < 16) {
            const unsigned smem1 = (unsigned) __cvta_generic_to_shared(&sw[slot][tid][256]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem1), "l"(w_base1 + coff), "r"(w_z1) : "memory");
        }
    };

    const uint8_t* const x_bytes = reinterpret_cast<const uint8_t*>(xq);
    const size_t x_rbytes = (size_t) chunks * 288u;
    auto stage_x = [&](int chunk, int slot) {
        const size_t coff = (size_t) chunk * 288u;
        for (int i = tid; i < BN * XSEG; i += 256) {
            const int tk = i / XSEG;
            const int seg = i - tk * XSEG;
            const bool ok = tk < T;
            const uint8_t* src = x_bytes + (size_t) (ok ? tk : 0) * x_rbytes + coff + (size_t) seg * 16u;
            const unsigned smem = (unsigned) __cvta_generic_to_shared(&u.sx[slot][tk][seg * 16]);
            const int z = ok ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem), "l"(src), "r"(z) : "memory");
        }
    };

    if constexpr (UsePdl) {
        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
        pdl_wait();
        pdl_trigger();
        stage_x(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
    } else {
        stage_w(0, 0);
        stage_x(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    const int tok_base = tw * BN_W;
    const int b_start = kw * B_PER_W;
    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int cur = chunk & 1;
        if (chunk + 1 < chunks) {
            stage_w(chunk + 1, cur ^ 1);
            stage_x(chunk + 1, cur ^ 1);
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        if (tok_base < T) {
#pragma unroll
            for (int bi = 0; bi < B_PER_W; ++bi) {
                const int b = b_start + bi;
                const uint8_t* blk0 = sw[cur][g] + b * 34;
                const uint8_t* blk1 = sw[cur][g + 8] + b * 34;
                const float dw0 = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                const float dw1 = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                const uint32_t a0 = v0 ? smem_ld32_b2(blk0 + 2 + tig * 4) : 0u;
                const uint32_t a2 = v0 ? smem_ld32_b2(blk0 + 18 + tig * 4) : 0u;
                const uint32_t a1 = v1 ? smem_ld32_b2(blk1 + 2 + tig * 4) : 0u;
                const uint32_t a3 = v1 ? smem_ld32_b2(blk1 + 18 + tig * 4) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = tok_base + nt * 8 + g;
                    const uint8_t* xb = u.sx[cur][tg] + b * 36 + 4;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = tok_base + nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    const float dx0 = smem_ld_fp16_b2(u.sx[cur][t0] + b * 36);
                    const float dx1 = smem_ld_fp16_b2(u.sx[cur][t1] + b * 36);
                    acc[nt][0] = fmaf(dw0 * dx0, (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * dx1, (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * dx0, (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * dx1, (float) d[3], acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = tok_base + nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[(kw * BN + t0) * 16 + g] = acc[nt][0];
        u.red[(kw * BN + t1) * 16 + g] = acc[nt][1];
        u.red[(kw * BN + t0) * 16 + 8 + g] = acc[nt][2];
        u.red[(kw * BN + t1) * 16 + 8 + g] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int row = m0 + lr;
        if (row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < KW; ++k) sum += u.red[(k * BN + tk) * 16 + lr];
            y[(size_t) tk * (size_t) n_out + (size_t) row] = sum;
        }
    }
#else
    (void) weights; (void) xq_; (void) y_; (void) n_in; (void) n_out; (void) T;
#endif
}

// ---- Fused 1..3-Segment Double-Buffered cp.async.cg Q8_0 INT8 TC Kernel (GDN QKV+Z, QSA Q+K+V / K+V, Shared G+U) ----
// 0-ULP bitwise identical to launching dense_i8_tc_q8_cpasync_kernel per segment; shares xq in L2 in 1 launch.
template <int KW, int TW, int NTILES, bool UsePdl>
__global__ void __launch_bounds__(256) dense_i8_tc_q8_multi_cpasync_kernel(
    DenseQ8MultiArgs args, const Q81Block* xq_, int n_in, int T) {
#if SLENDER_DENSE_I8_SM80
    static_assert(KW * TW == 8, "8 warps per CTA");
    static_assert((8 % KW) == 0, "KW divides 8 Q8_0 blocks per 256-col chunk");
    constexpr int B_PER_W = 8 / KW;
    constexpr int BN_W = NTILES * 8;
    constexpr int BN = TW * BN_W;
    constexpr int XSEG = 18;

    const int bx = (int) blockIdx.x;
    const uint8_t* __restrict__ weights = args.w0;
    float* y_sel = args.y0;
    int n_out = args.n_out0;
    int m0 = bx * 16;
    if (args.n_segs > 2 && bx >= args.tile2) {
        weights = args.w2;
        y_sel = args.y2;
        n_out = args.n_out2;
        m0 = (bx - args.tile2) * 16;
    } else if (args.n_segs > 1 && bx >= args.tile1) {
        weights = args.w1;
        y_sel = args.y1;
        n_out = args.n_out1;
        m0 = (bx - args.tile1) * 16;
    }
    float* SLENDER_PDL_RESTRICT y = y_sel;
    const Q81Block* SLENDER_PDL_RESTRICT xq = xq_;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int kw = (TW == 1) ? warp : (warp / TW);
    const int tw = (TW == 1) ? 0 : (warp % TW);

    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int chunks = n_in >> 8;
    const size_t rbytes = (size_t) chunks * 272u;

    __shared__ alignas(16) uint8_t sw[2][16][272];
    __shared__ union {
        alignas(16) uint8_t sx[2][BN][288];
        float red[KW * BN * 16];
    } u;

    const int w_row = tid >> 4;
    const int w_seg = tid & 15;
    const bool w_ok = (m0 + w_row) < n_out;
    const bool w16_ok = (tid < 16) && ((m0 + tid) < n_out);
    const uint8_t* const w_base0 = weights + (size_t) (w_ok ? (m0 + w_row) : 0) * rbytes + (size_t) w_seg * 16u;
    const uint8_t* const w_base1 = weights + (size_t) (w16_ok ? (m0 + tid) : 0) * rbytes + 256u;
    const int w_z0 = w_ok ? 16 : 0;
    const int w_z1 = w16_ok ? 16 : 0;

    auto stage_w = [&](int chunk, int slot) {
        const size_t coff = (size_t) chunk * 272u;
        const unsigned smem0 = (unsigned) __cvta_generic_to_shared(&sw[slot][w_row][w_seg * 16]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem0), "l"(w_base0 + coff), "r"(w_z0) : "memory");
        if (tid < 16) {
            const unsigned smem1 = (unsigned) __cvta_generic_to_shared(&sw[slot][tid][256]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem1), "l"(w_base1 + coff), "r"(w_z1) : "memory");
        }
    };

    const uint8_t* const x_bytes = reinterpret_cast<const uint8_t*>(xq);
    const size_t x_rbytes = (size_t) chunks * 288u;
    auto stage_x = [&](int chunk, int slot) {
        const size_t coff = (size_t) chunk * 288u;
        for (int i = tid; i < BN * XSEG; i += 256) {
            const int tk = i / XSEG;
            const int s = i - tk * XSEG;
            const bool ok = tk < T;
            const uint8_t* src = x_bytes + (size_t) (ok ? tk : 0) * x_rbytes + coff + (size_t) s * 16u;
            const unsigned smem = (unsigned) __cvta_generic_to_shared(&u.sx[slot][tk][s * 16]);
            const int z = ok ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem), "l"(src), "r"(z) : "memory");
        }
    };

    if constexpr (UsePdl) {
        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
        pdl_wait();
        pdl_trigger();
        stage_x(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
    } else {
        stage_w(0, 0);
        stage_x(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    const int tok_base = tw * BN_W;
    const int b_start = kw * B_PER_W;
    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int cur = chunk & 1;
        if (chunk + 1 < chunks) {
            stage_w(chunk + 1, cur ^ 1);
            stage_x(chunk + 1, cur ^ 1);
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        if (tok_base < T) {
#pragma unroll
            for (int bi = 0; bi < B_PER_W; ++bi) {
                const int b = b_start + bi;
                const uint8_t* blk0 = sw[cur][g] + b * 34;
                const uint8_t* blk1 = sw[cur][g + 8] + b * 34;
                const float dw0 = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                const float dw1 = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                const uint32_t a0 = v0 ? smem_ld32_b2(blk0 + 2 + tig * 4) : 0u;
                const uint32_t a2 = v0 ? smem_ld32_b2(blk0 + 18 + tig * 4) : 0u;
                const uint32_t a1 = v1 ? smem_ld32_b2(blk1 + 2 + tig * 4) : 0u;
                const uint32_t a3 = v1 ? smem_ld32_b2(blk1 + 18 + tig * 4) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = tok_base + nt * 8 + g;
                    const uint8_t* xb = u.sx[cur][tg] + b * 36 + 4;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = tok_base + nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    const float dx0 = smem_ld_fp16_b2(u.sx[cur][t0] + b * 36);
                    const float dx1 = smem_ld_fp16_b2(u.sx[cur][t1] + b * 36);
                    acc[nt][0] = fmaf(dw0 * dx0, (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * dx1, (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * dx0, (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * dx1, (float) d[3], acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = tok_base + nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[(kw * BN + t0) * 16 + g] = acc[nt][0];
        u.red[(kw * BN + t1) * 16 + g] = acc[nt][1];
        u.red[(kw * BN + t0) * 16 + 8 + g] = acc[nt][2];
        u.red[(kw * BN + t1) * 16 + 8 + g] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int row = m0 + lr;
        if (row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < KW; ++k) sum += u.red[(k * BN + tk) * 16 + lr];
            y[(size_t) tk * (size_t) n_out + (size_t) row] = sum;
        }
    }
#else
    (void) args; (void) xq_; (void) n_in; (void) T;
#endif
}

// ---- Per-device sm_80+ capability detection ----
static int current_cc() {
#if defined(__HIPCC__)
    return 0;
#else
    static std::atomic<int> cached[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    int cc = cached[dev].load(std::memory_order_acquire);
    if (cc == 0) {
        int maj = 0, mnr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            cc = slender::cc_major_of(maj) * 10 + slender::cc_minor_of(mnr);
        } else {
            (void) cudaGetLastError();
            cc = -1;
        }
        cached[dev].store(cc, std::memory_order_release);
    }
    return cc > 0 ? cc : 0;
#endif
}

static bool dense_i8_tc_binary_sm80_ok() {
#if defined(__HIPCC__)
    return false;
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    static std::atomic<int> ready[64]{};
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        cudaFuncAttributes fa{};
        const bool ok = cudaFuncGetAttributes(&fa, dense_i8_tc_q8_smem_kernel<8, 1, 1>) == cudaSuccess &&
                        fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        v = ok ? 1 : -1;
        ready[dev].store(v, std::memory_order_release);
    }
    return v > 0;
#endif
}

static int dense_i8_tc_cpasync_mode(const void* w, const void* xq, int n_in) {
#if !defined(__HIPCC__)
    static const int env_mode = [] {
        const char* e = slender::env_get("DENSE_I8_TC_CPASYNC");
        if (e == nullptr || e[0] == '\0') return -1;
        const int m = std::atoi(e);
        return m <= 0 ? 0 : m;
    }();
    if (env_mode == 0 || (n_in % 256) != 0 || (((uintptr_t) w & 15u) != 0) || (((uintptr_t) xq & 15u) != 0)) {
        return 0;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    static std::atomic<int> ready[64]{};
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        cudaFuncAttributes fa{};
        const bool ok = cudaFuncGetAttributes(&fa, dense_i8_tc_q8_cpasync_kernel<8, 1, 1, false>) == cudaSuccess &&
                        fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
        if (!ok) {
            (void) cudaGetLastError();
            v = -1;
        } else {
            const bool use_pdl = !slender::qwen_defaults_026() && pdl_enabled() && fa.binaryVersion >= 90;
            v = use_pdl ? 2 : 1;
        }
        ready[dev].store(v, std::memory_order_release);
    }
    if (v < 0) return 0;
    return env_mode > 0 ? env_mode : v;
#else
    (void) w; (void) xq; (void) n_in;
    return 0;
#endif
}

#include "dense_q6k_cpasync.cuh"

static bool dense_i8_tc_q8_only() noexcept {
    static const bool only = [] {
        const char* v = slender::env_get("DENSE_I8_TC_Q8_ONLY");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return only;
}

}  // namespace

bool dense_i8_tc_supported() {
    return current_cc() >= 80 && dense_i8_tc_binary_sm80_ok();
}

bool dense_i8_tc_type_ok(int ggml_type) noexcept {
    if (dense_i8_tc_q8_only()) return ggml_type == kTypeQ8_0;
    return ggml_type == kTypeQ8_0 || ggml_type == kTypeQ2_K || ggml_type == kTypeQ3_K ||
           ggml_type == kTypeQ4_K || ggml_type == kTypeQ5_K || ggml_type == kTypeQ6_K ||
           ggml_type == kTypeIQ4_NL || ggml_type == kTypeIQ4_XS;
}

bool dense_i8_tc_decode_enabled() {
    static const int env = [] {
        const char* v = slender::env_get("DENSE_I8_TC");
        if (v == nullptr || v[0] == '\0') return 0;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0) return false;
    return dense_i8_tc_supported();
}

int dense_i8_tc_min_t() {
    static const int v = [] {
        const char* e = slender::env_get("DENSE_I8_TC_MIN_T");
        return (e != nullptr && e[0] != '\0') ? (std::max)(1, std::atoi(e)) : 3;
    }();
    return v;
}

bool dense_i8_tc_fuse_enabled() {
    static const bool on = [] {
        const char* v = slender::env_get("DENSE_I8_TC_FUSE");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

bool dense_i8_tc_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int T, void* stream) {
    if (!dense_i8_tc_supported() || !dense_i8_tc_type_ok(ggml_type)) return false;
    if (weights == nullptr || x_q8_1 == nullptr || y == nullptr || T < 1 || T > 64 || n_out <= 0 || n_in <= 0)
        return false;
    const int align_k = (ggml_type == kTypeQ8_0 || ggml_type == kTypeIQ4_NL) ? 32 : 256;
    if ((n_in % align_k) != 0) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const unsigned grid = (unsigned) ((n_out + 15) / 16);
    if (ggml_type == kTypeQ8_0) {
        Q8SoaView soa{};
        if (native_q8_0_soa_lookup(weights, soa)) return false;
    }
    const auto* w = reinterpret_cast<const uint8_t*>(weights);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);

    static const bool q8_smem = [] {
        const char* e = slender::env_get("Q8_SMEM");
        return !(e != nullptr && e[0] == '0');
    }();
    if (q8_smem && ggml_type == kTypeQ8_0 && (n_in % 256) == 0 && (((uintptr_t) w & 15u) == 0)) {
        const int cpmode = dense_i8_tc_cpasync_mode(w, xq, n_in);
        if (cpmode == 2) {
            if (n_in == 512 && T <= 16) {
                if (T <= 8) launch_pdl(dense_i8_tc_q8_k512_cpasync_kernel<8, 1, 1, true>, dim3(grid), dim3(256), 0, s, w, xq, y, n_out, T);
                else        launch_pdl(dense_i8_tc_q8_k512_cpasync_kernel<8, 1, 2, true>, dim3(grid), dim3(256), 0, s, w, xq, y, n_out, T);
                return cudaGetLastError() == cudaSuccess;
            }
            if (T <= 8)       launch_pdl(dense_i8_tc_q8_cpasync_kernel<8, 1, 1, true>, dim3(grid), dim3(256), 0, s, w, xq, y, n_in, n_out, T);
            else if (T <= 16) launch_pdl(dense_i8_tc_q8_cpasync_kernel<8, 1, 2, true>, dim3(grid), dim3(256), 0, s, w, xq, y, n_in, n_out, T);
            else if (T <= 24) launch_pdl(dense_i8_tc_q8_cpasync_kernel<8, 1, 3, true>, dim3(grid), dim3(256), 0, s, w, xq, y, n_in, n_out, T);
            else if (T <= 32) launch_pdl(dense_i8_tc_q8_cpasync_kernel<8, 1, 4, true>, dim3(grid), dim3(256), 0, s, w, xq, y, n_in, n_out, T);
            else if (n_out >= 4096) launch_pdl(dense_i8_tc_q8_cpasync_kernel<2, 4, 2, true>, dim3(grid), dim3(256), 0, s, w, xq, y, n_in, n_out, T);
            else              launch_pdl(dense_i8_tc_q8_cpasync_kernel<4, 2, 4, true>, dim3(grid), dim3(256), 0, s, w, xq, y, n_in, n_out, T);
            return cudaGetLastError() == cudaSuccess;
        } else if (cpmode == 1) {
            if (n_in == 512 && T <= 16) {
                if (T <= 8) dense_i8_tc_q8_k512_cpasync_kernel<8, 1, 1, false><<<grid, 256, 0, s>>>(w, xq, y, n_out, T);
                else        dense_i8_tc_q8_k512_cpasync_kernel<8, 1, 2, false><<<grid, 256, 0, s>>>(w, xq, y, n_out, T);
                return cudaGetLastError() == cudaSuccess;
            }
            if (T <= 8)       dense_i8_tc_q8_cpasync_kernel<8, 1, 1, false><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (T <= 16) dense_i8_tc_q8_cpasync_kernel<8, 1, 2, false><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (T <= 24) dense_i8_tc_q8_cpasync_kernel<8, 1, 3, false><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (T <= 32) dense_i8_tc_q8_cpasync_kernel<8, 1, 4, false><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (n_out >= 4096) dense_i8_tc_q8_cpasync_kernel<2, 4, 2, false><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else              dense_i8_tc_q8_cpasync_kernel<4, 2, 4, false><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            return cudaGetLastError() == cudaSuccess;
        }
        if (T <= 8)       dense_i8_tc_q8_smem_kernel<8, 1, 1><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else if (T <= 16) dense_i8_tc_q8_smem_kernel<8, 1, 2><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else if (T <= 24) dense_i8_tc_q8_smem_kernel<8, 1, 3><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else if (T <= 32) dense_i8_tc_q8_smem_kernel<8, 1, 4><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else              dense_i8_tc_q8_smem_kernel<4, 2, 4><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        return cudaGetLastError() == cudaSuccess;
    }

    if (ggml_type == kTypeQ6_K) {
        const int q6mode = dense_i8_tc_q6k_cpasync_mode(w, xq, n_in);
        if (q6mode > 0) {
            if (T <= 8) {
                dense_i8_tc_q6k_bm16_cpasync_kernel<8, 1, 1><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            } else if (T <= 16) {
                dense_i8_tc_q6k_bm16_cpasync_kernel<8, 1, 2><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            } else if (T <= 24) {
                if (n_out >= 16384) {
                    const unsigned gy = (unsigned) (std::min)((int64_t) (((int64_t) n_out + 31) / 32), (int64_t) 65535);
                    dense_i8_tc_q6k_wide_cpasync_kernel<4, 1><<<dim3(1u, gy), 256, 0, s>>>(
                        w, xq, y, (int64_t) T, (int64_t) n_out, (int64_t) n_in, (int64_t) n_out, 0.0f);
                } else {
                    dense_i8_tc_q6k_bm16_cpasync_kernel<8, 1, 3><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
                }
            } else if (T <= 32) {
                if (n_out >= 16384) {
                    const unsigned gy = (unsigned) (std::min)((int64_t) (((int64_t) n_out + 31) / 32), (int64_t) 65535);
                    dense_i8_tc_q6k_wide_cpasync_kernel<4, 1><<<dim3(1u, gy), 256, 0, s>>>(
                        w, xq, y, (int64_t) T, (int64_t) n_out, (int64_t) n_in, (int64_t) n_out, 0.0f);
                } else {
                    dense_i8_tc_q6k_bm16_cpasync_kernel<8, 1, 4><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
                }
            } else if (n_out >= 4096) {
                const unsigned gy = (unsigned) (std::min)((int64_t) (((int64_t) n_out + 63) / 64), (int64_t) 65535);
                dense_i8_tc_q6k_bm64_cpasync_kernel<<<dim3(1u, gy), 256, 0, s>>>(
                    w, xq, y, (int64_t) T, (int64_t) n_out, (int64_t) n_in, (int64_t) n_out, 0.0f);
            } else {
                dense_i8_tc_q6k_bm16_cpasync_kernel<2, 4, 2><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            }
            return cudaGetLastError() == cudaSuccess;
        }
    }

    auto launch_ksplit = [&](auto type_tag) {
        constexpr int GT = decltype(type_tag)::value;
        if (T <= 8) {
            dense_i8_tc_decode_ksplit_kernel<GT, 1><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        } else if (T <= 16) {
            dense_i8_tc_decode_ksplit_kernel<GT, 2><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        } else if (T <= 24) {
            dense_i8_tc_decode_ksplit_kernel<GT, 3><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        } else if (T <= 32) {
            dense_i8_tc_decode_ksplit_kernel<GT, 4><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        } else {
            dense_i8_tc_decode_ksplit_kernel<GT, 4><<<dim3(grid, 2u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        }
    };

    switch (ggml_type) {
        case kTypeQ8_0:   launch_ksplit(std::integral_constant<int, kTypeQ8_0>{}); break;
        case kTypeQ2_K:   launch_ksplit(std::integral_constant<int, kTypeQ2_K>{}); break;
        case kTypeQ3_K:   launch_ksplit(std::integral_constant<int, kTypeQ3_K>{}); break;
        case kTypeQ4_K:   launch_ksplit(std::integral_constant<int, kTypeQ4_K>{}); break;
        case kTypeQ5_K:   launch_ksplit(std::integral_constant<int, kTypeQ5_K>{}); break;
        case kTypeQ6_K:   launch_ksplit(std::integral_constant<int, kTypeQ6_K>{}); break;
        case kTypeIQ4_NL: launch_ksplit(std::integral_constant<int, kTypeIQ4_NL>{}); break;
        case kTypeIQ4_XS: launch_ksplit(std::integral_constant<int, kTypeIQ4_XS>{}); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool dense_i8_tc_q8_multi(const DenseQ8Seg* segs, int n_segs, const void* x_q8_1,
                          int n_in, int T, void* stream) {
    if (!dense_i8_tc_supported() || !dense_i8_tc_fuse_enabled()) return false;
    if (segs == nullptr || n_segs < 1 || n_segs > kDenseQ8MaxSegs || x_q8_1 == nullptr ||
        T < 1 || T > 64 || n_in <= 0 || (n_in % 256) != 0) {
        return false;
    }
    if (n_segs == 1) {
        return dense_i8_tc_mmvq(kTypeQ8_0, segs[0].weights, x_q8_1, segs[0].y, n_in, segs[0].n_out, T, stream);
    }

    for (int i = 0; i < n_segs; ++i) {
        if (segs[i].weights == nullptr || segs[i].y == nullptr || segs[i].n_out <= 0) return false;
        if (((uintptr_t) segs[i].weights & 15u) != 0) return false;
        Q8SoaView soa{};
        if (native_q8_0_soa_lookup(segs[i].weights, soa)) return false;
    }
    DenseQ8MultiArgs args{};
    args.n_segs = n_segs;
    args.w0 = reinterpret_cast<const uint8_t*>(segs[0].weights);
    args.y0 = segs[0].y;
    args.n_out0 = segs[0].n_out;
    int total_tiles = (segs[0].n_out + 15) / 16;
    if (n_segs > 1) {
        args.w1 = reinterpret_cast<const uint8_t*>(segs[1].weights);
        args.y1 = segs[1].y;
        args.n_out1 = segs[1].n_out;
        args.tile1 = total_tiles;
        total_tiles += (segs[1].n_out + 15) / 16;
    }
    if (n_segs > 2) {
        args.w2 = reinterpret_cast<const uint8_t*>(segs[2].weights);
        args.y2 = segs[2].y;
        args.n_out2 = segs[2].n_out;
        args.tile2 = total_tiles;
        total_tiles += (segs[2].n_out + 15) / 16;
    }

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const unsigned grid = (unsigned) total_tiles;
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    const int cpmode = dense_i8_tc_cpasync_mode(args.w0, xq, n_in);
    if (cpmode == 2) {
        if (T <= 8)       launch_pdl(dense_i8_tc_q8_multi_cpasync_kernel<8, 1, 1, true>, dim3(grid), dim3(256), 0, s, args, xq, n_in, T);
        else if (T <= 16) launch_pdl(dense_i8_tc_q8_multi_cpasync_kernel<8, 1, 2, true>, dim3(grid), dim3(256), 0, s, args, xq, n_in, T);
        else if (T <= 24) launch_pdl(dense_i8_tc_q8_multi_cpasync_kernel<8, 1, 3, true>, dim3(grid), dim3(256), 0, s, args, xq, n_in, T);
        else if (T <= 32) launch_pdl(dense_i8_tc_q8_multi_cpasync_kernel<8, 1, 4, true>, dim3(grid), dim3(256), 0, s, args, xq, n_in, T);
        else              launch_pdl(dense_i8_tc_q8_multi_cpasync_kernel<4, 2, 4, true>, dim3(grid), dim3(256), 0, s, args, xq, n_in, T);
        return cudaGetLastError() == cudaSuccess;
    } else if (cpmode == 1) {
        if (T <= 8)       dense_i8_tc_q8_multi_cpasync_kernel<8, 1, 1, false><<<grid, 256, 0, s>>>(args, xq, n_in, T);
        else if (T <= 16) dense_i8_tc_q8_multi_cpasync_kernel<8, 1, 2, false><<<grid, 256, 0, s>>>(args, xq, n_in, T);
        else if (T <= 24) dense_i8_tc_q8_multi_cpasync_kernel<8, 1, 3, false><<<grid, 256, 0, s>>>(args, xq, n_in, T);
        else if (T <= 32) dense_i8_tc_q8_multi_cpasync_kernel<8, 1, 4, false><<<grid, 256, 0, s>>>(args, xq, n_in, T);
        else              dense_i8_tc_q8_multi_cpasync_kernel<4, 2, 4, false><<<grid, 256, 0, s>>>(args, xq, n_in, T);
        return cudaGetLastError() == cudaSuccess;
    }
    if (T <= 8)       dense_i8_tc_q8_multi_smem_kernel<8, 1, 1><<<grid, 256, 0, s>>>(args, xq, n_in, T);
    else if (T <= 16) dense_i8_tc_q8_multi_smem_kernel<8, 1, 2><<<grid, 256, 0, s>>>(args, xq, n_in, T);
    else if (T <= 24) dense_i8_tc_q8_multi_smem_kernel<8, 1, 3><<<grid, 256, 0, s>>>(args, xq, n_in, T);
    else if (T <= 32) dense_i8_tc_q8_multi_smem_kernel<8, 1, 4><<<grid, 256, 0, s>>>(args, xq, n_in, T);
    else              dense_i8_tc_q8_multi_smem_kernel<4, 2, 4><<<grid, 256, 0, s>>>(args, xq, n_in, T);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace slender::kernels
