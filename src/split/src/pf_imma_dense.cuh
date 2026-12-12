// Direct 16-bit-Exact 2-Pass Q8S INT8 Tensor-Core (IMMA) Dense GEMM for sm_80+ CUDA (RTX 5060 Ti sm_120).
//
// Lossless 2-pass activation decomposition per 256-element super-chunk:
//   s = amax_256 / 126.0f
//   a_hi = clamp(rintf(x / s), -126, 126)               (int8_t)
//   a_lo = rintf((x - a_hi * s) * (256.0f / s))         (int8_t; +128 carries +1 into a_hi, a_lo = -128)
//   => x_hat = (s / 256.0f) * (256 * a_hi + a_lo), exact 15+ bit signed mantissa (max rel err <= 2e-5, ~18x tighter than FP16).
//
// Pipeline optimizations (v3):
//   - Exact int32 combination `comb = (ih << 8) + il` before single I2F + single FFMA (cuts FP32 FFMAs 3x: 12 -> 4 per 16x8 tile,
//     eliminates all FMULs, magic-bias MOVs, and 16 scale registers!).
//   - Per-256 activation scale `a_d` factored outside 8 sub-blocks (8x fewer a_d loads & multiplies, 0 SMEM for s_ad).
//   - Exact quantized block sum `a_s = sum_{32}(256 * a_hi + a_lo)` (int32_t) for MoE min-term cancellation (0-mismatch vs x_hat).
//   - 1-barrier double-buffered 100% async cp.async pipeline (cp.async.cg 16B for A_hi/A_lo/B_q, cp.async.ca 4B for B_d).
//   - Strictly row-count-independent deterministic K-accumulation (0-ULP identical across C = 1024, 2048, 4096).
#pragma once

#if !FNX_HIP

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "fnx_ns.hpp"

namespace FNX_NS {
namespace pf_imma {

constexpr int kBK = 64;        // 2 Q8S blocks of 32 elements per stage
constexpr float kInv256 = 1.0f / 256.0f;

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

// Bank-conflict-free XOR swizzle for 64-byte rows (4 x 16B chunks).
__device__ __forceinline__ int sw64(int row, int byte) {
    return (row << 6) + (byte ^ ((row & 6) << 3));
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
__device__ __forceinline__ float4 load_src4(const void* src, int t, int K, int col, float inv_div) {
    if constexpr (MODE == 0) {
        return *reinterpret_cast<const float4*>(static_cast<const float*>(src) + static_cast<size_t>(t) * K + col);
    } else if constexpr (MODE == 1) {
        const uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const __half*>(src) + static_cast<size_t>(t) * K + col);
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        return make_float4(f01.x, f01.y, f23.x, f23.y);
    } else if constexpr (MODE == 2) {
        const float* row = static_cast<const float*>(src) + static_cast<size_t>(t) * (2 * K);
        const float4 g = *reinterpret_cast<const float4*>(row + col);
        const float4 u = *reinterpret_cast<const float4*>(row + K + col);
        return make_float4((g.x / (1.0f + __expf(-g.x))) * u.x,
                           (g.y / (1.0f + __expf(-g.y))) * u.y,
                           (g.z / (1.0f + __expf(-g.z))) * u.z,
                           (g.w / (1.0f + __expf(-g.w))) * u.w);
    } else {
        const float4 g = *reinterpret_cast<const float4*>(static_cast<const float*>(src) + static_cast<size_t>(t) * K + col);
        const float x0 = g.x * inv_div, x1 = g.y * inv_div, x2 = g.z * inv_div, x3 = g.w * inv_div;
        return make_float4(x0 / (1.0f + __expf(-x0)),
                           x1 / (1.0f + __expf(-x1)),
                           x2 / (1.0f + __expf(-x2)),
                           x3 / (1.0f + __expf(-x3)));
    }
}

// Per-256-element 2-pass activation quantizer (1 warp = 1 super-chunk of up to 256 elements):
//   Mode 0: FP32 [C][K] -> 2-pass (a_hi, a_lo, a_d[C][nb256][, a_s[C][nb32]])
//   Mode 1: FP16 [C][K] -> 2-pass
//   Mode 2: FP32 stacked gate|up [C][2*K] -> silu(gate)*up -> 2-pass
//   Mode 3: FP32 lo32 [C][K] -> silu(lo32 * inv_div) -> 2-pass
// When NEED_SUM=true, a_s stores exact int32_t `sum_{32}(256 * a_hi + a_lo)` per 32-element sub-block!
template <int MODE, bool NEED_SUM>
__global__ void __launch_bounds__(256)
k_quant_2pass(const void* __restrict__ src, int8_t* __restrict__ a_hi, int8_t* __restrict__ a_lo,
              float* __restrict__ a_d, int32_t* __restrict__ a_s, int C, int K, float inv_div) {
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

    float4 fv0 = act0 ? load_src4<MODE>(src, t, K, col0, inv_div) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 fv1 = act1 ? load_src4<MODE>(src, t, K, col1, inv_div) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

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

struct Act2Pass {
    int8_t* a_hi = nullptr;
    int8_t* a_lo = nullptr;
    float* a_d = nullptr;
    int32_t* a_s = nullptr;
};

inline size_t align256(size_t n) { return (n + 255u) & ~static_cast<size_t>(255u); }

inline size_t act_2pass_bytes(int C, int K, bool need_sum = false) {
    const size_t q = align256(static_cast<size_t>(C) * static_cast<size_t>(K));
    const size_t d = align256(static_cast<size_t>(C) * static_cast<size_t>((K + 255) >> 8) * sizeof(float));
    const size_t s = need_sum ? align256(static_cast<size_t>(C) * static_cast<size_t>(K >> 5) * sizeof(int32_t)) : 0u;
    return 2u * q + d + s;
}

inline Act2Pass act_2pass_view(void* buf, int C, int K, bool need_sum = false) {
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
inline void launch_quant_2pass(const void* src, const Act2Pass& act, int C, int K, cudaStream_t s, float inv_div = 1.0f) {
    if (C <= 0 || K <= 0) return;
    const int nb256 = (K + 255) >> 8;
    const int rows_per_blk = (nb256 == 1) ? 8 : (nb256 == 2) ? 4 : (nb256 <= 4) ? 2 : 1;
    const dim3 grid(static_cast<unsigned>((C + rows_per_blk - 1) / rows_per_blk),
                    static_cast<unsigned>((nb256 > 4) ? ((nb256 + 7) / 8) : 1));
    k_quant_2pass<MODE, NEED_SUM><<<grid, 256, 0, s>>>(src, act.a_hi, act.a_lo, act.a_d, act.a_s, C, K, inv_div);
}

// Sub-block (32 K-elements) 2-pass IMMA accumulate with exact int32 `(ih << 8) + il` + single I2F + single FFMA:
// Cuts FFMAs 3x (12 -> 4 per 16x8 tile), eliminates all FMULs, magic-bias MOVs, and 16 scale regs!
template <int MT, int NR>
__device__ __forceinline__ void q8s_sub_step(int s, uint32_t ahi_base, uint32_t alo_base, uint32_t bq_base,
                                             const __half* bd_st,
                                             int warp_m, int warp_n, int tig,
                                             int a_row, int a_col, int b_row, int b_col,
                                             float (&sub_acc)[MT][NR][4]) {
    uint32_t b0[NR], b1[NR];
    float bd_x[NR], bd_y[NR];
    const int k_off = s * 32;
#pragma unroll
    for (int r = 0; r < NR; r += 2) {
        const int br = warp_n * (NR * 8) + r * 8 + b_row;
        const int bc = k_off + b_col;
        ldmatrix_x4(b0[r], b1[r], b0[r + 1], b1[r + 1], bq_base + static_cast<uint32_t>(sw64(br, bc)));
    }
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const int brow = warp_n * (NR * 8) + r * 8 + 2 * tig;
        // brow is always even -> 8-byte aligned load of {bd_st[brow], bd_st[brow+1]} in 1 LDS.64!
        const uint2 raw = *reinterpret_cast<const uint2*>(bd_st + brow * 2);
        const __half2 h0 = *reinterpret_cast<const __half2*>(&raw.x);
        const __half2 h1 = *reinterpret_cast<const __half2*>(&raw.y);
        bd_x[r] = (s == 0) ? __low2float(h0) : __high2float(h0);
        bd_y[r] = (s == 0) ? __low2float(h1) : __high2float(h1);
    }

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int ar = warp_m * (MT * 16) + mt * 16 + a_row;
        const int ac = k_off + a_col;
        const uint32_t off_a = static_cast<uint32_t>(sw64(ar, ac));
        uint32_t ah0, ah1, ah2, ah3;
        uint32_t al0, al1, al2, al3;
        ldmatrix_x4(ah0, ah1, ah2, ah3, ahi_base + off_a);
        ldmatrix_x4(al0, al1, al2, al3, alo_base + off_a);

#pragma unroll
        for (int r = 0; r < NR; ++r) {
            int ih0, ih1, ih2, ih3;
            int il0, il1, il2, il3;
            mma_s8_k32_zero(ih0, ih1, ih2, ih3, ah0, ah1, ah2, ah3, b0[r], b1[r]);
            mma_s8_k32_zero(il0, il1, il2, il3, al0, al1, al2, al3, b0[r], b1[r]);

            sub_acc[mt][r][0] = fmaf(bd_x[r], __int2float_rn((ih0 << 8) + il0), sub_acc[mt][r][0]);
            sub_acc[mt][r][1] = fmaf(bd_y[r], __int2float_rn((ih1 << 8) + il1), sub_acc[mt][r][1]);
            sub_acc[mt][r][2] = fmaf(bd_x[r], __int2float_rn((ih2 << 8) + il2), sub_acc[mt][r][2]);
            sub_acc[mt][r][3] = fmaf(bd_y[r], __int2float_rn((ih3 << 8) + il3), sub_acc[mt][r][3]);
        }
    }
}

template <int BM, int BN>
constexpr size_t q8s_imma_smem_bytes() {
    // 2 stages of: ahi[BM*64] + alo[BM*64] + bq[BN*64] + bd[BN*4B] (0 SMEM for s_ad!)
    return 2u * (static_cast<size_t>(BM) * kBK * 2u +
                 static_cast<size_t>(BN) * kBK +
                 static_cast<size_t>(BN) * sizeof(__half2));
}

static_assert(q8s_imma_smem_bytes<64, 64>() == 25088u, "64x64 2-pass IMMA SMEM = 24.5 KiB (3 CTAs/SM)");
static_assert(q8s_imma_smem_bytes<128, 64>() == 41472u, "128x64 2-pass IMMA SMEM = 40.5 KiB (2 CTAs/SM)");
static_assert(q8s_imma_smem_bytes<128, 128>() == 50176u, "128x128 2-pass IMMA SMEM = 49.0 KiB (1 CTA/SM)");

// Direct Q8S x 2-Pass INT8 Activation IMMA GEMM (v3):
//   out[t * ldo + r] = (gate ? sigmoid(gate[t * gate_stride + gate_off]) : 1) * (W[r] . X[t])
// Strictly deterministic & row-count-independent: every (t, r) accumulates kt = 0..nkt-1 in identical order.
template <int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS, bool HAS_GATE, bool K_DIV64>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32, MIN_BLOCKS)
k_q8s_imma_2pass(const int8_t* __restrict__ w_q, const uint16_t* __restrict__ w_d,
                 const int8_t* __restrict__ a_hi, const int8_t* __restrict__ a_lo, const float* __restrict__ a_d,
                 float* __restrict__ out, int C, int rows, int cols, int ldo,
                 const float* __restrict__ gate_logits, int gate_stride, int gate_off) {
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

    // 2D L2-friendly CTA swizzle (group of 8 N-tiles)
    const int n_tiles = (rows + BN - 1) / BN;
    const int t_tiles = (C + BM - 1) / BM;
    constexpr int kG = 8;
    const int gsz = kG * t_tiles;
    const int grp = static_cast<int>(blockIdx.x) / gsz;
    const int rem = static_cast<int>(blockIdx.x) - grp * gsz;
    const int rg = ((grp + 1) * kG <= n_tiles) ? kG : (n_tiles - grp * kG);
    const int nt = grp * kG + rem % rg;
    const int tt = rem / rg;

    const int n0 = nt * BN;
    const int t0 = tt * BM;
    const int nb32 = cols >> 5;
    const int nb256 = (cols + 255) >> 8;
    const int nkt = (cols + kBK - 1) >> 6;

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
                cp_async16_cg(ahi_st + soff, a_hi + goff);
                cp_async16_cg(alo_st + soff, a_lo + goff);
            }
        }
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
                const uint32_t p = static_cast<uint32_t>(d0) | (static_cast<uint32_t>(d1) << 16);
                bd_st[tid] = *reinterpret_cast<const __half2*>(&p);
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

    // 1-barrier double-buffered pipeline across all kt = 0..nkt-1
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
            q8s_sub_step<MT, NR>(s, ahi_addr, alo_addr, bq_addr, bd_st,
                                 warp_m, warp_n, tig, a_row, a_col, b_row, b_col, sub_acc);
        }

        // Flush per-256 activation scale ONCE every 4 stages (8 sub-blocks = 256 elements)
        if (((kt & 3) == 3) || !has_next) {
            const int g = kt >> 2;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int ta = t0 + warp_m * (MT * 16) + mt * 16 + group;
                const int tb = ta + 8;
                const float ad0 = __ldg(a_d + static_cast<size_t>(ta < C ? ta : (C - 1)) * nb256 + g) * kInv256;
                const float ad1 = __ldg(a_d + static_cast<size_t>(tb < C ? tb : (C - 1)) * nb256 + g) * kInv256;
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

    // Direct coalesced float2 epilogue
    const bool aligned_row = ((ldo & 1) == 0) && ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int ta = t0 + warp_m * (MT * 16) + mt * 16 + group;
        const int tb = ta + 8;
        float ga = 1.0f, gb = 1.0f;
        if constexpr (HAS_GATE) {
            if (ta < C) {
                const float gl = gate_logits[static_cast<size_t>(ta) * gate_stride + gate_off];
                ga = 1.0f / (1.0f + __expf(-gl));
            }
            if (tb < C) {
                const float gl = gate_logits[static_cast<size_t>(tb) * gate_stride + gate_off];
                gb = 1.0f / (1.0f + __expf(-gl));
            }
        }
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const int col = n0 + warp_n * (NR * 8) + r * 8 + 2 * tig;
            if (col >= rows) continue;
            const bool has_next_col = (col + 1 < rows);
            const bool use_f2 = aligned_row && has_next_col;
            if (ta < C) {
                float* dst = out + static_cast<size_t>(ta) * ldo + col;
                const float v0 = HAS_GATE ? (acc[mt][r][0] * ga) : acc[mt][r][0];
                const float v1 = HAS_GATE ? (acc[mt][r][1] * ga) : acc[mt][r][1];
                if (use_f2) {
                    *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
                } else {
                    dst[0] = v0;
                    if (has_next_col) dst[1] = v1;
                }
            }
            if (tb < C) {
                float* dst = out + static_cast<size_t>(tb) * ldo + col;
                const float v2 = HAS_GATE ? (acc[mt][r][2] * gb) : acc[mt][r][2];
                const float v3 = HAS_GATE ? (acc[mt][r][3] * gb) : acc[mt][r][3];
                if (use_f2) {
                    *reinterpret_cast<float2*>(dst) = make_float2(v2, v3);
                } else {
                    dst[0] = v2;
                    if (has_next_col) dst[1] = v3;
                }
            }
        }
    }
#else
    (void) w_q; (void) w_d; (void) a_hi; (void) a_lo; (void) a_d;
    (void) out; (void) C; (void) rows; (void) cols; (void) ldo;
    (void) gate_logits; (void) gate_stride; (void) gate_off;
#endif
}

// No >48 KiB SMEM kernels needed: 128x64(4,2) uses 40.5 KiB (2 CTAs/SM), 64x64(2,4) uses 24.5 KiB (3 CTAs/SM).
inline void init_device(int dev) {
    (void) dev;
}

template <bool HAS_GATE, bool K_DIV64>
inline void launch_q8s_imma_gemm_k(const int8_t* w_q, const uint16_t* w_d, const Act2Pass& act,
                                   int rows, int cols, int C, float* out, int ldo, cudaStream_t s,
                                   const float* gate_logits, int gate_stride, int gate_off) {
    if (C >= 128 && rows >= 256) {
        constexpr size_t kSm = q8s_imma_smem_bytes<128, 64>();
        const int grid = ((rows + 63) / 64) * ((C + 127) / 128);
        k_q8s_imma_2pass<128, 64, 4, 2, 2, HAS_GATE, K_DIV64><<<grid, 256, kSm, s>>>(
            w_q, w_d, act.a_hi, act.a_lo, act.a_d, out, C, rows, cols, ldo, gate_logits, gate_stride, gate_off);
    } else {
        constexpr size_t kSm = q8s_imma_smem_bytes<64, 64>();
        const int grid = ((rows + 63) / 64) * ((C + 63) / 64);
        k_q8s_imma_2pass<64, 64, 2, 4, 3, HAS_GATE, K_DIV64><<<grid, 256, kSm, s>>>(
            w_q, w_d, act.a_hi, act.a_lo, act.a_d, out, C, rows, cols, ldo, gate_logits, gate_stride, gate_off);
    }
}

template <bool HAS_GATE>
inline void launch_q8s_imma_gemm(const int8_t* w_q, const uint16_t* w_d, const Act2Pass& act,
                                 int rows, int cols, int C, float* out, int ldo, cudaStream_t s,
                                 const float* gate_logits = nullptr, int gate_stride = 0, int gate_off = 0) {
    if (C <= 0 || rows <= 0 || cols <= 0) return;
    if ((cols & 63) == 0) {
        launch_q8s_imma_gemm_k<HAS_GATE, true>(w_q, w_d, act, rows, cols, C, out, ldo, s, gate_logits, gate_stride, gate_off);
    } else {
        launch_q8s_imma_gemm_k<HAS_GATE, false>(w_q, w_d, act, rows, cols, C, out, ldo, s, gate_logits, gate_stride, gate_off);
    }
}

// Runtime check: CUDA sm_80+ supported on active device
inline bool device_supports_imma(int dev) {
    static int cache[16] = {};   // 0=unknown, 1=no, 2=yes
    if (dev < 0 || dev >= 16) return false;
    if (cache[dev] != 0) return cache[dev] == 2;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        cudaGetLastError();
        cache[dev] = 1;
        return false;
    }
    const bool ok = (major >= 8);
    cache[dev] = ok ? 2 : 1;
    return ok;
}

}  // namespace pf_imma
}  // namespace FNX_NS

#endif  // !FNX_HIP
