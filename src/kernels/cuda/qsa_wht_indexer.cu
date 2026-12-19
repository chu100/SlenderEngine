// src/kernels/cuda/qsa_wht_indexer.cu - Wave-1 Pillar L01:
// 0-ULP WHT-128 Progressive INT8 Indexer + 16-Subset Exact ReLU Cauchy-Schwarz Enclosure
// + Optional 12 GB UVA FP32 Backing (universal Ampere+ sm_80/86/89/120, STACK:0 LOCAL:0, MSVC 14.44 clean).
//
// 2-Stage Universal sm_80+ Architecture (100% CUDA-Graph capturable, zero cudaMemsetAsync on replay):
//   Stage 1 (`qsa_wht_screen_kernel<NQ>`, NQ in {1, 2}): 100%-converged quarter-warp __dp4a + 16-subset ReLU
//       enclosure reading WHT-128 plane (136 B/blk), writing compact 4 B/blk packed (lo16, hi16) to L2 + 1024-bin
//       order-preserving histogram (1.56% bin width across [2^-5, 2^10)).
//   Stage 2+3 (`qsa_wht_filter_finalize_kernel`, 16 CTAs/query = 128 warps across 16 SMs!):
//       - Phase A (all 16 CTAs): parallel L2 scan of packed (lo16, hi16) + parallel exact IEEE FP32 rescore
//         of ONLY ~0.5-1% candidate blocks (saturates BOTH VRAM and 12 GB UVA PCIe!).
//       - Phase B (last arriving CTA via __threadfence + atomicAdd): exact radix select + exact ascending
//         tie-break + 15-barrier warp-bitonic sort + ascending emit + unconditional self-reset (or exact FP32 fallback).
//
// NOTE: Compiled WITHOUT --use_fast_math so exact FP32 borderline rescore matches
//       `qsa_select.cu::block_scores_kernel` bit-for-bit (0-ULP `memcmp == 0`).

#include "slender/kernels/qsa_wht_indexer.hpp"
#include "slender/core/geometry.hpp"
#include "qsa_wht_indexer.cuh"

#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace slender::kernels {
namespace {

using namespace slender::kernels::wht128;

static_assert(kDim == slender::core::kCompiledGeometry.idx_key_dim &&
                  kHeads == slender::core::kCompiledGeometry.idx_q_heads &&
                  kBlockR == slender::core::kCompiledGeometry.idx_block,
              "qsa_wht_indexer is compiled for core/geometry.hpp");

constexpr int kCertCap = 520;
constexpr int kGlobalCandCap = 3072;      // <= 48 KiB static SMEM in finalize (42.1 KB) while 7x larger than max ~400 cands
constexpr int kLocCandCap = 512;
constexpr int kFilterParts = 16;          // 16 CTAs/query = 128 warps across 16 SMs!

struct alignas(16) WhtQueryMeta {
    float tail_score;
    int32_t q_bad;
    int32_t pad0;
    int32_t pad1;
};

struct alignas(16) WhtFilterCtl {
    int32_t n_cert;
    int32_t n_cand;
    int32_t overflow;
    int32_t bin_lo;
    int32_t bin_hi;
    int32_t done_parts;
    int32_t pad1;
    int32_t pad2;
};

struct WhtScratchLayout {
    uint64_t packed_off = 0;    // uint32_t[nq * max_blocks] (4 B/blk = 150 KB/q @ 150K, 100% L2-resident!)
    uint64_t hist_off = 0;      // int32_t[nq * 2 * 512]     (4 KB/q 9-bit order-preserving histograms)
    uint64_t meta_off = 0;      // WhtQueryMeta[nq]
    uint64_t ctl_off = 0;       // WhtFilterCtl[nq]
    uint64_t cert_off = 0;      // int32_t[nq * kCertCap]    (2 KB/q)
    uint64_t cand_blk_off = 0;  // int32_t[nq * kGlobalCandCap] (16 KB/q)
    uint64_t cand_key_off = 0;  // uint32_t[nq * kGlobalCandCap] (16 KB/q)
    uint64_t total = 0;
};

inline WhtScratchLayout wht_scratch_layout(int64_t nq, int64_t max_blocks) {
    auto up256 = [](uint64_t v) -> uint64_t { return (v + 255ull) & ~255ull; };
    WhtScratchLayout L;
    uint64_t o = 0;
    L.packed_off = o;
    o += up256(static_cast<uint64_t>(nq) * static_cast<uint64_t>(max_blocks) * sizeof(uint32_t));
    L.hist_off = o;
    o += up256(static_cast<uint64_t>(nq) * 2ull * static_cast<uint64_t>(kHistBins) * sizeof(int32_t));
    L.meta_off = o;
    o += up256(static_cast<uint64_t>(nq) * sizeof(WhtQueryMeta));
    L.ctl_off = o;
    o += up256(static_cast<uint64_t>(nq) * sizeof(WhtFilterCtl));
    L.cert_off = o;
    o += up256(static_cast<uint64_t>(nq) * static_cast<uint64_t>(kCertCap) * sizeof(int32_t));
    L.cand_blk_off = o;
    o += up256(static_cast<uint64_t>(nq) * static_cast<uint64_t>(kGlobalCandCap) * sizeof(int32_t));
    L.cand_key_off = o;
    o += up256(static_cast<uint64_t>(nq) * static_cast<uint64_t>(kGlobalCandCap) * sizeof(uint32_t));
    L.total = o;
    return L;
}

__device__ __forceinline__ void tail_bins(float ts, int& tb_lo, int& tb_hi) {
    if (!(ts == ts) || ts <= 0.0f) {
        tb_lo = 0;
        tb_hi = 0;
    } else if (!isfinite(ts)) {
        tb_lo = kHistBins - 1;
        tb_hi = kHistBins - 1;
    } else {
        tb_lo = bin1024_of_u16(pack_lo16_rd(ts));
        tb_hi = bin1024_of_u16(pack_hi16_ru(ts));
    }
}

// ============================================================================
// Kernel 0: Pack canonical FP32 pooled keys -> SoA WHT-128 INT8 plane
// ============================================================================
__global__ void __launch_bounds__(256)
qsa_wht_pack_plane_kernel(const float* __restrict__ pooled_fp32, int64_t n_blocks,
                          int8_t* __restrict__ wht_q8, float* __restrict__ wht_meta) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 v = *reinterpret_cast<const float4*>(pooled_fp32 + b * kDim + lane * 4);
    pack_wht128_block_warp(v, wht_q8, wht_meta, b, lane);
}

// ============================================================================
// Stage 1: 100%-Converged Multi-Query WHT-128 INT8 Screen + 16-Subset Enclosure
// ============================================================================
// All 32 lanes stay 100% converged through the warp loop -> __shfl_xor_sync(0xffffffffu, ..., 8)
// compiles to single-cycle SHFL.BFLY with ZERO BRA.DIV / BSYNC / ENDCOLLECTIVE!

__device__ __forceinline__ int qwarp_sum8_full(int v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 2, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 1, 8);
    return v;
}

__device__ __forceinline__ float qwarp_max8_full(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1, 8));
    return v;
}

constexpr int kScreenThreads = 256;
constexpr int kScreenWarps = kScreenThreads / 32;  // 8 warps = 32 quarter-warps

template <int NQ>
__global__ void __launch_bounds__(kScreenThreads, 3)
qsa_wht_screen_kernel(const int8_t* __restrict__ wht_q8, const float* __restrict__ wht_meta,
                      const float* __restrict__ dead, const float* __restrict__ q_idx,
                      const int32_t* __restrict__ steps, int64_t max_blocks,
                      uint32_t* __restrict__ packed_out, int32_t* __restrict__ hist_out,
                      WhtQueryMeta* __restrict__ meta_out) {
    __shared__ __align__(16) uint32_t sQ_hi[NQ][kHeads][32];  // NQ * 512 B
    __shared__ __align__(16) uint32_t sQ_lo[NQ][kHeads][32];  // NQ * 512 B
    __shared__ float s_sq1[NQ][kHeads];
    __shared__ float s_sq2[NQ][kHeads];
    __shared__ float s_alpha[NQ][kHeads];
    __shared__ float s_N[NQ][16];
    __shared__ int64_t s_nbid[NQ];
    __shared__ int64_t s_nkv[NQ];
    __shared__ int s_active[NQ];
    __shared__ int s_qbad[NQ];
    union ScratchU {
        float q_raw[kHeads * kDim];               // 2048 B
        int hist[NQ][2][kHistBins];               // NQ * 4096 B (4 KB for NQ=1, 16 KB for NQ=4)
    };
    __shared__ __align__(16) ScratchU SU;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t q_base = static_cast<int64_t>(blockIdx.y) * NQ;

    if (tid < NQ) {
        const int32_t* st = steps + (q_base + tid) * kStepCount;
        const int64_t n_kv = st[kStepNKv];
        const int64_t n_bid = st[kStepNBid];
        const int64_t width = st[kStepWidth];
        s_nkv[tid] = n_kv;
        s_nbid[tid] = n_bid;
        s_active[tid] = (n_kv > width) ? 1 : 0;
        s_qbad[tid] = 0;
        s_N[tid][0] = 0.0f;
    }
    __syncthreads();

    int any_active = 0;
    int64_t max_nbid = 0;
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
        if (s_active[qi]) {
            any_active = 1;
            if (s_nbid[qi] > max_nbid) max_nbid = s_nbid[qi];
        }
    }
    if (!any_active) return;

    float tail_scores[NQ];
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) tail_scores[qi] = 0.0f;

    // ---- Fast Zero-FP64 Query Prologue (full-rate FP32 outward rounding) ----
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
        if (!s_active[qi]) continue;
        const float* q_src = q_idx + (q_base + qi) * (kHeads * kDim);
        for (int i = tid; i < kHeads * kDim; i += kScreenThreads) SU.q_raw[i] = q_src[i];
        __syncthreads();

        if (warp < kHeads) {
            const int h = warp;
            const float4 q4 = *reinterpret_cast<const float4*>(SU.q_raw + h * kDim + lane * 4);
            const bool fin = isfinite(q4.x) && isfinite(q4.y) && isfinite(q4.z) && isfinite(q4.w);
            if (!__all_sync(0xffffffffu, fin)) {
                if (lane == 0) atomicOr(&s_qbad[qi], 1);
            } else {
                float qsq = __fadd_ru(__fadd_ru(__fmul_ru(q4.x, q4.x), __fmul_ru(q4.y, q4.y)),
                                      __fadd_ru(__fmul_ru(q4.z, q4.z), __fmul_ru(q4.w, q4.w)));
                qsq = warp_sum32_f32_ru(qsq);
                const float qn_up = __fsqrt_ru(qsq);
                if (!(qn_up <= 1e18f)) {
                    if (lane == 0) atomicOr(&s_qbad[qi], 1);
                } else {
                    float v0 = q4.x, v1 = q4.y, v2 = q4.z, v3 = q4.w;
                    warp_wht128_f32(v0, v1, v2, v3, lane);

                    float amax1 = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                    amax1 = warp_max32_f32(amax1);
                    float sq1 = amax1 * (1.0f / 127.0f);
                    int p1_0 = 0, p1_1 = 0, p1_2 = 0, p1_3 = 0;
                    if (sq1 > 0.0f && sq1 <= FLT_MAX) {
                        const float inv1 = 1.0f / sq1;
                        p1_0 = quant_i8_sym_f32(v0, inv1);
                        p1_1 = quant_i8_sym_f32(v1, inv1);
                        p1_2 = quant_i8_sym_f32(v2, inv1);
                        p1_3 = quant_i8_sym_f32(v3, inv1);
                    } else {
                        sq1 = 0.0f;
                    }
                    const float res0 = v0 - sq1 * static_cast<float>(p1_0);
                    const float res1 = v1 - sq1 * static_cast<float>(p1_1);
                    const float res2 = v2 - sq1 * static_cast<float>(p1_2);
                    const float res3 = v3 - sq1 * static_cast<float>(p1_3);

                    float amax2 = fmaxf(fmaxf(fabsf(res0), fabsf(res1)), fmaxf(fabsf(res2), fabsf(res3)));
                    amax2 = warp_max32_f32(amax2);
                    float sq2 = amax2 * (1.0f / 127.0f);
                    int p2_0 = 0, p2_1 = 0, p2_2 = 0, p2_3 = 0;
                    if (sq2 > 0.0f && sq2 <= FLT_MAX) {
                        const float inv2 = 1.0f / sq2;
                        p2_0 = quant_i8_sym_f32(res0, inv2);
                        p2_1 = quant_i8_sym_f32(res1, inv2);
                        p2_2 = quant_i8_sym_f32(res2, inv2);
                        p2_3 = quant_i8_sym_f32(res3, inv2);
                    } else {
                        sq2 = 0.0f;
                    }

                    sQ_hi[qi][h][lane] = pack_i8x4(p1_0, p1_1, p1_2, p1_3);
                    sQ_lo[qi][h][lane] = pack_i8x4(p2_0, p2_1, p2_2, p2_3);

                    auto rem_hi_f32 = [&](float v, int q1, int q2) -> float {
                        const float f1 = static_cast<float>(q1);
                        const float f2 = static_cast<float>(q2);
                        const float a_hi = __fsub_ru(v, __fmul_rd(sq1, f1));
                        const float a_lo = __fsub_rd(v, __fmul_ru(sq1, f1));
                        const float b_hi = __fsub_ru(a_hi, __fmul_rd(sq2, f2));
                        const float b_lo = __fsub_rd(a_lo, __fmul_ru(sq2, f2));
                        return fmaxf(fabsf(b_hi), fabsf(b_lo));
                    };
                    const float e0 = rem_hi_f32(v0, p1_0, p2_0);
                    const float e1 = rem_hi_f32(v1, p1_1, p2_1);
                    const float e2 = rem_hi_f32(v2, p1_2, p2_2);
                    const float e3 = rem_hi_f32(v3, p1_3, p2_3);
                    float esq = __fadd_ru(__fadd_ru(__fmul_ru(e0, e0), __fmul_ru(e1, e1)),
                                          __fadd_ru(__fmul_ru(e2, e2), __fmul_ru(e3, e3)));
                    esq = warp_sum32_f32_ru(esq);
                    if (lane == 0) {
                        const float eps_q = __fsqrt_ru(esq);
                        const float alpha = __fmaf_ru(qn_up, kWhtFp32RelErrF + kOracleFp32RelErrF, eps_q);
                        s_sq1[qi][h] = sq1;
                        s_sq2[qi][h] = sq2;
                        s_alpha[qi][h] = alpha;
                        if (!(alpha <= FLT_MAX)) atomicOr(&s_qbad[qi], 1);
                    }
                }
            }
        } else if (warp == 4) {
            const float4 q0 = *reinterpret_cast<const float4*>(SU.q_raw + 0 * kDim + lane * 4);
            const float4 q1 = *reinterpret_cast<const float4*>(SU.q_raw + 1 * kDim + lane * 4);
            const float4 q2 = *reinterpret_cast<const float4*>(SU.q_raw + 2 * kDim + lane * 4);
            const float4 q3 = *reinterpret_cast<const float4*>(SU.q_raw + 3 * kDim + lane * 4);
            const float h0[4] = {q0.x, q0.y, q0.z, q0.w};
            const float h1[4] = {q1.x, q1.y, q1.z, q1.w};
            const float h2[4] = {q2.x, q2.y, q2.z, q2.w};
            const float h3[4] = {q3.x, q3.y, q3.z, q3.w};
#pragma unroll 1
            for (int mask = 1; mask < 16; ++mask) {
                float ssq = 0.0f;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float lo = 0.0f, hi = 0.0f;
                    if (mask & 1) { lo = __fadd_rd(lo, h0[c]); hi = __fadd_ru(hi, h0[c]); }
                    if (mask & 2) { lo = __fadd_rd(lo, h1[c]); hi = __fadd_ru(hi, h1[c]); }
                    if (mask & 4) { lo = __fadd_rd(lo, h2[c]); hi = __fadd_ru(hi, h2[c]); }
                    if (mask & 8) { lo = __fadd_rd(lo, h3[c]); hi = __fadd_ru(hi, h3[c]); }
                    const float a = fmaxf(fabsf(lo), fabsf(hi));
                    ssq = __fadd_ru(ssq, __fmul_ru(a, a));
                }
                ssq = warp_sum32_f32_ru(ssq);
                if (lane == 0) {
                    const float nf = __fsqrt_ru(ssq);
                    s_N[qi][mask] = nf;
                    if (!(nf <= 1e18f)) atomicOr(&s_qbad[qi], 1);
                }
            }
        } else if (warp == 5 && blockIdx.x == 0) {
            const int w_tail = static_cast<int>(s_nkv[qi] - s_nbid[qi] * kBlockR);
            if (w_tail > 0) {
                const float ts = exact_fp32_score_warp(dead, SU.q_raw, lane) + 1e9f;
                if (lane == 0) {
                    tail_scores[qi] = ts;
                    meta_out[q_base + qi].tail_score = ts;
                }
            } else if (lane == 0) {
                meta_out[q_base + qi].tail_score = 0.0f;
            }
        }
        __syncthreads();
    }

    for (int i = tid; i < NQ * 2 * kHistBins; i += kScreenThreads) (&SU.hist[0][0][0])[i] = 0;
    __syncthreads();

    if (blockIdx.x == 0) {
        if (tid < NQ && s_active[tid] && s_qbad[tid] != 0) {
            meta_out[q_base + tid].q_bad = 1;
        }
        if (warp == 5 && lane == 0) {
#pragma unroll
            for (int qi = 0; qi < NQ; ++qi) {
                if (s_active[qi] && s_qbad[qi] == 0) {
                    const int w_tail = static_cast<int>(s_nkv[qi] - s_nbid[qi] * kBlockR);
                    if (w_tail > 0) {
                        int tb_lo = 0, tb_hi = 0;
                        tail_bins(tail_scores[qi], tb_lo, tb_hi);
                        SU.hist[qi][0][tb_lo] += w_tail;
                        SU.hist[qi][1][tb_hi] += w_tail;
                    }
                }
            }
        }
    }
    __syncthreads();

    int any_good = 0;
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
        if (s_active[qi] && s_qbad[qi] == 0) any_good = 1;
    }
    if (!any_good) return;

    // ---- Main 100%-Converged Bandwidth Loop (ALL 32 lanes active -> ZERO BRA.DIV / BSYNC!) ----
    const int sub = lane & 7;
    const int qw_in_warp = lane >> 3;  // 0..3
    const float2* meta2 = reinterpret_cast<const float2*>(wht_meta);
    const int64_t b_lim = max_nbid < max_blocks ? max_nbid : max_blocks;
    const int64_t warp_stride = static_cast<int64_t>(gridDim.x) * (kScreenWarps * 4);

    // Preload NQ==1 query weights into registers (eliminates LDS.128 inside the main loop for T=1 decode!)
    int4 rq_hi0, rq_hi1, rq_hi2, rq_hi3;
    int4 rq_lo0, rq_lo1, rq_lo2, rq_lo3;
    if constexpr (NQ == 1) {
        const int4* sQ_hi4 = reinterpret_cast<const int4*>(&sQ_hi[0][0][0]);
        const int4* sQ_lo4 = reinterpret_cast<const int4*>(&sQ_lo[0][0][0]);
        rq_hi0 = sQ_hi4[0 * 8 + sub]; rq_lo0 = sQ_lo4[0 * 8 + sub];
        rq_hi1 = sQ_hi4[1 * 8 + sub]; rq_lo1 = sQ_lo4[1 * 8 + sub];
        rq_hi2 = sQ_hi4[2 * 8 + sub]; rq_lo2 = sQ_lo4[2 * 8 + sub];
        rq_hi3 = sQ_hi4[3 * 8 + sub]; rq_lo3 = sQ_lo4[3 * 8 + sub];
    }

    for (int64_t b_warp = (static_cast<int64_t>(blockIdx.x) * kScreenWarps + warp) * 4;
         b_warp < b_lim; b_warp += warp_stride) {
        const int64_t b = b_warp + qw_in_warp;
        const bool valid_b = (b < b_lim);

        const uint4 k4 = valid_b ? ld_cs_u4(wht_q8 + b * kDim + sub * 16) : make_uint4(0u, 0u, 0u, 0u);
        const int k0 = static_cast<int>(k4.x);
        const int k1 = static_cast<int>(k4.y);
        const int k2 = static_cast<int>(k4.z);
        const int k3 = static_cast<int>(k4.w);

        const float2 mt = valid_b ? __ldg(meta2 + b) : make_float2(0.0f, 0.0f);
        const float k_scale = mt.x;
        const float k_rho = mt.y;

        const float k_norm_up = __fmaf_ru(k_scale, kMaxQ8NormUpF, k_rho);
        const bool block_ok = isfinite(k_scale) && k_scale >= 0.0f && isfinite(k_rho) && k_rho >= 0.0f &&
                              k_rho <= 1e30f && (k_norm_up <= 1e18f);

#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            if (!s_active[qi] || s_qbad[qi] != 0) continue;  // 100% CTA-uniform!

            const int4* sQ_hi4 = reinterpret_cast<const int4*>(&sQ_hi[qi][0][0]);
            const int4* sQ_lo4 = reinterpret_cast<const int4*>(&sQ_lo[qi][0][0]);

            float d_lo[kHeads], d_hi[kHeads];
#pragma unroll
            for (int h = 0; h < kHeads; ++h) {
                int4 qh, ql;
                if constexpr (NQ == 1) {
                    qh = (h == 0) ? rq_hi0 : (h == 1) ? rq_hi1 : (h == 2) ? rq_hi2 : rq_hi3;
                    ql = (h == 0) ? rq_lo0 : (h == 1) ? rq_lo1 : (h == 2) ? rq_lo2 : rq_lo3;
                } else {
                    qh = sQ_hi4[h * 8 + sub];
                    ql = sQ_lo4[h * 8 + sub];
                }
                int a1 = __dp4a(k0, qh.x, 0);
                a1 = __dp4a(k1, qh.y, a1);
                a1 = __dp4a(k2, qh.z, a1);
                a1 = __dp4a(k3, qh.w, a1);
                int a2 = __dp4a(k0, ql.x, 0);
                a2 = __dp4a(k1, ql.y, a2);
                a2 = __dp4a(k2, ql.z, a2);
                a2 = __dp4a(k3, ql.w, a2);
                const float f1 = static_cast<float>(qwarp_sum8_full(a1));
                const float f2 = static_cast<float>(qwarp_sum8_full(a2));
                const float sq1 = s_sq1[qi][h];
                const float sq2 = s_sq2[qi][h];
                const float al = s_alpha[qi][h];
                const float in_lo = __fmaf_rd(sq2, f2, __fmul_rd(sq1, f1));
                const float in_hi = __fmaf_ru(sq2, f2, __fmul_ru(sq1, f1));
                const float c_lo = __fmul_rd(k_scale, in_lo);
                const float c_hi = __fmul_ru(k_scale, in_hi);
                const float eta = __fmaf_ru(al, k_norm_up, 0x1.0p-118f);
                d_lo[h] = __fsub_rd(c_lo, eta);
                d_hi[h] = __fadd_ru(c_hi, eta);
            }

            float sh0 = 0.0f, sl0 = 0.0f;
            if (sub & 1) { sh0 = __fadd_ru(sh0, d_hi[0]); sl0 = __fadd_rd(sl0, d_lo[0]); }
            if (sub & 2) { sh0 = __fadd_ru(sh0, d_hi[1]); sl0 = __fadd_rd(sl0, d_lo[1]); }
            if (sub & 4) { sh0 = __fadd_ru(sh0, d_hi[2]); sl0 = __fadd_rd(sl0, d_lo[2]); }
            const float sh1 = __fadd_ru(sh0, d_hi[3]);
            const float sl1 = __fadd_rd(sl0, d_lo[3]);

            const float N_a0 = s_N[qi][sub];
            const float N_a1 = s_N[qi][sub + 8];
            const float bhi0 = __fmaf_ru(k_rho, N_a0, sh0);
            const float bhi1 = __fmaf_ru(k_rho, N_a1, sh1);
            const float blo0 = __fmaf_rd(-k_rho, N_a0, sl0);
            const float blo1 = __fmaf_rd(-k_rho, N_a1, sl1);

            const float S_hi_sum = qwarp_max8_full(fmaxf(bhi0, bhi1));
            const float S_lo_sum = qwarp_max8_full(fmaxf(blo0, blo1));

            if (sub == 0 && valid_b && b < s_nbid[qi]) {
                float S_hi = __fmaf_ru(S_hi_sum, 1.0f + 0x1.0p-21f, 0x1.0p-100f);
                float S_lo = fmaxf(0.0f, __fmul_rd(S_lo_sum, 1.0f - 0x1.0p-21f));
                uint16_t lo16, hi16;
                if (!block_ok || !(S_hi <= 1e30f) || !(S_lo >= 0.0f) || !(S_lo <= S_hi)) {
                    lo16 = 0x0000u;
                    hi16 = 0xffffu;
                } else {
                    lo16 = pack_lo16_rd(S_lo);
                    hi16 = pack_hi16_ru(S_hi);
                }
                packed_out[(q_base + qi) * max_blocks + b] =
                    static_cast<uint32_t>(lo16) | (static_cast<uint32_t>(hi16) << 16);
                const unsigned amask = __activemask();
                const int blo = bin1024_of_u16(lo16);
                const int bhi = bin1024_of_u16(hi16);
                const unsigned m_lo = __match_any_sync(amask, blo);
                if (lane == (__ffs(m_lo) - 1)) atomicAdd(&SU.hist[qi][0][blo], __popc(m_lo) * kBlockR);
                const unsigned m_hi = __match_any_sync(amask, bhi);
                if (lane == (__ffs(m_hi) - 1)) atomicAdd(&SU.hist[qi][1][bhi], __popc(m_hi) * kBlockR);
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
        if (!s_active[qi] || s_qbad[qi] != 0) continue;
        int32_t* g_hist = hist_out + (q_base + qi) * (2 * kHistBins);
        for (int i = tid; i < 2 * kHistBins; i += kScreenThreads) {
            const int v = (&SU.hist[qi][0][0])[i];
            if (v != 0) atomicAdd(g_hist + i, v);
        }
    }
}

// ============================================================================
// Stage 2+3 Fused: Parallel 16-CTA Filter & Exact FP32 Rescore + Last-CTA Finalize
// ============================================================================
// 16 CTAs x 8 warps = 128 warps per query across 16 SMs:
//   - Phase A (all 16 CTAs): scans only ~9.4 KB/CTA of packed_lh from L2 + exact FP32 rescores ~15-25
//     candidate blocks/CTA in parallel across 16 SMs (saturates BOTH VRAM AND 12 GB UVA PCIe!).
//   - Phase B (last arriving CTA after __threadfence + atomicAdd): exact radix select + exact ascending
//     tie-break + 15-barrier warp-bitonic sort + ascending emit + unconditional self-reset (or exact FP32 fallback).
// Eliminates the entire Stage 3 launch & GPU drain gap (~5-8 us saved per layer)!

__device__ __forceinline__ void hist1024_threshold_warp(const int* __restrict__ h, int need, int lane, int* s_out) {
    int part = 0;
#pragma unroll 4
    for (int k = 0; k < 32; ++k) {
        part += h[1023 - 32 * lane - k];
    }
    int incl = part;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += y;
    }
    const int excl = incl - part;
    const unsigned hit = __ballot_sync(0xffffffffu, excl < need && incl >= need);
    const int who = hit ? (__ffs(hit) - 1) : 31;
    if (lane == who) {
        int acc = excl, k = 0;
        for (; k < 31; ++k) {
            const int v = h[1023 - 32 * lane - k];
            if (acc + v >= need) break;
            acc += v;
        }
        *s_out = 1023 - 32 * lane - k;
    }
}

constexpr int kFilterThreads = 256;
constexpr int kFilterWarps = kFilterThreads / 32;  // 8 warps
constexpr int kWinCap = 1024;

__device__ __forceinline__ int block_excl_scan_256(int val, int* s_warp, int& total) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int x = val;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        const int w0 = (lane < kFilterWarps) ? s_warp[lane] : 0;
        int w = w0;
#pragma unroll
        for (int o = 1; o < kFilterWarps; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += y;
        }
        if (lane < kFilterWarps) s_warp[lane] = w - w0;
        if (lane == kFilterWarps - 1) s_warp[kFilterWarps] = w;
    }
    __syncthreads();
    total = s_warp[kFilterWarps];
    const int res = s_warp[warp] + (x - val);
    __syncthreads();
    return res;
}

__device__ __forceinline__ uint32_t smem_radix_select4(const uint32_t* __restrict__ keys, int n,
                                                       int tail_idx, int w_tail, int need,
                                                       int* __restrict__ s_radix, uint32_t* s_prefix,
                                                       int* s_above, int& out_above) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    uint32_t prefix = 0u;
    int above = 0;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        const uint32_t hmask = (pass == 0) ? 0u : (0xffffffffu << (shift + 8));
        s_radix[tid] = 0;
        __syncthreads();
        for (int i = tid; i < n; i += kFilterThreads) {
            const uint32_t k = keys[i];
            if ((k & hmask) == prefix) {
                const int w = (i == tail_idx) ? w_tail : kBlockR;
                atomicAdd(&s_radix[(k >> shift) & 255u], w);
            }
        }
        __syncthreads();
        if (warp == 0) {
            const int rem = need - above;
            int tot[8], part = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int d = 255 - 8 * lane - k;
                tot[k] = s_radix[d];
                part += tot[k];
            }
            int incl = part;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += y;
            }
            const int excl = incl - part;
            const unsigned hit = __ballot_sync(0xffffffffu, excl < rem && incl >= rem);
            const int who = hit ? (__ffs(hit) - 1) : 31;
            if (lane == who) {
                int acc = excl, k = 0;
                for (; k < 7; ++k) {
                    if (acc + tot[k] >= rem) break;
                    acc += tot[k];
                }
                *s_prefix = prefix | (static_cast<uint32_t>(255 - 8 * lane - k) << shift);
                *s_above = above + acc;
            }
        }
        __syncthreads();
        prefix = *s_prefix;
        above = *s_above;
    }
    out_above = above;
    return prefix;
}

__global__ void __launch_bounds__(kFilterThreads, 1)
qsa_wht_filter_finalize_kernel(const float* __restrict__ pooled_fp32, const float* __restrict__ dead,
                               const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                               int64_t max_blocks, int64_t cap,
                               uint32_t* __restrict__ packed_buf, int32_t* __restrict__ hist_buf,
                               WhtQueryMeta* __restrict__ meta_buf, WhtFilterCtl* __restrict__ ctl_buf,
                               int32_t* __restrict__ g_cert_buf, int32_t* __restrict__ g_cand_blk_buf,
                               uint32_t* __restrict__ g_cand_key_buf, int32_t* __restrict__ ids,
                               QsaWhtStats* __restrict__ stats_dev) {
    union SharedFused {
        struct {
            float sQ[kHeads * kDim];               //  2,048 B (16-byte aligned at union offset 0)
            int32_t loc_cand[kLocCandCap];         //  2,048 B
            int32_t loc_cert[kLocCandCap];         //  2,048 B
        } a;
        struct {
            uint32_t aux[kGlobalCandCap];          // 12,288 B (16-byte aligned: tie_inv / fallback sQ)
            int32_t cblk[kGlobalCandCap];          // 12,288 B
            uint32_t ckey[kGlobalCandCap];         // 12,288 B
            uint32_t win[kWinCap];                 //  4,096 B
            int radix[256];                        //  1,024 B
            int warp[kFilterWarps + 2];            //     40 B
        } b;
    };
    __shared__ __align__(16) SharedFused SF;       // 42,032 B <= 48 KiB default static SMEM!
    __shared__ int s_bin_lo, s_bin_hi, s_n_loc_cand, s_n_loc_cert, s_g_cand_base, s_g_cert_base, s_ovf;
    __shared__ int s_is_last, s_n_cert, s_n_cand, s_qbad;
    __shared__ float s_tail_score;
    __shared__ uint32_t s_prefix, s_tail_key;
    __shared__ int s_above, s_n_win, s_eq_tot, s_n_tied, s_tie_tail;

    const int64_t qi = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int64_t width = st[kStepWidth];
    const int64_t b_lim = n_bid < max_blocks ? n_bid : max_blocks;

    // ---- Phase A: Parallel 16-CTA L2 scan + exact FP32 borderline rescore ----
    if (n_kv > width && meta_buf[qi].q_bad == 0) {
        const int32_t* g_hist = hist_buf + qi * (2 * kHistBins);
        if (warp == 0) hist1024_threshold_warp(g_hist, static_cast<int>(width), lane, &s_bin_lo);
        if (warp == 1) hist1024_threshold_warp(g_hist + kHistBins, static_cast<int>(width), lane, &s_bin_hi);
        const float* q_src = q_idx + qi * (kHeads * kDim);
        for (int i = tid; i < kHeads * kDim; i += kFilterThreads) SF.a.sQ[i] = q_src[i];
        if (tid == 0) {
            s_n_loc_cand = 0;
            s_n_loc_cert = 0;
            s_ovf = 0;
        }
        __syncthreads();

        const int bin_lo = s_bin_lo;
        const int bin_hi = s_bin_hi;
        if (blockIdx.x == 0 && tid == 0) {
            ctl_buf[qi].bin_lo = bin_lo;
            ctl_buf[qi].bin_hi = bin_hi;
        }
        if (bin_lo == 0) {
            if (blockIdx.x == 0 && tid == 0) atomicOr(&ctl_buf[qi].overflow, 1);
        } else {
            const int64_t per = (b_lim + gridDim.x - 1) / gridDim.x;
            const int64_t b_start = static_cast<int64_t>(blockIdx.x) * per;
            const int64_t b_end = (b_start + per < b_lim) ? (b_start + per) : b_lim;

            const uint32_t* q_packed = packed_buf + qi * max_blocks;
            for (int64_t b = b_start + tid; b < b_end; b += kFilterThreads) {
                const uint32_t lh = q_packed[b];
                const uint16_t hi16 = static_cast<uint16_t>(lh >> 16);
                if (bin1024_of_u16(hi16) >= bin_lo) {
                    const uint16_t lo16 = static_cast<uint16_t>(lh & 0xffffu);
                    if (bin1024_of_u16(lo16) > bin_hi) {
                        const int p = atomicAdd(&s_n_loc_cert, 1);
                        if (p < kLocCandCap) SF.a.loc_cert[p] = static_cast<int32_t>(b);
                        else atomicOr(&s_ovf, 1);
                    } else {
                        const int p = atomicAdd(&s_n_loc_cand, 1);
                        if (p < kLocCandCap) SF.a.loc_cand[p] = static_cast<int32_t>(b);
                        else atomicOr(&s_ovf, 1);
                    }
                }
            }
            __syncthreads();

            if (s_ovf != 0) {
                if (tid == 0) atomicOr(&ctl_buf[qi].overflow, 1);
            } else {
                const int n_loc_cert = s_n_loc_cert;
                const int n_loc_cand = s_n_loc_cand;
                if (tid == 0) {
                    s_g_cert_base = (n_loc_cert > 0) ? atomicAdd(&ctl_buf[qi].n_cert, n_loc_cert) : 0;
                    s_g_cand_base = (n_loc_cand > 0) ? atomicAdd(&ctl_buf[qi].n_cand, n_loc_cand) : 0;
                    if (s_g_cert_base + n_loc_cert > kCertCap || s_g_cand_base + n_loc_cand > kGlobalCandCap) {
                        atomicOr(&ctl_buf[qi].overflow, 1);
                        s_ovf = 1;
                    }
                }
                __syncthreads();
                if (s_ovf == 0) {
                    if (n_loc_cert > 0) {
                        int32_t* g_cert = g_cert_buf + qi * kCertCap + s_g_cert_base;
                        for (int i = tid; i < n_loc_cert; i += kFilterThreads) g_cert[i] = SF.a.loc_cert[i];
                    }
                    if (n_loc_cand > 0) {
                        int32_t* g_cblk = g_cand_blk_buf + qi * kGlobalCandCap + s_g_cand_base;
                        uint32_t* g_ckey = g_cand_key_buf + qi * kGlobalCandCap + s_g_cand_base;
                        for (int j = warp; j < n_loc_cand; j += kFilterWarps) {
                            const int32_t blk = SF.a.loc_cand[j];
                            const float sc = exact_fp32_score_warp(pooled_fp32 + static_cast<int64_t>(blk) * kDim,
                                                                   SF.a.sQ, lane);
                            if (lane == 0) {
                                g_cblk[j] = blk;
                                g_ckey[j] = order_key(sc);
                            }
                        }
                    }
                }
            }
        }
    }

    // ---- Inter-CTA Arrival Barrier: Last CTA runs Phase B Finalize + Self-Reset ----
    __syncthreads();
    __threadfence();
    if (tid == 0) {
        s_is_last = (atomicAdd(&ctl_buf[qi].done_parts, 1) == static_cast<int32_t>(gridDim.x) - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    int32_t* out = ids + qi * cap;

    // Self-reset global scratch unconditionally (zero cudaMemsetAsync on CUDA Graph replay!)
    int32_t* g_hist = hist_buf + qi * (2 * kHistBins);
    for (int i = tid; i < 2 * kHistBins; i += kFilterThreads) g_hist[i] = 0;

    if (tid == 0) {
        s_tail_score = __ldcg(&meta_buf[qi].tail_score);
        s_qbad = __ldcg(&meta_buf[qi].q_bad);
        meta_buf[qi].tail_score = 0.0f;
        meta_buf[qi].q_bad = 0;
        s_n_cert = __ldcg(&ctl_buf[qi].n_cert);
        s_n_cand = __ldcg(&ctl_buf[qi].n_cand);
        s_ovf = __ldcg(&ctl_buf[qi].overflow);
        s_bin_lo = __ldcg(&ctl_buf[qi].bin_lo);
        s_bin_hi = __ldcg(&ctl_buf[qi].bin_hi);
        ctl_buf[qi] = WhtFilterCtl{0, 0, 0, 0, 0, 0, 0, 0};
        s_n_win = 0;
        s_eq_tot = 0;
        s_n_tied = 0;
        s_tie_tail = -1;
    }
    __syncthreads();

    if (n_kv <= width) {
        for (int64_t j = tid; j < n_kv; j += kFilterThreads) out[j] = static_cast<int32_t>(j);
        return;
    }

    const int w_tail = static_cast<int>(n_kv - n_bid * kBlockR);
    const float tail_score = s_tail_score;
    const int n_cert = s_n_cert;
    int n_cand = s_n_cand;
    const int bin_lo = s_bin_lo;
    const int bin_hi = s_bin_hi;

    bool tail_cert_in = false;
    int cand_tail_idx = -1;
    bool need_fallback = (s_qbad != 0) || (s_ovf != 0) || (n_cert > kCertCap) || (n_cand + 1 > kGlobalCandCap);

    if (!need_fallback && w_tail > 0) {
        int tb_lo = 0, tb_hi = 0;
        tail_bins(tail_score, tb_lo, tb_hi);
        if (tb_lo > bin_hi) {
            tail_cert_in = true;
        } else if (tb_hi >= bin_lo) {
            cand_tail_idx = n_cand;
        }
    }

    const int cert_cells = n_cert * kBlockR + (tail_cert_in ? w_tail : 0);
    const int need_bd = static_cast<int>(width) - cert_cells;
    if (!need_fallback && need_bd <= 0) need_fallback = true;

    // ---- Exact Streaming FP32 Fallback (NaN/Inf in q_idx, all-zero, mass-ties > 3072, overflow) ----
    if (need_fallback) {
        if (stats_dev != nullptr && tid == 0) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats_dev->queries), 1ull);
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats_dev->total_blocks),
                      static_cast<unsigned long long>(b_lim));
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats_dev->total_fallback), 1ull);
        }
        float* sQ = reinterpret_cast<float*>(SF.b.aux);
        const float* q_src = q_idx + qi * (kHeads * kDim);
        for (int i = tid; i < kHeads * kDim; i += kFilterThreads) sQ[i] = q_src[i];
        __syncthreads();

        uint32_t* exact_keys = packed_buf + qi * max_blocks;
        for (int64_t b = warp; b < b_lim; b += kFilterWarps) {
            const float sc = exact_fp32_score_warp(pooled_fp32 + b * kDim, sQ, lane);
            if (lane == 0) exact_keys[b] = order_key(sc);
        }
        if (w_tail > 0 && warp == 0) {
            const float ts = exact_fp32_score_warp(dead, sQ, lane) + 1e9f;
            if (lane == 0) s_tail_key = order_key(ts);
        }
        __syncthreads();

        const int64_t nbe = b_lim + (w_tail > 0 ? 1 : 0);
        const int64_t tail_b = w_tail > 0 ? b_lim : -1;
        const uint32_t tail_k = (w_tail > 0) ? s_tail_key : 0u;
        uint32_t prefix = 0u;
        int above = 0;
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            const uint32_t hmask = (pass == 0) ? 0u : (0xffffffffu << (shift + 8));
            SF.b.radix[tid] = 0;
            __syncthreads();
            for (int64_t b = tid; b < nbe; b += kFilterThreads) {
                const uint32_t k = (b == tail_b) ? tail_k : exact_keys[b];
                if ((k & hmask) == prefix) {
                    const int w = (b == tail_b) ? w_tail : kBlockR;
                    atomicAdd(&SF.b.radix[(k >> shift) & 255u], w);
                }
            }
            __syncthreads();
            if (warp == 0) {
                const int rem = static_cast<int>(width) - above;
                int tot[8], part = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int d = 255 - 8 * lane - k;
                    tot[k] = SF.b.radix[d];
                    part += tot[k];
                }
                int incl = part;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int y = __shfl_up_sync(0xffffffffu, incl, o);
                    if (lane >= o) incl += y;
                }
                const int excl = incl - part;
                const unsigned hit = __ballot_sync(0xffffffffu, excl < rem && incl >= rem);
                const int who = hit ? (__ffs(hit) - 1) : 31;
                if (lane == who) {
                    int acc = excl, k = 0;
                    for (; k < 7; ++k) {
                        if (acc + tot[k] >= rem) break;
                        acc += tot[k];
                    }
                    s_prefix = prefix | (static_cast<uint32_t>(255 - 8 * lane - k) << shift);
                    s_above = above + acc;
                }
            }
            __syncthreads();
            prefix = s_prefix;
            above = s_above;
        }
        const uint32_t thr = prefix;
        const int eq_budget = static_cast<int>(width) - above;
        const int64_t per = (nbe + kFilterThreads - 1) / kFilterThreads;
        const int64_t b0 = static_cast<int64_t>(tid) * per;
        const int64_t b1 = (b0 + per < nbe) ? (b0 + per) : nbe;
        int my_gt = 0, my_eq = 0;
        for (int64_t b = b0; b < b1; ++b) {
            const int w = (b == tail_b) ? w_tail : kBlockR;
            const uint32_t k = (b == tail_b) ? tail_k : exact_keys[b];
            if (k > thr) my_gt += w;
            else if (k == thr) my_eq += w;
        }
        int tot_gt = 0, tot_eq = 0;
        const int gt_before = block_excl_scan_256(my_gt, SF.b.warp, tot_gt);
        const int eq_before = block_excl_scan_256(my_eq, SF.b.warp, tot_eq);
        int eq_left = eq_budget - eq_before;
        if (eq_left < 0) eq_left = 0;
        if (eq_left > my_eq) eq_left = my_eq;
        int wpos = gt_before + (eq_before < eq_budget ? eq_before : eq_budget);
        for (int64_t b = b0; b < b1; ++b) {
            const int w = (b == tail_b) ? w_tail : kBlockR;
            const uint32_t k = (b == tail_b) ? tail_k : exact_keys[b];
            if (k > thr) {
                for (int c = 0; c < w; ++c) out[wpos++] = static_cast<int32_t>(b * kBlockR + c);
            } else if (k == thr) {
                for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = static_cast<int32_t>(b * kBlockR + c);
            }
        }
        return;
    }

    // ---- Fast Path: Load pre-rescored candidates (~2 KB) & cert_in (~2 KB) from L2 via __ldcg ----
    const int32_t* g_cert = g_cert_buf + qi * kCertCap;
    const int32_t* g_cblk = g_cand_blk_buf + qi * kGlobalCandCap;
    const uint32_t* g_ckey = g_cand_key_buf + qi * kGlobalCandCap;

    for (int i = tid; i < n_cert; i += kFilterThreads) {
        SF.b.win[i] = (static_cast<uint32_t>(__ldcg(g_cert + i)) << 3) | static_cast<uint32_t>(kBlockR);
    }
    for (int i = tid; i < n_cand; i += kFilterThreads) {
        SF.b.cblk[i] = __ldcg(g_cblk + i);
        SF.b.ckey[i] = __ldcg(g_ckey + i);
    }
    if (tid == 0) {
        int nw = n_cert;
        if (tail_cert_in) {
            SF.b.win[nw++] = (static_cast<uint32_t>(n_bid) << 3) | static_cast<uint32_t>(w_tail);
        }
        s_n_win = nw;
        if (cand_tail_idx >= 0) {
            SF.b.cblk[cand_tail_idx] = static_cast<int32_t>(n_bid);
            SF.b.ckey[cand_tail_idx] = order_key(tail_score);
        }
        if (stats_dev != nullptr) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats_dev->queries), 1ull);
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats_dev->total_blocks),
                      static_cast<unsigned long long>(b_lim));
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats_dev->total_cert_in),
                      static_cast<unsigned long long>(n_cert));
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats_dev->total_cand),
                      static_cast<unsigned long long>(n_cand));
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats_dev->total_border),
                      static_cast<unsigned long long>(n_cand));
        }
    }
    if (cand_tail_idx >= 0) ++n_cand;
    __syncthreads();

    int bd_above = 0;
    uint32_t bd_thr = 0xffffffffu;
    if (n_cand > 0) {
        bd_thr = smem_radix_select4(SF.b.ckey, n_cand, cand_tail_idx, w_tail,
                                    need_bd, SF.b.radix, &s_prefix, &s_above, bd_above);
    }
    const int eq_budget = need_bd - bd_above;

    if (n_cand > 0) {
        int my_eq_w = 0;
        for (int j = tid; j < n_cand; j += kFilterThreads) {
            const uint32_t k = SF.b.ckey[j];
            const int w = (j == cand_tail_idx) ? w_tail : kBlockR;
            if (k > bd_thr) {
                const int wp = atomicAdd(&s_n_win, 1);
                SF.b.win[wp] = (static_cast<uint32_t>(SF.b.cblk[j]) << 3) | static_cast<uint32_t>(w);
            } else if (k == bd_thr) {
                my_eq_w += w;
            }
        }
        if (my_eq_w > 0) atomicAdd(&s_eq_tot, my_eq_w);
        __syncthreads();

        const int eq_tot = s_eq_tot;
        if (eq_tot <= eq_budget) {
            for (int j = tid; j < n_cand; j += kFilterThreads) {
                if (SF.b.ckey[j] == bd_thr) {
                    const int w = (j == cand_tail_idx) ? w_tail : kBlockR;
                    const int wp = atomicAdd(&s_n_win, 1);
                    SF.b.win[wp] = (static_cast<uint32_t>(SF.b.cblk[j]) << 3) | static_cast<uint32_t>(w);
                }
            }
            __syncthreads();
        } else {
            uint32_t* tie_inv = SF.b.aux;
            for (int j = tid; j < n_cand; j += kFilterThreads) {
                if (SF.b.ckey[j] == bd_thr) {
                    const int tp = atomicAdd(&s_n_tied, 1);
                    tie_inv[tp] = 0xffffffffu - static_cast<uint32_t>(SF.b.cblk[j]);
                    if (j == cand_tail_idx) s_tie_tail = tp;
                }
            }
            __syncthreads();
            const int n_tied = s_n_tied;
            const int tie_tail = s_tie_tail;
            int tie_above = 0;
            const uint32_t inv_cut = smem_radix_select4(tie_inv, n_tied, tie_tail, w_tail,
                                                        eq_budget, SF.b.radix, &s_prefix, &s_above, tie_above);
            const int cut_take = eq_budget - tie_above;
            for (int i = tid; i < n_tied; i += kFilterThreads) {
                const uint32_t iv = tie_inv[i];
                const int w = (i == tie_tail) ? w_tail : kBlockR;
                const uint32_t blk = 0xffffffffu - iv;
                if (iv > inv_cut) {
                    const int wp = atomicAdd(&s_n_win, 1);
                    SF.b.win[wp] = (blk << 3) | static_cast<uint32_t>(w);
                } else if (iv == inv_cut && cut_take > 0) {
                    const int tk = cut_take < w ? cut_take : w;
                    const int wp = atomicAdd(&s_n_win, 1);
                    SF.b.win[wp] = (blk << 3) | static_cast<uint32_t>(tk);
                }
            }
            __syncthreads();
        }
    }

    const int n_win = s_n_win;
    for (int i = n_win + tid; i < kWinCap; i += kFilterThreads) SF.b.win[i] = 0xffffffffu;
    __syncthreads();

    // 15-barrier warp-accelerated bitonic sort on SF.b.win[0..1023] (2 pairs/thread with 256 threads)
    for (int k = 2; k <= kWinCap; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int block_size = j << 1;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int p = tid + half * kFilterThreads;
                const int base = (p / j) * block_size;
                const int off = p & (j - 1);
                const int i0 = base + off;
                const int i1 = i0 + j;
                const bool asc = ((i0 & k) == 0);
                const uint32_t a = SF.b.win[i0];
                const uint32_t b = SF.b.win[i1];
                if ((a > b) == asc) {
                    SF.b.win[i0] = b;
                    SF.b.win[i1] = a;
                }
            }
            if (j >= 64) __syncthreads();
            else __syncwarp();
        }
        if (k >= 64 && k < kWinCap) __syncthreads();
    }
    __syncthreads();

    int base_wpos = 0;
    for (int i0 = 0; i0 < n_win; i0 += kFilterThreads) {
        const int idx = i0 + tid;
        uint32_t entry = 0xffffffffu;
        int cnt = 0;
        if (idx < n_win) {
            entry = SF.b.win[idx];
            cnt = static_cast<int>(entry & 7u);
        }
        int tot_c = 0;
        const int pos = block_excl_scan_256(cnt, SF.b.warp, tot_c);
        if (cnt > 0) {
            const int32_t blk = static_cast<int32_t>(entry >> 3);
            const int wpos = base_wpos + pos;
            for (int c = 0; c < cnt; ++c) out[wpos + c] = blk * kBlockR + c;
        }
        base_wpos += tot_c;
    }
}

int query_sm_count() {
    static int sm_cache[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 36;
    }
    if (sm_cache[dev] == 0) {
        int sm = 36;
        if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sm <= 0) {
            (void) cudaGetLastError();
            sm = 36;
        }
        sm_cache[dev] = sm;
    }
    return sm_cache[dev];
}

}  // namespace

void qsa_wht_pack_plane(const float* pooled_fp32, int64_t n_blocks, const QsaWhtPlane& plane,
                        const QsaShapes& s, void* stream) {
    if (n_blocks <= 0) return;
    if (!pooled_fp32 || !plane.q8 || !plane.meta || n_blocks > plane.max_blocks ||
        s.idx_dim != kDim || s.idx_block != kBlockR) {
        std::fprintf(stderr, "qsa_wht_pack_plane: invalid arguments or unsupported indexer geometry\n");
        std::exit(1);
    }
    const unsigned grid = static_cast<unsigned>((n_blocks + 7) / 8);
    qsa_wht_pack_plane_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        pooled_fp32, n_blocks, plane.q8, plane.meta);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_wht_pack_plane: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

uint64_t qsa_wht_decode_scratch_bytes(int64_t nq, int64_t max_blocks) {
    if (nq <= 0 || max_blocks <= 0) return 0;
    return wht_scratch_layout(nq, max_blocks).total;
}

bool qsa_wht_decode_stage1_screen(const QsaWhtPlane& plane, const float* dead, const float* q_idx,
                                  const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s,
                                  void* scratch, uint64_t scratch_bytes, void* stream, int64_t active_blocks) {
    if (nq <= 0) return true;
    if (!plane.q8 || !plane.meta || !dead || !q_idx || !steps || !scratch ||
        plane.max_blocks < max_blocks || s.idx_dim != kDim || s.idx_n_head != kHeads || s.idx_block != kBlockR) {
        return false;
    }
    const WhtScratchLayout L = wht_scratch_layout(nq, max_blocks);
    if (scratch_bytes < L.total || (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0) return false;

    uint8_t* base = static_cast<uint8_t*>(scratch);
    uint32_t* packed_buf = reinterpret_cast<uint32_t*>(base + L.packed_off);
    int32_t* hist_buf = reinterpret_cast<int32_t*>(base + L.hist_off);
    WhtQueryMeta* meta_buf = reinterpret_cast<WhtQueryMeta*>(base + L.meta_off);

    const int sm = query_sm_count();
    const int64_t target_blocks = (active_blocks > 0 && active_blocks < max_blocks) ? active_blocks : max_blocks;
    int64_t needed_ctas = (target_blocks + (kScreenWarps * 4) - 1) / (kScreenWarps * 4);
    if (needed_ctas < 1) needed_ctas = 1;
    const int64_t max_ctas = static_cast<int64_t>(sm) * 3;
    const unsigned grid_x = static_cast<unsigned>(needed_ctas < max_ctas ? needed_ctas : max_ctas);

    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int64_t pairs = nq / 2;
    const int64_t rem = nq % 2;
    if (pairs > 0) {
        qsa_wht_screen_kernel<2><<<dim3(grid_x, static_cast<unsigned>(pairs)), kScreenThreads, 0, st>>>(
            plane.q8, plane.meta, dead, q_idx, steps, max_blocks, packed_buf, hist_buf, meta_buf);
    }
    if (rem > 0) {
        const int64_t qoff = pairs * 2;
        qsa_wht_screen_kernel<1><<<dim3(grid_x, 1), kScreenThreads, 0, st>>>(
            plane.q8, plane.meta, dead, q_idx + qoff * (kHeads * kDim), steps + qoff * kStepCount, max_blocks,
            packed_buf + qoff * max_blocks, hist_buf + qoff * (2 * kHistBins), meta_buf + qoff);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_wht_decode_stage1_screen: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

bool qsa_wht_decode_stage2_filter_finalize(const float* pooled_fp32, const float* dead, const float* q_idx,
                                           const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                                           const QsaShapes& s, void* scratch, uint64_t scratch_bytes, int32_t* ids,
                                           void* stream, QsaWhtStats* stats_dev) {
    if (nq <= 0) return true;
    if (!pooled_fp32 || !dead || !q_idx || !steps || !ids || !scratch ||
        s.idx_dim != kDim || s.idx_n_head != kHeads || s.idx_block != kBlockR ||
        cap < qsa_selection_width(kTopkMaxCells, s)) {
        return false;
    }
    const WhtScratchLayout L = wht_scratch_layout(nq, max_blocks);
    if (scratch_bytes < L.total || (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0) return false;

    uint8_t* base = static_cast<uint8_t*>(scratch);
    uint32_t* packed_buf = reinterpret_cast<uint32_t*>(base + L.packed_off);
    int32_t* hist_buf = reinterpret_cast<int32_t*>(base + L.hist_off);
    WhtQueryMeta* meta_buf = reinterpret_cast<WhtQueryMeta*>(base + L.meta_off);
    WhtFilterCtl* ctl_buf = reinterpret_cast<WhtFilterCtl*>(base + L.ctl_off);
    int32_t* cert_buf = reinterpret_cast<int32_t*>(base + L.cert_off);
    int32_t* cblk_buf = reinterpret_cast<int32_t*>(base + L.cand_blk_off);
    uint32_t* ckey_buf = reinterpret_cast<uint32_t*>(base + L.cand_key_off);

    qsa_wht_filter_finalize_kernel<<<dim3(kFilterParts, static_cast<unsigned>(nq)), kFilterThreads, 0,
                                     static_cast<cudaStream_t>(stream)>>>(
        pooled_fp32, dead, q_idx, steps, max_blocks, cap, packed_buf, hist_buf, meta_buf, ctl_buf,
        cert_buf, cblk_buf, ckey_buf, ids, stats_dev);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_wht_decode_stage2_filter_finalize: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

bool qsa_wht_decode_select(const QsaWhtPlane& plane, const float* pooled_fp32, const float* dead,
                           const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                           int64_t cap, const QsaShapes& s, void* scratch, uint64_t scratch_bytes,
                           int32_t* ids, void* stream, int64_t active_blocks, QsaWhtStats* stats_dev) {
    if (!qsa_wht_decode_stage1_screen(plane, dead, q_idx, steps, nq, max_blocks, s, scratch, scratch_bytes,
                                      stream, active_blocks)) {
        return false;
    }
    return qsa_wht_decode_stage2_filter_finalize(pooled_fp32, dead, q_idx, steps, nq, max_blocks, cap, s, scratch,
                                                 scratch_bytes, ids, stream, stats_dev);
}

}  // namespace slender::kernels
