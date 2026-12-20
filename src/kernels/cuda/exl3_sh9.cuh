// src/kernels/cuda/exl3_sh9.cuh - Clean-room MIT inline 2-kernel PDL-chained Q8_0 shared expert on cs_ (N=2048, FF=512, T<=8).
//
// MIT License
// Copyright (c) 2026 Slender contributors
//
// Standalone Q8_0 shared expert (ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp) running inline on cs_ with ZERO sh_cs_
// stream forks/joins and full sm_90+ Programmatic Dependent Launch (PDL) chaining:
//   - Coalesced 32-bit 8-block Q8_0 burst loader (`sh_q80_load_chunk_raw` + `sh_q80_decode_chunk`, ZERO LDG.U16!) with
//     2-stage software pipelining across chunks.
//   - Launch 1 (`shared_expert_q8_0_gu_swiglu_q8_1_kernel`, 16 CTAs x 512T = 256 warps): fuses gate + up + SwiGLU + Q8_1
//     quantization in SMEM (and fuses x_f32 -> Q8_1 quantization in SMEM if x_q8_1 is null). Calls `pdl_trigger()` early
//     so Launch 2 starts prefetching w_down on the remaining idle SMs while Launch 1 computes GU.
//   - Launch 2 (`shared_expert_q8_0_down_kernel`, 64 CTAs x 256T = 512 warps): prefetches pass-0 w_down (both 8-block
//     chunks) via coalesced 32-bit bursts before `pdl_wait()`, loads 576 B/tok sh_hq from L2 into SMEM, computes exact
//     2-warp Q8_0 down projection, and triggers `pdl_trigger()` so the following routed MoE (e.g. EXL3) starts early.
//   - Eliminates all 40 sh_cs_ forks + 40 joins + 40-80 small launches on EXL3 / non-sh9 models and unlocks PDL=1 across
//     the entire 40-layer partial-VRAM graph!
//   - 0-ULP bit-exact to `shared_expert_multi` (exact 4-warp / 2-warp reduction trees + div.full.f32 Q8_1 + __fdividef SwiGLU).
#pragma once

#include "slender/kernels/pdl.hpp"
#include "slender/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

#if !defined(__HIPCC__) && !defined(SLENDER_USE_HIP)

namespace slender::kernels {
namespace detail_sh_inline {

struct ShQ80Block {
    half d;
    int8_t qs[32];
};
static_assert(sizeof(ShQ80Block) == 34, "ShQ80Block must be 34 bytes");

struct ShQ81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(ShQ81Block) == 36, "ShQ81Block must be 36 bytes");

__device__ __forceinline__ int sh_dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    const int8_t* x = reinterpret_cast<const int8_t*>(&a);
    const int8_t* y = reinterpret_cast<const int8_t*>(&b);
    return c + int(x[0]) * int(y[0]) + int(x[1]) * int(y[1]) + int(x[2]) * int(y[2]) + int(x[3]) * int(y[3]);
#endif
}

struct ShQ80ChunkRaw {
    uint32_t wa, wb, w_tail;
};

// Universal sm_80+ L2::evict_first loader for inline Q8_0 shared expert weights.
__device__ __forceinline__ uint64_t sh_l2_ef_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint32_t sh_ld_ef_u32(const uint32_t* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(r) : "l"(p), "l"(pol));
    return r;
#else
    (void) pol;
    return __ldg(p);
#endif
}

// Coalesced 32-bit 8-block Q8_0 burst loader (272 B = 68 uint32_t, 4-byte aligned; ZERO LDG.U16!, L2::evict_first on sm_80+).
__device__ __forceinline__ ShQ80ChunkRaw sh_q80_load_chunk_raw(const ShQ80Block* __restrict__ chunk_ptr, int lane) {
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(chunk_ptr);
    const uint64_t pol = sh_l2_ef_policy();
    const int b = lane >> 2;
    const int p = lane & 3;
    const int qs_w = (34 * b + 2 + 8 * p) >> 2;
    ShQ80ChunkRaw r;
    r.wa = sh_ld_ef_u32(p32 + qs_w, pol);
    r.wb = sh_ld_ef_u32(p32 + qs_w + 1, pol);
    r.w_tail = ((lane & 7) == 3) ? sh_ld_ef_u32(p32 + qs_w + 2, pol) : 0u;
    return r;
}

__device__ __forceinline__ void sh_q80_decode_chunk(const ShQ80ChunkRaw& raw, int lane, int& v0, int& v1, float& d0) {
    const int b = lane >> 2;
    const int p = lane & 3;
    const uint32_t wa_next = __shfl_down_sync(0xffffffffu, raw.wa, 1);
    const uint32_t wc = (p == 3) ? raw.w_tail : wa_next;
    const uint32_t d_src = (p == 0) ? raw.wa : raw.w_tail;
    const uint32_t wd = __shfl_sync(0xffffffffu, d_src, 4 * b - (b & 1));
    const uint16_t d_bits = (b & 1) ? uint16_t(wd >> 16) : uint16_t(wd & 0xffffu);
    d0 = __half2float(__ushort_as_half(d_bits));
    if ((b & 1) == 0) {
        v0 = int(__funnelshift_r(raw.wa, raw.wb, 16));
        v1 = int(__funnelshift_r(raw.wb, wc, 16));
    } else {
        v0 = int(raw.wa);
        v1 = int(raw.wb);
    }
}

__device__ __forceinline__ float sh_q8_0_apply_decoded(int q0, int q1, float d0, const ShQ81Block* __restrict__ bq8, int iqs) {
    const int* u = reinterpret_cast<const int*>(bq8->qs);
    int sumi = 0;
    sumi = sh_dp4a(q0, u[iqs], sumi);
    sumi = sh_dp4a(q1, u[iqs + 1], sumi);
    const float d8_1 = __low2float(bq8->ds);
    return d0 * d8_1 * float(sumi);
}

__device__ __forceinline__ float sh_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float sh_fast_div(float a, float b) {
#if defined(__CUDA_ARCH__)
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#else
    return a / b;
#endif
}

__device__ __forceinline__ int8_t sh_q8_1_quant_fast(float xi, float d, float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(sh_fast_div(xi, d));
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

// Launch 1: Gate + Up + SwiGLU + Q8_1 (16 CTAs x 512T = 256 warps, 2 passes x 2 rows/pass per warp).
// Coalesced 32-bit burst loads + 2-stage chunk pipelining; calls pdl_trigger() early so Launch 2 (down)
// runs on the remaining 20 SMs to prefetch w_down while Launch 1 computes GU.
template <int LNT>
__global__ void __launch_bounds__(512, 2) shared_expert_q8_0_gu_swiglu_q8_1_kernel(
    const float* x_f32_,
    const ShQ81Block* x_q8_1_,
    const ShQ80Block* __restrict__ w_gate,
    const ShQ80Block* __restrict__ w_up,
    ShQ81Block* sh_hq_,
    int n_tok) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 750)
    static_assert(LNT == 1 || LNT == 4, "shared_expert_q8_0_gu_swiglu_q8_1_kernel: LNT must be 1 or 4");
    constexpr int NT = 512;
    constexpr int kWarps = 16;
    constexpr int kPasses = 2;
    constexpr int xb = 64;   // 2048 / 32
    constexpr int hb = 16;   //  512 / 32

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r0 = int(blockIdx.x) * 32;
    const int kbx_base = lane >> 2;   // 0..7
    const int iqs = 2 * (lane & 3);   // 0, 2, 4, 6

    // Prefetch first chunk of pass-0 w0/w1 before pdl_wait() on sm_90+.
    const ShQ80Block* pf_w0 = (warp < 32 ? w_gate : w_up) + size_t(r0 + (warp & 31)) * xb;
    const ShQ80Block* pf_w1 = ((warp + kWarps) < 32 ? w_gate : w_up) + size_t(r0 + ((warp + kWarps) & 31)) * xb;
    ShQ80ChunkRaw pf_c0, pf_c1;
    if constexpr (kPdlPrefetch) {
        pf_c0 = sh_q80_load_chunk_raw(pf_w0, lane);
        pf_c1 = sh_q80_load_chunk_raw(pf_w1, lane);
    }

    pdl_wait();
    pdl_trigger();   // launch Launch 2 (down) onto idle SMs immediately to prefetch w_down
    const float* SLENDER_PDL_RESTRICT x_f32 = x_f32_;
    const ShQ81Block* SLENDER_PDL_RESTRICT x_q8_1 = x_q8_1_;
    ShQ81Block* SLENDER_PDL_RESTRICT sh_hq = sh_hq_;

    __shared__ float res[LNT][64];
    extern __shared__ int sx_raw[];
    ShQ81Block* sx = reinterpret_cast<ShQ81Block*>(sx_raw);

    for (int c0 = 0; c0 < n_tok; c0 += LNT) {
        const int cn = min(LNT, n_tok - c0);
        if (c0 > 0) __syncthreads();
        if (x_q8_1 != nullptr) {
            const int* src = reinterpret_cast<const int*>(x_q8_1 + size_t(c0) * xb);
            const int total_ints = cn * xb * 9;
            for (int i = tid; i < total_ints; i += NT) sx_raw[i] = src[i];
        } else {
            const int total_blks = cn * xb;
            for (int blk = warp; blk < total_blks; blk += kWarps) {
                const float xi = x_f32[size_t(c0) * 2048 + size_t(blk) * 32 + lane];
                float amax = fabsf(xi), sum = xi;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                    sum += __shfl_xor_sync(0xffffffffu, sum, o);
                }
                const float d = q8_1_finite(sh_fast_div(amax, 127.0f));
                sx[blk].qs[lane] = sh_q8_1_quant_fast(xi, d, amax);
                if (lane == 0) sx[blk].ds = q8_1_ds(d, sum);
            }
        }
        __syncthreads();

        for (int p = 0; p < kPasses; ++p) {
            const int i0 = p * (2 * kWarps) + warp;
            const int i1 = i0 + kWarps;
            const ShQ80Block* w0 = (i0 < 32 ? w_gate : w_up) + size_t(r0 + (i0 & 31)) * xb;
            const ShQ80Block* w1 = (i1 < 32 ? w_gate : w_up) + size_t(r0 + (i1 & 31)) * xb;
            const bool use_pf = (kPdlPrefetch && c0 == 0 && p == 0);
            auto pass = [&](auto ntc) {
                constexpr int NTC = decltype(ntc)::value;
                float s0[NTC], s1[NTC];
#pragma unroll
                for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }

                // 2-stage software-pipelined exact 4-warp tree (0-ULP identical to native_small_mmvq_kernel<Q80Block, 8>).
                ShQ80ChunkRaw cur0a = use_pf ? pf_c0 : sh_q80_load_chunk_raw(w0, lane);
                ShQ80ChunkRaw cur1a = use_pf ? pf_c1 : sh_q80_load_chunk_raw(w1, lane);
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const ShQ80ChunkRaw cur0b = sh_q80_load_chunk_raw(w0 + 8 * w + 32, lane);
                    const ShQ80ChunkRaw cur1b = sh_q80_load_chunk_raw(w1 + 8 * w + 32, lane);
                    const int kbx0 = 8 * w + kbx_base;
                    const int kbx1 = kbx0 + 32;
                    int q0a, q1a; float d0a;
                    sh_q80_decode_chunk(cur0a, lane, q0a, q1a, d0a);
                    float t0[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j)
                        t0[j] = __fadd_rn(0.0f, sh_q8_0_apply_decoded(q0a, q1a, d0a, sx + size_t(j) * xb + kbx0, iqs));
                    int q0b, q1b; float d0b;
                    sh_q80_decode_chunk(cur1a, lane, q0b, q1b, d0b);
                    float t1[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j)
                        t1[j] = __fadd_rn(0.0f, sh_q8_0_apply_decoded(q0b, q1b, d0b, sx + size_t(j) * xb + kbx0, iqs));
                    if (w + 1 < 4) {
                        cur0a = sh_q80_load_chunk_raw(w0 + 8 * (w + 1), lane);
                        cur1a = sh_q80_load_chunk_raw(w1 + 8 * (w + 1), lane);
                    }
                    sh_q80_decode_chunk(cur0b, lane, q0a, q1a, d0a);
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        t0[j] += sh_q8_0_apply_decoded(q0a, q1a, d0a, sx + size_t(j) * xb + kbx1, iqs);
                        s0[j] = (w == 0) ? t0[j] : __fadd_rn(s0[j], t0[j]);
                    }
                    sh_q80_decode_chunk(cur1b, lane, q0b, q1b, d0b);
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        t1[j] += sh_q8_0_apply_decoded(q0b, q1b, d0b, sx + size_t(j) * xb + kbx1, iqs);
                        s1[j] = (w == 0) ? t1[j] : __fadd_rn(s1[j], t1[j]);
                    }
                }
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float a = sh_warp_sum(s0[j]);
                    const float b = sh_warp_sum(s1[j]);
                    if (lane == 0) { res[j][i0] = a; res[j][i1] = b; }
                }
            };
            if constexpr (LNT == 1) {
                pass(std::integral_constant<int, 1>{});
            } else {
                switch (cn) {
                    case 1: pass(std::integral_constant<int, 1>{}); break;
                    case 2: pass(std::integral_constant<int, 2>{}); break;
                    case 3: pass(std::integral_constant<int, 3>{}); break;
                    default: pass(std::integral_constant<int, 4>{}); break;
                }
            }
        }
        __syncthreads();

        if (warp < cn) {
            // Exact native_swiglu_quantize_q8_1_kernel (--use_fast_math) arithmetic: 0-ULP bitwise identical.
            const float gg = res[warp][lane];
            const float uu = res[warp][32 + lane];
            const float xi = __fmul_rn(__fdividef(gg, __fadd_rn(1.0f, __expf(-gg))), uu);
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            const float d = q8_1_finite(sh_fast_div(amax, 127.0f));
            const int8_t q = sh_q8_1_quant_fast(xi, d, amax);
            ShQ81Block* y = sh_hq + size_t(c0 + warp) * hb + blockIdx.x;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
#endif
}

// Launch 2: Down projection (64 CTAs x 256 threads = 512 warps, 32 rows/CTA, 2 passes x 2 rows/pass).
// Coalesced 32-bit burst loads; prefetches pass-0 w_down (both chunks) before pdl_wait() on sm_90+!
template <int LNT>
__global__ void __launch_bounds__(256, 4) shared_expert_q8_0_down_kernel(
    const ShQ80Block* __restrict__ w_down,
    const ShQ81Block* sh_hq_,
    float* sh_out_,
    int n_tok) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 750)
    static_assert(LNT == 1 || LNT == 4, "shared_expert_q8_0_down_kernel: LNT must be 1 or 4");
    constexpr int NT = 256;
    constexpr int kWarps = 8;
    constexpr int kPasses = 2;
    constexpr int hb = 16;   // 512 / 32

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int kbx0 = lane >> 2;       // 0..7
    const int kbx1 = kbx0 + 8;        // 8..15
    const int iqs = 2 * (lane & 3);   // 0, 2, 4, 6

    // Prefetch pass-0 weights (all 16 blocks of r0 and r1 via 4 coalesced 32-bit bursts) before pdl_wait()!
    const int pf_r0 = int(blockIdx.x) * 32 + warp;
    const int pf_r1 = pf_r0 + kWarps;
    ShQ80ChunkRaw pf_0a, pf_0b, pf_1a, pf_1b;
    if constexpr (kPdlPrefetch) {
        const ShQ80Block* w0 = w_down + size_t(pf_r0) * hb;
        const ShQ80Block* w1 = w_down + size_t(pf_r1) * hb;
        pf_0a = sh_q80_load_chunk_raw(w0, lane);
        pf_0b = sh_q80_load_chunk_raw(w0 + 8, lane);
        pf_1a = sh_q80_load_chunk_raw(w1, lane);
        pf_1b = sh_q80_load_chunk_raw(w1 + 8, lane);
    }

    pdl_wait();
    pdl_trigger();   // allow following routed MoE (e.g. EXL3) to start prefetching weights
    const ShQ81Block* SLENDER_PDL_RESTRICT sh_hq = sh_hq_;
    float* SLENDER_PDL_RESTRICT sh_out = sh_out_;

    extern __shared__ int sh_raw[];
    const ShQ81Block* s_hq = reinterpret_cast<const ShQ81Block*>(sh_raw);

    for (int c0 = 0; c0 < n_tok; c0 += LNT) {
        const int cn = min(LNT, n_tok - c0);
        if (c0 > 0) __syncthreads();
        {
            const int* src = reinterpret_cast<const int*>(sh_hq + size_t(c0) * hb);
            const int total_ints = cn * hb * 9;
            for (int i = tid; i < total_ints; i += NT) sh_raw[i] = src[i];
        }
        __syncthreads();

        for (int p = 0; p < kPasses; ++p) {
            const int r0 = int(blockIdx.x) * 32 + p * (2 * kWarps) + warp;
            const int r1 = r0 + kWarps;
            const ShQ80Block* w0 = w_down + size_t(r0) * hb;
            const ShQ80Block* w1 = w_down + size_t(r1) * hb;
            const bool use_pf = (kPdlPrefetch && c0 == 0 && p == 0);
            const ShQ80ChunkRaw c0a = use_pf ? pf_0a : sh_q80_load_chunk_raw(w0, lane);
            const ShQ80ChunkRaw c0b = use_pf ? pf_0b : sh_q80_load_chunk_raw(w0 + 8, lane);
            const ShQ80ChunkRaw c1a = use_pf ? pf_1a : sh_q80_load_chunk_raw(w1, lane);
            const ShQ80ChunkRaw c1b = use_pf ? pf_1b : sh_q80_load_chunk_raw(w1 + 8, lane);
            auto pass = [&](auto ntc) {
                constexpr int NTC = decltype(ntc)::value;
                float s0[NTC], s1[NTC];
                // Exact 2-warp tree of native_small_mmvq_kernel<Q80Block, 8, true> / moe_sh9_q4.cuh.
                int q0, q1; float d0;
                sh_q80_decode_chunk(c0a, lane, q0, q1, d0);
#pragma unroll
                for (int j = 0; j < NTC; ++j)
                    s0[j] = __fadd_rn(0.0f, sh_q8_0_apply_decoded(q0, q1, d0, s_hq + size_t(j) * hb + kbx0, iqs));
                sh_q80_decode_chunk(c1a, lane, q0, q1, d0);
#pragma unroll
                for (int j = 0; j < NTC; ++j)
                    s1[j] = __fadd_rn(0.0f, sh_q8_0_apply_decoded(q0, q1, d0, s_hq + size_t(j) * hb + kbx0, iqs));
                sh_q80_decode_chunk(c0b, lane, q0, q1, d0);
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float p0 = __fadd_rn(0.0f, sh_q8_0_apply_decoded(q0, q1, d0, s_hq + size_t(j) * hb + kbx1, iqs));
                    s0[j] = __fadd_rn(s0[j], p0);
                }
                sh_q80_decode_chunk(c1b, lane, q0, q1, d0);
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float p1 = __fadd_rn(0.0f, sh_q8_0_apply_decoded(q0, q1, d0, s_hq + size_t(j) * hb + kbx1, iqs));
                    s1[j] = __fadd_rn(s1[j], p1);
                }
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float a = sh_warp_sum(s0[j]);
                    const float b = sh_warp_sum(s1[j]);
                    if (lane == 0) {
                        sh_out[size_t(c0 + j) * 2048 + r0] = a;
                        sh_out[size_t(c0 + j) * 2048 + r1] = b;
                    }
                }
            };
            if constexpr (LNT == 1) {
                pass(std::integral_constant<int, 1>{});
            } else {
                switch (cn) {
                    case 1: pass(std::integral_constant<int, 1>{}); break;
                    case 2: pass(std::integral_constant<int, 2>{}); break;
                    case 3: pass(std::integral_constant<int, 3>{}); break;
                    default: pass(std::integral_constant<int, 4>{}); break;
                }
            }
        }
    }
#endif
}

inline bool launch_shared_expert_q8_0_inline(int n_tok, const float* x_f32, const void* x_q8_1,
                                             const void* w_gate, const void* w_up, const void* w_down,
                                             void* sh_hq, float* sh_out, void* stream) {
    if (n_tok < 1 || n_tok > 8 || !w_gate || !w_up || !w_down || !sh_hq || !sh_out || !stream) return false;
    if (x_q8_1 == nullptr && x_f32 == nullptr) return false;
    if (((uintptr_t) w_gate & 3u) != 0 || ((uintptr_t) w_up & 3u) != 0 || ((uintptr_t) w_down & 3u) != 0) return false;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const auto* xq = static_cast<const ShQ81Block*>(x_q8_1);
    const auto* wg = static_cast<const ShQ80Block*>(w_gate);
    const auto* wu = static_cast<const ShQ80Block*>(w_up);
    const auto* wd = static_cast<const ShQ80Block*>(w_down);
    auto* hq = static_cast<ShQ81Block*>(sh_hq);
    if (n_tok == 1) {
        const size_t smem_gu = 64 * sizeof(ShQ81Block);   // 2304 B
        const size_t smem_dn = 16 * sizeof(ShQ81Block);   //  576 B
        launch_pdl(shared_expert_q8_0_gu_swiglu_q8_1_kernel<1>, dim3(16), dim3(512), smem_gu, cs,
                   x_f32, xq, wg, wu, hq, 1);
        launch_pdl(shared_expert_q8_0_down_kernel<1>, dim3(64), dim3(256), smem_dn, cs,
                   wd, hq, sh_out, 1);
    } else {
        const int cn = n_tok < 4 ? n_tok : 4;
        const size_t smem_gu = size_t(cn) * 64 * sizeof(ShQ81Block);   // up to 9216 B
        const size_t smem_dn = size_t(cn) * 16 * sizeof(ShQ81Block);   // up to 2304 B
        launch_pdl(shared_expert_q8_0_gu_swiglu_q8_1_kernel<4>, dim3(16), dim3(512), smem_gu, cs,
                   x_f32, xq, wg, wu, hq, n_tok);
        launch_pdl(shared_expert_q8_0_down_kernel<4>, dim3(64), dim3(256), smem_dn, cs,
                   wd, hq, sh_out, n_tok);
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace detail_sh_inline
}  // namespace slender::kernels

#endif  // !defined(__HIPCC__) && !defined(SLENDER_USE_HIP)
