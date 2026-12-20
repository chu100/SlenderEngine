#include "slender/core/bw_dense_defaults.hpp"
#include "slender/kernels/bf16_gemv.hpp"
#include "slender/kernels/window_limits.hpp"
#include "s26_tsum.cuh"
#include "slender/kernels/bf16_bits.hpp"
#include "slender/kernels/pdl.hpp"
#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
#include "slender/kernels/hip_dense_gemv.hpp"
#endif

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace slender::kernels {
namespace {

// The FP32-activation MMVF implementation below is adapted from llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d, ggml/src/ggml-cuda/{mmvf.cu,common.cuh}.
// Scope: ordinary contiguous BF16 matrix, one FP32 activation vector, no fusion/ids/channels.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
__device__ __forceinline__ float mmvf_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}

// SLENDER_MMVF_CHECK=1 (diagnostic): the constant-trip fast path also runs the plain loop with volatile loads (so the loads happen again, later) and
// compares each thread's accumulator bit for bit: g_mmvf_chk[0] checks, [1] differing accumulators, [2..4] block / thread / n_in of the first one.
// A difference means the activations or weights changed between the early and the late loads (no arithmetic differs between the two loops).
__device__ unsigned long long g_mmvf_chk[8];
__device__ __forceinline__ void mmvf_chk_note(float a, float b, int blk, int t, int n_in) {
    atomicAdd(&g_mmvf_chk[0], 1ull);
    if (__float_as_uint(a) != __float_as_uint(b)) {
        if (atomicAdd(&g_mmvf_chk[1], 1ull) == 0ull) { g_mmvf_chk[2] = (unsigned long long) blk; g_mmvf_chk[3] = (unsigned long long) t; g_mmvf_chk[4] = (unsigned long long) n_in;
                                                       g_mmvf_chk[5] = __float_as_uint(a); g_mmvf_chk[6] = __float_as_uint(b); }
    }
}

template <int BLOCK_SIZE>
__global__ void bf16_f32_mmvf_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                    float* __restrict__ y, int n_in, int fast) {
    constexpr int NW = BLOCK_SIZE > 32 ? BLOCK_SIZE / 32 : 1;
    const int t = threadIdx.x;
    const uint16_t* row = w + (size_t) blockIdx.x * n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    const float2* inputs2 = reinterpret_cast<const float2*>(x);
    __shared__ float partials[NW];
    float acc = 0.0f;
    if (BLOCK_SIZE == 256 && fast != 0 && n_in == 2048) {
        // SLENDER_SMALL_UNR bit 0: 2048-wide router read (256 threads: four passes of one weight pair each, all in range),
        // constant trip count so weight and activation loads of the four passes are in flight together.  The same FMAs in the same order.
        uint32_t wv[4];
        float2 xv[4];
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) { wv[qq] = weights2[t + qq * BLOCK_SIZE]; xv[qq] = inputs2[t + qq * BLOCK_SIZE]; }
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            acc = __fmaf_rn(f32_from_bf16((uint16_t) wv[qq]), xv[qq].x, acc);
            acc = __fmaf_rn(f32_from_bf16((uint16_t) (wv[qq] >> 16)), xv[qq].y, acc);
        }
        if (fast == 2) {
            float acc2 = 0.0f;
            for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
                const uint32_t weight = *(const volatile uint32_t*) (weights2 + pair);
                const volatile float* ip = reinterpret_cast<const volatile float*>(inputs2 + pair);
                const float2 input = make_float2(ip[0], ip[1]);
                acc2 = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc2);
                acc2 = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc2);
            }
            mmvf_chk_note(acc, acc2, (int) blockIdx.x, t, n_in);
        }
    } else if (BLOCK_SIZE == 256 && fast != 0 && n_in == 2560) {
        // SLENDER_SMALL_UNR bit 0: the router-shaped single-column read, five passes of one weight pair each (all in range), constant
        // trip count so the weight and activation loads of the five passes are in flight together.  The same FMAs in the same order.
        uint32_t wv[5];
        float2 xv[5];
#pragma unroll
        for (int qq = 0; qq < 5; ++qq) { wv[qq] = weights2[t + qq * BLOCK_SIZE]; xv[qq] = inputs2[t + qq * BLOCK_SIZE]; }
#pragma unroll
        for (int qq = 0; qq < 5; ++qq) {
            acc = __fmaf_rn(f32_from_bf16((uint16_t) wv[qq]), xv[qq].x, acc);
            acc = __fmaf_rn(f32_from_bf16((uint16_t) (wv[qq] >> 16)), xv[qq].y, acc);
        }
        if (fast == 2) {
            float acc2 = 0.0f;
            for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
                const uint32_t weight = *(const volatile uint32_t*) (weights2 + pair);
                const volatile float* ip = reinterpret_cast<const volatile float*>(inputs2 + pair);
                const float2 input = make_float2(ip[0], ip[1]);
                acc2 = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc2);
                acc2 = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc2);
            }
            mmvf_chk_note(acc, acc2, (int) blockIdx.x, t, n_in);
        }
    } else
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        const uint32_t weight = weights2[pair];
        const float2 input = inputs2[pair];
        // Match the two ordered multiply-adds in ggml_cuda_mad, not a pair sum followed by one add.
        acc = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc);
        acc = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc);
    }
    acc = mmvf_warp_sum(acc);
    if constexpr (BLOCK_SIZE > 32) {
        // All lanes have the same reduced value; one store avoids a same-value shared-memory race.
        if ((t & 31) == 0) partials[t / 32] = acc;
        __syncthreads();
        if (t < 32) acc = mmvf_warp_sum(t < NW ? partials[t] : 0.0f);
    }
    if (t == 0) y[blockIdx.x] = acc;
}

// the same kernel for up to 8 activation rows - the weight row is read ONCE and every
// token keeps its own accumulator with exactly the single-row kernel's order (pairs, two ordered FMAs, the same warp
// and block reductions), so each output is bit-identical to a bf16_f32_mmvf_kernel launch of its own.
template <int BLOCK_SIZE, int NT, bool EXACT_T = true>
__global__ void bf16_f32_mmvf_multi_kernel(const float* x_, int64_t ldx, const uint16_t* __restrict__ w,
                                          float* y_, int64_t ldy, int n_in, int n_tok, int fast) {
    constexpr int NW = BLOCK_SIZE > 32 ? BLOCK_SIZE / 32 : 1;
    const float* SLENDER_PDL_RESTRICT x = x_;   // __restrict__ below sm_70 only (pdl.hpp, #1469)
    float* SLENDER_PDL_RESTRICT y = y_;
    const int t = threadIdx.x;
    const uint16_t* row = w + (size_t) blockIdx.x * n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    __shared__ float partials[NT][NW];
    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
    // PDL (pdl.hpp): this thread's first PRE weight pairs are loaded before waiting for the activations
    constexpr int PRE = kPdlPrefetch ? 8 : 0;
    uint32_t wpre[PRE > 0 ? PRE : 1];
#pragma unroll
    for (int q = 0; q < PRE; ++q) {
        const int pair = t + q * BLOCK_SIZE;
        wpre[q] = pair < n_in / 2 ? __ldg(weights2 + pair) : 0u;
    }
    pdl_wait();
    if (BLOCK_SIZE == 256 && fast != 0 && n_in == 2048) {
        // BW-DENSE (SLENDER_SMALL_UNR bit 0): 2048-wide router read (256 threads: four passes of one weight pair each, all
        // in range) with constant trip counts, so the activation loads of every pass are in flight together instead of one memory
        // latency a pass.  The same FMAs in the same order (pass ascending, w0 then w1): bitwise the loop below.
        float2 xin[NT][4];
#pragma unroll
        for (int qq = 0; qq < 4; ++qq)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) xin[k][qq] = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + (t + qq * BLOCK_SIZE));
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            uint32_t weight;
            if constexpr (PRE >= 4) weight = wpre[qq];
            else weight = __ldg(weights2 + t + qq * BLOCK_SIZE);
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (EXACT_T || k < n_tok) {
                    acc[k] = __fmaf_rn(w0, xin[k][qq].x, acc[k]);
                    acc[k] = __fmaf_rn(w1, xin[k][qq].y, acc[k]);
                }
            }
        }
        if (fast == 2) {
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (EXACT_T || k < n_tok) {
                    float acc2 = 0.0f;
                    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
                        const uint32_t weight = *(const volatile uint32_t*) (weights2 + pair);
                        const volatile float* ip = reinterpret_cast<const volatile float*>(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair);
                        const float2 input = make_float2(ip[0], ip[1]);
                        acc2 = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc2);
                        acc2 = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc2);
                    }
                    mmvf_chk_note(acc[k], acc2, (int) blockIdx.x, t, n_in);
                }
            }
        }
    } else if (BLOCK_SIZE == 256 && fast != 0 && n_in == 2560) {
        // BW-DENSE (SLENDER_SMALL_UNR bit 0): the router-shaped read (2560 inputs, 256 threads: five passes of one weight pair each, all
        // in range) with constant trip counts, so the activation loads of every pass are in flight together instead of one memory
        // latency a pass.  The same FMAs in the same order (pass ascending, w0 then w1): bitwise the loop below.
        float2 xin[NT][5];
#pragma unroll
        for (int qq = 0; qq < 5; ++qq)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) xin[k][qq] = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + (t + qq * BLOCK_SIZE));
#pragma unroll
        for (int qq = 0; qq < 5; ++qq) {
            uint32_t weight;
            if constexpr (PRE >= 5) weight = wpre[qq];
            else weight = __ldg(weights2 + t + qq * BLOCK_SIZE);
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (EXACT_T || k < n_tok) {
                    acc[k] = __fmaf_rn(w0, xin[k][qq].x, acc[k]);
                    acc[k] = __fmaf_rn(w1, xin[k][qq].y, acc[k]);
                }
            }
        }
        if (fast == 2) {
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (EXACT_T || k < n_tok) {
                    float acc2 = 0.0f;
                    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
                        const uint32_t weight = *(const volatile uint32_t*) (weights2 + pair);
                        const volatile float* ip = reinterpret_cast<const volatile float*>(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair);
                        const float2 input = make_float2(ip[0], ip[1]);
                        acc2 = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc2);
                        acc2 = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc2);
                    }
                    mmvf_chk_note(acc[k], acc2, (int) blockIdx.x, t, n_in);
                }
            }
        }
    } else {
    int q = 0;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE, ++q) {
        const uint32_t weight = q < PRE ? wpre[q] : __ldg(weights2 + pair);
        const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            if (EXACT_T || k < n_tok) {
                const float2 input = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair);
                acc[k] = __fmaf_rn(w0, input.x, acc[k]);
                acc[k] = __fmaf_rn(w1, input.y, acc[k]);
            }
        }
    }
    }
#pragma unroll
    for (int k = 0; k < NT; ++k)
        if (EXACT_T || k < n_tok) acc[k] = mmvf_warp_sum(acc[k]);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) partials[k][t / 32] = acc[k];
        __syncthreads();
        if (t < 32)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) acc[k] = mmvf_warp_sum(t < NW ? partials[k][t] : 0.0f);
    }
    if (t == 0)
#pragma unroll
        for (int k = 0; k < NT; ++k)
            if (EXACT_T || k < n_tok) y[(size_t) k * ldy + blockIdx.x] = acc[k];
}

// W5-D1 (ported from Slender/engine/src/kernels/cuda/native_bf16.cu and extended for n_in=2048/2560, n_tok=2..8, PDL):
// 1-row-per-CTA multi-token BF16 GEMV + 1 extra aux CTA (block n_out computes row 0 of w_aux into y_aux).
// Bit-identical to bf16_f32_mmvf_multi_kernel; enables SLENDER_LFUSE even when SLENDER_MMVF_ROWS=0.
template <int BLOCK_SIZE, int NT, bool EXACT_T = true>
__global__ void bf16_f32_mmvf_multi_aux_cta_kernel(const float* x_, int64_t ldx, const uint16_t* __restrict__ w,
                                                   float* y_, int64_t ldy, const uint16_t* __restrict__ w_aux,
                                                   float* y_aux_, int64_t ldy_aux, int n_in, int n_out, int n_tok,
                                                   int fast) {
    constexpr int NW = BLOCK_SIZE > 32 ? BLOCK_SIZE / 32 : 1;
    const float* SLENDER_PDL_RESTRICT x = x_;
    float* SLENDER_PDL_RESTRICT y = y_;
    float* SLENDER_PDL_RESTRICT y_aux = y_aux_;
    const int t = threadIdx.x;
    const bool is_aux = (int) blockIdx.x >= n_out;
    const uint16_t* row = is_aux ? w_aux : (w + (size_t) blockIdx.x * n_in);
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    __shared__ float partials[NT][NW];
    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
    constexpr int PRE = kPdlPrefetch ? 8 : 0;
    uint32_t wpre[PRE > 0 ? PRE : 1];
#pragma unroll
    for (int q = 0; q < PRE; ++q) {
        const int pair = t + q * BLOCK_SIZE;
        wpre[q] = pair < n_in / 2 ? __ldg(weights2 + pair) : 0u;
    }
    pdl_wait();
    if (BLOCK_SIZE == 256 && fast != 0 && n_in == 2048) {
        float2 xin[NT][4];
#pragma unroll
        for (int qq = 0; qq < 4; ++qq)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) xin[k][qq] = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + (t + qq * BLOCK_SIZE));
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            uint32_t weight;
            if constexpr (PRE >= 4) weight = wpre[qq];
            else weight = __ldg(weights2 + t + qq * BLOCK_SIZE);
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (EXACT_T || k < n_tok) {
                    acc[k] = __fmaf_rn(w0, xin[k][qq].x, acc[k]);
                    acc[k] = __fmaf_rn(w1, xin[k][qq].y, acc[k]);
                }
            }
        }
    } else if (BLOCK_SIZE == 256 && fast != 0 && n_in == 2560) {
        float2 xin[NT][5];
#pragma unroll
        for (int qq = 0; qq < 5; ++qq)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) xin[k][qq] = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + (t + qq * BLOCK_SIZE));
#pragma unroll
        for (int qq = 0; qq < 5; ++qq) {
            uint32_t weight;
            if constexpr (PRE >= 5) weight = wpre[qq];
            else weight = __ldg(weights2 + t + qq * BLOCK_SIZE);
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (EXACT_T || k < n_tok) {
                    acc[k] = __fmaf_rn(w0, xin[k][qq].x, acc[k]);
                    acc[k] = __fmaf_rn(w1, xin[k][qq].y, acc[k]);
                }
            }
        }
    } else {
        int q = 0;
        for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE, ++q) {
            const uint32_t weight = q < PRE ? wpre[q] : __ldg(weights2 + pair);
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (EXACT_T || k < n_tok) {
                    const float2 input = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair);
                    acc[k] = __fmaf_rn(w0, input.x, acc[k]);
                    acc[k] = __fmaf_rn(w1, input.y, acc[k]);
                }
            }
        }
    }
#pragma unroll
    for (int k = 0; k < NT; ++k)
        if (EXACT_T || k < n_tok) acc[k] = mmvf_warp_sum(acc[k]);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) partials[k][t / 32] = acc[k];
        __syncthreads();
        if (t < 32)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) acc[k] = mmvf_warp_sum(t < NW ? partials[k][t] : 0.0f);
    }
    if (t == 0) {
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            if (EXACT_T || k < n_tok) {
                if (is_aux) y_aux[(size_t) k * ldy_aux] = acc[k];
                else y[(size_t) k * ldy + blockIdx.x] = acc[k];
            }
        }
    }
}

// S25 (SLENDER_MMVF_ROWS=1; W5-D1 default ON on sm_89/sm_120): RPB output rows per block. Each block reads the
// activations once for RPB rows (cutting L2 activation traffic 2-4x) with constant-trip n_in=2048/2560 unrolling
// and zero init __syncthreads(). Per output, thread t still walks pairs t, t + BLOCK_SIZE, ... with the same two
// ordered FMAs and the same warp and block reductions: bit-identical to bf16_f32_mmvf_multi_kernel.
// S26 SLENDER_LFUSE=1 (AUX): one more block computes row 0 of w_aux into y_aux[k * ldy_aux] - the same per-output
// code, so each aux output is bitwise what its own bf16_f32_mmvf_multi_kernel launch gave (the shared expert's gate).
template <int BLOCK_SIZE, int NT, int RPB, bool EXACT_T = false, bool TS = false, bool AUX = false>
__global__ void bf16_f32_mmvf_rows_kernel(const float* x_, int64_t ldx, const uint16_t* __restrict__ w,
                                          float* y_, int64_t ldy, int n_in, int n_out, int n_tok, int fast,
                                          const uint16_t* __restrict__ w_aux, float* y_aux_, int64_t ldy_aux) {
    constexpr int NW = BLOCK_SIZE > 32 ? BLOCK_SIZE / 32 : 1;
    const float* SLENDER_PDL_RESTRICT x = x_;
    float* SLENDER_PDL_RESTRICT y = y_;
    const int t = threadIdx.x;
    int o0 = blockIdx.x * RPB;
    if constexpr (AUX) {
        if (blockIdx.x == gridDim.x - 1) { w = w_aux; y = y_aux_; ldy = ldy_aux; n_out = 1; o0 = 0; }
    }
    __shared__ float partials[RPB][NT][NW];
    float acc[RPB][NT];
#pragma unroll
    for (int r = 0; r < RPB; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;
    pdl_wait();
    if (BLOCK_SIZE == 256 && fast != 0 && n_in == 2048) {
        if constexpr (NT <= 4) {
            float2 xin[NT][4];
#pragma unroll
            for (int qq = 0; qq < 4; ++qq)
#pragma unroll
                for (int k = 0; k < NT; ++k)
                    if (EXACT_T || k < n_tok)
                        xin[k][qq] = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + (t + qq * BLOCK_SIZE));
#pragma unroll
            for (int r = 0; r < RPB; ++r) {
                if (o0 + r >= n_out) break;
                const uint32_t* w2 = reinterpret_cast<const uint32_t*>(w + (size_t) (o0 + r) * n_in);
                uint32_t wv[4];
#pragma unroll
                for (int qq = 0; qq < 4; ++qq) wv[qq] = __ldg(w2 + t + qq * BLOCK_SIZE);
#pragma unroll
                for (int qq = 0; qq < 4; ++qq) {
                    const float w0 = f32_from_bf16((uint16_t) wv[qq]), w1 = f32_from_bf16((uint16_t) (wv[qq] >> 16));
#pragma unroll
                    for (int k = 0; k < NT; ++k) {
                        if (EXACT_T || k < n_tok) {
                            acc[r][k] = __fmaf_rn(w0, xin[k][qq].x, acc[r][k]);
                            acc[r][k] = __fmaf_rn(w1, xin[k][qq].y, acc[r][k]);
                        }
                    }
                }
            }
        } else {
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
                const int pair = t + qq * BLOCK_SIZE;
                float2 in[NT];
#pragma unroll
                for (int k = 0; k < NT; ++k)
                    if (EXACT_T || k < n_tok) in[k] = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair);
#pragma unroll
                for (int r = 0; r < RPB; ++r) {
                    if (o0 + r >= n_out) break;
                    const uint32_t weight = __ldg(reinterpret_cast<const uint32_t*>(w + (size_t) (o0 + r) * n_in) + pair);
                    const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
                    for (int k = 0; k < NT; ++k) {
                        if (EXACT_T || k < n_tok) {
                            acc[r][k] = __fmaf_rn(w0, in[k].x, acc[r][k]);
                            acc[r][k] = __fmaf_rn(w1, in[k].y, acc[r][k]);
                        }
                    }
                }
            }
        }
    } else if (BLOCK_SIZE == 256 && fast != 0 && n_in == 2560) {
        if constexpr (NT <= 4) {
            float2 xin[NT][5];
#pragma unroll
            for (int qq = 0; qq < 5; ++qq)
#pragma unroll
                for (int k = 0; k < NT; ++k)
                    if (EXACT_T || k < n_tok)
                        xin[k][qq] = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + (t + qq * BLOCK_SIZE));
#pragma unroll
            for (int r = 0; r < RPB; ++r) {
                if (o0 + r >= n_out) break;
                const uint32_t* w2 = reinterpret_cast<const uint32_t*>(w + (size_t) (o0 + r) * n_in);
                uint32_t wv[5];
#pragma unroll
                for (int qq = 0; qq < 5; ++qq) wv[qq] = __ldg(w2 + t + qq * BLOCK_SIZE);
#pragma unroll
                for (int qq = 0; qq < 5; ++qq) {
                    const float w0 = f32_from_bf16((uint16_t) wv[qq]), w1 = f32_from_bf16((uint16_t) (wv[qq] >> 16));
#pragma unroll
                    for (int k = 0; k < NT; ++k) {
                        if (EXACT_T || k < n_tok) {
                            acc[r][k] = __fmaf_rn(w0, xin[k][qq].x, acc[r][k]);
                            acc[r][k] = __fmaf_rn(w1, xin[k][qq].y, acc[r][k]);
                        }
                    }
                }
            }
        } else {
#pragma unroll
            for (int qq = 0; qq < 5; ++qq) {
                const int pair = t + qq * BLOCK_SIZE;
                float2 in[NT];
#pragma unroll
                for (int k = 0; k < NT; ++k)
                    if (EXACT_T || k < n_tok) in[k] = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair);
#pragma unroll
                for (int r = 0; r < RPB; ++r) {
                    if (o0 + r >= n_out) break;
                    const uint32_t weight = __ldg(reinterpret_cast<const uint32_t*>(w + (size_t) (o0 + r) * n_in) + pair);
                    const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
                    for (int k = 0; k < NT; ++k) {
                        if (EXACT_T || k < n_tok) {
                            acc[r][k] = __fmaf_rn(w0, in[k].x, acc[r][k]);
                            acc[r][k] = __fmaf_rn(w1, in[k].y, acc[r][k]);
                        }
                    }
                }
            }
        }
    } else {
        for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
            float2 in[NT];
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) in[k] = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair);
#pragma unroll
            for (int r = 0; r < RPB; ++r) {
                if (o0 + r >= n_out) break;
                const uint32_t weight = __ldg(reinterpret_cast<const uint32_t*>(w + (size_t) (o0 + r) * n_in) + pair);
                const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    if (EXACT_T || k < n_tok) {
                        acc[r][k] = __fmaf_rn(w0, in[k].x, acc[r][k]);
                        acc[r][k] = __fmaf_rn(w1, in[k].y, acc[r][k]);
                    }
                }
            }
        }
    }
    if constexpr (TS) {   // S26 SLENDER_TSUM=1: the RPB x NT warp sums (both stages) as transposed butterflies, bitwise the same
        constexpr int V = RPB * NT, P = s26ts::pow2_ceil(V);
        const int lane = t & 31, j = s26ts::tsum_token<P>(lane);
        const bool own = lane == s26ts::tsum_lane<P>(j) && j < V;
        float v[P];
#pragma unroll
        for (int q = 0; q < P; ++q) v[q] = q < V ? acc[q / NT][q % NT] : 0.0f;
        float sum = s26ts::tsum<P>(v, lane);
        if constexpr (BLOCK_SIZE > 32) {
            if (own) partials[j / NT][j % NT][t / 32] = sum;
            __syncthreads();
            if (t >= 32) return;
#pragma unroll
            for (int q = 0; q < P; ++q) v[q] = (q < V && t < NW) ? partials[q / NT][q % NT][t] : 0.0f;
            sum = s26ts::tsum<P>(v, lane);
        }
        const int r = j / NT, k = j % NT;
        if (own && o0 + r < n_out && (EXACT_T || k < n_tok)) y[(size_t) k * ldy + o0 + r] = sum;
    } else {
#pragma unroll
        for (int r = 0; r < RPB; ++r)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) acc[r][k] = mmvf_warp_sum(acc[r][k]);
        if constexpr (BLOCK_SIZE > 32) {
            if ((t & 31) == 0)
#pragma unroll
                for (int r = 0; r < RPB; ++r)
#pragma unroll
                    for (int k = 0; k < NT; ++k)
                        if (EXACT_T || k < n_tok) partials[r][k][t / 32] = acc[r][k];
            __syncthreads();
            if (t < 32)
#pragma unroll
                for (int r = 0; r < RPB; ++r)
#pragma unroll
                    for (int k = 0; k < NT; ++k)
                        if (EXACT_T || k < n_tok) acc[r][k] = mmvf_warp_sum(t < NW ? partials[r][k][t] : 0.0f);
        }
        if (t == 0)
#pragma unroll
            for (int r = 0; r < RPB; ++r)
                if (o0 + r < n_out)
#pragma unroll
                    for (int k = 0; k < NT; ++k)
                        if (EXACT_T || k < n_tok) y[(size_t) k * ldy + o0 + r] = acc[r][k];
    }
}

void mmvf_chk_report() {
    unsigned long long h[8] = {};
    if (cudaMemcpyFromSymbol(h, g_mmvf_chk, sizeof(h)) != cudaSuccess) return;
    std::fprintf(stderr, "slender mmvf check: %llu accumulators compared, %llu differ; first: block %llu thread %llu n_in %llu fast %08llx plain %08llx\n", h[0], h[1], h[2], h[3], h[4], h[5], h[6]);
}
// BW-DENSE SLENDER_SMALL_UNR bit 0: see bf16_f32_mmvf_multi_kernel (bw_dense_defaults.hpp: on for 12.0 and 8.9 cards, else off; the variable wins)
int mmvf_fast_bit() {
    static int per_dev[64];   // 0 unknown, else bit + 1
    const char* e = std::getenv("SLENDER_SMALL_UNR");
    if (e != nullptr) return std::atoi(e) & 1;
#if defined(__HIPCC__)
    return 0;
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (!per_dev[dev]) {
        int ma = 0, mi = 0;
        const bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = 1 + (ok ? (slender::small_unr_default(ma, mi) & 1) : 0);
    }
    return per_dev[dev] - 1;
#endif
}
// AMD-Q SLENDER_MMVF_CHECK=1 (with the switch on): the kernel also computes the plain read and counts the accumulators that differ (2 = check mode)
int mmvf_fast() {
    const int b = mmvf_fast_bit();
    if (b == 0) return 0;
    static const bool chk = [] {
        const char* c = std::getenv("SLENDER_MMVF_CHECK");
        const bool on = c != nullptr && c[0] == '1';
        if (on) std::atexit(mmvf_chk_report);
        return on;
    }();
    return chk ? 2 : b;
}
// W5-D1: multi-row-per-CTA BF16 GEMV (bf16_f32_mmvf_rows_kernel), cutting L2 activation reads 2-4x.
// Enabled by default on sm_89 and sm_120 (matching small_unr_default); SLENDER_MMVF_ROWS=0/1 overrides cleanly for A/B.
bool mmvf_rows_enabled() {
    static const int env = [] {
        const char* v = std::getenv("SLENDER_MMVF_ROWS");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
#if defined(__HIPCC__)
    return false;
#else
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (!per_dev[dev]) {
        int ma = 0, mi = 0;
        const bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = (ok && (slender::small_unr_default(ma, mi) & 1) != 0) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}
int mmvf_block_size(int64_t n_in) {
    int best = 32;
    int64_t best_iterations = (n_in + 63) / 64;
    for (int candidate = 64; candidate <= 256; candidate += 32) {
        const int64_t iterations = (n_in + 2 * candidate - 1) / (2 * candidate);
        if (iterations < best_iterations) {
            best_iterations = iterations;
            best = candidate;
        }
    }
    return best;
}

template <int B>
void launch_rows(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int n_in, int n_out, int n_tok,
                 cudaStream_t st, const uint16_t* w_aux = nullptr, float* y_aux = nullptr, int64_t ldy_aux = 0) {
    constexpr int RPB4 = 4;
    constexpr int RPB8 = 2;
    const unsigned nb4 = (unsigned) ((n_out + RPB4 - 1) / RPB4);
    const unsigned nb8 = (unsigned) ((n_out + RPB8 - 1) / RPB8);
    const int fast = mmvf_fast();
    static const bool ts = [] { const char* v = std::getenv("SLENDER_TSUM"); return v && v[0] == '1'; }();
    if (w_aux != nullptr) {   // S26 SLENDER_LFUSE: + one aux row block
        if (ts) {
            if (n_tok <= 4) launch_pdl(bf16_f32_mmvf_rows_kernel<B, 4, RPB4, false, true, true>, dim3(nb4 + 1), dim3(B), 0, st, x, ldx, w, y, ldy, n_in, n_out, n_tok, fast, w_aux, y_aux, ldy_aux);
            else launch_pdl(bf16_f32_mmvf_rows_kernel<B, 8, RPB8, false, true, true>, dim3(nb8 + 1), dim3(B), 0, st, x, ldx, w, y, ldy, n_in, n_out, n_tok, fast, w_aux, y_aux, ldy_aux);
        } else if constexpr (B == 256) {
            switch (n_tok) {
                case 1: launch_pdl(bf16_f32_mmvf_rows_kernel<B, 1, RPB4, true, false, true>, dim3(nb4 + 1), dim3(B), 0, st, x, ldx, w, y, ldy, n_in, n_out, n_tok, fast, w_aux, y_aux, ldy_aux); break;
                case 2: launch_pdl(bf16_f32_mmvf_rows_kernel<B, 2, RPB4, true, false, true>, dim3(nb4 + 1), dim3(B), 0, st, x, ldx, w, y, ldy, n_in, n_out, n_tok, fast, w_aux, y_aux, ldy_aux); break;
                case 3: launch_pdl(bf16_f32_mmvf_rows_kernel<B, 3, RPB4, true, false, true>, dim3(nb4 + 1), dim3(B), 0, st, x, ldx, w, y, ldy, n_in, n_out, n_tok, fast, w_aux, y_aux, ldy_aux); break;
                case 4: launch_pdl(bf16_f32_mmvf_rows_kernel<B, 4, RPB4, true, false, true>, dim3(nb4 + 1), dim3(B), 0, st, x, ldx, w, y, ldy, n_in, n_out, n_tok, fast, w_aux, y_aux, ldy_aux); break;
                default: launch_pdl(bf16_f32_mmvf_rows_kernel<B, 8, RPB8, false, false, true>, dim3(nb8 + 1), dim3(B), 0, st, x, ldx, w, y, ldy, n_in, n_out, n_tok, fast, w_aux, y_aux, ldy_aux); break;
            }
        } else {
            if (n_tok <= 4) launch_pdl(bf16_f32_mmvf_rows_kernel<B, 4, RPB4, false, false, true>, dim3(nb4 + 1), dim3(B), 0, st, x, ldx, w, y, ldy, n_in, n_out, n_tok, fast, w_aux, y_aux, ldy_aux);
            else launch_pdl(bf16_f32_mmvf_rows_kernel<B, 8, RPB8, false, false, true>, dim3(nb8 + 1), dim3(B), 0, st, x, ldx, w, y, ldy, n_in, n_out, n_tok, fast, w_aux, y_aux, ldy_aux);
        }
        return;
    }
    if (ts) {
        if (n_tok <= 4) launch_pdl(bf16_f32_mmvf_rows_kernel<B, 4, RPB4, false, true, false>, dim3(nb4), dim3(B), 0, st, x, ldx, w, y, ldy, n_in, n_out, n_tok, fast, (const uint16_t*) nullptr, (float*) nullptr, (int64_t) 0);
        else launch_pdl(bf16_f32_mmvf_rows_kernel<B, 8, RPB8, false, true, false>, dim3(nb8), dim3(B), 0, st, x, ldx, w, y, ldy, n_in, n_out, n_tok, fast, (const uint16_t*) nullptr, (float*) nullptr, (int64_t) 0);
        return;
    }
    if constexpr (B == 256) {
        switch (n_tok) {
            case 2: launch_pdl(bf16_f32_mmvf_rows_kernel<B, 2, RPB4, true, false, false>, dim3(nb4), dim3(B), 0, st, x, ldx, w, y, ldy, n_in, n_out, n_tok, fast, (const uint16_t*) nullptr, (float*) nullptr, (int64_t) 0); break;
            case 3: launch_pdl(bf16_f32_mmvf_rows_kernel<B, 3, RPB4, true, false, false>, dim3(nb4), dim3(B), 0, st, x, ldx, w, y, ldy, n_in, n_out, n_tok, fast, (const uint16_t*) nullptr, (float*) nullptr, (int64_t) 0); break;
            case 4: launch_pdl(bf16_f32_mmvf_rows_kernel<B, 4, RPB4, true, false, false>, dim3(nb4), dim3(B), 0, st, x, ldx, w, y, ldy, n_in, n_out, n_tok, fast, (const uint16_t*) nullptr, (float*) nullptr, (int64_t) 0); break;
            default: launch_pdl(bf16_f32_mmvf_rows_kernel<B, 8, RPB8, false, false, false>, dim3(nb8), dim3(B), 0, st, x, ldx, w, y, ldy, n_in, n_out, n_tok, fast, (const uint16_t*) nullptr, (float*) nullptr, (int64_t) 0); break;
        }
    } else {
        if (n_tok <= 4) launch_pdl(bf16_f32_mmvf_rows_kernel<B, 4, RPB4, false, false, false>, dim3(nb4), dim3(B), 0, st, x, ldx, w, y, ldy, n_in, n_out, n_tok, fast, (const uint16_t*) nullptr, (float*) nullptr, (int64_t) 0);
        else launch_pdl(bf16_f32_mmvf_rows_kernel<B, 8, RPB8, false, false, false>, dim3(nb8), dim3(B), 0, st, x, ldx, w, y, ldy, n_in, n_out, n_tok, fast, (const uint16_t*) nullptr, (float*) nullptr, (int64_t) 0);
    }
}

template <int B>
void launch_multi_aux_cta(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                          const uint16_t* w_aux, float* y_aux, int64_t ldy_aux,
                          int n_in, int n_out, int n_tok, cudaStream_t st) {
    const dim3 grid((unsigned) (n_out + 1));
    const int fast = mmvf_fast();
    if constexpr (B == 256) {
        switch (n_tok) {
            case 1: launch_pdl(bf16_f32_mmvf_multi_aux_cta_kernel<B, 1, true>, grid, dim3(B), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, n_in, n_out, n_tok, fast); break;
            case 2: launch_pdl(bf16_f32_mmvf_multi_aux_cta_kernel<B, 2, true>, grid, dim3(B), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, n_in, n_out, n_tok, fast); break;
            case 3: launch_pdl(bf16_f32_mmvf_multi_aux_cta_kernel<B, 3, true>, grid, dim3(B), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, n_in, n_out, n_tok, fast); break;
            case 4: launch_pdl(bf16_f32_mmvf_multi_aux_cta_kernel<B, 4, true>, grid, dim3(B), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, n_in, n_out, n_tok, fast); break;
            default: launch_pdl(bf16_f32_mmvf_multi_aux_cta_kernel<B, 8, false>, grid, dim3(B), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, n_in, n_out, n_tok, fast); break;
        }
    } else {
        if (n_tok <= 4) launch_pdl(bf16_f32_mmvf_multi_aux_cta_kernel<B, 4, false>, grid, dim3(B), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, n_in, n_out, n_tok, fast);
        else launch_pdl(bf16_f32_mmvf_multi_aux_cta_kernel<B, 8, false>, grid, dim3(B), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, n_in, n_out, n_tok, fast);
    }
}

}  // namespace

bool bf16_gemv_fp32_mmvf_multi_aux(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                                   int64_t n_in, int64_t n_out, int n_tok, const uint16_t* w_aux, float* y_aux,
                                   int64_t ldy_aux, void* stream) {
    // Works both with mmvf_rows_enabled() (rows kernel + aux CTA) and without (multi_aux_cta_kernel, n_out+1 CTAs).
    if (n_out < 64 || n_tok < 1 || n_tok > 8 || n_in <= 0 || (n_in & 1) != 0 || (ldx & 1) != 0 || x == nullptr ||
        w == nullptr || y == nullptr || w_aux == nullptr || y_aux == nullptr || (reinterpret_cast<uintptr_t>(x) & 7u) != 0)
        return false;
#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
    if (hip_dense_gemv_bf16(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, stream, w_aux, y_aux, ldy_aux))
        return true;
#endif
    const cudaStream_t st = (cudaStream_t) stream;
    const int ni = (int) n_in, no = (int) n_out;
    if (mmvf_rows_enabled()) {
        switch (mmvf_block_size(n_in)) {
            case 32: launch_rows<32>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
            case 64: launch_rows<64>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
            case 96: launch_rows<96>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
            case 128: launch_rows<128>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
            case 160: launch_rows<160>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
            case 192: launch_rows<192>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
            case 224: launch_rows<224>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
            default: launch_rows<256>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        }
    } else {
        switch (mmvf_block_size(n_in)) {
            case 32: launch_multi_aux_cta<32>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, n_tok, st); break;
            case 64: launch_multi_aux_cta<64>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, n_tok, st); break;
            case 96: launch_multi_aux_cta<96>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, n_tok, st); break;
            case 128: launch_multi_aux_cta<128>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, n_tok, st); break;
            case 160: launch_multi_aux_cta<160>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, n_tok, st); break;
            case 192: launch_multi_aux_cta<192>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, n_tok, st); break;
            case 224: launch_multi_aux_cta<224>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, n_tok, st); break;
            default: launch_multi_aux_cta<256>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, n_tok, st); break;
        }
    }
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi_aux launch: ") + cudaGetErrorString(result));
    return true;
}

void bf16_gemv_fp32_mmvf_multi(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                               int64_t n_in, int64_t n_out, int n_tok, void* stream) {
    if (n_tok == 1 && ldy >= n_out) { bf16_gemv_fp32_mmvf(x, w, y, n_in, n_out, stream); return; }
    if (n_tok < 1 || n_tok > SLENDER_VERIFY_MAX_T || n_in <= 0 || (n_in & 1) != 0 || n_out <= 0 || (ldx & 1) != 0 ||
        x == nullptr || w == nullptr || y == nullptr || (reinterpret_cast<uintptr_t>(x) & 7u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi: 1..8 rows (16 in a wide build), even n_in/ldx, aligned pointers");
#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
    if (n_tok >= 1 && n_tok <= 8 &&
        hip_dense_gemv_bf16(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, stream)) {
        return;
    }
#endif
    const cudaStream_t st = (cudaStream_t) stream;
    if (mmvf_rows_enabled() && n_out >= 64 && n_tok >= 2 && n_tok <= 8) {
        const int ni = (int) n_in, no = (int) n_out;
        switch (mmvf_block_size(n_in)) {
            case 32: launch_rows<32>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 64: launch_rows<64>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 96: launch_rows<96>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 128: launch_rows<128>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 160: launch_rows<160>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 192: launch_rows<192>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 224: launch_rows<224>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            default: launch_rows<256>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
        }
        const cudaError_t result = cudaGetLastError();
        if (result != cudaSuccess)
            throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi launch: ") + cudaGetErrorString(result));
        return;
    }
    // 9..16 rows (wide builds only): one exact instantiation per row count, each row's dot independent of the others.  7 and 8
    // rows stay with the default case below, the instantiation they always had.
#if SLENDER_VERIFY_MAX_T > 8
#define SLENDER_MMVF_W(N, T) case T: launch_pdl(bf16_f32_mmvf_multi_kernel<N, T, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break;
#if SLENDER_VERIFY_MAX_T > 12
#define SLENDER_MMVF_W13(N) SLENDER_MMVF_W(N, 13) SLENDER_MMVF_W(N, 14) SLENDER_MMVF_W(N, 15) SLENDER_MMVF_W(N, 16)
#else
#define SLENDER_MMVF_W13(N)
#endif
#define SLENDER_MMVF_WIDE(N) \
        SLENDER_MMVF_W(N, 9) SLENDER_MMVF_W(N, 10) SLENDER_MMVF_W(N, 11) SLENDER_MMVF_W(N, 12) \
        SLENDER_MMVF_W13(N)
#else
#define SLENDER_MMVF_WIDE(N)
#endif
#define SLENDER_MMVF_M(N) case N: \
    switch (n_tok) { \
        SLENDER_MMVF_WIDE(N) \
        case 1: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 1, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
        case 2: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 2, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
        case 3: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 3, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
        case 4: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 4, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
        case 5: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 5, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
        case 6: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 6, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
        default: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 8, false>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
    } break
    switch (mmvf_block_size(n_in)) {
        SLENDER_MMVF_M(32); SLENDER_MMVF_M(64); SLENDER_MMVF_M(96); SLENDER_MMVF_M(128);
        SLENDER_MMVF_M(160); SLENDER_MMVF_M(192); SLENDER_MMVF_M(224); SLENDER_MMVF_M(256);
    }
#undef SLENDER_MMVF_M
#undef SLENDER_MMVF_WIDE
#ifdef SLENDER_MMVF_W
#undef SLENDER_MMVF_W
#endif
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi launch: ") + cudaGetErrorString(result));
}

void bf16_gemv_fp32_mmvf(const float* x, const uint16_t* w, float* y,
                         int64_t n_in, int64_t n_out, void* stream) {
    if (n_in <= 0 || (n_in & 1) != 0 || n_in > std::numeric_limits<int>::max() ||
        n_out <= 0 || n_out > std::numeric_limits<int>::max())
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: require positive even n_in and positive n_out <= INT_MAX");
    if (x == nullptr || w == nullptr || y == nullptr ||
        (reinterpret_cast<uintptr_t>(x) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(w) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(y) & 3u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: null or misaligned pointer");
#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
    if (hip_dense_gemv_bf16(x, n_in, w, y, n_out, (int) n_in, (int) n_out, 1, stream)) {
        return;
    }
#endif
    const cudaStream_t st = (cudaStream_t) stream;
#define SLENDER_MMVF_CASE(N) case N: \
    bf16_f32_mmvf_kernel<N><<<(unsigned) n_out, N, 0, st>>>(x, w, y, (int) n_in, mmvf_fast()); break
    switch (mmvf_block_size(n_in)) {
        SLENDER_MMVF_CASE(32);
        SLENDER_MMVF_CASE(64);
        SLENDER_MMVF_CASE(96);
        SLENDER_MMVF_CASE(128);
        SLENDER_MMVF_CASE(160);
        SLENDER_MMVF_CASE(192);
        SLENDER_MMVF_CASE(224);
        SLENDER_MMVF_CASE(256);
    }
#undef SLENDER_MMVF_CASE
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf launch: ") + cudaGetErrorString(result));
}



void bf16_gemv_fp32_mmvf_cols(const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, int ncols,
                              void* stream) {
    // columns contiguous: the existing multi-row kernel (weight read once, each output bitwise its one-row call),
    // up to 8 rows per launch
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = ncols - c0 < 8 ? ncols - c0 : 8;
        if (nc == 1) bf16_gemv_fp32_mmvf(x + (size_t) c0 * n_in, w, y + (size_t) c0 * n_out, n_in, n_out, stream);
        else bf16_gemv_fp32_mmvf_multi(x + (size_t) c0 * n_in, n_in, w, y + (size_t) c0 * n_out, n_out, n_in, n_out, nc,
                                       stream);
    }
}

}  // namespace slender::kernels
