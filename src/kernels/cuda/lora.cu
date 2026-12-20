// src/kernels/cuda/lora.cu - CUDA/HIP LoRA kernels (2D dense + 3D MoE, decode/verify + prefill).
//
// All kernels are CUDA-graph-capture-safe (zero allocations, zero host sync) and avoid dynamically indexed
// register arrays to guarantee STACK 0 / LOCAL 0 across sm_60..sm_120 and AMD HIP/gfx906.
#include "slender/kernels/lora.hpp"
#include "slender/kernels/bf16_bits.hpp"
#include "slender/prefill/gemm.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace slender::kernels {
namespace {

struct alignas(8) Half4 {
    __half2 a;
    __half2 b;
};

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

// ================================ 1. Dense FP32 Decode/Verify LoRA ================================

// Stage 1: scratch_h[t, k] = scales[k] * dot(x[t, :], A[k, :]).
// Grid: ((rank + 3) / 4, n_tok), Block: 256. Up to 4 rank rows per CTA share one load of x[t, :].
__global__ void __launch_bounds__(256) lora_a_f32_kernel(
    const float* __restrict__ x, const __half* __restrict__ A, const float* __restrict__ scales,
    float* __restrict__ scratch_h, int in_dim, int rank, int ldx) {
    const int k0 = static_cast<int>(blockIdx.x) * 4;
    const int t = static_cast<int>(blockIdx.y);
    const int nk = (rank - k0) < 4 ? (rank - k0) : 4;
    if (nk <= 0) return;

    const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(ldx);
    const __half* a0p = A + static_cast<size_t>(k0 + 0) * static_cast<size_t>(in_dim);
    const __half* a1p = nk > 1 ? (A + static_cast<size_t>(k0 + 1) * static_cast<size_t>(in_dim)) : a0p;
    const __half* a2p = nk > 2 ? (A + static_cast<size_t>(k0 + 2) * static_cast<size_t>(in_dim)) : a0p;
    const __half* a3p = nk > 3 ? (A + static_cast<size_t>(k0 + 3) * static_cast<size_t>(in_dim)) : a0p;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const bool vec4_ok = ((in_dim & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(xt) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(A) & 7u) == 0u);
    if (vec4_ok) {
        const int n4 = in_dim >> 2;
        const auto* x4 = reinterpret_cast<const float4*>(xt);
        const auto* h0 = reinterpret_cast<const Half4*>(a0p);
        const auto* h1 = reinterpret_cast<const Half4*>(a1p);
        const auto* h2 = reinterpret_cast<const Half4*>(a2p);
        const auto* h3 = reinterpret_cast<const Half4*>(a3p);
        for (int i = static_cast<int>(threadIdx.x); i < n4; i += 256) {
            const float4 xv = x4[i];
            {
                const Half4 av = h0[i];
                const float2 f01 = __half22float2(av.a);
                const float2 f23 = __half22float2(av.b);
                s0 = fmaf(xv.x, f01.x, s0);
                s0 = fmaf(xv.y, f01.y, s0);
                s0 = fmaf(xv.z, f23.x, s0);
                s0 = fmaf(xv.w, f23.y, s0);
            }
            if (nk > 1) {
                const Half4 av = h1[i];
                const float2 f01 = __half22float2(av.a);
                const float2 f23 = __half22float2(av.b);
                s1 = fmaf(xv.x, f01.x, s1);
                s1 = fmaf(xv.y, f01.y, s1);
                s1 = fmaf(xv.z, f23.x, s1);
                s1 = fmaf(xv.w, f23.y, s1);
            }
            if (nk > 2) {
                const Half4 av = h2[i];
                const float2 f01 = __half22float2(av.a);
                const float2 f23 = __half22float2(av.b);
                s2 = fmaf(xv.x, f01.x, s2);
                s2 = fmaf(xv.y, f01.y, s2);
                s2 = fmaf(xv.z, f23.x, s2);
                s2 = fmaf(xv.w, f23.y, s2);
            }
            if (nk > 3) {
                const Half4 av = h3[i];
                const float2 f01 = __half22float2(av.a);
                const float2 f23 = __half22float2(av.b);
                s3 = fmaf(xv.x, f01.x, s3);
                s3 = fmaf(xv.y, f01.y, s3);
                s3 = fmaf(xv.z, f23.x, s3);
                s3 = fmaf(xv.w, f23.y, s3);
            }
        }
    } else {
        for (int i = static_cast<int>(threadIdx.x); i < in_dim; i += 256) {
            const float xv = xt[i];
            s0 = fmaf(xv, __half2float(a0p[i]), s0);
            if (nk > 1) s1 = fmaf(xv, __half2float(a1p[i]), s1);
            if (nk > 2) s2 = fmaf(xv, __half2float(a2p[i]), s2);
            if (nk > 3) s3 = fmaf(xv, __half2float(a3p[i]), s3);
        }
    }

    __shared__ float sm[4][8];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    s0 = warp_sum_f32(s0);
    if (nk > 1) s1 = warp_sum_f32(s1);
    if (nk > 2) s2 = warp_sum_f32(s2);
    if (nk > 3) s3 = warp_sum_f32(s3);
    if (lane == 0) {
        sm[0][warp] = s0;
        if (nk > 1) sm[1][warp] = s1;
        if (nk > 2) sm[2][warp] = s2;
        if (nk > 3) sm[3][warp] = s3;
    }
    __syncthreads();

    if (warp == 0 && lane < nk) {
        const float sum = sm[lane][0] + sm[lane][1] + sm[lane][2] + sm[lane][3] +
                          sm[lane][4] + sm[lane][5] + sm[lane][6] + sm[lane][7];
        const int k = k0 + lane;
        scratch_h[static_cast<size_t>(t) * static_cast<size_t>(rank) + static_cast<size_t>(k)] = sum * scales[k];
    }
}

// Stage 2: y[t, o] += sum_k scratch_h[t, k] * B_T[k, o].
// Grid: ((out_dim + 511) / 512, n_tok), Block: 256. Each thread computes 2 outputs via coalesced half2 loads.
__global__ void __launch_bounds__(256) lora_b_add_f32_kernel(
    const float* __restrict__ scratch_h, const __half* __restrict__ B_T,
    float* __restrict__ y, int out_dim, int rank, int ldy) {
    const int t = static_cast<int>(blockIdx.y);
    const float* ht = scratch_h + static_cast<size_t>(t) * static_cast<size_t>(rank);
    float* yt = y + static_cast<size_t>(t) * static_cast<size_t>(ldy);

    const bool h2_ok = ((out_dim & 1) == 0) && ((reinterpret_cast<uintptr_t>(B_T) & 3u) == 0u);
    const int o2 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int o_even = o2 * 2;
    const int o0 = static_cast<int>(blockIdx.x) * 512 + static_cast<int>(threadIdx.x);
    const int o1 = o0 + 256;

    __shared__ float sh_h[256];
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int k0 = 0; k0 < rank; k0 += 256) {
        const int nk = (rank - k0) < 256 ? (rank - k0) : 256;
        if (static_cast<int>(threadIdx.x) < nk) {
            sh_h[threadIdx.x] = ht[k0 + static_cast<int>(threadIdx.x)];
        }
        __syncthreads();

        if (h2_ok) {
            if (o_even < out_dim) {
                const int half2_stride = out_dim >> 1;
                const auto* bt2 = reinterpret_cast<const __half2*>(B_T) +
                                  static_cast<size_t>(k0) * static_cast<size_t>(half2_stride) +
                                  static_cast<size_t>(o2);
                for (int kl = 0; kl < nk; ++kl) {
                    const float hk = sh_h[kl];
                    const float2 bv = __half22float2(bt2[static_cast<size_t>(kl) * static_cast<size_t>(half2_stride)]);
                    acc0 = fmaf(hk, bv.x, acc0);
                    acc1 = fmaf(hk, bv.y, acc1);
                }
            }
        } else {
            const __half* btp = B_T + static_cast<size_t>(k0) * static_cast<size_t>(out_dim);
            if (o0 < out_dim) {
                for (int kl = 0; kl < nk; ++kl) {
                    const float hk = sh_h[kl];
                    const size_t row_off = static_cast<size_t>(kl) * static_cast<size_t>(out_dim);
                    acc0 = fmaf(hk, __half2float(btp[row_off + static_cast<size_t>(o0)]), acc0);
                    if (o1 < out_dim) {
                        acc1 = fmaf(hk, __half2float(btp[row_off + static_cast<size_t>(o1)]), acc1);
                    }
                }
            }
        }
        if (k0 + 256 < rank) __syncthreads();
    }

    if (h2_ok) {
        if (o_even < out_dim) {
            yt[o_even] += acc0;
            yt[o_even + 1] += acc1;
        }
    } else {
        if (o0 < out_dim) yt[o0] += acc0;
        if (o1 < out_dim) yt[o1] += acc1;
    }
}

// ================================ 2. Token Embedding LoRA ================================

__global__ void __launch_bounds__(256) lora_embd_add_f32_kernel(
    const int32_t* __restrict__ tok, const __half* __restrict__ A_emb, const __half* __restrict__ B_T_emb,
    const float* __restrict__ scales, float* __restrict__ emb, int vocab_size, int out_dim, int rank, int ld_emb) {
    const int t = static_cast<int>(blockIdx.y);
    const int32_t tid = tok[t];
    if (tid < 0 || tid >= vocab_size) return;

    const __half* a_row = A_emb + static_cast<size_t>(tid) * static_cast<size_t>(rank);
    float* yt = emb + static_cast<size_t>(t) * static_cast<size_t>(ld_emb);

    const bool h2_ok = ((out_dim & 1) == 0) && ((reinterpret_cast<uintptr_t>(B_T_emb) & 3u) == 0u);
    const int o2 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int o_even = o2 * 2;
    const int o0 = static_cast<int>(blockIdx.x) * 512 + static_cast<int>(threadIdx.x);
    const int o1 = o0 + 256;

    __shared__ float sh_h[256];
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int k0 = 0; k0 < rank; k0 += 256) {
        const int nk = (rank - k0) < 256 ? (rank - k0) : 256;
        if (static_cast<int>(threadIdx.x) < nk) {
            const int k = k0 + static_cast<int>(threadIdx.x);
            sh_h[threadIdx.x] = __half2float(a_row[k]) * scales[k];
        }
        __syncthreads();

        if (h2_ok) {
            if (o_even < out_dim) {
                const int half2_stride = out_dim >> 1;
                const auto* bt2 = reinterpret_cast<const __half2*>(B_T_emb) +
                                  static_cast<size_t>(k0) * static_cast<size_t>(half2_stride) +
                                  static_cast<size_t>(o2);
                for (int kl = 0; kl < nk; ++kl) {
                    const float hk = sh_h[kl];
                    const float2 bv = __half22float2(bt2[static_cast<size_t>(kl) * static_cast<size_t>(half2_stride)]);
                    acc0 = fmaf(hk, bv.x, acc0);
                    acc1 = fmaf(hk, bv.y, acc1);
                }
            }
        } else {
            const __half* btp = B_T_emb + static_cast<size_t>(k0) * static_cast<size_t>(out_dim);
            if (o0 < out_dim) {
                for (int kl = 0; kl < nk; ++kl) {
                    const float hk = sh_h[kl];
                    const size_t row_off = static_cast<size_t>(kl) * static_cast<size_t>(out_dim);
                    acc0 = fmaf(hk, __half2float(btp[row_off + static_cast<size_t>(o0)]), acc0);
                    if (o1 < out_dim) {
                        acc1 = fmaf(hk, __half2float(btp[row_off + static_cast<size_t>(o1)]), acc1);
                    }
                }
            }
        }
        if (k0 + 256 < rank) __syncthreads();
    }

    if (h2_ok) {
        if (o_even < out_dim) {
            yt[o_even] += acc0;
            yt[o_even + 1] += acc1;
        }
    } else {
        if (o0 < out_dim) yt[o0] += acc0;
        if (o1 < out_dim) yt[o1] += acc1;
    }
}

// ================================ 3. Fused 3D MoE Grouped Decode/Verify LoRA ================================

// Grid: (cap_groups), Block: 256 (8 warps).
// Tiles entries in chunks of 16 and rank in chunks of 32 in ~2.2 KB SMEM (STACK 0 / LOCAL 0).
template <bool X_BY_TOK>
__global__ void __launch_bounds__(256) lora_moe_grouped_add_kernel(
    const float* __restrict__ x_rows, const int32_t* __restrict__ ent_tok,
    const int32_t* __restrict__ ent_dst, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_ids,
    const __half* __restrict__ A_all, const __half* __restrict__ B_T_all,
    const float* __restrict__ scales, int in_dim, int out_dim, int rank, int n_expert,
    float* __restrict__ out_rows, int out_stride) {
    const int g = static_cast<int>(blockIdx.x);
    if (g >= *n_groups) return;
    const int s0 = grp_start[g];
    const int s1 = grp_start[g + 1];
    if (s1 <= s0) return;

    const int dst_first = ent_dst != nullptr ? ent_dst[s0] : s0;
    const int e = ent_ids[dst_first];
    if (e < 0 || e >= n_expert) return;

    const __half* A_e = A_all + static_cast<size_t>(e) * static_cast<size_t>(rank) * static_cast<size_t>(in_dim);
    const __half* B_T_e = B_T_all + static_cast<size_t>(e) * static_cast<size_t>(rank) * static_cast<size_t>(out_dim);

    __shared__ float sh_h[16][32];
    __shared__ float sh_red[4][8];
    __shared__ int sh_xidx[16];
    __shared__ int sh_oidx[16];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool vec4_a = ((in_dim & 3) == 0) && ((reinterpret_cast<uintptr_t>(A_e) & 7u) == 0u);

    for (int m0 = s0; m0 < s1; m0 += 16) {
        const int nm = (s1 - m0) < 16 ? (s1 - m0) : 16;
        if (tid < nm) {
            const int idx = m0 + tid;
            sh_xidx[tid] = X_BY_TOK ? ent_tok[idx] : idx;
            sh_oidx[tid] = (X_BY_TOK || ent_dst == nullptr) ? idx : ent_dst[idx];
        }
        __syncthreads();

        for (int k0 = 0; k0 < rank; k0 += 32) {
            const int nk = (rank - k0) < 32 ? (rank - k0) : 32;

            // Phase A: compute sh_h[0..nm-1][0..nk-1] = scales[k] * dot(x, A_e[k]).
            if (nm * nk <= 8) {
                // Low-rank / small-group decode fast path (e.g. T=1..4, r=1..8): all 256 threads cooperate.
                for (int m = 0; m < nm; ++m) {
                    const float* xm = x_rows + static_cast<size_t>(sh_xidx[m]) * static_cast<size_t>(in_dim);
                    const bool vec4_ok = vec4_a && ((reinterpret_cast<uintptr_t>(xm) & 15u) == 0u);
                    for (int kb = 0; kb < nk; kb += 4) {
                        const int kc = (nk - kb) < 4 ? (nk - kb) : 4;
                        const __half* a0p = A_e + static_cast<size_t>(k0 + kb + 0) * static_cast<size_t>(in_dim);
                        const __half* a1p = kc > 1 ? (A_e + static_cast<size_t>(k0 + kb + 1) * static_cast<size_t>(in_dim)) : a0p;
                        const __half* a2p = kc > 2 ? (A_e + static_cast<size_t>(k0 + kb + 2) * static_cast<size_t>(in_dim)) : a0p;
                        const __half* a3p = kc > 3 ? (A_e + static_cast<size_t>(k0 + kb + 3) * static_cast<size_t>(in_dim)) : a0p;
                        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
                        if (vec4_ok) {
                            const int n4 = in_dim >> 2;
                            const auto* x4 = reinterpret_cast<const float4*>(xm);
                            const auto* h0 = reinterpret_cast<const Half4*>(a0p);
                            const auto* h1 = reinterpret_cast<const Half4*>(a1p);
                            const auto* h2 = reinterpret_cast<const Half4*>(a2p);
                            const auto* h3 = reinterpret_cast<const Half4*>(a3p);
                            for (int i = tid; i < n4; i += 256) {
                                const float4 xv = x4[i];
                                {
                                    const Half4 av = h0[i];
                                    const float2 f01 = __half22float2(av.a);
                                    const float2 f23 = __half22float2(av.b);
                                    r0 = fmaf(xv.x, f01.x, r0);
                                    r0 = fmaf(xv.y, f01.y, r0);
                                    r0 = fmaf(xv.z, f23.x, r0);
                                    r0 = fmaf(xv.w, f23.y, r0);
                                }
                                if (kc > 1) {
                                    const Half4 av = h1[i];
                                    const float2 f01 = __half22float2(av.a);
                                    const float2 f23 = __half22float2(av.b);
                                    r1 = fmaf(xv.x, f01.x, r1);
                                    r1 = fmaf(xv.y, f01.y, r1);
                                    r1 = fmaf(xv.z, f23.x, r1);
                                    r1 = fmaf(xv.w, f23.y, r1);
                                }
                                if (kc > 2) {
                                    const Half4 av = h2[i];
                                    const float2 f01 = __half22float2(av.a);
                                    const float2 f23 = __half22float2(av.b);
                                    r2 = fmaf(xv.x, f01.x, r2);
                                    r2 = fmaf(xv.y, f01.y, r2);
                                    r2 = fmaf(xv.z, f23.x, r2);
                                    r2 = fmaf(xv.w, f23.y, r2);
                                }
                                if (kc > 3) {
                                    const Half4 av = h3[i];
                                    const float2 f01 = __half22float2(av.a);
                                    const float2 f23 = __half22float2(av.b);
                                    r3 = fmaf(xv.x, f01.x, r3);
                                    r3 = fmaf(xv.y, f01.y, r3);
                                    r3 = fmaf(xv.z, f23.x, r3);
                                    r3 = fmaf(xv.w, f23.y, r3);
                                }
                            }
                        } else {
                            for (int i = tid; i < in_dim; i += 256) {
                                const float xv = xm[i];
                                r0 = fmaf(xv, __half2float(a0p[i]), r0);
                                if (kc > 1) r1 = fmaf(xv, __half2float(a1p[i]), r1);
                                if (kc > 2) r2 = fmaf(xv, __half2float(a2p[i]), r2);
                                if (kc > 3) r3 = fmaf(xv, __half2float(a3p[i]), r3);
                            }
                        }
                        r0 = warp_sum_f32(r0);
                        if (kc > 1) r1 = warp_sum_f32(r1);
                        if (kc > 2) r2 = warp_sum_f32(r2);
                        if (kc > 3) r3 = warp_sum_f32(r3);
                        if (lane == 0) {
                            sh_red[0][warp] = r0;
                            if (kc > 1) sh_red[1][warp] = r1;
                            if (kc > 2) sh_red[2][warp] = r2;
                            if (kc > 3) sh_red[3][warp] = r3;
                        }
                        __syncthreads();
                        if (warp == 0 && lane < kc) {
                            const float sum = sh_red[lane][0] + sh_red[lane][1] + sh_red[lane][2] + sh_red[lane][3] +
                                              sh_red[lane][4] + sh_red[lane][5] + sh_red[lane][6] + sh_red[lane][7];
                            sh_h[m][kb + lane] = sum * scales[k0 + kb + lane];
                        }
                        __syncthreads();
                    }
                }
            } else {
                // Warp-parallel over (m_chunk4, kl): reads A_e[k] once per 4 rows, zero inner __syncthreads().
                const int m_chunks = (nm + 3) >> 2;
                const int n_tasks = m_chunks * nk;
                for (int task = warp; task < n_tasks; task += 8) {
                    const int kl = task % nk;
                    const int mb = (task / nk) * 4;
                    const int mc = (nm - mb) < 4 ? (nm - mb) : 4;
                    const __half* ak = A_e + static_cast<size_t>(k0 + kl) * static_cast<size_t>(in_dim);
                    const float sc = scales[k0 + kl];
                    const float* x0 = x_rows + static_cast<size_t>(sh_xidx[mb + 0]) * static_cast<size_t>(in_dim);
                    const float* x1 = mc > 1 ? (x_rows + static_cast<size_t>(sh_xidx[mb + 1]) * static_cast<size_t>(in_dim)) : x0;
                    const float* x2 = mc > 2 ? (x_rows + static_cast<size_t>(sh_xidx[mb + 2]) * static_cast<size_t>(in_dim)) : x0;
                    const float* x3 = mc > 3 ? (x_rows + static_cast<size_t>(sh_xidx[mb + 3]) * static_cast<size_t>(in_dim)) : x0;
                    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
                    for (int i = lane; i < in_dim; i += 32) {
                        const float av = __half2float(ak[i]);
                        r0 = fmaf(x0[i], av, r0);
                        if (mc > 1) r1 = fmaf(x1[i], av, r1);
                        if (mc > 2) r2 = fmaf(x2[i], av, r2);
                        if (mc > 3) r3 = fmaf(x3[i], av, r3);
                    }
                    r0 = warp_sum_f32(r0);
                    if (mc > 1) r1 = warp_sum_f32(r1);
                    if (mc > 2) r2 = warp_sum_f32(r2);
                    if (mc > 3) r3 = warp_sum_f32(r3);
                    if (lane == 0) {
                        sh_h[mb + 0][kl] = r0 * sc;
                        if (mc > 1) sh_h[mb + 1][kl] = r1 * sc;
                        if (mc > 2) sh_h[mb + 2][kl] = r2 * sc;
                        if (mc > 3) sh_h[mb + 3][kl] = r3 * sc;
                    }
                }
                __syncthreads();
            }

            // Phase B: read B_T_e[k0..k0+nk-1, o] once per up to 8 rows and accumulate into out_rows.
            for (int o = tid; o < out_dim; o += 256) {
                for (int mb = 0; mb < nm; mb += 8) {
                    const int mc = (nm - mb) < 8 ? (nm - mb) : 8;
                    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                    float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
                    for (int kl = 0; kl < nk; ++kl) {
                        const float bv = __half2float(B_T_e[static_cast<size_t>(k0 + kl) * static_cast<size_t>(out_dim) + static_cast<size_t>(o)]);
                        c0 = fmaf(sh_h[mb + 0][kl], bv, c0);
                        if (mc > 1) c1 = fmaf(sh_h[mb + 1][kl], bv, c1);
                        if (mc > 2) c2 = fmaf(sh_h[mb + 2][kl], bv, c2);
                        if (mc > 3) c3 = fmaf(sh_h[mb + 3][kl], bv, c3);
                        if (mc > 4) c4 = fmaf(sh_h[mb + 4][kl], bv, c4);
                        if (mc > 5) c5 = fmaf(sh_h[mb + 5][kl], bv, c5);
                        if (mc > 6) c6 = fmaf(sh_h[mb + 6][kl], bv, c6);
                        if (mc > 7) c7 = fmaf(sh_h[mb + 7][kl], bv, c7);
                    }
                    out_rows[static_cast<size_t>(sh_oidx[mb + 0]) * static_cast<size_t>(out_stride) + static_cast<size_t>(o)] += c0;
                    if (mc > 1) out_rows[static_cast<size_t>(sh_oidx[mb + 1]) * static_cast<size_t>(out_stride) + static_cast<size_t>(o)] += c1;
                    if (mc > 2) out_rows[static_cast<size_t>(sh_oidx[mb + 2]) * static_cast<size_t>(out_stride) + static_cast<size_t>(o)] += c2;
                    if (mc > 3) out_rows[static_cast<size_t>(sh_oidx[mb + 3]) * static_cast<size_t>(out_stride) + static_cast<size_t>(o)] += c3;
                    if (mc > 4) out_rows[static_cast<size_t>(sh_oidx[mb + 4]) * static_cast<size_t>(out_stride) + static_cast<size_t>(o)] += c4;
                    if (mc > 5) out_rows[static_cast<size_t>(sh_oidx[mb + 5]) * static_cast<size_t>(out_stride) + static_cast<size_t>(o)] += c5;
                    if (mc > 6) out_rows[static_cast<size_t>(sh_oidx[mb + 6]) * static_cast<size_t>(out_stride) + static_cast<size_t>(o)] += c6;
                    if (mc > 7) out_rows[static_cast<size_t>(sh_oidx[mb + 7]) * static_cast<size_t>(out_stride) + static_cast<size_t>(o)] += c7;
                }
            }
            if (k0 + 32 < rank || m0 + 16 < s1) __syncthreads();
        }
    }
}

// ================================ 4. Dense Prefill Helpers ================================

__global__ void __launch_bounds__(256) lora_scale_h_f16_kernel(
    __half* __restrict__ h, const float* __restrict__ scales, int n_tok, int rank) {
    const size_t i = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    const size_t total = static_cast<size_t>(n_tok) * static_cast<size_t>(rank);
    if (i >= total) return;
    const int k = static_cast<int>(i % static_cast<size_t>(rank));
    h[i] = __float2half_rn(__half2float(h[i]) * scales[k]);
}

// BF16-input Stage 1 for prefill: H_f16[t, k] = f16(scales[k] * dot(bf16(X[t, :]), f16(A[k, :]))).
// Avoids mixed BF16/F16 cuBLAS GemmEx (which is unsupported on cuBLAS/hipBLAS) while folding scales in 1 pass.
__global__ void __launch_bounds__(256) lora_a_bf16_to_f16_kernel(
    const uint16_t* __restrict__ x_bf16, const __half* __restrict__ A, const float* __restrict__ scales,
    __half* __restrict__ out_h, int in_dim, int rank, int ldx) {
    const int k0 = static_cast<int>(blockIdx.x) * 4;
    const int t = static_cast<int>(blockIdx.y);
    const int nk = (rank - k0) < 4 ? (rank - k0) : 4;
    if (nk <= 0) return;

    const uint16_t* xt = x_bf16 + static_cast<size_t>(t) * static_cast<size_t>(ldx);
    const __half* a0p = A + static_cast<size_t>(k0 + 0) * static_cast<size_t>(in_dim);
    const __half* a1p = nk > 1 ? (A + static_cast<size_t>(k0 + 1) * static_cast<size_t>(in_dim)) : a0p;
    const __half* a2p = nk > 2 ? (A + static_cast<size_t>(k0 + 2) * static_cast<size_t>(in_dim)) : a0p;
    const __half* a3p = nk > 3 ? (A + static_cast<size_t>(k0 + 3) * static_cast<size_t>(in_dim)) : a0p;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < in_dim; i += 256) {
        const float xv = f32_from_bf16(xt[i]);
        s0 = fmaf(xv, __half2float(a0p[i]), s0);
        if (nk > 1) s1 = fmaf(xv, __half2float(a1p[i]), s1);
        if (nk > 2) s2 = fmaf(xv, __half2float(a2p[i]), s2);
        if (nk > 3) s3 = fmaf(xv, __half2float(a3p[i]), s3);
    }

    __shared__ float sm[4][8];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    s0 = warp_sum_f32(s0);
    if (nk > 1) s1 = warp_sum_f32(s1);
    if (nk > 2) s2 = warp_sum_f32(s2);
    if (nk > 3) s3 = warp_sum_f32(s3);
    if (lane == 0) {
        sm[0][warp] = s0;
        if (nk > 1) sm[1][warp] = s1;
        if (nk > 2) sm[2][warp] = s2;
        if (nk > 3) sm[3][warp] = s3;
    }
    __syncthreads();

    if (warp == 0 && lane < nk) {
        const float sum = sm[lane][0] + sm[lane][1] + sm[lane][2] + sm[lane][3] +
                          sm[lane][4] + sm[lane][5] + sm[lane][6] + sm[lane][7];
        const int k = k0 + lane;
        out_h[static_cast<size_t>(t) * static_cast<size_t>(rank) + static_cast<size_t>(k)] =
            __float2half_rn(sum * scales[k]);
    }
}

// ================================ 5. Grouped Tiled 3D MoE Prefill LoRA ================================

template <int X_KIND>
__device__ __forceinline__ float read_x_row_elem(const void* x, int row, int ldx, int col) {
    if constexpr (X_KIND == static_cast<int>(LoraXKind::F16)) {
        return __half2float(static_cast<const __half*>(x)[static_cast<size_t>(row) * static_cast<size_t>(ldx) + static_cast<size_t>(col)]);
    } else if constexpr (X_KIND == static_cast<int>(LoraXKind::FusedI8_80B)) {
        const size_t row_bytes = static_cast<size_t>(ldx >> 6) * 80u;
        const uint8_t* blk = static_cast<const uint8_t*>(x) + static_cast<size_t>(row) * row_bytes + static_cast<size_t>(col >> 6) * 80u;
        const int off = col & 63;
        const float sc = reinterpret_cast<const float*>(blk + 64)[off >> 5];
        return static_cast<float>(static_cast<int8_t>(blk[off])) * sc;
    } else if constexpr (X_KIND == 3) {
        // F04: Row-contiguous 16-bit-exact 2-pass IMMA activation row (144 B / 64 elems):
        // [a_hi[ldx] | a_lo[ldx] | a_d[ldx/32] (float) | a_s[ldx/32] (int32)]
        const size_t row_bytes = static_cast<size_t>(ldx >> 6) * 144u;
        const uint8_t* rp = static_cast<const uint8_t*>(x) + static_cast<size_t>(row) * row_bytes;
        const int qh = static_cast<int>(static_cast<int8_t>(rp[col]));
        const int ql = static_cast<int>(static_cast<int8_t>(rp[ldx + col]));
        const float ad = reinterpret_cast<const float*>(rp + 2 * ldx)[col >> 5];
        return (ad * (1.0f / 256.0f)) * static_cast<float>((qh << 8) + ql);
    } else {
        return static_cast<const float*>(x)[static_cast<size_t>(row) * static_cast<size_t>(ldx) + static_cast<size_t>(col)];
    }
}

template <int X_KIND>
__global__ void __launch_bounds__(256) lora_moe_prefill_add_kernel(
    const void* __restrict__ x, const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ row_bounds, int n_groups,
    const __half* __restrict__ A_all, const __half* __restrict__ B_T_all,
    const float* __restrict__ scales, int in_dim, int out_dim, int rank, int n_expert,
    float* __restrict__ y, int ldx, int ldy,
    const int32_t* __restrict__ src_idx, int out_col_stride, int x_row_base, int y_row_base) {
    const int g = static_cast<int>(blockIdx.x);
    if (g >= n_groups) return;
    const int r0 = row_bounds[g];
    const int r1 = row_bounds[g + 1];
    if (r1 <= r0) return;
    const int e = (expert_ids != nullptr) ? expert_ids[g] : g;
    if (e < 0 || e >= n_expert) return;

    const __half* A_e = A_all + static_cast<size_t>(e) * static_cast<size_t>(rank) * static_cast<size_t>(in_dim);
    const __half* B_T_e = B_T_all + static_cast<size_t>(e) * static_cast<size_t>(rank) * static_cast<size_t>(out_dim);

    __shared__ float sh_h[16][32];
    __shared__ int sh_xrow[16];
    __shared__ int sh_yrow[16];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int tile_stride = static_cast<int>(gridDim.y) * 16;
    for (int m0 = r0 + static_cast<int>(blockIdx.y) * 16; m0 < r1; m0 += tile_stride) {
        const int nm = (r1 - m0) < 16 ? (r1 - m0) : 16;
        if (tid < nm) {
            const int r = m0 + tid;
            sh_xrow[tid] = src_idx != nullptr ? src_idx[r] : (r - x_row_base);
            sh_yrow[tid] = r - y_row_base;
        }
        __syncthreads();

        for (int k0 = 0; k0 < rank; k0 += 32) {
            const int nk = (rank - k0) < 32 ? (rank - k0) : 32;

            // Phase A: warp-parallel over (m_chunk4, kl), reading A_e[k] once per 4 rows.
            const int m_chunks = (nm + 3) >> 2;
            const int n_tasks = m_chunks * nk;
            for (int task = warp; task < n_tasks; task += 8) {
                const int kl = task % nk;
                const int mb = (task / nk) * 4;
                const int mc = (nm - mb) < 4 ? (nm - mb) : 4;
                const __half* ak = A_e + static_cast<size_t>(k0 + kl) * static_cast<size_t>(in_dim);
                const float sc = scales[k0 + kl];
                const int xrow0 = sh_xrow[mb + 0];
                const int xrow1 = mc > 1 ? sh_xrow[mb + 1] : xrow0;
                const int xrow2 = mc > 2 ? sh_xrow[mb + 2] : xrow0;
                const int xrow3 = mc > 3 ? sh_xrow[mb + 3] : xrow0;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (int i = lane; i < in_dim; i += 32) {
                    const float av = __half2float(ak[i]);
                    s0 = fmaf(read_x_row_elem<X_KIND>(x, xrow0, ldx, i), av, s0);
                    if (mc > 1) s1 = fmaf(read_x_row_elem<X_KIND>(x, xrow1, ldx, i), av, s1);
                    if (mc > 2) s2 = fmaf(read_x_row_elem<X_KIND>(x, xrow2, ldx, i), av, s2);
                    if (mc > 3) s3 = fmaf(read_x_row_elem<X_KIND>(x, xrow3, ldx, i), av, s3);
                }
                s0 = warp_sum_f32(s0);
                if (mc > 1) s1 = warp_sum_f32(s1);
                if (mc > 2) s2 = warp_sum_f32(s2);
                if (mc > 3) s3 = warp_sum_f32(s3);
                if (lane == 0) {
                    sh_h[mb + 0][kl] = s0 * sc;
                    if (mc > 1) sh_h[mb + 1][kl] = s1 * sc;
                    if (mc > 2) sh_h[mb + 2][kl] = s2 * sc;
                    if (mc > 3) sh_h[mb + 3][kl] = s3 * sc;
                }
            }
            __syncthreads();

            // Phase B: read B_T_e[k, o] once per up to 8 rows and accumulate into y.
            for (int o = tid; o < out_dim; o += 256) {
                const size_t col_off = static_cast<size_t>(o) * static_cast<size_t>(out_col_stride);
                for (int mb = 0; mb < nm; mb += 8) {
                    const int mc = (nm - mb) < 8 ? (nm - mb) : 8;
                    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                    float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
                    for (int kl = 0; kl < nk; ++kl) {
                        const float bv = __half2float(B_T_e[static_cast<size_t>(k0 + kl) * static_cast<size_t>(out_dim) + static_cast<size_t>(o)]);
                        c0 = fmaf(sh_h[mb + 0][kl], bv, c0);
                        if (mc > 1) c1 = fmaf(sh_h[mb + 1][kl], bv, c1);
                        if (mc > 2) c2 = fmaf(sh_h[mb + 2][kl], bv, c2);
                        if (mc > 3) c3 = fmaf(sh_h[mb + 3][kl], bv, c3);
                        if (mc > 4) c4 = fmaf(sh_h[mb + 4][kl], bv, c4);
                        if (mc > 5) c5 = fmaf(sh_h[mb + 5][kl], bv, c5);
                        if (mc > 6) c6 = fmaf(sh_h[mb + 6][kl], bv, c6);
                        if (mc > 7) c7 = fmaf(sh_h[mb + 7][kl], bv, c7);
                    }
                    y[static_cast<size_t>(sh_yrow[mb + 0]) * static_cast<size_t>(ldy) + col_off] += c0;
                    if (mc > 1) y[static_cast<size_t>(sh_yrow[mb + 1]) * static_cast<size_t>(ldy) + col_off] += c1;
                    if (mc > 2) y[static_cast<size_t>(sh_yrow[mb + 2]) * static_cast<size_t>(ldy) + col_off] += c2;
                    if (mc > 3) y[static_cast<size_t>(sh_yrow[mb + 3]) * static_cast<size_t>(ldy) + col_off] += c3;
                    if (mc > 4) y[static_cast<size_t>(sh_yrow[mb + 4]) * static_cast<size_t>(ldy) + col_off] += c4;
                    if (mc > 5) y[static_cast<size_t>(sh_yrow[mb + 5]) * static_cast<size_t>(ldy) + col_off] += c5;
                    if (mc > 6) y[static_cast<size_t>(sh_yrow[mb + 6]) * static_cast<size_t>(ldy) + col_off] += c6;
                    if (mc > 7) y[static_cast<size_t>(sh_yrow[mb + 7]) * static_cast<size_t>(ldy) + col_off] += c7;
                }
            }
            if (k0 + 32 < rank || m0 + tile_stride < r1) __syncthreads();
        }
    }
}

inline void check_cuda_launch(const char* what) {
    const cudaError_t e = cudaPeekAtLastError();
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

inline void check_blas(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(what) + ": blas status " + std::to_string(static_cast<int>(st)));
    }
}

}  // namespace

void lora_add_f32(const float* x, const slender::core::LoraTensor& lt, float* y, int n_tok,
                  float* scratch_h, int ldx, int ldy, void* stream) {
    if (n_tok <= 0 || lt.rank <= 0 || lt.in_dim <= 0 || lt.out_dim <= 0 ||
        !lt.d_a || !lt.d_b_t || !lt.d_scales || !x || !y || !scratch_h) {
        return;
    }
    const int sx = ldx > 0 ? ldx : lt.in_dim;
    const int sy = ldy > 0 ? ldy : lt.out_dim;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);

    const dim3 grid_a(static_cast<unsigned>((lt.rank + 3) / 4), static_cast<unsigned>(n_tok));
    lora_a_f32_kernel<<<grid_a, 256, 0, cs>>>(
        x, static_cast<const __half*>(lt.d_a), lt.d_scales, scratch_h, lt.in_dim, lt.rank, sx);
    check_cuda_launch("lora_add_f32 (stage A)");

    const dim3 grid_b(static_cast<unsigned>((lt.out_dim + 511) / 512), static_cast<unsigned>(n_tok));
    lora_b_add_f32_kernel<<<grid_b, 256, 0, cs>>>(
        scratch_h, static_cast<const __half*>(lt.d_b_t), y, lt.out_dim, lt.rank, sy);
    check_cuda_launch("lora_add_f32 (stage B)");
}

void lora_embd_add_f32(const int32_t* tok, const slender::core::LoraTensor& lt, float* emb, int n_tok,
                       void* stream, int ld_emb) {
    if (n_tok <= 0 || lt.rank <= 0 || lt.in_dim <= 0 || lt.out_dim <= 0 ||
        !lt.d_a || !lt.d_b_t || !lt.d_scales || !tok || !emb) {
        return;
    }
    const int lde = ld_emb > 0 ? ld_emb : lt.out_dim;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);

    const dim3 grid(static_cast<unsigned>((lt.out_dim + 511) / 512), static_cast<unsigned>(n_tok));
    lora_embd_add_f32_kernel<<<grid, 256, 0, cs>>>(
        tok, static_cast<const __half*>(lt.d_a), static_cast<const __half*>(lt.d_b_t),
        lt.d_scales, emb, lt.in_dim, lt.out_dim, lt.rank, lde);
    check_cuda_launch("lora_embd_add_f32");
}

void lora_moe_grouped_add(const float* x_rows, bool x_by_tok, const int32_t* ent_tok, const int32_t* ent_dst,
                          const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_ids,
                          int cap_groups, const slender::core::LoraMoeTensor& lt, float* out_rows,
                          int out_stride, void* stream) {
    if (cap_groups <= 0 || lt.rank <= 0 || lt.in_dim <= 0 || lt.out_dim <= 0 || lt.n_expert <= 0 ||
        !lt.d_a || !lt.d_b_t || !lt.d_scales || !x_rows || !grp_start || !n_groups || !ent_ids || !out_rows) {
        return;
    }
    const int stride = out_stride > 0 ? out_stride : lt.out_dim;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);

    if (x_by_tok) {
        lora_moe_grouped_add_kernel<true><<<static_cast<unsigned>(cap_groups), 256, 0, cs>>>(
            x_rows, ent_tok, ent_dst, grp_start, n_groups, ent_ids,
            static_cast<const __half*>(lt.d_a), static_cast<const __half*>(lt.d_b_t), lt.d_scales,
            lt.in_dim, lt.out_dim, lt.rank, lt.n_expert, out_rows, stride);
    } else {
        lora_moe_grouped_add_kernel<false><<<static_cast<unsigned>(cap_groups), 256, 0, cs>>>(
            x_rows, ent_tok, ent_dst, grp_start, n_groups, ent_ids,
            static_cast<const __half*>(lt.d_a), static_cast<const __half*>(lt.d_b_t), lt.d_scales,
            lt.in_dim, lt.out_dim, lt.rank, lt.n_expert, out_rows, stride);
    }
    check_cuda_launch("lora_moe_grouped_add");
}

void lora_prefill_add_f16(const void* x_f16, const slender::core::LoraTensor& lt, float* y, int n_tok,
                          void* pf_h, int ldx, int ldy, void* blas, void* stream) {
    if (n_tok <= 0 || lt.rank <= 0 || lt.in_dim <= 0 || lt.out_dim <= 0 ||
        !lt.d_a || !lt.d_b_t || !lt.d_scales || !x_f16 || !y || !pf_h || !blas) {
        return;
    }
    const int sx = ldx > 0 ? ldx : lt.in_dim;
    const int sy = ldy > 0 ? ldy : lt.out_dim;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cublasHandle_t h = static_cast<cublasHandle_t>(blas);
    check_blas(cublasSetStream(h, cs), "lora_prefill_add_f16 setStream");

    // Stage 1: H_f16 [T, rank] = X_f16 [T, in_dim] @ A^T [in_dim, rank]
    // Col-major: H^T [rank, T] = A_cm^T [rank, in_dim] @ X_cm [in_dim, T]
    const float one = 1.0f;
    const float zero = 0.0f;
    check_blas(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N,
                            lt.rank, n_tok, lt.in_dim,
                            &one,
                            lt.d_a, CUDA_R_16F, lt.in_dim,
                            x_f16, CUDA_R_16F, sx,
                            &zero,
                            pf_h, CUDA_R_16F, lt.rank,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
               "lora_prefill_add_f16 stage1");

    float alpha_b = lt.single_scale;
    if (!lt.uniform_scale) {
        const size_t total = static_cast<size_t>(n_tok) * static_cast<size_t>(lt.rank);
        const unsigned grid = static_cast<unsigned>((total + 255u) / 256u);
        lora_scale_h_f16_kernel<<<grid, 256, 0, cs>>>(
            static_cast<__half*>(pf_h), lt.d_scales, n_tok, lt.rank);
        check_cuda_launch("lora_prefill_add_f16 scale");
        alpha_b = 1.0f;
    }

    // Stage 2: Y_f32 [T, out_dim] += alpha_b * (H_f16 [T, rank] @ B_T [rank, out_dim])
    // Col-major: Y^T [out_dim, T] += alpha_b * (B_T_cm [out_dim, rank] @ H_cm [rank, T])
    check_blas(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N,
                            lt.out_dim, n_tok, lt.rank,
                            &alpha_b,
                            lt.d_b_t, CUDA_R_16F, lt.out_dim,
                            pf_h, CUDA_R_16F, lt.rank,
                            &one,
                            y, CUDA_R_32F, sy,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
               "lora_prefill_add_f16 stage2");
}

void lora_prefill_add_bf16(const void* x_bf16, const slender::core::LoraTensor& lt, float* y, int n_tok,
                           void* pf_h, int ldx, int ldy, void* blas, void* stream) {
    if (n_tok <= 0 || lt.rank <= 0 || lt.in_dim <= 0 || lt.out_dim <= 0 ||
        !lt.d_a || !lt.d_b_t || !lt.d_scales || !x_bf16 || !y || !pf_h || !blas) {
        return;
    }
    const int sx = ldx > 0 ? ldx : lt.in_dim;
    const int sy = ldy > 0 ? ldy : lt.out_dim;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cublasHandle_t h = static_cast<cublasHandle_t>(blas);
    check_blas(cublasSetStream(h, cs), "lora_prefill_add_bf16 setStream");

    // Stage 1: BF16 X @ F16 A^T * scales -> F16 H (avoids unsupported mixed BF16/F16 GemmEx).
    const dim3 grid_a(static_cast<unsigned>((lt.rank + 3) / 4), static_cast<unsigned>(n_tok));
    lora_a_bf16_to_f16_kernel<<<grid_a, 256, 0, cs>>>(
        static_cast<const uint16_t*>(x_bf16), static_cast<const __half*>(lt.d_a), lt.d_scales,
        static_cast<__half*>(pf_h), lt.in_dim, lt.rank, sx);
    check_cuda_launch("lora_prefill_add_bf16 stage1");

    // Stage 2: Y_f32 += H_f16 @ B_T_f16 via cuBLAS/hipBLAS (F16 x F16 -> F32).
    const float one = 1.0f;
    check_blas(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N,
                            lt.out_dim, n_tok, lt.rank,
                            &one,
                            lt.d_b_t, CUDA_R_16F, lt.out_dim,
                            pf_h, CUDA_R_16F, lt.rank,
                            &one,
                            y, CUDA_R_32F, sy,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
               "lora_prefill_add_bf16 stage2");
}

void lora_moe_prefill_add_kind(const void* x, LoraXKind x_kind, const int32_t* expert_ids, const int32_t* row_bounds,
                               int n_groups, const slender::core::LoraMoeTensor& lt, float* y, int ldx, int ldy,
                               void* stream, const int32_t* src_idx, int out_col_stride,
                               int x_row_base, int y_row_base) {
    if (n_groups <= 0 || lt.rank <= 0 || lt.in_dim <= 0 || lt.out_dim <= 0 || lt.n_expert <= 0 ||
        !lt.d_a || !lt.d_b_t || !lt.d_scales || !x || !row_bounds || !y) {
        return;
    }
    const int sx = ldx > 0 ? ldx : lt.in_dim;
    const int sy = ldy > 0 ? ldy : lt.out_dim;
    const int col_st = out_col_stride > 0 ? out_col_stride : 1;
    const unsigned gy = (n_groups < 64) ? 4u : 1u;
    const dim3 grid(static_cast<unsigned>(n_groups), gy);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);

    if (x_kind == LoraXKind::F16) {
        lora_moe_prefill_add_kernel<static_cast<int>(LoraXKind::F16)><<<grid, 256, 0, cs>>>(
            x, expert_ids, row_bounds, n_groups,
            static_cast<const __half*>(lt.d_a), static_cast<const __half*>(lt.d_b_t), lt.d_scales,
            lt.in_dim, lt.out_dim, lt.rank, lt.n_expert,
            y, sx, sy, src_idx, col_st, x_row_base, y_row_base);
    } else if (x_kind == LoraXKind::FusedI8_80B) {
        lora_moe_prefill_add_kernel<static_cast<int>(LoraXKind::FusedI8_80B)><<<grid, 256, 0, cs>>>(
            x, expert_ids, row_bounds, n_groups,
            static_cast<const __half*>(lt.d_a), static_cast<const __half*>(lt.d_b_t), lt.d_scales,
            lt.in_dim, lt.out_dim, lt.rank, lt.n_expert,
            y, sx, sy, src_idx, col_st, x_row_base, y_row_base);
    } else {
        lora_moe_prefill_add_kernel<static_cast<int>(LoraXKind::F32)><<<grid, 256, 0, cs>>>(
            x, expert_ids, row_bounds, n_groups,
            static_cast<const __half*>(lt.d_a), static_cast<const __half*>(lt.d_b_t), lt.d_scales,
            lt.in_dim, lt.out_dim, lt.rank, lt.n_expert,
            y, sx, sy, src_idx, col_st, x_row_base, y_row_base);
    }
    check_cuda_launch("lora_moe_prefill_add");
}

void lora_moe_prefill_add(const void* x, bool x_is_f16, const int32_t* expert_ids, const int32_t* row_bounds,
                          int n_groups, const slender::core::LoraMoeTensor& lt, float* y, int ldx, int ldy,
                          void* stream, const int32_t* src_idx, int out_col_stride,
                          int x_row_base, int y_row_base) {
    lora_moe_prefill_add_kind(x, x_is_f16 ? LoraXKind::F16 : LoraXKind::F32, expert_ids, row_bounds,
                              n_groups, lt, y, ldx, ldy, stream, src_idx, out_col_stride, x_row_base, y_row_base);
}

void lora_moe_prefill_add_imma2(const void* x_imma2, bool /*per32_scale*/, const int32_t* expert_ids,
                                const int32_t* row_bounds, int n_groups, const slender::core::LoraMoeTensor& lt,
                                float* y, int ldx, int ldy, void* stream, const int32_t* src_idx,
                                int out_col_stride, int x_row_base, int y_row_base) {
    if (n_groups <= 0 || lt.rank <= 0 || lt.in_dim <= 0 || lt.out_dim <= 0 || lt.n_expert <= 0 ||
        !lt.d_a || !lt.d_b_t || !lt.d_scales || !x_imma2 || !row_bounds || !y) {
        return;
    }
    const int sx = ldx > 0 ? ldx : lt.in_dim;
    const int sy = ldy > 0 ? ldy : lt.out_dim;
    const int col_st = out_col_stride > 0 ? out_col_stride : 1;
    const unsigned gy = (n_groups < 64) ? 4u : 1u;
    const dim3 grid(static_cast<unsigned>(n_groups), gy);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    lora_moe_prefill_add_kernel<3><<<grid, 256, 0, cs>>>(
        x_imma2, expert_ids, row_bounds, n_groups,
        static_cast<const __half*>(lt.d_a), static_cast<const __half*>(lt.d_b_t), lt.d_scales,
        lt.in_dim, lt.out_dim, lt.rank, lt.n_expert,
        y, sx, sy, src_idx, col_st, x_row_base, y_row_base);
    check_cuda_launch("lora_moe_prefill_add_imma2");
}

}  // namespace slender::kernels
