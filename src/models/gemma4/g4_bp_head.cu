// src/models/gemma4/g4_bp_head.cu - 0-ULP exact FP32-activation 4+2+2 bit-plane target LM head for Gemma 4.
// Compiled with --use_fast_math (matching g4_fast.cu) so Stage-2 and full-logits FP32 FMA + softcap are 0-ULP
// bit-identical to k_fp32_gemv_q8_0 + k_softcap_argmax_stage1.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "g4_bp_head.hpp"
#include "g4_fast.hpp"

namespace slender::models::gemma4::gpu {

#define BPCK(x)                                                                                                      \
    do {                                                                                                             \
        cudaError_t e_ = (x);                                                                                        \
        if (e_ != cudaSuccess) {                                                                                     \
            std::fprintf(stderr, "g4_bp_head: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__,        \
                         __LINE__);                                                                                  \
            std::exit(1);                                                                                            \
        }                                                                                                            \
    } while (0)

namespace {

constexpr int kMaxNb = 128;   // Gemma 4 N=2816 -> NB=88 <= 128

struct alignas(64) BpHdr {
    uint32_t best_lb4_u[kBpMaxCols];
    uint32_t n_surv[kBpMaxCols];
    uint32_t overflow[kBpMaxCols];
    uint32_t nonfinite[kBpMaxCols];
    unsigned long long total_scored;
    unsigned long long total_surv;
    float x_norm[kBpMaxCols];
};

__device__ __forceinline__ float bp_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ bool bp_isfinite(float f) {
    return (__float_as_uint(f) & 0x7f800000u) != 0x7f800000u;
}

__device__ __forceinline__ uint32_t bp_float_to_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float bp_u32_to_float(uint32_t u) {
    u = (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint64_t bp_tk_key(float v, int i) {
    if (!(v == v)) v = -INFINITY;
    if (v == 0.0f) v = 0.0f;
    uint32_t u = __float_as_uint(v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((uint64_t) (~u) << 32) | (uint32_t) i;
}

__device__ __forceinline__ uint16_t pack_hi4_4(const int8_t* qs, int k0) {
    const uint16_t h0 = (uint16_t) ((qs[k0 + 0] >> 4) & 0xF);
    const uint16_t h1 = (uint16_t) ((qs[k0 + 1] >> 4) & 0xF);
    const uint16_t h2 = (uint16_t) ((qs[k0 + 2] >> 4) & 0xF);
    const uint16_t h3 = (uint16_t) ((qs[k0 + 3] >> 4) & 0xF);
    return (uint16_t) (h0 | (h1 << 4) | (h2 << 8) | (h3 << 12));
}

__device__ __forceinline__ uint8_t pack_mid2_4(const int8_t* qs, int k0) {
    const uint8_t m0 = (uint8_t) ((qs[k0 + 0] >> 2) & 0x3);
    const uint8_t m1 = (uint8_t) ((qs[k0 + 1] >> 2) & 0x3);
    const uint8_t m2 = (uint8_t) ((qs[k0 + 2] >> 2) & 0x3);
    const uint8_t m3 = (uint8_t) ((qs[k0 + 3] >> 2) & 0x3);
    return (uint8_t) (m0 | (m1 << 2) | (m2 << 4) | (m3 << 6));
}

__device__ __forceinline__ uint8_t pack_lo2_4(const int8_t* qs, int k0) {
    const uint8_t l0 = (uint8_t) (qs[k0 + 0] & 0x3);
    const uint8_t l1 = (uint8_t) (qs[k0 + 1] & 0x3);
    const uint8_t l2 = (uint8_t) (qs[k0 + 2] & 0x3);
    const uint8_t l3 = (uint8_t) (qs[k0 + 3] & 0x3);
    return (uint8_t) (l0 | (l1 << 2) | (l2 << 4) | (l3 << 6));
}

// Recombine 1 exact signed int8 weight from (hi4 nibble, mid2, lo2) at sub-lane j in 0..3.
__device__ __forceinline__ int8_t recombine_q8(uint16_t hi, uint8_t mid, uint8_t lo, int j) {
    const uint32_t h = ((uint32_t) (hi >> (4 * j)) & 0xFu) << 4;
    const uint32_t m = ((uint32_t) (mid >> (2 * j)) & 0x3u) << 2;
    const uint32_t l = (uint32_t) (lo >> (2 * j)) & 0x3u;
    return (int8_t) (uint8_t) (h | m | l);
}

// Exact 0-ULP FP32 dot product of 1 row from 6+2 contiguous planes (Plane 0: 26 B/blk [d|hi4|mid2], Plane 1: 8 B/blk lo2),
// matching k_fp32_gemv_q8_0 FMA & warp-sum order bit-for-bit!
template <bool StreamLoad>
__device__ __forceinline__ float exact_row_dot_bp422(const uint8_t* __restrict__ base, int n_in, int n_out,
                                                     const float* __restrict__ x, int row, int lane) {
    const int nb = n_in >> 5;
    const size_t total_blk = (size_t) n_out * (size_t) nb;
    const uint8_t* p0_row = base + (size_t) row * (size_t) nb * 26u;
    const uint8_t* lo2_all = base + total_blk * 26u;

    const size_t r_blk0 = (size_t) row * (size_t) nb;
    const int sub = lane & 7;
    const int blk0 = lane >> 3;
    float acc = 0.0f;
    for (int b = blk0; b < nb; b += 4) {
        const float4 xv = reinterpret_cast<const float4*>(x + b * 32)[sub];
        const uint8_t* bp0 = p0_row + (size_t) b * 26u;
        const size_t rbs = (r_blk0 + (size_t) b) * 8u + (size_t) sub;
        const uint16_t d_u16 = StreamLoad ? __ldcs(reinterpret_cast<const uint16_t*>(bp0))
                                          : *reinterpret_cast<const uint16_t*>(bp0);
        const uint16_t hi = StreamLoad ? __ldcs(reinterpret_cast<const uint16_t*>(bp0 + 2 + sub * 2))
                                       : *reinterpret_cast<const uint16_t*>(bp0 + 2 + sub * 2);
        const uint8_t mid = StreamLoad ? __ldcs(bp0 + 18 + sub) : bp0[18 + sub];
        const uint8_t lo = StreamLoad ? __ldcs(lo2_all + rbs) : lo2_all[rbs];
        const float d = __half2float(__ushort_as_half(d_u16));
        float dot4 = (float) recombine_q8(hi, mid, lo, 0) * xv.x;
        dot4 = fmaf((float) recombine_q8(hi, mid, lo, 1), xv.y, dot4);
        dot4 = fmaf((float) recombine_q8(hi, mid, lo, 2), xv.z, dot4);
        dot4 = fmaf((float) recombine_q8(hi, mid, lo, 3), xv.w, dot4);
        acc = fmaf(d, dot4, acc);
    }
    return bp_warp_sum(acc);
}

// ---- Pack Kernel: Q8_0 chunk -> 6+2 contiguous planes (26 B/blk Plane 0 + 8 B/blk Plane 1 = 34 B/blk) + FP16(ru) rho2 ----

__global__ void __launch_bounds__(128) k_bp422_pack_chunk(
    const uint8_t* __restrict__ src_chunk, uint8_t* __restrict__ dst_base, uint16_t* __restrict__ d_rho2,
    int n_in, int n_out, int row_start, int n_chunk_rows) {
    const int lane = (int) threadIdx.x;
    const int local_row = (int) blockIdx.x * 4 + (int) threadIdx.y;
    if (local_row >= n_chunk_rows) return;
    const int row = row_start + local_row;
    if (row >= n_out) return;

    const int nb = n_in >> 5;
    const size_t total_blk = (size_t) n_out * (size_t) nb;
    uint8_t* p0_row = dst_base + (size_t) row * (size_t) nb * 26u;
    uint8_t* lo2_all = dst_base + total_blk * 26u;

    const uint8_t* src_row = src_chunk + (size_t) local_row * (size_t) nb * 34u;
    const size_t r_blk0 = (size_t) row * (size_t) nb;
    const int sub = lane & 7;
    const int blk0 = lane >> 3;

    double err2_sq = 0.0;
    for (int b = blk0; b < nb; b += 4) {
        const uint8_t* bp = src_row + (size_t) b * 34u;
        const uint16_t d_u16 = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
        uint8_t* dst0 = p0_row + (size_t) b * 26u;
        const size_t rbs = (r_blk0 + (size_t) b) * 8u + (size_t) sub;

        if (sub == 0) *reinterpret_cast<uint16_t*>(dst0) = d_u16;
        *reinterpret_cast<uint16_t*>(dst0 + 2 + sub * 2) = pack_hi4_4(qs, sub * 4);
        dst0[18 + sub] = pack_mid2_4(qs, sub * 4);
        lo2_all[rbs] = pack_lo2_4(qs, sub * 4);

        const double df = (double) __half2float(__ushort_as_half(d_u16));
        int s2 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = (int) qs[sub * 4 + j];
            const int r2 = 2 * (q & 3) - 3;   // 2 * ((q & 3) - 1.5) in {-3, -1, +1, +3}
            s2 += r2 * r2;
        }
        err2_sq += 0.25 * df * df * (double) s2;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) err2_sq += __shfl_xor_sync(0xffffffffu, err2_sq, off);
    if (lane == 0) {
        const float r = (float) (sqrt(err2_sq) * (1.0 + 1e-6));
        d_rho2[row] = __half_as_ushort(__float2half_ru(r));
    }
}

// ---- Stage 0: Per-step FP32 Prep Kernel (<3 us, CUDA-Graph safe) ----

__global__ void __launch_bounds__(128) k_bp422_prep(const float* __restrict__ x, int n_in, int T,
                                                    BpHdr* __restrict__ hdr) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = n_in >> 5;

    if (tid == 0) {
        hdr->best_lb4_u[t] = bp_float_to_u32(-INFINITY);
        hdr->n_surv[t] = 0u;
        hdr->overflow[t] = 0u;
        hdr->nonfinite[t] = 0u;
    }

    const float* xt = x + (size_t) t * (size_t) n_in;
    double sq = 0.0;
    for (int b = tid; b < nb; b += 128) {
        const float* xb = xt + b * 32;
        double bsq = 0.0;
        bool bad = false;
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float v = xb[k];
            if (!bp_isfinite(v)) bad = true;
            bsq += (double) v * (double) v;
        }
        if (bad) atomicOr(&hdr->nonfinite[t], 1u);
        sq += bsq;
    }
    __shared__ double s_red[4];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        double v = lane < 4 ? s_red[lane] : 0.0;
#pragma unroll
        for (int off = 2; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) hdr->x_norm[t] = (float) sqrt(v);
    }
}

// ---- Stage 1: Single-Stream Contiguous Plane 0 FP32 6-bit Screen (`572 MiB` vs `748 MiB`, -23.5% HBM!) ----
// Plane 0 stores [d(2B) | hi4(16B) | mid2(8B)] contiguously per 32-elem block (26 B/blk).
// Uses biased unsigned 6-bit `u6 = ((hi ^ 0x8888) << 2) | mid2 in [0..63]` with exact midpoint
// `q_approx = 4 * (u6 - 31.625f)` hoisted via `fmaf(d4, u6, -31.625f * d4)` — ZERO x_sum array, ZERO inner-loop
// shared memory, ZERO barriers before epilogue, exact Cauchy-Schwarz `rho2 * ||x||_2` bound!

template <int NT>
__global__ void __launch_bounds__(256) k_bp422_screen4(
    const uint8_t* __restrict__ base, const uint16_t* __restrict__ d_rho2,
    const float* __restrict__ x, int n_in, int n_out,
    BpHdr* __restrict__ hdr, half2* __restrict__ bounds) {
    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int tid = warp * 32 + lane;
    const int row = (int) blockIdx.x * 8 + warp;
    const int nb = n_in >> 5;

    float lb_out[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) lb_out[t] = -INFINITY;

    if (row < n_out) {
        const uint8_t* p0_row = base + (size_t) row * (size_t) nb * 26u;
        const int sub = lane & 7;
        const int blk0 = lane >> 3;

        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

        for (int b = blk0; b < nb; b += 4) {
            const uint8_t* bp0 = p0_row + (size_t) b * 26u;
            const float d4 = 4.0f * __half2float(__ushort_as_half(__ldcs(reinterpret_cast<const uint16_t*>(bp0))));
            const float dm = -31.625f * d4;
            const uint32_t hi = (uint32_t) __ldcs(reinterpret_cast<const uint16_t*>(bp0 + 2 + sub * 2)) ^ 0x8888u;
            const uint32_t mid = (uint32_t) __ldcs(bp0 + 18 + sub);
            const float w0 = fmaf(d4, (float) (((hi & 0xFu) << 2) | (mid & 3u)), dm);
            const float w1 = fmaf(d4, (float) ((((hi >> 4) & 0xFu) << 2) | ((mid >> 2) & 3u)), dm);
            const float w2 = fmaf(d4, (float) ((((hi >> 8) & 0xFu) << 2) | ((mid >> 4) & 3u)), dm);
            const float w3 = fmaf(d4, (float) ((((hi >> 12) & 0xFu) << 2) | ((mid >> 6) & 3u)), dm);

#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4 xv = __ldg(reinterpret_cast<const float4*>(x + (size_t) t * (size_t) n_in + b * 32) + sub);
                acc[t] = fmaf(w0, xv.x, acc[t]);
                acc[t] = fmaf(w1, xv.y, acc[t]);
                acc[t] = fmaf(w2, xv.z, acc[t]);
                acc[t] = fmaf(w3, xv.w, acc[t]);
            }
        }

        const float rho2 = __half2float(__ushort_as_half(__ldcs(d_rho2 + row)));
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float ap = bp_warp_sum(acc[t]);
            if (lane == 0) {
                const float cs = rho2 * __ldg(hdr->x_norm + t);
                const float m = fmaf(cs, 1.003f, 1e-4f);
                const bool fin = bp_isfinite(ap) && bp_isfinite(m);
                if (!fin) atomicOr(&hdr->nonfinite[t], 1u);
                const float lb = fin ? (ap - m) : -INFINITY;
                const float ub = fin ? (ap + m) : INFINITY;
                bounds[(size_t) t * (size_t) n_out + (size_t) row] =
                    __halves2half2(__float2half_rd(lb), __float2half_ru(ub));
                lb_out[t] = lb;
            }
        }
    }

    __shared__ float s_wlb[NT][8];
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) s_wlb[t][warp] = lb_out[t];
    }
    __syncthreads();
    if (tid < NT) {
        const float b0 = fmaxf(fmaxf(s_wlb[tid][0], s_wlb[tid][1]), fmaxf(s_wlb[tid][2], s_wlb[tid][3]));
        const float b1 = fmaxf(fmaxf(s_wlb[tid][4], s_wlb[tid][5]), fmaxf(s_wlb[tid][6], s_wlb[tid][7]));
        const float b_lb = fmaxf(b0, b1);
        if (bp_isfinite(b_lb)) {
            const uint32_t u_lo = bp_float_to_u32(b_lb);
            if (u_lo > *reinterpret_cast<volatile uint32_t*>(hdr->best_lb4_u + tid)) {
                atomicMax(hdr->best_lb4_u + tid, u_lo);
            }
        }
    }
}

// ---- Stage 2a: Collect Surviving Rows from L2-resident `bounds` (`< 15 us`) ----

__global__ void __launch_bounds__(256) k_bp422_collect_surv(
    const half2* __restrict__ bounds, int n_out, BpHdr* __restrict__ hdr, int32_t* __restrict__ surv_ids) {
    const int t = (int) blockIdx.y;
    const bool bad = hdr->nonfinite[t] != 0u;
    const float thr = bad ? -INFINITY : bp_u32_to_float(hdr->best_lb4_u[t]);
    const half2* brow = bounds + (size_t) t * (size_t) n_out;
    int32_t* sdst = surv_ids + (size_t) t * (size_t) kBpMaxSurv;

    const int stride = (int) gridDim.x * 256;
    for (int r = (int) blockIdx.x * 256 + (int) threadIdx.x; r < n_out; r += stride) {
        const float ub = __high2float(brow[r]);
        if (!(ub < thr)) {
            const uint32_t pos = atomicAdd(&hdr->n_surv[t], 1u);
            if (pos < (uint32_t) kBpMaxSurv) {
                sdst[pos] = r;
            } else {
                atomicOr(&hdr->overflow[t], 1u);
            }
        }
    }
}

// ---- Stage 2b: Exact 8-bit FP32 Dot Product + Softcap + Argmax on Surviving Rows ONLY (0-ULP!) ----

__global__ void __launch_bounds__(128) k_bp422_exact_argmax(
    const uint8_t* __restrict__ base, const float* __restrict__ x, int n_in, int n_out, float cap,
    BpHdr* __restrict__ hdr, const int32_t* __restrict__ surv_ids,
    float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int t = (int) blockIdx.y;
    const int warp_global = (int) blockIdx.x * 4 + warp;
    const int grid_warps = (int) gridDim.x * 4;

    const bool ovf = (hdr->overflow[t] != 0u) || (hdr->nonfinite[t] != 0u);
    const uint32_t n_s = hdr->n_surv[t];
    if (blockIdx.x == 0 && warp == 0 && lane == 0) {
        atomicAdd(&hdr->total_scored, (unsigned long long) n_out);
        atomicAdd(&hdr->total_surv, (unsigned long long) (ovf ? (uint32_t) n_out : n_s));
    }

    const float* xt = x + (size_t) t * (size_t) n_in;
    const int32_t* srow = surv_ids + (size_t) t * (size_t) kBpMaxSurv;
    const bool do_cap = cap > 0.0f;

    float bv = -INFINITY;
    int32_t bi = n_out;

    if (!ovf) {
        for (uint32_t i = (uint32_t) warp_global; i < n_s; i += (uint32_t) grid_warps) {
            const int row = srow[i];
            float v = exact_row_dot_bp422<false>(base, n_in, n_out, xt, row, lane);
            if (lane == 0) {
                if (do_cap) v = cap * tanhf(v / cap);
                if (v > bv || (v == bv && row < bi)) {
                    bv = v;
                    bi = row;
                }
            }
        }
    } else {
        for (int row = warp_global; row < n_out; row += grid_warps) {
            float v = exact_row_dot_bp422<true>(base, n_in, n_out, xt, row, lane);
            if (lane == 0) {
                if (do_cap) v = cap * tanhf(v / cap);
                if (v > bv || (v == bv && row < bi)) {
                    bv = v;
                    bi = row;
                }
            }
        }
    }

    __shared__ float sh_v[4];
    __shared__ int32_t sh_i[4];
    if (lane == 0) {
        sh_v[warp] = bv;
        sh_i[warp] = bi;
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        float rv = sh_v[0];
        int32_t ri = sh_i[0];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (sh_v[w] > rv || (sh_v[w] == rv && sh_i[w] < ri)) {
                rv = sh_v[w];
                ri = sh_i[w];
            }
        }
        const size_t dst = (size_t) t * 256u + (size_t) blockIdx.x;
        blk_val[dst] = rv;
        blk_idx[dst] = ri;
    }
}

__global__ void __launch_bounds__(256) k_bp422_argmax_stage2(
    const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx, int32_t* __restrict__ out_argmax) {
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tok = (int) blockIdx.x;
    const size_t base = (size_t) tok * 256u;
    float bv = blk_val[base + (size_t) tid];
    int32_t bi = blk_idx[base + (size_t) tid];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    if (lane == 0) {
        sh_v[warp] = bv;
        sh_i[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        float rv = lane < 8 ? sh_v[lane] : -INFINITY;
        int32_t ri = lane < 8 ? sh_i[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, rv, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, ri, o);
            if (ov > rv || (ov == rv && oi < ri)) {
                rv = ov;
                ri = oi;
            }
        }
        if (lane == 0) out_argmax[tok] = ri;
    }
}

// ---- Exact Top-K over 4+2+2 Bit-Plane Bounds (`k <= 512`, 0-ULP!) ----

__global__ void __launch_bounds__(1024) k_bp422_topk_chunk(
    const half2* __restrict__ bounds, const uint64_t* __restrict__ kin,
    int n, int K, uint64_t* __restrict__ kout) {
    __shared__ uint64_t s[kTopKChunk];
    const int base = (int) blockIdx.x * kTopKChunk;
    for (int i = (int) threadIdx.x; i < kTopKChunk; i += (int) blockDim.x) {
        const int gi = base + i;
        s[i] = gi < n ? (bounds ? bp_tk_key(__low2float(bounds[gi]), gi) : kin[gi]) : ~0ull;
    }
    __syncthreads();
    for (int k = 2; k <= kTopKChunk; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = (int) threadIdx.x; i < kTopKChunk; i += (int) blockDim.x) {
                const int l = i ^ j;
                if (l > i) {
                    const uint64_t a = s[i], b = s[l];
                    if ((a > b) == ((i & k) == 0)) {
                        s[i] = b;
                        s[l] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (int i = (int) threadIdx.x; i < K; i += (int) blockDim.x) {
        kout[(size_t) blockIdx.x * (size_t) K + (size_t) i] = s[i];
    }
}

__global__ void __launch_bounds__(1) k_bp422_extract_tau_k(
    const uint64_t* __restrict__ topk_lb, int k, float* __restrict__ d_tau_k, BpHdr* __restrict__ hdr) {
    const uint64_t key = topk_lb[k - 1];
    uint32_t o = ~(uint32_t) (key >> 32);
    o = (o & 0x80000000u) ? (o & 0x7fffffffu) : ~o;
    *d_tau_k = __uint_as_float(o);
    hdr->n_surv[0] = 0u;
    hdr->overflow[0] = 0u;
}

__global__ void __launch_bounds__(256) k_bp422_collect_surv_topk(
    const half2* __restrict__ bounds, int n_out, const float* __restrict__ d_tau_k,
    BpHdr* __restrict__ hdr, int32_t* __restrict__ surv_ids) {
    const float thr = *d_tau_k;
    const int stride = (int) gridDim.x * 256;
    for (int r = (int) blockIdx.x * 256 + (int) threadIdx.x; r < n_out; r += stride) {
        const float ub = __high2float(bounds[r]);
        if (!(ub < thr)) {
            const uint32_t pos = atomicAdd(&hdr->n_surv[0], 1u);
            if (pos < (uint32_t) kBpMaxSurv) {
                surv_ids[pos] = r;
            } else {
                atomicOr(&hdr->overflow[0], 1u);
            }
        }
    }
}

// Compute exact 8-bit FP32 logits (+ softcap) for surviving rows and write packed uint64 keys into `out_keys`.
__global__ void __launch_bounds__(128) k_bp422_exact_topk_keys(
    const uint8_t* __restrict__ base, const float* __restrict__ x_row, int n_in, int n_out, float cap,
    uint32_t n_s, uint32_t pad_cnt, const int32_t* __restrict__ surv_ids, uint64_t* __restrict__ out_keys) {
    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int warp_global = (int) blockIdx.x * 4 + warp;
    const int grid_warps = (int) gridDim.x * 4;
    const bool do_cap = cap > 0.0f;

    for (uint32_t i = (uint32_t) warp_global; i < pad_cnt; i += (uint32_t) grid_warps) {
        if (i < n_s) {
            const int row = surv_ids[i];
            float v = exact_row_dot_bp422<false>(base, n_in, n_out, x_row, row, lane);
            if (lane == 0) {
                if (do_cap) v = cap * tanhf(v / cap);
                out_keys[i] = bp_tk_key(v, row);
            }
        } else if (lane == 0) {
            out_keys[i] = ~0ull;
        }
    }
}

// Compute exact softcapped logits for `n_ids` specific token ids (history penalty lookup for sampled decode).
__global__ void __launch_bounds__(128) k_bp422_exact_ids(
    const uint8_t* __restrict__ base, const float* __restrict__ x_row, int n_in, int n_out, float cap,
    const int32_t* __restrict__ d_ids, int n_ids, float* __restrict__ d_vals) {
    const int lane = (int) threadIdx.x;
    const int i = (int) blockIdx.x * 4 + (int) threadIdx.y;
    if (i >= n_ids) return;
    const int row = d_ids[i];
    float v = exact_row_dot_bp422<false>(base, n_in, n_out, x_row, row, lane);
    if (lane == 0) {
        if (cap > 0.0f) v = cap * tanhf(v / cap);
        d_vals[i] = v;
    }
}

// Full exact 8-bit FP32 logits (+ optional softcap) for 1 row (lazy fallback for g4_copy_logits_row / parity).
__global__ void __launch_bounds__(128) k_bp422_full_logits_row(
    const uint8_t* __restrict__ base, const float* __restrict__ x_row, int n_in, int n_out, float cap,
    float* __restrict__ out) {
    const int lane = (int) threadIdx.x;
    const int row = (int) blockIdx.x * 4 + (int) threadIdx.y;
    if (row >= n_out) return;
    float v = exact_row_dot_bp422<true>(base, n_in, n_out, x_row, row, lane);
    if (lane == 0) {
        if (cap > 0.0f) v = cap * tanhf(v / cap);
        out[row] = v;
    }
}

}  // namespace

bool bp422_pack_from_host(const uint8_t* h_src_q80, uint8_t* d_dst, int n_in, int n_out, G4BpHeadWeights& out) {
    if (!h_src_q80 || !d_dst || n_in <= 0 || (n_in & 31) != 0 || (n_in >> 5) > kMaxNb || n_out <= 0) {
        return false;
    }
    const size_t row_bytes = (size_t) (n_in >> 5) * 34u;
    constexpr size_t kStageCap = (size_t) 16u << 20;
    const int chunk_rows = (std::max)(1, (int) (kStageCap / row_bytes));
    const size_t stage_bytes = (size_t) chunk_rows * row_bytes;

    uint8_t* d_stage = nullptr;
    uint16_t* d_rho4 = nullptr;
    if (cudaMalloc(&d_stage, stage_bytes) != cudaSuccess ||
        cudaMalloc(&d_rho4, (size_t) n_out * sizeof(uint16_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        if (d_stage) cudaFree(d_stage);
        if (d_rho4) cudaFree(d_rho4);
        return false;
    }

    const dim3 block(32, 4);
    for (int r0 = 0; r0 < n_out; r0 += chunk_rows) {
        const int nr = (std::min)(chunk_rows, n_out - r0);
        BPCK(cudaMemcpy(d_stage, h_src_q80 + (size_t) r0 * row_bytes, (size_t) nr * row_bytes, cudaMemcpyHostToDevice));
        const dim3 grid((unsigned) ((nr + 3) / 4));
        k_bp422_pack_chunk<<<grid, block>>>(d_stage, d_dst, d_rho4, n_in, n_out, r0, nr);
        BPCK(cudaGetLastError());
    }
    BPCK(cudaDeviceSynchronize());
    cudaFree(d_stage);

    out.base = d_dst;
    out.d_rho4 = d_rho4;
    out.n_in = n_in;
    out.n_out = n_out;
    return true;
}

void bp422_weights_free(G4BpHeadWeights& w) {
    if (w.d_rho4) cudaFree(w.d_rho4);
    w.d_rho4 = nullptr;
    w.base = nullptr;
    w.n_in = 0;
    w.n_out = 0;
}

void bp422_scratch_alloc(G4BpHeadScratch& sc, int tcap) {
    bp422_scratch_free(sc);
    sc.tcap = (std::max)(1, (std::min)(tcap, kBpMaxCols));
    BPCK(cudaMalloc(&sc.d_hdr, sizeof(BpHdr)));
    BPCK(cudaMemset(sc.d_hdr, 0, sizeof(BpHdr)));
    BPCK(cudaMalloc(&sc.d_surv_ids, (size_t) sc.tcap * (size_t) kBpMaxSurv * sizeof(int32_t)));
    BPCK(cudaMalloc(&sc.d_tau_k, sizeof(float)));
}

void bp422_scratch_free(G4BpHeadScratch& sc) {
    if (sc.d_hdr) cudaFree(sc.d_hdr);
    if (sc.d_surv_ids) cudaFree(sc.d_surv_ids);
    if (sc.d_tau_k) cudaFree(sc.d_tau_k);
    sc.d_hdr = nullptr;
    sc.d_surv_ids = nullptr;
    sc.d_tau_k = nullptr;
    sc.tcap = 0;
}

void bp422_argmax_batch(const G4BpHeadWeights& w, const float* x, int T, float softcap,
                        void* logits_or_bounds, float* d_blk_val, int32_t* d_blk_idx,
                        int32_t* d_argmax, G4BpHeadScratch& sc, void* stream) {
    if (T <= 0 || T > kBpMaxCols) return;
    const cudaStream_t s = (cudaStream_t) stream;
    auto* hdr = reinterpret_cast<BpHdr*>(sc.d_hdr);
    auto* bounds = reinterpret_cast<half2*>(logits_or_bounds);

    k_bp422_prep<<<(unsigned) T, 128, 0, s>>>(x, w.n_in, T, hdr);
    const dim3 blk(32, 8);
    const dim3 grd((unsigned) ((w.n_out + 7) / 8));
    switch (T) {
    case 1: k_bp422_screen4<1><<<grd, blk, 0, s>>>(w.base, w.d_rho4, x, w.n_in, w.n_out, hdr, bounds); break;
    case 2: k_bp422_screen4<2><<<grd, blk, 0, s>>>(w.base, w.d_rho4, x, w.n_in, w.n_out, hdr, bounds); break;
    case 3: k_bp422_screen4<3><<<grd, blk, 0, s>>>(w.base, w.d_rho4, x, w.n_in, w.n_out, hdr, bounds); break;
    case 4: k_bp422_screen4<4><<<grd, blk, 0, s>>>(w.base, w.d_rho4, x, w.n_in, w.n_out, hdr, bounds); break;
    case 5: k_bp422_screen4<5><<<grd, blk, 0, s>>>(w.base, w.d_rho4, x, w.n_in, w.n_out, hdr, bounds); break;
    case 6: k_bp422_screen4<6><<<grd, blk, 0, s>>>(w.base, w.d_rho4, x, w.n_in, w.n_out, hdr, bounds); break;
    case 7: k_bp422_screen4<7><<<grd, blk, 0, s>>>(w.base, w.d_rho4, x, w.n_in, w.n_out, hdr, bounds); break;
    case 8: k_bp422_screen4<8><<<grd, blk, 0, s>>>(w.base, w.d_rho4, x, w.n_in, w.n_out, hdr, bounds); break;
    }
    k_bp422_collect_surv<<<dim3(256u, (unsigned) T), 256, 0, s>>>(bounds, w.n_out, hdr, sc.d_surv_ids);
    k_bp422_exact_argmax<<<dim3(256u, (unsigned) T), dim3(32, 4), 0, s>>>(
        w.base, x, w.n_in, w.n_out, softcap, hdr, sc.d_surv_ids, d_blk_val, d_blk_idx);
    k_bp422_argmax_stage2<<<(unsigned) T, 256, 0, s>>>(d_blk_val, d_blk_idx, d_argmax);
    BPCK(cudaGetLastError());
}

const uint64_t* bp422_topk_row(const G4BpHeadWeights& w, const float* x_row, float softcap,
                               const void* bounds_row, int k, uint64_t* d_buf_a, uint64_t* d_buf_b,
                               const int32_t* d_ids, int n_ids, float* d_vals,
                               G4BpHeadScratch& sc, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    auto* hdr = reinterpret_cast<BpHdr*>(sc.d_hdr);
    const auto* brow = reinterpret_cast<const half2*>(bounds_row);

    // 1. Gather exact logits for requested penalty token ids (tiny: n_ids warps).
    if (n_ids > 0 && d_ids && d_vals) {
        const dim3 g((unsigned) ((n_ids + 3) / 4));
        k_bp422_exact_ids<<<g, dim3(32, 4), 0, s>>>(w.base, x_row, w.n_in, w.n_out, softcap, d_ids, n_ids, d_vals);
    }

    // 2. Find k-th largest lower bound tau_k from L2-resident half2 bounds.
    int cnt = w.n_out;
    const half2* bsrc = brow;
    const uint64_t* kin = nullptr;
    uint64_t* out = d_buf_a;
    for (;;) {
        const int nb = (cnt + kTopKChunk - 1) / kTopKChunk;
        k_bp422_topk_chunk<<<(unsigned) nb, 1024, 0, s>>>(bsrc, kin, cnt, k, out);
        bsrc = nullptr;
        kin = out;
        cnt = nb * k;
        out = (out == d_buf_a) ? d_buf_b : d_buf_a;
        if (nb == 1) break;
    }

    // 3. Extract tau_k scalar and collect all rows with ub4 >= tau_k into sc.d_surv_ids[0..].
    k_bp422_extract_tau_k<<<1, 1, 0, s>>>(kin, k, sc.d_tau_k, hdr);
    k_bp422_collect_surv_topk<<<256, 256, 0, s>>>(brow, w.n_out, sc.d_tau_k, hdr, sc.d_surv_ids);

    // 4. Compute exact 8-bit FP32 logits + softcap ONLY for surviving rows.
    uint32_t h_nsurv = 0, h_ovf = 0;
    BPCK(cudaMemcpyAsync(&h_nsurv, &hdr->n_surv[0], sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
    BPCK(cudaMemcpyAsync(&h_ovf, &hdr->overflow[0], sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
    BPCK(cudaStreamSynchronize(s));
    if (h_ovf == 0u && h_nsurv >= (uint32_t) k) {
        const uint32_t pad_cnt = ((h_nsurv + (uint32_t) kTopKChunk - 1u) / (uint32_t) kTopKChunk) * (uint32_t) kTopKChunk;
        const unsigned grd = (unsigned) (std::min)(256u, (pad_cnt + 3u) / 4u);
        k_bp422_exact_topk_keys<<<grd, dim3(32, 4), 0, s>>>(
            w.base, x_row, w.n_in, w.n_out, softcap, h_nsurv, pad_cnt, sc.d_surv_ids, d_buf_a);
        cnt = (int) pad_cnt;
        kin = d_buf_a;
        out = d_buf_b;
    } else {
        float* d_tmp = nullptr;
        BPCK(cudaMalloc(&d_tmp, (size_t) w.n_out * sizeof(float)));
        bp422_full_logits_row(w, x_row, softcap, d_tmp, stream);
        const uint64_t* res = topk_row(d_tmp, w.n_out, k, d_buf_a, d_buf_b, nullptr, 0, nullptr, stream);
        BPCK(cudaStreamSynchronize(s));
        cudaFree(d_tmp);
        return res;
    }

    for (;;) {
        const int nb = (cnt + kTopKChunk - 1) / kTopKChunk;
        k_bp422_topk_chunk<<<(unsigned) nb, 1024, 0, s>>>(nullptr, kin, cnt, k, out);
        kin = out;
        cnt = nb * k;
        out = (out == d_buf_a) ? d_buf_b : d_buf_a;
        if (nb == 1) break;
    }
    BPCK(cudaGetLastError());
    return kin;
}

void bp422_full_logits_row(const G4BpHeadWeights& w, const float* x_row, float softcap,
                           float* out_logits, void* stream) {
    const dim3 blk(32, 4);
    const dim3 grd((unsigned) ((w.n_out + 3) / 4));
    k_bp422_full_logits_row<<<grd, blk, 0, (cudaStream_t) stream>>>(
        w.base, x_row, w.n_in, w.n_out, softcap, out_logits);
    BPCK(cudaGetLastError());
}

void bp422_get_stats(const G4BpHeadScratch& sc, unsigned long long* out_scored,
                     unsigned long long* out_survivors, void* stream) {
    if (!sc.d_hdr) {
        if (out_scored) *out_scored = 0;
        if (out_survivors) *out_survivors = 0;
        return;
    }
    if (stream) BPCK(cudaStreamSynchronize((cudaStream_t) stream));
    const auto* hdr = reinterpret_cast<const BpHdr*>(sc.d_hdr);
    BpHdr h_hdr{};
    BPCK(cudaMemcpy(&h_hdr, hdr, sizeof(BpHdr), cudaMemcpyDeviceToHost));
    if (out_scored) *out_scored = h_hdr.total_scored;
    if (out_survivors) *out_survivors = h_hdr.total_surv;
    const char* dbg = std::getenv("SLENDER_G4_STATS");
    if (dbg && dbg[0] != '\0' && std::atoi(dbg) != 0) {
        uint32_t u = h_hdr.best_lb4_u[0];
        u = (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u;
        float best_lb = 0.0f;
        std::memcpy(&best_lb, &u, sizeof(float));
        std::fprintf(stderr, "g4_bp_head diag: last row0 x_norm=%.2f best_lb6=%.3f n_surv=%u ovf=%u nonfin=%u\n",
                     h_hdr.x_norm[0], best_lb, h_hdr.n_surv[0], h_hdr.overflow[0], h_hdr.nonfinite[0]);
    }
}

}  // namespace slender::models::gemma4::gpu
