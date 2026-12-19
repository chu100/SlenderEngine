// src/kernels/cuda/fused_gdn.cu - see include/slender/kernels/fused_gdn.hpp.
#include "slender/kernels/fused_gdn.hpp"
#include "slender/kernels/dp4a.hpp"
#include "slender/kernels/gdn_bf16_ops.cuh"
#include "slender/kernels/native_mmvq.hpp"
#include "slender/kernels/pdl.hpp"
#include "slender/core/geometry.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace slender::kernels {
namespace {

constexpr int S = 128;          // state size (rows = cols = 128)
static_assert(S == slender::core::kCompiledGeometry.ssm_state_size, "fused_gdn is compiled for core/geometry.hpp");
constexpr int RG = 4;           // row groups
constexpr int RPG = S / RG;     // 32 rows per thread

// SILU: the output gate is SiLU(z) (Qwen3.6, qwen35moe) instead of sigmoid(z) (Flash-Next); a compile-time flag, so
// the sigmoid instantiation is the kernel it was.
template <bool SILU>
__global__ void __launch_bounds__(S * RG) gdn_step_norm_kernel(float* __restrict__ state, const float* __restrict__ q,
                                                               const float* __restrict__ k, const float* __restrict__ v,
                                                               const float* __restrict__ gate,
                                                               const float* __restrict__ beta,
                                                               const float* __restrict__ z,
                                                               const float* __restrict__ gamma, float eps,
                                                               float* __restrict__ y, int h_k, int h_v) {
    __shared__ float sk[S], sq[S];
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[S * RG / 32];
    const int head = blockIdx.x;
    const int col = threadIdx.x;          // 0..127
    const int rg = threadIdx.y;           // 0..3
    const int tid = rg * S + col;
    const int qh = head % h_k;
    if (tid < S) { sk[tid] = k[qh * S + tid]; sq[tid] = q[qh * S + tid]; }
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    __syncthreads();
    const float g = __expf(gate[head]);
    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
    red_kv[rg][col] = kv;
    __syncthreads();
    const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
    const float delta = (v[head * S + col] - g * kv_col) * beta[head];
    float o = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
        o = fmaf(s[r], sq[rg * RPG + r], o);
        base[r * row_stride] = s[r];
    }
    red_o[rg][col] = o;
    __syncthreads();
    float oc = 0.0f, sq_part = 0.0f;
    if (rg == 0) {
        oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
        sq_part = oc * oc;
    }
    // RMS over the head's 128 outputs: warps of row group 0 are threads 0..127.
    for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
    if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
    __syncthreads();
    if (rg == 0) {
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float scale = rsqrtf(ss / (float) S + eps);
        const float zz = z[head * S + col];
        if constexpr (SILU) y[head * S + col] = oc * scale * gamma[col] * (zz / (1.0f + __expf(-zz)));
        else y[head * S + col] = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
    }
}

__global__ void __launch_bounds__(S) gdn_conv_l2_kernel(float* __restrict__ hist, const float* __restrict__ qkv,
                                                        const float* __restrict__ w, float* __restrict__ h,
                                                        int qk_heads, float eps) {
    __shared__ float part[S / 32];
    const int c = blockIdx.x * S + threadIdx.x;
    const float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2], x = qkv[c];
    float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];
    hist[c * 3] = v1;
    hist[c * 3 + 1] = v2;
    hist[c * 3 + 2] = x;
    float y = sum / (1.0f + __expf(-sum));
    if ((int) blockIdx.x < qk_heads) {
        float sq = y * y;
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
        __syncthreads();
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrtf(ss + eps);
    }
    h[c] = y;
}

__global__ void __launch_bounds__(256) gdn_ab_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                     const uint16_t* __restrict__ wb, const float* __restrict__ dt,
                                                     const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                     float* __restrict__ beta, int n, int h_v) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= 2 * h_v) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * n);
    float acc = 0.0f;
    for (int j = lane; j < n / 8; j += 32) {
        const uint4 wv = __ldg(w4 + j);
        const float4 xa = *reinterpret_cast<const float4*>(x + j * 8);
        const float4 xb = *reinterpret_cast<const float4*>(x + j * 8 + 4);
        acc = fmaf(__uint_as_float(wv.x << 16), xa.x, acc); acc = fmaf(__uint_as_float(wv.x & 0xffff0000u), xa.y, acc);
        acc = fmaf(__uint_as_float(wv.y << 16), xa.z, acc); acc = fmaf(__uint_as_float(wv.y & 0xffff0000u), xa.w, acc);
        acc = fmaf(__uint_as_float(wv.z << 16), xb.x, acc); acc = fmaf(__uint_as_float(wv.z & 0xffff0000u), xb.y, acc);
        acc = fmaf(__uint_as_float(wv.w << 16), xb.z, acc); acc = fmaf(__uint_as_float(wv.w & 0xffff0000u), xb.w, acc);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane != 0) return;
    if (is_beta) {
        beta[r] = 1.0f / (1.0f + __expf(-acc));
    } else {
        const float v = acc + dt[r];
        const float sp = v > 20.0f ? v : log1pf(__expf(v));
        gate[r] = sp * ssm_a[r];
    }
}

// cake_gdn register-direct decode: 8 warps (256 threads) per value head.
// Each half-warp (16 lanes) owns 8 consecutive columns per lane = all 128 columns = 256 contiguous bytes in BF16
// (2 full 128-byte cache lines per uint4 load/store, 100% coalesced). 16 row-groups cover K=128 at 8 rows/thread.
// All recurrence math, dot products, decay, outer-product updates, and RMS norm stay strictly in FP32.
// RMS norm runs across lanes 0..15 of warp 0 via 4 warp shuffles (gdn_halfwarp_reduce_sum), eliminating the 4th barrier.
template <typename StateT, bool SILU>
__global__ void __launch_bounds__(256) gdn_step_norm_regdirect_kernel(
    StateT* __restrict__ state, const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ gate, const float* __restrict__ beta,
    const float* __restrict__ z, const float* __restrict__ gamma, float eps, float* __restrict__ y,
    int h_k, int h_v) {
    constexpr int kWarps = 8;
    constexpr int kRPT = S / (kWarps * 2);  // 8 rows per thread
    __shared__ float sk[S], sq[S];
    __shared__ float red_kv[kWarps][2][16][4];  // bank-conflict-free float4 reduction scratch
    __shared__ float red_o[kWarps][2][16][4];

    const int head = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half = lane >> 4;   // 0 or 1
    const int cg = lane & 15;     // 0..15 -> columns [cg*8 .. cg*8+7]
    const int rg = warp * 2 + half;
    const int col0 = cg * 8;
    const int qh = head % h_k;

    if (tid < S) {
        sk[tid] = k[(size_t) qh * S + tid];
        sq[tid] = q[(size_t) qh * S + tid];
    }

    const size_t row_stride = (size_t) h_v * S;
    StateT* base = state + ((size_t) (rg * kRPT) * h_v + head) * S + col0;
    prefetch_l2_gdn(base);
    prefetch_l2_gdn(base + row_stride);

    float s[kRPT][8];
#pragma unroll
    for (int r = 0; r < kRPT; ++r) {
        if (r + 2 < kRPT) prefetch_l2_gdn(base + (size_t) (r + 2) * row_stride);
        gdn_state_load8<StateT>(base + (size_t) r * row_stride, s[r]);
    }
    __syncthreads();

    float kv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int r = 0; r < kRPT; ++r) {
        const float kr = sk[rg * kRPT + r];
#pragma unroll
        for (int j = 0; j < 8; ++j) kv[j] = fmaf(s[r][j], kr, kv[j]);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) kv[j] += __shfl_xor_sync(0xffffffffu, kv[j], 16);
    if (half == 0) {
        *reinterpret_cast<float4*>(red_kv[warp][0][cg]) = make_float4(kv[0], kv[1], kv[2], kv[3]);
        *reinterpret_cast<float4*>(red_kv[warp][1][cg]) = make_float4(kv[4], kv[5], kv[6], kv[7]);
    }
    __syncthreads();

    const float g = __expf(gate[head]);
    const float bt = beta[head];
    const float4 v0 = *reinterpret_cast<const float4*>(v + (size_t) head * S + col0);
    const float4 v1 = *reinterpret_cast<const float4*>(v + (size_t) head * S + col0 + 4);
    float kv_col[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        const float4 a = *reinterpret_cast<const float4*>(red_kv[w][0][cg]);
        const float4 b = *reinterpret_cast<const float4*>(red_kv[w][1][cg]);
        kv_col[0] += a.x; kv_col[1] += a.y; kv_col[2] += a.z; kv_col[3] += a.w;
        kv_col[4] += b.x; kv_col[5] += b.y; kv_col[6] += b.z; kv_col[7] += b.w;
    }
    const float delta[8] = {
        (v0.x - g * kv_col[0]) * bt, (v0.y - g * kv_col[1]) * bt,
        (v0.z - g * kv_col[2]) * bt, (v0.w - g * kv_col[3]) * bt,
        (v1.x - g * kv_col[4]) * bt, (v1.y - g * kv_col[5]) * bt,
        (v1.z - g * kv_col[6]) * bt, (v1.w - g * kv_col[7]) * bt
    };

    float o[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int r = 0; r < kRPT; ++r) {
        const float kr = sk[rg * kRPT + r];
        const float qr = sq[rg * kRPT + r];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s[r][j] = fmaf(g, s[r][j], kr * delta[j]);
            o[j] = fmaf(s[r][j], qr, o[j]);
        }
        gdn_state_store8<StateT>(base + (size_t) r * row_stride, s[r]);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] += __shfl_xor_sync(0xffffffffu, o[j], 16);
    if (half == 0) {
        *reinterpret_cast<float4*>(red_o[warp][0][cg]) = make_float4(o[0], o[1], o[2], o[3]);
        *reinterpret_cast<float4*>(red_o[warp][1][cg]) = make_float4(o[4], o[5], o[6], o[7]);
    }
    __syncthreads();

    if (warp == 0) {
        float oc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float sq_part = 0.0f;
        if (half == 0) {
            const float inv_sqrt_s = rsqrtf((float) S);
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                const float4 a = *reinterpret_cast<const float4*>(red_o[w][0][cg]);
                const float4 b = *reinterpret_cast<const float4*>(red_o[w][1][cg]);
                oc[0] += a.x; oc[1] += a.y; oc[2] += a.z; oc[3] += a.w;
                oc[4] += b.x; oc[5] += b.y; oc[6] += b.z; oc[7] += b.w;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                oc[j] *= inv_sqrt_s;
                sq_part = fmaf(oc[j], oc[j], sq_part);
            }
        }
        sq_part = gdn_halfwarp_reduce_sum(sq_part);
        if (half == 0) {
            const float scale = rsqrtf(sq_part / (float) S + eps);
            const float4 gm0 = *reinterpret_cast<const float4*>(gamma + col0);
            const float4 gm1 = *reinterpret_cast<const float4*>(gamma + col0 + 4);
            const float4 z0 = *reinterpret_cast<const float4*>(z + (size_t) head * S + col0);
            const float4 z1 = *reinterpret_cast<const float4*>(z + (size_t) head * S + col0 + 4);
            auto gate_fn = [](float zz) -> float {
                if constexpr (SILU) return zz / (1.0f + __expf(-zz));
                else return 1.0f / (1.0f + __expf(-zz));
            };
            const float4 y0 = make_float4(oc[0] * scale * gm0.x * gate_fn(z0.x),
                                          oc[1] * scale * gm0.y * gate_fn(z0.y),
                                          oc[2] * scale * gm0.z * gate_fn(z0.z),
                                          oc[3] * scale * gm0.w * gate_fn(z0.w));
            const float4 y1 = make_float4(oc[4] * scale * gm1.x * gate_fn(z1.x),
                                          oc[5] * scale * gm1.y * gate_fn(z1.y),
                                          oc[6] * scale * gm1.z * gate_fn(z1.z),
                                          oc[7] * scale * gm1.w * gate_fn(z1.w));
            *reinterpret_cast<float4*>(y + (size_t) head * S + col0) = y0;
            *reinterpret_cast<float4*>(y + (size_t) head * S + col0 + 4) = y1;
        }
    }
}

// ReplaySSM single decode step: reads committed base state S_0 READ-ONLY (zero HBM write to S),
// applies the exact rank-`step_idx` accumulated correction from `buf`, appends (k, corr, gate)
// at slot `step_idx`, and emits the normed & gated output `y`.
template <typename StateT, bool SILU>
__global__ void __launch_bounds__(256) gdn_replay_step_kernel(
    const StateT* __restrict__ state, ReplaySsmBuf buf, int step_idx,
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ gate, const float* __restrict__ beta, const float* __restrict__ z,
    const float* __restrict__ gamma, float eps, float* __restrict__ y, int h_k, int h_v) {
    constexpr int kWarps = 8;
    constexpr int kRPT = S / (kWarps * 2);  // 8 rows per thread
    __shared__ float sk[S], sq[S];
    __shared__ float red_kv[kWarps][2][16][4];
    __shared__ float red_q[kWarps][2][16][4];
    __shared__ float s_dots_k[kReplaySsmMaxSteps];
    __shared__ float s_dots_q[kReplaySsmMaxSteps];
    __shared__ float s_dec[kReplaySsmMaxSteps];
    __shared__ float s_gtotal;
    __shared__ float s_kq_self;

    const int head = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half = lane >> 4;
    const int cg = lane & 15;
    const int rg = warp * 2 + half;
    const int col0 = cg * 8;
    const int qh = head % h_k;

    if (tid < S) {
        const float kt = k[(size_t) qh * S + tid];
        sk[tid] = kt;
        sq[tid] = q[(size_t) qh * S + tid];
        // Write k_norm once per key head (head < h_k => qh == head, zero cross-block race).
        if (head < h_k) buf.k_buf[((size_t) step_idx * h_k + head) * S + tid] = kt;
    }

    const size_t row_stride = (size_t) h_v * S;
    const StateT* base = state + ((size_t) (rg * kRPT) * h_v + head) * S + col0;
    prefetch_l2_gdn(base);
    prefetch_l2_gdn(base + row_stride);
    __syncthreads();

    // Single read-only pass over S_0 computing both S_0^T k_t and S_0^T q_t with only 8 state registers.
    float kv0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float qv0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int r = 0; r < kRPT; ++r) {
        if (r + 2 < kRPT) prefetch_l2_gdn(base + (size_t) (r + 2) * row_stride);
        float sr[8];
        gdn_state_ldg8<StateT>(base + (size_t) r * row_stride, sr);
        const float kr = sk[rg * kRPT + r];
        const float qr = sq[rg * kRPT + r];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            kv0[j] = fmaf(sr[j], kr, kv0[j]);
            qv0[j] = fmaf(sr[j], qr, qv0[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        kv0[j] += __shfl_xor_sync(0xffffffffu, kv0[j], 16);
        qv0[j] += __shfl_xor_sync(0xffffffffu, qv0[j], 16);
    }
    if (half == 0) {
        *reinterpret_cast<float4*>(red_kv[warp][0][cg]) = make_float4(kv0[0], kv0[1], kv0[2], kv0[3]);
        *reinterpret_cast<float4*>(red_kv[warp][1][cg]) = make_float4(kv0[4], kv0[5], kv0[6], kv0[7]);
        *reinterpret_cast<float4*>(red_q[warp][0][cg]) = make_float4(qv0[0], qv0[1], qv0[2], qv0[3]);
        *reinterpret_cast<float4*>(red_q[warp][1][cg]) = make_float4(qv0[4], qv0[5], qv0[6], qv0[7]);
    }

    // Compute k_t . q_t (warp 0) and k_i . k_t, k_i . q_t for i < step_idx across warps.
    if (warp == 0) {
        float kq = 0.0f;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int idx = lane + 32 * m;
            kq = fmaf(sk[idx], sq[idx], kq);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) kq += __shfl_xor_sync(0xffffffffu, kq, o);
        if (lane == 0) s_kq_self = kq;
    }
    for (int i = warp; i < step_idx; i += kWarps) {
        const float* ki = buf.k_buf + ((size_t) i * h_k + qh) * S;
        float dk = 0.0f, dq = 0.0f;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int idx = lane + 32 * m;
            const float kiv = __ldg(ki + idx);
            dk = fmaf(kiv, sk[idx], dk);
            dq = fmaf(kiv, sq[idx], dq);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            dk += __shfl_xor_sync(0xffffffffu, dk, o);
            dq += __shfl_xor_sync(0xffffffffu, dq, o);
        }
        if (lane == 0) {
            s_dots_k[i] = dk;
            s_dots_q[i] = dq;
        }
    }
    if (tid == 0) {
        const float g_cur = gate[head];
        buf.gate_buf[(size_t) step_idx * h_v + head] = g_cur;
        float cum = g_cur;
        for (int i = step_idx - 1; i >= 0; --i) {
            s_dec[i] = __expf(cum);
            cum += buf.gate_buf[(size_t) i * h_v + head];
        }
        s_gtotal = __expf(cum);
    }
    __syncthreads();

    if (warp == 0) {
        float oc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float sq_part = 0.0f;
        if (half == 0) {
            float s0_k[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float s0_q[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                const float4 ka = *reinterpret_cast<const float4*>(red_kv[w][0][cg]);
                const float4 kb = *reinterpret_cast<const float4*>(red_kv[w][1][cg]);
                const float4 qa = *reinterpret_cast<const float4*>(red_q[w][0][cg]);
                const float4 qb = *reinterpret_cast<const float4*>(red_q[w][1][cg]);
                s0_k[0] += ka.x; s0_k[1] += ka.y; s0_k[2] += ka.z; s0_k[3] += ka.w;
                s0_k[4] += kb.x; s0_k[5] += kb.y; s0_k[6] += kb.z; s0_k[7] += kb.w;
                s0_q[0] += qa.x; s0_q[1] += qa.y; s0_q[2] += qa.z; s0_q[3] += qa.w;
                s0_q[4] += qb.x; s0_q[5] += qb.y; s0_q[6] += qb.z; s0_q[7] += qb.w;
            }
            const float gt = s_gtotal;
            float g_kv[8], o_raw[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                g_kv[j] = gt * s0_k[j];
                o_raw[j] = gt * s0_q[j];
            }
            for (int i = 0; i < step_idx; ++i) {
                const float wk = s_dec[i] * s_dots_k[i];
                const float wq = s_dec[i] * s_dots_q[i];
                const float* ci = buf.corr_buf + ((size_t) i * h_v + head) * S + col0;
                const float4 c0 = *reinterpret_cast<const float4*>(ci);
                const float4 c1 = *reinterpret_cast<const float4*>(ci + 4);
                g_kv[0] = fmaf(wk, c0.x, g_kv[0]); g_kv[1] = fmaf(wk, c0.y, g_kv[1]);
                g_kv[2] = fmaf(wk, c0.z, g_kv[2]); g_kv[3] = fmaf(wk, c0.w, g_kv[3]);
                g_kv[4] = fmaf(wk, c1.x, g_kv[4]); g_kv[5] = fmaf(wk, c1.y, g_kv[5]);
                g_kv[6] = fmaf(wk, c1.z, g_kv[6]); g_kv[7] = fmaf(wk, c1.w, g_kv[7]);
                o_raw[0] = fmaf(wq, c0.x, o_raw[0]); o_raw[1] = fmaf(wq, c0.y, o_raw[1]);
                o_raw[2] = fmaf(wq, c0.z, o_raw[2]); o_raw[3] = fmaf(wq, c0.w, o_raw[3]);
                o_raw[4] = fmaf(wq, c1.x, o_raw[4]); o_raw[5] = fmaf(wq, c1.y, o_raw[5]);
                o_raw[6] = fmaf(wq, c1.z, o_raw[6]); o_raw[7] = fmaf(wq, c1.w, o_raw[7]);
            }
            const float bt = beta[head];
            const float4 v0 = *reinterpret_cast<const float4*>(v + (size_t) head * S + col0);
            const float4 v1 = *reinterpret_cast<const float4*>(v + (size_t) head * S + col0 + 4);
            const float delta[8] = {
                (v0.x - g_kv[0]) * bt, (v0.y - g_kv[1]) * bt,
                (v0.z - g_kv[2]) * bt, (v0.w - g_kv[3]) * bt,
                (v1.x - g_kv[4]) * bt, (v1.y - g_kv[5]) * bt,
                (v1.z - g_kv[6]) * bt, (v1.w - g_kv[7]) * bt
            };
            float* c_dst = buf.corr_buf + ((size_t) step_idx * h_v + head) * S + col0;
            *reinterpret_cast<float4*>(c_dst) = make_float4(delta[0], delta[1], delta[2], delta[3]);
            *reinterpret_cast<float4*>(c_dst + 4) = make_float4(delta[4], delta[5], delta[6], delta[7]);

            const float kq_self = s_kq_self;
            const float inv_sqrt_s = rsqrtf((float) S);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                oc[j] = fmaf(kq_self, delta[j], o_raw[j]) * inv_sqrt_s;
                sq_part = fmaf(oc[j], oc[j], sq_part);
            }
        }
        sq_part = gdn_halfwarp_reduce_sum(sq_part);
        if (half == 0) {
            const float scale = rsqrtf(sq_part / (float) S + eps);
            const float4 gm0 = *reinterpret_cast<const float4*>(gamma + col0);
            const float4 gm1 = *reinterpret_cast<const float4*>(gamma + col0 + 4);
            const float4 z0 = *reinterpret_cast<const float4*>(z + (size_t) head * S + col0);
            const float4 z1 = *reinterpret_cast<const float4*>(z + (size_t) head * S + col0 + 4);
            auto gate_fn = [](float zz) -> float {
                if constexpr (SILU) return zz / (1.0f + __expf(-zz));
                else return 1.0f / (1.0f + __expf(-zz));
            };
            *reinterpret_cast<float4*>(y + (size_t) head * S + col0) = make_float4(
                oc[0] * scale * gm0.x * gate_fn(z0.x), oc[1] * scale * gm0.y * gate_fn(z0.y),
                oc[2] * scale * gm0.z * gate_fn(z0.z), oc[3] * scale * gm0.w * gate_fn(z0.w));
            *reinterpret_cast<float4*>(y + (size_t) head * S + col0 + 4) = make_float4(
                oc[4] * scale * gm1.x * gate_fn(z1.x), oc[5] * scale * gm1.y * gate_fn(z1.y),
                oc[6] * scale * gm1.z * gate_fn(z1.z), oc[7] * scale * gm1.w * gate_fn(z1.w));
        }
    }
}

// ReplaySSM batched rank-R flush: 4 row-blocks of 32 rows per value head, 128 threads/block.
// Single staging barrier at entry, ZERO intra-loop barriers, 100% coalesced 256-byte row loads/stores.
template <typename StateT>
__global__ void __launch_bounds__(128) gdn_replay_flush_kernel(
    StateT* __restrict__ state, ReplaySsmBuf buf, int n_steps, const int32_t* __restrict__ n_steps_dev) {
    const int n = n_steps_dev ? *n_steps_dev : n_steps;
    if (n <= 0) return;
    const int n_clamped = n > buf.max_steps ? buf.max_steps : n;

    __shared__ float sk[kReplaySsmMaxSteps][32];
    __shared__ float sc[kReplaySsmMaxSteps][S];
    __shared__ float s_dec[kReplaySsmMaxSteps];
    __shared__ float s_gtotal;

    const int head = (int) blockIdx.x;
    const int r0 = (int) blockIdx.y * 32;
    const int tid = (int) threadIdx.x;
    const int lane_c = tid & 15;   // 0..15 -> 8 cols each = all 128 cols
    const int row_g = tid >> 4;    // 0..7  -> 4 rows each = 32 rows/block
    const int col0 = lane_c * 8;
    const int h_k = buf.h_k;
    const int h_v = buf.h_v;
    const int qh = head % h_k;

    if (tid == 0) {
        float cum = 0.0f;
        for (int i = n_clamped - 1; i >= 0; --i) {
            s_dec[i] = __expf(cum);
            cum += buf.gate_buf[(size_t) i * h_v + head];
        }
        s_gtotal = __expf(cum);
    }
    for (int p = tid; p < n_clamped * 32; p += 128) {
        const int i = p >> 5, rr = p & 31;
        sk[i][rr] = buf.k_buf[((size_t) i * h_k + qh) * S + r0 + rr];
    }
    for (int p = tid; p < n_clamped * S; p += 128) {
        const int i = p >> 7, cc = p & 127;
        sc[i][cc] = buf.corr_buf[((size_t) i * h_v + head) * S + cc];
    }

    const size_t row_stride = (size_t) h_v * S;
    StateT* base = state + ((size_t) (r0 + row_g * 4) * h_v + head) * S + col0;
    prefetch_l2_gdn(base);
    prefetch_l2_gdn(base + row_stride);
    __syncthreads();

    float s[4][8];
    const float g_total = s_gtotal;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r + 2 < 4) prefetch_l2_gdn(base + (size_t) (r + 2) * row_stride);
        gdn_state_load8<StateT>(base + (size_t) r * row_stride, s[r]);
#pragma unroll
        for (int j = 0; j < 8; ++j) s[r][j] *= g_total;
    }

    // Barrier-free rank-R outer-product fold in FP32 registers.
    for (int i = 0; i < n_clamped; ++i) {
        const float dt = s_dec[i];
        const float4 c0 = *reinterpret_cast<const float4*>(&sc[i][col0]);
        const float4 c1 = *reinterpret_cast<const float4*>(&sc[i][col0 + 4]);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float kr = sk[i][row_g * 4 + r] * dt;
            s[r][0] = fmaf(kr, c0.x, s[r][0]); s[r][1] = fmaf(kr, c0.y, s[r][1]);
            s[r][2] = fmaf(kr, c0.z, s[r][2]); s[r][3] = fmaf(kr, c0.w, s[r][3]);
            s[r][4] = fmaf(kr, c1.x, s[r][4]); s[r][5] = fmaf(kr, c1.y, s[r][5]);
            s[r][6] = fmaf(kr, c1.z, s[r][6]); s[r][7] = fmaf(kr, c1.w, s[r][7]);
        }
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        gdn_state_store8<StateT>(base + (size_t) r * row_stride, s[r]);
    }
}

// ---- Item D6-b: Fused GDN attn_qkv + attn_gate (z) Q8_0 x Q8_1 multi-output GEMV ----
// Exact 0-ULP bitwise virtual-warp accumulation and warp-XOR reduction matching native_q8_0_mmvq / native_mmvq_il.
// Persistent CTA grid loads Q8_1 activations once per CTA into bank-conflict-free shared memory (sq: int2[NC][NB*4],
// sd: float[NC][NB], <= 22.5 KiB even at NC=8, NB=80) and streams both w_qkv and w_z in a single launch.

struct GdnQ80Block {
    half d;
    int8_t qs[32];
};

struct GdnQ81Block {
    half2 ds;
    int8_t qs[32];
};

static_assert(sizeof(GdnQ80Block) == 34 && sizeof(GdnQ81Block) == 36);

__device__ __forceinline__ uint32_t gdn_load_u32_b2_ldg(const void* base, int word_idx) {
    const auto* p = reinterpret_cast<const uint16_t*>(base) + 2 * word_idx;
    return uint32_t(__ldg(p)) | (uint32_t(__ldg(p + 1)) << 16);
}

// W5-C: Direct aligned 32-bit __ldg + 2-shuffle warp decode for 8 consecutive Q8_0 blocks (272 B = 68 uint32_t).
// Every lane reads its own aligned 32-bit pair (wa, wb = 64 of 68 words) plus 4 lanes read the remaining 4 words
// (words 8, 25, 42, 59), then only 2 __shfl_sync instructions assemble exact (v0, v1, d0) with ZERO LDG.U16s!
struct GdnQ80ChunkRaw {
    uint32_t wa, wb, w_tail;
};

__device__ __forceinline__ GdnQ80ChunkRaw gdn_q80_load_chunk_raw(const GdnQ80Block* __restrict__ chunk_ptr, int lane) {
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(chunk_ptr);
    const int b = lane >> 2;
    const int p = lane & 3;
    const int qs_w = (34 * b + 2 + 8 * p) >> 2;
    GdnQ80ChunkRaw r;
    r.wa = __ldg(p32 + qs_w);
    r.wb = __ldg(p32 + qs_w + 1);
    r.w_tail = ((lane & 7) == 3) ? __ldg(p32 + qs_w + 2) : 0u;
    return r;
}

__device__ __forceinline__ void gdn_q80_warp_decode_chunk(
    const GdnQ80ChunkRaw& raw, int lane, int& v0, int& v1, float& d0) {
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

__device__ __forceinline__ unsigned long long gdn_l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIPCC__)
    unsigned long long policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ int4 gdn_q8s_ldg_evict_i4(const int4* p, unsigned long long policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIPCC__)
    int4 v;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.s32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(policy));
    return v;
#else
    (void) policy;
    return __ldg(p);
#endif
}

__device__ __forceinline__ int2 gdn_q8s_ldg_evict_i2(const int2* p, unsigned long long policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIPCC__)
    int2 v;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.s32 {%0, %1}, [%2], %3;"
        : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(policy));
    return v;
#else
    (void) policy;
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint16_t gdn_q8s_ldg_evict_u16(const uint16_t* p, unsigned long long policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIPCC__)
    uint16_t v;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(policy));
    return v;
#else
    (void) policy;
    return __ldg(p);
#endif
}

// S05: Zero-spill 16B/8B L2::evict_first SoA Q8S fused GDN QKV+Z kernel (STACK:0 LOCAL:0 across all NC=1..8).
// 100% 0-ULP bitwise identical to AOS gdn_qkv_z_q8_0_coalesced_kernel (exact sv[0..3] quarter-block summation order).
template <int NB, int NC, int R>
__launch_bounds__(128, (NC == 1 && R == 2) ? 4 : ((NC <= 4) ? 3 : 2))
__global__ void gdn_qkv_z_q8s_kernel(const int8_t* __restrict__ q_qkv, const uint16_t* __restrict__ d_qkv,
                                     const int8_t* __restrict__ q_z, const uint16_t* __restrict__ d_z,
                                     const GdnQ81Block* x_,
                                     float* qkv_out_, float* z_out_,
                                     int n_qkv, int n_z) {
    static_assert((NB % 16) == 0, "gdn_qkv_z_q8s_kernel requires NB % 16 == 0");
    constexpr int WPB = 4;
    constexpr int COLS = NB * 32;
    constexpr int NP = (NB + 31) / 32;  // 2 for NB=64 (2048), 3 for NB=80 (2560)
    constexpr bool USE_SMEM = (NC > 1);
    __shared__ int2 sq[USE_SMEM ? NC : 1][USE_SMEM ? NB * 4 : 1];
    __shared__ float sd[USE_SMEM ? NC : 1][USE_SMEM ? NB : 1];

    const GdnQ81Block* SLENDER_PDL_RESTRICT x = x_;
    float* SLENDER_PDL_RESTRICT qkv_out = qkv_out_;
    float* SLENDER_PDL_RESTRICT z_out = z_out_;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int p = lane & 3;
    const int b0 = lane >> 2;
    const unsigned long long l2_ef = gdn_l2_evict_first_policy();
    bool pdl_waited = false;

    if constexpr (USE_SMEM) {
        pdl_wait();
        pdl_waited = true;
        for (int i = tid; i < NC * NB * 4; i += WPB * 32) {
            const int c = i / (NB * 4);
            const int rem = i - c * (NB * 4);
            const int b = rem >> 2;
            const int qp = rem & 3;
            const GdnQ81Block* blk = x + (size_t) c * NB + b;
            const int* q = reinterpret_cast<const int*>(blk->qs);
            sq[c][rem] = make_int2(__ldg(q + 2 * qp), __ldg(q + 2 * qp + 1));
            if (qp == 0) {
                const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
                sd[c][b] = __low2float(*reinterpret_cast<const half2*>(&dsb));
            }
        }
        __syncthreads();
    } else {
        (void) sq;
        (void) sd;
    }

    const int total_rows = n_qkv + n_z;
    const int grp0 = (int) blockIdx.x * WPB + warp;
    const int grp_stride = (int) gridDim.x * WPB;
    const int s0 = lane >> 1;
    const int s1 = 16 + (lane >> 1);
    const bool odd = (lane & 1) != 0;

    for (int grp = grp0; grp * R < total_rows; grp += grp_stride) {
        const int r0 = grp * R;
        const bool is_z0 = (r0 >= n_qkv);
        const int lr0 = is_z0 ? (r0 - n_qkv) : r0;
        const int8_t* qp0 = (is_z0 ? q_z : q_qkv) + (size_t) lr0 * COLS;
        const uint16_t* dp0 = (is_z0 ? d_z : d_qkv) + (size_t) lr0 * NB;

        int lr1 = lr0;
        bool is_z1 = is_z0;
        bool has_r1 = false;
        const int8_t* qp1 = qp0;
        const uint16_t* dp1 = dp0;
        if constexpr (R == 2) {
            const int r1 = r0 + 1;
            has_r1 = (r1 < total_rows);
            if (has_r1) {
                is_z1 = (r1 >= n_qkv);
                lr1 = is_z1 ? (r1 - n_qkv) : r1;
                qp1 = (is_z1 ? q_z : q_qkv) + (size_t) lr1 * COLS;
                dp1 = (is_z1 ? d_z : d_qkv) + (size_t) lr1 * NB;
            }
        }

        float out[R][NC];
        if constexpr (NC == 1) {
            float sv[4][R];
#pragma unroll
            for (int v = 0; v < 4; ++v)
#pragma unroll
                for (int r = 0; r < R; ++r) sv[v][r] = 0.0f;

            // 16B int4 L2::evict_first 2-stage ping-pong across 16-block chunks -> 0-ULP bit-exact with AOS!
            int4 cur_q0 = gdn_q8s_ldg_evict_i4(reinterpret_cast<const int4*>(qp0) + lane, l2_ef);
            uint16_t cur_d0a = gdn_q8s_ldg_evict_u16(dp0 + b0, l2_ef);
            uint16_t cur_d0b = gdn_q8s_ldg_evict_u16(dp0 + 8 + b0, l2_ef);
            int4 cur_q1 = make_int4(0, 0, 0, 0);
            uint16_t cur_d1a = 0, cur_d1b = 0;
            if constexpr (R == 2) {
                cur_q1 = gdn_q8s_ldg_evict_i4(reinterpret_cast<const int4*>(qp1) + lane, l2_ef);
                cur_d1a = gdn_q8s_ldg_evict_u16(dp1 + b0, l2_ef);
                cur_d1b = gdn_q8s_ldg_evict_u16(dp1 + 8 + b0, l2_ef);
            }
            if (!pdl_waited) { pdl_wait(); pdl_waited = true; }

            auto dot_pair = [&](int kbx0, int vb0,
                                const int4& q0, uint16_t d0a_u, uint16_t d0b_u,
                                const int4& q1, uint16_t d1a_u, uint16_t d1b_u) {
                const GdnQ81Block* xba = x + (kbx0 + b0);
                const int* qa = reinterpret_cast<const int*>(xba->qs);
                const int u0a = __ldg(qa + 2 * p), u1a = __ldg(qa + 2 * p + 1);
                const unsigned dsba = __ldg(reinterpret_cast<const unsigned*>(&xba->ds));
                const float d8a = __low2float(*reinterpret_cast<const half2*>(&dsba));

                const GdnQ81Block* xbb = xba + 8;
                const int* qb = reinterpret_cast<const int*>(xbb->qs);
                const int u0b = __ldg(qb + 2 * p), u1b = __ldg(qb + 2 * p + 1);
                const unsigned dsbb = __ldg(reinterpret_cast<const unsigned*>(&xbb->ds));
                const float d8b = __low2float(*reinterpret_cast<const half2*>(&dsbb));

                {
                    const int ax = __shfl_sync(0xffffffffu, q0.x, s0);
                    const int ay = __shfl_sync(0xffffffffu, q0.y, s0);
                    const int az = __shfl_sync(0xffffffffu, q0.z, s0);
                    const int aw = __shfl_sync(0xffffffffu, q0.w, s0);
                    const int v0a = odd ? az : ax;
                    const int v1a = odd ? aw : ay;
                    const float d0a = __half2float(__ushort_as_half(d0a_u));
                    const int bx = __shfl_sync(0xffffffffu, q0.x, s1);
                    const int by = __shfl_sync(0xffffffffu, q0.y, s1);
                    const int bz = __shfl_sync(0xffffffffu, q0.z, s1);
                    const int bw = __shfl_sync(0xffffffffu, q0.w, s1);
                    const int v0b = odd ? bz : bx;
                    const int v1b = odd ? bw : by;
                    const float d0b = __half2float(__ushort_as_half(d0b_u));
                    int sa = SLENDER_DP4A(v0a, u0a, 0); sa = SLENDER_DP4A(v1a, u1a, sa);
                    int sb = SLENDER_DP4A(v0b, u0b, 0); sb = SLENDER_DP4A(v1b, u1b, sb);
                    if (vb0 == 0) {
                        sv[0][0] += d0a * d8a * float(sa);
                        sv[1][0] += d0b * d8b * float(sb);
                    } else {
                        sv[2][0] += d0a * d8a * float(sa);
                        sv[3][0] += d0b * d8b * float(sb);
                    }
                }
                if constexpr (R == 2) {
                    const int ax = __shfl_sync(0xffffffffu, q1.x, s0);
                    const int ay = __shfl_sync(0xffffffffu, q1.y, s0);
                    const int az = __shfl_sync(0xffffffffu, q1.z, s0);
                    const int aw = __shfl_sync(0xffffffffu, q1.w, s0);
                    const int v0a = odd ? az : ax;
                    const int v1a = odd ? aw : ay;
                    const float d0a = __half2float(__ushort_as_half(d1a_u));
                    const int bx = __shfl_sync(0xffffffffu, q1.x, s1);
                    const int by = __shfl_sync(0xffffffffu, q1.y, s1);
                    const int bz = __shfl_sync(0xffffffffu, q1.z, s1);
                    const int bw = __shfl_sync(0xffffffffu, q1.w, s1);
                    const int v0b = odd ? bz : bx;
                    const int v1b = odd ? bw : by;
                    const float d0b = __half2float(__ushort_as_half(d1b_u));
                    int sa = SLENDER_DP4A(v0a, u0a, 0); sa = SLENDER_DP4A(v1a, u1a, sa);
                    int sb = SLENDER_DP4A(v0b, u0b, 0); sb = SLENDER_DP4A(v1b, u1b, sb);
                    if (vb0 == 0) {
                        sv[0][1] += d0a * d8a * float(sa);
                        sv[1][1] += d0b * d8b * float(sb);
                    } else {
                        sv[2][1] += d0a * d8a * float(sa);
                        sv[3][1] += d0b * d8b * float(sb);
                    }
                }
            };

            constexpr int FULL_32 = NB & ~31;
#pragma unroll 1
            for (int kbx_grp = 0; kbx_grp < FULL_32; kbx_grp += 32) {
                int4 nxt_q0 = gdn_q8s_ldg_evict_i4(reinterpret_cast<const int4*>(qp0 + (size_t) (kbx_grp + 16) * 32) + lane, l2_ef);
                uint16_t nxt_d0a = gdn_q8s_ldg_evict_u16(dp0 + kbx_grp + 16 + b0, l2_ef);
                uint16_t nxt_d0b = gdn_q8s_ldg_evict_u16(dp0 + kbx_grp + 24 + b0, l2_ef);
                int4 nxt_q1 = make_int4(0, 0, 0, 0);
                uint16_t nxt_d1a = 0, nxt_d1b = 0;
                if constexpr (R == 2) {
                    nxt_q1 = gdn_q8s_ldg_evict_i4(reinterpret_cast<const int4*>(qp1 + (size_t) (kbx_grp + 16) * 32) + lane, l2_ef);
                    nxt_d1a = gdn_q8s_ldg_evict_u16(dp1 + kbx_grp + 16 + b0, l2_ef);
                    nxt_d1b = gdn_q8s_ldg_evict_u16(dp1 + kbx_grp + 24 + b0, l2_ef);
                }
                dot_pair(kbx_grp, 0, cur_q0, cur_d0a, cur_d0b, cur_q1, cur_d1a, cur_d1b);
                if (kbx_grp + 32 < NB) {
                    cur_q0 = gdn_q8s_ldg_evict_i4(reinterpret_cast<const int4*>(qp0 + (size_t) (kbx_grp + 32) * 32) + lane, l2_ef);
                    cur_d0a = gdn_q8s_ldg_evict_u16(dp0 + kbx_grp + 32 + b0, l2_ef);
                    cur_d0b = gdn_q8s_ldg_evict_u16(dp0 + kbx_grp + 40 + b0, l2_ef);
                    if constexpr (R == 2) {
                        cur_q1 = gdn_q8s_ldg_evict_i4(reinterpret_cast<const int4*>(qp1 + (size_t) (kbx_grp + 32) * 32) + lane, l2_ef);
                        cur_d1a = gdn_q8s_ldg_evict_u16(dp1 + kbx_grp + 32 + b0, l2_ef);
                        cur_d1b = gdn_q8s_ldg_evict_u16(dp1 + kbx_grp + 40 + b0, l2_ef);
                    }
                }
                dot_pair(kbx_grp + 16, 2, nxt_q0, nxt_d0a, nxt_d0b, nxt_q1, nxt_d1a, nxt_d1b);
            }
            if constexpr (FULL_32 < NB) {
                dot_pair(FULL_32, 0, cur_q0, cur_d0a, cur_d0b, cur_q1, cur_d1a, cur_d1b);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float s = sv[0][r];
                s += sv[1][r];
                s += sv[2][r];
                s += sv[3][r];
                out[r][0] = s;
            }
        } else {
            // NC = 2..8: exact v=0..3 / iter=0..NP-1 with 100%-coalesced 8B int2 L2::evict_first (lane*8 = 256B, 0 shuffles!).
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int c = 0; c < NC; ++c) out[r][c] = 0.0f;

#pragma unroll 1
            for (int v = 0; v < 4; ++v) {
                float sv[R][NC];
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int c = 0; c < NC; ++c) sv[r][c] = 0.0f;
#pragma unroll 1
                for (int iter = 0; iter < NP; ++iter) {
                    const int kbx0 = 8 * v + 32 * iter;
                    if (kbx0 < NB) {
                        const int kbx = kbx0 + b0;
                        const int sidx = kbx * 4 + p;
                        const int2 w0 = gdn_q8s_ldg_evict_i2(reinterpret_cast<const int2*>(qp0 + (size_t) kbx0 * 32) + lane, l2_ef);
                        const float dw0 = __half2float(__ushort_as_half(gdn_q8s_ldg_evict_u16(dp0 + kbx, l2_ef)));
                        int2 w1 = make_int2(0, 0);
                        float dw1 = 0.0f;
                        if constexpr (R == 2) {
                            w1 = gdn_q8s_ldg_evict_i2(reinterpret_cast<const int2*>(qp1 + (size_t) kbx0 * 32) + lane, l2_ef);
                            dw1 = __half2float(__ushort_as_half(gdn_q8s_ldg_evict_u16(dp1 + kbx, l2_ef)));
                        }
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            const int2 qv = sq[c][sidx];
                            const float dv = sd[c][kbx];
                            int sumi0 = SLENDER_DP4A(w0.x, qv.x, 0);
                            sumi0 = SLENDER_DP4A(w0.y, qv.y, sumi0);
                            sv[0][c] += dw0 * dv * float(sumi0);
                            if constexpr (R == 2) {
                                int sumi1 = SLENDER_DP4A(w1.x, qv.x, 0);
                                sumi1 = SLENDER_DP4A(w1.y, qv.y, sumi1);
                                sv[1][c] += dw1 * dv * float(sumi1);
                            }
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        out[r][c] = (v == 0) ? sv[r][c] : (out[r][c] + sv[r][c]);
                    }
            }
        }

        if ((grp + grp_stride) * R >= total_rows) pdl_trigger();
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float v0 = out[0][c];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v0 += __shfl_xor_sync(0xffffffffu, v0, off, 32);
            if (lane == 0) {
                if (is_z0) z_out[(size_t) c * n_z + lr0] = v0;
                else qkv_out[(size_t) c * n_qkv + lr0] = v0;
            }
            if constexpr (R == 2) {
                float v1 = out[1][c];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) v1 += __shfl_xor_sync(0xffffffffu, v1, off, 32);
                if (lane == 0 && has_r1) {
                    if (is_z1) z_out[(size_t) c * n_z + lr1] = v1;
                    else qkv_out[(size_t) c * n_qkv + lr1] = v1;
                }
            }
        }
    }
    if (grp0 * R >= total_rows) pdl_trigger();
}

template <int NB, int NC>
__launch_bounds__(128, (NC <= 4 ? 3 : 2))
__global__ void gdn_qkv_z_q8_0_coalesced_kernel(const GdnQ80Block* __restrict__ w_qkv,
                                                const GdnQ80Block* __restrict__ w_z,
                                                const GdnQ81Block* x_,
                                                float* qkv_out_,
                                                float* z_out_,
                                                int n_qkv, int n_z) {
    static_assert(NB % 8 == 0, "gdn_qkv_z_q8_0_coalesced_kernel requires NB % 8 == 0");
    constexpr int WPB = 4;
    constexpr int R = (NC <= 4 ? 2 : 1);
    constexpr int NP = (NB + 31) / 32;  // 2 for NB=64 (N=2048), 3 for NB=80 (N=2560)
    constexpr bool USE_SMEM = (NC > 1);
    __shared__ int2 sq[USE_SMEM ? NC : 1][USE_SMEM ? NB * 4 : 1];
    __shared__ float sd[USE_SMEM ? NC : 1][USE_SMEM ? NB : 1];

    const GdnQ81Block* SLENDER_PDL_RESTRICT x = x_;
    float* SLENDER_PDL_RESTRICT qkv_out = qkv_out_;
    float* SLENDER_PDL_RESTRICT z_out = z_out_;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    bool pdl_waited = false;

    if constexpr (USE_SMEM) {
        pdl_wait();
        pdl_waited = true;
        for (int i = tid; i < NC * NB * 4; i += WPB * 32) {
            const int c = i / (NB * 4);
            const int rem = i - c * (NB * 4);
            const int b = rem >> 2;
            const int p = rem & 3;
            const GdnQ81Block* blk = x + (size_t) c * NB + b;
            const int* q = reinterpret_cast<const int*>(blk->qs);
            sq[c][rem] = make_int2(__ldg(q + 2 * p), __ldg(q + 2 * p + 1));
            if (p == 0) {
                const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
                sd[c][b] = __low2float(*reinterpret_cast<const half2*>(&dsb));
            }
        }
        __syncthreads();
    } else {
        (void) sq;
        (void) sd;
    }

    const int total_rows = n_qkv + n_z;
    const int grp0 = (int) blockIdx.x * WPB + warp;
    const int grp_stride = (int) gridDim.x * WPB;
    const int p = lane & 3;
    const int b0 = lane >> 2;

    // Zero-spill AOS fallback (R=2 for NC<=4, R=1 for NC=5..8), exact v = 0..3 / iter = 0..NP-1 order (0-ULP bit-exact).
    for (int grp = grp0; grp * R < total_rows; grp += grp_stride) {
        const int r0 = grp * R;
        const bool is_z0 = (r0 >= n_qkv);
        const int lr0 = is_z0 ? (r0 - n_qkv) : r0;
        const GdnQ80Block* ptr0 = (is_z0 ? w_z : w_qkv) + (size_t) lr0 * NB;

        bool has_r1 = false;
        bool is_z1 = is_z0;
        int lr1 = lr0;
        const GdnQ80Block* ptr1 = ptr0;
        if constexpr (R == 2) {
            const int r1 = r0 + 1;
            has_r1 = (r1 < total_rows);
            if (has_r1) {
                is_z1 = (r1 >= n_qkv);
                lr1 = is_z1 ? (r1 - n_qkv) : r1;
                ptr1 = (is_z1 ? w_z : w_qkv) + (size_t) lr1 * NB;
            }
        }

        float out[R][NC];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int c = 0; c < NC; ++c) out[r][c] = 0.0f;

#pragma unroll 1
        for (int v = 0; v < 4; ++v) {
            float sv[R][NC];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int c = 0; c < NC; ++c) sv[r][c] = 0.0f;

            GdnQ80ChunkRaw cur0, cur1;
            if (8 * v < NB) {
                cur0 = gdn_q80_load_chunk_raw(ptr0 + 8 * v, lane);
                if constexpr (R == 2) cur1 = gdn_q80_load_chunk_raw(ptr1 + 8 * v, lane);
            }
            if constexpr (!USE_SMEM) {
                if (!pdl_waited) { pdl_wait(); pdl_waited = true; }
            }

#pragma unroll 1
            for (int iter = 0; iter < NP; ++iter) {
                const int kbx0 = 8 * v + 32 * iter;
                if (kbx0 < NB) {
                    GdnQ80ChunkRaw nxt0, nxt1;
                    const int nxt_kbx0 = kbx0 + 32;
                    if (iter + 1 < NP && nxt_kbx0 < NB) {
                        nxt0 = gdn_q80_load_chunk_raw(ptr0 + nxt_kbx0, lane);
                        if constexpr (R == 2) nxt1 = gdn_q80_load_chunk_raw(ptr1 + nxt_kbx0, lane);
                    }
                    const int kbx = kbx0 + b0;
                    int v0_0, v1_0;
                    float d0_0;
                    gdn_q80_warp_decode_chunk(cur0, lane, v0_0, v1_0, d0_0);
                    int v0_1 = 0, v1_1 = 0;
                    float d0_1 = 0.0f;
                    if constexpr (R == 2) gdn_q80_warp_decode_chunk(cur1, lane, v0_1, v1_1, d0_1);

                    if constexpr (USE_SMEM) {
                        const int sidx = kbx * 4 + p;
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            const int2 qv = sq[c][sidx];
                            const float dv = sd[c][kbx];
                            int sumi0 = SLENDER_DP4A(v0_0, qv.x, 0);
                            sumi0 = SLENDER_DP4A(v1_0, qv.y, sumi0);
                            sv[0][c] += d0_0 * dv * float(sumi0);
                            if constexpr (R == 2) {
                                int sumi1 = SLENDER_DP4A(v0_1, qv.x, 0);
                                sumi1 = SLENDER_DP4A(v1_1, qv.y, sumi1);
                                sv[1][c] += d0_1 * dv * float(sumi1);
                            }
                        }
                    } else {
                        const GdnQ81Block* blk = x + kbx;
                        const int* q = reinterpret_cast<const int*>(blk->qs);
                        const int2 qv = make_int2(__ldg(q + 2 * p), __ldg(q + 2 * p + 1));
                        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
                        const float dv = __low2float(*reinterpret_cast<const half2*>(&dsb));
                        int sumi0 = SLENDER_DP4A(v0_0, qv.x, 0);
                        sumi0 = SLENDER_DP4A(v1_0, qv.y, sumi0);
                        sv[0][0] += d0_0 * dv * float(sumi0);
                        if constexpr (R == 2) {
                            int sumi1 = SLENDER_DP4A(v0_1, qv.x, 0);
                            sumi1 = SLENDER_DP4A(v1_1, qv.y, sumi1);
                            sv[1][0] += d0_1 * dv * float(sumi1);
                        }
                    }
                    if (iter + 1 < NP && nxt_kbx0 < NB) {
                        cur0 = nxt0;
                        if constexpr (R == 2) cur1 = nxt1;
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    out[r][c] = (v == 0) ? sv[r][c] : (out[r][c] + sv[r][c]);
                }
        }

        if ((grp + grp_stride) * R >= total_rows) pdl_trigger();
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float val0 = out[0][c];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) val0 += __shfl_xor_sync(0xffffffffu, val0, off, 32);
            if (lane == 0) {
                if (is_z0) z_out[(size_t) c * n_z + lr0] = val0;
                else qkv_out[(size_t) c * n_qkv + lr0] = val0;
            }
            if constexpr (R == 2) {
                float val1 = out[1][c];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) val1 += __shfl_xor_sync(0xffffffffu, val1, off, 32);
                if (lane == 0 && has_r1) {
                    if (is_z1) z_out[(size_t) c * n_z + lr1] = val1;
                    else qkv_out[(size_t) c * n_qkv + lr1] = val1;
                }
            }
        }
    }
    if (grp0 * R >= total_rows) pdl_trigger();
}

bool gdn_q80_coalesced_on() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_Q80_COALESCED");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

template <int NB, int NC>
__launch_bounds__(128, (NC <= 4 ? 4 : 2))
__global__ void gdn_qkv_z_q8_0_kernel(const GdnQ80Block* __restrict__ w_qkv,
                                      const GdnQ80Block* __restrict__ w_z,
                                      const GdnQ81Block* __restrict__ x,
                                      float* __restrict__ qkv_out,
                                      float* __restrict__ z_out,
                                      int n_qkv, int n_z) {
    constexpr int WPB = 4;
    constexpr int NP = (NB + 31) / 32;  // 2 for NB=64 (N=2048), 3 for NB=80 (N=2560)
    __shared__ int2 sq[NC][NB * 4];
    __shared__ float sd[NC][NB];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < NC * NB * 4; i += WPB * 32) {
        const int c = i / (NB * 4);
        const int rem = i - c * (NB * 4);
        const int b = rem >> 2;
        const int p = rem & 3;
        const GdnQ81Block* blk = x + (size_t) c * NB + b;
        const int* q = reinterpret_cast<const int*>(blk->qs);
        sq[c][rem] = make_int2(__ldg(q + 2 * p), __ldg(q + 2 * p + 1));
        if (p == 0) {
            const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
            sd[c][b] = __low2float(*reinterpret_cast<const half2*>(&dsb));
        }
    }
    __syncthreads();

    const int total_rows = n_qkv + n_z;
    const int row0 = (int) blockIdx.x * WPB + warp;
    const int stride = (int) gridDim.x * WPB;
    const int p = lane & 3;
    const int b0 = lane >> 2;

    for (int row = row0; row < total_rows; row += stride) {
        const bool is_z = (row >= n_qkv);
        const int local_row = is_z ? (row - n_qkv) : row;
        const GdnQ80Block* raw_row = (is_z ? w_z : w_qkv) + (size_t) local_row * NB;

        float out[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) out[c] = 0.0f;

        // Exact virtual-warp order v = 0..3, iter = 0..NP-1 -> (((s0 + s1) + s2) + s3), then warp XOR sum.
#pragma unroll 1
        for (int v = 0; v < 4; ++v) {
            float sv[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) sv[c] = 0.0f;

#pragma unroll 1
            for (int iter = 0; iter < NP; ++iter) {
                const int kbx = 8 * v + b0 + 32 * iter;
                if (kbx < NB) {
                    const GdnQ80Block* blk = raw_row + kbx;
                    const int v0 = static_cast<int>(gdn_load_u32_b2_ldg(blk->qs, 2 * p));
                    const int v1 = static_cast<int>(gdn_load_u32_b2_ldg(blk->qs, 2 * p + 1));
                    const uint16_t db = __ldg(reinterpret_cast<const uint16_t*>(&blk->d));
                    const float d0 = __half2float(*reinterpret_cast<const half*>(&db));
                    const int sidx = kbx * 4 + p;
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const int2 qv = sq[c][sidx];
                        int sumi = SLENDER_DP4A(v0, qv.x, 0);
                        sumi = SLENDER_DP4A(v1, qv.y, sumi);
                        sv[c] += d0 * sd[c][kbx] * float(sumi);
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                out[c] = (v == 0) ? sv[c] : (out[c] + sv[c]);
            }
        }

#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float val = out[c];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                val += __shfl_xor_sync(0xffffffffu, val, off, 32);
            }
            if (lane == 0) {
                if (is_z) z_out[(size_t) c * n_z + local_row] = val;
                else qkv_out[(size_t) c * n_qkv + local_row] = val;
            }
        }
    }
}

int gdn_sm_count_cached() {
    static int per_dev[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 32;
    }
    if (per_dev[dev] == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
            (void) cudaGetLastError();
            sms = 32;
        }
        per_dev[dev] = sms;
    }
    return per_dev[dev];
}

template <int NB, int NC>
void launch_gdn_qkv_z_coalesced(const GdnQ80Block* w_qkv, const GdnQ80Block* w_z, const GdnQ81Block* x,
                                float* qkv_out, float* z_out, int n_qkv, int n_z, int sms, int total_blocks,
                                cudaStream_t cs) {
    // Persistent 1-wave grid: query actual hardware residency per SM (clamped to <= 8 for NC<=4, <= 4 for NC=5..8)
    // so grid = sms * occ is always an exact multiple of sms and never spills into a partial 2nd wave or 2x SMEM
    // staging prologue (e.g. eliminates 180+60 / 120+120 wave tails on 60-SM sm_89 and 216+72 / 108+36 on 36-SM sm_120).
    constexpr int kMaxMult = (NC <= 4 ? 8 : 4);
    static int occ_per_dev[64] = {};
    int occ = kMaxMult;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
        if (occ_per_dev[dev] == 0) {
            int b = 0;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &b, reinterpret_cast<const void*>(gdn_qkv_z_q8_0_coalesced_kernel<NB, NC>), 128, 0) !=
                    cudaSuccess ||
                b <= 0) {
                (void) cudaGetLastError();
                b = (NC <= 4 ? 4 : 2);
            }
            occ_per_dev[dev] = b < kMaxMult ? b : kMaxMult;
        }
        occ = occ_per_dev[dev];
    } else {
        (void) cudaGetLastError();
    }
    const int target = sms * occ;
    const unsigned grid = (unsigned) (total_blocks < target ? total_blocks : target);
#if !defined(__HIPCC__)
    launch_pdl(gdn_qkv_z_q8_0_coalesced_kernel<NB, NC>, dim3(grid), dim3(128), 0, cs,
               w_qkv, w_z, x, qkv_out, z_out, n_qkv, n_z);
#else
    gdn_qkv_z_q8_0_coalesced_kernel<NB, NC><<<grid, 128, 0, cs>>>(w_qkv, w_z, x, qkv_out, z_out, n_qkv, n_z);
#endif
}

template <int NB, int NC>
void launch_gdn_qkv_z_q8s(const int8_t* q_qkv, const uint16_t* d_qkv,
                          const int8_t* q_z, const uint16_t* d_z, const GdnQ81Block* x,
                          float* qkv_out, float* z_out, int n_qkv, int n_z, int sms, cudaStream_t cs) {
    constexpr int R = (NC <= 4 ? 2 : 1);
    const int total_blocks = (n_qkv + n_z + (4 * R - 1)) / (4 * R);
    constexpr int kMaxMult = (NC <= 4 ? 8 : 4);
    static int occ_per_dev[64] = {};
    int occ = kMaxMult;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
        if (occ_per_dev[dev] == 0) {
            int b = 0;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &b, reinterpret_cast<const void*>(gdn_qkv_z_q8s_kernel<NB, NC, R>), 128, 0) != cudaSuccess ||
                b <= 0) {
                (void) cudaGetLastError();
                b = (NC <= 4 ? 4 : 2);
            }
            occ_per_dev[dev] = b < kMaxMult ? b : kMaxMult;
        }
        occ = occ_per_dev[dev];
    } else {
        (void) cudaGetLastError();
    }
    const int target = sms * occ;
    const unsigned grid = (unsigned) (total_blocks < target ? total_blocks : target);
#if !defined(__HIPCC__)
    launch_pdl(gdn_qkv_z_q8s_kernel<NB, NC, R>, dim3(grid), dim3(128), 0, cs,
               q_qkv, d_qkv, q_z, d_z, x, qkv_out, z_out, n_qkv, n_z);
#else
    gdn_qkv_z_q8s_kernel<NB, NC, R><<<grid, 128, 0, cs>>>(q_qkv, d_qkv, q_z, d_z, x, qkv_out, z_out, n_qkv, n_z);
#endif
}

template <int NB>
void dispatch_gdn_qkv_z_nb(const GdnQ80Block* w_qkv, const GdnQ80Block* w_z, const GdnQ81Block* x,
                           float* qkv_out, float* z_out, int n_qkv, int n_z, int ncols, cudaStream_t cs) {
    const int sms = gdn_sm_count_cached();
    Q8SoaView sq{}, sz{};
    if (gdn_q80_coalesced_on() &&
        native_q8_0_soa_lookup(w_qkv, sq) && native_q8_0_soa_lookup(w_z, sz) &&
        sq.n_in == NB * 32 && sq.n_out == n_qkv && sz.n_in == NB * 32 && sz.n_out == n_z &&
        ((uintptr_t) sq.qs & 15u) == 0 && ((uintptr_t) sz.qs & 15u) == 0) {
        switch (ncols) {
            case 1: launch_gdn_qkv_z_q8s<NB, 1>(sq.qs, sq.d, sz.qs, sz.d, x, qkv_out, z_out, n_qkv, n_z, sms, cs); break;
            case 2: launch_gdn_qkv_z_q8s<NB, 2>(sq.qs, sq.d, sz.qs, sz.d, x, qkv_out, z_out, n_qkv, n_z, sms, cs); break;
            case 3: launch_gdn_qkv_z_q8s<NB, 3>(sq.qs, sq.d, sz.qs, sz.d, x, qkv_out, z_out, n_qkv, n_z, sms, cs); break;
            case 4: launch_gdn_qkv_z_q8s<NB, 4>(sq.qs, sq.d, sz.qs, sz.d, x, qkv_out, z_out, n_qkv, n_z, sms, cs); break;
            case 5: launch_gdn_qkv_z_q8s<NB, 5>(sq.qs, sq.d, sz.qs, sz.d, x, qkv_out, z_out, n_qkv, n_z, sms, cs); break;
            case 6: launch_gdn_qkv_z_q8s<NB, 6>(sq.qs, sq.d, sz.qs, sz.d, x, qkv_out, z_out, n_qkv, n_z, sms, cs); break;
            case 7: launch_gdn_qkv_z_q8s<NB, 7>(sq.qs, sq.d, sz.qs, sz.d, x, qkv_out, z_out, n_qkv, n_z, sms, cs); break;
            default: launch_gdn_qkv_z_q8s<NB, 8>(sq.qs, sq.d, sz.qs, sz.d, x, qkv_out, z_out, n_qkv, n_z, sms, cs); break;
        }
        return;
    }
    const bool aligned4 = (((uintptr_t) w_qkv & 3u) == 0) && (((uintptr_t) w_z & 3u) == 0);
    if (gdn_q80_coalesced_on() && aligned4) {
        const int r_aos = (ncols <= 4 ? 2 : 1);
        const int total_blocks = (n_qkv + n_z + (4 * r_aos - 1)) / (4 * r_aos);
        switch (ncols) {
            case 1: launch_gdn_qkv_z_coalesced<NB, 1>(w_qkv, w_z, x, qkv_out, z_out, n_qkv, n_z, sms, total_blocks, cs); break;
            case 2: launch_gdn_qkv_z_coalesced<NB, 2>(w_qkv, w_z, x, qkv_out, z_out, n_qkv, n_z, sms, total_blocks, cs); break;
            case 3: launch_gdn_qkv_z_coalesced<NB, 3>(w_qkv, w_z, x, qkv_out, z_out, n_qkv, n_z, sms, total_blocks, cs); break;
            case 4: launch_gdn_qkv_z_coalesced<NB, 4>(w_qkv, w_z, x, qkv_out, z_out, n_qkv, n_z, sms, total_blocks, cs); break;
            case 5: launch_gdn_qkv_z_coalesced<NB, 5>(w_qkv, w_z, x, qkv_out, z_out, n_qkv, n_z, sms, total_blocks, cs); break;
            case 6: launch_gdn_qkv_z_coalesced<NB, 6>(w_qkv, w_z, x, qkv_out, z_out, n_qkv, n_z, sms, total_blocks, cs); break;
            case 7: launch_gdn_qkv_z_coalesced<NB, 7>(w_qkv, w_z, x, qkv_out, z_out, n_qkv, n_z, sms, total_blocks, cs); break;
            default: launch_gdn_qkv_z_coalesced<NB, 8>(w_qkv, w_z, x, qkv_out, z_out, n_qkv, n_z, sms, total_blocks, cs); break;
        }
        return;
    }
    const int target = sms * (ncols <= 4 ? 8 : 4);
    const int total_blocks = (n_qkv + n_z + 3) / 4;
    const unsigned grid = (unsigned) (total_blocks < target ? total_blocks : target);
    switch (ncols) {
        case 1: gdn_qkv_z_q8_0_kernel<NB, 1><<<grid, 128, 0, cs>>>(w_qkv, w_z, x, qkv_out, z_out, n_qkv, n_z); break;
        case 2: gdn_qkv_z_q8_0_kernel<NB, 2><<<grid, 128, 0, cs>>>(w_qkv, w_z, x, qkv_out, z_out, n_qkv, n_z); break;
        case 3: gdn_qkv_z_q8_0_kernel<NB, 3><<<grid, 128, 0, cs>>>(w_qkv, w_z, x, qkv_out, z_out, n_qkv, n_z); break;
        case 4: gdn_qkv_z_q8_0_kernel<NB, 4><<<grid, 128, 0, cs>>>(w_qkv, w_z, x, qkv_out, z_out, n_qkv, n_z); break;
        case 5: gdn_qkv_z_q8_0_kernel<NB, 5><<<grid, 128, 0, cs>>>(w_qkv, w_z, x, qkv_out, z_out, n_qkv, n_z); break;
        case 6: gdn_qkv_z_q8_0_kernel<NB, 6><<<grid, 128, 0, cs>>>(w_qkv, w_z, x, qkv_out, z_out, n_qkv, n_z); break;
        case 7: gdn_qkv_z_q8_0_kernel<NB, 7><<<grid, 128, 0, cs>>>(w_qkv, w_z, x, qkv_out, z_out, n_qkv, n_z); break;
        default: gdn_qkv_z_q8_0_kernel<NB, 8><<<grid, 128, 0, cs>>>(w_qkv, w_z, x, qkv_out, z_out, n_qkv, n_z); break;
    }
}

}  // namespace

void fused_gdn_conv_l2(float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, void* stream) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || qk_heads < 0 || qk_heads > channels / S) {
        std::fprintf(stderr, "fused_gdn_conv_l2: invalid arguments\n");
        std::exit(1);
    }
    gdn_conv_l2_kernel<<<(unsigned) (channels / S), S, 0, (cudaStream_t) stream>>>(history, qkv, conv_w, h, qk_heads, eps);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "fused_gdn_conv_l2: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

void fused_gdn_ab(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, void* stream) {
    if (!x || !w_alpha || !w_beta || !dt || !ssm_a || !gate || !beta || n_embd % 8 != 0 || h_v <= 0) {
        std::fprintf(stderr, "fused_gdn_ab: invalid arguments\n");
        std::exit(1);
    }
    gdn_ab_kernel<<<(unsigned) ((2 * h_v + 7) / 8), 256, 0, (cudaStream_t) stream>>>(x, w_alpha, w_beta, dt, ssm_a, gate,
                                                                                     beta, n_embd, h_v);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "fused_gdn_ab: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

namespace {
template <bool SILU>
void step_norm(float* state, const float* q, const float* k, const float* v, const float* gate, const float* beta,
               const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, void* stream,
               bool state_bf16) {
    if (!state || !q || !k || !v || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v <= 0 || h_v % h_k) {
        std::fprintf(stderr, "fused_gdn_step_norm: invalid arguments\n");
        std::exit(1);
    }
    if (state_bf16) {
        gdn_step_norm_regdirect_kernel<uint16_t, SILU><<<(unsigned) h_v, 256, 0, (cudaStream_t) stream>>>(
            reinterpret_cast<uint16_t*>(state), q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v);
    } else {
        gdn_step_norm_kernel<SILU><<<(unsigned) h_v, dim3(S, RG), 0, (cudaStream_t) stream>>>(
            state, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gdn_step_norm: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
}  // namespace

void fused_gdn_step_norm(float* state, const float* q, const float* k, const float* v, const float* gate,
                         const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k, int h_v,
                         void* stream, bool state_bf16) {
    step_norm<false>(state, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v, stream, state_bf16);
}

void fused_gdn_step_norm_silu(float* state, const float* q, const float* k, const float* v, const float* gate,
                              const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k,
                              int h_v, void* stream, bool state_bf16) {
    step_norm<true>(state, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v, stream, state_bf16);
}

void fused_gdn_step_norm_regdirect(void* state, const float* q, const float* k, const float* v, const float* gate,
                                   const float* beta, const float* z, const float* gamma, float eps, float* y,
                                   int h_k, int h_v, void* stream, bool state_bf16, bool silu) {
    if (!state || !q || !k || !v || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v <= 0 || h_v % h_k) {
        std::fprintf(stderr, "fused_gdn_step_norm_regdirect: invalid arguments\n");
        std::exit(1);
    }
    cudaStream_t cs = (cudaStream_t) stream;
    if (state_bf16) {
        if (silu) gdn_step_norm_regdirect_kernel<uint16_t, true><<<(unsigned) h_v, 256, 0, cs>>>(
            static_cast<uint16_t*>(state), q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v);
        else gdn_step_norm_regdirect_kernel<uint16_t, false><<<(unsigned) h_v, 256, 0, cs>>>(
            static_cast<uint16_t*>(state), q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v);
    } else {
        if (silu) gdn_step_norm_regdirect_kernel<float, true><<<(unsigned) h_v, 256, 0, cs>>>(
            static_cast<float*>(state), q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v);
        else gdn_step_norm_regdirect_kernel<float, false><<<(unsigned) h_v, 256, 0, cs>>>(
            static_cast<float*>(state), q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gdn_step_norm_regdirect: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

uint64_t replay_ssm_buf_bytes(int h_k, int h_v, int max_steps) {
    if (h_k <= 0 || h_v <= 0 || max_steps <= 0) return 0;
    auto a256 = [](uint64_t n) { return (n + 255ull) & ~255ull; };
    uint64_t n = 0;
    n += a256((uint64_t) max_steps * (uint64_t) h_k * S * sizeof(float));
    n += a256((uint64_t) max_steps * (uint64_t) h_v * S * sizeof(float));
    n += a256((uint64_t) max_steps * (uint64_t) h_v * sizeof(float));
    return n;
}

uint64_t replay_ssm_buf_init(int h_k, int h_v, void* base, ReplaySsmBuf& buf, int max_steps) {
    buf = ReplaySsmBuf{};
    if (!base || h_k <= 0 || h_v <= 0 || max_steps <= 0 || max_steps > kReplaySsmMaxSteps) return 0;
    auto a256 = [](uint64_t n) { return (n + 255ull) & ~255ull; };
    uint8_t* p = static_cast<uint8_t*>(base);
    uint64_t off = 0;
    auto take = [&](uint64_t bytes) -> float* {
        float* r = reinterpret_cast<float*>(p + off);
        off += a256(bytes);
        return r;
    };
    buf.k_buf = take((uint64_t) max_steps * (uint64_t) h_k * S * sizeof(float));
    buf.corr_buf = take((uint64_t) max_steps * (uint64_t) h_v * S * sizeof(float));
    buf.gate_buf = take((uint64_t) max_steps * (uint64_t) h_v * sizeof(float));
    buf.h_k = h_k;
    buf.h_v = h_v;
    buf.max_steps = max_steps;
    return off;
}

void fused_gdn_replay_step(const void* state, ReplaySsmBuf buf, int step_idx, const float* q, const float* k,
                           const float* v, const float* gate, const float* beta, const float* z, const float* gamma,
                           float eps, float* y, int h_k, int h_v, void* stream, bool state_bf16, bool silu) {
    if (!state || !buf.k_buf || !buf.corr_buf || !buf.gate_buf || !q || !k || !v || !gate || !beta || !z ||
        !gamma || !y || h_k <= 0 || h_v <= 0 || h_v % h_k != 0 ||
        step_idx < 0 || step_idx >= buf.max_steps || buf.max_steps > kReplaySsmMaxSteps) {
        std::fprintf(stderr, "fused_gdn_replay_step: invalid arguments (step_idx=%d, max=%d)\n",
                     step_idx, buf.max_steps);
        std::exit(1);
    }
    cudaStream_t cs = (cudaStream_t) stream;
    if (state_bf16) {
        if (silu) gdn_replay_step_kernel<uint16_t, true><<<(unsigned) h_v, 256, 0, cs>>>(
            static_cast<const uint16_t*>(state), buf, step_idx, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v);
        else gdn_replay_step_kernel<uint16_t, false><<<(unsigned) h_v, 256, 0, cs>>>(
            static_cast<const uint16_t*>(state), buf, step_idx, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v);
    } else {
        if (silu) gdn_replay_step_kernel<float, true><<<(unsigned) h_v, 256, 0, cs>>>(
            static_cast<const float*>(state), buf, step_idx, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v);
        else gdn_replay_step_kernel<float, false><<<(unsigned) h_v, 256, 0, cs>>>(
            static_cast<const float*>(state), buf, step_idx, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gdn_replay_step: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void fused_gdn_replay_flush(void* state, ReplaySsmBuf buf, int n_steps, void* stream, bool state_bf16,
                            const int32_t* n_steps_dev) {
    if (!n_steps_dev && n_steps <= 0) return;
    if (!state || !buf.k_buf || !buf.corr_buf || !buf.gate_buf || buf.h_k <= 0 || buf.h_v <= 0 ||
        buf.h_v % buf.h_k != 0 || buf.max_steps <= 0 || buf.max_steps > kReplaySsmMaxSteps) {
        std::fprintf(stderr, "fused_gdn_replay_flush: invalid arguments\n");
        std::exit(1);
    }
    cudaStream_t cs = (cudaStream_t) stream;
    const dim3 grid((unsigned) buf.h_v, 4u);
    if (state_bf16) {
        gdn_replay_flush_kernel<uint16_t><<<grid, 128, 0, cs>>>(
            static_cast<uint16_t*>(state), buf, n_steps, n_steps_dev);
    } else {
        gdn_replay_flush_kernel<float><<<grid, 128, 0, cs>>>(
            static_cast<float*>(state), buf, n_steps, n_steps_dev);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gdn_replay_flush: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

bool fused_gdn_qkv_z_q8_0_supported(int n_in, int ncols) noexcept {
    return (n_in == 2048 || n_in == 2560) && ncols >= 1 && ncols <= 8;
}

void fused_gdn_qkv_z_q8_0(const void* w_qkv, const void* w_z, const void* x_q8_1,
                          float* qkv_out, float* z_out,
                          int n_in, int n_qkv, int n_z, int ncols, void* stream) {
    if (!w_qkv || !w_z || !x_q8_1 || !qkv_out || !z_out || !stream ||
        n_qkv <= 0 || n_z <= 0 || !fused_gdn_qkv_z_q8_0_supported(n_in, ncols)) {
        std::fprintf(stderr, "fused_gdn_qkv_z_q8_0: invalid arguments (n_in=%d, n_qkv=%d, n_z=%d, ncols=%d)\n",
                     n_in, n_qkv, n_z, ncols);
        std::exit(1);
    }
    const auto* wq = static_cast<const GdnQ80Block*>(w_qkv);
    const auto* wz = static_cast<const GdnQ80Block*>(w_z);
    const auto* x = static_cast<const GdnQ81Block*>(x_q8_1);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (n_in == 2048) {
        dispatch_gdn_qkv_z_nb<64>(wq, wz, x, qkv_out, z_out, n_qkv, n_z, ncols, cs);
    } else {
        dispatch_gdn_qkv_z_nb<80>(wq, wz, x, qkv_out, z_out, n_qkv, n_z, ncols, cs);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gdn_qkv_z_q8_0: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace slender::kernels
