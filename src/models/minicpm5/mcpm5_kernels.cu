// MiniCPM5 CUDA kernels: 100% pure Q8_0 primary, sm_80+ portable (Ada sm_89 & Blackwell sm_120),
// 0-ULP bit-exact M=1 vs M=2..8 decode/verify, CUDA-graph-capturable (zero host syncs),
// plus grouped Q8_0 INT8 Tensor-Core MoE & dense prefill.

#include "mcpm5_kernels.hpp"
#include "mcpm5_quant.cuh"

#include "slender/core/emulate.hpp"
#include "slender/kernels/iq_kernels.hpp"
#include "slender/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace slender::mcpm5gpu {
namespace {

// ---------------------------------------------------------------------------------------------------------------
// Common block layouts & device primitives
// ---------------------------------------------------------------------------------------------------------------
struct Q8_1Blk {
    __half d;
    __half s;
    int8_t qs[32];
};
static_assert(sizeof(Q8_1Blk) == kQ81BlockBytes, "Q8_1Blk must be 36 bytes");

struct VerifyExpertGroup {
    int32_t expert;
    int32_t cnt;      // 1..4
    int32_t jobs[4];  // flat job index t * kTopK + r
    int32_t toks[4];  // token index t (0..ncols-1)
};

struct SegArgs {
    OutSeg seg[kMaxSegs];
    int n_segs;
};

constexpr float kInvSqrtHd = 0.08838834764831844f;  // 1 / sqrt(128)
constexpr float kFlashNegInf = -1e30f;
constexpr int kFlashWarps = 8;

__host__ __device__ __forceinline__ size_t align256(size_t v) {
    return (v + 255u) & ~static_cast<size_t>(255u);
}

__device__ __forceinline__ float warp_sum_down(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_sum_xor(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max_xor(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ int load_i32_b2(const void* p) {
    const uint16_t* u = reinterpret_cast<const uint16_t*>(p);
    return static_cast<int>(static_cast<uint32_t>(__ldg(u)) | (static_cast<uint32_t>(__ldg(u + 1)) << 16));
}

__device__ __forceinline__ int clamp_i8(int q) {
    return q < -128 ? -128 : (q > 127 ? 127 : q);
}

/// Write one 32-value Q8_1Blk from 32 warp lanes (lane `l` holds `v`).
__device__ __forceinline__ void warp_store_q8_1(float v, Q8_1Blk* dst, int lane) {
    const float amax = warp_max_xor(fabsf(v));
    const float sum = warp_sum_xor(v);
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
    if (lane == 0) {
        const __half2 ds = __floats2half2_rn(d, sum);
        *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(&ds);
    }
    const int q = clamp_i8(__float2int_rn(v * inv_d));
    dst->qs[lane] = static_cast<int8_t>(q);
}

/// Coalesced 4-element Q8_0 KV load across 32 lanes (4 blocks x 34 B = 136 B per KV head).
__device__ __forceinline__ void q8_0_load4(const uint8_t* __restrict__ row, int kvh, int lane,
                                           float& v0, float& v1, float& v2, float& v3) {
    const uint8_t* b = row + static_cast<size_t>(kvh * 4 + (lane >> 3)) * kQ8BlockBytes;
    const float d = __half2float(__ldg(reinterpret_cast<const __half*>(b)));
    const uint16_t* q2 = reinterpret_cast<const uint16_t*>(b + 2 + ((lane & 7) << 2));
    const uint16_t w0 = __ldg(q2 + 0);
    const uint16_t w1 = __ldg(q2 + 1);
    v0 = d * static_cast<float>(static_cast<int8_t>(w0 & 0xFFu));
    v1 = d * static_cast<float>(static_cast<int8_t>(w0 >> 8));
    v2 = d * static_cast<float>(static_cast<int8_t>(w1 & 0xFFu));
    v3 = d * static_cast<float>(static_cast<int8_t>(w1 >> 8));
}

[[maybe_unused]] __device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

[[maybe_unused]] __device__ __forceinline__ void cp_async16_cg(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr(dst)), "l"(src));
#else
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}

[[maybe_unused]] __device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
[[maybe_unused]] __device__ __forceinline__ void cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

[[maybe_unused]] __device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
#else
    r0 = r1 = r2 = r3 = 0u;
    (void) addr;
#endif
}

[[maybe_unused]] __device__ __forceinline__ void mma_s8_k32(int& d0, int& d1, int& d2, int& d3,
                                           uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                           uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int z = 0;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                   "r"(z), "r"(z), "r"(z), "r"(z));
#else
    d0 = d1 = d2 = d3 = 0;
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// 1. Embedding gather (Q8_0, 4 threads per 34B block -> reads each block once over PCIe)
// ---------------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
embed_rows_q8_0_kernel(const uint8_t* __restrict__ table, size_t row_bytes,
                       const int32_t* __restrict__ d_toks, int nb, float* __restrict__ out) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int32_t tok = d_toks[t];
    const uint8_t* rp = table + static_cast<size_t>(tok) * row_bytes;
    float4* o4 = reinterpret_cast<float4*>(out + static_cast<size_t>(t) * static_cast<size_t>(nb << 5));
    const int total_q = nb * 4;
    const int loop_end = (total_q + 31) & ~31;

    for (int idx = tid; idx < loop_end; idx += static_cast<int>(blockDim.x)) {
        const bool valid = (idx < total_q);
        const int b = idx >> 2;
        const int q = idx & 3;
        const uint8_t* bp = rp + static_cast<size_t>(b) * kQ8BlockBytes;
        float d = (valid && q == 0) ? __half2float(*reinterpret_cast<const __half*>(bp)) : 0.0f;
        d = __shfl_sync(0xFFFFFFFFu, d, tid & ~3);
        if (valid) {
            const uint16_t* qp = reinterpret_cast<const uint16_t*>(bp + 2 + q * 8);
            const uint16_t u0 = qp[0], u1 = qp[1], u2 = qp[2], u3 = qp[3];
            o4[2 * idx + 0] = make_float4(static_cast<float>(static_cast<int8_t>(u0 & 0xFFu)) * d,
                                          static_cast<float>(static_cast<int8_t>(u0 >> 8)) * d,
                                          static_cast<float>(static_cast<int8_t>(u1 & 0xFFu)) * d,
                                          static_cast<float>(static_cast<int8_t>(u1 >> 8)) * d);
            o4[2 * idx + 1] = make_float4(static_cast<float>(static_cast<int8_t>(u2 & 0xFFu)) * d,
                                          static_cast<float>(static_cast<int8_t>(u2 >> 8)) * d,
                                          static_cast<float>(static_cast<int8_t>(u3 & 0xFFu)) * d,
                                          static_cast<float>(static_cast<int8_t>(u3 >> 8)) * d);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 2. Row-invariant RMSNorm (FP32, plus optional fused Q8_1 quantize)
// ---------------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
rmsnorm_f32_kernel(const float* __restrict__ x, const float* __restrict__ w,
                   float* __restrict__ out, int ncols, int K, float eps) {
    const int col = static_cast<int>(blockIdx.x);
    if (col >= ncols) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const float* xc = x + static_cast<size_t>(col) * K;
    float* yc = out + static_cast<size_t>(col) * K;

    __shared__ float sh_red[8];
    const bool vec4_ok = ((K & 3) == 0) &&
                         ((((uintptr_t) xc | (uintptr_t) yc | (uintptr_t) w) & 15u) == 0);

    if (vec4_ok && K <= 4096) {
        const int n4 = K >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xc);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(yc);
        float4 vx[4];
        float ss = 0.0f;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i = it * 256 + tid;
            if (i < n4) {
                const float4 v = x4[i];
                vx[it] = v;
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        ss = warp_sum_down(ss);
        if (lane == 0) sh_red[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float bss = (lane < 8) ? sh_red[lane] : 0.0f;
            bss = warp_sum_down(bss);
            if (lane == 0) sh_red[0] = 1.0f / sqrtf(bss / static_cast<float>(K) + eps);
        }
        __syncthreads();
        const float inv = sh_red[0];
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i = it * 256 + tid;
            if (i < n4) {
                const float4 v = vx[it];
                if (w4 != nullptr) {
                    const float4 wv = __ldg(w4 + i);
                    y4[i] = make_float4((v.x * inv) * wv.x, (v.y * inv) * wv.y,
                                        (v.z * inv) * wv.z, (v.w * inv) * wv.w);
                } else {
                    y4[i] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
                }
            }
        }
        return;
    }

    float ss = 0.0f;
    for (int i = tid; i < K; i += 256) {
        const float v = xc[i];
        ss += v * v;
    }
    ss = warp_sum_down(ss);
    if (lane == 0) sh_red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float bss = (lane < 8) ? sh_red[lane] : 0.0f;
        bss = warp_sum_down(bss);
        if (lane == 0) sh_red[0] = 1.0f / sqrtf(bss / static_cast<float>(K) + eps);
    }
    __syncthreads();
    const float inv = sh_red[0];
    if (w != nullptr) {
        for (int i = tid; i < K; i += 256) yc[i] = (xc[i] * inv) * w[i];
    } else {
        for (int i = tid; i < K; i += 256) yc[i] = xc[i] * inv;
    }
}

__global__ void __launch_bounds__(256)
rmsnorm_f32_q8_1_kernel(const float* __restrict__ x, const float* __restrict__ w,
                        float* __restrict__ out_f32, Q8_1Blk* __restrict__ out_q8,
                        int ncols, int K, float eps) {
    const int col = static_cast<int>(blockIdx.x);
    if (col >= ncols) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int grp = tid >> 3, sub = tid & 7;
    const int nb = K >> 5;

    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(col) * K);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* y4 = out_f32 ? reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(col) * K) : nullptr;
    Q8_1Blk* qrow = out_q8 ? (out_q8 + static_cast<size_t>(col) * nb) : nullptr;

    __shared__ float sh_red[8];
    if (nb <= 128) {
        float4 vx[4];
        float ss = 0.0f;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int blk = it * 32 + grp;
            if (blk < nb) {
                const float4 v = x4[it * 256 + tid];
                vx[it] = v;
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        ss = warp_sum_down(ss);
        if (lane == 0) sh_red[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float bss = (lane < 8) ? sh_red[lane] : 0.0f;
            bss = warp_sum_down(bss);
            if (lane == 0) sh_red[0] = 1.0f / sqrtf(bss / static_cast<float>(K) + eps);
        }
        __syncthreads();
        const float inv = sh_red[0];

#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int blk = it * 32 + grp;
            const bool active = (blk < nb);
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (active) {
                v = vx[it];
                if (w4 != nullptr) {
                    const float4 wv = __ldg(w4 + it * 256 + tid);
                    v.x = (v.x * inv) * wv.x;
                    v.y = (v.y * inv) * wv.y;
                    v.z = (v.z * inv) * wv.z;
                    v.w = (v.w * inv) * wv.w;
                } else {
                    v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
                }
                if (y4 != nullptr) y4[it * 256 + tid] = v;
            }
            if (qrow != nullptr) {
                float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                float sum = v.x + v.y + v.z + v.w;
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4);
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
                if (active) {
                    const float d = amax * (1.0f / 127.0f);
                    const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
                    Q8_1Blk* dst = qrow + blk;
                    if (sub == 0) {
                        const __half2 ds = __floats2half2_rn(d, sum);
                        *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(&ds);
                    }
                    const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.x * inv_d))));
                    const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.y * inv_d))));
                    const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.z * inv_d))));
                    const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.w * inv_d))));
                    *reinterpret_cast<uint32_t*>(dst->qs + sub * 4) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                }
            }
        }
        return;
    }

    const int n_iters = (nb + 31) >> 5;
    float ss = 0.0f;
    for (int it = 0; it < n_iters; ++it) {
        const int blk = it * 32 + grp;
        if (blk < nb) {
            const float4 v = x4[it * 256 + tid];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    ss = warp_sum_down(ss);
    if (lane == 0) sh_red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float bss = (lane < 8) ? sh_red[lane] : 0.0f;
        bss = warp_sum_down(bss);
        if (lane == 0) sh_red[0] = 1.0f / sqrtf(bss / static_cast<float>(K) + eps);
    }
    __syncthreads();
    const float inv = sh_red[0];

    for (int it = 0; it < n_iters; ++it) {
        const int blk = it * 32 + grp;
        const bool active = (blk < nb);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (active) {
            v = x4[it * 256 + tid];
            if (w4 != nullptr) {
                const float4 wv = __ldg(w4 + it * 256 + tid);
                v.x = (v.x * inv) * wv.x;
                v.y = (v.y * inv) * wv.y;
                v.z = (v.z * inv) * wv.z;
                v.w = (v.w * inv) * wv.w;
            } else {
                v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
            }
            if (y4 != nullptr) y4[it * 256 + tid] = v;
        }
        if (qrow != nullptr) {
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            float sum = v.x + v.y + v.z + v.w;
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4);
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
            if (active) {
                const float d = amax * (1.0f / 127.0f);
                const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
                Q8_1Blk* dst = qrow + blk;
                if (sub == 0) {
                    const __half2 ds = __floats2half2_rn(d, sum);
                    *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(&ds);
                }
                const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.x * inv_d))));
                const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.y * inv_d))));
                const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.z * inv_d))));
                const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.w * inv_d))));
                *reinterpret_cast<uint32_t*>(dst->qs + sub * 4) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 3. Vectorized Q8_1 quantization (8 lanes per 32-element block, 36 B GGML block_q8_1)
// ---------------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
quantize_q8_1_kernel(const float* __restrict__ x, Q8_1Blk* __restrict__ xq, int ncols, int K) {
    const int nb = K >> 5;
    const int col = static_cast<int>(blockIdx.y);
    const int blk = static_cast<int>(blockIdx.x) * 32 + (static_cast<int>(threadIdx.x) >> 3);
    const int sub = static_cast<int>(threadIdx.x) & 7;
    if (col >= ncols) return;

    const bool active = (blk < nb);
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active) {
        const float* src = x + static_cast<size_t>(col) * K + (blk << 5) + (sub << 2);
        v = *reinterpret_cast<const float4*>(src);
    }
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    float sum = v.x + v.y + v.z + v.w;
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);

    if (active) {
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
        Q8_1Blk* dst = xq + static_cast<size_t>(col) * nb + blk;
        if (sub == 0) {
            const __half2 ds = __floats2half2_rn(d, sum);
            *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(&ds);
        }
        const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.x * inv_d))));
        const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.y * inv_d))));
        const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.z * inv_d))));
        const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.w * inv_d))));
        *reinterpret_cast<uint32_t*>(dst->qs + sub * 4) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 4. Row-invariant Q8_0 x Q8_1 dp4a GEMV (0-ULP bit-exact M=1 vs M=2..8)
// ---------------------------------------------------------------------------------------------------------------
template <int MaxC, bool HasSegs>
__global__ void __launch_bounds__(128)
gemv_q8_multi_kernel(const uint8_t* __restrict__ w_q8, const Q8_1Blk* __restrict__ xq,
                     float* __restrict__ y, SegArgs segs,
                     int nrows, int K, int ncols, int col_off) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= nrows) return;

    const int nb = K >> 5;
    const int nb_up = (nb + 7) & ~7;
    const size_t row_bytes = static_cast<size_t>(nb) * kQ8BlockBytes;
    const uint8_t* wrow = w_q8 + static_cast<size_t>(row) * row_bytes;

    const int sub = lane & 3;
    const int blk0 = lane >> 2;  // 0..7
    const int bcast_src = lane & ~3;

    float acc[MaxC];
#pragma unroll
    for (int c = 0; c < MaxC; ++c) acc[c] = 0.0f;

    for (int b = blk0; b < nb_up; b += 8) {
        const bool active = (b < nb);
        const uint8_t* bp = wrow + static_cast<size_t>(b) * kQ8BlockBytes;
        float dw = (active && sub == 0) ? __half2float(__ldg(reinterpret_cast<const __half*>(bp))) : 0.0f;
        dw = __shfl_sync(0xFFFFFFFFu, dw, bcast_src);
        int w0 = 0, w1 = 0;
        if (active) {
            w0 = load_i32_b2(bp + 2 + sub * 8);
            w1 = load_i32_b2(bp + 6 + sub * 8);
        }
#pragma unroll
        for (int c = 0; c < MaxC; ++c) {
            if (c < ncols) {
                const Q8_1Blk* xb = xq + static_cast<size_t>(col_off + c) * nb + b;
                float dx = (active && sub == 0) ? __half2float(__ldg(&xb->d)) : 0.0f;
                dx = __shfl_sync(0xFFFFFFFFu, dx, bcast_src);
                if (active) {
                    const int x0 = __ldg(reinterpret_cast<const int*>(xb->qs + sub * 8));
                    const int x1 = __ldg(reinterpret_cast<const int*>(xb->qs + sub * 8 + 4));
                    int dp = MCPM5_DP4A(w0, x0, 0);
                    dp = MCPM5_DP4A(w1, x1, dp);
                    acc[c] = fmaf(static_cast<float>(dp), __fmul_rn(dw, dx), acc[c]);
                }
            }
        }
    }

    float* dst_base = y;
    int dst_rows = nrows;
    int dst_local_row = row;
    if constexpr (HasSegs) {
        dst_base = segs.seg[0].dst;
        dst_rows = segs.seg[0].rows;
        dst_local_row = row - segs.seg[0].row0;
#pragma unroll
        for (int si = 1; si < kMaxSegs; ++si) {
            if (si < segs.n_segs && row >= segs.seg[si].row0) {
                dst_base = segs.seg[si].dst;
                dst_rows = segs.seg[si].rows;
                dst_local_row = row - segs.seg[si].row0;
            }
        }
    }

#pragma unroll
    for (int c = 0; c < MaxC; ++c) {
        if (c < ncols) {
            const float s = warp_sum_down(acc[c]);
            if (lane == 0 && dst_base != nullptr && dst_local_row >= 0 && dst_local_row < dst_rows) {
                dst_base[static_cast<size_t>(col_off + c) * dst_rows + dst_local_row] = s;
            }
        }
    }
}

template <bool HasSegs>
void launch_gemv_q8(const void* W_q8, const void* xq, float* y, const SegArgs& segs,
                    int nrows, int K, int ncols, cudaStream_t s) {
    if (nrows <= 0 || K <= 0 || ncols <= 0) return;
    const unsigned grid = static_cast<unsigned>((nrows + 3) / 4);
    for (int off = 0; off < ncols; off += 8) {
        const int n = (ncols - off < 8) ? (ncols - off) : 8;
        if (n == 1) {
            gemv_q8_multi_kernel<1, HasSegs><<<grid, 128, 0, s>>>(
                static_cast<const uint8_t*>(W_q8), static_cast<const Q8_1Blk*>(xq),
                y, segs, nrows, K, n, off);
        } else if (n == 2) {
            gemv_q8_multi_kernel<2, HasSegs><<<grid, 128, 0, s>>>(
                static_cast<const uint8_t*>(W_q8), static_cast<const Q8_1Blk*>(xq),
                y, segs, nrows, K, n, off);
        } else if (n <= 4) {
            gemv_q8_multi_kernel<4, HasSegs><<<grid, 128, 0, s>>>(
                static_cast<const uint8_t*>(W_q8), static_cast<const Q8_1Blk*>(xq),
                y, segs, nrows, K, n, off);
        } else {
            gemv_q8_multi_kernel<8, HasSegs><<<grid, 128, 0, s>>>(
                static_cast<const uint8_t*>(W_q8), static_cast<const Q8_1Blk*>(xq),
                y, segs, nrows, K, n, off);
        }
    }
}

__global__ void __launch_bounds__(256)
deinterleave_qkvg_kernel(const float* __restrict__ qkvg, float* __restrict__ q,
                         float* __restrict__ k, float* __restrict__ v,
                         float* __restrict__ gate, int ncols) {
    constexpr int kTot = kNQ + kNKV + kNKV + kNQ;  // 8704
    constexpr int kTot4 = kTot >> 2;               // 2176
    constexpr int kQ4 = kNQ >> 2;                  // 1024
    constexpr int kKV4 = kNKV >> 2;                // 64
    const int col = static_cast<int>(blockIdx.y);
    const int i4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (col >= ncols || i4 >= kTot4) return;
    const float4 val = reinterpret_cast<const float4*>(qkvg + static_cast<size_t>(col) * kTot)[i4];
    if (i4 < kQ4) {
        if (q != nullptr) reinterpret_cast<float4*>(q + static_cast<size_t>(col) * kNQ)[i4] = val;
    } else if (i4 < kQ4 + kKV4) {
        if (k != nullptr) reinterpret_cast<float4*>(k + static_cast<size_t>(col) * kNKV)[i4 - kQ4] = val;
    } else if (i4 < kQ4 + 2 * kKV4) {
        if (v != nullptr) reinterpret_cast<float4*>(v + static_cast<size_t>(col) * kNKV)[i4 - kQ4 - kKV4] = val;
    } else {
        if (gate != nullptr) reinterpret_cast<float4*>(gate + static_cast<size_t>(col) * kNQ)[i4 - kQ4 - 2 * kKV4] = val;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 5. Fused NeoX RoPE (pairs (d, d+64)) on Q & K + direct Q8_0 KV store
// ---------------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
neox_rope_kv_store_q8_kernel(float* __restrict__ q, const float* __restrict__ k_in,
                             const float* __restrict__ v_in, uint8_t* __restrict__ k_cache,
                             uint8_t* __restrict__ v_cache, int ncols,
                             int64_t pos0, const int32_t* __restrict__ d_pos0,
                             float rope_theta) {
    const int col = static_cast<int>(blockIdx.x);
    if (col >= ncols) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;

    const int64_t pos = (d_pos0 != nullptr ? static_cast<int64_t>(*d_pos0) : pos0) + static_cast<int64_t>(col);

    __shared__ float sh_c[64];
    __shared__ float sh_s[64];
    __shared__ float sh_k[kNKV];
    __shared__ __align__(16) uint8_t sh_kq8[kKvRowBytes];
    __shared__ __align__(16) uint8_t sh_vq8[kKvRowBytes];

    // Compute exact float64 NeoX RoPE angle with range reduction + inline sincosf (0 stack frame!).
    if (tid < 64) {
        constexpr double kInvTwoPi = 0.15915494309189533577;
        constexpr double kTwoPi    = 6.28318530717958647692;
        const double inv_freq = exp2(log2(static_cast<double>(rope_theta)) *
                                     (-2.0 * static_cast<double>(tid) / static_cast<double>(kHD)));
        const double angle = static_cast<double>(pos) * inv_freq;
        const double reduced = angle - rint(angle * kInvTwoPi) * kTwoPi;
        float fs, fc;
        sincosf(static_cast<float>(reduced), &fs, &fc);
        sh_c[tid] = fc;
        sh_s[tid] = fs;
    }
    __syncthreads();

    // Rotate all 32 Q heads in-place (2048 pairs = 8 pairs/thread).
    float* qc = q + static_cast<size_t>(col) * kNQ;
#pragma unroll
    for (int idx = tid; idx < kNH * 64; idx += 256) {
        const int h = idx >> 6;
        const int d = idx & 63;
        const int off = h * kHD + d;
        const float a = qc[off];
        const float b = qc[off + 64];
        const float c = sh_c[d];
        const float s = sh_s[d];
        qc[off]      = a * c - b * s;
        qc[off + 64] = a * s + b * c;
    }

    // Rotate both K heads into SMEM (128 pairs = threads 0..127).
    const float* kc = k_in + static_cast<size_t>(col) * kNKV;
    if (tid < kNKVH * 64) {
        const int h = tid >> 6;
        const int d = tid & 63;
        const int off = h * kHD + d;
        const float a = kc[off];
        const float b = kc[off + 64];
        const float c = sh_c[d];
        const float s = sh_s[d];
        sh_k[off]      = a * c - b * s;
        sh_k[off + 64] = a * s + b * c;
    }
    __syncthreads();

    // Quantize K (sh_k) and V (v_in) to Q8_0: 8 warps = 8 blocks of 32 floats (256 elems = 272 B).
    const float* vc = v_in + static_cast<size_t>(col) * kNKV;
    {
        const float kv = sh_k[warp * 32 + lane];
        const float amax = warp_max_xor(fabsf(kv));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
        uint8_t* dst = sh_kq8 + warp * kQ8BlockBytes;
        if (lane == 0) *reinterpret_cast<__half*>(dst) = __float2half(d);
        dst[2 + lane] = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(kv * inv_d))));
    }
    {
        const float vv = vc[warp * 32 + lane];
        const float amax = warp_max_xor(fabsf(vv));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
        uint8_t* dst = sh_vq8 + warp * kQ8BlockBytes;
        if (lane == 0) *reinterpret_cast<__half*>(dst) = __float2half(d);
        dst[2 + lane] = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(vv * inv_d))));
    }
    __syncthreads();

    // Coalesced 17 x 16B stores = 272 B exact per KV row.
    uint8_t* k_dst = k_cache + static_cast<size_t>(pos) * kKvRowBytes;
    uint8_t* v_dst = v_cache + static_cast<size_t>(pos) * kKvRowBytes;
    if ((((uintptr_t) k_dst | (uintptr_t) v_dst) & 15u) == 0) {
        if (tid < 17) {
            reinterpret_cast<uint4*>(k_dst)[tid] = reinterpret_cast<const uint4*>(sh_kq8)[tid];
        } else if (tid < 34) {
            const int j = tid - 17;
            reinterpret_cast<uint4*>(v_dst)[j] = reinterpret_cast<const uint4*>(sh_vq8)[j];
        }
    } else {
        if (tid < 136) {
            reinterpret_cast<uint16_t*>(k_dst)[tid] = reinterpret_cast<const uint16_t*>(sh_kq8)[tid];
            reinterpret_cast<uint16_t*>(v_dst)[tid] = reinterpret_cast<const uint16_t*>(sh_vq8)[tid];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 6. Row-invariant GQA 16:1 Split-K FlashDecoding over Q8_0 KV (0-ULP bit-exact M=1 vs M=2..8)
// ---------------------------------------------------------------------------------------------------------------
template <int kHG, int MaxC>
__global__ void __launch_bounds__(256, 2)
gqa_flash_decode_q8_kernel(const float* __restrict__ q,
                           const uint8_t* __restrict__ k_cache,
                           const uint8_t* __restrict__ v_cache,
                           const float* __restrict__ gate,
                           float* __restrict__ out_f32,
                           Q8_1Blk* __restrict__ out_q8_1,
                           float* __restrict__ partial,
                           int ncols, int col_off,
                           int64_t pos0_in, const int32_t* __restrict__ d_pos0,
                           int n_splits) {
    constexpr int kGroupsPerKV = kQPerKV / kHG;
    const int split = static_cast<int>(blockIdx.x);
    const int bg = static_cast<int>(blockIdx.y);
    const int kvh = bg / kGroupsPerKV;
    const int h0 = kvh * kQPerKV + (bg % kGroupsPerKV) * kHG;

    const int64_t pos0 = (d_pos0 != nullptr ? static_cast<int64_t>(*d_pos0) : pos0_in) + static_cast<int64_t>(col_off);
    const int64_t n_k_max = pos0 + ncols;
    // Fixed kFlashSplitKeys (512) stride up to 32K context so split boundaries NEVER shift between M=1 and M=2..8.
    const int64_t split_len = (n_k_max <= static_cast<int64_t>(n_splits) * kFlashSplitKeys)
                                  ? static_cast<int64_t>(kFlashSplitKeys)
                                  : ((n_k_max + n_splits - 1) / n_splits);
    const int64_t s0 = static_cast<int64_t>(split) * split_len;
    int64_t s1 = s0 + split_len;
    if (s1 > n_k_max) s1 = n_k_max;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31, warp = tid >> 5;
    const int dim = lane * 4;

    __shared__ float sh_q[kHG][MaxC][kHD];
    __shared__ float sh_sc[kHG][MaxC][kFlashTile];
    __shared__ float sh_red[kHG * MaxC][kFlashWarps];
    __shared__ float sh_m[kHG * MaxC];
    __shared__ float sh_m_run[kHG * MaxC];
    __shared__ float sh_sum[kHG * MaxC];
    __shared__ float sh_vred[kFlashWarps][kHD];

    for (int g = 0; g < kHG; ++g) {
        const int h = h0 + g;
        for (int c = 0; c < ncols; ++c) {
            if (tid < kHD) {
                sh_q[g][c][tid] = q[(static_cast<size_t>(col_off + c) * kNH + h) * kHD + tid];
            }
            if (tid == 0) sh_m_run[g * MaxC + c] = kFlashNegInf;
        }
    }
    __syncthreads();

    float l_run[kHG][MaxC];
    float acc[kHG][MaxC][4];
#pragma unroll
    for (int g = 0; g < kHG; ++g) {
#pragma unroll
        for (int c = 0; c < MaxC; ++c) {
            l_run[g][c] = 0.0f;
            acc[g][c][0] = acc[g][c][1] = acc[g][c][2] = acc[g][c][3] = 0.0f;
        }
    }

    for (int64_t t0 = s0; t0 < s1; t0 += kFlashTile) {
        const int64_t t1 = (t0 + kFlashTile < s1) ? (t0 + kFlashTile) : s1;
        const int nt = static_cast<int>(t1 - t0);

        // 1. Q * K pass: read each Q8_0 K row ONCE coalesced for all kHG heads x ncols queries.
        for (int64_t j = t0 + warp; j < t1; j += kFlashWarps) {
            const uint8_t* krow = k_cache + static_cast<size_t>(j) * kKvRowBytes;
            float k0, k1, k2, k3;
            q8_0_load4(krow, kvh, lane, k0, k1, k2, k3);
            const int jj = static_cast<int>(j - t0);
#pragma unroll
            for (int c = 0; c < MaxC; ++c) {
                if (c < ncols) {
                    const int64_t pos_c = pos0 + c;
                    if (j <= pos_c) {
#pragma unroll
                        for (int g = 0; g < kHG; ++g) {
                            const float p0 = __fmul_rn(sh_q[g][c][dim + 0], k0);
                            const float p1 = __fmul_rn(sh_q[g][c][dim + 1], k1);
                            const float p2 = __fmul_rn(sh_q[g][c][dim + 2], k2);
                            const float p3 = __fmul_rn(sh_q[g][c][dim + 3], k3);
                            const float dot = warp_sum_down(__fadd_rn(__fadd_rn(p0, p1), __fadd_rn(p2, p3)));
                            if (lane == 0) sh_sc[g][c][jj] = __fmul_rn(dot, kInvSqrtHd);
                        }
                    } else if (lane == 0) {
#pragma unroll
                        for (int g = 0; g < kHG; ++g) sh_sc[g][c][jj] = kFlashNegInf;
                    }
                }
            }
        }
        __syncthreads();

        // 2. Batched online softmax across all kHG * ncols queries.
#pragma unroll
        for (int g = 0; g < kHG; ++g) {
#pragma unroll
            for (int c = 0; c < MaxC; ++c) {
                if (c < ncols) {
                    float v = (tid < nt) ? sh_sc[g][c][tid] : kFlashNegInf;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
                    if (lane == 0) sh_red[g * MaxC + c][warp] = v;
                }
            }
        }
        __syncthreads();
        if (tid < kHG * MaxC) {
            const int c = tid % MaxC;
            if (c < ncols) {
                float m = sh_m_run[tid];
#pragma unroll
                for (int w = 0; w < kFlashWarps; ++w) m = fmaxf(m, sh_red[tid][w]);
                sh_m[tid] = m;
            }
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < kHG; ++g) {
#pragma unroll
            for (int c = 0; c < MaxC; ++c) {
                if (c < ncols) {
                    const float m_new = sh_m[g * MaxC + c];
                    const bool finite = (m_new > kFlashNegInf * 0.5f);
                    const float p = (finite && tid < nt && sh_sc[g][c][tid] > kFlashNegInf * 0.5f)
                                        ? expf(sh_sc[g][c][tid] - m_new)
                                        : 0.0f;
                    if (tid < nt) sh_sc[g][c][tid] = p;
                    const float ls = warp_sum_down(p);
                    if (lane == 0) sh_red[g * MaxC + c][warp] = ls;
                }
            }
        }
        __syncthreads();
        if (tid < kHG * MaxC) {
            const int c = tid % MaxC;
            if (c < ncols) {
                float s = 0.0f;
#pragma unroll
                for (int w = 0; w < kFlashWarps; ++w) s += sh_red[tid][w];
                sh_sum[tid] = s;
            }
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < kHG; ++g) {
#pragma unroll
            for (int c = 0; c < MaxC; ++c) {
                if (c < ncols) {
                    const float m_new = sh_m[g * MaxC + c];
                    if (m_new > kFlashNegInf * 0.5f) {
                        const float m_old = sh_m_run[g * MaxC + c];
                        const float corr = (m_old > kFlashNegInf * 0.5f) ? expf(m_old - m_new) : 0.0f;
                        l_run[g][c] = l_run[g][c] * corr + sh_sum[g * MaxC + c];
                        acc[g][c][0] *= corr;
                        acc[g][c][1] *= corr;
                        acc[g][c][2] *= corr;
                        acc[g][c][3] *= corr;
                    }
                }
            }
        }
        __syncthreads();
        if (tid < kHG * MaxC) {
            const int c = tid % MaxC;
            if (c < ncols && sh_m[tid] > kFlashNegInf * 0.5f) sh_m_run[tid] = sh_m[tid];
        }

        // 3. Coalesced 8-warp register P * V pass (reads each V row ONCE for all kHG * ncols queries).
        for (int64_t j = t0 + warp; j < t1; j += kFlashWarps) {
            const uint8_t* vrow = v_cache + static_cast<size_t>(j) * kKvRowBytes;
            float v0, v1, v2, v3;
            q8_0_load4(vrow, kvh, lane, v0, v1, v2, v3);
            const int jj = static_cast<int>(j - t0);
#pragma unroll
            for (int c = 0; c < MaxC; ++c) {
                if (c < ncols && j <= pos0 + c) {
#pragma unroll
                    for (int g = 0; g < kHG; ++g) {
                        const float p = sh_sc[g][c][jj];
                        acc[g][c][0] = fmaf(p, v0, acc[g][c][0]);
                        acc[g][c][1] = fmaf(p, v1, acc[g][c][1]);
                        acc[g][c][2] = fmaf(p, v2, acc[g][c][2]);
                        acc[g][c][3] = fmaf(p, v3, acc[g][c][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Final 8-warp reduction across sh_vred (ascending warp order 0..7).
#pragma unroll
    for (int g = 0; g < kHG; ++g) {
        const int h = h0 + g;
#pragma unroll
        for (int c = 0; c < MaxC; ++c) {
            if (c < ncols) {
                sh_vred[warp][dim + 0] = acc[g][c][0];
                sh_vred[warp][dim + 1] = acc[g][c][1];
                sh_vred[warp][dim + 2] = acc[g][c][2];
                sh_vred[warp][dim + 3] = acc[g][c][3];
                __syncthreads();
                if (n_splits == 1) {
                    if (tid < kHD) {
                        float s = 0.0f;
#pragma unroll
                        for (int w = 0; w < kFlashWarps; ++w) s += sh_vred[w][tid];
                        const float inv_l = (l_run[g][c] > 0.0f) ? (1.0f / l_run[g][c]) : 0.0f;
                        const size_t idx = (static_cast<size_t>(col_off + c) * kNH + h) * kHD + tid;
                        float val = s * inv_l;
                        if (gate != nullptr) val *= (1.0f / (1.0f + expf(-gate[idx])));
                        if (out_f32 != nullptr) out_f32[idx] = val;
                        if (out_q8_1 != nullptr) {
                            Q8_1Blk* qdst = out_q8_1 + ((static_cast<size_t>(col_off + c) * kNH + h) * (kHD / 32) + warp);
                            warp_store_q8_1(val, qdst, lane);
                        }
                    }
                } else {
                    float* p = partial + ((static_cast<size_t>(col_off + c) * kNH + h) * n_splits + split) * (kHD + 2);
                    if (tid == 0) {
                        p[0] = sh_m_run[g * MaxC + c];
                        p[1] = l_run[g][c];
                    }
                    if (tid < kHD) {
                        float s = 0.0f;
#pragma unroll
                        for (int w = 0; w < kFlashWarps; ++w) s += sh_vred[w][tid];
                        p[2 + tid] = s;
                    }
                }
                __syncthreads();
            }
        }
    }
}

__global__ void __launch_bounds__(128)
gqa_flash_combine_kernel(const float* __restrict__ partial, const float* __restrict__ gate,
                         float* __restrict__ out_f32, Q8_1Blk* __restrict__ out_q8_1,
                         int n_splits) {
    const int h = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);  // 0..127 (4 warps = 4 Q8_1 blocks per head)
    const int warp = tid >> 5, lane = tid & 31;

    float m = kFlashNegInf;
    float l = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float* ps = partial + ((static_cast<size_t>(col) * kNH + h) * n_splits + s) * (kHD + 2);
        const float ms = ps[0];
        const float ls = ps[1];
        if (!(ls > 0.0f)) continue;
        if (!(l > 0.0f)) {
            m = ms;
            l = ls;
            acc = ps[2 + tid];
        } else {
            const float mn = fmaxf(m, ms);
            const float corr = expf(m - mn);
            const float cs = expf(ms - mn);
            acc = acc * corr + ps[2 + tid] * cs;
            l = l * corr + ls * cs;
            m = mn;
        }
    }
    const size_t idx = (static_cast<size_t>(col) * kNH + h) * kHD + tid;
    float val = (l > 0.0f) ? (acc / l) : 0.0f;
    if (gate != nullptr) val *= (1.0f / (1.0f + expf(-gate[idx])));
    if (out_f32 != nullptr) out_f32[idx] = val;
    if (out_q8_1 != nullptr) {
        Q8_1Blk* qdst = out_q8_1 + ((static_cast<size_t>(col) * kNH + h) * (kHD / 32) + warp);
        warp_store_q8_1(val, qdst, lane);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 7. Sigmoid Top-16 Router (fused GEMV + sigmoid + bias + deterministic top-k, 0-ULP M=1..N, 0 scratch)
// ---------------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
router_sigmoid_topk16_kernel(const float* __restrict__ x, const float* __restrict__ w_router,
                             const float* __restrict__ exp_probs_b,
                             int32_t* __restrict__ ids_out, float* __restrict__ wts_out,
                             int ncols, int n_exp, int top_k, float route_scale, bool norm_w) {
    const int col = static_cast<int>(blockIdx.x);
    if (col >= ncols) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;

    __shared__ float sh_x[kNE];
    __shared__ float sh_logits[256];
    __shared__ float sh_wval[8];
    __shared__ int sh_widx[8];
    __shared__ int sh_sel[32];
    __shared__ float sh_prob[32];

    // Load x[col][0..2047] once into SMEM (2 float4s per thread).
    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(col) * kNE);
    float4* sx4 = reinterpret_cast<float4*>(sh_x);
    sx4[tid]       = x4[tid];
    sx4[tid + 256] = x4[tid + 256];
    __syncthreads();

    // Compute all n_exp (160) FP32 logits across 8 warps (20 experts/warp).
    constexpr int kNE4 = kNE >> 2;  // 512 float4s
    for (int e = warp; e < n_exp; e += 8) {
        const float4* w4 = reinterpret_cast<const float4*>(w_router + static_cast<size_t>(e) * kNE);
        float acc = 0.0f;
#pragma unroll 4
        for (int i = lane; i < kNE4; i += 32) {
            const float4 wv = __ldg(w4 + i);
            const float4 xv = sx4[i];
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
        acc = warp_sum_down(acc);
        if (lane == 0) sh_logits[e] = acc;
    }
    __syncthreads();

    // Sigmoid + bias + deterministic top-k selection (tie-break lower expert id).
    float prob = 0.0f;
    float score = -1e30f;
    bool active = (tid < n_exp);
    if (active) {
        prob = 1.0f / (1.0f + expf(-sh_logits[tid]));
        score = prob + (exp_probs_b != nullptr ? __ldg(exp_probs_b + tid) : 0.0f);
    }

    for (int r = 0; r < top_k; ++r) {
        float v = active ? score : -1e30f;
        int idx = tid;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            sh_wval[warp] = v;
            sh_widx[warp] = idx;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = sh_wval[0];
            int bi = sh_widx[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (sh_wval[w] > bv || (sh_wval[w] == bv && sh_widx[w] < bi)) {
                    bv = sh_wval[w];
                    bi = sh_widx[w];
                }
            }
            sh_sel[r] = bi;
        }
        __syncthreads();
        if (tid == sh_sel[r]) {
            sh_prob[r] = prob;
            active = false;
        }
        __syncthreads();
    }

    // Normalize unbiased probs and multiply by route_scale -> token-major [ncols][top_k].
    if (tid < top_k) {
        float sum = 0.0f;
        for (int r = 0; r < top_k; ++r) sum += sh_prob[r];
        const float denom = norm_w ? fmaxf(sum, 6.103515625e-5f) : 1.0f;
        const float wt = (sh_prob[tid] / denom) * route_scale;
        ids_out[static_cast<size_t>(col) * top_k + tid] = sh_sel[tid];
        wts_out[static_cast<size_t>(col) * top_k + tid] = wt;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 8. Elementwise SwiGLU, add_inplace, argmax_rows
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float silu_mul(float g, float u) {
    return (g / (1.0f + expf(-g))) * u;
}

__global__ void __launch_bounds__(256)
swiglu_mul_vec4_kernel(const float4* __restrict__ gate, const float4* __restrict__ up,
                       float4* __restrict__ out, int n4) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= n4) return;
    const float4 g = gate[i];
    const float4 u = up[i];
    out[i] = make_float4(silu_mul(g.x, u.x), silu_mul(g.y, u.y),
                         silu_mul(g.z, u.z), silu_mul(g.w, u.w));
}

__global__ void __launch_bounds__(256)
swiglu_mul_scalar_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                         float* __restrict__ out, int n) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= n) return;
    out[i] = silu_mul(gate[i], up[i]);
}

__global__ void __launch_bounds__(256)
swiglu_mul_q8_1_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                       Q8_1Blk* __restrict__ out_q8, int ncols, int n_ff) {
    const int nb = n_ff >> 5;
    const int col = static_cast<int>(blockIdx.y);
    const int blk = static_cast<int>(blockIdx.x) * 32 + (static_cast<int>(threadIdx.x) >> 3);
    const int sub = static_cast<int>(threadIdx.x) & 7;
    if (col >= ncols) return;

    const bool active = (blk < nb);
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active) {
        const size_t off = static_cast<size_t>(col) * n_ff + (blk << 5) + (sub << 2);
        const float4 g = *reinterpret_cast<const float4*>(gate + off);
        const float4 u = *reinterpret_cast<const float4*>(up + off);
        v = make_float4(silu_mul(g.x, u.x), silu_mul(g.y, u.y),
                        silu_mul(g.z, u.z), silu_mul(g.w, u.w));
    }
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    float sum = v.x + v.y + v.z + v.w;
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);

    if (active) {
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
        Q8_1Blk* dst = out_q8 + static_cast<size_t>(col) * nb + blk;
        if (sub == 0) {
            const __half2 ds = __floats2half2_rn(d, sum);
            *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(&ds);
        }
        const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.x * inv_d))));
        const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.y * inv_d))));
        const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.z * inv_d))));
        const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.w * inv_d))));
        *reinterpret_cast<uint32_t*>(dst->qs + sub * 4) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
}

__global__ void __launch_bounds__(256)
add_inplace_vec4_kernel(float4* __restrict__ dst, const float4* __restrict__ src, int n4) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= n4) return;
    const float4 a = dst[i];
    const float4 b = src[i];
    dst[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__global__ void __launch_bounds__(256)
add_inplace_scalar_kernel(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= n) return;
    dst[i] += src[i];
}

__global__ void __launch_bounds__(256)
argmax_rows_kernel(const float* __restrict__ logits, int32_t* __restrict__ out_ids, int ncols, int vocab) {
    const int col = static_cast<int>(blockIdx.x);
    if (col >= ncols) return;
    const float* row = logits + static_cast<size_t>(col) * vocab;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;

    float best_v = -1e30f;
    int best_i = 0;
    if ((vocab & 3) == 0 && (reinterpret_cast<uintptr_t>(row) & 15u) == 0) {
        const int n4 = vocab >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i4 = tid; i4 < n4; i4 += 256) {
            const float4 v = row4[i4];
            const int base = i4 << 2;
            if (v.x > best_v) { best_v = v.x; best_i = base + 0; }
            if (v.y > best_v) { best_v = v.y; best_i = base + 1; }
            if (v.z > best_v) { best_v = v.z; best_i = base + 2; }
            if (v.w > best_v) { best_v = v.w; best_i = base + 3; }
        }
    } else {
        for (int i = tid; i < vocab; i += 256) {
            const float v = row[i];
            if (v > best_v) { best_v = v; best_i = i; }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane == 0) {
        sv[warp] = best_v;
        si[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = sv[0];
        int bi = si[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) {
                bv = sv[w];
                bi = si[w];
            }
        }
        out_ids[col] = bi;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 9. Grouped Q8_0 MoE Decode & Verify (M=1..8, 0-ULP bit-exact M=1 vs M=2..8, CUDA-graph-capturable)
// ---------------------------------------------------------------------------------------------------------------
__global__ void moe_group_verify_jobs_160_kernel(const int32_t* __restrict__ ids, int ncols,
                                                 VerifyExpertGroup* __restrict__ groups,
                                                 int32_t* __restrict__ n_unique_d,
                                                 uint32_t* __restrict__ d_hits) {
    __shared__ int16_t exp_to_u[kNExp];
    if (threadIdx.x != 0) return;
    for (int e = 0; e < kNExp; ++e) exp_to_u[e] = -1;
    const int n_jobs = ncols * kTopK;
    int nu = 0;
    for (int jb = 0; jb < n_jobs; ++jb) {
        const int e = ids[jb];
        if (d_hits != nullptr) d_hits[e] += 1u;
        int u = static_cast<int>(exp_to_u[e]);
        // Cap each group at <= 4 tokens so Gate+Up and Down always run high-occupancy, 0-spill kernels.
        if (u < 0 || groups[u].cnt >= 4) {
            u = nu++;
            exp_to_u[e] = static_cast<int16_t>(u);
            groups[u].expert = e;
            groups[u].cnt = 0;
        }
        const int k = groups[u].cnt;
        groups[u].jobs[k] = jb;
        groups[u].toks[k] = jb / kTopK;
        groups[u].cnt = k + 1;
    }
    *n_unique_d = nu;
}

template <int MaxC>
__global__ void __launch_bounds__(128, 4)
moe_gu_swiglu_q8_grouped_kernel(const uint8_t* const* __restrict__ gate_ptrs,
                                const uint8_t* __restrict__ gate_base, size_t gate_stride,
                                const uint8_t* const* __restrict__ up_ptrs,
                                const uint8_t* __restrict__ up_base, size_t up_stride,
                                const VerifyExpertGroup* __restrict__ groups,
                                const int32_t* __restrict__ n_unique_d,
                                const Q8_1Blk* __restrict__ xq_all,
                                Q8_1Blk* __restrict__ hq_all) {
    const int u = static_cast<int>(blockIdx.y);
    if (u >= *n_unique_d) return;
    const int blk32 = static_cast<int>(blockIdx.x);  // 0 .. kNFFExp/32 - 1 (16)
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;

    __shared__ VerifyExpertGroup sh_g;
    if (tid == 0) sh_g = groups[u];
    __syncthreads();
    const int cnt = sh_g.cnt;
    const int ex = sh_g.expert;
    const uint8_t* g_base = (gate_ptrs != nullptr) ? gate_ptrs[ex] : (gate_base + static_cast<size_t>(ex) * gate_stride);
    const uint8_t* u_base = (up_ptrs != nullptr)   ? up_ptrs[ex]   : (up_base + static_cast<size_t>(ex) * up_stride);

    constexpr int kNB = kNE / kQ8BlockElems;  // 64
    constexpr size_t kRB = static_cast<size_t>(kNB) * kQ8BlockBytes;  // 2176 B

    __shared__ uint32_t sh_xq_raw[MaxC * kNB * 9];
    __shared__ float sh_h[MaxC * 32];
    for (int c = 0; c < cnt; ++c) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(xq_all + static_cast<size_t>(sh_g.toks[c]) * kNB);
        uint32_t* dst = sh_xq_raw + static_cast<size_t>(c) * kNB * 9;
        for (int i = tid; i < kNB * 9; i += 128) dst[i] = src[i];
    }
    __syncthreads();
    const Q8_1Blk* sh_xq = reinterpret_cast<const Q8_1Blk*>(sh_xq_raw);

    const int sub = lane & 3;
    const int blk0 = lane >> 2;  // 0..7
    const int bcast_src = lane & ~3;

#pragma unroll 1
    for (int r_iter = 0; r_iter < 8; ++r_iter) {
        const int r_local = warp * 8 + r_iter;
        const int row = blk32 * 32 + r_local;
        const uint8_t* gw = g_base + static_cast<size_t>(row) * kRB;
        const uint8_t* uw = u_base + static_cast<size_t>(row) * kRB;

        float sg[MaxC], su[MaxC];
#pragma unroll
        for (int c = 0; c < MaxC; ++c) { sg[c] = 0.0f; su[c] = 0.0f; }

        for (int b = blk0; b < kNB; b += 8) {
            const uint8_t* gbp = gw + static_cast<size_t>(b) * kQ8BlockBytes;
            const uint8_t* ubp = uw + static_cast<size_t>(b) * kQ8BlockBytes;
            float dw_g = (sub == 0) ? __half2float(__ldg(reinterpret_cast<const __half*>(gbp))) : 0.0f;
            float dw_u = (sub == 0) ? __half2float(__ldg(reinterpret_cast<const __half*>(ubp))) : 0.0f;
            dw_g = __shfl_sync(0xFFFFFFFFu, dw_g, bcast_src);
            dw_u = __shfl_sync(0xFFFFFFFFu, dw_u, bcast_src);
            const int wg0 = load_i32_b2(gbp + 2 + sub * 8);
            const int wg1 = load_i32_b2(gbp + 6 + sub * 8);
            const int wu0 = load_i32_b2(ubp + 2 + sub * 8);
            const int wu1 = load_i32_b2(ubp + 6 + sub * 8);

#pragma unroll
            for (int c = 0; c < MaxC; ++c) {
                if (MaxC == 1 || c < cnt) {
                    const Q8_1Blk* xb = sh_xq + static_cast<size_t>(c) * kNB + b;
                    float dx = (sub == 0) ? __half2float(xb->d) : 0.0f;
                    dx = __shfl_sync(0xFFFFFFFFu, dx, bcast_src);
                    const int x0 = *reinterpret_cast<const int*>(xb->qs + sub * 8);
                    const int x1 = *reinterpret_cast<const int*>(xb->qs + sub * 8 + 4);
                    int dpg = MCPM5_DP4A(wg0, x0, 0);
                    dpg = MCPM5_DP4A(wg1, x1, dpg);
                    int dpu = MCPM5_DP4A(wu0, x0, 0);
                    dpu = MCPM5_DP4A(wu1, x1, dpu);
                    sg[c] = fmaf(static_cast<float>(dpg), __fmul_rn(dw_g, dx), sg[c]);
                    su[c] = fmaf(static_cast<float>(dpu), __fmul_rn(dw_u, dx), su[c]);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < MaxC; ++c) {
            if (MaxC == 1 || c < cnt) {
                const float gv = warp_sum_down(sg[c]);
                const float uv = warp_sum_down(su[c]);
                if (lane == 0) sh_h[c * 32 + r_local] = silu_mul(gv, uv);
            }
        }
    }
    __syncthreads();
    if constexpr (MaxC == 1) {
        if (warp == 0) {
            Q8_1Blk* dst = hq_all + static_cast<size_t>(sh_g.jobs[0]) * (kNFFExp / 32) + blk32;
            warp_store_q8_1(sh_h[lane], dst, lane);
        }
    } else {
        for (int c = warp; c < cnt; c += 4) {
            Q8_1Blk* dst = hq_all + static_cast<size_t>(sh_g.jobs[c]) * (kNFFExp / 32) + blk32;
            warp_store_q8_1(sh_h[c * 32 + lane], dst, lane);
        }
    }
}

template <int MaxC>
__global__ void __launch_bounds__(256)
moe_down_q8_grouped_kernel(const uint8_t* const* __restrict__ dn_ptrs,
                           const uint8_t* __restrict__ dn_base, size_t dn_stride,
                           const VerifyExpertGroup* __restrict__ groups,
                           const int32_t* __restrict__ n_unique_d,
                           const Q8_1Blk* __restrict__ hq_all,
                           float* __restrict__ parts) {
    const int u = static_cast<int>(blockIdx.y);
    if (u >= *n_unique_d) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;

    __shared__ VerifyExpertGroup sh_g;
    if (tid == 0) sh_g = groups[u];
    __syncthreads();
    const int cnt = sh_g.cnt;
    const int ex = sh_g.expert;
    const uint8_t* d_base = (dn_ptrs != nullptr) ? dn_ptrs[ex] : (dn_base + static_cast<size_t>(ex) * dn_stride);

    constexpr int kNB = kNFFExp / kQ8BlockElems;  // 16
    constexpr size_t kRB = static_cast<size_t>(kNB) * kQ8BlockBytes;  // 544 B

    __shared__ uint32_t sh_hq_raw[MaxC * kNB * 9];
    for (int c = 0; c < cnt; ++c) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(hq_all + static_cast<size_t>(sh_g.jobs[c]) * kNB);
        uint32_t* dst = sh_hq_raw + static_cast<size_t>(c) * kNB * 9;
        for (int i = tid; i < kNB * 9; i += 256) dst[i] = src[i];
    }
    __syncthreads();
    const Q8_1Blk* sh_hq = reinterpret_cast<const Q8_1Blk*>(sh_hq_raw);

    const int sub = lane & 3;
    const int blk0 = lane >> 2;  // 0..7
    const int bcast_src = lane & ~3;

    // 8 warps x 2 rows/warp = 16 output rows per CTA.
#pragma unroll
    for (int r_iter = 0; r_iter < 2; ++r_iter) {
        const int row = static_cast<int>(blockIdx.x) * 16 + warp * 2 + r_iter;
        if (row >= kNE) continue;
        const uint8_t* dw_row = d_base + static_cast<size_t>(row) * kRB;

        float acc[MaxC];
#pragma unroll
        for (int c = 0; c < MaxC; ++c) acc[c] = 0.0f;

#pragma unroll
        for (int b = blk0; b < kNB; b += 8) {
            const uint8_t* bp = dw_row + static_cast<size_t>(b) * kQ8BlockBytes;
            float dw = (sub == 0) ? __half2float(__ldg(reinterpret_cast<const __half*>(bp))) : 0.0f;
            dw = __shfl_sync(0xFFFFFFFFu, dw, bcast_src);
            const int w0 = load_i32_b2(bp + 2 + sub * 8);
            const int w1 = load_i32_b2(bp + 6 + sub * 8);

#pragma unroll
            for (int c = 0; c < MaxC; ++c) {
                if (c < cnt) {
                    const Q8_1Blk* xb = sh_hq + static_cast<size_t>(c) * kNB + b;
                    float dx = (sub == 0) ? __half2float(xb->d) : 0.0f;
                    dx = __shfl_sync(0xFFFFFFFFu, dx, bcast_src);
                    const int x0 = *reinterpret_cast<const int*>(xb->qs + sub * 8);
                    const int x1 = *reinterpret_cast<const int*>(xb->qs + sub * 8 + 4);
                    int dp = MCPM5_DP4A(w0, x0, 0);
                    dp = MCPM5_DP4A(w1, x1, dp);
                    acc[c] = fmaf(static_cast<float>(dp), __fmul_rn(dw, dx), acc[c]);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < MaxC; ++c) {
            if (c < cnt) {
                const float s = warp_sum_down(acc[c]);
                if (lane == 0) parts[static_cast<size_t>(sh_g.jobs[c]) * kNE + row] = s;
            }
        }
    }
}

__global__ void __launch_bounds__(256)
moe_combine_verify_kernel(const float* __restrict__ parts, const float* __restrict__ wts,
                          const float* __restrict__ shared_out, const float* __restrict__ resid,
                          float* __restrict__ out, int ncols) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int col = static_cast<int>(blockIdx.y);
    if (i >= kNE || col >= ncols) return;

    const float* p = parts + static_cast<size_t>(col) * kTopK * kNE + i;
    const float* wc = wts + static_cast<size_t>(col) * kTopK;
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < kTopK; ++r) {
        sum = __fadd_rn(sum, __fmul_rn(p[static_cast<size_t>(r) * kNE], wc[r]));
    }
    const size_t idx = static_cast<size_t>(col) * kNE + i;
    if (shared_out != nullptr) sum = __fadd_rn(sum, shared_out[idx]);
    if (resid != nullptr)      sum = __fadd_rn(sum, resid[idx]);
    out[idx] = sum;
}

__global__ void __launch_bounds__(128)
verify_commit_hits_kernel(const int32_t* __restrict__ ids_all,
                          uint32_t* const* __restrict__ hits_ptrs,
                          int n_managed, int n_accepted, int top_k, int layer_stride) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= n_managed) return;
    uint32_t* hits = hits_ptrs[m];
    if (hits == nullptr) return;
    const int total = n_accepted * top_k;
    const int32_t* lids = ids_all + static_cast<size_t>(m) * layer_stride;
    for (int i = static_cast<int>(threadIdx.x); i < total; i += static_cast<int>(blockDim.x)) {
        const int e = lids[i];
        if (e >= 0 && e < kNExp) atomicAdd(&hits[e], 1u);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 10. Grouped Q8_0 INT8 Tensor-Core MoE Prefill & Dense Q8_0 INT8 TC GEMM (sm_80+ portable, STACK: 0)
// ---------------------------------------------------------------------------------------------------------------
constexpr int kBT = 64;
constexpr int kBN = 64;
constexpr int kBK = 128;          // 4 Q8_0 blocks of 32 elements
constexpr int kST = 2;
constexpr int kGemmThreads = 128; // 4 warps (MT=4, NR=2)

[[maybe_unused]] constexpr int kBRowBytes = (kBK / 32) * kQ8BlockBytes;  // 136 B
[[maybe_unused]] constexpr int kBRowChunks = 9;                          // 9 * 16B = 144 B
[[maybe_unused]] constexpr int kBRowStride = 144;                        // 36 uint32 words -> 0 bank conflicts

constexpr int kAQStage = kBT * kBK;                     // 8,192 B
constexpr int kADStage = kBT * 4 * 4;                   // 1,024 B
constexpr int kBStage  = kBN * kBRowStride;             // 9,216 B
[[maybe_unused]] constexpr int kSmem64  = kST * (kAQStage + kADStage + kBStage);  // 36,864 B (36 KiB <= 48 KiB)

// Large 128x128x128 tile for dense prefill projections (72 KiB dynamic SMEM).
constexpr int kBT128 = 128;
constexpr int kBN128 = 128;
constexpr int kThreads128 = 256;
constexpr int kAQStage128 = kBT128 * kBK;               // 16,384 B
constexpr int kADStage128 = kBT128 * 4 * 4;             // 2,048 B
constexpr int kBStage128  = kBN128 * kBRowStride;       // 18,432 B
constexpr int kSmem128    = kST * (kAQStage128 + kADStage128 + kBStage128);  // 73,728 B (72 KiB)

[[maybe_unused]] __device__ __forceinline__ int sw_a(int row, int byte) {
    return row * kBK + (byte ^ ((row & 7) << 4));
}

template <bool Aligned4>
__device__ __forceinline__ uint32_t load_u32_smem(const uint8_t* p) {
    if constexpr (Aligned4) {
        return *reinterpret_cast<const uint32_t*>(p);
    } else {
        const uint32_t w0 = *reinterpret_cast<const uint32_t*>(p - 2);
        const uint32_t w1 = *reinterpret_cast<const uint32_t*>(p + 2);
        return __funnelshift_r(w0, w1, 16);
    }
}

template <int S, int MT, int NR, bool DualHalf = false>
__device__ __forceinline__ void q8_sub_step(uint32_t aq_st_addr, const float* ad_st, const uint8_t* b_st,
                                            int shift, int warp_m, int warp_n, int group, int tig,
                                            int a_row, int a_col, int shfl_c0, int shfl_c1,
                                            float (&acc)[MT][NR][4]) {
    constexpr bool kAligned = ((S & 1) == 1);
    const int b_row_base = DualHalf ? (warp_n * 8 + group) : (warp_n * (NR * 8) + group);
    constexpr int kRStride = DualHalf ? (32 * kBRowStride) : (8 * kBRowStride);
    const uint8_t* b_row0 = b_st + b_row_base * kBRowStride + shift + S * kQ8BlockBytes;

    uint32_t b0[NR], b1[NR];
    float bd0[NR], bd1[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const uint8_t* bp = b_row0 + r * kRStride;
        float bd_self;
        if constexpr (kAligned) {
            bd_self = __half2float(*reinterpret_cast<const __half*>(bp));
            b0[r] = load_u32_smem<true>(bp + 2 + 4 * tig);
            b1[r] = load_u32_smem<true>(bp + 18 + 4 * tig);
        } else {
            const uint32_t w0 = *reinterpret_cast<const uint32_t*>(bp + 4 * tig);
            const uint32_t w1 = *reinterpret_cast<const uint32_t*>(bp + 4 + 4 * tig);
            bd_self = __half2float(__ushort_as_half(static_cast<uint16_t>(w0)));
            b0[r] = __funnelshift_r(w0, w1, 16);
            b1[r] = load_u32_smem<false>(bp + 18 + 4 * tig);
        }
        bd0[r] = __shfl_sync(0xFFFFFFFFu, bd_self, shfl_c0);
        bd1[r] = __shfl_sync(0xFFFFFFFFu, bd_self, shfl_c1);
    }

    const uint32_t aq_addr0 = aq_st_addr + static_cast<uint32_t>(sw_a(warp_m * (MT * 16) + a_row, S * 32 + a_col));
    const float* ad_row0 = ad_st + (warp_m * (MT * 16) + group) * 4 + S;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        uint32_t af0, af1, af2, af3;
        ldmatrix_x4(af0, af1, af2, af3, aq_addr0 + static_cast<uint32_t>(mt * 16 * kBK));
        const float ad0 = ad_row0[mt * 64];
        const float ad1 = ad_row0[mt * 64 + 32];
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            int id0, id1, id2, id3;
            mma_s8_k32(id0, id1, id2, id3, af0, af1, af2, af3, b0[r], b1[r]);
            acc[mt][r][0] = fmaf(static_cast<float>(id0), ad0 * bd0[r], acc[mt][r][0]);
            acc[mt][r][1] = fmaf(static_cast<float>(id1), ad0 * bd1[r], acc[mt][r][1]);
            acc[mt][r][2] = fmaf(static_cast<float>(id2), ad1 * bd0[r], acc[mt][r][2]);
            acc[mt][r][3] = fmaf(static_cast<float>(id3), ad1 * bd1[r], acc[mt][r][3]);
        }
    }
}

// Device-side MoE planner for 160 experts x Top-16 (0 host syncs).
__global__ void __launch_bounds__(256)
moe_plan_160_kernel(const int32_t* __restrict__ ids, int ncols,
                    int32_t* __restrict__ bounds, int32_t* __restrict__ tile_off,
                    int32_t* __restrict__ tok_idx, int32_t* __restrict__ dst_ids) {
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int32_t sh_cnt[kNExp];
    __shared__ int32_t sh_fill[kNExp];

    if (tid < kNExp) sh_cnt[tid] = 0;
    __syncthreads();

    const int n_jobs = ncols * kTopK;
    for (int i = tid; i < n_jobs; i += 256) {
        const int e = ids[i];
        atomicAdd(&sh_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0, tacc = 0;
        for (int e = 0; e < kNExp; ++e) {
            const int cnt = sh_cnt[e];
            sh_fill[e] = acc;
            bounds[e] = acc;
            tile_off[e] = tacc;
            acc += cnt;
            tacc += (cnt + kBT - 1) / kBT;
        }
        bounds[kNExp] = acc;
        tile_off[kNExp] = tacc;
    }
    __syncthreads();

    for (int i = tid; i < n_jobs; i += 256) {
        const int e = ids[i];
        const int slot = atomicAdd(&sh_fill[e], 1);
        tok_idx[slot] = i / kTopK;
        dst_ids[slot] = i;  // i = t * kTopK + r (exact rank-order slot!)
    }
}

// Token-space block-32 INT8 activation quantizer (`float[T][K]` -> `int8_t[T][K]` + `float[T][K/32]`).
__global__ void __launch_bounds__(256)
quantize_q8_act_kernel(const float* __restrict__ x, int8_t* __restrict__ codes,
                       float* __restrict__ scales, int T, int K) {
    const int nb = K >> 5;
    const int t = static_cast<int>(blockIdx.y);
    const int blk = static_cast<int>(blockIdx.x) * 32 + (static_cast<int>(threadIdx.x) >> 3);
    const int sub = static_cast<int>(threadIdx.x) & 7;
    if (t >= T) return;

    const bool active = (blk < nb);
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active) {
        const int col = (blk << 5) + (sub << 2);
        v = *reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + col);
    }
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    if (active) {
        const int col = (blk << 5) + (sub << 2);
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
        const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.x * inv_d))));
        const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.y * inv_d))));
        const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.z * inv_d))));
        const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.w * inv_d))));
        *reinterpret_cast<uint32_t*>(codes + static_cast<size_t>(t) * K + col) =
            q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (sub == 0) scales[static_cast<size_t>(t) * nb + blk] = d;
    }
}

__global__ void __launch_bounds__(256)
rmsnorm_quantize_q8_act_kernel(const float* __restrict__ x, const float* __restrict__ w, float eps,
                               int8_t* __restrict__ codes, float* __restrict__ scales,
                               int ncols, int K) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= ncols) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int grp = tid >> 3, sub = tid & 7;
    const int nb = K >> 5;

    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    uint32_t* c_u32 = reinterpret_cast<uint32_t*>(codes + static_cast<size_t>(t) * K);
    float* s_row = scales + static_cast<size_t>(t) * nb;

    __shared__ float sh_red[8];
    if (nb <= 128) {
        float4 vx[4];
        float ss = 0.0f;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int blk = it * 32 + grp;
            if (blk < nb) {
                const float4 v = x4[it * 256 + tid];
                vx[it] = v;
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        ss = warp_sum_down(ss);
        if (lane == 0) sh_red[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float bss = (lane < 8) ? sh_red[lane] : 0.0f;
            bss = warp_sum_down(bss);
            if (lane == 0) sh_red[0] = 1.0f / sqrtf(bss / static_cast<float>(K) + eps);
        }
        __syncthreads();
        const float inv = sh_red[0];

#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int blk = it * 32 + grp;
            const bool active = (blk < nb);
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (active) {
                v = vx[it];
                if (w4 != nullptr) {
                    const float4 wv = __ldg(w4 + it * 256 + tid);
                    v.x = (v.x * inv) * wv.x;
                    v.y = (v.y * inv) * wv.y;
                    v.z = (v.z * inv) * wv.z;
                    v.w = (v.w * inv) * wv.w;
                } else {
                    v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
                }
            }
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            if (active) {
                const float d = amax * (1.0f / 127.0f);
                const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
                const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.x * inv_d))));
                const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.y * inv_d))));
                const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.z * inv_d))));
                const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.w * inv_d))));
                c_u32[it * 256 + tid] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                if (sub == 0) s_row[blk] = d;
            }
        }
        return;
    }

    const int n_iters = (nb + 31) >> 5;
    float ss = 0.0f;
    for (int it = 0; it < n_iters; ++it) {
        const int blk = it * 32 + grp;
        if (blk < nb) {
            const float4 v = x4[it * 256 + tid];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    ss = warp_sum_down(ss);
    if (lane == 0) sh_red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float bss = (lane < 8) ? sh_red[lane] : 0.0f;
        bss = warp_sum_down(bss);
        if (lane == 0) sh_red[0] = 1.0f / sqrtf(bss / static_cast<float>(K) + eps);
    }
    __syncthreads();
    const float inv = sh_red[0];

    for (int it = 0; it < n_iters; ++it) {
        const int blk = it * 32 + grp;
        const bool active = (blk < nb);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (active) {
            v = x4[it * 256 + tid];
            if (w4 != nullptr) {
                const float4 wv = __ldg(w4 + it * 256 + tid);
                v.x = (v.x * inv) * wv.x;
                v.y = (v.y * inv) * wv.y;
                v.z = (v.z * inv) * wv.z;
                v.w = (v.w * inv) * wv.w;
            } else {
                v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
            }
        }
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        if (active) {
            const float d = amax * (1.0f / 127.0f);
            const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
            const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.x * inv_d))));
            const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.y * inv_d))));
            const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.z * inv_d))));
            const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.w * inv_d))));
            c_u32[it * 256 + tid] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            if (sub == 0) s_row[blk] = d;
        }
    }
}

__global__ void __launch_bounds__(256)
swiglu_mul_q8_act_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                         int8_t* __restrict__ codes, float* __restrict__ scales,
                         int ncols, int n_ff) {
    const int nb = n_ff >> 5;
    const int t = static_cast<int>(blockIdx.y);
    const int blk = static_cast<int>(blockIdx.x) * 32 + (static_cast<int>(threadIdx.x) >> 3);
    const int sub = static_cast<int>(threadIdx.x) & 7;
    if (t >= ncols) return;

    const bool active = (blk < nb);
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active) {
        const size_t off = static_cast<size_t>(t) * n_ff + (blk << 5) + (sub << 2);
        const float4 g = *reinterpret_cast<const float4*>(gate + off);
        const float4 u = *reinterpret_cast<const float4*>(up + off);
        v = make_float4(silu_mul(g.x, u.x), silu_mul(g.y, u.y),
                        silu_mul(g.z, u.z), silu_mul(g.w, u.w));
    }
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    if (active) {
        const int col = (blk << 5) + (sub << 2);
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
        const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.x * inv_d))));
        const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.y * inv_d))));
        const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.z * inv_d))));
        const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.w * inv_d))));
        *reinterpret_cast<uint32_t*>(codes + static_cast<size_t>(t) * n_ff + col) =
            q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (sub == 0) scales[static_cast<size_t>(t) * nb + blk] = d;
    }
}

struct MoePrefillArgs {
    const uint8_t* const* gate_ptrs;
    const uint8_t* gate_base;
    size_t gate_stride;
    const uint8_t* const* up_ptrs;
    const uint8_t* up_base;
    size_t up_stride;
    const uint8_t* const* dn_ptrs;
    const uint8_t* dn_base;
    size_t dn_stride;
    const int32_t* bounds;
    const int32_t* tile_off;
    const int32_t* tok_idx;
    const int32_t* dst_ids;
    const int8_t* ax_q;
    const float* ax_d;
    int8_t* ah_q;
    float* ah_d;
    uint16_t* parts_f16;
};

// Binary-search expert index `ex` owning tile `global_tile` in `tile_off[0..kNExp]`.
[[maybe_unused]] __device__ __forceinline__ int find_expert_for_tile(const int32_t* tile_off, int global_tile) {
    int lo = 0, hi = kNExp;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (tile_off[mid] <= global_tile) lo = mid; else hi = mid;
    }
    return lo;
}

// Grouped Fused Gate + Up + SwiGLU + block-32 Q8_act quantize (`64 tokens x 32 SwiGLU channels (64 weight rows) x K=128`).
// 36 KiB static SMEM (<= 48 KiB), 2 CTAs/SM, STACK: 0 on both sm_89 and sm_120.
__global__ void __launch_bounds__(kGemmThreads, 2)
moe_q8_gu_swiglu_tc_kernel(const MoePrefillArgs p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int gtile = static_cast<int>(blockIdx.y);
    if (gtile >= p.tile_off[kNExp]) return;

    __shared__ __align__(128) uint8_t smem[kSmem64];
    __shared__ int32_t sh_tok[kBT];

    const int ex = find_expert_for_tile(p.tile_off, gtile);
    const int tl = gtile - p.tile_off[ex];
    const int b0 = p.bounds[ex];
    const int cnt = p.bounds[ex + 1] - b0;
    const int t_start = tl * kBT;
    const int cnt_tile = (cnt - t_start < kBT) ? (cnt - t_start) : kBT;
    const int row0 = b0 + t_start;
    const int rb = static_cast<int>(blockIdx.x);  // 0..15 (32 SwiGLU channels per CTA = 1 exact Q8 block!)
    const int n0 = rb * 32;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < kBT) {
        const int idx = (tid < cnt_tile) ? (row0 + tid) : (b0 + cnt - 1);
        sh_tok[tid] = p.tok_idx[idx];
    }
    __syncthreads();

    const uint8_t* g_w = (p.gate_ptrs != nullptr) ? p.gate_ptrs[ex] : (p.gate_base + static_cast<size_t>(ex) * p.gate_stride);
    const uint8_t* u_w = (p.up_ptrs != nullptr)   ? p.up_ptrs[ex]   : (p.up_base + static_cast<size_t>(ex) * p.up_stride);

    uint8_t* aq_base = smem;
    float* ad_base = reinterpret_cast<float*>(aq_base + kST * kAQStage);
    uint8_t* b_base = reinterpret_cast<uint8_t*>(ad_base + kST * kBT * 4);

    constexpr int kNB = kNE >> 5;               // 64
    constexpr int kNKT = kNE / kBK;             // 16
    constexpr uint32_t kRowB = kNB * kQ8BlockBytes;  // 2176 B

    const int warp = tid >> 5, lane = tid & 31;
    const int warp_m = 0;
    const int warp_n = warp;  // 0..3 (8 Gate rows + 8 Up rows per warp)
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int shfl_c0 = (2 * tig) * 4;
    const int shfl_c1 = (2 * tig + 1) * 4;

    auto load_stage = [&](int st, int kt) {
        uint8_t* aq_st = aq_base + st * kAQStage;
        float* ad_st = ad_base + st * (kBT * 4);
        uint8_t* b_st = b_base + st * kBStage;
        const int k0 = kt * kBK;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = tid + i * kGemmThreads;
            const int r = q >> 3, c16 = q & 7;
            const int tr = sh_tok[r];
            cp_async16_cg(aq_st + sw_a(r, c16 * 16), p.ax_q + static_cast<size_t>(tr) * kNE + k0 + c16 * 16);
        }
        if (tid < kBT) {
            const int tr = sh_tok[tid];
            cp_async16_cg(ad_st + tid * 4, p.ax_d + static_cast<size_t>(tr) * kNB + kt * 4);
        }
        const int shift = (kt & 1) * 8;
        // Rows 0..31 = Gate[n0..n0+31], Rows 32..63 = Up[n0..n0+31].
#pragma unroll
        for (int i = tid; i < kBN * kBRowChunks; i += kGemmThreads) {
            const int r = i / kBRowChunks;
            const int c = i - r * kBRowChunks;
            const bool is_up = (r >= 32);
            const int gr = n0 + (r & 31);
            const uint8_t* wsrc = is_up ? u_w : g_w;
            const uint8_t* src = wsrc + static_cast<size_t>(gr) * kRowB + static_cast<size_t>(kt) * kBRowBytes - shift + c * 16;
            cp_async16_cg(b_st + r * kBRowStride + c * 16, src);
        }
        cp_commit();
    };

    float acc[4][2][4] = {};
    load_stage(0, 0);
    for (int kt = 0; kt < kNKT; ++kt) {
        const bool has_next = (kt + 1 < kNKT);
        if (has_next) {
            load_stage((kt + 1) & 1, kt + 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const int st = kt & 1;
        const uint32_t aq_st_addr = smem_addr(aq_base + st * kAQStage);
        const float* ad_st = ad_base + st * (kBT * 4);
        const uint8_t* b_st = b_base + st * kBStage;
        const int shift = (kt & 1) * 8;

        q8_sub_step<0, 4, 2, true>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, a_row, a_col, shfl_c0, shfl_c1, acc);
        q8_sub_step<1, 4, 2, true>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, a_row, a_col, shfl_c0, shfl_c1, acc);
        q8_sub_step<2, 4, 2, true>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, a_row, a_col, shfl_c0, shfl_c1, acc);
        q8_sub_step<3, 4, 2, true>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, a_row, a_col, shfl_c0, shfl_c1, acc);

        if (has_next) __syncthreads();
    }

    // Fused SwiGLU + block-32 Q8_act quantize epilogue reusing smem (0 H_f16 HBM round-trip!).
    __syncthreads();
    float* sh_h = reinterpret_cast<float*>(smem);  // [64][32] = 8 KiB
    const int lcol = warp_n * 8 + 2 * tig;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int ta = mt * 16 + group;
        const int tb = ta + 8;
        if (ta < cnt_tile) {
            *reinterpret_cast<float2*>(sh_h + ta * 32 + lcol) = make_float2(
                silu_mul(acc[mt][0][0], acc[mt][1][0]),
                silu_mul(acc[mt][0][1], acc[mt][1][1]));
        }
        if (tb < cnt_tile) {
            *reinterpret_cast<float2*>(sh_h + tb * 32 + lcol) = make_float2(
                silu_mul(acc[mt][0][2], acc[mt][1][2]),
                silu_mul(acc[mt][0][3], acc[mt][1][3]));
        }
    }
    __syncthreads();

    // 128 threads = 16 groups of 8 lanes; 4 uniform iterations cover up to 64 tokens.
    const int grp = tid >> 3;  // 0..15
    const int sub = tid & 7;   // 0..7
    constexpr int kNBH = kNFFExp >> 5;  // 16
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int t = it * 16 + grp;
        const bool active = (t < cnt_tile);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (active) {
            v = *reinterpret_cast<const float4*>(sh_h + t * 32 + sub * 4);
        }
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        if (active) {
            const float d = amax * (1.0f / 127.0f);
            const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
            const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.x * inv_d))));
            const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.y * inv_d))));
            const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.z * inv_d))));
            const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8(__float2int_rn(v.w * inv_d))));
            const int slot = row0 + t;
            *reinterpret_cast<uint32_t*>(p.ah_q + static_cast<size_t>(slot) * kNFFExp + n0 + sub * 4) =
                q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            if (sub == 0) p.ah_d[static_cast<size_t>(slot) * kNBH + rb] = d;
        }
    }
#else
    (void) p;
#endif
}

// Grouped Down INT8 TC GEMM (`64 tokens x 64 rows x K=128`, contiguous ah_q/ah_d -> FP16 parts_f16 in rank order).
__global__ void __launch_bounds__(kGemmThreads, 2)
moe_q8_down_tc_kernel(const MoePrefillArgs p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int gtile = static_cast<int>(blockIdx.y);
    if (gtile >= p.tile_off[kNExp]) return;

    __shared__ __align__(128) uint8_t smem[kSmem64];
    __shared__ int32_t sh_dst[kBT];

    const int ex = find_expert_for_tile(p.tile_off, gtile);
    const int tl = gtile - p.tile_off[ex];
    const int b0 = p.bounds[ex];
    const int cnt = p.bounds[ex + 1] - b0;
    const int t_start = tl * kBT;
    const int cnt_tile = (cnt - t_start < kBT) ? (cnt - t_start) : kBT;
    const int row0 = b0 + t_start;
    const int n0 = static_cast<int>(blockIdx.x) * kBN;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < kBT && tid < cnt_tile) {
        sh_dst[tid] = p.dst_ids[row0 + tid];
    }
    __syncthreads();

    const uint8_t* d_w = (p.dn_ptrs != nullptr) ? p.dn_ptrs[ex] : (p.dn_base + static_cast<size_t>(ex) * p.dn_stride);

    uint8_t* aq_base = smem;
    float* ad_base = reinterpret_cast<float*>(aq_base + kST * kAQStage);
    uint8_t* b_base = reinterpret_cast<uint8_t*>(ad_base + kST * kBT * 4);

    constexpr int kNB = kNFFExp >> 5;               // 16
    constexpr int kNKT = kNFFExp / kBK;             // 4
    constexpr uint32_t kRowB = kNB * kQ8BlockBytes; // 544 B

    const int warp = tid >> 5, lane = tid & 31;
    const int warp_m = 0;
    const int warp_n = warp;  // 0..3 (16 rows each = NR=2)
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int shfl_c0 = (2 * tig) * 4;
    const int shfl_c1 = (2 * tig + 1) * 4;

    auto load_stage = [&](int st, int kt) {
        uint8_t* aq_st = aq_base + st * kAQStage;
        float* ad_st = ad_base + st * (kBT * 4);
        uint8_t* b_st = b_base + st * kBStage;
        const int k0 = kt * kBK;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = tid + i * kGemmThreads;
            const int r = q >> 3, c16 = q & 7;
            const int slot = (r < cnt_tile) ? (row0 + r) : (row0 + cnt_tile - 1);
            cp_async16_cg(aq_st + sw_a(r, c16 * 16), p.ah_q + static_cast<size_t>(slot) * kNFFExp + k0 + c16 * 16);
        }
        if (tid < kBT) {
            const int slot = (tid < cnt_tile) ? (row0 + tid) : (row0 + cnt_tile - 1);
            cp_async16_cg(ad_st + tid * 4, p.ah_d + static_cast<size_t>(slot) * kNB + kt * 4);
        }
        const int shift = (kt & 1) * 8;
#pragma unroll
        for (int i = tid; i < kBN * kBRowChunks; i += kGemmThreads) {
            const int r = i / kBRowChunks;
            const int c = i - r * kBRowChunks;
            const int gr = n0 + r;
            const uint8_t* src = d_w + static_cast<size_t>(gr) * kRowB + static_cast<size_t>(kt) * kBRowBytes - shift + c * 16;
            cp_async16_cg(b_st + r * kBRowStride + c * 16, src);
        }
        cp_commit();
    };

    float acc[4][2][4] = {};
    load_stage(0, 0);
    for (int kt = 0; kt < kNKT; ++kt) {
        const bool has_next = (kt + 1 < kNKT);
        if (has_next) {
            load_stage((kt + 1) & 1, kt + 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const int st = kt & 1;
        const uint32_t aq_st_addr = smem_addr(aq_base + st * kAQStage);
        const float* ad_st = ad_base + st * (kBT * 4);
        const uint8_t* b_st = b_base + st * kBStage;
        const int shift = (kt & 1) * 8;

        q8_sub_step<0, 4, 2, false>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, a_row, a_col, shfl_c0, shfl_c1, acc);
        q8_sub_step<1, 4, 2, false>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, a_row, a_col, shfl_c0, shfl_c1, acc);
        q8_sub_step<2, 4, 2, false>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, a_row, a_col, shfl_c0, shfl_c1, acc);
        q8_sub_step<3, 4, 2, false>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, a_row, a_col, shfl_c0, shfl_c1, acc);

        if (has_next) __syncthreads();
    }

    // Epilogue: scatter FP16 pairs to rank-ordered slot `dst_ids[row0 + t]` = `tok * 16 + rank`.
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int col = n0 + warp_n * 16 + r * 8 + 2 * tig;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int ta = mt * 16 + group;
            const int tb = ta + 8;
            if (ta < cnt_tile) {
                const __half2 h2 = __floats2half2_rn(acc[mt][r][0], acc[mt][r][1]);
                *reinterpret_cast<uint32_t*>(p.parts_f16 + static_cast<size_t>(sh_dst[ta]) * kNE + col) =
                    *reinterpret_cast<const uint32_t*>(&h2);
            }
            if (tb < cnt_tile) {
                const __half2 h2 = __floats2half2_rn(acc[mt][r][2], acc[mt][r][3]);
                *reinterpret_cast<uint32_t*>(p.parts_f16 + static_cast<size_t>(sh_dst[tb]) * kNE + col) =
                    *reinterpret_cast<const uint32_t*>(&h2);
            }
        }
    }
#else
    (void) p;
#endif
}

// Vectorized deterministic rank-order (r=0..15) FP16 combine + optional shared_out + optional resid.
// 256 threads x 8 channels = 2048 exact per token; 16B coalesced uint4 loads & float4 stores.
__global__ void __launch_bounds__(256)
combine_f16_rank16_kernel(const uint16_t* __restrict__ parts_f16, const float* __restrict__ wts,
                          const float* __restrict__ shared_out, const float* __restrict__ resid,
                          float* __restrict__ out, int ncols) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= ncols) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int c0 = tid * 8;

    __shared__ float sh_w[kTopK];
    if (tid < kTopK) sh_w[tid] = wts[static_cast<size_t>(tok) * kTopK + tid];
    __syncthreads();

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    const uint16_t* pbase = parts_f16 + static_cast<size_t>(tok) * kTopK * kNE + c0;

#pragma unroll
    for (int r = 0; r < kTopK; ++r) {
        const float w = sh_w[r];
        const uint4 h8 = *reinterpret_cast<const uint4*>(pbase + static_cast<size_t>(r) * kNE);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h8.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h8.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h8.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h8.w));
        s0 = fmaf(f0.x, w, s0); s1 = fmaf(f0.y, w, s1);
        s2 = fmaf(f1.x, w, s2); s3 = fmaf(f1.y, w, s3);
        s4 = fmaf(f2.x, w, s4); s5 = fmaf(f2.y, w, s5);
        s6 = fmaf(f3.x, w, s6); s7 = fmaf(f3.y, w, s7);
    }

    const size_t off = static_cast<size_t>(tok) * kNE + c0;
    if (shared_out != nullptr) {
        const float4 a = *reinterpret_cast<const float4*>(shared_out + off);
        const float4 b = *reinterpret_cast<const float4*>(shared_out + off + 4);
        s0 += a.x; s1 += a.y; s2 += a.z; s3 += a.w;
        s4 += b.x; s5 += b.y; s6 += b.z; s7 += b.w;
    }
    if (resid != nullptr) {
        const float4 a = *reinterpret_cast<const float4*>(resid + off);
        const float4 b = *reinterpret_cast<const float4*>(resid + off + 4);
        s0 += a.x; s1 += a.y; s2 += a.z; s3 += a.w;
        s4 += b.x; s5 += b.y; s6 += b.z; s7 += b.w;
    }
    *reinterpret_cast<float4*>(out + off)     = make_float4(s0, s1, s2, s3);
    *reinterpret_cast<float4*>(out + off + 4) = make_float4(s4, s5, s6, s7);
}

// ---------------------------------------------------------------------------------------------------------------
// Dense Prefill Direct Q8_0 INT8 Tensor-Core GEMM (64x64x128 & 128x128x128)
// ---------------------------------------------------------------------------------------------------------------
struct GemmQ8Args {
    const uint8_t* w_q8;
    const int8_t* act_q;
    const float* act_d;
    int T, N, K;
    int n_segs;
    OutSeg seg[kMaxSegs];
};

__global__ void __launch_bounds__(kGemmThreads, 2)
q8_0_gemm_64x64_kernel(const GemmQ8Args p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(128) uint8_t smem[kSmem64];
    uint8_t* aq_base = smem;
    float* ad_base = reinterpret_cast<float*>(aq_base + kST * kAQStage);
    uint8_t* b_base = reinterpret_cast<uint8_t*>(ad_base + kST * kBT * 4);

    const int n_tiles = (p.N + kBN - 1) / kBN;
    const int t_tiles = (p.T + kBT - 1) / kBT;
    constexpr int kG = 8;
    const int gsz = kG * t_tiles;
    const int grp = static_cast<int>(blockIdx.x) / gsz;
    const int rem = static_cast<int>(blockIdx.x) - grp * gsz;
    const int rg = (grp + 1) * kG <= n_tiles ? kG : (n_tiles - grp * kG);
    const int nt = grp * kG + rem % rg;
    const int tt = rem / rg;

    const int n0 = nt * kBN;
    const int t0 = tt * kBT;
    const int nb = p.K >> 5;
    const int nkt = p.K / kBK;
    const uint32_t row_bytes = static_cast<uint32_t>(nb) * kQ8BlockBytes;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int warp_m = 0, warp_n = warp;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int shfl_c0 = (2 * tig) * 4;
    const int shfl_c1 = (2 * tig + 1) * 4;

    auto load_stage = [&](int st, int kt) {
        uint8_t* aq_st = aq_base + st * kAQStage;
        float* ad_st = ad_base + st * (kBT * 4);
        uint8_t* b_st = b_base + st * kBStage;
        const int k0 = kt * kBK;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = tid + i * kGemmThreads;
            const int r = q >> 3, c16 = q & 7;
            const int tr = (t0 + r < p.T) ? (t0 + r) : (p.T - 1);
            cp_async16_cg(aq_st + sw_a(r, c16 * 16), p.act_q + static_cast<size_t>(tr) * p.K + k0 + c16 * 16);
        }
        if (tid < kBT) {
            const int tr = (t0 + tid < p.T) ? (t0 + tid) : (p.T - 1);
            cp_async16_cg(ad_st + tid * 4, p.act_d + static_cast<size_t>(tr) * nb + kt * 4);
        }
        const int shift = (kt & 1) * 8;
#pragma unroll
        for (int i = tid; i < kBN * kBRowChunks; i += kGemmThreads) {
            const int r = i / kBRowChunks;
            const int c = i - r * kBRowChunks;
            const int gr = (n0 + r < p.N) ? (n0 + r) : (p.N - 1);
            const uint8_t* src = p.w_q8 + static_cast<size_t>(gr) * row_bytes + static_cast<size_t>(kt) * kBRowBytes - shift + c * 16;
            cp_async16_cg(b_st + r * kBRowStride + c * 16, src);
        }
        cp_commit();
    };

    float acc[4][2][4] = {};
    load_stage(0, 0);
    for (int kt = 0; kt < nkt; ++kt) {
        const bool has_next = (kt + 1 < nkt);
        if (has_next) {
            load_stage((kt + 1) & 1, kt + 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const int st = kt & 1;
        const uint32_t aq_st_addr = smem_addr(aq_base + st * kAQStage);
        const float* ad_st = ad_base + st * (kBT * 4);
        const uint8_t* b_st = b_base + st * kBStage;
        const int shift = (kt & 1) * 8;

        q8_sub_step<0, 4, 2, false>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, a_row, a_col, shfl_c0, shfl_c1, acc);
        q8_sub_step<1, 4, 2, false>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, a_row, a_col, shfl_c0, shfl_c1, acc);
        q8_sub_step<2, 4, 2, false>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, a_row, a_col, shfl_c0, shfl_c1, acc);
        q8_sub_step<3, 4, 2, false>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, a_row, a_col, shfl_c0, shfl_c1, acc);

        if (has_next) __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int col = n0 + warp_n * 16 + r * 8 + 2 * tig;
        if (col >= p.N) continue;
        float* seg_dst = p.seg[0].dst;
        int seg_row0 = p.seg[0].row0;
        int seg_rows = p.seg[0].rows;
        if (p.n_segs > 1) {
#pragma unroll
            for (int si = 1; si < kMaxSegs; ++si) {
                if (si < p.n_segs && col >= p.seg[si].row0) {
                    seg_dst = p.seg[si].dst;
                    seg_row0 = p.seg[si].row0;
                    seg_rows = p.seg[si].rows;
                }
            }
        }
        const int lc = col - seg_row0;
        if (seg_dst == nullptr || lc + 1 >= seg_rows) continue;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int ta = t0 + mt * 16 + group;
            const int tb = ta + 8;
            if (ta < p.T) {
                *reinterpret_cast<float2*>(seg_dst + static_cast<size_t>(ta) * seg_rows + lc) =
                    make_float2(acc[mt][r][0], acc[mt][r][1]);
            }
            if (tb < p.T) {
                *reinterpret_cast<float2*>(seg_dst + static_cast<size_t>(tb) * seg_rows + lc) =
                    make_float2(acc[mt][r][2], acc[mt][r][3]);
            }
        }
    }
#else
    (void) p;
#endif
}

__global__ void __launch_bounds__(kThreads128, 1)
q8_0_gemm_128x128_kernel(const GemmQ8Args p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* aq_base = smem;
    float* ad_base = reinterpret_cast<float*>(aq_base + kST * kAQStage128);
    uint8_t* b_base = reinterpret_cast<uint8_t*>(ad_base + kST * kBT128 * 4);

    const int n_tiles = (p.N + kBN128 - 1) / kBN128;
    const int t_tiles = (p.T + kBT128 - 1) / kBT128;
    constexpr int kG = 8;
    const int gsz = kG * t_tiles;
    const int grp = static_cast<int>(blockIdx.x) / gsz;
    const int rem = static_cast<int>(blockIdx.x) - grp * gsz;
    const int rg = (grp + 1) * kG <= n_tiles ? kG : (n_tiles - grp * kG);
    const int nt = grp * kG + rem % rg;
    const int tt = rem / rg;

    const int n0 = nt * kBN128;
    const int t0 = tt * kBT128;
    const int nb = p.K >> 5;
    const int nkt = p.K / kBK;
    const uint32_t row_bytes = static_cast<uint32_t>(nb) * kQ8BlockBytes;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int shfl_c0 = (2 * tig) * 4;
    const int shfl_c1 = (2 * tig + 1) * 4;

    auto load_stage = [&](int st, int kt) {
        uint8_t* aq_st = aq_base + st * kAQStage128;
        float* ad_st = ad_base + st * (kBT128 * 4);
        uint8_t* b_st = b_base + st * kBStage128;
        const int k0 = kt * kBK;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = tid + i * kThreads128;
            const int r = q >> 3, c16 = q & 7;
            const int tr = (t0 + r < p.T) ? (t0 + r) : (p.T - 1);
            cp_async16_cg(aq_st + sw_a(r, c16 * 16), p.act_q + static_cast<size_t>(tr) * p.K + k0 + c16 * 16);
        }
        if (tid < kBT128) {
            const int tr = (t0 + tid < p.T) ? (t0 + tid) : (p.T - 1);
            cp_async16_cg(ad_st + tid * 4, p.act_d + static_cast<size_t>(tr) * nb + kt * 4);
        }
        const int shift = (kt & 1) * 8;
#pragma unroll
        for (int i = tid; i < kBN128 * kBRowChunks; i += kThreads128) {
            const int r = i / kBRowChunks;
            const int c = i - r * kBRowChunks;
            const int gr = (n0 + r < p.N) ? (n0 + r) : (p.N - 1);
            const uint8_t* src = p.w_q8 + static_cast<size_t>(gr) * row_bytes + static_cast<size_t>(kt) * kBRowBytes - shift + c * 16;
            cp_async16_cg(b_st + r * kBRowStride + c * 16, src);
        }
        cp_commit();
    };

    float acc[4][4][4] = {};
    load_stage(0, 0);
    for (int kt = 0; kt < nkt; ++kt) {
        const bool has_next = (kt + 1 < nkt);
        if (has_next) {
            load_stage((kt + 1) & 1, kt + 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const int st = kt & 1;
        const uint32_t aq_st_addr = smem_addr(aq_base + st * kAQStage128);
        const float* ad_st = ad_base + st * (kBT128 * 4);
        const uint8_t* b_st = b_base + st * kBStage128;
        const int shift = (kt & 1) * 8;

        q8_sub_step<0, 4, 4, false>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, a_row, a_col, shfl_c0, shfl_c1, acc);
        q8_sub_step<1, 4, 4, false>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, a_row, a_col, shfl_c0, shfl_c1, acc);
        q8_sub_step<2, 4, 4, false>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, a_row, a_col, shfl_c0, shfl_c1, acc);
        q8_sub_step<3, 4, 4, false>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, a_row, a_col, shfl_c0, shfl_c1, acc);

        if (has_next) __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int col = n0 + warp_n * 32 + r * 8 + 2 * tig;
        if (col >= p.N) continue;
        float* seg_dst = p.seg[0].dst;
        int seg_row0 = p.seg[0].row0;
        int seg_rows = p.seg[0].rows;
        if (p.n_segs > 1) {
#pragma unroll
            for (int si = 1; si < kMaxSegs; ++si) {
                if (si < p.n_segs && col >= p.seg[si].row0) {
                    seg_dst = p.seg[si].dst;
                    seg_row0 = p.seg[si].row0;
                    seg_rows = p.seg[si].rows;
                }
            }
        }
        const int lc = col - seg_row0;
        if (seg_dst == nullptr || lc + 1 >= seg_rows) continue;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int ta = t0 + warp_m * 64 + mt * 16 + group;
            const int tb = ta + 8;
            if (ta < p.T) {
                *reinterpret_cast<float2*>(seg_dst + static_cast<size_t>(ta) * seg_rows + lc) =
                    make_float2(acc[mt][r][0], acc[mt][r][1]);
            }
            if (tb < p.T) {
                *reinterpret_cast<float2*>(seg_dst + static_cast<size_t>(tb) * seg_rows + lc) =
                    make_float2(acc[mt][r][2], acc[mt][r][3]);
            }
        }
    }
#else
    (void) p;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// 11. Multi-Quant Kernels (all 25 GGML types, sm_75..sm_120 portable, 0-ULP bit-exact M=1 vs M=2..8)
// ---------------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
embed_rows_f32_kernel(const float* __restrict__ table, const int32_t* __restrict__ d_toks,
                      float* __restrict__ out, int K) {
    const int t = static_cast<int>(blockIdx.x);
    const int32_t tok = d_toks[t];
    const float* src = table + static_cast<size_t>(tok) * K;
    float* dst = out + static_cast<size_t>(t) * K;
    for (int i = static_cast<int>(threadIdx.x); i < K; i += 256) dst[i] = src[i];
}

__global__ void __launch_bounds__(256)
embed_rows_f16_kernel(const __half* __restrict__ table, const int32_t* __restrict__ d_toks,
                      float* __restrict__ out, int K) {
    const int t = static_cast<int>(blockIdx.x);
    const int32_t tok = d_toks[t];
    const __half* src = table + static_cast<size_t>(tok) * K;
    float* dst = out + static_cast<size_t>(t) * K;
    for (int i = static_cast<int>(threadIdx.x); i < K; i += 256) dst[i] = __half2float(src[i]);
}

__global__ void __launch_bounds__(256)
embed_rows_bf16_kernel(const uint16_t* __restrict__ table, const int32_t* __restrict__ d_toks,
                       float* __restrict__ out, int K) {
    const int t = static_cast<int>(blockIdx.x);
    const int32_t tok = d_toks[t];
    const uint16_t* src = table + static_cast<size_t>(tok) * K;
    float* dst = out + static_cast<size_t>(t) * K;
    for (int i = static_cast<int>(threadIdx.x); i < K; i += 256) dst[i] = qdev::bf16_u16_to_f32(src[i]);
}

__global__ void __launch_bounds__(256)
embed_rows_mxfp4_kernel(const uint8_t* __restrict__ table, size_t row_bytes,
                        const int32_t* __restrict__ d_toks, float* __restrict__ out, int K) {
    const int t = static_cast<int>(blockIdx.x);
    const int32_t tok = d_toks[t];
    const uint8_t* row = table + static_cast<size_t>(tok) * row_bytes;
    float* dst = out + static_cast<size_t>(t) * K;
    const int nb = K / 32;
    for (int idx = static_cast<int>(threadIdx.x); idx < nb * 16; idx += 256) {
        const int b = idx >> 4;
        const int j = idx & 15;
        const uint8_t* blk = row + static_cast<size_t>(b) * 17u;
        const float d = qdev::e8m0_to_f32_half(blk[0]);
        const uint8_t q = blk[1 + j];
        dst[b * 32 + j + 0]  = static_cast<float>(kvalues_fp4[q & 0x0Fu]) * d;
        dst[b * 32 + j + 16] = static_cast<float>(kvalues_fp4[q >> 4]) * d;
    }
}

__global__ void __launch_bounds__(256)
f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

__global__ void __launch_bounds__(256)
f16_to_f32_kernel(const __half* __restrict__ src, float* __restrict__ dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
    if (i < n) dst[i] = __half2float(src[i]);
}

__global__ void __launch_bounds__(256)
bf16_to_f16_kernel(const uint16_t* __restrict__ src, __half* __restrict__ dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
    if (i < n) dst[i] = __float2half_rn(qdev::bf16_u16_to_f32(src[i]));
}

__global__ void __launch_bounds__(256)
bf16_to_f32_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
    if (i < n) dst[i] = qdev::bf16_u16_to_f32(src[i]);
}

template <typename DstT>
__global__ void __launch_bounds__(256)
dequant_mxfp4_kernel(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t n_blocks) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
    const int64_t b = idx >> 4;
    if (b >= n_blocks) return;
    const int j = static_cast<int>(idx & 15);
    const uint8_t* blk = src + static_cast<size_t>(b) * 17u;
    const float d = qdev::e8m0_to_f32_half(blk[0]);
    const uint8_t q = blk[1 + j];
    const float v0 = static_cast<float>(kvalues_fp4[q & 0x0Fu]) * d;
    const float v1 = static_cast<float>(kvalues_fp4[q >> 4]) * d;
    if constexpr (sizeof(DstT) == 2) {
        dst[b * 32 + j + 0]  = __float2half_rn(v0);
        dst[b * 32 + j + 16] = __float2half_rn(v1);
    } else {
        dst[b * 32 + j + 0]  = v0;
        dst[b * 32 + j + 16] = v1;
    }
}

// Multi-column (1..8) row-invariant MXFP4 x Q8_1 dp4a GEMV (0-ULP bit-exact M=1 vs M=2..8).
template <int MaxC>
__global__ void __launch_bounds__(128)
gemv_mxfp4_multi_kernel(const uint8_t* __restrict__ W, size_t row_bytes,
                        const block_q8_1* __restrict__ xq, float* __restrict__ y,
                        int nrows, int K, int ncols, int col_off) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= nrows) return;
    const int nb = K >> 5;
    const uint8_t* wrow = W + static_cast<size_t>(row) * row_bytes;
    float acc[MaxC];
#pragma unroll
    for (int c = 0; c < MaxC; ++c) acc[c] = 0.0f;

    for (int kbx = lane; kbx < nb; kbx += 32) {
        const uint8_t* blk = wrow + static_cast<size_t>(kbx) * 17u;
        const float dm = qdev::e8m0_to_f32_half(blk[0]);
        int2 v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = qdev::get_int_from_table_16(qdev::get_int_b1(blk + 1, 4 * j), kvalues_fp4);
        }
#pragma unroll
        for (int c = 0; c < MaxC; ++c) {
            if (c < ncols) {
                const block_q8_1* bq = xq + static_cast<size_t>(col_off + c) * nb + kbx;
                int sumi = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sumi = MCPM5_DP4A(v[j].x, qdev::get_int_b4(bq->qs, j + 0), sumi);
                    sumi = MCPM5_DP4A(v[j].y, qdev::get_int_b4(bq->qs, j + 4), sumi);
                }
                acc[c] = fmaf(static_cast<float>(sumi), dm * __low2float(bq->ds), acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < MaxC; ++c) {
        if (c < ncols) {
            const float s = warp_sum_down(acc[c]);
            if (lane == 0) y[static_cast<size_t>(col_off + c) * nrows + row] = s;
        }
    }
}

// Multi-column (1..8) row-invariant F32/F16/BF16 GEMV (uses exact F32 activation when available, else Q8_1).
template <int TY, int MaxC, bool UseF32>
__global__ void __launch_bounds__(128)
gemv_float_multi_kernel(const uint8_t* __restrict__ W, size_t row_bytes,
                        const block_q8_1* __restrict__ xq, const float* __restrict__ xf,
                        float* __restrict__ y, int nrows, int K, int ncols, int col_off) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= nrows) return;
    const uint8_t* wrow = W + static_cast<size_t>(row) * row_bytes;
    float acc[MaxC];
#pragma unroll
    for (int c = 0; c < MaxC; ++c) acc[c] = 0.0f;

    if constexpr (UseF32) {
        for (int k = lane; k < K; k += 32) {
            float wv = 0.0f;
            if constexpr (TY == 0) wv = reinterpret_cast<const float*>(wrow)[k];
            else if constexpr (TY == 1) wv = __half2float(reinterpret_cast<const __half*>(wrow)[k]);
            else wv = qdev::bf16_u16_to_f32(reinterpret_cast<const uint16_t*>(wrow)[k]);
#pragma unroll
            for (int c = 0; c < MaxC; ++c) {
                if (c < ncols) {
                    acc[c] = fmaf(wv, xf[static_cast<size_t>(col_off + c) * K + k], acc[c]);
                }
            }
        }
    } else {
        const int nb = K >> 5;
        for (int kbx = lane; kbx < nb; kbx += 32) {
#pragma unroll
            for (int c = 0; c < MaxC; ++c) {
                if (c < ncols) {
                    const block_q8_1* bq = xq + static_cast<size_t>(col_off + c) * nb + kbx;
                    acc[c] += qdev::Mcpm5Fmt<TY>::dot(wrow, bq, kbx, 0);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < MaxC; ++c) {
        if (c < ncols) {
            const float s = warp_sum_down(acc[c]);
            if (lane == 0) y[static_cast<size_t>(col_off + c) * nrows + row] = s;
        }
    }
}

template <int TY>
void launch_gemv_float(const void* W, size_t row_bytes, const void* xq, const float* x_f32,
                       float* y, int nrows, int K, int ncols, cudaStream_t s) {
    const unsigned grid = static_cast<unsigned>((nrows + 3) / 4);
    const auto* wb = static_cast<const uint8_t*>(W);
    const auto* xb = static_cast<const block_q8_1*>(xq);
    const bool use_f32 = (x_f32 != nullptr);
    for (int off = 0; off < ncols; off += 8) {
        const int n = (ncols - off < 8) ? (ncols - off) : 8;
        if (use_f32) {
            if (n == 1) gemv_float_multi_kernel<TY, 1, true><<<grid, 128, 0, s>>>(wb, row_bytes, xb, x_f32, y, nrows, K, n, off);
            else if (n == 2) gemv_float_multi_kernel<TY, 2, true><<<grid, 128, 0, s>>>(wb, row_bytes, xb, x_f32, y, nrows, K, n, off);
            else if (n <= 4) gemv_float_multi_kernel<TY, 4, true><<<grid, 128, 0, s>>>(wb, row_bytes, xb, x_f32, y, nrows, K, n, off);
            else gemv_float_multi_kernel<TY, 8, true><<<grid, 128, 0, s>>>(wb, row_bytes, xb, x_f32, y, nrows, K, n, off);
        } else {
            if (n == 1) gemv_float_multi_kernel<TY, 1, false><<<grid, 128, 0, s>>>(wb, row_bytes, xb, x_f32, y, nrows, K, n, off);
            else if (n == 2) gemv_float_multi_kernel<TY, 2, false><<<grid, 128, 0, s>>>(wb, row_bytes, xb, x_f32, y, nrows, K, n, off);
            else if (n <= 4) gemv_float_multi_kernel<TY, 4, false><<<grid, 128, 0, s>>>(wb, row_bytes, xb, x_f32, y, nrows, K, n, off);
            else gemv_float_multi_kernel<TY, 8, false><<<grid, 128, 0, s>>>(wb, row_bytes, xb, x_f32, y, nrows, K, n, off);
        }
    }
}

// Fast fused Gate+Up+SwiGLU grouped MoE decode/verify kernel for hot quant types when gate_type == up_type.
template <int TY, int MaxC>
__global__ void __launch_bounds__(128, 2)
moe_gu_swiglu_t_grouped_kernel(const uint8_t* const* __restrict__ gate_ptrs,
                               const uint8_t* __restrict__ gate_base, size_t gate_stride,
                               const uint8_t* const* __restrict__ up_ptrs,
                               const uint8_t* __restrict__ up_base, size_t up_stride,
                               size_t row_bytes,
                               const VerifyExpertGroup* __restrict__ groups,
                               const int32_t* __restrict__ n_unique_d,
                               const Q8_1Blk* __restrict__ xq_all,
                               Q8_1Blk* __restrict__ hq_all) {
    const int u = static_cast<int>(blockIdx.y);
    if (u >= *n_unique_d) return;
    const int blk32 = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;

    __shared__ VerifyExpertGroup sh_g;
    if (tid == 0) sh_g = groups[u];
    __syncthreads();
    const int cnt = sh_g.cnt;
    const int ex = sh_g.expert;
    const uint8_t* g_base = (gate_ptrs != nullptr) ? gate_ptrs[ex] : (gate_base + static_cast<size_t>(ex) * gate_stride);
    const uint8_t* u_base = (up_ptrs != nullptr)   ? up_ptrs[ex]   : (up_base + static_cast<size_t>(ex) * up_stride);

    constexpr int kNB = kNE / kQ8BlockElems;  // 64
    __shared__ uint32_t sh_xq_raw[MaxC * kNB * 9];
    __shared__ float sh_h[MaxC * 32];
    for (int c = 0; c < cnt; ++c) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(xq_all + static_cast<size_t>(sh_g.toks[c]) * kNB);
        uint32_t* dst = sh_xq_raw + static_cast<size_t>(c) * kNB * 9;
        for (int i = tid; i < kNB * 9; i += 128) dst[i] = src[i];
    }
    __syncthreads();
    const block_q8_1* sh_xq = reinterpret_cast<const block_q8_1*>(sh_xq_raw);

    using F = qdev::Mcpm5Fmt<TY>;
    constexpr int kBlocks = kNE / F::qk;
    constexpr int kCalls = kBlocks * F::ipb;
    constexpr int kQ8PerBlk = F::qk / 32;

#pragma unroll 1
    for (int r_iter = 0; r_iter < 8; ++r_iter) {
        const int r_local = warp * 8 + r_iter;
        const int row = blk32 * 32 + r_local;
        const uint8_t* gw = g_base + static_cast<size_t>(row) * row_bytes;
        const uint8_t* uw = u_base + static_cast<size_t>(row) * row_bytes;

        float sg[MaxC], su[MaxC];
#pragma unroll
        for (int c = 0; c < MaxC; ++c) { sg[c] = 0.0f; su[c] = 0.0f; }

        for (int call = lane; call < kCalls; call += 32) {
            const int kbx = call / F::ipb;
            const int iqs = (call % F::ipb) * F::step;
#pragma unroll
            for (int c = 0; c < MaxC; ++c) {
                if (MaxC == 1 || c < cnt) {
                    const block_q8_1* bq = sh_xq + static_cast<size_t>(c) * kNB + kbx * kQ8PerBlk;
                    sg[c] += F::dot(gw, bq, kbx, iqs);
                    su[c] += F::dot(uw, bq, kbx, iqs);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < MaxC; ++c) {
            if (MaxC == 1 || c < cnt) {
                const float gv = warp_sum_down(sg[c]);
                const float uv = warp_sum_down(su[c]);
                if (lane == 0) sh_h[c * 32 + r_local] = silu_mul(gv, uv);
            }
        }
    }
    __syncthreads();
    if constexpr (MaxC == 1) {
        if (warp == 0) {
            Q8_1Blk* dst = hq_all + static_cast<size_t>(sh_g.jobs[0]) * (kNFFExp / 32) + blk32;
            warp_store_q8_1(sh_h[lane], dst, lane);
        }
    } else {
        for (int c = warp; c < cnt; c += 4) {
            Q8_1Blk* dst = hq_all + static_cast<size_t>(sh_g.jobs[c]) * (kNFFExp / 32) + blk32;
            warp_store_q8_1(sh_h[c * 32 + lane], dst, lane);
        }
    }
}

// Unified grouped MoE single-projection kernel for ALL 25 GGML quant types (Gate, Up, or Down).
template <int TY, int MaxC, bool TokIndexed>
__global__ void __launch_bounds__(256)
moe_proj_any_grouped_kernel(const uint8_t* const* __restrict__ w_ptrs,
                            const uint8_t* __restrict__ w_base, size_t w_stride,
                            size_t row_bytes,
                            const VerifyExpertGroup* __restrict__ groups,
                            const int32_t* __restrict__ n_unique_d,
                            const Q8_1Blk* __restrict__ xq_all,
                            float* __restrict__ out_jobs,
                            int nrows, int K) {
    const int u = static_cast<int>(blockIdx.y);
    if (u >= *n_unique_d) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;

    __shared__ VerifyExpertGroup sh_g;
    if (tid == 0) sh_g = groups[u];
    __syncthreads();
    const int cnt = sh_g.cnt;
    const int ex = sh_g.expert;
    const uint8_t* wb = (w_ptrs != nullptr) ? w_ptrs[ex] : (w_base + static_cast<size_t>(ex) * w_stride);

    const int nb_q8 = K >> 5;
    constexpr int kMaxNb = kNE / 32;  // 64 (covers both K=2048 and K=512)
    __shared__ uint32_t sh_xq_raw[MaxC * kMaxNb * 9];
    const int words_per_col = nb_q8 * 9;
    for (int c = 0; c < cnt; ++c) {
        const int src_idx = TokIndexed ? sh_g.toks[c] : sh_g.jobs[c];
        const uint32_t* src = reinterpret_cast<const uint32_t*>(xq_all + static_cast<size_t>(src_idx) * nb_q8);
        uint32_t* dst = sh_xq_raw + static_cast<size_t>(c) * words_per_col;
        for (int i = tid; i < words_per_col; i += 256) dst[i] = src[i];
    }
    __syncthreads();
    const block_q8_1* sh_xq = reinterpret_cast<const block_q8_1*>(sh_xq_raw);

    using F = qdev::Mcpm5Fmt<TY>;
    const int total_calls = (K / F::qk) * F::ipb;
    constexpr int kQ8PerBlk = F::qk / 32;

#pragma unroll
    for (int r_iter = 0; r_iter < 2; ++r_iter) {
        const int row = static_cast<int>(blockIdx.x) * 16 + warp * 2 + r_iter;
        if (row >= nrows) continue;
        const uint8_t* wrow = wb + static_cast<size_t>(row) * row_bytes;
        float acc[MaxC];
#pragma unroll
        for (int c = 0; c < MaxC; ++c) acc[c] = 0.0f;

        for (int call = lane; call < total_calls; call += 32) {
            const int kbx = call / F::ipb;
            const int iqs = (call % F::ipb) * F::step;
#pragma unroll
            for (int c = 0; c < MaxC; ++c) {
                if (MaxC == 1 || c < cnt) {
                    const block_q8_1* bq = sh_xq + static_cast<size_t>(c) * nb_q8 + kbx * kQ8PerBlk;
                    acc[c] += F::dot(wrow, bq, kbx, iqs);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < MaxC; ++c) {
            if (MaxC == 1 || c < cnt) {
                const float s = warp_sum_down(acc[c]);
                if (lane == 0) out_jobs[static_cast<size_t>(sh_g.jobs[c]) * nrows + row] = s;
            }
        }
    }
}

template <int MaxC, bool TokIndexed>
void dispatch_moe_proj_any(uint32_t type, size_t row_bytes,
                           const uint8_t* const* w_ptrs, const uint8_t* w_base, size_t w_stride,
                           const VerifyExpertGroup* groups, const int32_t* n_unique_d,
                           const Q8_1Blk* xq_all, float* out_jobs,
                           int nrows, int K, int max_groups, cudaStream_t s) {
    const dim3 grid(static_cast<unsigned>((nrows + 15) / 16), static_cast<unsigned>(max_groups));
    switch (type) {
#define MCPM5_CASE_PROJ(T) \
    case T: \
        moe_proj_any_grouped_kernel<T, MaxC, TokIndexed><<<grid, 256, 0, s>>>( \
            w_ptrs, w_base, w_stride, row_bytes, groups, n_unique_d, xq_all, out_jobs, nrows, K); \
        break;
        MCPM5_ALL_QUANT_TYPES(MCPM5_CASE_PROJ)
#undef MCPM5_CASE_PROJ
    default:
        std::fprintf(stderr, "mcpm5: unsupported MoE quant type %u\n", type);
        std::exit(1);
    }
}

template <int MaxC>
bool try_launch_moe_gu_swiglu_fused(uint32_t type, size_t row_bytes,
                                    const uint8_t* const* gate_ptrs, const uint8_t* gate_base, size_t gate_stride,
                                    const uint8_t* const* up_ptrs, const uint8_t* up_base, size_t up_stride,
                                    const VerifyExpertGroup* groups, const int32_t* n_unique_d,
                                    const Q8_1Blk* xq_all, Q8_1Blk* hq_all,
                                    int max_groups, cudaStream_t s) {
    const dim3 grid(kNFFExp / 32, static_cast<unsigned>(max_groups));
    switch (type) {
#define MCPM5_CASE_GU(T) \
    case T: \
        moe_gu_swiglu_t_grouped_kernel<T, MaxC><<<grid, 128, 0, s>>>( \
            gate_ptrs, gate_base, gate_stride, up_ptrs, up_base, up_stride, \
            row_bytes, groups, n_unique_d, xq_all, hq_all); \
        return true;
        MCPM5_CASE_GU(2)
        MCPM5_CASE_GU(12)
        MCPM5_CASE_GU(13)
        MCPM5_CASE_GU(14)
        MCPM5_CASE_GU(20)
        MCPM5_CASE_GU(23)
        MCPM5_CASE_GU(39)
        MCPM5_CASE_GU(40)
#undef MCPM5_CASE_GU
    default:
        return false;
    }
}

// Prefill MoE FP16 helpers
__global__ void __launch_bounds__(256)
moe_gather_f16_rows_kernel(const __half* __restrict__ x_f16, const int32_t* __restrict__ tok_idx,
                           int b0, int cnt, int K, __half* __restrict__ dst_f16) {
    const int r = static_cast<int>(blockIdx.y);
    if (r >= cnt) return;
    const int tok = tok_idx[b0 + r];
    const __half* src = x_f16 + static_cast<size_t>(tok) * K;
    __half* dst = dst_f16 + static_cast<size_t>(r) * K;
    const int n4 = K >> 3;  // 8 halves = 16 bytes
    if ((K & 7) == 0 && ((((uintptr_t) src | (uintptr_t) dst) & 15u) == 0)) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x); i < n4; i += static_cast<int>(gridDim.x) * 256) {
            d4[i] = s4[i];
        }
    } else {
        for (int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x); i < K; i += static_cast<int>(gridDim.x) * 256) {
            dst[i] = src[i];
        }
    }
}

__global__ void __launch_bounds__(256)
moe_swiglu_split_to_f16_kernel(const float* __restrict__ gu_f32, __half* __restrict__ h_f16,
                               int cnt, int n_ff) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int total = cnt * n_ff;
    if (idx >= total) return;
    const int r = idx / n_ff;
    const int c = idx - r * n_ff;
    const float g = gu_f32[static_cast<size_t>(r) * (2 * n_ff) + c];
    const float u = gu_f32[static_cast<size_t>(r) * (2 * n_ff) + n_ff + c];
    h_f16[idx] = __float2half_rn(silu_mul(g, u));
}

__global__ void __launch_bounds__(256)
moe_scatter_f32_to_f16_parts_kernel(const float* __restrict__ src_f32, const int32_t* __restrict__ dst_ids,
                                    int b0, int cnt, int K, __half* __restrict__ parts_f16) {
    const int r = static_cast<int>(blockIdx.y);
    if (r >= cnt) return;
    const int slot = dst_ids[b0 + r];
    const float* src = src_f32 + static_cast<size_t>(r) * K;
    __half* dst = parts_f16 + static_cast<size_t>(slot) * K;
    for (int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x); i < K; i += static_cast<int>(gridDim.x) * 256) {
        dst[i] = __float2half_rn(src[i]);
    }
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Public host launch wrappers (`namespace slender::mcpm5gpu`)
// ---------------------------------------------------------------------------------------------------------------
int flash_decode_splits(int64_t n_k) noexcept {
    if (n_k <= kFlashSplitKeys) return 1;
    const int64_t s = (n_k + kFlashSplitKeys - 1) / kFlashSplitKeys;
    return static_cast<int>(s > kFlashMaxSplits ? kFlashMaxSplits : s);
}

size_t flash_decode_partial_bytes(int n_splits, int ncols) noexcept {
    if (n_splits <= 0 || ncols <= 0) return 0;
    return static_cast<size_t>(ncols) * kNH * static_cast<size_t>(n_splits) * (kHD + 2) * sizeof(float);
}

size_t q8_act_bytes(int ncols, int K) noexcept {
    if (ncols <= 0 || K <= 0) return 0;
    const size_t codes = align256(static_cast<size_t>(ncols) * static_cast<size_t>(K));
    const size_t scales = align256(static_cast<size_t>(ncols) * static_cast<size_t>(K / 32) * sizeof(float));
    return codes + scales;
}

size_t moe_q8_decode_scratch_bytes(int max_ncols) noexcept {
    if (max_ncols <= 0) return 0;
    const size_t max_jobs = static_cast<size_t>(max_ncols) * kTopK;
    size_t off = 0;
    off = align256(off + max_jobs * sizeof(VerifyExpertGroup));
    off = align256(off + sizeof(int32_t));
    off = align256(off + q8_1_bytes(kNFFExp, static_cast<int>(max_jobs)));
    off = align256(off + max_jobs * kNE * sizeof(float));
    return off;
}

size_t moe_any_decode_scratch_bytes(int max_ncols) noexcept {
    if (max_ncols <= 0) return 0;
    const size_t max_jobs = static_cast<size_t>(max_ncols) * kTopK;
    size_t off = moe_q8_decode_scratch_bytes(max_ncols);
    // Optional gate/up FP32 intermediates for mixed gate_type != up_type or non-fused quant types (~512 KiB at M=8)
    off = align256(off + max_jobs * kNFFExp * sizeof(float));
    off = align256(off + max_jobs * kNFFExp * sizeof(float));
    return off;
}

size_t moe_q8_prefill_scratch_bytes(int max_ncols) noexcept {
    if (max_ncols <= 0) return 0;
    const size_t n_jobs = static_cast<size_t>(max_ncols) * kTopK;
    size_t off = 0;
    off = align256(off + static_cast<size_t>(kNExp + 1) * sizeof(int32_t));  // bounds
    off = align256(off + static_cast<size_t>(kNExp + 1) * sizeof(int32_t));  // tile_off
    off = align256(off + n_jobs * sizeof(int32_t));                          // tok_idx
    off = align256(off + n_jobs * sizeof(int32_t));                          // dst_ids
    off = align256(off + n_jobs * kNFFExp * sizeof(int8_t));                 // ah_q
    off = align256(off + n_jobs * (kNFFExp / 32) * sizeof(float));           // ah_d
    const size_t x_slab = q8_act_bytes(max_ncols, kNE);
    const size_t parts_slab = n_jobs * kNE * sizeof(uint16_t);
    off = align256(off + (x_slab > parts_slab ? x_slab : parts_slab));
    return off;
}

bool mcpm5_device_no_tensor_cores() noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return true;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return true;
    const int cc = slender::cc_major_of(prop.major) * 10 + slender::cc_minor_of(prop.minor);
    // Volta (sm_70) has FP16 Tensor Cores (cuBLAS TC GEMM); only Pascal (< 70) and
    // GTX 16xx / Quadro T-series Turing parts lack Tensor Cores.
    if (cc < 70) return true;
    if (cc == 75) {
        const char* nm = prop.name;
        if (std::strstr(nm, "GTX 16") != nullptr ||
            std::strstr(nm, "T400") != nullptr || std::strstr(nm, "T500") != nullptr ||
            std::strstr(nm, "T550") != nullptr || std::strstr(nm, "T600") != nullptr ||
            std::strstr(nm, "T1000") != nullptr || std::strstr(nm, "T2000") != nullptr) {
            return true;
        }
    }
    return false;
}

bool mcpm5_device_has_sm80_tc() noexcept {
#if defined(SLENDER_USE_HIP)
    return false;   // NVIDIA assembly; HIP reports the gfx major as the compute capability
#endif
    const char* no_tc = std::getenv("SLENDER_MCPM5_NO_TC");
    if (no_tc != nullptr && no_tc[0] != '\0' && std::strcmp(no_tc, "0") != 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return false;
    const int cc = slender::cc_major_of(prop.major) * 10 + slender::cc_minor_of(prop.minor);
    if (cc < 80) return false;
    return !mcpm5_device_no_tensor_cores();
}

void mcpm5_kernels_warmup() {
    cudaFuncAttributes attr{};
    (void) cudaFuncGetAttributes(&attr, embed_rows_q8_0_kernel);
    (void) cudaFuncGetAttributes(&attr, rmsnorm_f32_kernel);
    (void) cudaFuncGetAttributes(&attr, quantize_q8_1_kernel);
    (void) cudaFuncGetAttributes(&attr, neox_rope_kv_store_q8_kernel);
    (void) cudaFuncGetAttributes(&attr, router_sigmoid_topk16_kernel);
    if (mcpm5_device_has_sm80_tc()) {
        (void) cudaFuncGetAttributes(&attr, moe_q8_gu_swiglu_tc_kernel);
        (void) cudaFuncGetAttributes(&attr, moe_q8_down_tc_kernel);
        (void) cudaFuncGetAttributes(&attr, q8_0_gemm_64x64_kernel);
        (void) cudaFuncSetAttribute(q8_0_gemm_128x128_kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    kSmem128);
    }
    (void) cudaGetLastError();
}

void embed_rows_q8_0(const void* tok_embd_q8, const int32_t* d_toks, float* out,
                     int ncols, int K, cudaStream_t s) {
    if (ncols <= 0 || K <= 0) return;
    const int nb = K / kQ8BlockElems;
    embed_rows_q8_0_kernel<<<static_cast<unsigned>(ncols), 256, 0, s>>>(
        static_cast<const uint8_t*>(tok_embd_q8), q8_0_row_bytes(K), d_toks, nb, out);
}

void embed_rows_any(uint32_t type, size_t row_bytes, const void* tok_embd, const int32_t* d_toks,
                    float* out, int ncols, int K, cudaStream_t s) {
    if (ncols <= 0 || K <= 0) return;
    if (type == 8) {
        embed_rows_q8_0(tok_embd, d_toks, out, ncols, K, s);
        return;
    }
    if (type == 0) {
        embed_rows_f32_kernel<<<static_cast<unsigned>(ncols), 256, 0, s>>>(
            static_cast<const float*>(tok_embd), d_toks, out, K);
        return;
    }
    if (type == 1) {
        embed_rows_f16_kernel<<<static_cast<unsigned>(ncols), 256, 0, s>>>(
            static_cast<const __half*>(tok_embd), d_toks, out, K);
        return;
    }
    if (type == 30) {
        embed_rows_bf16_kernel<<<static_cast<unsigned>(ncols), 256, 0, s>>>(
            static_cast<const uint16_t*>(tok_embd), d_toks, out, K);
        return;
    }
    if (type == 39) {
        embed_rows_mxfp4_kernel<<<static_cast<unsigned>(ncols), 256, 0, s>>>(
            static_cast<const uint8_t*>(tok_embd), row_bytes, d_toks, out, K);
        return;
    }
    if (slender::kernels::embed_type_supported(static_cast<int>(type))) {
        slender::kernels::iq_embed_rows(static_cast<int>(type), tok_embd, row_bytes, d_toks,
                                       static_cast<int64_t>(ncols), static_cast<int64_t>(K), out, s);
        return;
    }
    std::fprintf(stderr, "mcpm5: embed_rows_any unsupported quant type %u\n", type);
    std::exit(1);
}

void f32_to_f16(const float* src, uint16_t* dst, int64_t n_elems, cudaStream_t s) {
    if (n_elems <= 0) return;
    f32_to_f16_kernel<<<static_cast<unsigned>((n_elems + 255) / 256), 256, 0, s>>>(
        src, reinterpret_cast<__half*>(dst), n_elems);
}

void dequant_to_f16_any(uint32_t type, const void* src, int64_t n_elems, uint16_t* dst_f16, cudaStream_t s) {
    if (n_elems <= 0) return;
    if (type == 1) {
        cudaMemcpyAsync(dst_f16, src, static_cast<size_t>(n_elems) * sizeof(uint16_t),
                        cudaMemcpyDeviceToDevice, s);
        return;
    }
    if (type == 0) {
        f32_to_f16(static_cast<const float*>(src), dst_f16, n_elems, s);
        return;
    }
    if (type == 30) {
        bf16_to_f16_kernel<<<static_cast<unsigned>((n_elems + 255) / 256), 256, 0, s>>>(
            static_cast<const uint16_t*>(src), reinterpret_cast<__half*>(dst_f16), n_elems);
        return;
    }
    if (type == 39) {
        const int64_t n_blk = n_elems / 32;
        const int64_t n_threads = n_blk * 16;
        dequant_mxfp4_kernel<__half><<<static_cast<unsigned>((n_threads + 255) / 256), 256, 0, s>>>(
            static_cast<const uint8_t*>(src), reinterpret_cast<__half*>(dst_f16), n_blk);
        return;
    }
    if (slender::kernels::iq_supported(static_cast<int>(type))) {
        slender::kernels::iq_dequant_f16(static_cast<int>(type), src, n_elems, dst_f16, s);
        return;
    }
    std::fprintf(stderr, "mcpm5: dequant_to_f16_any unsupported quant type %u\n", type);
    std::exit(1);
}

void dequant_to_f32_any(uint32_t type, const void* src, int64_t n_elems, float* dst_f32, cudaStream_t s) {
    if (n_elems <= 0) return;
    if (type == 0) {
        cudaMemcpyAsync(dst_f32, src, static_cast<size_t>(n_elems) * sizeof(float),
                        cudaMemcpyDeviceToDevice, s);
        return;
    }
    if (type == 1) {
        f16_to_f32_kernel<<<static_cast<unsigned>((n_elems + 255) / 256), 256, 0, s>>>(
            static_cast<const __half*>(src), dst_f32, n_elems);
        return;
    }
    if (type == 30) {
        bf16_to_f32_kernel<<<static_cast<unsigned>((n_elems + 255) / 256), 256, 0, s>>>(
            static_cast<const uint16_t*>(src), dst_f32, n_elems);
        return;
    }
    if (type == 39) {
        const int64_t n_blk = n_elems / 32;
        const int64_t n_threads = n_blk * 16;
        dequant_mxfp4_kernel<float><<<static_cast<unsigned>((n_threads + 255) / 256), 256, 0, s>>>(
            static_cast<const uint8_t*>(src), dst_f32, n_blk);
        return;
    }
    if (slender::kernels::embed_type_supported(static_cast<int>(type))) {
        slender::kernels::iq_dequant_f32(static_cast<int>(type), src, n_elems, dst_f32, s);
        return;
    }
    std::fprintf(stderr, "mcpm5: dequant_to_f32_any unsupported quant type %u\n", type);
    std::exit(1);
}

void rmsnorm_f32(const float* x, const float* w, float* out,
                 int ncols, int K, float eps, cudaStream_t s) {
    if (ncols <= 0 || K <= 0) return;
    rmsnorm_f32_kernel<<<static_cast<unsigned>(ncols), 256, 0, s>>>(x, w, out, ncols, K, eps);
}

void rmsnorm_f32_q8_1(const float* x, const float* w, float* out_f32, void* out_q8_1,
                      int ncols, int K, float eps, cudaStream_t s) {
    if (ncols <= 0 || K <= 0) return;
    rmsnorm_f32_q8_1_kernel<<<static_cast<unsigned>(ncols), 256, 0, s>>>(
        x, w, out_f32, static_cast<Q8_1Blk*>(out_q8_1), ncols, K, eps);
}

void quantize_q8_1(const float* x, void* xq, int ncols, int K, cudaStream_t s) {
    if (ncols <= 0 || K <= 0) return;
    const int nb = K >> 5;
    const dim3 grid(static_cast<unsigned>((nb + 31) / 32), static_cast<unsigned>(ncols));
    quantize_q8_1_kernel<<<grid, 256, 0, s>>>(x, static_cast<Q8_1Blk*>(xq), ncols, K);
}

void gemv_q8_multi(const void* W_q8, const void* xq, float* y,
                   int nrows, int K, int ncols, cudaStream_t s) {
    SegArgs dummy{};
    launch_gemv_q8<false>(W_q8, xq, y, dummy, nrows, K, ncols, s);
}

void gemv_q8_multi_segs(const void* W_q8, const void* xq, const OutSeg* segs, int n_segs,
                        int nrows, int K, int ncols, cudaStream_t s) {
    if (n_segs <= 0 || n_segs > kMaxSegs) return;
    SegArgs sa{};
    sa.n_segs = n_segs;
    for (int i = 0; i < n_segs; ++i) sa.seg[i] = segs[i];
    launch_gemv_q8<true>(W_q8, xq, nullptr, sa, nrows, K, ncols, s);
}

void gemv_any_multi(uint32_t type, const void* W, size_t row_bytes,
                    const void* xq, const float* x_f32, float* y,
                    int nrows, int K, int ncols, cudaStream_t s) {
    if (nrows <= 0 || K <= 0 || ncols <= 0) return;
    if (type == 8) {
        gemv_q8_multi(W, xq, y, nrows, K, ncols, s);
        return;
    }
    if (slender::kernels::native_mmvq_supported(static_cast<int>(type))) {
        slender::kernels::native_mmvq(static_cast<int>(type), W, xq, y, K, nrows, ncols, s);
        return;
    }
    if (slender::kernels::iq_supported(static_cast<int>(type))) {
        slender::kernels::iq_mmvq(static_cast<int>(type), W, xq, y, K, nrows, ncols, s);
        return;
    }
    const unsigned grid = static_cast<unsigned>((nrows + 3) / 4);
    if (type == 39) {
        const auto* wb = static_cast<const uint8_t*>(W);
        const auto* xb = static_cast<const block_q8_1*>(xq);
        for (int off = 0; off < ncols; off += 8) {
            const int n = (ncols - off < 8) ? (ncols - off) : 8;
            if (n == 1) gemv_mxfp4_multi_kernel<1><<<grid, 128, 0, s>>>(wb, row_bytes, xb, y, nrows, K, n, off);
            else if (n == 2) gemv_mxfp4_multi_kernel<2><<<grid, 128, 0, s>>>(wb, row_bytes, xb, y, nrows, K, n, off);
            else if (n <= 4) gemv_mxfp4_multi_kernel<4><<<grid, 128, 0, s>>>(wb, row_bytes, xb, y, nrows, K, n, off);
            else gemv_mxfp4_multi_kernel<8><<<grid, 128, 0, s>>>(wb, row_bytes, xb, y, nrows, K, n, off);
        }
        return;
    }
    if (type == 0) { launch_gemv_float<0>(W, row_bytes, xq, x_f32, y, nrows, K, ncols, s); return; }
    if (type == 1) { launch_gemv_float<1>(W, row_bytes, xq, x_f32, y, nrows, K, ncols, s); return; }
    if (type == 30) { launch_gemv_float<30>(W, row_bytes, xq, x_f32, y, nrows, K, ncols, s); return; }
    std::fprintf(stderr, "mcpm5: gemv_any_multi unsupported quant type %u\n", type);
    std::exit(1);
}

void deinterleave_qkvg(const float* qkvg, float* q, float* k, float* v, float* gate,
                       int ncols, cudaStream_t s) {
    if (ncols <= 0) return;
    constexpr int kTot4 = (kNQ + kNKV + kNKV + kNQ) >> 2;  // 2176
    const dim3 grid(static_cast<unsigned>((kTot4 + 255) / 256), static_cast<unsigned>(ncols));
    deinterleave_qkvg_kernel<<<grid, 256, 0, s>>>(qkvg, q, k, v, gate, ncols);
}

void neox_rope_kv_store_q8(float* q, const float* k_in, const float* v_in,
                           void* k_cache, void* v_cache,
                           int ncols, int64_t pos0, const int32_t* d_pos0,
                           float rope_theta, cudaStream_t s) {
    if (ncols <= 0) return;
    neox_rope_kv_store_q8_kernel<<<static_cast<unsigned>(ncols), 256, 0, s>>>(
        q, k_in, v_in,
        static_cast<uint8_t*>(k_cache), static_cast<uint8_t*>(v_cache),
        ncols, pos0, d_pos0, rope_theta);
}

void gqa_flash_decode_q8(const float* q, const void* k_cache, const void* v_cache,
                         const float* gate, float* out_f32, void* out_q8_1,
                         void* partial_buf, int ncols, int64_t pos0,
                         const int32_t* d_pos0, int n_splits, cudaStream_t s) {
    if (ncols <= 0) return;
    if (n_splits <= 0) {
        n_splits = (d_pos0 == nullptr) ? flash_decode_splits(pos0 + ncols) : 1;
    }
    if (n_splits > 1 && partial_buf == nullptr) {
        n_splits = 1;
    }

    const uint8_t* kc = static_cast<const uint8_t*>(k_cache);
    const uint8_t* vc = static_cast<const uint8_t*>(v_cache);
    Q8_1Blk* oq = static_cast<Q8_1Blk*>(out_q8_1);
    float* pbuf = static_cast<float*>(partial_buf);

    for (int off = 0; off < ncols; off += 8) {
        const int n = (ncols - off < 8) ? (ncols - off) : 8;
        if (n == 1) {
            const dim3 grid(static_cast<unsigned>(n_splits), static_cast<unsigned>(kNKVH * (kQPerKV / 4)));
            gqa_flash_decode_q8_kernel<4, 1><<<grid, 256, 0, s>>>(
                q, kc, vc, gate, out_f32, oq, pbuf, n, off, pos0, d_pos0, n_splits);
        } else if (n == 2) {
            const dim3 grid(static_cast<unsigned>(n_splits), static_cast<unsigned>(kNKVH * (kQPerKV / 4)));
            gqa_flash_decode_q8_kernel<4, 2><<<grid, 256, 0, s>>>(
                q, kc, vc, gate, out_f32, oq, pbuf, n, off, pos0, d_pos0, n_splits);
        } else if (n <= 4) {
            const dim3 grid(static_cast<unsigned>(n_splits), static_cast<unsigned>(kNKVH * (kQPerKV / 4)));
            gqa_flash_decode_q8_kernel<4, 4><<<grid, 256, 0, s>>>(
                q, kc, vc, gate, out_f32, oq, pbuf, n, off, pos0, d_pos0, n_splits);
        } else {
            const dim3 grid(static_cast<unsigned>(n_splits), static_cast<unsigned>(kNKVH * (kQPerKV / 2)));
            gqa_flash_decode_q8_kernel<2, 8><<<grid, 256, 0, s>>>(
                q, kc, vc, gate, out_f32, oq, pbuf, n, off, pos0, d_pos0, n_splits);
        }
    }

    if (n_splits > 1) {
        const dim3 cgrid(static_cast<unsigned>(kNH), static_cast<unsigned>(ncols));
        gqa_flash_combine_kernel<<<cgrid, 128, 0, s>>>(pbuf, gate, out_f32, oq, n_splits);
    }
}

void router_sigmoid_topk16(const float* x, const float* w_router, const float* exp_probs_b,
                           int32_t* ids_out, float* wts_out,
                           int ncols, int n_exp, int top_k,
                           float route_scale, bool norm_w, cudaStream_t s) {
    if (ncols <= 0 || n_exp <= 0 || top_k <= 0) return;
    router_sigmoid_topk16_kernel<<<static_cast<unsigned>(ncols), 256, 0, s>>>(
        x, w_router, exp_probs_b, ids_out, wts_out, ncols, n_exp, top_k, route_scale, norm_w);
}

void swiglu_mul(const float* gate, const float* up, float* out, int n_elem, cudaStream_t s) {
    if (n_elem <= 0) return;
    if ((n_elem & 3) == 0 && ((((uintptr_t) gate | (uintptr_t) up | (uintptr_t) out) & 15u) == 0)) {
        const int n4 = n_elem >> 2;
        swiglu_mul_vec4_kernel<<<static_cast<unsigned>((n4 + 255) / 256), 256, 0, s>>>(
            reinterpret_cast<const float4*>(gate), reinterpret_cast<const float4*>(up),
            reinterpret_cast<float4*>(out), n4);
    } else {
        swiglu_mul_scalar_kernel<<<static_cast<unsigned>((n_elem + 255) / 256), 256, 0, s>>>(
            gate, up, out, n_elem);
    }
}

void swiglu_mul_q8_1(const float* gate, const float* up, void* out_q8_1,
                     int ncols, int n_ff, cudaStream_t s) {
    if (ncols <= 0 || n_ff <= 0) return;
    const int nb = n_ff >> 5;
    const dim3 grid(static_cast<unsigned>((nb + 31) / 32), static_cast<unsigned>(ncols));
    swiglu_mul_q8_1_kernel<<<grid, 256, 0, s>>>(gate, up, static_cast<Q8_1Blk*>(out_q8_1), ncols, n_ff);
}

void add_inplace(float* dst, const float* src, int n_elem, cudaStream_t s) {
    if (n_elem <= 0) return;
    if ((n_elem & 3) == 0 && ((((uintptr_t) dst | (uintptr_t) src) & 15u) == 0)) {
        const int n4 = n_elem >> 2;
        add_inplace_vec4_kernel<<<static_cast<unsigned>((n4 + 255) / 256), 256, 0, s>>>(
            reinterpret_cast<float4*>(dst), reinterpret_cast<const float4*>(src), n4);
    } else {
        add_inplace_scalar_kernel<<<static_cast<unsigned>((n_elem + 255) / 256), 256, 0, s>>>(dst, src, n_elem);
    }
}

void argmax_rows(const float* logits, int32_t* out_ids, int ncols, int vocab, cudaStream_t s) {
    if (ncols <= 0 || vocab <= 0) return;
    argmax_rows_kernel<<<static_cast<unsigned>(ncols), 256, 0, s>>>(logits, out_ids, ncols, vocab);
}

void moe_q8_decode_verify(const uint8_t* const* gate_ptrs, const void* gate_base, size_t gate_stride,
                          const uint8_t* const* up_ptrs, const void* up_base, size_t up_stride,
                          const uint8_t* const* dn_ptrs, const void* dn_base, size_t dn_stride,
                          const int32_t* ids, const float* wts, const void* x_q8_1,
                          const float* shared_out, const float* resid, float* out,
                          uint32_t* d_hits, void* scratch, size_t scratch_sz,
                          int ncols, cudaStream_t s) {
    if (ncols <= 0) return;
    const size_t need = moe_q8_decode_scratch_bytes(ncols);
    if (scratch == nullptr || scratch_sz < need) {
        std::fprintf(stderr, "mcpm5: moe_q8_decode_verify scratch too small (%zu < %zu for ncols=%d)\n",
                     scratch_sz, need, ncols);
        std::exit(1);
    }

    const int max_groups = ncols * kTopK;
    uint8_t* p = static_cast<uint8_t*>(scratch);
    size_t off = 0;
    auto take = [&](size_t bytes) -> void* {
        void* r = p + off;
        off = align256(off + bytes);
        return r;
    };

    auto* groups = static_cast<VerifyExpertGroup*>(take(static_cast<size_t>(max_groups) * sizeof(VerifyExpertGroup)));
    auto* n_unique_d = static_cast<int32_t*>(take(sizeof(int32_t)));
    auto* hq_all = static_cast<Q8_1Blk*>(take(q8_1_bytes(kNFFExp, max_groups)));
    auto* parts = static_cast<float*>(take(static_cast<size_t>(max_groups) * kNE * sizeof(float)));

    moe_group_verify_jobs_160_kernel<<<1, 32, 0, s>>>(ids, ncols, groups, n_unique_d, d_hits);

    const auto* gb = static_cast<const uint8_t*>(gate_base);
    const auto* ub = static_cast<const uint8_t*>(up_base);
    const auto* db = static_cast<const uint8_t*>(dn_base);
    const auto* xq = static_cast<const Q8_1Blk*>(x_q8_1);

    if (ncols == 1) {
        moe_gu_swiglu_q8_grouped_kernel<1><<<dim3(kNFFExp / 32, static_cast<unsigned>(max_groups)), 128, 0, s>>>(
            gate_ptrs, gb, gate_stride, up_ptrs, ub, up_stride, groups, n_unique_d, xq, hq_all);
        moe_down_q8_grouped_kernel<1><<<dim3(kNE / 16, static_cast<unsigned>(max_groups)), 256, 0, s>>>(
            dn_ptrs, db, dn_stride, groups, n_unique_d, hq_all, parts);
    } else {
        moe_gu_swiglu_q8_grouped_kernel<4><<<dim3(kNFFExp / 32, static_cast<unsigned>(max_groups)), 128, 0, s>>>(
            gate_ptrs, gb, gate_stride, up_ptrs, ub, up_stride, groups, n_unique_d, xq, hq_all);
        moe_down_q8_grouped_kernel<4><<<dim3(kNE / 16, static_cast<unsigned>(max_groups)), 256, 0, s>>>(
            dn_ptrs, db, dn_stride, groups, n_unique_d, hq_all, parts);
    }

    moe_combine_verify_kernel<<<dim3(kNE / 256, static_cast<unsigned>(ncols)), 256, 0, s>>>(
        parts, wts, shared_out, resid, out, ncols);
}

void moe_any_decode_verify(uint32_t gate_type, size_t gate_row_bytes,
                           const uint8_t* const* gate_ptrs, const void* gate_base, size_t gate_stride,
                           uint32_t up_type, size_t up_row_bytes,
                           const uint8_t* const* up_ptrs, const void* up_base, size_t up_stride,
                           uint32_t dn_type, size_t dn_row_bytes,
                           const uint8_t* const* dn_ptrs, const void* dn_base, size_t dn_stride,
                           const int32_t* ids, const float* wts, const void* x_q8_1,
                           const float* shared_out, const float* resid, float* out,
                           uint32_t* d_hits, void* scratch, size_t scratch_sz,
                           int ncols, cudaStream_t s) {
    if (ncols <= 0) return;
    if (gate_type == 8 && up_type == 8 && dn_type == 8) {
        moe_q8_decode_verify(gate_ptrs, gate_base, gate_stride,
                             up_ptrs, up_base, up_stride,
                             dn_ptrs, dn_base, dn_stride,
                             ids, wts, x_q8_1, shared_out, resid, out,
                             d_hits, scratch, scratch_sz, ncols, s);
        return;
    }

    const size_t need = moe_any_decode_scratch_bytes(ncols);
    if (scratch == nullptr || scratch_sz < need) {
        std::fprintf(stderr, "mcpm5: moe_any_decode_verify scratch too small (%zu < %zu for ncols=%d)\n",
                     scratch_sz, need, ncols);
        std::exit(1);
    }

    const int max_groups = ncols * kTopK;
    uint8_t* p = static_cast<uint8_t*>(scratch);
    size_t off = 0;
    auto take = [&](size_t bytes) -> void* {
        void* r = p + off;
        off = align256(off + bytes);
        return r;
    };

    auto* groups = static_cast<VerifyExpertGroup*>(take(static_cast<size_t>(max_groups) * sizeof(VerifyExpertGroup)));
    auto* n_unique_d = static_cast<int32_t*>(take(sizeof(int32_t)));
    auto* hq_all = static_cast<Q8_1Blk*>(take(q8_1_bytes(kNFFExp, max_groups)));
    auto* parts = static_cast<float*>(take(static_cast<size_t>(max_groups) * kNE * sizeof(float)));
    auto* g_buf = static_cast<float*>(take(static_cast<size_t>(max_groups) * kNFFExp * sizeof(float)));
    auto* u_buf = static_cast<float*>(take(static_cast<size_t>(max_groups) * kNFFExp * sizeof(float)));

    moe_group_verify_jobs_160_kernel<<<1, 32, 0, s>>>(ids, ncols, groups, n_unique_d, d_hits);

    const auto* gb = static_cast<const uint8_t*>(gate_base);
    const auto* ub = static_cast<const uint8_t*>(up_base);
    const auto* db = static_cast<const uint8_t*>(dn_base);
    const auto* xq = static_cast<const Q8_1Blk*>(x_q8_1);

    const bool same_gu = (gate_type == up_type && gate_row_bytes == up_row_bytes);
    if (ncols == 1) {
        if (!same_gu || !try_launch_moe_gu_swiglu_fused<1>(
                gate_type, gate_row_bytes, gate_ptrs, gb, gate_stride, up_ptrs, ub, up_stride,
                groups, n_unique_d, xq, hq_all, max_groups, s)) {
            dispatch_moe_proj_any<1, true>(gate_type, gate_row_bytes, gate_ptrs, gb, gate_stride,
                                           groups, n_unique_d, xq, g_buf, kNFFExp, kNE, max_groups, s);
            dispatch_moe_proj_any<1, true>(up_type, up_row_bytes, up_ptrs, ub, up_stride,
                                           groups, n_unique_d, xq, u_buf, kNFFExp, kNE, max_groups, s);
            swiglu_mul_q8_1(g_buf, u_buf, hq_all, max_groups, kNFFExp, s);
        }
        dispatch_moe_proj_any<1, false>(dn_type, dn_row_bytes, dn_ptrs, db, dn_stride,
                                        groups, n_unique_d, hq_all, parts, kNE, kNFFExp, max_groups, s);
    } else {
        if (!same_gu || !try_launch_moe_gu_swiglu_fused<4>(
                gate_type, gate_row_bytes, gate_ptrs, gb, gate_stride, up_ptrs, ub, up_stride,
                groups, n_unique_d, xq, hq_all, max_groups, s)) {
            dispatch_moe_proj_any<4, true>(gate_type, gate_row_bytes, gate_ptrs, gb, gate_stride,
                                           groups, n_unique_d, xq, g_buf, kNFFExp, kNE, max_groups, s);
            dispatch_moe_proj_any<4, true>(up_type, up_row_bytes, up_ptrs, ub, up_stride,
                                           groups, n_unique_d, xq, u_buf, kNFFExp, kNE, max_groups, s);
            swiglu_mul_q8_1(g_buf, u_buf, hq_all, max_groups, kNFFExp, s);
        }
        dispatch_moe_proj_any<4, false>(dn_type, dn_row_bytes, dn_ptrs, db, dn_stride,
                                        groups, n_unique_d, hq_all, parts, kNE, kNFFExp, max_groups, s);
    }

    moe_combine_verify_kernel<<<dim3(kNE / 256, static_cast<unsigned>(ncols)), 256, 0, s>>>(
        parts, wts, shared_out, resid, out, ncols);
}

void moe_plan_160(const int32_t* ids, int ncols,
                  int32_t* bounds, int32_t* tile_off, int32_t* tok_idx, int32_t* dst_ids, cudaStream_t s) {
    if (ncols <= 0) return;
    moe_plan_160_kernel<<<1, 256, 0, s>>>(ids, ncols, bounds, tile_off, tok_idx, dst_ids);
}

void moe_gather_f16_rows(const uint16_t* x_f16, const int32_t* tok_idx, int b0, int cnt, int K,
                         uint16_t* dst_f16, cudaStream_t s) {
    if (cnt <= 0 || K <= 0) return;
    const unsigned bx = static_cast<unsigned>((((K & 7) == 0 ? (K >> 3) : K) + 255) / 256);
    moe_gather_f16_rows_kernel<<<dim3(bx > 0 ? bx : 1u, static_cast<unsigned>(cnt)), 256, 0, s>>>(
        reinterpret_cast<const __half*>(x_f16), tok_idx, b0, cnt, K, reinterpret_cast<__half*>(dst_f16));
}

void moe_swiglu_split_to_f16(const float* gu_f32, uint16_t* h_f16, int cnt, int n_ff, cudaStream_t s) {
    if (cnt <= 0 || n_ff <= 0) return;
    const int total = cnt * n_ff;
    moe_swiglu_split_to_f16_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, s>>>(
        gu_f32, reinterpret_cast<__half*>(h_f16), cnt, n_ff);
}

void moe_scatter_f32_to_f16_parts(const float* src_f32, const int32_t* dst_ids, int b0, int cnt, int K,
                                  uint16_t* parts_f16, cudaStream_t s) {
    if (cnt <= 0 || K <= 0) return;
    const unsigned bx = static_cast<unsigned>((K + 255) / 256);
    moe_scatter_f32_to_f16_parts_kernel<<<dim3(bx, static_cast<unsigned>(cnt)), 256, 0, s>>>(
        src_f32, dst_ids, b0, cnt, K, reinterpret_cast<__half*>(parts_f16));
}

void moe_combine_f16_rank16(const uint16_t* parts_f16, const float* wts,
                            const float* shared_out, const float* resid, float* out,
                            int ncols, cudaStream_t s) {
    if (ncols <= 0) return;
    combine_f16_rank16_kernel<<<static_cast<unsigned>(ncols), 256, 0, s>>>(
        parts_f16, wts, shared_out, resid, out, ncols);
}

void verify_commit_hits(const int32_t* ids_all, uint32_t* const* hits_ptrs,
                        int n_managed, int n_accepted, int top_k, cudaStream_t s,
                        int layer_ids_stride) {
    if (n_managed <= 0 || n_accepted <= 0 || top_k <= 0) return;
    const int stride = (layer_ids_stride > 0) ? layer_ids_stride : (n_accepted * top_k);
    verify_commit_hits_kernel<<<static_cast<unsigned>(n_managed), 128, 0, s>>>(
        ids_all, hits_ptrs, n_managed, n_accepted, top_k, stride);
}

void moe_q8_prefill_grouped(const uint8_t* const* gate_ptrs, const void* gate_base, size_t gate_stride,
                            const uint8_t* const* up_ptrs, const void* up_base, size_t up_stride,
                            const uint8_t* const* dn_ptrs, const void* dn_base, size_t dn_stride,
                            const int32_t* ids, const float* wts, const float* x,
                            const float* shared_out, const float* resid, float* out,
                            void* scratch, size_t scratch_sz,
                            int ncols, cudaStream_t s) {
    if (ncols <= 0) return;
    const size_t need = moe_q8_prefill_scratch_bytes(ncols);
    if (scratch == nullptr || scratch_sz < need) {
        std::fprintf(stderr, "mcpm5: moe_q8_prefill_grouped scratch too small (%zu < %zu for ncols=%d)\n",
                     scratch_sz, need, ncols);
        std::exit(1);
    }

    const int n_jobs = ncols * kTopK;
    const int max_tiles = kNExp + (n_jobs + kBT - 1) / kBT;

    uint8_t* p = static_cast<uint8_t*>(scratch);
    size_t off = 0;
    auto take = [&](size_t bytes) -> void* {
        void* r = p + off;
        off = align256(off + bytes);
        return r;
    };

    auto* bounds   = static_cast<int32_t*>(take(static_cast<size_t>(kNExp + 1) * sizeof(int32_t)));
    auto* tile_off = static_cast<int32_t*>(take(static_cast<size_t>(kNExp + 1) * sizeof(int32_t)));
    auto* tok_idx  = static_cast<int32_t*>(take(static_cast<size_t>(n_jobs) * sizeof(int32_t)));
    auto* dst_ids  = static_cast<int32_t*>(take(static_cast<size_t>(n_jobs) * sizeof(int32_t)));
    auto* ah_q     = static_cast<int8_t*>(take(static_cast<size_t>(n_jobs) * kNFFExp * sizeof(int8_t)));
    auto* ah_d     = static_cast<float*>(take(static_cast<size_t>(n_jobs) * (kNFFExp / 32) * sizeof(float)));

    const size_t x_slab = q8_act_bytes(ncols, kNE);
    const size_t parts_slab = static_cast<size_t>(n_jobs) * kNE * sizeof(uint16_t);
    auto* slab = static_cast<uint8_t*>(take(x_slab > parts_slab ? x_slab : parts_slab));

    const size_t ax_codes_bytes = align256(static_cast<size_t>(ncols) * kNE);
    auto* ax_q = reinterpret_cast<int8_t*>(slab);
    auto* ax_d = reinterpret_cast<float*>(slab + ax_codes_bytes);
    auto* parts_f16 = reinterpret_cast<uint16_t*>(slab);

    // 1. Device-side MoE planner (0 host syncs).
    moe_plan_160_kernel<<<1, 256, 0, s>>>(ids, ncols, bounds, tile_off, tok_idx, dst_ids);

    // 2. Token-space block-32 INT8 activation quantizer.
    quantize_q8_act_kernel<<<dim3((kNE / 32 + 31) / 32, static_cast<unsigned>(ncols)), 256, 0, s>>>(
        x, ax_q, ax_d, ncols, kNE);

    MoePrefillArgs a{};
    a.gate_ptrs   = gate_ptrs;
    a.gate_base   = static_cast<const uint8_t*>(gate_base);
    a.gate_stride = gate_stride;
    a.up_ptrs     = up_ptrs;
    a.up_base     = static_cast<const uint8_t*>(up_base);
    a.up_stride   = up_stride;
    a.dn_ptrs     = dn_ptrs;
    a.dn_base     = static_cast<const uint8_t*>(dn_base);
    a.dn_stride   = dn_stride;
    a.bounds      = bounds;
    a.tile_off    = tile_off;
    a.tok_idx     = tok_idx;
    a.dst_ids     = dst_ids;
    a.ax_q        = ax_q;
    a.ax_d        = ax_d;
    a.ah_q        = ah_q;
    a.ah_d        = ah_d;
    a.parts_f16   = parts_f16;

    // 3. Fused Grouped Gate + Up + SwiGLU + block-32 H quantize (36 KiB SMEM, 0 H_f16 round-trip).
    moe_q8_gu_swiglu_tc_kernel<<<dim3(kNFFExp / 32, static_cast<unsigned>(max_tiles)), kGemmThreads, 0, s>>>(a);

    // 4. Grouped Down INT8 TC GEMM -> rank-ordered FP16 parts.
    moe_q8_down_tc_kernel<<<dim3(kNE / kBN, static_cast<unsigned>(max_tiles)), kGemmThreads, 0, s>>>(a);

    // 5. Vectorized deterministic rank-order combine (r=0..15) + shared_out + resid -> out.
    combine_f16_rank16_kernel<<<static_cast<unsigned>(ncols), 256, 0, s>>>(
        parts_f16, wts, shared_out, resid, out, ncols);
}

void quantize_q8_act(const float* x, void* act_buf, int ncols, int K, cudaStream_t s) {
    if (ncols <= 0 || K <= 0) return;
    const size_t codes_bytes = align256(static_cast<size_t>(ncols) * static_cast<size_t>(K));
    auto* codes = static_cast<int8_t*>(act_buf);
    auto* scales = reinterpret_cast<float*>(static_cast<uint8_t*>(act_buf) + codes_bytes);
    const int nb = K >> 5;
    quantize_q8_act_kernel<<<dim3(static_cast<unsigned>((nb + 31) / 32), static_cast<unsigned>(ncols)), 256, 0, s>>>(
        x, codes, scales, ncols, K);
}

void rmsnorm_quantize_q8_act(const float* x, const float* w, float eps, void* act_buf,
                             int ncols, int K, cudaStream_t s) {
    if (ncols <= 0 || K <= 0) return;
    const size_t codes_bytes = align256(static_cast<size_t>(ncols) * static_cast<size_t>(K));
    auto* codes = static_cast<int8_t*>(act_buf);
    auto* scales = reinterpret_cast<float*>(static_cast<uint8_t*>(act_buf) + codes_bytes);
    rmsnorm_quantize_q8_act_kernel<<<static_cast<unsigned>(ncols), 256, 0, s>>>(
        x, w, eps, codes, scales, ncols, K);
}

void swiglu_mul_q8_act(const float* gate, const float* up, void* act_buf,
                       int ncols, int n_ff, cudaStream_t s) {
    if (ncols <= 0 || n_ff <= 0) return;
    const size_t codes_bytes = align256(static_cast<size_t>(ncols) * static_cast<size_t>(n_ff));
    auto* codes = static_cast<int8_t*>(act_buf);
    auto* scales = reinterpret_cast<float*>(static_cast<uint8_t*>(act_buf) + codes_bytes);
    const int nb = n_ff >> 5;
    swiglu_mul_q8_act_kernel<<<dim3(static_cast<unsigned>((nb + 31) / 32), static_cast<unsigned>(ncols)), 256, 0, s>>>(
        gate, up, codes, scales, ncols, n_ff);
}

void gemm_q8_0_multi(const void* w_q8, const void* act_buf, int ncols, int nrows, int K,
                     const OutSeg* segs, int n_segs, cudaStream_t s) {
    if (ncols <= 0 || nrows <= 0 || K <= 0 || n_segs <= 0 || n_segs > kMaxSegs) return;
    const size_t codes_bytes = align256(static_cast<size_t>(ncols) * static_cast<size_t>(K));
    GemmQ8Args p{};
    p.w_q8   = static_cast<const uint8_t*>(w_q8);
    p.act_q  = static_cast<const int8_t*>(act_buf);
    p.act_d  = reinterpret_cast<const float*>(static_cast<const uint8_t*>(act_buf) + codes_bytes);
    p.T      = ncols;
    p.N      = nrows;
    p.K      = K;
    p.n_segs = n_segs;
    for (int i = 0; i < n_segs; ++i) p.seg[i] = segs[i];

    if (ncols >= 128 && nrows >= 2048) {
        static std::atomic<bool> cfg[64];
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 &&
            !cfg[dev].load(std::memory_order_acquire)) {
            (void) cudaFuncSetAttribute(q8_0_gemm_128x128_kernel,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        kSmem128);
            cfg[dev].store(true, std::memory_order_release);
        }
        const int n_tiles = (nrows + kBN128 - 1) / kBN128;
        const int t_tiles = (ncols + kBT128 - 1) / kBT128;
        q8_0_gemm_128x128_kernel<<<static_cast<unsigned>(n_tiles * t_tiles), kThreads128, kSmem128, s>>>(p);
    } else {
        const int n_tiles = (nrows + kBN - 1) / kBN;
        const int t_tiles = (ncols + kBT - 1) / kBT;
        q8_0_gemm_64x64_kernel<<<static_cast<unsigned>(n_tiles * t_tiles), kGemmThreads, 0, s>>>(p);
    }
}

}  // namespace slender::mcpm5gpu
