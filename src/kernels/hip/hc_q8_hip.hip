// src/kernels/hip/hc_q8_hip.hip - Native AMD RDNA wave32 2-kernel Q8_0 Hyper-Connections read.
//
// Zero-extra-VRAM, coalesced wave32 2-kernel Q8_0 hyper-connections read (4->2 fusion):
//   1. hip_hc_q8_down_kernel ((kRG + 1) x 8 blocks = 136 or 168 blocks): computes stream sum-of-squares ssg
//      (on rg == 0) + dynamically quantizes xn = R' * w_norm directly into LDS xq/xd from L2/IC-resident R +
//      software-pipelined 2-row coalesced Q8_0 register bursts + native sdot4/sudot4 + 1-cycle DPP reductions.
//   2. hip_hc_q8_up_kernel (N/32 blocks = 64 or 80 blocks): fuses stream rsqrt + part reduction + SiLU(lo) +
//      inject_out + in-wave32 DPP lo quantization directly into LDS (eliminates the single-block mid stall!),
//      then runs software-pipelined whole-row coalesced Q8_0 bursts + sdot4/sudot4 + exact FP32 residual update
//      R_out + zero-atomic in-register fused block_q8_1 output tail.

#include "strata/kernels/hip_hc_q8.hpp"
#include "strata/kernels/gfx_arch.hpp"
#define STRATA_Q81_FASTMATH_DIV 1
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int kHC = 4;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;  // 8 wave32s
constexpr int kMaxT = kFusedGrMaxT;    // 8

struct HipGrMulti {
    FusedGrArgs a[kMaxT];
    int T = 0;
};

struct alignas(4) HipGrQ81 {
    half2 ds;
    int8_t qs[32];
};

__device__ __forceinline__ int hip_dp4a(int a, int b, int c) {
#if (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_sudot4)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
       defined(__gfx1035__) || defined(__gfx1036__)) && \
    __has_builtin(__builtin_amdgcn_sdot4)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    const int8_t a0 = static_cast<int8_t>(a & 0xFF);
    const int8_t a1 = static_cast<int8_t>((a >> 8) & 0xFF);
    const int8_t a2 = static_cast<int8_t>((a >> 16) & 0xFF);
    const int8_t a3 = static_cast<int8_t>((a >> 24) & 0xFF);
    const int8_t b0 = static_cast<int8_t>(b & 0xFF);
    const int8_t b1 = static_cast<int8_t>((b >> 8) & 0xFF);
    const int8_t b2 = static_cast<int8_t>((b >> 16) & 0xFF);
    const int8_t b3 = static_cast<int8_t>((b >> 24) & 0xFF);
    return c + static_cast<int>(a0) * b0 + static_cast<int>(a1) * b1 +
           static_cast<int>(a2) * b2 + static_cast<int>(a3) * b3;
#endif
}

template <int O>
__device__ __forceinline__ int dpp_xor_i32(int bits) {
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
     defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
    int out = bits;
    if constexpr (O == 1) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x0b1, 0xf, 0xf, true);
    } else if constexpr (O == 2) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x04e, 0xf, 0xf, true);
    } else if constexpr (O == 4) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x164, 0xf, 0xf, true);
    } else if constexpr (O == 8) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x168, 0xf, 0xf, true);
    } else if constexpr (O == 16) {
        out = __builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xfedcba98u, false, false);
    }
    return out;
#else
    return __shfl_xor(bits, O, 32);
#endif
}

__device__ __forceinline__ uint32_t dpp_quad0_u32(uint32_t bits) {
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
     defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
    return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bits), 0x000, 0xf, 0xf, true));
#else
    const int lane = static_cast<int>(threadIdx.x) & 31;
    return static_cast<uint32_t>(__shfl(static_cast<int>(bits), lane & ~3, 32));
#endif
}

__device__ __forceinline__ uint32_t dpp_row_shl1_u32(uint32_t bits) {
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
     defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
    return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bits), 0x101, 0xf, 0xf, true));
#else
    return static_cast<uint32_t>(__shfl_down(static_cast<int>(bits), 1, 32));
#endif
}

template <int O>
__device__ __forceinline__ float dpp_xor_f32(float v) {
    return __int_as_float(dpp_xor_i32<O>(__float_as_int(v)));
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += dpp_xor_f32<1>(v);
    v += dpp_xor_f32<2>(v);
    v += dpp_xor_f32<4>(v);
    v += dpp_xor_f32<8>(v);
    asm volatile("" : "+v"(v));
    v += dpp_xor_f32<16>(v);
    asm volatile("" : "+v"(v));
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, dpp_xor_f32<1>(v));
    v = fmaxf(v, dpp_xor_f32<2>(v));
    v = fmaxf(v, dpp_xor_f32<4>(v));
    v = fmaxf(v, dpp_xor_f32<8>(v));
    asm volatile("" : "+v"(v));
    v = fmaxf(v, dpp_xor_f32<16>(v));
    asm volatile("" : "+v"(v));
    return v;
}

__device__ __forceinline__ float sigmoidf_hip(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ int8_t clamp_i8(int v) {
    return static_cast<int8_t>(v < -127 ? -127 : (v > 127 ? 127 : v));
}

struct Q8Raw4 {
    uint32_t w0;
    uint32_t w1;
};

// P07: Branchless unified 1-load 4-block Q8_0 loader (1 full-wave global_load_dword + 2-lane bridge load,
// keeping <=44 VGPRs for full RDNA2 wave occupancy) + 1-cycle DPP decoder (0 ds_bpermute!).
__device__ __forceinline__ Q8Raw4 fetch_q8_4blocks(const uint8_t* __restrict__ src, int n_blks, int lane) {
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(src);
    const int bl = lane >> 3;
    const int sub = lane & 7;
    const int base = (bl >> 1) * 17;
    const int w_idx = base + sub + ((bl & 1) ? 9 : 0);
    Q8Raw4 r{0u, 0u};
    if (bl < n_blks) {
        r.w0 = __ldg(p32 + w_idx);
    }
    if (sub == 0 && (bl & 1) != 0) {
        if (bl < n_blks) {
            r.w1 = __ldg(p32 + base + 8);
        } else if ((bl - 1) < n_blks) {
            r.w1 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p32 + base + 8)));
        }
    }
    return r;
}

__device__ __forceinline__ void unpack_q8_4blocks_reg(Q8Raw4 r, int n_blks, int lane, int32_t& wq, float& wd) {
    const int bl = lane >> 3;
    const uint32_t src_d = ((bl & 1) == 0) ? r.w0 : r.w1;
    uint32_t d_q = dpp_quad0_u32(src_d);
    asm volatile("" : "+v"(d_q));
    const uint32_t d_hi = static_cast<uint32_t>(dpp_xor_i32<4>(static_cast<int>(d_q)));
    uint32_t d_word = ((lane & 4) == 0) ? d_q : d_hi;
    uint32_t next_w0 = dpp_row_shl1_u32(src_d);
    asm volatile("" : "+v"(next_w0), "+v"(d_word));

    if (bl < n_blks) {
        const uint16_t d_bits = static_cast<uint16_t>((d_word >> ((bl & 1) << 4)) & 0xFFFFu);
        wd = __half2float(__ushort_as_half(d_bits));
        if ((bl & 1) == 0) {
            wq = static_cast<int32_t>((r.w0 >> 16) | (next_w0 << 16));
        } else {
            wq = static_cast<int32_t>(r.w0);
        }
    } else {
        wd = 0.0f;
        wq = 0;
    }
}

// =================================================================================================
// Kernel 1: hip_hc_q8_down_kernel ((kRG + 1) x 8 blocks = 136 or 168 blocks)
// Fuses norm + ssg (on rg == 0) + in-LDS Q8 quantization of xn = R' * w_norm with pipelined 2-row
// Q8_0 down projection (eliminates the 8-block norm_quant launch and g_xq/g_xd global scratch round-trip).
// =================================================================================================
template <int N, int LR, int T>
__global__ void __launch_bounds__(kThreads, (T <= 2) ? 4 : 2)
hip_hc_q8_down_kernel(HipGrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    constexpr int D = N * kHC;
    constexpr int PR = LR + kHC;
    constexpr int kKC = N / 2;
    constexpr int kNB = kKC / 32;  // 32 (N=2048) or 40 (N=2560)
    constexpr int kTotalNB = D / 32;
    constexpr int kRPW = 2;
    constexpr int kRG = LR / (kWarps * kRPW);
    constexpr size_t kRowBytes = static_cast<size_t>(kTotalNB) * 34u;
    constexpr size_t kChunkBytes = static_cast<size_t>(kNB) * 34u;

    __shared__ int32_t xq[T][kNB][8];
    __shared__ float xd[T][kNB];
    __shared__ float ss_red[kWarps][T];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = static_cast<int>(blockIdx.x);
    const int kc = static_cast<int>(blockIdx.y);
    const int c = kc >> 1;
    const int half = kc & 1;
    const int d_base = half * kKC;
    const int col0 = c * N + d_base;
    const bool is_inj = (rg == kRG);
    const bool has_q8_inj = (m.a[0].q8_inject != nullptr);
    const bool has_bf16_inj = (!has_q8_inj && m.a[0].w_inject != nullptr);
    if (is_inj && !has_q8_inj && !has_bf16_inj) return;

    // Fused norm + quantization directly into LDS (0-ULP identical to former norm_quant kernel).
    if (!is_inj || has_q8_inj) {
        float ss_acc[T];
        float gw[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            ss_acc[k] = 0.0f;
            gw[k] = m.a[k].apply ? (2.0f * sigmoidf_hip(m.a[k].inj_prev[c] * (1.0f / static_cast<float>(kHC)))) : 0.0f;
        }

        for (int b = warp; b < kNB; b += kWarps) {
            const int off_in_stream = d_base + b * 32 + lane;
            const int idx = c * N + off_in_stream;
            const float wn = __ldg(m.a[0].w_norm + idx);
#pragma unroll
            for (int k = 0; k < T; ++k) {
                float rv = __ldg(m.a[k].R + idx);
                if (m.a[k].apply) {
                    rv = fmaf(__ldg(m.a[k].bo_prev + off_in_stream), gw[k], rv);
                }
                if (rg == 0) {
                    ss_acc[k] = fmaf(rv, rv, ss_acc[k]);
                }
                const float xv = rv * wn;
                const float amax = wave32_max(fabsf(xv));
                const float d = amax * (1.0f / 127.0f);
                const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
                const int8_t qv = clamp_i8(static_cast<int>(rintf(xv * inv_d)));
                const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(qv));
                const uint32_t b1 = static_cast<uint32_t>(dpp_xor_i32<1>(static_cast<int>(b0)));
                uint32_t p16 = b0 | (b1 << 8);
                asm volatile("" : "+v"(p16));
                const uint32_t p16_hi = static_cast<uint32_t>(dpp_xor_i32<2>(static_cast<int>(p16)));
                uint32_t packed = p16 | (p16_hi << 16);
                asm volatile("" : "+v"(packed));
                if ((lane & 3) == 0) {
                    xq[k][b][lane >> 2] = static_cast<int32_t>(packed);
                }
                if (lane == 0) {
                    xd[k][b] = d;
                }
            }
        }

        if (rg == 0) {
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float ws = wave32_sum(ss_acc[k]);
                if (lane == 0) ss_red[warp][k] = ws;
            }
        }
        __syncthreads();

        if (rg == 0 && warp == 0 && lane < T) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) tot += ss_red[w][lane];
            ssg[lane * 8 + kc] = tot;
        }
    }

    if (is_inj) {
        if (warp >= kHC) return;

        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = 0.0f;

        if (has_q8_inj) {
            const uint8_t* row_ptr = m.a[0].q8_inject + static_cast<size_t>(warp) * kRowBytes +
                                     static_cast<size_t>(kc) * kChunkBytes;
            const int bl = lane >> 3;
            const int sub = lane & 7;
            Q8Raw4 cur = fetch_q8_4blocks(row_ptr, 4, lane);
            for (int b0 = 0; b0 < kNB; b0 += 4) {
                Q8Raw4 nxt{};
                if (b0 + 4 < kNB) nxt = fetch_q8_4blocks(row_ptr + static_cast<size_t>(b0 + 4) * 34u, 4, lane);
                int32_t wq = 0;
                float wd = 0.0f;
                unpack_q8_4blocks_reg(cur, 4, lane, wq, wd);
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    acc[k] = fmaf(wd * xd[k][b0 + bl], static_cast<float>(hip_dp4a(wq, xq[k][b0 + bl][sub], 0)), acc[k]);
                }
                cur = nxt;
            }
        } else {
            float gw[T];
#pragma unroll
            for (int k = 0; k < T; ++k) {
                gw[k] = m.a[k].apply ? (2.0f * sigmoidf_hip(m.a[k].inj_prev[c] * (1.0f / static_cast<float>(kHC)))) : 0.0f;
            }
            const uint16_t* wrow = m.a[0].w_inject + static_cast<size_t>(warp) * D + col0;
            for (int i = lane; i < kKC; i += 32) {
                const float wv = __uint_as_float(static_cast<uint32_t>(__ldg(wrow + i)) << 16);
                const float wn = __ldg(m.a[0].w_norm + col0 + i);
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    float rv = __ldg(m.a[k].R + col0 + i);
                    if (m.a[k].apply) {
                        rv = fmaf(__ldg(m.a[k].bo_prev + d_base + i), gw[k], rv);
                    }
                    acc[k] = fmaf(wv, rv * wn, acc[k]);
                }
            }
        }
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float s = wave32_sum(acc[k]);
            if (lane == 0) part[(k * 8 + kc) * PR + LR + warp] = s;
        }
        return;
    }

    const int row0 = (rg * kWarps + warp) * kRPW;
    const int bl = lane >> 3;
    const int sub = lane & 7;

    float acc[kRPW][T];
#pragma unroll
    for (int r = 0; r < kRPW; ++r) {
#pragma unroll
        for (int k = 0; k < T; ++k) acc[r][k] = 0.0f;
    }

    const uint8_t* ptr0 = m.a[0].q8_down + static_cast<size_t>(row0 + 0) * kRowBytes +
                          static_cast<size_t>(kc) * kChunkBytes;
    const uint8_t* ptr1 = m.a[0].q8_down + static_cast<size_t>(row0 + 1) * kRowBytes +
                          static_cast<size_t>(kc) * kChunkBytes;

    Q8Raw4 cur0 = fetch_q8_4blocks(ptr0, 4, lane);
    Q8Raw4 cur1 = fetch_q8_4blocks(ptr1, 4, lane);

#pragma unroll 1
    for (int b0 = 0; b0 < kNB; b0 += 4) {
        Q8Raw4 nxt0{}, nxt1{};
        if (b0 + 4 < kNB) {
            nxt0 = fetch_q8_4blocks(ptr0 + static_cast<size_t>(b0 + 4) * 34u, 4, lane);
            nxt1 = fetch_q8_4blocks(ptr1 + static_cast<size_t>(b0 + 4) * 34u, 4, lane);
        }
        int32_t wq0 = 0, wq1 = 0;
        float wd0 = 0.0f, wd1 = 0.0f;
        unpack_q8_4blocks_reg(cur0, 4, lane, wq0, wd0);
        unpack_q8_4blocks_reg(cur1, 4, lane, wq1, wd1);

#pragma unroll
        for (int k = 0; k < T; ++k) {
            const int32_t xw = xq[k][b0 + bl][sub];
            const float xsc = xd[k][b0 + bl];
            acc[0][k] = fmaf(wd0 * xsc, static_cast<float>(hip_dp4a(wq0, xw, 0)), acc[0][k]);
            acc[1][k] = fmaf(wd1 * xsc, static_cast<float>(hip_dp4a(wq1, xw, 0)), acc[1][k]);
        }
        cur0 = nxt0;
        cur1 = nxt1;
    }

#pragma unroll
    for (int r = 0; r < kRPW; ++r) {
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float s = wave32_sum(acc[r][k]);
            if (lane == 0) {
                part[(k * 8 + kc) * PR + row0 + r] = s;
            }
        }
    }
}

// =================================================================================================
// Kernel 2: hip_hc_q8_up_kernel (N / 32 blocks = 64 or 80 blocks)
// Fuses mid reduction (ssg -> rs, part -> SiLU(lo) & inject_out, in-wave32 DPP lo quantization into
// LDS, matching CUDA USE_MID=false with 0-ULP identical FP32 arithmetic) + pipelined whole-row Q8_0
// up projection + exact FP32 residual update + zero-atomic in-register q8_1 tail.
// =================================================================================================
template <int N, int LR, int T>
__global__ void __launch_bounds__(kThreads, 2)
hip_hc_q8_up_kernel(HipGrMulti m, const float* __restrict__ part, const float* __restrict__ ssg) {
    constexpr int kCols = 32;
    constexpr int PR = LR + kHC;
    constexpr int kNB = LR / 32;  // 8 (LR=256) or 10 (LR=320)
    constexpr int kSteps = (kNB + 3) / 4;
    constexpr size_t kRowBytes = static_cast<size_t>(kNB) * 34u;

    __shared__ float s_rs[T][kHC];
    __shared__ int32_t lo_q[T][kNB][8];
    __shared__ float lo_d[T][kNB];
    __shared__ float g_out[T][kHC][kCols];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = static_cast<int>(blockIdx.x) * kCols;

    // 1. Stream rsqrt from L2-resident ssg (0-ULP identical to former hip_hc_q8_mid_kernel).
    if (tid < T * kHC) {
        const int k = tid >> 2;
        const int c = tid & 3;
        const float ss = __ldg(ssg + k * 8 + 2 * c) + __ldg(ssg + k * 8 + 2 * c + 1);
        const float rs = rsqrtf(ss * (1.0f / static_cast<float>(N)) + m.a[k].eps);
        s_rs[k][c] = rs;
        if (blockIdx.x == 0) {
            m.a[k].rs[c] = rs;
        }
    }
    __syncthreads();

    // 2. Reduce 8 K-chunks -> SiLU(lo) and quantize directly into LDS lo_q/lo_d in wave32 (1 wave per 32-elem block).
    for (int kb = warp; kb < T * kNB; kb += kWarps) {
        const int k = kb / kNB;
        const int b = kb - k * kNB;
        const int row = b * 32 + lane;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < kHC; ++c) {
            const float csum = __ldg(part + (k * 8 + 2 * c) * PR + row) +
                               __ldg(part + (k * 8 + 2 * c + 1) * PR + row);
            sum = fmaf(csum, s_rs[k][c], sum);
        }
        const float x = sum * (1.0f / static_cast<float>(kHC));
        const float lv = x * sigmoidf_hip(x);
        if (blockIdx.x == 0) {
            m.a[k].lo[row] = lv;
        }
        const float amax = wave32_max(fabsf(lv));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
        const int8_t qv = clamp_i8(static_cast<int>(rintf(lv * inv_d)));
        const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(qv));
        const uint32_t b1 = static_cast<uint32_t>(dpp_xor_i32<1>(static_cast<int>(b0)));
        uint32_t p16 = b0 | (b1 << 8);
        asm volatile("" : "+v"(p16));
        const uint32_t p16_hi = static_cast<uint32_t>(dpp_xor_i32<2>(static_cast<int>(p16)));
        uint32_t packed = p16 | (p16_hi << 16);
        asm volatile("" : "+v"(packed));
        if ((lane & 3) == 0) {
            lo_q[k][b][lane >> 2] = static_cast<int32_t>(packed);
        }
        if (lane == 0) {
            lo_d[k][b] = d;
        }
    }

    // Reduce inject_out[0..3] once on blockIdx.x == 0.
    if (blockIdx.x == 0 && tid < T * kHC) {
        const int k = tid >> 2;
        const int j = tid & 3;
        const FusedGrArgs& a = m.a[k];
        if (a.inject_out != nullptr && (a.q8_inject != nullptr || a.w_inject != nullptr)) {
            const int row = LR + j;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < kHC; ++c) {
                const float csum = __ldg(part + (k * 8 + 2 * c) * PR + row) +
                                   __ldg(part + (k * 8 + 2 * c + 1) * PR + row);
                sum = fmaf(csum, s_rs[k][c], sum);
            }
            a.inject_out[j] = sum;
        }
    }
    __syncthreads();

    const int bl = lane >> 3;
    const int sub = lane & 7;
    const uint8_t* q8_up = m.a[0].q8_up;

    auto fetch_row = [&](int r, Q8Raw4 (&dst)[kSteps]) {
        const int c = r >> 5;
        const int dd = r & 31;
        const int row_idx = c * N + d0 + dd;
        const uint8_t* row_ptr = q8_up + static_cast<size_t>(row_idx) * kRowBytes;
#pragma unroll
        for (int s = 0; s < kSteps; ++s) {
            const int b0 = s * 4;
            const int nb = (b0 + 4 <= kNB) ? 4 : (kNB - b0);
            dst[s] = fetch_q8_4blocks(row_ptr + static_cast<size_t>(b0) * 34u, nb, lane);
        }
    };

    Q8Raw4 cur_row[kSteps];
    fetch_row(warp, cur_row);

#pragma unroll 1
    for (int r = warp; r < kHC * kCols; r += kWarps) {
        Q8Raw4 nxt_row[kSteps];
        if (r + kWarps < kHC * kCols) {
            fetch_row(r + kWarps, nxt_row);
        }

        const int c = r >> 5;
        const int dd = r & 31;
        const int row_idx = c * N + d0 + dd;

        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv = __ldg(a.R + row_idx);
            wn = __ldg(a.w_norm + row_idx);
            rsc = s_rs[lane][c];
            apply = a.apply;
            if (apply) {
                bo = __ldg(a.bo_prev + d0 + dd);
                ip = __ldg(a.inj_prev + c);
            }
        }

        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = 0.0f;

#pragma unroll
        for (int s = 0; s < kSteps; ++s) {
            const int b0 = s * 4;
            const int nb = (b0 + 4 <= kNB) ? 4 : (kNB - b0);
            int32_t wq = 0;
            float wd = 0.0f;
            unpack_q8_4blocks_reg(cur_row[s], nb, lane, wq, wd);
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const int b_idx = (bl < nb) ? (b0 + bl) : b0;
                const float scale = (bl < nb) ? (wd * lo_d[k][b_idx]) : 0.0f;
                acc[k] = fmaf(scale, static_cast<float>(hip_dp4a(wq, lo_q[k][b_idx][sub], 0)), acc[k]);
            }
        }

        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float tot = wave32_sum(acc[k]);
            if (lane == k) mine = tot;
        }

        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_hip(ip * (1.0f / static_cast<float>(kHC))), rv);
                m.a[lane].R_out[row_idx] = rv;
            }
            g_out[lane][c][dd] = (rv * wn * rsc) * sigmoidf_hip(mine);
        }

        if (r + kWarps < kHC * kCols) {
#pragma unroll
            for (int s = 0; s < kSteps; ++s) cur_row[s] = nxt_row[s];
        }
    }
    __syncthreads();

    if (warp < T) {
        const float val = (g_out[warp][0][lane] + g_out[warp][1][lane] +
                           g_out[warp][2][lane] + g_out[warp][3][lane]) * 0.25f;
        m.a[warp].mixed[d0 + lane] = val;

        if (m.a[warp].q8_mixed != nullptr) {
            const float amax = wave32_max(fabsf(val));
            const float sum = wave32_sum(val);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t q = q8_1_quant(val, d, amax);
            HipGrQ81* y = reinterpret_cast<HipGrQ81*>(m.a[warp].q8_mixed) + (d0 >> 5);
            y->qs[lane] = q;
            if (lane == 0) {
                y->ds = q8_1_ds(d, sum);
            }
        }
    }
}

template <int N, int LR, int T>
void launch_hc_q8_t(const HipGrMulti& m, float* scratch, hipStream_t st,
                    unsigned long long* stamp_buf, int stamp_i0) {
    constexpr int PR = LR + kHC;
    constexpr int kRG = LR / (kWarps * 2);

    // Carve xn_scratch (T * D floats = T * 32 KiB for N=2048, T * 40 KiB for N=2560) with zero extra VRAM:
    //   [0 .. T*8*PR)  : part (T * 2,080 floats for N=2048 or T * 2,592 floats for N=2560)
    //   [+0 .. +T*8)   : ssg  (T * 8 floats)
    float* part = scratch;
    float* ssg = part + static_cast<size_t>(T) * 8u * PR;

    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, st);
    hip_hc_q8_down_kernel<N, LR, T><<<dim3(kRG + 1, 8), kThreads, 0, st>>>(m, part, ssg);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, st);
    hip_hc_q8_up_kernel<N, LR, T><<<N / 32, kThreads, 0, st>>>(m, part, ssg);
}

template <int N, int LR>
void launch_hc_q8_geom(const HipGrMulti& m, float* scratch, hipStream_t st,
                       unsigned long long* stamp_buf, int stamp_i0) {
    switch (m.T) {
        case 1: launch_hc_q8_t<N, LR, 1>(m, scratch, st, stamp_buf, stamp_i0); break;
        case 2: launch_hc_q8_t<N, LR, 2>(m, scratch, st, stamp_buf, stamp_i0); break;
        case 3: launch_hc_q8_t<N, LR, 3>(m, scratch, st, stamp_buf, stamp_i0); break;
        case 4: launch_hc_q8_t<N, LR, 4>(m, scratch, st, stamp_buf, stamp_i0); break;
        case 5: launch_hc_q8_t<N, LR, 5>(m, scratch, st, stamp_buf, stamp_i0); break;
        case 6: launch_hc_q8_t<N, LR, 6>(m, scratch, st, stamp_buf, stamp_i0); break;
        case 7: launch_hc_q8_t<N, LR, 7>(m, scratch, st, stamp_buf, stamp_i0); break;
        default: launch_hc_q8_t<N, LR, 8>(m, scratch, st, stamp_buf, stamp_i0); break;
    }
}

static bool device_hc_q8_supported(int dev) {
    static std::atomic<int> cache[64];
    if (dev < 0 || dev >= 64) return false;
    int v = cache[dev].load(std::memory_order_relaxed);
    if (v != 0) return v > 0;
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    const bool ok = (std::strncmp(prop.gcnArchName, "gfx103", 6) == 0) ||
                    gfx_arch_is_gfx11_wmma(prop.gcnArchName) ||
                    gfx_arch_is_gfx12(prop.gcnArchName);
    cache[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
    return ok;
}

}  // namespace

bool hip_hc_q8_enabled() {
#if defined(STRATA_HIP_GFX906)
    return false;
#else
    const char* e = std::getenv("SLENDER_HIP_NATIVE_HC");
    if (e != nullptr && e[0] == '0') return false;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return device_hc_q8_supported(dev);
#endif
}

bool hip_hc_q8_read_multi(const FusedGrArgs* a, int n_tok, float* scratch, void* stream,
                          unsigned long long* stamp_buf, int stamp_i0, bool& wrote_q8_out) {
    wrote_q8_out = false;
#if defined(STRATA_HIP_GFX906)
    (void) a; (void) n_tok; (void) scratch; (void) stream; (void) stamp_buf; (void) stamp_i0;
    return false;
#else
    if (!hip_hc_q8_enabled()) return false;
    if (a == nullptr || scratch == nullptr || n_tok < 1 || n_tok > kMaxT) return false;
    if (a[0].q8_down == nullptr || a[0].q8_up == nullptr) return false;

    int n_embd = a[0].n_embd;
    int hc_lr = a[0].hc_lr;
    if (n_embd <= 0 || hc_lr <= 0) {
        if (n_embd > 0) hc_lr = (n_embd == 2048 ? 256 : 320);
        else if (hc_lr > 0) n_embd = (hc_lr == 256 ? 2048 : 2560);
        else { n_embd = 2560; hc_lr = 320; }
    }
    if (!((n_embd == 2048 && hc_lr == 256) || (n_embd == 2560 && hc_lr == 320))) return false;
    if ((reinterpret_cast<uintptr_t>(a[0].q8_down) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(a[0].q8_up) & 3u) != 0) {
        return false;
    }
    if (a[0].q8_inject != nullptr && (reinterpret_cast<uintptr_t>(a[0].q8_inject) & 3u) != 0) {
        return false;
    }

    HipGrMulti m{};
    m.T = n_tok;
    bool all_q8 = true;
    for (int t = 0; t < n_tok; ++t) {
        m.a[t] = a[t];
        all_q8 = all_q8 && (a[t].q8_mixed != nullptr);
    }
    if (!all_q8) {
        for (int t = 0; t < n_tok; ++t) m.a[t].q8_mixed = nullptr;
    }

    hipStream_t st = static_cast<hipStream_t>(stream);
    if (n_embd == 2048 && hc_lr == 256) {
        launch_hc_q8_geom<2048, 256>(m, scratch, st, stamp_buf, stamp_i0);
    } else {
        launch_hc_q8_geom<2560, 320>(m, scratch, st, stamp_buf, stamp_i0);
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        std::fprintf(stderr, "hip_hc_q8_read_multi: %s\n", hipGetErrorString(e));
        return false;
    }
    wrote_q8_out = all_q8;
    return true;
#endif
}

}  // namespace strata::kernels
