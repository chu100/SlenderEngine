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

#include "slender/kernels/hip_hc_q8.hpp"
#include "slender/kernels/gfx_arch.hpp"
#include "slender/kernels/native_mmvq.hpp"
#define SLENDER_Q81_FASTMATH_DIV 1
#include "slender/kernels/q8_1_finite.hpp"
#include "slender/kernels/verify_kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace slender::kernels {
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

// =================================================================================================
// Pillar A04: hc_q8_hip v2 - 2-Launch Channel-Balanced 128-CTA SoA Q8S Exact-FP32 Hyper-Connections
//
//   1. hip_hc_v2_down_kernel (8 x kChunks = 128 or 160 CTAs, 128 threads = 4 warps):
//      - Fastest-varying chunk index s = blockIdx.x % kChunks (512-elem chunks = 16 Q8_0 blocks)
//        spreads all 4 GDDR6 channels & Infinity Cache sets across active CTAs (zero pow2 camping!).
//      - Loads 512 floats of R' * w_norm ONCE per CTA (1 coalesced float4/thread!) into conflict-free
//        LDS s_xn[T][4][33] (ZERO 3rd prep kernel, ZERO global xn traffic!).
//      - rg == 0 writes R_out ONCE (coalesced float4), reduces ssg, and computes the 4 inject rows
//        right out of hot LDS (ZERO extra inject CTAs!).
//      - Each warp computes LR/32 rows (8 or 10) with ONE uint4 load/row + 2-stage SW prefetch,
//        exact FP32 dot product, writing tiny L2-resident partials into carved xn_scratch (0 extra VRAM).
//   2. hip_hc_v2_up_kernel (N/16 = 128 or 160 CTAs, 128 threads = 4 warps = 1 warp/stream):
//      - Kills the 28-CU tail stall! Reduces L2-resident ssg -> rs and part -> silu(lo) into LDS.
//      - Preloads all 16 rows of up_d into LDS in ONE vectorized uint2 load/lane (ZERO up_d VMEM
//        loads in the up_q loop!).
//      - Phase-rotated pair traversal (p = (pi + bx + c) & (kPairs - 1)) balances all 4 GDDR6
//        channels across streams; 2 contiguous rows/wave = ONE uint4 load + 2-stage SW prefetch +
//        16-lane DPP sum + exact FP32 mixed output + GL2-coherent atomic q8_1 epilogue.
// =================================================================================================
struct HipGrSoaWeights {
    const int8_t* dn_q = nullptr;
    const uint16_t* dn_d = nullptr;
    const int8_t* up_q = nullptr;
    const uint16_t* up_d = nullptr;
    const int8_t* inj_q = nullptr;
    const uint16_t* inj_d = nullptr;
};

__device__ __forceinline__ float half16_sum(float v) {
    v += dpp_xor_f32<1>(v);
    v += dpp_xor_f32<2>(v);
    v += dpp_xor_f32<4>(v);
    v += dpp_xor_f32<8>(v);
    return v;
}

__device__ __forceinline__ float4 unpack_i8x4_f4(uint32_t u) {
    const int i = static_cast<int>(u);
    return make_float4(
        static_cast<float>((i << 24) >> 24),
        static_cast<float>((i << 16) >> 24),
        static_cast<float>((i << 8) >> 24),
        static_cast<float>(i >> 24));
}

template <int N, int LR, int T>
__global__ void __launch_bounds__(128, (T <= 4) ? 6 : 4)
hip_hc_v2_down_kernel(HipGrMulti m, HipGrSoaWeights sw,
                      float* __restrict__ part, float* __restrict__ ssg) {
    constexpr int D = N * kHC;
    constexpr int kKC = 512;  // 16 Q8_0 blocks = 512 contiguous bytes = ONE uint4 load per wave32
    constexpr int kChunksPerStream = N / kKC;
    constexpr int kChunks = D / kKC;
    constexpr int kTotalNB = D / 32;
    constexpr int PR = LR + kHC;
    constexpr int kRG = 8;
    constexpr int kRPW = LR / (kRG * 4);
    static_assert(N % kKC == 0 && LR % (kRG * 4) == 0);
    static_assert(kChunks * PR + kChunks <= D);

    // Bank-conflict-free LDS layout: lane (0..31) reads s_xn[k][w][lane] with stride 33 float4s.
    __shared__ float4 s_xn[T][4][33];
    __shared__ float s_ss[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bx = static_cast<int>(blockIdx.x);

    // Fastest-varying K-chunk s spreads all active CTAs across all 4 GDDR6 channels & IC sets!
    const int s = bx % kChunks;
    const int rg = bx / kChunks;
    const int c = s / kChunksPerStream;
    const int s_in_c = s - c * kChunksPerStream;
    const int col0 = s * kKC;
    const int d0_c = s_in_c * kKC;
    const int idx4_c = (c * N + d0_c) / 4 + tid;
    const int idx4_bo = d0_c / 4 + tid;
    const int ln_store = tid >> 2;
    const int w_store = tid & 3;

    // 1. Load 512 elements of R' * w_norm into conflict-free LDS (1 coalesced float4 per thread!).
    const float4 wn = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm) + idx4_c);
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const FusedGrArgs& a = m.a[k];
        float4 r = __ldg(reinterpret_cast<const float4*>(a.R) + idx4_c);
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_hip(__ldg(a.inj_prev + c) * (1.0f / static_cast<float>(kHC)));
            const float4 b = __ldg(reinterpret_cast<const float4*>(a.bo_prev) + idx4_bo);
            r.x = fmaf(b.x, gw, r.x);
            r.y = fmaf(b.y, gw, r.y);
            r.z = fmaf(b.z, gw, r.z);
            r.w = fmaf(b.w, gw, r.w);
            if (rg == 0) {
                reinterpret_cast<float4*>(a.R_out)[idx4_c] = r;
            }
        }
        s_xn[k][w_store][ln_store] = make_float4(r.x * wn.x, r.y * wn.y, r.z * wn.z, r.w * wn.w);
        if (rg == 0) {
            float ss = fmaf(r.x, r.x, fmaf(r.y, r.y, fmaf(r.z, r.z, r.w * r.w)));
            ss = wave32_sum(ss);
            if (lane == 0) s_ss[warp] = ss;
            __syncthreads();
            if (tid == 0) {
                ssg[k * kChunks + s] = (s_ss[0] + s_ss[1]) + (s_ss[2] + s_ss[3]);
            }
            if (k + 1 < T) __syncthreads();
        }
    }
    __syncthreads();

    // 2. Down projection: each warp owns kRPW rows (8 or 10), ONE uint4 load per row + 2-stage prefetch!
    const int bl = lane >> 1;
    const int row_base = rg * (4 * kRPW) + warp * kRPW;

    auto fetch_dn = [&](int r, uint4& qv, uint16_t& dv) {
        const int row = row_base + r;
        const int8_t* qp = sw.dn_q + static_cast<size_t>(row) * D + col0;
        const uint16_t* dp = sw.dn_d + static_cast<size_t>(row) * kTotalNB + s * 16;
        qv = __ldg(reinterpret_cast<const uint4*>(qp) + lane);
        dv = __ldg(dp + bl);
    };

    uint4 cur_q{};
    uint16_t cur_d = 0;
    fetch_dn(0, cur_q, cur_d);

#pragma unroll 1
    for (int r = 0; r < kRPW; ++r) {
        uint4 nxt_q{};
        uint16_t nxt_d = 0;
        if (r + 1 < kRPW) {
            fetch_dn(r + 1, nxt_q, nxt_d);
        }
        const float wd = __half2float(__ushort_as_half(cur_d));

        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = 0.0f;

        const uint32_t qw[4] = {cur_q.x, cur_q.y, cur_q.z, cur_q.w};
        if constexpr (T <= 2) {
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float4 qf = unpack_i8x4_f4(qw[w]);
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float4 xv = s_xn[k][w][lane];
                    acc[k] = fmaf(qf.x, xv.x, acc[k]);
                    acc[k] = fmaf(qf.y, xv.y, acc[k]);
                    acc[k] = fmaf(qf.z, xv.z, acc[k]);
                    acc[k] = fmaf(qf.w, xv.w, acc[k]);
                }
            }
        } else {
#pragma unroll 1
            for (int w = 0; w < 4; ++w) {
                const float4 qf = unpack_i8x4_f4(qw[w]);
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float4 xv = s_xn[k][w][lane];
                    acc[k] = fmaf(qf.x, xv.x, acc[k]);
                    acc[k] = fmaf(qf.y, xv.y, acc[k]);
                    acc[k] = fmaf(qf.z, xv.z, acc[k]);
                    acc[k] = fmaf(qf.w, xv.w, acc[k]);
                }
            }
        }

        const int row = row_base + r;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float tot = wave32_sum(wd * acc[k]);
            if (lane == 0) {
                part[(k * kChunks + s) * PR + row] = tot;
            }
        }
        if (r + 1 < kRPW) {
            cur_q = nxt_q;
            cur_d = nxt_d;
        }
    }

    // 3. Inject rows on rg == 0 (1 warp per inject row, directly from hot LDS, ZERO extra CTAs!).
    if (rg == 0 && m.a[0].inject_out != nullptr) {
        const bool has_soa_inj = (sw.inj_q != nullptr);
        const bool has_aos_inj = (!has_soa_inj && m.a[0].q8_inject != nullptr);
        const bool has_bf16_inj = (!has_soa_inj && !has_aos_inj && m.a[0].w_inject != nullptr);
        if (has_soa_inj || has_aos_inj || has_bf16_inj) {
            float acc[T];
#pragma unroll
            for (int k = 0; k < T; ++k) acc[k] = 0.0f;

            if (has_soa_inj) {
                const int8_t* qp = sw.inj_q + static_cast<size_t>(warp) * D + col0;
                const uint16_t* dp = sw.inj_d + static_cast<size_t>(warp) * kTotalNB + s * 16;
                const uint4 qv = __ldg(reinterpret_cast<const uint4*>(qp) + lane);
                const float wd = __half2float(__ushort_as_half(__ldg(dp + bl)));
                const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll 1
                for (int w = 0; w < 4; ++w) {
                    const float4 qf = unpack_i8x4_f4(qw[w]);
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float4 xv = s_xn[k][w][lane];
                        acc[k] = fmaf(qf.x, xv.x, acc[k]);
                        acc[k] = fmaf(qf.y, xv.y, acc[k]);
                        acc[k] = fmaf(qf.z, xv.z, acc[k]);
                        acc[k] = fmaf(qf.w, xv.w, acc[k]);
                    }
                }
#pragma unroll
                for (int k = 0; k < T; ++k) acc[k] *= wd;
            } else if (has_aos_inj) {
                constexpr size_t kRowBytes = static_cast<size_t>(kTotalNB) * 34u;
                const uint8_t* rp = m.a[0].q8_inject + static_cast<size_t>(warp) * kRowBytes +
                                    static_cast<size_t>(s * 16) * 34u;
                const int bl4 = lane >> 3;
                const int sub8 = lane & 7;
#pragma unroll 1
                for (int bi = 0; bi < 16; bi += 4) {
                    const Q8Raw4 raw = fetch_q8_4blocks(rp + static_cast<size_t>(bi) * 34u, 4, lane);
                    int32_t wq = 0;
                    float wd = 0.0f;
                    unpack_q8_4blocks_reg(raw, 4, lane, wq, wd);
                    const float4 qf = unpack_i8x4_f4(static_cast<uint32_t>(wq));
                    const int f4_idx = (bi + bl4) * 8 + sub8;
                    const int ln_r = f4_idx >> 2;
                    const int w_r = f4_idx & 3;
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float4 xv = s_xn[k][w_r][ln_r];
                        float dot = fmaf(qf.x, xv.x, 0.0f);
                        dot = fmaf(qf.y, xv.y, dot);
                        dot = fmaf(qf.z, xv.z, dot);
                        dot = fmaf(qf.w, xv.w, dot);
                        acc[k] = fmaf(wd, dot, acc[k]);
                    }
                }
            } else {
                const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_inject + static_cast<size_t>(warp) * D + col0);
#pragma unroll 1
                for (int it = 0; it < 2; ++it) {
                    const int i = it * 32 + lane;
                    const uint4 wv = __ldg(w4 + i);
                    const float w0 = __uint_as_float(wv.x << 16);
                    const float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
                    const float w2 = __uint_as_float(wv.y << 16);
                    const float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
                    const float w4f = __uint_as_float(wv.z << 16);
                    const float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
                    const float w6 = __uint_as_float(wv.w << 16);
                    const float w7 = __uint_as_float(wv.w & 0xFFFF0000u);
                    const int f4a = i << 1;
                    const int f4b = f4a + 1;
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float4 xa = s_xn[k][f4a & 3][f4a >> 2];
                        const float4 xb = s_xn[k][f4b & 3][f4b >> 2];
                        float a = acc[k];
                        a = fmaf(w0, xa.x, a);
                        a = fmaf(w1, xa.y, a);
                        a = fmaf(w2, xa.z, a);
                        a = fmaf(w3, xa.w, a);
                        a = fmaf(w4f, xb.x, a);
                        a = fmaf(w5, xb.y, a);
                        a = fmaf(w6, xb.z, a);
                        a = fmaf(w7, xb.w, a);
                        acc[k] = a;
                    }
                }
            }

#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float tot = wave32_sum(acc[k]);
                if (lane == 0) {
                    part[(k * kChunks + s) * PR + (LR + warp)] = tot;
                }
            }
        }
    }
}

template <int N, int LR, int T, int kCols>
__global__ void __launch_bounds__(128, (T <= 4) ? 6 : 4)
hip_hc_v2_up_kernel(HipGrMulti m, HipGrSoaWeights sw,
                    const float* __restrict__ part, const float* __restrict__ ssg) {
    static_assert(kCols == 16 || kCols == 32);
    constexpr int D = N * kHC;
    constexpr int kKC = 512;
    constexpr int kChunksPerStream = N / kKC;
    constexpr int kChunks = D / kKC;
    constexpr int PR = LR + kHC;
    constexpr int kNB = LR / 32;  // 8 (LR=256) or 10 (LR=320)
    constexpr int kPairs = kCols / 2;

    __shared__ float s_rs[T][kHC];
    __shared__ float s_lo[T][LR];
    __shared__ uint16_t s_ud[kHC][kCols][kNB];
    __shared__ float g_out[T][kHC][kCols];
    __shared__ int s_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = static_cast<int>(blockIdx.x) * kCols;

    // 1. Reduce stream rsqrt rs[k][c] from tiny L2-resident ssg.
    if (tid < T * kHC) {
        const int k = tid >> 2;
        const int c = tid & 3;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < kChunksPerStream; ++j) {
            ss += __ldg(ssg + k * kChunks + c * kChunksPerStream + j);
        }
        const float rs = rsqrtf(ss * (1.0f / static_cast<float>(N)) + m.a[k].eps);
        s_rs[k][c] = rs;
        if (blockIdx.x == 0) {
            m.a[k].rs[c] = rs;
        }
    }
    __syncthreads();

    // 2. Reduce L2-resident partials -> silu(lo) directly in LDS (+ inject_out once on blockIdx.x == 0).
    for (int idx = tid; idx < T * LR; idx += 128) {
        const int k = idx / LR;
        const int row = idx - k * LR;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < kHC; ++c) {
            float csum = 0.0f;
#pragma unroll
            for (int j = 0; j < kChunksPerStream; ++j) {
                csum += __ldg(part + (k * kChunks + c * kChunksPerStream + j) * PR + row);
            }
            sum = fmaf(csum, s_rs[k][c], sum);
        }
        const float x = sum * (1.0f / static_cast<float>(kHC));
        const float lv = x * sigmoidf_hip(x);
        s_lo[k][row] = lv;
        if (blockIdx.x == 0) {
            m.a[k].lo[row] = lv;
        }
    }
    if (blockIdx.x == 0 && tid < T * kHC) {
        const int k = tid >> 2;
        const int inj = tid & 3;
        const FusedGrArgs& a = m.a[k];
        if (a.inject_out != nullptr && (a.q8_inject != nullptr || a.w_inject != nullptr)) {
            const int row = LR + inj;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < kHC; ++c) {
                float csum = 0.0f;
#pragma unroll
                for (int j = 0; j < kChunksPerStream; ++j) {
                    csum += __ldg(part + (k * kChunks + c * kChunksPerStream + j) * PR + row);
                }
                sum = fmaf(csum, s_rs[k][c], sum);
            }
            a.inject_out[inj] = sum;
        }
    }

    // Preload all kCols rows of up_d for stream `warp` into LDS (1 vectorized load/lane, ZERO VMEM in loop!).
    {
        const uint16_t* d_stream = sw.up_d + static_cast<size_t>(warp * N + d0) * kNB;
        if constexpr (LR == 256 && kCols == 16) {
            reinterpret_cast<uint2*>(s_ud[warp])[lane] = __ldg(reinterpret_cast<const uint2*>(d_stream) + lane);
        } else if constexpr (LR == 256 && kCols == 32) {
            reinterpret_cast<uint4*>(s_ud[warp])[lane] = __ldg(reinterpret_cast<const uint4*>(d_stream) + lane);
        } else {
            constexpr int kD32 = (kCols * kNB) / 2;
            const uint32_t* d32 = reinterpret_cast<const uint32_t*>(d_stream);
            uint32_t* sd32 = reinterpret_cast<uint32_t*>(s_ud[warp]);
            for (int i = lane; i < kD32; i += 32) {
                sd32[i] = __ldg(d32 + i);
            }
        }
    }
    __syncthreads();

    // 3. Each warp owns 1 stream c (0..3) and processes 2 contiguous rows per iter with phase-rotated order!
    const int c = warp;
    const int half_w = lane >> 4;  // 0: even row (2*p), 1: odd row (2*p + 1)
    const int sub16 = lane & 15;   // 0..15
    const int bl = sub16 >> 1;     // 0..7
    const int hi = sub16 & 1;      // 0..1 (16-byte half within 32-byte block)
    const int lo_off0 = bl * 32 + hi * 16;
    const int rot = (static_cast<int>(blockIdx.x) + c) & (kPairs - 1);
    auto pair_idx = [&](int pi) -> int { return (pi + rot) & (kPairs - 1); };

    if constexpr (LR == 256) {
        // Ultra-fast LR=256 path: 2 contiguous rows = 512 contiguous bytes = ONE 128-bit uint4 load per wave!
        const int8_t* qs_stream = sw.up_q + static_cast<size_t>(c * N + d0) * 256u;

        int p_cur = pair_idx(0);
        uint4 cur_q = __ldg(reinterpret_cast<const uint4*>(qs_stream + static_cast<size_t>(2 * p_cur) * 256u) + lane);

#pragma unroll 1
        for (int pi = 0; pi < kPairs; ++pi) {
            uint4 nxt_q{};
            int p_nxt = 0;
            if (pi + 1 < kPairs) {
                p_nxt = pair_idx(pi + 1);
                nxt_q = __ldg(reinterpret_cast<const uint4*>(qs_stream + static_cast<size_t>(2 * p_nxt) * 256u) + lane);
            }
            const int dd = 2 * p_cur + half_w;
            const float wd = __half2float(__ushort_as_half(s_ud[c][dd][bl]));

            float s[T];
#pragma unroll
            for (int k = 0; k < T; ++k) s[k] = 0.0f;

            const uint32_t qw[4] = {cur_q.x, cur_q.y, cur_q.z, cur_q.w};
            if constexpr (T <= 2) {
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const float4 qf = unpack_i8x4_f4(qw[w]);
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float4 lv = *reinterpret_cast<const float4*>(&s_lo[k][lo_off0 + w * 4]);
                        s[k] = fmaf(qf.x, lv.x, s[k]);
                        s[k] = fmaf(qf.y, lv.y, s[k]);
                        s[k] = fmaf(qf.z, lv.z, s[k]);
                        s[k] = fmaf(qf.w, lv.w, s[k]);
                    }
                }
            } else {
#pragma unroll 1
                for (int w = 0; w < 4; ++w) {
                    const float4 qf = unpack_i8x4_f4(qw[w]);
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float4 lv = *reinterpret_cast<const float4*>(&s_lo[k][lo_off0 + w * 4]);
                        s[k] = fmaf(qf.x, lv.x, s[k]);
                        s[k] = fmaf(qf.y, lv.y, s[k]);
                        s[k] = fmaf(qf.z, lv.z, s[k]);
                        s[k] = fmaf(qf.w, lv.w, s[k]);
                    }
                }
            }

            const int row_idx = c * N + d0 + dd;
            const float wn = (sub16 == 0) ? __ldg(m.a[0].w_norm + row_idx) : 0.0f;
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float dot = half16_sum(wd * s[k]);
                if (sub16 == 0) {
                    const FusedGrArgs& a = m.a[k];
                    const float* R_src = a.apply ? a.R_out : a.R;
                    g_out[k][c][dd] = (__ldg(R_src + row_idx) * wn * s_rs[k][c]) * sigmoidf_hip(dot);
                }
            }

            if (pi + 1 < kPairs) {
                cur_q = nxt_q;
                p_cur = p_nxt;
            }
        }
    } else {
        // LR=320 (Flash-Next: 10 Q8_0 blocks = 8 + 2 blocks per row)
        const int lo_off1 = (8 + bl) * 32 + hi * 16;
        auto fetch_pair_320 = [&](int p, uint4& q0, uint4& q1) {
            const int row_idx = c * N + d0 + 2 * p + half_w;
            const int8_t* rp = sw.up_q + static_cast<size_t>(row_idx) * LR;
            q0 = __ldg(reinterpret_cast<const uint4*>(rp) + sub16);
            if (bl < (kNB - 8)) {
                q1 = __ldg(reinterpret_cast<const uint4*>(rp + 256) + sub16);
            } else {
                q1 = make_uint4(0u, 0u, 0u, 0u);
            }
        };

        int p_cur = pair_idx(0);
        uint4 cur_q0{}, cur_q1{};
        fetch_pair_320(p_cur, cur_q0, cur_q1);

#pragma unroll 1
        for (int pi = 0; pi < kPairs; ++pi) {
            uint4 nxt_q0{}, nxt_q1{};
            int p_nxt = 0;
            if (pi + 1 < kPairs) {
                p_nxt = pair_idx(pi + 1);
                fetch_pair_320(p_nxt, nxt_q0, nxt_q1);
            }
            const int dd = 2 * p_cur + half_w;
            const float wd0 = __half2float(__ushort_as_half(s_ud[c][dd][bl]));
            const float wd1 = (bl < (kNB - 8)) ? __half2float(__ushort_as_half(s_ud[c][dd][8 + bl])) : 0.0f;

            float acc[T];
            float s0[T];
#pragma unroll
            for (int k = 0; k < T; ++k) {
                acc[k] = 0.0f;
                s0[k] = 0.0f;
            }
            const uint32_t qw0[4] = {cur_q0.x, cur_q0.y, cur_q0.z, cur_q0.w};
            if constexpr (T <= 2) {
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const float4 qf = unpack_i8x4_f4(qw0[w]);
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float4 lv = *reinterpret_cast<const float4*>(&s_lo[k][lo_off0 + w * 4]);
                        s0[k] = fmaf(qf.x, lv.x, s0[k]);
                        s0[k] = fmaf(qf.y, lv.y, s0[k]);
                        s0[k] = fmaf(qf.z, lv.z, s0[k]);
                        s0[k] = fmaf(qf.w, lv.w, s0[k]);
                    }
                }
            } else {
#pragma unroll 1
                for (int w = 0; w < 4; ++w) {
                    const float4 qf = unpack_i8x4_f4(qw0[w]);
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float4 lv = *reinterpret_cast<const float4*>(&s_lo[k][lo_off0 + w * 4]);
                        s0[k] = fmaf(qf.x, lv.x, s0[k]);
                        s0[k] = fmaf(qf.y, lv.y, s0[k]);
                        s0[k] = fmaf(qf.z, lv.z, s0[k]);
                        s0[k] = fmaf(qf.w, lv.w, s0[k]);
                    }
                }
            }
#pragma unroll
            for (int k = 0; k < T; ++k) acc[k] = fmaf(wd0, s0[k], acc[k]);

            if (bl < (kNB - 8)) {
                float s1[T];
#pragma unroll
                for (int k = 0; k < T; ++k) s1[k] = 0.0f;
                const uint32_t qw1[4] = {cur_q1.x, cur_q1.y, cur_q1.z, cur_q1.w};
#pragma unroll 1
                for (int w = 0; w < 4; ++w) {
                    const float4 qf = unpack_i8x4_f4(qw1[w]);
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float4 lv = *reinterpret_cast<const float4*>(&s_lo[k][lo_off1 + w * 4]);
                        s1[k] = fmaf(qf.x, lv.x, s1[k]);
                        s1[k] = fmaf(qf.y, lv.y, s1[k]);
                        s1[k] = fmaf(qf.z, lv.z, s1[k]);
                        s1[k] = fmaf(qf.w, lv.w, s1[k]);
                    }
                }
#pragma unroll
                for (int k = 0; k < T; ++k) acc[k] = fmaf(wd1, s1[k], acc[k]);
            }

            const int row_idx = c * N + d0 + dd;
            const float wn = (sub16 == 0) ? __ldg(m.a[0].w_norm + row_idx) : 0.0f;
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float dot = half16_sum(acc[k]);
                if (sub16 == 0) {
                    const FusedGrArgs& a = m.a[k];
                    const float* R_src = a.apply ? a.R_out : a.R;
                    g_out[k][c][dd] = (__ldg(R_src + row_idx) * wn * s_rs[k][c]) * sigmoidf_hip(dot);
                }
            }

            if (pi + 1 < kPairs) {
                cur_q0 = nxt_q0;
                cur_q1 = nxt_q1;
                p_cur = p_nxt;
            }
        }
    }
    __syncthreads();

    // 4. Write mixed output and fused Q8_1 epilogue.
    if constexpr (kCols == 16) {
        for (int idx = tid; idx < T * 16; idx += 128) {
            const int k = idx >> 4;
            const int dd = idx & 15;
            const float val = ((g_out[k][0][dd] + g_out[k][1][dd]) +
                               (g_out[k][2][dd] + g_out[k][3][dd])) * 0.25f;
            m.a[k].mixed[d0 + dd] = val;
        }
        if (m.a[0].q8_mixed != nullptr) {
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                unsigned* cnt = m.a[0].q8_cnt + (d0 >> 5);
                const unsigned prev = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                const int last = (prev == 1u) ? 1 : 0;
                s_last = last;
                if (last) {
                    __hip_atomic_store(cnt, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
            __syncthreads();
            if (s_last) {
                const int base = d0 & ~31;
                for (int k = warp; k < T; k += 4) {
                    const float val = __hip_atomic_load(&m.a[k].mixed[base + lane],
                                                        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    const float amax = wave32_max(fabsf(val));
                    const float sum = wave32_sum(val);
                    const float d = q8_1_finite(q81_div(amax, 127.0f));
                    const int8_t q = q8_1_quant(val, d, amax);
                    HipGrQ81* y = reinterpret_cast<HipGrQ81*>(m.a[k].q8_mixed) + (base >> 5);
                    y->qs[lane] = q;
                    if (lane == 0) {
                        y->ds = q8_1_ds(d, sum);
                    }
                }
            }
        }
    } else {
        for (int k = warp; k < T; k += 4) {
            const float val = ((g_out[k][0][lane] + g_out[k][1][lane]) +
                               (g_out[k][2][lane] + g_out[k][3][lane])) * 0.25f;
            m.a[k].mixed[d0 + lane] = val;
            if (m.a[k].q8_mixed != nullptr) {
                const float amax = wave32_max(fabsf(val));
                const float sum = wave32_sum(val);
                const float d = q8_1_finite(q81_div(amax, 127.0f));
                const int8_t q = q8_1_quant(val, d, amax);
                HipGrQ81* y = reinterpret_cast<HipGrQ81*>(m.a[k].q8_mixed) + (d0 >> 5);
                y->qs[lane] = q;
                if (lane == 0) {
                    y->ds = q8_1_ds(d, sum);
                }
            }
        }
    }
}

template <int N, int LR, int T>
void launch_hc_v2_t(const HipGrMulti& m, const HipGrSoaWeights& sw, float* xn_scratch, bool use_128_cta,
                    hipStream_t st, unsigned long long* stamp_buf, int stamp_i0) {
    constexpr int D = N * kHC;
    constexpr int kChunks = D / 512;
    constexpr int PR = LR + kHC;
    constexpr int kRG = 8;

    // Carve xn_scratch (T * D floats, 0 extra VRAM):
    //   [0 .. T*kChunks*PR) : part (4160*T floats for 2048/256, 6480*T floats for 2560/320)
    //   [+0 .. +T*kChunks)  : ssg  (16*T or 20*T floats)
    float* part = xn_scratch;
    float* ssg = part + static_cast<size_t>(T) * kChunks * PR;

    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, st);
    hip_hc_v2_down_kernel<N, LR, T><<<kRG * kChunks, 128, 0, st>>>(m, sw, part, ssg);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, st);
    if (use_128_cta) {
        hip_hc_v2_up_kernel<N, LR, T, 16><<<N / 16, 128, 0, st>>>(m, sw, part, ssg);
    } else {
        hip_hc_v2_up_kernel<N, LR, T, 32><<<N / 32, 128, 0, st>>>(m, sw, part, ssg);
    }
}

template <int N, int LR>
void launch_hc_v2_geom(const HipGrMulti& m, const HipGrSoaWeights& sw, float* xn_scratch, bool use_128_cta,
                       hipStream_t st, unsigned long long* stamp_buf, int stamp_i0) {
    switch (m.T) {
        case 1: launch_hc_v2_t<N, LR, 1>(m, sw, xn_scratch, use_128_cta, st, stamp_buf, stamp_i0); break;
        case 2: launch_hc_v2_t<N, LR, 2>(m, sw, xn_scratch, use_128_cta, st, stamp_buf, stamp_i0); break;
        case 3: launch_hc_v2_t<N, LR, 3>(m, sw, xn_scratch, use_128_cta, st, stamp_buf, stamp_i0); break;
        case 4: launch_hc_v2_t<N, LR, 4>(m, sw, xn_scratch, use_128_cta, st, stamp_buf, stamp_i0); break;
        case 5: launch_hc_v2_t<N, LR, 5>(m, sw, xn_scratch, use_128_cta, st, stamp_buf, stamp_i0); break;
        case 6: launch_hc_v2_t<N, LR, 6>(m, sw, xn_scratch, use_128_cta, st, stamp_buf, stamp_i0); break;
        case 7: launch_hc_v2_t<N, LR, 7>(m, sw, xn_scratch, use_128_cta, st, stamp_buf, stamp_i0); break;
        default: launch_hc_v2_t<N, LR, 8>(m, sw, xn_scratch, use_128_cta, st, stamp_buf, stamp_i0); break;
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
#if defined(SLENDER_HIP_GFX906)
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
#if defined(SLENDER_HIP_GFX906)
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
    const int D = n_embd * kHC;

    // Pillar A04: hc_q8_hip v2 (SoA Q8S, 1x xn prep, N/16=128 CTAs up, exact FP32 math).
    const char* v2_env = std::getenv("SLENDER_HIP_HC_V2");
    const bool allow_v2 = (v2_env == nullptr || v2_env[0] != '0');
    Q8SoaView vd{}, vu{};
    const bool have_soa = allow_v2 &&
                          native_q8_0_soa_lookup(a[0].q8_down, vd) &&
                          native_q8_0_soa_lookup(a[0].q8_up, vu) &&
                          vd.n_in == D && vd.n_out == hc_lr &&
                          vu.n_in == hc_lr && vu.n_out == D &&
                          ((reinterpret_cast<uintptr_t>(vd.qs) & 15u) == 0) &&
                          ((reinterpret_cast<uintptr_t>(vu.qs) & 15u) == 0) &&
                          ((reinterpret_cast<uintptr_t>(scratch) & 15u) == 0);
    if (have_soa) {
        bool ptrs_aligned = ((reinterpret_cast<uintptr_t>(a[0].w_norm) & 15u) == 0);
        for (int t = 0; t < n_tok && ptrs_aligned; ++t) {
            ptrs_aligned = ptrs_aligned && ((reinterpret_cast<uintptr_t>(a[t].R) & 15u) == 0);
            if (a[t].apply) {
                ptrs_aligned = ptrs_aligned &&
                               ((reinterpret_cast<uintptr_t>(a[t].bo_prev) & 15u) == 0) &&
                               ((reinterpret_cast<uintptr_t>(a[t].R_out) & 15u) == 0);
            }
        }
        if (ptrs_aligned) {
            HipGrSoaWeights sw{};
            sw.dn_q = vd.qs;
            sw.dn_d = vd.d;
            sw.up_q = vu.qs;
            sw.up_d = vu.d;
            if (a[0].q8_inject != nullptr) {
                Q8SoaView vi{};
                if (native_q8_0_soa_lookup(a[0].q8_inject, vi) && vi.n_in == D && vi.n_out == kHC &&
                    ((reinterpret_cast<uintptr_t>(vi.qs) & 15u) == 0)) {
                    sw.inj_q = vi.qs;
                    sw.inj_d = vi.d;
                }
            }
            // Use N/16 = 128 (or 160) CTAs whenever q8_mixed is off OR atomic q8_cnt is provided.
            const bool use_128_cta = (!all_q8 || a[0].q8_cnt != nullptr);
            if (n_embd == 2048 && hc_lr == 256) {
                launch_hc_v2_geom<2048, 256>(m, sw, scratch, use_128_cta, st, stamp_buf, stamp_i0);
            } else {
                launch_hc_v2_geom<2560, 320>(m, sw, scratch, use_128_cta, st, stamp_buf, stamp_i0);
            }
            const hipError_t e = hipGetLastError();
            if (e != hipSuccess) {
                std::fprintf(stderr, "hip_hc_q8_read_multi v2: %s\n", hipGetErrorString(e));
                return false;
            }
            wrote_q8_out = all_q8;
            return true;
        }
    }

    // Legacy AoS Q8_0 fallback (for SLENDER_Q8S_INPLACE=0 or non-repacked weights).
    if (native_q8_0_soa_lookup(a[0].q8_down, vd) || native_q8_0_soa_lookup(a[0].q8_up, vu)) {
        return false;
    }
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

}  // namespace slender::kernels
