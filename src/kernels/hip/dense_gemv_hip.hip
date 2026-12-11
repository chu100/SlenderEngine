// src/kernels/hip/dense_gemv_hip.hip - Native AMD RDNA wave32 decode dense GEMV (Q8_0, BF16, FP16).
//
// Targets:
//   - RDNA 2 (gfx1030/1031/1032/1034/1035/1036): native sdot4, fdot2, 1-cycle DPP quad/row/xor/permlanex16.
//   - RDNA 3/3.5 (gfx1100/1101/1102/1103/1150/1151/1152): native sudot4, fdot2, 1-cycle DPP.
//   - RDNA 4 (gfx1200/1201): native sudot4, fdot2, 1-cycle DPP.
//
// Zero extra VRAM, zero LDS barriers, zero bank conflicts, zero register spills.
// Opt-out: SLENDER_HIP_NATIVE_GEMV=0.

#include "strata/kernels/hip_dense_gemv.hpp"
#include "strata/kernels/gfx_arch.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace strata::kernels {
namespace {

constexpr int kWave = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kThreads = kWave * kWarpsPerBlock;  // 128

struct Q81Blk {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Blk) == 36 && alignof(Q81Blk) == 4);

struct Q4KBlk {
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(Q4KBlk) == 144 && alignof(Q4KBlk) == 4);

struct Q5KBlk {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
static_assert(sizeof(Q5KBlk) == 176 && alignof(Q5KBlk) == 4);

struct Q6KBlk {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
static_assert(sizeof(Q6KBlk) == 210 && alignof(Q6KBlk) == 2);

#if defined(__HIP_DEVICE_COMPILE__) && (!defined(__AMDGCN_WAVEFRONT_SIZE) || __AMDGCN_WAVEFRONT_SIZE == 32) && \
    (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
     defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_HIP_DGEMV_DPP 1
#else
#define STRATA_HIP_DGEMV_DPP 0
#endif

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

typedef _Float16 f16x2_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float hip_fdot2_u32(uint32_t a_bits, uint32_t b_bits, float c) {
    f16x2_t a, b;
    __builtin_memcpy(&a, &a_bits, sizeof(a));
    __builtin_memcpy(&b, &b_bits, sizeof(b));
#if (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
     defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_fdot2)
    return __builtin_amdgcn_fdot2(a, b, c, false);
#else
    return fmaf(static_cast<float>(a[1]), static_cast<float>(b[1]),
                fmaf(static_cast<float>(a[0]), static_cast<float>(b[0]), c));
#endif
}

template <int O>
__device__ __forceinline__ int dpp_xor_i32(int bits) {
#if STRATA_HIP_DGEMV_DPP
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
#if STRATA_HIP_DGEMV_DPP
    return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bits), 0x000, 0xf, 0xf, true));
#else
    const int lane = static_cast<int>(threadIdx.x) & 31;
    return static_cast<uint32_t>(__shfl(static_cast<int>(bits), lane & ~3, 32));
#endif
}

__device__ __forceinline__ uint32_t dpp_row_shl1_u32(uint32_t bits) {
#if STRATA_HIP_DGEMV_DPP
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

// P07: Cached GL1/GL2 weight stream loads (RDNA2 slc bypass kills coalescing & prefetch, regressing -30% BW).
__device__ __forceinline__ uint32_t hip_nt_u32(const uint32_t* p) {
    return __ldg(p);
}
__device__ __forceinline__ uint16_t hip_nt_u16(const uint16_t* p) {
    return __ldg(p);
}
__device__ __forceinline__ int8_t hip_nt_i8(const int8_t* p) {
    return __ldg(p);
}
__device__ __forceinline__ uint2 hip_nt_u2(const uint2* p) {
    return __ldg(p);
}
__device__ __forceinline__ uint4 hip_nt_u4(const uint4* p) {
    return __ldg(p);
}
__device__ __forceinline__ half2 hip_nt_h2(const half2* p) {
    return __ldg(p);
}

// =================================================================================================
// 4-byte-aligned 8-block (272-byte = 68-word) Q8_0 wave32 coalesced loader & 2-cycle DPP decoder.
//
// Each 2-block pair (68 bytes = 17 uint32_t) is owned by 8 consecutive lanes (in_pair = 0..7):
//   - Even quad (in_pair = 0..3): loads p32[base + 2*sub] and p32[base + 2*sub + 1]
//   - Odd quad  (in_pair = 4..7): lane 4 loads p32[base + 8] (tail of even block + d_odd),
//                                 and all 4 lanes load p32[base + 9 + 2*sub] and p32[base + 10 + 2*sub].
// Zero ds_bpermute, zero LDS, zero unaligned 16-bit loads!
// =================================================================================================
struct Q8Raw8 {
    uint32_t u0;
    uint32_t u1;
    uint32_t u2;
};

__device__ __forceinline__ Q8Raw8 fetch_q8_8blocks(const uint32_t* __restrict__ p32, int lane) {
    const int pair = lane >> 3;      // 0..3
    const int in_pair = lane & 7;    // 0..7
    const int base = pair * 17;
    Q8Raw8 r;
    if (in_pair < 4) {
        const int off = base + (in_pair << 1);
        r.u0 = hip_nt_u32(p32 + off);
        r.u1 = hip_nt_u32(p32 + off + 1);
        r.u2 = 0u;
    } else {
        const int sub = in_pair - 4;
        const int off = base + 9 + (sub << 1);
        r.u0 = (sub == 0) ? hip_nt_u32(p32 + base + 8) : 0u;
        r.u1 = hip_nt_u32(p32 + off);
        r.u2 = hip_nt_u32(p32 + off + 1);
    }
    return r;
}

__device__ __forceinline__ void decode_q8_8blocks(Q8Raw8 r, int lane, int& w0, int& w1, float& wd) {
    const int in_pair = lane & 7;
    uint32_t next_u0 = dpp_row_shl1_u32(r.u0);
    uint32_t d_word = dpp_quad0_u32(r.u0);
    asm volatile("" : "+v"(next_u0), "+v"(d_word));
    if (in_pair < 4) {
        wd = __half2float(__ushort_as_half(static_cast<uint16_t>(d_word & 0xFFFFu)));
        w0 = static_cast<int>((r.u0 >> 16) | (r.u1 << 16));
        w1 = static_cast<int>((r.u1 >> 16) | (next_u0 << 16));
    } else {
        wd = __half2float(__ushort_as_half(static_cast<uint16_t>(d_word >> 16)));
        w0 = static_cast<int>(r.u1);
        w1 = static_cast<int>(r.u2);
    }
}

__device__ __forceinline__ void load_q8_tail_block(const uint8_t* __restrict__ row_bytes, int blk,
                                                   int sub, int& w0, int& w1, float& wd) {
    const uint16_t* bp = reinterpret_cast<const uint16_t*>(row_bytes + static_cast<size_t>(blk) * 34u);
    wd = __half2float(__ushort_as_half(hip_nt_u16(bp)));
    const int qoff = 1 + (sub << 2);  // in uint16_t units
    const uint32_t a0 = static_cast<uint32_t>(hip_nt_u16(bp + qoff));
    const uint32_t a1 = static_cast<uint32_t>(hip_nt_u16(bp + qoff + 1));
    const uint32_t a2 = static_cast<uint32_t>(hip_nt_u16(bp + qoff + 2));
    const uint32_t a3 = static_cast<uint32_t>(hip_nt_u16(bp + qoff + 3));
    w0 = static_cast<int>(a0 | (a1 << 16));
    w1 = static_cast<int>(a2 | (a3 << 16));
}

// =================================================================================================
// Kernel 1: Native RDNA wave32 Q8_0 x Q8_1 decode GEMV (T = 1..8, R rows/wave, 2-stage SW pipeline)
// =================================================================================================
template <int NC, int R, int WPB, bool SAME_PAIR>
__global__ void __launch_bounds__(WPB * kWave, (NC <= 4 && R <= 2) ? 4 : 2)
hip_q8_0_gemv_kernel(const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2,
                     const Q81Blk* __restrict__ x, float* __restrict__ y1, float* __restrict__ y2,
                     int bpr, int n_out1, int n_out2) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int bl = lane >> 2;   // 0..7
    const int sub = lane & 3;   // 0..3
    const int grp = static_cast<int>(blockIdx.x) * WPB + warp;
    const size_t row_bytes = static_cast<size_t>(bpr) * 34u;

    if constexpr (SAME_PAIR) {
        // Paired matrices of identical n_out (e.g. shared_gate + shared_up):
        // One wave computes R rows of w1 AND R rows of w2 in one pass, halving X reads.
        const int row0 = grp * R;
        if (row0 >= n_out1) return;

        float acc1[R][NC];
        float acc2[R][NC];
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                acc1[r][c] = 0.0f;
                acc2[r][c] = 0.0f;
            }
        }

        const uint8_t* rp1[R];
        const uint8_t* rp2[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = (row0 + r < n_out1) ? (row0 + r) : (n_out1 - 1);
            rp1[r] = w1 + static_cast<size_t>(rr) * row_bytes;
            rp2[r] = w2 + static_cast<size_t>(rr) * row_bytes;
        }

        const int main_end = bpr & ~7;
        for (int b0 = 0; b0 < main_end; b0 += 8) {
            const size_t chunk_off = static_cast<size_t>(b0) * 34u;
            Q8Raw8 raw1[R], raw2[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                raw1[r] = fetch_q8_8blocks(reinterpret_cast<const uint32_t*>(rp1[r] + chunk_off), lane);
                raw2[r] = fetch_q8_8blocks(reinterpret_cast<const uint32_t*>(rp2[r] + chunk_off), lane);
            }

            int x0[NC], x1[NC];
            float xd[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81Blk* xb = x + static_cast<size_t>(c) * bpr + (b0 + bl);
                xd[c] = __low2float(__ldg(&xb->ds));
                const int* xqs = reinterpret_cast<const int*>(xb->qs) + (sub << 1);
                x0[c] = __ldg(xqs);
                x1[c] = __ldg(xqs + 1);
            }

#pragma unroll
            for (int r = 0; r < R; ++r) {
                int w0a, w1a, w0b, w1b;
                float wda, wdb;
                decode_q8_8blocks(raw1[r], lane, w0a, w1a, wda);
                decode_q8_8blocks(raw2[r], lane, w0b, w1b, wdb);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    int s1 = hip_dp4a(w0a, x0[c], 0);
                    s1 = hip_dp4a(w1a, x1[c], s1);
                    acc1[r][c] = fmaf(wda * xd[c], static_cast<float>(s1), acc1[r][c]);
                    int s2 = hip_dp4a(w0b, x0[c], 0);
                    s2 = hip_dp4a(w1b, x1[c], s2);
                    acc2[r][c] = fmaf(wdb * xd[c], static_cast<float>(s2), acc2[r][c]);
                }
            }
        }

        if (main_end < bpr && main_end + bl < bpr) {
            const int blk = main_end + bl;
            int x0[NC], x1[NC];
            float xd[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81Blk* xb = x + static_cast<size_t>(c) * bpr + blk;
                xd[c] = __low2float(__ldg(&xb->ds));
                const int* xqs = reinterpret_cast<const int*>(xb->qs) + (sub << 1);
                x0[c] = __ldg(xqs);
                x1[c] = __ldg(xqs + 1);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int w0a, w1a, w0b, w1b;
                float wda, wdb;
                load_q8_tail_block(rp1[r], blk, sub, w0a, w1a, wda);
                load_q8_tail_block(rp2[r], blk, sub, w0b, w1b, wdb);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    int s1 = hip_dp4a(w0a, x0[c], 0);
                    s1 = hip_dp4a(w1a, x1[c], s1);
                    acc1[r][c] = fmaf(wda * xd[c], static_cast<float>(s1), acc1[r][c]);
                    int s2 = hip_dp4a(w0b, x0[c], 0);
                    s2 = hip_dp4a(w1b, x1[c], s2);
                    acc2[r][c] = fmaf(wdb * xd[c], static_cast<float>(s2), acc2[r][c]);
                }
            }
        }

#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= n_out1) break;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v1 = wave32_sum(acc1[r][c]);
                const float v2 = wave32_sum(acc2[r][c]);
                if (lane == 0) {
                    y1[static_cast<size_t>(c) * n_out1 + (row0 + r)] = v1;
                    y2[static_cast<size_t>(c) * n_out1 + (row0 + r)] = v2;
                }
            }
        }
        return;
    }

    // Single matrix OR split-grid dual matrix (e.g. gdn_qkv + gdn_z):
    const int groups1 = (n_out1 + R - 1) / R;
    const uint8_t* w = w1;
    float* y = y1;
    int n_out = n_out1;
    int local_grp = grp;
    if (w2 != nullptr && grp >= groups1) {
        w = w2;
        y = y2;
        n_out = n_out2;
        local_grp = grp - groups1;
    }
    const int row0 = local_grp * R;
    if (row0 >= n_out) return;

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
    }

    const uint8_t* rp[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < n_out) ? (row0 + r) : (n_out - 1);
        rp[r] = w + static_cast<size_t>(rr) * row_bytes;
    }

    const int main_end = bpr & ~7;
    if (main_end > 0) {
        // 2-stage software-pipelined 8-block Q8_0 bursts (overlaps next VMEM loads with current sdot4).
        Q8Raw8 cur[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            cur[r] = fetch_q8_8blocks(reinterpret_cast<const uint32_t*>(rp[r]), lane);
        }

        for (int b0 = 0; b0 < main_end; b0 += 8) {
            Q8Raw8 nxt[R];
            if (b0 + 8 < main_end) {
                const size_t nxt_off = static_cast<size_t>(b0 + 8) * 34u;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    nxt[r] = fetch_q8_8blocks(reinterpret_cast<const uint32_t*>(rp[r] + nxt_off), lane);
                }
            }

            int x0[NC], x1[NC];
            float xd[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81Blk* xb = x + static_cast<size_t>(c) * bpr + (b0 + bl);
                xd[c] = __low2float(__ldg(&xb->ds));
                const int* xqs = reinterpret_cast<const int*>(xb->qs) + (sub << 1);
                x0[c] = __ldg(xqs);
                x1[c] = __ldg(xqs + 1);
            }

#pragma unroll
            for (int r = 0; r < R; ++r) {
                int w0, w1w;
                float wd;
                decode_q8_8blocks(cur[r], lane, w0, w1w, wd);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    int sumi = hip_dp4a(w0, x0[c], 0);
                    sumi = hip_dp4a(w1w, x1[c], sumi);
                    acc[r][c] = fmaf(wd * xd[c], static_cast<float>(sumi), acc[r][c]);
                }
            }
            if (b0 + 8 < main_end) {
#pragma unroll
                for (int r = 0; r < R; ++r) cur[r] = nxt[r];
            }
        }
    }

    if (main_end < bpr && main_end + bl < bpr) {
        const int blk = main_end + bl;
        int x0[NC], x1[NC];
        float xd[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81Blk* xb = x + static_cast<size_t>(c) * bpr + blk;
            xd[c] = __low2float(__ldg(&xb->ds));
            const int* xqs = reinterpret_cast<const int*>(xb->qs) + (sub << 1);
            x0[c] = __ldg(xqs);
            x1[c] = __ldg(xqs + 1);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            int w0, w1w;
            float wd;
            load_q8_tail_block(rp[r], blk, sub, w0, w1w, wd);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                int sumi = hip_dp4a(w0, x0[c], 0);
                sumi = hip_dp4a(w1w, x1[c], sumi);
                acc[r][c] = fmaf(wd * xd[c], static_cast<float>(sumi), acc[r][c]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (row0 + r >= n_out) break;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = wave32_sum(acc[r][c]);
            if (lane == 0) y[static_cast<size_t>(c) * n_out + (row0 + r)] = v;
        }
    }
}

// =================================================================================================
// Kernel 2: Native RDNA wave32 BF16 x FP32 decode GEMV (T = 1..8, 128-bit uint4/float4, DPP)
// Supports optional 1-row auxiliary matrix (router + shared_gate_inp fused in 1 launch).
// =================================================================================================
template <int NC, int R, int WPB, bool HAS_AUX>
__global__ void __launch_bounds__(WPB * kWave, (NC <= 4 && R <= 2) ? 4 : 2)
hip_bf16_gemv_kernel(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
                     float* __restrict__ y, int64_t ldy, int n_in, int n_out,
                     const uint16_t* __restrict__ w_aux, float* __restrict__ y_aux, int64_t ldy_aux) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int grp = static_cast<int>(blockIdx.x) * WPB + warp;
    const int main_groups = (n_out + R - 1) / R;

    const int n8 = n_in >> 3;
    const int tail_start = n8 << 3;

    if constexpr (HAS_AUX) {
        if (grp == main_groups) {
            float acc[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
            const uint4* w4 = reinterpret_cast<const uint4*>(w_aux);
            for (int i = lane; i < n8; i += kWave) {
                const uint4 wv = hip_nt_u4(w4 + i);
                const float w0 = __uint_as_float(wv.x << 16);
                const float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
                const float w2 = __uint_as_float(wv.y << 16);
                const float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
                const float w4f = __uint_as_float(wv.z << 16);
                const float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
                const float w6 = __uint_as_float(wv.w << 16);
                const float w7 = __uint_as_float(wv.w & 0xFFFF0000u);
                const int xoff = i << 3;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float* xp = x + static_cast<int64_t>(c) * ldx + xoff;
                    const float4 xa = __ldg(reinterpret_cast<const float4*>(xp));
                    const float4 xb = __ldg(reinterpret_cast<const float4*>(xp + 4));
                    float a = acc[c];
                    a = fmaf(w0, xa.x, a);
                    a = fmaf(w1, xa.y, a);
                    a = fmaf(w2, xa.z, a);
                    a = fmaf(w3, xa.w, a);
                    a = fmaf(w4f, xb.x, a);
                    a = fmaf(w5, xb.y, a);
                    a = fmaf(w6, xb.z, a);
                    a = fmaf(w7, xb.w, a);
                    acc[c] = a;
                }
            }
            for (int j = tail_start + lane; j < n_in; j += kWave) {
                const float wf = __uint_as_float(static_cast<uint32_t>(hip_nt_u16(w_aux + j)) << 16);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    acc[c] = fmaf(wf, __ldg(x + static_cast<int64_t>(c) * ldx + j), acc[c]);
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v = wave32_sum(acc[c]);
                if (lane == 0) y_aux[static_cast<int64_t>(c) * ldy_aux] = v;
            }
            return;
        }
    }

    const int row0 = grp * R;
    if (row0 >= n_out) return;

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
    }

    const uint16_t* wp[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < n_out) ? (row0 + r) : (n_out - 1);
        wp[r] = w + static_cast<size_t>(rr) * n_in;
    }

    for (int i = lane; i < n8; i += kWave) {
        uint4 wv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            wv[r] = hip_nt_u4(reinterpret_cast<const uint4*>(wp[r]) + i);
        }
        const int xoff = i << 3;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float* xp = x + static_cast<int64_t>(c) * ldx + xoff;
            const float4 xa = __ldg(reinterpret_cast<const float4*>(xp));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(xp + 4));
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float a = acc[r][c];
                a = fmaf(__uint_as_float(wv[r].x << 16), xa.x, a);
                a = fmaf(__uint_as_float(wv[r].x & 0xFFFF0000u), xa.y, a);
                a = fmaf(__uint_as_float(wv[r].y << 16), xa.z, a);
                a = fmaf(__uint_as_float(wv[r].y & 0xFFFF0000u), xa.w, a);
                a = fmaf(__uint_as_float(wv[r].z << 16), xb.x, a);
                a = fmaf(__uint_as_float(wv[r].z & 0xFFFF0000u), xb.y, a);
                a = fmaf(__uint_as_float(wv[r].w << 16), xb.z, a);
                a = fmaf(__uint_as_float(wv[r].w & 0xFFFF0000u), xb.w, a);
                acc[r][c] = a;
            }
        }
    }

    for (int j = tail_start + lane; j < n_in; j += kWave) {
        float wf[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            wf[r] = __uint_as_float(static_cast<uint32_t>(hip_nt_u16(wp[r] + j)) << 16);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float xv = __ldg(x + static_cast<int64_t>(c) * ldx + j);
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r][c] = fmaf(wf[r], xv, acc[r][c]);
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (row0 + r >= n_out) break;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = wave32_sum(acc[r][c]);
            if (lane == 0) y[static_cast<int64_t>(c) * ldy + (row0 + r)] = v;
        }
    }
}

// =================================================================================================
// Kernel 3: Native RDNA wave32 FP16 x FP32 decode GEMV (T = 1..8, uint4/float4 + native fdot2 + DPP)
// =================================================================================================
__device__ __forceinline__ uint32_t pack_f32x2_to_f16x2(float a, float b) {
    const __half2 h2 = __float22half2_rn(make_float2(a, b));
    uint32_t u = 0;
    __builtin_memcpy(&u, &h2, sizeof(u));
    return u;
}

template <int NC, int R, int WPB>
__global__ void __launch_bounds__(WPB * kWave, (NC <= 4 && R <= 2) ? 4 : 2)
hip_f16_gemv_kernel(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
                    float* __restrict__ y, int64_t ldy, int n_in, int n_out) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int grp = static_cast<int>(blockIdx.x) * WPB + warp;
    const int row0 = grp * R;
    if (row0 >= n_out) return;

    const int n8 = n_in >> 3;
    const int tail_start = n8 << 3;

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
    }

    const uint16_t* wp[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < n_out) ? (row0 + r) : (n_out - 1);
        wp[r] = w + static_cast<size_t>(rr) * n_in;
    }

    for (int i = lane; i < n8; i += kWave) {
        uint4 wv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            wv[r] = hip_nt_u4(reinterpret_cast<const uint4*>(wp[r]) + i);
        }
        const int xoff = i << 3;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float* xp = x + static_cast<int64_t>(c) * ldx + xoff;
            const float4 xa = __ldg(reinterpret_cast<const float4*>(xp));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(xp + 4));
            const uint32_t xh0 = pack_f32x2_to_f16x2(xa.x, xa.y);
            const uint32_t xh1 = pack_f32x2_to_f16x2(xa.z, xa.w);
            const uint32_t xh2 = pack_f32x2_to_f16x2(xb.x, xb.y);
            const uint32_t xh3 = pack_f32x2_to_f16x2(xb.z, xb.w);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float a = acc[r][c];
                a = hip_fdot2_u32(wv[r].x, xh0, a);
                a = hip_fdot2_u32(wv[r].y, xh1, a);
                a = hip_fdot2_u32(wv[r].z, xh2, a);
                a = hip_fdot2_u32(wv[r].w, xh3, a);
                acc[r][c] = a;
            }
        }
    }

    for (int j = tail_start + lane; j < n_in; j += kWave) {
        float wf[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            wf[r] = __half2float(__ushort_as_half(hip_nt_u16(wp[r] + j)));
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float xv = __ldg(x + static_cast<int64_t>(c) * ldx + j);
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r][c] = fmaf(wf[r], xv, acc[r][c]);
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (row0 + r >= n_out) break;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = wave32_sum(acc[r][c]);
            if (lane == 0) y[static_cast<int64_t>(c) * ldy + (row0 + r)] = v;
        }
    }
}

// =================================================================================================
// Kernels 4, 5, 6: Native RDNA wave32 Q4_K / Q5_K / Q6_K x Q8_1 decode GEMV (T = 1..8, DPP)
// =================================================================================================
__device__ __forceinline__ void unpack_q4k_scales(const uint8_t* __restrict__ scales, int g,
                                                  int& sc0, int& sc1, int& m0, int& m1) {
    const uint32_t* sp32 = reinterpret_cast<const uint32_t*>(scales);
    const uint32_t shift16 = static_cast<uint32_t>(g & 1) << 4;
    const uint32_t s0 = (hip_nt_u32(sp32 + 0) >> shift16) & 0xFFFFu;
    const uint32_t s2 = (hip_nt_u32(sp32 + 1) >> shift16) & 0xFFFFu;
    const uint32_t s4 = (hip_nt_u32(sp32 + 2) >> shift16) & 0xFFFFu;
    const uint32_t hi = (g >= 2) ? 0xFFFFFFFFu : 0u;
    const uint32_t aux0 = ((s0 & 0x3F3Fu) & ~hi) | (((s4 & 0x0F0Fu) | ((s0 & 0xC0C0u) >> 2)) & hi);
    const uint32_t aux1 = ((s2 & 0x3F3Fu) & ~hi) | ((((s4 >> 4) & 0x0F0Fu) | ((s2 & 0xC0C0u) >> 2)) & hi);
    sc0 = static_cast<int>(aux0 & 0xFFu);
    sc1 = static_cast<int>((aux0 >> 8) & 0xFFu);
    m0 = static_cast<int>(aux1 & 0xFFu);
    m1 = static_cast<int>((aux1 >> 8) & 0xFFu);
}

struct Q45W {
    int v0_lo;
    int v1_lo;
    int v0_hi;
    int v1_hi;
    int sc0;
    int sc1;
    int m0;
    int m1;
    float2 dm;
};

__device__ __forceinline__ Q45W load_q4k_lane(const Q4KBlk* __restrict__ blk, int il, int g) {
    Q45W r;
    r.dm = __half22float2(hip_nt_h2(&blk->dm));
    unpack_q4k_scales(blk->scales, g, r.sc0, r.sc1, r.m0, r.m1);
    const uint2 vl = hip_nt_u2(reinterpret_cast<const uint2*>(blk->qs) + il);
    r.v0_lo = static_cast<int>(vl.x & 0x0F0F0F0Fu);
    r.v1_lo = static_cast<int>(vl.y & 0x0F0F0F0Fu);
    r.v0_hi = static_cast<int>((vl.x >> 4) & 0x0F0F0F0Fu);
    r.v1_hi = static_cast<int>((vl.y >> 4) & 0x0F0F0F0Fu);
    return r;
}

__device__ __forceinline__ Q45W load_q5k_lane(const Q5KBlk* __restrict__ blk, int il, int g, int sub) {
    Q45W r;
    r.dm = __half22float2(hip_nt_h2(&blk->dm));
    unpack_q4k_scales(blk->scales, g, r.sc0, r.sc1, r.m0, r.m1);
    const uint2 vl = hip_nt_u2(reinterpret_cast<const uint2*>(blk->qs) + il);
    const uint2 vh_raw = hip_nt_u2(reinterpret_cast<const uint2*>(blk->qh) + sub);
    const uint32_t vh0 = vh_raw.x >> (g << 1);
    const uint32_t vh1 = vh_raw.y >> (g << 1);
    r.v0_lo = static_cast<int>((vl.x & 0x0F0F0F0Fu) | ((vh0 << 4) & 0x10101010u));
    r.v1_lo = static_cast<int>((vl.y & 0x0F0F0F0Fu) | ((vh1 << 4) & 0x10101010u));
    r.v0_hi = static_cast<int>(((vl.x >> 4) & 0x0F0F0F0Fu) | ((vh0 << 3) & 0x10101010u));
    r.v1_hi = static_cast<int>(((vl.y >> 4) & 0x0F0F0F0Fu) | ((vh1 << 3) & 0x10101010u));
    return r;
}

__device__ __forceinline__ float dot_q45_q8(const Q45W& w, int x0a, int x0b, int x1a, int x1b,
                                            int xsum0, int xsum1, float d8_0, float d8_1) {
    const int dot0 = hip_dp4a(w.v0_lo, x0a, hip_dp4a(w.v1_lo, x0b, 0));
    const int dot1 = hip_dp4a(w.v0_hi, x1a, hip_dp4a(w.v1_hi, x1b, 0));
    const float sumf_d = fmaf(d8_1, static_cast<float>(dot1 * w.sc1), d8_0 * static_cast<float>(dot0 * w.sc0));
    const float sumf_m = fmaf(d8_1, static_cast<float>(xsum1 * w.m1), d8_0 * static_cast<float>(xsum0 * w.m0));
    return fmaf(w.dm.x, sumf_d, -w.dm.y * sumf_m);
}

// Unified Q4_K (IS_Q5=false) and Q5_K (IS_Q5=true) wave32 GEMV:
// 16 lanes per 256-elem superblock -> 2 superblocks per wave32 iteration, coalesced 64-bit qs loads,
// zero LDS, zero barriers, zero register spills (single-column X streaming across rows).
template <bool IS_Q5, int NC, int R, int WPB, bool SAME_PAIR>
__global__ void __launch_bounds__(WPB * kWave, (NC <= 4 && R <= 2) ? 4 : 2)
hip_q45k_gemv_kernel(const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2,
                     const Q81Blk* __restrict__ x, float* __restrict__ y1, float* __restrict__ y2,
                     int n_sb, int n_out1, int n_out2, int64_t ldy1, int64_t ldy2) {
    using Blk = typename std::conditional<IS_Q5, Q5KBlk, Q4KBlk>::type;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int sb_in_wave = lane >> 4;  // 0 or 1
    const int il = lane & 15;          // 0..15
    const int g = il >> 2;             // 0..3 (64-elem group)
    const int sub = il & 3;            // 0..3 (8-elem chunk within 32-elem sub-block)
    const int grp = static_cast<int>(blockIdx.x) * WPB + warp;
    const int bpr_q8 = n_sb << 3;

    if constexpr (SAME_PAIR) {
        const int row0 = grp * R;
        if (row0 >= n_out1) return;

        float acc1[R][NC];
        float acc2[R][NC];
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                acc1[r][c] = 0.0f;
                acc2[r][c] = 0.0f;
            }
        }

        const Blk* rp1[R];
        const Blk* rp2[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = (row0 + r < n_out1) ? (row0 + r) : (n_out1 - 1);
            rp1[r] = reinterpret_cast<const Blk*>(w1) + static_cast<size_t>(rr) * n_sb;
            rp2[r] = reinterpret_cast<const Blk*>(w2) + static_cast<size_t>(rr) * n_sb;
        }

        for (int sb = sb_in_wave; sb < n_sb; sb += 2) {
            Q45W wt1[R], wt2[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if constexpr (IS_Q5) {
                    wt1[r] = load_q5k_lane(rp1[r] + sb, il, g, sub);
                    wt2[r] = load_q5k_lane(rp2[r] + sb, il, g, sub);
                } else {
                    wt1[r] = load_q4k_lane(rp1[r] + sb, il, g);
                    wt2[r] = load_q4k_lane(rp2[r] + sb, il, g);
                }
            }
            const int bq8_base = (sb << 3) + (g << 1);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81Blk* xb0 = x + static_cast<size_t>(c) * bpr_q8 + bq8_base;
                const Q81Blk* xb1 = xb0 + 1;
                const float d8_0 = __low2float(__ldg(&xb0->ds));
                const float d8_1 = __low2float(__ldg(&xb1->ds));
                const int* xqs0 = reinterpret_cast<const int*>(xb0->qs) + (sub << 1);
                const int* xqs1 = reinterpret_cast<const int*>(xb1->qs) + (sub << 1);
                const int x0a = __ldg(xqs0);
                const int x0b = __ldg(xqs0 + 1);
                const int x1a = __ldg(xqs1);
                const int x1b = __ldg(xqs1 + 1);
                const int xsum0 = hip_dp4a(0x01010101, x0a, hip_dp4a(0x01010101, x0b, 0));
                const int xsum1 = hip_dp4a(0x01010101, x1a, hip_dp4a(0x01010101, x1b, 0));
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    acc1[r][c] += dot_q45_q8(wt1[r], x0a, x0b, x1a, x1b, xsum0, xsum1, d8_0, d8_1);
                    acc2[r][c] += dot_q45_q8(wt2[r], x0a, x0b, x1a, x1b, xsum0, xsum1, d8_0, d8_1);
                }
            }
        }

#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= n_out1) break;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v1 = wave32_sum(acc1[r][c]);
                const float v2 = wave32_sum(acc2[r][c]);
                if (lane == 0) {
                    y1[static_cast<int64_t>(c) * ldy1 + (row0 + r)] = v1;
                    y2[static_cast<int64_t>(c) * ldy2 + (row0 + r)] = v2;
                }
            }
        }
        return;
    }

    const int groups1 = (n_out1 + R - 1) / R;
    const uint8_t* w = w1;
    float* y = y1;
    int n_out = n_out1;
    int64_t ldy = ldy1;
    int local_grp = grp;
    if (w2 != nullptr && grp >= groups1) {
        w = w2;
        y = y2;
        n_out = n_out2;
        ldy = ldy2;
        local_grp = grp - groups1;
    }
    const int row0 = local_grp * R;
    if (row0 >= n_out) return;

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
    }

    const Blk* rp[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < n_out) ? (row0 + r) : (n_out - 1);
        rp[r] = reinterpret_cast<const Blk*>(w) + static_cast<size_t>(rr) * n_sb;
    }

    for (int sb = sb_in_wave; sb < n_sb; sb += 2) {
        Q45W wt[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if constexpr (IS_Q5) {
                wt[r] = load_q5k_lane(rp[r] + sb, il, g, sub);
            } else {
                wt[r] = load_q4k_lane(rp[r] + sb, il, g);
            }
        }
        const int bq8_base = (sb << 3) + (g << 1);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81Blk* xb0 = x + static_cast<size_t>(c) * bpr_q8 + bq8_base;
            const Q81Blk* xb1 = xb0 + 1;
            const float d8_0 = __low2float(__ldg(&xb0->ds));
            const float d8_1 = __low2float(__ldg(&xb1->ds));
            const int* xqs0 = reinterpret_cast<const int*>(xb0->qs) + (sub << 1);
            const int* xqs1 = reinterpret_cast<const int*>(xb1->qs) + (sub << 1);
            const int x0a = __ldg(xqs0);
            const int x0b = __ldg(xqs0 + 1);
            const int x1a = __ldg(xqs1);
            const int x1b = __ldg(xqs1 + 1);
            const int xsum0 = hip_dp4a(0x01010101, x0a, hip_dp4a(0x01010101, x0b, 0));
            const int xsum1 = hip_dp4a(0x01010101, x1a, hip_dp4a(0x01010101, x1b, 0));
#pragma unroll
            for (int r = 0; r < R; ++r) {
                acc[r][c] += dot_q45_q8(wt[r], x0a, x0b, x1a, x1b, xsum0, xsum1, d8_0, d8_1);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (row0 + r >= n_out) break;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = wave32_sum(acc[r][c]);
            if (lane == 0) y[static_cast<int64_t>(c) * ldy + (row0 + r)] = v;
        }
    }
}

struct Q6W {
    int v0;
    int v1;
    int sc0;
    int sc1;
    float d;
};

// 4-byte-aligned coalesced Q6_K wave32 block loader (handles both 4B-aligned even blocks and
// 2B-aligned odd blocks via 1-cycle DPP row_shl:1 with zero unaligned loads and zero OOB reads).
__device__ __forceinline__ Q6W load_q6k_lane(const uint8_t* __restrict__ ptr, int lane,
                                             int q, int sub, int qh_idx, int sc_off) {
    Q6W r;
    uint32_t vl, vh;
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(ptr);
        vl = hip_nt_u32(p32 + lane);
        vh = hip_nt_u32(p32 + 32 + qh_idx) >> (q << 1);
        r.d = __half2float(__ushort_as_half(hip_nt_u16(reinterpret_cast<const uint16_t*>(ptr + 208))));
    } else {
        // Odd block (4k+2): ptr >= w_base + 210, so ptr - 2 is 4B-aligned and strictly in-bounds;
        // p32[52] reads bytes [206..209], strictly within this 210-byte block.
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(ptr - 2);
        const uint32_t a = hip_nt_u32(p32 + lane);
        const uint32_t next_a = dpp_row_shl1_u32(a);
        const uint32_t b = ((lane & 15) == 15) ? hip_nt_u32(p32 + lane + 1) : next_a;
        vl = (a >> 16) | (b << 16);
        const uint32_t qa = hip_nt_u32(p32 + 32 + qh_idx);
        const uint32_t next_qa = dpp_row_shl1_u32(qa);
        const uint32_t qb = (sub == 7) ? hip_nt_u32(p32 + 33 + qh_idx) : next_qa;
        vh = ((qa >> 16) | (qb << 16)) >> (q << 1);
        r.d = __half2float(__ushort_as_half(static_cast<uint16_t>(hip_nt_u32(p32 + 52) >> 16)));
    }
    r.sc0 = static_cast<int>(hip_nt_i8(reinterpret_cast<const int8_t*>(ptr + 192 + sc_off)));
    r.sc1 = static_cast<int>(hip_nt_i8(reinterpret_cast<const int8_t*>(ptr + 192 + sc_off + 4)));
    // Exact byte-wise (code - 32) for 6-bit codes in [0, 63] without carry between bytes:
    const uint32_t u0 = (vl & 0x0F0F0F0Fu) | ((vh << 4) & 0x30303030u);
    const uint32_t u1 = ((vl >> 4) & 0x0F0F0F0Fu) | (vh & 0x30303030u);
    r.v0 = static_cast<int>((u0 + 0x60606060u) ^ 0x80808080u);
    r.v1 = static_cast<int>((u1 + 0x60606060u) ^ 0x80808080u);
    return r;
}

template <int NC, int R, int WPB, bool SAME_PAIR>
__global__ void __launch_bounds__(WPB * kWave, (NC <= 4 && R <= 2) ? 4 : 2)
hip_q6k_gemv_kernel(const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2,
                    const Q81Blk* __restrict__ x, float* __restrict__ y1, float* __restrict__ y2,
                    int n_sb, int n_out1, int n_out2, int64_t ldy1, int64_t ldy2) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int half_blk = lane >> 4;
    const int l16 = lane & 15;
    const int q = l16 >> 3;
    const int sub = l16 & 7;
    const int bq8_off = (half_blk << 2) + q;
    const int sc_off = (half_blk << 3) + (l16 >> 2);
    const int qh_idx = (half_blk << 3) + sub;
    const int grp = static_cast<int>(blockIdx.x) * WPB + warp;
    const int bpr_q8 = n_sb << 3;
    const size_t row_bytes = static_cast<size_t>(n_sb) * sizeof(Q6KBlk);

    if constexpr (SAME_PAIR) {
        const int row0 = grp * R;
        if (row0 >= n_out1) return;

        float acc1[R][NC];
        float acc2[R][NC];
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                acc1[r][c] = 0.0f;
                acc2[r][c] = 0.0f;
            }
        }

        const uint8_t* rp1[R];
        const uint8_t* rp2[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = (row0 + r < n_out1) ? (row0 + r) : (n_out1 - 1);
            rp1[r] = w1 + static_cast<size_t>(rr) * row_bytes;
            rp2[r] = w2 + static_cast<size_t>(rr) * row_bytes;
        }

        for (int sb = 0; sb < n_sb; ++sb) {
            const size_t sb_off = static_cast<size_t>(sb) * sizeof(Q6KBlk);
            Q6W wt1[R], wt2[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                wt1[r] = load_q6k_lane(rp1[r] + sb_off, lane, q, sub, qh_idx, sc_off);
                wt2[r] = load_q6k_lane(rp2[r] + sb_off, lane, q, sub, qh_idx, sc_off);
            }
            const int bq8_base = (sb << 3) + bq8_off;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81Blk* xb0 = x + static_cast<size_t>(c) * bpr_q8 + bq8_base;
                const Q81Blk* xb1 = xb0 + 2;
                const float d8_0 = __low2float(__ldg(&xb0->ds));
                const float d8_1 = __low2float(__ldg(&xb1->ds));
                const int x0 = __ldg(reinterpret_cast<const int*>(xb0->qs) + sub);
                const int x1 = __ldg(reinterpret_cast<const int*>(xb1->qs) + sub);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int s10 = hip_dp4a(wt1[r].v0, x0, 0) * wt1[r].sc0;
                    const int s11 = hip_dp4a(wt1[r].v1, x1, 0) * wt1[r].sc1;
                    acc1[r][c] = fmaf(wt1[r].d, fmaf(d8_1, static_cast<float>(s11), d8_0 * static_cast<float>(s10)), acc1[r][c]);
                    const int s20 = hip_dp4a(wt2[r].v0, x0, 0) * wt2[r].sc0;
                    const int s21 = hip_dp4a(wt2[r].v1, x1, 0) * wt2[r].sc1;
                    acc2[r][c] = fmaf(wt2[r].d, fmaf(d8_1, static_cast<float>(s21), d8_0 * static_cast<float>(s20)), acc2[r][c]);
                }
            }
        }

#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= n_out1) break;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v1 = wave32_sum(acc1[r][c]);
                const float v2 = wave32_sum(acc2[r][c]);
                if (lane == 0) {
                    y1[static_cast<int64_t>(c) * ldy1 + (row0 + r)] = v1;
                    y2[static_cast<int64_t>(c) * ldy2 + (row0 + r)] = v2;
                }
            }
        }
        return;
    }

    const int groups1 = (n_out1 + R - 1) / R;
    const uint8_t* w = w1;
    float* y = y1;
    int n_out = n_out1;
    int64_t ldy = ldy1;
    int local_grp = grp;
    if (w2 != nullptr && grp >= groups1) {
        w = w2;
        y = y2;
        n_out = n_out2;
        ldy = ldy2;
        local_grp = grp - groups1;
    }
    const int row0 = local_grp * R;
    if (row0 >= n_out) return;

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
    }

    const uint8_t* rp[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < n_out) ? (row0 + r) : (n_out - 1);
        rp[r] = w + static_cast<size_t>(rr) * row_bytes;
    }

    for (int sb = 0; sb < n_sb; ++sb) {
        const size_t sb_off = static_cast<size_t>(sb) * sizeof(Q6KBlk);
        Q6W wt[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            wt[r] = load_q6k_lane(rp[r] + sb_off, lane, q, sub, qh_idx, sc_off);
        }
        const int bq8_base = (sb << 3) + bq8_off;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81Blk* xb0 = x + static_cast<size_t>(c) * bpr_q8 + bq8_base;
            const Q81Blk* xb1 = xb0 + 2;
            const float d8_0 = __low2float(__ldg(&xb0->ds));
            const float d8_1 = __low2float(__ldg(&xb1->ds));
            const int x0 = __ldg(reinterpret_cast<const int*>(xb0->qs) + sub);
            const int x1 = __ldg(reinterpret_cast<const int*>(xb1->qs) + sub);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int s0 = hip_dp4a(wt[r].v0, x0, 0) * wt[r].sc0;
                const int s1 = hip_dp4a(wt[r].v1, x1, 0) * wt[r].sc1;
                acc[r][c] = fmaf(wt[r].d, fmaf(d8_1, static_cast<float>(s1), d8_0 * static_cast<float>(s0)), acc[r][c]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (row0 + r >= n_out) break;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = wave32_sum(acc[r][c]);
            if (lane == 0) y[static_cast<int64_t>(c) * ldy + (row0 + r)] = v;
        }
    }
}

// =================================================================================================
// Launch dispatchers
// =================================================================================================
template <int NC>
void launch_q8_0_nc(const uint8_t* w1, const uint8_t* w2, const Q81Blk* x,
                    float* y1, float* y2, int bpr, int n_out1, int n_out2, hipStream_t st) {
    if (w2 != nullptr && n_out1 == n_out2) {
        // Same-shape pair (shared_gate + shared_up): 1 row of each matrix per wave (2 rows total).
        constexpr int R = 1;
        const int total_waves = n_out1;
        if (total_waves <= 64) {
            hip_q8_0_gemv_kernel<NC, R, 1, true><<<static_cast<unsigned>(total_waves), kWave, 0, st>>>(
                w1, w2, x, y1, y2, bpr, n_out1, n_out2);
        } else {
            const unsigned grid = static_cast<unsigned>((total_waves + kWarpsPerBlock - 1) / kWarpsPerBlock);
            hip_q8_0_gemv_kernel<NC, R, kWarpsPerBlock, true><<<grid, kThreads, 0, st>>>(
                w1, w2, x, y1, y2, bpr, n_out1, n_out2);
        }
        return;
    }

    const int total_rows = n_out1 + (w2 != nullptr ? n_out2 : 0);
    if constexpr (NC <= 4) {
        if (total_rows >= 1024) {
            constexpr int R = 2;
            const int g1 = (n_out1 + R - 1) / R;
            const int g2 = (w2 != nullptr) ? ((n_out2 + R - 1) / R) : 0;
            const unsigned grid = static_cast<unsigned>((g1 + g2 + kWarpsPerBlock - 1) / kWarpsPerBlock);
            hip_q8_0_gemv_kernel<NC, R, kWarpsPerBlock, false><<<grid, kThreads, 0, st>>>(
                w1, w2, x, y1, y2, bpr, n_out1, n_out2);
            return;
        }
    }
    constexpr int R = 1;
    const int total_waves = n_out1 + (w2 != nullptr ? n_out2 : 0);
    if (total_waves <= 64) {
        hip_q8_0_gemv_kernel<NC, R, 1, false><<<static_cast<unsigned>(total_waves), kWave, 0, st>>>(
            w1, w2, x, y1, y2, bpr, n_out1, n_out2);
    } else {
        const unsigned grid = static_cast<unsigned>((total_waves + kWarpsPerBlock - 1) / kWarpsPerBlock);
        hip_q8_0_gemv_kernel<NC, R, kWarpsPerBlock, false><<<grid, kThreads, 0, st>>>(
            w1, w2, x, y1, y2, bpr, n_out1, n_out2);
    }
}

template <int NC, bool HAS_AUX>
void launch_bf16_nc(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                    int n_in, int n_out, const uint16_t* w_aux, float* y_aux, int64_t ldy_aux,
                    hipStream_t st) {
    if constexpr (NC <= 4) {
        if (n_out >= 512) {
            constexpr int R = 2;
            const int total_waves = (n_out + R - 1) / R + (HAS_AUX ? 1 : 0);
            const unsigned grid = static_cast<unsigned>((total_waves + kWarpsPerBlock - 1) / kWarpsPerBlock);
            hip_bf16_gemv_kernel<NC, R, kWarpsPerBlock, HAS_AUX><<<grid, kThreads, 0, st>>>(
                x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux);
            return;
        }
    }
    constexpr int R = 1;
    const int total_waves = n_out + (HAS_AUX ? 1 : 0);
    if (total_waves <= 64) {
        hip_bf16_gemv_kernel<NC, R, 1, HAS_AUX><<<static_cast<unsigned>(total_waves), kWave, 0, st>>>(
            x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux);
    } else {
        const unsigned grid = static_cast<unsigned>((total_waves + kWarpsPerBlock - 1) / kWarpsPerBlock);
        hip_bf16_gemv_kernel<NC, R, kWarpsPerBlock, HAS_AUX><<<grid, kThreads, 0, st>>>(
            x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux);
    }
}

template <int NC>
void launch_f16_nc(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                   int n_in, int n_out, hipStream_t st) {
    if constexpr (NC <= 4) {
        if (n_out >= 512) {
            constexpr int R = 2;
            const int total_waves = (n_out + R - 1) / R;
            const unsigned grid = static_cast<unsigned>((total_waves + kWarpsPerBlock - 1) / kWarpsPerBlock);
            hip_f16_gemv_kernel<NC, R, kWarpsPerBlock><<<grid, kThreads, 0, st>>>(
                x, ldx, w, y, ldy, n_in, n_out);
            return;
        }
    }
    constexpr int R = 1;
    if (n_out <= 64) {
        hip_f16_gemv_kernel<NC, R, 1><<<static_cast<unsigned>(n_out), kWave, 0, st>>>(
            x, ldx, w, y, ldy, n_in, n_out);
    } else {
        const unsigned grid = static_cast<unsigned>((n_out + kWarpsPerBlock - 1) / kWarpsPerBlock);
        hip_f16_gemv_kernel<NC, R, kWarpsPerBlock><<<grid, kThreads, 0, st>>>(
            x, ldx, w, y, ldy, n_in, n_out);
    }
}

template <bool IS_Q5, int NC>
void launch_q45k_nc(const uint8_t* w1, const uint8_t* w2, const Q81Blk* x,
                    float* y1, float* y2, int n_sb, int n_out1, int n_out2,
                    int64_t ldy1, int64_t ldy2, hipStream_t st) {
    if (w2 != nullptr && n_out1 == n_out2) {
        constexpr int R = 1;
        const int total_waves = n_out1;
        if (total_waves <= 64) {
            hip_q45k_gemv_kernel<IS_Q5, NC, R, 1, true><<<static_cast<unsigned>(total_waves), kWave, 0, st>>>(
                w1, w2, x, y1, y2, n_sb, n_out1, n_out2, ldy1, ldy2);
        } else {
            const unsigned grid = static_cast<unsigned>((total_waves + kWarpsPerBlock - 1) / kWarpsPerBlock);
            hip_q45k_gemv_kernel<IS_Q5, NC, R, kWarpsPerBlock, true><<<grid, kThreads, 0, st>>>(
                w1, w2, x, y1, y2, n_sb, n_out1, n_out2, ldy1, ldy2);
        }
        return;
    }

    const int total_rows = n_out1 + (w2 != nullptr ? n_out2 : 0);
    if constexpr (NC <= 4) {
        if (total_rows >= 1024) {
            constexpr int R = 2;
            const int g1 = (n_out1 + R - 1) / R;
            const int g2 = (w2 != nullptr) ? ((n_out2 + R - 1) / R) : 0;
            const unsigned grid = static_cast<unsigned>((g1 + g2 + kWarpsPerBlock - 1) / kWarpsPerBlock);
            hip_q45k_gemv_kernel<IS_Q5, NC, R, kWarpsPerBlock, false><<<grid, kThreads, 0, st>>>(
                w1, w2, x, y1, y2, n_sb, n_out1, n_out2, ldy1, ldy2);
            return;
        }
    }
    constexpr int R = 1;
    const int total_waves = n_out1 + (w2 != nullptr ? n_out2 : 0);
    if (total_waves <= 64) {
        hip_q45k_gemv_kernel<IS_Q5, NC, R, 1, false><<<static_cast<unsigned>(total_waves), kWave, 0, st>>>(
            w1, w2, x, y1, y2, n_sb, n_out1, n_out2, ldy1, ldy2);
    } else {
        const unsigned grid = static_cast<unsigned>((total_waves + kWarpsPerBlock - 1) / kWarpsPerBlock);
        hip_q45k_gemv_kernel<IS_Q5, NC, R, kWarpsPerBlock, false><<<grid, kThreads, 0, st>>>(
            w1, w2, x, y1, y2, n_sb, n_out1, n_out2, ldy1, ldy2);
    }
}

template <int NC>
void launch_q6k_nc(const uint8_t* w1, const uint8_t* w2, const Q81Blk* x,
                   float* y1, float* y2, int n_sb, int n_out1, int n_out2,
                   int64_t ldy1, int64_t ldy2, hipStream_t st) {
    if (w2 != nullptr && n_out1 == n_out2) {
        constexpr int R = 1;
        const int total_waves = n_out1;
        if (total_waves <= 64) {
            hip_q6k_gemv_kernel<NC, R, 1, true><<<static_cast<unsigned>(total_waves), kWave, 0, st>>>(
                w1, w2, x, y1, y2, n_sb, n_out1, n_out2, ldy1, ldy2);
        } else {
            const unsigned grid = static_cast<unsigned>((total_waves + kWarpsPerBlock - 1) / kWarpsPerBlock);
            hip_q6k_gemv_kernel<NC, R, kWarpsPerBlock, true><<<grid, kThreads, 0, st>>>(
                w1, w2, x, y1, y2, n_sb, n_out1, n_out2, ldy1, ldy2);
        }
        return;
    }

    const int total_rows = n_out1 + (w2 != nullptr ? n_out2 : 0);
    if constexpr (NC <= 4) {
        if (total_rows >= 1024) {
            constexpr int R = 2;
            const int g1 = (n_out1 + R - 1) / R;
            const int g2 = (w2 != nullptr) ? ((n_out2 + R - 1) / R) : 0;
            const unsigned grid = static_cast<unsigned>((g1 + g2 + kWarpsPerBlock - 1) / kWarpsPerBlock);
            hip_q6k_gemv_kernel<NC, R, kWarpsPerBlock, false><<<grid, kThreads, 0, st>>>(
                w1, w2, x, y1, y2, n_sb, n_out1, n_out2, ldy1, ldy2);
            return;
        }
    }
    constexpr int R = 1;
    const int total_waves = n_out1 + (w2 != nullptr ? n_out2 : 0);
    if (total_waves <= 64) {
        hip_q6k_gemv_kernel<NC, R, 1, false><<<static_cast<unsigned>(total_waves), kWave, 0, st>>>(
            w1, w2, x, y1, y2, n_sb, n_out1, n_out2, ldy1, ldy2);
    } else {
        const unsigned grid = static_cast<unsigned>((total_waves + kWarpsPerBlock - 1) / kWarpsPerBlock);
        hip_q6k_gemv_kernel<NC, R, kWarpsPerBlock, false><<<grid, kThreads, 0, st>>>(
            w1, w2, x, y1, y2, n_sb, n_out1, n_out2, ldy1, ldy2);
    }
}

static bool device_gemv_supported(int dev) {
    static std::atomic<int> cache[64];
    if (dev < 0 || dev >= 64) return false;
    const int v = cache[dev].load(std::memory_order_relaxed);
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

bool hip_dense_gemv_enabled() {
#if defined(STRATA_HIP_GFX906)
    return false;
#else
    const char* e = std::getenv("SLENDER_HIP_NATIVE_GEMV");
    if (e != nullptr && e[0] == '0') return false;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return device_gemv_supported(dev);
#endif
}

bool hip_dense_gemv_q8_0_dual(const void* w1_q8_0, const void* w2_q8_0, const void* x_q8_1,
                              float* y1, float* y2, int n_in, int n_out1, int n_out2,
                              int ncols, void* stream) {
#if defined(STRATA_HIP_GFX906)
    (void) w1_q8_0; (void) w2_q8_0; (void) x_q8_1; (void) y1; (void) y2;
    (void) n_in; (void) n_out1; (void) n_out2; (void) ncols; (void) stream;
    return false;
#else
    if (!hip_dense_gemv_enabled()) return false;
    if (w1_q8_0 == nullptr || x_q8_1 == nullptr || y1 == nullptr) return false;
    if (w2_q8_0 != nullptr && (y2 == nullptr || n_out2 <= 0)) return false;
    if (n_in <= 0 || (n_in & 31) != 0 || n_out1 <= 0 || ncols < 1 || ncols > 8) return false;
    const int bpr = n_in >> 5;
    // Fast 8-block loader needs 4-byte-aligned row starts (guaranteed when base is 4B-aligned and bpr is even).
    if ((bpr & 1) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(w1_q8_0) & 3u) != 0) return false;
    if (w2_q8_0 != nullptr && (reinterpret_cast<uintptr_t>(w2_q8_0) & 3u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(x_q8_1) & 3u) != 0) return false;

    const auto* w1 = static_cast<const uint8_t*>(w1_q8_0);
    const auto* w2 = static_cast<const uint8_t*>(w2_q8_0);
    const auto* x = static_cast<const Q81Blk*>(x_q8_1);
    const hipStream_t st = static_cast<hipStream_t>(stream);

    switch (ncols) {
        case 1: launch_q8_0_nc<1>(w1, w2, x, y1, y2, bpr, n_out1, n_out2, st); break;
        case 2: launch_q8_0_nc<2>(w1, w2, x, y1, y2, bpr, n_out1, n_out2, st); break;
        case 3: launch_q8_0_nc<3>(w1, w2, x, y1, y2, bpr, n_out1, n_out2, st); break;
        case 4: launch_q8_0_nc<4>(w1, w2, x, y1, y2, bpr, n_out1, n_out2, st); break;
        case 5: launch_q8_0_nc<5>(w1, w2, x, y1, y2, bpr, n_out1, n_out2, st); break;
        case 6: launch_q8_0_nc<6>(w1, w2, x, y1, y2, bpr, n_out1, n_out2, st); break;
        case 7: launch_q8_0_nc<7>(w1, w2, x, y1, y2, bpr, n_out1, n_out2, st); break;
        default: launch_q8_0_nc<8>(w1, w2, x, y1, y2, bpr, n_out1, n_out2, st); break;
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        std::fprintf(stderr, "hip_dense_gemv_q8_0: %s\n", hipGetErrorString(e));
        return false;
    }
    return true;
#endif
}

bool hip_dense_gemv_q8_0(const void* w_q8_0, const void* x_q8_1, float* y,
                         int n_in, int n_out, int ncols, void* stream) {
    return hip_dense_gemv_q8_0_dual(w_q8_0, nullptr, x_q8_1, y, nullptr, n_in, n_out, 0, ncols, stream);
}

bool hip_dense_gemv_q4k_dual(const void* w1_q4k, const void* w2_q4k, const void* x_q8_1,
                             float* y1, float* y2, int n_in, int n_out1, int n_out2,
                             int ncols, int64_t ldy1, int64_t ldy2, void* stream) {
#if defined(STRATA_HIP_GFX906)
    (void) w1_q4k; (void) w2_q4k; (void) x_q8_1; (void) y1; (void) y2;
    (void) n_in; (void) n_out1; (void) n_out2; (void) ncols; (void) ldy1; (void) ldy2; (void) stream;
    return false;
#else
    if (!hip_dense_gemv_enabled()) return false;
    if (w1_q4k == nullptr || x_q8_1 == nullptr || y1 == nullptr) return false;
    if (w2_q4k != nullptr && (y2 == nullptr || n_out2 <= 0)) return false;
    if (n_in <= 0 || (n_in & 255) != 0 || n_out1 <= 0 || ncols < 1 || ncols > 8) return false;
    if ((reinterpret_cast<uintptr_t>(w1_q4k) & 7u) != 0) return false;
    if (w2_q4k != nullptr && (reinterpret_cast<uintptr_t>(w2_q4k) & 7u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(x_q8_1) & 3u) != 0) return false;

    const int n_sb = n_in >> 8;
    const int64_t eff_ldy1 = (ldy1 > 0) ? ldy1 : static_cast<int64_t>(n_out1);
    const int64_t eff_ldy2 = (ldy2 > 0) ? ldy2 : static_cast<int64_t>(n_out2);
    const auto* w1 = static_cast<const uint8_t*>(w1_q4k);
    const auto* w2 = static_cast<const uint8_t*>(w2_q4k);
    const auto* x = static_cast<const Q81Blk*>(x_q8_1);
    const hipStream_t st = static_cast<hipStream_t>(stream);

    switch (ncols) {
        case 1: launch_q45k_nc<false, 1>(w1, w2, x, y1, y2, n_sb, n_out1, n_out2, eff_ldy1, eff_ldy2, st); break;
        case 2: launch_q45k_nc<false, 2>(w1, w2, x, y1, y2, n_sb, n_out1, n_out2, eff_ldy1, eff_ldy2, st); break;
        case 3: launch_q45k_nc<false, 3>(w1, w2, x, y1, y2, n_sb, n_out1, n_out2, eff_ldy1, eff_ldy2, st); break;
        case 4: launch_q45k_nc<false, 4>(w1, w2, x, y1, y2, n_sb, n_out1, n_out2, eff_ldy1, eff_ldy2, st); break;
        case 5: launch_q45k_nc<false, 5>(w1, w2, x, y1, y2, n_sb, n_out1, n_out2, eff_ldy1, eff_ldy2, st); break;
        case 6: launch_q45k_nc<false, 6>(w1, w2, x, y1, y2, n_sb, n_out1, n_out2, eff_ldy1, eff_ldy2, st); break;
        case 7: launch_q45k_nc<false, 7>(w1, w2, x, y1, y2, n_sb, n_out1, n_out2, eff_ldy1, eff_ldy2, st); break;
        default: launch_q45k_nc<false, 8>(w1, w2, x, y1, y2, n_sb, n_out1, n_out2, eff_ldy1, eff_ldy2, st); break;
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        std::fprintf(stderr, "hip_dense_gemv_q4k: %s\n", hipGetErrorString(e));
        return false;
    }
    return true;
#endif
}

bool hip_dense_gemv_q4k(const void* w_q4k, const void* x_q8_1, float* y,
                        int n_in, int n_out, int ncols, int64_t ldy, void* stream) {
    return hip_dense_gemv_q4k_dual(w_q4k, nullptr, x_q8_1, y, nullptr, n_in, n_out, 0, ncols, ldy, 0, stream);
}

bool hip_dense_gemv_q5k_dual(const void* w1_q5k, const void* w2_q5k, const void* x_q8_1,
                             float* y1, float* y2, int n_in, int n_out1, int n_out2,
                             int ncols, int64_t ldy1, int64_t ldy2, void* stream) {
#if defined(STRATA_HIP_GFX906)
    (void) w1_q5k; (void) w2_q5k; (void) x_q8_1; (void) y1; (void) y2;
    (void) n_in; (void) n_out1; (void) n_out2; (void) ncols; (void) ldy1; (void) ldy2; (void) stream;
    return false;
#else
    if (!hip_dense_gemv_enabled()) return false;
    if (w1_q5k == nullptr || x_q8_1 == nullptr || y1 == nullptr) return false;
    if (w2_q5k != nullptr && (y2 == nullptr || n_out2 <= 0)) return false;
    if (n_in <= 0 || (n_in & 255) != 0 || n_out1 <= 0 || ncols < 1 || ncols > 8) return false;
    if ((reinterpret_cast<uintptr_t>(w1_q5k) & 7u) != 0) return false;
    if (w2_q5k != nullptr && (reinterpret_cast<uintptr_t>(w2_q5k) & 7u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(x_q8_1) & 3u) != 0) return false;

    const int n_sb = n_in >> 8;
    const int64_t eff_ldy1 = (ldy1 > 0) ? ldy1 : static_cast<int64_t>(n_out1);
    const int64_t eff_ldy2 = (ldy2 > 0) ? ldy2 : static_cast<int64_t>(n_out2);
    const auto* w1 = static_cast<const uint8_t*>(w1_q5k);
    const auto* w2 = static_cast<const uint8_t*>(w2_q5k);
    const auto* x = static_cast<const Q81Blk*>(x_q8_1);
    const hipStream_t st = static_cast<hipStream_t>(stream);

    switch (ncols) {
        case 1: launch_q45k_nc<true, 1>(w1, w2, x, y1, y2, n_sb, n_out1, n_out2, eff_ldy1, eff_ldy2, st); break;
        case 2: launch_q45k_nc<true, 2>(w1, w2, x, y1, y2, n_sb, n_out1, n_out2, eff_ldy1, eff_ldy2, st); break;
        case 3: launch_q45k_nc<true, 3>(w1, w2, x, y1, y2, n_sb, n_out1, n_out2, eff_ldy1, eff_ldy2, st); break;
        case 4: launch_q45k_nc<true, 4>(w1, w2, x, y1, y2, n_sb, n_out1, n_out2, eff_ldy1, eff_ldy2, st); break;
        case 5: launch_q45k_nc<true, 5>(w1, w2, x, y1, y2, n_sb, n_out1, n_out2, eff_ldy1, eff_ldy2, st); break;
        case 6: launch_q45k_nc<true, 6>(w1, w2, x, y1, y2, n_sb, n_out1, n_out2, eff_ldy1, eff_ldy2, st); break;
        case 7: launch_q45k_nc<true, 7>(w1, w2, x, y1, y2, n_sb, n_out1, n_out2, eff_ldy1, eff_ldy2, st); break;
        default: launch_q45k_nc<true, 8>(w1, w2, x, y1, y2, n_sb, n_out1, n_out2, eff_ldy1, eff_ldy2, st); break;
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        std::fprintf(stderr, "hip_dense_gemv_q5k: %s\n", hipGetErrorString(e));
        return false;
    }
    return true;
#endif
}

bool hip_dense_gemv_q5k(const void* w_q5k, const void* x_q8_1, float* y,
                        int n_in, int n_out, int ncols, int64_t ldy, void* stream) {
    return hip_dense_gemv_q5k_dual(w_q5k, nullptr, x_q8_1, y, nullptr, n_in, n_out, 0, ncols, ldy, 0, stream);
}

bool hip_dense_gemv_q6k_dual(const void* w1_q6k, const void* w2_q6k, const void* x_q8_1,
                             float* y1, float* y2, int n_in, int n_out1, int n_out2,
                             int ncols, int64_t ldy1, int64_t ldy2, void* stream) {
#if defined(STRATA_HIP_GFX906)
    (void) w1_q6k; (void) w2_q6k; (void) x_q8_1; (void) y1; (void) y2;
    (void) n_in; (void) n_out1; (void) n_out2; (void) ncols; (void) ldy1; (void) ldy2; (void) stream;
    return false;
#else
    if (!hip_dense_gemv_enabled()) return false;
    if (w1_q6k == nullptr || x_q8_1 == nullptr || y1 == nullptr) return false;
    if (w2_q6k != nullptr && (y2 == nullptr || n_out2 <= 0)) return false;
    if (n_in <= 0 || (n_in & 255) != 0 || n_out1 <= 0 || ncols < 1 || ncols > 8) return false;
    if ((reinterpret_cast<uintptr_t>(w1_q6k) & 3u) != 0) return false;
    if (w2_q6k != nullptr && (reinterpret_cast<uintptr_t>(w2_q6k) & 3u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(x_q8_1) & 3u) != 0) return false;

    const int n_sb = n_in >> 8;
    const int64_t eff_ldy1 = (ldy1 > 0) ? ldy1 : static_cast<int64_t>(n_out1);
    const int64_t eff_ldy2 = (ldy2 > 0) ? ldy2 : static_cast<int64_t>(n_out2);
    const auto* w1 = static_cast<const uint8_t*>(w1_q6k);
    const auto* w2 = static_cast<const uint8_t*>(w2_q6k);
    const auto* x = static_cast<const Q81Blk*>(x_q8_1);
    const hipStream_t st = static_cast<hipStream_t>(stream);

    switch (ncols) {
        case 1: launch_q6k_nc<1>(w1, w2, x, y1, y2, n_sb, n_out1, n_out2, eff_ldy1, eff_ldy2, st); break;
        case 2: launch_q6k_nc<2>(w1, w2, x, y1, y2, n_sb, n_out1, n_out2, eff_ldy1, eff_ldy2, st); break;
        case 3: launch_q6k_nc<3>(w1, w2, x, y1, y2, n_sb, n_out1, n_out2, eff_ldy1, eff_ldy2, st); break;
        case 4: launch_q6k_nc<4>(w1, w2, x, y1, y2, n_sb, n_out1, n_out2, eff_ldy1, eff_ldy2, st); break;
        case 5: launch_q6k_nc<5>(w1, w2, x, y1, y2, n_sb, n_out1, n_out2, eff_ldy1, eff_ldy2, st); break;
        case 6: launch_q6k_nc<6>(w1, w2, x, y1, y2, n_sb, n_out1, n_out2, eff_ldy1, eff_ldy2, st); break;
        case 7: launch_q6k_nc<7>(w1, w2, x, y1, y2, n_sb, n_out1, n_out2, eff_ldy1, eff_ldy2, st); break;
        default: launch_q6k_nc<8>(w1, w2, x, y1, y2, n_sb, n_out1, n_out2, eff_ldy1, eff_ldy2, st); break;
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        std::fprintf(stderr, "hip_dense_gemv_q6k: %s\n", hipGetErrorString(e));
        return false;
    }
    return true;
#endif
}

bool hip_dense_gemv_q6k(const void* w_q6k, const void* x_q8_1, float* y,
                        int n_in, int n_out, int ncols, int64_t ldy, void* stream) {
    return hip_dense_gemv_q6k_dual(w_q6k, nullptr, x_q8_1, y, nullptr, n_in, n_out, 0, ncols, ldy, 0, stream);
}

bool hip_dense_gemv_bf16(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                         int n_in, int n_out, int ncols, void* stream,
                         const uint16_t* w_aux, float* y_aux, int64_t ldy_aux) {
#if defined(STRATA_HIP_GFX906)
    (void) x; (void) ldx; (void) w; (void) y; (void) ldy;
    (void) n_in; (void) n_out; (void) ncols; (void) stream;
    (void) w_aux; (void) y_aux; (void) ldy_aux;
    return false;
#else
    if (!hip_dense_gemv_enabled()) return false;
    if (x == nullptr || w == nullptr || y == nullptr) return false;
    if (n_in <= 0 || (n_in & 7) != 0 || (ldx & 3) != 0 || n_out <= 0 || ncols < 1 || ncols > 8) return false;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0 || (reinterpret_cast<uintptr_t>(w) & 15u) != 0) return false;
    if (w_aux != nullptr) {
        if (y_aux == nullptr || (reinterpret_cast<uintptr_t>(w_aux) & 15u) != 0) return false;
    }

    const hipStream_t st = static_cast<hipStream_t>(stream);
    if (w_aux != nullptr) {
        switch (ncols) {
            case 1: launch_bf16_nc<1, true>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux, st); break;
            case 2: launch_bf16_nc<2, true>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux, st); break;
            case 3: launch_bf16_nc<3, true>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux, st); break;
            case 4: launch_bf16_nc<4, true>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux, st); break;
            case 5: launch_bf16_nc<5, true>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux, st); break;
            case 6: launch_bf16_nc<6, true>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux, st); break;
            case 7: launch_bf16_nc<7, true>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux, st); break;
            default: launch_bf16_nc<8, true>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux, st); break;
        }
    } else {
        switch (ncols) {
            case 1: launch_bf16_nc<1, false>(x, ldx, w, y, ldy, n_in, n_out, nullptr, nullptr, 0, st); break;
            case 2: launch_bf16_nc<2, false>(x, ldx, w, y, ldy, n_in, n_out, nullptr, nullptr, 0, st); break;
            case 3: launch_bf16_nc<3, false>(x, ldx, w, y, ldy, n_in, n_out, nullptr, nullptr, 0, st); break;
            case 4: launch_bf16_nc<4, false>(x, ldx, w, y, ldy, n_in, n_out, nullptr, nullptr, 0, st); break;
            case 5: launch_bf16_nc<5, false>(x, ldx, w, y, ldy, n_in, n_out, nullptr, nullptr, 0, st); break;
            case 6: launch_bf16_nc<6, false>(x, ldx, w, y, ldy, n_in, n_out, nullptr, nullptr, 0, st); break;
            case 7: launch_bf16_nc<7, false>(x, ldx, w, y, ldy, n_in, n_out, nullptr, nullptr, 0, st); break;
            default: launch_bf16_nc<8, false>(x, ldx, w, y, ldy, n_in, n_out, nullptr, nullptr, 0, st); break;
        }
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        std::fprintf(stderr, "hip_dense_gemv_bf16: %s\n", hipGetErrorString(e));
        return false;
    }
    return true;
#endif
}

bool hip_dense_gemv_f16(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                        int n_in, int n_out, int ncols, void* stream) {
#if defined(STRATA_HIP_GFX906)
    (void) x; (void) ldx; (void) w; (void) y; (void) ldy;
    (void) n_in; (void) n_out; (void) ncols; (void) stream;
    return false;
#else
    if (!hip_dense_gemv_enabled()) return false;
    if (x == nullptr || w == nullptr || y == nullptr) return false;
    if (n_in <= 0 || (n_in & 7) != 0 || (ldx & 3) != 0 || n_out <= 0 || ncols < 1 || ncols > 8) return false;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0 || (reinterpret_cast<uintptr_t>(w) & 15u) != 0) return false;

    const hipStream_t st = static_cast<hipStream_t>(stream);
    switch (ncols) {
        case 1: launch_f16_nc<1>(x, ldx, w, y, ldy, n_in, n_out, st); break;
        case 2: launch_f16_nc<2>(x, ldx, w, y, ldy, n_in, n_out, st); break;
        case 3: launch_f16_nc<3>(x, ldx, w, y, ldy, n_in, n_out, st); break;
        case 4: launch_f16_nc<4>(x, ldx, w, y, ldy, n_in, n_out, st); break;
        case 5: launch_f16_nc<5>(x, ldx, w, y, ldy, n_in, n_out, st); break;
        case 6: launch_f16_nc<6>(x, ldx, w, y, ldy, n_in, n_out, st); break;
        case 7: launch_f16_nc<7>(x, ldx, w, y, ldy, n_in, n_out, st); break;
        default: launch_f16_nc<8>(x, ldx, w, y, ldy, n_in, n_out, st); break;
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        std::fprintf(stderr, "hip_dense_gemv_f16: %s\n", hipGetErrorString(e));
        return false;
    }
    return true;
#endif
}

}  // namespace strata::kernels
