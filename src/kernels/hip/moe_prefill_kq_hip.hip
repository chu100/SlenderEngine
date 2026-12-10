// src/kernels/hip/moe_prefill_kq_hip.hip - Native AMD RDNA wave32 fused grouped prefill MoE kernels
// for Q4_K (12), Q5_K (13), Q6_K (14), Q8_0 (8), and IQ4_XS (23).
//
// Targets RDNA 2 (gfx103x) via register-tiled 64x128 wave32 micro-kernels (__builtin_amdgcn_sdot4 + 6-op perm table16 +
// 0-conflict double-buffered 31 KiB LDS, __launch_bounds__(256, 2)), and RDNA 3/3.5/4 (gfx11xx/gfx120x) via
// compile-guarded native __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(_gfx12).
//
// Single-pass fused Gate+Up+SwiGLU+int8 writes compact natural-order 80B/64-elem H blocks directly into `ha`
// (eliminating FP32 gate/up global roundtrips and separate SwiGLU/quant launches), followed by fused Down -> `dm`.

#include "strata/kernels/hip_moe_prefill.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace strata::kernels {
namespace {

using strata::prefill::fused::Batch;
using strata::prefill::fused::NativeGeom;

constexpr int kThreads = 256;
constexpr int kBM = 64;     // routed rows per tile (matches fused::kTileRows)
constexpr int kBNW = 128;   // weight rows per workgroup (GU: 64 gate + 64 up = 64 features; Down: 128 outputs)
constexpr int kBK = 64;     // K elements per double-buffered LDS stage (two 32-value sub-blocks)
constexpr int kAB = 80;     // activation bytes per 64 values: 64 int8 codes + float4(d0, d1, s0, s1)
constexpr int kStrideA = 68;   // 64 + 4 padding -> 16B-aligned, 0 LDS bank conflicts on int4 ds_read_b128
constexpr int kStrideW = 132;  // 128 + 4 padding -> 16B-aligned, 0 LDS bank conflicts on int4 ds_read_b128

// Compile-time target detection for RDNA3/3.5/4 WMMA vs RDNA2 sdot4.
#if (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__)) && __has_builtin(__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32)
#define STRATA_HIP_PF_W11 1
#else
#define STRATA_HIP_PF_W11 0
#endif

#if (defined(__gfx1200__) || defined(__gfx1201__)) && __has_builtin(__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12)
#define STRATA_HIP_PF_W12 1
#else
#define STRATA_HIP_PF_W12 0
#endif

#define STRATA_HIP_PF_WMMA (STRATA_HIP_PF_W11 || STRATA_HIP_PF_W12)

// Grouping tables matching moe_fused.cu / moe_fused_iq.cu bit-for-bit.
struct Tables {
    const int32_t* cnt;
    const int32_t* off;
    const int32_t* fill;
    const int32_t* ts;
    const int2* tiles;
};

static size_t tiles_at(int n_expert) {
    return (static_cast<size_t>(4 * n_expert + 2) * 4u + 15u) / 16u * 16u;
}

static Tables tables_of(const void* scratch, int n_expert) {
    const int32_t* p = static_cast<const int32_t*>(scratch);
    return {p, p + n_expert, p + 2 * n_expert + 1, p + 3 * n_expert + 1,
            reinterpret_cast<const int2*>(static_cast<const uint8_t*>(scratch) + tiles_at(n_expert))};
}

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
    asm volatile("" : "+v"(bits));
    if constexpr (O == 1) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x0b1, 0xf, 0xf, true);  // quad_perm:[1,0,3,2]
    } else if constexpr (O == 2) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x04e, 0xf, 0xf, true);  // quad_perm:[2,3,0,1]
    } else if constexpr (O == 4) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x164, 0xf, 0xf, true);  // row_xmask:4
    } else if constexpr (O == 8) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x168, 0xf, 0xf, true);  // row_xmask:8
    } else if constexpr (O == 16) {
        out = __builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xfedcba98u, false, false);
    }
    asm volatile("" : "+v"(out));
    return out;
#else
    return __shfl_xor(bits, O, 32);
#endif
}

template <int O>
__device__ __forceinline__ float dpp_xor_f32(float v) {
    return __int_as_float(dpp_xor_i32<O>(__float_as_int(v)));
}

__device__ __forceinline__ uint32_t ld16(const uint8_t* p) {
    return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ uint32_t ld32_b2(const uint8_t* p) {
    return ld16(p) | (ld16(p + 2) << 16);
}

__device__ __forceinline__ uint32_t ld32a(const uint8_t* p) {
    return ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) ? *reinterpret_cast<const uint32_t*>(p) : ld32_b2(p);
}

__device__ __forceinline__ float half_at(uint32_t w) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(w)));
}

// 6-instruction native AMD v_perm_b32 lookup through kvalues_iq4nl immediate constants.
__device__ __forceinline__ int2 hip_iq4nl_table16(uint32_t q4) {
    constexpr uint32_t t0 = 0xBFAD9881u;  // {-127, -104, -83, -65}
    constexpr uint32_t t1 = 0xF6EADDCFu;  // { -49,  -35, -22, -10}
    constexpr uint32_t t2 = 0x26190D01u;  // {   1,   13,  25,  38}
    constexpr uint32_t t3 = 0x71594535u;  // {  53,   69,  89, 113}
    const uint32_t q_even = q4;
    const uint32_t q_odd = q4 >> 4;
    const uint32_t pe = q_even & 0x07070707u;
    const uint32_t po = q_odd & 0x07070707u;
    const uint32_t el = __builtin_amdgcn_perm(t1, t0, pe);
    const uint32_t ol = __builtin_amdgcn_perm(t1, t0, po);
    const uint32_t eh = __builtin_amdgcn_perm(t3, t2, pe);
    const uint32_t oh = __builtin_amdgcn_perm(t3, t2, po);
    return make_int2(
        static_cast<int>(__builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_even & 0x08080808u) >> 1))),
        static_cast<int>(__builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_odd & 0x08080808u) >> 1))));
}

// Format traits for 32-element sub-block decoding into natural-order int8 words q[0..7].
template <int TY>
__device__ __forceinline__ void decode_subblock_32(const uint8_t* __restrict__ row_ptr, int sb,
                                                   uint32_t (&q)[8], float& s0, float& s1) {
    if constexpr (TY == 8) {
        // Q8_0: 34 bytes per 32 values: [fp16 d, int8 qs[32]]
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb) * 34u;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            q[k] = ld32a(bp + 2 + 4 * k);
        }
        s0 = half_at(ld16(bp));
        s1 = 0.0f;
    } else if constexpr (TY == 12 || TY == 13) {
        // Q4_K (144 B) / Q5_K (176 B): 256 values = 8 sub-blocks of 32
        constexpr size_t kBlkBytes = (TY == 12) ? 144u : 176u;
        constexpr int kQsOff = (TY == 12) ? 16 : 48;
        const int ib = sb & 7;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb >> 3) * kBlkBytes;
        const uint8_t* qs_ptr = bp + kQsOff + 32 * (ib >> 1);
        const int sh = 4 * (ib & 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t v = (ld32a(qs_ptr + 4 * k) >> sh) & 0x0F0F0F0Fu;
            if constexpr (TY == 13) {
                v |= ((ld32a(bp + 16 + 4 * k) >> ib) & 0x01010101u) << 4;
            }
            q[k] = v;
        }
        const uint8_t* sc_ptr = bp + 4;
        uint32_t sc = 0, mn = 0;
        if (ib < 4) {
            sc = sc_ptr[ib] & 63u;
            mn = sc_ptr[ib + 4] & 63u;
        } else {
            sc = (sc_ptr[ib + 4] & 0x0Fu) | ((sc_ptr[ib - 4] >> 6) << 4);
            mn = (sc_ptr[ib + 4] >> 4) | ((sc_ptr[ib] >> 6) << 4);
        }
        const uint32_t dm = ld32a(bp);
        s0 = half_at(dm) * static_cast<float>(sc);
        s1 = -(half_at(dm >> 16) * static_cast<float>(mn));
    } else if constexpr (TY == 14) {
        // Q6_K (210 B): 256 values = 8 sub-blocks of 32, two int8 scales per sub-block (per-16)
        const int ib = sb & 7;
        const int n = ib >> 2;
        const int r = ib & 3;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb >> 3) * 210u;
        const uint8_t* ql_ptr = bp + 64 * n + 32 * (r & 1);
        const uint8_t* qh_ptr = bp + 128 + 32 * n;
        const int sl = 4 * (r >> 1);
        const int sh = 2 * r;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t a = ((ld32a(ql_ptr + 4 * k) >> sl) & 0x0F0F0F0Fu) |
                               (((ld32a(qh_ptr + 4 * k) >> sh) & 0x03030303u) << 4);
            q[k] = ((a | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        }
        const float d = half_at(ld16(bp + 208));
        const uint32_t sc16 = ld16(bp + 192 + 8 * n + 2 * r);
        s0 = d * static_cast<float>(static_cast<int8_t>(sc16 & 0xFFu));
        s1 = d * static_cast<float>(static_cast<int8_t>((sc16 >> 8) & 0xFFu));
    } else if constexpr (TY == 20) {
        // IQ4_NL (18 B): 32 values = [fp16 d (2 B), uint8 qs[16] (16 B)]
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb) * 18u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 v = hip_iq4nl_table16(ld32a(bp + 2 + 4 * k));
            q[k] = static_cast<uint32_t>(v.x);
            q[4 + k] = static_cast<uint32_t>(v.y);
        }
        s0 = half_at(ld16(bp));
        s1 = 0.0f;
    } else if constexpr (TY == 23) {
        // IQ4_XS (136 B): 256 values = 8 sub-blocks of 32, 6-bit signed scale (ls - 32)
        const int ib = sb & 7;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb >> 3) * 136u;
        const uint8_t* qs_ptr = bp + 8 + 16 * ib;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 v = hip_iq4nl_table16(ld32a(qs_ptr + 4 * k));
            q[k] = static_cast<uint32_t>(v.x);
            q[4 + k] = static_cast<uint32_t>(v.y);
        }
        const uint32_t ls = ((bp[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0Fu) |
                            (((ld16(bp + 2) >> (2 * ib)) & 0x03u) << 4);
        s0 = half_at(ld16(bp)) * static_cast<float>(static_cast<int>(ls) - 32);
        s1 = 0.0f;
    }
}

struct alignas(16) StageSmem {
    int sA[16][kStrideA];   // 4,352 B (16B-aligned rows, 0-conflict int4 ds_read_b128)
    int sW[16][kStrideW];   // 8,448 B (16B-aligned rows, 0-conflict int4 ds_read_b128)
    float sAd[2][kBM];      //   512 B
    float sAs[2][kBM];      //   512 B
    float sWd[4][kBNW];     // 2,048 B  (Q4_K/Q5_K: [0]=s0,[1]=m0,[2]=s1,[3]=m1; Q6_K: [0..3]=q0..q3; others: [0]=s0,[2]=s1)
};                          // Total per stage: 15,872 B (2 stages = 31,744 B <= 32 KiB -> 2 workgroups/CU!)

union alignas(16) TileSmem {
    StageSmem st[2];        // 31,744 B
    float sH[kBM][68];      // 17,408 B (16B-aligned rows for float4 ds_write_b128 SwiGLU epilogue)
};

static_assert(sizeof(TileSmem) <= 32000u, "Double-buffered TileSmem must fit 2 workgroups per 64 KiB RDNA LDS");

#if STRATA_HIP_PF_WMMA
typedef int v8i __attribute__((ext_vector_type(8)));
#if STRATA_HIP_PF_W11
typedef int v4i __attribute__((ext_vector_type(4)));
__device__ __forceinline__ v8i hip_wmma_i8(v4i a, v4i b, v8i c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}
__device__ __forceinline__ int wmma_drow(int i, int hi) { return 2 * i + hi; }
#elif STRATA_HIP_PF_W12
typedef int v2i __attribute__((ext_vector_type(2)));
__device__ __forceinline__ v8i hip_wmma_i8(v2i a, v2i b, v8i c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
__device__ __forceinline__ int wmma_drow(int i, int hi) { return 8 * hi + i; }
#endif
#endif

template <int TY, bool GU>
__device__ __forceinline__ void load_stage_to_lds(StageSmem& dst, const uint8_t* __restrict__ blob,
                                                  const NativeGeom& g, const uint8_t* __restrict__ act,
                                                  const int* __restrict__ s_tok, int row0, int row_cnt,
                                                  int fb, int kb, int act_ld, int tid) {
    // 1. Cooperative activation load: 256 threads = 4 threads/row x 64 rows.
    const int m = tid >> 2;
    const int sub = tid & 3;
    if (m < row_cnt) {
        const int act_row = GU ? s_tok[m] : (row0 + m);
        const uint8_t* ap = act + static_cast<size_t>(act_row) * static_cast<size_t>(act_ld) +
                            static_cast<size_t>(kb) * kAB;
        const uint4 v = *reinterpret_cast<const uint4*>(ap + sub * 16);
        dst.sA[sub * 4 + 0][m] = static_cast<int>(v.x);
        dst.sA[sub * 4 + 1][m] = static_cast<int>(v.y);
        dst.sA[sub * 4 + 2][m] = static_cast<int>(v.z);
        dst.sA[sub * 4 + 3][m] = static_cast<int>(v.w);
        if (sub == 0) {
            const float4 ds = *reinterpret_cast<const float4*>(ap + 64);
            dst.sAd[0][m] = ds.x;
            dst.sAd[1][m] = ds.y;
            dst.sAs[0][m] = ds.z;
            dst.sAs[1][m] = ds.w;
        }
    } else {
        dst.sA[sub * 4 + 0][m] = 0;
        dst.sA[sub * 4 + 1][m] = 0;
        dst.sA[sub * 4 + 2][m] = 0;
        dst.sA[sub * 4 + 3][m] = 0;
        if (sub == 0) {
            dst.sAd[0][m] = 0.0f;
            dst.sAd[1][m] = 0.0f;
            dst.sAs[0][m] = 0.0f;
            dst.sAs[1][m] = 0.0f;
        }
    }

    // 2. Cooperative weight decode: 256 threads = 128 weight rows x 2 sub-blocks of 32.
    const int w_local = tid >> 1;
    const int half = tid & 1;
    const uint8_t* row_ptr = nullptr;
    if constexpr (GU) {
        const bool is_up = (w_local >= 64);
        const int feat = fb * 64 + (w_local & 63);
        row_ptr = blob + (is_up ? g.up_off : 0u) + static_cast<size_t>(feat) * g.gu_row;
    } else {
        const int out_r = fb * 128 + w_local;
        row_ptr = blob + g.down_off + static_cast<size_t>(out_r) * g.d_row;
    }
    uint32_t q[8];
    float s0 = 0.0f, s1 = 0.0f;
    decode_subblock_32<TY>(row_ptr, kb * 2 + half, q, s0, s1);
#pragma unroll
    for (int kw = 0; kw < 8; ++kw) {
        dst.sW[half * 8 + kw][w_local] = static_cast<int>(q[kw]);
    }
    dst.sWd[half * 2 + 0][w_local] = s0;
    if constexpr (TY == 12 || TY == 13 || TY == 14) {
        dst.sWd[half * 2 + 1][w_local] = s1;
    }
}

template <int TY, bool GU>
__global__ void __launch_bounds__(kThreads, 2)
hip_moe_prefill_kq_kernel(const Batch b, const NativeGeom g, const Tables tb, const uint8_t* __restrict__ act,
                          const int32_t* __restrict__ src, uint8_t* __restrict__ ha, float* __restrict__ dm) {
#pragma clang fp contract(off)
    const int t0 = tb.ts[b.e0];
    const int t1 = tb.ts[b.e1];
    const int ntiles = t1 - t0;
    if (ntiles <= 0) return;

    const int n_k = GU ? g.n_embd : g.n_ff;
    const int nkb = n_k >> 6;
    const int act_ld = nkb * kAB;
    const int nfb = GU ? (g.n_ff >> 6) : (g.n_embd >> 7);
    const int total_items = ntiles * nfb;

    __shared__ TileSmem smem;
    __shared__ int s_tok[kBM];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    constexpr bool kHasMin = (TY == 12 || TY == 13);
    constexpr bool kPer16 = (TY == 14);

    for (int item = static_cast<int>(blockIdx.x); item < total_items; item += static_cast<int>(gridDim.x)) {
        const int ti = t0 + item / nfb;
        const int fb = item % nfb;
        const int2 tile = tb.tiles[ti];
        const int e = tile.x;
        const int row0 = tile.y;
        const int row_end = tb.off[e + 1];
        const int rem = row_end - row0;
        const int row_cnt = rem < kBM ? rem : kBM;
        const uint8_t* blob = b.blob[e - b.e0];
        if (blob == nullptr) continue;

        if constexpr (GU) {
            if (tid < kBM) {
                s_tok[tid] = (tid < row_cnt) ? src[row0 + tid] : 0;
            }
            __syncthreads();
        }

        // Prologue: load K-stage 0 into double-buffer slot 0.
        load_stage_to_lds<TY, GU>(smem.st[0], blob, g, act, s_tok, row0, row_cnt, fb, 0, act_ld, tid);
        __syncthreads();

#if STRATA_HIP_PF_WMMA
        // ---- RDNA 3 / 3.5 / 4 Native WMMA Path (v_wmma_i32_16x16x16_iu8) ----
        // 8 warps = 2 along M (32 rows/warp = 2x16) x 4 along N (32 cols/warp = 2x16).
        // For GU: wn owns 16 features; N-tile 0 = gate (wn*16..+15), N-tile 1 = up (64 + wn*16..+15).
        // For Down: wn owns 32 outputs; N-tile 0 = wn*32..+15, N-tile 1 = wn*32+16..+31.
        const int wm = warp >> 2;
        const int wn = warp & 3;
        const int hi = lane >> 4;
        const int l16 = lane & 15;
        const int w_base0 = GU ? (wn * 16) : (wn * 32);
        const int w_base1 = GU ? (64 + wn * 16) : (wn * 32 + 16);

        float acc[2][2][8];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[mt][nt][i] = 0.0f;

        for (int kb = 0; kb < nkb; ++kb) {
            const int cur = kb & 1;
            const int nxt = cur ^ 1;
            if (kb + 1 < nkb) {
                load_stage_to_lds<TY, GU>(smem.st[nxt], blob, g, act, s_tok, row0, row_cnt, fb, kb + 1, act_ld, tid);
            }
            const StageSmem& st = smem.st[cur];

            if constexpr (kPer16) {
                // Q6_K: 4 quarters of 16 K-values, each with its own scale.
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int k_base = q * 4;
                    const int h = q >> 1;
                    const float dw0 = st.sWd[q][w_base0 + l16];
                    const float dw1 = st.sWd[q][w_base1 + l16];
#if STRATA_HIP_PF_W11
                    v4i bf0 = {st.sW[k_base + 0][w_base0 + l16], st.sW[k_base + 1][w_base0 + l16],
                               st.sW[k_base + 2][w_base0 + l16], st.sW[k_base + 3][w_base0 + l16]};
                    v4i bf1 = {st.sW[k_base + 0][w_base1 + l16], st.sW[k_base + 1][w_base1 + l16],
                               st.sW[k_base + 2][w_base1 + l16], st.sW[k_base + 3][w_base1 + l16]};
#else
                    v2i bf0 = {st.sW[k_base + 2 * hi + 0][w_base0 + l16], st.sW[k_base + 2 * hi + 1][w_base0 + l16]};
                    v2i bf1 = {st.sW[k_base + 2 * hi + 0][w_base1 + l16], st.sW[k_base + 2 * hi + 1][w_base1 + l16]};
#endif
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const int m_base = wm * 32 + mt * 16;
#if STRATA_HIP_PF_W11
                        v4i af = {st.sA[k_base + 0][m_base + l16], st.sA[k_base + 1][m_base + l16],
                                  st.sA[k_base + 2][m_base + l16], st.sA[k_base + 3][m_base + l16]};
#else
                        v2i af = {st.sA[k_base + 2 * hi + 0][m_base + l16], st.sA[k_base + 2 * hi + 1][m_base + l16]};
#endif
                        const v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
                        const v8i d0 = hip_wmma_i8(af, bf0, z);
                        const v8i d1 = hip_wmma_i8(af, bf1, z);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float da = st.sAd[h][m_base + wmma_drow(i, hi)];
                            acc[mt][0][i] = fmaf(da * dw0, static_cast<float>(d0[i]), acc[mt][0][i]);
                            acc[mt][1][i] = fmaf(da * dw1, static_cast<float>(d1[i]), acc[mt][1][i]);
                        }
                    }
                }
            } else {
                // Per-32 scale formats (Q8_0, Q4_K, Q5_K, IQ4_XS): 2 halves x two k=16 WMMA steps per half.
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int k_half = h * 8;
                    const float dw0 = st.sWd[h * 2 + 0][w_base0 + l16];
                    const float dw1 = st.sWd[h * 2 + 0][w_base1 + l16];
                    const float mw0 = kHasMin ? st.sWd[h * 2 + 1][w_base0 + l16] : 0.0f;
                    const float mw1 = kHasMin ? st.sWd[h * 2 + 1][w_base1 + l16] : 0.0f;
#if STRATA_HIP_PF_W11
                    v4i bf0a = {st.sW[k_half + 0][w_base0 + l16], st.sW[k_half + 1][w_base0 + l16],
                                st.sW[k_half + 2][w_base0 + l16], st.sW[k_half + 3][w_base0 + l16]};
                    v4i bf0b = {st.sW[k_half + 4][w_base0 + l16], st.sW[k_half + 5][w_base0 + l16],
                                st.sW[k_half + 6][w_base0 + l16], st.sW[k_half + 7][w_base0 + l16]};
                    v4i bf1a = {st.sW[k_half + 0][w_base1 + l16], st.sW[k_half + 1][w_base1 + l16],
                                st.sW[k_half + 2][w_base1 + l16], st.sW[k_half + 3][w_base1 + l16]};
                    v4i bf1b = {st.sW[k_half + 4][w_base1 + l16], st.sW[k_half + 5][w_base1 + l16],
                                st.sW[k_half + 6][w_base1 + l16], st.sW[k_half + 7][w_base1 + l16]};
#else
                    v2i bf0a = {st.sW[k_half + 0 + 2 * hi][w_base0 + l16], st.sW[k_half + 1 + 2 * hi][w_base0 + l16]};
                    v2i bf0b = {st.sW[k_half + 4 + 2 * hi][w_base0 + l16], st.sW[k_half + 5 + 2 * hi][w_base0 + l16]};
                    v2i bf1a = {st.sW[k_half + 0 + 2 * hi][w_base1 + l16], st.sW[k_half + 1 + 2 * hi][w_base1 + l16]};
                    v2i bf1b = {st.sW[k_half + 4 + 2 * hi][w_base1 + l16], st.sW[k_half + 5 + 2 * hi][w_base1 + l16]};
#endif
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const int m_base = wm * 32 + mt * 16;
#if STRATA_HIP_PF_W11
                        v4i afa = {st.sA[k_half + 0][m_base + l16], st.sA[k_half + 1][m_base + l16],
                                   st.sA[k_half + 2][m_base + l16], st.sA[k_half + 3][m_base + l16]};
                        v4i afb = {st.sA[k_half + 4][m_base + l16], st.sA[k_half + 5][m_base + l16],
                                   st.sA[k_half + 6][m_base + l16], st.sA[k_half + 7][m_base + l16]};
#else
                        v2i afa = {st.sA[k_half + 0 + 2 * hi][m_base + l16], st.sA[k_half + 1 + 2 * hi][m_base + l16]};
                        v2i afb = {st.sA[k_half + 4 + 2 * hi][m_base + l16], st.sA[k_half + 5 + 2 * hi][m_base + l16]};
#endif
                        const v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
                        const v8i d0 = hip_wmma_i8(afb, bf0b, hip_wmma_i8(afa, bf0a, z));
                        const v8i d1 = hip_wmma_i8(afb, bf1b, hip_wmma_i8(afa, bf1a, z));
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int mi = m_base + wmma_drow(i, hi);
                            const float da = st.sAd[h][mi];
                            if constexpr (kHasMin) {
                                const float sa = st.sAs[h][mi];
                                acc[mt][0][i] = fmaf(da, fmaf(dw0, static_cast<float>(d0[i]), mw0 * sa), acc[mt][0][i]);
                                acc[mt][1][i] = fmaf(da, fmaf(dw1, static_cast<float>(d1[i]), mw1 * sa), acc[mt][1][i]);
                            } else {
                                acc[mt][0][i] = fmaf(da * dw0, static_cast<float>(d0[i]), acc[mt][0][i]);
                                acc[mt][1][i] = fmaf(da * dw1, static_cast<float>(d1[i]), acc[mt][1][i]);
                            }
                        }
                    }
                }
            }
            if (kb + 1 < nkb) __syncthreads();
        }

        if constexpr (GU) {
            __syncthreads();
            const int f = wn * 16 + l16;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int m_base = wm * 32 + mt * 16;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = m_base + wmma_drow(i, hi);
                    const float gv = acc[mt][0][i];
                    const float uv = acc[mt][1][i];
                    const float hv = (gv / (1.0f + __expf(-gv))) * uv;
                    smem.sH[m][f] = isfinite(hv) ? hv : 0.0f;
                }
            }
            __syncthreads();
            const int ha_stride = (g.n_ff >> 6) * kAB;
            for (int m = warp; m < row_cnt; m += 8) {
                const float v0 = smem.sH[m][lane];
                const float v1 = smem.sH[m][32 + lane];
                float a0 = fabsf(v0), a1 = fabsf(v1);
                a0 = fmaxf(a0, dpp_xor_f32<16>(a0)); a1 = fmaxf(a1, dpp_xor_f32<16>(a1));
                a0 = fmaxf(a0, dpp_xor_f32<8>(a0));  a1 = fmaxf(a1, dpp_xor_f32<8>(a1));
                a0 = fmaxf(a0, dpp_xor_f32<4>(a0));  a1 = fmaxf(a1, dpp_xor_f32<4>(a1));
                a0 = fmaxf(a0, dpp_xor_f32<2>(a0));  a1 = fmaxf(a1, dpp_xor_f32<2>(a1));
                a0 = fmaxf(a0, dpp_xor_f32<1>(a0));  a1 = fmaxf(a1, dpp_xor_f32<1>(a1));
                const int c0 = (a0 > 0.0f && isfinite(a0)) ? max(-127, min(127, __float2int_rn(v0 * (127.0f / a0)))) : 0;
                const int c1 = (a1 > 0.0f && isfinite(a1)) ? max(-127, min(127, __float2int_rn(v1 * (127.0f / a1)))) : 0;
                uint8_t* dst = ha + static_cast<size_t>(row0 + m) * static_cast<size_t>(ha_stride) +
                               static_cast<size_t>(fb) * kAB;
                dst[lane] = static_cast<uint8_t>(static_cast<int8_t>(c0));
                dst[32 + lane] = static_cast<uint8_t>(static_cast<int8_t>(c1));
                int s0 = c0, s1 = c1;
                s0 += dpp_xor_i32<16>(s0); s1 += dpp_xor_i32<16>(s1);
                s0 += dpp_xor_i32<8>(s0);  s1 += dpp_xor_i32<8>(s1);
                s0 += dpp_xor_i32<4>(s0);  s1 += dpp_xor_i32<4>(s1);
                s0 += dpp_xor_i32<2>(s0);  s1 += dpp_xor_i32<2>(s1);
                s0 += dpp_xor_i32<1>(s0);  s1 += dpp_xor_i32<1>(s1);
                if (lane == 0) {
                    *reinterpret_cast<float4*>(dst + 64) =
                        make_float4(isfinite(a0) ? a0 / 127.0f : 0.0f,
                                    isfinite(a1) ? a1 / 127.0f : 0.0f,
                                    static_cast<float>(s0), static_cast<float>(s1));
                }
            }
        } else {
            const int c0 = fb * 128 + w_base0 + l16;
            const int c1 = fb * 128 + w_base1 + l16;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int m_base = wm * 32 + mt * 16;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = m_base + wmma_drow(i, hi);
                    if (m < row_cnt) {
                        float* out_row = dm + static_cast<size_t>(row0 + m) * static_cast<size_t>(g.n_embd);
                        out_row[c0] = acc[mt][0][i];
                        out_row[c1] = acc[mt][1][i];
                    }
                }
            }
        }

#else
        // ---- RDNA 2 (gfx103x) Register-Tiled Wave32 Micro-Kernel (sdot4 + 0-conflict int4 ds_read_b128) ----
        // 8 warps = 4 along M (16 rows/warp) x 2 along N (64 weight cols/warp).
        // Each wave32 lane owns 4 contiguous M-rows (m_base..+3) x 8 weight cols (two contiguous 4-wide chunks:
        // w_base0..+3, w_base1..+3), replacing 12 scalar ds_read_b32 per kw with 3 zero-conflict int4 ds_read_b128
        // prefetched 1 kw ahead, plus float4 ds_write_b128 / global stores in the epilogue.
        const int wm = warp >> 1;
        const int wn = warp & 1;
        const int lm = lane >> 3;
        const int ln = lane & 7;

        const int m_base = wm * 16 + lm * 4;
        const int w_base0 = GU ? (wn * 32 + ln * 4) : (wn * 64 + ln * 4);
        const int w_base1 = GU ? (64 + w_base0) : (w_base0 + 32);

        float acc[4][8];
#pragma unroll
        for (int im = 0; im < 4; ++im)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[im][j] = 0.0f;

        for (int kb = 0; kb < nkb; ++kb) {
            const int cur = kb & 1;
            const int nxt = cur ^ 1;
            if (kb + 1 < nkb) {
                load_stage_to_lds<TY, GU>(smem.st[nxt], blob, g, act, s_tok, row0, row_cnt, fb, kb + 1, act_ld, tid);
            }
            const StageSmem& st = smem.st[cur];

            if constexpr (kPer16) {
                // Q6_K: 4 quarters x 4 k_words = 16 elements per scale.
#pragma nounroll
                for (int q = 0; q < 4; ++q) {
                    int dot[4][8];
#pragma unroll
                    for (int im = 0; im < 4; ++im)
#pragma unroll
                        for (int j = 0; j < 8; ++j) dot[im][j] = 0;

                    const int k_base = q * 4;
                    int4 av_cur = *reinterpret_cast<const int4*>(&st.sA[k_base][m_base]);
                    int4 wv0_cur = *reinterpret_cast<const int4*>(&st.sW[k_base][w_base0]);
                    int4 wv1_cur = *reinterpret_cast<const int4*>(&st.sW[k_base][w_base1]);
#pragma unroll 2
                    for (int kw = 0; kw < 4; ++kw) {
                        int4 av_nxt, wv0_nxt, wv1_nxt;
                        if (kw + 1 < 4) {
                            av_nxt = *reinterpret_cast<const int4*>(&st.sA[k_base + kw + 1][m_base]);
                            wv0_nxt = *reinterpret_cast<const int4*>(&st.sW[k_base + kw + 1][w_base0]);
                            wv1_nxt = *reinterpret_cast<const int4*>(&st.sW[k_base + kw + 1][w_base1]);
                        }
                        const int av[4] = {av_cur.x, av_cur.y, av_cur.z, av_cur.w};
                        const int wv[8] = {wv0_cur.x, wv0_cur.y, wv0_cur.z, wv0_cur.w,
                                           wv1_cur.x, wv1_cur.y, wv1_cur.z, wv1_cur.w};
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            dot[0][j] = hip_dp4a(wv[j], av[0], dot[0][j]);
                            dot[1][j] = hip_dp4a(wv[j], av[1], dot[1][j]);
                            dot[2][j] = hip_dp4a(wv[j], av[2], dot[2][j]);
                            dot[3][j] = hip_dp4a(wv[j], av[3], dot[3][j]);
                        }
                        if (kw + 1 < 4) {
                            av_cur = av_nxt;
                            wv0_cur = wv0_nxt;
                            wv1_cur = wv1_nxt;
                        }
                    }

                    const int h = q >> 1;
                    const float4 dav = *reinterpret_cast<const float4*>(&st.sAd[h][m_base]);
                    const float4 dw0 = *reinterpret_cast<const float4*>(&st.sWd[q][w_base0]);
                    const float4 dw1 = *reinterpret_cast<const float4*>(&st.sWd[q][w_base1]);
                    const float da[4] = {dav.x, dav.y, dav.z, dav.w};
                    const float dw[8] = {dw0.x, dw0.y, dw0.z, dw0.w, dw1.x, dw1.y, dw1.z, dw1.w};
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[0][j] = fmaf(da[0] * dw[j], static_cast<float>(dot[0][j]), acc[0][j]);
                        acc[1][j] = fmaf(da[1] * dw[j], static_cast<float>(dot[1][j]), acc[1][j]);
                        acc[2][j] = fmaf(da[2] * dw[j], static_cast<float>(dot[2][j]), acc[2][j]);
                        acc[3][j] = fmaf(da[3] * dw[j], static_cast<float>(dot[3][j]), acc[3][j]);
                    }
                }
            } else {
                // Q8_0, Q4_K, Q5_K, IQ4_NL, IQ4_XS: 2 halves x 8 k_words = 32 elements per scale.
#pragma nounroll
                for (int h = 0; h < 2; ++h) {
                    int dot[4][8];
#pragma unroll
                    for (int im = 0; im < 4; ++im)
#pragma unroll
                        for (int j = 0; j < 8; ++j) dot[im][j] = 0;

                    const int k_base = h * 8;
                    int4 av_cur = *reinterpret_cast<const int4*>(&st.sA[k_base][m_base]);
                    int4 wv0_cur = *reinterpret_cast<const int4*>(&st.sW[k_base][w_base0]);
                    int4 wv1_cur = *reinterpret_cast<const int4*>(&st.sW[k_base][w_base1]);
#pragma unroll 2
                    for (int kw = 0; kw < 8; ++kw) {
                        int4 av_nxt, wv0_nxt, wv1_nxt;
                        if (kw + 1 < 8) {
                            av_nxt = *reinterpret_cast<const int4*>(&st.sA[k_base + kw + 1][m_base]);
                            wv0_nxt = *reinterpret_cast<const int4*>(&st.sW[k_base + kw + 1][w_base0]);
                            wv1_nxt = *reinterpret_cast<const int4*>(&st.sW[k_base + kw + 1][w_base1]);
                        }
                        const int av[4] = {av_cur.x, av_cur.y, av_cur.z, av_cur.w};
                        const int wv[8] = {wv0_cur.x, wv0_cur.y, wv0_cur.z, wv0_cur.w,
                                           wv1_cur.x, wv1_cur.y, wv1_cur.z, wv1_cur.w};
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            dot[0][j] = hip_dp4a(wv[j], av[0], dot[0][j]);
                            dot[1][j] = hip_dp4a(wv[j], av[1], dot[1][j]);
                            dot[2][j] = hip_dp4a(wv[j], av[2], dot[2][j]);
                            dot[3][j] = hip_dp4a(wv[j], av[3], dot[3][j]);
                        }
                        if (kw + 1 < 8) {
                            av_cur = av_nxt;
                            wv0_cur = wv0_nxt;
                            wv1_cur = wv1_nxt;
                        }
                    }

                    const float4 dav = *reinterpret_cast<const float4*>(&st.sAd[h][m_base]);
                    const float4 dw0 = *reinterpret_cast<const float4*>(&st.sWd[h * 2 + 0][w_base0]);
                    const float4 dw1 = *reinterpret_cast<const float4*>(&st.sWd[h * 2 + 0][w_base1]);
                    const float da[4] = {dav.x, dav.y, dav.z, dav.w};
                    const float dw[8] = {dw0.x, dw0.y, dw0.z, dw0.w, dw1.x, dw1.y, dw1.z, dw1.w};
                    if constexpr (kHasMin) {
                        const float4 sav = *reinterpret_cast<const float4*>(&st.sAs[h][m_base]);
                        const float4 mw0 = *reinterpret_cast<const float4*>(&st.sWd[h * 2 + 1][w_base0]);
                        const float4 mw1 = *reinterpret_cast<const float4*>(&st.sWd[h * 2 + 1][w_base1]);
                        const float sa[4] = {sav.x, sav.y, sav.z, sav.w};
                        const float mw[8] = {mw0.x, mw0.y, mw0.z, mw0.w, mw1.x, mw1.y, mw1.z, mw1.w};
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            acc[0][j] = fmaf(da[0], fmaf(dw[j], static_cast<float>(dot[0][j]), mw[j] * sa[0]), acc[0][j]);
                            acc[1][j] = fmaf(da[1], fmaf(dw[j], static_cast<float>(dot[1][j]), mw[j] * sa[1]), acc[1][j]);
                            acc[2][j] = fmaf(da[2], fmaf(dw[j], static_cast<float>(dot[2][j]), mw[j] * sa[2]), acc[2][j]);
                            acc[3][j] = fmaf(da[3], fmaf(dw[j], static_cast<float>(dot[3][j]), mw[j] * sa[3]), acc[3][j]);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            acc[0][j] = fmaf(da[0] * dw[j], static_cast<float>(dot[0][j]), acc[0][j]);
                            acc[1][j] = fmaf(da[1] * dw[j], static_cast<float>(dot[1][j]), acc[1][j]);
                            acc[2][j] = fmaf(da[2] * dw[j], static_cast<float>(dot[2][j]), acc[2][j]);
                            acc[3][j] = fmaf(da[3] * dw[j], static_cast<float>(dot[3][j]), acc[3][j]);
                        }
                    }
                }
            }
            if (kb + 1 < nkb) __syncthreads();
        }

        if constexpr (GU) {
            // Fused SwiGLU in registers -> float4 ds_write_b128 into reused LDS -> 1-cycle DPP int8 quant to ha.
            __syncthreads();
#pragma unroll
            for (int im = 0; im < 4; ++im) {
                const int m = m_base + im;
                float hv[4];
#pragma unroll
                for (int jf = 0; jf < 4; ++jf) {
                    const float gv = acc[im][jf];
                    const float uv = acc[im][4 + jf];
                    const float hval = (gv / (1.0f + __expf(-gv))) * uv;
                    hv[jf] = isfinite(hval) ? hval : 0.0f;
                }
                *reinterpret_cast<float4*>(&smem.sH[m][w_base0]) = make_float4(hv[0], hv[1], hv[2], hv[3]);
            }
            __syncthreads();

            const int ha_stride = (g.n_ff >> 6) * kAB;
            for (int m = warp; m < row_cnt; m += 8) {
                const float v0 = smem.sH[m][lane];
                const float v1 = smem.sH[m][32 + lane];
                float a0 = fabsf(v0), a1 = fabsf(v1);
                a0 = fmaxf(a0, dpp_xor_f32<16>(a0)); a1 = fmaxf(a1, dpp_xor_f32<16>(a1));
                a0 = fmaxf(a0, dpp_xor_f32<8>(a0));  a1 = fmaxf(a1, dpp_xor_f32<8>(a1));
                a0 = fmaxf(a0, dpp_xor_f32<4>(a0));  a1 = fmaxf(a1, dpp_xor_f32<4>(a1));
                a0 = fmaxf(a0, dpp_xor_f32<2>(a0));  a1 = fmaxf(a1, dpp_xor_f32<2>(a1));
                a0 = fmaxf(a0, dpp_xor_f32<1>(a0));  a1 = fmaxf(a1, dpp_xor_f32<1>(a1));
                const int c0 = (a0 > 0.0f && isfinite(a0)) ? max(-127, min(127, __float2int_rn(v0 * (127.0f / a0)))) : 0;
                const int c1 = (a1 > 0.0f && isfinite(a1)) ? max(-127, min(127, __float2int_rn(v1 * (127.0f / a1)))) : 0;
                uint8_t* dst = ha + static_cast<size_t>(row0 + m) * static_cast<size_t>(ha_stride) +
                               static_cast<size_t>(fb) * kAB;
                dst[lane] = static_cast<uint8_t>(static_cast<int8_t>(c0));
                dst[32 + lane] = static_cast<uint8_t>(static_cast<int8_t>(c1));
                int s0 = c0, s1 = c1;
                s0 += dpp_xor_i32<16>(s0); s1 += dpp_xor_i32<16>(s1);
                s0 += dpp_xor_i32<8>(s0);  s1 += dpp_xor_i32<8>(s1);
                s0 += dpp_xor_i32<4>(s0);  s1 += dpp_xor_i32<4>(s1);
                s0 += dpp_xor_i32<2>(s0);  s1 += dpp_xor_i32<2>(s1);
                s0 += dpp_xor_i32<1>(s0);  s1 += dpp_xor_i32<1>(s1);
                if (lane == 0) {
                    *reinterpret_cast<float4*>(dst + 64) =
                        make_float4(isfinite(a0) ? a0 / 127.0f : 0.0f,
                                    isfinite(a1) ? a1 / 127.0f : 0.0f,
                                    static_cast<float>(s0), static_cast<float>(s1));
                }
            }
        } else {
            // Down projection: coalesced float4 global stores straight from registers to dm.
            const int c_off = fb * 128;
#pragma unroll
            for (int im = 0; im < 4; ++im) {
                const int m = m_base + im;
                if (m < row_cnt) {
                    float* out_row = dm + static_cast<size_t>(row0 + m) * static_cast<size_t>(g.n_embd) + c_off;
                    if ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u) {
                        *reinterpret_cast<float4*>(out_row + w_base0) =
                            make_float4(acc[im][0], acc[im][1], acc[im][2], acc[im][3]);
                        *reinterpret_cast<float4*>(out_row + w_base1) =
                            make_float4(acc[im][4], acc[im][5], acc[im][6], acc[im][7]);
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            out_row[w_base0 + j] = acc[im][j];
                            out_row[w_base1 + j] = acc[im][4 + j];
                        }
                    }
                }
            }
        }
#endif  // STRATA_HIP_PF_WMMA

        __syncthreads();
    }
}

struct DevCap {
    bool done = false;
    bool wave32 = false;
    int sms = 1;
};

std::mutex g_cap_mu;
DevCap g_cap[32];

const DevCap& current_dev_cap() noexcept {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) {
        (void) hipGetLastError();
        dev = 0;
    }
    const int idx = dev & 31;
    std::lock_guard<std::mutex> lk(g_cap_mu);
    DevCap& c = g_cap[idx];
    if (c.done) return c;
    c.done = true;
#if defined(STRATA_HIP_GFX906)
    c.wave32 = false;
    return c;
#else
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
        c.wave32 = (prop.warpSize == 32);
        c.sms = (prop.multiProcessorCount > 0) ? prop.multiProcessorCount : 1;
    } else {
        (void) hipGetLastError();
    }
    return c;
#endif
}

bool kq_prefill_type_ok(int ty) noexcept {
    return ty == 8 || ty == 12 || ty == 13 || ty == 14 || ty == 20 || ty == 23;
}

bool kq_prefill_type_blk256(int ty) noexcept {
    return ty == 12 || ty == 13 || ty == 14 || ty == 23;
}

bool kq_prefill_geom_ok(int n_embd, int n_ff) noexcept {
    return n_embd > 0 && (n_embd % 128) == 0 && n_ff > 0 && (n_ff % 64) == 0;
}

int g_hip_prefill_moe_override = -1;

template <bool GU>
bool launch_by_type(int ty, unsigned grid, hipStream_t s, const Batch& b, const NativeGeom& g, const Tables& tb,
                    const uint8_t* act, const int32_t* src, uint8_t* ha, float* dm) {
    switch (ty) {
        case 8:
            hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_prefill_kq_kernel<8, GU>), dim3(grid), dim3(kThreads), 0, s,
                               b, g, tb, act, src, ha, dm);
            return true;
        case 12:
            hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_prefill_kq_kernel<12, GU>), dim3(grid), dim3(kThreads), 0, s,
                               b, g, tb, act, src, ha, dm);
            return true;
        case 13:
            hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_prefill_kq_kernel<13, GU>), dim3(grid), dim3(kThreads), 0, s,
                               b, g, tb, act, src, ha, dm);
            return true;
        case 14:
            hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_prefill_kq_kernel<14, GU>), dim3(grid), dim3(kThreads), 0, s,
                               b, g, tb, act, src, ha, dm);
            return true;
        case 20:
            hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_prefill_kq_kernel<20, GU>), dim3(grid), dim3(kThreads), 0, s,
                               b, g, tb, act, src, ha, dm);
            return true;
        case 23:
            hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_prefill_kq_kernel<23, GU>), dim3(grid), dim3(kThreads), 0, s,
                               b, g, tb, act, src, ha, dm);
            return true;
        default:
            return false;
    }
}

}  // namespace

void hip_native_prefill_moe_set_enabled(int mode) noexcept {
    g_hip_prefill_moe_override = mode;
}

bool hip_native_prefill_moe_enabled() noexcept {
    if (g_hip_prefill_moe_override >= 0) return g_hip_prefill_moe_override != 0;
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_HIP_NATIVE_PREFILL_MOE");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

bool hip_moe_prefill_kq_gu_supported(int gu_type, int n_embd, int n_ff) noexcept {
    return hip_native_prefill_moe_enabled() && current_dev_cap().wave32 &&
           kq_prefill_geom_ok(n_embd, n_ff) && kq_prefill_type_ok(gu_type) &&
           (!kq_prefill_type_blk256(gu_type) || (n_embd % 256) == 0);
}

bool hip_moe_prefill_kq_d_supported(int d_type, int n_embd, int n_ff) noexcept {
    return hip_native_prefill_moe_enabled() && current_dev_cap().wave32 &&
           kq_prefill_geom_ok(n_embd, n_ff) && kq_prefill_type_ok(d_type) &&
           (!kq_prefill_type_blk256(d_type) || (n_ff % 256) == 0);
}

bool hip_moe_prefill_kq_supported(int gu_type, int d_type, int n_embd, int n_ff) noexcept {
    return hip_moe_prefill_kq_gu_supported(gu_type, n_embd, n_ff) &&
           hip_moe_prefill_kq_d_supported(d_type, n_embd, n_ff);
}

bool hip_moe_prefill_kq(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch,
                        const void* xa, const int32_t* src, void* ha, float* dm, void* stream) {
    if (!hip_moe_prefill_kq_supported(g.gu_type, g.d_type, g.n_embd, g.n_ff)) return false;
    if (b.e1 <= b.e0 || n <= 0) return true;

    const DevCap& cap = current_dev_cap();
    const hipStream_t s = static_cast<hipStream_t>(stream);
    const Tables tb = tables_of(scratch, n_expert);
    const int64_t max_tiles = (n + kBM - 1) / kBM + (b.e1 - b.e0);
    const int64_t cap_blocks = static_cast<int64_t>(cap.sms) * 8;
    const unsigned g_gu = static_cast<unsigned>((std::min)(max_tiles * (g.n_ff / 64), cap_blocks));
    const unsigned g_d = static_cast<unsigned>((std::min)(max_tiles * (g.n_embd / 128), cap_blocks));

    const uint8_t* xa8 = static_cast<const uint8_t*>(xa);
    uint8_t* ha8 = static_cast<uint8_t*>(ha);

    if (!launch_by_type<true>(g.gu_type, (std::max)(1u, g_gu), s, b, g, tb, xa8, src, ha8, nullptr)) return false;
    if (!launch_by_type<false>(g.d_type, (std::max)(1u, g_d), s, b, g, tb, ha8, src, nullptr, dm)) return false;
    return true;
}

}  // namespace strata::kernels
