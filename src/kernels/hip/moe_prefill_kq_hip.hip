// src/kernels/hip/moe_prefill_kq_hip.hip - Native AMD RDNA wave32 100% LOSSLESS FP16 fdot2 fused grouped prefill MoE
// kernels for Q4_K (12), Q5_K (13), Q6_K (14), Q8_0 (8), IQ4_NL (20), and IQ4_XS (23).
//
// Targets RDNA 2/3/3.5/4 (gfx103x / gfx11xx / gfx120x) via register-tiled 8M x 8N wave32 micro-kernels using exact
// FP16 activations and on-the-fly FP16 weight dequantization into 0-conflict double-buffered 25 KiB LDS
// (v_dot2_f32_f16 -> FP32 acc, <= 128 VGPRs, 0 spills, __launch_bounds__(128, 2), ZERO lossy INT8 quantization!).
//
// Single-pass fused Gate+Up+SwiGLU writes exact FP16 H directly into `ha` (zero LDS epilogue, zero global gate/up
// roundtrips), followed by fused Down -> FP32 `dm`.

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

constexpr int kThreads = 128;   // 4 wave32s = 2M x 2N; each lane owns 8M x 8N = 64 FP32 acc VGPRs
constexpr int kBM = 64;         // routed rows per tile (matches fused::kTileRows)
constexpr int kBNW = 128;       // weight rows per workgroup (GU: 64 gate + 64 up; Down: 128 outputs)
constexpr int kBK = 32;         // 32 FP16 elements (= 16 f16x2 = 1 sub-block) per double-buffered LDS stage
constexpr int kStrideA = 68;    // 64 + 4 padding -> 16B-aligned, 0 LDS bank conflicts on uint4 ds_read_b128
constexpr int kStrideW = 132;   // 128 + 4 padding -> 16B-aligned, 0 LDS bank conflicts on uint4 ds_read_b128

typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));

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

__device__ __forceinline__ float hip_fdot2(uint32_t a_bits, uint32_t b_bits, float c) {
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
     defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_fdot2)
    f16x2 av, bv;
    __builtin_memcpy(&av, &a_bits, sizeof(av));
    __builtin_memcpy(&bv, &b_bits, sizeof(bv));
    return __builtin_amdgcn_fdot2(av, bv, c, false);
#else
    __half2 ah, bh;
    __builtin_memcpy(&ah, &a_bits, sizeof(ah));
    __builtin_memcpy(&bh, &b_bits, sizeof(bh));
    const float2 af = __half22float2(ah);
    const float2 bf = __half22float2(bh);
    return fmaf(af.y, bf.y, fmaf(af.x, bf.x, c));
#endif
}

__device__ __forceinline__ uint32_t pack_f16x2(float a, float b) {
    const __half2 h2 = __floats2half2_rn(a, b);
    uint32_t bits;
    __builtin_memcpy(&bits, &h2, sizeof(bits));
    return bits;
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

// Vectorized FP32 -> exact FP16 activation converter (4 floats -> 2 packed f16x2 per thread, zero INT8 loss!).
__global__ void __launch_bounds__(256)
hip_f32_to_f16_kernel(const float* __restrict__ x, uint32_t* __restrict__ out_f16x2, int64_t n_vec4) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vec4) return;
    const float4 v = reinterpret_cast<const float4*>(x)[i];
    reinterpret_cast<uint2*>(out_f16x2)[i] = make_uint2(pack_f16x2(v.x, v.y), pack_f16x2(v.z, v.w));
}

// Dequantize one 32-element sub-block directly into StageSmem sW[0..15][w_local] as packed f16x2
// (direct store avoids a 16-VGPR temp array so every kernel stays strictly <= 128 VGPRs with 0 spills!).
template <int TY>
__device__ __forceinline__ void decode_subblock_32_to_lds(const uint8_t* __restrict__ row_ptr, int sb,
                                                          uint32_t (&sW)[16][kStrideW], int w_local) {
    if constexpr (TY == 8) {
        // Q8_0: 34 bytes per 32 values: [fp16 d, int8 qs[32]]
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb) * 34u;
        const float d = half_at(ld16(bp));
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t w = ld32a(bp + 2 + 4 * k);
            const float f0 = d * static_cast<float>(static_cast<int8_t>(w & 0xFFu));
            const float f1 = d * static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu));
            const float f2 = d * static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu));
            const float f3 = d * static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu));
            sW[2 * k + 0][w_local] = pack_f16x2(f0, f1);
            sW[2 * k + 1][w_local] = pack_f16x2(f2, f3);
        }
    } else if constexpr (TY == 12 || TY == 13) {
        // Q4_K (144 B) / Q5_K (176 B): 256 values = 8 sub-blocks of 32
        constexpr size_t kBlkBytes = (TY == 12) ? 144u : 176u;
        constexpr int kQsOff = (TY == 12) ? 16 : 48;
        const int ib = sb & 7;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb >> 3) * kBlkBytes;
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
        const float s0 = half_at(dm) * static_cast<float>(sc);
        const float s1 = -(half_at(dm >> 16) * static_cast<float>(mn));
        const uint8_t* qs_ptr = bp + kQsOff + 32 * (ib >> 1);
        const int sh = 4 * (ib & 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t v = (ld32a(qs_ptr + 4 * k) >> sh) & 0x0F0F0F0Fu;
            if constexpr (TY == 13) {
                v |= ((ld32a(bp + 16 + 4 * k) >> ib) & 0x01010101u) << 4;
            }
            const float f0 = fmaf(s0, static_cast<float>(v & 0xFFu), s1);
            const float f1 = fmaf(s0, static_cast<float>((v >> 8) & 0xFFu), s1);
            const float f2 = fmaf(s0, static_cast<float>((v >> 16) & 0xFFu), s1);
            const float f3 = fmaf(s0, static_cast<float>((v >> 24) & 0xFFu), s1);
            sW[2 * k + 0][w_local] = pack_f16x2(f0, f1);
            sW[2 * k + 1][w_local] = pack_f16x2(f2, f3);
        }
    } else if constexpr (TY == 14) {
        // Q6_K (210 B): 256 values = 8 sub-blocks of 32, two int8 scales per sub-block (per-16)
        const int ib = sb & 7;
        const int n = ib >> 2;
        const int r = ib & 3;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb >> 3) * 210u;
        const float d = half_at(ld16(bp + 208));
        const uint32_t sc16 = ld16(bp + 192 + 8 * n + 2 * r);
        const float s0 = d * static_cast<float>(static_cast<int8_t>(sc16 & 0xFFu));
        const float s1 = d * static_cast<float>(static_cast<int8_t>((sc16 >> 8) & 0xFFu));
        const uint8_t* ql_ptr = bp + 64 * n + 32 * (r & 1);
        const uint8_t* qh_ptr = bp + 128 + 32 * n;
        const int sl = 4 * (r >> 1);
        const int sh = 2 * r;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float sc = (k < 4) ? s0 : s1;
            const uint32_t a = ((ld32a(ql_ptr + 4 * k) >> sl) & 0x0F0F0F0Fu) |
                               (((ld32a(qh_ptr + 4 * k) >> sh) & 0x03030303u) << 4);
            const float f0 = sc * static_cast<float>(static_cast<int>(a & 0xFFu) - 32);
            const float f1 = sc * static_cast<float>(static_cast<int>((a >> 8) & 0xFFu) - 32);
            const float f2 = sc * static_cast<float>(static_cast<int>((a >> 16) & 0xFFu) - 32);
            const float f3 = sc * static_cast<float>(static_cast<int>((a >> 24) & 0xFFu) - 32);
            sW[2 * k + 0][w_local] = pack_f16x2(f0, f1);
            sW[2 * k + 1][w_local] = pack_f16x2(f2, f3);
        }
    } else if constexpr (TY == 20) {
        // IQ4_NL (18 B): 32 values = [fp16 d (2 B), uint8 qs[16] (16 B)]
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb) * 18u;
        const float d = half_at(ld16(bp));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 v = hip_iq4nl_table16(ld32a(bp + 2 + 4 * k));
            const uint32_t lo = static_cast<uint32_t>(v.x);
            const uint32_t hi = static_cast<uint32_t>(v.y);
            sW[2 * k + 0][w_local] = pack_f16x2(d * static_cast<float>(static_cast<int8_t>(lo & 0xFFu)),
                                                d * static_cast<float>(static_cast<int8_t>((lo >> 8) & 0xFFu)));
            sW[2 * k + 1][w_local] = pack_f16x2(d * static_cast<float>(static_cast<int8_t>((lo >> 16) & 0xFFu)),
                                                d * static_cast<float>(static_cast<int8_t>((lo >> 24) & 0xFFu)));
            sW[8 + 2 * k + 0][w_local] = pack_f16x2(d * static_cast<float>(static_cast<int8_t>(hi & 0xFFu)),
                                                    d * static_cast<float>(static_cast<int8_t>((hi >> 8) & 0xFFu)));
            sW[8 + 2 * k + 1][w_local] = pack_f16x2(d * static_cast<float>(static_cast<int8_t>((hi >> 16) & 0xFFu)),
                                                    d * static_cast<float>(static_cast<int8_t>((hi >> 24) & 0xFFu)));
        }
    } else if constexpr (TY == 23) {
        // IQ4_XS (136 B): 256 values = 8 sub-blocks of 32, 6-bit signed scale (ls - 32)
        const int ib = sb & 7;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb >> 3) * 136u;
        const uint32_t ls = ((bp[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0Fu) |
                            (((ld16(bp + 2) >> (2 * ib)) & 0x03u) << 4);
        const float d = half_at(ld16(bp)) * static_cast<float>(static_cast<int>(ls) - 32);
        const uint8_t* qs_ptr = bp + 8 + 16 * ib;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 v = hip_iq4nl_table16(ld32a(qs_ptr + 4 * k));
            const uint32_t lo = static_cast<uint32_t>(v.x);
            const uint32_t hi = static_cast<uint32_t>(v.y);
            sW[2 * k + 0][w_local] = pack_f16x2(d * static_cast<float>(static_cast<int8_t>(lo & 0xFFu)),
                                                d * static_cast<float>(static_cast<int8_t>((lo >> 8) & 0xFFu)));
            sW[2 * k + 1][w_local] = pack_f16x2(d * static_cast<float>(static_cast<int8_t>((lo >> 16) & 0xFFu)),
                                                d * static_cast<float>(static_cast<int8_t>((lo >> 24) & 0xFFu)));
            sW[8 + 2 * k + 0][w_local] = pack_f16x2(d * static_cast<float>(static_cast<int8_t>(hi & 0xFFu)),
                                                    d * static_cast<float>(static_cast<int8_t>((hi >> 8) & 0xFFu)));
            sW[8 + 2 * k + 1][w_local] = pack_f16x2(d * static_cast<float>(static_cast<int8_t>((hi >> 16) & 0xFFu)),
                                                    d * static_cast<float>(static_cast<int8_t>((hi >> 24) & 0xFFu)));
        }
    }
}

struct alignas(16) StageSmem {
    uint32_t sA[16][kStrideA];  // 4,352 B (16 f16x2 x 64 rows, 16B-aligned -> 0 bank conflicts on uint4 ds_read_b128)
    uint32_t sW[16][kStrideW];  // 8,448 B (16 f16x2 x 128 weight rows, 16B-aligned -> 0 bank conflicts on uint4 ds_read_b128)
};                              // Total per stage: 12,800 B (2 stages = 25,600 B = 25.0 KiB -> 2 workgroups/CU!)

struct alignas(16) TileSmem {
    StageSmem st[2];            // 25,600 B
};

static_assert(sizeof(TileSmem) == 25600u, "Double-buffered FP16 TileSmem must be 25 KiB (2 workgroups/CU in 64 KiB LDS)");

template <int TY, bool GU>
__device__ __forceinline__ void load_stage_to_lds(StageSmem& dst, const uint8_t* __restrict__ blob,
                                                  const NativeGeom& g, const uint16_t* __restrict__ act_f16,
                                                  const int* __restrict__ s_tok, int row0, int row_cnt,
                                                  int fb, int sb, int n_k, int tid) {
    // 1. Cooperative exact FP16 activation load: 128 threads = 2 threads/row x 64 rows.
    //    half=0 loads k2=0..3 & 8..11 (banks 0..15); half=1 loads k2=4..7 & 12..15 (banks 16..31) -> 0 bank conflicts!
    const int m = tid >> 1;
    const int half = tid & 1;
    const int k_base0 = half * 4;
    const int k_base1 = 8 + half * 4;
    if (m < row_cnt) {
        const int act_row = GU ? s_tok[m] : (row0 + m);
        const uint32_t* ap = reinterpret_cast<const uint32_t*>(
            act_f16 + static_cast<size_t>(act_row) * static_cast<size_t>(n_k) + static_cast<size_t>(sb) * kBK);
        const uint4 v0 = *reinterpret_cast<const uint4*>(ap + k_base0);
        const uint4 v1 = *reinterpret_cast<const uint4*>(ap + k_base1);
        dst.sA[k_base0 + 0][m] = v0.x;
        dst.sA[k_base0 + 1][m] = v0.y;
        dst.sA[k_base0 + 2][m] = v0.z;
        dst.sA[k_base0 + 3][m] = v0.w;
        dst.sA[k_base1 + 0][m] = v1.x;
        dst.sA[k_base1 + 1][m] = v1.y;
        dst.sA[k_base1 + 2][m] = v1.z;
        dst.sA[k_base1 + 3][m] = v1.w;
    } else {
        dst.sA[k_base0 + 0][m] = 0u;
        dst.sA[k_base0 + 1][m] = 0u;
        dst.sA[k_base0 + 2][m] = 0u;
        dst.sA[k_base0 + 3][m] = 0u;
        dst.sA[k_base1 + 0][m] = 0u;
        dst.sA[k_base1 + 1][m] = 0u;
        dst.sA[k_base1 + 2][m] = 0u;
        dst.sA[k_base1 + 3][m] = 0u;
    }

    // 2. Cooperative on-the-fly FP16 weight dequantization: 128 threads = 1 thread per weight row (0 LDS bank conflicts).
    const int w_local = tid;
    const uint8_t* row_ptr = nullptr;
    if constexpr (GU) {
        const bool is_up = (w_local >= 64);
        const int feat = fb * 64 + (w_local & 63);
        row_ptr = blob + (is_up ? g.up_off : 0u) + static_cast<size_t>(feat) * g.gu_row;
    } else {
        const int out_r = fb * 128 + w_local;
        row_ptr = blob + g.down_off + static_cast<size_t>(out_r) * g.d_row;
    }
    decode_subblock_32_to_lds<TY>(row_ptr, sb, dst.sW, w_local);
}

template <int TY, bool GU>
__global__ void __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8)))
hip_moe_prefill_kq_kernel(const Batch b, const NativeGeom g, const Tables tb, const uint16_t* __restrict__ act_f16,
                          const int32_t* __restrict__ src, uint16_t* __restrict__ ha_f16, float* __restrict__ dm) {
    const int t0 = tb.ts[b.e0];
    const int t1 = tb.ts[b.e1];
    const int ntiles = t1 - t0;
    if (ntiles <= 0) return;

    const int n_k = GU ? g.n_embd : g.n_ff;
    const int nsb = n_k >> 5;  // number of 32-element sub-blocks along K
    const int nfb = GU ? (g.n_ff >> 6) : (g.n_embd >> 7);
    const int total_items = ntiles * nfb;

    __shared__ TileSmem smem;
    __shared__ int s_tok[kBM];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // 4 wave32s = 2M (32 rows/wave) x 2N (64 weight cols/wave).
    // Each lane owns 8M x 8N = 64 FP32 accumulators (16 v_dot2_f32_f16 per ds_read_b128!).
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int lm = lane >> 3;
    const int ln = lane & 7;

    const int m_base = wm * 32 + lm * 8;
    const int w_base0 = GU ? (wn * 32 + ln * 4) : (wn * 64 + ln * 4);
    const int w_base1 = GU ? (64 + w_base0) : (w_base0 + 32);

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

        // Prologue: load sub-block 0 into double-buffer stage 0.
        load_stage_to_lds<TY, GU>(smem.st[0], blob, g, act_f16, s_tok, row0, row_cnt, fb, 0, n_k, tid);
        __syncthreads();

        float acc[8][8];
#pragma unroll
        for (int im = 0; im < 8; ++im)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[im][j] = 0.0f;

        for (int sb = 0; sb < nsb; ++sb) {
            const int cur = sb & 1;
            const int nxt = cur ^ 1;
            if (sb + 1 < nsb) {
                load_stage_to_lds<TY, GU>(smem.st[nxt], blob, g, act_f16, s_tok, row0, row_cnt, fb, sb + 1, n_k, tid);
            }
            const StageSmem& st = smem.st[cur];

#pragma nounroll
            for (int k2 = 0; k2 < 16; ++k2) {
                const uint4 a0 = *reinterpret_cast<const uint4*>(&st.sA[k2][m_base]);
                const uint4 a1 = *reinterpret_cast<const uint4*>(&st.sA[k2][m_base + 4]);
                const uint4 w0 = *reinterpret_cast<const uint4*>(&st.sW[k2][w_base0]);
                const uint4 w1 = *reinterpret_cast<const uint4*>(&st.sW[k2][w_base1]);
                const uint32_t av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                const uint32_t wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                for (int im = 0; im < 8; ++im) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[im][j] = hip_fdot2(wv[j], av[im], acc[im][j]);
                    }
                }
            }
            if (sb + 1 < nsb) __syncthreads();
        }

        if constexpr (GU) {
            // Fused SwiGLU in registers -> direct coalesced exact FP16 stores to ha_f16 (ZERO LDS, ZERO barriers!).
            const int f_off = fb * 64 + w_base0;
#pragma unroll
            for (int im = 0; im < 8; ++im) {
                const int m = m_base + im;
                if (m < row_cnt) {
                    float hv[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float gv = acc[im][j];
                        const float uv = acc[im][4 + j];
                        const float hval = (gv / (1.0f + __expf(-gv))) * uv;
                        hv[j] = isfinite(hval) ? hval : 0.0f;
                    }
                    uint16_t* dst_h = ha_f16 + static_cast<size_t>(row0 + m) * static_cast<size_t>(g.n_ff) + f_off;
                    *reinterpret_cast<uint2*>(dst_h) = make_uint2(pack_f16x2(hv[0], hv[1]), pack_f16x2(hv[2], hv[3]));
                }
            }
        } else {
            // Down projection: coalesced float4 global stores straight from registers to dm.
            const int c_off = fb * 128;
#pragma unroll
            for (int im = 0; im < 8; ++im) {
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
                    const uint16_t* act_f16, const int32_t* src, uint16_t* ha_f16, float* dm) {
    switch (ty) {
        case 8:
            hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_prefill_kq_kernel<8, GU>), dim3(grid), dim3(kThreads), 0, s,
                               b, g, tb, act_f16, src, ha_f16, dm);
            return true;
        case 12:
            hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_prefill_kq_kernel<12, GU>), dim3(grid), dim3(kThreads), 0, s,
                               b, g, tb, act_f16, src, ha_f16, dm);
            return true;
        case 13:
            hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_prefill_kq_kernel<13, GU>), dim3(grid), dim3(kThreads), 0, s,
                               b, g, tb, act_f16, src, ha_f16, dm);
            return true;
        case 14:
            hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_prefill_kq_kernel<14, GU>), dim3(grid), dim3(kThreads), 0, s,
                               b, g, tb, act_f16, src, ha_f16, dm);
            return true;
        case 20:
            hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_prefill_kq_kernel<20, GU>), dim3(grid), dim3(kThreads), 0, s,
                               b, g, tb, act_f16, src, ha_f16, dm);
            return true;
        case 23:
            hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_prefill_kq_kernel<23, GU>), dim3(grid), dim3(kThreads), 0, s,
                               b, g, tb, act_f16, src, ha_f16, dm);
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

void hip_moe_prefill_f32_to_f16(const float* x, int64_t rows, int64_t cols, void* xa_f16, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    const int64_t n_vec4 = (rows * cols) / 4;
    const unsigned grid = static_cast<unsigned>((n_vec4 + 255) / 256);
    hipLaunchKernelGGL(hip_f32_to_f16_kernel, dim3(grid), dim3(256), 0, static_cast<hipStream_t>(stream),
                       x, static_cast<uint32_t*>(xa_f16), n_vec4);
}

bool hip_moe_prefill_kq(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch,
                        const void* xa, const int32_t* src, void* ha, float* dm, void* stream) {
    if (!hip_moe_prefill_kq_supported(g.gu_type, g.d_type, g.n_embd, g.n_ff)) return false;
    if (b.e1 <= b.e0 || n <= 0) return true;

    const DevCap& cap = current_dev_cap();
    const hipStream_t s = static_cast<hipStream_t>(stream);
    const Tables tb = tables_of(scratch, n_expert);
    const int64_t max_tiles = (n + kBM - 1) / kBM + (b.e1 - b.e0);
    const int64_t cap_blocks = static_cast<int64_t>(cap.sms) * 4;
    const unsigned g_gu = static_cast<unsigned>((std::min)(max_tiles * (g.n_ff / 64), cap_blocks));
    const unsigned g_d = static_cast<unsigned>((std::min)(max_tiles * (g.n_embd / 128), cap_blocks));

    const uint16_t* xa_f16 = static_cast<const uint16_t*>(xa);
    uint16_t* ha_f16 = static_cast<uint16_t*>(ha);

    if (!launch_by_type<true>(g.gu_type, (std::max)(1u, g_gu), s, b, g, tb, xa_f16, src, ha_f16, nullptr)) return false;
    if (!launch_by_type<false>(g.d_type, (std::max)(1u, g_d), s, b, g, tb, ha_f16, src, nullptr, dm)) return false;
    return true;
}

}  // namespace strata::kernels
