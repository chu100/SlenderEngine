// Stage 1 Prefill: Tensor-Core FlashAttention-2 for Inkling-2-Mini (Full + SWA, KV_MODE_Q8).
// Adapted from Basalt's attn_prompt.cu for SlenderEngine's Q8_0 KV layout (136 B/head = 4x34 B),
// row-major relbias [1025][16], and SWA ring staging (kSwaRing = 1032).
// Uses standard sm_80+ PTX (mma.sync.aligned.m16n8k16.{f32,f16}, ldmatrix, cp.async.cg 16B + cp.async.ca 8B) so it runs
// natively on BOTH Ada (sm_89 RTX 4070 Ti) and Blackwell (sm_120 RTX 5060 Ti).

#include "models/inkling2/ink2_attn_prompt.hpp"
#include "models/inkling2/ink2_kernels.hpp"
#include "slender/core/emulate.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace slender::ink2gpu {
namespace {

constexpr int kPos = 64;                  // query positions per CTA
constexpr int kWarpsPerHead = kPos / 16;  // 4 warps/head (16 positions/warp)
constexpr int kGqa = NHEADS / NKVH;       // 3 query heads per KV head
constexpr int kWarps = kGqa * kWarpsPerHead;  // 12 warps
constexpr int kThreads = kWarps * 32;     // 384 threads
constexpr int kKeys = 32;                 // keys per tile
constexpr int kLd = HD + 8;               // 136 halves: bank-conflict-free ldmatrix
constexpr int kBand = 96;                 // distances spanned by a tile (kPos + kKeys - 1 = 95 <= 96)
constexpr int kBandLd = RELLEN + 8;       // 24 halves
constexpr int kGCols = 48;                // distances per warp (16 + 32 - 1 = 47 <= 48, 6 n8-tiles)
constexpr int kGLd = 56;                  // halves: 28 banks/row -> 0 bank conflicts on __half2 writes, 16B-aligned rows
constexpr int kFarStages = 4;
constexpr int kQ8HeadB = (HD / 32) * 34;  // 136 B per KV head (8x16B + 1x8B)
constexpr int kQ8RowB = NKVH * kQ8HeadB;  // 1088 B per KV row (68x16B exact)
constexpr int kQ8PadB = 144;              // 16B-aligned SMEM stride per head (>= 136 + 8 for odd-head shift)
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kInvSqrtHd = 0.08838834764831844f;  // 1 / sqrt(128)

static_assert(kGqa == 3 && HD == 128 && RELLEN == 16 && RELEXT == 1024, "Inkling-2 geometry");
static_assert(kBand >= kPos + kKeys - 1 && kGCols >= 16 + kKeys - 1 && kGCols % 8 == 0 && kGLd >= kGCols && (kGLd & 1) == 0, "band");
static_assert(kThreads == RELLEN * 24 && kBand == 24 * 4 && kKeys == 32 && kThreads == 384, "thread map");
static_assert(kQ8RowB % 16 == 0 && kQ8HeadB == 8 * 16 + 8 && kQ8PadB >= kQ8HeadB + 8 && kQ8PadB % 16 == 0, "Q8 alignment");

struct KvTile {
    __half k[kKeys][kLd];
    __half v[kKeys][kLd];
};

struct RawQ8Tile {
    alignas(16) uint8_t k[kKeys][kQ8PadB];
    alignas(16) uint8_t v[kKeys][kQ8PadB];
};

union SmemQ8 {
    struct {
        RawQ8Tile raw[kFarStages];
        KvTile kt[2];
    } far_q;
    struct {
        RawQ8Tile raw[2];
        KvTile kt[2];
        __half band[2][kBand][kBandLd];
        __half gx[kWarps][16][kGLd];
    } near_q;
};

static_assert(sizeof(SmemQ8) <= 96 * 1024, "SmemQ8 must fit <= 96 KiB for sm_89 and sm_120");

struct PromptArgs {
    const float* q;
    const float* r;
    const float* sink;
    const float* relbias;   // [RELEXT + 1][RELLEN] row-major, row RELEXT is 0
    const uint8_t* k_cache;
    const uint8_t* v_cache;
    const uint8_t* k_chunk; // nullptr for full attention; contiguous [rows] for SWA
    const uint8_t* v_chunk;
    int64_t pos0;
    int64_t cap;            // kSwaRing for SWA, slot.cap for full
    int window;             // 0 for full, RELEXT (1024) for SWA
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ unsigned smem_u32(const void* p) {
    return (unsigned) __cvta_generic_to_shared(p);
}

__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}

__device__ __forceinline__ void mma16816(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                         unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_f16_acc_k16(unsigned (&d)[2], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp8(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(ok ? 8 : 0));
}

__device__ __forceinline__ void cp8_ok(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
                 :: "r"(smem_u32(dst)), "l"(src));
}

__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(ok ? 16 : 0));
}

__device__ __forceinline__ void cp16_ok(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_u32(dst)), "l"(src));
}

__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}

__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}

__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

template <bool Wrap>
__device__ __forceinline__ size_t q8_fast_slot(uint64_t s0, uint32_t cap32, int j) {
    if (Wrap) {
        uint32_t sl = (uint32_t) s0 + (uint32_t) j;
        if (sl >= cap32) sl -= cap32;
        return (size_t) sl;
    }
    return (size_t) (s0 + (uint64_t) j);
}

template <bool Wrap>
__device__ __forceinline__ void copy_raw_q8_fast(RawQ8Tile& rt, const uint8_t* kc, const uint8_t* vc,
                                                 uint64_t s0, uint32_t cap32, int odd, int tid) {
    const int src16_base = odd * 8;   // 0 (even) or 8 (odd)
    const int dst16_base = odd * 16;  // 0 (even) or 16 (odd)
    const int src8_col = odd ? 0 : 128;
    const int dst8_col = odd ? 8 : 128;

    // Wave 1 (all 12 warps): K[0..31] (warps 0..7) and V[0..15] (warps 8..11), 8x16B coalesced per row.
    {
        const bool isv = (tid >= 256);
        const int j = (tid & 255) >> 3;
        const int p = tid & 7;
        const size_t off = q8_fast_slot<Wrap>(s0, cap32, j) * kQ8RowB + (size_t) (src16_base + p * 16);
        cp16_ok(isv ? &rt.v[j][dst16_base + p * 16] : &rt.k[j][dst16_base + p * 16],
                (isv ? vc : kc) + off);
    }
    // Wave 2 (warps 0..3): V[16..31], 8x16B coalesced per row.
    if (tid < 128) {
        const int j = 16 + (tid >> 3);
        const int p = tid & 7;
        const size_t off = q8_fast_slot<Wrap>(s0, cap32, j) * kQ8RowB + (size_t) (src16_base + p * 16);
        cp16_ok(&rt.v[j][dst16_base + p * 16], vc + off);
    }
    // Wave 3 (warps 4..5): 1x8B head/tail piece (warp 4 = K[0..31], warp 5 = V[0..31]).
    if (tid >= 128 && tid < 192) {
        const int u = tid - 128;
        const bool isv = (u >= 32);
        const int j = u & 31;
        const size_t off = q8_fast_slot<Wrap>(s0, cap32, j) * kQ8RowB + (size_t) src8_col;
        cp8_ok(isv ? &rt.v[j][dst8_col] : &rt.k[j][dst8_col], (isv ? vc : kc) + off);
    }
}

__device__ __forceinline__ const uint8_t* resolve_boundary_row(const PromptArgs& a, bool staged, uint32_t cap32,
                                                               int kvh, int64_t k0, int64_t lo, int64_t hi,
                                                               int j, bool isv, bool& ok_out) {
    const int64_t key = k0 + j;
    const bool ok = (key >= lo && key <= hi);
    ok_out = ok;
    const bool fresh = staged && (key >= a.pos0);
    size_t slot = 0;
    if (ok) {
        if (fresh) slot = (size_t) (key - a.pos0);
        else if (staged) slot = (size_t) ((uint64_t) key % cap32);
        else slot = (size_t) key;
    }
    const uint8_t* base = fresh ? (isv ? a.v_chunk : a.k_chunk) : (isv ? a.v_cache : a.k_cache);
    return base + slot * kQ8RowB + (size_t) kvh * kQ8HeadB;
}

// Vectorized Q8_0 tile load: 8 x cp.async.cg 16B + 1 x cp.async.ca 8B = 136 B per head.
// Each KV row is 1088 B (16B-aligned). Even heads start at 0 mod 16 -> land at SMEM [0..135];
// odd heads start at 8 mod 16 -> land at SMEM [8..143] so all 8x16B chunks are 16B-aligned in BOTH global & SMEM.
__device__ __forceinline__ void load_raw_q8_tile(const PromptArgs& a, RawQ8Tile& rt, int kvh,
                                                 int64_t k0, int64_t lo, int64_t hi, int tid) {
    const int odd = kvh & 1;
    const bool staged = (a.k_chunk != nullptr);
    const bool all_in = (k0 >= lo && k0 + kKeys - 1 <= hi);
    if (all_in && (!staged || k0 + kKeys <= a.pos0 || k0 >= a.pos0)) {
        const bool fresh = staged && (k0 >= a.pos0);
        const uint8_t* kc = (fresh ? a.k_chunk : a.k_cache) + (size_t) kvh * kQ8HeadB;
        const uint8_t* vc = (fresh ? a.v_chunk : a.v_cache) + (size_t) kvh * kQ8HeadB;
        if (!staged || fresh) {
            const uint64_t s0 = (uint64_t) (fresh ? (k0 - a.pos0) : k0);
            copy_raw_q8_fast<false>(rt, kc, vc, s0, 0u, odd, tid);
        } else {
            const uint32_t cap32 = (uint32_t) a.cap;
            const uint32_t s0 = (uint32_t) ((uint64_t) k0 % cap32);
            if (s0 + kKeys <= cap32) {
                copy_raw_q8_fast<false>(rt, kc, vc, (uint64_t) s0, cap32, odd, tid);
            } else {
                copy_raw_q8_fast<true>(rt, kc, vc, (uint64_t) s0, cap32, odd, tid);
            }
        }
        return;
    }

    // Boundary tile (crosses lo, hi, or pos0 chunk boundary)
    const int src16_base = odd * 8;
    const int dst16_base = odd * 16;
    const int src8_col = odd ? 0 : 128;
    const int dst8_col = odd ? 8 : 128;
    const uint32_t cap32 = (uint32_t) a.cap;
    {
        const bool isv = (tid >= 256);
        const int j = (tid & 255) >> 3;
        const int p = tid & 7;
        bool ok = false;
        const uint8_t* row_ptr = resolve_boundary_row(a, staged, cap32, kvh, k0, lo, hi, j, isv, ok);
        cp16(isv ? &rt.v[j][dst16_base + p * 16] : &rt.k[j][dst16_base + p * 16],
             row_ptr + (size_t) (src16_base + p * 16), ok);
    }
    if (tid < 128) {
        const int j = 16 + (tid >> 3);
        const int p = tid & 7;
        bool ok = false;
        const uint8_t* row_ptr = resolve_boundary_row(a, staged, cap32, kvh, k0, lo, hi, j, true, ok);
        cp16(&rt.v[j][dst16_base + p * 16], row_ptr + (size_t) (src16_base + p * 16), ok);
    }
    if (tid >= 128 && tid < 192) {
        const int u = tid - 128;
        const bool isv = (u >= 32);
        const int j = u & 31;
        bool ok = false;
        const uint8_t* row_ptr = resolve_boundary_row(a, staged, cap32, kvh, k0, lo, hi, j, isv, ok);
        cp8(isv ? &rt.v[j][dst8_col] : &rt.k[j][dst8_col], row_ptr + (size_t) src8_col, ok);
    }
}

__device__ __forceinline__ void fill_relbias_band(const float* __restrict__ relbias,
                                                  __half (&dst_band)[kBand][kBandLd],
                                                  int64_t q0, int64_t k_tile, int bb, int bt) {
    if (q0 - k_tile - (kKeys - 1) < RELEXT) {
        const int64_t d0 = q0 - k_tile - (kKeys - 1) + bb;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int64_t d = d0 + u;
            dst_band[bb + u][bt] = __float2half_rn(
                (d >= 0 && d < RELEXT) ? __ldg(relbias + (size_t) d * RELLEN + bt) : 0.f);
        }
    }
}

// Fast exact Q8_0 (4 blocks x 34 B) -> FP16 KvTile unpack using magic-bias int8->fp16 trick.
__device__ __forceinline__ void unpack_raw_q8_tile(const RawQ8Tile& rt, KvTile& sm, int tid, int smem_off) {
    constexpr int kPieces = kKeys * HD / 16;  // 256 (16 elements per piece)
    const __half2 bias = __half2half2(__ushort_as_half(0x6480u));
#pragma unroll
    for (int c = tid; c < 2 * kPieces; c += kThreads) {
        const bool isv = c >= kPieces;
        const int rem = isv ? c - kPieces : c;
        const int j = rem >> 3;
        const int col = (rem & 7) * 16;
        const uint8_t* rptr = (isv ? rt.v[j] : rt.k[j]) + smem_off;
        __half* dst = isv ? &sm.v[j][col] : &sm.k[j][col];

        const int blk = col >> 5;       // 0..3
        const int half_off = col & 16;  // 0 or 16
        const uint8_t* bp = rptr + blk * 34;
        const __half sc = *reinterpret_cast<const __half*>(bp);
        const __half2 s2 = __half2half2(sc);
        const uint16_t* q2 = reinterpret_cast<const uint16_t*>(bp + 2 + half_off);

        uint32_t h[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t w = ((uint32_t) q2[2 * i] | ((uint32_t) q2[2 * i + 1] << 16)) ^ 0x80808080u;
            const uint32_t b0 = __byte_perm(w, 0x64646464u, 0x5140u);
            const uint32_t b1 = __byte_perm(w, 0x64646464u, 0x7362u);
            const __half2 v0 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b0), bias), s2);
            const __half2 v1 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b1), bias), s2);
            h[2 * i + 0] = *reinterpret_cast<const uint32_t*>(&v0);
            h[2 * i + 1] = *reinterpret_cast<const uint32_t*>(&v1);
        }
        *reinterpret_cast<uint4*>(dst) = make_uint4(h[0], h[1], h[2], h[3]);
        *reinterpret_cast<uint4*>(dst + 8) = make_uint4(h[4], h[5], h[6], h[7]);
    }
}

__global__ void __launch_bounds__(kThreads, 1)
attn_prompt_q8_kernel(const PromptArgs a, const int rows, float* __restrict__ out) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemQ8& sm = *reinterpret_cast<SmemQ8*>(smem_raw);
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int g = lane >> 2, tq = lane & 3;
    const int n_pos_blk = (int) gridDim.x;
    const int cta = (int) blockIdx.y * n_pos_blk + (int) blockIdx.x;
    const int64_t kv_span = a.window > 0 ? min(a.pos0 + rows, (int64_t) a.window + rows) : (a.pos0 + rows);
    const int kv_grp = (kv_span <= 16384) ? NKVH : (kv_span <= 49152 ? 2 : 1);
    const int super = cta / (n_pos_blk * kv_grp);
    const int rem_cta = cta - super * (n_pos_blk * kv_grp);
    const int pos_blk = rem_cta / kv_grp;
    const int kvh = super * kv_grp + (rem_cta % kv_grp);
    const int i0 = (n_pos_blk - 1 - pos_blk) * kPos;
    const int64_t q0 = a.pos0 + i0;
    const int head = kvh * kGqa + w / kWarpsPerHead;
    const int jw = (w % kWarpsPerHead) * 16;
    const int64_t pw = q0 + jw;
    const int ia = i0 + jw + g, ib = ia + 8;
    const bool va = ia < rows, vb = ib < rows;
    const int64_t hi = a.pos0 + min(rows, i0 + kPos) - 1;
    const int64_t lo = a.window > 0 ? max((int64_t) 0, q0 - a.window + 1) : 0;
    const int q8_smem_off = (kvh & 1) * 8;

    uint32_t qf[HD / 16][4];
    {
        const float* qa = a.q + ((size_t) (va ? ia : 0) * NHEADS + head) * HD + 2 * tq;
        const float* qb = a.q + ((size_t) (vb ? ib : 0) * NHEADS + head) * HD + 2 * tq;
#pragma unroll
        for (int kk = 0; kk < HD / 16; ++kk) {
            const float2 x0 = *reinterpret_cast<const float2*>(qa + 16 * kk);
            const float2 x1 = *reinterpret_cast<const float2*>(qb + 16 * kk);
            const float2 x2 = *reinterpret_cast<const float2*>(qa + 16 * kk + 8);
            const float2 x3 = *reinterpret_cast<const float2*>(qb + 16 * kk + 8);
            qf[kk][0] = pack_h2(x0.x, x0.y);
            qf[kk][1] = pack_h2(x1.x, x1.y);
            qf[kk][2] = pack_h2(x2.x, x2.y);
            qf[kk][3] = pack_h2(x3.x, x3.y);
        }
    }

    float o[HD / 8][4];
#pragma unroll
    for (int n = 0; n < HD / 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float m_a = -INFINITY, m_b = -INFINITY, l_a = 0.f, l_b = 0.f;
    const float scale2 = kInvSqrtHd * kLog2e;

    // Phase 1 (Full attention only): 4-stage cp.async far fast-path for dist >= RELEXT (relbias == 0, whole == true).
    int64_t k_first = (lo / kKeys) * kKeys;
    if (a.window == 0) {
        const int64_t k_fast_end = q0 - RELEXT - (kKeys - 1);
        const int n_fast = (k_fast_end >= k_first) ? (int) ((k_fast_end - k_first) / kKeys + 1) : 0;
        if (n_fast >= kFarStages) {
#pragma unroll
            for (int s = 0; s < kFarStages - 1; ++s) {
                load_raw_q8_tile(a, sm.far_q.raw[s], kvh, k_first + (int64_t) s * kKeys, lo, hi, tid);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            asm volatile("cp.async.wait_group 2;\n" ::: "memory");
            __syncthreads();
            unpack_raw_q8_tile(sm.far_q.raw[0], sm.far_q.kt[0], tid, q8_smem_off);
            load_raw_q8_tile(a, sm.far_q.raw[3], kvh, k_first + 3 * kKeys, lo, hi, tid);
            asm volatile("cp.async.commit_group;\n" ::: "memory");

            for (int ti = 0; ti < n_fast; ++ti) {
                if (ti + 1 < n_fast) {
                    const int last_issued = min(n_fast - 1, ti + 3);
                    const int rem_after = last_issued - (ti + 1);
                    if (rem_after == 2) asm volatile("cp.async.wait_group 2;\n" ::: "memory");
                    else if (rem_after == 1) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
                    else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                }
                __syncthreads();
                if (ti + 4 < n_fast) {
                    load_raw_q8_tile(a, sm.far_q.raw[ti & 3], kvh, k_first + (int64_t) (ti + 4) * kKeys, lo, hi, tid);
                    asm volatile("cp.async.commit_group;\n" ::: "memory");
                }
                if (ti + 1 < n_fast) {
                    unpack_raw_q8_tile(sm.far_q.raw[(ti + 1) & 3], sm.far_q.kt[(ti + 1) & 1], tid, q8_smem_off);
                }
                const KvTile& kt = sm.far_q.kt[ti & 1];
                float s[kKeys / 8][4];
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
                for (int kk = 0; kk < HD / 16; ++kk) {
#pragma unroll
                    for (int n = 0; n < kKeys / 8; n += 2) {
                        unsigned b0, b1, b2, b3;
                        ldsm_x4(b0, b1, b2, b3, &kt.k[n * 8 + (lane & 7) + ((lane >> 4) << 3)][kk * 16 + ((lane >> 3) & 1) * 8]);
                        mma16816(s[n], qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], b0, b1);
                        mma16816(s[n + 1], qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], b2, b3);
                    }
                }
                float mx_a = m_a, mx_b = m_b;
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n) {
                    s[n][0] *= scale2; s[n][1] *= scale2; s[n][2] *= scale2; s[n][3] *= scale2;
                    mx_a = fmaxf(mx_a, fmaxf(s[n][0], s[n][1]));
                    mx_b = fmaxf(mx_b, fmaxf(s[n][2], s[n][3]));
                }
                mx_a = quad_max(mx_a);
                mx_b = quad_max(mx_b);
                const float ca = exp2f(m_a - mx_a), cb = exp2f(m_b - mx_b);
                m_a = mx_a;
                m_b = mx_b;
                float ps_a = 0.f, ps_b = 0.f;
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n) {
                    s[n][0] = exp2f(s[n][0] - m_a);
                    s[n][1] = exp2f(s[n][1] - m_a);
                    s[n][2] = exp2f(s[n][2] - m_b);
                    s[n][3] = exp2f(s[n][3] - m_b);
                    ps_a += s[n][0] + s[n][1];
                    ps_b += s[n][2] + s[n][3];
                }
                l_a = l_a * ca + ps_a;
                l_b = l_b * cb + ps_b;
                unsigned pf[kKeys / 16][4];
#pragma unroll
                for (int j = 0; j < kKeys / 16; ++j) {
                    pf[j][0] = pack_h2(s[2 * j][0], s[2 * j][1]);
                    pf[j][1] = pack_h2(s[2 * j][2], s[2 * j][3]);
                    pf[j][2] = pack_h2(s[2 * j + 1][0], s[2 * j + 1][1]);
                    pf[j][3] = pack_h2(s[2 * j + 1][2], s[2 * j + 1][3]);
                }
#pragma unroll
                for (int n = 0; n < HD / 8; n += 2) {
                    unsigned pv0[2] = {0u, 0u};
                    unsigned pv1[2] = {0u, 0u};
#pragma unroll
                    for (int j = 0; j < kKeys / 16; ++j) {
                        unsigned b0, b1, b2, b3;
                        ldsm_x4_t(b0, b1, b2, b3, &kt.v[j * 16 + (lane & 15)][n * 8 + (lane >> 4) * 8]);
                        mma_f16_acc_k16(pv0, pf[j][0], pf[j][1], pf[j][2], pf[j][3], b0, b1);
                        mma_f16_acc_k16(pv1, pf[j][0], pf[j][1], pf[j][2], pf[j][3], b2, b3);
                    }
                    const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&pv0[0]));
                    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&pv0[1]));
                    const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&pv1[0]));
                    const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&pv1[1]));
                    o[n][0] = fmaf(o[n][0], ca, f00.x);
                    o[n][1] = fmaf(o[n][1], ca, f00.y);
                    o[n][2] = fmaf(o[n][2], cb, f01.x);
                    o[n][3] = fmaf(o[n][3], cb, f01.y);
                    o[n + 1][0] = fmaf(o[n + 1][0], ca, f10.x);
                    o[n + 1][1] = fmaf(o[n + 1][1], ca, f10.y);
                    o[n + 1][2] = fmaf(o[n + 1][2], cb, f11.x);
                    o[n + 1][3] = fmaf(o[n + 1][3], cb, f11.y);
                }
            }
            asm volatile("cp.async.wait_all;\n" ::: "memory");
            __syncthreads();
            k_first += (int64_t) n_fast * kKeys;
        }
    }

    // Phase 2: Near tiles (dist < RELEXT) & SWA tiles with Tensor-Core R x band relative bias.
    uint32_t rf[4];
    {
        const float* ra = a.r + ((size_t) (va ? ia : 0) * NHEADS + head) * RELLEN + 2 * tq;
        const float* rb = a.r + ((size_t) (vb ? ib : 0) * NHEADS + head) * RELLEN + 2 * tq;
        rf[0] = pack_h2(ra[0], ra[1]);
        rf[1] = pack_h2(rb[0], rb[1]);
        rf[2] = pack_h2(ra[8], ra[9]);
        rf[3] = pack_h2(rb[8], rb[9]);
    }
    // Coalesced row-major relbias[d][bt] load: bt = tid & 15 (0..15), bb = (tid >> 4) * 4 (0..92).
    const int bt = tid & 15;
    const int bb = (tid >> 4) * 4;
    __half (*gx)[kGLd] = sm.near_q.gx[w];

    // Double-buffered Phase 2 pipeline: 1 __syncthreads() per 32-key tile.
    // Prologue primes raw[0] -> kt[0] + band[0] and kicks off raw[1] in background.
    if (k_first <= hi) {
        const bool has_t1 = (k_first + kKeys <= hi);
        load_raw_q8_tile(a, sm.near_q.raw[0], kvh, k_first, lo, hi, tid);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        if (has_t1) {
            load_raw_q8_tile(a, sm.near_q.raw[1], kvh, k_first + kKeys, lo, hi, tid);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        }
        fill_relbias_band(a.relbias, sm.near_q.band[0], q0, k_first, bb, bt);
        if (has_t1) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        unpack_raw_q8_tile(sm.near_q.raw[0], sm.near_q.kt[0], tid, q8_smem_off);
    }

    int cur = 0;
    for (int64_t k0 = k_first; k0 <= hi; k0 += kKeys) {
        const bool has_next = (k0 + kKeys <= hi);
        const bool has_next2 = (k0 + 2 * kKeys <= hi);
        if (has_next) {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();
        if (has_next2) {
            load_raw_q8_tile(a, sm.near_q.raw[cur], kvh, k0 + 2 * kKeys, lo, hi, tid);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        }
        if (has_next) {
            unpack_raw_q8_tile(sm.near_q.raw[cur ^ 1], sm.near_q.kt[cur ^ 1], tid, q8_smem_off);
            fill_relbias_band(a.relbias, sm.near_q.band[cur ^ 1], q0, k0 + kKeys, bb, bt);
        }
        const KvTile& kt = sm.near_q.kt[cur];
        const __half (*cur_band)[kBandLd] = sm.near_q.band[cur];

        const int64_t p_first = pw, p_last = pw + 15;
        const bool active = !(k0 > p_last || (a.window > 0 && k0 + kKeys - 1 <= p_first - a.window));
        if (active) {
            const bool whole = (k0 + kKeys - 1 <= p_first) && (a.window <= 0 || k0 > p_last - a.window);
            float s[kKeys / 8][4];
#pragma unroll
            for (int n = 0; n < kKeys / 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
            for (int kk = 0; kk < HD / 16; ++kk) {
#pragma unroll
                for (int n = 0; n < kKeys / 8; n += 2) {
                    unsigned b0, b1, b2, b3;
                    ldsm_x4(b0, b1, b2, b3, &kt.k[n * 8 + (lane & 7) + ((lane >> 4) << 3)][kk * 16 + ((lane >> 3) & 1) * 8]);
                    mma16816(s[n], qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], b0, b1);
                    mma16816(s[n + 1], qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], b2, b3);
                }
            }
            if (p_first - (k0 + kKeys - 1) < RELEXT) {
                float ga[kGCols / 8][4];
#pragma unroll
                for (int nt = 0; nt < kGCols / 8; ++nt) {
                    ga[nt][0] = ga[nt][1] = ga[nt][2] = ga[nt][3] = 0.f;
                    unsigned b0, b1;
                    ldsm_x2(b0, b1, &cur_band[jw + nt * 8 + (lane & 7)][((lane >> 3) & 1) * 8]);
                    mma16816(ga[nt], rf[0], rf[1], rf[2], rf[3], b0, b1);
                }
#pragma unroll
                for (int nt = 0; nt < kGCols / 8; ++nt) {
                    *reinterpret_cast<__half2*>(&gx[g][nt * 8 + 2 * tq]) = __floats2half2_rn(ga[nt][0], ga[nt][1]);
                    *reinterpret_cast<__half2*>(&gx[g + 8][nt * 8 + 2 * tq]) = __floats2half2_rn(ga[nt][2], ga[nt][3]);
                }
                __syncwarp();
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int j = g + (e >> 1) * 8;
                        const int kk = n * 8 + 2 * tq + (e & 1);
                        s[n][e] = fmaf(s[n][e], scale2, __half2float(gx[j][j - kk + kKeys - 1]) * kLog2e);
                    }
                }
                __syncwarp();
            } else {
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) s[n][e] *= scale2;
                }
            }
            if (!whole) {
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int64_t key = k0 + n * 8 + 2 * tq + (e & 1);
                        const int64_t p = pw + g + (e >> 1) * 8;
                        if (key > p || (a.window > 0 && key <= p - a.window)) s[n][e] = -INFINITY;
                    }
                }
            }
            float mx_a = m_a, mx_b = m_b;
#pragma unroll
            for (int n = 0; n < kKeys / 8; ++n) {
                mx_a = fmaxf(mx_a, fmaxf(s[n][0], s[n][1]));
                mx_b = fmaxf(mx_b, fmaxf(s[n][2], s[n][3]));
            }
            mx_a = quad_max(mx_a);
            mx_b = quad_max(mx_b);
            float ca, cb, ps_a = 0.f, ps_b = 0.f;
            if (whole) {
                ca = exp2f(m_a - mx_a);
                cb = exp2f(m_b - mx_b);
                m_a = mx_a;
                m_b = mx_b;
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n) {
                    s[n][0] = exp2f(s[n][0] - m_a);
                    s[n][1] = exp2f(s[n][1] - m_a);
                    s[n][2] = exp2f(s[n][2] - m_b);
                    s[n][3] = exp2f(s[n][3] - m_b);
                    ps_a += s[n][0] + s[n][1];
                    ps_b += s[n][2] + s[n][3];
                }
            } else {
                ca = (mx_a == -INFINITY) ? 1.f : exp2f(m_a - mx_a);
                cb = (mx_b == -INFINITY) ? 1.f : exp2f(m_b - mx_b);
                m_a = mx_a;
                m_b = mx_b;
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n) {
                    s[n][0] = (s[n][0] == -INFINITY) ? 0.f : exp2f(s[n][0] - m_a);
                    s[n][1] = (s[n][1] == -INFINITY) ? 0.f : exp2f(s[n][1] - m_a);
                    s[n][2] = (s[n][2] == -INFINITY) ? 0.f : exp2f(s[n][2] - m_b);
                    s[n][3] = (s[n][3] == -INFINITY) ? 0.f : exp2f(s[n][3] - m_b);
                    ps_a += s[n][0] + s[n][1];
                    ps_b += s[n][2] + s[n][3];
                }
            }
            l_a = l_a * ca + ps_a;
            l_b = l_b * cb + ps_b;
            unsigned pf[kKeys / 16][4];
#pragma unroll
            for (int j = 0; j < kKeys / 16; ++j) {
                pf[j][0] = pack_h2(s[2 * j][0], s[2 * j][1]);
                pf[j][1] = pack_h2(s[2 * j][2], s[2 * j][3]);
                pf[j][2] = pack_h2(s[2 * j + 1][0], s[2 * j + 1][1]);
                pf[j][3] = pack_h2(s[2 * j + 1][2], s[2 * j + 1][3]);
            }
#pragma unroll
            for (int n = 0; n < HD / 8; n += 2) {
                unsigned pv0[2] = {0u, 0u};
                unsigned pv1[2] = {0u, 0u};
#pragma unroll
                for (int j = 0; j < kKeys / 16; ++j) {
                    unsigned b0, b1, b2, b3;
                    ldsm_x4_t(b0, b1, b2, b3, &kt.v[j * 16 + (lane & 15)][n * 8 + (lane >> 4) * 8]);
                    mma_f16_acc_k16(pv0, pf[j][0], pf[j][1], pf[j][2], pf[j][3], b0, b1);
                    mma_f16_acc_k16(pv1, pf[j][0], pf[j][1], pf[j][2], pf[j][3], b2, b3);
                }
                const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&pv0[0]));
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&pv0[1]));
                const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&pv1[0]));
                const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&pv1[1]));
                o[n][0] = fmaf(o[n][0], ca, f00.x);
                o[n][1] = fmaf(o[n][1], ca, f00.y);
                o[n][2] = fmaf(o[n][2], cb, f01.x);
                o[n][3] = fmaf(o[n][3], cb, f01.y);
                o[n + 1][0] = fmaf(o[n + 1][0], ca, f10.x);
                o[n + 1][1] = fmaf(o[n + 1][1], ca, f10.y);
                o[n + 1][2] = fmaf(o[n + 1][2], cb, f11.x);
                o[n + 1][3] = fmaf(o[n + 1][3], cb, f11.y);
            }
        }
        cur ^= 1;
    }

    // Epilogue: fold virtual sink (exact match to SlenderEngine's score - sink convention with m0=0, l0=1)
    l_a = quad_sum(l_a);
    l_b = quad_sum(l_b);
    const float sa = va ? a.sink[(size_t) ia * NHEADS + head] * kLog2e : 0.f;
    const float sb = vb ? a.sink[(size_t) ib * NHEADS + head] * kLog2e : 0.f;
    const float ma = fmaxf(m_a, sa), mb = fmaxf(m_b, sb);
    const float fa = exp2f(m_a - ma), fb = exp2f(m_b - mb);
    const float inv_a = fa / (l_a * fa + exp2f(sa - ma));
    const float inv_b = fb / (l_b * fb + exp2f(sb - mb));
#pragma unroll
    for (int n = 0; n < HD / 8; ++n) {
        const int col = n * 8 + 2 * tq;
        if (va) *reinterpret_cast<float2*>(out + ((size_t) ia * NHEADS + head) * HD + col) =
                    make_float2(o[n][0] * inv_a, o[n][1] * inv_a);
        if (vb) *reinterpret_cast<float2*>(out + ((size_t) ib * NHEADS + head) * HD + col) =
                    make_float2(o[n][2] * inv_b, o[n][3] * inv_b);
    }
}

#else

__global__ void attn_prompt_q8_kernel(const PromptArgs, const int, float*) {}

#endif

__global__ void kv_stage_to_ring_q8_kernel(uint8_t* __restrict__ k_ring, uint8_t* __restrict__ v_ring,
                                           const uint8_t* __restrict__ k_chunk, const uint8_t* __restrict__ v_chunk,
                                           int pos0, int src_off, int n_copy, int ring_cap) {
    constexpr int kU4PerRow = kQ8RowB / 16;  // 1088 / 16 = 68 (exact!)
    const int idx = blockIdx.x;
    const int isv = blockIdx.y;
    const int tid = threadIdx.x;
    if (idx >= n_copy || tid >= kU4PerRow) return;
    const int src_row = src_off + idx;
    const int dst_slot = (pos0 + src_row) % ring_cap;
    const uint4* src = reinterpret_cast<const uint4*>((isv ? v_chunk : k_chunk) + (size_t) src_row * kQ8RowB);
    uint4* dst = reinterpret_cast<uint4*>((isv ? v_ring : k_ring) + (size_t) dst_slot * kQ8RowB);
    dst[tid] = src[tid];
}

}  // namespace

bool attn_prompt_tc_available() {
#if defined(SLENDER_USE_HIP)
    return false;   // the tensor-core kernel is NVIDIA assembly (an empty stub here)
#endif
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    const char* no_tc = std::getenv("SLENDER_INK2_NO_TC_PREFILL");
    if (no_tc != nullptr && no_tc[0] != '\0' && std::strcmp(no_tc, "0") != 0) {
        cached = 0;
        return false;
    }
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        slender::cc_major_of(major) >= 8) {
        cached = 1;
    } else {
        cached = 0;
    }
    return cached != 0;
}

void attn_prompt_warmup() {
    cudaFuncAttributes attr{};
    (void) cudaFuncGetAttributes(&attr, kv_stage_to_ring_q8_kernel);
    if (attn_prompt_tc_available()) {
        (void) cudaFuncSetAttribute(attn_prompt_q8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(SmemQ8));
    }
    (void) cudaGetLastError();
}

void attention_prompt_q8_tc(const float* q, const float* r, const float* sink, const float* relbias,
                            const void* k_cache, const void* v_cache, int cache_cap,
                            const void* k_chunk, const void* v_chunk,
                            int pos0, int rows, int window, float* out, void* stream) {
    if (rows <= 0) return;
    static int sized_dev = -1;
    int dev = 0;
    cudaGetDevice(&dev);
    if (sized_dev != dev) {
        cudaFuncSetAttribute(attn_prompt_q8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(SmemQ8));
        sized_dev = dev;
    }
    PromptArgs a{};
    a.q = q;
    a.r = r;
    a.sink = sink;
    a.relbias = relbias;
    a.k_cache = reinterpret_cast<const uint8_t*>(k_cache);
    a.v_cache = reinterpret_cast<const uint8_t*>(v_cache);
    a.k_chunk = reinterpret_cast<const uint8_t*>(k_chunk);
    a.v_chunk = reinterpret_cast<const uint8_t*>(v_chunk);
    a.pos0 = pos0;
    a.cap = cache_cap;
    a.window = window;

    const dim3 grid((unsigned) ((rows + kPos - 1) / kPos), (unsigned) NKVH);
    attn_prompt_q8_kernel<<<grid, kThreads, sizeof(SmemQ8), (cudaStream_t) stream>>>(a, rows, out);
}

void kv_stage_to_ring_q8(void* k_ring, void* v_ring, const void* k_chunk, const void* v_chunk,
                         int pos0, int rows, int ring_cap, void* stream) {
    if (rows <= 0 || ring_cap <= 0) return;
    const int n_copy = (rows < ring_cap) ? rows : ring_cap;
    const int src_off = rows - n_copy;
    kv_stage_to_ring_q8_kernel<<<dim3((unsigned) n_copy, 2u), 128, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<uint8_t*>(k_ring), reinterpret_cast<uint8_t*>(v_ring),
        reinterpret_cast<const uint8_t*>(k_chunk), reinterpret_cast<const uint8_t*>(v_chunk),
        pos0, src_off, n_copy, ring_cap);
}

}  // namespace slender::ink2gpu
