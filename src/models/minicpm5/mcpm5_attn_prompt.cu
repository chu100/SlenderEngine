// MiniCPM5 Prefill: Clean Causal GQA 16:1 FlashAttention-2 over Q8_0 KV cache.
// Geometry: HD=128, NH=32, NKVH=2 (GQA 16:1), Q8_0 KV (136 B/head = 4x34 B, 272 B/row = 17x16 B).
// Each CTA shares one Q8_0 KV head across 8 GQA query heads x 16 query positions (128 queries per KV tile load,
// 8 warps = 256 threads, 0 register spills on both sm_89 and sm_120).
// Uses standard sm_80+ PTX (mma.sync.aligned.m16n8k16.{f32,f16}, ldmatrix, cp.async.cg 16B + cp.async.ca 8B)
// and magic-bias int8->fp16 Q8_0 unpack, fusing `out * sigmoid(gate)` in the epilogue.

#include "mcpm5_attn_prompt.hpp"
#include "mcpm5_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>

namespace slender::mcpm5gpu {
namespace {

constexpr int kPos = 16;                        // query positions per CTA (1 m16 tile per warp)
constexpr int kHeadGroup = 8;                   // query heads sharing one Q8_0 KV tile per CTA
constexpr int kNumHeadGroups = kQPerKV / kHeadGroup;  // 2 head groups per KV head
constexpr int kWarps = kHeadGroup;              // 8 warps (1 warp per query head)
constexpr int kThreads = kWarps * 32;           // 256 threads
constexpr int kKeys = 32;                       // keys per tile
constexpr int kLd = kHD + 8;                    // 136 halves: bank-conflict-free ldmatrix
constexpr int kStages = 3;                      // 3-stage raw Q8_0 cp.async pipeline
constexpr int kQ8HeadB = kKvHeadBytes;          // 136 B per KV head (8x16B + 1x8B)
constexpr int kQ8RowB = kKvRowBytes;            // 272 B per KV row (17x16B exact)
constexpr int kQ8PadB = 144;                    // 16B-aligned SMEM stride per head (>= 136 + 8)
[[maybe_unused]] constexpr float kLog2e = 1.4426950408889634f;
constexpr float kInvSqrtHd = 0.08838834764831844f;  // 1 / sqrt(128)

static_assert(kQPerKV == 16 && kHD == 128 && kNH == 32 && kNKVH == 2, "MiniCPM5 geometry");
static_assert(kNumHeadGroups == 2 && kThreads == 256 && kKeys == 32, "thread map");
static_assert(kQ8RowB % 16 == 0 && kQ8HeadB == 8 * 16 + 8 && kQ8PadB >= kQ8HeadB + 8 && kQ8PadB % 16 == 0,
              "Q8 KV alignment");

struct KvTile {
    __half k[kKeys][kLd];
    __half v[kKeys][kLd];
};

struct RawQ8Tile {
    alignas(16) uint8_t k[kKeys][kQ8PadB];
    alignas(16) uint8_t v[kKeys][kQ8PadB];
};

struct SmemQ8 {
    RawQ8Tile raw[kStages];
    KvTile kt[2];
};

static_assert(sizeof(SmemQ8) <= 96 * 1024, "SmemQ8 must fit <= 96 KiB for sm_89 and sm_120");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ unsigned smem_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_u32(p)));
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

// Vectorized Q8_0 KV tile load (256 threads = 32 rows x 8 chunks of 16B, plus 64 threads for 8B head/tail).
// Even head (kvh=0) starts at 0 mod 16 -> SMEM [0..135]; odd head (kvh=1) starts at 8 mod 16 -> SMEM [8..143].
__device__ __forceinline__ void load_raw_q8_tile(RawQ8Tile& rt, const uint8_t* kc, const uint8_t* vc,
                                                 int64_t k0, int64_t hi, int odd, int tid) {
    const int src16_base = odd * 8;
    const int dst16_base = odd * 16;
    const int src8_col = odd ? 0 : 128;
    const int dst8_col = odd ? 8 : 128;
    const int j16 = tid >> 3;  // 0..31
    const int p16 = tid & 7;   // 0..7

    if (k0 + kKeys - 1 <= hi) {
        const size_t off16 = static_cast<size_t>(k0 + j16) * kQ8RowB + static_cast<size_t>(src16_base + p16 * 16);
        cp16_ok(&rt.k[j16][dst16_base + p16 * 16], kc + off16);
        cp16_ok(&rt.v[j16][dst16_base + p16 * 16], vc + off16);
        if (tid < 64) {
            const bool isv = (tid >= 32);
            const int j8 = tid & 31;
            const size_t off8 = static_cast<size_t>(k0 + j8) * kQ8RowB + static_cast<size_t>(src8_col);
            cp8_ok(isv ? &rt.v[j8][dst8_col] : &rt.k[j8][dst8_col], (isv ? vc : kc) + off8);
        }
    } else {
        const bool ok16 = (k0 + j16 <= hi);
        const size_t row16 = ok16 ? static_cast<size_t>(k0 + j16) : 0u;
        const size_t off16 = row16 * kQ8RowB + static_cast<size_t>(src16_base + p16 * 16);
        cp16(&rt.k[j16][dst16_base + p16 * 16], kc + off16, ok16);
        cp16(&rt.v[j16][dst16_base + p16 * 16], vc + off16, ok16);
        if (tid < 64) {
            const bool isv = (tid >= 32);
            const int j8 = tid & 31;
            const bool ok8 = (k0 + j8 <= hi);
            const size_t row8 = ok8 ? static_cast<size_t>(k0 + j8) : 0u;
            const size_t off8 = row8 * kQ8RowB + static_cast<size_t>(src8_col);
            cp8(isv ? &rt.v[j8][dst8_col] : &rt.k[j8][dst8_col], (isv ? vc : kc) + off8, ok8);
        }
    }
}

// Fast exact Q8_0 (4 blocks x 34 B) -> FP16 KvTile unpack using magic-bias int8->fp16 trick.
// 512 pieces of 16 elements across 256 threads = exact 2 iterations per thread (1 K piece + 1 V piece).
__device__ __forceinline__ void unpack_raw_q8_tile(const RawQ8Tile& rt, KvTile& sm, int tid, int smem_off) {
    constexpr int kPieces = kKeys * kHD / 16;  // 256
    const __half2 bias = __half2half2(__ushort_as_half(0x6480u));
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const bool isv = (p == 1);
        const int j = tid >> 3;
        const int col = (tid & 7) * 16;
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
            const uint32_t w = (static_cast<uint32_t>(q2[2 * i]) |
                                (static_cast<uint32_t>(q2[2 * i + 1]) << 16)) ^ 0x80808080u;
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
    (void) kPieces;
}

__global__ void __launch_bounds__(kThreads, 1)
mcpm5_attn_prompt_q8_kernel(const float* __restrict__ q,
                            const uint8_t* __restrict__ k_cache,
                            const uint8_t* __restrict__ v_cache,
                            const float* __restrict__ gate,
                            float* __restrict__ out,
                            const int ncols,
                            const int64_t pos0) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemQ8& sm = *reinterpret_cast<SmemQ8*>(smem_raw);

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int w = tid >> 5;       // 0..7 (8 query heads per CTA)
    const int g = lane >> 2;      // 0..7
    const int tq = lane & 3;      // 0..3

    // Reverse pos_blk order so longest causal rows launch first (no tail wave imbalance).
    const int pos_blk = static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);  // 0..1
    const int hg = static_cast<int>(blockIdx.z);   // 0..1
    const int head = kvh * kQPerKV + hg * kHeadGroup + w;

    const int i0 = pos_blk * kPos;
    const int64_t q0 = pos0 + i0;
    const int ia = i0 + g;
    const int ib = ia + 8;
    const bool va = (ia < ncols);
    const bool vb = (ib < ncols);
    const int64_t hi = pos0 + (i0 + kPos < ncols ? i0 + kPos : ncols) - 1;
    if (hi < 0) return;

    const int odd = kvh & 1;
    const int q8_smem_off = odd * 8;
    const uint8_t* kc = k_cache + static_cast<size_t>(kvh) * kQ8HeadB;
    const uint8_t* vc = v_cache + static_cast<size_t>(kvh) * kQ8HeadB;

    // Load Q fragment for this warp's head across 16 query positions [i0..i0+15] into FP16 registers.
    uint32_t qf[kHD / 16][4];
    {
        const float* qa = q + (static_cast<size_t>(va ? ia : 0) * kNH + head) * kHD + 2 * tq;
        const float* qb = q + (static_cast<size_t>(vb ? ib : 0) * kNH + head) * kHD + 2 * tq;
#pragma unroll
        for (int kk = 0; kk < kHD / 16; ++kk) {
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

    float o[kHD / 8][4];
#pragma unroll
    for (int n = 0; n < kHD / 8; ++n) {
        o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    }
    float m_a = -INFINITY, m_b = -INFINITY;
    float l_a = 0.f, l_b = 0.f;
    const float scale2 = kInvSqrtHd * kLog2e;

    const int n_tiles = static_cast<int>(hi / kKeys) + 1;
    const int n_whole = (q0 >= kKeys - 1) ? static_cast<int>((q0 - (kKeys - 1)) / kKeys + 1) : 0;

    // Unified 3-stage cp.async prologue (valid for any n_tiles >= 1).
    load_raw_q8_tile(sm.raw[0], kc, vc, 0, hi, odd, tid);
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    if (n_tiles > 1) {
        load_raw_q8_tile(sm.raw[1], kc, vc, kKeys, hi, odd, tid);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();
    unpack_raw_q8_tile(sm.raw[0], sm.kt[0], tid, q8_smem_off);
    if (n_tiles > 2) {
        load_raw_q8_tile(sm.raw[2], kc, vc, 2 * kKeys, hi, odd, tid);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    int raw_cur = 0;
    int raw_nxt = 1;
    for (int ti = 0; ti < n_tiles; ++ti) {
        if (ti + 1 < n_tiles) {
            const int last_issued = (ti + 2 < n_tiles) ? (ti + 2) : (n_tiles - 1);
            const int rem_after = last_issued - (ti + 1);
            if (rem_after == 1) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        if (ti + 3 < n_tiles) {
            load_raw_q8_tile(sm.raw[raw_cur], kc, vc, static_cast<int64_t>(ti + 3) * kKeys, hi, odd, tid);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        }
        if (ti + 1 < n_tiles) {
            unpack_raw_q8_tile(sm.raw[raw_nxt], sm.kt[(ti + 1) & 1], tid, q8_smem_off);
        }

        const KvTile& kt = sm.kt[ti & 1];
        float s[kKeys / 8][4];
#pragma unroll
        for (int n = 0; n < kKeys / 8; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
        }
#pragma unroll
        for (int kk = 0; kk < kHD / 16; ++kk) {
#pragma unroll
            for (int n = 0; n < kKeys / 8; n += 2) {
                unsigned b0, b1, b2, b3;
                ldsm_x4(b0, b1, b2, b3,
                        &kt.k[n * 8 + (lane & 7) + ((lane >> 4) << 3)][kk * 16 + ((lane >> 3) & 1) * 8]);
                mma16816(s[n], qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], b0, b1);
                mma16816(s[n + 1], qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], b2, b3);
            }
        }

        float ca, cb;
        float ps_a = 0.f, ps_b = 0.f;
        if (ti < n_whole) {
            // Unmasked causal fast path: all 32 keys <= q0.
            float mx_a = m_a, mx_b = m_b;
#pragma unroll
            for (int n = 0; n < kKeys / 8; ++n) {
                s[n][0] *= scale2;
                s[n][1] *= scale2;
                s[n][2] *= scale2;
                s[n][3] *= scale2;
                mx_a = fmaxf(mx_a, fmaxf(s[n][0], s[n][1]));
                mx_b = fmaxf(mx_b, fmaxf(s[n][2], s[n][3]));
            }
            mx_a = quad_max(mx_a);
            mx_b = quad_max(mx_b);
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
            // Causal boundary tile: mask keys > query position.
            const int64_t k0 = static_cast<int64_t>(ti) * kKeys;
            const int64_t pa = q0 + g;
            const int64_t pb = pa + 8;
            float mx_a = m_a, mx_b = m_b;
#pragma unroll
            for (int n = 0; n < kKeys / 8; ++n) {
                const int64_t k_e0 = k0 + n * 8 + 2 * tq;
                const int64_t k_e1 = k_e0 + 1;
                s[n][0] = (k_e0 <= pa) ? (s[n][0] * scale2) : -INFINITY;
                s[n][1] = (k_e1 <= pa) ? (s[n][1] * scale2) : -INFINITY;
                s[n][2] = (k_e0 <= pb) ? (s[n][2] * scale2) : -INFINITY;
                s[n][3] = (k_e1 <= pb) ? (s[n][3] * scale2) : -INFINITY;
                mx_a = fmaxf(mx_a, fmaxf(s[n][0], s[n][1]));
                mx_b = fmaxf(mx_b, fmaxf(s[n][2], s[n][3]));
            }
            mx_a = quad_max(mx_a);
            mx_b = quad_max(mx_b);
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
        for (int n = 0; n < kHD / 8; n += 2) {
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

        raw_cur = raw_nxt;
        raw_nxt = (raw_nxt == 2) ? 0 : (raw_nxt + 1);
    }

    // Epilogue: normalize by l and fuse `out * sigmoid(gate)` when gate != nullptr.
    l_a = quad_sum(l_a);
    l_b = quad_sum(l_b);
    const float inv_a = (l_a > 0.f) ? (1.f / l_a) : 0.f;
    const float inv_b = (l_b > 0.f) ? (1.f / l_b) : 0.f;

    const size_t base_a = (static_cast<size_t>(ia) * kNH + head) * kHD;
    const size_t base_b = (static_cast<size_t>(ib) * kNH + head) * kHD;

    if (gate != nullptr) {
#pragma unroll
        for (int n = 0; n < kHD / 8; ++n) {
            const int col = n * 8 + 2 * tq;
            if (va) {
                const float2 ga = *reinterpret_cast<const float2*>(gate + base_a + col);
                const float s0 = 1.f / (1.f + expf(-ga.x));
                const float s1 = 1.f / (1.f + expf(-ga.y));
                *reinterpret_cast<float2*>(out + base_a + col) =
                    make_float2((o[n][0] * inv_a) * s0, (o[n][1] * inv_a) * s1);
            }
            if (vb) {
                const float2 gb = *reinterpret_cast<const float2*>(gate + base_b + col);
                const float s0 = 1.f / (1.f + expf(-gb.x));
                const float s1 = 1.f / (1.f + expf(-gb.y));
                *reinterpret_cast<float2*>(out + base_b + col) =
                    make_float2((o[n][2] * inv_b) * s0, (o[n][3] * inv_b) * s1);
            }
        }
    } else {
#pragma unroll
        for (int n = 0; n < kHD / 8; ++n) {
            const int col = n * 8 + 2 * tq;
            if (va) {
                *reinterpret_cast<float2*>(out + base_a + col) = make_float2(o[n][0] * inv_a, o[n][1] * inv_a);
            }
            if (vb) {
                *reinterpret_cast<float2*>(out + base_b + col) = make_float2(o[n][2] * inv_b, o[n][3] * inv_b);
            }
        }
    }
}

#else

__global__ void mcpm5_attn_prompt_q8_kernel(const float*, const uint8_t*, const uint8_t*,
                                            const float*, float*, const int, const int64_t) {}

#endif

// ---------------------------------------------------------------------------------------------------------------
// Portable SIMT Causal GQA 16:1 FlashAttention-2 over Q8_0 KV (sm_75 GTX 1650 / non-TC safe, 17 KiB static SMEM)
// 1 CTA = 1 query position x 8 query heads sharing 1 KV head; 8 warps = 256 threads; 0 Tensor Core / cp.async ops.
// ---------------------------------------------------------------------------------------------------------------
constexpr int kSimtKeys = 32;

__device__ __forceinline__ float simt_warp_sum_down(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float simt_warp_sum_xor(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float simt_warp_max_xor(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__global__ void __launch_bounds__(kThreads, 2)
mcpm5_attn_prompt_q8_simt_kernel(const float* __restrict__ q,
                                 const uint8_t* __restrict__ k_cache,
                                 const uint8_t* __restrict__ v_cache,
                                 const float* __restrict__ gate,
                                 float* __restrict__ out,
                                 const int ncols,
                                 const int64_t pos0) {
    const int q_idx = ncols - 1 - static_cast<int>(blockIdx.x);
    if (q_idx < 0 || q_idx >= ncols) return;
    const int kvh = static_cast<int>(blockIdx.y);  // 0..1
    const int hg = static_cast<int>(blockIdx.z);   // 0..1
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..7
    const int lane = tid & 31;  // 0..31
    const int head = kvh * kQPerKV + hg * kHeadGroup + warp;

    const int64_t q_pos = pos0 + static_cast<int64_t>(q_idx);
    if (q_pos < 0) return;

    __shared__ __half sh_k[kSimtKeys][kHD];
    __shared__ __half sh_v[kSimtKeys][kHD];
    __shared__ float sh_s[kWarps][kSimtKeys];

    const size_t q_off = (static_cast<size_t>(q_idx) * kNH + head) * kHD + static_cast<size_t>(lane) * 4u;
    const float4 qv = *reinterpret_cast<const float4*>(q + q_off);

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    const uint8_t* kc = k_cache + static_cast<size_t>(kvh) * kQ8HeadB;
    const uint8_t* vc = v_cache + static_cast<size_t>(kvh) * kQ8HeadB;

    const int j_load = tid >> 3;        // 0..31
    const int col_load = (tid & 7) * 16;  // 0, 16, ..., 112
    const int blk_load = col_load >> 5;   // 0..3
    const int half_off = col_load & 16;   // 0 or 16

    for (int64_t k0 = 0; k0 <= q_pos; k0 += kSimtKeys) {
        const int64_t rem = q_pos + 1 - k0;
        const int nt = (rem < kSimtKeys) ? static_cast<int>(rem) : kSimtKeys;

        if (j_load < nt) {
            const size_t row_off = static_cast<size_t>(k0 + j_load) * kQ8RowB + static_cast<size_t>(blk_load) * 34u;
            // K unpack (16 int8 -> 8 half2)
            {
                const uint8_t* bp = kc + row_off;
                const float sc = __half2float(__ldg(reinterpret_cast<const __half*>(bp)));
                const uint16_t* q2 = reinterpret_cast<const uint16_t*>(bp + 2 + half_off);
                __half2* dst = reinterpret_cast<__half2*>(&sh_k[j_load][col_load]);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint16_t w = __ldg(q2 + i);
                    const float a = static_cast<float>(static_cast<int8_t>(w & 0xFFu)) * sc;
                    const float b = static_cast<float>(static_cast<int8_t>(w >> 8)) * sc;
                    dst[i] = __floats2half2_rn(a, b);
                }
            }
            // V unpack (16 int8 -> 8 half2)
            {
                const uint8_t* bp = vc + row_off;
                const float sc = __half2float(__ldg(reinterpret_cast<const __half*>(bp)));
                const uint16_t* q2 = reinterpret_cast<const uint16_t*>(bp + 2 + half_off);
                __half2* dst = reinterpret_cast<__half2*>(&sh_v[j_load][col_load]);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint16_t w = __ldg(q2 + i);
                    const float a = static_cast<float>(static_cast<int8_t>(w & 0xFFu)) * sc;
                    const float b = static_cast<float>(static_cast<int8_t>(w >> 8)) * sc;
                    dst[i] = __floats2half2_rn(a, b);
                }
            }
        }
        __syncthreads();

        // 1. Q * K scores for this warp's head
        for (int j = 0; j < nt; ++j) {
            const __half2* kp = reinterpret_cast<const __half2*>(&sh_k[j][lane * 4]);
            const float2 k01 = __half22float2(kp[0]);
            const float2 k23 = __half22float2(kp[1]);
            const float dot = simt_warp_sum_down(
                fmaf(qv.x, k01.x, fmaf(qv.y, k01.y, fmaf(qv.z, k23.x, qv.w * k23.y))));
            if (lane == 0) sh_s[warp][j] = dot * kInvSqrtHd;
        }
        __syncwarp();

        // 2. Online softmax over nt <= 32 keys (1 key per lane)
        const float sc = (lane < nt) ? sh_s[warp][lane] : -INFINITY;
        const float mx = fmaxf(m, simt_warp_max_xor(sc));
        const float p = (lane < nt) ? expf(sc - mx) : 0.0f;
        const float ps = simt_warp_sum_xor(p);
        const float corr = (m > -1e29f) ? expf(m - mx) : 0.0f;
        l = l * corr + ps;
        m = mx;
        o0 *= corr;
        o1 *= corr;
        o2 *= corr;
        o3 *= corr;
        sh_s[warp][lane] = p;
        __syncwarp();

        // 3. P * V accumulation
        for (int j = 0; j < nt; ++j) {
            const float pj = sh_s[warp][j];
            const __half2* vp = reinterpret_cast<const __half2*>(&sh_v[j][lane * 4]);
            const float2 v01 = __half22float2(vp[0]);
            const float2 v23 = __half22float2(vp[1]);
            o0 = fmaf(pj, v01.x, o0);
            o1 = fmaf(pj, v01.y, o1);
            o2 = fmaf(pj, v23.x, o2);
            o3 = fmaf(pj, v23.y, o3);
        }
        __syncthreads();
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    o0 *= inv_l;
    o1 *= inv_l;
    o2 *= inv_l;
    o3 *= inv_l;
    if (gate != nullptr) {
        const float4 gv = *reinterpret_cast<const float4*>(gate + q_off);
        o0 *= 1.0f / (1.0f + expf(-gv.x));
        o1 *= 1.0f / (1.0f + expf(-gv.y));
        o2 *= 1.0f / (1.0f + expf(-gv.z));
        o3 *= 1.0f / (1.0f + expf(-gv.w));
    }
    *reinterpret_cast<float4*>(out + q_off) = make_float4(o0, o1, o2, o3);
}

}  // namespace

void mcpm5_attn_prompt_warmup() {
    if (mcpm5_device_has_sm80_tc()) {
        (void) cudaFuncSetAttribute(mcpm5_attn_prompt_q8_kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(sizeof(SmemQ8)));
    } else {
        cudaFuncAttributes attr{};
        (void) cudaFuncGetAttributes(&attr, mcpm5_attn_prompt_q8_simt_kernel);
    }
    (void) cudaGetLastError();
}

void mcpm5_attn_prompt_q8_tc(const float* q, const void* k_cache, const void* v_cache,
                             const float* gate, float* out,
                             int ncols, int64_t pos0, cudaStream_t s) {
    if (ncols <= 0) return;
    if (!mcpm5_device_has_sm80_tc()) {
        const dim3 grid(static_cast<unsigned>(ncols),
                        static_cast<unsigned>(kNKVH),
                        static_cast<unsigned>(kNumHeadGroups));
        mcpm5_attn_prompt_q8_simt_kernel<<<grid, kThreads, 0, s>>>(
            q,
            static_cast<const uint8_t*>(k_cache),
            static_cast<const uint8_t*>(v_cache),
            gate,
            out,
            ncols,
            pos0);
        return;
    }
    static std::atomic<bool> configured[64];
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 &&
        !configured[dev].load(std::memory_order_acquire)) {
        (void) cudaFuncSetAttribute(mcpm5_attn_prompt_q8_kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(sizeof(SmemQ8)));
        configured[dev].store(true, std::memory_order_release);
    }
    const dim3 grid(static_cast<unsigned>((ncols + kPos - 1) / kPos),
                    static_cast<unsigned>(kNKVH),
                    static_cast<unsigned>(kNumHeadGroups));
    mcpm5_attn_prompt_q8_kernel<<<grid, kThreads, sizeof(SmemQ8), s>>>(
        q,
        static_cast<const uint8_t*>(k_cache),
        static_cast<const uint8_t*>(v_cache),
        gate,
        out,
        ncols,
        pos0);
}

}  // namespace slender::mcpm5gpu
