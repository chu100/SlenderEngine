// The Engine (engine.hpp) for Qwen3.8-Flash-Next: its layers, its embeddings and its expert arena; what both models'
// engines share is engine_common.cu's (engine_parts.hpp).
#include <cstdlib>
#include "engine.hpp"
#include "exl3_pack.hpp"
#include "engine_parts.hpp"
#include "env.hpp"
#include "peer_probe.hpp"
#include "split_lora.hpp"
#include "split_pdl.cuh"
#include "slender/kernels/lora.hpp"
#include "slender/platform/gpu_numa.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#if FNX_HIP
#include "hip/peer.h"
#include "hip/rccl.h"
#elif defined(FNX_CUDA_PEER) && FNX_CUDA_PEER
#include "hip/peer_policy.hpp"
#include "slender/kernels/split_cuda_peer.hpp"
#endif
#if FNX_QWEN4 && defined(FNX_DF2) && FNX_DF2 && !FNX_HIP
#include "slender/kernels/q80_screen.hpp"
#endif
#if !FNX_HIP && !FNX_27B
#define FNX_SPLIT_WHT_RUN_IMPL
#include "split_wht_head.cuh"
#endif
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
#define FNX_PLE_P2P_IMPL
#include "ple_p2p.cuh"
#endif

#include "fnx_ns.hpp"
namespace FNX_SHARED_NS {
struct Q8Twin {
    const char* q8;
    size_t bytes;
    int8_t* tq;
    float* td;
};
std::vector<Q8Twin>& q8_twins();
}  // namespace FNX_SHARED_NS
namespace FNX_NS {

extern int fnx_mtp_live_count();
void stage_copy(CardBuf& b, const std::vector<std::pair<char*, size_t>>& pieces, char* host, size_t total, bool to_host);
void each_card_thread(int n, const std::function<void(int)>& f);
bool qsa_pix2d();
#if !FNX_HIP && FNX_ARCH >= 80
void qsa_decode_fast(const uint16_t* wq, const uint16_t* wk, const float* x, float* y, const float* qn, const float* kn, uint16_t* ring,
                     uint16_t* pooled, const KvPages& g, float* q, float* scores, int* cells, int* n_cells, int max_pools, int ring_n,
                     const int* pos0, int T, float eps, Rope base, int card, void* st);
void qsa_select_lanes_fast(const float* q, const uint16_t* pooled, const KvPages& g, float* scores, int* cells, int* n_cells, int max_pools,
                           const LaneRows& lr, int T, int card, void* st);
#endif

namespace {

inline int eng_kvp_rows(int c) {
    if (qsa_kv_hshard()) return KVP_POS;
    if (qsa_pix2d()) return KVP_POS / 2;
    return kvp_rows(c);
}
inline size_t eng_kvp_rows_halves(int c, KvFmt fmt) {
    if (!qsa_kv_hshard() && !qsa_pix2d()) return kvp_rows_halves(c, fmt);
    const size_t rows = (size_t) eng_kvp_rows(c);
    if (fmt == KV_NVFP4) return rows * KV4_ROW_HALVES;
    if (fmt == KV_Q8) return rows * HD / 2 + rows * HD / KV8_GROUP;
    return rows * HD;
}
inline size_t eng_kvp_slot(int c, KvFmt fmt) { return 2 * eng_kvp_rows_halves(c, fmt) + (size_t) KVP_BLOCKS * 128; }
inline size_t eng_kvp_page(int c, KvFmt fmt, int slots = KVP_SLOTS) { return (size_t) slots * eng_kvp_slot(c, fmt); }
inline size_t eng_kvp_slot(int c) { return eng_kvp_slot(c, kv_fmt()); }
inline size_t eng_kvp_page(int c, int slots = KVP_SLOTS) { return eng_kvp_page(c, kv_fmt(), slots); }

struct EngQ8_1Blk {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(EngQ8_1Blk) == 36, "EngQ8_1Blk must match ggml block_q8_1 (36 B)");

inline void eng_twin_of(const void* y, int n, int8_t*& tq, float*& td) {
    tq = nullptr;
    td = nullptr;
    if (!y) return;
    for (const auto& w : FNX_SHARED_NS::q8_twins()) {
        if ((const char*) y >= w.q8 && (const char*) y < w.q8 + w.bytes) {
            const size_t off = (size_t) ((const char*) y - w.q8);
            const size_t rb = (size_t) (n / 32) * 36;
            if (off % rb) throw std::runtime_error("eng_twin_of: q8_1 pointer between rows");
            const size_t r = off / rb;
            tq = w.tq + r * n;
            td = w.td + r * (n / 32);
            return;
        }
    }
}

#if !FNX_27B && (FNX_NCARD == 2 || FNX_NCARD == 4)
constexpr int ATT_CH_1KV = 16;
constexpr int ATT_OWN_1KV = NQH / NCARD;
constexpr int ATT_QPK_1KV = NQH / NKVH;
static_assert(ATT_OWN_1KV <= 16 && ATT_QPK_1KV <= 16 && HD == 256 && KV8_GROUP == 32,
              "1-KV-head / 2D PIX-pair TP2/TP4 decode attention geometry");

struct AttPart1Kv {
    float m, z;
};

__device__ __forceinline__ size_t kvp_row_1h(const KvPages& g, int r) {
    return (size_t) g.pt[r / g.rows] * g.page + (size_t) (r % g.rows) * HD;
}
__device__ __forceinline__ size_t kvq_row_1h(const KvPages& g, int r) {
    return (size_t) g.pt[r / g.rows] * g.page * 2 + (size_t) (r % g.rows) * HD;
}
__device__ __forceinline__ size_t kvq_scale_1h(const KvPages& g, int r) {
    return (size_t) g.pt[r / g.rows] * g.page + (size_t) g.rows * HD / 2 + (size_t) (r % g.rows) * (HD / KV8_GROUP);
}
__device__ __forceinline__ int kv_owned_2way(int p, int pair_rank) {
    const int b = p >> 2;
    const int blocks = (b + 1 - pair_rank) >> 1;
    return (blocks << 2) + ((b & 1) == pair_rank ? (p & 3) + 1 : 0);
}
__device__ __forceinline__ uint64_t e1kv_l2_evict_policy() {
#if !FNX_HIP && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}
__device__ __forceinline__ uint4 e1kv_ld_evict_v4(const uint4* p, uint64_t pol) {
#if !FNX_HIP && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
#else
    (void) pol;
    return __ldg(p);
#endif
}
__device__ __forceinline__ uint2 e1kv_ld_evict_v2(const uint2* p, uint64_t pol) {
#if !FNX_HIP && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 v;
    asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
#else
    (void) pol;
    return __ldg(p);
#endif
}
__device__ __forceinline__ float e1kv_sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float e1kv_wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float e1kv_wmax(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
#if FNX_NCARD == 4 && !FNX_HIP
__device__ __forceinline__ void e1kv_att_merge(float& m, float& z, float& a, float m2, float z2, float a2) {
    const float mn = fmaxf(m, m2);
    const float w1 = m == -INFINITY ? 0.f : __expf(m - mn);
    const float w2 = m2 == -INFINITY ? 0.f : __expf(m2 - mn);
    z = w1 * z + w2 * z2;
    a = w1 * a + w2 * a2;
    m = mn;
}
#endif
__device__ __forceinline__ void e1kv_store_q8_1(float xi, EngQ8_1Blk* q8_out, int8_t* tq, float* td, int row, int n, int blk_idx, int lane) {
    const float amax = e1kv_wmax(fabsf(xi)), sum = e1kv_wsum(xi);
    const float d = amax * (1.0f / 127.0f);
    const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
    EngQ8_1Blk& y = q8_out[(size_t) row * (n / 32) + blk_idx];
    y.qs[lane] = qv;
    if (lane == 0) y.ds = make_half2(__float2half(d), __float2half(sum));
    if (tq) {
        tq[(size_t) row * n + blk_idx * 32 + lane] = qv;
        if (lane == 0) td[(size_t) row * (n / 32) + blk_idx] = __half2float(__float2half(d));
    }
}
#if FNX_NCARD == 4 && !FNX_HIP
__device__ __forceinline__ void e1kv_peer_st_v4(uint4* p, uint4 v, bool peer) {
#if !FNX_HIP && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if (peer) {
        asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        return;
    }
#else
    (void) peer;
#endif
    *p = v;
}
__device__ __forceinline__ void e1kv_peer_st_f32(float* p, float v, bool peer) {
#if !FNX_HIP && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if (peer) {
        asm volatile("st.relaxed.sys.global.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
        return;
    }
#else
    (void) peer;
#endif
    *(volatile float*) p = v;
}
__device__ __forceinline__ float e1kv_peer_ld_f32(const float* p, bool peer) {
#if !FNX_HIP && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if (peer) {
        float v;
        asm volatile("ld.relaxed.sys.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
        return v;
    }
#else
    (void) peer;
#endif
    return *(const volatile float*) p;
}
__device__ __forceinline__ void e1kv_peer_st_rel_u32(unsigned* p, unsigned v, bool peer) {
#if !FNX_HIP && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if (peer) {
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
        return;
    }
#else
    (void) peer;
#endif
    __threadfence_system();
    *(volatile unsigned*) p = v;
}
__device__ __forceinline__ unsigned e1kv_peer_ld_acq_u32(const unsigned* p, bool peer) {
#if !FNX_HIP && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if (peer) {
        unsigned v;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
        return v;
    }
#else
    (void) peer;
#endif
    return *(const volatile unsigned*) p;
}
#endif

__device__ float e1kv_block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = e1kv_wsum(v);
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    float r = 0.f;
    if (warp == 0) {
        r = lane < nw ? sh[lane] : 0.f;
        r = e1kv_wsum(r);
        if (lane == 0) sh[0] = r;
    }
    __syncthreads();
    return sh[0];
}
__device__ void e1kv_norm_rope(float* x, const float* w, int pos, float eps, const Rope& base, float* sh) {
    const int i = threadIdx.x;
    const float v = x[i];
    const float ms = e1kv_block_sum(v * v, sh) / (float) HD;
    const float y = v * rsqrtf(ms + eps) * w[i];
    __syncthreads();
    x[i] = y;
    __syncthreads();
    if (i < NROT / 2) {
        const float theta = (float) rope_pos(base, pos, i) * rope_unit_freq(base, i, NROT);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        sn *= base.mscale; cs *= base.mscale;
        const float x0 = x[i], x1 = x[i + NROT / 2];
        x[i] = x0 * cs - x1 * sn;
        x[i + NROT / 2] = x0 * sn + x1 * cs;
    }
}

template <bool PIX2D>
__global__ void __launch_bounds__(HD) k_attn_prep_append_1kv(float* qg, float* k, const float* v, const float* qn, const float* kn,
                                                             __half* kc, __half* vc, KvPages g, const int* pos0p, float eps, Rope base, int card) {
    constexpr int NQ_RUN = PIX2D ? ATT_QPK_1KV : ATT_OWN_1KV;
    const int t = blockIdx.y, h = blockIdx.x, i = threadIdx.x, p = *pos0p + t;
    __shared__ float sh[32];
    if (h < NQ_RUN) {
        e1kv_norm_rope(qg + ((size_t) t * NQ_RUN + h) * 2 * HD, qn, p, eps, base, sh);
        return;
    }
    if constexpr (PIX2D) {
        if (((p >> 2) & 1) != (card & 1)) return;
    }
    const int r = PIX2D ? (((p >> 2) >> 1) * 4 + (p & 3)) : p;
    const bool is_k = (h == NQ_RUN);
    float x;
    if (is_k) {
        float* kr = k + (size_t) t * HD;
        e1kv_norm_rope(kr, kn, p, eps, base, sh);
        __syncthreads();
        x = kr[i];
    } else {
        x = v[(size_t) t * HD + i];
    }
    __half* cache = is_k ? kc : vc;
    if (g.q8 == KV_NVFP4) {
        fnx_kv4_store_256(reinterpret_cast<uint8_t*>(cache) + kv4_row_1h(g, r), i, x);
        return;
    }
    if (g.q8 == KV_Q8) {
        const float d = e1kv_wmax(fabsf(x)) / 127.f, id = d != 0.f ? 1.f / d : 0.f;
        reinterpret_cast<int8_t*>(cache)[kvq_row_1h(g, r) + i] = (int8_t) roundf(x * id);
        if ((i & 31) == 0) cache[kvq_scale_1h(g, r) + i / KV8_GROUP] = __float2half_rn(d);
        return;
    }
    cache[kvp_row_1h(g, r) + i] = __float2half_rn(x);
}

// Templatized zero-branch streaming 1-KV-head / 2D PIX-pair decode attention:
// - 16 B uint4 (or coalesced 8 B uint2 for NVFP4) loads with L2::evict_first cache hint
// - Reuses kv_s[16][260] for K then V (eliminating vr[32] register bloat -> <64 regs, 3 CTAs/SM, 0 B spills!)
// - Overlaps raw V load in 2..8 regs with 2-half-D float4 Q@K^T + 16-lane softmax
template <KvFmt FMT, bool PIX2D>
__global__ void __launch_bounds__(HD, 2) k_attn_part_1kv_fast(const float* __restrict__ qg, const __half* __restrict__ kc,
                                                              const __half* __restrict__ vc, KvPages g, float* __restrict__ acc_out,
                                                              AttPart1Kv* __restrict__ mz_out, const int* pos0p,
                                                              const int* __restrict__ cells, const int* __restrict__ n_cells,
                                                              int maxsel, LaneRows lr, int card, int n_splits) {
    constexpr int NQ_L = PIX2D ? ATT_QPK_1KV : ATT_OWN_1KV;
    constexpr int HPW = (NQ_L + 7) / 8;
    const int s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const KvPages gr = row_pages(g, lr, t);
    const int* list = cells && n_cells[t] >= 0 ? cells + (size_t) t * maxsel : nullptr;
    const int p_row = row_pos(lr, pos0p, t);
    const int ctx = list ? n_cells[t] : (PIX2D ? kv_owned_2way(p_row, card & 1) : (p_row + 1));
    const int len = ((ctx + n_splits - 1) / n_splits + ATT_CH_1KV - 1) / ATT_CH_1KV * ATT_CH_1KV;
    const int p0 = s * len, p1 = min(ctx, p0 + len);

    if (p0 >= p1) {
#pragma unroll
        for (int hh = 0; hh < NQ_L; ++hh) {
            const size_t slot = ((size_t) t * NQ_L + hh) * n_splits + s;
            acc_out[slot * HD + tid] = 0.f;
        }
#pragma unroll
        for (int k = 0; k < HPW; ++k) {
            const int hh = warp + k * 8;
            if (hh < NQ_L && lane == 0) mz_out[((size_t) t * NQ_L + hh) * n_splits + s] = AttPart1Kv{-INFINITY, 0.f};
        }
        return;
    }

    __shared__ __align__(16) float q[NQ_L][HD];
    __shared__ __align__(16) float kv_s[ATT_CH_1KV][HD + 4];
    __shared__ float e[NQ_L][ATT_CH_1KV];
    __shared__ float sc_s[NQ_L];
    __shared__ int s_page[ATT_CH_1KV];
    __shared__ int s_rem[ATT_CH_1KV];

    // Load Q heads via float4
    for (int idx = tid; idx < NQ_L * (HD / 4); idx += HD) {
        const int hl = idx / (HD / 4), d4 = idx % (HD / 4);
        *reinterpret_cast<float4*>(&q[hl][d4 * 4]) =
            *reinterpret_cast<const float4*>(qg + ((size_t) t * NQ_L + hl) * 2 * HD + d4 * 4);
    }

    float m[HPW], z[HPW];
#pragma unroll
    for (int k = 0; k < HPW; ++k) { m[k] = -INFINITY; z[k] = 0.f; }
    float acc[NQ_L] = {};
    const uint64_t l2_ef = e1kv_l2_evict_policy();
    const int pp_ld = tid >> 4;   // 0..15
    const int c16 = tid & 15;     // 0..15 (16 dims per thread)
    const int p_id = lane & 15;   // 0..15 (cell in chunk)
    const int d_half = lane >> 4; // 0 or 1 (128 dims half)
    const float inv_sq = rsqrtf((float) HD);

    __syncthreads();
#pragma unroll 1
    for (int c0 = p0; c0 < p1; c0 += ATT_CH_1KV) {
        const int np = min(ATT_CH_1KV, p1 - c0);
        if (tid < ATT_CH_1KV) {
            if (tid < np) {
                const int pos = list ? __ldg(list + c0 + tid) : (c0 + tid);
                s_page[tid] = __ldg(gr.pt + pos / gr.rows);
                s_rem[tid] = pos % gr.rows;
            } else {
                s_page[tid] = -1;
                s_rem[tid] = 0;
            }
        }
        __syncthreads();

        // Prefetch raw V into compact regs while loading + dequantizing K into kv_s
        uint4 v_q0 = make_uint4(0, 0, 0, 0), v_q1 = make_uint4(0, 0, 0, 0);
        float v_sc = 0.f;
        const int pg = s_page[pp_ld];
        const int rm = s_rem[pp_ld];
        float4* k_dst = reinterpret_cast<float4*>(&kv_s[pp_ld][c16 * 16]);
        if constexpr (FMT == KV_Q8) {
            if (pg >= 0) {
                const size_t off_q = (size_t) pg * gr.page * 2 + (size_t) rm * HD + (size_t) c16 * 16;
                const size_t off_s = (size_t) pg * gr.page + (size_t) gr.rows * HD / 2 + (size_t) rm * (HD / KV8_GROUP) + (c16 >> 1);
                const uint4 k_q = e1kv_ld_evict_v4(reinterpret_cast<const uint4*>(reinterpret_cast<const int8_t*>(kc) + off_q), l2_ef);
                const float k_sc = __half2float(__ldg(kc + off_s));
                v_q0 = e1kv_ld_evict_v4(reinterpret_cast<const uint4*>(reinterpret_cast<const int8_t*>(vc) + off_q), l2_ef);
                v_sc = __half2float(__ldg(vc + off_s));
                const int8_t* kb = reinterpret_cast<const int8_t*>(&k_q);
#pragma unroll
                for (int g4 = 0; g4 < 4; ++g4) {
                    k_dst[g4] = make_float4(kb[g4 * 4 + 0] * k_sc, kb[g4 * 4 + 1] * k_sc,
                                            kb[g4 * 4 + 2] * k_sc, kb[g4 * 4 + 3] * k_sc);
                }
            } else {
#pragma unroll
                for (int g4 = 0; g4 < 4; ++g4) k_dst[g4] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        } else if constexpr (FMT == KV_NVFP4) {
            if (pg >= 0) {
                const size_t row_b = (size_t) pg * gr.page * 2 + (size_t) rm * KV4_ROW_BYTES;
                const uint8_t* kp = reinterpret_cast<const uint8_t*>(kc) + row_b;
                const uint8_t* vp = reinterpret_cast<const uint8_t*>(vc) + row_b;
                const uint2 k_u2 = e1kv_ld_evict_v2(reinterpret_cast<const uint2*>(kp + c16 * 8), l2_ef);
                const float k_sc = 0.5f * fnx_ue4m3_to_f32(__ldg(kp + 128 + c16));
                const uint2 v_u2 = e1kv_ld_evict_v2(reinterpret_cast<const uint2*>(vp + c16 * 8), l2_ef);
                v_q0.x = v_u2.x; v_q0.y = v_u2.y;
                v_sc = 0.5f * fnx_ue4m3_to_f32(__ldg(vp + 128 + c16));
                const uint32_t w0 = k_u2.x, w1 = k_u2.y;
                k_dst[0] = make_float4(fnx_e2m1_x2_i8(w0 & 15u) * k_sc, fnx_e2m1_x2_i8((w0 >> 4) & 15u) * k_sc,
                                       fnx_e2m1_x2_i8((w0 >> 8) & 15u) * k_sc, fnx_e2m1_x2_i8((w0 >> 12) & 15u) * k_sc);
                k_dst[1] = make_float4(fnx_e2m1_x2_i8((w0 >> 16) & 15u) * k_sc, fnx_e2m1_x2_i8((w0 >> 20) & 15u) * k_sc,
                                       fnx_e2m1_x2_i8((w0 >> 24) & 15u) * k_sc, fnx_e2m1_x2_i8((w0 >> 28) & 15u) * k_sc);
                k_dst[2] = make_float4(fnx_e2m1_x2_i8(w1 & 15u) * k_sc, fnx_e2m1_x2_i8((w1 >> 4) & 15u) * k_sc,
                                       fnx_e2m1_x2_i8((w1 >> 8) & 15u) * k_sc, fnx_e2m1_x2_i8((w1 >> 12) & 15u) * k_sc);
                k_dst[3] = make_float4(fnx_e2m1_x2_i8((w1 >> 16) & 15u) * k_sc, fnx_e2m1_x2_i8((w1 >> 20) & 15u) * k_sc,
                                       fnx_e2m1_x2_i8((w1 >> 24) & 15u) * k_sc, fnx_e2m1_x2_i8((w1 >> 28) & 15u) * k_sc);
            } else {
#pragma unroll
                for (int g4 = 0; g4 < 4; ++g4) k_dst[g4] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        } else {   // KV_F16
            if (pg >= 0) {
                const size_t off_h = (size_t) pg * gr.page + (size_t) rm * HD + (size_t) c16 * 16;
                const uint4* kp = reinterpret_cast<const uint4*>(kc + off_h);
                const uint4* vp = reinterpret_cast<const uint4*>(vc + off_h);
                const uint4 k0 = e1kv_ld_evict_v4(kp + 0, l2_ef);
                const uint4 k1 = e1kv_ld_evict_v4(kp + 1, l2_ef);
                v_q0 = e1kv_ld_evict_v4(vp + 0, l2_ef);
                v_q1 = e1kv_ld_evict_v4(vp + 1, l2_ef);
                const __half2* kh0 = reinterpret_cast<const __half2*>(&k0);
                const __half2* kh1 = reinterpret_cast<const __half2*>(&k1);
                const float2 a0 = __half22float2(kh0[0]), a1 = __half22float2(kh0[1]);
                const float2 a2 = __half22float2(kh0[2]), a3 = __half22float2(kh0[3]);
                const float2 b0 = __half22float2(kh1[0]), b1 = __half22float2(kh1[1]);
                const float2 b2 = __half22float2(kh1[2]), b3 = __half22float2(kh1[3]);
                k_dst[0] = make_float4(a0.x, a0.y, a1.x, a1.y);
                k_dst[1] = make_float4(a2.x, a2.y, a3.x, a3.y);
                k_dst[2] = make_float4(b0.x, b0.y, b1.x, b1.y);
                k_dst[3] = make_float4(b2.x, b2.y, b3.x, b3.y);
            } else {
#pragma unroll
                for (int g4 = 0; g4 < 4; ++g4) k_dst[g4] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        __syncthreads();

        // Q @ K^T: 2-half-D float4 dot product + 16-lane online softmax
#pragma unroll
        for (int k = 0; k < HPW; ++k) {
            const int hh = warp + k * 8;
            if (hh >= NQ_L) break;
            const float4* qp = reinterpret_cast<const float4*>(&q[hh][d_half * 128]);
            const float4* kp = reinterpret_cast<const float4*>(&kv_s[p_id][d_half * 128]);
            float sacc = 0.f;
#pragma unroll 8
            for (int d4 = 0; d4 < 32; ++d4) {
                const float4 qa = qp[d4], kb = kp[d4];
                sacc = fmaf(qa.x, kb.x, fmaf(qa.y, kb.y, fmaf(qa.z, kb.z, fmaf(qa.w, kb.w, sacc))));
            }
            sacc += __shfl_xor_sync(0xffffffffu, sacc, 16);
            const float sv = p_id < np ? sacc * inv_sq : -INFINITY;
            float mx = sv;
#pragma unroll
            for (int off = 8; off; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 16));
            const float mn = fmaxf(m[k], mx);
            const float w = sv == -INFINITY ? 0.f : __expf(sv - mn);
            const float sc = m[k] == -INFINITY ? 0.f : __expf(m[k] - mn);
            float ps = w;
#pragma unroll
            for (int off = 8; off; off >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, off, 16);
            z[k] = z[k] * sc + ps;
            m[k] = mn;
            if (d_half == 0) e[hh][p_id] = w;
            if (lane == 0) sc_s[hh] = sc;
        }
        __syncthreads();

        // Dequantize prefetched V into kv_s (reusing K's SMEM -> 0 vr[] registers!)
        if constexpr (FMT == KV_Q8) {
            if (pg >= 0) {
                const int8_t* vb = reinterpret_cast<const int8_t*>(&v_q0);
#pragma unroll
                for (int g4 = 0; g4 < 4; ++g4) {
                    k_dst[g4] = make_float4(vb[g4 * 4 + 0] * v_sc, vb[g4 * 4 + 1] * v_sc,
                                            vb[g4 * 4 + 2] * v_sc, vb[g4 * 4 + 3] * v_sc);
                }
            } else {
#pragma unroll
                for (int g4 = 0; g4 < 4; ++g4) k_dst[g4] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        } else if constexpr (FMT == KV_NVFP4) {
            if (pg >= 0) {
                const uint32_t w0 = v_q0.x, w1 = v_q0.y;
                k_dst[0] = make_float4(fnx_e2m1_x2_i8(w0 & 15u) * v_sc, fnx_e2m1_x2_i8((w0 >> 4) & 15u) * v_sc,
                                       fnx_e2m1_x2_i8((w0 >> 8) & 15u) * v_sc, fnx_e2m1_x2_i8((w0 >> 12) & 15u) * v_sc);
                k_dst[1] = make_float4(fnx_e2m1_x2_i8((w0 >> 16) & 15u) * v_sc, fnx_e2m1_x2_i8((w0 >> 20) & 15u) * v_sc,
                                       fnx_e2m1_x2_i8((w0 >> 24) & 15u) * v_sc, fnx_e2m1_x2_i8((w0 >> 28) & 15u) * v_sc);
                k_dst[2] = make_float4(fnx_e2m1_x2_i8(w1 & 15u) * v_sc, fnx_e2m1_x2_i8((w1 >> 4) & 15u) * v_sc,
                                       fnx_e2m1_x2_i8((w1 >> 8) & 15u) * v_sc, fnx_e2m1_x2_i8((w1 >> 12) & 15u) * v_sc);
                k_dst[3] = make_float4(fnx_e2m1_x2_i8((w1 >> 16) & 15u) * v_sc, fnx_e2m1_x2_i8((w1 >> 20) & 15u) * v_sc,
                                       fnx_e2m1_x2_i8((w1 >> 24) & 15u) * v_sc, fnx_e2m1_x2_i8((w1 >> 28) & 15u) * v_sc);
            } else {
#pragma unroll
                for (int g4 = 0; g4 < 4; ++g4) k_dst[g4] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        } else {   // KV_F16
            if (pg >= 0) {
                const __half2* vh0 = reinterpret_cast<const __half2*>(&v_q0);
                const __half2* vh1 = reinterpret_cast<const __half2*>(&v_q1);
                const float2 a0 = __half22float2(vh0[0]), a1 = __half22float2(vh0[1]);
                const float2 a2 = __half22float2(vh0[2]), a3 = __half22float2(vh0[3]);
                const float2 b0 = __half22float2(vh1[0]), b1 = __half22float2(vh1[1]);
                const float2 b2 = __half22float2(vh1[2]), b3 = __half22float2(vh1[3]);
                k_dst[0] = make_float4(a0.x, a0.y, a1.x, a1.y);
                k_dst[1] = make_float4(a2.x, a2.y, a3.x, a3.y);
                k_dst[2] = make_float4(b0.x, b0.y, b1.x, b1.y);
                k_dst[3] = make_float4(b2.x, b2.y, b3.x, b3.y);
            } else {
#pragma unroll
                for (int g4 = 0; g4 < 4; ++g4) k_dst[g4] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        __syncthreads();

#pragma unroll
        for (int hh = 0; hh < NQ_L; ++hh) acc[hh] *= sc_s[hh];
#pragma unroll
        for (int pp = 0; pp < ATT_CH_1KV; ++pp) {
            const float vv = kv_s[pp][tid];
#pragma unroll
            for (int hh = 0; hh < NQ_L; ++hh) acc[hh] = fmaf(e[hh][pp], vv, acc[hh]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int hh = 0; hh < NQ_L; ++hh) {
        const size_t slot = ((size_t) t * NQ_L + hh) * n_splits + s;
        acc_out[slot * HD + tid] = acc[hh];
    }
#pragma unroll
    for (int k = 0; k < HPW; ++k) {
        const int hh = warp + k * 8;
        if (hh < NQ_L && lane == 0) mz_out[((size_t) t * NQ_L + hh) * n_splits + s] = AttPart1Kv{m[k], z[k]};
    }
}

// Fused local split combine + sigmoid gate + optional direct Q8_1 (+ split twin) epilogue (TP2 1KV / TP4 hshard)
__global__ void __launch_bounds__(HD) k_attn_local_gate_1kv_q8(const float* __restrict__ acc_in, const AttPart1Kv* __restrict__ mz_in,
                                                               const float* __restrict__ qg, float* __restrict__ out_f32,
                                                               EngQ8_1Blk* __restrict__ q8_out, int8_t* __restrict__ tq,
                                                               float* __restrict__ td, int n_splits) {
    const int hl = blockIdx.x, t = blockIdx.y, i = threadIdx.x, warp = i >> 5, lane = i & 31;
    const size_t base = ((size_t) t * ATT_OWN_1KV + hl) * n_splits;
    float mx = -INFINITY;
    for (int s = 0; s < n_splits; ++s) mx = fmaxf(mx, mz_in[base + s].m);
    float z = 0.f, acc = 0.f;
    if (mx > -INFINITY) {
        for (int s = 0; s < n_splits; ++s) {
            const AttPart1Kv p = mz_in[base + s];
            if (p.m == -INFINITY) continue;
            const float w = __expf(p.m - mx);
            z = fmaf(w, p.z, z);
            acc = fmaf(w, acc_in[(base + s) * HD + i], acc);
        }
    }
    const float y = (z > 0.f ? (acc / z) : 0.f) * e1kv_sigm(qg[((size_t) t * ATT_OWN_1KV + hl) * 2 * HD + HD + i]);
    if (out_f32) out_f32[((size_t) t * ATT_OWN_1KV + hl) * HD + i] = y;
    if (q8_out) e1kv_store_q8_1(y, q8_out, tq, td, t, ATT_OWN_1KV * HD, hl * (HD / 32) + warp, lane);
}

#if FNX_NCARD == 4 && !FNX_HIP
// Fused TP4 2D PIX-Pair epilogue: local split combine + single-fence coalesced uint4 1-hop PIX-only 2-card merge
// + sigmoid gate + direct Q8_1 (+ split twin) quantization! Zero PXB traffic, 1 system fence per layer, 0 B spills!
__global__ void __launch_bounds__(HD) k_attn_pix2d_merge_q8(void* __restrict__ local_in, void* __restrict__ dst_base,
                                                            unsigned* __restrict__ err_ptr, int g, bool peer_on,
                                                            const float* __restrict__ acc_in,
                                                            const AttPart1Kv* __restrict__ mz_in, const float* __restrict__ qg,
                                                            float* __restrict__ out_f32, EngQ8_1Blk* __restrict__ q8_out,
                                                            int8_t* __restrict__ tq, float* __restrict__ td,
                                                            int n_splits, const unsigned* tagp, int call, int hotspin) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int pair_rank = g & 1;
    const int i = threadIdx.x, warp = i >> 5, lane = i & 31, t = blockIdx.x;
    const int set = (int) (tag & 1u);
    constexpr int W_PAD = (HD + 2 + 3) & ~3;   // 260 floats (16-byte aligned)
    constexpr int VECS_PER_HEAD = HD / 4;      // 64 uint4s per head
    constexpr size_t slot_f = (size_t) 64 * ATT_OWN_1KV * W_PAD;
    constexpr size_t payload_bytes = (size_t) 2 * slot_f * sizeof(float);
    constexpr size_t flag_stride_u32 = 32u;    // 128-byte cacheline per flag
    constexpr size_t flag_bytes = (size_t) 2 * 64 * flag_stride_u32 * sizeof(unsigned);
    constexpr size_t alloc_bytes = (size_t) 2 * (NCARD - 1) * 64 * ATT_OWN_1KV * (HD + 2) * sizeof(unsigned long long);
    static_assert(payload_bytes + flag_bytes <= alloc_bytes, "k_attn_pix2d_merge_q8 fits inside AttRing::in");

    auto payload_ptr = [&](void* base, int hl) -> float* {
        return reinterpret_cast<float*>(base) + (size_t) set * slot_f + ((size_t) t * ATT_OWN_1KV + hl) * W_PAD;
    };
    auto flag_ptr = [&](void* base) -> unsigned* {
        const size_t idx = (size_t) set * 64u + (size_t) t;
        return reinterpret_cast<unsigned*>(reinterpret_cast<char*>(base) + payload_bytes) + idx * flag_stride_u32;
    };

    const int peer_h0 = (pair_rank ^ 1) * ATT_OWN_1KV;
    const int own_h0 = pair_rank * ATT_OWN_1KV;
    __shared__ __align__(16) float s_send[ATT_OWN_1KV][HD];
    __shared__ float s_mz[ATT_OWN_1KV][2];

    // 1. Reduce partner's ATT_OWN_1KV heads and push via coalesced 16-B uint4 stores over 1-hop PIX link
#pragma unroll
    for (int hl = 0; hl < ATT_OWN_1KV; ++hl) {
        const size_t base = ((size_t) t * ATT_QPK_1KV + peer_h0 + hl) * n_splits;
        float mx = -INFINITY;
        for (int s = 0; s < n_splits; ++s) mx = fmaxf(mx, mz_in[base + s].m);
        float z = 0.f, acc = 0.f;
        if (mx > -INFINITY) {
            for (int s = 0; s < n_splits; ++s) {
                const AttPart1Kv p = mz_in[base + s];
                if (p.m == -INFINITY) continue;
                const float w = __expf(p.m - mx);
                z = fmaf(w, p.z, z);
                acc = fmaf(w, acc_in[(base + s) * HD + i], acc);
            }
        }
        s_send[hl][i] = acc;
        if (i == 0) { s_mz[hl][0] = mx; s_mz[hl][1] = z; }
    }
    __syncthreads();

    for (int idx = i; idx < ATT_OWN_1KV * VECS_PER_HEAD; idx += HD) {
        const int hl = idx / VECS_PER_HEAD, v = idx % VECS_PER_HEAD;
        const float* src_p = &s_send[hl][v * 4];
        uint4 u4;
        u4.x = __float_as_uint(src_p[0]); u4.y = __float_as_uint(src_p[1]);
        u4.z = __float_as_uint(src_p[2]); u4.w = __float_as_uint(src_p[3]);
        e1kv_peer_st_v4(reinterpret_cast<uint4*>(payload_ptr(dst_base, hl)) + v, u4, peer_on);
    }
    if (i < ATT_OWN_1KV) {
        float* dst_p = payload_ptr(dst_base, i);
        e1kv_peer_st_f32(dst_p + HD, s_mz[i][0], peer_on);
        e1kv_peer_st_f32(dst_p + HD + 1, s_mz[i][1], peer_on);
    }
    __syncthreads();
    if (i == 0) {
        __threadfence_system();
        e1kv_peer_st_rel_u32(flag_ptr(dst_base), tag, peer_on);
    }

    // 2. Overlap PIX flight time with reducing OWN ATT_OWN_1KV heads into registers!
    float own_m[ATT_OWN_1KV], own_z[ATT_OWN_1KV], own_a[ATT_OWN_1KV];
#pragma unroll
    for (int hl = 0; hl < ATT_OWN_1KV; ++hl) {
        const size_t base = ((size_t) t * ATT_QPK_1KV + own_h0 + hl) * n_splits;
        float mx = -INFINITY;
        for (int s = 0; s < n_splits; ++s) mx = fmaxf(mx, mz_in[base + s].m);
        float z = 0.f, acc = 0.f;
        if (mx > -INFINITY) {
            for (int s = 0; s < n_splits; ++s) {
                const AttPart1Kv p = mz_in[base + s];
                if (p.m == -INFINITY) continue;
                const float w = __expf(p.m - mx);
                z = fmaf(w, p.z, z);
                acc = fmaf(w, acc_in[(base + s) * HD + i], acc);
            }
        }
        own_m[hl] = mx; own_z[hl] = z; own_a[hl] = acc;
    }

    // 3. Wait for PIX partner's single doorbell
    if (i == 0) {
        const long long t0 = clock64();
        int spin = 0;
        while (e1kv_peer_ld_acq_u32(flag_ptr(local_in), peer_on) != tag) {
            if (clock64() - t0 > 4000000000LL) {
                atomicOr(err_ptr, 1u);
                break;
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            if (++spin > hotspin) __nanosleep(32);
#endif
        }
    }
    __syncthreads();

    // 4. Deterministic 2-way merge (pair_rank 0 first, pair_rank 1 second) + gate + fused Q8_1 epilogue
#pragma unroll
    for (int hl = 0; hl < ATT_OWN_1KV; ++hl) {
        const float* lp = payload_ptr(local_in, hl);
        const float pm = e1kv_peer_ld_f32(lp + HD, peer_on);
        const float pz = e1kv_peer_ld_f32(lp + HD + 1, peer_on);
        const float pa = e1kv_peer_ld_f32(lp + i, peer_on);
        float m = own_m[hl], z = own_z[hl], a = own_a[hl];
        if (pair_rank == 0) {
            e1kv_att_merge(m, z, a, pm, pz, pa);
        } else {
            float m0 = pm, z0 = pz, a0 = pa;
            e1kv_att_merge(m0, z0, a0, m, z, a);
            m = m0; z = z0; a = a0;
        }
        const float y = (z > 0.f ? (a / z) : 0.f) * e1kv_sigm(qg[((size_t) t * ATT_QPK_1KV + own_h0 + hl) * 2 * HD + HD + i]);
        if (out_f32) out_f32[((size_t) t * ATT_OWN_1KV + hl) * HD + i] = y;
        if (q8_out) e1kv_store_q8_1(y, q8_out, tq, td, t, ATT_OWN_1KV * HD, hl * (HD / 32) + warp, lane);
    }
}
#endif

inline int choose_1kv_splits(int T) {
    // 36 splits at T<=2 fills all 36 SMs on RTX 5060 Ti; 16 splits at T>=3 keeps >=48 CTAs and compact scratch
    return (T <= 2) ? 36 : 16;
}

template <bool PIX2D>
void launch_attn_part_1kv(const float* qg, const uint16_t* kc16, const uint16_t* vc16, const KvPages& g, const LaneRows& lr,
                          const int* pos0, int T, int card, int n_splits, float* scratch, void* st,
                          const int* cells, const int* n_cells) {
    constexpr int NQ_L = PIX2D ? ATT_QPK_1KV : ATT_OWN_1KV;
    AttPart1Kv* mz = reinterpret_cast<AttPart1Kv*>(scratch + (size_t) T * NQ_L * n_splits * HD);
    cudaStream_t s = (cudaStream_t) st;
    const __half* kc = reinterpret_cast<const __half*>(kc16);
    const __half* vc = reinterpret_cast<const __half*>(vc16);
    if (g.q8 == KV_NVFP4) {
        k_attn_part_1kv_fast<KV_NVFP4, PIX2D><<<dim3(n_splits, T), HD, 0, s>>>(
            qg, kc, vc, g, scratch, mz, pos0, cells, n_cells, qsa_maxsel(), lr, card, n_splits);
    } else if (g.q8 == KV_Q8) {
        k_attn_part_1kv_fast<KV_Q8, PIX2D><<<dim3(n_splits, T), HD, 0, s>>>(
            qg, kc, vc, g, scratch, mz, pos0, cells, n_cells, qsa_maxsel(), lr, card, n_splits);
    } else {
        k_attn_part_1kv_fast<KV_F16, PIX2D><<<dim3(n_splits, T), HD, 0, s>>>(
            qg, kc, vc, g, scratch, mz, pos0, cells, n_cells, qsa_maxsel(), lr, card, n_splits);
    }
}
#endif

void attn_prep_append_1kv(float* qg, float* k, const float* v, const float* q_norm, const float* k_norm, uint16_t* kc, uint16_t* vc,
                          const KvPages& g, int T, const int* pos0, float eps, Rope base, void* st) {
#if !FNX_27B && (FNX_NCARD == 2 || FNX_NCARD == 4)
    k_attn_prep_append_1kv<false><<<dim3(ATT_OWN_1KV + 2, T), HD, 0, (cudaStream_t) st>>>(
        qg, k, v, q_norm, k_norm, reinterpret_cast<__half*>(kc), reinterpret_cast<__half*>(vc), g, pos0, eps, base, 0);
    ck(cudaGetLastError(), "attn_prep_append_1kv");
#else
    (void) qg; (void) k; (void) v; (void) q_norm; (void) k_norm; (void) kc; (void) vc; (void) g; (void) T; (void) pos0; (void) eps; (void) base; (void) st;
    throw std::runtime_error("attn_prep_append_1kv: only valid on NCARD == 2 or 4");
#endif
}

void attn_prep_append_pix2d(float* qg, float* k, const float* v, const float* q_norm, const float* k_norm, uint16_t* kc, uint16_t* vc,
                            const KvPages& g, int card, int T, const int* pos0, float eps, Rope base, void* st) {
#if !FNX_27B && FNX_NCARD == 4 && !FNX_HIP
    k_attn_prep_append_1kv<true><<<dim3(ATT_QPK_1KV + 2, T), HD, 0, (cudaStream_t) st>>>(
        qg, k, v, q_norm, k_norm, reinterpret_cast<__half*>(kc), reinterpret_cast<__half*>(vc), g, pos0, eps, base, card);
    ck(cudaGetLastError(), "attn_prep_append_pix2d");
#else
    (void) qg; (void) k; (void) v; (void) q_norm; (void) k_norm; (void) kc; (void) vc; (void) g; (void) card; (void) T; (void) pos0; (void) eps; (void) base; (void) st;
    throw std::runtime_error("attn_prep_append_pix2d: only valid on CUDA NCARD == 4");
#endif
}

void attn_part_lanes_1kv(const float* qg, const uint16_t* kc16, const uint16_t* vc16, const KvPages& g, const LaneRows& lr, int T,
                         float* scratch, void* st, const int* cells, const int* n_cells) {
#if !FNX_27B && (FNX_NCARD == 2 || FNX_NCARD == 4)
    if (T > attn_rows()) throw std::runtime_error("attn_part_lanes_1kv: more rows than scratch holds");
    if (!lr.pos || !lr.pt) throw std::runtime_error("attn_part_lanes_1kv: no lane rows");
    launch_attn_part_1kv<false>(qg, kc16, vc16, g, lr, nullptr, T, 0, choose_1kv_splits(T), scratch, st, cells, n_cells);
    ck(cudaGetLastError(), "attn_part_lanes_1kv");
#else
    (void) qg; (void) kc16; (void) vc16; (void) g; (void) lr; (void) T; (void) scratch; (void) st; (void) cells; (void) n_cells;
    throw std::runtime_error("attn_part_lanes_1kv: only valid on NCARD == 2 or 4");
#endif
}

void attn_finish_1kv_q8(const float* qg, float* out_f32, void* q8_out, int T, float* scratch, void* st) {
#if !FNX_27B && (FNX_NCARD == 2 || FNX_NCARD == 4)
    const int n_splits = choose_1kv_splits(T);
    AttPart1Kv* mz = reinterpret_cast<AttPart1Kv*>(scratch + (size_t) T * ATT_OWN_1KV * n_splits * HD);
    int8_t* tq = nullptr;
    float* td = nullptr;
    eng_twin_of(q8_out, ATT_OWN_1KV * HD, tq, td);
    k_attn_local_gate_1kv_q8<<<dim3(ATT_OWN_1KV, T), HD, 0, (cudaStream_t) st>>>(
        scratch, mz, qg, out_f32, reinterpret_cast<EngQ8_1Blk*>(q8_out), tq, td, n_splits);
    ck(cudaGetLastError(), "attn_finish_1kv_q8");
#else
    (void) qg; (void) out_f32; (void) q8_out; (void) T; (void) scratch; (void) st;
    throw std::runtime_error("attn_finish_1kv_q8: only valid on NCARD == 2 or 4");
#endif
}

void attn_part_lanes_pix2d(const float* qg, const uint16_t* kc16, const uint16_t* vc16, const KvPages& g, const LaneRows& lr, int T,
                           int card, float* scratch, void* st, const int* cells, const int* n_cells) {
#if !FNX_27B && FNX_NCARD == 4 && !FNX_HIP
    if (T > attn_rows()) throw std::runtime_error("attn_part_lanes_pix2d: more rows than scratch holds");
    if (!lr.pos || !lr.pt) throw std::runtime_error("attn_part_lanes_pix2d: no lane rows");
    launch_attn_part_1kv<true>(qg, kc16, vc16, g, lr, nullptr, T, card, choose_1kv_splits(T), scratch, st, cells, n_cells);
    ck(cudaGetLastError(), "attn_part_lanes_pix2d");
#else
    (void) qg; (void) kc16; (void) vc16; (void) g; (void) lr; (void) T; (void) card; (void) scratch; (void) st; (void) cells; (void) n_cells;
    throw std::runtime_error("attn_part_lanes_pix2d: only valid on CUDA NCARD == 4");
#endif
}

void attn_finish_pix2d_q8(const float* qg, float* out_f32, void* q8_out, const AttRing& ar, const unsigned* tag, int call,
                          int T, float* scratch, void* st) {
#if !FNX_27B && FNX_NCARD == 4 && !FNX_HIP
    const int n_splits = choose_1kv_splits(T);
    AttPart1Kv* mz = reinterpret_cast<AttPart1Kv*>(scratch + (size_t) T * ATT_QPK_1KV * n_splits * HD);
    int8_t* tq = nullptr;
    float* td = nullptr;
    eng_twin_of(q8_out, ATT_OWN_1KV * HD, tq, td);
    static const int hotspin = (int) env_int("FNX_PEER_HOTSPIN", FNX_QWEN4 ? 64 : 4);
    k_attn_pix2d_merge_q8<<<T, HD, 0, (cudaStream_t) st>>>(
        ar.in, ar.peer_in[ar.card ^ 1], ar.err, ar.card, ar.peer,
        scratch, mz, qg, out_f32, reinterpret_cast<EngQ8_1Blk*>(q8_out), tq, td, n_splits, tag, call, hotspin);
    ck(cudaGetLastError(), "attn_finish_pix2d_q8");
#else
    (void) qg; (void) out_f32; (void) q8_out; (void) ar; (void) tag; (void) call; (void) T; (void) scratch; (void) st;
    throw std::runtime_error("attn_finish_pix2d_q8: only valid on CUDA NCARD == 4");
#endif
}

void attn_1kv_q8(const float* qg, const uint16_t* kc16, const uint16_t* vc16, const KvPages& g, float* out_f32, void* q8_out,
                 const int* pos0, int T, float* scratch, void* st, const int* cells, const int* n_cells) {
#if !FNX_27B && (FNX_NCARD == 2 || FNX_NCARD == 4)
    if (T > attn_rows()) throw std::runtime_error("attn_1kv_q8: more rows than scratch holds");
    const int n_splits = choose_1kv_splits(T);
    launch_attn_part_1kv<false>(qg, kc16, vc16, g, LaneRows{}, pos0, T, 0, n_splits, scratch, st, cells, n_cells);
    attn_finish_1kv_q8(qg, out_f32, q8_out, T, scratch, st);
#else
    (void) qg; (void) kc16; (void) vc16; (void) g; (void) out_f32; (void) q8_out; (void) pos0; (void) T; (void) scratch; (void) st; (void) cells; (void) n_cells;
    throw std::runtime_error("attn_1kv_q8: only valid on NCARD == 2 or 4");
#endif
}

void attn_pix2d_q8(const float* qg, const uint16_t* kc16, const uint16_t* vc16, const KvPages& g, float* out_f32, void* q8_out,
                   const AttRing& ar, const unsigned* tag, int call, const int* pos0, int T, float* scratch, void* st,
                   const int* cells, const int* n_cells) {
#if !FNX_27B && FNX_NCARD == 4 && !FNX_HIP
    if (T > attn_rows()) throw std::runtime_error("attn_pix2d_q8: more rows than scratch holds");
    const int n_splits = choose_1kv_splits(T);
    launch_attn_part_1kv<true>(qg, kc16, vc16, g, LaneRows{}, pos0, T, ar.card, n_splits, scratch, st, cells, n_cells);
    attn_finish_pix2d_q8(qg, out_f32, q8_out, ar, tag, call, T, scratch, st);
#else
    (void) qg; (void) kc16; (void) vc16; (void) g; (void) out_f32; (void) q8_out; (void) ar; (void) tag; (void) call; (void) pos0; (void) T; (void) scratch; (void) st; (void) cells; (void) n_cells;
    throw std::runtime_error("attn_pix2d_q8: only valid on CUDA NCARD == 4");
#endif
}

}  // namespace

void attn_1kv(const float* qg, const uint16_t* kc16, const uint16_t* vc16, const KvPages& g, float* out,
              const int* pos0, int T, float* scratch, void* st, const int* cells, const int* n_cells) {
    attn_1kv_q8(qg, kc16, vc16, g, out, nullptr, pos0, T, scratch, st, cells, n_cells);
}

void attn_pix2d(const float* qg, const uint16_t* kc16, const uint16_t* vc16, const KvPages& g, float* out,
                const AttRing& ar, const unsigned* tag, int call, const int* pos0, int T, float* scratch, void* st,
                const int* cells, const int* n_cells) {
    attn_pix2d_q8(qg, kc16, vc16, g, out, nullptr, ar, tag, call, pos0, T, scratch, st, cells, n_cells);
}

struct Engine::VramRecPool {
    static constexpr size_t MAX_CACHED = 4;
    std::mutex mu;
    std::vector<int> devs;
    std::vector<size_t> sizes;
    std::vector<std::vector<void*>> free_slabs;

    bool try_acquire(const std::vector<size_t>& want_sizes, std::vector<void*>& out) {
        std::lock_guard<std::mutex> lk(mu);
        if (free_slabs.empty() || sizes != want_sizes) return false;
        out = std::move(free_slabs.back());
        free_slabs.pop_back();
        return true;
    }

    void release(std::vector<void*>& ptrs, const std::vector<size_t>& sz) {
        if (ptrs.size() != devs.size()) return;
        for (void* p : ptrs)
            if (!p) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (free_slabs.size() < MAX_CACHED && (sizes.empty() || sizes == sz)) {
                sizes = sz;
                free_slabs.push_back(std::move(ptrs));
                ptrs.clear();
                return;
            }
        }
        int prev_dev = -1;
        const bool had_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        for (size_t c = 0; c < ptrs.size(); ++c) {
            if (ptrs[c]) {
                (void) cudaSetDevice(devs[c]);
                (void) cudaFree(ptrs[c]);
                ptrs[c] = nullptr;
            }
        }
        if (had_dev && prev_dev >= 0) (void) cudaSetDevice(prev_dev);
        ptrs.clear();
    }

    ~VramRecPool() {
        int prev_dev = -1;
        const bool had_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        for (auto& slab : free_slabs) {
            for (size_t c = 0; c < slab.size(); ++c) {
                if (slab[c]) {
                    if (c < devs.size()) (void) cudaSetDevice(devs[c]);
                    (void) cudaFree(slab[c]);
                    slab[c] = nullptr;
                }
            }
        }
        free_slabs.clear();
        if (had_dev && prev_dev >= 0) (void) cudaSetDevice(prev_dev);
    }
};

Engine::Engine(Model& m, int max_ctx, int lanes) : m_(m), max_ctx_(max_ctx) {
    // the 27B build's settings: this Flash-Next engine has none of what they set, so one given is a mistake, not a
    // run of the default
    for (const char* k : {"FNX_PF_SKIP", "FNX_PF_SKIP_CONFIRM", "FNX_PF_SCORE_MIB", "FNX_PF_WINDOWS", "FNX_PF_SCORES",
                          "FNX_KV_PAGES", "FNX_KV_RESERVE_MIB"})
        if (env_raw(k)) throw std::runtime_error(std::string(k) + " is the 27B's: Flash-Next has nothing it sets");
    // the rotary's scaling (choose_rope, src/rope.hpp): the model's own YaRN, FNX_ROPE_SCALE / FNX_YARN_ORIG_CTX, or
    // both when they agree; set once here, before any graph capture. Positions past what the rotary covers have angles
    // the model never saw, so a context past that is refused here rather than served
    rope_.base = m_.rope_base;
    long long env_orig = 0;
    if (env_raw("FNX_YARN_ORIG_CTX")) {
        env_orig = env_int("FNX_YARN_ORIG_CTX", 0);
        if (env_orig <= 0 || env_orig > INT32_MAX)
            throw std::runtime_error("FNX_YARN_ORIG_CTX: want a trained context length from 1 to " + std::to_string(INT32_MAX) + ", got " +
                                     std::to_string(env_orig));
    }
    const RopeChoice rc = choose_rope(m_.yarn_factor, m_.yarn_orig, m_.ctx_train, env_raw("FNX_ROPE_SCALE") ? rope_scale() : -1.0, env_orig);
    if (max_ctx > rc.limit)
        throw std::runtime_error("context " + std::to_string(max_ctx) + " is past the " + std::to_string(rc.limit) + " the rotary covers (" +
                                 (rc.S ? "trained " + std::to_string(rc.orig) + " x YaRN " + std::to_string(rc.S)
                                       : "the model's trained length; FNX_ROPE_SCALE=S (--rope-scale S) covers trained x S") +
                                 ")");
    if (rc.S) {
        rope_ = yarn_rope(m_.rope_base, rc.orig, rc.S, NROT);
        std::fprintf(stderr, "slenderengine: rope scaling YaRN x%.4f%s: n_ctx_orig %lld, pairs %.0f..%.0f of %d blended, mscale %.4f\n", rc.S,
                     rc.from_model ? " (the model's own)" : "", rc.orig, rope_.c_low, rope_.c_high, NROT / 2, rope_.mscale);
        if (!rc.from_model && max_ctx <= m_.ctx_train)
            std::fprintf(stderr, "slenderengine: note: context %d is within the trained %d: the scaling changes every position's rotary "
                         "and no length needs it\n", max_ctx, m_.ctx_train);
    }
    attn_i8_set_default(m_.g.iq_experts());   // the int8 prompt attention: on for the IQ3_S-type files, off for the others
    gdn_tc_set_default(!m_.g.iq_experts());   // the tensor-core GDN scan: off for the IQ3_S-type files (NVIDIA builds only compile it in)
    hc1_rows();   // FNX_HC1 checked now, not at the first hc read (inside a graph capture)
    // Dynamic kvp_slots: NL/4 when using DFlash2 (no MTP draft layer attached -> -9.1% KV VRAM/page),
    // NL/4 + 1 when MTP draft layer is loaded (Mtp is always constructed before Engine).
    {
        const bool has_mtp_live = (fnx_mtp_live_count() > 0) ||
                                  (env_raw("FNX_DRAFT") != nullptr && std::strcmp(env_raw("FNX_DRAFT"), "mtp") == 0);
        kvp_slots_ = has_mtp_live ? (NL / 4 + 1) : (NL / 4);
        if (env_raw("FNX_KV_SLOTS")) {
            const long long vs = env_int("FNX_KV_SLOTS", kvp_slots_);
            if (vs == NL / 4 || vs == NL / 4 + 1) kvp_slots_ = (int) vs;
        }
    }
    decouple_lane_state_ = !m_.arena && (env_int("FNX_DECOUPLE_LANE_STATE", NCARD >= 2 ? 1 : 0) != 0);
    const int extra_pages = (std::max(lanes, 1) - 1) * lane_block_pages();
    // the paged K/V pool: pages for the whole context (one more for the block a position past the last one needs)
    // and the extra lanes' blocks. Int8 rows: the context's pages as many as fit in their f16 bytes (the smallest ratio
    // of the cards': every card has the same pages)
    int ctx_pages = max_ctx / KVP_POS + 2;
    const bool kv_exact = env_int("FNX_KV_EXACT", FNX_QWEN4 ? 1 : 0) != 0;
    if (kv_fmt() != KV_F16 && !kv_exact) {
        double ratio = 1e9;
        for (int cc = 0; cc < NCARD; ++cc) ratio = std::min(ratio, (double) eng_kvp_page(cc, KV_F16, kvp_slots_) / eng_kvp_page(cc, kv_fmt(), kvp_slots_));
        ctx_pages = (int) (ctx_pages * ratio);
    }
    int n_pages = ctx_pages + extra_pages;
    // prompt-path memory per card in MiB, measured (FNX_PF_TIMING "prefill buffers on card", the same for both models on 2 cards), and what must stay free beside the K/V pool: the decode buffers,
    // graphs and cuBLAS workspaces (UD-Q4_K_XL on 2 x 48 GB: 6.5 GB are free after the weights; 8192 x 2 fits but leaves 0.8 GB, 4096 x 4 leaves 2.3 GB)
#if FNX_QWEN4
    constexpr size_t PF_MARGIN_MIB = 1200;
#else
    constexpr size_t PF_MARGIN_MIB = 2000;
#endif
    // the prompt path's chunk and pass. NVIDIA default 8192 rows and 4 chunks a pass (owner 11-03); a card whose free VRAM after the weights cannot hold that beside the K/V pool and
    // the rest (UD-Q4_K_XL on 2 x 48 GB keeps ~12 GB) gets the largest of 8192 x 4, 8192 x 2, 4096 x 4, 4096 x 2 that fits. FNX_PF_ROWS / FNX_PF_PASS set by hand are used as given.
    {
        long long rows = 4096;
        pf_pass_pick_ = 0;
#if !FNX_HIP
        rows = 8192;
        if (!env_raw("FNX_PF_ROWS") && !env_raw("FNX_PF_PASS")) {
            size_t free_min = SIZE_MAX, kv_max = 0;
            for (int c = 0; c < NCARD; ++c) {
                ck(cudaSetDevice(m.cards[c].dev), "cudaSetDevice");
                size_t fr = 0, tot = 0;
                ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
                free_min = std::min(free_min, fr);
                kv_max = std::max(kv_max, (size_t) n_pages * eng_kvp_page(c, kvp_slots_) * sizeof(uint16_t));
            }
            const size_t margin = kv_max + (PF_MARGIN_MIB << 20);
            struct Cfg { int rows, pass; size_t mib; };
#if FNX_QWEN4
            const bool pf_compact = env_int("FNX_PF_COMPACT", 1) != 0;
            const bool has_ec = m.cards[0].ec.n_slots > 0;
            const Cfg cfgs_compact[] = {{4096, 4, 1700}, {4096, 2, 1250}, {2048, 2, 650}, {1024, 2, 350}};
            const Cfg cfgs_compact_ec[] = {{4096, 4, 1700}, {4096, 2, 1250}, {2048, 2, 650}, {1024, 2, 350}};
            const Cfg cfgs_full[] = {{8192, 4, 3400}, {8192, 2, 2500}, {4096, 4, 1400}, {4096, 2, 900}, {2048, 2, 450}, {1024, 2, 250}};
            const Cfg* cfgs_ptr = pf_compact ? (has_ec ? cfgs_compact_ec : cfgs_compact) : cfgs_full;
            const size_t cfgs_n = pf_compact ? (has_ec ? std::size(cfgs_compact_ec) : std::size(cfgs_compact)) : std::size(cfgs_full);
            Cfg pick = cfgs_ptr[cfgs_n - 1];
            for (size_t ci = 0; ci < cfgs_n; ++ci)
                if ((cfgs_ptr[ci].mib << 20) + margin <= free_min) {
                    pick = cfgs_ptr[ci];
                    break;
                }
#else
            const Cfg cfgs[] = {{8192, 4, 4148}, {8192, 2, 3028}, {4096, 4, 1673}, {4096, 2, 1112}};
            Cfg pick = cfgs[3];
            for (const Cfg& cf : cfgs)
                if ((cf.mib << 20) + margin <= free_min) {
                    pick = cf;
                    break;
                }
#endif
            rows = pick.rows;
            pf_pass_pick_ = pick.pass;
            if (pick.rows != 8192 || pick.pass != 4)
                std::fprintf(stderr, "slenderengine: prompt path: %d rows, %d chunks a pass (the cards hold %zu MiB free after the weights, the K/V pool %zu MiB)\n", pick.rows, pick.pass,
                             free_min >> 20, kv_max >> 20);
        }
#endif
        const long long pf_rows = env_int("FNX_PF_ROWS", rows);
        if (pf_rows < MAXT || pf_rows > 8192 || pf_rows % MAXT)
            throw std::runtime_error("FNX_PF_ROWS: a multiple of " + std::to_string(MAXT) + " from " + std::to_string(MAXT) + " to 8192, got " + std::to_string(pf_rows));
        pf_c_ = (int) pf_rows;
    }
    pf_jobs_ = pf_c_ * TOPK / PF_JOB + NEXP;   // jobs of up to PF_JOB pairs per expert, at most
    set_prompt_rows(pf_c_);
    // Recompute extra_pages now that set_prompt_rows(pf_c_) has finalized qsa_ring_rows() (fixes --batch N at small --max-context)
    n_pages = ctx_pages + (std::max(lanes, 1) - 1) * lane_block_pages();
    // FNX_PEER (AMD only; hip/peer_policy.hpp has the rules: 0 host exchange, 1 try the peer push, unset the build's default): every directed pair is probed at start
    // (kernel stores into the peer, a full read-back compare on both sides, a flag round trip); any failure leaves the host exchange for the whole run with one line.
    // FNX_PEER_PARTS: 1 the window sums, 2 the attention merge, 3 both (the default)
    bool peer_on = false;
    int peer_parts = 0;
    bool peer_alloc_ok = true;
#if FNX_HIP
    {
        std::vector<int> devs;
        for (int c = 0; c < NCARD; ++c) devs.push_back(m.cards[c].dev);
        const PeerDecision pd = peer_decide(env_raw("FNX_PEER"), PEER_DEFAULT_ON, [&](std::string& why) { return peer_enable_and_probe(devs, why); });
        if (!pd.line.empty()) std::fprintf(stderr, "slenderengine: %s\n", pd.line.c_str());
        peer_on = pd.use;
        peer_parts = (int) env_int("FNX_PEER_PARTS", 3);
        if (peer_on) std::fprintf(stderr, "slenderengine: peer push: %s%s pushed into the peers' memory\n", peer_parts & 1 ? "the window sums " : "", peer_parts & 2 ? "and the attention merge" : "");
        {   // RCCL for the prompt sums: constant RCCL_DEFAULT_ON (off until the screens say otherwise), FNX_PF_RCCL=0/1 overrides
            const RcclDecision rd = rccl_decide(env_raw("FNX_PF_RCCL"), peer_on, RCCL_DEFAULT_ON, [&](std::string& why) {
                std::shared_ptr<RcclState> st;
                if (!rccl_open(devs, st, why)) return false;
                rccl_ = st;
                return true;
            });
            if (!rd.line.empty()) std::fprintf(stderr, "slenderengine: %s\n", rd.line.c_str());
            rccl_on_ = rd.use;
        }
        // the prompt chunk sums through the peers' device memory (needs the peer push; RCCL, when it is in use, does the sums instead): FNX_PF_PEER=0 keeps the host exchange
        pf_peer_ = peer_on && !rccl_on_ && env_int("FNX_PF_PEER", 1) != 0;
        if (pf_peer_) std::fprintf(stderr, "slenderengine: peer push: the prompt chunk sums are pushed into the peers' device memory\n");
    }
    // Non-throwing fine-grained peer mailbox allocator: if any card fails allocation, gracefully fall back
    // to mapped host-staged exchange (hxalloc) across all cards instead of crashing or hanging.
    auto try_pxalloc = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (hipExtMallocWithFlags(&p, bytes, hipDeviceMallocFinegrained) != hipSuccess || !p) {
            hipGetLastError();
            return nullptr;
        }
        if (FNX_ZERO_DEV(p, bytes) != hipSuccess) {
            hipGetLastError();
            hipFree(p);
            return nullptr;
        }
        own_dev(p);
        return p;
    };
#elif defined(FNX_CUDA_PEER) && FNX_CUDA_PEER
    {
        std::vector<int> devs;
        for (int c = 0; c < NCARD; ++c) devs.push_back(m.cards[c].dev);
        const PeerDecision pd = peer_decide(env_raw("FNX_PEER"), true,
                                            [&](std::string& why) { return slender::kernels::slender_cuda_peer_enable_and_probe(devs, why); });
        if (!pd.line.empty()) std::fprintf(stderr, "slenderengine: %s\n", pd.line.c_str());
        peer_on = pd.use;
        peer_parts = (int) env_int("FNX_PEER_PARTS", 3);
        if (peer_on)
            std::fprintf(stderr, "slenderengine: peer push (CUDA PLX P2P): %s%s pushed into the peers' memory\n",
                         peer_parts & 1 ? "the window sums " : "", peer_parts & 2 ? "and the attention merge" : "");
        pf_peer_ = peer_on && env_int("FNX_PF_PEER", 1) != 0;
        if (pf_peer_) std::fprintf(stderr, "slenderengine: peer push (CUDA PLX P2P): the prompt chunk sums are pushed into the peers' device memory\n");
        if (NCARD == 4 && peer_on) {
            is_2x2_pix_ = slender::kernels::slender_cuda_peer_detect_2x2_pix(devs, pix_peer_, pxb_peer_);
        }
    }
    auto try_pxalloc = [&](size_t bytes) -> void* {
        void* p = slender::kernels::slender_cuda_peer_alloc(bytes);
        if (!p) return nullptr;
        const int d = current_card();
        own([d, p] {
            cudaSetDevice(d);
            slender::kernels::slender_cuda_peer_free(p);
        });
        return p;
    };
#else
    if (const char* p = env_raw("FNX_PEER"); p != nullptr && std::strcmp(p, "0") != 0)
        std::fprintf(stderr, "slenderengine: FNX_PEER requested on HOSTRING build: falling back cleanly to page-locked host-staged exchange "
                             "(use slender::kernels::P2pAllReduceContext for CUDA PLX P2P)\n");
#endif
    recover_ssm_ = env_int("FNX_RECOVER_SSM", FNX_QWEN4 ? 1 : 0) != 0;
    const bool recover_skip_snap = recover_ssm_ && env_int("FNX_RECOVER_SSM_NO_SNAP", (FNX_QWEN4 && (lanes <= 1 || ragged_batch_on())) ? 1 : 0) != 0;
    for (int c = 0; c < NCARD; ++c) {
        const CardW& w = m.cards[c];
        CardBuf* b = new CardBuf();
        b->dev = w.dev;
        ck(cudaSetDevice(w.dev), "cudaSetDevice");
        // FNX_HOSTRING: no peer access is ever enabled; the cards exchange through host memory
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        {
            int prio_lo = 0, prio_hi = 0;
            if (cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi) == cudaSuccess && prio_hi < prio_lo) {
                ck(cudaStreamCreateWithPriority(&b->st, cudaStreamNonBlocking, prio_lo), "stream");
                own_stream(b->st);
                ck(cudaStreamCreateWithPriority(&b->st2, cudaStreamNonBlocking, prio_hi), "stream");
                own_stream(b->st2);
            } else {
                ck(cudaStreamCreateWithFlags(&b->st, cudaStreamNonBlocking), "stream");
                own_stream(b->st);
                ck(cudaStreamCreateWithFlags(&b->st2, cudaStreamNonBlocking), "stream");
                own_stream(b->st2);
            }
        }
#else
        ck(cudaStreamCreateWithFlags(&b->st, cudaStreamNonBlocking), "stream");
        own_stream(b->st);
        ck(cudaStreamCreateWithFlags(&b->st2, cudaStreamNonBlocking), "stream");
        own_stream(b->st2);
#endif
        ck(cudaEventCreateWithFlags(&b->fork, cudaEventDisableTiming), "event");
        own_event(b->fork);
        ck(cudaEventCreateWithFlags(&b->join, cudaEventDisableTiming), "event");
        own_event(b->join);
        ck(cudaEventCreate(&b->ev0), "event");
        own_event(b->ev0);
        ck(cudaEventCreate(&b->ev1), "event");
        own_event(b->ev1);
        const int P = MAXT * TOPK, ffs = w.ff1 - w.ff0;
        b->R = dalloc<float>((size_t) MAXT * D);
        b->mixed = dalloc<float>((size_t) MAXT * N);
        b->bo_a = dalloc<float>((size_t) MAXT * N);
        b->bo_f = dalloc<float>((size_t) MAXT * N);
        b->inj_a = dalloc<float>(MAXT * HC);
        b->inj_f = dalloc<float>(MAXT * HC);
        b->hcs = dalloc<float>(hc_scratch_floats(MAXT));
        if (const int g = hc_prepare(b->hcs); g < hc_blocks())
            std::fprintf(stderr, "slenderengine: card %d: %d SMs: the hc read runs its %d blocks of work on %d\n", c, g, hc_blocks(), g);
        if (env_raw("FNX_HC_BAR_WRAP")) {
            const long long n = env_int("FNX_HC_BAR_WRAP", 0);
            if (n <= 0 || n > 0xffffffffLL) throw std::runtime_error("FNX_HC_BAR_WRAP: want a barrier count > 0, got " + std::to_string(n));
            hc_preset_barrier(b->hcs, (unsigned) n);
        }
        b->xq = dalloc<uint8_t>((size_t) P * q8_1_bytes(N));
        b->qkvz = dalloc<float>((size_t) MAXT * (w.conv_ch() + w.nv() * HS));
        b->ab = dalloc<float>((size_t) MAXT * 2 * w.nv());
        b->gdn_scratch = dalloc<float>(gdn_scratch_floats(w.nv()));
        b->qg = dalloc<float>((size_t) MAXT * (qsa_hshard_eff() ? m.cards[c].nq : (qsa_pix2d() ? (NQH / NKVH) : NQH)) * 2 * HD);
        b->k = dalloc<float>((size_t) MAXT * ((qsa_kv_hshard() || qsa_pix2d()) ? m.cards[c].nkv : NKVH) * HD);
        b->v = dalloc<float>((size_t) MAXT * ((qsa_kv_hshard() || qsa_pix2d()) ? m.cards[c].nkv : NKVH) * HD);
        b->att = dalloc<float>((size_t) MAXT * w.nq * HD);
        b->att_part = dalloc<float>(attn_scratch_floats(w.nq));
        b->logits = dalloc<float>((size_t) MAXT * (NEXP + 1));
        b->topw = dalloc<float>(P);
        b->topi = dalloc<int>(P);
        b->njobs = dalloc<int>(2);
        b->jobs_gu = dalloc<Job>(P + 1);
        b->jobs_dn = dalloc<Job>(P + 1);
        for (int T = 1; T <= MAXT; ++T) {
            Job j{};
            j.w = 0;
            j.n = T;
            for (int t = 0; t < T; ++t) { j.y[t] = t; j.out[t] = t; }
            b->dense[T] = dalloc<Job>(1);
            ck(cudaMemcpy(b->dense[T], &j, sizeof j, cudaMemcpyHostToDevice), "dense job");
        }
        if (w.ec.n_slots) b->cache_list = dalloc<int>(1 + P);
        b->gu = dalloc<float>((size_t) (P + MAXT) * 2 * ffs);
        b->part = dalloc<float>((size_t) (P + MAXT) * N);
        b->sh_gu = dalloc<float>((size_t) MAXT * 2 * ffs);
        b->sh_hq = dalloc<uint8_t>((size_t) MAXT * q8_1_bytes(ffs));
        if (!env_raw("FNX_NO_TWIN")) {
            // the split twins: xq's rows of n <= N columns sit at r q8_1_bytes(n), so r n < P N
            q8_twin(b->xq, (size_t) P * q8_1_bytes(N), dalloc<int8_t>((size_t) P * N), dalloc<float>((size_t) P * N / 32));
            q8_twin(b->sh_hq, (size_t) MAXT * q8_1_bytes(ffs), dalloc<int8_t>((size_t) MAXT * ffs), dalloc<float>((size_t) MAXT * ffs / 32));
            for (const void* q : {(const void*) b->xq, (const void*) b->sh_hq}) own([q] { q8_untwin(q); });
        }
        b->ple_emb = dalloc<float>((size_t) MAXT * N);
        b->ple_key = dalloc<float>((size_t) 3 * MAXT * D);   // key, then room for gated and normalized rows
        b->ple_val = dalloc<float>((size_t) MAXT * N);
        b->head_logits = dalloc<float>((size_t) MAXT * (w.v1 - w.v0));
#if FNX_QWEN4 && defined(FNX_DF2) && FNX_DF2 && !FNX_HIP
        if (w.head_screen != nullptr && slender::kernels::q80_screen_supported(N)) {
            const size_t scr_b = slender::kernels::q80_screen_topk_scratch_bytes((int64_t) (w.v1 - w.v0), 8);
            if (scr_b > 0) b->head_screen_scr = dalloc<uint8_t>(scr_b);
        }
#endif
        b->best_v = dalloc<float>(MAXT);
        b->best_i = dalloc<int>(MAXT);
        b->am_keys = dalloc<unsigned long long>(MAXT);
        if (c == 0 && env_flag("FNX_PREFETCH_PROBE")) {
            b->probe_logits = dalloc<float>((size_t) MAXT * NEXP);
            b->probe_guess = dalloc<int>((size_t) NL * MAXT * TOPK);
            b->probe_cnt = dalloc<unsigned long long>(7);
        }
        if (c == 0 && env_flag("FNX_ROUTE_COUNT")) {
            b->route_cnt = dalloc<unsigned>((size_t) 2 * NL * NEXP);
            ck(cudaMemset(b->route_cnt, 0, (size_t) 2 * NL * NEXP * sizeof(unsigned)), "route counts");
        }
        if (const long long tr = env_int("FNX_ROUTE_TRACE", 0); c == 0 && tr > 0) {
            b->route_trace_cap = (unsigned long long) tr * 1000000ull;
            void* hp = nullptr;   // in mapped host memory: no VRAM for it
            ck(cudaHostAlloc(&hp, b->route_trace_cap * sizeof(unsigned), cudaHostAllocMapped), "route trace");
            own_pinned(hp);
            b->route_trace = (unsigned*) hp;
            b->route_trace_len = dalloc<unsigned long long>(1);
            ck(cudaMemset(b->route_trace_len, 0, sizeof(unsigned long long)), "route trace");
        }
        b->S.assign(NL, nullptr);
        b->chist.assign(NL, nullptr);
        b->snap.assign(NL, nullptr);
        b->hsnap.assign(NL, nullptr);
        b->kc.assign(NL, nullptr);
        b->vc.assign(NL, nullptr);
        b->qsa_ring.assign(NL, nullptr);
        b->qsa_pooled.assign(NL, nullptr);
        b->qsa_y = dalloc<float>((size_t) MAXT * qsa_rows());
        b->qsa_q = dalloc<float>((size_t) MAXT * 512);
        b->qsa_scores = dalloc<float>((size_t) MAXT * (max_ctx / 4));
        b->qsa_cells = dalloc<int>((size_t) MAXT * qsa_maxsel());
        b->qsa_ncells = dalloc<int>(MAXT);
        const size_t snap_floats = (size_t) (MAXT - 1) * w.nv() * HS * HS;
        int n_rec = 0;
        for (int l = 0; l < NL; ++l) n_rec += is_attn(l) ? 0 : 1;
        if (recover_ssm_) {
            const size_t corr_f = (size_t) n_rec * MAXT * w.nv() * HS;
            const size_t k_f = (size_t) n_rec * MAXT * w.nk * HS;
            const size_t dec_f = (size_t) n_rec * MAXT * w.nv();
            b->rec_n = n_rec;
            b->rec_corr = dalloc<float>(corr_f);
            b->rec_k_norm = dalloc<float>(k_f);
            b->rec_decay = dalloc<float>(dec_f);
            b->rec_S_dev = dalloc<float*>((size_t) n_rec);
            const double snap_mib = (double) (snap_floats * n_rec * sizeof(float)) / (1024.0 * 1024.0);
            const double rec_mib = (double) ((corr_f + k_f + dec_f) * sizeof(float)) / (1024.0 * 1024.0);
            if (recover_skip_snap) {
                b->snap_block = nullptr;
                b->snap_block_bytes = 0;
                if (c == 0)
                    std::fprintf(stderr, "slenderengine: RecoverSSM: %.2f MiB/card scratch (skipped %.1f MiB snap_block)\n", rec_mib, snap_mib);
            } else {
                b->snap_block = dalloc<float>(snap_floats * n_rec);
                b->snap_block_bytes = snap_floats * n_rec * sizeof(float);
                if (c == 0)
                    std::fprintf(stderr, "slenderengine: RecoverSSM: active (%.2f MiB/card scratch, zero-snap T>1 verify)\n", rec_mib);
            }
        } else {
            b->snap_block = dalloc<float>(snap_floats * n_rec);
            b->snap_block_bytes = snap_floats * n_rec * sizeof(float);
        }
        std::vector<float*> rec_S_host;
        rec_S_host.reserve((size_t) n_rec);
        for (int l = 0, k = 0; l < NL; ++l) {
            if (is_attn(l)) {
                b->qsa_ring[l] = dalloc<uint16_t>((size_t) qsa_ring_rows() * 128);
            } else {
                b->S[l] = dalloc<float>((size_t) w.nv() * HS * HS);
                rec_S_host.push_back(b->S[l]);
                b->chist[l] = dalloc<float>((size_t) 2 * 3 * w.conv_ch());
                b->snap[l] = b->snap_block ? (b->snap_block + snap_floats * k) : nullptr;
                ++k;
                b->hsnap[l] = dalloc<float>((size_t) MAXT * 3 * w.conv_ch());
            }
        }
        if (recover_ssm_ && !rec_S_host.empty())
            ck(cudaMemcpy(b->rec_S_dev, rec_S_host.data(), rec_S_host.size() * sizeof(float*), cudaMemcpyHostToDevice), "rec_S_dev");
        b->ple_hist = dalloc<float>((size_t) 9 * D);
        b->ple_hsnap = dalloc<float>((size_t) MAXT * 9 * D);
        b->ctl = dalloc<int>(2);
        b->ring.card = c;
        // sized for fp32 words (two per pair); fp16 pairs use the first half of each slot row's room
        const int card_numa = slender::platform::gpu_numa_node(c);
        b->ring.in = hxalloc<unsigned long long>(ring_in_words(MAXT), card_numa);
        b->ring.ag = hxalloc<unsigned long long>(ring_ag_words(MAXT), card_numa);
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        b->ring.f32 = (peer_on && (peer_parts & 1) && env_raw("FNX_RING_F32") == nullptr) ? true : ring_f32();
#else
        b->ring.f32 = ring_f32();
#endif
        b->ring.err = dalloc<unsigned>(1);
        b->att_ring.card = c;
        const size_t rtr_bytes = (!m.cards[c].L.empty() && m.cards[c].L[0].router_nr > 0) ? rtr_mailbox_bytes() : 0;
#if FNX_HIP || (defined(FNX_CUDA_PEER) && FNX_CUDA_PEER)
        if (peer_on && peer_alloc_ok && (peer_parts & 1)) {
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
            constexpr size_t pk_bytes = ring_pk_total_bytes();
#else
            constexpr size_t pk_bytes = (size_t) 2 * NCARD * MAXT * (N / 2) * sizeof(unsigned long long);
#endif
            b->ring.pk = try_pxalloc(pk_bytes);
            if (!b->ring.pk) peer_alloc_ok = false;
        }
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        if (peer_on && peer_alloc_ok && (peer_parts & 1)) {
            const size_t hc_bytes = hc_mailbox_bytes();
            if (hc_bytes > 0) {
                b->ring.hc_pk = try_pxalloc(hc_bytes);
                if (b->ring.hc_pk) ck(cudaMemset(b->ring.hc_pk, 0, hc_bytes), "hc_pk zero");
            }
        }
#endif
        if (rtr_bytes > 0) {
            if (peer_on && peer_alloc_ok) {
                b->ring.rtr_pk = try_pxalloc(rtr_bytes);
                if (b->ring.rtr_pk) ck(cudaMemset(b->ring.rtr_pk, 0, rtr_bytes), "rtr_pk zero");
            }
            if (!b->ring.rtr_pk) b->ring.rtr_pk = hxalloc<uint8_t>(rtr_bytes, card_numa);
        }
        if (peer_on && peer_alloc_ok && (peer_parts & 2)) {
            b->att_ring.in = (unsigned long long*) try_pxalloc(att_ring_words() * sizeof(unsigned long long));
            if (!b->att_ring.in) {
                peer_alloc_ok = false;
                b->att_ring.in = hxalloc<unsigned long long>(att_ring_words());
            }
        } else {
            b->att_ring.in = hxalloc<unsigned long long>(att_ring_words());
        }
#else
        if (rtr_bytes > 0) b->ring.rtr_pk = hxalloc<uint8_t>(rtr_bytes, card_numa);
        b->att_ring.in = hxalloc<unsigned long long>(att_ring_words());
#endif
        b->att_ring.err = b->ring.err;
        cb_.push_back(b);
    }
#if FNX_HIP || (defined(FNX_CUDA_PEER) && FNX_CUDA_PEER)
    if (peer_on && !peer_alloc_ok) {
        std::fprintf(stderr, "slenderengine: peer mailbox allocation failed on at least one card: falling back to host-staged exchange for all %d cards\n", NCARD);
        peer_on = false;
        pf_peer_ = false;
        for (int c = 0; c < NCARD; ++c) {
            cb_[c]->ring.pk = nullptr;
            cb_[c]->ring.hc_pk = nullptr;
            const size_t rtr_b = (!m.cards[c].L.empty() && m.cards[c].L[0].router_nr > 0) ? rtr_mailbox_bytes() : 0;
            if (rtr_b > 0) cb_[c]->ring.rtr_pk = hxalloc<uint8_t>(rtr_b);
            cb_[c]->ring.f32 = ring_f32();
            if (peer_parts & 2) cb_[c]->att_ring.in = hxalloc<unsigned long long>(att_ring_words());
        }
    }
#endif
    // every link carries a probe's stores before the ring's (src/peer_probe.hpp): one that drops them stops the engine
    // here, named, instead of in the first window's ring; a slow one is said and the engine goes on
    if (!peer_on)
        std::fprintf(stderr, "slenderengine: HOSTRING build: the cards exchange through page-locked host memory; peer access is never enabled, "
                             "no peer probe, IOMMU and BAR1 checks skipped\n");
    for (int c = 0; c < NCARD; ++c) {
        cb_[c]->ring.next_in = cb_[(c + 1) % NCARD]->ring.in;
        cb_[c]->ring.next_ag = cb_[(c + 1) % NCARD]->ring.ag;
        cb_[c]->att_ring.next_in = cb_[(c + 1) % NCARD]->att_ring.in;
        for (int d = 0; d < NCARD; ++d) {
            cb_[c]->ring.peer_in[d] = cb_[d]->ring.in;
            cb_[c]->att_ring.peer_in[d] = cb_[d]->att_ring.in;
        }
        bool all_pk = peer_on;
        bool all_hc_pk = peer_on;
        for (int d = 0; d < NCARD; ++d) {
            cb_[c]->ring.peer_pk[d] = cb_[d]->ring.pk;
            cb_[c]->ring.peer_rtr_pk[d] = cb_[d]->ring.rtr_pk;
            cb_[c]->ring.peer_hc_pk[d] = cb_[d]->ring.hc_pk;
            if (!cb_[d]->ring.pk) all_pk = false;
            if (!cb_[d]->ring.hc_pk) all_hc_pk = false;
        }
        if (!all_hc_pk) {
            cb_[c]->ring.hc_pk = nullptr;
            for (int d = 0; d < NCARD; ++d) cb_[c]->ring.peer_hc_pk[d] = nullptr;
        }
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        const bool cuda_peer_f32 = all_pk && cb_[c]->ring.f32;
#else
        const bool cuda_peer_f32 = false;
#endif
        // one hop for the window sums and the attention merge on 3 or more cards (FNX_ONEHOP=0: the rings); the mailboxes live in the ring's buffers
        // FNX_ONEHOP=2 (screen): the one-hop sum on two cards too (each card adds the two fp16-rounded addends in fp32: one host round trip instead of two; the sums differ in the last bits)
        const bool onehop_req = (NCARD > 2 || peer_on || env_int("FNX_ONEHOP", 1) == 2) && env_int("FNX_ONEHOP", 1) != 0;
        const bool onehop = onehop_req && (!cb_[c]->ring.f32 || cuda_peer_f32);
        const bool att_onehop = onehop_req && (!cb_[c]->ring.f32 || (peer_on && (peer_parts & 2) != 0));
        cb_[c]->ring.onehop = onehop;
        cb_[c]->att_ring.onehop = att_onehop;
        cb_[c]->ring.peer = onehop && all_pk;
        cb_[c]->att_ring.peer = att_onehop && peer_on && (peer_parts & 2) != 0;
    }
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    if (cb_[0]->ring.peer) {
        std::fprintf(stderr, "slenderengine: CUDA PLX P2P ring: %s (single-fence XOR, 1-CTA T<=2)\n",
                     cb_[0]->ring.f32 ? "exact-FP32 lossless" : "FP16-wire 0-ULP");
#if FNX_QWEN4 && (FNX_NCARD == 2 || FNX_NCARD == 4)
        if (cb_[0]->ring.hc_pk && hc_down_shard_on(1)) {
            const int hc_maxt = (int) env_int("FNX_HC_DOWN_SHARD_MAXT", (NCARD == 4) ? 4 : 2);
            const bool m2c_on = env_int("FNX_MOE_2CHUNK", 1) != 0 && cb_[0]->ring.f32;
            const int m2c_mint = (int) env_int("FNX_MOE_2CHUNK_MINT", (NCARD == 4) ? 6 : 16);
            std::fprintf(stderr, "slenderengine: MG14 PLX P2P: sharded-hc_down ON (T<=%d, %d stream%s/card), 2-chunk moe_down<->ring %s (T>=%d)\n",
                         hc_maxt, HC / NCARD, (HC / NCARD) > 1 ? "s" : "", m2c_on ? "ON" : "OFF", m2c_mint);
        }
#endif
#if FNX_QWEN4
        if (cb_[0]->ring.f32 && env_int("FNX_RING_FUSE_HC", 1) != 0 && hc_v2_on()) {
            const long long def_dmin = (NCARD == 4) ? 1 : 2;
            const long long def_d = (NCARD == 4) ? 2 : 8;
            const long long def_m = (NCARD == 4) ? 4 : 0;
            const int mdmin = (int) std::max<long long>(1, std::min<long long>(env_int("FNX_RING_FUSE_MINT", def_dmin), 8));
            const int md = (int) std::max<long long>(0, std::min<long long>(env_int("FNX_RING_FUSE_MAXT", def_d), 8));
            const int mm = (env_int("FNX_RING_FUSE_MOE", NCARD == 4 ? 1 : 0) == 0)
                               ? 0
                               : (int) std::max<long long>(0, std::min<long long>(env_int("FNX_RING_FUSE_MOE_MAXT", def_m), 8));
            if (md >= mdmin || mm > 0)
                std::fprintf(stderr, "slenderengine: MG11 producer-P2P + HC-prologue fusion: ON (exact-FP32, dense T=%d..%d, moe T<=%d)\n", mdmin, md, mm);
        }
#endif
    }
#endif
#if FNX_NCARD == 4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    if (cb_[0]->ring.peer) {
        // Exact-FP32 default (-1 = auto): 1-shot XOR exact-FP32 for T<3, 3-phase exact-FP32 RS/Exch/AG for T>=3 (0 FP16 rounding).
        // FP16-wire default (0): flat 1-barrier XOR all-to-all (zero intermediate FP16 pair double-rounding; Mode 1/2 opt-in).
        int hmode = cb_[0]->ring.f32 ? -1 : 0;
        if (const char* hm = env_raw("FNX_TP4_HIER_AR"); hm != nullptr && hm[0] != '\0' && std::strcmp(hm, "auto") != 0) {
            const long long v = env_int("FNX_TP4_HIER_AR", 0);
            if (v < 0 || v > 2) throw std::runtime_error("SLENDER_TP4_HIER_AR: want 0, 1, 2 or auto, got " + std::string(hm));
            hmode = (int) v;
        }
        for (int c = 0; c < NCARD; ++c) {
            cb_[c]->ring.pix_peer = is_2x2_pix_ ? pix_peer_[c] : (c ^ 1);
            cb_[c]->ring.pxb_peer = is_2x2_pix_ ? pxb_peer_[c] : (c ^ 2);
            cb_[c]->ring.hier_mode = hmode;
        }
        const int p0 = cb_[0]->ring.pix_peer;
        const int q0 = cb_[0]->ring.pxb_peer;
        const int q1 = cb_[q0]->ring.pix_peer;
        std::fprintf(stderr, "slenderengine: TP4 %s topology (pairs (%d,%d) and (%d,%d)): TP4_HIER_AR=%s (%s)\n",
                     is_2x2_pix_ ? "2x2 PIX" : "4x4 PLX crossbar", 0, p0, q0, q1,
                     hmode < 0 ? "auto" : std::to_string(hmode).c_str(),
                     hmode < 0 ? "exact-FP32 flat T<3 / 3-phase RS-Exch-AG T>=3"
                               : (hmode == 0 ? "flat XOR all-to-all"
                                             : (hmode == 1 ? "2-phase PIX-first -50% PXB"
                                                           : (cb_[0]->ring.f32 ? "3-phase exact-FP32 RS/Exch/AG"
                                                                               : "3-phase FP16 PIX-RS/PXB-exch/PIX-AG"))));
    }
#endif
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    if (ple_p2p::active_for(cb_)) {
        ple_p2p::set_topo(this, cb_, is_2x2_pix_, pix_peer_, pxb_peer_);
        std::fprintf(stderr, "slenderengine: MG12 zero-critical-path GPU/P2P PLE & embedding pipeline active (FNX_PLE_P2P=1)\n");
    }
#endif
#if FNX_NCARD == 3 && !FNX_HIP
    if (!peer_on && !cb_[0]->ring.f32 && env_int("FNX_HIER_NUMA", 1) != 0) {
        int nd[3] = {
            slender::platform::gpu_numa_node(0),
            slender::platform::gpu_numa_node(1),
            slender::platform::gpu_numa_node(2),
        };
        if (nd[0] >= 0 && nd[1] >= 0 && nd[2] >= 0) {
            int root = -1, leader = -1, leaf = -1;
            if (nd[1] == nd[2] && nd[0] != nd[1])      { root = 0; leader = 1; leaf = 2; }
            else if (nd[0] == nd[2] && nd[1] != nd[0]) { root = 1; leader = 0; leaf = 2; }
            else if (nd[0] == nd[1] && nd[2] != nd[0]) { root = 2; leader = 0; leaf = 1; }
            if (root >= 0) {
                const size_t hier_words = (size_t) 2 * 2 * (size_t) MAXT * (size_t) (N / 2);
                unsigned long long* s2_buf = hxalloc<unsigned long long>(hier_words, nd[leader]);
                unsigned long long* upi_buf = hxalloc<unsigned long long>(hier_words, nd[root]);
                cb_[root]->ring.hier3_role = 1;
                cb_[root]->ring.hier3_peer = leader;
                cb_[leader]->ring.hier3_role = 2;
                cb_[leader]->ring.hier3_peer = leaf;
                cb_[leaf]->ring.hier3_role = 3;
                cb_[leaf]->ring.hier3_peer = leader;
                for (int c = 0; c < 3; ++c) {
                    cb_[c]->ring.s2_local = s2_buf;
                    cb_[c]->ring.upi_xchg = upi_buf;
                }
                std::fprintf(stderr, "slenderengine: 3-card asymmetric NUMA topology detected (root=GPU%d [node %d], "
                                     "pair=GPU%d+GPU%d [node %d]): socket-local hier3 all-reduce ON (SLENDER_HIER_NUMA=0 disables)\n",
                             root, nd[root], leader, leaf, nd[leader]);
            }
        }
    }
#endif
    if (NCARD > 2 && env_int("FNX_ONEHOP", 1) != 0 && cb_[0]->ring.f32 && !cb_[0]->ring.peer)
        std::fprintf(stderr, "slenderengine: FNX_RING_F32: the one-hop sum carries fp16 words only, the rings stay\n");
#if !FNX_HIP && !FNX_27B
    {
        bool all_wht = env_int("FNX_SPLIT_WHT_HEAD", 1) != 0 && (N == 2048 || N == 2560);
        int wht_devs[NCARD] = {};
        const SplitWhtHead* wht_heads[NCARD] = {};
        for (int c = 0; c < NCARD; ++c) {
            wht_devs[c] = m.cards[c].dev;
            wht_heads[c] = static_cast<const SplitWhtHead*>(m.cards[c].head_wht);
            all_wht = all_wht && (wht_heads[c] != nullptr && m.cards[c].out.s.q != nullptr);
        }
        if (all_wht) {
            SplitWhtPeerSlot* peer_mbs[NCARD] = {};
            bool use_peer = false;
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER
            if (cb_[0]->ring.peer && NCARD > 1) {
                bool mb_ok = true;
                for (int c = 0; c < NCARD; ++c) {
                    ck(cudaSetDevice(m.cards[c].dev), "cudaSetDevice");
                    peer_mbs[c] = static_cast<SplitWhtPeerSlot*>(try_pxalloc((size_t) 2 * NCARD * sizeof(SplitWhtPeerSlot)));
                    if (!peer_mbs[c]) mb_ok = false;
                }
                use_peer = mb_ok;
            }
#endif
            const int hs = (int) env_int("FNX_PEER_HOTSPIN", 2000);
            if (split_wht_init_engine(this, wht_devs, wht_heads, use_peer, peer_mbs, hs)) {
                own([this] { split_wht_release_engine(this); });
                head_screen_on_ = true;
                std::fprintf(stderr, "slenderengine: target LM head 0-ULP exact WHT-256 2b+2b active for T<=8 (%.1f MiB/card, %s)\n",
                             (double) m.cards[0].head_wht_bytes / 1048576.0,
                             use_peer ? "P2P 8B/col global seed ON" : "local seed");
            }
        }
    }
#endif
    // the prompt path's buffers now, so the arena below is sized from what is left after them
    prefill_alloc();
    // FNX_ARENA: the pool's own pages are those, or as many as every card's free VRAM holds beside the arena pool's
    // slots and FNX_ARENA_RESERVE_MIB, or FNX_ARENA_BASE_PAGES; the slots follow the own pages in the same allocation,
    // and the pool grows into them (lent coldest first) up to where every card keeps 2 MAXT TOPK slots. The buffers
    // above and the draft layer (an Mtp is made before its Engine) are already allocated, so the reserve is only what
    // comes later: the window graphs captured at first use (with batched drafts a verify graph per row total), cuBLAS's
    // workspaces and the lanes' page tables. Default 512: they took ~270 MiB a card on three cards and ~340 on two,
    // through one to six lanes, batched drafts and a 114k prompt
    if (m.arena) {
        const long long reserve_mib = env_int("FNX_ARENA_RESERVE_MIB", 512);
        if (reserve_mib < 0) throw std::runtime_error("FNX_ARENA_RESERVE_MIB: want MiB >= 0, got " + std::to_string(reserve_mib));
        const size_t reserve = (size_t) reserve_mib << 20;
        // a card with less free VRAM than the slots, the reserve and the smallest own pool (two cards, another process
        // on it, a leak): the coldest experts that many slots' worth go to RAM, placed again, and the engine goes on.
        // Too few slots left for a window is still an error (Model::place_experts says so)
        for (int round = 0;; ++round) {
            int more = 0;
            size_t short_mib = 0;
            for (int c = 0; c < NCARD; ++c) {
                const ExpertCache& ec = m.cards[c].ec;
                if (ec.arena_pool < 0) throw std::runtime_error("FNX_ARENA: card " + std::to_string(c) + " has no arena pool");
                ck(cudaSetDevice(m.cards[c].dev), "cudaSetDevice");
                size_t fr = 0, tot = 0;
                ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
                const size_t sb = ec.slot_bytes[ec.arena_pool],
                             need = (size_t) ec.n[ec.arena_pool] * sb + reserve + (size_t) (extra_pages + 1) * eng_kvp_page(c, kvp_slots_) * sizeof(uint16_t) +
                                    2 * pf_stage_bytes(c);
                if (fr < need) {   // 256 MiB more than short, so the next engine's few MiB of drift place nothing again
                    more = std::max(more, (int) ((need - fr + (256u << 20) + sb - 1) / sb));
                    short_mib = std::max(short_mib, (need - fr) >> 20);
                }
            }
            if (!more) break;
            if (round == 8) throw std::runtime_error("FNX_ARENA: VRAM still short after placing the experts again 8 times");
            // two 32 GB cards are short by design; on three or more the experts fit unless something else holds VRAM
            std::fprintf(stderr, "slenderengine: VRAM short by %zu MiB on a card%s: %d more of the coldest experts to RAM\n", short_mib,
                         NCARD >= 3 ? " (another process on it?)" : "", more);
            m.free_experts();
            m.ram_extra += more;
            m.place_experts();
        }
        prefill_stages();
        for (int c = 0; c < NCARD; ++c) {
            const ExpertCache& ec = m.cards[c].ec;
            if (ec.arena_pool < 0) throw std::runtime_error("FNX_ARENA: card " + std::to_string(c) + " has no arena pool");
            ck(cudaSetDevice(m.cards[c].dev), "cudaSetDevice");
            size_t fr = 0, tot = 0;
            ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
            const size_t slots = (size_t) ec.n[ec.arena_pool] * ec.slot_bytes[ec.arena_pool], page = eng_kvp_page(c, kvp_slots_) * sizeof(uint16_t);
            const int fit = fr > slots + reserve ? (int) ((fr - slots - reserve) / page) : 0;
            if (fit <= extra_pages)
                throw std::runtime_error("FNX_ARENA: card " + std::to_string(c) + " has " + std::to_string(fr >> 20) + " MiB free: the arena's " +
                                         std::to_string(slots >> 20) + " MiB of slots, " + std::to_string(reserve >> 20) +
                                         " MiB in reserve (FNX_ARENA_RESERVE_MIB) and the lanes' blocks do not fit");
            n_pages = std::min(n_pages, fit);
        }
        if (env_raw("FNX_ARENA_BASE_PAGES")) {
            const long long want = env_int("FNX_ARENA_BASE_PAGES", 0);
            if (want <= extra_pages || want > n_pages)
                throw std::runtime_error("FNX_ARENA_BASE_PAGES: want " + std::to_string(extra_pages + 1) + " to " + std::to_string(n_pages) +
                                         " (the lanes' blocks take " + std::to_string(extra_pages) + ")");
            n_pages = (int) want;
        }
        arena_base_ = arena_w_ = n_pages;
        arena_cap_ = INT32_MAX;
        for (int c = 0; c < NCARD; ++c) {
            const ExpertCache& ec = m.cards[c].ec;
            const int p = ec.arena_pool, keep = 2 * MAXT * TOPK;
            const size_t page = eng_kvp_page(c, kvp_slots_) * sizeof(uint16_t);
            const size_t room = (size_t) (ec.n[p] - keep) * ec.slot_bytes[p] + (arena_slot_off(c) - (size_t) n_pages * page);
            arena_cap_ = std::min(arena_cap_, n_pages + (int) (room / page));
        }
    } else {
        prefill_stages();
        // Elastic full-VRAM KV pool sizing (SLENDER_KV_POOL_FILL=1, default ON for NCARD >= 2 && !m.arena):
        // Fill all remaining spare VRAM (minus 1024 MiB/card safety reserve for CUDA graphs, cuBLAS, and Tier-1
        // VRAM park recurrent state buffers) with KV pages instead of leaving 24-30 GiB stranded idle.
        const bool pool_fill = env_int("FNX_KV_POOL_FILL", (NCARD >= 2 && !m.arena) ? 1 : 0) != 0;
        if (pool_fill) {
            const long long reserve_mib = env_int("FNX_KV_POOL_RESERVE_MIB", 1024);
            const size_t base_reserve = (size_t) (std::max<long long>(256, reserve_mib)) << 20;
            const size_t ring_bytes = (size_t) qsa_ring_rows() * 128 * sizeof(uint16_t);
            const int extra_lanes = std::max(lanes, 1) - 1;
            int fit_min = INT32_MAX;
            size_t free_min = SIZE_MAX;
            for (int c = 0; c < NCARD; ++c) {
                ck(cudaSetDevice(m.cards[c].dev), "cudaSetDevice");
                size_t fr = 0, tot = 0;
                ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
                free_min = std::min(free_min, fr);
                size_t lane_bytes = 0;
                if (decouple_lane_state_ && extra_lanes > 0) {
                    const CardW& w = m.cards[c];
                    size_t lb = (size_t) 9 * D * 4 + ring_bytes + 256 * 64;
                    for (int l = 0; l < NL; ++l)
                        lb += is_attn(l) ? ring_bytes : (size_t) w.nv() * HS * HS * 4 + (size_t) 2 * 3 * w.conv_ch() * 4;
                    lane_bytes = (size_t) extra_lanes * lb;
                }
                const size_t reserve = base_reserve + lane_bytes;
                const size_t page_b = eng_kvp_page(c, kvp_slots_) * sizeof(uint16_t) +
                                      sizeof(int) * (size_t) std::max(lanes, 1);
                const int fit = (fr > reserve && page_b > 0) ? (int) ((fr - reserve) / page_b) : 0;
                fit_min = std::min(fit_min, fit);
            }
            if (fit_min > n_pages) {
                const int old_pages = n_pages;
                n_pages = fit_min;
                std::fprintf(stderr,
                             "slenderengine: elastic KV pool fill: %d -> %d pages (%d tokens %s all-VRAM, kvp_slots=%d, reserve %lld MiB/card, min free %zu MiB)\n",
                             old_pages, n_pages, n_pages * KVP_POS,
                             kv_fmt() == KV_NVFP4 ? "nvfp4" : (kv_fmt() == KV_Q8 ? "int8" : "f16"),
                             kvp_slots_, reserve_mib, free_min >> 20);
            }
        }
    }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf* b = cb_[c];
        ck(cudaSetDevice(b->dev), "cudaSetDevice");
        // the K/V pool and lane 0's page table (pages taken as it grows); with an arena the pool is its start and
        // n_pages counts the pages it can grow to
        if (m.arena) {
            ExpertCache& ec = m.cards[c].ec;
            const int p = ec.arena_pool;
            b->n_pages = arena_cap_;
            char* region = (char*) dalloc<uint8_t>(arena_slot_off(c) + (size_t) ec.n[p] * ec.slot_bytes[p]);
            b->pool = (uint16_t*) region;
            ec.pool[p] = region + arena_slot_off(c);
            m.cards[c].bytes += (size_t) ec.n[p] * ec.slot_bytes[p];
            arena_fill(c, b->st);
            size_t fr = 0, tot = 0;
            ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
            std::fprintf(stderr, "slenderengine: arena: card %d: %zu MiB free after its arena\n", c, fr >> 20);
        } else {
            b->n_pages = n_pages;
            b->pool = dalloc<uint16_t>((size_t) b->n_pages * eng_kvp_page(c, kvp_slots_));
        }
        b->pt = dalloc<int>((size_t) b->n_pages);
        b->pg.pt = b->pt;
        b->pg.page = eng_kvp_page(c, kvp_slots_);
        b->pg.rows = eng_kvp_rows(c);
        b->pg.q8 = (int) kv_fmt();
        b->pg.hshard = qsa_hshard_eff() ? 1 : (qsa_pix2d() ? 2 : 0);
        const size_t kv_halves = eng_kvp_rows_halves(c, kv_fmt());
        for (int l = 0, slot = 0; l < NL; ++l)
            if (is_attn(l)) {
                b->kc[l] = b->pool + (size_t) slot * eng_kvp_slot(c);
                b->vc[l] = b->kc[l] + kv_halves;
                b->qsa_pooled[l] = b->kc[l] + 2 * kv_halves;
                ++slot;
            }
        {   // lane 0: the buffers above
            LaneDev L;
            L.pt = b->pt;
            L.S = b->S;
            L.chist = b->chist;
            L.rec_S_dev = b->rec_S_dev;
            L.ple_hist = b->ple_hist;
            L.ring = b->qsa_ring;
            L.ctl = dalloc<int>(2);
            b->lanes.push_back(L);
        }
    }
    for (CardBuf* b : cb_) { ck(cudaSetDevice(b->dev), "set"); ck(cudaDeviceSynchronize(), "init sync"); }
    lanes_.emplace_back();
    for (int i = m.arena ? arena_base_ : cb_[0]->n_pages; i-- > 0;) free_pages_.push_back(i);   // taken from the back: low pages first
    vram_return_cb_ = std::make_shared<std::function<void(const std::vector<int>&)>>(
        [this](const std::vector<int>& pgs) {
            if (pgs.empty()) return;
            free_pages_.insert(free_pages_.end(), pgs.begin(), pgs.end());
            std::sort(free_pages_.begin(), free_pages_.end(), std::greater<int>());
        });
    {
        // Reusable Tier-1 VRAM recurrent-state slab pool (eliminates ~1 ms cudaMalloc/cudaFree per conversation switch).
        auto rpool = std::make_shared<VramRecPool>();
        rpool->devs.resize(NCARD);
        for (int c = 0; c < NCARD; ++c) rpool->devs[(size_t) c] = cb_[c]->dev;
        vram_rec_pool_ = rpool;
        vram_rec_return_cb_ = std::make_shared<std::function<void(std::vector<void*>&, const std::vector<size_t>&)>>(
            [rpool](std::vector<void*>& ptrs, const std::vector<size_t>& sizes) {
                rpool->release(ptrs, sizes);
            });
        if (vram_park_enabled()) {
            constexpr int CJ = 2 * NL + HIST_JOBS;
            if (!h_.commit_jobs) h_.commit_jobs = halloc<CopyJob>((size_t) NCARD * CJ);
            for (CardBuf* b : cb_) {
                if (!b->commit_jobs) {
                    ck(cudaSetDevice(b->dev), "set");
                    b->commit_jobs = dalloc<CopyJob>(CJ);
                    ck(cudaEventCreateWithFlags(&b->commit_ev, cudaEventDisableTiming), "commit event");
                    own_event(b->commit_ev);
                }
            }
        }
    }
    if (m.arena) {
        std::string per;
        for (int c = 0; c < NCARD; ++c) {
            const ExpertCache& ec = m.cards[c].ec;
            const int p = ec.arena_pool;
            char buf[96];
            std::snprintf(buf, sizeof buf, "%s%d x %.2f MiB (%.1f GiB)", c ? ", " : "", ec.n[p], ec.slot_bytes[p] / 1048576.0,
                          (double) ec.n[p] * ec.slot_bytes[p] / (1ull << 30));
            per += buf;
        }
        std::fprintf(stderr, "slenderengine: arena: the K/V pool's own %d pages (%d positions), up to %d (%d positions) by lending the slots of %s\n",
                     arena_base_, arena_base_ * KVP_POS, arena_cap_, arena_cap_ * KVP_POS, per.c_str());
    }
    if (qsa_kv_hshard()) {
        std::fprintf(stderr, "slenderengine: QSA KV+Q head sharding active (TP%d: %d KV head + %d Q heads/card, 0 attention P2P merges)\n",
                     NCARD, m.cards[0].nkv, m.cards[0].nq);
    } else if (qsa_pix2d()) {
        std::fprintf(stderr, "slenderengine: QSA 2D PIX-Pair sharding active (TP4: 1 KV head + %d Q heads/pair, 2-way seq shard, 0%% KV dup, 1-hop PIX merge, pix_peer=(%d,%d))\n",
                     NQH / NKVH, pix_peer_[0], pix_peer_[2]);
    } else if (qsa_hshard()) {
        std::fprintf(stderr, "slenderengine: QSA Q-head sharding active (FNX_QSA_HSHARD=1: %d Q heads/card, replicated KV, 0 attention P2P merges)\n",
                     m.cards[0].nq);
    }
    if (env_raw("FNX_RING_TAG_START")) {
        const long long v = env_int("FNX_RING_TAG_START", 0);
        if (v < 1 || v >= (long long) TAG_END)
            throw std::runtime_error("FNX_RING_TAG_START: want 1.." + std::to_string(TAG_END - 1) + ", got " + std::to_string(v));
        tag_max_ = (unsigned) v;
    }
    if (ragged_batch_on()) rag_init();
}

void Engine::clear_rings() {
    split_while_t1_stop(this);
    for (CardBuf* b : cb_) { ck(cudaSetDevice(b->dev), "set"); ck(cudaDeviceSynchronize(), "ring clear sync"); }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        ck(cudaSetDevice(b.dev), "set");
        ck(cudaMemset(b.ring.in, 0, ring_in_words(MAXT) * sizeof(unsigned long long)), "ring clear");
        ck(cudaMemset(b.ring.ag, 0, ring_ag_words(MAXT) * sizeof(unsigned long long)), "ring clear");
        if (b.ring.pk) {
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
            constexpr size_t pk_bytes = ring_pk_total_bytes();
#else
            constexpr size_t pk_bytes = (size_t) 2 * NCARD * MAXT * (N / 2) * sizeof(unsigned long long);
#endif
            ck(cudaMemset(b.ring.pk, 0, pk_bytes), "ring clear");
        }
        if (b.ring.hc_pk && hc_mailbox_bytes() > 0)
            ck(cudaMemset(b.ring.hc_pk, 0, hc_mailbox_bytes()), "hc_pk clear");
        if (b.ring.rtr_pk && rtr_mailbox_bytes() > 0)
            ck(cudaMemset(b.ring.rtr_pk, 0, rtr_mailbox_bytes()), "rtr_pk clear");
        ck(cudaMemset(b.att_ring.in, 0, att_ring_words() * sizeof(unsigned long long)), "ring clear");
        if (!pf_.empty()) pf_clear_ring(c);
    }
    split_p2p_argmax_clear(this);
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    ple_p2p::clear_flags(this);
#endif
    for (CardBuf* b : cb_) { ck(cudaSetDevice(b->dev), "set"); ck(cudaDeviceSynchronize(), "ring clear sync"); }
    std::fprintf(stderr, "slenderengine: ring tags reached %u: the rings' buffers cleared, tags start again\n", tag_max_);
    tag_max_ = 1;
}

void Engine::tags_room(unsigned n) {
    if (tag_max_ + n + 1u >= TAG_END) clear_rings();
}

// an arena's K/V pool grows by at least this many pages a lend (64: ~12k positions f16), so lends stay rare
constexpr int ARENA_STEP = 64;

size_t Engine::arena_slot_off(int c) const {
    return ((size_t) arena_base_ * eng_kvp_page(c, kvp_slots_) * sizeof(uint16_t) + 255) & ~(size_t) 255;
}

// the arena pool as loaded: the slot tables back to the model's first assignment (an earlier engine in this process
// lent, reclaimed and replaced slots), every expert of the pool's layers at its host copy, then each slot's expert
// copied in from it
void Engine::arena_fill(int c, cudaStream_t st) {
    ExpertCache& ec = m_.cards[c].ec;
    const CardW& w = m_.cards[c];
    const int p = ec.arena_pool;
    // only the arena pool's part: the other pools' slots keep what an earlier engine copied into them, and their
    // tables say so
    const int s0 = ec.s0[p], n = ec.n[p];
    ck(cudaMemcpy(ec.owner + s0, w.ec_owner0.data() + s0, (size_t) n * sizeof(int), cudaMemcpyHostToDevice), "arena: owners");
    std::vector<int> slot_of((size_t) NL * NEXP);
    ck(cudaMemcpy(slot_of.data(), ec.slot_of, slot_of.size() * sizeof(int), cudaMemcpyDeviceToHost), "arena: slots");
    for (int l = 0; l < NL; ++l)
        if (ec.pool_of[l] == p)
            for (int e = 0; e < NEXP; ++e) slot_of[(size_t) l * NEXP + e] = w.ec_slot0[(size_t) l * NEXP + e];
    ck(cudaMemcpy(ec.slot_of, slot_of.data(), slot_of.size() * sizeof(int), cudaMemcpyHostToDevice), "arena: slots");
    ck(cudaMemset(ec.ref + s0, 0, (size_t) n), "arena: refs");
    ck(cudaMemcpy(ec.hand + p, &ec.s0[p], sizeof(int), cudaMemcpyHostToDevice), "arena: hand");
    ck(cudaMemset(ec.lent + p, 0, sizeof(int)), "arena: lent");
    const std::vector<int> owner(w.ec_owner0.begin() + s0, w.ec_owner0.begin() + s0 + n);
    std::vector<const char*> epg((size_t) NL * NEXP), epd(epg.size());
    ck(cudaMemcpy(epg.data(), ec.ep_gu, epg.size() * sizeof(char*), cudaMemcpyDeviceToHost), "arena: tables");
    ck(cudaMemcpy(epd.data(), ec.ep_dn, epd.size() * sizeof(char*), cudaMemcpyDeviceToHost), "arena: tables");
    for (int l = 0; l < NL; ++l)
        if (ec.pool_of[l] == p)
            for (int e = 0; e < NEXP; ++e) {
                const size_t i = (size_t) l * NEXP + e;
                epg[i] = w.ec_host_gu[i];
                epd[i] = w.ec_host_dn[i];
            }
    // the slots' experts in one kernel reading their host copies (a copy call each ran the cards one after another)
    std::vector<int> list{n};
    for (int s = 0; s < ec.n[p]; ++s) {
        const int i = owner[(size_t) s];
        char* at = ec.pool[p] + (size_t) s * ec.slot_bytes[p];
        epg[(size_t) i] = at;
        epd[(size_t) i] = at + ec.dn_off[p];
        list.push_back(i);
    }
    int* dlist = dalloc<int>(list.size());
    ck(cudaMemcpy(dlist, list.data(), list.size() * sizeof(int), cudaMemcpyHostToDevice), "arena: fill list");
    cache_copy(ec, p, dlist, st);
    ck(cudaMemcpyAsync(ec.ep_gu, epg.data(), epg.size() * sizeof(char*), cudaMemcpyHostToDevice, st), "arena: tables");
    // no wait here: the cards fill at once, and the constructor syncs every card before the engine is used (the tables
    // come from pageable vectors, copied out before cudaMemcpyAsync returns)
    ck(cudaMemcpyAsync(ec.ep_dn, epd.data(), epd.size() * sizeof(char*), cudaMemcpyHostToDevice, st), "arena: tables");
}

int Engine::arena_slots_for(int c, int w) const {
    const ExpertCache& ec = m_.cards[c].ec;
    const int64_t need = (int64_t) w * (int64_t) (eng_kvp_page(c, kvp_slots_) * sizeof(uint16_t)) - (int64_t) arena_slot_off(c);
    if (need <= 0) return 0;
    const int64_t sb = (int64_t) ec.slot_bytes[ec.arena_pool];
    return (int) ((need + sb - 1) / sb);
}

std::vector<int> Engine::arena_lent() const {
    std::vector<int> v;
    if (arena_cap_)
        for (int c = 0; c < NCARD; ++c) v.push_back(arena_slots_for(c, arena_w_));
    return v;
}

// slots [to, from) of card c's arena pool, just given back empty: each takes one of the pool's experts not in a slot,
// the hottest first (the profile's score), copied in from its host copy (the card idle). Nothing lent then means every
// expert is in a slot, which the plan's early return relies on (cache_plan, moe.cuh)
void Engine::arena_refill(int c, int from, int to) {
    ExpertCache& ec = m_.cards[c].ec;
    const CardW& w = m_.cards[c];
    const int p = ec.arena_pool, s0 = ec.s0[p];
    std::vector<int> slot_of((size_t) NL * NEXP);
    ck(cudaMemcpy(slot_of.data(), ec.slot_of, slot_of.size() * sizeof(int), cudaMemcpyDeviceToHost), "arena: slots");
    std::vector<int> out;   // the pool's experts not in a slot
    for (int l = 0; l < NL; ++l)
        if (ec.pool_of[l] == p)
            for (int e = 0; e < NEXP; ++e)
                if (slot_of[(size_t) l * NEXP + e] < 0) out.push_back(l * NEXP + e);
    std::stable_sort(out.begin(), out.end(), [&](int a, int b) { return m_.score[(size_t) a] > m_.score[(size_t) b]; });
    if (ec.arena_full && to == 0 && (int) out.size() > from)
        throw std::runtime_error("arena: " + std::to_string(out.size()) + " experts out of a slot, " + std::to_string(from) + " slots to take them");
    const int n = std::min((int) out.size(), from - to);
    std::vector<int> owner((size_t) (from - to), -1);
    std::vector<const char*> epg((size_t) NL * NEXP), epd(epg.size());
    ck(cudaMemcpy(epg.data(), ec.ep_gu, epg.size() * sizeof(char*), cudaMemcpyDeviceToHost), "arena: tables");
    ck(cudaMemcpy(epd.data(), ec.ep_dn, epd.size() * sizeof(char*), cudaMemcpyDeviceToHost), "arena: tables");
    for (int k = 0; k < n; ++k) {
        const int i = out[(size_t) k], s = to + k;
        const LayerW& L = w.L[(size_t) (i / NEXP)];
        char* at = ec.pool[p] + (size_t) s * ec.slot_bytes[p];
        ck(cudaMemcpy(at, w.ec_host_gu[(size_t) i], L.gu_e_stride, cudaMemcpyDefault), "arena: refill");
        ck(cudaMemcpy(at + ec.dn_off[p], w.ec_host_dn[(size_t) i], L.down_e_stride, cudaMemcpyDefault), "arena: refill");
        epg[(size_t) i] = at;
        epd[(size_t) i] = at + ec.dn_off[p];
        slot_of[(size_t) i] = s0 + s;
        owner[(size_t) k] = i;
    }
    ck(cudaMemcpy(ec.ep_gu, epg.data(), epg.size() * sizeof(char*), cudaMemcpyHostToDevice), "arena: tables");
    ck(cudaMemcpy(ec.ep_dn, epd.data(), epd.size() * sizeof(char*), cudaMemcpyHostToDevice), "arena: tables");
    ck(cudaMemcpy(ec.slot_of, slot_of.data(), slot_of.size() * sizeof(int), cudaMemcpyHostToDevice), "arena: slots");
    ck(cudaMemcpy(ec.owner + s0 + to, owner.data(), owner.size() * sizeof(int), cudaMemcpyHostToDevice), "arena: owners");
}

// lending: the slots' experts to RAM (their tables first), then K/V may write there; giving back: the pages are free,
// the slots come back and are filled again at once (arena_refill). Every card idle first: a window or a prompt pass in
// flight may read a slot being lent, or a page being given back
void Engine::arena_set(int w) {
    if (w == arena_w_) return;
    if (w < arena_base_ || w > arena_cap_) throw std::runtime_error("arena: top " + std::to_string(w) + " outside its range");
    const auto t0 = std::chrono::steady_clock::now();
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const ExpertCache& ec = m_.cards[c].ec;
        ck(cudaSetDevice(b.dev), "set");
        ck(cudaDeviceSynchronize(), "arena: cards idle");
        const int from = arena_slots_for(c, arena_w_), to = arena_slots_for(c, w);
        if (to > ec.n[ec.arena_pool] - 2 * MAXT * TOPK) throw std::runtime_error("arena: card " + std::to_string(c) + " would keep too few slots");
        arena_slots(ec, from, to, b.st);
        ck(cudaStreamSynchronize(b.st), "arena: slots");
        if (to < from) arena_refill(c, from, to);
    }
    if (w > arena_w_) {
        for (int pg = arena_w_; pg < w; ++pg) free_pages_.push_back(pg);
        // zeroed: they held expert weights, and the draft layer reads K/V it never wrote (batched windows skip it), which
        // as int8 rows and scales could be inf or NaN (the own pages only ever held finite K/V or zeros)
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(cb_[c]->dev), "set");
            const size_t page = eng_kvp_page(c, kvp_slots_) * sizeof(uint16_t);
            ck(cudaMemset((char*) cb_[c]->pool + (size_t) arena_w_ * page, 0, (size_t) (w - arena_w_) * page), "arena: zero");
        }
        arena_last_lend_ = std::chrono::steady_clock::now();
    } else {
        free_pages_.erase(std::remove_if(free_pages_.begin(), free_pages_.end(), [&](int pg) { return pg >= w; }), free_pages_.end());
    }
    std::sort(free_pages_.begin(), free_pages_.end(), std::greater<int>());
    const int old = arena_w_;
    arena_w_ = w;
    const std::vector<int> now = arena_lent();
    std::string per;
    double gib = 0;
    for (int c = 0; c < NCARD; ++c) {
        const ExpertCache& ec = m_.cards[c].ec;
        per += (c ? " / " : "") + std::to_string(now[(size_t) c]);
        gib = std::max(gib, (double) now[(size_t) c] * ec.slot_bytes[ec.arena_pool] / (1ull << 30));
    }
    std::fprintf(stderr, "slenderengine: arena: K/V pool %d -> %d pages (own %d, at most %d); slots lent %s (up to %.2f GiB of a card's experts in RAM), in %.1f ms\n",
                 old, w, arena_base_, arena_cap_, per.c_str(), gib,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

void Engine::arena_reclaim(double hold_s) {
    if (!arena_cap_ || arena_w_ == arena_base_) return;
    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - arena_last_lend_).count() < hold_s) return;
    int top = arena_base_;
    for (const LaneHost& L : lanes_)
        for (int pg : L.pages) top = std::max(top, pg + 1);
    if (top < arena_w_) arena_set(top);
}

// FNX_ARENA_CHURN=1 (a test): before every window, ARENA_STEP more pages lent and the pool's top then given back to the
// highest page in use (those slots refilled), so lending and giving back run beside every kind of window
void Engine::arena_churn() {
    static const bool on = env_flag("FNX_ARENA_CHURN");
    if (!on || !arena_cap_) return;
    int top = arena_base_;
    for (const LaneHost& L : lanes_)
        for (int pg : L.pages) top = std::max(top, pg + 1);
    arena_set(std::min(arena_cap_, std::max(arena_w_, top) + ARENA_STEP));
    arena_set(top);
}

void Engine::ensure_pages(int n_pos) { ensure_pages_of(cur_, n_pos); }

void Engine::ensure_pages_of(int lane, int n_pos) {
    LaneHost& L = lanes_[(size_t) lane];
    const int need = n_pos / KVP_POS + 1;   // the page of position n_pos too: a block's pooled key can sit one page on
    if (need > cb_[0]->n_pages) throw Refused("context full: " + std::to_string(n_pos) + " positions");
    const size_t had = L.pages.size();
    // with an arena, slots lent for what the free pages lack: at least ARENA_STEP pages at a time
    if (const int short_by = need - (int) had - (int) free_pages_.size(); short_by > 0 && arena_w_ < arena_cap_)
        arena_set(std::min(arena_cap_, arena_w_ + std::max(short_by, ARENA_STEP)));
    // Spill LRU Tier-1 VRAM-parked conversations to host RAM before invoking on_pool_short.
    if (const int short_by = need - (int) had - (int) free_pages_.size(); short_by > 0 && on_vram_park_short) {
        on_vram_park_short(short_by);
    }
    if (const int short_by = need - (int) had - (int) free_pages_.size(); short_by > 0 && on_pool_short && !in_pool_short_ && pending_.empty()) {
        const int was = cur_;
        in_pool_short_ = true;
        try {
            on_pool_short(lane, short_by);
        } catch (...) {
            in_pool_short_ = false;
            throw;
        }
        in_pool_short_ = false;
        if (cur_ != was) throw std::runtime_error("on_pool_short left lane " + std::to_string(cur_) + " current, not " + std::to_string(was));
    }
    // all the pages or none: a lane holding pages its device page table lacks would write K/V through stale entries
    if (need - (int) had > (int) free_pages_.size())
        throw Refused("the K/V pool is full (" + std::to_string(n_pos) + " positions on this lane, " + std::to_string(need - (int) had) +
                      " more pages wanted, " + std::to_string(free_pages_.size()) + " free)");
    while ((int) L.pages.size() < need) {
        L.pages.push_back(free_pages_.back());
        free_pages_.pop_back();
    }
    if (L.pages.size() == had) return;
    split_while_t1_stop(this);
    for (CardBuf* b : cb_) {
        ck(cudaSetDevice(b->dev), "set");
        ck(cudaMemcpy(b->lanes[(size_t) lane].pt + had, L.pages.data() + had, (L.pages.size() - had) * sizeof(int), cudaMemcpyHostToDevice),
           "page table");
    }
}

std::vector<unsigned long long> Engine::probe_counts() const {
    const CardBuf& b = *cb_[0];
    if (!b.probe_cnt) return {};
    std::vector<unsigned long long> v(7);
    ck(cudaSetDevice(b.dev), "set");
    ck(cudaMemcpy(v.data(), b.probe_cnt, 7 * sizeof(unsigned long long), cudaMemcpyDeviceToHost), "probe counts");
    return v;
}

std::vector<unsigned> Engine::route_counts() const {
    const CardBuf& b = *cb_[0];
    if (!b.route_cnt) return {};
    std::vector<unsigned> v((size_t) 2 * NL * NEXP);
    ck(cudaSetDevice(b.dev), "set");
    ck(cudaMemcpy(v.data(), b.route_cnt, v.size() * sizeof(unsigned), cudaMemcpyDeviceToHost), "route counts");
    return v;
}

std::vector<unsigned> Engine::route_trace(size_t from) const {
    const CardBuf& b = *cb_[0];
    if (!b.route_trace) return {};
    unsigned long long n = 0;
    ck(cudaSetDevice(b.dev), "set");
    ck(cudaMemcpy(&n, b.route_trace_len, sizeof n, cudaMemcpyDeviceToHost), "route trace length");
    if (n > b.route_trace_cap) throw std::runtime_error("FNX_ROUTE_TRACE: " + std::to_string(n) + " picks, room for " +
                                                         std::to_string(b.route_trace_cap) + ": raise it");
    if (from >= n) return {};
    std::vector<unsigned> v((size_t) (n - from));
    std::memcpy(v.data(), b.route_trace + from, v.size() * sizeof(unsigned));
    return v;
}

std::vector<int> Engine::graph_key(const std::vector<int>& lanes) const {
    std::vector<int> k(lanes);
    for (int l : lanes) k.push_back(cb_[0]->lanes[(size_t) l].mrope != nullptr);
    k.push_back(cache_live());
#if !FNX_HIP && !FNX_27B
    k.push_back(head_screen_on_ ? 1 : 0);
#endif
    return k;
}

// a lane's states on each card, carved from a run of pool pages: recurrent states, conv histories (two halves), the
// PLE history, the QSA raw-key rings (every attention layer's and the draft layer's)
int Engine::lane_block_pages() const {
    if (decouple_lane_state_) return 0;
    const size_t ring_bytes = (size_t) qsa_ring_rows() * 128 * sizeof(uint16_t);
    int n = 0;   // the most any card needs (pages differ in size between cards)
    for (int c = 0; c < NCARD; ++c) {
        const CardW& w = m_.cards[c];
        size_t bytes = (size_t) 9 * D * 4 + ring_bytes + 256 * 64;   // the PLE history, the draft layer's ring, alignment
        for (int l = 0; l < NL; ++l)
            bytes += is_attn(l) ? ring_bytes : (size_t) w.nv() * HS * HS * 4 + (size_t) 2 * 3 * w.conv_ch() * 4;
        const size_t page = eng_kvp_page(c, kvp_slots_) * sizeof(uint16_t);
        n = std::max(n, (int) ((bytes + page - 1) / page));
    }
    return n;
}

int Engine::add_lane() {
    if (!pending_.empty() || !rows_pending_.lanes.empty()) throw std::runtime_error("add_lane: a window is not committed");
    const size_t ring_bytes = (size_t) qsa_ring_rows() * 128 * sizeof(uint16_t);
    auto page_bytes = [&](int c) { return eng_kvp_page(c, kvp_slots_) * sizeof(uint16_t); };
    int start = -1;
    const int n = lane_block_pages();
    if (!decouple_lane_state_) {
        // a run of n free pages, highest first
        std::vector<int> fr(free_pages_);
        std::sort(fr.begin(), fr.end());
        for (int i = (int) fr.size() - n; i >= 0; --i)
            if (fr[(size_t) i + n - 1] - fr[(size_t) i] == n - 1) {
                start = fr[(size_t) i];
                break;
            }
        // an arena lends the run at its top (a lane's block stays as long as the engine: those slots stay lent)
        if (start < 0 && arena_w_ + n <= arena_cap_) {
            start = arena_w_;
            arena_set(arena_w_ + n);
            std::fprintf(stderr, "slenderengine: arena: lane %zu's block at pages %d..%d, lent for good (no run of %d free pages below)\n", lanes_.size(),
                         start, start + n - 1, n);
        }
        if (start < 0) throw std::runtime_error("add_lane: no run of " + std::to_string(n) + " free pages in the K/V pool");
        free_pages_.erase(std::remove_if(free_pages_.begin(), free_pages_.end(), [&](int p) { return p >= start && p < start + n; }),
                          free_pages_.end());
    }
    LaneHost h;
    h.block0 = start;
    h.block_n = n;
    lanes_.push_back(h);
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        ck(cudaSetDevice(b.dev), "set");
        char* at = nullptr;
        if (decouple_lane_state_) {
            auto align256 = [](size_t v) { return (v + 255u) & ~size_t{255u}; };
            size_t need_bytes = align256((size_t) 9 * D * 4) + align256(ring_bytes);
            for (int l = 0; l < NL; ++l) {
                if (is_attn(l)) need_bytes += align256(ring_bytes);
                else need_bytes += align256((size_t) w.nv() * HS * HS * 4) + align256((size_t) 2 * 3 * w.conv_ch() * 4);
            }
            at = (char*) dalloc<uint8_t>(need_bytes);
        } else {
            at = (char*) (b.pool + (size_t) start * eng_kvp_page(c, kvp_slots_));
            ck(cudaMemset(at, 0, (size_t) n * page_bytes(c)), "lane block");
        }
        auto take = [&](size_t bytes) {
            char* p = at;
            at += (bytes + 255) & ~(size_t) 255;
            return p;
        };
        LaneDev L;
        L.pt = dalloc<int>((size_t) b.n_pages);
        L.S.assign(NL, nullptr);
        L.chist.assign(NL, nullptr);
        L.ring.assign(NL, nullptr);
        std::vector<float*> rec_S_host;
        for (int l = 0; l < NL; ++l) {
            if (is_attn(l)) {
                L.ring[l] = (uint16_t*) take(ring_bytes);
            } else {
                L.S[l] = (float*) take((size_t) w.nv() * HS * HS * 4);
                rec_S_host.push_back(L.S[l]);
                L.chist[l] = (float*) take((size_t) 2 * 3 * w.conv_ch() * 4);
            }
        }
        if (recover_ssm_ && !rec_S_host.empty()) {
            L.rec_S_dev = dalloc<float*>(rec_S_host.size());
            ck(cudaMemcpy(L.rec_S_dev, rec_S_host.data(), rec_S_host.size() * sizeof(float*), cudaMemcpyHostToDevice), "lane rec_S_dev");
        }
        L.ple_hist = (float*) take((size_t) 9 * D * 4);
        L.mtp_ring = (uint16_t*) take(ring_bytes);
        L.ctl = dalloc<int>(2);
        b.lanes.push_back(L);
    }
    return (int) lanes_.size() - 1;
}

// the token rows into each of the HC streams, and the PLE rows
void Engine::embed_into(int r, int k, int p0, const std::function<int(int)>& tok_at, const char*) {
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    static const bool need_mapped_in = env_int("FNX_WHILE_T1", 0) != 0;
    if (!h_.ple) h_.ple = need_mapped_in ? hxalloc<float>((size_t) MAXT * N) : halloc<float>((size_t) MAXT * N);
#else
    if (!h_.ple) h_.ple = halloc<float>((size_t) MAXT * N);
#endif
    std::vector<float> emb((size_t) k * N);
    embed_rows(p0, k, tok_at, emb.data(), h_.ple + (size_t) r * N);
    for (int j = 0; j < k; ++j)
        for (int c = 0; c < HC; ++c) std::memcpy(h_.R0 + (size_t) (r + j) * D + c * N, emb.data() + (size_t) j * N, N * sizeof(float));
}

void Engine::rows_upload(CardBuf& b, int T) {
    ck(cudaMemcpyAsync(b.R, h_.R0, (size_t) T * D * 4, cudaMemcpyHostToDevice, b.st), "R0");
    ck(cudaMemcpyAsync(b.ple_emb, h_.ple, (size_t) T * N * 4, cudaMemcpyHostToDevice, b.st), "ple");
}

void Engine::embed_rows(int p0, int T, const std::function<int(int)>& tok_at_cell, float* emb, float* ple) const {
    if (!split_in_verify_t1()) split_while_t1_stop(this);
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    if (ple_p2p::cpu_embed_on(cb_)) {
        ple_p2p::embed_rows_fast(m_, lanes_[(size_t) cur_].images, lora_, p0, T, tok_at_cell, emb, ple);
        return;
    }
#endif
    std::memset(ple, 0, (size_t) T * N * sizeof(float));
    static const int8_t kv4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    const Tensor& pt = *m_.ple_table;
    const size_t prb = pt.row_bytes();
    // the PLE n-grams read an image cell as the model's image token
    const auto tok_at = [&](int q) -> int64_t {
        const int t = tok_at_cell(q);
        return t >= IMAGE_TOK ? m_.ple_image : t;
    };
    for (int t = 0; t < T; ++t) {
        const int p = p0 + t;
        embed_token(tok_at_cell(p), p, emb + (size_t) t * N);
        // PLE rows: n-grams of this token and the PLE_ORDERS - 1 before it (EOS / sequence start cut the window)
        int64_t ctx[PLE_ORDERS];
        ctx[0] = tok_at(p);
        bool cut = false;
        for (int s = 1; s < PLE_ORDERS; ++s) {
            const int q = p - s;
            const int64_t tk = q >= 0 ? tok_at(q) : -1;
            cut = cut || tk < 0 || tk == m_.ple_eos;
            ctx[s] = cut ? m_.ple_eos : tk;
        }
        for (int n = 2; n <= PLE_ORDERS; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * m_.ple_mult[0];
            for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * m_.ple_mult[j];
            for (int gi = 0; gi < 8; ++gi) {
                const int h = (n - 2) * 8 + gi;
                const uint64_t r = mixed % m_.ple_vocab[h] + m_.ple_off[h];
                const uint8_t* src = pt.data + r * prb;
                float* dst_row = &ple[(size_t) t * N + h * PLE_DIM];
                switch (pt.type) {
                    case T_F32:
                        std::memcpy(dst_row, src, (size_t) PLE_DIM * sizeof(float));
                        break;
                    case T_F16:
                        for (int j = 0; j < PLE_DIM; ++j) {
                            uint16_t u;
                            std::memcpy(&u, src + (size_t) j * 2, 2);
                            dst_row[j] = h2f(u);
                        }
                        break;
                    case T_BF16:
                        for (int j = 0; j < PLE_DIM; ++j) {
                            uint16_t u16;
                            std::memcpy(&u16, src + (size_t) j * 2, 2);
                            const uint32_t u32 = (uint32_t) u16 << 16;
                            std::memcpy(&dst_row[j], &u32, 4);
                        }
                        break;
                    case T_Q8_0:
                        for (int b = 0; b < PLE_DIM / 32; ++b) {
                            const uint8_t* p_blk = src + (size_t) b * 34;
                            uint16_t dh;
                            std::memcpy(&dh, p_blk, 2);
                            const float d = h2f(dh);
                            float* dst = dst_row + b * 32;
                            for (int j = 0; j < 32; ++j) dst[j] = d * (float) (int8_t) p_blk[2 + j];
                        }
                        break;
                    case T_IQ4_NL:
                        for (int b = 0; b < PLE_DIM / 32; ++b) {
                            const uint8_t* p_blk = src + (size_t) b * 18;
                            uint16_t dh;
                            std::memcpy(&dh, p_blk, 2);
                            const float d = h2f(dh);
                            const uint8_t* qs = p_blk + 2;
                            float* dst = dst_row + b * 32;
                            for (int j = 0; j < 16; ++j) {
                                dst[j] = d * kv4[qs[j] & 15];
                                dst[j + 16] = d * kv4[qs[j] >> 4];
                            }
                        }
                        break;
                    case T_Q4_0:
                        for (int b = 0; b < PLE_DIM / 32; ++b) {
                            const uint8_t* p_blk = src + (size_t) b * 18;
                            uint16_t dh;
                            std::memcpy(&dh, p_blk, 2);
                            const float d = h2f(dh);
                            const uint8_t* qs = p_blk + 2;
                            float* dst = dst_row + b * 32;
                            for (int j = 0; j < 16; ++j) {
                                dst[j] = d * (float) ((int) (qs[j] & 15) - 8);
                                dst[j + 16] = d * (float) ((int) (qs[j] >> 4) - 8);
                            }
                        }
                        break;
                    case T_Q4_1:
                        for (int b = 0; b < PLE_DIM / 32; ++b) {
                            const uint8_t* p_blk = src + (size_t) b * 20;
                            uint16_t dh, mh;
                            std::memcpy(&dh, p_blk, 2);
                            std::memcpy(&mh, p_blk + 2, 2);
                            const float d = h2f(dh), m = h2f(mh);
                            const uint8_t* qs = p_blk + 4;
                            float* dst = dst_row + b * 32;
                            for (int j = 0; j < 16; ++j) {
                                dst[j] = d * (float) (qs[j] & 15) + m;
                                dst[j + 16] = d * (float) (qs[j] >> 4) + m;
                            }
                        }
                        break;
                    case T_Q5_0:
                        for (int b = 0; b < PLE_DIM / 32; ++b) {
                            const uint8_t* p_blk = src + (size_t) b * 22;
                            uint16_t dh;
                            uint32_t qh;
                            std::memcpy(&dh, p_blk, 2);
                            std::memcpy(&qh, p_blk + 2, 4);
                            const float d = h2f(dh);
                            const uint8_t* qs = p_blk + 6;
                            float* dst = dst_row + b * 32;
                            for (int j = 0; j < 16; ++j) {
                                const int x0 = (int) (qs[j] & 15) | (int) (((qh >> j) & 1u) << 4);
                                const int x1 = (int) (qs[j] >> 4) | (int) (((qh >> (j + 16)) & 1u) << 4);
                                dst[j] = d * (float) (x0 - 16);
                                dst[j + 16] = d * (float) (x1 - 16);
                            }
                        }
                        break;
                    case T_Q5_1:
                        for (int b = 0; b < PLE_DIM / 32; ++b) {
                            const uint8_t* p_blk = src + (size_t) b * 24;
                            uint16_t dh, mh;
                            uint32_t qh;
                            std::memcpy(&dh, p_blk, 2);
                            std::memcpy(&mh, p_blk + 2, 2);
                            std::memcpy(&qh, p_blk + 4, 4);
                            const float d = h2f(dh), m = h2f(mh);
                            const uint8_t* qs = p_blk + 8;
                            float* dst = dst_row + b * 32;
                            for (int j = 0; j < 16; ++j) {
                                const int x0 = (int) (qs[j] & 15) | (int) (((qh >> j) & 1u) << 4);
                                const int x1 = (int) (qs[j] >> 4) | (int) (((qh >> (j + 16)) & 1u) << 4);
                                dst[j] = d * (float) x0 + m;
                                dst[j + 16] = d * (float) x1 + m;
                            }
                        }
                        break;
                    default:
                        throw std::runtime_error("slenderengine: unsupported PLE table type " + std::to_string(pt.type));
                }
            }
        }
    }
}

// a sequence's device state on one card, in a fixed order: (pointer, bytes) pieces
std::vector<std::pair<char*, size_t>> state_pieces(CardBuf& b, const CardW& w, bool mtp, int pos, bool kv, unsigned hist_half,
                                                   const std::vector<int>& pages) {
    std::vector<std::pair<char*, size_t>> v;
    const size_t ring_bytes = (size_t) qsa_ring_rows() * 128 * sizeof(uint16_t);
    for (int l = 0; l < NL; ++l) {
        if (is_attn(l)) {
            v.emplace_back((char*) b.qsa_ring[l], ring_bytes);
        } else {
            v.emplace_back((char*) b.S[l], (size_t) w.nv() * HS * HS * sizeof(float));
            v.emplace_back((char*) (b.chist[l] + (size_t) hist_half * 3 * w.conv_ch()), (size_t) 3 * w.conv_ch() * sizeof(float));
        }
    }
    v.emplace_back((char*) b.ple_hist, (size_t) 9 * D * sizeof(float));
    if (mtp) v.emplace_back((char*) b.mtp_qsa_ring, ring_bytes);
    // the pages holding positions 0 .. pos (every layer's K/V rows and pooled keys, the draft layer's too)
    if (kv)
        for (int i = 0; i <= pos / KVP_POS && i < (int) pages.size(); ++i)
            v.emplace_back((char*) (b.pool + (size_t) pages[(size_t) i] * b.pg.page), b.pg.page * sizeof(uint16_t));
    return v;
}

Engine::VramState::~VramState() {
    if (!dev_rec.empty()) {
        if (auto cb = return_rec_cb.lock()) {
            (*cb)(dev_rec, rec_bytes);
        }
        if (!dev_rec.empty()) {
            int prev_dev = -1;
            const bool had_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);
            for (size_t c = 0; c < dev_rec.size(); ++c) {
                if (dev_rec[c]) {
                    if (c < devs.size()) (void) cudaSetDevice(devs[c]);
                    (void) cudaFree(dev_rec[c]);
                    dev_rec[c] = nullptr;
                }
            }
            if (had_dev && prev_dev >= 0) (void) cudaSetDevice(prev_dev);
        }
    }
    if (!pages.empty()) {
        if (auto cb = return_pages_cb.lock()) (*cb)(pages);
        pages.clear();
    }
}

bool Engine::vram_park_enabled() const {
    return !m_.arena && (env_int("FNX_VRAM_PARK", NCARD >= 2 ? 1 : 0) != 0);
}

std::shared_ptr<Engine::VramState> Engine::park_vram() {
    if (!pending_.empty() || !rows_pending_.lanes.empty()) throw std::runtime_error("park_vram: a window is not committed");
    ensure_pages(pos_);
    const unsigned half = (tag_ + 1u) & 1u;
    std::vector<std::vector<std::pair<char*, size_t>>> pieces(NCARD);
    std::vector<size_t> rec_bytes(NCARD, 0);
    for (int c = 0; c < NCARD; ++c) {
        pieces[(size_t) c] = state_pieces(*cb_[c], m_.cards[c], mtp_ != nullptr, pos_, /*kv=*/false, half, {});
        size_t n = 0;
        for (const auto& p : pieces[(size_t) c]) n += p.second;
        rec_bytes[(size_t) c] = n;
    }
    auto vs = std::make_shared<VramState>();
    vs->tokens = history_;
    for (const Image& im : lanes_[(size_t) cur_].images)
        if (im.cell + im.n <= pos_) vs->images.push_back(Image{im.cell, im.n, im.nx, im.ny, nullptr});
    vs->lora_digest = lora_digest();
    vs->rec_bytes = rec_bytes;
    vs->devs.resize(NCARD);
    for (int c = 0; c < NCARD; ++c) vs->devs[(size_t) c] = cb_[c]->dev;
    vs->return_rec_cb = vram_rec_return_cb_;

    // Fast path: reuse a cached device recurrent-state slab (0 cudaMalloc, 0 cudaMemGetInfo -> < 0.35 ms total!).
    if (!vram_rec_pool_ || !vram_rec_pool_->try_acquire(rec_bytes, vs->dev_rec)) {
        vs->dev_rec.assign(NCARD, nullptr);
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(cb_[c]->dev), "park_vram set");
            size_t fr = 0, tot = 0;
            ck(cudaMemGetInfo(&fr, &tot), "park_vram meminfo");
            if (fr < rec_bytes[(size_t) c] + (256ull << 20)) return nullptr;   // keep >= 256 MiB headroom on every card
            void* p = nullptr;
            if (cudaMalloc(&p, rec_bytes[(size_t) c]) != cudaSuccess || !p) {
                cudaGetLastError();
                return nullptr;   // ~VramState cleans up partial allocations
            }
            vs->dev_rec[(size_t) c] = p;
        }
    }

    constexpr int CJ = 2 * NL + HIST_JOBS;
    if (!h_.commit_jobs) h_.commit_jobs = halloc<CopyJob>((size_t) NCARD * CJ);
    for (CardBuf* b : cb_) {
        if (!b->commit_jobs) {
            ck(cudaSetDevice(b->dev), "set");
            b->commit_jobs = dalloc<CopyJob>(CJ);
            ck(cudaEventCreateWithFlags(&b->commit_ev, cudaEventDisableTiming), "commit event");
            own_event(b->commit_ev);
        }
    }

    on_cards([&](int c) {
        CardBuf& b = *cb_[c];
        ck(cudaEventSynchronize(b.commit_ev), "park_vram commit table");
        CopyJob* jobs = static_cast<CopyJob*>(h_.commit_jobs) + (size_t) c * CJ;
        char* dst_base = static_cast<char*>(vs->dev_rec[(size_t) c]);
        size_t off = 0;
        int k = 0;
        bool all_aligned = ((int) pieces[(size_t) c].size() <= CJ);
        for (const auto& pc : pieces[(size_t) c]) {
            if (all_aligned && ((((uintptr_t) (dst_base + off) | (uintptr_t) pc.first | pc.second) & 15u) == 0)) {
                jobs[k++] = {dst_base + off, pc.first, pc.second};
            } else {
                all_aligned = false;
            }
            off += pc.second;
        }
        if (all_aligned && k > 0) {
            ck(cudaMemcpyAsync(b.commit_jobs, jobs, (size_t) k * sizeof(CopyJob), cudaMemcpyHostToDevice, b.st), "park_vram jobs");
            ck(cudaEventRecord(b.commit_ev, b.st), "park_vram ev");
            copy_many(b.commit_jobs, k, b.st);
        } else {
            off = 0;
            for (const auto& pc : pieces[(size_t) c]) {
                ck(cudaMemcpyAsync(dst_base + off, pc.first, pc.second, cudaMemcpyDeviceToDevice, b.st), "park_vram d2d");
                off += pc.second;
            }
        }
        ck(cudaStreamSynchronize(b.st), "park_vram sync");
    });

    // Detach physical KV page IDs in-place (zero bytes of KV copied!).
    vs->pages = std::move(lanes_[(size_t) cur_].pages);
    lanes_[(size_t) cur_].pages.clear();
    vs->return_pages_cb = vram_return_cb_;
    history_.clear();
    pos_ = 0;
    if (df2_) df2_forget(cur_);
    set_images({});
    return vs;
}

void Engine::restore_vram(VramState& vs) {
    if (!pending_.empty() || !rows_pending_.lanes.empty()) throw std::runtime_error("restore_vram: a window is not committed");
    if (vs.lora_digest != lora_digest()) throw std::runtime_error("restore_vram: LoRA adapter digest mismatch");
    if ((int) vs.tokens.size() + 1 > max_ctx_) throw std::runtime_error("restore_vram: the state does not fit the context");
    if (vs.pages.empty() || vs.dev_rec.size() != (size_t) NCARD)
        throw std::runtime_error("restore_vram: invalid or already consumed VRAM state");

    const int pos = (int) vs.tokens.size();
    const unsigned half = (tag_ + 1u) & 1u;
    std::vector<std::vector<std::pair<char*, size_t>>> pieces(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        pieces[(size_t) c] = state_pieces(*cb_[c], m_.cards[c], mtp_ != nullptr, pos, /*kv=*/false, half, {});
        size_t n = 0;
        for (const auto& p : pieces[(size_t) c]) n += p.second;
        if (n != vs.rec_bytes[(size_t) c] || !vs.dev_rec[(size_t) c])
            throw std::runtime_error("restore_vram: state saved with another layout");
    }

    // Release any leftover pages currently on cur_, then attach vs.pages zero-copy.
    release_pages();
    LaneHost& L = lanes_[(size_t) cur_];
    L.pages = std::move(vs.pages);
    vs.pages.clear();

    constexpr int CJ = 2 * NL + HIST_JOBS;
    if (!h_.commit_jobs) h_.commit_jobs = halloc<CopyJob>((size_t) NCARD * CJ);
    for (CardBuf* b : cb_) {
        if (!b->commit_jobs) {
            ck(cudaSetDevice(b->dev), "set");
            b->commit_jobs = dalloc<CopyJob>(CJ);
            ck(cudaEventCreateWithFlags(&b->commit_ev, cudaEventDisableTiming), "commit event");
            own_event(b->commit_ev);
        }
    }

    on_cards([&](int c) {
        CardBuf& b = *cb_[c];
        // Upload detached page table (~5 KiB for 262K ctx).
        ck(cudaMemcpyAsync(b.lanes[(size_t) cur_].pt, L.pages.data(), L.pages.size() * sizeof(int), cudaMemcpyHostToDevice, b.st),
           "restore_vram pt");
        ck(cudaEventSynchronize(b.commit_ev), "restore_vram commit table");
        CopyJob* jobs = static_cast<CopyJob*>(h_.commit_jobs) + (size_t) c * CJ;
        char* src_base = static_cast<char*>(vs.dev_rec[(size_t) c]);
        size_t off = 0;
        int k = 0;
        bool all_aligned = ((int) pieces[(size_t) c].size() <= CJ);
        for (const auto& pc : pieces[(size_t) c]) {
            if (all_aligned && ((((uintptr_t) pc.first | (uintptr_t) (src_base + off) | pc.second) & 15u) == 0)) {
                jobs[k++] = {pc.first, src_base + off, pc.second};
            } else {
                all_aligned = false;
            }
            off += pc.second;
        }
        if (all_aligned && k > 0) {
            ck(cudaMemcpyAsync(b.commit_jobs, jobs, (size_t) k * sizeof(CopyJob), cudaMemcpyHostToDevice, b.st), "restore_vram jobs");
            ck(cudaEventRecord(b.commit_ev, b.st), "restore_vram ev");
            copy_many(b.commit_jobs, k, b.st);
        } else {
            off = 0;
            for (const auto& pc : pieces[(size_t) c]) {
                ck(cudaMemcpyAsync(pc.first, src_base + off, pc.second, cudaMemcpyDeviceToDevice, b.st), "restore_vram d2d");
                off += pc.second;
            }
        }
        ck(cudaStreamSynchronize(b.st), "restore_vram sync");
    });
    if (vram_rec_pool_) {
        vram_rec_pool_->release(vs.dev_rec, vs.rec_bytes);
    } else {
        for (int c = 0; c < NCARD; ++c) {
            if (vs.dev_rec[(size_t) c]) {
                ck(cudaSetDevice(cb_[c]->dev), "restore_vram set");
                ck(cudaFree(vs.dev_rec[(size_t) c]), "restore_vram free");
                vs.dev_rec[(size_t) c] = nullptr;
            }
        }
    }

    history_ = vs.tokens;
    pos_ = pos;
    if (df2_) df2_forget(cur_);
    set_images(vs.images);
    const size_t keep = (size_t) (pos / KVP_POS + 1);
    if (L.pages.size() > keep) {
        free_pages_.insert(free_pages_.end(), L.pages.begin() + (long) keep, L.pages.end());
        L.pages.resize(keep);
        std::sort(free_pages_.begin(), free_pages_.end(), std::greater<int>());
    }
}

std::shared_ptr<Engine::SeqState> Engine::spill_vram_to_host(VramState& vs) {
    if (vs.pages.empty() || vs.dev_rec.size() != (size_t) NCARD)
        throw std::runtime_error("spill_vram_to_host: invalid or already consumed VRAM state");
    auto s = std::make_shared<SeqState>();
    s->tokens = vs.tokens;
    s->images = vs.images;
    s->kv = true;
    s->lora_digest = vs.lora_digest;
    s->host.assign(NCARD, nullptr);
    s->bytes.assign(NCARD, 0);
    const int pos = (int) vs.tokens.size();
    std::vector<std::vector<std::pair<char*, size_t>>> pieces(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        auto& pv = pieces[(size_t) c];
        pv.emplace_back(static_cast<char*>(vs.dev_rec[(size_t) c]), vs.rec_bytes[(size_t) c]);
        for (int i = 0; i <= pos / KVP_POS && i < (int) vs.pages.size(); ++i)
            pv.emplace_back((char*) (b.pool + (size_t) vs.pages[(size_t) i] * b.pg.page), b.pg.page * sizeof(uint16_t));
        size_t n = 0;
        for (const auto& p : pv) n += p.second;
        s->host[(size_t) c] = fnx_aligned_alloc(4096, (n + 4095) / 4096 * 4096);
        if (!s->host[(size_t) c])
            throw std::runtime_error("spill_vram_to_host: host memory for " + std::to_string(n >> 20) + " MiB");
        s->bytes[(size_t) c] = n;
    }
    each_card_thread(NCARD, [&](int c) {
        ck(cudaSetDevice(cb_[c]->dev), "spill_vram set");
        stage_copy(*cb_[c], pieces[(size_t) c], (char*) s->host[(size_t) c], s->bytes[(size_t) c], true);
    });
    if (vram_rec_pool_) {
        vram_rec_pool_->release(vs.dev_rec, vs.rec_bytes);
    } else {
        for (int c = 0; c < NCARD; ++c) {
            if (vs.dev_rec[(size_t) c]) {
                ck(cudaSetDevice(cb_[c]->dev), "spill_vram set");
                ck(cudaFree(vs.dev_rec[(size_t) c]), "spill_vram free");
                vs.dev_rec[(size_t) c] = nullptr;
            }
        }
    }
    free_pages_.insert(free_pages_.end(), vs.pages.begin(), vs.pages.end());
    vs.pages.clear();
    std::sort(free_pages_.begin(), free_pages_.end(), std::greater<int>());
    return s;
}

// out[t][r] = W[r] . y[t]: the split Q8_0 kernel, or mmvq for other types
void Engine::dense(const DW& W, const void* y, float* out, CardBuf& b, int T) const {
    if (W.s.q) q8s_gemv(W.s, W.n_out, W.n_in, y, out, W.n_out, T, b.st);
    else mmvq(W, 0, b.dense[T], nullptr, 1, y, out, W.n_out, b.st);
}

void Engine::attach_lora(const SplitLoraSet& lora) {
    if (lora.empty()) {
        lora_ = nullptr;
        return;
    }
    lora_ = &lora;
    if (lora.has_output()) {
        head_screen_on_ = false;
    }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf* b = cb_[c];
        const CardW& w = m_.cards[c];
        ck(cudaSetDevice(b->dev), "cudaSetDevice");
        b->lora_h = dalloc<float>((size_t) MAXT * (size_t) lora.max_rank());
        const int y32_w = (std::max)(w.nv() * HS, w.ff1 - w.ff0);
        b->lora_y32 = dalloc<float>((size_t) MAXT * (size_t) y32_w);
    }
    prefill_alloc_lora(lora.max_rank());
}

#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
namespace {
int mg11_ring_fuse_dense_mint() {
    static const int v = [] {
        const long long def_mt = (NCARD == 4) ? 1 : 2;
        const long long mt = env_int("FNX_RING_FUSE_MINT", def_mt);
        return (int) std::max<long long>(1, std::min<long long>(mt, (long long) 8));
    }();
    return v;
}
int mg11_ring_fuse_dense_maxt() {
    static const int v = [] {
        if (env_int("FNX_RING_FUSE_HC", 1) == 0) return 0;
        if (!hc_v2_on()) return 0;
        const long long def_mt = (NCARD == 4) ? 2 : 8;
        const long long mt = env_int("FNX_RING_FUSE_MAXT", def_mt);
        return (int) std::max<long long>(0, std::min<long long>(mt, (long long) 8));
    }();
    return v;
}
int mg11_ring_fuse_moe_maxt() {
    static const int v = [] {
        if (env_int("FNX_RING_FUSE_HC", 1) == 0) return 0;
        if (!hc_v2_on()) return 0;
        if (env_int("FNX_RING_FUSE_MOE", NCARD == 4 ? 1 : 0) == 0) return 0;
        const long long def_mt = (NCARD == 4) ? 4 : 0;
        const long long mt = env_int("FNX_RING_FUSE_MOE_MAXT", def_mt);
        return (int) std::max<long long>(0, std::min<long long>(mt, (long long) 8));
    }();
    return v;
}
struct Mg11FuseCtx {
    int attn_in_call = -1;
    bool fuse_attn_prod = false;
    int attn_prod_call = -1;
    bool fuse_ffn_prod = false;
};
thread_local Mg11FuseCtx g_mg11_fuse{};
struct Mg11FuseReset {
    ~Mg11FuseReset() { g_mg11_fuse = Mg11FuseCtx{}; }
};

bool mg11_rings_ok(const std::vector<CardBuf*>& cb, int T, bool dumps) {
    const bool dense_ok = (T >= mg11_ring_fuse_dense_mint() && T <= mg11_ring_fuse_dense_maxt());
    const bool moe_ok = (T >= 1 && T <= mg11_ring_fuse_moe_maxt());
    if (dumps || (!dense_ok && !moe_ok)) return false;
    for (int c = 0; c < NCARD; ++c) {
        if (!(cb[c]->ring.peer && cb[c]->ring.f32)) return false;
    }
    return true;
}

bool mg11_can_fuse_attn(const Model& m, const SplitLoraSet* lora, int l, int T, bool base_ok) {
    if (!base_ok || T < mg11_ring_fuse_dense_mint() || T > mg11_ring_fuse_dense_maxt()) return false;
    for (int c = 0; c < NCARD; ++c) {
        const LayerW& L = m.cards[c].L[l];
        const slender::core::LoraLayer* ll = lora ? lora->card(c).layer(l) : nullptr;
        if (!is_attn(l)) {
            if (!L.ssm_out.s.q || L.ssm_out.n_out != N || (ll && ll->ssm_out)) return false;
        } else {
            if (!L.wo.s.q || L.wo.n_out != N || (ll && ll->attn_output)) return false;
        }
    }
    return true;
}

bool mg11_can_fuse_ffn(const Model& m, const SplitLoraSet* lora, int l, int T, bool base_ok,
                       bool df2_output_tap_layer, bool df2_overlap) {
    if (!base_ok || T > mg11_ring_fuse_moe_maxt()) return false;
    if (l + 1 == PLE_LAYER) return false;
    if (df2_output_tap_layer) return false;
    if (l == NL - 1 && df2_overlap) return false;
    if (m.exl3_pack != nullptr) return false;
    static const bool sh_all = env_int("FNX_SH_FUSE", 1) != 0;
    for (int c = 0; c < NCARD; ++c) {
        const CardW& w = m.cards[c];
        const LayerW& L = w.L[l];
        const int ffs = w.ff1 - w.ff0;
        const slender::core::LoraLayer* ll = lora ? lora->card(c).layer(l) : nullptr;
        if (ll && ll->moe.down) return false;
        const bool sh_lora = (ll != nullptr && ll->shexp.any());
        const bool sh_in = !sh_lora &&
                           (L.gu_e.type == T_Q4_K ||
                            (sh_all && (L.gu_e.type == T_Q5_K || L.gu_e.type == T_Q4_1 || L.gu_e.type == T_Q5_1 ||
                                        L.gu_e.type == T_Q4_0 || L.gu_e.type == T_Q8_0 || L.gu_e.type == T_IQ4_NL ||
                                        L.gu_e.type == T_IQ4_XS || L.gu_e.type == T_IQ3_S || L.gu_e.type == T_IQ3_XXS ||
                                        L.gu_e.type == T_IQ2_S))) &&
                           L.sh_gu.s.q && L.sh_down.s.q && ffs % 32 == 0 && ffs <= SH_MAXF;
        if (!sh_in && !sh_lora) return false;
        if (!moe_down_push_supported(L.down_e, T)) return false;
    }
    return true;
}
}  // namespace
#endif

// an attention layer's mixer after its hc read (mixed in b.xq): q/k/v, the window's K/V into kc/vc at ctl[0], the
// attention, the output projection into b.bo_a
void Engine::attention(int T, CardBuf& b, const CardW& w, const LayerW& L, uint16_t* kc, uint16_t* vc, const int* ctl,
                       uint16_t* qsa_ring, uint16_t* qsa_pooled, int call, int layer_idx) {
    const slender::core::LoraLayer* ll = (lora_ && layer_idx >= 0 && layer_idx < NL) ? lora_->card(b.ring.card).layer(layer_idx) : nullptr;
    // the indexer first (it reads mixed / its q8 copy, which the projections below leave as they are);
    // dense-attention layers (e.g. Qwen4 built-in blk.40 MTP without QSA indexer) skip it cleanly.
    const bool use_qsa = (L.idx_wq != nullptr || L.idx_qk.s.q != nullptr);
    if (use_qsa) {
        if (ll && (ll->idx_q || ll->idx_k)) {
            if (!L.idx_wq) dense(L.idx_qk, b.xq, b.qsa_y, b, T);
            else qsa_proj(L.idx_wq, L.idx_wk, b.mixed, b.qsa_y, T, b.st);
            if (ll->idx_q) slender::kernels::lora_add_f32(b.mixed, *ll->idx_q, b.qsa_y, T, b.lora_h, N, qsa_rows(), b.st);
            if (ll->idx_k) slender::kernels::lora_add_f32(b.mixed, *ll->idx_k, b.qsa_y + 512, T, b.lora_h, N, qsa_rows(), b.st);
#if !FNX_HIP && FNX_ARCH >= 80
            qsa_decode_fast(nullptr, nullptr, b.mixed, b.qsa_y, L.idx_qn, L.idx_kn, qsa_ring, qsa_pooled, b.pg, b.qsa_q, b.qsa_scores, b.qsa_cells,
                            b.qsa_ncells, max_ctx_ / 4, qsa_ring_rows(), ctl, T, m_.eps, rope_of(b.mrope), b.att_ring.card, b.st);
#else
            qsa(nullptr, nullptr, b.mixed, b.qsa_y, L.idx_qn, L.idx_kn, qsa_ring, qsa_pooled, b.pg, b.qsa_q, b.qsa_scores, b.qsa_cells,
                b.qsa_ncells, max_ctx_ / 4, ctl, T, m_.eps, rope_of(b.mrope), b.att_ring.card, b.st);
#endif
        } else {
            if (!L.idx_wq) dense(L.idx_qk, b.xq, b.qsa_y, b, T);
#if !FNX_HIP && FNX_ARCH >= 80
            qsa_decode_fast(L.idx_wq, L.idx_wk, b.mixed, b.qsa_y, L.idx_qn, L.idx_kn, qsa_ring, qsa_pooled, b.pg, b.qsa_q, b.qsa_scores, b.qsa_cells,
                            b.qsa_ncells, max_ctx_ / 4, qsa_ring_rows(), ctl, T, m_.eps, rope_of(b.mrope), b.att_ring.card, b.st);
#else
            qsa(L.idx_wq, L.idx_wk, b.mixed, b.qsa_y, L.idx_qn, L.idx_kn, qsa_ring, qsa_pooled, b.pg, b.qsa_q, b.qsa_scores, b.qsa_cells,
                b.qsa_ncells, max_ctx_ / 4, ctl, T, m_.eps, rope_of(b.mrope), b.att_ring.card, b.st);
#endif
        }
    }
    if (L.wq.s.q && L.wk.s.q && L.wv.s.q && L.wq.n_in == L.wk.n_in && L.wq.n_in == L.wv.n_in &&
        L.wq.n_out + L.wk.n_out + L.wv.n_out >= (FNX_QWEN4 ? 1 : 8192)) {   // q, k and v in one launch
        const Q8S ws[3] = {L.wq.s, L.wk.s, L.wv.s};
        const int rows[3] = {L.wq.n_out, L.wk.n_out, L.wv.n_out};
        float* const outs[3] = {b.qg, b.k, b.v};
        q8s_gemv_segs(ws, rows, outs, rows, 3, L.wq.n_in, b.xq, T, b.st);
    } else {
        dense(L.wq, b.xq, b.qg, b, T);
        dense(L.wk, b.xq, b.k, b, T);
        dense(L.wv, b.xq, b.v, b, T);
    }
    if (ll) {
        if (ll->attn_q) slender::kernels::lora_add_f32(b.mixed, *ll->attn_q, b.qg, T, b.lora_h, N, L.wq.n_out, b.st);
        if (ll->attn_k) slender::kernels::lora_add_f32(b.mixed, *ll->attn_k, b.k, T, b.lora_h, N, L.wk.n_out, b.st);
        if (ll->attn_v) slender::kernels::lora_add_f32(b.mixed, *ll->attn_v, b.v, T, b.lora_h, N, L.wv.n_out, b.st);
    }
    const bool want_f32_att = (ll && ll->attn_output != nullptr);
    if (qsa_kv_hshard()) {
        attn_prep_append_1kv(b.qg, b.k, b.v, L.q_norm, L.k_norm, kc, vc, b.pg, T, ctl, m_.eps, rope_of(b.mrope), b.st);
        attn_1kv_q8(b.qg, kc, vc, b.pg, want_f32_att ? b.att : nullptr, b.xq, ctl, T, b.att_part, b.st,
                    use_qsa ? b.qsa_cells : nullptr, use_qsa ? b.qsa_ncells : nullptr);
    } else if (qsa_pix2d()) {
        attn_prep_append_pix2d(b.qg, b.k, b.v, L.q_norm, L.k_norm, kc, vc, b.pg, b.att_ring.card, T, ctl, m_.eps, rope_of(b.mrope), b.st);
        attn_pix2d_q8(b.qg, kc, vc, b.pg, want_f32_att ? b.att : nullptr, b.xq, b.att_ring, (const unsigned*) (ctl + 1), call, ctl, T, b.att_part, b.st,
                      use_qsa ? b.qsa_cells : nullptr, use_qsa ? b.qsa_ncells : nullptr);
    } else {
        attn_prep_append(b.qg, b.k, b.v, L.q_norm, L.k_norm, kc, vc, b.pg, b.att_ring.card, T, ctl, m_.eps, rope_of(b.mrope), b.st);
        attn(b.qg, kc, vc, b.pg, b.att, b.att_ring, (const unsigned*) (ctl + 1), call, ctl, T, b.att_part, b.st,
             use_qsa ? b.qsa_cells : nullptr, use_qsa ? b.qsa_ncells : nullptr);
        quantize_q8_1(b.att, b.xq, w.nq * HD, T, b.st);
    }
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    if (g_mg11_fuse.fuse_attn_prod) {
        q8s_gemv_push(L.wo.s, L.wo.n_out, L.wo.n_in, b.xq, T, b.ring, (const unsigned*) (ctl + 1), g_mg11_fuse.attn_prod_call, b.st);
    } else
#endif
    {
        dense(L.wo, b.xq, b.bo_a, b, T);
        if (ll && ll->attn_output) {
            slender::kernels::lora_add_f32(b.att, *ll->attn_output, b.bo_a, T, b.lora_h, w.nq * HD, N, b.st);
        }
    }
}

// the FFN half: the hc read with the attention half's write folded in, the shared expert (in the router's and the
// routed gate|up's launches on Q4_K layers, else on the second stream beside the router), the routing and the routed
// experts, the weighted sum across the cards into b.bo_f
void Engine::ffn_half(int T, int call, CardBuf& b, const CardW& w, const LayerW& L, float* R, const int* ctl, int layer_idx) {
    const int P = T * TOPK, ffs = w.ff1 - w.ff0;
    const int lyr = layer_idx;
    const slender::core::LoraLayer* ll = (lora_ && lyr >= 0 && lyr < NL) ? lora_->card(b.ring.card).layer(lyr) : nullptr;
    const bool sh_lora = (ll != nullptr && ll->shexp.any());
    const bool moe_lora = (ll != nullptr && ll->moe.any());
    const bool router_lora = (ll != nullptr && ll->router != nullptr);
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    if (g_mg11_fuse.attn_in_call >= 0) {
        hc_read_fused_ring(R, b.bo_a, b.inj_a, L.hc_norm[1], L.hc_down[1], L.hc_up[1], L.hc_inj[1], m_.eps, b.mixed, b.inj_f, b.hcs,
                           b.ring, (const unsigned*) (ctl + 1), g_mg11_fuse.attn_in_call, T, b.st, b.xq);
    } else
#endif
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP && (FNX_NCARD == 2 || FNX_NCARD == 4)
    if (lyr >= 0 && lyr < NL && b.ring.peer && b.ring.hc_pk && hc_down_shard_on(T)) {
        hc_read_sharded(R, b.bo_a, b.inj_a, L.hc_norm[1], L.hc_down[1], L.hc_up[1], L.hc_inj[1], m_.eps, b.mixed, b.inj_f,
                        b.hcs, b.ring, (const unsigned*) (ctl + 1), call, T, b.st, b.xq);
    } else
#endif
    {
        hc_read(R, b.bo_a, b.inj_a, L.hc_norm[1], L.hc_down[1], L.hc_up[1], L.hc_inj[1], m_.eps, b.mixed, b.inj_f, b.hcs, b.ring.err, T, b.st, b.xq);
    }
    // the shared expert (rows P + t of part): its gate|up in the router's launch and its swiglu and down in the routed
    // gate|up's (Q4_K experts), else on the second stream (a fork and a join cost ~5 us more than the launches' blocks)
    // (every expert type moe_gate_up handles; FNX_SH_FUSE=0 puts the non-Q4_K types back on the second stream)
    static const bool sh_all = env_int("FNX_SH_FUSE", 1) != 0;
    const bool exl3_layer = (m_.exl3_pack != nullptr) && (lyr >= 0 && lyr < NL);
    const bool sh_in = !exl3_layer && !sh_lora && (L.gu_e.type == T_Q4_K || (sh_all && (L.gu_e.type == T_Q5_K || L.gu_e.type == T_Q4_1 || L.gu_e.type == T_Q5_1 || L.gu_e.type == T_Q4_0 || L.gu_e.type == T_Q8_0 || L.gu_e.type == T_IQ4_NL || L.gu_e.type == T_IQ4_XS || L.gu_e.type == T_IQ3_S || L.gu_e.type == T_IQ3_XXS || L.gu_e.type == T_IQ2_S))) && L.sh_gu.s.q && L.sh_down.s.q && ffs % 32 == 0 && ffs <= SH_MAXF;
    if (sh_lora) {
        // Shared-expert LoRA runs on b.st so b.lora_h and b.lora_y32 never race across streams.
        q8s_gemv(L.sh_gu.s, 2 * ffs, N, b.xq, b.sh_gu, 2 * ffs, T, b.st);
        if (ll->shexp.gate) slender::kernels::lora_add_f32(b.mixed, *ll->shexp.gate, b.sh_gu, T, b.lora_h, N, 2 * ffs, b.st);
        if (ll->shexp.up) slender::kernels::lora_add_f32(b.mixed, *ll->shexp.up, b.sh_gu + ffs, T, b.lora_h, N, 2 * ffs, b.st);
        swiglu_stacked_q8_1(b.sh_gu, b.sh_hq, ffs, T, b.st);
        q8s_gemv(L.sh_down.s, N, ffs, b.sh_hq, b.part + (size_t) P * N, N, T, b.st);
        if (ll->shexp.down) {
            swiglu_stacked_f32(b.sh_gu, b.lora_y32, ffs, T, b.st);
            slender::kernels::lora_add_f32(b.lora_y32, *ll->shexp.down, b.part + (size_t) P * N, T, b.lora_h, ffs, N, b.st);
        }
    } else if (!sh_in) {
        ck(cudaEventRecord(b.fork, b.st), "fork");
        ck(cudaStreamWaitEvent(b.st2, b.fork, 0), "fork wait");
        q8s_gemv(L.sh_gu.s, 2 * ffs, N, b.xq, b.sh_gu, 2 * ffs, T, b.st2);
        swiglu_stacked_q8_1(b.sh_gu, b.sh_hq, ffs, T, b.st2);
        q8s_gemv(L.sh_down.s, N, ffs, b.sh_hq, b.part + (size_t) P * N, N, T, b.st2);
        ck(cudaEventRecord(b.join, b.st2), "join");
    }
    // experts in RAM: the router's last block plans this window's slots (the prefetch probe scores the picks against
    // the slots as they were, so with it the plan runs after, in moe_cache)
    const bool live = cache_live() && lyr >= 0 && lyr < NL;
    const bool plan_in_router = live && !b.probe_cnt && !router_lora;
    if (L.router_nr > 0 && lyr >= 0 && lyr < NL && b.ring.rtr_pk != nullptr) {
        router_route_sharded(L.router, L.router_r0, L.router_nr, b.mixed, b.logits, T, b.topi, b.topw, b.jobs_gu, b.jobs_dn, b.njobs,
                             b.ring, (const unsigned*) (ctl + 1), lyr, b.st, plan_in_router ? &w.ec : nullptr,
                             lyr, b.cache_list, sh_in ? &L.sh_gu.s : nullptr, 2 * ffs, b.xq, b.sh_gu);
    } else {
        router_route(L.router, b.mixed, b.logits, T, b.topi, b.topw, b.jobs_gu, b.jobs_dn, b.njobs, b.st, plan_in_router ? &w.ec : nullptr,
                     lyr, b.cache_list, sh_in ? &L.sh_gu.s : nullptr, 2 * ffs, b.xq, b.sh_gu, L.router_bf16);
    }
    if (router_lora) {
        slender::kernels::lora_add_f32(b.mixed, *ll->router, b.logits, T, b.lora_h, N, NEXP + 1, b.st);
        route_from_logits(b.logits, T, b.topi, b.topw, b.jobs_gu, b.jobs_dn, b.njobs, b.st);
    }
    if (ll && ll->shexp_gate_inp) {
        slender::kernels::lora_add_f32(b.mixed, *ll->shexp_gate_inp, b.logits + NEXP, T, b.lora_h, N, NEXP + 1, b.st);
    }
    if (const int l = lyr; l >= 0 && l < NL) {
        if (b.route_cnt) route_count(b.topi, P, b.route_cnt + (size_t) l * NEXP, b.st);
        if (b.route_trace) fnx::route_trace(b.topi, P, l, b.route_trace, b.route_trace_len, b.route_trace_cap, b.st);
        if (b.probe_cnt) {
            if (l > 0)
                probe_score(b.topi, b.probe_guess + (size_t) l * MAXT * TOPK, T, w.ec.n_slots ? w.ec.slot_of + (size_t) l * NEXP : nullptr,
                            b.probe_cnt, b.st);
            if (l + 1 < NL && w.L[(size_t) l + 1].router && w.L[(size_t) l + 1].router_nr == 0) {
                gemv_f32(w.L[(size_t) l + 1].router, b.mixed, b.probe_logits, NEXP, N, T, b.st);
                probe_guess(b.probe_logits, T, b.probe_guess + (size_t) (l + 1) * MAXT * TOPK, b.st);
            }
        }
        // the planned experts copied into their slots before the MoE kernels read the layer's tables
        if (live) moe_cache(l, L.gu_e_stride, L.down_e_stride, w.ec, b.cache_list, b.st, plan_in_router ? nullptr : b.jobs_gu, b.njobs);
    }
    if (exl3_layer) {
        m_.exl3_pack->run_decode(b.ring.card, lyr, T, b.jobs_gu, b.njobs, b.mixed, b.part, b.st);
    } else {
        static const bool moe_fuse_act = env_int("FNX_MOE_FUSE_ACT", FNX_QWEN4 ? 1 : 0) != 0;
        const bool fuse_act = !moe_lora && moe_fuse_act && (ffs % 32 == 0) && (ffs <= FF_CARD_MAX) && (P <= MAXT * TOPK);
        if (sh_in) moe_gate_up(L.gu_e, L.gu_e_stride, b.jobs_gu, b.njobs, P, b.xq, b.gu, b.st, &L.sh_down.s, ffs, b.sh_gu, b.part + (size_t) P * N, fuse_act);
        else moe_gate_up(L.gu_e, L.gu_e_stride, b.jobs_gu, b.njobs, P, b.xq, b.gu, b.st, nullptr, 0, nullptr, nullptr, fuse_act);
        if (ll && ll->moe.gate) {
            lora_moe_jobs_add<Job>(b.mixed, false, false, b.jobs_gu, b.njobs, P, *ll->moe.gate, b.gu, N, 2 * ffs, b.st);
        }
        if (ll && ll->moe.up) {
            lora_moe_jobs_add<Job>(b.mixed, false, false, b.jobs_gu, b.njobs, P, *ll->moe.up, b.gu + ffs, N, 2 * ffs, b.st);
        }
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        if (g_mg11_fuse.fuse_ffn_prod) {
            if (!sh_in && !sh_lora) ck(cudaStreamWaitEvent(b.st, b.join, 0), "join wait");
            RingMoe m;
            m.part = b.part;
            m.topw = b.topw;
            m.logits = b.logits;
            moe_down_push(L.down_e, L.down_e_stride, b.jobs_dn, b.njobs, P, b.gu, b.part,
                          b.ring, (const unsigned*) (ctl + 1), call, m, b.st, fuse_act);
            return;
        }
#endif
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        {
            static const bool moe_2chunk_en = env_int("FNX_MOE_2CHUNK", 1) != 0;
            static const int moe_2chunk_mint = (int) env_int("FNX_MOE_2CHUNK_MINT", (NCARD == 4) ? 6 : 16);
            const bool use_2chunk = moe_2chunk_en && b.ring.peer && b.ring.f32 &&
                                    T >= moe_2chunk_mint && T <= MAXT &&
                                    !moe_lora && !sh_lora && L.down_e.ep == nullptr &&
                                    L.down_e.n_out == N && (N % 16 == 0) && lyr >= 0 && lyr < NL;
            if (use_2chunk) {
                if (!sh_in && !sh_lora) ck(cudaStreamWaitEvent(b.st, b.join, 0), "join wait");
                RingMoe m;
                m.part = b.part;
                m.topw = b.topw;
                m.logits = b.logits;
                DW dn0 = L.down_e;
                dn0.n_out = N / 2;
                DW dn1 = L.down_e;
                dn1.p = (char*) L.down_e.p + (size_t) (N / 2) * L.down_e.row_bytes;
                dn1.n_out = N / 2;
                // Chunk 0: moe_down cols [0, N/2) on b.st
                moe_down(dn0, L.down_e_stride, b.jobs_dn, b.njobs, P, b.gu, b.part, b.st, fuse_act);
                ck(cudaEventRecord(b.fork, b.st), "moe2c fork");
                ck(cudaStreamWaitEvent(b.st2, b.fork, 0), "moe2c fork wait");
                // Launch ring_sum half 0 on high-priority b.st2 before chunk 1 so it overlaps behind moe_down chunk 1!
                ring_sum_half(b.ring, b.bo_f, T, (const unsigned*) (ctl + 1), call, 0, b.st2, m);
                ck(cudaEventRecord(b.join, b.st2), "moe2c join");
                // Chunk 1: moe_down cols [N/2, N) on b.st CONCURRENT with ring_sum half 0 on b.st2!
                moe_down(dn1, L.down_e_stride, b.jobs_dn, b.njobs, P, b.gu, b.part + (size_t) P * (N / 2), b.st, fuse_act);
                // Chunk 1 ring_sum on b.st (disjoint payload/doorbell/sync slots from half 0 -> zero race!)
                ring_sum_half(b.ring, b.bo_f, T, (const unsigned*) (ctl + 1), call, 1, b.st, m);
                ck(cudaStreamWaitEvent(b.st, b.join, 0), "moe2c join wait");
                return;
            }
        }
#endif
        {
            moe_down(L.down_e, L.down_e_stride, b.jobs_dn, b.njobs, P, b.gu, b.part, b.st, fuse_act);
            if (ll && ll->moe.down) {
                lora_moe_jobs_add<Job>(b.gu, false, true, b.jobs_dn, b.njobs, P, *ll->moe.down, b.part, 2 * ffs, N, b.st);
            }
        }
    }
    if (!sh_in && !sh_lora) ck(cudaStreamWaitEvent(b.st, b.join, 0), "join wait");
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    if (g_mg11_fuse.fuse_ffn_prod) return;
#endif
    RingMoe m;
    m.part = b.part;
    m.topw = b.topw;
    m.logits = b.logits;
    ring_sum(b.ring, b.bo_f, T, (const unsigned*) (ctl + 1), call, b.st, m);
}

// every card's work for one window of T rows, in stream order (captured into a graph unless dumping)
void Engine::enqueue(int T, bool dumps) {
    const float eps = m_.eps;
    int call = 0;
    auto each = [&](auto&& f) {
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(cb_[c]->dev), "set");
            f(c, *cb_[c], m_.cards[c]);
        }
    };
    auto dd = [&](const std::string& name, int layer, const float* p, int n) {
        if (dumps) dump_dev(name, layer, p, T, n);
    };
    if (!dumps && split_capturing_ingest_mode() == 1) {
        each([&](int c, CardBuf& b, const CardW&) {
            split_emit_unpack_ingest(this, b, c, T);
        });
    } else if (!dumps && split_capturing_ingest_mode() == 2) {
        const SplitMappedCapturePtrs& mp = split_mapped_capture_ptrs();
        each([&](int, CardBuf& b, const CardW&) {
            split_emit_mapped_ingest(b, mp.R0, mp.ple, mp.ctl, T);
        });
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    } else if (!dumps && split_capturing_ingest_mode() == 3) {
        ple_p2p::emit_decode_emb_ingest(this, cb_, T);
#endif
    }
    int rec_idx = 0;
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    Mg11FuseReset mg11_reset{};
    const bool mg11_base_ok = mg11_rings_ok(cb_, T, dumps);
    int pending_ffn_call = -1;
#endif
    for (int l = 0; l < NL; ++l) {
        const bool pending = l > 0;
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        const bool fuse_a = mg11_can_fuse_attn(m_, lora_, l, T, mg11_base_ok);
        g_mg11_fuse.fuse_attn_prod = fuse_a;
        g_mg11_fuse.attn_prod_call = fuse_a ? call : -1;
        g_mg11_fuse.attn_in_call = -1;
        g_mg11_fuse.fuse_ffn_prod = false;
#endif
        // ---- attention half
        each([&](int c, CardBuf& b, const CardW& w) {
            const LayerW& L = w.L[l];
            bool apply = pending;
            if (l == PLE_LAYER) {
                hc_write(b.R, b.bo_f, b.inj_f, T, b.st);
                apply = false;
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
                if (!dumps && split_capturing_ingest_mode() == 3) {
                    ple_p2p::emit_decode_ple_wait(this, b, c, T);
                }
#endif
                quantize_q8_1(b.ple_emb, b.xq, N, T, b.st);
                dense(w.ple_key, b.xq, b.ple_key, b, T);
                if (lora_ && lora_->card(c).ple_key)
                    slender::kernels::lora_add_f32(b.ple_emb, *lora_->card(c).ple_key, b.ple_key, T, b.lora_h, N, D, b.st);
                dense(w.ple_value, b.xq, b.ple_val, b, T);
                if (lora_ && lora_->card(c).ple_value)
                    slender::kernels::lora_add_f32(b.ple_emb, *lora_->card(c).ple_value, b.ple_val, T, b.lora_h, N, N, b.st);
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
                if (!dumps && ple_p2p::post_decode_on(cb_)) {
                    ple_p2p::ple_post_decode(b.R, b.ple_key, b.ple_val, w.ple_norm_key, w.ple_norm_query, w.ple_norm_conv, w.ple_conv,
                                             b.ple_hist, b.ple_hsnap, T, eps, b.st, b.ple_key + (size_t) MAXT * D);
                } else
#endif
                {
                    ple_post(b.R, b.ple_key, b.ple_val, w.ple_norm_key, w.ple_norm_query, w.ple_norm_conv, w.ple_conv,
                             b.ple_hist, b.ple_hsnap, T, eps, b.st, b.ple_key + (size_t) MAXT * D);
                }
            }
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
            if (apply && pending_ffn_call >= 0) {
                hc_read_fused_ring(b.R, b.bo_f, b.inj_f, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, b.mixed,
                                   b.inj_a, b.hcs, b.ring, (const unsigned*) (b.ctl + 1), pending_ffn_call, T, b.st, b.xq);
            } else
#endif
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP && (FNX_NCARD == 2 || FNX_NCARD == 4)
            if (b.ring.peer && b.ring.hc_pk && hc_down_shard_on(T)) {
                hc_read_sharded(b.R, apply ? b.bo_f : nullptr, b.inj_f, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, b.mixed,
                                b.inj_a, b.hcs, b.ring, (const unsigned*) (b.ctl + 1), call, T, b.st, b.xq);
            } else
#endif
            {
                hc_read(b.R, apply ? b.bo_f : nullptr, b.inj_f, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, b.mixed,
                        b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
            }
#if FNX_DF2
            if (c == 0 && df2_ && df2_->block_input_tap()) df2_tap_window(l, T);
#endif
            const slender::core::LoraLayer* ll = lora_ ? lora_->card(c).layer(l) : nullptr;
            if (!is_attn(l)) {
                const int nv = w.nv(), ch = w.conv_ch();
                // ab beside qkvz in one launch (a fork and a join: ~5 us more; compiled for 4096..8191 rows on Flash-Next, < 8192 on Qwen4)
                if (L.qkvz.s.q && 2 * nv <= 160 && L.qkvz.n_out >= (FNX_QWEN4 ? 1 : 4096) && L.qkvz.n_out < 8192) {
                    q8s_gemv_f32(L.qkvz.s, L.qkvz.n_out, L.qkvz.n_in, b.xq, b.qkvz, L.ab, b.mixed, b.ab, 2 * nv, T, b.st);
                } else {
                    ck(cudaEventRecord(b.fork, b.st), "fork");
                    ck(cudaStreamWaitEvent(b.st2, b.fork, 0), "fork wait");
                    gemv_f32(L.ab, b.mixed, b.ab, 2 * nv, N, T, b.st2);
                    ck(cudaEventRecord(b.join, b.st2), "join");
                    dense(L.qkvz, b.xq, b.qkvz, b, T);
                    ck(cudaStreamWaitEvent(b.st, b.join, 0), "join wait");
                }
                if (ll) {
                    const int rs_qkvz = ch + nv * HS;
                    if (ll->attn_qkv) slender::kernels::lora_add_f32(b.mixed, *ll->attn_qkv, b.qkvz, T, b.lora_h, N, rs_qkvz, b.st);
                    if (ll->attn_gate) slender::kernels::lora_add_f32(b.mixed, *ll->attn_gate, b.qkvz + ch, T, b.lora_h, N, rs_qkvz, b.st);
                    if (ll->ssm_alpha) slender::kernels::lora_add_f32(b.mixed, *ll->ssm_alpha, b.ab, T, b.lora_h, N, 2 * nv, b.st);
                    if (ll->ssm_beta) slender::kernels::lora_add_f32(b.mixed, *ll->ssm_beta, b.ab + nv, T, b.lora_h, N, 2 * nv, b.st);
                }
                float* y32 = (ll && ll->ssm_out) ? b.lora_y32 : nullptr;
                if (recover_ssm_ && T > 1) {
                    const size_t c_off = (size_t) rec_idx * MAXT * nv * HS;
                    const size_t k_off = (size_t) rec_idx * MAXT * w.nk * HS;
                    const size_t d_off = (size_t) rec_idx * MAXT * nv;
                    gdn_core_recover(b.qkvz, b.ab, b.chist[l], L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.S[l], b.xq, b.ctl,
                                     b.gdn_scratch, b.rec_corr + c_off, b.rec_k_norm + k_off, b.rec_decay + d_off,
                                     b.hsnap[l], w.nk, nv, w.vmap, T, eps, b.st, y32);
                } else {
                    if (T > 1 && !b.snap[l])
                        throw std::runtime_error("FNX_RECOVER_SSM: multi-row speculative window (T > 1) requires snap_block");
                    gdn_core(b.qkvz, b.ab, b.chist[l], L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.S[l], b.xq, b.ctl, b.gdn_scratch, b.snap[l],
                             b.hsnap[l], w.nk, nv, w.vmap, T, eps, b.st, y32);
                }
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
                if (fuse_a) {
                    q8s_gemv_push(L.ssm_out.s, L.ssm_out.n_out, L.ssm_out.n_in, b.xq, T, b.ring, (const unsigned*) (b.ctl + 1), call, b.st);
                } else
#endif
                {
                    dense(L.ssm_out, b.xq, b.bo_a, b, T);
                    if (ll && ll->ssm_out) {
                        slender::kernels::lora_add_f32(b.lora_y32, *ll->ssm_out, b.bo_a, T, b.lora_h, nv * HS, N, b.st);
                    }
                }
            } else {
                attention(T, b, w, L, b.kc[l], b.vc[l], b.ctl, b.qsa_ring[l], b.qsa_pooled[l], 128 + l, l);
            }
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
            if (!fuse_a)
#endif
                ring_sum(b.ring, b.bo_a, T, (const unsigned*) (b.ctl + 1), call, b.st);
        });
        if (!is_attn(l)) ++rec_idx;
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        pending_ffn_call = -1;
        g_mg11_fuse.fuse_attn_prod = false;
        g_mg11_fuse.attn_prod_call = -1;
        const int attn_call = call;
#endif
        ++call;
        dd("hc_mixed", l, cb_[0]->mixed, N);
        dd("mixer_out", l, cb_[0]->bo_a, N);
        // ---- FFN half
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        const bool df2_out_tap = (df2_ && !df2_->block_input_tap() && l < (int) df2_slot_.size() && df2_slot_[(size_t) l] >= 0);
        const bool df2_ov = (df2_ && df2_->overlap_on() && !dumps);
        const bool fuse_f = mg11_can_fuse_ffn(m_, lora_, l, T, mg11_base_ok, df2_out_tap, df2_ov);
        g_mg11_fuse.attn_in_call = fuse_a ? attn_call : -1;
        g_mg11_fuse.fuse_ffn_prod = fuse_f;
#endif
        each([&](int, CardBuf& b, const CardW& w) { ffn_half(T, call, b, w, w.L[l], b.R, b.ctl, l); });
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        g_mg11_fuse.attn_in_call = -1;
        g_mg11_fuse.fuse_ffn_prod = false;
        pending_ffn_call = fuse_f ? call : -1;
#endif
#if FNX_DF2
        if (df2_ && !df2_->block_input_tap()) df2_tap_window(l, T);
#endif
        ++call;
        dd("ffn_mixed", l, cb_[0]->mixed, N);
        dd("ffn_out", l, cb_[0]->bo_f, N);
        dd("R_pending", l, cb_[0]->R, D);
        dd("inj_ffn", l, cb_[0]->inj_f, HC);
    }
#if FNX_DF2 && !FNX_HIP && defined(CUDART_VERSION) && CUDART_VERSION >= 11010
    // Signal DFlash2 overlapped context ingest right after layer NL-1 ring_sum (all cross-card barriers complete,
    // right before independent per-card LM head -> zero contention with cross-card P2P barriers).
    if (df2_ && df2_->overlap_on() && !dumps) {
        ck(cudaSetDevice(cb_[0]->dev), "set");
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cb_[0]->st, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusActive) {
            ck(cudaEventRecordWithFlags(static_cast<cudaEvent_t>(df2_->taps_event()), cb_[0]->st, cudaEventRecordExternal), "df2 taps event");
        } else {
            ck(cudaEventRecord(static_cast<cudaEvent_t>(df2_->taps_event()), cb_[0]->st), "df2 taps event");
        }
    }
#endif
    // ---- head: the final mixer (no injection) with the last write folded in, then this card's vocabulary
    each([&](int c, CardBuf& b, const CardW& w) {
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        if (pending_ffn_call >= 0) {
            hc_read_fused_ring(b.R, b.bo_f, b.inj_f, w.head_norm, w.head_down, w.head_up, nullptr, eps, b.mixed, b.inj_a, b.hcs,
                               b.ring, (const unsigned*) (b.ctl + 1), pending_ffn_call, T, b.st, b.xq);
        } else
#endif
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP && (FNX_NCARD == 2 || FNX_NCARD == 4)
        if (b.ring.peer && b.ring.hc_pk && hc_down_shard_on(T)) {
            hc_read_sharded(b.R, b.bo_f, b.inj_f, w.head_norm, w.head_down, w.head_up, nullptr, eps, b.mixed, b.inj_a, b.hcs, b.ring,
                            (const unsigned*) (b.ctl + 1), call, T, b.st, b.xq);
        } else
#endif
        {
            hc_read(b.R, b.bo_f, b.inj_f, w.head_norm, w.head_down, w.head_up, nullptr, eps, b.mixed, b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
        }
#if !FNX_HIP && !FNX_27B
        if (head_screen_on_ && T <= 8 && !dumps && split_capturing_ingest_mode() != 2) {
            // Head runs via decoupled per-(mode, T) CUDA graph (zero 40-layer recapture on greedy<->sampled switch).
        } else if (head_screen_on_ && T <= 8 && !dumps) {
            split_wht_launch_card(this, c, static_cast<const SplitWhtHead*>(w.head_wht),
                                  w.out.s.q, w.out.s.d, b.xq, T, b.best_v, b.best_i, b.ring.err, b.st);
        } else
#endif
        {
            dense(w.out, b.xq, b.head_logits, b, T);
            if (lora_ && lora_->card(c).output_weight) {
                slender::kernels::lora_add_f32(b.mixed, *lora_->card(c).output_weight, b.head_logits, T, b.lora_h, N, w.v1 - w.v0, b.st);
            }
            argmax(b.head_logits, w.v1 - w.v0, T, w.v0, b.best_v, b.best_i, b.am_keys, b.ring.err, b.st);
        }
    });
    if (!dumps && split_capturing_p2p_argmax()) {
        split_emit_p2p_argmax(this, cb_, T, false);
    }
    dd("result_norm", -1, cb_[0]->mixed, N);
}

// enqueue()'s layers for a window of one row per lane (row r: lanes[r]): the shared work over all rows, the
// sequence's own work (the PLE block, the recurrent core, QSA, the rotation, the K/V append, the attention partials)
// per row with its lane's state and ctl
void Engine::enqueue_batch(const std::vector<int>& lanes) {
    const int T = (int) lanes.size();
    const float eps = m_.eps;
    int call = 0;
    auto each = [&](auto&& f) {
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(cb_[c]->dev), "set");
            f(c, *cb_[c], m_.cards[c]);
        }
    };
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    if (split_capturing_ingest_mode() == 3) {
        ple_p2p::emit_decode_emb_ingest(this, cb_, T);
    }
#endif
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    Mg11FuseReset mg11_reset{};
    const bool mg11_base_ok = mg11_rings_ok(cb_, T, false);
    int pending_ffn_call = -1;
#endif
    for (int l = 0; l < NL; ++l) {
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        const bool fuse_a = mg11_can_fuse_attn(m_, lora_, l, T, mg11_base_ok);
        g_mg11_fuse.fuse_attn_prod = false;
        g_mg11_fuse.attn_prod_call = -1;
        g_mg11_fuse.attn_in_call = -1;
        g_mg11_fuse.fuse_ffn_prod = false;
#endif
        each([&](int c, CardBuf& b, const CardW& w) {
            const LayerW& L = w.L[l];
            bool apply = l > 0;
            if (l == PLE_LAYER) {
                hc_write(b.R, b.bo_f, b.inj_f, T, b.st);
                apply = false;
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
                if (split_capturing_ingest_mode() == 3) {
                    ple_p2p::emit_decode_ple_wait(this, b, c, T);
                }
#endif
                quantize_q8_1(b.ple_emb, b.xq, N, T, b.st);
                dense(w.ple_key, b.xq, b.ple_key, b, T);
                if (lora_ && lora_->card(c).ple_key)
                    slender::kernels::lora_add_f32(b.ple_emb, *lora_->card(c).ple_key, b.ple_key, T, b.lora_h, N, D, b.st);
                dense(w.ple_value, b.xq, b.ple_val, b, T);
                if (lora_ && lora_->card(c).ple_value)
                    slender::kernels::lora_add_f32(b.ple_emb, *lora_->card(c).ple_value, b.ple_val, T, b.lora_h, N, N, b.st);
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
                if (ple_p2p::post_decode_on(cb_)) {
                    for (int r = 0; r < T; ++r)
                        ple_p2p::ple_post_decode(b.R + (size_t) r * D, b.ple_key + (size_t) r * D, b.ple_val + (size_t) r * N,
                                                 w.ple_norm_key, w.ple_norm_query, w.ple_norm_conv, w.ple_conv,
                                                 b.lanes[(size_t) lanes[r]].ple_hist, b.ple_hsnap, 1, eps, b.st,
                                                 b.ple_key + (size_t) MAXT * D);
                } else
#endif
                {
                    for (int r = 0; r < T; ++r)   // gated and normed rows past every key row (ple_key holds 3 MAXT rows)
                        ple_post(b.R + (size_t) r * D, b.ple_key + (size_t) r * D, b.ple_val + (size_t) r * N, w.ple_norm_key, w.ple_norm_query,
                                 w.ple_norm_conv, w.ple_conv, b.lanes[(size_t) lanes[r]].ple_hist, b.ple_hsnap, 1, eps, b.st,
                                 b.ple_key + (size_t) MAXT * D);
                }
            }
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
            if (apply && pending_ffn_call >= 0) {
                hc_read_fused_ring(b.R, b.bo_f, b.inj_f, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, b.mixed,
                                   b.inj_a, b.hcs, b.ring, (const unsigned*) (b.ctl + 1), pending_ffn_call, T, b.st, b.xq);
            } else
#endif
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP && (FNX_NCARD == 2 || FNX_NCARD == 4)
            if (b.ring.peer && b.ring.hc_pk && hc_down_shard_on(T)) {
                hc_read_sharded(b.R, apply ? b.bo_f : nullptr, b.inj_f, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, b.mixed,
                                b.inj_a, b.hcs, b.ring, (const unsigned*) (b.ctl + 1), call, T, b.st, b.xq);
            } else
#endif
            {
                hc_read(b.R, apply ? b.bo_f : nullptr, b.inj_f, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, b.mixed,
                        b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
            }
            const slender::core::LoraLayer* ll = lora_ ? lora_->card(c).layer(l) : nullptr;
            if (!is_attn(l)) {
                const int nv = w.nv(), ch = w.conv_ch();
                if (L.qkvz.s.q && 2 * nv <= 160 && L.qkvz.n_out >= (FNX_QWEN4 ? 1 : 4096) && L.qkvz.n_out < 8192) {
                    q8s_gemv_f32(L.qkvz.s, L.qkvz.n_out, L.qkvz.n_in, b.xq, b.qkvz, L.ab, b.mixed, b.ab, 2 * nv, T, b.st);
                } else {
                    gemv_f32(L.ab, b.mixed, b.ab, 2 * nv, N, T, b.st);
                    dense(L.qkvz, b.xq, b.qkvz, b, T);
                }
                if (ll) {
                    const int rs_qkvz = ch + nv * HS;
                    if (ll->attn_qkv) slender::kernels::lora_add_f32(b.mixed, *ll->attn_qkv, b.qkvz, T, b.lora_h, N, rs_qkvz, b.st);
                    if (ll->attn_gate) slender::kernels::lora_add_f32(b.mixed, *ll->attn_gate, b.qkvz + ch, T, b.lora_h, N, rs_qkvz, b.st);
                    if (ll->ssm_alpha) slender::kernels::lora_add_f32(b.mixed, *ll->ssm_alpha, b.ab, T, b.lora_h, N, 2 * nv, b.st);
                    if (ll->ssm_beta) slender::kernels::lora_add_f32(b.mixed, *ll->ssm_beta, b.ab + nv, T, b.lora_h, N, 2 * nv, b.st);
                }
                float** rec = b.lane_gdn[(size_t) T];
                const GdnLanes gl{rec + (size_t) l * MAXT, rec + (size_t) (NL + l) * MAXT, b.lane_rows[(size_t) T]};
                float* y32 = (ll && ll->ssm_out) ? b.lora_y32 : nullptr;
                gdn_core_lanes(b.qkvz, b.ab, L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.xq, b.gdn_scratch, w.nk, nv, w.vmap, gl, T, eps, b.st, y32);
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
                if (fuse_a) {
                    q8s_gemv_push(L.ssm_out.s, L.ssm_out.n_out, L.ssm_out.n_in, b.xq, T, b.ring, (const unsigned*) (b.ctl + 1), call, b.st);
                } else
#endif
                {
                    dense(L.ssm_out, b.xq, b.bo_a, b, T);
                    if (ll && ll->ssm_out) {
                        slender::kernels::lora_add_f32(b.lora_y32, *ll->ssm_out, b.bo_a, T, b.lora_h, nv * HS, N, b.st);
                    }
                }
            } else {
                const bool use_qsa = (L.idx_wq != nullptr || L.idx_qk.s.q != nullptr);
                if (use_qsa) {
                    if (!L.idx_wq) dense(L.idx_qk, b.xq, b.qsa_y, b, T);
                    else qsa_proj(L.idx_wq, L.idx_wk, b.mixed, b.qsa_y, T, b.st);
                    if (ll) {
                        if (ll->idx_q) slender::kernels::lora_add_f32(b.mixed, *ll->idx_q, b.qsa_y, T, b.lora_h, N, qsa_rows(), b.st);
                        if (ll->idx_k) slender::kernels::lora_add_f32(b.mixed, *ll->idx_k, b.qsa_y + 512, T, b.lora_h, N, qsa_rows(), b.st);
                    }
                }
                if (L.wq.s.q && L.wk.s.q && L.wv.s.q && L.wq.n_in == L.wk.n_in && L.wq.n_in == L.wv.n_in &&
                    L.wq.n_out + L.wk.n_out + L.wv.n_out >= (FNX_QWEN4 ? 1 : 8192)) {
                    const Q8S ws[3] = {L.wq.s, L.wk.s, L.wv.s};
                    const int rows[3] = {L.wq.n_out, L.wk.n_out, L.wv.n_out};
                    float* const outs[3] = {b.qg, b.k, b.v};
                    q8s_gemv_segs(ws, rows, outs, rows, 3, L.wq.n_in, b.xq, T, b.st);
                } else {
                    dense(L.wq, b.xq, b.qg, b, T);
                    dense(L.wk, b.xq, b.k, b, T);
                    dense(L.wv, b.xq, b.v, b, T);
                }
                if (ll) {
                    if (ll->attn_q) slender::kernels::lora_add_f32(b.mixed, *ll->attn_q, b.qg, T, b.lora_h, N, L.wq.n_out, b.st);
                    if (ll->attn_k) slender::kernels::lora_add_f32(b.mixed, *ll->attn_k, b.k, T, b.lora_h, N, L.wk.n_out, b.st);
                    if (ll->attn_v) slender::kernels::lora_add_f32(b.mixed, *ll->attn_v, b.v, T, b.lora_h, N, L.wv.n_out, b.st);
                }
                const int mp = max_ctx_ / 4;
                const int nq_run = (b.pg.hshard == 1) ? w.nq : (b.pg.hshard == 2 ? (NQH / NKVH) : NQH);
                const int nkv_run = (qsa_kv_hshard() || qsa_pix2d()) ? w.nkv : NKVH;
                for (int r = 0; r < T; ++r) {
                    const LaneDev& LD = b.lanes[(size_t) lanes[r]];
                    KvPages pg = b.pg;   // the card's page size and rows, the lane's table
                    pg.pt = LD.pt;
                    if (use_qsa)
                        qsa_index(b.qsa_y + (size_t) r * qsa_rows(), L.idx_qn, L.idx_kn, LD.ring[l], b.qsa_pooled[l], pg, b.qsa_q + (size_t) r * 512,
                                  LD.ctl, 1, eps, rope_of(LD.mrope), b.st);
                    if (qsa_kv_hshard())
                        attn_prep_append_1kv(b.qg + (size_t) r * nq_run * 2 * HD, b.k + (size_t) r * nkv_run * HD, b.v + (size_t) r * nkv_run * HD,
                                             L.q_norm, L.k_norm, b.kc[l], b.vc[l], pg, 1, LD.ctl, eps, rope_of(LD.mrope), b.st);
                    else if (qsa_pix2d())
                        attn_prep_append_pix2d(b.qg + (size_t) r * nq_run * 2 * HD, b.k + (size_t) r * nkv_run * HD, b.v + (size_t) r * nkv_run * HD,
                                               L.q_norm, L.k_norm, b.kc[l], b.vc[l], pg, b.att_ring.card, 1, LD.ctl, eps, rope_of(LD.mrope), b.st);
                    else
                        attn_prep_append(b.qg + (size_t) r * nq_run * 2 * HD, b.k + (size_t) r * NKVH * HD, b.v + (size_t) r * NKVH * HD,
                                         L.q_norm, L.k_norm, b.kc[l], b.vc[l], pg, b.att_ring.card, 1, LD.ctl, eps, rope_of(LD.mrope), b.st);
                }
                // every row's selection and attention partials at once, each on its lane's position and pages
                const LaneRows lr{b.lane_rows[(size_t) T], b.lane_rows[(size_t) T] + MAXT};
                if (use_qsa)
#if !FNX_HIP && FNX_ARCH >= 80
                    qsa_select_lanes_fast(b.qsa_q, b.qsa_pooled[l], b.pg, b.qsa_scores, b.qsa_cells, b.qsa_ncells, mp, lr, T, b.att_ring.card, b.st);
#else
                    qsa_select_lanes(b.qsa_q, b.qsa_pooled[l], b.pg, b.qsa_scores, b.qsa_cells, b.qsa_ncells, mp, lr, T, b.att_ring.card, b.st);
#endif
                const bool want_f32_att = (ll && ll->attn_output != nullptr);
                if (qsa_kv_hshard()) {
                    attn_part_lanes_1kv(b.qg, b.kc[l], b.vc[l], b.pg, lr, T, b.att_part, b.st,
                                        use_qsa ? b.qsa_cells : nullptr, use_qsa ? b.qsa_ncells : nullptr);
                    attn_finish_1kv_q8(b.qg, want_f32_att ? b.att : nullptr, b.xq, T, b.att_part, b.st);
                } else if (qsa_pix2d()) {
                    attn_part_lanes_pix2d(b.qg, b.kc[l], b.vc[l], b.pg, lr, T, b.att_ring.card, b.att_part, b.st,
                                          use_qsa ? b.qsa_cells : nullptr, use_qsa ? b.qsa_ncells : nullptr);
                    attn_finish_pix2d_q8(b.qg, want_f32_att ? b.att : nullptr, b.xq, b.att_ring, (const unsigned*) (b.ctl + 1), 128 + l, T, b.att_part, b.st);
                } else {
                    attn_part_lanes(b.qg, b.kc[l], b.vc[l], b.pg, lr, T, b.att_part, b.st,
                                    use_qsa ? b.qsa_cells : nullptr, use_qsa ? b.qsa_ncells : nullptr, b.att_ring.card);
                    attn_finish(b.qg, b.att, b.att_ring, (const unsigned*) (b.ctl + 1), 128 + l, T, b.att_part, b.st);
                    quantize_q8_1(b.att, b.xq, w.nq * HD, T, b.st);
                }
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
                if (fuse_a) {
                    q8s_gemv_push(L.wo.s, L.wo.n_out, L.wo.n_in, b.xq, T, b.ring, (const unsigned*) (b.ctl + 1), call, b.st);
                } else
#endif
                {
                    dense(L.wo, b.xq, b.bo_a, b, T);
                    if (ll && ll->attn_output) {
                        slender::kernels::lora_add_f32(b.att, *ll->attn_output, b.bo_a, T, b.lora_h, w.nq * HD, N, b.st);
                    }
                }
            }
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
            if (!fuse_a)
#endif
                ring_sum(b.ring, b.bo_a, T, (const unsigned*) (b.ctl + 1), call, b.st);
        });
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        pending_ffn_call = -1;
        const int attn_call = call;
#endif
        ++call;
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        const bool df2_ov = (df2_ && df2_->overlap_on());
        const bool fuse_f = mg11_can_fuse_ffn(m_, lora_, l, T, mg11_base_ok, false, df2_ov);
        g_mg11_fuse.attn_in_call = fuse_a ? attn_call : -1;
        g_mg11_fuse.fuse_ffn_prod = fuse_f;
#endif
        each([&](int, CardBuf& b, const CardW& w) { ffn_half(T, call, b, w, w.L[l], b.R, b.ctl, l); });
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        g_mg11_fuse.attn_in_call = -1;
        g_mg11_fuse.fuse_ffn_prod = false;
        pending_ffn_call = fuse_f ? call : -1;
#endif
        ++call;
    }
#if FNX_DF2 && !FNX_HIP && defined(CUDART_VERSION) && CUDART_VERSION >= 11010
    if (df2_ && df2_->overlap_on()) {
        ck(cudaSetDevice(cb_[0]->dev), "set");
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cb_[0]->st, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusActive) {
            ck(cudaEventRecordWithFlags(static_cast<cudaEvent_t>(df2_->taps_event()), cb_[0]->st, cudaEventRecordExternal), "df2 taps event");
        } else {
            ck(cudaEventRecord(static_cast<cudaEvent_t>(df2_->taps_event()), cb_[0]->st), "df2 taps event");
        }
    }
#endif
    each([&](int c, CardBuf& b, const CardW& w) {
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        if (pending_ffn_call >= 0) {
            hc_read_fused_ring(b.R, b.bo_f, b.inj_f, w.head_norm, w.head_down, w.head_up, nullptr, eps, b.mixed, b.inj_a, b.hcs,
                               b.ring, (const unsigned*) (b.ctl + 1), pending_ffn_call, T, b.st, b.xq);
        } else
#endif
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP && (FNX_NCARD == 2 || FNX_NCARD == 4)
        if (b.ring.peer && b.ring.hc_pk && hc_down_shard_on(T)) {
            hc_read_sharded(b.R, b.bo_f, b.inj_f, w.head_norm, w.head_down, w.head_up, nullptr, eps, b.mixed, b.inj_a, b.hcs, b.ring,
                            (const unsigned*) (b.ctl + 1), call, T, b.st, b.xq);
        } else
#endif
        {
            hc_read(b.R, b.bo_f, b.inj_f, w.head_norm, w.head_down, w.head_up, nullptr, eps, b.mixed, b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
        }
#if !FNX_HIP && !FNX_27B
        if (head_screen_on_ && T <= 8) {
            // Head runs via decoupled per-(mode, T) CUDA graph.
        } else
#endif
        {
            dense(w.out, b.xq, b.head_logits, b, T);
            if (lora_ && lora_->card(c).output_weight) {
                slender::kernels::lora_add_f32(b.mixed, *lora_->card(c).output_weight, b.head_logits, T, b.lora_h, N, w.v1 - w.v0, b.st);
            }
            argmax(b.head_logits, w.v1 - w.v0, T, w.v0, b.best_v, b.best_i, b.am_keys, b.ring.err, b.st);
        }
    });
    if (split_capturing_p2p_argmax()) {
        split_emit_p2p_argmax(this, cb_, T, false);
    }
}

// enqueue_batch()'s layers for a window of several rows a lane (verify_rows): the shared work over all rows as there;
// each lane's own work over its rows as a window of its own does it (the rows chained through its recurrent state, the
// state and histories after each row kept for commit_rows), and every row's selection and attention partials at once,
// each at its own position (row_pos) on its lane's pages
void Engine::enqueue_rows(const std::vector<int>& lanes, const std::vector<int>& counts) {
    const RowSegs sg = row_segs(counts);
    const int T = sg.T, nl = (int) lanes.size();
    const float eps = m_.eps;
    int call = 0;
    auto each = [&](auto&& f) {
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(cb_[c]->dev), "set");
            f(c, *cb_[c], m_.cards[c]);
        }
    };
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    if (split_capturing_ingest_mode() == 3) {
        ple_p2p::emit_decode_emb_ingest(this, cb_, T);
    }
#endif
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    Mg11FuseReset mg11_reset{};
    const bool mg11_base_ok = mg11_rings_ok(cb_, T, false);
    int pending_ffn_call = -1;
#endif
    for (int l = 0; l < NL; ++l) {
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        const bool fuse_a = mg11_can_fuse_attn(m_, lora_, l, T, mg11_base_ok);
        g_mg11_fuse.fuse_attn_prod = false;
        g_mg11_fuse.attn_prod_call = -1;
        g_mg11_fuse.attn_in_call = -1;
        g_mg11_fuse.fuse_ffn_prod = false;
#endif
        each([&](int c, CardBuf& b, const CardW& w) {
            const LayerW& L = w.L[l];
            bool apply = l > 0;
            if (l == PLE_LAYER) {
                hc_write(b.R, b.bo_f, b.inj_f, T, b.st);
                apply = false;
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
                if (split_capturing_ingest_mode() == 3) {
                    ple_p2p::emit_decode_ple_wait(this, b, c, T);
                }
#endif
                quantize_q8_1(b.ple_emb, b.xq, N, T, b.st);
                dense(w.ple_key, b.xq, b.ple_key, b, T);
                if (lora_ && lora_->card(c).ple_key)
                    slender::kernels::lora_add_f32(b.ple_emb, *lora_->card(c).ple_key, b.ple_key, T, b.lora_h, N, D, b.st);
                dense(w.ple_value, b.xq, b.ple_val, b, T);
                if (lora_ && lora_->card(c).ple_value)
                    slender::kernels::lora_add_f32(b.ple_emb, *lora_->card(c).ple_value, b.ple_val, T, b.lora_h, N, N, b.st);
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
                if (ple_p2p::post_decode_on(cb_)) {
                    for (int i = 0; i < nl; ++i) {
                        const size_t r = (size_t) sg.r0[(size_t) i];
                        ple_p2p::ple_post_decode(b.R + r * D, b.ple_key + r * D, b.ple_val + r * N, w.ple_norm_key, w.ple_norm_query,
                                                 w.ple_norm_conv, w.ple_conv, b.lanes[(size_t) lanes[i]].ple_hist, b.ple_hsnap + r * 9 * D,
                                                 counts[(size_t) i], eps, b.st, b.ple_key + (size_t) MAXT * D);
                    }
                } else
#endif
                {
                    for (int i = 0; i < nl; ++i) {   // gated and normed rows past every key row (ple_key holds 3 MAXT rows)
                        const size_t r = (size_t) sg.r0[(size_t) i];
                        ple_post(b.R + r * D, b.ple_key + r * D, b.ple_val + r * N, w.ple_norm_key, w.ple_norm_query, w.ple_norm_conv,
                                 w.ple_conv, b.lanes[(size_t) lanes[i]].ple_hist, b.ple_hsnap + r * 9 * D, counts[(size_t) i], eps, b.st,
                                 b.ple_key + (size_t) MAXT * D);
                    }
                }
            }
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
            if (apply && pending_ffn_call >= 0) {
                hc_read_fused_ring(b.R, b.bo_f, b.inj_f, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, b.mixed,
                                   b.inj_a, b.hcs, b.ring, (const unsigned*) (b.ctl + 1), pending_ffn_call, T, b.st, b.xq);
            } else
#endif
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP && (FNX_NCARD == 2 || FNX_NCARD == 4)
            if (b.ring.peer && b.ring.hc_pk && hc_down_shard_on(T)) {
                hc_read_sharded(b.R, apply ? b.bo_f : nullptr, b.inj_f, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, b.mixed,
                                b.inj_a, b.hcs, b.ring, (const unsigned*) (b.ctl + 1), call, T, b.st, b.xq);
            } else
#endif
            {
                hc_read(b.R, apply ? b.bo_f : nullptr, b.inj_f, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, b.mixed,
                        b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
            }
#if FNX_DF2
            if (c == 0 && df2_ && df2_->block_input_tap()) df2_tap_window(l, T);
#endif
            const slender::core::LoraLayer* ll = lora_ ? lora_->card(c).layer(l) : nullptr;
            if (!is_attn(l)) {
                const int nv = w.nv(), ch = w.conv_ch();
                if (L.qkvz.s.q && 2 * nv <= 160 && L.qkvz.n_out >= (FNX_QWEN4 ? 1 : 4096) && L.qkvz.n_out < 8192) {
                    q8s_gemv_f32(L.qkvz.s, L.qkvz.n_out, L.qkvz.n_in, b.xq, b.qkvz, L.ab, b.mixed, b.ab, 2 * nv, T, b.st);
                } else {
                    gemv_f32(L.ab, b.mixed, b.ab, 2 * nv, N, T, b.st);
                    dense(L.qkvz, b.xq, b.qkvz, b, T);
                }
                if (ll) {
                    const int rs_qkvz = ch + nv * HS;
                    if (ll->attn_qkv) slender::kernels::lora_add_f32(b.mixed, *ll->attn_qkv, b.qkvz, T, b.lora_h, N, rs_qkvz, b.st);
                    if (ll->attn_gate) slender::kernels::lora_add_f32(b.mixed, *ll->attn_gate, b.qkvz + ch, T, b.lora_h, N, rs_qkvz, b.st);
                    if (ll->ssm_alpha) slender::kernels::lora_add_f32(b.mixed, *ll->ssm_alpha, b.ab, T, b.lora_h, N, 2 * nv, b.st);
                    if (ll->ssm_beta) slender::kernels::lora_add_f32(b.mixed, *ll->ssm_beta, b.ab + nv, T, b.lora_h, N, 2 * nv, b.st);
                }
                float** rec = b.lane_gdn[(size_t) T];
                float* y32 = (ll && ll->ssm_out) ? b.lora_y32 : nullptr;
                for (const RowGroup& g : sg.groups) {
                    if (g.count > 1 && !b.snap[l])
                        throw std::runtime_error("FNX_RECOVER_SSM: multi-row speculative verify_rows (count > 1) requires snap_block (unset FNX_RECOVER_SSM_NO_SNAP)");
                    const GdnLanes gl{rec + (size_t) l * MAXT + g.s0, rec + (size_t) (NL + l) * MAXT + g.s0, b.seg_ctl[(size_t) T] + g.s0,
                                      b.seg_row0[(size_t) T] + g.s0, b.snap[l], b.hsnap[l]};
                    gdn_core_segs(b.qkvz, b.ab, L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.xq, b.gdn_scratch, w.nk, nv, w.vmap, gl, g.n,
                                  g.count, eps, b.st, y32);
                }
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
                if (fuse_a) {
                    q8s_gemv_push(L.ssm_out.s, L.ssm_out.n_out, L.ssm_out.n_in, b.xq, T, b.ring, (const unsigned*) (b.ctl + 1), call, b.st);
                } else
#endif
                {
                    dense(L.ssm_out, b.xq, b.bo_a, b, T);
                    if (ll && ll->ssm_out) {
                        slender::kernels::lora_add_f32(b.lora_y32, *ll->ssm_out, b.bo_a, T, b.lora_h, nv * HS, N, b.st);
                    }
                }
            } else {
                const bool use_qsa = (L.idx_wq != nullptr || L.idx_qk.s.q != nullptr);
                if (use_qsa) {
                    if (!L.idx_wq) dense(L.idx_qk, b.xq, b.qsa_y, b, T);
                    else qsa_proj(L.idx_wq, L.idx_wk, b.mixed, b.qsa_y, T, b.st);
                    if (ll) {
                        if (ll->idx_q) slender::kernels::lora_add_f32(b.mixed, *ll->idx_q, b.qsa_y, T, b.lora_h, N, qsa_rows(), b.st);
                        if (ll->idx_k) slender::kernels::lora_add_f32(b.mixed, *ll->idx_k, b.qsa_y + 512, T, b.lora_h, N, qsa_rows(), b.st);
                    }
                }
                if (L.wq.s.q && L.wk.s.q && L.wv.s.q && L.wq.n_in == L.wk.n_in && L.wq.n_in == L.wv.n_in &&
                    L.wq.n_out + L.wk.n_out + L.wv.n_out >= (FNX_QWEN4 ? 1 : 8192)) {
                    const Q8S ws[3] = {L.wq.s, L.wk.s, L.wv.s};
                    const int rows[3] = {L.wq.n_out, L.wk.n_out, L.wv.n_out};
                    float* const outs[3] = {b.qg, b.k, b.v};
                    q8s_gemv_segs(ws, rows, outs, rows, 3, L.wq.n_in, b.xq, T, b.st);
                } else {
                    dense(L.wq, b.xq, b.qg, b, T);
                    dense(L.wk, b.xq, b.k, b, T);
                    dense(L.wv, b.xq, b.v, b, T);
                }
                if (ll) {
                    if (ll->attn_q) slender::kernels::lora_add_f32(b.mixed, *ll->attn_q, b.qg, T, b.lora_h, N, L.wq.n_out, b.st);
                    if (ll->attn_k) slender::kernels::lora_add_f32(b.mixed, *ll->attn_k, b.k, T, b.lora_h, N, L.wk.n_out, b.st);
                    if (ll->attn_v) slender::kernels::lora_add_f32(b.mixed, *ll->attn_v, b.v, T, b.lora_h, N, L.wv.n_out, b.st);
                }
                const int mp = max_ctx_ / 4;
                const int nq_run = (b.pg.hshard == 1) ? w.nq : (b.pg.hshard == 2 ? (NQH / NKVH) : NQH);
                const int nkv_run = (qsa_kv_hshard() || qsa_pix2d()) ? w.nkv : NKVH;
                for (int i = 0; i < nl; ++i) {
                    const LaneDev& LD = b.lanes[(size_t) lanes[i]];
                    KvPages pg = b.pg;   // the card's page size and rows, the lane's table
                    pg.pt = LD.pt;
                    const size_t r = (size_t) sg.r0[(size_t) i];
                    const int k = counts[(size_t) i];
                    if (use_qsa)
                        qsa_index(b.qsa_y + r * qsa_rows(), L.idx_qn, L.idx_kn, LD.ring[l], b.qsa_pooled[l], pg, b.qsa_q + r * 512, LD.ctl, k, eps,
                                  rope_of(LD.mrope), b.st);
                    if (qsa_kv_hshard())
                        attn_prep_append_1kv(b.qg + r * nq_run * 2 * HD, b.k + r * nkv_run * HD, b.v + r * nkv_run * HD, L.q_norm, L.k_norm,
                                             b.kc[l], b.vc[l], pg, k, LD.ctl, eps, rope_of(LD.mrope), b.st);
                    else if (qsa_pix2d())
                        attn_prep_append_pix2d(b.qg + r * nq_run * 2 * HD, b.k + r * nkv_run * HD, b.v + r * nkv_run * HD, L.q_norm, L.k_norm,
                                               b.kc[l], b.vc[l], pg, b.att_ring.card, k, LD.ctl, eps, rope_of(LD.mrope), b.st);
                    else
                        attn_prep_append(b.qg + r * nq_run * 2 * HD, b.k + r * NKVH * HD, b.v + r * NKVH * HD, L.q_norm, L.k_norm,
                                         b.kc[l], b.vc[l], pg, b.att_ring.card, k, LD.ctl, eps, rope_of(LD.mrope), b.st);
                }
                const LaneRows lr{b.lane_rows[(size_t) T], b.lane_rows[(size_t) T] + MAXT};
                if (use_qsa)
#if !FNX_HIP && FNX_ARCH >= 80
                    qsa_select_lanes_fast(b.qsa_q, b.qsa_pooled[l], b.pg, b.qsa_scores, b.qsa_cells, b.qsa_ncells, mp, lr, T, b.att_ring.card, b.st);
#else
                    qsa_select_lanes(b.qsa_q, b.qsa_pooled[l], b.pg, b.qsa_scores, b.qsa_cells, b.qsa_ncells, mp, lr, T, b.att_ring.card, b.st);
#endif
                const bool want_f32_att = (ll && ll->attn_output != nullptr);
                if (qsa_kv_hshard()) {
                    attn_part_lanes_1kv(b.qg, b.kc[l], b.vc[l], b.pg, lr, T, b.att_part, b.st,
                                        use_qsa ? b.qsa_cells : nullptr, use_qsa ? b.qsa_ncells : nullptr);
                    attn_finish_1kv_q8(b.qg, want_f32_att ? b.att : nullptr, b.xq, T, b.att_part, b.st);
                } else if (qsa_pix2d()) {
                    attn_part_lanes_pix2d(b.qg, b.kc[l], b.vc[l], b.pg, lr, T, b.att_ring.card, b.att_part, b.st,
                                          use_qsa ? b.qsa_cells : nullptr, use_qsa ? b.qsa_ncells : nullptr);
                    attn_finish_pix2d_q8(b.qg, want_f32_att ? b.att : nullptr, b.xq, b.att_ring, (const unsigned*) (b.ctl + 1), 128 + l, T, b.att_part, b.st);
                } else {
                    attn_part_lanes(b.qg, b.kc[l], b.vc[l], b.pg, lr, T, b.att_part, b.st,
                                    use_qsa ? b.qsa_cells : nullptr, use_qsa ? b.qsa_ncells : nullptr, b.att_ring.card);
                    attn_finish(b.qg, b.att, b.att_ring, (const unsigned*) (b.ctl + 1), 128 + l, T, b.att_part, b.st);
                    quantize_q8_1(b.att, b.xq, w.nq * HD, T, b.st);
                }
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
                if (fuse_a) {
                    q8s_gemv_push(L.wo.s, L.wo.n_out, L.wo.n_in, b.xq, T, b.ring, (const unsigned*) (b.ctl + 1), call, b.st);
                } else
#endif
                {
                    dense(L.wo, b.xq, b.bo_a, b, T);
                    if (ll && ll->attn_output) {
                        slender::kernels::lora_add_f32(b.att, *ll->attn_output, b.bo_a, T, b.lora_h, w.nq * HD, N, b.st);
                    }
                }
            }
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
            if (!fuse_a)
#endif
                ring_sum(b.ring, b.bo_a, T, (const unsigned*) (b.ctl + 1), call, b.st);
        });
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        pending_ffn_call = -1;
        const int attn_call = call;
#endif
        ++call;
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        const bool df2_out_tap = (df2_ && !df2_->block_input_tap() && l < (int) df2_slot_.size() && df2_slot_[(size_t) l] >= 0);
        const bool df2_ov = (df2_ && df2_->overlap_on());
        const bool fuse_f = mg11_can_fuse_ffn(m_, lora_, l, T, mg11_base_ok, df2_out_tap, df2_ov);
        g_mg11_fuse.attn_in_call = fuse_a ? attn_call : -1;
        g_mg11_fuse.fuse_ffn_prod = fuse_f;
#endif
        each([&](int, CardBuf& b, const CardW& w) { ffn_half(T, call, b, w, w.L[l], b.R, b.ctl, l); });
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        g_mg11_fuse.attn_in_call = -1;
        g_mg11_fuse.fuse_ffn_prod = false;
        pending_ffn_call = fuse_f ? call : -1;
#endif
#if FNX_DF2
        if (df2_ && !df2_->block_input_tap()) df2_tap_window(l, T);
#endif
        ++call;
    }
#if FNX_DF2 && !FNX_HIP && defined(CUDART_VERSION) && CUDART_VERSION >= 11010
    if (df2_ && df2_->overlap_on()) {
        ck(cudaSetDevice(cb_[0]->dev), "set");
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cb_[0]->st, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusActive) {
            ck(cudaEventRecordWithFlags(static_cast<cudaEvent_t>(df2_->taps_event()), cb_[0]->st, cudaEventRecordExternal), "df2 taps event");
        } else {
            ck(cudaEventRecord(static_cast<cudaEvent_t>(df2_->taps_event()), cb_[0]->st), "df2 taps event");
        }
    }
#endif
    each([&](int c, CardBuf& b, const CardW& w) {
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        if (pending_ffn_call >= 0) {
            hc_read_fused_ring(b.R, b.bo_f, b.inj_f, w.head_norm, w.head_down, w.head_up, nullptr, eps, b.mixed, b.inj_a, b.hcs,
                               b.ring, (const unsigned*) (b.ctl + 1), pending_ffn_call, T, b.st, b.xq);
        } else
#endif
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP && (FNX_NCARD == 2 || FNX_NCARD == 4)
        if (b.ring.peer && b.ring.hc_pk && hc_down_shard_on(T)) {
            hc_read_sharded(b.R, b.bo_f, b.inj_f, w.head_norm, w.head_down, w.head_up, nullptr, eps, b.mixed, b.inj_a, b.hcs, b.ring,
                            (const unsigned*) (b.ctl + 1), call, T, b.st, b.xq);
        } else
#endif
        {
            hc_read(b.R, b.bo_f, b.inj_f, w.head_norm, w.head_down, w.head_up, nullptr, eps, b.mixed, b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
        }
#if !FNX_HIP && !FNX_27B
        if (head_screen_on_ && T <= 8) {
            // Head runs via decoupled per-(mode, T) CUDA graph.
        } else
#endif
        {
            dense(w.out, b.xq, b.head_logits, b, T);
            if (lora_ && lora_->card(c).output_weight) {
                slender::kernels::lora_add_f32(b.mixed, *lora_->card(c).output_weight, b.head_logits, T, b.lora_h, N, w.v1 - w.v0, b.st);
            }
            argmax(b.head_logits, w.v1 - w.v0, T, w.v0, b.best_v, b.best_i, b.am_keys, b.ring.err, b.st);
        }
    });
    if (split_capturing_p2p_argmax()) {
        split_emit_p2p_argmax(this, cb_, T, false);
    }
}

// ---- MG13: 16 Topology-Invariant Ragged-Lane Batched Graphs + Batched RecoverSSM ---------------------------------
#if !FNX_HIP && !FNX_27B
namespace {

constexpr int RAG_GDN_Q = 8;
constexpr int RAG_GDN_QC = HS / RAG_GDN_Q;
constexpr int RAG_GDN_THREADS = 128;
constexpr int RAG_N_REC_MAX = NL - NL / 4;
constexpr int RAG_N_ATTN_MAX = NL / 4;
constexpr int RAG_QSA_POOL = 4;
constexpr int RAG_QSA_DIM = QSA_KEY;
constexpr int RAG_QSA_ROT = NROT;
constexpr int RAG_QSA_ROWS = QSA_HEADS * RAG_QSA_DIM + RAG_QSA_DIM;

static_assert(RAG_GDN_Q * RAG_GDN_QC == HS && RAG_GDN_QC == 16 && RAG_GDN_THREADS == 128, "MG13 ragged GDN geometry");

struct RaggedBatchDesc {
    int n_segs;
    int seg_row0[MAXT];
    int seg_len[MAXT];
    unsigned seg_parity[MAXT];
    int row_pos[MAXT];
    const int* row_pt[MAXT];
    const int* row_mrope[MAXT];
    float* seg_ple_hist[MAXT];
    float* gdn_S[RAG_N_REC_MAX][MAXT];
    float* gdn_chist[RAG_N_REC_MAX][MAXT];
    uint16_t* qsa_ring[RAG_N_ATTN_MAX][MAXT];
};

struct RecCommitBatchDesc {
    int n_lanes;
    int row0[MAXT];
    int n_keep[MAXT];
    float* const* S_arr[MAXT];
};

__device__ __forceinline__ float rag_wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float rag_wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float rag_block_sum(float v, float* sh) {
    v = rag_wsum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = (blockDim.x + 31) >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float s = 0.f;
    for (int i = 0; i < nw; ++i) s += sh[i];
    return s;
}
__device__ __forceinline__ float rag_sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float rag_silu(float x) { return x / (1.0f + __expf(-x)); }

__device__ __forceinline__ void rag_norm_rope(float* x, const float* w, int pos, float eps, const Rope& base, float* sh) {
    const int i = threadIdx.x;
    const float v = x[i];
    const float ms = rag_block_sum(v * v, sh) / (float) HD;
    const float y = v * rsqrtf(ms + eps) * w[i];
    __syncthreads();
    x[i] = y;
    __syncthreads();
    if (i < NROT / 2) {
        const float theta = (float) rope_pos(base, pos, i) * rope_unit_freq(base, i, NROT);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        sn *= base.mscale; cs *= base.mscale;
        const float x0 = x[i], x1 = x[i + NROT / 2];
        x[i] = x0 * cs - x1 * sn;
        x[i + NROT / 2] = x0 * sn + x1 * cs;
    }
}

__device__ __forceinline__ float rag_idx_norm_rope(float v, const float* w, int pos, float eps, const Rope& base, float* sh, float* buf) {
    const int i = threadIdx.x;
    const float ms = rag_block_sum(v * v, sh) / (float) RAG_QSA_DIM;
    const float y = v * rsqrtf(ms + eps) * w[i];
    buf[i] = y;
    __syncthreads();
    float out = y;
    if (i < RAG_QSA_ROT) {
        const int k = i % (RAG_QSA_ROT / 2);
        const float theta = (float) rope_pos(base, pos, k) * rope_unit_freq(base, k, RAG_QSA_ROT);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        sn *= base.mscale; cs *= base.mscale;
        const float x0 = buf[k], x1 = buf[k + RAG_QSA_ROT / 2];
        out = i < RAG_QSA_ROT / 2 ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    __syncthreads();
    return out;
}

// Topology-invariant PLE part 1 (identical arithmetic to k_ple_gate)
__global__ void __launch_bounds__(1024) k_ple_gate_ragged(const float* R, const float* key, const float* value, const float* nk,
                                                          const float* nq, const float* nc, float* gated, float* normd, float eps) {
    const int t = blockIdx.y, c = blockIdx.x;
    __shared__ float sh[32];
    float kk[3], qq[3], vv[3];
    float sk = 0.f, sq = 0.f;
    for (int r = 0; r < 3; ++r) {
        const int i = threadIdx.x + r * 1024;
        kk[r] = i < N ? key[(size_t) t * D + c * N + i] : 0.f;
        qq[r] = i < N ? R[(size_t) t * D + c * N + i] : 0.f;
        vv[r] = i < N ? value[(size_t) t * N + i] : 0.f;
        sk += kk[r] * kk[r];
        sq += qq[r] * qq[r];
    }
    const float rk = rsqrtf(rag_block_sum(sk, sh) / (float) N + eps);
    const float rq = rsqrtf(rag_block_sum(sq, sh) / (float) N + eps);
    float dot = 0.f;
    for (int r = 0; r < 3; ++r) {
        const int i = threadIdx.x + r * 1024;
        if (i < N) dot += (kk[r] * rk * nk[c * N + i]) * (qq[r] * rq * nq[c * N + i]);
    }
    const float s = rag_block_sum(dot, sh) / sqrtf((float) N);
    const float gate = rag_sigm((s > 0.f ? 1.f : (s < 0.f ? -1.f : 0.f)) * sqrtf(fmaxf(fabsf(s), 1e-6f)));
    float sg = 0.f;
    for (int r = 0; r < 3; ++r) {
        vv[r] *= gate;
        sg += vv[r] * vv[r];
    }
    const float rg = rsqrtf(rag_block_sum(sg, sh) / (float) N + eps);
    for (int r = 0; r < 3; ++r) {
        const int i = threadIdx.x + r * 1024;
        if (i < N) {
            gated[(size_t) t * D + c * N + i] = vv[r];
            normd[(size_t) t * D + c * N + i] = vv[r] * rg * nc[c * N + i];
        }
    }
}

// Topology-invariant ragged PLE part 2: 0 B STACK, grid = ((D+255)/256, T), early-exit for seg >= desc->n_segs
__global__ void __launch_bounds__(256) k_ple_conv_ragged(float* R, const float* gated, const float* normd, const float* w,
                                                         float* hsnap, const RaggedBatchDesc* __restrict__ desc) {
    const int seg = (int) blockIdx.y;
    if (seg >= desc->n_segs) return;
    const int ch = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (ch >= D) return;
    const int r0 = desc->seg_row0[seg];
    const int len = desc->seg_len[seg];
    float* hist = desc->seg_ple_hist[seg];
    constexpr int H = 9;
    float h0 = hist[0 * D + ch], h1 = hist[1 * D + ch], h2 = hist[2 * D + ch];
    float h3 = hist[3 * D + ch], h4 = hist[4 * D + ch], h5 = hist[5 * D + ch];
    float h6 = hist[6 * D + ch], h7 = hist[7 * D + ch], h8 = hist[8 * D + ch];
    const float w0 = w[ch * 4 + 0], w1 = w[ch * 4 + 1], w2 = w[ch * 4 + 2], w3 = w[ch * 4 + 3];
#pragma unroll 1
    for (int t = 0; t < len; ++t) {
        const int row = r0 + t;
        const float xt = normd[(size_t) row * D + ch];
        const float s = w0 * h0 + w1 * h3 + w2 * h6 + w3 * xt;
        R[(size_t) row * D + ch] += gated[(size_t) row * D + ch] + rag_silu(s);
        h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = h7; h7 = h8; h8 = xt;
        if (t + 1 < len) {
            const size_t base = (size_t) row * H * D + ch;
            hsnap[base + 0 * D] = h0; hsnap[base + 1 * D] = h1; hsnap[base + 2 * D] = h2;
            hsnap[base + 3 * D] = h3; hsnap[base + 4 * D] = h4; hsnap[base + 5 * D] = h5;
            hsnap[base + 6 * D] = h6; hsnap[base + 7 * D] = h7; hsnap[base + 8 * D] = h8;
        }
    }
    hist[0 * D + ch] = h0; hist[1 * D + ch] = h1; hist[2 * D + ch] = h2;
    hist[3 * D + ch] = h3; hist[4 * D + ch] = h4; hist[5 * D + ch] = h5;
    hist[6 * D + ch] = h6; hist[7 * D + ch] = h7; hist[8 * D + ch] = h8;
}

// Topology-invariant ragged coalesced-float4 GDN core with integrated Batched RecoverSSM (0 B STACK, 0-ULP bit-exact):
//   - grid = dim3(nv * RAG_GDN_Q, MAX_LEN), block = 128 threads, __launch_bounds__(128, 4)
//   - Handles ANY ragged mix of 1..MAX_LEN segments with arbitrary lengths summing to MAX_LEN in ONE kernel launch!
//   - For len == 1 segments: updates S in-place directly (zero commit work needed later, supports step() & 0-draft lanes).
//   - For len > 1 segments with rec_corr != nullptr: leaves S untouched and records tiny (corr, k_norm, decay) vectors
//     at window row index (r0 + t) for single-launch batched RecoverSSM commit in commit_rows().
template <int MAX_LEN>
__global__ void __launch_bounds__(RAG_GDN_THREADS, 4) k_gdn_core_ragged(
    const float* __restrict__ qkvz, const float* __restrict__ ab,
    const float* __restrict__ convw, const float* __restrict__ dt,
    const float* __restrict__ a, const float* __restrict__ nw,
    EngQ8_1Blk* __restrict__ yq, float* __restrict__ scratch,
    float* __restrict__ rec_corr, float* __restrict__ rec_k_norm, float* __restrict__ rec_decay,
    float* __restrict__ snap, float* __restrict__ hsnap,
    int nk, int nv, const int* __restrict__ vmap, float eps,
    int8_t* __restrict__ tq, float* __restrict__ td, float* __restrict__ y32,
    const RaggedBatchDesc* __restrict__ desc, int rec_idx) {
    const int seg = (int) blockIdx.y;
    if (seg >= desc->n_segs) return;
    const int r0 = desc->seg_row0[seg];
    const int len = desc->seg_len[seg];
    const int lv = (int) blockIdx.x / RAG_GDN_Q;
    const int qq = (int) blockIdx.x % RAG_GDN_Q;
    const int vm = vmap[lv], kh = vm & 255, s0 = vm >> 8, tid = (int) threadIdx.x;
    const int ch = (2 * nk + nv) * HS, row_stride = ch + nv * HS;

    float* S = desc->gdn_S[rec_idx][seg];
    float* hist = desc->gdn_chist[rec_idx][seg];
    const unsigned parity = desc->seg_parity[seg] & 1u;
    const bool do_rec = (MAX_LEN > 1) && (rec_corr != nullptr) && (len > 1);

    qkvz += (size_t) r0 * row_stride;
    ab += (size_t) r0 * 2 * nv;
    yq += (size_t) r0 * (nv * HS / 32);
    if (tq) tq += (size_t) r0 * nv * HS, td += (size_t) r0 * (nv * HS / 32);
    if (y32) y32 += (size_t) r0 * nv * HS;
    if (snap) snap += (size_t) r0 * nv * HS * HS;
    if (hsnap) hsnap += (size_t) r0 * 3 * ch;

    const float* hin = hist + (size_t) parity * 3 * ch;
    float* hout = hist + (size_t) (parity ^ 1u) * 3 * ch;
    float* o_all = scratch + (size_t) r0 * nv * HS;
    float* sq_all = scratch + (size_t) MAXT * nv * HS + (size_t) r0 * RAG_GDN_Q;
    unsigned* counters = (unsigned*) (scratch + (size_t) MAXT * nv * HS + (size_t) nv * MAXT * RAG_GDN_Q) + (size_t) r0 * nv;

    __shared__ __align__(16) float qs[MAX_LEN][HS];
    __shared__ __align__(16) float ks[MAX_LEN][HS];
    __shared__ __align__(16) float vs[MAX_LEN][RAG_GDN_QC];
    __shared__ __align__(16) float at_w[4][MAX_LEN][RAG_GDN_QC];
    __shared__ __align__(16) float kvd_w[2][4][RAG_GDN_QC];
    __shared__ float gates[MAX_LEN][2];

    if (tid < len) {
        const float* abt = ab + (size_t) tid * 2 * nv;
        const double xd = (double) (abt[lv] + dt[lv]);
        const double sp = (xd > 20.0) ? xd : log1p(exp(xd));
        gates[tid][0] = (float) exp(sp * (double) a[lv]);
        gates[tid][1] = 1.0f / (1.0f + __expf(-abt[nv + lv]));
        if constexpr (MAX_LEN > 1) {
            if (do_rec && qq == 0) rec_decay[(size_t) (r0 + tid) * nv + lv] = gates[tid][0];
        }
    }
    for (int e = tid; e < 2 * HS + RAG_GDN_QC; e += RAG_GDN_THREADS) {
        const int part = e < HS ? 0 : (e < 2 * HS ? 1 : 2);
        const int i = part == 0 ? e : (part == 1 ? e - HS : e - 2 * HS);
        const int c = part == 0 ? kh * HS + i : (part == 1 ? nk * HS + kh * HS + i : 2 * nk * HS + lv * HS + qq * RAG_GDN_QC + i);
        float p0 = hin[0 * ch + c], p1 = hin[1 * ch + c], p2 = hin[2 * ch + c];
        const float4 cw = *reinterpret_cast<const float4*>(convw + (size_t) c * 4);
        const bool write_h = (part == 2) || (s0 && qq == 0);
#pragma unroll 1
        for (int t = 0; t < len; ++t) {
            const float xin = qkvz[(size_t) t * row_stride + c];
            const float x = cw.x * p0 + cw.y * p1 + cw.z * p2 + cw.w * xin;
            const float y = x / (1.0f + __expf(-x));
            if (part == 0) qs[t][i] = y;
            else if (part == 1) ks[t][i] = y;
            else vs[t][i] = y;
            p0 = p1; p1 = p2; p2 = xin;
            if constexpr (MAX_LEN > 1) {
                if (write_h && hsnap && t < len - 1) {
                    hsnap[((size_t) t * 3 + 0) * ch + c] = p0;
                    hsnap[((size_t) t * 3 + 1) * ch + c] = p1;
                    hsnap[((size_t) t * 3 + 2) * ch + c] = p2;
                }
            }
        }
        if (write_h) {
            hout[0 * ch + c] = p0;
            hout[1 * ch + c] = p1;
            hout[2 * ch + c] = p2;
        }
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
#pragma unroll 1
    for (int w = warp; w < 2 * len; w += 4) {
        const int is_k = w & 1;
        const int t = w >> 1;
        float* vec = is_k ? ks[t] : qs[t];
        const float4 v = *reinterpret_cast<const float4*>(vec + lane * 4);
        const float sq = rag_wsum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
        const float rn = rsqrtf(sq + 1e-6f);
        const float4 vn = make_float4(v.x * rn, v.y * rn, v.z * rn, v.w * rn);
        *reinterpret_cast<float4*>(vec + lane * 4) = vn;
        if constexpr (MAX_LEN > 1) {
            if (is_k && do_rec && s0 && qq == 0)
                *reinterpret_cast<float4*>(rec_k_norm + ((size_t) (r0 + t) * nk + kh) * HS + lane * 4) = vn;
        }
    }
    __syncthreads();
    const int rg = tid >> 2, cg = tid & 3, r_w = lane >> 2;
    const int col0 = qq * RAG_GDN_QC + cg * 4;
    float* st = S + (size_t) lv * HS * HS + (size_t) (4 * rg) * HS + col0;
    float s[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float4 v = *reinterpret_cast<const float4*>(st + (size_t) r * HS);
        s[r][0] = v.x; s[r][1] = v.y; s[r][2] = v.z; s[r][3] = v.w;
    }
    const float scale = rsqrtf((float) HS);
#pragma unroll 1
    for (int t = 0; t < len; ++t) {
        const float gv = gates[t][0], bv = gates[t][1];
        const float4 kv = *reinterpret_cast<const float4*>(&ks[t][4 * rg]);
        float kvd0 = fmaf(s[0][0], kv.x, fmaf(s[1][0], kv.y, fmaf(s[2][0], kv.z, s[3][0] * kv.w)));
        float kvd1 = fmaf(s[0][1], kv.x, fmaf(s[1][1], kv.y, fmaf(s[2][1], kv.z, s[3][1] * kv.w)));
        float kvd2 = fmaf(s[0][2], kv.x, fmaf(s[1][2], kv.y, fmaf(s[2][2], kv.z, s[3][2] * kv.w)));
        float kvd3 = fmaf(s[0][3], kv.x, fmaf(s[1][3], kv.y, fmaf(s[2][3], kv.z, s[3][3] * kv.w)));
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
            kvd0 += __shfl_xor_sync(0xffffffffu, kvd0, o);
            kvd1 += __shfl_xor_sync(0xffffffffu, kvd1, o);
            kvd2 += __shfl_xor_sync(0xffffffffu, kvd2, o);
            kvd3 += __shfl_xor_sync(0xffffffffu, kvd3, o);
        }
        const int kb = t & 1;
        if (r_w == 0) *reinterpret_cast<float4*>(&kvd_w[kb][warp][cg * 4]) = make_float4(kvd0, kvd1, kvd2, kvd3);
        __syncthreads();
        const float4 w0 = *reinterpret_cast<const float4*>(&kvd_w[kb][0][cg * 4]);
        const float4 w1 = *reinterpret_cast<const float4*>(&kvd_w[kb][1][cg * 4]);
        const float4 w2 = *reinterpret_cast<const float4*>(&kvd_w[kb][2][cg * 4]);
        const float4 w3 = *reinterpret_cast<const float4*>(&kvd_w[kb][3][cg * 4]);
        const float4 vv = *reinterpret_cast<const float4*>(&vs[t][cg * 4]);
        const float d0 = (vv.x - gv * ((w0.x + w1.x) + (w2.x + w3.x))) * bv;
        const float d1 = (vv.y - gv * ((w0.y + w1.y) + (w2.y + w3.y))) * bv;
        const float d2 = (vv.z - gv * ((w0.z + w1.z) + (w2.z + w3.z))) * bv;
        const float d3 = (vv.w - gv * ((w0.w + w1.w) + (w2.w + w3.w))) * bv;
        if constexpr (MAX_LEN > 1) {
            if (do_rec && rg == 0)
                *reinterpret_cast<float4*>(rec_corr + ((size_t) (r0 + t) * nv + lv) * HS + col0) = make_float4(d0, d1, d2, d3);
        }
        const float4 qv = *reinterpret_cast<const float4*>(&qs[t][4 * rg]);
        float at0 = 0.f, at1 = 0.f, at2 = 0.f, at3 = 0.f;
        const float kf[4] = {kv.x, kv.y, kv.z, kv.w};
        const float qf[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            s[r][0] = fmaf(gv, s[r][0], kf[r] * d0); at0 = fmaf(s[r][0], qf[r], at0);
            s[r][1] = fmaf(gv, s[r][1], kf[r] * d1); at1 = fmaf(s[r][1], qf[r], at1);
            s[r][2] = fmaf(gv, s[r][2], kf[r] * d2); at2 = fmaf(s[r][2], qf[r], at2);
            s[r][3] = fmaf(gv, s[r][3], kf[r] * d3); at3 = fmaf(s[r][3], qf[r], at3);
        }
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
            at0 += __shfl_xor_sync(0xffffffffu, at0, o);
            at1 += __shfl_xor_sync(0xffffffffu, at1, o);
            at2 += __shfl_xor_sync(0xffffffffu, at2, o);
            at3 += __shfl_xor_sync(0xffffffffu, at3, o);
        }
        if (r_w == 0) *reinterpret_cast<float4*>(&at_w[warp][t][cg * 4]) = make_float4(at0 * scale, at1 * scale, at2 * scale, at3 * scale);
        if constexpr (MAX_LEN > 1) {
            if (!do_rec && t < len - 1 && snap) {
                float* sp = snap + (size_t) t * nv * HS * HS + (st - S);
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    *reinterpret_cast<float4*>(sp + (size_t) r * HS) = make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
            }
        }
    }
    if (!do_rec) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
            *reinterpret_cast<float4*>(st + (size_t) r * HS) = make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
    }
    __syncthreads();
    {
        const int ts = rg < len ? rg : 0;
        const float4 a0 = *reinterpret_cast<const float4*>(&at_w[0][ts][cg * 4]);
        const float4 a1 = *reinterpret_cast<const float4*>(&at_w[1][ts][cg * 4]);
        const float4 a2 = *reinterpret_cast<const float4*>(&at_w[2][ts][cg * 4]);
        const float4 a3 = *reinterpret_cast<const float4*>(&at_w[3][ts][cg * 4]);
        const float4 ov = make_float4((a0.x + a1.x) + (a2.x + a3.x), (a0.y + a1.y) + (a2.y + a3.y),
                                      (a0.z + a1.z) + (a2.z + a3.z), (a0.w + a1.w) + (a2.w + a3.w));
        if (rg < len) *reinterpret_cast<float4*>(o_all + (size_t) rg * nv * HS + lv * HS + col0) = ov;
        float ss = fmaf(ov.x, ov.x, fmaf(ov.y, ov.y, fmaf(ov.z, ov.z, ov.w * ov.w)));
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        if (rg < len && cg == 0) sq_all[((size_t) lv * MAXT + rg) * RAG_GDN_Q + qq] = ss;
    }
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(&counters[lv], 1u) == RAG_GDN_Q - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int w = warp; w < 4 * len; w += RAG_GDN_THREADS / 32) {
        const int t = w / 4, b = w % 4, c = b * 32 + lane;
        const volatile float* sqv = sq_all + ((size_t) lv * MAXT + t) * RAG_GDN_Q;
        float ss_tot = 0.f;
#pragma unroll
        for (int q = 0; q < RAG_GDN_Q; ++q) ss_tot += sqv[q];
        const float ms = ss_tot / (float) HS;
        const float v = ((const volatile float*) o_all)[(size_t) t * nv * HS + lv * HS + c];
        const float z = qkvz[(size_t) t * row_stride + ch + lv * HS + c];
        const float xi = v * rsqrtf(ms + eps) * nw[c] / (1.0f + __expf(-z));
        if (y32) y32[(size_t) t * nv * HS + lv * HS + c] = xi;
        const float amax = rag_wmax(fabsf(xi)), sm = rag_wsum(xi);
        const float d = amax / 127.0f;
        EngQ8_1Blk& q = yq[(size_t) t * (nv * HS / 32) + lv * 4 + b];
        const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
        q.qs[lane] = qv;
        if (lane == 0) q.ds = make_half2(__float2half(d), __float2half(sm));
        if (tq) {
            tq[(size_t) t * nv * HS + lv * HS + b * 32 + lane] = qv;
            if (lane == 0) td[(size_t) t * (nv * HS / 32) + lv * 4 + b] = __half2float(__float2half(d));
        }
    }
    if (tid == 0) counters[lv] = 0u;
}

// Single-launch batched RecoverSSM commit across ALL multi-row lanes AND ALL n_rec recurrent layers (0 B STACK, 0-ULP):
//   grid = dim3(nv, HS / 32, n_rec * n_commit_lanes), block = 128 threads.
__global__ void __launch_bounds__(128) k_gdn_recover_ssm_commit_batch(
    const RecCommitBatchDesc* __restrict__ cdesc,
    const float* __restrict__ corr_all,
    const float* __restrict__ k_norm_all,
    const float* __restrict__ decay_all,
    const int* __restrict__ vmap,
    int nk, int nv, int n_rec) {
    static_assert(HS == 128, "k_gdn_recover_ssm_commit_batch assumes HS == 128");
    const int lv = (int) blockIdx.x;
    const int r0_s = (int) blockIdx.y * 32;
    const int z = (int) blockIdx.z;
    const int lane_j = z / n_rec;
    const int rec_idx = z % n_rec;
    if (lane_j >= cdesc->n_lanes) return;
    const int win_r0 = cdesc->row0[lane_j];
    const int n_keep = cdesc->n_keep[lane_j];
    if (n_keep <= 0) return;

    const int tid = (int) threadIdx.x;
    const int lane_c = tid & 15;
    const int row_g = tid >> 4;
    const int col0 = lane_c * 8;
    const int r_base = r0_s + row_g * 4;
    const int kh = vmap ? (vmap[lv] & 255) : lv;
    const int k_heads = vmap ? nk : nv;

    float* S = cdesc->S_arr[lane_j][rec_idx];
    const float* corr = corr_all + (size_t) rec_idx * MAXT * nv * HS;
    const float* k_norm = k_norm_all + (size_t) rec_idx * MAXT * k_heads * HS;
    const float* decay = decay_all + (size_t) rec_idx * MAXT * nv;

    float* row_ptr = S + (size_t) lv * HS * HS + (size_t) r_base * HS + col0;
    float s[4][8];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float4 v0 = *reinterpret_cast<const float4*>(row_ptr + (size_t) r * HS);
        const float4 v1 = *reinterpret_cast<const float4*>(row_ptr + (size_t) r * HS + 4);
        s[r][0] = v0.x; s[r][1] = v0.y; s[r][2] = v0.z; s[r][3] = v0.w;
        s[r][4] = v1.x; s[r][5] = v1.y; s[r][6] = v1.z; s[r][7] = v1.w;
    }

#pragma unroll 1
    for (int t = 0; t < n_keep; ++t) {
        const int row = win_r0 + t;
        const float g_t = __ldg(&decay[(size_t) row * nv + lv]);
        const float4 k4 = __ldg(reinterpret_cast<const float4*>(k_norm + ((size_t) row * k_heads + kh) * HS + r_base));
        const float4 c0 = __ldg(reinterpret_cast<const float4*>(corr + ((size_t) row * nv + lv) * HS + col0));
        const float4 c1 = __ldg(reinterpret_cast<const float4*>(corr + ((size_t) row * nv + lv) * HS + col0 + 4));
        const float kv[4] = {k4.x, k4.y, k4.z, k4.w};
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            s[r][0] = fmaf(g_t, s[r][0], kv[r] * c0.x);
            s[r][1] = fmaf(g_t, s[r][1], kv[r] * c0.y);
            s[r][2] = fmaf(g_t, s[r][2], kv[r] * c0.z);
            s[r][3] = fmaf(g_t, s[r][3], kv[r] * c0.w);
            s[r][4] = fmaf(g_t, s[r][4], kv[r] * c1.x);
            s[r][5] = fmaf(g_t, s[r][5], kv[r] * c1.y);
            s[r][6] = fmaf(g_t, s[r][6], kv[r] * c1.z);
            s[r][7] = fmaf(g_t, s[r][7], kv[r] * c1.w);
        }
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        *reinterpret_cast<float4*>(row_ptr + (size_t) r * HS) = make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
        *reinterpret_cast<float4*>(row_ptr + (size_t) r * HS + 4) = make_float4(s[r][4], s[r][5], s[r][6], s[r][7]);
    }
}

#if (FNX_NCARD == 2 || FNX_NCARD == 4)
template <bool PIX2D>
__global__ void __launch_bounds__(HD) k_attn_prep_append_1kv_ragged(
    float* qg, float* k, const float* v, const float* qn, const float* kn,
    __half* kc, __half* vc, KvPages g, float eps, Rope base, int card,
    const RaggedBatchDesc* __restrict__ desc) {
    constexpr int NQ_RUN = PIX2D ? ATT_QPK_1KV : ATT_OWN_1KV;
    const int t = (int) blockIdx.y, h = (int) blockIdx.x, i = (int) threadIdx.x;
    const int p = desc->row_pos[t];
    g.pt = desc->row_pt[t];
    base.tab = desc->row_mrope[t];
    __shared__ float sh[32];
    if (h < NQ_RUN) {
        e1kv_norm_rope(qg + ((size_t) t * NQ_RUN + h) * 2 * HD, qn, p, eps, base, sh);
        return;
    }
    if constexpr (PIX2D) {
        if (((p >> 2) & 1) != (card & 1)) return;
    }
    const int r = PIX2D ? (((p >> 2) >> 1) * 4 + (p & 3)) : p;
    const bool is_k = (h == NQ_RUN);
    float x;
    if (is_k) {
        float* kr = k + (size_t) t * HD;
        e1kv_norm_rope(kr, kn, p, eps, base, sh);
        __syncthreads();
        x = kr[i];
    } else {
        x = v[(size_t) t * HD + i];
    }
    __half* cache = is_k ? kc : vc;
    if (g.q8 == KV_NVFP4) {
        fnx_kv4_store_256(reinterpret_cast<uint8_t*>(cache) + kv4_row_1h(g, r), i, x);
        return;
    }
    if (g.q8 == KV_Q8) {
        const float d = e1kv_wmax(fabsf(x)) / 127.f, id = d != 0.f ? 1.f / d : 0.f;
        reinterpret_cast<int8_t*>(cache)[kvq_row_1h(g, r) + i] = (int8_t) roundf(x * id);
        if ((i & 31) == 0) cache[kvq_scale_1h(g, r) + i / KV8_GROUP] = __float2half_rn(d);
        return;
    }
    cache[kvp_row_1h(g, r) + i] = __float2half_rn(x);
}
#endif

__global__ void __launch_bounds__(HD) k_attn_prep_append_general_ragged(
    float* qg, float* k, const float* v, const float* qn, const float* kn,
    __half* kc, __half* vc, KvPages g, int card, float eps, Rope base,
    const RaggedBatchDesc* __restrict__ desc) {
    const int t = (int) blockIdx.y, h = (int) blockIdx.x, i = (int) threadIdx.x;
    const int p = desc->row_pos[t], j = p / 4;
    g.pt = desc->row_pt[t];
    base.tab = desc->row_mrope[t];
    const int nq = g.hshard ? (NQH / NCARD) : NQH;
    __shared__ float sh[32];
    if (h < nq) {
        rag_norm_rope(qg + ((size_t) t * nq + h) * 2 * HD, qn, p, eps, base, sh);
        return;
    }
    const bool is_k = h < nq + NKVH;
    const int kh = h - nq - (is_k ? 0 : NKVH), e = kh * HD + i;
    float x;
    if (is_k) {
        float* kr = k + ((size_t) t * NKVH + kh) * HD;
        rag_norm_rope(kr, kn, p, eps, base, sh);
        __syncthreads();
        x = kr[i];
    } else {
        x = v[(size_t) t * NKVH * HD + e];
    }
    if (!g.hshard && kv_card(j) != card) return;
    const int r = g.hshard ? p : (kv_local_block(j) * 4 + p % 4);
    __half* cache = is_k ? kc : vc;
    if (g.q8 == KV_NVFP4) {
        fnx_kv4_store_256(reinterpret_cast<uint8_t*>(cache) + kv4_row(g, r, kh), i, x);
        return;
    }
    if (g.q8 == KV_Q8) {
        static_assert(KV8_GROUP == 32 && HD % 32 == 0, "a group per warp");
        const float d = rag_wmax(fabsf(x)) / 127.f, id = d != 0.f ? 1.f / d : 0.f;
        reinterpret_cast<int8_t*>(cache)[kvq_row(g, r) + e] = (int8_t) roundf(x * id);
        if ((e & 31) == 0) cache[kvq_scale(g, r) + e / KV8_GROUP] = __float2half_rn(d);
        return;
    }
    cache[kvp_row(g, r) + e] = __float2half_rn(x);
}

__global__ void __launch_bounds__(RAG_QSA_DIM) k_idx_prep_ragged(
    const float* __restrict__ y, const float* __restrict__ qn, int ring_rows,
    float* __restrict__ q, float eps, Rope base, const RaggedBatchDesc* __restrict__ desc, int attn_idx) {
    const int t = (int) blockIdx.x, part = (int) blockIdx.y, i = (int) threadIdx.x;
    const int p = desc->row_pos[t];
    base.tab = desc->row_mrope[t];
    __shared__ float sh[32];
    __shared__ float buf[RAG_QSA_DIM];
    const float* yt = y + (size_t) t * RAG_QSA_ROWS;
    if (part < QSA_HEADS) {
        q[(size_t) t * QSA_HEADS * RAG_QSA_DIM + part * RAG_QSA_DIM + i] =
            rag_idx_norm_rope(yt[part * RAG_QSA_DIM + i], qn, p, eps, base, sh, buf);
    } else {
        __half* ring = reinterpret_cast<__half*>(desc->qsa_ring[attn_idx][t]);
        ring[(size_t) (p % ring_rows) * RAG_QSA_DIM + i] = __float2half_rn(yt[QSA_HEADS * RAG_QSA_DIM + i]);
    }
}

__global__ void __launch_bounds__(RAG_QSA_DIM) k_idx_pool_ragged(
    int ring_rows, const float* __restrict__ kn, __half* pooled, KvPages g,
    float eps, Rope base, const RaggedBatchDesc* __restrict__ desc, int attn_idx) {
    const int t = (int) blockIdx.x, i = (int) threadIdx.x;
    const int p = desc->row_pos[t];
    if ((p + 1) % RAG_QSA_POOL != 0) return;
    const __half* ring = reinterpret_cast<const __half*>(desc->qsa_ring[attn_idx][t]);
    g.pt = desc->row_pt[t];
    base.tab = desc->row_mrope[t];
    __shared__ float sh[32];
    __shared__ float buf[RAG_QSA_DIM];
    float v = 0.f;
#pragma unroll
    for (int m = 0; m < RAG_QSA_POOL; ++m)
        v += __half2float(ring[(size_t) ((p - (RAG_QSA_POOL - 1) + m) % ring_rows) * RAG_QSA_DIM + i]);
    v *= 1.0f / (float) RAG_QSA_POOL;
    const int j = (p + 1) / RAG_QSA_POOL - 1;
    pooled[kvp_block(g, j) + i] = __float2half_rn(rag_idx_norm_rope(v, kn, p - (RAG_QSA_POOL - 1), eps, base, sh, buf));
}

void launch_gdn_core_ragged(int T, const float* qkvz, const float* ab, const float* convw, const float* dt, const float* a,
                            const float* nw, void* yq, float* scratch, float* rec_corr, float* rec_k_norm, float* rec_decay,
                            float* snap, float* hsnap, int nk, int nv, const int* vmap, float eps, float* y32,
                            const RaggedBatchDesc* desc, int rec_idx, cudaStream_t st) {
    EngQ8_1Blk* y = reinterpret_cast<EngQ8_1Blk*>(yq);
    int8_t* tq = nullptr;
    float* td = nullptr;
    eng_twin_of(yq, nv * HS, tq, td);
    const dim3 grid((unsigned) (nv * RAG_GDN_Q), (unsigned) T);
#define FNX_RAG_GDN(M) \
    k_gdn_core_ragged<M><<<grid, RAG_GDN_THREADS, 0, st>>>(qkvz, ab, convw, dt, a, nw, y, scratch, \
        rec_corr, rec_k_norm, rec_decay, snap, hsnap, nk, nv, vmap, eps, tq, td, y32, desc, rec_idx)
    switch (T) {
        case 1: FNX_RAG_GDN(1); break;
        case 2: FNX_RAG_GDN(2); break;
        case 3: FNX_RAG_GDN(3); break;
        case 4: FNX_RAG_GDN(4); break;
        case 5: FNX_RAG_GDN(5); break;
        case 6: FNX_RAG_GDN(6); break;
        case 7: FNX_RAG_GDN(7); break;
        case 8: FNX_RAG_GDN(8); break;
        case 9: FNX_RAG_GDN(9); break;
        case 10: FNX_RAG_GDN(10); break;
        case 11: FNX_RAG_GDN(11); break;
        case 12: FNX_RAG_GDN(12); break;
        case 13: FNX_RAG_GDN(13); break;
        case 14: FNX_RAG_GDN(14); break;
        case 15: FNX_RAG_GDN(15); break;
        case 16: FNX_RAG_GDN(16); break;
        default: throw std::runtime_error("launch_gdn_core_ragged: T out of range");
    }
#undef FNX_RAG_GDN
    ck(cudaGetLastError(), "k_gdn_core_ragged");
}

}  // namespace

struct Engine::RaggedBatchState {
    RaggedBatchDesc* h_desc[NCARD] = {};
    RaggedBatchDesc* d_desc[NCARD] = {};
    const int** d_pos_ptrs[NCARD] = {};        // fixed [MAXT] pointers into &d_desc[c]->row_pos[r]
    RecCommitBatchDesc* h_cdesc[NCARD] = {};
    RecCommitBatchDesc* d_cdesc[NCARD] = {};
    cudaEvent_t cdesc_ev[NCARD] = {};
};

bool Engine::ragged_batch_on() const {
    static const bool on = env_int("FNX_RAGGED_BATCH", 1) != 0;
    return on;
}

void Engine::rag_init() {
    if (rag_) return;
    auto st = std::make_shared<RaggedBatchState>();
    for (int c = 0; c < NCARD; ++c) {
        ck(cudaSetDevice(cb_[c]->dev), "set");
        st->h_desc[c] = halloc<RaggedBatchDesc>(1);
        std::memset(st->h_desc[c], 0, sizeof(RaggedBatchDesc));
        st->d_desc[c] = dalloc<RaggedBatchDesc>(1);
        st->d_pos_ptrs[c] = dalloc<const int*>(MAXT);
        const int* ptrs[MAXT];
        for (int r = 0; r < MAXT; ++r) ptrs[r] = &st->d_desc[c]->row_pos[r];
        ck(cudaMemcpy(st->d_pos_ptrs[c], ptrs, sizeof(ptrs), cudaMemcpyHostToDevice), "rag pos ptrs");
        st->h_cdesc[c] = halloc<RecCommitBatchDesc>(1);
        std::memset(st->h_cdesc[c], 0, sizeof(RecCommitBatchDesc));
        st->d_cdesc[c] = dalloc<RecCommitBatchDesc>(1);
        ck(cudaEventCreateWithFlags(&st->cdesc_ev[c], cudaEventDisableTiming), "rag commit event");
        own_event(st->cdesc_ev[c]);
    }
    ck(cudaSetDevice(cb_[0]->dev), "set");
    rag_ = std::move(st);
}

void Engine::rag_upload_desc(int c, const std::vector<int>& lanes, const std::vector<int>& counts,
                             const std::vector<int>& row_pos, const std::vector<unsigned>& tags) {
    if (!rag_) throw std::runtime_error("rag_upload_desc: ragged batch state not initialized");
    CardBuf& b = *cb_[c];
    RaggedBatchDesc& d = *rag_->h_desc[c];
    const int nl = (int) lanes.size();
    d.n_segs = nl;
    int r = 0;
    for (int s = 0; s < nl; ++s) {
        const LaneDev& LD = b.lanes[(size_t) lanes[(size_t) s]];
        const int k = counts[(size_t) s];
        d.seg_row0[s] = r;
        d.seg_len[s] = k;
        d.seg_parity[s] = tags[(size_t) s] & 1u;
        d.seg_ple_hist[s] = LD.ple_hist;
        int ri = 0, ai = 0;
        for (int l = 0; l < NL; ++l) {
            if (is_attn(l)) {
                for (int j = 0; j < k; ++j) d.qsa_ring[ai][r + j] = LD.ring[(size_t) l];
                ++ai;
            } else {
                d.gdn_S[ri][s] = LD.S[(size_t) l];
                d.gdn_chist[ri][s] = LD.chist[(size_t) l];
                ++ri;
            }
        }
        for (int j = 0; j < k; ++j) {
            d.row_pos[r + j] = row_pos[(size_t) (r + j)];
            d.row_pt[r + j] = LD.pt;
            d.row_mrope[r + j] = LD.mrope;
        }
        r += k;
    }
    ck(cudaMemcpyAsync(rag_->d_desc[c], rag_->h_desc[c], sizeof(RaggedBatchDesc), cudaMemcpyHostToDevice, b.st), "rag desc");
}

void Engine::enqueue_rows_ragged(int T) {
    if (!rag_) rag_init();
    const float eps = m_.eps;
    int call = 0;
    auto each = [&](auto&& f) {
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(cb_[c]->dev), "set");
            f(c, *cb_[c], m_.cards[c]);
        }
    };
    int rec_idx = 0, attn_idx = 0;
    for (int l = 0; l < NL; ++l) {
        const bool attn_layer = is_attn(l);
        each([&](int c, CardBuf& b, const CardW& w) {
            const LayerW& L = w.L[l];
            const RaggedBatchDesc* desc = rag_->d_desc[c];
            bool apply = l > 0;
            if (l == PLE_LAYER) {
                hc_write(b.R, b.bo_f, b.inj_f, T, b.st);
                apply = false;
                quantize_q8_1(b.ple_emb, b.xq, N, T, b.st);
                dense(w.ple_key, b.xq, b.ple_key, b, T);
                if (lora_ && lora_->card(c).ple_key)
                    slender::kernels::lora_add_f32(b.ple_emb, *lora_->card(c).ple_key, b.ple_key, T, b.lora_h, N, D, b.st);
                dense(w.ple_value, b.xq, b.ple_val, b, T);
                if (lora_ && lora_->card(c).ple_value)
                    slender::kernels::lora_add_f32(b.ple_emb, *lora_->card(c).ple_value, b.ple_val, T, b.lora_h, N, N, b.st);
                float* gated = b.ple_key + (size_t) MAXT * D;
                float* normd = gated + (size_t) T * D;
                k_ple_gate_ragged<<<dim3(HC, T), 1024, 0, b.st>>>(b.R, b.ple_key, b.ple_val, w.ple_norm_key, w.ple_norm_query,
                                                                   w.ple_norm_conv, gated, normd, eps);
                k_ple_conv_ragged<<<dim3((D + 255) / 256, T), 256, 0, b.st>>>(b.R, gated, normd, w.ple_conv, b.ple_hsnap, desc);
                ck(cudaGetLastError(), "ple_ragged");
            }
            hc_read(b.R, apply ? b.bo_f : nullptr, b.inj_f, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, b.mixed,
                    b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
#if FNX_DF2
            if (c == 0 && df2_ && df2_->block_input_tap()) df2_tap_window(l, T);
#endif
            const slender::core::LoraLayer* ll = lora_ ? lora_->card(c).layer(l) : nullptr;
            if (!attn_layer) {
                const int nv = w.nv(), ch = w.conv_ch();
                if (L.qkvz.s.q && 2 * nv <= 160 && L.qkvz.n_out >= (FNX_QWEN4 ? 1 : 4096) && L.qkvz.n_out < 8192) {
                    q8s_gemv_f32(L.qkvz.s, L.qkvz.n_out, L.qkvz.n_in, b.xq, b.qkvz, L.ab, b.mixed, b.ab, 2 * nv, T, b.st);
                } else {
                    gemv_f32(L.ab, b.mixed, b.ab, 2 * nv, N, T, b.st);
                    dense(L.qkvz, b.xq, b.qkvz, b, T);
                }
                if (ll) {
                    const int rs_qkvz = ch + nv * HS;
                    if (ll->attn_qkv) slender::kernels::lora_add_f32(b.mixed, *ll->attn_qkv, b.qkvz, T, b.lora_h, N, rs_qkvz, b.st);
                    if (ll->attn_gate) slender::kernels::lora_add_f32(b.mixed, *ll->attn_gate, b.qkvz + ch, T, b.lora_h, N, rs_qkvz, b.st);
                    if (ll->ssm_alpha) slender::kernels::lora_add_f32(b.mixed, *ll->ssm_alpha, b.ab, T, b.lora_h, N, 2 * nv, b.st);
                    if (ll->ssm_beta) slender::kernels::lora_add_f32(b.mixed, *ll->ssm_beta, b.ab + nv, T, b.lora_h, N, 2 * nv, b.st);
                }
                float* y32 = (ll && ll->ssm_out) ? b.lora_y32 : nullptr;
                float* rc = nullptr;
                float* rk = nullptr;
                float* rd = nullptr;
                if (recover_ssm_ && T > 1) {
                    rc = b.rec_corr + (size_t) rec_idx * MAXT * nv * HS;
                    rk = b.rec_k_norm + (size_t) rec_idx * MAXT * w.nk * HS;
                    rd = b.rec_decay + (size_t) rec_idx * MAXT * nv;
                } else if (T > 1 && !b.snap[l]) {
                    throw std::runtime_error("FNX_RECOVER_SSM: multi-row verify_rows requires RecoverSSM or snap_block");
                }
                launch_gdn_core_ragged(T, b.qkvz, b.ab, L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.xq, b.gdn_scratch,
                                       rc, rk, rd, b.snap[l], b.hsnap[l], w.nk, nv, w.vmap, eps, y32, desc, rec_idx, b.st);
                dense(L.ssm_out, b.xq, b.bo_a, b, T);
                if (ll && ll->ssm_out) {
                    slender::kernels::lora_add_f32(b.lora_y32, *ll->ssm_out, b.bo_a, T, b.lora_h, nv * HS, N, b.st);
                }
            } else {
                const bool use_qsa = (L.idx_wq != nullptr || L.idx_qk.s.q != nullptr);
                if (use_qsa) {
                    if (!L.idx_wq) dense(L.idx_qk, b.xq, b.qsa_y, b, T);
                    else qsa_proj(L.idx_wq, L.idx_wk, b.mixed, b.qsa_y, T, b.st);
                    if (ll) {
                        if (ll->idx_q) slender::kernels::lora_add_f32(b.mixed, *ll->idx_q, b.qsa_y, T, b.lora_h, N, qsa_rows(), b.st);
                        if (ll->idx_k) slender::kernels::lora_add_f32(b.mixed, *ll->idx_k, b.qsa_y + 512, T, b.lora_h, N, qsa_rows(), b.st);
                    }
                }
                if (L.wq.s.q && L.wk.s.q && L.wv.s.q && L.wq.n_in == L.wk.n_in && L.wq.n_in == L.wv.n_in &&
                    L.wq.n_out + L.wk.n_out + L.wv.n_out >= (FNX_QWEN4 ? 1 : 8192)) {
                    const Q8S ws[3] = {L.wq.s, L.wk.s, L.wv.s};
                    const int rows[3] = {L.wq.n_out, L.wk.n_out, L.wv.n_out};
                    float* const outs[3] = {b.qg, b.k, b.v};
                    q8s_gemv_segs(ws, rows, outs, rows, 3, L.wq.n_in, b.xq, T, b.st);
                } else {
                    dense(L.wq, b.xq, b.qg, b, T);
                    dense(L.wk, b.xq, b.k, b, T);
                    dense(L.wv, b.xq, b.v, b, T);
                }
                if (ll) {
                    if (ll->attn_q) slender::kernels::lora_add_f32(b.mixed, *ll->attn_q, b.qg, T, b.lora_h, N, L.wq.n_out, b.st);
                    if (ll->attn_k) slender::kernels::lora_add_f32(b.mixed, *ll->attn_k, b.k, T, b.lora_h, N, L.wk.n_out, b.st);
                    if (ll->attn_v) slender::kernels::lora_add_f32(b.mixed, *ll->attn_v, b.v, T, b.lora_h, N, L.wv.n_out, b.st);
                }
                const int mp = max_ctx_ / 4;
                if (use_qsa) {
                    k_idx_prep_ragged<<<dim3(T, QSA_HEADS + 1), RAG_QSA_DIM, 0, b.st>>>(
                        b.qsa_y, L.idx_qn, qsa_ring_rows(), b.qsa_q, eps, rope_, desc, attn_idx);
                    k_idx_pool_ragged<<<T, RAG_QSA_DIM, 0, b.st>>>(
                        qsa_ring_rows(), L.idx_kn, reinterpret_cast<__half*>(b.qsa_pooled[l]), b.pg, eps, rope_, desc, attn_idx);
                    ck(cudaGetLastError(), "qsa_index_ragged");
                }
                if (qsa_kv_hshard()) {
#if (FNX_NCARD == 2 || FNX_NCARD == 4)
                    k_attn_prep_append_1kv_ragged<false><<<dim3(ATT_OWN_1KV + 2, T), HD, 0, b.st>>>(
                        b.qg, b.k, b.v, L.q_norm, L.k_norm, reinterpret_cast<__half*>(b.kc[l]),
                        reinterpret_cast<__half*>(b.vc[l]), b.pg, eps, rope_, 0, desc);
                    ck(cudaGetLastError(), "attn_prep_append_1kv_ragged");
#else
                    throw std::runtime_error("attn_prep_append_1kv_ragged: only valid on NCARD == 2 or 4");
#endif
                } else if (qsa_pix2d()) {
#if (FNX_NCARD == 2 || FNX_NCARD == 4)
                    k_attn_prep_append_1kv_ragged<true><<<dim3(ATT_QPK_1KV + 2, T), HD, 0, b.st>>>(
                        b.qg, b.k, b.v, L.q_norm, L.k_norm, reinterpret_cast<__half*>(b.kc[l]),
                        reinterpret_cast<__half*>(b.vc[l]), b.pg, eps, rope_, b.att_ring.card, desc);
                    ck(cudaGetLastError(), "attn_prep_append_pix2d_ragged");
#else
                    throw std::runtime_error("attn_prep_append_pix2d_ragged: only valid on NCARD == 4");
#endif
                } else {
                    const int nq = b.pg.hshard ? (NQH / NCARD) : NQH;
                    k_attn_prep_append_general_ragged<<<dim3(nq + 2 * NKVH, T), HD, 0, b.st>>>(
                        b.qg, b.k, b.v, L.q_norm, L.k_norm, reinterpret_cast<__half*>(b.kc[l]),
                        reinterpret_cast<__half*>(b.vc[l]), b.pg, b.att_ring.card, eps, rope_, desc);
                    ck(cudaGetLastError(), "attn_prep_append_general_ragged");
                }
                const LaneRows lr{rag_->d_pos_ptrs[c], desc->row_pt};
                if (use_qsa)
#if FNX_ARCH >= 80
                    qsa_select_lanes_fast(b.qsa_q, b.qsa_pooled[l], b.pg, b.qsa_scores, b.qsa_cells, b.qsa_ncells, mp, lr, T, b.att_ring.card, b.st);
#else
                    qsa_select_lanes(b.qsa_q, b.qsa_pooled[l], b.pg, b.qsa_scores, b.qsa_cells, b.qsa_ncells, mp, lr, T, b.att_ring.card, b.st);
#endif
                const bool want_f32_att = (ll && ll->attn_output != nullptr);
                if (qsa_kv_hshard()) {
                    attn_part_lanes_1kv(b.qg, b.kc[l], b.vc[l], b.pg, lr, T, b.att_part, b.st,
                                        use_qsa ? b.qsa_cells : nullptr, use_qsa ? b.qsa_ncells : nullptr);
                    attn_finish_1kv_q8(b.qg, want_f32_att ? b.att : nullptr, b.xq, T, b.att_part, b.st);
                } else if (qsa_pix2d()) {
                    attn_part_lanes_pix2d(b.qg, b.kc[l], b.vc[l], b.pg, lr, T, b.att_ring.card, b.att_part, b.st,
                                          use_qsa ? b.qsa_cells : nullptr, use_qsa ? b.qsa_ncells : nullptr);
                    attn_finish_pix2d_q8(b.qg, want_f32_att ? b.att : nullptr, b.xq, b.att_ring, (const unsigned*) (b.ctl + 1), 128 + l, T, b.att_part, b.st);
                } else {
                    attn_part_lanes(b.qg, b.kc[l], b.vc[l], b.pg, lr, T, b.att_part, b.st,
                                    use_qsa ? b.qsa_cells : nullptr, use_qsa ? b.qsa_ncells : nullptr, b.att_ring.card);
                    attn_finish(b.qg, b.att, b.att_ring, (const unsigned*) (b.ctl + 1), 128 + l, T, b.att_part, b.st);
                    quantize_q8_1(b.att, b.xq, w.nq * HD, T, b.st);
                }
                dense(L.wo, b.xq, b.bo_a, b, T);
                if (ll && ll->attn_output) {
                    slender::kernels::lora_add_f32(b.att, *ll->attn_output, b.bo_a, T, b.lora_h, w.nq * HD, N, b.st);
                }
            }
            ring_sum(b.ring, b.bo_a, T, (const unsigned*) (b.ctl + 1), call, b.st);
        });
        if (!attn_layer) ++rec_idx;
        else ++attn_idx;
        ++call;
        each([&](int, CardBuf& b, const CardW& w) { ffn_half(T, call, b, w, w.L[l], b.R, b.ctl, l); });
#if FNX_DF2
        if (df2_ && !df2_->block_input_tap()) df2_tap_window(l, T);
#endif
        ++call;
    }
#if FNX_DF2 && defined(CUDART_VERSION) && CUDART_VERSION >= 11010
    if (df2_ && df2_->overlap_on()) {
        ck(cudaSetDevice(cb_[0]->dev), "set");
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cb_[0]->st, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusActive) {
            ck(cudaEventRecordWithFlags(static_cast<cudaEvent_t>(df2_->taps_event()), cb_[0]->st, cudaEventRecordExternal), "df2 taps event");
        } else {
            ck(cudaEventRecord(static_cast<cudaEvent_t>(df2_->taps_event()), cb_[0]->st), "df2 taps event");
        }
    }
#endif
    each([&](int c, CardBuf& b, const CardW& w) {
        hc_read(b.R, b.bo_f, b.inj_f, w.head_norm, w.head_down, w.head_up, nullptr, eps, b.mixed, b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
        if (head_screen_on_ && T <= 8) {
            // Head runs via decoupled per-(mode, T) CUDA graph.
        } else {
            dense(w.out, b.xq, b.head_logits, b, T);
            if (lora_ && lora_->card(c).output_weight) {
                slender::kernels::lora_add_f32(b.mixed, *lora_->card(c).output_weight, b.head_logits, T, b.lora_h, N, w.v1 - w.v0, b.st);
            }
            argmax(b.head_logits, w.v1 - w.v0, T, w.v0, b.best_v, b.best_i, b.am_keys, b.ring.err, b.st);
        }
    });
    if (split_capturing_p2p_argmax()) {
        split_emit_p2p_argmax(this, cb_, T, false);
    }
}

void Engine::rag_commit_recover_ssm(int c, const std::vector<int>& lanes, const std::vector<int>& counts,
                                    const std::vector<int>& keep, const std::vector<int>& r0) {
    if (!rag_) throw std::runtime_error("rag_commit_recover_ssm: ragged batch state not initialized");
    CardBuf& b = *cb_[c];
    const CardW& w = m_.cards[c];
    ck(cudaEventSynchronize(rag_->cdesc_ev[c]), "rag commit desc");
    RecCommitBatchDesc& cd = *rag_->h_cdesc[c];
    int n_cl = 0;
    for (size_t i = 0; i < lanes.size(); ++i) {
        if (counts[i] <= 1) continue;
        cd.row0[n_cl] = r0[i];
        cd.n_keep[n_cl] = keep[i];
        cd.S_arr[n_cl] = b.lanes[(size_t) lanes[i]].rec_S_dev;
        ++n_cl;
    }
    if (n_cl == 0 || b.rec_n <= 0) return;
    cd.n_lanes = n_cl;
    ck(cudaMemcpyAsync(rag_->d_cdesc[c], rag_->h_cdesc[c], sizeof(RecCommitBatchDesc), cudaMemcpyHostToDevice, b.st), "rag commit desc");
    ck(cudaEventRecord(rag_->cdesc_ev[c], b.st), "rag commit event");
    const dim3 grid((unsigned) w.nv(), (unsigned) (HS / 32), (unsigned) (b.rec_n * n_cl));
    k_gdn_recover_ssm_commit_batch<<<grid, 128, 0, b.st>>>(
        rag_->d_cdesc[c], b.rec_corr, b.rec_k_norm, b.rec_decay, w.vmap, w.nk, w.nv(), b.rec_n);
    ck(cudaGetLastError(), "k_gdn_recover_ssm_commit_batch");
}

#else
struct Engine::RaggedBatchState {};
bool Engine::ragged_batch_on() const { return false; }
void Engine::rag_init() {}
void Engine::rag_upload_desc(int, const std::vector<int>&, const std::vector<int>&, const std::vector<int>&, const std::vector<unsigned>&) {}
void Engine::enqueue_rows_ragged(int) {}
void Engine::rag_commit_recover_ssm(int, const std::vector<int>&, const std::vector<int>&, const std::vector<int>&, const std::vector<int>&) {}
#endif

}  // namespace fnx

namespace FNX_NS {

#if FNX_DF2
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
namespace {

constexpr int DF2_SHARD_TOPK = 16;
constexpr int DF2_SHARD_CARD_STRIDE = df2::kDrafts * DF2_SHARD_TOPK;

struct Df2BcastPeers {
    uint8_t* xq[NCARD];
    unsigned* flag[NCARD];
};

__global__ void __launch_bounds__(256)
k_df2_shard_bcast_doorbell(const uint8_t* src_xq, int nbytes, Df2BcastPeers peers,
                           unsigned* __restrict__ seq0) {
    fnx_pdl::pdl_wait();
    fnx_pdl::pdl_barrier_ptr(src_xq);
    const int tid = threadIdx.x;
    const int n16 = nbytes >> 4;
    const uint4* src4 = reinterpret_cast<const uint4*>(src_xq);
    for (int i = tid; i < n16; i += 256) {
        const uint4 v = src4[i];
#pragma unroll
        for (int c = 1; c < NCARD; ++c) {
            uint4* dst4 = reinterpret_cast<uint4*>(peers.xq[c]) + i;
            asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                         :: "l"(dst4), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
    }
    __syncthreads();
    if (tid == 0) {
        const unsigned s = *seq0 + 1u;
        *seq0 = s;
        // Single system-scope acquire-release fence followed by relaxed doorbells to all peers in flight.
        asm volatile("fence.acq_rel.sys;" ::: "memory");
#pragma unroll
        for (int c = 1; c < NCARD; ++c) {
            asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(peers.flag[c]), "r"(s) : "memory");
        }
    }
    fnx_pdl::pdl_trigger();
}

__global__ void __launch_bounds__(32)
k_df2_shard_wait_go(const unsigned* __restrict__ go_flag, unsigned* __restrict__ seq_r, unsigned* __restrict__ err) {
    if (threadIdx.x == 0) {
        const unsigned expect = *seq_r + 1u;
        *seq_r = expect;
        const long long t0 = clock64();
        int spin = 0;
        for (;;) {
            unsigned v;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(go_flag) : "memory");
            if ((int) (v - expect) >= 0) break;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            if (++spin >= 64) __nanosleep(32);
#endif
            if (clock64() - t0 > 4000000000LL) {
                if (err) atomicOr(err, 1u);
                break;
            }
        }
    }
    fnx_pdl::pdl_trigger();
}

__global__ void __launch_bounds__(128)
k_df2_shard_push_res(const float* local_val, const int32_t* local_tok, int count,
                     float* __restrict__ dst_val, int32_t* __restrict__ dst_tok,
                     unsigned* __restrict__ done_flag, const unsigned* __restrict__ seq_r) {
    fnx_pdl::pdl_wait();
    fnx_pdl::pdl_barrier_ptr(local_val);
    fnx_pdl::pdl_barrier_ptr(local_tok);
    const int tid = threadIdx.x;
    for (int i = tid; i < count; i += 128) {
        dst_val[i] = local_val[i];
        dst_tok[i] = local_tok[i];
    }
    __syncthreads();
    if (tid == 0) {
        const unsigned s = *seq_r;
        asm volatile("fence.acq_rel.sys;" ::: "memory");
        asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(done_flag), "r"(s) : "memory");
    }
}

// 1-CTA wait-and-merge across all columns: thread 0 polls done_flags ONCE (hotspin=64 before nanosleep),
// eliminating redundant cross-CTA PCIe polling; warps then merge up to 8 columns simultaneously in parallel.
__global__ void __launch_bounds__(512)
k_df2_shard_wait_merge(const float* cand_val, const int32_t* cand_tok,
                       const unsigned* __restrict__ done_flags, const unsigned* __restrict__ seq0,
                       int ncols, int topk, float* __restrict__ out_val, int32_t* __restrict__ out_tok,
                       unsigned* __restrict__ err) {
    fnx_pdl::pdl_wait();
    fnx_pdl::pdl_barrier_ptr(cand_val);
    fnx_pdl::pdl_barrier_ptr(cand_tok);
    const int tid = threadIdx.x;
    if (tid == 0) {
        const unsigned expect = *seq0;
        const long long t0 = clock64();
        unsigned pending = ((1u << NCARD) - 1u) & ~1u;
        int spin = 0;
        while (pending) {
#pragma unroll
            for (int c = 1; c < NCARD; ++c) {
                if (pending & (1u << c)) {
                    unsigned v;
                    asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                                 : "=r"(v) : "l"(done_flags + (size_t) c * 32u) : "memory");
                    if ((int) (v - expect) >= 0) pending &= ~(1u << c);
                }
            }
            if (!pending) break;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            if (++spin >= 64) __nanosleep(32);
#endif
            if (clock64() - t0 > 4000000000LL) {
                if (err) atomicOr(err, 1u);
                break;
            }
        }
    }
    __syncthreads();

    constexpr int kMaxTotal = NCARD * DF2_SHARD_TOPK;
    constexpr int kSlotCols = 8;
    __shared__ float sv[kSlotCols][kMaxTotal];
    __shared__ int32_t st[kSlotCols][kMaxTotal];
    const int total = NCARD * topk;
    const int sub_col = tid >> 6;
    const int sub_tid = tid & 63;
    const int nslots = (int) (blockDim.x >> 6);

    for (int col0 = 0; col0 < ncols; col0 += nslots) {
        const int col = col0 + sub_col;
        if (col < ncols && sub_tid < total) {
            const int c = sub_tid / topk;
            const int j = sub_tid % topk;
            const size_t idx = (size_t) c * DF2_SHARD_CARD_STRIDE + (size_t) col * (size_t) topk + (size_t) j;
            sv[sub_col][sub_tid] = (c == 0) ? cand_val[idx] : __ldcv(cand_val + idx);
            st[sub_col][sub_tid] = (c == 0) ? cand_tok[idx] : __ldcv(cand_tok + idx);
        }
        __syncthreads();
        if (col < ncols && sub_tid < total) {
            const float v = sv[sub_col][sub_tid];
            const int32_t tok = st[sub_col][sub_tid];
            int rank = 0;
            for (int j = 0; j < total; ++j) {
                rank += (sv[sub_col][j] > v || (sv[sub_col][j] == v && st[sub_col][j] < tok)) ? 1 : 0;
            }
            if (rank < topk) {
                out_val[(size_t) col * (size_t) topk + rank] = v;
                out_tok[(size_t) col * (size_t) topk + rank] = tok;
            }
        }
        __syncthreads();
    }
    fnx_pdl::pdl_trigger();
}

struct Df2ShardState {
    int n_lanes = 1;
    int devs[NCARD] = {};
    const void* screen[NCARD] = {};
    const int8_t* wq_s[NCARD] = {};
    const uint16_t* wd_s[NCARD] = {};
    void* scr[NCARD] = {};
    int64_t n_rows[NCARD] = {};
    int32_t v0[NCARD] = {};
    unsigned* err[NCARD] = {};
    int k_cand = 128;

    // Per-lane Card 0 streams & P2P staging (enables overlapped multi-lane graphed DFlash2!)
    std::vector<cudaStream_t> lane_st;
    std::vector<void*> scr0;
    std::vector<float*> cand_val;
    std::vector<int32_t*> cand_tok;
    std::vector<unsigned*> done_flag;
    std::vector<unsigned*> seq0;

    // Remote cards 1..NCARD-1: single serialized remote stream per card + per-lane P2P staging & pre-captured graphs
    std::vector<uint8_t*> xq_peer[NCARD];
    std::vector<unsigned*> go_flag[NCARD];
    std::vector<unsigned*> seq_r[NCARD];
    std::vector<float*> local_val[NCARD];
    std::vector<int32_t*> local_tok[NCARD];
    cudaStream_t st[NCARD] = {};
    std::vector<cudaGraphExec_t> graph[NCARD];
    int captured_ncols = 0;
};

thread_local int tl_df2_launch_lane = 0;

}  // namespace
#endif

void Engine::df2_set_launch_lane(int lane) {
#if FNX_DF2 && FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    tl_df2_launch_lane = lane;
#else
    (void) lane;
#endif
}

// DFlash2 (df2_bridge.hpp): the drafter's card taps the window's rows inside the window's graph:
// `block-input` taps layer l's post-HC attention input `mixed` (Qwen4); `output` taps layer l's post-FFN stream mean (Flash-Next).
void Engine::df2_tap_window(int l, int T) {
    if (!df2_ || df2_slot_[(size_t) l] < 0) return;
    CardBuf& b = *cb_[0];
    ck(cudaSetDevice(b.dev), "set");
    if (df2_->block_input_tap())
        df2::Bridge::tap_rows(b.mixed, T, df2_slot_[(size_t) l], df2_tapw_, (int64_t) df2::kTaps * N, N, b.st);
    else
        df2::Bridge::tap(b.R, b.bo_f, b.inj_f, T, df2_slot_[(size_t) l], df2_tapw_, (int64_t) df2::kTaps * N, N, b.st);
}

void Engine::df2_attach(df2::Bridge& br) {
    if (br.n_embd() != N)
        throw std::runtime_error("df2_attach: DFlash2 pack n_embd=" + std::to_string(br.n_embd()) + " does not match engine N=" + std::to_string(N));
    if (br.device() != cb_[0]->dev) throw std::runtime_error("df2_attach: the drafter is not on the first card");
    if (br.lanes() < (int) lanes_.size()) throw std::runtime_error("df2_attach: fewer drafters than lanes");
    if (br.tap_layers().size() != (size_t) df2::kTaps) throw std::runtime_error("df2_attach: the pack taps " + std::to_string(br.tap_layers().size()) + " layers, the engine expects " + std::to_string(df2::kTaps));
    const bool block_in = br.block_input_tap();
    df2_slot_.assign((size_t) NL, -1);
    for (size_t i = 0; i < br.tap_layers().size(); ++i) {
        const int req = br.tap_layers()[i];
        if (req < 0 || req >= NL - 1) throw std::runtime_error("df2_attach: tapped layer " + std::to_string(req) + " is outside the model");
        const int tap_l = block_in ? (req + 1) : req;
        df2_slot_[(size_t) tap_l] = (int) i;
    }
    std::fprintf(stderr, "slenderengine: dflash2 tap style: %s (target layers", block_in ? "block-input" : "output");
    for (int req : br.tap_layers()) std::fprintf(stderr, " %d", req);
    std::fprintf(stderr, " -> tapped");
    for (int req : br.tap_layers()) std::fprintf(stderr, " %d", block_in ? (req + 1) : req);
    std::fprintf(stderr, ")\n");
    ck(cudaSetDevice(cb_[0]->dev), "set");
    df2_tapw_ = dalloc<float>((size_t) MAXT * df2::kTaps * N);
    // In single-lane decode, bind lane 0's drafter directly to df2_tapw_ (holds all MAXT=16 rows, safe for warm_graphs
    // and >8 lookup windows) so verify() taps land in place, commit_after() reads df2_tapw_ directly, and df2_draft()
    // skips the redundant D2D copy into landing(0).
    if (br.lanes() == 1) br.set_tap_buf(0, df2_tapw_);
    df2_lane_.assign((size_t) br.lanes(), Df2Lane{});
    df2_ = &br;
    df2_shard_head_ = false;
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    if (br.sharded_head()) {
        bool can_shard = cb_[0]->ring.peer;
        for (int c = 0; c < NCARD; ++c)
            can_shard = can_shard && (m_.cards[c].head_screen != nullptr && m_.cards[c].out.s.q != nullptr && cb_[c]->head_screen_scr != nullptr);
        if (!can_shard) {
            const Tensor* out = m_.g.find("output.weight");
            std::string ferr;
            if (!out || !br.fallback_load_head(out->data, out->row_bytes(), (int) out->type, m_.vocab, ferr))
                throw std::runtime_error("df2_attach: sharded head P2P unavailable and fallback failed: " + ferr);
            std::fprintf(stderr, "slenderengine: DFlash2 sharded head unavailable (no P2P): fell back to card 0 head\n");
        } else {
            auto st = std::make_shared<Df2ShardState>();
            const int n_lanes = std::max(1, br.lanes());
            st->n_lanes = n_lanes;
            const int def_k = (NCARD == 2) ? 192 : 128;
            int k_val = def_k;
            if (const char* ek = env_raw("FNX_DF2_SHARD_K"); ek && ek[0]) k_val = (int) env_int("FNX_DF2_SHARD_K", def_k);
            else if (const char* sk = std::getenv("SLENDER_DF2_SCREEN_K"); sk && sk[0]) k_val = std::atoi(sk);
            st->k_cand = (std::max)(slender::kernels::kQ80ScreenMinCand,
                                    (std::min)(slender::kernels::kQ80ScreenMaxCand, k_val));
            for (int c = 0; c < NCARD; ++c) {
                st->devs[c] = cb_[c]->dev;
                st->screen[c] = m_.cards[c].head_screen;
                st->wq_s[c] = m_.cards[c].out.s.q;
                st->wd_s[c] = m_.cards[c].out.s.d;
                st->scr[c] = cb_[c]->head_screen_scr;
                st->n_rows[c] = (int64_t) (m_.cards[c].v1 - m_.cards[c].v0);
                st->v0[c] = m_.cards[c].v0;
                st->err[c] = cb_[c]->ring.err;
            }
            ck(cudaSetDevice(st->devs[0]), "set");
            st->lane_st.resize((size_t) n_lanes, nullptr);
            st->scr0.resize((size_t) n_lanes, nullptr);
            st->cand_val.resize((size_t) n_lanes, nullptr);
            st->cand_tok.resize((size_t) n_lanes, nullptr);
            st->done_flag.resize((size_t) n_lanes, nullptr);
            st->seq0.resize((size_t) n_lanes, nullptr);
            const size_t scr0_bytes = slender::kernels::q80_screen_topk_scratch_bytes(st->n_rows[0], 8);
            for (int li = 0; li < n_lanes; ++li) {
                st->lane_st[(size_t) li] = static_cast<cudaStream_t>(br.stream(li));
                st->scr0[(size_t) li] = (li == 0) ? st->scr[0] : (void*) dalloc<uint8_t>(scr0_bytes);
                st->cand_val[(size_t) li] = (float*) slender::kernels::slender_cuda_peer_alloc((size_t) NCARD * DF2_SHARD_CARD_STRIDE * sizeof(float));
                st->cand_tok[(size_t) li] = (int32_t*) slender::kernels::slender_cuda_peer_alloc((size_t) NCARD * DF2_SHARD_CARD_STRIDE * sizeof(int32_t));
                st->done_flag[(size_t) li] = (unsigned*) slender::kernels::slender_cuda_peer_alloc((size_t) NCARD * 32u * sizeof(unsigned));
                st->seq0[(size_t) li] = dalloc<unsigned>(1);
                if (!st->cand_val[(size_t) li] || !st->cand_tok[(size_t) li] || !st->done_flag[(size_t) li])
                    throw std::runtime_error("df2_attach: failed to allocate Card 0 P2P staging for sharded DFlash2 head");
            }
            for (int c = 1; c < NCARD; ++c) {
                ck(cudaSetDevice(st->devs[c]), "set");
                st->xq_peer[c].resize((size_t) n_lanes, nullptr);
                st->go_flag[c].resize((size_t) n_lanes, nullptr);
                st->seq_r[c].resize((size_t) n_lanes, nullptr);
                st->local_val[c].resize((size_t) n_lanes, nullptr);
                st->local_tok[c].resize((size_t) n_lanes, nullptr);
                st->graph[c].resize((size_t) n_lanes, nullptr);
                for (int li = 0; li < n_lanes; ++li) {
                    st->xq_peer[c][(size_t) li] = (uint8_t*) slender::kernels::slender_cuda_peer_alloc((size_t) df2::kDrafts * q8_1_bytes(N));
                    st->go_flag[c][(size_t) li] = (unsigned*) slender::kernels::slender_cuda_peer_alloc(32u * sizeof(unsigned));
                    st->seq_r[c][(size_t) li] = dalloc<unsigned>(1);
                    st->local_val[c][(size_t) li] = dalloc<float>((size_t) DF2_SHARD_CARD_STRIDE);
                    st->local_tok[c][(size_t) li] = dalloc<int32_t>((size_t) DF2_SHARD_CARD_STRIDE);
                    if (!st->xq_peer[c][(size_t) li] || !st->go_flag[c][(size_t) li])
                        throw std::runtime_error("df2_attach: failed to allocate remote P2P staging for sharded DFlash2 head");
                }
                ck(cudaStreamCreateWithFlags(&st->st[c], cudaStreamNonBlocking), "df2 remote stream");
            }
            ck(cudaSetDevice(st->devs[0]), "set");
            own([st] {
                cudaSetDevice(st->devs[0]);
                for (int li = 0; li < st->n_lanes; ++li) {
                    if (st->cand_val[(size_t) li]) slender::kernels::slender_cuda_peer_free(st->cand_val[(size_t) li]);
                    if (st->cand_tok[(size_t) li]) slender::kernels::slender_cuda_peer_free(st->cand_tok[(size_t) li]);
                    if (st->done_flag[(size_t) li]) slender::kernels::slender_cuda_peer_free(st->done_flag[(size_t) li]);
                }
                for (int c = 1; c < NCARD; ++c) {
                    cudaSetDevice(st->devs[c]);
                    if (st->st[c]) cudaStreamSynchronize(st->st[c]);
                    for (int li = 0; li < st->n_lanes; ++li) {
                        if (st->graph[c][(size_t) li]) cudaGraphExecDestroy(st->graph[c][(size_t) li]);
                        if (st->xq_peer[c][(size_t) li]) slender::kernels::slender_cuda_peer_free(st->xq_peer[c][(size_t) li]);
                        if (st->go_flag[c][(size_t) li]) slender::kernels::slender_cuda_peer_free(st->go_flag[c][(size_t) li]);
                    }
                    if (st->st[c]) cudaStreamDestroy(st->st[c]);
                }
            });

            auto ensure_remote_graphs = [st](int nc) {
                if (st->captured_ncols == nc) return;
                for (int c = 1; c < NCARD; ++c) {
                    ck(cudaSetDevice(st->devs[c]), "set");
                    cudaStreamSynchronize(st->st[c]);
                    for (int li = 0; li < st->n_lanes; ++li) {
                        if (st->graph[c][(size_t) li]) {
                            cudaGraphExecDestroy(st->graph[c][(size_t) li]);
                            st->graph[c][(size_t) li] = nullptr;
                        }
                        const fnx_pdl::ScopeGuard pdl_g(fnx_pdl::pdl_supported());
                        ck(cudaStreamBeginCapture(st->st[c], cudaStreamCaptureModeThreadLocal), "df2 remote capture begin");
                        k_df2_shard_wait_go<<<1, 32, 0, st->st[c]>>>(st->go_flag[c][(size_t) li], st->seq_r[c][(size_t) li], st->err[c]);
                        slender::kernels::q8s_screen_topk(st->screen[c], st->wq_s[c], st->wd_s[c], st->xq_peer[c][(size_t) li], N,
                                                         st->n_rows[c], nc, DF2_SHARD_TOPK, st->k_cand, st->v0[c],
                                                         st->scr[c], st->local_val[c][(size_t) li], st->local_tok[c][(size_t) li], st->st[c]);
                        fnx_pdl::launch_pdl(k_df2_shard_push_res, dim3(1), dim3(128), 0, st->st[c],
                                            st->local_val[c][(size_t) li], st->local_tok[c][(size_t) li], nc * DF2_SHARD_TOPK,
                                            st->cand_val[(size_t) li] + (size_t) c * DF2_SHARD_CARD_STRIDE,
                                            st->cand_tok[(size_t) li] + (size_t) c * DF2_SHARD_CARD_STRIDE,
                                            st->done_flag[(size_t) li] + (size_t) c * 32u, st->seq_r[c][(size_t) li]);
                        cudaGraph_t g = nullptr;
                        ck(cudaStreamEndCapture(st->st[c], &g), "df2 remote capture end");
                        if (fnx_pdl::pdl_supported()) fnx_pdl::upgrade_and_count_pdl_edges(g);
                        ck(cudaGraphInstantiate(&st->graph[c][(size_t) li], g, 0), "df2 remote instantiate");
                        cudaGraphDestroy(g);
                        cudaGraphUpload(st->graph[c][(size_t) li], st->st[c]);
                    }
                    ck(cudaStreamSynchronize(st->st[c]), "df2 remote upload sync");
                }
                ck(cudaSetDevice(st->devs[0]), "set");
                st->captured_ncols = nc;
            };
            ensure_remote_graphs((std::max)(1, (std::min)(br.max_drafts(), df2::kDrafts)));

            df2::Bridge* br_ptr = &br;
            Engine* eng_ptr = this;
            auto head_fn = [st](const void* x_q8_1, int ncols, int topk, float* out_val, int32_t* out_tok, void* stream) {
                cudaStream_t cs = static_cast<cudaStream_t>(stream);
                int li = 0;
                for (int i = 0; i < st->n_lanes; ++i) {
                    if (st->lane_st[(size_t) i] == cs) { li = i; break; }
                }
                Df2BcastPeers peers{};
                for (int c = 1; c < NCARD; ++c) {
                    peers.xq[c] = st->xq_peer[c][(size_t) li];
                    peers.flag[c] = st->go_flag[c][(size_t) li];
                }
                const int nbytes = (int) ((size_t) ncols * q8_1_bytes(N));
                fnx_pdl::launch_pdl(k_df2_shard_bcast_doorbell, dim3(1), dim3(256), 0, cs,
                                    static_cast<const uint8_t*>(x_q8_1), nbytes, peers, st->seq0[(size_t) li]);
                slender::kernels::q8s_screen_topk(st->screen[0], st->wq_s[0], st->wd_s[0], x_q8_1, N, st->n_rows[0],
                                                 ncols, topk, st->k_cand, st->v0[0], st->scr0[(size_t) li],
                                                 st->cand_val[(size_t) li], st->cand_tok[(size_t) li], cs);
                const unsigned merge_threads = (unsigned) ((std::min)(ncols, 8) * 64);
                fnx_pdl::launch_pdl(k_df2_shard_wait_merge, dim3(1), dim3(merge_threads), 0, cs,
                                    st->cand_val[(size_t) li], st->cand_tok[(size_t) li], st->done_flag[(size_t) li],
                                    st->seq0[(size_t) li], ncols, topk, out_val, out_tok, st->err[0]);
            };
            auto pre_launch = [st, br_ptr, eng_ptr, ensure_remote_graphs]() {
                const int nc = (std::max)(1, (std::min)(br_ptr->max_drafts(), df2::kDrafts));
                ensure_remote_graphs(nc);
                const int li = (tl_df2_launch_lane >= 0 && tl_df2_launch_lane < st->n_lanes) ? tl_df2_launch_lane : 0;
                eng_ptr->on_cards([&](int c) {
                    if (c == 0) return;
                    ck(cudaGraphLaunch(st->graph[c][(size_t) li], st->st[c]), "df2 remote launch");
#if defined(_WIN32)
                    (void) cudaStreamQuery(st->st[c]);
#endif
                });
            };
            // Card 0's k_df2_shard_wait_merge already synchronized with every remote card's done_flag
            // (the final instruction of st->graph[c][li]); skip redundant blocking remote cudaStreamSynchronize.
            auto post_finish = []() {};
            br.set_external_head(std::move(head_fn), std::move(pre_launch), std::move(post_finish));
            df2_shard_head_ = true;
            std::fprintf(stderr, "slenderengine: DFlash2 shared sharded Q8S 2-bit screen active across %d cards x %d lanes (K_cand=%d/card, ~%.0f MiB Card-0 VRAM saved)\n",
                         NCARD, n_lanes, st->k_cand, (double) (515.3 + 151.6 - (double) m_.cards[0].head_screen_bytes / 1048576.0));
        }
    }
#endif
}
#else
void Engine::df2_set_launch_lane(int) {}
void Engine::df2_tap_window(int, int) {}
void Engine::df2_attach(df2::Bridge&) { throw std::runtime_error("this engine was built without DFlash2"); }
#endif

void Engine::mtp_attach(const Mtp& mtp) {
    if (mtp.cards.size() != (size_t) NCARD) throw std::runtime_error("mtp_attach: the draft layer is not on every card");
    if (kvp_slots_ < NL / 4 + 1)
        throw std::runtime_error("mtp_attach: Engine was constructed without MTP KV slot (construct Mtp before Engine)");
    mtp_ = &mtp;
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        const MtpCard& mc = mtp.cards[c];
        ck(cudaSetDevice(b.dev), "set");
        b.mtp_emb = dalloc<float>((size_t) MAXT * N);
        b.mtp_en = dalloc<float>((size_t) MAXT * N);
        b.mtp_e2 = dalloc<float>((size_t) MAXT * N);
        b.mtp_src = dalloc<float>((size_t) MAXT * D);
        b.mtp_hn = dalloc<float>((size_t) MAXT * D);
        b.mtp_h2 = dalloc<float>((size_t) MAXT * D);
        b.mtp_R = dalloc<float>((size_t) MAXT * D);
        b.mtp_kc = b.pool + (size_t) (kvp_slots_ - 1) * eng_kvp_slot(c);   // the draft layer: the pool's last slot
        b.mtp_vc = b.mtp_kc + eng_kvp_rows_halves(c, kv_fmt());
        b.lanes[0].mtp_ring = dalloc<uint16_t>((size_t) qsa_ring_rows() * 128);   // lanes after 0 carry theirs in their blocks
        b.mtp_qsa_ring = b.lanes[(size_t) cur_].mtp_ring;
        b.mtp_qsa_pooled = b.mtp_kc + 2 * eng_kvp_rows_halves(c, kv_fmt());
        b.mtp_logits = dalloc<float>((size_t) MAXT * std::max(1, mc.dv1 - mc.dv0));
        b.mtp_bv = dalloc<float>(MAXT);
        b.mtp_bi = dalloc<int>(MAXT);
        b.mtp_ctl = dalloc<int>(2);
        b.mtp_lctl = dalloc<int>(2 * MAXT);
        b.mtp_row_pos = dalloc<int>(MAXT);
        b.mtp_lane_rows = dalloc<const int*>((size_t) LANE_ROW_COLS * MAXT);
        b.mtp_pen_l = dalloc<int>((size_t) MAXT * (1 + 2 * PEN_CAP));
        b.mtp_pen_par_l = dalloc<float>((size_t) MAXT * 3);
        b.mtp_tk_v_l = dalloc<float>((size_t) MAXT * TOPK_N);
        b.mtp_tk_i_l = dalloc<int>((size_t) MAXT * TOPK_N);
        b.mtp_tk_err_l = dalloc<unsigned>(MAXT);
        b.mtp_pen = dalloc<int>(1 + 2 * PEN_CAP);
        b.mtp_pen_par = dalloc<float>(3);
        b.mtp_tk_v = dalloc<float>(TOPK_N);
        b.mtp_tk_i = dalloc<int>(TOPK_N);
        b.mtp_tk_err = dalloc<unsigned>(1);
        b.mtp_zero = dalloc<int>(1);
        ck(cudaMemset(b.mtp_zero, 0, 4), "mtp zero");
    }
    if (!h_.mtp_emb) {
        h_.mtp_emb = halloc<float>((size_t) MAXT * N);
        h_.mtp_ctl = halloc<int>(2);
        h_.mtp_lctl = halloc<int>(2 * MAXT);
        h_.mtp_row_pos = halloc<int>(MAXT);
        h_.mtp_pen_l = halloc<int>((size_t) MAXT * NCARD * (1 + 2 * PEN_CAP));
        h_.mtp_pen_par_l = halloc<float>((size_t) MAXT * 3);
        h_.mtp_tk_v_l = halloc<float>((size_t) MAXT * NCARD * TOPK_N);
        h_.mtp_tk_i_l = halloc<int>((size_t) MAXT * NCARD * TOPK_N);
        h_.mtp_tk_err_l = halloc<unsigned>((size_t) MAXT * NCARD);
        h_.mtp_pen = halloc<int>((size_t) NCARD * (1 + 2 * PEN_CAP));
        h_.mtp_pen_par = halloc<float>(3);
        h_.mtp_tk_v = halloc<float>((size_t) NCARD * TOPK_N);
        h_.mtp_tk_i = halloc<int>((size_t) NCARD * TOPK_N);
        h_.mtp_tk_err = halloc<unsigned>(NCARD);
    }
    draft_index_.assign((size_t) m_.vocab, -1);
    for (size_t i = 0; i < mtp.vocab.size(); ++i) draft_index_[(size_t) mtp.vocab[i]] = (int) i;
    if (!h_.bv) {
        h_.bv = halloc<float>(NCARD * MAXT);
        h_.bi = halloc<int>(NCARD * MAXT);
        h_.err = halloc<unsigned>(NCARD);
    }
}

// one draft-layer window of T rows from b.mtp_src (rows of D) and b.mtp_emb (the tokens' embeddings), cells at
// mtp_ctl[0]: R = fc_hidden(rms(src) w) per stream + fc_embedding(rms(emb) w), then the layer as a main attention
// layer, then the final mixer and this card's draft head rows
void Engine::mtp_enqueue(int T) {
    const float eps = m_.eps;
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        const MtpCard& mc = mtp_->cards[c];
        const LayerW& L = mc.L;
        ck(cudaSetDevice(b.dev), "set");
        rms_norm_rows(b.mtp_emb, mc.norm_emb, b.mtp_en, T, N, eps, b.st);
        quantize_q8_1(b.mtp_en, b.xq, N, T, b.st);
        dense(mc.fc_emb, b.xq, b.mtp_e2, b, T);
        rms_norm_rows(b.mtp_src, mc.norm_hid, b.mtp_hn, T, D, eps, b.st);
        quantize_q8_1(b.mtp_hn, b.xq, N, HC * T, b.st);
        for (int r0 = 0; r0 < HC * T; r0 += MAXT)   // every stream of every row through fc_hidden
            q8s_gemv(mc.fc_hid.s, N, N, (const uint8_t*) b.xq + (size_t) r0 * q8_1_bytes(N), b.mtp_h2 + (size_t) r0 * N, N,
                     std::min(MAXT, HC * T - r0), b.st);
        add_streams(b.mtp_h2, b.mtp_e2, b.mtp_R, T, b.st);
        hc_read(b.mtp_R, nullptr, nullptr, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, b.mixed, b.inj_a, b.hcs, b.ring.err, T,
                b.st, b.xq);
        attention(T, b, w, L, b.mtp_kc, b.mtp_vc, b.mtp_ctl, b.mtp_qsa_ring, b.mtp_qsa_pooled, 128);
        ring_sum(b.ring, b.bo_a, T, (const unsigned*) (b.mtp_ctl + 1), 0, b.st);
    }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        ck(cudaSetDevice(b.dev), "set");
        ffn_half(T, 1, b, m_.cards[c], mtp_->cards[c].L, b.mtp_R, b.mtp_ctl);
    }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const MtpCard& mc = mtp_->cards[c];
        ck(cudaSetDevice(b.dev), "set");
        // Solo draft() only reads the last row (T - 1) of mtp_R and its draft logits:
        // fold bo_f[T-1] into mtp_R[T-1] and run the draft LM head + argmax on 1 row instead of T rows (up to 4x faster).
        const size_t last = (size_t) (T - 1);
        hc_read(b.mtp_R + last * D, b.bo_f + last * N, b.inj_f + last * HC, mc.mix_norm, mc.mix_down, mc.mix_up, nullptr, eps,
                b.mixed, b.inj_a, b.hcs, b.ring.err, 1, b.st, b.xq);
        dense(mc.head, b.xq, b.mtp_logits, b, 1);
        penalize_row(b.mtp_logits, mc.dv1 - mc.dv0, b.mtp_pen, b.mtp_pen_par, b.st);
        argmax(b.mtp_logits, mc.dv1 - mc.dv0, 1, mc.dv0, b.mtp_bv, b.mtp_bi, b.am_keys, b.ring.err, b.st);
    }
    if (split_capturing_p2p_argmax()) {
        int valid[NCARD];
        for (int c = 0; c < NCARD; ++c) valid[c] = (mtp_->cards[c].dv1 > mtp_->cards[c].dv0) ? 1 : 0;
        split_emit_p2p_argmax(this, cb_, 1, true, valid);
    }
}


// The draft layer for several lanes in ONE window (Engine::draft_lanes): mtp_enqueue's layer, with the attention of enqueue_rows' batched windows for the draft
// layer's own K/V slot (each lane's rows at its cells on its pages). Greedy: no penalties, argmax of every row.
void Engine::mtp_enqueue_lanes(const std::vector<DraftReq>& reqs, int T) {
    const float eps = m_.eps;
    const int nl = (int) reqs.size(), mp = max_ctx_ / 4;
    std::vector<int> off((size_t) nl);
    for (int i = 0, o = 0; i < nl; ++i) off[(size_t) i] = o, o += reqs[(size_t) i].T;
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        const MtpCard& mc = mtp_->cards[c];
        const LayerW& L = mc.L;
        ck(cudaSetDevice(b.dev), "set");
        rms_norm_rows(b.mtp_emb, mc.norm_emb, b.mtp_en, T, N, eps, b.st);
        quantize_q8_1(b.mtp_en, b.xq, N, T, b.st);
        dense(mc.fc_emb, b.xq, b.mtp_e2, b, T);
        rms_norm_rows(b.mtp_src, mc.norm_hid, b.mtp_hn, T, D, eps, b.st);
        quantize_q8_1(b.mtp_hn, b.xq, N, HC * T, b.st);
        for (int r0 = 0; r0 < HC * T; r0 += MAXT)
            q8s_gemv(mc.fc_hid.s, N, N, (const uint8_t*) b.xq + (size_t) r0 * q8_1_bytes(N), b.mtp_h2 + (size_t) r0 * N, N, std::min(MAXT, HC * T - r0), b.st);
        add_streams(b.mtp_h2, b.mtp_e2, b.mtp_R, T, b.st);
        hc_read(b.mtp_R, nullptr, nullptr, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, b.mixed, b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
        // the attention as a batched window does it, on the draft layer's slot of the pool
        const bool use_qsa = (L.idx_wq != nullptr || L.idx_qk.s.q != nullptr);
        if (use_qsa) {
            if (!L.idx_wq) dense(L.idx_qk, b.xq, b.qsa_y, b, T);
            else qsa_proj(L.idx_wq, L.idx_wk, b.mixed, b.qsa_y, T, b.st);
        }
        if (L.wq.s.q && L.wk.s.q && L.wv.s.q && L.wq.n_in == L.wk.n_in && L.wq.n_in == L.wv.n_in &&
            L.wq.n_out + L.wk.n_out + L.wv.n_out >= (FNX_QWEN4 ? 1 : 8192)) {
            const Q8S ws[3] = {L.wq.s, L.wk.s, L.wv.s};
            const int rows[3] = {L.wq.n_out, L.wk.n_out, L.wv.n_out};
            float* const outs[3] = {b.qg, b.k, b.v};
            q8s_gemv_segs(ws, rows, outs, rows, 3, L.wq.n_in, b.xq, T, b.st);
        } else {
            dense(L.wq, b.xq, b.qg, b, T);
            dense(L.wk, b.xq, b.k, b, T);
            dense(L.wv, b.xq, b.v, b, T);
        }
        const int nq_run = (b.pg.hshard == 1) ? w.nq : (b.pg.hshard == 2 ? (NQH / NKVH) : NQH);
        const int nkv_run = (qsa_kv_hshard() || qsa_pix2d()) ? w.nkv : NKVH;
        for (int i = 0; i < nl; ++i) {
            const LaneDev& LD = b.lanes[(size_t) reqs[(size_t) i].lane];
            KvPages pg = b.pg;
            pg.pt = LD.pt;
            const size_t r = (size_t) off[(size_t) i];
            const int k = reqs[(size_t) i].T;
            const int* lc = b.mtp_lctl + 2 * i;
            if (use_qsa) qsa_index(b.qsa_y + r * qsa_rows(), L.idx_qn, L.idx_kn, LD.mtp_ring, b.mtp_qsa_pooled, pg, b.qsa_q + r * 512, lc, k, eps, rope_of(LD.mrope), b.st);
            if (qsa_kv_hshard())
                attn_prep_append_1kv(b.qg + r * nq_run * 2 * HD, b.k + r * nkv_run * HD, b.v + r * nkv_run * HD, L.q_norm, L.k_norm,
                                     b.mtp_kc, b.mtp_vc, pg, k, lc, eps, rope_of(LD.mrope), b.st);
            else if (qsa_pix2d())
                attn_prep_append_pix2d(b.qg + r * nq_run * 2 * HD, b.k + r * nkv_run * HD, b.v + r * nkv_run * HD, L.q_norm, L.k_norm,
                                       b.mtp_kc, b.mtp_vc, pg, b.att_ring.card, k, lc, eps, rope_of(LD.mrope), b.st);
            else
                attn_prep_append(b.qg + r * nq_run * 2 * HD, b.k + r * NKVH * HD, b.v + r * NKVH * HD, L.q_norm, L.k_norm,
                                 b.mtp_kc, b.mtp_vc, pg, b.att_ring.card, k, lc, eps, rope_of(LD.mrope), b.st);
        }
        const LaneRows lr{b.mtp_lane_rows, b.mtp_lane_rows + MAXT};
#if !FNX_HIP && FNX_ARCH >= 80
        if (use_qsa) qsa_select_lanes_fast(b.qsa_q, b.mtp_qsa_pooled, b.pg, b.qsa_scores, b.qsa_cells, b.qsa_ncells, mp, lr, T, b.att_ring.card, b.st);
#else
        if (use_qsa) qsa_select_lanes(b.qsa_q, b.mtp_qsa_pooled, b.pg, b.qsa_scores, b.qsa_cells, b.qsa_ncells, mp, lr, T, b.att_ring.card, b.st);
#endif
        if (qsa_kv_hshard()) {
            attn_part_lanes_1kv(b.qg, b.mtp_kc, b.mtp_vc, b.pg, lr, T, b.att_part, b.st,
                                use_qsa ? b.qsa_cells : nullptr, use_qsa ? b.qsa_ncells : nullptr);
            attn_finish_1kv_q8(b.qg, nullptr, b.xq, T, b.att_part, b.st);
        } else if (qsa_pix2d()) {
            attn_part_lanes_pix2d(b.qg, b.mtp_kc, b.mtp_vc, b.pg, lr, T, b.att_ring.card, b.att_part, b.st,
                                  use_qsa ? b.qsa_cells : nullptr, use_qsa ? b.qsa_ncells : nullptr);
            attn_finish_pix2d_q8(b.qg, nullptr, b.xq, b.att_ring, (const unsigned*) (b.mtp_ctl + 1), 128, T, b.att_part, b.st);
        } else {
            attn_part_lanes(b.qg, b.mtp_kc, b.mtp_vc, b.pg, lr, T, b.att_part, b.st,
                            use_qsa ? b.qsa_cells : nullptr, use_qsa ? b.qsa_ncells : nullptr, b.att_ring.card);
            attn_finish(b.qg, b.att, b.att_ring, (const unsigned*) (b.mtp_ctl + 1), 128, T, b.att_part, b.st);
            quantize_q8_1(b.att, b.xq, w.nq * HD, T, b.st);
        }
        dense(L.wo, b.xq, b.bo_a, b, T);
        ring_sum(b.ring, b.bo_a, T, (const unsigned*) (b.mtp_ctl + 1), 0, b.st);
    }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        ck(cudaSetDevice(b.dev), "set");
        ffn_half(T, 1, b, m_.cards[c], mtp_->cards[c].L, b.mtp_R, b.mtp_ctl);
    }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const MtpCard& mc = mtp_->cards[c];
        ck(cudaSetDevice(b.dev), "set");
        hc_read(b.mtp_R, b.bo_f, b.inj_f, mc.mix_norm, mc.mix_down, mc.mix_up, nullptr, eps, b.mixed, b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
        dense(mc.head, b.xq, b.mtp_logits, b, T);
        const int nv = mc.dv1 - mc.dv0;
        for (int i = 0; i < nl; ++i)   // each lane's last row, penalized as draft() does before the argmax
            if (reqs[(size_t) i].pen)
                penalize_row(b.mtp_logits + (size_t) (off[(size_t) i] + reqs[(size_t) i].T - 1) * nv, nv, b.mtp_pen_l + (size_t) i * (1 + 2 * PEN_CAP),
                             b.mtp_pen_par_l + 3 * i, b.st);
        argmax(b.mtp_logits, mc.dv1 - mc.dv0, T, mc.dv0, b.mtp_bv, b.mtp_bi, b.am_keys, b.ring.err, b.st);
        for (int i = 0; i < nl; ++i)   // and the candidates of the lanes that sample their drafts
            if (reqs[(size_t) i].cands && nv > 0) {
                ck(cudaMemsetAsync(b.mtp_tk_err_l + i, 0, 4, b.st), "draft top err");
                fnx::top_tokens(b.mtp_logits + (size_t) (off[(size_t) i] + reqs[(size_t) i].T - 1) * nv, nv, 1, mc.dv0, b.mtp_zero, b.mtp_zero, b.mtp_zero, 0,
                                b.mtp_pen_par_l + 3 * i, b.mtp_tk_v_l + (size_t) i * TOPK_N, b.mtp_tk_i_l + (size_t) i * TOPK_N, b.mtp_tk_err_l + i, b.st);
            }
    }
}

// =================================================================================================================
// MG02 Fast-Path Kernels & Per-Engine State (16B P2P Argmax Reduction, Mapped Pinned Ingest, CUDA WHILE T=1 Loop)
// Strictly gated on CUDA P2P (FNX_CUDA_PEER && !FNX_HIP); zero impact on HIP, single-GPU, or non-P2P paths.
// =================================================================================================================
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
namespace {

struct alignas(16) P2pArgmaxRow {
    float val;
    int idx;
    unsigned err;
    unsigned pad;
};

__device__ __forceinline__ uint4 ld_cv_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

// Pure GPU L2/VRAM unpack from 1 contiguous H2D DMA (`d_pack = [emb(T*N) | ple(T*N) | ctl(2)]`):
// 2.5x fewer PCIe H2D bytes (16 KB/row vs 40 KB/row), 1 DMA instead of 3, and ~0.4 us GPU L2 fan-out.
__global__ void __launch_bounds__(256)
k_unpack_ingest(const float* __restrict__ d_pack, float* __restrict__ d_R, float* __restrict__ d_ple,
                int* __restrict__ d_ctl, int T) {
    const int tid = threadIdx.x;
    const int t = blockIdx.y;
    if (t >= T) return;
    constexpr int N4 = N / 4;
    if (blockIdx.x == 0) {
        if (t == 0 && tid < 2) {
            const int* ctl_src = reinterpret_cast<const int*>(d_pack + (size_t) 2 * T * N);
            d_ctl[tid] = ctl_src[tid];
        }
        const float4* src = reinterpret_cast<const float4*>(d_pack + (size_t) t * N);
        for (int i = tid; i < N4; i += 256) {
            const float4 v = src[i];
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                reinterpret_cast<float4*>(d_R + (size_t) t * D + (size_t) c * N)[i] = v;
            }
        }
    } else {
        const float4* src = reinterpret_cast<const float4*>(d_pack + (size_t) (T + t) * N);
        float4* dst = reinterpret_cast<float4*>(d_ple + (size_t) t * N);
        for (int i = tid; i < N4; i += 256) {
            dst[i] = src[i];
        }
    }
    fnx_pdl::pdl_trigger();
}

// In-graph mapped pinned ingest (used ONLY inside persistent WHILE T=1 loop where no H2D DMA precedes iteration).
__global__ void __launch_bounds__(256)
k_mapped_ingest(const float* h_R0, const float* h_ple, const int* h_ctl,
                float* __restrict__ d_R, float* __restrict__ d_ple, int* __restrict__ d_ctl, int T) {
    const int tid = threadIdx.x;
    const int t = blockIdx.y;
    if (t >= T) return;
    constexpr int N4 = N / 4;
    const int half = blockIdx.x & 1;
    const int i0 = half * 256 + tid;
    if (blockIdx.x < 2) {
        if (t == 0 && blockIdx.x == 0 && tid < 2) {
            unsigned v;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(h_ctl + tid) : "memory");
            d_ctl[tid] = (int) v;
        }
        const uint4* src = reinterpret_cast<const uint4*>(h_R0 + (size_t) t * D);
        for (int i = i0; i < N4; i += 512) {
            const uint4 v = ld_cv_u4(src + i);
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                uint4* dst = reinterpret_cast<uint4*>(d_R + (size_t) t * D + (size_t) c * N) + i;
                *dst = v;
            }
        }
    } else {
        const uint4* src = reinterpret_cast<const uint4*>(h_ple + (size_t) t * N);
        uint4* dst = reinterpret_cast<uint4*>(d_ple + (size_t) t * N);
        for (int i = i0; i < N4; i += 512) {
            dst[i] = ld_cv_u4(src + i);
        }
    }
    fnx_pdl::pdl_trigger();
}

// Remote card c (1..NCARD-1) pushes 16B/row {val, idx, err, 0} to Card 0 peer VRAM + 1 fence + relaxed doorbell.
__global__ void __launch_bounds__(32)
k_p2p_argmax_push(const float* best_v, const int* best_i, const unsigned* err_dev, const unsigned* tagp,
                  int T, int valid_card, P2pArgmaxRow* peer_rows, unsigned* peer_flags, int card) {
    fnx_pdl::pdl_wait();
    fnx_pdl::pdl_barrier_ptr(best_v);
    fnx_pdl::pdl_barrier_ptr(best_i);
    fnx_pdl::pdl_barrier_ptr(err_dev);
    fnx_pdl::pdl_barrier_ptr(tagp);
    const unsigned tag = *tagp;
    const int set = (int) (tag & 1u);
    const int t = threadIdx.x;
    if (t < T) {
        const float v = valid_card ? best_v[t] : -INFINITY;
        const int id = valid_card ? best_i[t] : 0x7fffffff;
        const unsigned er = (t == 0) ? *err_dev : 0u;
        uint4* dst = reinterpret_cast<uint4*>(peer_rows + ((size_t) set * NCARD + (size_t) card) * MAXT + t);
        const unsigned vx = __float_as_uint(v);
        const unsigned vy = (unsigned) id;
        asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(dst), "r"(vx), "r"(vy), "r"(er), "r"(0u) : "memory");
    }
    __syncwarp();
    if (t == 0) {
        asm volatile("fence.acq_rel.sys;" ::: "memory");
        unsigned* flg = peer_flags + ((size_t) set * NCARD + (size_t) card) * 32u;
        asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(flg), "r"(tag) : "memory");
    }
}

// Card 0 waits on remote doorbells (hotspin=64), performs deterministic argmax (`val >` else `id <`) + error OR,
// and writes 1 cacheline `{err, seq, tok[0..T-1]}` to mapped pinned host RAM so host syncs ONLY Card 0.
__global__ void __launch_bounds__(32)
k_p2p_argmax_reduce(const float* best_v0, const int* best_i0, const unsigned* err0, const unsigned* tagp,
                    int T, unsigned valid_mask, const P2pArgmaxRow* local_rows, const unsigned* local_flags,
                    P2pArgmaxHostOut* host_out) {
    fnx_pdl::pdl_wait();
    fnx_pdl::pdl_barrier_ptr(best_v0);
    fnx_pdl::pdl_barrier_ptr(best_i0);
    fnx_pdl::pdl_barrier_ptr(err0);
    fnx_pdl::pdl_barrier_ptr(tagp);
    const unsigned tag = *tagp;
    const int set = (int) (tag & 1u);
    const int t = threadIdx.x;
    unsigned timeout_err = 0u;
    if (t == 0) {
        unsigned pending = ((1u << NCARD) - 1u) & ~1u;
        int spin = 0;
        const long long t0 = clock64();
        while (pending) {
#pragma unroll
            for (int c = 1; c < NCARD; ++c) {
                if (pending & (1u << c)) {
                    unsigned v;
                    asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                                 : "=r"(v)
                                 : "l"(local_flags + ((size_t) set * NCARD + (size_t) c) * 32u)
                                 : "memory");
                    if (v == tag) pending &= ~(1u << c);
                }
            }
            if (!pending) break;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            if (++spin >= 64) __nanosleep(32);
#endif
            if (clock64() - t0 > 4000000000LL) {
                timeout_err = 1u;
                break;
            }
        }
    }
    timeout_err = __shfl_sync(0xffffffffu, timeout_err, 0);
    if (t < T) {
        float bv = (valid_mask & 1u) ? best_v0[t] : -INFINITY;
        int bi = (valid_mask & 1u) ? best_i0[t] : 0x7fffffff;
#pragma unroll
        for (int c = 1; c < NCARD; ++c) {
            if (valid_mask & (1u << c)) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    local_rows + ((size_t) set * NCARD + (size_t) c) * MAXT + t);
                const uint4 v4 = ld_cv_u4(src);
                const float vc = __uint_as_float(v4.x);
                const int ic = (int) v4.y;
                if (vc > bv || (vc == bv && ic < bi)) {
                    bv = vc;
                    bi = ic;
                }
            }
        }
        host_out->tok[t] = bi;
    }
    if (t == 0) {
        unsigned err = *err0 | timeout_err;
#pragma unroll
        for (int c = 1; c < NCARD; ++c) {
            const unsigned* ep = &local_rows[((size_t) set * NCARD + (size_t) c) * MAXT].err;
            unsigned ec;
            asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(ec) : "l"(ep) : "memory");
            err |= ec;
        }
        host_out->err = err;
    }
    __syncwarp();
    if (t == 0) {
        asm volatile("fence.acq_rel.sys;" ::: "memory");
        asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(&host_out->seq), "r"(tag) : "memory");
    }
    fnx_pdl::pdl_trigger();
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
__global__ void __launch_bounds__(32)
k_while_init(unsigned* d_seen) {
    if (threadIdx.x == 0) *d_seen = 0u;
}

__global__ void __launch_bounds__(32)
k_while_poll_next(const unsigned* h_go, unsigned* d_seen, cudaGraphConditionalHandle handle) {
    if (threadIdx.x != 0) return;
    const unsigned expect = *d_seen + 1u;
    int spin = 0;
    for (;;) {
        unsigned v;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(h_go) : "memory");
        if ((int) (v - expect) >= 0) break;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        if (++spin >= 128) __nanosleep(32);
#endif
    }
    unsigned cmd;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(cmd) : "l"(h_go + 1) : "memory");
    *d_seen = expect;
    if (cmd != 1u) {
        cudaGraphSetConditional(handle, 0u);
    }
}
#endif

struct EngineFastState {
    int devs[NCARD] = {};
    cudaStream_t streams[NCARD] = {};
    P2pArgmaxRow* peer_rows = nullptr;
    unsigned* peer_flags = nullptr;
    P2pArgmaxHostOut* host_out = nullptr;
    bool peer_ok = false;

    // 1-DMA contiguous packed H2D ingest ([emb(T*N) | ple(T*N) | ctl(2)])
    float* h_in_pack = nullptr;
    float* d_in_pack[NCARD] = {};
    bool mtp_pen_dirty = false;

    // Persistent CUDA WHILE T=1 loop state
    unsigned* h_while_go = nullptr;  // [0]=seq, [1]=cmd (1=RUN, 0=STOP)
    unsigned* d_while_seen[NCARD] = {};
    cudaGraphExec_t while_exec[NCARD] = {};
    std::vector<int> while_key;
    bool while_active = false;
    unsigned while_seq = 0;
};

std::mutex g_fast_mu;
std::unordered_map<const Engine*, std::shared_ptr<EngineFastState>> g_fast_map;
std::atomic<int> g_while_active_n{0};

inline std::shared_ptr<EngineFastState> fast_find(const Engine* eng) {
    std::lock_guard<std::mutex> lk(g_fast_mu);
    auto it = g_fast_map.find(eng);
    return it == g_fast_map.end() ? nullptr : it->second;
}

}  // namespace

bool split_p2p_argmax_on(const Engine*, const std::vector<CardBuf*>& cb) {
    static const bool env_on = env_int("FNX_P2P_ARGMAX", 1) != 0;
    return env_on && !cb.empty() && cb[0]->ring.peer;
}

bool split_pack_ingest_on(const Engine* eng, const std::vector<CardBuf*>& cb) {
    static const bool env_on = env_int("FNX_PACK_INGEST", 1) != 0;
    return env_on && split_p2p_argmax_on(eng, cb);
}

bool split_while_t1_on(const Engine* eng, const std::vector<CardBuf*>& cb, bool has_df2) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    // Opt-in for pure uninterrupted raw T=1 verify bursts (when --mtp draft() is active after every verify,
    // keeping a persistent WHILE graph running would stop/sync/restart on every token).
    static const bool env_on = env_int("FNX_WHILE_T1", 0) != 0;
    return env_on && !has_df2 && split_p2p_argmax_on(eng, cb);
#else
    (void) eng; (void) cb; (void) has_df2;
    return false;
#endif
}

P2pArgmaxHostOut* split_fast_ensure(const Engine* eng, const std::vector<CardBuf*>& cb) {
    if (!split_p2p_argmax_on(eng, cb)) return nullptr;
    std::lock_guard<std::mutex> lk(g_fast_mu);
    auto it = g_fast_map.find(eng);
    if (it != g_fast_map.end()) return it->second->peer_ok ? it->second->host_out : nullptr;

    auto st = std::make_shared<EngineFastState>();
    for (int c = 0; c < NCARD; ++c) {
        st->devs[c] = cb[(size_t) c]->dev;
        st->streams[c] = cb[(size_t) c]->st;
    }
    ck(cudaSetDevice(st->devs[0]), "set");
    const size_t rows_bytes = (size_t) 2 * NCARD * MAXT * sizeof(P2pArgmaxRow);
    const size_t flags_bytes = (size_t) 2 * NCARD * 32u * sizeof(unsigned);
    st->peer_rows = (P2pArgmaxRow*) slender::kernels::slender_cuda_peer_alloc(rows_bytes);
    st->peer_flags = (unsigned*) slender::kernels::slender_cuda_peer_alloc(flags_bytes);
    if (st->peer_rows && st->peer_flags) {
        ck(cudaMemset(st->peer_rows, 0, rows_bytes), "p2p argmax rows zero");
        ck(cudaMemset(st->peer_flags, 0, flags_bytes), "p2p argmax flags zero");
        void* hp = nullptr;
        ck(cudaHostAlloc(&hp, sizeof(P2pArgmaxHostOut), cudaHostAllocPortable | cudaHostAllocMapped), "p2p argmax host out");
        std::memset(hp, 0, sizeof(P2pArgmaxHostOut));
        st->host_out = static_cast<P2pArgmaxHostOut*>(hp);
        void* wp = nullptr;
        ck(cudaHostAlloc(&wp, 4 * sizeof(unsigned), cudaHostAllocPortable | cudaHostAllocMapped), "while go buf");
        std::memset(wp, 0, 4 * sizeof(unsigned));
        st->h_while_go = static_cast<unsigned*>(wp);
        const size_t pack_bytes = ((size_t) 2 * MAXT * N + 4u) * sizeof(float);
        void* pp = nullptr;
        ck(cudaHostAlloc(&pp, pack_bytes, cudaHostAllocPortable), "pack ingest host buf");
        std::memset(pp, 0, pack_bytes);
        st->h_in_pack = static_cast<float*>(pp);
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(st->devs[c]), "set");
            ck(cudaMalloc(&st->d_while_seen[c], sizeof(unsigned)), "while seen");
            ck(cudaMemset(st->d_while_seen[c], 0, sizeof(unsigned)), "while seen zero");
            ck(cudaMalloc(&st->d_in_pack[c], pack_bytes), "pack ingest dev buf");
        }
        ck(cudaSetDevice(st->devs[0]), "set");
        st->peer_ok = true;
    } else {
        if (st->peer_rows) { slender::kernels::slender_cuda_peer_free(st->peer_rows); st->peer_rows = nullptr; }
        if (st->peer_flags) { slender::kernels::slender_cuda_peer_free(st->peer_flags); st->peer_flags = nullptr; }
        st->peer_ok = false;
    }
    g_fast_map[eng] = st;
    return st->peer_ok ? st->host_out : nullptr;
}

void split_pack_ingest_prepare(const Engine* eng, const float* h_R0, const float* h_ple, const int* h_ctl, int T) {
    auto st = fast_find(eng);
    if (!st || !st->h_in_pack) return;
    float* dst = st->h_in_pack;
    for (int t = 0; t < T; ++t) {
        std::memcpy(dst + (size_t) t * N, h_R0 + (size_t) t * D, (size_t) N * sizeof(float));
    }
    std::memcpy(dst + (size_t) T * N, h_ple, (size_t) T * N * sizeof(float));
    std::memcpy(dst + (size_t) 2 * T * N, h_ctl, 2 * sizeof(int));
}

void split_pack_ingest_upload(const Engine* eng, CardBuf& b, int c, int T) {
    auto st = fast_find(eng);
    if (!st || !st->h_in_pack || !st->d_in_pack[c]) return;
    const size_t bytes = ((size_t) 2 * T * N + 2u) * sizeof(float);
    ck(cudaMemcpyAsync(st->d_in_pack[c], st->h_in_pack, bytes, cudaMemcpyHostToDevice, b.st), "pack ingest H2D");
}

void split_emit_unpack_ingest(const Engine* eng, CardBuf& b, int c, int T) {
    auto st = fast_find(eng);
    if (!st || !st->d_in_pack[c]) return;
    k_unpack_ingest<<<dim3(2, T), 256, 0, b.st>>>(st->d_in_pack[c], b.R, b.ple_emb, b.ctl, T);
    ck(cudaGetLastError(), "k_unpack_ingest");
}

void split_emit_mapped_ingest(CardBuf& b, const float* h_R0, const float* h_ple, const int* h_ctl, int T) {
    k_mapped_ingest<<<dim3(4, T), 256, 0, b.st>>>(h_R0, h_ple, h_ctl, b.R, b.ple_emb, b.ctl, T);
    ck(cudaGetLastError(), "k_mapped_ingest");
}

void split_host_wait_p2p_argmax(const Engine*, const std::vector<CardBuf*>& cb,
                                P2pArgmaxHostOut* p2p_out, unsigned tag) {
    static const bool spin_on = env_int("FNX_HOST_SPIN", 1) != 0;
    if (!spin_on || !p2p_out) {
        ck(cudaSetDevice(cb[0]->dev), "set");
        ck(cudaStreamSynchronize(cb[0]->st), "p2p argmax sync");
        std::atomic_thread_fence(std::memory_order_acquire);
        return;
    }
    volatile const unsigned* seq_ptr = &p2p_out->seq;
    int spins = 0;
    while (*seq_ptr != tag) {
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#endif
        if ((++spins & 0x3ffff) == 0) {
            ck(cudaSetDevice(cb[0]->dev), "set");
            const cudaError_t q = cudaStreamQuery(cb[0]->st);
            if (q != cudaErrorNotReady) {
                if (*seq_ptr == tag) break;
                if (q != cudaSuccess) ck(q, "p2p argmax stream error");
                break;
            }
        }
    }
    std::atomic_thread_fence(std::memory_order_acquire);
}

bool split_mtp_pen_need_upload(const Engine* eng, bool has_pen) {
    auto st = fast_find(eng);
    if (!st) return true;
    if (has_pen) {
        st->mtp_pen_dirty = true;
        return true;
    }
    if (st->mtp_pen_dirty) {
        st->mtp_pen_dirty = false;
        return true;  // upload one zero header to reset b.mtp_pen[0]=0
    }
    return false;
}

void split_emit_p2p_argmax(const Engine* eng, const std::vector<CardBuf*>& cb, int T, bool is_draft,
                           const int* valid_cards) {
    if (!split_fast_ensure(eng, cb)) return;
    auto st = fast_find(eng);
    if (!st || !st->peer_ok) return;
    unsigned valid_mask = 0u;
    for (int c = 0; c < NCARD; ++c) {
        if (!valid_cards || valid_cards[c]) valid_mask |= (1u << c);
    }
    for (int c = 1; c < NCARD; ++c) {
        CardBuf& b = *cb[(size_t) c];
        ck(cudaSetDevice(b.dev), "set");
        const float* bv = is_draft ? b.mtp_bv : b.best_v;
        const int* bi = is_draft ? b.mtp_bi : b.best_i;
        const unsigned* tagp = reinterpret_cast<const unsigned*>((is_draft ? b.mtp_ctl : b.ctl) + 1);
        const int vflag = (valid_mask & (1u << c)) ? 1 : 0;
        fnx_pdl::launch_pdl(k_p2p_argmax_push, dim3(1), dim3(32), 0, b.st,
                            bv, bi, err_word(b), tagp, T, vflag, st->peer_rows, st->peer_flags, c);
        ck(cudaGetLastError(), "k_p2p_argmax_push");
    }
    {
        CardBuf& b0 = *cb[0];
        ck(cudaSetDevice(b0.dev), "set");
        const float* bv0 = is_draft ? b0.mtp_bv : b0.best_v;
        const int* bi0 = is_draft ? b0.mtp_bi : b0.best_i;
        const unsigned* tagp0 = reinterpret_cast<const unsigned*>((is_draft ? b0.mtp_ctl : b0.ctl) + 1);
        fnx_pdl::launch_pdl(k_p2p_argmax_reduce, dim3(1), dim3(32), 0, b0.st,
                            bv0, bi0, err_word(b0), tagp0, T, valid_mask, st->peer_rows, st->peer_flags, st->host_out);
        ck(cudaGetLastError(), "k_p2p_argmax_reduce");
    }
}

void split_p2p_argmax_clear(const Engine* eng) {
    auto st = fast_find(eng);
    if (!st || !st->peer_ok) return;
    ck(cudaSetDevice(st->devs[0]), "set");
    ck(cudaMemset(st->peer_flags, 0, (size_t) 2 * NCARD * 32u * sizeof(unsigned)), "p2p argmax flags clear");
    st->host_out->seq = 0u;
    st->host_out->err = 0u;
}

void split_while_t1_stop(const Engine* eng) {
    if (g_while_active_n.load(std::memory_order_relaxed) == 0) return;
    auto st = fast_find(eng);
    if (!st || !st->while_active) return;
    st->h_while_go[1] = 0u;  // CMD_STOP
    std::atomic_thread_fence(std::memory_order_seq_cst);
    st->h_while_go[0] = ++st->while_seq;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (int c = 0; c < NCARD; ++c) {
        cudaSetDevice(st->devs[c]);
        cudaStreamSynchronize(st->streams[c]);
    }
    cudaSetDevice(st->devs[0]);
    st->while_active = false;
    g_while_active_n.fetch_sub(1, std::memory_order_relaxed);
}

bool split_while_t1_run(const Engine* eng, const std::vector<CardBuf*>& cb,
                        const std::vector<int>& key, unsigned tag,
                        const float* h_R0, const float* h_ple, const int* h_ctl,
                        const std::function<void(const std::function<void(int)>&)>& on_cards_fn,
                        const std::function<void(int)>& enqueue_t1_body_fn,
                        int& out_tok, unsigned& out_err) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    if (!split_fast_ensure(eng, cb)) return false;
    auto st = fast_find(eng);
    if (!st || !st->peer_ok) return false;

    if (st->while_active && st->while_key == key) {
        // Persistent WHILE already running on all cards: wake in <0.5 us with ZERO cudaGraphLaunch!
        st->h_while_go[1] = 1u;  // CMD_NEXT
        std::atomic_thread_fence(std::memory_order_seq_cst);
        st->h_while_go[0] = ++st->while_seq;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    } else {
        if (st->while_active) split_while_t1_stop(eng);
        if (!st->while_exec[0] || st->while_key != key) {
            for (int c = 0; c < NCARD; ++c) {
                ck(cudaSetDevice(st->devs[c]), "set");
                if (st->while_exec[c]) {
                    ck(cudaStreamSynchronize(st->streams[c]), "while destroy sync");
                    ck(cudaGraphExecDestroy(st->while_exec[c]), "while destroy");
                    st->while_exec[c] = nullptr;
                }
            }
            cudaGraph_t outer_g[NCARD] = {};
            cudaGraph_t body_g[NCARD] = {};
            cudaGraphConditionalHandle handles[NCARD] = {};
            for (int c = 0; c < NCARD; ++c) {
                ck(cudaSetDevice(st->devs[c]), "set");
                ck(cudaGraphCreate(&outer_g[c], 0), "while graph create");
                ck(cudaGraphConditionalHandleCreate(&handles[c], outer_g[c], 1u, cudaGraphCondAssignDefault),
                   "while handle create");
                cudaKernelNodeParams kp{};
                kp.func = (void*) k_while_init;
                kp.gridDim = dim3(1);
                kp.blockDim = dim3(32);
                void* kargs[1] = {&st->d_while_seen[c]};
                kp.kernelParams = kargs;
                cudaGraphNode_t init_node = nullptr;
                ck(cudaGraphAddKernelNode(&init_node, outer_g[c], nullptr, 0, &kp), "while init node");

                cudaGraphNodeParams np{};
                np.type = cudaGraphNodeTypeConditional;
                np.conditional.handle = handles[c];
                np.conditional.type = cudaGraphCondTypeWhile;
                np.conditional.size = 1;
                cudaGraphNode_t cond_node = nullptr;
                ck(cudaGraphAddNode(&cond_node, outer_g[c], &init_node, nullptr, 1, &np), "while cond node");
                body_g[c] = np.conditional.phGraph_out[0];
                ck(cudaStreamBeginCaptureToGraph(st->streams[c], body_g[c], nullptr, nullptr, 0,
                                                 cudaStreamCaptureModeRelaxed),
                   "while capture begin");
            }
            {
                const fnx_pdl::ScopeGuard pdl_g(fnx_pdl::pdl_supported());
                split_capturing_ingest_mode() = 2;
                split_mapped_capture_ptrs() = {h_R0, h_ple, h_ctl};
                split_capturing_p2p_argmax() = true;
                try {
                    enqueue_t1_body_fn(1);
                } catch (...) {
                    split_capturing_ingest_mode() = 0;
                    split_capturing_p2p_argmax() = false;
                    for (int c = 0; c < NCARD; ++c) {
                        cudaSetDevice(st->devs[c]);
                        cudaGraph_t dummy = nullptr;
                        cudaStreamEndCapture(st->streams[c], &dummy);
                        if (outer_g[c]) cudaGraphDestroy(outer_g[c]);
                    }
                    throw;
                }
                split_capturing_ingest_mode() = 0;
                split_capturing_p2p_argmax() = false;
            }
            size_t prog_edges = 0, total_edges = 0, upg_edges = 0;
            for (int c = 0; c < NCARD; ++c) {
                ck(cudaSetDevice(st->devs[c]), "set");
                k_while_poll_next<<<1, 32, 0, st->streams[c]>>>(st->h_while_go, st->d_while_seen[c], handles[c]);
                ck(cudaGetLastError(), "k_while_poll_next");
                cudaGraph_t cap_out = nullptr;
                ck(cudaStreamEndCapture(st->streams[c], &cap_out), "while capture end");
                if (fnx_pdl::pdl_supported()) {
                    size_t tot = 0, upg = 0;
                    const size_t pe = fnx_pdl::upgrade_and_count_pdl_edges(body_g[c], &tot, &upg);
                    if (c == 0) { prog_edges = pe; total_edges = tot; upg_edges = upg; }
                }
                ck(cudaGraphInstantiate(&st->while_exec[c], outer_g[c], 0), "while instantiate");
                ck(cudaGraphUpload(st->while_exec[c], st->streams[c]), "while upload");
                ck(cudaGraphDestroy(outer_g[c]), "while graph destroy");
            }
            static std::atomic<bool> logged_while{false};
            if (env_flag("FNX_TIMING") && !logged_while.exchange(true)) {
                std::fprintf(stderr, "slenderengine: MG02 WHILE T=1 graph ready (PDL edges=%zu/%zu, LaunchCompletion=%zu)\n",
                             prog_edges, total_edges, upg_edges);
            }
            st->while_key = key;
        }
        st->h_while_go[0] = 0u;
        st->h_while_go[1] = 1u;
        st->while_seq = 0u;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        on_cards_fn([&](int c) {
            ck(cudaGraphLaunch(st->while_exec[c], st->streams[c]), "while launch");
#if defined(_WIN32)
            (void) cudaStreamQuery(st->streams[c]);
#endif
        });
        st->while_active = true;
        g_while_active_n.fetch_add(1, std::memory_order_relaxed);
    }

    // Wait for Card 0's mapped host cacheline completion (zero cudaStreamSynchronize ioctl).
    volatile const unsigned* seq_ptr = &st->host_out->seq;
    int spins = 0;
    while (*seq_ptr != tag) {
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#endif
        if ((++spins & 0x3ffff) == 0) {
            ck(cudaSetDevice(st->devs[0]), "set");
            const cudaError_t q = cudaStreamQuery(st->streams[0]);
            if (q != cudaErrorNotReady) {
                if (*seq_ptr == tag) break;
                st->while_active = false;
                g_while_active_n.fetch_sub(1, std::memory_order_relaxed);
                if (q != cudaSuccess) ck(q, "while_t1 stream error");
                throw std::runtime_error("while_t1: persistent graph exited unexpectedly");
            }
        }
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    out_tok = st->host_out->tok[0];
    out_err = st->host_out->err;
    if (out_err != 0u) split_while_t1_stop(eng);
    return true;
#else
    (void) eng; (void) cb; (void) key; (void) tag; (void) h_R0; (void) h_ple; (void) h_ctl;
    (void) on_cards_fn; (void) enqueue_t1_body_fn; (void) out_tok; (void) out_err;
    return false;
#endif
}

void split_fast_destroy(const Engine* eng) {
    std::shared_ptr<EngineFastState> st;
    {
        std::lock_guard<std::mutex> lk(g_fast_mu);
        auto it = g_fast_map.find(eng);
        if (it == g_fast_map.end()) return;
        st = std::move(it->second);
        g_fast_map.erase(it);
    }
    if (st->while_active) {
        st->h_while_go[1] = 0u;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        st->h_while_go[0] = ++st->while_seq;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        for (int c = 0; c < NCARD; ++c) {
            cudaSetDevice(st->devs[c]);
            cudaStreamSynchronize(st->streams[c]);
        }
        st->while_active = false;
        g_while_active_n.fetch_sub(1, std::memory_order_relaxed);
    }
    for (int c = 0; c < NCARD; ++c) {
        cudaSetDevice(st->devs[c]);
        if (st->while_exec[c]) cudaGraphExecDestroy(st->while_exec[c]);
        if (st->d_while_seen[c]) cudaFree(st->d_while_seen[c]);
        if (st->d_in_pack[c]) cudaFree(st->d_in_pack[c]);
    }
    cudaSetDevice(st->devs[0]);
    if (st->peer_rows) slender::kernels::slender_cuda_peer_free(st->peer_rows);
    if (st->peer_flags) slender::kernels::slender_cuda_peer_free(st->peer_flags);
    if (st->host_out) cudaFreeHost(st->host_out);
    if (st->h_while_go) cudaFreeHost(st->h_while_go);
    if (st->h_in_pack) cudaFreeHost(st->h_in_pack);
    cudaGetLastError();
}

#else

bool split_p2p_argmax_on(const Engine*, const std::vector<CardBuf*>&) { return false; }
bool split_pack_ingest_on(const Engine*, const std::vector<CardBuf*>&) { return false; }
bool split_while_t1_on(const Engine*, const std::vector<CardBuf*>&, bool) { return false; }
P2pArgmaxHostOut* split_fast_ensure(const Engine*, const std::vector<CardBuf*>&) { return nullptr; }
void split_pack_ingest_prepare(const Engine*, const float*, const float*, const int*, int) {}
void split_pack_ingest_upload(const Engine*, CardBuf&, int, int) {}
void split_emit_unpack_ingest(const Engine*, CardBuf&, int, int) {}
void split_emit_mapped_ingest(CardBuf&, const float*, const float*, const int*, int) {}
void split_host_wait_p2p_argmax(const Engine*, const std::vector<CardBuf*>&, P2pArgmaxHostOut*, unsigned) {}
bool split_mtp_pen_need_upload(const Engine*, bool) { return true; }
void split_emit_p2p_argmax(const Engine*, const std::vector<CardBuf*>&, int, bool, const int*) {}
void split_p2p_argmax_clear(const Engine*) {}
void split_while_t1_stop(const Engine*) {}
bool split_while_t1_run(const Engine*, const std::vector<CardBuf*>&, const std::vector<int>&, unsigned,
                        const float*, const float*, const int*,
                        const std::function<void(const std::function<void(int)>&)>&,
                        const std::function<void(int)>&, int&, unsigned&) { return false; }
void split_fast_destroy(const Engine*) {}

#endif

}  // namespace fnx
