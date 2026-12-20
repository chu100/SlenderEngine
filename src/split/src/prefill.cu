// fnx prompt path: a prompt's rows in chunks of up to FNX_PF_ROWS (default 4096), as llama.cpp's CUDA backend runs a batch on a V100: the
// dense matrices dequantized to f16 and multiplied with cuBLAS on the tensor cores (f16 x f16, fp32 accumulation; FNX_PF_F16ACC=1
// accumulates in f16 as llama.cpp's COMPUTE_16F does), the f32 router and the bf16 indexer projections as f32 sgemm, the
// routed experts through the decode kernels' arithmetic in jobs of up to PF_JOB rows per expert. The recurrent core and the attention
// run per group of MAXT rows through the decode kernels (each group with its own position and tag, so the recurrent
// history's parity steps as it does window by window). The sums across the cards use a ring sized for a chunk.
// What the chunk leaves is the state a run of windows over the same rows leaves: K/V, recurrent states and
// histories, the PLE history, the QSA keys, and with the draft layer attached its K/V and QSA keys too (the draft layer
// over the chunk's final residuals in windows of MAXT rows).
#include "pf_common.cuh"
#include "pf_imma_dense.cuh"
#include "engine.hpp"
#include "exl3_pack.hpp"
#include "engine_impl.hpp"
#include "env.hpp"
#include "pf_ring_plan.hpp"
#include "split_lora.hpp"
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
#include "ple_p2p.cuh"
#endif
#include "slender/kernels/lora.hpp"
#if FNX_HIP
#include "hip/rccl.h"
#endif

#include <cublas_v2.h>
#if !FNX_HIP
#include <cublasLt.h>
#endif
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>   // HIP: src/hip/mma.h (gfx12 WMMA)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <vector>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "fnx_ns.hpp"
namespace FNX_SHARED_NS {
bool moe_imma_type_ok(uint32_t type);
void moe_mma_init_device(int dev);
void moe_gate_up_swiglu_imma(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap,
                             const int8_t* x_hi, const int8_t* x_lo, const float* x_d, const int32_t* x_s,
                             float* h_f32, void* st);
void moe_down_scatter_imma(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap,
                           const int8_t* h_hi, const int8_t* h_lo, const float* h_d, const int32_t* h_s,
                           const float* topw, int topk, float* bo_f, void* st);
void moe_gate_up_swiglu_hmma(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap,
                             const uint16_t* xh, uint16_t* h16, void* st);
void moe_down_scatter_hmma(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap,
                           const uint16_t* h16, const float* topw, int topk, float* bo_f, void* st);
}  // namespace FNX_SHARED_NS

namespace FNX_NS {
#if FNX_USE_SHARED_KERNELS
using FNX_SHARED_NS::moe_imma_type_ok;
using FNX_SHARED_NS::moe_mma_init_device;
using FNX_SHARED_NS::moe_gate_up_swiglu_imma;
using FNX_SHARED_NS::moe_down_scatter_imma;
using FNX_SHARED_NS::moe_gate_up_swiglu_hmma;
using FNX_SHARED_NS::moe_down_scatter_hmma;
#endif

extern bool qsa_pix2d();
extern void attn_1kv(const float* qg, const uint16_t* kc, const uint16_t* vc, const KvPages& g, float* out,
                     const int* pos0, int T, float* scratch, void* st, const int* cells, const int* n_cells);
extern void attn_pix2d(const float* qg, const uint16_t* kc, const uint16_t* vc, const KvPages& g, float* out,
                       const AttRing& ar, const unsigned* tag, int call, const int* pos0, int T, float* scratch,
                       void* st, const int* cells, const int* n_cells);
#if !FNX_HIP && FNX_ARCH >= 80
extern void qsa_select_1pass_split(const float* q, const uint16_t* pooled, const KvPages& g, void* scratch,
                                   size_t scratch_bytes, uint16_t* sel_blks, int* cells, int* n_cells,
                                   const int* pos0, int pos0_host, int t_start, int nq, int C_total, int card, void* st);
extern void qsa_expand_blks_split(const uint16_t* sel_blks, int* cells, int* n_cells, const int* pos0, int C,
                                  int card, int hshard, void* st);
#endif

namespace {

constexpr size_t PF_WH = (size_t) 16 << 20;                      // halves: a dense matrix's f16 staging (larger ones go in slices)

// buffers carved from a block (aligned to 256 bytes); with base null it only sums the sizes
struct Arena {
    char* base;
    size_t size, off = 0;
    bool fits(size_t bytes) const { return ((off + 255) & ~(size_t) 255) + bytes <= size; }
    template <typename T> T* take(size_t n) {
        off = (off + 255) & ~(size_t) 255;
        if (off + n * sizeof(T) > size) throw std::runtime_error("prefill: an arena overflowed");
        T* p = base ? reinterpret_cast<T*>(base + off) : nullptr;
        off += n * sizeof(T);
        return p;
    }
};

__device__ __forceinline__ float pf_sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float pf_silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float pf_wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float pf_wmax(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ float pf_block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = pf_wsum(v);
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    float r = 0.f;
    for (int w = 0; w < nw; ++w) r += sh[w];
    __syncthreads();
    return r;
}

#if !FNX_27B && (FNX_NCARD == 2 || FNX_NCARD == 4)
constexpr int ATT_OWN_PF1KV = NQH / NCARD;
constexpr int ATT_QPK_PF1KV = NQH / NKVH;
constexpr int AP_W_PF = HD + 2;

__device__ __forceinline__ size_t pf_kvp_row_1h(const KvPages& g, int r) {
    return (size_t) g.pt[r / g.rows] * g.page + (size_t) (r % g.rows) * HD;
}
__device__ __forceinline__ size_t pf_kvq_row_1h(const KvPages& g, int r) {
    return (size_t) g.pt[r / g.rows] * g.page * 2 + (size_t) (r % g.rows) * HD;
}
__device__ __forceinline__ size_t pf_kvq_scale_1h(const KvPages& g, int r) {
    return (size_t) g.pt[r / g.rows] * g.page + (size_t) g.rows * HD / 2 + (size_t) (r % g.rows) * (HD / KV8_GROUP);
}
__device__ __forceinline__ int pf_kv_owned_2way(int p, int pair_rank) {
    const int b = p >> 2;
    const int blocks = (b + 1 - pair_rank) >> 1;
    return (blocks << 2) + ((b & 1) == pair_rank ? (p & 3) + 1 : 0);
}

template <bool PIX2D>
__global__ void __launch_bounds__(HD) k_kv_append_1kv(const float* k, const float* v, __half* kc, __half* vc, KvPages g,
                                                      const int* pos0p, int card) {
    const int t = blockIdx.y, r_glob = *pos0p + t, e = threadIdx.x;
    int r = r_glob;
    if constexpr (PIX2D) {
        if (((r_glob >> 2) & 1) != (card & 1)) return;
        r = ((r_glob >> 2) >> 1) * 4 + (r_glob & 3);
    }
    if (g.q8 == KV_NVFP4) {
        const size_t off = kv4_row_1h(g, r);
        fnx_kv4_store_256(reinterpret_cast<uint8_t*>(kc) + off, e, k[(size_t) t * HD + e]);
        fnx_kv4_store_256(reinterpret_cast<uint8_t*>(vc) + off, e, v[(size_t) t * HD + e]);
        return;
    }
    if (g.q8 == KV_Q8) {
        int8_t *kq = reinterpret_cast<int8_t*>(kc), *vq = reinterpret_cast<int8_t*>(vc);
        const size_t at = pf_kvq_row_1h(g, r), sc = pf_kvq_scale_1h(g, r);
        const float x[2] = {k[(size_t) t * HD + e], v[(size_t) t * HD + e]};
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const float d = pf_wmax(fabsf(x[w])) / 127.f, id = d != 0.f ? 1.f / d : 0.f;
            (w ? vq : kq)[at + e] = (int8_t) roundf(x[w] * id);
            if ((e & 31) == 0) (w ? vc : kc)[sc + e / KV8_GROUP] = __float2half_rn(d);
        }
        return;
    }
    const size_t at = pf_kvp_row_1h(g, r);
    kc[at + e] = __float2half_rn(k[(size_t) t * HD + e]);
    vc[at + e] = __float2half_rn(v[(size_t) t * HD + e]);
}

#if FNX_HIP || FNX_ARCH < 80
constexpr int APC_1KV = 32;
constexpr int AP_NPT_1KV = APC_1KV / 16;
constexpr int AP_THREADS_1KV = 256;
constexpr int AP_LD_1KV = HD + 8;
constexpr int AP_LDF_1KV = HD + 4;
constexpr int AP_PLD_1KV = APC_1KV + 8;
constexpr int AP_TOK_1KV = 16 / ATT_OWN_PF1KV;   // TP2 Qwen4: 2x8=16, TP4 Qwen4: 4x4=16, TP2 FN: 1x12=12, TP4 FN: 2x6=12
constexpr size_t AP_SMEM_1KV =
    sizeof(__half) * (16 * AP_LD_1KV + APC_1KV * AP_LD_1KV + 16 * AP_PLD_1KV) + sizeof(float) * (16 * AP_LDF_1KV + 3 * 16);
static_assert(ATT_OWN_PF1KV <= 16 && AP_TOK_1KV >= 1 && AP_TOK_1KV * ATT_OWN_PF1KV <= 16 && HD == 256 && KV8_GROUP == 32,
              "1-KV-head TP2/TP4 prompt attention geometry");
static_assert(AP_SMEM_1KV <= 48 * 1024, "k_pf_attn_1kv SMEM must fit in 48 KB");
static_assert(AP_THREADS_1KV / 32 * 2 * 16 == HD, "eight warps of two 16-column O tiles");
static_assert(AP_THREADS_1KV / 32 * APC_1KV <= AP_LDF_1KV && APC_1KV % 16 == 0, "the S partials of a tile side by side in st");

__global__ void __launch_bounds__(AP_THREADS_1KV) k_pf_attn_1kv(const float* __restrict__ qg, const __half* __restrict__ kc,
                                                                const __half* __restrict__ vc, KvPages g, const int* __restrict__ pos0p,
                                                                const int* __restrict__ cells, const int* __restrict__ n_cells,
                                                                int r0, int n_tot, int maxsel, float* __restrict__ out) {
    using namespace nvcuda;
    extern __shared__ __align__(16) unsigned char ap_smem[];
    __half* qh = reinterpret_cast<__half*>(ap_smem);
    __half* kv = qh + 16 * AP_LD_1KV;
    __half* ph = kv + APC_1KV * AP_LD_1KV;
    float* st = reinterpret_cast<float*>(ph + 16 * AP_PLD_1KV);
    float* sm = st + 16 * AP_LDF_1KV;
    float* sz = sm + 16;
    float* ssc = sz + 16;
    const int t0 = r0 + blockIdx.x * AP_TOK_1KV, nt = min(AP_TOK_1KV, r0 + n_tot - t0);
    const int tid = threadIdx.x, warp = tid >> 5;
    const int orow = tid / 16, ocol = tid % 16;
    const float scale = rsqrtf((float) HD);
    constexpr int AP_GL = APC_1KV * HD / 8 / AP_THREADS_1KV;
    static_assert(APC_1KV * HD / 8 % AP_THREADS_1KV == 0, "a tile's loads spread evenly");

    auto run_group = [&](int base_t, int ntok, const int* list) {
        const int valid_rows = ntok * ATT_OWN_PF1KV;
        const int ctx = list ? n_cells[base_t] : (*pos0p + base_t + ntok);
        for (int e = tid; e < 16 * HD; e += AP_THREADS_1KV) {
            const int r = e / HD, d = e % HD;
            float x = 0.f;
            if (r < valid_rows) {
                const int tk = r / ATT_OWN_PF1KV, hl = r % ATT_OWN_PF1KV;
                x = qg[((size_t) (base_t + tk) * ATT_OWN_PF1KV + hl) * 2 * HD + d];
            }
            qh[r * AP_LD_1KV + d] = __float2half_rn(x);
        }
        if (tid < 16) {
            sm[tid] = -INFINITY;
            sz[tid] = 0.f;
        }
        float o[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) o[j] = 0.f;
        auto gather = [&](const __half* base, int c, int nr, uint4 (&r)[AP_GL]) {
#pragma unroll
            for (int i = 0; i < AP_GL; ++i) {
                const int e = tid + i * AP_THREADS_1KV, pp = e / (HD / 8), d8 = e % (HD / 8);
                r[i] = make_uint4(0, 0, 0, 0);
                if (pp < nr) {
                    const int pos = list ? list[c + pp] : c + pp;
                    if (g.q8 == KV_NVFP4) {
                        r[i] = fnx_kv4_load8_h(reinterpret_cast<const uint8_t*>(base) + kv4_row_1h(g, pos), d8 * 8);
                    } else if (g.q8 == KV_Q8) {
                        const size_t at = pf_kvq_row_1h(g, pos) + (size_t) d8 * 8;
                        const uint2 q = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(base) + at);
                        const float d = __half2float(base[pf_kvq_scale_1h(g, pos) + (d8 * 8) / KV8_GROUP]);
                        const int8_t* qb = reinterpret_cast<const int8_t*>(&q);
                        __align__(16) __half h[8];
#pragma unroll
                        for (int k = 0; k < 8; ++k) h[k] = __float2half_rn(qb[k] * d);
                        r[i] = *reinterpret_cast<const uint4*>(h);
                    } else {
                        r[i] = *reinterpret_cast<const uint4*>(base + pf_kvp_row_1h(g, pos) + (size_t) d8 * 8);
                    }
                }
            }
        };
        auto place = [&](const uint4 (&r)[AP_GL]) {
#pragma unroll
            for (int i = 0; i < AP_GL; ++i) {
                const int e = tid + i * AP_THREADS_1KV, pp = e / (HD / 8), d8 = e % (HD / 8);
                *reinterpret_cast<uint4*>(kv + pp * AP_LD_1KV + d8 * 8) = r[i];
            }
        };
        uint4 kr[AP_GL], vr[AP_GL];
        if (ctx > 0) gather(kc, 0, min(APC_1KV, ctx), kr);
        for (int c0 = 0; c0 < ctx; c0 += APC_1KV) {
            const int np = min(APC_1KV, ctx - c0);
            __syncthreads();
            place(kr);
            gather(vc, c0, np, vr);
            __syncthreads();
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs[AP_NPT_1KV];
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) wmma::load_matrix_sync(fa[ks], qh + warp * 32 + ks * 16, AP_LD_1KV);
#pragma unroll
                for (int pt = 0; pt < AP_NPT_1KV; ++pt) {
                    wmma::fill_fragment(fs[pt], 0.f);
#pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        wmma::load_matrix_sync(fb, kv + pt * 16 * AP_LD_1KV + warp * 32 + ks * 16, AP_LD_1KV);
                        wmma::mma_sync(fs[pt], fa[ks], fb, fs[pt]);
                    }
                    wmma::store_matrix_sync(st + warp * APC_1KV + pt * 16, fs[pt], AP_LDF_1KV, wmma::mem_row_major);
                }
            }
            __syncthreads();
            {
                const int r = tid / 16, c = tid % 16;
                const int r_ctx = (r < valid_rows) ? (list ? ctx : (*pos0p + base_t + r / ATT_OWN_PF1KV + 1)) : 0;
                float sv[AP_NPT_1KV], mx = -INFINITY;
#pragma unroll
                for (int u = 0; u < AP_NPT_1KV; ++u) {
                    float sacc = 0.f;
#pragma unroll
                    for (int w = 0; w < AP_THREADS_1KV / 32; ++w) sacc += st[r * AP_LDF_1KV + w * APC_1KV + u * 16 + c];
                    sv[u] = (c0 + c + 16 * u < r_ctx) ? sacc * scale : -INFINITY;
                    mx = fmaxf(mx, sv[u]);
                }
#pragma unroll
                for (int off = 8; off; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 16));
                const float mo = sm[r], mn = fmaxf(mo, mx);
                float ps = 0.f;
#pragma unroll
                for (int u = 0; u < AP_NPT_1KV; ++u) {
                    const float p = sv[u] == -INFINITY ? 0.f : __expf(sv[u] - mn);
                    ps += p;
                    ph[r * AP_PLD_1KV + u * 16 + c] = __float2half_rn(p);
                }
#pragma unroll
                for (int off = 8; off; off >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, off, 16);
                __syncwarp();
                if (c == 0) {
                    const float sc = mo == -INFINITY ? 0.f : __expf(mo - mn);
                    ssc[r] = sc;
                    sz[r] = sz[r] * sc + ps;
                    sm[r] = mn;
                }
            }
            __syncthreads();
            place(vr);
            __syncthreads();
            if (c0 + APC_1KV < ctx) gather(kc, c0 + APC_1KV, min(APC_1KV, ctx - c0 - APC_1KV), kr);
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp[AP_NPT_1KV];
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo;
#pragma unroll
                for (int ks = 0; ks < AP_NPT_1KV; ++ks) wmma::load_matrix_sync(fp[ks], ph + ks * 16, AP_PLD_1KV);
#pragma unroll
                for (int ct = 0; ct < 2; ++ct) {
                    const int d0 = warp * 32 + ct * 16;
                    wmma::fill_fragment(fo, 0.f);
#pragma unroll
                    for (int ks = 0; ks < AP_NPT_1KV; ++ks) {
                        wmma::load_matrix_sync(fv, kv + ks * 16 * AP_LD_1KV + d0, AP_LD_1KV);
                        wmma::mma_sync(fo, fp[ks], fv, fo);
                    }
                    wmma::store_matrix_sync(st + d0, fo, AP_LDF_1KV, wmma::mem_row_major);
                }
            }
            __syncthreads();
            const float sc = ssc[orow];
#pragma unroll
            for (int j = 0; j < 16; ++j) o[j] = fmaf(o[j], sc, st[orow * AP_LDF_1KV + ocol + 16 * j]);
        }
        __syncthreads();
        if (orow < valid_rows) {
            const int tk = orow / ATT_OWN_PF1KV, hl = orow % ATT_OWN_PF1KV;
            const float inv_z = 1.0f / sz[orow];
            const float* gate = qg + ((size_t) (base_t + tk) * ATT_OWN_PF1KV + hl) * 2 * HD + HD;
            float* dst = out + ((size_t) (base_t + tk) * ATT_OWN_PF1KV + hl) * HD;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int d = ocol + 16 * j;
                dst[d] = (o[j] * inv_z) * pf_sigm(gate[d]);
            }
        }
    };

    bool all_dense = true;
    if (cells) {
        for (int k = 0; k < nt; ++k)
            if (n_cells[t0 + k] >= 0) { all_dense = false; break; }
    }
    if (all_dense) {
        run_group(t0, nt, nullptr);
    } else {
        for (int tk = 0; tk < nt; ++tk) {
            if (tk > 0) __syncthreads();
            const int t = t0 + tk;
            const int* list = cells && n_cells[t] >= 0 ? cells + (size_t) t * maxsel : nullptr;
            run_group(t, 1, list);
        }
    }
}
#else  // !FNX_HIP && FNX_ARCH >= 80: Pillar 03 Lossless L2-Native Transposed 1Q Wheel for 1-KV-Head & TP4 PIX-2D (0 B spills!)

constexpr int PF1_THREADS = 128;
constexpr int PF1_G = ATT_QPK_PF1KV;              // 8 on Qwen4, 12 on FN
constexpr int PF1_NHT = (PF1_G + 7) / 8;          // 1 on Qwen4, 2 on FN
constexpr int PF1_MB = HD / 16;                   // 16 micro-blocks of 16 dims
static_assert(HD == 256 && PF1_G <= 16 && KV8_GROUP == 32, "1-KV-head lossless 1Q wheel geometry");

__device__ __forceinline__ void pf1_cp16(void* smem, const void* gmem, bool valid) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void pf1_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void pf1_cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void pf1_imma16816_ss(int* c, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}
__device__ __forceinline__ void pf1_imma16832_ss(int* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void pf1_imma16832_su(int* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void pf1_hmma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pf1_e2m1x4_to_i8x2_4(uint32_t u16) {
    const uint32_t m = u16 & 0x7777u;
    const uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, m);
    const uint32_t neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, m);
    const uint32_t sm  = __byte_perm(0x00000000u, 0x000000FFu, (u16 & 0x8888u) >> 1);
    return (pos & ~sm) | (neg & sm);
}
__device__ __forceinline__ uint32_t pf1_e2m1x2_to_f16x2_bits(uint32_t u8) {
    const uint32_t sel = ((u8 & 0x07u) << 4) | ((u8 & 0x70u) << 8);
    return __byte_perm(0x3E3C3800u, 0x46444240u, sel) | ((u8 & 0x08u) << 12) | ((u8 & 0x80u) << 24);
}
__device__ __forceinline__ float pf1_ue4m3_to_f32(uint8_t x) {
    const uint32_t u = (x == 0x7Fu) ? 0u : (uint32_t) x;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((unsigned short) u));
    return __half2float(__ushort_as_half((uint16_t) (h2 & 0xFFFFu)));
#else
    return fnx_ue4m3_to_f32(x);
#endif
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ __half2 pf1_ue4m3x2_to_f16x2(uint8_t s0, uint8_t s1) {
    const uint32_t u0 = (s0 == 0x7Fu) ? 0u : (uint32_t) s0;
    const uint32_t u1 = (s1 == 0x7Fu) ? 0u : (uint32_t) s1;
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"((unsigned short) (u0 | (u1 << 8))));
    return *reinterpret_cast<const __half2*>(&h2_bits);
}
#endif
__device__ __forceinline__ void pf1_split3_s256(float x, int& d2, int& d1, int& d0) {
    const int32_t xi = max(-8323072, min(8323072, __float2int_rn(x)));
    const int8_t b0 = (int8_t) (xi & 0xFF);
    const int32_t r1 = (xi - (int32_t) b0) >> 8;
    const int8_t b1 = (int8_t) (r1 & 0xFF);
    const int32_t r2 = (r1 - (int32_t) b1) >> 8;
    d0 = (int) b0; d1 = (int) b1; d2 = (int) r2;
}
__device__ __forceinline__ uint32_t pf1_pack4_i8(int a, int b, int c, int d) {
    return (uint32_t) (a & 0xFF) | ((uint32_t) (b & 0xFF) << 8)
         | ((uint32_t) (c & 0xFF) << 16) | ((uint32_t) (d & 0xFF) << 24);
}
__device__ __forceinline__ void pf1_pack4_u24(uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
                                              uint32_t& b0, uint32_t& b1, uint32_t& b2) {
    b0 = (u0 & 0xFFu) | ((u1 & 0xFFu) << 8) | ((u2 & 0xFFu) << 16) | ((u3 & 0xFFu) << 24);
    b1 = ((u0 >> 8) & 0xFFu) | (((u1 >> 8) & 0xFFu) << 8) | (((u2 >> 8) & 0xFFu) << 16) | (((u3 >> 8) & 0xFFu) << 24);
    b2 = ((u0 >> 16) & 0xFFu) | (((u1 >> 16) & 0xFFu) << 8) | (((u2 >> 16) & 0xFFu) << 16) | (((u3 >> 16) & 0xFFu) << 24);
}
__device__ __forceinline__ void pf1_split2_p_f16(float e, uint16_t& hi_u, uint16_t& lo_u) {
    const float es = e * 16384.0f;
    const __half h = __float2half_rn(es);
    const __half l = __float2half_rn((es - __half2float(h)) * 2048.0f);
    hi_u = __half_as_ushort(h);
    lo_u = __half_as_ushort(l);
}
__device__ __forceinline__ int pf1_swz_q8(int cell, int byte) {
    return cell * 256 + (((byte >> 4) ^ (cell & 7)) << 4) + (byte & 15);
}
__device__ __forceinline__ int pf1_swz_f16(int cell, int elem) {
    return cell * 256 + (((elem >> 3) ^ (cell & 7)) << 3) + (elem & 7);
}

struct alignas(16) Pf1Kv4Row {
    uint8_t qs[128];
    uint8_t d[16];
};
static_assert(sizeof(Pf1Kv4Row) == KV4_ROW_BYTES, "Pf1Kv4Row must be 144 B");

struct Pf1SmemQ8 {
    static constexpr int CH = 32;
    int8_t kv[2][CH][256];
    __half sc[2][CH][8];
    uint32_t q_i8[3][PF1_NHT * 8][64];
    float q_inv[PF1_NHT * 8][8];
    float p0[PF1_G][CH + 4];
    float p1[PF1_G][CH + 4];
    float alpha[16], lsum[16], mrow[16];
    int32_t page[2][CH];
    int32_t rem[2][CH];
};
struct Pf1SmemNvfp4 {
    static constexpr int CH = 64;
    Pf1Kv4Row kv[2][CH];
    uint32_t q_i8[3][PF1_NHT * 8][64];
    float q_inv[PF1_NHT * 8][PF1_MB];
    float p[PF1_G][CH + 4];
    uint16_t p_hi[PF1_NHT * 8][CH + 8];
    uint16_t p_lo[PF1_NHT * 8][CH + 8];
    float alpha[16], lsum[16], mrow[16];
    int32_t page[2][CH];
    int32_t rem[2][CH];
};
struct Pf1SmemF16 {
    static constexpr int CH = 32;
    static constexpr int NBUF = (PF1_G <= 8) ? 2 : 1;
    uint16_t kv[NBUF][CH][256];
    uint16_t q_hi[PF1_NHT * 8][256];
    uint16_t q_lo[PF1_NHT * 8][256];
    float q_scale[PF1_NHT * 8];
    float p0[PF1_G][CH + 4];
    float p1[PF1_G][CH + 4];
    uint16_t p_hi[PF1_NHT * 8][CH + 8];
    uint16_t p_lo[PF1_NHT * 8][CH + 8];
    float alpha[16], lsum[16], mrow[16];
    int32_t page[2][CH];
    int32_t rem[2][CH];
};
static_assert(sizeof(Pf1SmemQ8) <= 48 * 1024 && sizeof(Pf1SmemNvfp4) <= 48 * 1024 && sizeof(Pf1SmemF16) <= 48 * 1024,
              "1-KV-head lossless 1Q wheel SMEM must fit in 48 KiB");

// ---- 1. Lossless 1Q KV_Q8 Wheel (1 KV head: TP2 1KV & TP4 PIX-2D, 7.15e-7 vs FP64, 0 B spills, 3 CTAs/SM!) ----
template <bool PIX2D>
__global__ void __launch_bounds__(PF1_THREADS, 3)
k_pf_attn_1kv_wheel_q8(const float* __restrict__ qg, const __half* __restrict__ kc, const __half* __restrict__ vc,
                       KvPages g, const int* __restrict__ pos0p, const int* __restrict__ cells, const int* __restrict__ n_cells,
                       int card, int C, int r0, int maxsel, float* __restrict__ out) {
    extern __shared__ __align__(16) unsigned char raw[];
    Pf1SmemQ8& S = *reinterpret_cast<Pf1SmemQ8*>(raw);
    constexpr int CH = Pf1SmemQ8::CH;
    const int tq = r0 + blockIdx.x;
    const int nh = PF1_G;
    const int* list = cells && n_cells[tq] >= 0 ? cells + (size_t) tq * maxsel : nullptr;
    const int n = list ? n_cells[tq] : (PIX2D ? pf_kv_owned_2way(*pos0p + tq, card & 1) : (*pos0p + tq + 1));
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const float* q = qg + (size_t) tq * PF1_G * 2 * HD;
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);

    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

    {
        constexpr int n_rows_q = PF1_NHT * 8;
#pragma unroll
        for (int r = 0; r < n_rows_q / 4; ++r) {
            const int h = warp * (n_rows_q / 4) + r;
            const int g32 = gid;
            float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (h < nh) {
                v0 = *reinterpret_cast<const float4*>(q + (size_t) h * 2 * HD + g32 * 32 + tig * 4);
                v1 = *reinterpret_cast<const float4*>(q + (size_t) h * 2 * HD + g32 * 32 + 16 + tig * 4);
            }
            float mx = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
                             fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            constexpr float kQ24 = 8323072.0f;
            const float raw_up = mx > 0.0f ? (kQ24 / mx) : 0.0f;
            const float up = isfinite(raw_up) ? raw_up : 0.0f;
            if (tig == 0) S.q_inv[h][g32] = mx * (1.0f / 127.0f) * scale_log2;
            int d2[4], d1[4], d0[4];
            pf1_split3_s256(v0.x * up, d2[0], d1[0], d0[0]); pf1_split3_s256(v0.y * up, d2[1], d1[1], d0[1]);
            pf1_split3_s256(v0.z * up, d2[2], d1[2], d0[2]); pf1_split3_s256(v0.w * up, d2[3], d1[3], d0[3]);
            S.q_i8[2][h][g32 * 8 + tig] = pf1_pack4_i8(d2[0], d2[1], d2[2], d2[3]);
            S.q_i8[1][h][g32 * 8 + tig] = pf1_pack4_i8(d1[0], d1[1], d1[2], d1[3]);
            S.q_i8[0][h][g32 * 8 + tig] = pf1_pack4_i8(d0[0], d0[1], d0[2], d0[3]);
            pf1_split3_s256(v1.x * up, d2[0], d1[0], d0[0]); pf1_split3_s256(v1.y * up, d2[1], d1[1], d0[1]);
            pf1_split3_s256(v1.z * up, d2[2], d1[2], d0[2]); pf1_split3_s256(v1.w * up, d2[3], d1[3], d0[3]);
            S.q_i8[2][h][g32 * 8 + 4 + tig] = pf1_pack4_i8(d2[0], d2[1], d2[2], d2[3]);
            S.q_i8[1][h][g32 * 8 + 4 + tig] = pf1_pack4_i8(d1[0], d1[1], d1[2], d1[3]);
            S.q_i8[0][h][g32 * 8 + 4 + tig] = pf1_pack4_i8(d0[0], d0[1], d0[2], d0[3]);
        }
    }

    const int n_chunks = (n + CH - 1) / CH;
    const int8_t* kb = reinterpret_cast<const int8_t*>(kc);
    const int8_t* vb = reinterpret_cast<const int8_t*>(vc);
    auto fill_rows = [&](int ci, int rbuf) {
        const int c0 = ci * CH;
        if (t < CH) {
            if (c0 + t < n) {
                const int cell = list ? __ldg(list + c0 + t) : (c0 + t);
                S.page[rbuf][t] = __ldg(g.pt + cell / g.rows);
                S.rem[rbuf][t] = cell % g.rows;
            } else {
                S.page[rbuf][t] = -1;
                S.rem[rbuf][t] = 0;
            }
        }
    };
    auto stage_plane = [&](int kv_idx, int rbuf) {
        const int8_t* pool = (kv_idx == 0) ? kb : vb;
        const __half* sp = (kv_idx == 0) ? kc : vc;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = t + j * PF1_THREADS;
            const int cell = idx >> 4, pc = idx & 15;
            const int pg = S.page[rbuf][cell];
            const bool ok = pg >= 0;
            const size_t off = ok ? ((size_t) pg * g.page * 2 + (size_t) S.rem[rbuf][cell] * HD + (size_t) pc * 16u) : 0u;
            pf1_cp16(&S.kv[kv_idx][0][0] + pf1_swz_q8(cell, pc * 16), pool + off, ok);
        }
        if (t < CH) {
            const int pg = S.page[rbuf][t];
            if (pg >= 0) {
                const size_t off_s = (size_t) pg * g.page + (size_t) g.rows * HD / 2
                                   + (size_t) S.rem[rbuf][t] * (HD / KV8_GROUP);
                *reinterpret_cast<uint4*>(&S.sc[kv_idx][t][0]) = *reinterpret_cast<const uint4*>(sp + off_s);
            } else {
                *reinterpret_cast<uint4*>(&S.sc[kv_idx][t][0]) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    float acc[4][PF1_NHT][4];
#pragma unroll
    for (int bi = 0; bi < 4; ++bi)
#pragma unroll
        for (int ht = 0; ht < PF1_NHT; ++ht)
            acc[bi][ht][0] = acc[bi][ht][1] = acc[bi][ht][2] = acc[bi][ht][3] = 0.0f;

    if (n_chunks > 0) {
        fill_rows(0, 0);
        __syncthreads();
        stage_plane(0, 0);
        pf1_cp_commit();
        stage_plane(1, 0);
        pf1_cp_commit();
        if (n_chunks > 1) fill_rows(1, 1);
    }

#pragma unroll 1
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int st = ci & 1, nst = st ^ 1;
        const bool more = ci + 1 < n_chunks;
        pf1_cp_wait<1>();
        __syncthreads();

        {
            const int cb = (warp >> 1) * 16, g_lo = (warp & 1) * 4;
            const int c0 = cb + gid, c1 = c0 + 8;
            const int8_t* Kbase = &S.kv[0][0][0];
            float score[PF1_NHT][4];
#pragma unroll
            for (int ht = 0; ht < PF1_NHT; ++ht)
                score[ht][0] = score[ht][1] = score[ht][2] = score[ht][3] = 0.0f;
#pragma unroll
            for (int gi = 0; gi < 4; ++gi) {
                const int g32 = g_lo + gi;
                uint32_t ka[4];
                ka[0] = *reinterpret_cast<const uint32_t*>(Kbase + pf1_swz_q8(c0, g32 * 32 + tig * 4));
                ka[1] = *reinterpret_cast<const uint32_t*>(Kbase + pf1_swz_q8(c1, g32 * 32 + tig * 4));
                ka[2] = *reinterpret_cast<const uint32_t*>(Kbase + pf1_swz_q8(c0, g32 * 32 + 16 + tig * 4));
                ka[3] = *reinterpret_cast<const uint32_t*>(Kbase + pf1_swz_q8(c1, g32 * 32 + 16 + tig * 4));
                const float ks0 = __half2float(S.sc[0][c0][g32]);
                const float ks1 = __half2float(S.sc[0][c1][g32]);
#pragma unroll
                for (int ht = 0; ht < PF1_NHT; ++ht) {
                    const int h_gid = ht * 8 + gid;
                    int c2[4] = {0, 0, 0, 0}, c1v[4] = {0, 0, 0, 0}, c0v[4] = {0, 0, 0, 0};
                    pf1_imma16832_ss(c2, ka, S.q_i8[2][h_gid][g32 * 8 + tig], S.q_i8[2][h_gid][g32 * 8 + 4 + tig]);
                    pf1_imma16832_ss(c1v, ka, S.q_i8[1][h_gid][g32 * 8 + tig], S.q_i8[1][h_gid][g32 * 8 + 4 + tig]);
                    pf1_imma16832_ss(c0v, ka, S.q_i8[0][h_gid][g32 * 8 + tig], S.q_i8[0][h_gid][g32 * 8 + 4 + tig]);
                    const float q0s = S.q_inv[ht * 8 + 2 * tig][g32];
                    const float q1s = S.q_inv[ht * 8 + 2 * tig + 1][g32];
                    const float v00 = fmaf(fmaf((float) c0v[0], 1.0f / 256.0f, (float) c1v[0]), 1.0f / 256.0f, (float) c2[0]);
                    const float v01 = fmaf(fmaf((float) c0v[1], 1.0f / 256.0f, (float) c1v[1]), 1.0f / 256.0f, (float) c2[1]);
                    const float v10 = fmaf(fmaf((float) c0v[2], 1.0f / 256.0f, (float) c1v[2]), 1.0f / 256.0f, (float) c2[2]);
                    const float v11 = fmaf(fmaf((float) c0v[3], 1.0f / 256.0f, (float) c1v[3]), 1.0f / 256.0f, (float) c2[3]);
                    score[ht][0] = fmaf(v00, q0s * ks0, score[ht][0]);
                    score[ht][1] = fmaf(v01, q1s * ks0, score[ht][1]);
                    score[ht][2] = fmaf(v10, q0s * ks1, score[ht][2]);
                    score[ht][3] = fmaf(v11, q1s * ks1, score[ht][3]);
                }
            }
            auto dst_p = (warp & 1) ? S.p1 : S.p0;
#pragma unroll
            for (int ht = 0; ht < PF1_NHT; ++ht) {
                const int h0l = ht * 8 + 2 * tig, h1l = h0l + 1;
                if (h0l < nh) { dst_p[h0l][c0] = score[ht][0]; dst_p[h0l][c1] = score[ht][2]; }
                if (h1l < nh) { dst_p[h1l][c0] = score[ht][1]; dst_p[h1l][c1] = score[ht][3]; }
            }
        }

        __syncthreads();
        if (more) stage_plane(0, nst);
        pf1_cp_commit();

        if (t < nh * 8) {
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = S.page[st][c] >= 0 ? (S.p0[r][c] + S.p1[r][c]) : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r], m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = (x[j] == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                S.p0[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (sub == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        pf1_cp_wait<1>();
        __syncthreads();

        {
            const int8_t* Vbase = &S.kv[1][0][0];
            float p_lo[PF1_NHT][4], p_hi[PF1_NHT][4];
#pragma unroll
            for (int ht = 0; ht < PF1_NHT; ++ht) {
                const int h = ht * 8 + gid;
                if (h < nh) {
                    const float4 v0 = *reinterpret_cast<const float4*>(&S.p0[h][tig * 4]);
                    const float4 v1 = *reinterpret_cast<const float4*>(&S.p0[h][16 + tig * 4]);
                    p_lo[ht][0] = v0.x; p_lo[ht][1] = v0.y; p_lo[ht][2] = v0.z; p_lo[ht][3] = v0.w;
                    p_hi[ht][0] = v1.x; p_hi[ht][1] = v1.y; p_hi[ht][2] = v1.z; p_hi[ht][3] = v1.w;
                } else {
                    p_lo[ht][0] = p_lo[ht][1] = p_lo[ht][2] = p_lo[ht][3] = 0.0f;
                    p_hi[ht][0] = p_hi[ht][1] = p_hi[ht][2] = p_hi[ht][3] = 0.0f;
                }
            }
#pragma unroll
            for (int gi = 0; gi < 2; ++gi) {
                const int g32 = warp * 2 + gi;
                float vs_lo[4], vs_hi[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    vs_lo[e] = __half2float(S.sc[1][tig * 4 + e][g32]);
                    vs_hi[e] = __half2float(S.sc[1][16 + tig * 4 + e][g32]);
                }
                uint32_t pb2[PF1_NHT][2], pb1[PF1_NHT][2], pb0[PF1_NHT][2];
                float pinv0[PF1_NHT], pinv1[PF1_NHT];
#pragma unroll
                for (int ht = 0; ht < PF1_NHT; ++ht) {
                    float w_lo[4], w_hi[4], mx = 0.0f;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        w_lo[e] = p_lo[ht][e] * vs_lo[e];
                        w_hi[e] = p_hi[ht][e] * vs_hi[e];
                        mx = fmaxf(mx, fmaxf(w_lo[e], w_hi[e]));
                    }
#pragma unroll
                    for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                    constexpr float kU24 = 16711680.0f;
                    const float raw_up = mx > 0.0f ? (kU24 / mx) : 0.0f;
                    const float up = isfinite(raw_up) ? raw_up : 0.0f;
                    const float pinv_g = mx * (1.0f / 255.0f);
                    pinv0[ht] = __shfl_sync(0xffffffffu, pinv_g, (2 * tig) * 4);
                    pinv1[ht] = __shfl_sync(0xffffffffu, pinv_g, (2 * tig + 1) * 4);
                    pf1_pack4_u24(__float2uint_rn(fminf(w_lo[0] * up, 16777215.0f)),
                                  __float2uint_rn(fminf(w_lo[1] * up, 16777215.0f)),
                                  __float2uint_rn(fminf(w_lo[2] * up, 16777215.0f)),
                                  __float2uint_rn(fminf(w_lo[3] * up, 16777215.0f)),
                                  pb0[ht][0], pb1[ht][0], pb2[ht][0]);
                    pf1_pack4_u24(__float2uint_rn(fminf(w_hi[0] * up, 16777215.0f)),
                                  __float2uint_rn(fminf(w_hi[1] * up, 16777215.0f)),
                                  __float2uint_rn(fminf(w_hi[2] * up, 16777215.0f)),
                                  __float2uint_rn(fminf(w_hi[3] * up, 16777215.0f)),
                                  pb0[ht][1], pb1[ht][1], pb2[ht][1]);
                }
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int bi = gi * 2 + sub;
                    const int d0 = g32 * 32 + sub * 16 + gid, d1 = d0 + 8;
                    uint32_t va[4] = {0u, 0u, 0u, 0u};
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int c_lo = tig * 4 + e, c_hi = 16 + c_lo;
                        va[0] |= ((uint32_t) (uint8_t) Vbase[pf1_swz_q8(c_lo, d0)]) << (e * 8);
                        va[1] |= ((uint32_t) (uint8_t) Vbase[pf1_swz_q8(c_lo, d1)]) << (e * 8);
                        va[2] |= ((uint32_t) (uint8_t) Vbase[pf1_swz_q8(c_hi, d0)]) << (e * 8);
                        va[3] |= ((uint32_t) (uint8_t) Vbase[pf1_swz_q8(c_hi, d1)]) << (e * 8);
                    }
#pragma unroll
                    for (int ht = 0; ht < PF1_NHT; ++ht) {
                        const int hl0 = ht * 8 + 2 * tig;
                        const float a0 = (hl0 < nh) ? S.alpha[hl0] : 0.0f;
                        const float a1 = (hl0 + 1 < nh) ? S.alpha[hl0 + 1] : 0.0f;
                        int c2[4] = {0, 0, 0, 0}, c1v[4] = {0, 0, 0, 0}, c0v[4] = {0, 0, 0, 0};
                        pf1_imma16832_su(c2, va, pb2[ht][0], pb2[ht][1]);
                        pf1_imma16832_su(c1v, va, pb1[ht][0], pb1[ht][1]);
                        pf1_imma16832_su(c0v, va, pb0[ht][0], pb0[ht][1]);
                        const float v00 = fmaf(fmaf((float) c0v[0], 1.0f / 256.0f, (float) c1v[0]), 1.0f / 256.0f, (float) c2[0]);
                        const float v01 = fmaf(fmaf((float) c0v[1], 1.0f / 256.0f, (float) c1v[1]), 1.0f / 256.0f, (float) c2[1]);
                        const float v10 = fmaf(fmaf((float) c0v[2], 1.0f / 256.0f, (float) c1v[2]), 1.0f / 256.0f, (float) c2[2]);
                        const float v11 = fmaf(fmaf((float) c0v[3], 1.0f / 256.0f, (float) c1v[3]), 1.0f / 256.0f, (float) c2[3]);
                        acc[bi][ht][0] = fmaf(acc[bi][ht][0], a0, v00 * pinv0[ht]);
                        acc[bi][ht][1] = fmaf(acc[bi][ht][1], a1, v01 * pinv1[ht]);
                        acc[bi][ht][2] = fmaf(acc[bi][ht][2], a0, v10 * pinv0[ht]);
                        acc[bi][ht][3] = fmaf(acc[bi][ht][3], a1, v11 * pinv1[ht]);
                    }
                }
            }
        }

        __syncthreads();
        if (more) {
            stage_plane(1, nst);
            pf1_cp_commit();
            if (ci + 2 < n_chunks) fill_rows(ci + 2, st);
        }
    }

    __syncthreads();
    const int pair_base = card & ~1;
#pragma unroll
    for (int ht = 0; ht < PF1_NHT; ++ht) {
        const int hl0 = ht * 8 + 2 * tig, hl1 = hl0 + 1;
        if constexpr (!PIX2D) {
            const float inv0 = (hl0 < nh && S.lsum[hl0] > 0.f) ? (1.0f / S.lsum[hl0]) : 0.0f;
            const float inv1 = (hl1 < nh && S.lsum[hl1] > 0.f) ? (1.0f / S.lsum[hl1]) : 0.0f;
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const int d0 = warp * 64 + bi * 16 + gid, d1 = d0 + 8;
                if (hl0 < nh) {
                    const float* gate = q + (size_t) hl0 * 2 * HD + HD;
                    float* dst = out + ((size_t) tq * PF1_G + hl0) * HD;
                    dst[d0] = (acc[bi][ht][0] * inv0) * pf_sigm(gate[d0]);
                    dst[d1] = (acc[bi][ht][2] * inv0) * pf_sigm(gate[d1]);
                }
                if (hl1 < nh) {
                    const float* gate = q + (size_t) hl1 * 2 * HD + HD;
                    float* dst = out + ((size_t) tq * PF1_G + hl1) * HD;
                    dst[d0] = (acc[bi][ht][1] * inv1) * pf_sigm(gate[d0]);
                    dst[d1] = (acc[bi][ht][3] * inv1) * pf_sigm(gate[d1]);
                }
            }
        } else {
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const int d0 = warp * 64 + bi * 16 + gid, d1 = d0 + 8;
                if (hl0 < nh) {
                    const int owner = pair_base + (hl0 / ATT_OWN_PF1KV), ho = hl0 % ATT_OWN_PF1KV;
                    float* dst = out + (((size_t) owner * C + tq) * ATT_OWN_PF1KV + ho) * AP_W_PF;
                    dst[d0] = acc[bi][ht][0];
                    dst[d1] = acc[bi][ht][2];
                }
                if (hl1 < nh) {
                    const int owner = pair_base + (hl1 / ATT_OWN_PF1KV), ho = hl1 % ATT_OWN_PF1KV;
                    float* dst = out + (((size_t) owner * C + tq) * ATT_OWN_PF1KV + ho) * AP_W_PF;
                    dst[d0] = acc[bi][ht][1];
                    dst[d1] = acc[bi][ht][3];
                }
            }
        }
    }
    if constexpr (PIX2D) {
        if (t < nh) {
            const int owner = pair_base + (t / ATT_OWN_PF1KV), ho = t % ATT_OWN_PF1KV;
            float* dst = out + (((size_t) owner * C + tq) * ATT_OWN_PF1KV + ho) * AP_W_PF;
            dst[HD] = S.mrow[t] * 0.6931471805599453f;
            dst[HD + 1] = S.lsum[t];
        }
    }
}

// ---- 2. Lossless 1Q KV_NVFP4 Wheel (1 KV head: TP2 1KV & TP4 PIX-2D, ~1e-6 vs FP64, 0 B spills!) ----
template <bool PIX2D>
__global__ void __launch_bounds__(PF1_THREADS, 2)
k_pf_attn_1kv_wheel_nvfp4(const float* __restrict__ qg, const __half* __restrict__ kc, const __half* __restrict__ vc,
                          KvPages g, const int* __restrict__ pos0p, const int* __restrict__ cells, const int* __restrict__ n_cells,
                          int card, int C, int r0, int maxsel, float* __restrict__ out) {
    extern __shared__ __align__(16) unsigned char raw[];
    Pf1SmemNvfp4& S = *reinterpret_cast<Pf1SmemNvfp4*>(raw);
    constexpr int CH = Pf1SmemNvfp4::CH;
    const int tq = r0 + blockIdx.x;
    const int nh = PF1_G;
    const int* list = cells && n_cells[tq] >= 0 ? cells + (size_t) tq * maxsel : nullptr;
    const int n = list ? n_cells[tq] : (PIX2D ? pf_kv_owned_2way(*pos0p + tq, card & 1) : (*pos0p + tq + 1));
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const float* q = qg + (size_t) tq * PF1_G * 2 * HD;
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);

    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

    {
        constexpr int n_rows_q = PF1_NHT * 8;
        const int half_w = lane >> 4, tig4 = lane & 3, mb_in = (lane >> 2) & 3;
#pragma unroll
        for (int r = 0; r < n_rows_q / 2; ++r) {
            const int h = warp * (n_rows_q / 2) + r;
#pragma unroll
            for (int rep = 0; rep < 2; ++rep) {
                const int mb = half_w * 8 + rep * 4 + mb_in;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (h < nh) v = *reinterpret_cast<const float4*>(q + (size_t) h * 2 * HD + mb * 16 + tig4 * 4);
                float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
                for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                constexpr float kQ24 = 8323072.0f;
                const float raw_up = mx > 0.0f ? (kQ24 / mx) : 0.0f;
                const float up = isfinite(raw_up) ? raw_up : 0.0f;
                if (tig4 == 0) S.q_inv[h][mb] = mx * (0.5f / 127.0f) * scale_log2;
                int d2[4], d1[4], d0[4];
                pf1_split3_s256(v.x * up, d2[0], d1[0], d0[0]); pf1_split3_s256(v.y * up, d2[1], d1[1], d0[1]);
                pf1_split3_s256(v.z * up, d2[2], d1[2], d0[2]); pf1_split3_s256(v.w * up, d2[3], d1[3], d0[3]);
                S.q_i8[2][h][mb * 4 + tig4] = pf1_pack4_i8(d2[0], d2[1], d2[2], d2[3]);
                S.q_i8[1][h][mb * 4 + tig4] = pf1_pack4_i8(d1[0], d1[1], d1[2], d1[3]);
                S.q_i8[0][h][mb * 4 + tig4] = pf1_pack4_i8(d0[0], d0[1], d0[2], d0[3]);
            }
        }
    }

    const int n_chunks = (n + CH - 1) / CH;
    const uint8_t* kb = reinterpret_cast<const uint8_t*>(kc);
    const uint8_t* vb = reinterpret_cast<const uint8_t*>(vc);
    auto fill_rows = [&](int ci, int rbuf) {
        const int c0 = ci * CH;
        if (t < CH) {
            if (c0 + t < n) {
                const int cell = list ? __ldg(list + c0 + t) : (c0 + t);
                S.page[rbuf][t] = __ldg(g.pt + cell / g.rows);
                S.rem[rbuf][t] = cell % g.rows;
            } else {
                S.page[rbuf][t] = -1;
                S.rem[rbuf][t] = 0;
            }
        }
    };
    auto stage_plane = [&](int kv_idx, int rbuf) {
        const uint8_t* pool = (kv_idx == 0) ? kb : vb;
        uint8_t* dst_base = reinterpret_cast<uint8_t*>(&S.kv[kv_idx][0]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = t + j * PF1_THREADS;
            const int cell = idx >> 3, p16 = idx & 7;
            const int pg = S.page[rbuf][cell];
            const bool ok = pg >= 0;
            const size_t off = ok ? ((size_t) pg * g.page * 2 + (size_t) S.rem[rbuf][cell] * KV4_ROW_BYTES + (size_t) p16 * 16u) : 0u;
            pf1_cp16(dst_base + (size_t) cell * KV4_ROW_BYTES + (size_t) p16 * 16u, pool + off, ok);
        }
        if (t < CH) {
            const int pg = S.page[rbuf][t];
            const bool ok = pg >= 0;
            const size_t off = ok ? ((size_t) pg * g.page * 2 + (size_t) S.rem[rbuf][t] * KV4_ROW_BYTES + 128u) : 0u;
            pf1_cp16(dst_base + (size_t) t * KV4_ROW_BYTES + 128u, pool + off, ok);
        }
    };

    float acc_hi[4][PF1_NHT][4], acc_lo[4][PF1_NHT][4];
#pragma unroll
    for (int bi = 0; bi < 4; ++bi)
#pragma unroll
        for (int ht = 0; ht < PF1_NHT; ++ht) {
            acc_hi[bi][ht][0] = acc_hi[bi][ht][1] = acc_hi[bi][ht][2] = acc_hi[bi][ht][3] = 0.0f;
            acc_lo[bi][ht][0] = acc_lo[bi][ht][1] = acc_lo[bi][ht][2] = acc_lo[bi][ht][3] = 0.0f;
        }

    if (n_chunks > 0) {
        fill_rows(0, 0);
        __syncthreads();
        stage_plane(0, 0);
        pf1_cp_commit();
        stage_plane(1, 0);
        pf1_cp_commit();
        if (n_chunks > 1) fill_rows(1, 1);
    }

#pragma unroll 1
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int st = ci & 1, nst = st ^ 1;
        const bool more = ci + 1 < n_chunks;
        pf1_cp_wait<1>();
        __syncthreads();

        {
            const int cb = warp * 16;
            const int c0 = cb + gid, c1 = c0 + 8;
            float score[PF1_NHT][4];
#pragma unroll
            for (int ht = 0; ht < PF1_NHT; ++ht)
                score[ht][0] = score[ht][1] = score[ht][2] = score[ht][3] = 0.0f;
            const uint8_t* kp0 = S.kv[0][c0].qs;
            const uint8_t* kp1 = S.kv[0][c1].qs;
            const uint8_t* kd0 = S.kv[0][c0].d;
            const uint8_t* kd1 = S.kv[0][c1].d;
#pragma unroll
            for (int mb = 0; mb < PF1_MB; ++mb) {
                const uint32_t w0 = *reinterpret_cast<const uint16_t*>(kp0 + mb * 8 + tig * 2);
                const uint32_t w1 = *reinterpret_cast<const uint16_t*>(kp1 + mb * 8 + tig * 2);
                const uint32_t ka0 = pf1_e2m1x4_to_i8x2_4(w0);
                const uint32_t ka1 = pf1_e2m1x4_to_i8x2_4(w1);
                const float ks0 = pf1_ue4m3_to_f32(kd0[mb]);
                const float ks1 = pf1_ue4m3_to_f32(kd1[mb]);
#pragma unroll
                for (int ht = 0; ht < PF1_NHT; ++ht) {
                    const int h_gid = ht * 8 + gid;
                    int c2[4] = {0, 0, 0, 0}, c1v[4] = {0, 0, 0, 0}, c0v[4] = {0, 0, 0, 0};
                    pf1_imma16816_ss(c2, ka0, ka1, S.q_i8[2][h_gid][mb * 4 + tig]);
                    pf1_imma16816_ss(c1v, ka0, ka1, S.q_i8[1][h_gid][mb * 4 + tig]);
                    pf1_imma16816_ss(c0v, ka0, ka1, S.q_i8[0][h_gid][mb * 4 + tig]);
                    const float q0s = S.q_inv[ht * 8 + 2 * tig][mb];
                    const float q1s = S.q_inv[ht * 8 + 2 * tig + 1][mb];
                    const float v00 = fmaf(fmaf((float) c0v[0], 1.0f / 256.0f, (float) c1v[0]), 1.0f / 256.0f, (float) c2[0]);
                    const float v01 = fmaf(fmaf((float) c0v[1], 1.0f / 256.0f, (float) c1v[1]), 1.0f / 256.0f, (float) c2[1]);
                    const float v10 = fmaf(fmaf((float) c0v[2], 1.0f / 256.0f, (float) c1v[2]), 1.0f / 256.0f, (float) c2[2]);
                    const float v11 = fmaf(fmaf((float) c0v[3], 1.0f / 256.0f, (float) c1v[3]), 1.0f / 256.0f, (float) c2[3]);
                    score[ht][0] = fmaf(v00, q0s * ks0, score[ht][0]);
                    score[ht][1] = fmaf(v01, q1s * ks0, score[ht][1]);
                    score[ht][2] = fmaf(v10, q0s * ks1, score[ht][2]);
                    score[ht][3] = fmaf(v11, q1s * ks1, score[ht][3]);
                }
            }
#pragma unroll
            for (int ht = 0; ht < PF1_NHT; ++ht) {
                const int h0l = ht * 8 + 2 * tig, h1l = h0l + 1;
                if (h0l < nh) { S.p[h0l][c0] = score[ht][0]; S.p[h0l][c1] = score[ht][2]; }
                if (h1l < nh) { S.p[h1l][c0] = score[ht][1]; S.p[h1l][c1] = score[ht][3]; }
            }
        }

        __syncthreads();
        if (more) stage_plane(0, nst);
        pf1_cp_commit();

        if (t < nh * 8) {
            const int r = t >> 3, sub = t & 7;
            float x[8], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int c = sub * 8 + j;
                x[j] = S.page[st][c] >= 0 ? S.p[r][c] : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r], m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
            uint16_t hu[8], lu[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float e = (x[j] == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                pf1_split2_p_f16(e, hu[j], lu[j]);
                sum += e;
            }
            *reinterpret_cast<uint4*>(&S.p_hi[r][sub * 8]) = make_uint4(
                (uint32_t) hu[0] | ((uint32_t) hu[1] << 16), (uint32_t) hu[2] | ((uint32_t) hu[3] << 16),
                (uint32_t) hu[4] | ((uint32_t) hu[5] << 16), (uint32_t) hu[6] | ((uint32_t) hu[7] << 16));
            *reinterpret_cast<uint4*>(&S.p_lo[r][sub * 8]) = make_uint4(
                (uint32_t) lu[0] | ((uint32_t) lu[1] << 16), (uint32_t) lu[2] | ((uint32_t) lu[3] << 16),
                (uint32_t) lu[4] | ((uint32_t) lu[5] << 16), (uint32_t) lu[6] | ((uint32_t) lu[7] << 16));
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (sub == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        pf1_cp_wait<1>();
        __syncthreads();

        {
#pragma unroll
            for (int ht = 0; ht < PF1_NHT; ++ht) {
                const int hl0 = ht * 8 + 2 * tig;
                const float a0 = (hl0 < nh) ? S.alpha[hl0] : 0.0f;
                const float a1 = (hl0 + 1 < nh) ? S.alpha[hl0 + 1] : 0.0f;
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    acc_hi[bi][ht][0] *= a0; acc_hi[bi][ht][1] *= a1; acc_hi[bi][ht][2] *= a0; acc_hi[bi][ht][3] *= a1;
                    acc_lo[bi][ht][0] *= a0; acc_lo[bi][ht][1] *= a1; acc_lo[bi][ht][2] *= a0; acc_lo[bi][ht][3] *= a1;
                }
            }
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t pb_hi[PF1_NHT][2], pb_lo[PF1_NHT][2];
#pragma unroll
                for (int ht = 0; ht < PF1_NHT; ++ht) {
                    const int h = ht * 8 + gid;
                    pb_hi[ht][0] = *reinterpret_cast<const uint32_t*>(&S.p_hi[h][ks * 16 + 2 * tig]);
                    pb_hi[ht][1] = *reinterpret_cast<const uint32_t*>(&S.p_hi[h][ks * 16 + 8 + 2 * tig]);
                    pb_lo[ht][0] = *reinterpret_cast<const uint32_t*>(&S.p_lo[h][ks * 16 + 2 * tig]);
                    pb_lo[ht][1] = *reinterpret_cast<const uint32_t*>(&S.p_lo[h][ks * 16 + 8 + 2 * tig]);
                }
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const int mb = warp * 4 + bi;
                    const int byte_off0 = mb * 8 + (gid >> 1);
                    const int byte_off1 = byte_off0 + 4;
                    const int sh = (gid & 1) << 2;
                    auto mk_h2 = [&](int c, int bo) -> uint32_t {
                        const uint32_t n0 = (S.kv[1][c].qs[bo] >> sh) & 0xFu;
                        const uint32_t n1 = (S.kv[1][c + 1].qs[bo] >> sh) & 0xFu;
                        const uint32_t vbits = pf1_e2m1x2_to_f16x2_bits(n0 | (n1 << 4));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                        const __half2 sv = pf1_ue4m3x2_to_f16x2(S.kv[1][c].d[mb], S.kv[1][c + 1].d[mb]);
#else
                        const __half2 sv = __halves2half2(__float2half_rn(pf1_ue4m3_to_f32(S.kv[1][c].d[mb])),
                                                          __float2half_rn(pf1_ue4m3_to_f32(S.kv[1][c + 1].d[mb])));
#endif
                        const __half2 res = __hmul2(*reinterpret_cast<const __half2*>(&vbits), sv);
                        return *reinterpret_cast<const uint32_t*>(&res);
                    };
                    const uint32_t va[4] = {
                        mk_h2(cA, byte_off0), mk_h2(cA, byte_off1),
                        mk_h2(cB, byte_off0), mk_h2(cB, byte_off1)
                    };
#pragma unroll
                    for (int ht = 0; ht < PF1_NHT; ++ht) {
                        pf1_hmma16816(acc_hi[bi][ht], va, pb_hi[ht][0], pb_hi[ht][1]);
                        pf1_hmma16816(acc_lo[bi][ht], va, pb_lo[ht][0], pb_lo[ht][1]);
                    }
                }
                asm volatile("" ::: "memory");
            }
        }

        __syncthreads();
        if (more) {
            stage_plane(1, nst);
            pf1_cp_commit();
            if (ci + 2 < n_chunks) fill_rows(ci + 2, st);
        }
    }

    __syncthreads();
    const int pair_base = card & ~1;
#pragma unroll
    for (int ht = 0; ht < PF1_NHT; ++ht) {
        const int hl0 = ht * 8 + 2 * tig, hl1 = hl0 + 1;
        if constexpr (!PIX2D) {
            const float inv0 = (hl0 < nh && S.lsum[hl0] > 0.f) ? ((1.0f / 16384.0f) / S.lsum[hl0]) : 0.0f;
            const float inv1 = (hl1 < nh && S.lsum[hl1] > 0.f) ? ((1.0f / 16384.0f) / S.lsum[hl1]) : 0.0f;
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const int d0 = warp * 64 + bi * 16 + gid, d1 = d0 + 8;
                if (hl0 < nh) {
                    const float* gate = q + (size_t) hl0 * 2 * HD + HD;
                    float* dst = out + ((size_t) tq * PF1_G + hl0) * HD;
                    dst[d0] = (fmaf(acc_lo[bi][ht][0], 1.0f / 2048.0f, acc_hi[bi][ht][0]) * inv0) * pf_sigm(gate[d0]);
                    dst[d1] = (fmaf(acc_lo[bi][ht][2], 1.0f / 2048.0f, acc_hi[bi][ht][2]) * inv0) * pf_sigm(gate[d1]);
                }
                if (hl1 < nh) {
                    const float* gate = q + (size_t) hl1 * 2 * HD + HD;
                    float* dst = out + ((size_t) tq * PF1_G + hl1) * HD;
                    dst[d0] = (fmaf(acc_lo[bi][ht][1], 1.0f / 2048.0f, acc_hi[bi][ht][1]) * inv1) * pf_sigm(gate[d0]);
                    dst[d1] = (fmaf(acc_lo[bi][ht][3], 1.0f / 2048.0f, acc_hi[bi][ht][3]) * inv1) * pf_sigm(gate[d1]);
                }
            }
        } else {
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const int d0 = warp * 64 + bi * 16 + gid, d1 = d0 + 8;
                if (hl0 < nh) {
                    const int owner = pair_base + (hl0 / ATT_OWN_PF1KV), ho = hl0 % ATT_OWN_PF1KV;
                    float* dst = out + (((size_t) owner * C + tq) * ATT_OWN_PF1KV + ho) * AP_W_PF;
                    dst[d0] = fmaf(acc_lo[bi][ht][0], 1.0f / 2048.0f, acc_hi[bi][ht][0]) * (1.0f / 16384.0f);
                    dst[d1] = fmaf(acc_lo[bi][ht][2], 1.0f / 2048.0f, acc_hi[bi][ht][2]) * (1.0f / 16384.0f);
                }
                if (hl1 < nh) {
                    const int owner = pair_base + (hl1 / ATT_OWN_PF1KV), ho = hl1 % ATT_OWN_PF1KV;
                    float* dst = out + (((size_t) owner * C + tq) * ATT_OWN_PF1KV + ho) * AP_W_PF;
                    dst[d0] = fmaf(acc_lo[bi][ht][1], 1.0f / 2048.0f, acc_hi[bi][ht][1]) * (1.0f / 16384.0f);
                    dst[d1] = fmaf(acc_lo[bi][ht][3], 1.0f / 2048.0f, acc_hi[bi][ht][3]) * (1.0f / 16384.0f);
                }
            }
        }
    }
    if constexpr (PIX2D) {
        if (t < nh) {
            const int owner = pair_base + (t / ATT_OWN_PF1KV), ho = t % ATT_OWN_PF1KV;
            float* dst = out + (((size_t) owner * C + tq) * ATT_OWN_PF1KV + ho) * AP_W_PF;
            dst[HD] = S.mrow[t] * 0.6931471805599453f;
            dst[HD + 1] = S.lsum[t];
        }
    }
}

// ---- 3. Lossless 1Q KV_F16 Wheel (1 KV head: TP2 1KV & TP4 PIX-2D, ~1e-6 vs FP64, 0 B spills!) ----
template <bool PIX2D>
__global__ void __launch_bounds__(PF1_THREADS, 2)
k_pf_attn_1kv_wheel_f16(const float* __restrict__ qg, const __half* __restrict__ kc, const __half* __restrict__ vc,
                        KvPages g, const int* __restrict__ pos0p, const int* __restrict__ cells, const int* __restrict__ n_cells,
                        int card, int C, int r0, int maxsel, float* __restrict__ out) {
    extern __shared__ __align__(16) unsigned char raw[];
    Pf1SmemF16& S = *reinterpret_cast<Pf1SmemF16*>(raw);
    constexpr int CH = Pf1SmemF16::CH;
    constexpr int NBUF = Pf1SmemF16::NBUF;
    const int tq = r0 + blockIdx.x;
    const int nh = PF1_G;
    const int* list = cells && n_cells[tq] >= 0 ? cells + (size_t) tq * maxsel : nullptr;
    const int n = list ? n_cells[tq] : (PIX2D ? pf_kv_owned_2way(*pos0p + tq, card & 1) : (*pos0p + tq + 1));
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const float* q = qg + (size_t) tq * PF1_G * 2 * HD;
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);

    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

    {
        constexpr int n_rows_q = PF1_NHT * 8;
#pragma unroll
        for (int r = 0; r < n_rows_q / 4; ++r) {
            const int h = warp * (n_rows_q / 4) + r;
            float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (h < nh) {
                v0 = *reinterpret_cast<const float4*>(q + (size_t) h * 2 * HD + lane * 4);
                v1 = *reinterpret_cast<const float4*>(q + (size_t) h * 2 * HD + 128 + lane * 4);
            }
            float mx = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
                             fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float up = mx > 0.0f ? (16384.0f / mx) : 0.0f;
            if (lane == 0) S.q_scale[h] = (mx / 16384.0f) * scale_log2;
            auto store4 = [&](float4 v, int d0) {
                float a[4] = {v.x, v.y, v.z, v.w};
                uint16_t hi[4], lo[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float xs = a[k] * up;
                    const __half hh = __float2half_rn(xs);
                    const __half hl = __float2half_rn((xs - __half2float(hh)) * 2048.0f);
                    hi[k] = __half_as_ushort(hh);
                    lo[k] = __half_as_ushort(hl);
                }
                *reinterpret_cast<uint2*>(&S.q_hi[h][d0]) = make_uint2((uint32_t) hi[0] | ((uint32_t) hi[1] << 16), (uint32_t) hi[2] | ((uint32_t) hi[3] << 16));
                *reinterpret_cast<uint2*>(&S.q_lo[h][d0]) = make_uint2((uint32_t) lo[0] | ((uint32_t) lo[1] << 16), (uint32_t) lo[2] | ((uint32_t) lo[3] << 16));
            };
            store4(v0, lane * 4);
            store4(v1, 128 + lane * 4);
        }
    }

    const int n_chunks = (n + CH - 1) / CH;
    auto fill_rows = [&](int ci, int rbuf) {
        const int c0 = ci * CH;
        if (t < CH) {
            if (c0 + t < n) {
                const int cell = list ? __ldg(list + c0 + t) : (c0 + t);
                S.page[rbuf][t] = __ldg(g.pt + cell / g.rows);
                S.rem[rbuf][t] = cell % g.rows;
            } else {
                S.page[rbuf][t] = -1;
                S.rem[rbuf][t] = 0;
            }
        }
    };
    auto stage_plane = [&](int kv_idx, int buf_idx, int rbuf) {
        const __half* pool = (kv_idx == 0) ? kc : vc;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = t + j * PF1_THREADS;
            const int cell = idx >> 5, pc = idx & 31;
            const int pg = S.page[rbuf][cell];
            const bool ok = pg >= 0;
            const size_t off = ok ? ((size_t) pg * g.page + (size_t) S.rem[rbuf][cell] * HD + (size_t) pc * 8u) : 0u;
            pf1_cp16(&S.kv[buf_idx][0][0] + pf1_swz_f16(cell, pc * 8), pool + off, ok);
        }
    };

    float acc_hi[4][PF1_NHT][4], acc_lo[4][PF1_NHT][4];
#pragma unroll
    for (int bi = 0; bi < 4; ++bi)
#pragma unroll
        for (int ht = 0; ht < PF1_NHT; ++ht) {
            acc_hi[bi][ht][0] = acc_hi[bi][ht][1] = acc_hi[bi][ht][2] = acc_hi[bi][ht][3] = 0.0f;
            acc_lo[bi][ht][0] = acc_lo[bi][ht][1] = acc_lo[bi][ht][2] = acc_lo[bi][ht][3] = 0.0f;
        }

    if (n_chunks > 0) {
        fill_rows(0, 0);
        __syncthreads();
        stage_plane(0, 0, 0);
        pf1_cp_commit();
        if constexpr (NBUF == 2) {
            stage_plane(1, 1, 0);
            pf1_cp_commit();
        }
        if (n_chunks > 1) fill_rows(1, 1);
    }

#pragma unroll 1
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int st = ci & 1, nst = st ^ 1;
        const bool more = ci + 1 < n_chunks;
        if constexpr (NBUF == 2) pf1_cp_wait<1>();
        else pf1_cp_wait<0>();
        __syncthreads();

        {
            const int cb = (warp >> 1) * 16, d_lo = (warp & 1) * 128;
            const int c0 = cb + gid, c1 = c0 + 8;
            const uint16_t* Kbase = &S.kv[0][0][0];
            float sc_hi[PF1_NHT][4], sc_lo[PF1_NHT][4];
#pragma unroll
            for (int ht = 0; ht < PF1_NHT; ++ht) {
                sc_hi[ht][0] = sc_hi[ht][1] = sc_hi[ht][2] = sc_hi[ht][3] = 0.0f;
                sc_lo[ht][0] = sc_lo[ht][1] = sc_lo[ht][2] = sc_lo[ht][3] = 0.0f;
            }
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int d0 = d_lo + ks * 16;
                uint32_t ka[4];
                ka[0] = *reinterpret_cast<const uint32_t*>(Kbase + pf1_swz_f16(c0, d0 + 2 * tig));
                ka[1] = *reinterpret_cast<const uint32_t*>(Kbase + pf1_swz_f16(c1, d0 + 2 * tig));
                ka[2] = *reinterpret_cast<const uint32_t*>(Kbase + pf1_swz_f16(c0, d0 + 8 + 2 * tig));
                ka[3] = *reinterpret_cast<const uint32_t*>(Kbase + pf1_swz_f16(c1, d0 + 8 + 2 * tig));
#pragma unroll
                for (int ht = 0; ht < PF1_NHT; ++ht) {
                    const int h_gid = ht * 8 + gid;
                    const uint32_t qb_hi0 = *reinterpret_cast<const uint32_t*>(&S.q_hi[h_gid][d0 + 2 * tig]);
                    const uint32_t qb_hi1 = *reinterpret_cast<const uint32_t*>(&S.q_hi[h_gid][d0 + 8 + 2 * tig]);
                    const uint32_t qb_lo0 = *reinterpret_cast<const uint32_t*>(&S.q_lo[h_gid][d0 + 2 * tig]);
                    const uint32_t qb_lo1 = *reinterpret_cast<const uint32_t*>(&S.q_lo[h_gid][d0 + 8 + 2 * tig]);
                    pf1_hmma16816(sc_hi[ht], ka, qb_hi0, qb_hi1);
                    pf1_hmma16816(sc_lo[ht], ka, qb_lo0, qb_lo1);
                }
            }
            auto dst_p = (warp & 1) ? S.p1 : S.p0;
#pragma unroll
            for (int ht = 0; ht < PF1_NHT; ++ht) {
                const int h0l = ht * 8 + 2 * tig, h1l = h0l + 1;
                const float g0s = (h0l < nh) ? S.q_scale[h0l] : 0.0f;
                const float g1s = (h1l < nh) ? S.q_scale[h1l] : 0.0f;
                if (h0l < nh) {
                    dst_p[h0l][c0] = fmaf(sc_lo[ht][0], 1.0f / 2048.0f, sc_hi[ht][0]) * g0s;
                    dst_p[h0l][c1] = fmaf(sc_lo[ht][2], 1.0f / 2048.0f, sc_hi[ht][2]) * g0s;
                }
                if (h1l < nh) {
                    dst_p[h1l][c0] = fmaf(sc_lo[ht][1], 1.0f / 2048.0f, sc_hi[ht][1]) * g1s;
                    dst_p[h1l][c1] = fmaf(sc_lo[ht][3], 1.0f / 2048.0f, sc_hi[ht][3]) * g1s;
                }
            }
        }

        __syncthreads();
        if constexpr (NBUF == 2) {
            if (more) stage_plane(0, 0, nst);
            pf1_cp_commit();
        } else {
            stage_plane(1, 0, st);
            pf1_cp_commit();
        }

        if (t < nh * 8) {
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = S.page[st][c] >= 0 ? (S.p0[r][c] + S.p1[r][c]) : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r], m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
            uint16_t hu[4], lu[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = (x[j] == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                pf1_split2_p_f16(e, hu[j], lu[j]);
                sum += e;
            }
            *reinterpret_cast<uint2*>(&S.p_hi[r][sub * 4]) = make_uint2((uint32_t) hu[0] | ((uint32_t) hu[1] << 16), (uint32_t) hu[2] | ((uint32_t) hu[3] << 16));
            *reinterpret_cast<uint2*>(&S.p_lo[r][sub * 4]) = make_uint2((uint32_t) lu[0] | ((uint32_t) lu[1] << 16), (uint32_t) lu[2] | ((uint32_t) lu[3] << 16));
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (sub == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        if constexpr (NBUF == 2) pf1_cp_wait<1>();
        else pf1_cp_wait<0>();
        __syncthreads();

        {
            const uint16_t* Vbase = &S.kv[NBUF == 2 ? 1 : 0][0][0];
#pragma unroll
            for (int ht = 0; ht < PF1_NHT; ++ht) {
                const int hl0 = ht * 8 + 2 * tig;
                const float a0 = (hl0 < nh) ? S.alpha[hl0] : 0.0f;
                const float a1 = (hl0 + 1 < nh) ? S.alpha[hl0 + 1] : 0.0f;
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    acc_hi[bi][ht][0] *= a0; acc_hi[bi][ht][1] *= a1; acc_hi[bi][ht][2] *= a0; acc_hi[bi][ht][3] *= a1;
                    acc_lo[bi][ht][0] *= a0; acc_lo[bi][ht][1] *= a1; acc_lo[bi][ht][2] *= a0; acc_lo[bi][ht][3] *= a1;
                }
            }
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t pb_hi[PF1_NHT][2], pb_lo[PF1_NHT][2];
#pragma unroll
                for (int ht = 0; ht < PF1_NHT; ++ht) {
                    const int h = ht * 8 + gid;
                    pb_hi[ht][0] = *reinterpret_cast<const uint32_t*>(&S.p_hi[h][ks * 16 + 2 * tig]);
                    pb_hi[ht][1] = *reinterpret_cast<const uint32_t*>(&S.p_hi[h][ks * 16 + 8 + 2 * tig]);
                    pb_lo[ht][0] = *reinterpret_cast<const uint32_t*>(&S.p_lo[h][ks * 16 + 2 * tig]);
                    pb_lo[ht][1] = *reinterpret_cast<const uint32_t*>(&S.p_lo[h][ks * 16 + 8 + 2 * tig]);
                }
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const int d0 = warp * 64 + bi * 16 + gid, d1 = d0 + 8;
                    const uint32_t va[4] = {
                        (uint32_t) Vbase[pf1_swz_f16(cA, d0)] | ((uint32_t) Vbase[pf1_swz_f16(cA + 1, d0)] << 16),
                        (uint32_t) Vbase[pf1_swz_f16(cA, d1)] | ((uint32_t) Vbase[pf1_swz_f16(cA + 1, d1)] << 16),
                        (uint32_t) Vbase[pf1_swz_f16(cB, d0)] | ((uint32_t) Vbase[pf1_swz_f16(cB + 1, d0)] << 16),
                        (uint32_t) Vbase[pf1_swz_f16(cB, d1)] | ((uint32_t) Vbase[pf1_swz_f16(cB + 1, d1)] << 16)
                    };
#pragma unroll
                    for (int ht = 0; ht < PF1_NHT; ++ht) {
                        pf1_hmma16816(acc_hi[bi][ht], va, pb_hi[ht][0], pb_hi[ht][1]);
                        pf1_hmma16816(acc_lo[bi][ht], va, pb_lo[ht][0], pb_lo[ht][1]);
                    }
                }
                asm volatile("" ::: "memory");
            }
        }

        __syncthreads();
        if (more) {
            if constexpr (NBUF == 2) stage_plane(1, 1, nst);
            else stage_plane(0, 0, nst);
            pf1_cp_commit();
            if (ci + 2 < n_chunks) fill_rows(ci + 2, st);
        }
    }

    __syncthreads();
    const int pair_base = card & ~1;
#pragma unroll
    for (int ht = 0; ht < PF1_NHT; ++ht) {
        const int hl0 = ht * 8 + 2 * tig, hl1 = hl0 + 1;
        if constexpr (!PIX2D) {
            const float inv0 = (hl0 < nh && S.lsum[hl0] > 0.f) ? ((1.0f / 16384.0f) / S.lsum[hl0]) : 0.0f;
            const float inv1 = (hl1 < nh && S.lsum[hl1] > 0.f) ? ((1.0f / 16384.0f) / S.lsum[hl1]) : 0.0f;
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const int d0 = warp * 64 + bi * 16 + gid, d1 = d0 + 8;
                if (hl0 < nh) {
                    const float* gate = q + (size_t) hl0 * 2 * HD + HD;
                    float* dst = out + ((size_t) tq * PF1_G + hl0) * HD;
                    dst[d0] = (fmaf(acc_lo[bi][ht][0], 1.0f / 2048.0f, acc_hi[bi][ht][0]) * inv0) * pf_sigm(gate[d0]);
                    dst[d1] = (fmaf(acc_lo[bi][ht][2], 1.0f / 2048.0f, acc_hi[bi][ht][2]) * inv0) * pf_sigm(gate[d1]);
                }
                if (hl1 < nh) {
                    const float* gate = q + (size_t) hl1 * 2 * HD + HD;
                    float* dst = out + ((size_t) tq * PF1_G + hl1) * HD;
                    dst[d0] = (fmaf(acc_lo[bi][ht][1], 1.0f / 2048.0f, acc_hi[bi][ht][1]) * inv1) * pf_sigm(gate[d0]);
                    dst[d1] = (fmaf(acc_lo[bi][ht][3], 1.0f / 2048.0f, acc_hi[bi][ht][3]) * inv1) * pf_sigm(gate[d1]);
                }
            }
        } else {
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const int d0 = warp * 64 + bi * 16 + gid, d1 = d0 + 8;
                if (hl0 < nh) {
                    const int owner = pair_base + (hl0 / ATT_OWN_PF1KV), ho = hl0 % ATT_OWN_PF1KV;
                    float* dst = out + (((size_t) owner * C + tq) * ATT_OWN_PF1KV + ho) * AP_W_PF;
                    dst[d0] = fmaf(acc_lo[bi][ht][0], 1.0f / 2048.0f, acc_hi[bi][ht][0]) * (1.0f / 16384.0f);
                    dst[d1] = fmaf(acc_lo[bi][ht][2], 1.0f / 2048.0f, acc_hi[bi][ht][2]) * (1.0f / 16384.0f);
                }
                if (hl1 < nh) {
                    const int owner = pair_base + (hl1 / ATT_OWN_PF1KV), ho = hl1 % ATT_OWN_PF1KV;
                    float* dst = out + (((size_t) owner * C + tq) * ATT_OWN_PF1KV + ho) * AP_W_PF;
                    dst[d0] = fmaf(acc_lo[bi][ht][1], 1.0f / 2048.0f, acc_hi[bi][ht][1]) * (1.0f / 16384.0f);
                    dst[d1] = fmaf(acc_lo[bi][ht][3], 1.0f / 2048.0f, acc_hi[bi][ht][3]) * (1.0f / 16384.0f);
                }
            }
        }
    }
    if constexpr (PIX2D) {
        if (t < nh) {
            const int owner = pair_base + (t / ATT_OWN_PF1KV), ho = t % ATT_OWN_PF1KV;
            float* dst = out + (((size_t) owner * C + tq) * ATT_OWN_PF1KV + ho) * AP_W_PF;
            dst[HD] = S.mrow[t] * 0.6931471805599453f;
            dst[HD + 1] = S.lsum[t];
        }
    }
}

// Deterministic 2-way PIX-pair prefill merge + sigmoid gate (reads stride PF1_G on qg)
__global__ void __launch_bounds__(HD) k_pf_attn_merge_pix2d(const float* __restrict__ own, const float* __restrict__ peer,
                                                            const float* __restrict__ qg, float* __restrict__ out, int C, int card) {
    const int t = blockIdx.x, hl = blockIdx.y, i = threadIdx.x;
    const size_t at = ((size_t) t * ATT_OWN_PF1KV + hl) * AP_W_PF;
    const int pair_rank = card & 1;
    const float* p0 = (pair_rank == 0) ? (own + at) : (peer + at);
    const float* p1 = (pair_rank == 0) ? (peer + at) : (own + at);
    const float m0 = p0[HD], z0 = p0[HD + 1];
    const float m1 = p1[HD], z1 = p1[HD + 1];
    const float mn = fmaxf(m0, m1);
    const float w0 = (m0 > -INFINITY) ? __expf(m0 - mn) : 0.f;
    const float w1 = (m1 > -INFINITY) ? __expf(m1 - mn) : 0.f;
    const float z = w0 * z0 + w1 * z1;
    const float a = w0 * p0[i] + w1 * p1[i];
    const int hl_pair = pair_rank * ATT_OWN_PF1KV + hl;
    const float gate = qg[((size_t) t * PF1_G + hl_pair) * 2 * HD + HD + i];
    out[((size_t) t * ATT_OWN_PF1KV + hl) * HD + i] = (z > 0.f ? (a / z) : 0.f) * pf_sigm(gate);
}
#endif  // FNX_HIP || FNX_ARCH < 80
#endif

void kv_append_1kv(const float* k, const float* v, uint16_t* kc, uint16_t* vc, const KvPages& g, int T, const int* pos0, cudaStream_t s) {
#if !FNX_27B && (FNX_NCARD == 2 || FNX_NCARD == 4)
    k_kv_append_1kv<false><<<dim3(1, T), HD, 0, s>>>(k, v, reinterpret_cast<__half*>(kc), reinterpret_cast<__half*>(vc), g, pos0, 0);
    ckc(cudaGetLastError(), "kv_append_1kv");
#else
    (void) k; (void) v; (void) kc; (void) vc; (void) g; (void) T; (void) pos0; (void) s;
    throw std::runtime_error("kv_append_1kv: only valid on NCARD == 2 or 4");
#endif
}

void kv_append_pix2d(const float* k, const float* v, uint16_t* kc, uint16_t* vc, const KvPages& g, int card, int T, const int* pos0, cudaStream_t s) {
#if !FNX_27B && FNX_NCARD == 4 && !FNX_HIP
    k_kv_append_1kv<true><<<dim3(1, T), HD, 0, s>>>(k, v, reinterpret_cast<__half*>(kc), reinterpret_cast<__half*>(vc), g, pos0, card);
    ckc(cudaGetLastError(), "kv_append_pix2d");
#else
    (void) k; (void) v; (void) kc; (void) vc; (void) g; (void) card; (void) T; (void) pos0; (void) s;
    throw std::runtime_error("kv_append_pix2d: only valid on CUDA NCARD == 4");
#endif
}

void attn_prompt_local_1kv(const float* qg, const uint16_t* kc, const uint16_t* vc, const KvPages& g, const int* pos0, const int* cells,
                           const int* n_cells, int r0, int T, float* out, cudaStream_t s) {
#if !FNX_27B && (FNX_NCARD == 2 || FNX_NCARD == 4)
    if (T == 0) return;
#if FNX_HIP || FNX_ARCH < 80
    const int n_blk = (T + AP_TOK_1KV - 1) / AP_TOK_1KV;
    k_pf_attn_1kv<<<dim3(n_blk, 1), AP_THREADS_1KV, AP_SMEM_1KV, s>>>(
        qg, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc), g, pos0, cells, n_cells, r0, T, qsa_maxsel(), out);
#else
    if (g.q8 == KV_Q8) {
        k_pf_attn_1kv_wheel_q8<false><<<dim3(T, 1), PF1_THREADS, sizeof(Pf1SmemQ8), s>>>(
            qg, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc), g, pos0, cells, n_cells, 0, T, r0, qsa_maxsel(), out);
    } else if (g.q8 == KV_NVFP4) {
        k_pf_attn_1kv_wheel_nvfp4<false><<<dim3(T, 1), PF1_THREADS, sizeof(Pf1SmemNvfp4), s>>>(
            qg, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc), g, pos0, cells, n_cells, 0, T, r0, qsa_maxsel(), out);
    } else {
        k_pf_attn_1kv_wheel_f16<false><<<dim3(T, 1), PF1_THREADS, sizeof(Pf1SmemF16), s>>>(
            qg, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc), g, pos0, cells, n_cells, 0, T, r0, qsa_maxsel(), out);
    }
#endif
    ckc(cudaGetLastError(), "attn_prompt_local_1kv");
#else
    (void) qg; (void) kc; (void) vc; (void) g; (void) pos0; (void) cells; (void) n_cells; (void) r0; (void) T; (void) out; (void) s;
    throw std::runtime_error("attn_prompt_local_1kv: only valid on NCARD == 2 or 4");
#endif
}

void attn_prompt_pix2d(const float* qg, const uint16_t* kc, const uint16_t* vc, const KvPages& g, const int* pos0, const int* cells,
                       const int* n_cells, int card, int C, int r0, int nr, float* part, cudaStream_t s) {
#if !FNX_27B && FNX_NCARD == 4 && !FNX_HIP && FNX_ARCH >= 80
    if (nr == 0) return;
    if (g.q8 == KV_Q8) {
        k_pf_attn_1kv_wheel_q8<true><<<dim3(nr, 1), PF1_THREADS, sizeof(Pf1SmemQ8), s>>>(
            qg, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc), g, pos0, cells, n_cells, card, C, r0, qsa_maxsel(), part);
    } else if (g.q8 == KV_NVFP4) {
        k_pf_attn_1kv_wheel_nvfp4<true><<<dim3(nr, 1), PF1_THREADS, sizeof(Pf1SmemNvfp4), s>>>(
            qg, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc), g, pos0, cells, n_cells, card, C, r0, qsa_maxsel(), part);
    } else {
        k_pf_attn_1kv_wheel_f16<true><<<dim3(nr, 1), PF1_THREADS, sizeof(Pf1SmemF16), s>>>(
            qg, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc), g, pos0, cells, n_cells, card, C, r0, qsa_maxsel(), part);
    }
    ckc(cudaGetLastError(), "attn_prompt_pix2d");
#else
    (void) qg; (void) kc; (void) vc; (void) g; (void) pos0; (void) cells; (void) n_cells; (void) card; (void) C; (void) r0; (void) nr; (void) part; (void) s;
    throw std::runtime_error("attn_prompt_pix2d: only valid on CUDA sm_80+ NCARD == 4");
#endif
}

void attn_prompt_merge_pix2d(const float* own, const float* peer, const float* qg, float* out, int C, int card, cudaStream_t s) {
#if !FNX_27B && FNX_NCARD == 4 && !FNX_HIP && FNX_ARCH >= 80
    if (C == 0) return;
    k_pf_attn_merge_pix2d<<<dim3(C, ATT_OWN_PF1KV), HD, 0, s>>>(own, peer, qg, out, C, card);
    ckc(cudaGetLastError(), "attn_prompt_merge_pix2d");
#else
    (void) own; (void) peer; (void) qg; (void) out; (void) C; (void) card; (void) s;
    throw std::runtime_error("attn_prompt_merge_pix2d: only valid on CUDA sm_80+ NCARD == 4");
#endif
}

// ---------------------------------------------------------------- conversions
__global__ void k_f16_f32(const __half* __restrict__ x, int rows, int cols, float* __restrict__ y, int ldy) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < (size_t) rows * cols; e += (size_t) gridDim.x * blockDim.x)
        y[(e / cols) * ldy + e % cols] = __half2float(x[e]);
}
__global__ void k_bf16_f32(const uint16_t* __restrict__ x, size_t n, float* __restrict__ y) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x)
        y[e] = __uint_as_float((unsigned) x[e] << 16);
}

// ---------------------------------------------------------------- hyper-connection read, batched
// row t: R' = R + bo * 2 sigmoid(inj / HC) per stream (written back), rs[t][c] = 1 / sqrt(mean R'^2 + eps), and
// xn = R' * w_norm * rs as f16 (the down mix's input); with w_inj (bf16 rows of D) also inject_out[t][r] = w_inj[r] . xn
// from the same f32 xn while it is in registers (k_hcb_mixinj then needs no second pass over R)
constexpr int HCB_THREADS = 256, HCB_PER = N / HCB_THREADS;
static_assert(N % HCB_THREADS == 0, "stream elements per thread");
__global__ void __launch_bounds__(HCB_THREADS) k_hcb_prep(float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj,
                                                          const float* __restrict__ wn, float* __restrict__ rs, __half* __restrict__ xh,
                                                          float eps, const uint16_t* __restrict__ w_inj, float* __restrict__ inject_out) {
    const int t = blockIdx.x, i0 = threadIdx.x;
    __shared__ float sh[32];
    __shared__ float shi[HC][HCB_THREADS / 32];
    float acc[HC] = {};
    for (int c = 0; c < HC; ++c) {
        float v[HCB_PER];
        float ss = 0.f;
        const float g = bo ? 2.0f * pf_sigm(inj[t * HC + c] / (float) HC) : 0.f;
#pragma unroll
        for (int k = 0; k < HCB_PER; ++k) {
            const int i = i0 + k * HCB_THREADS;
            float r = R[(size_t) t * D + c * N + i];
            if (bo) {
                r = fmaf(bo[(size_t) t * N + i], g, r);
                R[(size_t) t * D + c * N + i] = r;
            }
            v[k] = r;
            ss += r * r;
        }
        const float r_s = rsqrtf(pf_block_sum(ss, sh) / (float) N + eps);
        if (i0 == 0) rs[t * HC + c] = r_s;
#pragma unroll
        for (int k = 0; k < HCB_PER; ++k) {
            const int i = i0 + k * HCB_THREADS;
            const float xn = v[k] * wn[c * N + i] * r_s;
            xh[(size_t) t * D + c * N + i] = __float2half(xn);
            if (w_inj)
#pragma unroll
                for (int r = 0; r < HC; ++r) acc[r] = fmaf(__uint_as_float((unsigned) w_inj[(size_t) r * D + c * N + i] << 16), xn, acc[r]);
        }
    }
    if (!w_inj) return;
    const int lane = i0 & 31, warp = i0 >> 5;
#pragma unroll
    for (int r = 0; r < HC; ++r) {
        const float s = pf_wsum(acc[r]);
        if (lane == 0) shi[r][warp] = s;
    }
    __syncthreads();
    if (i0 < HC) {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < HCB_THREADS / 32; ++w) s += shi[i0][w];
        inject_out[t * HC + i0] = s;
    }
}
// lo = silu(down / HC) as f16
__global__ void k_hcb_lo(const float* __restrict__ down, int n, __half* __restrict__ lo) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x) lo[e] = __float2half(pf_silu(down[e] / (float) HC));
}
// per row t: mixed[t][i] = mean_c xn_c[i] * sigmoid(up_c[i]), then (with w_inj: bf16 rows of D) inject[t][r] =
// w_inj[r] . xn[t]: warps 4 r .. 4 r + 3 take a quarter of D each, their sums added in order. xn = R wn rs,
// recomputed with k_hcb_prep's operations (so its values) rather than kept as a copy
constexpr int HCM_THREADS = 512, HCM_WPR = HCM_THREADS / 32 / HC;   // warps per inject row
__global__ void __launch_bounds__(HCM_THREADS) k_hcb_mixinj(const float* __restrict__ R, const float* __restrict__ wn,
                                                            const float* __restrict__ rs, const float* __restrict__ up,
                                                            float* __restrict__ mixed, __half* __restrict__ mixh,
                                                            const uint16_t* __restrict__ w_inj,
                                                            float* __restrict__ inj) {
    const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* Rt = R + (size_t) t * D;
    float r_s[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) r_s[c] = rs[t * HC + c];
    for (int i = tid; i < N; i += HCM_THREADS) {
        float g[HC];
#pragma unroll
        for (int c = 0; c < HC; ++c) g[c] = pf_sigm(up[(size_t) t * D + c * N + i]) * (Rt[c * N + i] * wn[c * N + i] * r_s[c]);
        const float m = (g[0] + g[1] + g[2] + g[3]) / (float) HC;
        mixed[(size_t) t * N + i] = m;
        mixh[(size_t) t * N + i] = __float2half(m);
    }
    if (!w_inj) return;
    __shared__ float part[HC][HCM_WPR];
    const int r = warp / HCM_WPR, q = warp % HCM_WPR;
    constexpr int QLEN = D / HCM_WPR;
    float acc = 0.f;
    for (int i = q * QLEN + lane; i < (q + 1) * QLEN; i += 32)
        acc += __uint_as_float((unsigned) w_inj[(size_t) r * D + i] << 16) * (Rt[i] * wn[i] * r_s[i / N]);
    acc = pf_wsum(acc);
    if (lane == 0) part[r][q] = acc;
    __syncthreads();
    if (tid < HC) {
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < HCM_WPR; ++k) s += part[tid][k];
        inj[t * HC + tid] = s;
    }
}

// ---------------------------------------------------------------- routing
// row t (a warp): top 10 of the NEXP logits (the lower index on a tie), weights the selected softmax renormalized
__global__ void k_pf_top10(const float* __restrict__ logits, int C, int* __restrict__ topi, float* __restrict__ topw) {
    const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= C) return;
    float v[NEXP / 32];
#pragma unroll
    for (int i = 0; i < NEXP / 32; ++i) v[i] = logits[(size_t) t * (NEXP + 1) + lane + 32 * i];
    unsigned taken = 0;
    float top0 = 0.f, z = 0.f, wk = 0.f;
#pragma unroll 1
    for (int k = 0; k < TOPK; ++k) {
        float bv = -INFINITY;
        int bi = NEXP;
#pragma unroll
        for (int i = 0; i < NEXP / 32; ++i)
            if (!(taken >> i & 1u) && v[i] > bv) { bv = v[i]; bi = lane + 32 * i; }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
        if (k == 0) top0 = bv;
        const float ek = __expf(bv - top0);
        z += ek;
        if (lane == k) {
            wk = ek;
            topi[t * TOPK + k] = bi;
        }
    }
    if (lane < TOPK) topw[t * TOPK + lane] = wk / z;
}
__global__ void k_pf_count(const int* __restrict__ topi, int P, int* __restrict__ cnt) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < P) atomicAdd(&cnt[topi[p]], 1);
}
// one block of NEXP threads: each expert's first job (ceil(count / PF_JOB) jobs each), the job count
__global__ void k_pf_jobbase(const int* __restrict__ cnt, int* __restrict__ jbase, int* __restrict__ njobs) {
    __shared__ int s[NEXP];
    const int e = threadIdx.x;
    const int nj = (cnt[e] + PF_JOB - 1) / PF_JOB;
    s[e] = nj;
    __syncthreads();
    for (int o = 1; o < NEXP; o <<= 1) {
        const int a = e >= o ? s[e - o] : 0;
        __syncthreads();
        s[e] += a;
        __syncthreads();
    }
    jbase[e] = s[e] - nj;
    if (e == NEXP - 1) njobs[0] = s[e];
}
// pair p into the next slot of its expert's jobs (the order inside an expert does not matter: each pair's row is
// computed on its own)
// in index order, so a pair always lands in the same job: the expert kernel splits the k-range of small jobs, so which
// job a pair's row is in decides its summation order. A block per expert scans the pairs, a ballot prefix sum per pass
constexpr int PF_FILL_THREADS = 256;
__global__ void __launch_bounds__(PF_FILL_THREADS) k_pf_fill(const int* __restrict__ topi, int P, const int* __restrict__ cnt,
                                                             const int* __restrict__ jbase, BigJob* __restrict__ gu, BigJob* __restrict__ dn) {
    const int e = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (cnt[e] == 0) return;
    __shared__ int wsum[PF_FILL_THREADS / 32];
    int base = 0;
    for (int p0 = 0; p0 < P; p0 += PF_FILL_THREADS) {
        const int p = p0 + tid;
        const bool mine = p < P && topi[p] == e;
        const unsigned m = __ballot_sync(0xffffffffu, mine);
        if (lane == 0) wsum[warp] = __popc(m);
        __syncthreads();
        int before = 0, total = 0;
#pragma unroll
        for (int w = 0; w < PF_FILL_THREADS / 32; ++w) {
            before += w < warp ? wsum[w] : 0;
            total += wsum[w];
        }
        if (mine) {
            const int s = base + before + __popc(m & ((1u << lane) - 1u)), j = jbase[e] + s / PF_JOB, k = s % PF_JOB;
            gu[j].y[k] = p / TOPK;
            gu[j].out[k] = p;
            dn[j].y[k] = p;
            dn[j].out[k] = p;
            if (k == 0) {
                gu[j].w = dn[j].w = e;
                gu[j].n = dn[j].n = min(PF_JOB, cnt[e] - (s / PF_JOB) * PF_JOB);
            }
        }
        base += total;
        __syncthreads();
    }
}
// h = silu(gate) * up as f16 (the shared expert's down input)
__global__ void k_pf_swiglu(const float* __restrict__ gu, int ffs, int C, __half* __restrict__ h) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < C * ffs; e += gridDim.x * blockDim.x) {
        const int t = e / ffs, i = e % ffs;
        h[e] = __float2half(pf_silu(gu[(size_t) t * 2 * ffs + i]) * gu[(size_t) t * 2 * ffs + ffs + i]);
    }
}

}  // namespace

// ---------------------------------------------------------------- per-card buffers
// the chunk sums on the copy engines: f16 rows (parts of the chunk's rows, one a card), two sets by the sum's parity,
// a receive slot per reduce hop, flags [2 sets][PF_RING_STEPS] set by the previous card's stream; n*: the next card's;
// plan: this card's steps (pf_ring_plan.hpp)
struct Engine::PfRing {
    __half *send = nullptr, *in[NCARD - 1][2] = {}, *ag[2] = {};   // in, ag: host memory, written by the previous card
    __half *din[NCARD - 1][2] = {}, *dag[2] = {};                  // this card's own copies in device memory (the add and the output read these)
    __half *nin[NCARD - 1][2] = {}, *nag[2] = {};
    unsigned *flags = nullptr, *nflags = nullptr;
    __half* pag[NCARD][2] = {};   // every card's gathered rows and flags (the direct gather writes to all of them)
    __half* pin[NCARD][NCARD - 1][2] = {};
    unsigned* pflags[NCARD] = {};
    int next_dev = 0;
    bool direct = false;     // the plan is pf_ring_plan_direct
    cudaEvent_t fence_ev = nullptr;   // FNX_PF_DMA_BARRIER=1
    bool send_kernel = false;  // FNX_PF_SEND=kernel
    bool peer_fence = false;   // CUDA PLX P2P: __threadfence_system() after peer kernel stores
    bool peer_flags = false;   // CUDA PLX P2P: flags live in peer device VRAM (k_pf_signal_sys / k_pf_wait_sys)
    bool hier_pix = false;     // NCARD == 4 2x2 PIX-first 3-phase prefill ring
    int pix_peer = -1, pxb_peer = -1, far_peer = -1;
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    // MG05: pure hardware Copy-Engine (cudaMemcpyPeerAsync) exact-FP32 Reduce-Scatter / All-Reduce
    bool ce_f32 = false;
    int ce_p = -1, ce_q = -1, ce_f = -1;
    float* in_f32[NCARD - 1][2] = {};
    cudaEvent_t ev_ce_s1[2] = {}, ev_ce_s2[2] = {}, ev_ce_s3[2] = {}, ev_ce_s4[2] = {}, ev_ce_free[2] = {};
#endif
    bool dma_check = false;  // FNX_PF_DMA_CHECK=1: compare each DMA copy with its host source by a kernel
    bool dma = true;         // receive and gather by DMA into device memory (FNX_PF_DMA=0: kernels read host memory)
    std::vector<PfRingOp> plan;
};

constexpr int ATT_PIECES_MAX = 8;   // the attention exchange's pieces at most (FNX_PF_ATT_PIECES)
// rows of a card's attention-exchange flags (aflags [row][piece], row k set by card + k + 1): one per other card, with
// a floor of two, so two cards' flag allocation is three cards'. A flag count only: the receive blocks (arecv) and
// every loop over the senders take NCARD - 1
constexpr int ATT_FLAG_ROWS = NCARD - 1 > 2 ? NCARD - 1 : 2;

struct Engine::Pf {
    cublasHandle_t blas = nullptr;
    __half* wh;                       // a dense matrix as f16
    float* widx;                      // the indexer projections as f32 [640][N]
    __half* xh;                       // f16 activations, up to a chunk's rows of D
    float *R, *xf, *rs, *lo32, *up32, *mixed, *bo_a, *bo_f, *inj_a, *inj_f;
    __half* lo16;
    void* xq;                         // mixed as q8_1 (with a twin), for the experts through the decode kernels
    uint16_t* h16;                    // the experts' swiglu rows as f16, for the tensor-core down product
    bool moe_q8 = false;              // FNX_PF_MOE_Q8=1: the experts through the decode kernels' q8_1 arithmetic
#if !FNX_HIP
    bool imma_dense = false;          // FNX_PF_IMMA_DENSE (default 1 on sm_80+): 16b-exact 2-pass Q8S INT8 IMMA
    bool imma_moe = false;            // FNX_PF_IMMA_MOE (default 1 on sm_80+): fused GU+SwiGLU & Zero-p.part Down+ScatterAdd
    float* h_f32 = nullptr;           // fused SwiGLU FP32 output [P][ffs] (half of p.gu, feeds per-256 quant for Down)
    void* h_act = nullptr;            // 2-pass quantized SwiGLU output for moe_down_scatter_imma (or h16 for exotic HMMA)
    void* sh_act = nullptr;           // 2-pass quantized shared-expert SwiGLU output (concurrent b.st2 sh_down)
    cudaEvent_t ev_sh_go = nullptr, ev_sh_done = nullptr;
#endif
    float *logits, *topw, *gu, *part, *shg;
    float* rtr_all = nullptr;         // [NCARD][pf_c_][NEXP/NCARD] sharded FP32 router prefill AllGather buffer
    cudaEvent_t rtr_ev = nullptr;     // signals local sharded router GEMM completion before peer gather
    __half* shh;
    uint16_t* lora_h = nullptr;       // [pf_c_][max_rank] F16 LoRA scratch (allocated only when lora_ != nullptr)
    int *topi, *cnt, *jbase, *njobs;
    BigJob *jobs_gu, *jobs_dn;
    float *qkvz, *ab, *y32;
    float *gdn_xc, *gdn_sq;           // the recurrent core's conv outputs (rows of ch) and output square sums
    float* gdn_ch;                    // its sub-chunks' state-free parts (gdn_prompt_work_floats)
    // the chunk sums on the copy engines (FNX_PF_RING_SM=1: the SM ring instead): f16 rows in parts of the chunk,
    // two sets by the sum's parity; flags [2 sets][PF_RING_STEPS], set by the previous card's stream (seq: the sum's number)
    bool ring_sm = false;
    PfRing ring_ce;                   // the chunk sums on the copy engines
    // FNX_PF_RCCL=1 (AMD): the chunk sums through RCCL in place on ring_ce.dag[set] (rc_api: RcclApi*, rc_comm: this card's communicator). RCCL launches a group's collectives
    // at ncclGroupEnd, so what must follow a sum on its stream (the f32 conversion, the `done` event) waits in post until the prompt loop's per-card pass is closed
    bool rccl = false;
    bool rc_f32 = false;              // FNX_PF_RCCL_F32=1: the sums in f32
    const void* rc_api = nullptr;
    void* rc_comm = nullptr;
    std::vector<std::function<void()>> post;
    int dev = 0;
    unsigned seq = 0;
#if FNX_HIP || (defined(FNX_CUDA_PEER) && FNX_CUDA_PEER)
    // FNX_PF_PEER small-chunk sum (pf_common.cuh k_pfa_*): mailbox [2 sets][NCARD senders] and flags [NCARD]
    int a2a_rows = 0;
    uint4* a2a_box = nullptr;
    unsigned* a2a_flag = nullptr;
    unsigned* a2a_cnt = nullptr;
    uint4** a2a_peer_box_d = nullptr;      // device arrays of the peers' pointers (kernel arguments)
    unsigned** a2a_peer_flag_d = nullptr;
#endif
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    bool pf_peer_ce = false;               // MG05: master toggle (FNX_PF_PEER_CE, default 1 on CUDA PLX P2P)
    bool a2a_f32 = false;                  // MG05: single-kernel single-fence XOR exact-FP32 small-chunk P2P
    int a2a_max_blocks = 1;
    float4* a2a_box_f32 = nullptr;
    float4** a2a_peer_box_f32_d = nullptr;
#endif
    // attention partials (attn_prompt's blocks per owner card) and those received from the other cards; each card's
    // receive slots and flags (slot k: from card + k + 1). FNX_PF_ATTN_DEC=1: the decode attention
    bool attn_dec = false;
    bool attn_peer = false;           // CUDA PLX P2P: arecv lives in peer device VRAM (no host bounce)
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    bool attn_peer_ce = false;        // MG05: direct Copy-Engine cudaMemcpyPeerAsync on b.st2 + cross-device events
    cudaEvent_t pev_j[2][NCARD] = {}; // peers' ev_j[set] (sends into our arecv[set] complete)
    cudaEvent_t pev_m[2][NCARD] = {}; // peers' ev_m[set] (peer merge finished reading its arecv[set])
#endif
    // two sets by the chunk's parity: with the overlap a chunk's merge waits until the next chunk's hc read is issued
    // (its exchange meanwhile on the links), so the next chunk's exchange must not land in the same buffers
    float *apart[2] = {}, *arecv[2] = {};
    unsigned* aflags[2] = {};         // [slot][piece]
    // the exchange in att_pieces pieces of the chunk's rows (FNX_PF_ATT_PIECES): a piece's partials go while the next
    // piece is computed, so only the last one's copy waits; ev_piece: a piece computed, ev_j: a set's sends on st2 done
    int att_pieces = 4;
    cudaEvent_t ev_piece[ATT_PIECES_MAX], ev_j[2];
    unsigned att_seq[2] = {};         // a set's exchange's sequence number
    int att_pend = -1, att_pend_rows = 0;   // the chunk whose merge waits (-1: none), its rows
    float* parecv[2][NCARD];
    unsigned* paflags[2][NCARD];
    // FNX_PFX_ATTN_DMA (default on): the other cards' partials are copied from the host receive buffer into device memory by the copy engine on st3, piece by
    // piece as their flags arrive, so the merge reads device memory (reading the mapped host buffer from the merge kernel stalls its SMs at PCIe speed)
    bool attn_dma = false;
    float* arecv_dev[2] = {};
    cudaStream_t st3 = nullptr;
    cudaEvent_t ev_r[2] = {}, ev_m[2] = {};   // ev_r: a set's copies done; ev_m: its merge done (the next copies into the buffer wait for it)
    int pdev[NCARD];
    float *qg, *k, *v, *att, *yidx, *qidx;
    int *cells, *ncells;
    float* scores;                    // QSA scores of a group's rows
    int qsa_pf_rows = 256;            // a group's rows for QSA's block selection (FNX_PF_QSA_ROWS, a multiple of MAXT)
    // MG07: sequence-sharded 1-pass QSA block selection (1 KB/tok uint16_t P2P AllGather)
    uint16_t* qsa_sel_blks[2] = {};
    uint16_t* qsa_sel_peer[2][NCARD] = {};
    uint16_t* qsa_sel_hin[2] = {};
    uint16_t* qsa_sel_phin[2][NCARD] = {};
    unsigned* qsa_sel_flags[2] = {};
    unsigned* qsa_sel_pflags[2][NCARD] = {};
    unsigned qsa_sel_seq = 0;
    bool qsa_sel_peer_on = false;
    int qsa_sel_pix_peer = -1, qsa_sel_pxb_peer = -1;
    float *ple_emb, *ple_key, *ple_val, *ple_tmp;
    int* ctl;                         // [1 + chunk rows / MAXT][2]: the chunk's (position, tag), then each group's
    Ring ring;
    bool f16acc = false;
    // a pass's chunks: what a chunk carries from one layer, or one half, to the next (R, ctl, bo_f, inj_f, bo_a, inj_a
    // above point at the chunk's while it runs; [0] are those)
    int pass = 1;                     // chunks per pass: FNX_PF_PASS (default 2; 4 with an ExpertCache)
    float *Rk[Engine::PF_PASS], *bofk[Engine::PF_PASS], *injfk[Engine::PF_PASS], *boak[Engine::PF_PASS],
        *injak[Engine::PF_PASS];
    int* ctlk[Engine::PF_PASS];
    // FNX_PF_OVERLAP (default on): each chunk's sums go round the ring on ring_st while the next chunk of the pass computes;
    // ev_go: a half's output ready for its sum, ev_ra / ev_rf: its attention / FFN sum done
    bool overlap = false;
    cudaStream_t ring_st = nullptr;
    cudaEvent_t ev_go[Engine::PF_PASS], ev_ra[Engine::PF_PASS], ev_rf[Engine::PF_PASS];
    // FNX_PF_HCSPLIT: the hyper-connection read of a chunk is done on one card's part of the rows each (the part its ring sum finishes),
    // and the cards swap the resulting `mixed` rows (f32) through host memory on the copy engines, in hg_pieces pieces. A chunk keeps its own
    // `mixed` (mixedk): the reads of the pass's chunks come before their heavy halves. hg_in: the landing place of the other card's rows (two
    // sets by the swap's number), hg_flags[set][piece] set by the other card's stream (the swap's number); rg_*: the same for the residual
    // streams R at the end of the pass (the draft layer reads every row of R).
    bool down_lt = false;                // the cublasLt algorithm was found (NVIDIA only; HIP never sets it, but the hyper-connection checks read it)
#if !FNX_HIP
    // the hyper-connection down GEMM (320 x 10240, K = 10240) through cublasLt with ONE algorithm whose rows do not depend on the number of rows
    // (found at start by pf_lt_calibrate: equal to cublasGemmEx's choice at 4096 rows, and the same rows at 2048); FNX_PF_HCSPLIT only. cublasGemmEx
    // picks split-K 5 at 4096 rows and a k16 kernel at 2048, which rounds differently
    struct LtShape {
        int n = 0;
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
        bool ok = false;
    };
    cublasLtHandle_t lt = nullptr;
    cublasLtMatmulAlgo_t down_algo;
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 0;
    std::vector<LtShape> lt_shapes;
#endif
    bool hcs = false;
    bool hcs_peer = false;               // CUDA PLX P2P direct VRAM all-gather for HCSPLIT (zero host bounce)
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    bool hcs_peer_ce = false;            // MG05: pure Copy-Engine cudaMemcpyPeerAsync + cross-device events
    cudaEvent_t ev_ag_s1[Engine::PF_PASS] = {}, ev_ag_s2[Engine::PF_PASS] = {};
#endif
    int hcs_pix_peer = -1, hcs_pxb_peer = -1;
    int hcs_mode = 0;                    // FNX_PF_HCSPLIT=1: only passes of whole 4096-row chunks are split (bit-identical to the unsplit path when the calibration found an algorithm); 2: any chunk of 512 rows or more (the last bits differ)
    int hg_pieces = 4;
    float* mixedk[Engine::PF_PASS] = {};
    float* pmixedk[Engine::PF_PASS][NCARD] = {};
    __half* pmixhk[Engine::PF_PASS][NCARD] = {};
    float* pRk[Engine::PF_PASS][NCARD] = {};
    float* hg_in[2] = {};
    unsigned* hg_flags[2] = {};
    float* nhg_in[2] = {};
    unsigned* nhg_flags[2] = {};
    float* phg_in[2][NCARD] = {};
    unsigned* phg_flags[2][NCARD] = {};
    float* rg_in[2] = {};
    unsigned* rg_flags = nullptr;   // [set][NCARD * 8]
    float* nrg_in[2] = {};
    unsigned* nrg_flags = nullptr;
    float* prg_in[2][NCARD] = {};
    unsigned* prg_flags[NCARD] = {};
    unsigned hg_seq = 0, rg_seq = 0;
    cudaEvent_t ev_hc[Engine::PF_PASS] = {}, ev_ag[Engine::PF_PASS] = {}, ev_rg[Engine::PF_PASS] = {};
    cudaStream_t ag_st = nullptr;        // the swaps' stream (not ring_st: a swap must not queue behind a sum that waits for the other card)
    bool hf16 = false;                   // FNX_PF_HCSPLIT_F16=1: the rows go as f16 (half the bytes); both cards then use f16-rounded `mixed` for every row
    __half* mixhk[Engine::PF_PASS] = {};
    // with an ExpertCache: a pass's expert tables (device, [NL][NEXP]; pinned copies to build them in) and the copies
    // into stage[l & 1] (on cs) of layer l's experts not in a slot, as many as fit; the rest are read in place
    char* stage[2] = {};
    size_t stage_bytes = 0;
    size_t alloc_bytes = 0;           // what the prompt path holds on this card (palloc's tally; the stages added later)
    int stage_rows = 0;               // FNX_PF_STAGE_ROWS (default 2048): shorter reads take the experts in place
    const char **ep_gu = nullptr, **ep_dn = nullptr, **ep_hgu = nullptr, **ep_hdn = nullptr;
    int* slot_h = nullptr;            // pinned: the ExpertCache's slot_of at the pass's start
    struct Copy {
        const char* src;
        char* dst;
        size_t n;
    };
    std::vector<Copy> copies[NL];
    size_t staged = 0, in_place = 0;  // the pass's expert bytes copied in, and left in RAM
    cudaStream_t cs = nullptr;
    cudaEvent_t ev_ready[2], ev_done[2];   // stage[k] filled; its layer's experts done with
};

namespace {
// out[t * ldo + r] = W[r] . X[t] for t < C: W f16 [rows][cols], X f16 [C][cols]
void pf_gemm(Engine::Pf& p, const __half* W, int rows, int cols, const __half* X, int C, float* out, int ldo, cudaStream_t s) {
    if (std::getenv("FNX_PF_GEMM_LOG")) {   // each shape once (for tools/gemm_bench.cu)
        static std::set<std::tuple<int, int, int, int>> seen;
        if (seen.insert({rows, cols, C, ldo}).second) std::fprintf(stderr, "pf_gemm: rows %d cols %d C %d ldo %d\n", rows, cols, C, ldo);
    }
    if (p.f16acc) {
        // f16 accumulation and output (llama.cpp's COMPUTE_16F on a V100), then to f32
        const __half one = __float2half(1.0f), zero = __float2half(0.0f);
        __half* tmp = reinterpret_cast<__half*>(p.up32);   // up32 is free outside the hc read
        ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, C, cols, &one, W, CUDA_R_16F, cols, X, CUDA_R_16F, cols, &zero, tmp,
                         CUDA_R_16F, rows, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm f16");
        k_f16_f32<<<grid_for((size_t) rows * C), 256, 0, s>>>(tmp, C, rows, out, ldo);
    } else {
        const float one = 1.0f, zero = 0.0f;
        ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, C, cols, &one, W, CUDA_R_16F, cols, X, CUDA_R_16F, cols, &zero, out,
                         CUDA_R_32F, ldo, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm");
    }
}
#if !FNX_HIP
// Check if Q8S matrix is aligned and valid for 2-pass IMMA
inline bool pf_imma_q8s_ok(const Q8S& w, int cols) {
    return w.q && w.d && (cols % 32 == 0) &&
           ((reinterpret_cast<uintptr_t>(w.q) & 15u) == 0u);
}

// Check if Q8S matrix can run on direct 16b-exact 2-pass IMMA
inline bool pf_imma_can_run(const Engine::Pf& p, const Q8S& w, int cols) {
    return p.imma_dense && pf_imma_q8s_ok(w, cols);
}

// Run Q8S dense GEMM from already-quantized 2-pass activations `act` (must fit in scratch)
void pf_dense_imma_act(const Q8S& w, int rows, int cols, const pf_imma::Act2Pass& act, int C,
                       float* out, int ldo, cudaStream_t s,
                       const float* gate_logits = nullptr, int gate_stride = 0, int gate_off = 0) {
    if (gate_logits) {
        pf_imma::launch_q8s_imma_gemm<true>(w.q, w.d, act, rows, cols, C, out, ldo, s, gate_logits, gate_stride, gate_off);
    } else {
        pf_imma::launch_q8s_imma_gemm<false>(w.q, w.d, act, rows, cols, C, out, ldo, s);
    }
    ckc(cudaGetLastError(), "imma dense");
}

// Quantize MODE (0=FP32, 1=FP16, 2=FP32 stacked SwiGLU, 3=FP32 silu(x*inv_div)) into p.wh in C-slices that fit PF_WH,
// and run Q8S 2-pass IMMA GEMM directly (zero p.wh weight dequant, strictly row-count-independent).
template <int MODE>
void pf_dense_imma_sliced(Engine::Pf& p, const Q8S& w, int rows, int cols, const void* src, int C,
                          float* out, int ldo, cudaStream_t s, float inv_div = 1.0f) {
    constexpr size_t kWhBytes = PF_WH * sizeof(__half);
    const size_t bpr = static_cast<size_t>(cols) * 2u + static_cast<size_t>(cols / 32) * 4u + 16u;
    int max_c = static_cast<int>((kWhBytes - 1024u) / bpr);
    if (max_c >= 128) max_c &= ~127;
    if (max_c < 1) max_c = 1;
    const size_t src_row_bytes = (MODE == 1) ? (static_cast<size_t>(cols) * sizeof(__half))
                               : (MODE == 2) ? (static_cast<size_t>(2 * cols) * sizeof(float))
                                             : (static_cast<size_t>(cols) * sizeof(float));
    for (int t0 = 0; t0 < C; t0 += max_c) {
        const int nc = (std::min)(max_c, C - t0);
        const pf_imma::Act2Pass act = pf_imma::act_2pass_view(p.wh, nc, cols, false);
        pf_imma::launch_quant_2pass<MODE, false>(static_cast<const char*>(src) + static_cast<size_t>(t0) * src_row_bytes,
                                                 act, nc, cols, s, inv_div);
        pf_imma::launch_q8s_imma_gemm<false>(w.q, w.d, act, rows, cols, nc, out + static_cast<size_t>(t0) * ldo, ldo, s);
    }
    ckc(cudaGetLastError(), "imma dense sliced");
}
#endif

// out = W . xh for a split-layout Q8_0 matrix (dequantized to f16 on legacy/HIP, or 16b-exact 2-pass IMMA on sm_80+)
void pf_dense_xh(Engine::Pf& p, const Q8S& w, int rows, int cols, int C, float* out, int ldo, cudaStream_t s) {
    if (!w.q) throw std::runtime_error("prefill: a dense matrix without the split Q8_0 layout");
    if (cols % 32 != 0 || (size_t) cols > PF_WH) throw std::runtime_error("prefill: a dense matrix's rows don't fit the f16 staging");
#if !FNX_HIP
    if (rows >= 512 && pf_imma_can_run(p, w, cols)) {
        pf_dense_imma_sliced<1>(p, w, rows, cols, p.xh, C, out, ldo, s);
        return;
    }
#endif
    // in slices of rows that fit the staging buffer (each slice: its rows of out)
    const int slice = (int) std::min<size_t>(rows, PF_WH / cols / 128 * 128);   // whole 128-row tiles
    for (int r0 = 0; r0 < rows; r0 += slice) {
        const int nr = (std::min)(slice, rows - r0);
        launch_q8s_f16(w.q + (size_t) r0 * cols, w.d + (size_t) r0 * cols / 32, (size_t) nr * cols, p.wh, s);
        pf_gemm(p, p.wh, nr, cols, p.xh, C, out + r0, ldo, s);
    }
}
// the same from x (f32, C rows of cols); quantizes directly from FP32 on IMMA (populates p.xh only when need_xh is true, e.g. LoRA)
void pf_dense(Engine::Pf& p, const Q8S& w, int rows, int cols, const float* x, int C, float* out, int ldo, cudaStream_t s,
              bool need_xh = false) {
#if !FNX_HIP
    if (pf_imma_can_run(p, w, cols)) {
        if (need_xh) k_f32_f16<<<grid_for((size_t) C * cols), 256, 0, s>>>(x, (size_t) C * cols, p.xh);
        pf_dense_imma_sliced<0>(p, w, rows, cols, x, C, out, ldo, s);
        return;
    }
#else
    (void) need_xh;
#endif
    k_f32_f16<<<grid_for((size_t) C * cols), 256, 0, s>>>(x, (size_t) C * cols, p.xh);
    pf_dense_xh(p, w, rows, cols, C, out, ldo, s);
}
// Scatter contiguous [NCARD][C][nr] sharded router logits into p.logits[C][NEXP + 1] columns [0..NEXP-1].
static __global__ void k_pf_rtr_gather(const float* __restrict__ rtr_all, float* __restrict__ logits, int C, int nr) {
    const size_t total = (size_t) C * NEXP;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t) gridDim.x * blockDim.x) {
        const int t = (int) (idx / NEXP), e = (int) (idx % NEXP);
        const int src = e / nr, le = e % nr;
        logits[(size_t) t * (NEXP + 1) + e] = rtr_all[((size_t) src * C + t) * nr + le];
    }
}

// out = W . x, f32 weights [rows][cols] and activations (exact FP32 default; opt-in TF32 via FNX_PF_TF32=1)
void pf_sgemm(Engine::Pf& p, const float* W, int rows, int cols, const float* x, int C, float* out, int ldo) {
    const float one = 1.0f, zero = 0.0f;
#if !FNX_HIP && FNX_ARCH >= 80
    static const bool tf32_on = env_int("FNX_PF_TF32", 0) != 0;
    if (tf32_on) {
        ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, C, cols, &one, W, CUDA_R_32F, cols, x, CUDA_R_32F, cols,
                         &zero, out, CUDA_R_32F, ldo, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "sgemm tf32");
        return;
    }
#endif
    ckb(cublasSgemm(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, C, cols, &one, W, cols, x, cols, &zero, out, ldo), "sgemm");
}
#if !FNX_HIP && FNX_ARCH >= 80
// out = W . x, bf16 weights [rows][cols] and bf16 activations [C][cols] -> f32 out (BF16 Tensor Core, FP32 accumulation)
void pf_gemm_bf16(Engine::Pf& p, const uint16_t* W, int rows, int cols, const uint16_t* X, int C, float* out, int ldo) {
    const float one = 1.0f, zero = 0.0f;
    ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, C, cols, &one, W, CUDA_R_16BF, cols, X, CUDA_R_16BF, cols,
                     &zero, out, CUDA_R_32F, ldo, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm bf16");
}
#endif
#if !FNX_HIP
// the Lt problem for n rows of the down GEMM (cached): out[t][r] = W[r] . X[t], W f16 [LR][D], X f16 [n][D], out f32 [n][LR]
Engine::Pf::LtShape& pf_lt_shape(Engine::Pf& p, int n) {
    for (Engine::Pf::LtShape& s : p.lt_shapes)
        if (s.n == n) return s;
    p.lt_shapes.emplace_back();
    Engine::Pf::LtShape& s = p.lt_shapes.back();
    s.n = n;
    cublasLtMatmulDescCreate(&s.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    const cublasOperation_t t = CUBLAS_OP_T, nn = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(s.desc, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof t);
    cublasLtMatmulDescSetAttribute(s.desc, CUBLASLT_MATMUL_DESC_TRANSB, &nn, sizeof nn);
    cublasLtMatrixLayoutCreate(&s.a, CUDA_R_16F, D, LR, D);
    cublasLtMatrixLayoutCreate(&s.b, CUDA_R_16F, D, n, D);
    cublasLtMatrixLayoutCreate(&s.c, CUDA_R_32F, LR, n, LR);
    cublasLtMatmulHeuristicResult_t chk;
    s.ok = cublasLtMatmulAlgoCheck(p.lt, s.desc, s.a, s.b, s.c, s.c, &p.down_algo, &chk) == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= p.lt_ws_bytes;
    return s;
}
// the down GEMM with the chosen algorithm (the caller checked p.down_lt); false: this shape does not take it (the plain call is made instead)
bool pf_down_lt(Engine::Pf& p, const __half* W, const __half* X, int n, float* out, cudaStream_t s) {
    if constexpr (NCARD == 2) {
        if (n != 4096 && n != 2048) return false;   // the sizes the algorithm was calibrated at (the plain call picks its own for any other)
    } else {
        if (n != 4096 && n != 2048 && n != 1024) return false;
    }
    Engine::Pf::LtShape& sh = pf_lt_shape(p, n);
    if (!sh.ok) return false;
    const float one = 1.0f, zero = 0.0f;
    ckb(cublasLtMatmul(p.lt, sh.desc, &one, W, sh.a, X, sh.b, &zero, out, sh.c, out, sh.c, &p.down_algo, p.lt_ws, p.lt_ws_bytes, s), "lt gemm");
    return true;
}
// at start: the algorithm for the down GEMM. Candidates come from cublasLt's heuristic at 4096 rows; one is taken when its rows equal cublasGemmEx's at 4096
// rows bit for bit, and its first and second half of the rows at 2048 equal its own at 4096. None: down_lt stays false (the split's results then differ in
// the last bits from the unsplit path's)
void pf_lt_calibrate(Engine::Pf& p, cudaStream_t s) {
    const int rows = LR, cols = D, C0 = 4096;
    p.lt_ws_bytes = 4 << 20;
    ckc(cudaMalloc(&p.lt_ws, p.lt_ws_bytes), "lt workspace");
    own_dev(p.lt_ws);
    ckb(cublasLtCreate(&p.lt), "lt create");
    {
        cublasLtHandle_t h = p.lt;
        const int d = current_card();
        own([d, h] { cudaSetDevice(d); cublasLtDestroy(h); });
    }
    std::vector<__half> hw((size_t) rows * cols), hx((size_t) C0 * cols);
    uint32_t st = 12345u;
    auto rnd = [&] { st = st * 1664525u + 1013904223u; return (float) ((st >> 9) & 0xFFFF) / 65536.f - 0.5f; };
    for (__half& v : hw) v = __float2half(rnd() * 0.2f);
    for (__half& v : hx) v = __float2half(rnd() * 6.f);
    __half *dw = nullptr, *dx = nullptr;
    float* dy = nullptr;
    ckc(cudaMalloc(&dw, hw.size() * 2), "calibrate");
    ckc(cudaMalloc(&dx, hx.size() * 2), "calibrate");
    ckc(cudaMalloc(&dy, (size_t) C0 * rows * 4), "calibrate");
    ckc(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), "calibrate");
    ckc(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "calibrate");
    auto fetch = [&](size_t n) {
        std::vector<float> v(n);
        ckc(cudaMemcpy(v.data(), dy, n * 4, cudaMemcpyDeviceToHost), "calibrate");
        return v;
    };
    const float one = 1.0f, zero = 0.0f;
    ckc(cudaMemset(dy, 0xFF, (size_t) C0 * rows * 4), "calibrate");
    ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, C0, cols, &one, dw, CUDA_R_16F, cols, dx, CUDA_R_16F, cols, &zero, dy, CUDA_R_32F, rows,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "calibrate gemm");
    ckc(cudaStreamSynchronize(s), "calibrate");
    const std::vector<float> ref = fetch((size_t) C0 * rows);
    Engine::Pf::LtShape sh4, sh2;
    auto mk = [&](Engine::Pf::LtShape& sh, int n) {
        sh.n = n;
        cublasLtMatmulDescCreate(&sh.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        const cublasOperation_t t = CUBLAS_OP_T, nn = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(sh.desc, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof t);
        cublasLtMatmulDescSetAttribute(sh.desc, CUBLASLT_MATMUL_DESC_TRANSB, &nn, sizeof nn);
        cublasLtMatrixLayoutCreate(&sh.a, CUDA_R_16F, cols, rows, cols);
        cublasLtMatrixLayoutCreate(&sh.b, CUDA_R_16F, cols, n, cols);
        cublasLtMatrixLayoutCreate(&sh.c, CUDA_R_32F, rows, n, rows);
    };
    const int sub_c = C0 / NCARD;
    mk(sh4, C0), mk(sh2, sub_c);
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &p.lt_ws_bytes, sizeof p.lt_ws_bytes);
    std::vector<cublasLtMatmulHeuristicResult_t> cand(32);
    int nc = 0;
    if (cublasLtMatmulAlgoGetHeuristic(p.lt, sh4.desc, sh4.a, sh4.b, sh4.c, sh4.c, pref, 32, cand.data(), &nc) != CUBLAS_STATUS_SUCCESS) nc = 0;
    for (int i = 0; i < nc && !p.down_lt; ++i) {
        cublasLtMatmulAlgo_t al = cand[(size_t) i].algo;
        cublasLtMatmulHeuristicResult_t chk;
        if (cand[(size_t) i].workspaceSize > p.lt_ws_bytes) continue;
        if (cublasLtMatmulAlgoCheck(p.lt, sh2.desc, sh2.a, sh2.b, sh2.c, sh2.c, &al, &chk) != CUBLAS_STATUS_SUCCESS || chk.workspaceSize > p.lt_ws_bytes) continue;
        ckc(cudaMemset(dy, 0xFF, (size_t) C0 * rows * 4), "calibrate");
        if (cublasLtMatmul(p.lt, sh4.desc, &one, dw, sh4.a, dx, sh4.b, &zero, dy, sh4.c, dy, sh4.c, &al, p.lt_ws, p.lt_ws_bytes, s) != CUBLAS_STATUS_SUCCESS) continue;
        ckc(cudaStreamSynchronize(s), "calibrate");
        const std::vector<float> o4 = fetch((size_t) C0 * rows);
        if (std::memcmp(o4.data(), ref.data(), o4.size() * 4) != 0) continue;
        bool halves = true;
        for (int h = 0; h < NCARD && halves; ++h) {
            ckc(cudaMemset(dy, 0xFF, (size_t) C0 * rows * 4), "calibrate");
            if (cublasLtMatmul(p.lt, sh2.desc, &one, dw, sh2.a, dx + (size_t) h * sub_c * cols, sh2.b, &zero, dy + (size_t) h * sub_c * rows, sh2.c,
                               dy + (size_t) h * sub_c * rows, sh2.c, &al, p.lt_ws, p.lt_ws_bytes, s) != CUBLAS_STATUS_SUCCESS) {
                halves = false;
                break;
            }
            ckc(cudaStreamSynchronize(s), "calibrate");
            const std::vector<float> o2 = fetch((size_t) C0 * rows);
            if (std::memcmp(o2.data() + (size_t) h * sub_c * rows, o4.data() + (size_t) h * sub_c * rows, (size_t) sub_c * rows * 4) != 0) halves = false;
        }
        if (!halves) continue;
        p.down_algo = al;
        p.down_lt = true;
    }
    cublasLtMatmulPreferenceDestroy(pref);
    for (Engine::Pf::LtShape* sh : {&sh4, &sh2}) {
        cublasLtMatmulDescDestroy(sh->desc), cublasLtMatrixLayoutDestroy(sh->a), cublasLtMatrixLayoutDestroy(sh->b), cublasLtMatrixLayoutDestroy(sh->c);
    }
    cudaFree(dw), cudaFree(dx), cudaFree(dy);
    std::fprintf(stderr, "slenderengine: prompt path card %d: hyper-connection down GEMM %s\n", p.dev,
                 p.down_lt ? "through cublasLt with an algorithm that gives the same rows at 2048 and 4096 rows (and cublasGemmEx's at 4096)"
                           : "has no row-count-independent algorithm: the split's results differ in the last bits from the unsplit path's");
}
#endif

#if !FNX_HIP
// MG08: Fused Q8S w_up HMMA + sigmoid(up)*(R*w_norm*rs) + mean_c -> mixed + mixh (zero up32 HBM pass, zero launch_q8s_f16!).
// Tile: BM=32 tokens x BN=32 cols, BK=32 (1 Q8S block), 128 threads = 4 warps (warp c owns stream c in 0..HC-1).
constexpr int UPM_LD = 40;
static_assert(HC == 4 && (N % 32) == 0 && (LR % 32) == 0, "k_gr_upmix_q8s geometry");

__global__ void __launch_bounds__(128, 4)
k_gr_upmix_q8s(const __half* __restrict__ lo16, const int8_t* __restrict__ w_up_q, const uint16_t* __restrict__ w_up_d,
               const float* __restrict__ R, const float* __restrict__ wn, const float* __restrict__ rs,
               float* __restrict__ mixed, __half* __restrict__ mixh, int nr) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    __shared__ __align__(16) union {
        struct {
            __half sa[32][UPM_LD];       // 2,560 B: lo16 tile [32 tokens][32 K]
            __half sb[HC][32][UPM_LD];   // 10,240 B: dequanted w_up [4 streams][32 cols][32 K]
        } mma;
        float sg[HC][32][32];            // 16,384 B: gated stream terms for mean_c epilogue
    } smem;

    const int col0 = (int) blockIdx.x * 32;
    const int t0 = (int) blockIdx.y * 32;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    float acc[2][4][4] = {};
    const int a_r = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int a_c = 8 * (lane >> 4);
    const int b_r = 8 * (lane >> 4) + (lane & 7);
    const int b_c = 8 * ((lane >> 3) & 1);

#pragma unroll 1
    for (int kb = 0; kb < LR / 32; ++kb) {
        // 1. Stage lo16[32][32] into smem.mma.sa (1 uint4 per thread = 128 uint4s)
        {
            const int r = tid >> 2;
            const int c8 = (tid & 3) * 8;
            *reinterpret_cast<uint4*>(&smem.mma.sa[r][c8]) =
                (t0 + r < nr) ? *reinterpret_cast<const uint4*>(lo16 + (size_t) (t0 + r) * LR + kb * 32 + c8)
                              : make_uint4(0u, 0u, 0u, 0u);
        }
        // 2. Warp `warp` dequants stream `warp`'s 32 rows x 32 int8s of w_up directly into smem.mma.sb[warp]
        {
            const int h = lane & 1;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int r = p * 16 + (lane >> 1);
                const size_t urow = (size_t) warp * N + (size_t) (col0 + r);
                const uint4 q16 = __ldg(reinterpret_cast<const uint4*>(w_up_q + urow * LR + kb * 32 + h * 16));
                const float sc = __half2float(__ushort_as_half(__ldg(w_up_d + urow * (LR / 32) + kb)));
                auto pack4 = [sc](uint32_t w) -> uint2 {
                    const int8_t b0 = (int8_t) (w & 0xffu);
                    const int8_t b1 = (int8_t) ((w >> 8) & 0xffu);
                    const int8_t b2 = (int8_t) ((w >> 16) & 0xffu);
                    const int8_t b3 = (int8_t) ((w >> 24) & 0xffu);
                    union { __half2 hh; uint32_t u; } c0, c1;
                    c0.hh = __floats2half2_rn((float) b0 * sc, (float) b1 * sc);
                    c1.hh = __floats2half2_rn((float) b2 * sc, (float) b3 * sc);
                    return make_uint2(c0.u, c1.u);
                };
                const uint2 p0 = pack4(q16.x), p1 = pack4(q16.y), p2 = pack4(q16.z), p3 = pack4(q16.w);
                *reinterpret_cast<uint4*>(&smem.mma.sb[warp][r][h * 16 + 0]) = make_uint4(p0.x, p0.y, p1.x, p1.y);
                *reinterpret_cast<uint4*>(&smem.mma.sb[warp][r][h * 16 + 8]) = make_uint4(p2.x, p2.y, p3.x, p3.y);
            }
        }
        __syncthreads();
        // 3. 2 k16 steps of m16n8k16 FP32-accum HMMA (16 HMMAs/warp per BK=32 block)
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t ra[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const unsigned addr = (unsigned) __cvta_generic_to_shared(&smem.mma.sa[16 * mt + a_r][16 * ks + a_c]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(ra[mt][0]), "=r"(ra[mt][1]), "=r"(ra[mt][2]), "=r"(ra[mt][3]) : "r"(addr));
            }
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                uint32_t rb[4];
                const unsigned addr = (unsigned) __cvta_generic_to_shared(&smem.mma.sb[warp][16 * hf + b_r][16 * ks + b_c]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(rb[0]), "=r"(rb[1]), "=r"(rb[2]), "=r"(rb[3]) : "r"(addr));
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(acc[mt][2 * hf + 0][0]), "+f"(acc[mt][2 * hf + 0][1]),
                          "+f"(acc[mt][2 * hf + 0][2]), "+f"(acc[mt][2 * hf + 0][3])
                        : "r"(ra[mt][0]), "r"(ra[mt][1]), "r"(ra[mt][2]), "r"(ra[mt][3]), "r"(rb[0]), "r"(rb[1]));
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(acc[mt][2 * hf + 1][0]), "+f"(acc[mt][2 * hf + 1][1]),
                          "+f"(acc[mt][2 * hf + 1][2]), "+f"(acc[mt][2 * hf + 1][3])
                        : "r"(ra[mt][0]), "r"(ra[mt][1]), "r"(ra[mt][2]), "r"(ra[mt][3]), "r"(rb[2]), "r"(rb[3]));
                }
            }
        }
        __syncthreads();
    }

    // 4. Fused epilogue: sigmoid(up) * (R * w_norm * rs) -> smem.sg[warp][32][32], reading L2-hot R!
    float2 wn2[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
        wn2[nt] = *reinterpret_cast<const float2*>(wn + (size_t) warp * N + col0 + 8 * nt + 2 * tig);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int tr0 = 16 * mt + gid;
        const int tr1 = tr0 + 8;
        const float rs0 = (t0 + tr0 < nr) ? rs[(size_t) (t0 + tr0) * HC + warp] : 0.f;
        const float rs1 = (t0 + tr1 < nr) ? rs[(size_t) (t0 + tr1) * HC + warp] : 0.f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int j = 8 * nt + 2 * tig;
            if (t0 + tr0 < nr) {
                const float2 r0 = *reinterpret_cast<const float2*>(R + (size_t) (t0 + tr0) * D + (size_t) warp * N + col0 + j);
                const float g0 = pf_sigm(acc[mt][nt][0]) * (r0.x * wn2[nt].x * rs0);
                const float g1 = pf_sigm(acc[mt][nt][1]) * (r0.y * wn2[nt].y * rs0);
                *reinterpret_cast<float2*>(&smem.sg[warp][tr0][j]) = make_float2(g0, g1);
            }
            if (t0 + tr1 < nr) {
                const float2 r1 = *reinterpret_cast<const float2*>(R + (size_t) (t0 + tr1) * D + (size_t) warp * N + col0 + j);
                const float g2 = pf_sigm(acc[mt][nt][2]) * (r1.x * wn2[nt].x * rs1);
                const float g3 = pf_sigm(acc[mt][nt][3]) * (r1.y * wn2[nt].y * rs1);
                *reinterpret_cast<float2*>(&smem.sg[warp][tr1][j]) = make_float2(g2, g3);
            }
        }
    }
    __syncthreads();

    // 5. Stream mean_c -> coalesced float4 write to mixed + uint2 write to mixh
    const int e_r = tid >> 3;
    const int e_c4 = (tid & 7) * 4;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int r = it * 16 + e_r;
        if (t0 + r < nr) {
            const float4 g0 = *reinterpret_cast<const float4*>(&smem.sg[0][r][e_c4]);
            const float4 g1 = *reinterpret_cast<const float4*>(&smem.sg[1][r][e_c4]);
            const float4 g2 = *reinterpret_cast<const float4*>(&smem.sg[2][r][e_c4]);
            const float4 g3 = *reinterpret_cast<const float4*>(&smem.sg[3][r][e_c4]);
            const float4 m4 = make_float4((g0.x + g1.x + g2.x + g3.x) * 0.25f,
                                          (g0.y + g1.y + g2.y + g3.y) * 0.25f,
                                          (g0.z + g1.z + g2.z + g3.z) * 0.25f,
                                          (g0.w + g1.w + g2.w + g3.w) * 0.25f);
            *reinterpret_cast<float4*>(mixed + (size_t) (t0 + r) * N + col0 + e_c4) = m4;
            union { __half2 hh; uint32_t u; } h0, h1;
            h0.hh = __floats2half2_rn(m4.x, m4.y);
            h1.hh = __floats2half2_rn(m4.z, m4.w);
            *reinterpret_cast<uint2*>(mixh + (size_t) (t0 + r) * N + col0 + e_c4) = make_uint2(h0.u, h1.u);
        }
    }
#else
    (void) lo16; (void) w_up_q; (void) w_up_d; (void) R; (void) wn; (void) rs; (void) mixed; (void) mixh; (void) nr;
    __trap();
#endif
}
#endif

// the hyper-connection read for C rows (see hc.cuh for what it computes)
void pf_hc_read(Engine::Pf& p, float* R, const float* bo, const float* inj_prev, const float* w_norm, const Q8S& w_down, const Q8S& w_up,
                const uint16_t* w_inj, float eps, float* mixed, float* inject, int C, cudaStream_t s, __half* mixh = nullptr) {
#if !FNX_HIP && FNX_ARCH >= 80
    // MG08: L2-tiled 256-token strip pf_hc_read + fused Q8S HMMA gr_upmix_q8s (3x less HC DRAM, 0 up32 HBM pass!).
    // Toggle FNX_PF_HC_UPMIX=0 to revert to legacy 5-pass unfused path for A/B benchmarking.
    static const bool upmix_on = env_int("FNX_PF_HC_UPMIX", 1) != 0;
    if (upmix_on) {
        launch_q8s_f16(w_down.q, w_down.d, (size_t) LR * D, p.wh, s);
        __half* xh_strip = reinterpret_cast<__half*>(p.up32);   // 4 MiB L2-hot strip scratch (disjoint from p.xh!)
        __half* mixh_out = mixh ? mixh : p.xh;
        constexpr int HC_STRIP = 256;
        for (int t0 = 0; t0 < C; t0 += HC_STRIP) {
            const int nr = std::min(HC_STRIP, C - t0);
            float* R_s = R + (size_t) t0 * D;
            const float* bo_s = bo ? bo + (size_t) t0 * N : nullptr;
            const float* ip_s = inj_prev ? inj_prev + (size_t) t0 * HC : nullptr;
            float* inj_s = inject ? inject + (size_t) t0 * HC : nullptr;
            k_hcb_prep<<<nr, HCB_THREADS, 0, s>>>(R_s, bo_s, ip_s, w_norm, p.rs, xh_strip, eps, w_inj, inj_s);
            if (!(p.down_lt && !p.f16acc && pf_down_lt(p, p.wh, xh_strip, nr, p.lo32, s)))
                pf_gemm(p, p.wh, LR, D, xh_strip, nr, p.lo32, LR, s);
            k_hcb_lo<<<grid_for((size_t) nr * LR), 256, 0, s>>>(p.lo32, nr * LR, p.lo16);
            k_gr_upmix_q8s<<<dim3(N / 32, (nr + 31) / 32), 128, 0, s>>>(
                p.lo16, w_up.q, w_up.d, R_s, w_norm, p.rs, mixed + (size_t) t0 * N, mixh_out + (size_t) t0 * N, nr);
        }
        ckc(cudaGetLastError(), "hc read upmix");
        return;
    }
#endif
    k_hcb_prep<<<C, HCB_THREADS, 0, s>>>(R, bo, inj_prev, w_norm, p.rs, p.xh, eps, w_inj, inject);   // the inject rows here
    // w_down (LR=256 x D=8192): p.xh is already FP16 from k_hcb_prep and w_down is only 4 MB FP16, so calibrated 0-ULP
    // cublasLt avoids quantizing 16-32 MB of p.xh while staying bit-identical across C=1024/2048/4096.
    launch_q8s_f16(w_down.q, w_down.d, (size_t) LR * D, p.wh, s);
#if !FNX_HIP
    if (!(p.down_lt && !p.f16acc && pf_down_lt(p, p.wh, p.xh, C, p.lo32, s)))
#endif
        pf_gemm(p, p.wh, LR, D, p.xh, C, p.lo32, LR, s);
#if !FNX_HIP
    if (pf_imma_can_run(p, w_up, LR)) {
        // w_up (D=8192 x LR=256): 16b-exact 2-pass IMMA fuses silu(lo32 / HC) directly into 2-pass quant
        // (skips k_hcb_lo, p.lo16 FP16 truncation, and launch_q8s_f16; ~1.3x faster & strictly row-count-independent).
        pf_dense_imma_sliced<3>(p, w_up, D, LR, p.lo32, C, p.up32, D, s, 1.0f / (float) HC);
    } else
#endif
    {
        k_hcb_lo<<<grid_for((size_t) C * LR), 256, 0, s>>>(p.lo32, C * LR, p.lo16);
        launch_q8s_f16(w_up.q, w_up.d, (size_t) D * LR, p.wh, s);
        if (p.f16acc) {
            // pf_gemm's f16 path stages through up32: here up32 is the result, so stage through xh (free once lo is made)
            const __half one = __float2half(1.0f), zero = __float2half(0.0f);
            ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, D, C, LR, &one, p.wh, CUDA_R_16F, LR, p.lo16, CUDA_R_16F, LR, &zero, p.xh,
                             CUDA_R_16F, D, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm f16 (hc up)");
            k_f16_f32<<<grid_for((size_t) D * C), 256, 0, s>>>(p.xh, C, D, p.up32, D);
        } else {
            const float one = 1.0f, zero = 0.0f;
            ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, D, C, LR, &one, p.wh, CUDA_R_16F, LR, p.lo16, CUDA_R_16F, LR, &zero, p.up32,
                             CUDA_R_32F, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm (hc up)");
        }
    }
    k_hcb_mixinj<<<C, HCM_THREADS, 0, s>>>(R, w_norm, p.rs, p.up32, mixed, mixh ? mixh : p.xh, nullptr, nullptr);   // prep made the inject rows
    // FNX_PF_HC_CHECK=1 (debugging): the inject rows the way k_hcb_mixinj made them, against prep's
    static const bool check = std::getenv("FNX_PF_HC_CHECK") != nullptr;
    if (check && w_inj) {
        float* ref = nullptr;
        float* scratch = nullptr;
        ckc(cudaMalloc(&ref, (size_t) C * HC * 4), "hc check");
        ckc(cudaMalloc(&scratch, (size_t) C * N * 4 * 2), "hc check");
        k_hcb_mixinj<<<C, HCM_THREADS, 0, s>>>(R, w_norm, p.rs, p.up32, scratch, reinterpret_cast<__half*>(scratch + (size_t) C * N), w_inj, ref);
        std::vector<float> a((size_t) C * HC), b(a.size());
        ckc(cudaMemcpyAsync(a.data(), ref, a.size() * 4, cudaMemcpyDeviceToHost, s), "hc check");
        ckc(cudaMemcpyAsync(b.data(), inject, b.size() * 4, cudaMemcpyDeviceToHost, s), "hc check");
        ckc(cudaStreamSynchronize(s), "hc check");
        double md = 0, mv = 0;
        for (size_t i = 0; i < a.size(); ++i) md = std::max(md, (double) std::fabs(a[i] - b[i])), mv = std::max(mv, (double) std::fabs(a[i]));
        std::fprintf(stderr, "hc check: inject largest difference %.3g of largest value %.3g\n", md, mv);
        cudaFree(ref), cudaFree(scratch);
    }
    ckc(cudaGetLastError(), "hc read");
}

// FNX_PF_HCSPLIT: pf_hc_read on rows [r0, r0 + nr) of a chunk: every per-row pointer moved to the rows, the scratch (xh, rs, lo, up) used from its start
void pf_hc_read_rows(Engine::Pf& p, float* R, const float* bo, const float* inj_prev, const float* w_norm, const Q8S& w_down, const Q8S& w_up,
                     const uint16_t* w_inj, float eps, float* mixed, float* inject, int r0, int nr, cudaStream_t s, __half* mixh = nullptr) {
    pf_hc_read(p, R + (size_t) r0 * D, bo ? bo + (size_t) r0 * N : nullptr, inj_prev ? inj_prev + (size_t) r0 * HC : nullptr, w_norm, w_down, w_up, w_inj,
               eps, mixed + (size_t) r0 * N, inject ? inject + (size_t) r0 * HC : nullptr, nr, s, mixh ? mixh + (size_t) r0 * N : nullptr);
}

// FNX_PF_HCSPLIT: generalized all-gather of each card's owned rows of M (own = (g + 1) % NCARD) across NCARD == 2 or 4.
// When hcs_peer (CUDA PLX P2P), pushes directly into peer VRAM (zero host bounce; 2-step PIX-first -50% PXB on 2x2 PIX TP4).
void pf_swap_rows(void* Mv, size_t row_bytes, int C, int g, int pieces, const void* inv, const unsigned* flags, void* ninv, unsigned* nflags, unsigned seq,
                  cudaStream_t s) {
    char* M = (char*) Mv;
    const char* in = (const char*) inv;
    char* nin = (char*) ninv;
    const int own = (g + 1) % NCARD, peer = (g + NCARD - 1) % NCARD, peer_part = (peer + 1) % NCARD;
    auto b0 = [&](int part) { return part * C / NCARD; };
    const int ob = b0(own), oe = b0(own + 1), pb = b0(peer_part), pe = b0(peer_part + 1);
    for (int i = 0; i < pieces; ++i) {
        const int a = ob + (int) ((long) (oe - ob) * i / pieces), e = ob + (int) ((long) (oe - ob) * (i + 1) / pieces);
        if (e > a)
            ckc(cudaMemcpyAsync(nin + (size_t) (a - ob) * row_bytes, M + (size_t) a * row_bytes, (size_t) (e - a) * row_bytes, cudaMemcpyDefault, s),
                "swap send");
        fnx_stream_write32(s, nflags + i, seq, "swap flag");
    }
    for (int i = 0; i < pieces; ++i) {
        const int a = pb + (int) ((long) (pe - pb) * i / pieces), e = pb + (int) ((long) (pe - pb) * (i + 1) / pieces);
        fnx_stream_wait32_geq(s, flags + i, seq, "swap wait");
        if (e > a)
            ckc(cudaMemcpyAsync(M + (size_t) a * row_bytes, in + (size_t) (a - pb) * row_bytes, (size_t) (e - a) * row_bytes, cudaMemcpyDefault, s),
                "swap recv");
    }
}

void pf_allgather_rows(void* Mv, void* const* peer_M, size_t row_bytes, int C, int g, int pieces,
                       bool hcs_peer, int pix_peer, int pxb_peer,
                       const void* inv, void* const* peer_in, const unsigned* flags, unsigned* const* peer_flags,
                       unsigned seq, unsigned* err, cudaStream_t s) {
    auto b0 = [&](int part) { return part * C / NCARD; };
    const int own = (g + 1) % NCARD;
    const int ob = b0(own), oe = b0(own + 1);
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    if (hcs_peer) {
        auto push_slice = [&](int part, int dst_card) {
            const int a = b0(part), e = b0(part + 1);
            if (e <= a) return;
            const size_t bytes = (size_t) (e - a) * row_bytes;
            const char* src = static_cast<const char*>(Mv) + (size_t) a * row_bytes;
            char* dst = static_cast<char*>(peer_M[dst_card]) + (size_t) a * row_bytes;
            if ((bytes & 15u) == 0u && (((uintptr_t) src) & 15u) == 0u && (((uintptr_t) dst) & 15u) == 0u) {
                k_pfr_copy<<<grid_for(bytes >> 4), 256, 0, s>>>(reinterpret_cast<const uint4*>(src), reinterpret_cast<uint4*>(dst), bytes >> 4, 1);
            } else {
                k_pfr_copy_u32<<<grid_for(bytes >> 2), 256, 0, s>>>(reinterpret_cast<const unsigned*>(src), reinterpret_cast<unsigned*>(dst), bytes >> 2, 1);
            }
        };
        if constexpr (NCARD == 4) {
            if (pix_peer >= 0 && pxb_peer >= 0) {
                // 2-step PIX-first all-gather (-50% PXB traffic):
                // Step 1 (PXB): push own (1/4) to pxb_peer, wait on pxb_peer.
                push_slice(own, pxb_peer);
                k_pf_signal_sys<<<1, 32, 0, s>>>(peer_flags[pxb_peer] + g * 8 + 0, seq);
                k_pf_wait_sys<<<1, 32, 0, s>>>(flags + pxb_peer * 8 + 0, seq, err);
                // Step 2 (PIX): push own + pxb_peer's own (2/4) to pix_peer, wait on pix_peer.
                const int pxb_own = (pxb_peer + 1) % NCARD;
                push_slice(own, pix_peer);
                push_slice(pxb_own, pix_peer);
                k_pf_signal_sys<<<1, 32, 0, s>>>(peer_flags[pix_peer] + g * 8 + 1, seq);
                k_pf_wait_sys<<<1, 32, 0, s>>>(flags + pix_peer * 8 + 1, seq, err);
                return;
            }
        }
        // Direct P2P all-gather (TP2 or non-PIX TP4): push own slice to every peer in parallel.
        for (int d = 0; d < NCARD; ++d) {
            if (d == g) continue;
            push_slice(own, d);
            k_pf_signal_sys<<<1, 32, 0, s>>>(peer_flags[d] + g * 8, seq);
        }
        for (int d = 0; d < NCARD; ++d) {
            if (d == g) continue;
            k_pf_wait_sys<<<1, 32, 0, s>>>(flags + d * 8, seq, err);
        }
        return;
    }
#else
    (void) peer_M; (void) pix_peer; (void) pxb_peer; (void) err;
#endif
    if constexpr (NCARD == 2) {
        const int peer = 1 - g;
        pf_swap_rows(Mv, row_bytes, C, g, pieces, inv, flags, peer_in[peer], peer_flags[peer], seq, s);
        return;
    }
    // Host-staged fallback for NCARD == 4 without P2P: slot = (src - dst + NCARD) % NCARD - 1.
    char* M = static_cast<char*>(Mv);
    const char* in = static_cast<const char*>(inv);
    const size_t slot_rows = (size_t) (C + NCARD - 1) / NCARD;
    const size_t slot_bytes = slot_rows * row_bytes;
    for (int d = 1; d < NCARD; ++d) {
        const int dst = (g + d) % NCARD;
        const int slot = (g - dst + NCARD) % NCARD - 1;
        char* dst_buf = static_cast<char*>(peer_in[dst]) + (size_t) slot * slot_bytes;
        if (oe > ob)
            ckc(cudaMemcpyAsync(dst_buf, M + (size_t) ob * row_bytes, (size_t) (oe - ob) * row_bytes, cudaMemcpyDefault, s), "hcs send");
        fnx_stream_write32(s, peer_flags[dst] + g * 8, seq, "hcs flag");
    }
    for (int src = 0; src < NCARD; ++src) {
        if (src == g) continue;
        const int slot = (src - g + NCARD) % NCARD - 1;
        const int sp = (src + 1) % NCARD;
        const int pb = b0(sp), pe = b0(sp + 1);
        fnx_stream_wait32_geq(s, flags + src * 8, seq, "hcs wait");
        if (pe > pb)
            ckc(cudaMemcpyAsync(M + (size_t) pb * row_bytes, in + (size_t) slot * slot_bytes, (size_t) (pe - pb) * row_bytes, cudaMemcpyDefault, s), "hcs recv");
    }
}

// R = the embedding row in every stream
__global__ void k_pf_streams(const float* __restrict__ emb, float* __restrict__ R, int C) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < (size_t) C * D; e += (size_t) gridDim.x * blockDim.x)
        R[e] = emb[e / D * N + e % N];
}

// ---- the chunk sum on the copy engines
// this card's addend into x: the routed experts' weighted rows plus the gated shared row (as ring_x makes it)
__global__ void k_pfr_addend(float* __restrict__ x, const float* __restrict__ part, const float* __restrict__ topw,
                             const float* __restrict__ logits, int C) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < (size_t) C * N; e += (size_t) gridDim.x * blockDim.x) {
        const int t = (int) (e / N), i = (int) (e % N);
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) s = fmaf(topw[t * TOPK + k], part[((size_t) t * TOPK + k) * N + i], s);
        x[e] = fmaf(pf_sigm(logits[(size_t) t * (NEXP + 1) + NEXP]), part[((size_t) C * TOPK + t) * N + i], s);
    }
}


// the sum of x (C rows of N) over the cards on card g, one way round (each card's link is busy both ways already: it
// sends to g + 1 while it takes from g - 1; measured, the other direction at once halves both)
void pf_ring(Engine::Pf& p, int g, float* x, int C, const RingMoe* m, unsigned* err, cudaStream_t s, bool own_out = false) {
    const unsigned seq = ++p.seq;
    if (m) k_pfr_addend<<<grid_for((size_t) C * N), 256, 0, s>>>(x, m->part, m->topw, m->logits, C);
#if FNX_HIP
    if (p.rccl) {
        const RcclApi& api = *(const RcclApi*) p.rc_api;
        const size_t n = (size_t) C * N;
        if (p.rc_f32) {   // FNX_PF_RCCL_F32=1: the f32 rows summed in place (twice the bytes of the f16 sum, no rounding of the cards' parts)
            const int r = api.AllReduce(x, x, n, RCCL_FLOAT32, RCCL_SUM, p.rc_comm, (void*) s);
            if (r != RCCL_SUCCESS) throw std::runtime_error(std::string("prefill: ncclAllReduce: ") + api.ErrorString(r));
            return;
        }
        __half* buf = p.ring_ce.dag[seq & 1u];
        k_pfr_pack<<<grid_for(n / 2), 256, 0, s>>>((const float2*) x, (int) (n / 2), (__half2*) buf, err);
        const int r = api.AllReduce(buf, buf, n, RCCL_FLOAT16, RCCL_SUM, p.rc_comm, (void*) s);
        if (r != RCCL_SUCCESS) throw std::runtime_error(std::string("prefill: ncclAllReduce: ") + api.ErrorString(r));
        p.post.push_back([&p, buf, x, n, err, s] { k_pfr_out_chk<<<grid_for(n / 2), 256, 0, s>>>((const __half2*) buf, (float2*) x, (int) (n / 2), err); });
        ckc(cudaGetLastError(), "ring");
        return;
    }
#endif
#if FNX_HIP || (defined(FNX_CUDA_PEER) && FNX_CUDA_PEER)
    if (p.a2a_rows > 0 && C <= p.a2a_rows && !own_out) {   // a small chunk: FP16 uint4 all-to-all and local sum, one cross-card latency
        const size_t slot8 = (size_t) p.a2a_rows * (N / 8), set_off8 = (size_t) (seq & 1u) * NCARD * slot8;
        const int n8 = C * (N / 8);
        k_pfa_push<<<grid_for((size_t) n8), 256, 0, s>>>((const float4*) x, n8, p.a2a_peer_box_d, p.a2a_peer_flag_d, p.a2a_cnt, g, seq, set_off8, slot8, err);
        k_pfa_sum<<<grid_for((size_t) n8), 256, 0, s>>>(x, C, p.a2a_box, p.a2a_flag, g, seq, set_off8, slot8, err);
        ckc(cudaGetLastError(), "ring (small chunk)");
        return;
    }
#endif
    pf_ring_run(p.ring_ce, p.dev, g, x, C, seq, err, s, own_out);
    ckc(cudaGetLastError(), "ring");
}

// the attention partials to their heads' cards: block k of apart to card k (into its slot for this card), then wait
// for the other cards' blocks of this card's heads. One receive set: a card's next exchange comes after a chunk sum that
// needs every card past its merge
// rows [r0, r0 + nr) of the partials to their heads' cards (piece i of the exchange, flag [slot][i] there)
void pf_attn_send(Engine::Pf& p, int set, int g, int C, int r0, int nr, int i, unsigned seq, cudaStream_t s) {
    const size_t blk = attn_prompt_block_floats(C), off = attn_prompt_block_floats(r0);
    const size_t nfloats = attn_prompt_block_floats(nr);
    const bool pix2d = qsa_pix2d();
    const int n_peers = pix2d ? 1 : (NCARD - 1);
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    if (p.attn_peer_ce) {
        if (i == 0) {
            for (int d = 1; d <= n_peers; ++d) {
                const int k = pix2d ? (g ^ 1) : ((g + d) % NCARD);
                ckc(cudaStreamWaitEvent(s, p.pev_m[set][k], 0), "attn peer reuse");
            }
        }
        const size_t bytes = nfloats * sizeof(float);
        if (bytes > 0) {
            for (int d = 1; d <= n_peers; ++d) {
                const int k = pix2d ? (g ^ 1) : ((g + d) % NCARD);
                const int slot = pix2d ? 0 : ((g - k + NCARD) % NCARD - 1);
                float* dst = p.parecv[set][k] + slot * blk + off;
                const float* src = p.apart[set] + k * blk + off;
                ckc(cudaMemcpyPeerAsync(dst, p.pdev[k], src, p.dev, bytes, s), "attn peer copy");
            }
        }
        return;
    }
#endif
    for (int d = 1; d <= n_peers; ++d) {
        const int k = pix2d ? (g ^ 1) : ((g + d) % NCARD);
        const int slot = pix2d ? 0 : ((g - k + NCARD) % NCARD - 1);
        float* dst = p.parecv[set][k] + slot * blk + off;
        const float* src = p.apart[set] + k * blk + off;
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        if (p.attn_peer) {
            const size_t bytes = nfloats * sizeof(float);
            if (bytes > 0) {
                if ((bytes & 15u) == 0u && (((uintptr_t) src) & 15u) == 0u && (((uintptr_t) dst) & 15u) == 0u) {
                    k_pfr_copy<<<grid_for(bytes >> 4), 256, 0, s>>>(reinterpret_cast<const uint4*>(src), reinterpret_cast<uint4*>(dst), bytes >> 4, 1);
                } else {
                    k_pfr_copy_u32<<<grid_for(bytes >> 2), 256, 0, s>>>(reinterpret_cast<const unsigned*>(src), reinterpret_cast<unsigned*>(dst), bytes >> 2, 1);
                }
            }
            k_pf_signal_sys<<<1, 32, 0, s>>>(p.paflags[set][k] + slot * ATT_PIECES_MAX + i, seq);
            continue;
        }
#endif
        ckc(cudaMemcpyAsync(dst, src, nfloats * sizeof(float), cudaMemcpyDefault, s), "attn copy");   // device -> host buffer
        fnx_stream_write32(s, p.paflags[set][k] + slot * ATT_PIECES_MAX + i, seq, "attn flag");
    }
}

// a prompt chunk's attention and the sends of its exchange (buffer set `set`): each piece of the rows' partials goes to
// its heads' cards (on st2) while the next piece is computed
void pf_attn_start(Engine::Pf& p, CardBuf& b, uint16_t* kc, uint16_t* vc, int g, int C, int set, cudaStream_t s) {
    const unsigned seq = p.att_seq[set] = ++p.seq;
    const int n = p.att_pieces;
    const bool pix2d = qsa_pix2d();
    const int n_slots = pix2d ? 1 : (NCARD - 1);
    for (int i = 0; i < n; ++i) {
        const int r0 = (int) ((long) C * i / n), r1 = (int) ((long) C * (i + 1) / n);
        if (pix2d) attn_prompt_pix2d(p.qg, kc, vc, b.pg, p.ctl, p.cells, p.ncells, g, C, r0, r1 - r0, p.apart[set], s);
        else attn_prompt(p.qg, kc, vc, b.pg, p.ctl, p.cells, p.ncells, g, C, r0, r1 - r0, p.apart[set], s);
        ckc(cudaEventRecord(p.ev_piece[i], s), "attn event");
        ckc(cudaStreamWaitEvent(b.st2, p.ev_piece[i], 0), "attn wait piece");
        pf_attn_send(p, set, g, C, r0, r1 - r0, i, seq, b.st2);
    }
    ckc(cudaEventRecord(p.ev_j[set], b.st2), "attn event");
    if (p.attn_dma) {
        const size_t blk = attn_prompt_block_floats(C);
        ckc(cudaStreamWaitEvent(p.st3, p.ev_m[set], 0), "attn recv reuse");
        for (int i = 0; i < n; ++i) {
            const int r0 = (int) ((long) C * i / n), r1 = (int) ((long) C * (i + 1) / n);
            const size_t off = attn_prompt_block_floats(r0);
            for (int slot = 0; slot < n_slots; ++slot) {
                fnx_stream_wait32_geq(p.st3, p.aflags[set] + slot * ATT_PIECES_MAX + i, seq, "attn wait (dma)");
                ckc(cudaMemcpyAsync(p.arecv_dev[set] + slot * blk + off, p.arecv[set] + slot * blk + off, attn_prompt_block_floats(r1 - r0) * sizeof(float),
                                    cudaMemcpyDefault, p.st3), "attn recv copy");   // host buffer -> device, on the copy engine
            }
        }
        ckc(cudaEventRecord(p.ev_r[set], p.st3), "attn event");
    }
}
// its merge into att once the other cards' pieces are here and this card's sends are done; qg must still be the
// chunk's (the merge reads its gates)
void pf_attn_finish(Engine::Pf& p, int g, int C, int set, cudaStream_t s, unsigned* err = nullptr) {
    const bool pix2d = qsa_pix2d();
    const int n_slots = pix2d ? 1 : (NCARD - 1);
    const float* own_part = p.apart[set] + (size_t) g * attn_prompt_block_floats(C);
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    if (p.attn_peer_ce) {
        if (pix2d) {
            ckc(cudaStreamWaitEvent(s, p.pev_j[set][g ^ 1], 0), "attn peer join pix2d");
        } else {
            for (int k = 0; k < NCARD; ++k)
                if (k != g) ckc(cudaStreamWaitEvent(s, p.pev_j[set][k], 0), "attn peer join");
        }
        ckc(cudaStreamWaitEvent(s, p.ev_j[set], 0), "attn join");
        if (pix2d) attn_prompt_merge_pix2d(own_part, p.arecv[set], p.qg, p.att, C, g, s);
        else attn_prompt_merge(own_part, p.arecv[set], p.qg, p.att, C, g, s);
        ckc(cudaEventRecord(p.ev_m[set], s), "attn peer merge event");
        return;
    }
#endif
    if (p.attn_dma) {
        ckc(cudaStreamWaitEvent(s, p.ev_r[set], 0), "attn recv join");
        ckc(cudaStreamWaitEvent(s, p.ev_j[set], 0), "attn join");
        if (pix2d) attn_prompt_merge_pix2d(own_part, p.arecv_dev[set], p.qg, p.att, C, g, s);
        else attn_prompt_merge(own_part, p.arecv_dev[set], p.qg, p.att, C, g, s);
        ckc(cudaEventRecord(p.ev_m[set], s), "attn merge event");
        return;
    }
    for (int slot = 0; slot < n_slots; ++slot)
        for (int i = 0; i < p.att_pieces; ++i) {
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
            if (p.attn_peer) {
                k_pf_wait_sys<<<1, 32, 0, s>>>(p.aflags[set] + slot * ATT_PIECES_MAX + i, p.att_seq[set], err);
                continue;
            }
#endif
            fnx_stream_wait32_geq(s, p.aflags[set] + slot * ATT_PIECES_MAX + i, p.att_seq[set], "attn wait");
        }
    (void) err;
    ckc(cudaStreamWaitEvent(s, p.ev_j[set], 0), "attn join");
    if (pix2d) attn_prompt_merge_pix2d(own_part, p.arecv[set], p.qg, p.att, C, g, s);
    else attn_prompt_merge(own_part, p.arecv[set], p.qg, p.att, C, g, s);
}
void pf_attention(Engine::Pf& p, CardBuf& b, uint16_t* kc, uint16_t* vc, int g, int C, cudaStream_t s) {
    pf_attn_start(p, b, kc, vc, g, C, 0, s);
    pf_attn_finish(p, g, C, 0, s, b.ring.err);
}
}  // namespace

void Engine::pf_clear_ring(int c) {
    const Pf& p = *pf_[(size_t) c];
    if (!p.ring_sm) return;   // the decode ring's buffers otherwise
    ckc(cudaMemset(p.ring.in, 0, ring_in_words(pf_c_) * sizeof(unsigned long long)), "prompt ring clear");
    ckc(cudaMemset(p.ring.ag, 0, ring_ag_words(pf_c_) * sizeof(unsigned long long)), "prompt ring clear");
    ckc(cudaMemset(p.ring.flags, 0, ring_flag_words() * sizeof(unsigned)), "prompt ring clear");
}

void Engine::pf_seq_reset(unsigned start) {
    // every card idle first: a card's stream writes its numbers into the next cards' flags
    for (CardBuf* b : cb_) { ckc(cudaSetDevice(b->dev), "set"); ckc(cudaDeviceSynchronize(), "prompt sequence reset sync"); }
    for (int c = 0; c < NCARD; ++c) {
        Pf& p = *pf_[(size_t) c];
        if (p.att_pend >= 0) throw std::runtime_error("prefill: sequence numbers restarted with an attention merge pending");
        ckc(cudaSetDevice(p.dev), "set");
        if (p.ring_ce.flags) ckc(cudaMemset(p.ring_ce.flags, 0, 2 * PF_RING_STEPS * sizeof(unsigned)), "prompt ring flags");
#if FNX_HIP || (defined(FNX_CUDA_PEER) && FNX_CUDA_PEER)
        if (p.a2a_flag) ckc(cudaMemset(p.a2a_flag, 0, NCARD * sizeof(unsigned)), "small-chunk sum flags");
#endif
        for (unsigned* f : p.aflags)
            if (f) ckc(cudaMemset(f, 0, ATT_FLAG_ROWS * ATT_PIECES_MAX * sizeof(unsigned)), "attention exchange flags");
        if (p.hcs) {
            const size_t hgb = (size_t) NCARD * 8 * sizeof(unsigned);
            const size_t rgb = (size_t) 2 * NCARD * 8 * sizeof(unsigned);
            if (p.hcs_peer) {
                for (unsigned* f : p.hg_flags) if (f) ckc(cudaMemset(f, 0, hgb), "hcs hg flags");
                if (p.rg_flags) ckc(cudaMemset(p.rg_flags, 0, rgb), "hcs rg flags");
            } else {
                for (unsigned* f : p.hg_flags) if (f) std::memset(f, 0, hgb);
                if (p.rg_flags) std::memset(p.rg_flags, 0, rgb);
            }
            p.hg_seq = p.rg_seq = 0;
        }
        if (p.qsa_sel_flags[0]) {
            const size_t qfb = (size_t) NCARD * 8 * sizeof(unsigned);
            if (p.qsa_sel_peer_on) {
                for (unsigned* f : p.qsa_sel_flags) if (f) ckc(cudaMemset(f, 0, qfb), "qsa sel flags");
            } else {
                for (unsigned* f : p.qsa_sel_flags) if (f) std::memset(f, 0, qfb);
            }
            p.qsa_sel_seq = 0;
        }
        p.seq = p.att_seq[0] = p.att_seq[1] = start;
    }
    for (CardBuf* b : cb_) { ckc(cudaSetDevice(b->dev), "set"); ckc(cudaDeviceSynchronize(), "prompt sequence reset sync"); }
}

void Engine::prefill_alloc() {
    if (!pf_.empty()) throw std::runtime_error("prefill_alloc: the prompt path's buffers exist already");
    const bool pf_compact = env_int("FNX_PF_COMPACT", FNX_QWEN4 ? 1 : 0) != 0;
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    const bool pf_peer_ce = pf_peer_ && (NCARD == 2 || NCARD == 4) && env_int("FNX_PF_PEER_CE", 1) != 0;
#else
    const bool pf_peer_ce = false;
    (void) pf_peer_ce;
#endif
    const bool pf_overlap_env = env_int("FNX_PF_OVERLAP", 1) != 0;
#if FNX_HIP
    const bool pf_ring_dma = env_int("FNX_PF_DMA", 0) != 0;
#elif defined(FNX_CUDA_PEER) && FNX_CUDA_PEER
    // CUDA PLX P2P: r.in/r.ag already live in local device VRAM, so DMA host->device is unnecessary and peer stores go via kernel + __threadfence_system().
    const bool pf_ring_dma = pf_peer_ ? false : (env_int("FNX_PF_DMA", 1) != 0);
#else
    const bool pf_ring_dma = env_int("FNX_PF_DMA", 1) != 0;
#endif
#if !FNX_HIP
    {
        int devs[NCARD];
        for (int c = 0; c < NCARD; ++c) devs[c] = cb_[c]->dev;
        fnx_stream_memop_init(devs, NCARD);
    }
#endif
    pf_.resize(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        ckc(cudaSetDevice(b.dev), "set");
        size_t free0 = 0, tot0 = 0;
        ckc(cudaMemGetInfo(&free0, &tot0), "mem info");
        pf_card_bytes = 0;
        Pf* p = new Pf;
        ckb(cublasCreate(&p->blas), "create");
        {
            const int d = current_card();
            cublasHandle_t h = p->blas;
            own([d, h] { cudaSetDevice(d); cublasDestroy(h); });
            own([p] { delete p; });
        }
        ckb(cublasSetStream(p->blas, b.st), "stream");
        ckb(cublasSetMathMode(p->blas, CUBLAS_TENSOR_OP_MATH), "math mode");
        p->f16acc = env_flag("FNX_PF_F16ACC");
        p->moe_q8 = env_flag("FNX_PF_MOE_Q8");
#if !FNX_HIP
        {
            const bool sm80 = pf_imma::device_supports_imma(b.dev);
            p->imma_dense = sm80 && !p->f16acc && (env_int("FNX_PF_IMMA_DENSE", 1) != 0);
            const int ffs_chk = w.ff1 - w.ff0;
            bool all_layers_fused_ok = !m_.exl3_pack && (pf_imma::act_2pass_bytes(pf_c_, N, true) <= PF_WH * sizeof(__half));
            for (int l = 0; l < NL - 1 && all_layers_fused_ok; ++l) {
                const bool gu_i = moe_imma_type_ok(w.L[(size_t) l].gu_e.type);
                const uint32_t dt = w.L[(size_t) l].down_e.type;
                const bool dn_ok = moe_imma_type_ok(dt) || dt == T_Q4_K_128 || dt == T_Q5_K_128 || dt == T_IQ4_XS_128;
                const bool gu_h = (w.L[(size_t) l].gu_e.type == T_IQ3_S || w.L[(size_t) l].gu_e.type == T_IQ3_XXS || w.L[(size_t) l].gu_e.type == T_IQ2_S);
                const bool sh_ok = pf_imma_q8s_ok(w.L[(size_t) l].sh_gu.s, N) && pf_imma_q8s_ok(w.L[(size_t) l].sh_down.s, ffs_chk);
                if (!(((gu_i && dn_ok) || gu_h) && sh_ok)) { all_layers_fused_ok = false; break; }
            }
            p->imma_moe = sm80 && !p->f16acc && !p->moe_q8 && all_layers_fused_ok && (env_int("FNX_PF_IMMA_MOE", 1) != 0);
            if (p->imma_dense || p->imma_moe) pf_imma::init_device(b.dev);
            if (p->imma_moe) {
                moe_mma_init_device(b.dev);
                ckc(cudaEventCreateWithFlags(&p->ev_sh_go, cudaEventDisableTiming), "sh go event");
                own_event(p->ev_sh_go);
                ckc(cudaEventCreateWithFlags(&p->ev_sh_done, cudaEventDisableTiming), "sh done event");
                own_event(p->ev_sh_done);
            }
        }
#endif
        const int ffs = w.ff1 - w.ff0, rs_qkvz = w.conv_ch() + w.nv() * HS;
        // the borrowed block (the recurrent snapshots): the phase region, then whole-chunk scratch; the rest on its own
        Arena big{(char*) b.snap_block, b.snap_block_bytes};
        // one region for the buffers of each phase of a layer: they never live at once (the FFN half's are read last
        // by the chunk sum's addend, on the stream before the next half starts)
        auto ffn_set = [&](Arena& a) {
#if !FNX_HIP
            if (p->imma_moe && !lora_) {
                // Zero-p.gu / Zero-p.part: saves ~300+ MiB/card VRAM & ~302 MiB/layer HBM traffic!
                p->gu = nullptr;
                p->part = nullptr;
                p->shg = a.take<float>((size_t) pf_c_ * 2 * ffs);
                p->shh = nullptr;
                p->h16 = nullptr;
                p->h_f32 = a.take<float>((size_t) pf_c_ * TOPK * ffs);
                p->h_act = a.take<char>(pf_imma::act_2pass_bytes(pf_c_ * TOPK, ffs, true));
                p->sh_act = a.take<char>(pf_imma::act_2pass_bytes(pf_c_, ffs, false));
                return;
            }
#endif
            p->gu = a.take<float>((size_t) pf_c_ * TOPK * 2 * ffs);
            p->part = a.take<float>((size_t) (pf_c_ * TOPK + pf_c_) * N);
            p->shg = a.take<float>((size_t) pf_c_ * 2 * ffs);
            p->shh = a.take<__half>((size_t) pf_c_ * ffs);
            p->h16 = a.take<uint16_t>((size_t) pf_c_ * TOPK * ffs);
#if !FNX_HIP
            if (p->imma_moe) {
                p->h_f32 = p->gu;
                p->h_act = a.take<char>(pf_imma::act_2pass_bytes(pf_c_ * TOPK, ffs, true));
                p->sh_act = a.take<char>(pf_imma::act_2pass_bytes(pf_c_, ffs, false));
            }
#endif
        };
        const bool hshard = qsa_hshard_eff();
        const bool pix2d = qsa_pix2d();
        const int nq_run = hshard ? w.nq : (pix2d ? (NQH / NKVH) : NQH);
        const int nkv_run = (qsa_kv_hshard() || pix2d) ? w.nkv : NKVH;
        auto attn_set = [&](Arena& a) {
            p->qg = a.take<float>((size_t) pf_c_ * nq_run * 2 * HD);
            p->k = a.take<float>((size_t) pf_c_ * nkv_run * HD);
            p->v = a.take<float>((size_t) pf_c_ * nkv_run * HD);
            p->att = a.take<float>((size_t) pf_c_ * w.nq * HD);
            p->yidx = a.take<float>((size_t) pf_c_ * qsa_rows());
            p->qidx = a.take<float>((size_t) pf_c_ * 512);
            p->cells = a.take<int>((size_t) pf_c_ * qsa_maxsel());
            p->ncells = a.take<int>(pf_c_);
            if (const char* qr = std::getenv("FNX_PF_QSA_ROWS")) {
                char* end = nullptr;
                const long v = std::strtol(qr, &end, 10);
                if (end == qr || *end || v < MAXT || v % MAXT)
                    throw std::runtime_error("FNX_PF_QSA_ROWS: a positive multiple of " + std::to_string(MAXT) + ", not '" + qr + "'");
                p->qsa_pf_rows = (int) v;
            }
            p->scores = a.take<float>((size_t) std::max(attn_rows(), p->qsa_pf_rows) * (max_ctx_ / 4));
            if (!hshard) p->apart[0] = a.take<float>(NCARD * attn_prompt_block_floats(pf_c_));
        };
        auto rec_set = [&](Arena& a) {
            p->qkvz = a.take<float>((size_t) pf_c_ * rs_qkvz);
            p->ab = a.take<float>((size_t) pf_c_ * 2 * w.nv());
            p->y32 = a.take<float>((size_t) pf_c_ * w.nv() * HS);
            p->gdn_xc = a.take<float>((size_t) pf_c_ * w.conv_ch());
            p->gdn_sq = a.take<float>((size_t) pf_c_ * w.nv() * 4);
            p->gdn_ch = a.take<float>(gdn_prompt_work_floats(pf_c_, w.nv()));
        };
        auto ple_set = [&](Arena& a) {
            p->ple_key = a.take<float>((size_t) pf_c_ * D);
            p->ple_val = a.take<float>((size_t) pf_c_ * N);
            p->ple_tmp = a.take<float>((size_t) 2 * MAXT * D);
            if (pf_compact) p->ple_emb = a.take<float>((size_t) pf_c_ * N);
        };
        size_t phase = 0;
        {
            Arena dry{nullptr, SIZE_MAX};
            ffn_set(dry), phase = std::max(phase, dry.off), dry.off = 0;
            attn_set(dry), phase = std::max(phase, dry.off), dry.off = 0;
            rec_set(dry), phase = std::max(phase, dry.off), dry.off = 0;
            ple_set(dry), phase = std::max(phase, dry.off);
            if (pf_compact) phase = std::max(phase, (size_t) pf_c_ * D * sizeof(float));
        }
        char* region = big.fits(phase) ? big.take<char>(phase) : palloc<char>(phase);
        for (auto set : {0, 1, 2, 3}) {
            Arena a{region, phase};
            if (set == 0) ffn_set(a);
            else if (set == 1) attn_set(a);
            else if (set == 2) rec_set(a);
            else ple_set(a);
        }
        auto from_big = [&](size_t floats) { return big.fits(floats * sizeof(float)) ? big.take<float>(floats) : palloc<float>(floats); };
        p->up32 = from_big(std::max<size_t>((size_t) pf_c_ * D, (size_t) pf_c_ * nq_run * 2 * HD / 2 + 16));
        p->xf = pf_compact ? reinterpret_cast<float*>(region) : from_big((size_t) pf_c_ * D);
        p->bo_a = from_big((size_t) pf_c_ * N);
        p->widx = from_big((size_t) qsa_rows() * N);
        p->wh = palloc<__half>(PF_WH);
        p->xh = palloc<__half>((size_t) pf_c_ * D);
        p->R = palloc<float>((size_t) pf_c_ * D);
        p->rs = palloc<float>((size_t) pf_c_ * HC);
        p->lo32 = palloc<float>((size_t) pf_c_ * LR);
        p->lo16 = palloc<__half>((size_t) pf_c_ * LR);
        p->mixed = palloc<float>((size_t) pf_c_ * N);
        p->bo_f = palloc<float>((size_t) pf_c_ * N);
        p->inj_a = palloc<float>((size_t) pf_c_ * HC);
        p->inj_f = palloc<float>((size_t) pf_c_ * HC);
        p->moe_q8 = !m_.exl3_pack && env_flag("FNX_PF_MOE_Q8");
        if (m_.exl3_pack) m_.exl3_pack->alloc_prefill(c, pf_c_);
        if (p->moe_q8) {
            p->xq = palloc<uint8_t>((size_t) pf_c_ * q8_1_bytes(N));
            q8_twin(p->xq, (size_t) pf_c_ * q8_1_bytes(N), palloc<int8_t>((size_t) pf_c_ * N), palloc<float>((size_t) pf_c_ * N / 32));
            const void* q = p->xq;
            own([q] { q8_untwin(q); });
        }
        p->logits = palloc<float>((size_t) pf_c_ * (NEXP + 1));
        if (!m_.cards.empty() && !m_.cards[0].L.empty() && m_.cards[0].L[0].router_nr > 0) {
            p->rtr_all = palloc<float>((size_t) NCARD * pf_c_ * (size_t) (NEXP / NCARD));
            ckc(cudaEventCreateWithFlags(&p->rtr_ev, cudaEventDisableTiming), "rtr_ev");
            own_event(p->rtr_ev);
        }
        p->topw = palloc<float>((size_t) pf_c_ * TOPK);
        p->topi = palloc<int>((size_t) pf_c_ * TOPK);
        p->cnt = palloc<int>(NEXP);
        p->jbase = palloc<int>(NEXP);
        p->njobs = palloc<int>(2);
        p->jobs_gu = palloc<BigJob>(pf_jobs_);
        p->jobs_dn = palloc<BigJob>(pf_jobs_);
        if (!pf_compact) p->ple_emb = palloc<float>((size_t) pf_c_ * N);
        p->ctl = palloc<int>((size_t) (1 + (pf_c_ / MAXT)) * 2);
        p->ring_sm = env_int("FNX_PF_RING_SM", 0) != 0;   // slender-split: the chunk sums go through host memory on the copy engines; FNX_PF_RING_SM=1 is the GPU-thread ring (slower, kept as the fallback path)
        p->ring = b.ring;
        if (p->ring_sm) {   // ~140 MB a card at 1,024 rows a chunk
            p->ring.f32 = false;   // HOSTRING: the prompt path's sums are fp16 on every count; FNX_RING_F32 is the decode ring's
            p->ring.rows = pf_c_;
            p->ring.in = hpalloc<unsigned long long>(ring_in_words(pf_c_));
            p->ring.ag = hpalloc<unsigned long long>(ring_ag_words(pf_c_));
            p->ring.flags = hpalloc<unsigned>(ring_flag_words());
        }
        {
            PfRing& r = p->ring_ce;
            const size_t share = (size_t) (pf_c_ + NCARD - 1) / NCARD * N;   // a card's share of the rows
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
            p->pf_peer_ce = pf_peer_ce;
            if (pf_peer_ce) {
                r.ce_f32 = true;
                for (int k = 0; k < 2; ++k) {
                    for (int h = 0; h < NCARD - 1; ++h) r.in_f32[h][k] = palloc<float>(share);
                    for (cudaEvent_t* ev : {&r.ev_ce_s1[k], &r.ev_ce_s2[k], &r.ev_ce_s3[k], &r.ev_ce_s4[k], &r.ev_ce_free[k]}) {
                        ckc(cudaEventCreateWithFlags(ev, cudaEventDisableTiming), "ce ring event");
                        own_event(*ev);
                    }
                }
            } else
#endif
            {
                r.send = palloc<__half>(share);
                for (int k = 0; k < 2; ++k) {
#if FNX_HIP || (defined(FNX_CUDA_PEER) && FNX_CUDA_PEER)
                    if (pf_peer_) {   // device memory on this card: the previous card's kernels store into it
                        for (int h = 0; h < NCARD - 1; ++h) r.in[h][k] = ppalloc<__half>(share);
                        r.ag[k] = ppalloc<__half>((size_t) pf_c_ * N);
                    } else
#endif
                    {
                        for (int h = 0; h < NCARD - 1; ++h) r.in[h][k] = hpalloc<__half>(share);   // a slot per reduce hop
                        r.ag[k] = hpalloc<__half>((size_t) pf_c_ * N);
                    }
                    if (!pf_compact || pf_ring_dma || rccl_on_) {
                        for (int h = 0; h < NCARD - 1; ++h) r.din[h][k] = palloc<__half>(share);
                        r.dag[k] = palloc<__half>((size_t) pf_c_ * N);
                    }
                }
#if FNX_HIP || (defined(FNX_CUDA_PEER) && FNX_CUDA_PEER)
                if (pf_peer_) r.flags = ppalloc<unsigned>(2 * PF_RING_STEPS);
                else
#endif
                r.flags = hpalloc<unsigned>(2 * PF_RING_STEPS);
            }
#if FNX_HIP || (defined(FNX_CUDA_PEER) && FNX_CUDA_PEER)
            if (pf_peer_) {   // the small-chunk sum: FNX_PF_A2A_ROWS rows at most (0: always the ring)
                const long long ar = env_int("FNX_PF_A2A_ROWS", 256);
                p->a2a_rows = (int) (std::min<long long>)((std::max<long long>)(ar, 0), pf_c_);
                if (p->a2a_rows > 0) {
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
                    if (pf_peer_ce) {
                        p->a2a_f32 = true;
                        p->a2a_box_f32 = ppalloc<float4>((size_t) 2 * NCARD * p->a2a_rows * (N / 4));
                        p->a2a_flag = ppalloc<unsigned>(NCARD);
                        p->a2a_cnt = palloc<unsigned>(1);
                        p->a2a_peer_box_f32_d = palloc<float4*>(NCARD);
                        p->a2a_peer_flag_d = palloc<unsigned*>(NCARD);
                        int sm_cnt = 1, occ = 1;
                        (void) cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, b.dev);
                        (void) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_pfa_allreduce_f32, 256, 0);
                        p->a2a_max_blocks = std::max(1, std::min(sm_cnt, std::min(std::max(1, occ) * sm_cnt, 32)));
                    } else
#endif
                    {
                        p->a2a_box = ppalloc<uint4>((size_t) 2 * NCARD * p->a2a_rows * (N / 8));
                        p->a2a_flag = ppalloc<unsigned>(NCARD);
                        p->a2a_cnt = palloc<unsigned>(1);
                        p->a2a_peer_box_d = palloc<uint4*>(NCARD);
                        p->a2a_peer_flag_d = palloc<unsigned*>(NCARD);
                    }
                }
            }
#endif
        }
        p->dev = b.dev;
#if FNX_HIP
        if (rccl_on_) {
            p->rccl = true;
            p->rc_f32 = env_int("FNX_PF_RCCL_F32", 0) != 0;
            p->rc_api = &static_cast<RcclState*>(rccl_.get())->api;
            p->rc_comm = static_cast<RcclState*>(rccl_.get())->comm[(size_t) c];
        }
#endif
        p->attn_dec = env_flag("FNX_PF_ATTN_DEC");
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        {
            const bool pf_overlap_this = !p->ring_sm && pf_overlap_env;
            if (pf_peer_ce && pf_overlap_this) {
                // MG05 + MG07: default ON via hardware Copy Engine cudaMemcpyPeerAsync on b.st2 (zero SM, zero host bounce, 1-hop PIX under pix2d!).
                p->attn_peer = !hshard && env_int("FNX_PF_ATTN_PEER", 1) != 0;
                p->attn_peer_ce = p->attn_peer;
            } else {
                // Legacy fallback (FNX_PF_PEER_CE=0): default 1 for PIX-2D (1/3 volume over 1-hop PIX), 0 for 4-way seq shard.
                p->attn_peer = !hshard && pf_peer_ && env_int("FNX_PF_ATTN_PEER", pix2d ? 1 : 0) != 0;
                p->attn_peer_ce = false;
            }
        }
#endif
#if !FNX_HIP && FNX_ARCH >= 80
        {
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER
            p->qsa_sel_peer_on = pf_peer_;
#endif
            const size_t qshare = (size_t) (pf_c_ + NCARD - 1) / NCARD;
            for (int k = 0; k < 2; ++k) {
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER
                if (p->qsa_sel_peer_on) {
                    p->qsa_sel_blks[k] = ppalloc<uint16_t>((size_t) pf_c_ * 512);
                    p->qsa_sel_flags[k] = ppalloc<unsigned>((size_t) NCARD * 8);
                    continue;
                }
#endif
                p->qsa_sel_blks[k] = palloc<uint16_t>((size_t) pf_c_ * 512);
                p->qsa_sel_hin[k] = hpalloc<uint16_t>((size_t) (NCARD - 1) * qshare * 512);
                p->qsa_sel_flags[k] = hpalloc<unsigned>((size_t) NCARD * 8);
            }
        }
#endif
        if (!hshard) {
            p->apart[1] = palloc<float>(NCARD * attn_prompt_block_floats(pf_c_));   // set 0 is in the attention phase's region
            for (int s = 0; s < 2; ++s) {
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
                if (p->attn_peer_ce) {
                    p->arecv[s] = palloc<float>((NCARD - 1) * attn_prompt_block_floats(pf_c_));
                    p->aflags[s] = nullptr;
                } else if (p->attn_peer) {
                    p->arecv[s] = ppalloc<float>((NCARD - 1) * attn_prompt_block_floats(pf_c_));
                    p->aflags[s] = ppalloc<unsigned>(ATT_FLAG_ROWS * ATT_PIECES_MAX);
                } else
#endif
                {
                    p->arecv[s] = hpalloc<float>((NCARD - 1) * attn_prompt_block_floats(pf_c_));
                    p->aflags[s] = hpalloc<unsigned>(ATT_FLAG_ROWS * ATT_PIECES_MAX);   // [slot][piece]
                }
            }
        }
        if (const char* ap = std::getenv("FNX_PF_ATT_PIECES")) {
            char* end = nullptr;
            const long v = std::strtol(ap, &end, 10);
            if (end == ap || *end || v < 1 || v > ATT_PIECES_MAX)
                throw std::runtime_error("FNX_PF_ATT_PIECES: 1 to " + std::to_string(ATT_PIECES_MAX) + ", not '" + ap + "'");
            p->att_pieces = (int) v;
        }
        for (cudaEvent_t& e : p->ev_piece) {
            ckc(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
            own_event(e);
        }
        for (cudaEvent_t& e : p->ev_j) {
            ckc(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
            own_event(e);
        }
#if FNX_HIP
        // HIP: the copy-engine receive is opt-in (FNX_PF_DMA=1, see r.dma above: a DMA read of a peer's host stores was not always complete on gfx1201), so the attention
        // partials' copy is opt-in too: FNX_PFX_ATTN_DMA=1 turns it on
        p->attn_dma = !hshard && env_int("FNX_PFX_ATTN_DMA", 0) != 0;
#else
        // CUDA PLX P2P: arecv already lives in local device VRAM when attn_peer, so st3 H2D copy is eliminated.
        p->attn_dma = !hshard && !p->attn_peer && env_int("FNX_PFX_ATTN_DMA", 1) != 0;   // on by default (3.3-5.6% on 32K and 62.9K IQ3_S prompts, bit-identical logits); FNX_PFX_ATTN_DMA=0 turns it off
#endif
        if (p->attn_dma) {
            for (int s2 = 0; s2 < 2; ++s2) {
                p->arecv_dev[s2] = palloc<float>((NCARD - 1) * attn_prompt_block_floats(pf_c_));
                ckc(cudaEventCreateWithFlags(&p->ev_r[s2], cudaEventDisableTiming), "event");
                own_event(p->ev_r[s2]);
                ckc(cudaEventCreateWithFlags(&p->ev_m[s2], cudaEventDisableTiming), "event");
                own_event(p->ev_m[s2]);
            }
            ckc(cudaStreamCreateWithFlags(&p->st3, cudaStreamNonBlocking), "stream");
            own_stream(p->st3);
        }
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        else if (p->attn_peer_ce) {
            for (int s2 = 0; s2 < 2; ++s2) {
                ckc(cudaEventCreateWithFlags(&p->ev_m[s2], cudaEventDisableTiming), "attn peer merge event");
                own_event(p->ev_m[s2]);
            }
        }
#endif
        p->Rk[0] = p->R, p->bofk[0] = p->bo_f, p->injfk[0] = p->inj_f, p->ctlk[0] = p->ctl, p->boak[0] = p->bo_a,
        p->injak[0] = p->inj_a;
        {
            // the hyper-connection split (below) wants 4 chunks to a pass: a chunk's swap and sum then hide behind the other chunks' work (2: no gain)
            bool hcs_wanted = false;
#if !FNX_HIP
            hcs_wanted = (NCARD == 2 || NCARD == 4) && !p->ring_sm && env_int("FNX_PF_OVERLAP", 1) != 0 && env_int("FNX_PF_HCSPLIT", 1) != 0;
#endif
            const long long pass = env_int("FNX_PF_PASS", pf_pass_pick_ > 0 ? pf_pass_pick_ : (w.ec.n_slots || hcs_wanted ? 4 : 2));   // with an ExpertCache, staging amortizes over more
            if (pass < 1 || pass > PF_PASS) throw std::runtime_error("FNX_PF_PASS: 1 to " + std::to_string(PF_PASS) + ", got " + std::to_string(pass));
            p->pass = (int) pass;
            for (int k = 1; k < p->pass; ++k) {
                p->Rk[k] = palloc<float>((size_t) pf_c_ * D);
                p->bofk[k] = palloc<float>((size_t) pf_c_ * N);
                p->injfk[k] = palloc<float>((size_t) pf_c_ * HC);
                p->ctlk[k] = palloc<int>((size_t) (1 + (pf_c_ / MAXT)) * 2);
                p->boak[k] = palloc<float>((size_t) pf_c_ * N);
                p->injak[k] = palloc<float>((size_t) pf_c_ * HC);
            }
            p->overlap = !p->ring_sm && pf_overlap_env;
            if (p->overlap) {
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
                if (pf_peer_ce) {
                    int least_prio = 0, greatest_prio = 0;
                    if (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess && greatest_prio < least_prio) {
                        ckc(cudaStreamCreateWithPriority(&p->ring_st, cudaStreamNonBlocking, greatest_prio), "ring stream (hi-prio)");
                    } else {
                        ckc(cudaStreamCreateWithFlags(&p->ring_st, cudaStreamNonBlocking), "ring stream");
                    }
                } else
#endif
                {
                    ckc(cudaStreamCreateWithFlags(&p->ring_st, cudaStreamNonBlocking), "ring stream");
                }
                own_stream(p->ring_st);
                for (int k = 0; k < PF_PASS; ++k)
                    for (cudaEvent_t* e : {&p->ev_go[k], &p->ev_ra[k], &p->ev_rf[k]}) {
                        ckc(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "event");
                        own_event(*e);
                    }
            }
            // FNX_PF_HCSPLIT (NVIDIA, 2 or 4 cards, the copy-engine/P2P ring): see Pf
#if !FNX_HIP
            p->hcs_mode = (int) env_int("FNX_PF_HCSPLIT", 2);   // on by default (mode 2 since owner 11-03; mode 1 is bit-identical to the unsplit path): used only if the calibration finds the algorithm
            p->hcs = (NCARD == 2 || NCARD == 4) && p->overlap && !p->ring_sm && p->hcs_mode != 0;
#endif
            if (p->hcs) {
                const long long np = env_int("FNX_PF_HCSPLIT_PIECES", 4);
                if (np < 1 || np > 8) throw std::runtime_error("FNX_PF_HCSPLIT_PIECES: 1 to 8, got " + std::to_string(np));
                p->hg_pieces = (int) np;
                p->hf16 = env_int("FNX_PF_HCSPLIT_F16", 0) != 0;
#if !FNX_HIP
                if (env_int("FNX_PF_HCSPLIT_LT", 1) != 0) pf_lt_calibrate(*p, b.st);
#endif
                ckc(cudaStreamCreateWithFlags(&p->ag_st, cudaStreamNonBlocking), "swap stream");
                own_stream(p->ag_st);
                if (p->hf16)
                    for (int k = 0; k < p->pass; ++k) p->mixhk[k] = palloc<__half>((size_t) pf_c_ * N);
                const size_t share = (size_t) (pf_c_ + NCARD - 1) / NCARD;
                p->mixedk[0] = p->mixed;
                for (int k = 1; k < p->pass; ++k) p->mixedk[k] = palloc<float>((size_t) pf_c_ * N);
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
                p->hcs_peer = pf_peer_;
                p->hcs_peer_ce = pf_peer_ && pf_peer_ce;
                if (p->hcs_peer_ce) {
                    for (int k = 0; k < PF_PASS; ++k)
                        for (cudaEvent_t* e : {&p->ev_ag_s1[k], &p->ev_ag_s2[k]}) {
                            ckc(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "hcs ce event");
                            own_event(*e);
                        }
                } else
#endif
                if (p->hcs_peer) {
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
                    for (int k = 0; k < 2; ++k) p->hg_flags[k] = ppalloc<unsigned>((size_t) NCARD * 8);
                    p->rg_flags = ppalloc<unsigned>((size_t) 2 * NCARD * 8);
#endif
                } else {
                    const size_t slots = (size_t) (NCARD - 1);
                    for (int k = 0; k < 2; ++k) {
                        p->hg_in[k] = hpalloc<float>(slots * share * N);
                        p->hg_flags[k] = hpalloc<unsigned>((size_t) NCARD * 8);
                    }
                    for (int k = 0; k < 2; ++k) p->rg_in[k] = hpalloc<float>(slots * share * D);
                    p->rg_flags = hpalloc<unsigned>((size_t) 2 * NCARD * 8);
                }
                for (int k = 0; k < PF_PASS; ++k)
                    for (cudaEvent_t* e : {&p->ev_hc[k], &p->ev_ag[k], &p->ev_rg[k]}) {
                        ckc(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "event");
                        own_event(*e);
                    }
            }
        }
        if (w.ec.n_slots) {   // the stages themselves: prefill_stages, once the experts' places are final
            const long long stage_rows = env_int("FNX_PF_STAGE_ROWS", 2048);
            if (stage_rows < 0 || stage_rows > INT32_MAX)
                throw std::runtime_error("FNX_PF_STAGE_ROWS: want tokens >= 0, got " + std::to_string(stage_rows));
            p->stage_rows = (int) stage_rows;
            p->ep_gu = (const char**) palloc<char*>((size_t) NL * NEXP);
            p->ep_dn = (const char**) palloc<char*>((size_t) NL * NEXP);
            ckc(cudaMallocHost(&p->ep_hgu, (size_t) NL * NEXP * sizeof(char*)), "pinned tables");
            own_pinned(p->ep_hgu);
            ckc(cudaMallocHost(&p->ep_hdn, (size_t) NL * NEXP * sizeof(char*)), "pinned tables");
            own_pinned(p->ep_hdn);
            ckc(cudaMallocHost(&p->slot_h, (size_t) NL * NEXP * sizeof(int)), "pinned slots");
            own_pinned(p->slot_h);
            ckc(cudaStreamCreateWithFlags(&p->cs, cudaStreamNonBlocking), "copy stream");
            own_stream(p->cs);
            for (int k = 0; k < 2; ++k)
                for (cudaEvent_t* e : {&p->ev_ready[k], &p->ev_done[k]}) {
                    ckc(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "event");
                    own_event(*e);
                }
        }
        p->alloc_bytes = pf_card_bytes;
        if (lora_ && !lora_->empty() && lora_->max_rank() > 0) {
            p->lora_h = palloc<uint16_t>((size_t) pf_c_ * (size_t) lora_->max_rank());
            p->alloc_bytes = pf_card_bytes;
        }
        pf_[c] = p;
        if (env_flag("FNX_PF_TIMING"))
            std::fprintf(stderr, "prefill buffers on card %d: %zu MiB (%zu MiB free before)\n", c, pf_card_bytes >> 20, free0 >> 20);
    }
    {   // the hyper-connection split runs on every card or on none; mode 1 needs the calibrated algorithm on every card
        bool all = true, asked = false;
        for (int c = 0; c < NCARD; ++c) {
            asked = asked || pf_[c]->hcs;
            all = all && pf_[c]->hcs && pf_[c]->down_lt;
        }
        for (int c = 0; c < NCARD; ++c) pf_[c]->hcs = all;
        if (asked && !all)
            std::fprintf(stderr, "slenderengine: prompt path: the hyper-connection read stays on both cards (no cublasLt algorithm that gives the same rows at 2048 and 4096 rows on this card)\n");
        else if (all)
            std::fprintf(stderr, "slenderengine: prompt path: the hyper-connection read is split between the cards (%s)\n", pf_[0]->hcs_mode == 1 ? "same results as the unsplit read" : "results differ in the last bits");
    }
    for (int c = 0; c < NCARD; ++c)
        for (int k = 0; k < NCARD; ++k) {
            for (int s = 0; s < 2; ++s) {
                pf_[c]->parecv[s][k] = pf_[k]->arecv[s];
                pf_[c]->paflags[s][k] = pf_[k]->aflags[s];
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
                pf_[c]->pev_j[s][k] = pf_[k]->ev_j[s];
                pf_[c]->pev_m[s][k] = pf_[k]->ev_m[s];
#endif
            }
            pf_[c]->pdev[k] = pf_[k]->dev;
        }
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    if (pf_peer_ce) {
        int min_b = pf_[0]->a2a_max_blocks;
        for (int c = 1; c < NCARD; ++c) min_b = std::min(min_b, pf_[c]->a2a_max_blocks);
        for (int c = 0; c < NCARD; ++c) pf_[c]->a2a_max_blocks = min_b;
    }
#endif
    for (int c = 0; c < NCARD; ++c) {
        Pf& p = *pf_[c];
        const Pf& n = *pf_[(c + 1) % NCARD];
        p.ring.next_in = n.ring.in;
        p.ring.next_ag = n.ring.ag;
        p.ring.next_flags = n.ring.flags;
        PfRing& r = p.ring_ce;
        for (int k = 0; k < 2; ++k) {
            for (int h = 0; h < NCARD - 1; ++h) r.nin[h][k] = n.ring_ce.in[h][k];
            r.nag[k] = n.ring_ce.ag[k];
        }
        r.nflags = n.ring_ce.flags;
        r.next_dev = n.dev;
#if FNX_HIP || (defined(FNX_CUDA_PEER) && FNX_CUDA_PEER)
        if (p.a2a_rows > 0) {
            ckc(cudaSetDevice(p.dev), "set");
            unsigned* flags[NCARD];
            for (int d = 0; d < NCARD; ++d) flags[d] = pf_[d]->a2a_flag;
            ckc(cudaMemcpy(p.a2a_peer_flag_d, flags, sizeof flags, cudaMemcpyHostToDevice), "a2a flags");
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
            if (p.a2a_f32) {
                float4* boxes32[NCARD];
                for (int d = 0; d < NCARD; ++d) boxes32[d] = pf_[d]->a2a_box_f32;
                ckc(cudaMemcpy(p.a2a_peer_box_f32_d, boxes32, sizeof boxes32, cudaMemcpyHostToDevice), "a2a f32 boxes");
            } else
#endif
            {
                uint4* boxes[NCARD];
                for (int d = 0; d < NCARD; ++d) boxes[d] = pf_[d]->a2a_box;
                ckc(cudaMemcpy(p.a2a_peer_box_d, boxes, sizeof boxes, cudaMemcpyHostToDevice), "a2a boxes");
            }
        }
#endif
        if (p.hcs) {
            for (int k = 0; k < 2; ++k) p.nhg_in[k] = n.hg_in[k], p.nhg_flags[k] = n.hg_flags[k];
            for (int k = 0; k < 2; ++k) p.nrg_in[k] = n.rg_in[k];
            p.nrg_flags = n.rg_flags;
            for (int d = 0; d < NCARD; ++d) {
                for (int k = 0; k < p.pass; ++k) {
                    p.pmixedk[k][d] = pf_[d]->mixedk[k];
                    p.pmixhk[k][d] = pf_[d]->mixhk[k];
                    p.pRk[k][d] = pf_[d]->Rk[k];
                }
                for (int k = 0; k < 2; ++k) {
                    p.phg_in[k][d] = pf_[d]->hg_in[k];
                    p.phg_flags[k][d] = pf_[d]->hg_flags[k];
                    p.prg_in[k][d] = pf_[d]->rg_in[k];
                }
                p.prg_flags[d] = pf_[d]->rg_flags;
            }
            if (NCARD == 4 && is_2x2_pix_) {
                p.hcs_pix_peer = pix_peer_[c];
                p.hcs_pxb_peer = pxb_peer_[c];
            }
        }
        if (p.qsa_sel_blks[0]) {
            for (int d = 0; d < NCARD; ++d) {
                for (int k = 0; k < 2; ++k) {
                    p.qsa_sel_peer[k][d] = pf_[d]->qsa_sel_blks[k];
                    p.qsa_sel_phin[k][d] = pf_[d]->qsa_sel_hin[k];
                    p.qsa_sel_pflags[k][d] = pf_[d]->qsa_sel_flags[k];
                }
            }
            if (NCARD == 4 && is_2x2_pix_) {
                p.qsa_sel_pix_peer = pix_peer_[c];
                p.qsa_sel_pxb_peer = pxb_peer_[c];
            }
        }
        for (int d = 0; d < NCARD; ++d) {
            r.pflags[d] = pf_[d]->ring_ce.flags;
            for (int k = 0; k < 2; ++k) {
                r.pag[d][k] = pf_[d]->ring_ce.ag[k];
                for (int h = 0; h < NCARD - 1; ++h) r.pin[d][h][k] = pf_[d]->ring_ce.in[h][k];
            }
        }
        // the all-gather: HIP defaults to the direct gather (a ring of host-to-host forwards costs 1/3 of the prompt time on four cards),
        // CUDA to the ring; FNX_PF_GATHER=ring|direct chooses
        const char* gather = std::getenv("FNX_PF_GATHER");
#if FNX_HIP
        r.direct = !(gather && std::strcmp(gather, "ring") == 0);
#elif defined(FNX_CUDA_PEER) && FNX_CUDA_PEER
        r.direct = pf_peer_ ? !(gather && std::strcmp(gather, "ring") == 0) : (gather && std::strcmp(gather, "direct") == 0);
#else
        r.direct = gather && std::strcmp(gather, "direct") == 0;
#endif
        // HIP: the copy-engine receive/gather is opt-in (FNX_PF_DMA=1). On gfx1201 a DMA read of a peer's host stores was not always complete when the flag
        // said so (FNX_PF_DMA_CHECK=1 finds it; answers varied from start to start), and it was not faster; the kernel reads are repeatable
        r.dma = pf_ring_dma;
        r.dma_check = env_int("FNX_PF_DMA_CHECK", 0) != 0;
        if (env_int("FNX_PF_DMA_BARRIER", 0) != 0) {
            ckc(cudaSetDevice(p.dev), "set");
            ckc(cudaEventCreateWithFlags(&r.fence_ev, cudaEventDisableTiming), "event");
            own_event(r.fence_ev);
        }
        {
            const char* sk = std::getenv("FNX_PF_SEND");
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
            r.send_kernel = pf_peer_ ? true : (sk && std::strcmp(sk, "kernel") == 0);
            r.peer_fence = pf_peer_;
            r.peer_flags = pf_peer_;
            if (NCARD == 4 && pf_peer_ && is_2x2_pix_ && env_int("FNX_PF_HIER_RING", 1) != 0) {
                r.hier_pix = true;
                r.pix_peer = pix_peer_[c];
                r.pxb_peer = pxb_peer_[c];
                r.far_peer = pix_peer_[pxb_peer_[c]];
            }
            if (NCARD == 4 && r.ce_f32) {
                if (is_2x2_pix_) {
                    r.ce_p = pix_peer_[c];
                    r.ce_q = pxb_peer_[c];
                    r.ce_f = pix_peer_[pxb_peer_[c]];
                } else {
                    r.ce_p = c ^ 1;
                    r.ce_q = c ^ 2;
                    r.ce_f = c ^ 3;
                }
            }
#else
            r.send_kernel = sk && std::strcmp(sk, "kernel") == 0;
#endif
        }
        r.plan = r.direct ? pf_ring_plan_direct(NCARD, c) : pf_ring_plan(NCARD, c);
    }
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    if (pf_peer_ce) {
        std::fprintf(stderr, "slenderengine: prompt path (MG05 CE DMA): exact-FP32 Copy-Engine ring + CE HCSPLIT=%d + CE attn=%d (NCARD=%d, topo=%s)\n",
                     pf_[0]->hcs_peer_ce ? 1 : 0, pf_[0]->attn_peer_ce ? 1 : 0, NCARD,
                     (NCARD == 4 && is_2x2_pix_) ? "2x2-PIX" : "PLX-crossbar");
    }
#endif
    // the flags as cudaMalloc left them could hold anything, and a wait passes on any flag >= its number
    const long long seq0 = env_int("FNX_PF_SEQ_START", 0);
    if (seq0 < 0 || seq0 > (long long) UINT32_MAX)
        throw std::runtime_error("FNX_PF_SEQ_START: want 0.." + std::to_string(UINT32_MAX) + ", got " + std::to_string(seq0));
    pf_seq_reset((unsigned) seq0);
}

void Engine::prefill_alloc_lora(int max_rank) {
    if (max_rank <= 0 || pf_.empty()) return;
    for (int c = 0; c < NCARD; ++c) {
        Pf* p = pf_[(size_t) c];
        if (!p) continue;
        ckc(cudaSetDevice(p->dev), "set");
        pf_card_bytes = p->alloc_bytes;
        if (p->lora_h == nullptr) {
            p->lora_h = palloc<uint16_t>((size_t) pf_c_ * (size_t) max_rank);
        }
        // Dynamic LoRA attachment may require unfused MoE buffers when Zero-p.part skipped them at prefill_alloc.
        if (p->part == nullptr) {
            const int ffs = m_.cards[(size_t) c].ff1 - m_.cards[(size_t) c].ff0;
            p->gu = palloc<float>((size_t) pf_c_ * TOPK * 2 * ffs);
            p->part = palloc<float>((size_t) (pf_c_ * TOPK + pf_c_) * N);
            p->shh = palloc<__half>((size_t) pf_c_ * ffs);
            p->h16 = palloc<uint16_t>((size_t) pf_c_ * TOPK * ffs);
        }
        p->alloc_bytes = pf_card_bytes;
    }
}

size_t Engine::pf_stage_bytes(int c) const {
    const CardW& w = m_.cards[c];
    if (!w.ec.n_slots) return 0;
    // a stage holds the largest layer's experts not in a slot at the start, FNX_PF_STAGE_MIB at most
    size_t most = 0;
    for (int l = 0; l < NL; ++l) {
        size_t n = 0;
        for (int e = 0; e < NEXP; ++e) n += m_.resident[(size_t) l][(size_t) e] ? 0 : 1;
        most = std::max(most, n * (w.L[(size_t) l].gu_e_stride + w.L[(size_t) l].down_e_stride));
    }
    const long long stage_mib = env_int("FNX_PF_STAGE_MIB", 384);
    if (stage_mib < 0) throw std::runtime_error("FNX_PF_STAGE_MIB: want MiB >= 0, got " + std::to_string(stage_mib));
    return std::min(most, (size_t) stage_mib << 20);
}

void Engine::prefill_stages() {
    for (int c = 0; c < NCARD; ++c) {
        Pf& p = *pf_[c];
        if (p.stage[0]) throw std::runtime_error("prefill_stages: card " + std::to_string(c) + " has its stages already");
        p.stage_bytes = pf_stage_bytes(c);
        if (!p.stage_bytes) continue;
        ckc(cudaSetDevice(p.dev), "set");
        pf_card_bytes = p.alloc_bytes;   // palloc's out-of-memory message says what this card's prompt path holds
        for (char*& st : p.stage) st = palloc<char>(p.stage_bytes);
        p.alloc_bytes = pf_card_bytes;
        if (env_flag("FNX_PF_TIMING"))
            std::fprintf(stderr, "prefill on card %d: passes of %d chunks, stages of %zu MiB\n", c, p.pass, p.stage_bytes >> 20);
    }
}

// the draft layer over a chunk's rows, for its state only (its K/V and QSA keys; its outputs over a prompt are never
// read): row t's source is the chunk's final residual (p.R, as the last layer's FFN-half read leaves it), paired with
// the token after the row. As mtp_enqueue up to its attention, every card computing every row (no sums across them)
void Engine::prefill_draft(int C, int set) {
    const float eps = m_.eps;
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    const bool use_ple_p2p_draft = ple_p2p::prefill_draft_on(cb_, pf_peer_);
    if (use_ple_p2p_draft) {
        float* dst_ptrs[NCARD];
        for (int c = 0; c < NCARD; ++c) dst_ptrs[c] = pf_[(size_t) c]->ple_emb;
        ple_p2p::prefill_bcast_draft_emb(this, cb_, dst_ptrs, pf_emb_[set] + N, pf_after_[set], C);
    }
#endif
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        Pf& p = *pf_[c];
        const MtpCard& mc = mtp_->cards[c];
        const LayerW& L = mc.L;
        cudaStream_t s = b.st;
        ckc(cudaSetDevice(b.dev), "set");
        // the next tokens' embeddings: rows 1.. of this chunk's, then the token after it (ple_emb is free past the PLE layer)
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        if (!use_ple_p2p_draft)
#endif
        {
            if (C > 1) ckc(cudaMemcpyAsync(p.ple_emb, pf_emb_[set] + N, (size_t) (C - 1) * N * 4, cudaMemcpyHostToDevice, s), "draft emb");
            ckc(cudaMemcpyAsync(p.ple_emb + (size_t) (C - 1) * N, pf_after_[set], (size_t) N * 4, cudaMemcpyHostToDevice, s), "draft after");
        }
        rms_norm_rows(p.ple_emb, mc.norm_emb, p.mixed, C, N, eps, s);   // mixed: free until the hc read below
        pf_dense(p, mc.fc_emb.s, N, N, p.mixed, C, p.bo_f, N, s);
        // the source: one RMS over the four streams, then fc_hidden per stream (HC * C rows of N)
        rms_norm_rows(p.R, mc.norm_hid, p.xf, C, D, eps, s);
        pf_dense(p, mc.fc_hid.s, N, N, p.xf, HC * C, p.up32, N, s);
        add_streams(p.up32, p.bo_f, p.R, C, s);
        pf_hc_read(p, p.R, nullptr, nullptr, L.hc_norm[0], L.hc_down[0], L.hc_up[0], nullptr, eps, p.mixed, nullptr, C, s);
        if (L.idx_wq || L.idx_qk.s.q) {
            if (L.idx_wq) {
#if !FNX_HIP && FNX_ARCH >= 80
                static const bool bf16_1pass = env_int("FNX_PF_BF16_1PASS", 0) != 0;
                if (bf16_1pass) {
                    uint16_t* xbf = reinterpret_cast<uint16_t*>(p.xh) + (size_t) pf_c_ * N;
                    k_f32_bf16<<<grid_for((size_t) C * N), 256, 0, s>>>(p.mixed, (size_t) C * N, xbf);
                    pf_gemm_bf16(p, L.idx_wq, 512, N, xbf, C, p.yidx, qsa_rows());
                    pf_gemm_bf16(p, L.idx_wk, 128, N, xbf, C, p.yidx + 512, qsa_rows());
                } else
#endif
                {
                    k_bf16_f32<<<grid_for((size_t) 512 * N), 256, 0, s>>>(L.idx_wq, (size_t) 512 * N, p.widx);
                    k_bf16_f32<<<grid_for((size_t) 128 * N), 256, 0, s>>>(L.idx_wk, (size_t) 128 * N, p.widx + (size_t) 512 * N);
                    pf_sgemm(p, p.widx, qsa_rows(), N, p.mixed, C, p.yidx, qsa_rows());
                }
            } else {
                pf_dense(p, L.idx_qk.s, qsa_rows(), N, p.mixed, C, p.yidx, qsa_rows(), s);
            }
            qsa_index(p.yidx, L.idx_qn, L.idx_kn, b.mtp_qsa_ring, b.mtp_qsa_pooled, b.pg, p.qidx, p.ctl, C, eps, rope_of(b.mrope), s);
        }
        const int nkv_run = (qsa_kv_hshard() || qsa_pix2d()) ? m_.cards[c].nkv : NKVH;
        pf_dense(p, L.wk.s, nkv_run * HD, N, p.mixed, C, p.k, nkv_run * HD, s);
        pf_dense(p, L.wv.s, nkv_run * HD, N, p.mixed, C, p.v, nkv_run * HD, s);
        attn_prep(nullptr, p.k, L.q_norm, L.k_norm, 0, nkv_run, p.ctl, C, eps, rope_of(b.mrope), s);
        if (qsa_kv_hshard()) kv_append_1kv(p.k, p.v, b.mtp_kc, b.mtp_vc, b.pg, C, p.ctl, s);
        else if (qsa_pix2d()) kv_append_pix2d(p.k, p.v, b.mtp_kc, b.mtp_vc, b.pg, b.att_ring.card, C, p.ctl, s);
        else kv_append(p.k, p.v, b.mtp_kc, b.mtp_vc, b.pg, b.att_ring.card, C, p.ctl, s);
        ckc(cudaGetLastError(), "draft layer (prompt)");
    }
}

void Engine::prefill(const std::vector<int>& tokens, int after) {
    if (!pending_.empty() || !rows_pending_.lanes.empty()) throw std::runtime_error("prefill: a window is not committed");
    if (mtp_ && after < 0) throw std::runtime_error("prefill: the draft layer needs the token after the last row");
    if (pf_[0]->seq >= PF_SEQ_RESET) {
        std::fprintf(stderr, "slenderengine: prompt ring sequence numbers at %u: flags zeroed, numbers from 0 again\n", pf_[0]->seq);
        pf_seq_reset(0);
    }
    // a prompt shorter than FNX_PF_STAGE_ROWS reads the experts in RAM in place, a chunk at a time
    const bool staging = pf_[0]->stage[0] && (int) tokens.size() >= pf_[0]->stage_rows;
    int K = PF_PASS;
    for (const Pf* p : pf_) K = std::min(K, p->pass);
    if (pass_rows_ > 0) K = std::max(1, std::min(K, pass_rows_ / pf_c_));
    for (int k = 0; k < 2 * K; ++k)
        if (!pf_emb_[k]) {
            ckc(cudaMallocHost(&pf_emb_[k], (size_t) pf_c_ * N * sizeof(float)), "pinned emb");
            own_pinned(pf_emb_[k]);
            ckc(cudaMallocHost(&pf_ple_[k], (size_t) pf_c_ * N * sizeof(float)), "pinned ple");
            own_pinned(pf_ple_[k]);
            ckc(cudaMallocHost(&pf_ctl_[k], (size_t) (1 + (pf_c_ / MAXT)) * 2 * sizeof(int)), "pinned ctl");
            own_pinned(pf_ctl_[k]);
            ckc(cudaMallocHost(&pf_after_[k], (size_t) N * sizeof(float)), "pinned after");
            own_pinned(pf_after_[k]);
        }
    // every pass's rows embedded on the host while the cards run the pass before; passes alternate between the two
    // halves of the sets
    const int h0 = (int) history_.size();
    const auto tok_at = [&](int q) -> int { return q < h0 ? history_[q] : tokens[q - h0]; };
    const size_t nt = tokens.size();
#if FNX_DF2
    if (df2_) {   // DFlash2: this read's last kRing positions are tapped into the lane's host ring (the drafter takes them at its first round)
        Df2Lane& L = df2_lane_[(size_t) cur_];
        if (!L.ring) {
            ckc(cudaHostAlloc((void**) &L.ring, (size_t) df2::kRing * df2::kTaps * N * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped), "df2 tap ring");
            own_pinned(L.ring);
        }
        df2_seg_end_ = h0 + (int) nt;
    }
#endif
    // a pass takes K chunks; with the hyper-connection split a short last chunk (not a whole pf_c_ rows) is a pass of its own, so it does not keep the whole chunks
    // before it from being split. On CUDA PLX P2P (MG05), adaptive micro-chunking splits 2K..12K prompts into >= 4 chunks so Copy-Engine DMA overlaps compute & unlocks HCSPLIT.
    size_t chunk_c = (size_t) pf_c_;
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    const bool use_ce_micro = pf_[0]->pf_peer_ce && K >= 3 && env_int("FNX_PF_MICRO_CHUNK", 1) != 0;
    if (use_ce_micro && nt >= 2048 && nt <= 12288) {
        size_t micro = chunk_c;
        if (nt <= 2048) micro = 512;
        else if (nt <= 4096) micro = 1024;
        else if (nt <= 8192) micro = 2048;
        else micro = 3072;
        if (micro < chunk_c) chunk_c = micro;
    }
#else
    const bool use_ce_micro = false;
#endif
    const bool lone_tail = pf_[0]->hcs;
    const int lone_min = (int) env_int("FNX_PF_HCSPLIT_MIN",
#if !FNX_HIP
        pf_[0]->hcs_peer ? 1 : 3
#else
        3
#endif
    );
    auto chunks_of = [&](size_t i0, int half) {
        std::vector<PfChunk> ch;
        for (size_t i = i0; i < nt && (int) ch.size() < K; i += chunk_c) {
            const size_t e = std::min(nt, i + chunk_c);
            const bool short_tail = (pf_[0]->hcs_mode == 1) ? ((e - i) != (size_t) chunk_c) : ((e - i) < 512);
            if (lone_tail && (int) ch.size() >= lone_min && short_tail) break;
            ch.push_back({std::vector<int>(tokens.begin() + i, tokens.begin() + e), e < nt ? tokens[e] : after, half * K + (int) ch.size()});
        }
        return ch;
    };
    auto embed = [&](size_t i0, const std::vector<PfChunk>& ch) {
        size_t i = i0;
        for (const PfChunk& c : ch) {
            embed_rows(h0 + (int) i, (int) c.tokens.size(), tok_at, pf_emb_[c.set], pf_ple_[c.set]);
            i += c.tokens.size();
        }
    };
    std::vector<PfChunk> ch = chunks_of(0, 0);
    embed(0, ch);
    for (size_t i = 0, k = 0; i < nt; ++k) {
        size_t cov = 0;
        for (const PfChunk& c : ch) cov += c.tokens.size();
        std::vector<PfChunk> next = chunks_of(i + cov, (int) ((k + 1) & 1));
        prefill_pass(ch, staging, [&] { embed(i + cov, next); });
        size_t e = i;
        for (const PfChunk& c : ch) {
            e += c.tokens.size();
            if (on_prefill_chunk) on_prefill_chunk((int) e);
        }
        i += cov;
        ch = std::move(next);
    }
}

#if FNX_DF2
// DFlash2: rows [row, row + n) of a chunk (absolute position pos_first for the first) on card b into the lane's host ring slots
// (position % kRing; a run that wraps is two launches). When bo == nullptr (`block-input` style), R points to post-HC `mixed` [C][N];
// otherwise (`output` style), R holds the 4 HC streams with the pending FFN write (bo, inj) folded in.
void Engine::df2_prompt_tap(int slot, int pos_first, int row, int n, CardBuf& b, const float* R, const float* bo, const float* inj) {
    Df2Lane& L = df2_lane_[(size_t) cur_];
    constexpr int64_t rowf = (int64_t) df2::kTaps * N;
    const bool block_in = (bo == nullptr);
    for (int done = 0; done < n;) {
        const int pos = pos_first + done, at = pos % df2::kRing, k = std::min(n - done, df2::kRing - at);
        if (block_in)
            df2::Bridge::tap_rows(R + (size_t) (row + done) * N, k, slot, L.ring + (size_t) at * rowf, rowf, N, b.st);
        else
            df2::Bridge::tap(R + (size_t) (row + done) * D, bo + (size_t) (row + done) * N, inj + (size_t) (row + done) * HC, k, slot, L.ring + (size_t) at * rowf, rowf, N, b.st);
        done += k;
    }
}
#else
void Engine::df2_prompt_tap(int, int, int, int, CardBuf&, const float*, const float*, const float*) {}
#endif

void Engine::prefill_pass(const std::vector<PfChunk>& chunks, bool staging, const std::function<void()>& between) {
    const auto t_pass = std::chrono::steady_clock::now();
    const int nk = (int) chunks.size();
    int rows = 0;
    std::vector<int> pos0((size_t) nk);
    for (int j = 0; j < nk; ++j) pos0[(size_t) j] = pos_ + rows, rows += (int) chunks[(size_t) j].tokens.size();
    if (pos_ + rows > max_ctx_) throw Refused("prefill: context full");
    ensure_pages(pos_ + rows);
    const float eps = m_.eps;
    // each chunk's (position, tag) and each group's: a tag per group, so the recurrent history's parity steps per group
    for (int j = 0; j < nk; ++j) {
        const int Cj = (int) chunks[(size_t) j].tokens.size(), ngj = (Cj + MAXT - 1) / MAXT;
        int* ctl = pf_ctl_[chunks[(size_t) j].set];
        std::fill(ctl, ctl + (1 + (pf_c_ / MAXT)) * 2, 0);
        ctl[0] = pos0[(size_t) j];
        const unsigned tag0 = take_tags(ngj);
        ctl[1] = (int) tag0;
        for (int g = 0; g < ngj; ++g) {
            ctl[2 + 2 * g] = pos0[(size_t) j] + g * MAXT;
            ctl[3 + 2 * g] = (int) (tag0 + (unsigned) g);
        }
    }
    auto each = [&](auto&& f) {
#if FNX_HIP
        const RcclApi* rc = rccl_on_ ? &static_cast<RcclState*>(rccl_.get())->api : nullptr;
        if (rc) rc->GroupStart();
#endif
        for (int c = 0; c < NCARD; ++c) {
            ckc(cudaSetDevice(cb_[c]->dev), "set");
            f(c, *cb_[c], m_.cards[c], *pf_[c]);
        }
#if FNX_HIP
        if (rc) {   // the group's collectives launch now; what follows each sum on its stream is enqueued after them
            const int r = rc->GroupEnd();
            if (r != RCCL_SUCCESS) throw std::runtime_error(std::string("prefill: ncclGroupEnd: ") + rc->ErrorString(r));
            for (int c = 0; c < NCARD; ++c) {
                ckc(cudaSetDevice(cb_[c]->dev), "set");
                for (auto& fn : pf_[c]->post) fn();
                pf_[c]->post.clear();
            }
        }
#endif
    };
    // the chunk that runs: its rows, groups and buffers
    int C = 0, ng = 0, set = 0;
    // FNX_PF_HCSPLIT: this pass's hyper-connection reads are split between the cards (every chunk of the pass long enough to be worth it)
    bool hs = pf_[0]->hcs;
    static const int hs_full = (int) env_int("FNX_PF_HCSPLIT_FULL", 0);   // 1: every card reads all rows in one call; 2: all rows in two halves (the split's GEMM shapes)
      // debugging: every card reads all the rows (the swap still runs): the answers must equal the unsplit path's
    // fewer than hcs_min chunks in the pass (default 3): the swap and the sum have nothing to hide behind, and the split read is slower than the plain one (6.4K prompt: 1.8 -> 2.3 s)
    static const int hcs_min = (int) env_int("FNX_PF_HCSPLIT_MIN",
#if !FNX_HIP
        pf_[0]->hcs_peer ? 1 : 3
#else
        3
#endif
    );
    if ((int) chunks.size() < hcs_min) hs = false;
    for (const PfChunk& ck : chunks) {
        if ((int) ck.tokens.size() < 512 ||
            (pf_[0]->hcs_mode == 1 && (!pf_[0]->down_lt || (int) ck.tokens.size() != 4096)))
            hs = false;
    }
    // CUDA 13.x cublasGemmEx/cublasSgemm can invoke cuKernelSetAttribute() on the first launch of an unseen chunk
    // width C, which synchronizes the device context. Under FNX_CUDA_PEER (P2P barriers across cards enqueued
    // sequentially on one host thread), a context sync on card 0 while a peer barrier awaits cards 1..3 deadlocks.
    // Pre-warm every unseen chunk width C across all prompt GEMM shapes while all streams are idle.
    {
        static std::set<int> warmed_cublas_c;
        std::vector<int> need_warm;
        for (const PfChunk& ck : chunks) {
            const int cw = (int) ck.tokens.size();
            if (cw > 0 && warmed_cublas_c.insert(cw).second) need_warm.push_back(cw);
        }
        if (!need_warm.empty()) {
            each([&](int, CardBuf& b, const CardW& w, Pf& p) {
                const int ffs = w.ff1 - w.ff0, rs_qkvz = w.conv_ch() + w.nv() * HS;
                const float one = 1.0f, zero = 0.0f;
                const __half hone = __float2half(1.0f), hzero = __float2half(0.0f);
                for (int cw : need_warm) {
                    auto wg = [&](int rows, int cols, float* out, int ldo) {
                        pf_gemm(p, p.wh, rows, cols, p.xh, cw, out, ldo, b.st);
                    };
                    const int sub_lo = cw / NCARD, sub_hi = (cw + NCARD - 1) / NCARD;
                    wg(LR, D, p.lo32, LR);
                    if (sub_lo > 0) pf_gemm(p, p.wh, LR, D, p.xh, sub_lo, p.lo32, LR, b.st);
                    if (sub_hi > 0 && sub_hi != sub_lo) pf_gemm(p, p.wh, LR, D, p.xh, sub_hi, p.lo32, LR, b.st);
#if !FNX_HIP && FNX_ARCH >= 80
                    // Pre-warm 256-token L2-strip down GEMM widths (including any tail) so CUDA 13.x never context-syncs under peer barriers
                    auto warm_hc_down = [&](int n_rows) {
                        if (n_rows <= 0) return;
                        const int s0 = std::min(256, n_rows);
                        if (!(p.down_lt && !p.f16acc && pf_down_lt(p, p.wh, p.xh, s0, p.lo32, b.st)))
                            pf_gemm(p, p.wh, LR, D, p.xh, s0, p.lo32, LR, b.st);
                        const int rem = n_rows % 256;
                        if (rem > 0 && rem != s0) {
                            if (!(p.down_lt && !p.f16acc && pf_down_lt(p, p.wh, p.xh, rem, p.lo32, b.st)))
                                pf_gemm(p, p.wh, LR, D, p.xh, rem, p.lo32, LR, b.st);
                        }
                    };
                    warm_hc_down(cw);
                    if (sub_lo > 0) warm_hc_down(sub_lo);
                    if (sub_hi > 0 && sub_hi != sub_lo) warm_hc_down(sub_hi);
#endif
#if !FNX_HIP
                    if (!p.imma_dense)
#endif
                    {
                        if (p.f16acc) {
                            ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, D, cw, LR, &hone, p.wh, CUDA_R_16F, LR,
                                             p.lo16, CUDA_R_16F, LR, &hzero, p.xh, CUDA_R_16F, D, CUBLAS_COMPUTE_16F,
                                             CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                                "warm hc up f16");
                            if (sub_lo > 0) {
                                ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, D, sub_lo, LR, &hone, p.wh, CUDA_R_16F, LR,
                                                 p.lo16, CUDA_R_16F, LR, &hzero, p.xh, CUDA_R_16F, D, CUBLAS_COMPUTE_16F,
                                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                                    "warm hc up f16 split");
                            }
                            if (sub_hi > 0 && sub_hi != sub_lo) {
                                ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, D, sub_hi, LR, &hone, p.wh, CUDA_R_16F, LR,
                                                 p.lo16, CUDA_R_16F, LR, &hzero, p.xh, CUDA_R_16F, D, CUBLAS_COMPUTE_16F,
                                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                                    "warm hc up f16 split hi");
                            }
                        } else {
                            ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, D, cw, LR, &one, p.wh, CUDA_R_16F, LR,
                                             p.lo16, CUDA_R_16F, LR, &zero, p.up32, CUDA_R_32F, D, CUBLAS_COMPUTE_32F,
                                             CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                                "warm hc up");
                            if (sub_lo > 0) {
                                ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, D, sub_lo, LR, &one, p.wh, CUDA_R_16F, LR,
                                                 p.lo16, CUDA_R_16F, LR, &zero, p.up32, CUDA_R_32F, D, CUBLAS_COMPUTE_32F,
                                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                                    "warm hc up split");
                            }
                            if (sub_hi > 0 && sub_hi != sub_lo) {
                                ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, D, sub_hi, LR, &one, p.wh, CUDA_R_16F, LR,
                                                 p.lo16, CUDA_R_16F, LR, &zero, p.up32, CUDA_R_32F, D, CUBLAS_COMPUTE_32F,
                                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                                    "warm hc up split hi");
                            }
                        }
                        wg(rs_qkvz, N, p.qkvz, rs_qkvz);
                        wg(N, w.nv() * HS, p.bo_a, N);
                        const int nq_run = b.pg.hshard == 1 ? w.nq : (b.pg.hshard == 2 ? (NQH / NKVH) : NQH);
                        const int nkv_run = (qsa_kv_hshard() || qsa_pix2d()) ? w.nkv : NKVH;
                        wg(nq_run * 2 * HD, N, p.qg, nq_run * 2 * HD);
                        wg(nkv_run * HD, N, p.k, nkv_run * HD);
                        wg(N, w.nq * HD, p.bo_a, N);
                        wg(2 * ffs, N, p.shg, 2 * ffs);
                        wg(N, ffs, p.bo_f, N);
                        if (w.ple_key.n_out > 0 && w.ple_key.n_in > 0) wg(w.ple_key.n_out, w.ple_key.n_in, p.ple_key, w.ple_key.n_out);
                        if (w.ple_value.n_out > 0 && w.ple_value.n_in > 0) wg(w.ple_value.n_out, w.ple_value.n_in, p.ple_val, w.ple_value.n_out);
                        if (mtp_) {
                            wg(N, N, p.bo_f, N);
                            pf_gemm(p, p.wh, N, N, p.xh, HC * cw, p.up32, N, b.st);
                            if (qsa_rows() > 0) wg(qsa_rows(), N, p.yidx, qsa_rows());
                        }
                    }
                    pf_sgemm(p, p.widx, 2 * w.nv(), N, p.mixed, cw, p.ab, 2 * w.nv());
                    pf_sgemm(p, p.widx, qsa_rows(), N, p.mixed, cw, p.yidx, qsa_rows());
                    pf_sgemm(p, p.widx, NEXP + 1, N, p.mixed, cw, p.logits, NEXP + 1);
#if !FNX_HIP && FNX_ARCH >= 80
                    {
                        uint16_t* xbf = reinterpret_cast<uint16_t*>(p.xh) + (size_t) pf_c_ * N;
                        const uint16_t* wbf = reinterpret_cast<const uint16_t*>(p.widx);
                        pf_gemm_bf16(p, wbf, 512, N, xbf, cw, p.yidx, qsa_rows());
                        pf_gemm_bf16(p, wbf, 128, N, xbf, cw, p.yidx + 512, qsa_rows());
                        pf_gemm_bf16(p, wbf, NEXP + 1, N, xbf, cw, p.logits, NEXP + 1);
                    }
#endif
                    if (lora_ && !lora_->empty() && p.lora_h != nullptr) {
                        const int card_idx = b.ring.card;
                        for (const LoraGemmShape& sh : lora_->prefill_dense_shapes(card_idx)) {
                            ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N,
                                             sh.rank, cw, sh.in_dim, &one,
                                             p.wh, CUDA_R_16F, sh.in_dim,
                                             p.xh, CUDA_R_16F, sh.in_dim, &zero,
                                             p.lora_h, CUDA_R_16F, sh.rank,
                                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "warm lora stage1");
                            if ((size_t) cw * (size_t) sh.out_dim <= (size_t) pf_c_ * (size_t) D) {
                                ckb(cublasGemmEx(p.blas, CUBLAS_OP_N, CUBLAS_OP_N,
                                                 sh.out_dim, cw, sh.rank, &one,
                                                 p.wh, CUDA_R_16F, sh.out_dim,
                                                 p.lora_h, CUDA_R_16F, sh.rank, &one,
                                                 p.up32, CUDA_R_32F, sh.out_dim,
                                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "warm lora stage2");
                            }
                        }
                    }
                }
                ckc(cudaStreamSynchronize(b.st), "warm cublas C");
            });
        }
    }
    auto use = [&](int j) {
        C = (int) chunks[(size_t) j].tokens.size(), ng = (C + MAXT - 1) / MAXT, set = chunks[(size_t) j].set;
        for (Pf* p : pf_) {
            p->R = p->Rk[j], p->bo_f = p->bofk[j], p->inj_f = p->injfk[j], p->ctl = p->ctlk[j], p->bo_a = p->boak[j], p->inj_a = p->injak[j];
            if (p->hcs) p->mixed = p->mixedk[hs ? j : 0];
        }
    };
    // with an ExpertCache: the pass's expert tables, each layer's experts not in a slot at stage[l & 1] (as many as
    // fit, in expert order; the rest in place), the others in their slots
    if (staging)
        each([&](int, CardBuf& b, const CardW& w, Pf& p) {
            const ExpertCache& ec = w.ec;
            ckc(cudaMemcpyAsync(p.slot_h, ec.slot_of, (size_t) NL * NEXP * sizeof(int), cudaMemcpyDeviceToHost, b.st), "slots");
            ckc(cudaStreamSynchronize(b.st), "slots");
            p.staged = p.in_place = 0;
            for (int l = 0; l < NL; ++l) {
                const size_t gs = w.L[(size_t) l].gu_e_stride, ds = w.L[(size_t) l].down_e_stride;
                int n_ram = 0;
                for (int e = 0; e < NEXP; ++e) n_ram += p.slot_h[l * NEXP + e] < 0 ? 1 : 0;
                const int fit = std::min(n_ram, (int) (p.stage_bytes / (gs + ds)));
                char* gu_at = p.stage[l & 1];
                char* dn_at = gu_at + (size_t) fit * gs;
                std::vector<Pf::Copy>& cp = p.copies[l];
                cp.clear();
                auto add = [&](const char* src, char* dst, size_t n) {
                    if (!cp.empty() && cp.back().src + cp.back().n == src && cp.back().dst + cp.back().n == dst) cp.back().n += n;
                    else cp.push_back({src, dst, n});
                };
                int k = 0;
                for (int e = 0; e < NEXP; ++e) {
                    const size_t i = (size_t) l * NEXP + e;
                    const int s = p.slot_h[i];
                    if (s >= 0) {
                        const int q = ec.pool_of[l];
                        const char* at = ec.pool[q] + (size_t) (s - ec.s0[q]) * ec.slot_bytes[q];
                        p.ep_hgu[i] = at, p.ep_hdn[i] = at + ec.dn_off[q];
                    } else if (k < fit) {
                        p.ep_hgu[i] = gu_at + (size_t) k * gs, p.ep_hdn[i] = dn_at + (size_t) k * ds;
                        add(w.ec_host_gu[i], gu_at + (size_t) k * gs, gs);
                        add(w.ec_host_dn[i], dn_at + (size_t) k * ds, ds);
                        ++k;
                        p.staged += gs + ds;
                    } else {
                        p.ep_hgu[i] = w.ec_host_gu[i], p.ep_hdn[i] = w.ec_host_dn[i];
                        p.in_place += gs + ds;
                    }
                }
            }
            ckc(cudaMemcpyAsync(p.ep_gu, p.ep_hgu, (size_t) NL * NEXP * sizeof(char*), cudaMemcpyHostToDevice, b.st), "tables");
            ckc(cudaMemcpyAsync(p.ep_dn, p.ep_hdn, (size_t) NL * NEXP * sizeof(char*), cudaMemcpyHostToDevice, b.st), "tables");
        });
    // layer l's experts into stage[l & 1] once the layer two before is done with it
    auto stage_in = [&](int l) {
        each([&](int, CardBuf&, const CardW&, Pf& p) {
            ckc(cudaStreamWaitEvent(p.cs, p.ev_done[l & 1], 0), "stage wait");
            for (const Pf::Copy& c : p.copies[l]) ckc(cudaMemcpyAsync(c.dst, c.src, c.n, cudaMemcpyDefault, p.cs), "stage copy");
            ckc(cudaEventRecord(p.ev_ready[l & 1], p.cs), "stage ready");
        });
    };
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    const bool use_emb_p2p = ple_p2p::prefill_emb_on(cb_, pf_peer_);
    const bool use_ple_p2p = ple_p2p::prefill_ple_on(cb_, pf_peer_);
    if (use_emb_p2p || use_ple_p2p) {
        ple_p2p::set_topo(this, cb_, is_2x2_pix_, pix_peer_, pxb_peer_);
    }
#endif
    for (int j = 0; j < nk; ++j) {
        use(j);
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        if (use_emb_p2p) {
            each([&](int, CardBuf& b, const CardW&, Pf& p) {
                ckc(cudaMemcpyAsync(p.ctl, pf_ctl_[set], (size_t) (1 + (pf_c_ / MAXT)) * 2 * 4, cudaMemcpyHostToDevice, b.st), "ctl");
            });
            // Single-uplink H2D to Card 0's bofk[j] + 2-step PLX P2P tree broadcast (overlapped across chunks j=0..nk-1).
            float* dst_ptrs[NCARD];
            for (int c = 0; c < NCARD; ++c) dst_ptrs[c] = pf_[(size_t) c]->bofk[j];
            ple_p2p::prefill_launch_emb_bcast(this, cb_, dst_ptrs, pf_emb_[set], C, j);
        } else
#endif
        each([&](int, CardBuf& b, const CardW&, Pf& p) {
            // the embedding rows into xf (free until the first hc read), then into every stream of R
            ckc(cudaMemcpyAsync(p.xf, pf_emb_[set], (size_t) C * N * 4, cudaMemcpyHostToDevice, b.st), "emb");
            ckc(cudaMemcpyAsync(p.ctl, pf_ctl_[set], (size_t) (1 + (pf_c_ / MAXT)) * 2 * 4, cudaMemcpyHostToDevice, b.st), "ctl");
            k_pf_streams<<<grid_for((size_t) C * D), 256, 0, b.st>>>(p.xf, p.R, C);
        });
    }
    if (staging) stage_in(0);
    const auto t_up = std::chrono::steady_clock::now();
    // FNX_PF_OVERLAP: a half's sum goes round the ring on ring_st once its output is ready (and the routed experts' addend,
    // made here: the next chunk's experts reuse their buffers), while the pass's next chunk computes; `done` marks it
    // finished, and the chunk's next half waits for that alone. A layer runs every chunk's attention half, then every
    // chunk's FFN half, so there is a next chunk to compute meanwhile
    auto ring_async = [&](int c, CardBuf& b, Pf& p, float* x, const RingMoe* m, int j, cudaEvent_t done, int rows, bool own = false) {
        if (m) k_pfr_addend<<<grid_for((size_t) rows * N), 256, 0, b.st>>>(x, m->part, m->topw, m->logits, rows);
        ckc(cudaEventRecord(p.ev_go[j], b.st), "ring go");
        ckc(cudaStreamWaitEvent(p.ring_st, p.ev_go[j], 0), "ring go");
        pf_ring(p, c, x, rows, nullptr, b.ring.err, p.ring_st, own);
        if (p.rccl) p.post.push_back([&p, done] { ckc(cudaEventRecord(done, p.ring_st), "ring done"); });   // after the sum's conversion, once the group is closed
        else ckc(cudaEventRecord(done, p.ring_st), "ring done");
    };
    auto ring_async_all = [&](auto&& get_x, bool has_moe, int j, auto&& get_done, int rows, bool own = false) {
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        if (pf_[0]->ring_ce.ce_f32) {
            const unsigned seq = ++pf_[0]->seq;
            for (int c = 1; c < NCARD; ++c) pf_[c]->seq = seq;
            float* xs[NCARD];
            cudaStream_t st[NCARD];
            cudaEvent_t done[NCARD];
            const PfRing* rings[NCARD];
            int devs[NCARD];
            each([&](int c, CardBuf& b, const CardW&, Pf& p) {
                float* x = get_x(c);
                if (has_moe) k_pfr_addend<<<grid_for((size_t) rows * N), 256, 0, b.st>>>(x, p.part, p.topw, p.logits, rows);
                ckc(cudaEventRecord(p.ev_go[j], b.st), "ring go");
                ckc(cudaStreamWaitEvent(p.ring_st, p.ev_go[j], 0), "ring go");
                xs[c] = x;
                st[c] = p.ring_st;
                done[c] = get_done(c);
                rings[c] = &p.ring_ce;
                devs[c] = p.dev;
            });
            if (pf_[0]->a2a_f32 && pf_[0]->a2a_rows > 0 && rows <= pf_[0]->a2a_rows && !own) {
                const size_t slot4 = (size_t) pf_[0]->a2a_rows * (N / 4);
                const size_t set_off4 = (size_t) (seq & 1u) * NCARD * slot4;
                const int n4 = rows * (N / 4);
                const unsigned grid = (unsigned) std::max(1, std::min(pf_[0]->a2a_max_blocks, (n4 + 255) / 256));
                each([&](int c, CardBuf& b, const CardW&, Pf& p) {
                    k_pfa_allreduce_f32<<<grid, 256, 0, p.ring_st>>>(
                        reinterpret_cast<float4*>(xs[c]), n4, p.a2a_peer_box_f32_d, p.a2a_peer_flag_d,
                        p.a2a_box_f32, p.a2a_flag, p.a2a_cnt, c, seq, set_off4, slot4, b.ring.err);
                    ckc(cudaGetLastError(), "ring (small chunk f32)");
                    ckc(cudaEventRecord(done[c], p.ring_st), "ring done");
                });
                return;
            }
            pf_ring_ce_f32_all(rings, devs, xs, st, rows, seq, own, done);
            return;
        }
#endif
        each([&](int c, CardBuf& b, const CardW&, Pf& p) {
            RingMoe m;
            if (has_moe) { m.part = p.part; m.topw = p.topw; m.logits = p.logits; }
            ring_async(c, b, p, get_x(c), has_moe ? &m : nullptr, j, get_done(c), rows, own);
        });
    };
    auto ring_sync_all = [&](auto&& get_x, bool has_moe, int rows) {
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        if (pf_[0]->ring_ce.ce_f32) {
            const unsigned seq = ++pf_[0]->seq;
            for (int c = 1; c < NCARD; ++c) pf_[c]->seq = seq;
            float* xs[NCARD];
            cudaStream_t st[NCARD];
            const PfRing* rings[NCARD];
            int devs[NCARD];
            each([&](int c, CardBuf& b, const CardW&, Pf& p) {
                float* x = get_x(c);
                if (has_moe) k_pfr_addend<<<grid_for((size_t) rows * N), 256, 0, b.st>>>(x, p.part, p.topw, p.logits, rows);
                xs[c] = x;
                st[c] = b.st;
                rings[c] = &p.ring_ce;
                devs[c] = p.dev;
            });
            if (pf_[0]->a2a_f32 && pf_[0]->a2a_rows > 0 && rows <= pf_[0]->a2a_rows) {
                const size_t slot4 = (size_t) pf_[0]->a2a_rows * (N / 4);
                const size_t set_off4 = (size_t) (seq & 1u) * NCARD * slot4;
                const int n4 = rows * (N / 4);
                const unsigned grid = (unsigned) std::max(1, std::min(pf_[0]->a2a_max_blocks, (n4 + 255) / 256));
                each([&](int c, CardBuf& b, const CardW&, Pf& p) {
                    k_pfa_allreduce_f32<<<grid, 256, 0, b.st>>>(
                        reinterpret_cast<float4*>(xs[c]), n4, p.a2a_peer_box_f32_d, p.a2a_peer_flag_d,
                        p.a2a_box_f32, p.a2a_flag, p.a2a_cnt, c, seq, set_off4, slot4, b.ring.err);
                    ckc(cudaGetLastError(), "ring (small chunk f32)");
                });
                return;
            }
            pf_ring_ce_f32_all(rings, devs, xs, st, rows, seq, false, nullptr);
            return;
        }
#endif
        each([&](int c, CardBuf& b, const CardW&, Pf& p) {
            RingMoe m;
            if (has_moe) { m.part = p.part; m.topw = p.topw; m.logits = p.logits; }
            pf_ring(p, c, get_x(c), rows, has_moe ? &m : nullptr, b.ring.err, b.st);
        });
    };
    // with the overlap an attention chunk's merge (then wo and its sum) waits until the next chunk's hc read is issued,
    // its exchange crossing the links meanwhile; the layer's last chunk finishes after the layer's chunks
    auto finish_att_all = [&](int l) {
        const int j = pf_[0]->att_pend, rows = pf_[0]->att_pend_rows;
        if (j < 0) return;
        each([&](int c, CardBuf& b, const CardW& w, Pf& p) {
            p.att_pend = -1;
            pf_attn_finish(p, c, rows, j & 1, b.st, b.ring.err);
            const bool has_wo_lora = lora_ && lora_->card(c).layer(l) && lora_->card(c).layer(l)->attn_output;
            pf_dense(p, w.L[l].wo.s, N, w.nq * HD, p.att, rows, p.boak[j], N, b.st, has_wo_lora);
            if (has_wo_lora) {
                slender::kernels::lora_prefill_add_f16(p.xh, *lora_->card(c).layer(l)->attn_output, p.boak[j], rows, p.lora_h, w.nq * HD, N, p.blas, b.st);
            }
        });
        if (l < NL - 1 || mtp_)
            ring_async_all([&](int c) { return pf_[c]->boak[j]; }, false, j,
                           [&](int c) { return pf_[c]->ev_ra[j]; }, rows, hs && l >= PLE_LAYER);   // the last layer's sum: unused
    };
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    auto pf_allgather_ce_all = [&](auto&& get_buf, size_t row_bytes, int rows_c, int j, auto&& get_done) {
        auto b0 = [&](int part) { return part * rows_c / NCARD; };
        auto copy_slice = [&](int src_card, int dst_card, int part, cudaStream_t st) {
            const int a = b0(part), e = b0(part + 1);
            if (e <= a) return;
            const size_t bytes = (size_t) (e - a) * row_bytes;
            const char* src = static_cast<const char*>(get_buf(src_card)) + (size_t) a * row_bytes;
            char* dst = static_cast<char*>(get_buf(dst_card)) + (size_t) a * row_bytes;
            ckc(cudaMemcpyPeerAsync(dst, pf_[dst_card]->dev, src, pf_[src_card]->dev, bytes, st), "hcs ce peer copy");
        };
        if constexpr (NCARD == 4) {
            if (pf_[0]->hcs_pix_peer >= 0 && pf_[0]->hcs_pxb_peer >= 0) {
                each([&](int c, CardBuf&, const CardW&, Pf& p) {
                    const int own = (c + 1) % 4;
                    copy_slice(c, p.hcs_pxb_peer, own, p.ag_st);
                    ckc(cudaEventRecord(p.ev_ag_s1[j], p.ag_st), "hcs ce s1 rec");
                });
                each([&](int c, CardBuf&, const CardW&, Pf& p) {
                    const int own = (c + 1) % 4;
                    const int pxb_own = (p.hcs_pxb_peer + 1) % 4;
                    ckc(cudaStreamWaitEvent(p.ag_st, pf_[p.hcs_pxb_peer]->ev_ag_s1[j], 0), "hcs ce s1 wait");
                    copy_slice(c, p.hcs_pix_peer, own, p.ag_st);
                    copy_slice(c, p.hcs_pix_peer, pxb_own, p.ag_st);
                    ckc(cudaEventRecord(p.ev_ag_s2[j], p.ag_st), "hcs ce s2 rec");
                });
                each([&](int, CardBuf&, const CardW&, Pf& p) {
                    ckc(cudaStreamWaitEvent(p.ag_st, pf_[p.hcs_pix_peer]->ev_ag_s2[j], 0), "hcs ce s2 wait");
                    ckc(cudaEventRecord(get_done(p), p.ag_st), "hcs ce done");
                });
                return;
            }
        }
        each([&](int c, CardBuf&, const CardW&, Pf& p) {
            const int own = (c + 1) % NCARD;
            for (int d = 1; d < NCARD; ++d) {
                const int dst = (c + d) % NCARD;
                copy_slice(c, dst, own, p.ag_st);
            }
            ckc(cudaEventRecord(p.ev_ag_s1[j], p.ag_st), "hcs ce direct rec");
        });
        each([&](int c, CardBuf&, const CardW&, Pf& p) {
            for (int d = 1; d < NCARD; ++d) {
                const int src = (c + d) % NCARD;
                ckc(cudaStreamWaitEvent(p.ag_st, pf_[src]->ev_ag_s1[j], 0), "hcs ce direct wait");
            }
            ckc(cudaEventRecord(get_done(p), p.ag_st), "hcs ce done");
        });
    };
#endif
    // FNX_PF_HCSPLIT: layer l's attention half (half 0) or FFN half (1) reads its hyper-connection on this card's rows of chunk j (use(j) done) and starts the
    // swap of the resulting `mixed` rows; the half's heavy part waits for the swap (ev_ag). The sum that feeds a split read is a reduce-scatter only (ring_async's
    // `own`): the attention half's output from layer PLE_LAYER on, the FFN half's from layer PLE_LAYER on (it feeds the next layer's read, which is split from
    // PLE_LAYER + 1 on: the PLE layer's own attention half writes every row of R first)
    auto hc_phase = [&](int l, int half, int j) {
        each([&](int c, CardBuf& b, const CardW& w, Pf& p) {
            const LayerW& L = w.L[l];
            cudaStream_t s = b.st;
            const int own = (c + 1) % NCARD, r0 = hs_full ? 0 : own * C / NCARD, nr = hs_full ? C : (own + 1) * C / NCARD - r0;
            const int nq = hs_full == 2 ? 2 : 1;
            auto Q0 = [&](int q) { return hs_full == 2 ? q * (C / 2) : r0; };
            auto QN = [&](int q) { return hs_full == 2 ? (q == 0 ? C / 2 : C - C / 2) : nr; };
            __half* mh = p.hf16 ? p.mixhk[j] : nullptr;
            if (half == 0) {
                ckc(cudaStreamWaitEvent(s, p.ev_rf[j], 0), "ffn sum");
                for (int q = 0; q < nq; ++q) pf_hc_read_rows(p, p.R, p.bo_f, p.inj_f, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, p.mixed, p.inj_a, Q0(q), QN(q), s, mh);
            } else {
                ckc(cudaStreamWaitEvent(s, p.ev_ra[j], 0), "attention sum");
                for (int q = 0; q < nq; ++q) pf_hc_read_rows(p, p.R, p.bo_a, p.inj_a, L.hc_norm[1], L.hc_down[1], L.hc_up[1], L.hc_inj[1], eps, p.mixed, p.inj_f, Q0(q), QN(q), s, mh);
            }
            ckc(cudaEventRecord(p.ev_hc[j], s), "hc event");
            ckc(cudaStreamWaitEvent(p.ag_st, p.ev_hc[j], 0), "hc wait");
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
            if (p.hcs_peer_ce) return;
#endif
            const unsigned sq = ++p.hg_seq;
            const int hset = (int) (sq & 1u);
            void* peer_m[NCARD];
            void* peer_in[NCARD];
            for (int d = 0; d < NCARD; ++d) {
                peer_m[d] = p.hf16 ? (void*) p.pmixhk[j][d] : (void*) p.pmixedk[j][d];
                peer_in[d] = (void*) p.phg_in[hset][d];
            }
            pf_allgather_rows(p.hf16 ? (void*) p.mixhk[j] : (void*) p.mixed, peer_m,
                              p.hf16 ? (N * sizeof(__half)) : (N * sizeof(float)), C, c, p.hg_pieces,
                              p.hcs_peer, p.hcs_pix_peer, p.hcs_pxb_peer,
                              p.hg_in[hset], peer_in, p.hg_flags[hset], p.phg_flags[hset],
                              sq, b.ring.err, p.ag_st);
            ckc(cudaEventRecord(p.ev_ag[j], p.ag_st), "swap done");
        });
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        if (pf_[0]->hcs_peer_ce) {
            const bool hf16 = pf_[0]->hf16;
            pf_allgather_ce_all([&](int d) -> void* { return hf16 ? (void*) pf_[d]->mixhk[j] : (void*) pf_[d]->mixedk[j]; },
                                hf16 ? (N * sizeof(__half)) : (N * sizeof(float)), C, j,
                                [&](Pf& p) { return p.ev_ag[j]; });
        }
#endif
    };
    // the heavy part's start after a split read: the swapped rows are here, and xh = f16 of mixed as the read leaves it (k_f32_f16 rounds as the read's
    // k_hcb_mixinj does)
    // the pass's last read, the draft layer's source: the attention sum folded into R on this card's rows, then the rows of R swapped (the draft layer reads all)
    auto draft_r_phase = [&](int l, int j) {
        each([&](int c, CardBuf& b, const CardW& w, Pf& p) {
            const LayerW& L = w.L[l];
            cudaStream_t s = b.st;
            const int own = (c + 1) % NCARD, r0 = hs_full ? 0 : own * C / NCARD, nr = hs_full ? C : (own + 1) * C / NCARD - r0;
            const int nq = hs_full == 2 ? 2 : 1;
            auto Q0 = [&](int q) { return hs_full == 2 ? q * (C / 2) : r0; };
            auto QN = [&](int q) { return hs_full == 2 ? (q == 0 ? C / 2 : C - C / 2) : nr; };
            ckc(cudaStreamWaitEvent(s, p.ev_ra[j], 0), "attention sum");
            for (int q = 0; q < nq; ++q) pf_hc_read_rows(p, p.R, p.bo_a, p.inj_a, L.hc_norm[1], L.hc_down[1], L.hc_up[1], L.hc_inj[1], eps, p.mixed, p.inj_f, Q0(q), QN(q), s);
            ckc(cudaEventRecord(p.ev_hc[j], s), "hc event");
            ckc(cudaStreamWaitEvent(p.ag_st, p.ev_hc[j], 0), "hc wait");
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
            if (p.hcs_peer_ce) return;
#endif
            const unsigned sq = ++p.rg_seq;
            const int rset = (int) (sq & 1u);
            void* peer_r[NCARD];
            void* peer_in[NCARD];
            unsigned* peer_fl[NCARD];
            for (int d = 0; d < NCARD; ++d) {
                peer_r[d] = (void*) p.pRk[j][d];
                peer_in[d] = (void*) p.prg_in[rset][d];
                peer_fl[d] = p.prg_flags[d] + (size_t) rset * NCARD * 8;
            }
            pf_allgather_rows(p.R, peer_r, D * sizeof(float), C, c, p.hg_pieces,
                              p.hcs_peer, p.hcs_pix_peer, p.hcs_pxb_peer,
                              p.rg_in[rset], peer_in, p.rg_flags + (size_t) rset * NCARD * 8, peer_fl,
                              sq, b.ring.err, p.ag_st);
            ckc(cudaEventRecord(p.ev_rg[j], p.ag_st), "swap done");
        });
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        if (pf_[0]->hcs_peer_ce) {
            pf_allgather_ce_all([&](int d) -> void* { return (void*) pf_[d]->Rk[j]; },
                                D * sizeof(float), C, j,
                                [&](Pf& p) { return p.ev_rg[j]; });
        }
#endif
    };
    auto swap_join = [&](CardBuf& b, Pf& p, int j) {
        ckc(cudaStreamWaitEvent(b.st, p.ev_ag[j], 0), "swap join");
        if (p.hf16) {   // every row from the f16 values (own rows too: both cards must hold the same numbers)
            k_f16_f32<<<grid_for((size_t) C * N), 256, 0, b.st>>>(p.mixhk[j], C, N, p.mixed, N);
            ckc(cudaMemcpyAsync(p.xh, p.mixhk[j], (size_t) C * N * sizeof(__half), cudaMemcpyDeviceToDevice, b.st), "mixh");
        } else k_f32_f16<<<grid_for((size_t) C * N), 256, 0, b.st>>>(p.mixed, (size_t) C * N, p.xh);
    };
    for (int l = 0; l < NL; ++l) {
        if (staging && l + 1 < NL - 1) stage_in(l + 1);   // the last layer runs no experts
#if FNX_DF2
        // DFlash2: layer l - 1's completed output (its FFN half's sum folded into R as the next read would) is the tap of the rows of the last kRing positions of
        // this read. Before this layer's reads fold the sum into R; in the split read (HCSPLIT) a card holds the sums of its own rows only and taps those
        if (df2_ && !df2_->block_input_tap() && l > 0 && df2_slot_[(size_t) (l - 1)] >= 0) {
            const int slot = df2_slot_[(size_t) (l - 1)];
            for (int j2 = 0; j2 < nk; ++j2) {
                use(j2);
                const int lo = std::max(0, df2_seg_end_ - df2::kRing - pos0[(size_t) j2]);
                if (lo >= C) continue;
                const bool own_rows = hs && l - 1 >= PLE_LAYER;
                each([&](int c, CardBuf& b, const CardW&, Pf& p) {
                    int a = lo, z = C;
                    if (own_rows) {
                        const int own = (c + 1) % NCARD, r0 = hs_full ? 0 : own * C / NCARD, nr = hs_full ? C : (own + 1) * C / NCARD - r0;
                        a = std::max(a, r0), z = std::min(z, r0 + nr);
                    } else if (c != 0) {
                        return;   // every card holds all the sums: the first taps
                    }
                    if (a >= z) return;
                    if (p.overlap) ckc(cudaStreamWaitEvent(b.st, p.ev_rf[j2], 0), "ffn sum");
                    df2_prompt_tap(slot, pos0[(size_t) j2] + a, a, z - a, b, p.R, p.bo_f, p.inj_f);
                });
            }
        }
#endif
        for (int j = 0; j < nk; ++j) {
            use(j);
            // ---- attention half: the last layer's FFN sum (pending in bo_f) first
            const bool pending = l > 0;
            const bool sa = hs && l > PLE_LAYER;   // this half's read is split (the PLE layer's own attention half is not: it writes every row of R)
            if (sa && j == 0)
                for (int j2 = 0; j2 < nk; ++j2) use(j2), hc_phase(l, 0, j2);
            if (sa) use(j);
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
            if (use_ple_p2p && !sa && l == PLE_LAYER) {
                // Record when region/p.ple_emb is free on every card (after prev chunk's rec_set), overlap hc_write with single-uplink H2D + 2-step P2P PLE broadcast!
                each([&](int c, CardBuf& b, const CardW&, Pf& p) {
                    if (pending && p.overlap) ckc(cudaStreamWaitEvent(b.st, p.ev_rf[j], 0), "ffn sum");
                    ple_p2p::prefill_record_boak_free(this, b, c, j);
                });
                float* dst_ptrs[NCARD];
                for (int c = 0; c < NCARD; ++c) dst_ptrs[c] = pf_[(size_t) c]->ple_emb;
                ple_p2p::prefill_launch_ple_bcast(this, cb_, dst_ptrs, pf_ple_[set], C, j);
            }
#endif
            each([&](int c, CardBuf& b, const CardW& w, Pf& p) {
                const LayerW& L = w.L[l];
                cudaStream_t s = b.st;
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
                if (use_emb_p2p && l == 0) {
                    ple_p2p::prefill_wait_emb_ready(this, b, c, j);
                    k_pf_streams<<<grid_for((size_t) C * D), 256, 0, s>>>(p.bofk[j], p.R, C);
                }
#endif
                if (sa) swap_join(b, p, j);
                else if (pending && p.overlap
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
                         && !(use_ple_p2p && l == PLE_LAYER)
#endif
                ) ckc(cudaStreamWaitEvent(s, p.ev_rf[j], 0), "ffn sum");
                bool apply = pending;
                if (!sa && l == PLE_LAYER) {
                    hc_write(p.R, p.bo_f, p.inj_f, C, s);
                    apply = false;
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
                    if (use_ple_p2p) {
                        // Single-uplink H2D + 2-step PLX P2P tree broadcast into p.ple_emb (overlapped with hc_write above!).
                        ple_p2p::prefill_wait_ple_ready(this, b, c, j);
                    } else
#endif
                    {
                        ckc(cudaMemcpyAsync(p.ple_emb, pf_ple_[set], (size_t) C * N * 4, cudaMemcpyHostToDevice, s), "ple");
                    }
                    const bool ple_lora = lora_ && (lora_->card(c).ple_key || lora_->card(c).ple_value);
#if !FNX_HIP
                    if (pf_imma_can_run(p, w.ple_key.s, w.ple_key.n_in) && pf_imma_can_run(p, w.ple_value.s, w.ple_value.n_in) &&
                        w.ple_key.n_in == w.ple_value.n_in &&
                        pf_imma::act_2pass_bytes(C, w.ple_key.n_in, false) <= PF_WH * sizeof(__half)) {
                        if (ple_lora) k_f32_f16<<<grid_for((size_t) C * w.ple_key.n_in), 256, 0, s>>>(p.ple_emb, (size_t) C * w.ple_key.n_in, p.xh);
                        const pf_imma::Act2Pass ple_act = pf_imma::act_2pass_view(p.wh, C, w.ple_key.n_in, false);
                        pf_imma::launch_quant_2pass<0, false>(p.ple_emb, ple_act, C, w.ple_key.n_in, s);
                        pf_dense_imma_act(w.ple_key.s, w.ple_key.n_out, w.ple_key.n_in, ple_act, C, p.ple_key, w.ple_key.n_out, s);
                        if (lora_ && lora_->card(c).ple_key)
                            slender::kernels::lora_prefill_add_f16(p.xh, *lora_->card(c).ple_key, p.ple_key, C, p.lora_h, w.ple_key.n_in, w.ple_key.n_out, p.blas, s);
                        pf_dense_imma_act(w.ple_value.s, w.ple_value.n_out, w.ple_value.n_in, ple_act, C, p.ple_val, w.ple_value.n_out, s);
                        if (lora_ && lora_->card(c).ple_value)
                            slender::kernels::lora_prefill_add_f16(p.xh, *lora_->card(c).ple_value, p.ple_val, C, p.lora_h, w.ple_value.n_in, w.ple_value.n_out, p.blas, s);
                    } else
#endif
                    {
                        pf_dense(p, w.ple_key.s, w.ple_key.n_out, w.ple_key.n_in, p.ple_emb, C, p.ple_key, w.ple_key.n_out, s, ple_lora);
                        if (lora_ && lora_->card(c).ple_key)
                            slender::kernels::lora_prefill_add_f16(p.xh, *lora_->card(c).ple_key, p.ple_key, C, p.lora_h, w.ple_key.n_in, w.ple_key.n_out, p.blas, s);
                        pf_dense(p, w.ple_value.s, w.ple_value.n_out, w.ple_value.n_in, p.ple_emb, C, p.ple_val, w.ple_value.n_out, s, ple_lora);
                        if (lora_ && lora_->card(c).ple_value)
                            slender::kernels::lora_prefill_add_f16(p.xh, *lora_->card(c).ple_value, p.ple_val, C, p.lora_h, w.ple_value.n_in, w.ple_value.n_out, p.blas, s);
                    }
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
                    if (ple_p2p::post_batch_on(cb_, pf_peer_)) {
                        ple_p2p::ple_postops_batch(p.R, p.ple_key, p.ple_val, w.ple_norm_key, w.ple_norm_query,
                                                   w.ple_norm_conv, w.ple_conv, b.ple_hist, C, eps, s, p.ple_tmp);
                    } else
#endif
                    // per group (the conv history runs row by row); ple_tmp holds a group's gated and normed rows
                    for (int g = 0; g < ng; ++g) {
                        const int r0 = g * MAXT, Tg = std::min(MAXT, C - r0);
                        ple_post(p.R + (size_t) r0 * D, p.ple_key + (size_t) r0 * D, p.ple_val + (size_t) r0 * N, w.ple_norm_key,
                                 w.ple_norm_query, w.ple_norm_conv, w.ple_conv, b.ple_hist, b.ple_hsnap, Tg, eps, s, p.ple_tmp);
                    }
                }
                if (!sa)
                    pf_hc_read(p, p.R, apply ? p.bo_f : nullptr, p.inj_f, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, p.mixed,
                               p.inj_a, C, s);
#if FNX_DF2
                if (c == 0 && df2_ && df2_->block_input_tap() && df2_slot_[(size_t) l] >= 0) {
                    const int lo = std::max(0, df2_seg_end_ - df2::kRing - pos0[(size_t) j]);
                    if (lo < C) df2_prompt_tap(df2_slot_[(size_t) l], pos0[(size_t) j] + lo, lo, C - lo, b, p.mixed, nullptr, nullptr);
                }
#endif
                const slender::core::LoraLayer* ll = lora_ ? lora_->card(c).layer(l) : nullptr;
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
                if (use_ple_p2p && !sa && l == PLE_LAYER) {
                    // Downstream P2P reads of p.ple_emb must finish before rec_set/attn_set overwrites region (under pf_compact)!
                    ple_p2p::prefill_wait_ple_src_done(this, b, c, j);
                }
#endif
                if (!is_attn(l)) {
                    const int nv = w.nv(), ch = w.conv_ch(), rs_qkvz = ch + nv * HS;
#if !FNX_HIP
                    if (pf_imma_can_run(p, L.qkvz.s, N))
                        pf_dense(p, L.qkvz.s, rs_qkvz, N, p.mixed, C, p.qkvz, rs_qkvz, s, false);   // exact FP32 mixed (p.xh already has f16 for LoRA)
                    else
#endif
                        pf_dense_xh(p, L.qkvz.s, rs_qkvz, N, C, p.qkvz, rs_qkvz, s);   // xh: the hc read's f16 of mixed
                    if (ll && ll->attn_qkv)
                        slender::kernels::lora_prefill_add_f16(p.xh, *ll->attn_qkv, p.qkvz, C, p.lora_h, N, rs_qkvz, p.blas, s);
                    if (ll && ll->attn_gate)
                        slender::kernels::lora_prefill_add_f16(p.xh, *ll->attn_gate, p.qkvz + ch, C, p.lora_h, N, rs_qkvz, p.blas, s);
                    pf_sgemm(p, L.ab, 2 * nv, N, p.mixed, C, p.ab, 2 * nv);
                    if (ll && ll->ssm_alpha)
                        slender::kernels::lora_prefill_add_f16(p.xh, *ll->ssm_alpha, p.ab, C, p.lora_h, N, 2 * nv, p.blas, s);
                    if (ll && ll->ssm_beta)
                        slender::kernels::lora_prefill_add_f16(p.xh, *ll->ssm_beta, p.ab + nv, C, p.lora_h, N, 2 * nv, p.blas, s);
                    gdn_prompt(p.qkvz, p.ab, b.chist[l], L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.S[l], p.ctl, ng, w.nk, nv, w.vmap, C, eps,
                               p.gdn_xc, p.gdn_sq, p.y32, p.gdn_ch, s);
                    pf_dense(p, L.ssm_out.s, N, nv * HS, p.y32, C, p.bo_a, N, s, ll && ll->ssm_out);
                    if (ll && ll->ssm_out)
                        slender::kernels::lora_prefill_add_f16(p.xh, *ll->ssm_out, p.bo_a, C, p.lora_h, nv * HS, N, p.blas, s);
                }
            });
            if (is_attn(l)) {
                finish_att_all(l);   // the previous chunk's, before qg is this chunk's
                each([&](int c, CardBuf& b, const CardW& w, Pf& p) {
                    const LayerW& L = w.L[l];
                    cudaStream_t s = b.st;
                    const slender::core::LoraLayer* ll = lora_ ? lora_->card(c).layer(l) : nullptr;
                    // mixed to f16 again (finish_att's wo used xh), then k and v from that
                    const int nq_run = b.pg.hshard == 1 ? w.nq : (b.pg.hshard == 2 ? (NQH / NKVH) : NQH);
                    const int nkv_run = (qsa_kv_hshard() || qsa_pix2d()) ? w.nkv : NKVH;
                    const bool att_lora = ll && (ll->attn_q || ll->attn_k || ll->attn_v || ll->idx_q || ll->idx_k);
#if !FNX_HIP
                    if (pf_imma_can_run(p, L.wq.s, N) && pf_imma_can_run(p, L.wk.s, N) && pf_imma_can_run(p, L.wv.s, N) &&
                        pf_imma::act_2pass_bytes(C, N, false) <= PF_WH * sizeof(__half)) {
                        if (att_lora) k_f32_f16<<<grid_for((size_t) C * N), 256, 0, s>>>(p.mixed, (size_t) C * N, p.xh);
                        const pf_imma::Act2Pass mix_act = pf_imma::act_2pass_view(p.wh, C, N, false);
                        pf_imma::launch_quant_2pass<0, false>(p.mixed, mix_act, C, N, s);
                        pf_dense_imma_act(L.wq.s, nq_run * 2 * HD, N, mix_act, C, p.qg, nq_run * 2 * HD, s);
                        if (ll && ll->attn_q)
                            slender::kernels::lora_prefill_add_f16(p.xh, *ll->attn_q, p.qg, C, p.lora_h, N, nq_run * 2 * HD, p.blas, s);
                        pf_dense_imma_act(L.wk.s, nkv_run * HD, N, mix_act, C, p.k, nkv_run * HD, s);
                        if (ll && ll->attn_k)
                            slender::kernels::lora_prefill_add_f16(p.xh, *ll->attn_k, p.k, C, p.lora_h, N, nkv_run * HD, p.blas, s);
                        pf_dense_imma_act(L.wv.s, nkv_run * HD, N, mix_act, C, p.v, nkv_run * HD, s);
                        if (ll && ll->attn_v)
                            slender::kernels::lora_prefill_add_f16(p.xh, *ll->attn_v, p.v, C, p.lora_h, N, nkv_run * HD, p.blas, s);
                    } else
#endif
                    {
                        pf_dense(p, L.wq.s, nq_run * 2 * HD, N, p.mixed, C, p.qg, nq_run * 2 * HD, s, att_lora);
                        if (ll && ll->attn_q)
                            slender::kernels::lora_prefill_add_f16(p.xh, *ll->attn_q, p.qg, C, p.lora_h, N, nq_run * 2 * HD, p.blas, s);
                        pf_dense_xh(p, L.wk.s, nkv_run * HD, N, C, p.k, nkv_run * HD, s);
                        if (ll && ll->attn_k)
                            slender::kernels::lora_prefill_add_f16(p.xh, *ll->attn_k, p.k, C, p.lora_h, N, nkv_run * HD, p.blas, s);
                        pf_dense_xh(p, L.wv.s, nkv_run * HD, N, C, p.v, nkv_run * HD, s);
                        if (ll && ll->attn_v)
                            slender::kernels::lora_prefill_add_f16(p.xh, *ll->attn_v, p.v, C, p.lora_h, N, nkv_run * HD, p.blas, s);
                    }
                    attn_prep(p.qg, p.k, L.q_norm, L.k_norm, nq_run, nkv_run, p.ctl, C, eps, rope_of(b.mrope), s);
                    if (qsa_kv_hshard()) kv_append_1kv(p.k, p.v, b.kc[l], b.vc[l], b.pg, C, p.ctl, s);
                    else if (qsa_pix2d()) kv_append_pix2d(p.k, p.v, b.kc[l], b.vc[l], b.pg, b.att_ring.card, C, p.ctl, s);
                    else kv_append(p.k, p.v, b.kc[l], b.vc[l], b.pg, b.att_ring.card, C, p.ctl, s);
                    // the indexer: exact FP32 default (lossless BF16 weight widen + FP32 SGEMM); opt-in 1-pass BF16 via FNX_PF_BF16_1PASS=1
#if !FNX_HIP && FNX_ARCH >= 80
                    static const bool idx_bf16_1pass = env_int("FNX_PF_BF16_1PASS", 0) != 0;
                    if (idx_bf16_1pass) {
                        uint16_t* xbf = reinterpret_cast<uint16_t*>(p.xh) + (size_t) pf_c_ * N;
                        k_f32_bf16<<<grid_for((size_t) C * N), 256, 0, s>>>(p.mixed, (size_t) C * N, xbf);
                        pf_gemm_bf16(p, L.idx_wq, 512, N, xbf, C, p.yidx, qsa_rows());
                        pf_gemm_bf16(p, L.idx_wk, 128, N, xbf, C, p.yidx + 512, qsa_rows());
                    } else
#endif
                    {
                        k_bf16_f32<<<grid_for((size_t) 512 * N), 256, 0, s>>>(L.idx_wq, (size_t) 512 * N, p.widx);
                        k_bf16_f32<<<grid_for((size_t) 128 * N), 256, 0, s>>>(L.idx_wk, (size_t) 128 * N, p.widx + (size_t) 512 * N);
                        pf_sgemm(p, p.widx, qsa_rows(), N, p.mixed, C, p.yidx, qsa_rows());
                    }
                    if (ll && ll->idx_q)
                        slender::kernels::lora_prefill_add_f16(p.xh, *ll->idx_q, p.yidx, C, p.lora_h, N, qsa_rows(), p.blas, s);
                    if (ll && ll->idx_k)
                        slender::kernels::lora_prefill_add_f16(p.xh, *ll->idx_k, p.yidx + 512, C, p.lora_h, N, qsa_rows(), p.blas, s);
                    qsa_index(p.yidx, L.idx_qn, L.idx_kn, b.qsa_ring[l], b.qsa_pooled[l], b.pg, p.qidx, p.ctl, C, eps, rope_of(b.mrope), s);
                    // QSA block selection: Pillar 09 0-ULP 1-pass + sequence-sharded C/NCARD + 1 KB/tok uint16_t P2P AllGather!
                    bool did_1pass = false;
#if !FNX_HIP && FNX_ARCH >= 80
                    static const bool qsa_1pass_on = env_int("FNX_QSA_1PASS", 1) != 0;
                    static const bool qsa_shard_on = env_int("FNX_QSA_SHARD", 1) != 0;
                    if (!p.attn_dec && qsa_1pass_on && p.qsa_sel_blks[0]) {
                        const int pos0_h = pos0[(size_t) j];
                        const int n_blk = (pos0_h + C) / 4;
                        const size_t scores_bytes = (size_t) std::max(attn_rows(), p.qsa_pf_rows) * (size_t) (max_ctx_ / 4) * sizeof(float);
                        const size_t min_need = (size_t) n_blk * 260u + (size_t) ((n_blk + 3) & ~3) * 32u * sizeof(float) + 65536u;
                        if (n_blk <= 512) {
                            ckc(cudaMemsetAsync(p.ncells, 0xFF, (size_t) C * sizeof(int), s), "qsa dense ncells");
                            did_1pass = true;
                        } else if (scores_bytes >= min_need) {
                            if (n_blk <= 65535 && C >= NCARD && qsa_shard_on) {
                                const int own = (c + 1) % NCARD;
                                const int t0 = own * C / NCARD, t1 = (own + 1) * C / NCARD;
                                const unsigned qseq = ++p.qsa_sel_seq;
                                const int qset = (int) (qseq & 1u);
                                qsa_select_1pass_split(p.qidx, b.qsa_pooled[l], b.pg, p.scores, scores_bytes,
                                                       p.qsa_sel_blks[qset], nullptr, nullptr, p.ctl, pos0_h, t0, t1 - t0, C, c, s);
                                void* peer_b[NCARD];
                                void* peer_in[NCARD];
                                for (int d = 0; d < NCARD; ++d) {
                                    peer_b[d] = (void*) p.qsa_sel_peer[qset][d];
                                    peer_in[d] = (void*) p.qsa_sel_phin[qset][d];
                                }
                                pf_allgather_rows(p.qsa_sel_blks[qset], peer_b, 512 * sizeof(uint16_t), C, c, 1,
                                                  p.qsa_sel_peer_on, p.qsa_sel_pix_peer, p.qsa_sel_pxb_peer,
                                                  p.qsa_sel_hin[qset], peer_in, p.qsa_sel_flags[qset], p.qsa_sel_pflags[qset],
                                                  qseq, b.ring.err, s);
                                qsa_expand_blks_split(p.qsa_sel_blks[qset], p.cells, p.ncells, p.ctl, C, c, b.pg.hshard, s);
                            } else {
                                qsa_select_1pass_split(p.qidx, b.qsa_pooled[l], b.pg, p.scores, scores_bytes,
                                                       nullptr, p.cells, p.ncells, p.ctl, pos0_h, 0, C, C, c, s);
                            }
                            did_1pass = true;
                        }
                    }
#endif
                    if (!did_1pass) {
                        // groups of rows (each with the position and tag of its first MAXT group) for QSA's block selection:
                        // qsa_pf_rows (FNX_PF_QSA_ROWS), or attn_rows() when the decode attention takes the groups too
                        const int AR = p.attn_dec ? attn_rows() : p.qsa_pf_rows;
                        for (int g = 0; g * AR < C; ++g) {
                            const int r0 = g * AR, Tg = std::min(AR, C - r0);
                            const int* gctl = p.ctl + 2 + 2 * (r0 / MAXT);
                            qsa_select(p.qidx + (size_t) r0 * 512, b.qsa_pooled[l], b.pg, p.scores, p.cells + (size_t) r0 * qsa_maxsel(),
                                       p.ncells + r0, max_ctx_ / 4, gctl, Tg, b.att_ring.card, s);
                            if (!p.attn_dec) continue;
                            if (qsa_kv_hshard())
                                attn_1kv(p.qg + (size_t) r0 * nq_run * 2 * HD, b.kc[l], b.vc[l], b.pg, p.att + (size_t) r0 * w.nq * HD,
                                         gctl, Tg, b.att_part, s, p.cells + (size_t) r0 * qsa_maxsel(), p.ncells + r0);
                            else if (qsa_pix2d())
                                attn_pix2d(p.qg + (size_t) r0 * nq_run * 2 * HD, b.kc[l], b.vc[l], b.pg, p.att + (size_t) r0 * w.nq * HD,
                                           b.att_ring, (const unsigned*) (gctl + 1), 128 + l, gctl, Tg, b.att_part, s,
                                           p.cells + (size_t) r0 * qsa_maxsel(), p.ncells + r0);
                            else
                                attn(p.qg + (size_t) r0 * nq_run * 2 * HD, b.kc[l], b.vc[l], b.pg, p.att + (size_t) r0 * w.nq * HD, b.att_ring,
                                     (const unsigned*) (gctl + 1), 128 + l, gctl, Tg, b.att_part, s, p.cells + (size_t) r0 * qsa_maxsel(),
                                     p.ncells + r0);
                        }
                    }
                    if (!p.attn_dec && p.overlap && b.pg.hshard != 1) {
                        pf_attn_start(p, b, b.kc[l], b.vc[l], c, C, j & 1, s);   // merged by finish_att_all
                        p.att_pend = j, p.att_pend_rows = C;
                    } else {
                        if (!p.attn_dec) {
                            if (qsa_kv_hshard()) attn_prompt_local_1kv(p.qg, b.kc[l], b.vc[l], b.pg, p.ctl, p.cells, p.ncells, 0, C, p.att, s);
                            else if (b.pg.hshard == 1) attn_prompt_local(p.qg, b.kc[l], b.vc[l], b.pg, p.ctl, p.cells, p.ncells, c, C, 0, C, p.att, s);
                            else pf_attention(p, b, b.kc[l], b.vc[l], c, C, s);
                        }
                        pf_dense(p, L.wo.s, N, w.nq * HD, p.att, C, p.bo_a, N, s, ll && ll->attn_output);
                        if (ll && ll->attn_output)
                            slender::kernels::lora_prefill_add_f16(p.xh, *ll->attn_output, p.bo_a, C, p.lora_h, w.nq * HD, N, p.blas, s);
                    }
                });
            }
            if (l == NL - 1 && !mtp_) continue;   // the last layer's FFN half changes no state
            if (pf_[0]->ring_sm) {
                each([&](int, CardBuf& b, const CardW&, Pf& p) {
                    ring_sum(p.ring, p.bo_a, C, (const unsigned*) (p.ctl + 1), 2 * l, b.st);
                });
            } else if (pf_[0]->overlap) {
                if (!is_attn(l) || pf_[0]->attn_dec || cb_[0]->pg.hshard == 1)
                    ring_async_all([&](int c) { return pf_[c]->bo_a; }, false, j,
                                   [&](int c) { return pf_[c]->ev_ra[j]; }, C, hs && l >= PLE_LAYER);   // else finish_att_all's
            } else {
                ring_sync_all([&](int c) { return pf_[c]->bo_a; }, false, C);
            }
        }
        if (is_attn(l)) finish_att_all(l);   // the last chunk
        if (l == NL - 1 && !mtp_) continue;
        for (int j = 0; j < nk; ++j) {
            use(j);
            each([&](int, CardBuf& b, const CardW&, Pf& p) {
                if (p.overlap) ckc(cudaStreamWaitEvent(b.st, p.ev_ra[j], 0), "attention sum");
            });
            const bool sf = hs && l >= PLE_LAYER;   // this half's read is split
            if (sf && j == 0) {
                for (int j2 = 0; j2 < nk; ++j2) {
                    use(j2);
                    if (l == NL - 1) draft_r_phase(l, j2);
                    else hc_phase(l, 1, j2);
                }
                use(j);
            }
            if (l == NL - 1 && sf) continue;   // read and swap issued above
            if (l == NL - 1) {
                // the draft layer's source: R with the last attention write folded in, as a window's FFN-half read leaves it
                each([&](int, CardBuf& b, const CardW& w, Pf& p) {
                    const LayerW& L = w.L[l];
                    pf_hc_read(p, p.R, p.bo_a, p.inj_a, L.hc_norm[1], L.hc_down[1], L.hc_up[1], L.hc_inj[1], eps, p.mixed, p.inj_f, C, b.st);
                });
                continue;
            }
            // ---- FFN half
            const bool sharded_rtr = (m_.cards[0].L[l].router_nr > 0);
            bool fused_moe_ran[NCARD] = {};
            each([&](int c, CardBuf& b, const CardW& w, Pf& p) {
                const LayerW& L = w.L[l];
                cudaStream_t s = b.st;
                if (sf) swap_join(b, p, j);
                else pf_hc_read(p, p.R, p.bo_a, p.inj_a, L.hc_norm[1], L.hc_down[1], L.hc_up[1], L.hc_inj[1], eps, p.mixed, p.inj_f, C, s);
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
                if (use_emb_p2p && l == 0) {
                    // p.bofk[j] source copies must finish before Layer 0 FFN writes bo_f.
                    ple_p2p::prefill_wait_emb_src_done(this, b, c, j);
                }
#endif
                if (p.moe_q8) quantize_q8_1(p.mixed, p.xq, N, C, s);   // else xh holds the hc read's f16 of mixed
                if (L.router_bf16) {
#if !FNX_HIP && FNX_ARCH >= 80
                    static const bool rtr_bf16_1pass = env_int("FNX_PF_BF16_1PASS", 0) != 0;
                    if (rtr_bf16_1pass) {
                        uint16_t* xbf = reinterpret_cast<uint16_t*>(p.xh) + (size_t) pf_c_ * N;
                        k_f32_bf16<<<grid_for((size_t) C * N), 256, 0, s>>>(p.mixed, (size_t) C * N, xbf);
                        pf_gemm_bf16(p, L.router_bf16, NEXP + 1, N, xbf, C, p.logits, NEXP + 1);
                    } else
#endif
                    {
                        k_bf16_f32<<<grid_for((size_t) (NEXP + 1) * N), 256, 0, s>>>(L.router_bf16, (size_t) (NEXP + 1) * N, p.widx);
                        pf_sgemm(p, p.widx, NEXP + 1, N, p.mixed, C, p.logits, NEXP + 1);
                    }
                } else if (sharded_rtr) {
                    const int nr = L.router_nr;
                    pf_sgemm(p, L.router, nr, N, p.mixed, C, p.rtr_all + (size_t) c * C * nr, nr);
                    pf_sgemm(p, L.router + (size_t) nr * N, 1, N, p.mixed, C, p.logits + NEXP, NEXP + 1);
                    ckc(cudaEventRecord(p.rtr_ev, s), "rtr_ev rec");
                } else {
                    pf_sgemm(p, L.router, NEXP + 1, N, p.mixed, C, p.logits, NEXP + 1);
                }
            });
            each([&](int c, CardBuf& b, const CardW& w, Pf& p) {
                const LayerW& L = w.L[l];
                const slender::core::LoraLayer* ll = lora_ ? lora_->card(c).layer(l) : nullptr;
                cudaStream_t s = b.st;
                const int P = C * TOPK, ffs = w.ff1 - w.ff0;
                if (sharded_rtr) {
                    const int nr = L.router_nr;
                    const size_t chunk_b = (size_t) C * nr * sizeof(float);
                    for (int src = 0; src < NCARD; ++src) {
                        if (src == c) continue;
                        ckc(cudaStreamWaitEvent(s, pf_[src]->rtr_ev, 0), "rtr_ev wait");
                        const float* src_p = pf_[src]->rtr_all + (size_t) src * C * nr;
                        float* dst_p = p.rtr_all + (size_t) src * C * nr;
#if !FNX_HIP
                        if (pf_peer_) ckc(cudaMemcpyPeerAsync(dst_p, p.dev, src_p, pf_[src]->dev, chunk_b, s), "rtr peer");
                        else ckc(cudaMemcpyAsync(dst_p, src_p, chunk_b, cudaMemcpyDeviceToDevice, s), "rtr d2d");
#else
                        ckc(cudaMemcpyAsync(dst_p, src_p, chunk_b, cudaMemcpyDeviceToDevice, s), "rtr d2d");
#endif
                    }
                    k_pf_rtr_gather<<<grid_for((size_t) C * NEXP), 256, 0, s>>>(p.rtr_all, p.logits, C, nr);
                }
                DW gu_e = L.gu_e, down_e = L.down_e;
                if (staging) {
                    gu_e.ep = p.ep_gu + (size_t) l * NEXP, down_e.ep = p.ep_dn + (size_t) l * NEXP;
                    if (j == 0) ckc(cudaStreamWaitEvent(s, p.ev_ready[l & 1], 0), "stage in");
                }
                if (ll && ll->router)
                    slender::kernels::lora_prefill_add_f16(p.xh, *ll->router, p.logits, C, p.lora_h, N, NEXP + 1, p.blas, s);
                if (ll && ll->shexp_gate_inp)
                    slender::kernels::lora_prefill_add_f16(p.xh, *ll->shexp_gate_inp, p.logits + NEXP, C, p.lora_h, N, NEXP + 1, p.blas, s);
                k_pf_top10<<<(C + 7) / 8, 256, 0, s>>>(p.logits, C, p.topi, p.topw);
                if (m_.exl3_pack) {
                    if (b.route_cnt) route_count(p.topi, P, b.route_cnt + (size_t) (NL + l) * NEXP, s);
                    const size_t h16_bytes = (size_t) pf_c_ * TOPK * (size_t) ffs * sizeof(uint16_t);
                    const size_t gu_bytes  = (size_t) pf_c_ * TOPK * 2u * (size_t) ffs * sizeof(float);
                    m_.exl3_pack->run_prefill(c, l, C, reinterpret_cast<const uint16_t*>(p.xh), p.topi,
                                              p.h16, h16_bytes, p.gu, gu_bytes, p.part, s);
                } else {
#if !FNX_HIP
                    const bool has_ffn_lora = ll && (ll->moe.gate || ll->moe.up || ll->moe.down || ll->shexp.gate || ll->shexp.up || ll->shexp.down);
                    const bool gu_imma = moe_imma_type_ok(gu_e.type);
                    const bool dn_imma = moe_imma_type_ok(down_e.type);
                    const bool use_hmma_fused = !gu_imma && (gu_e.type == T_IQ3_S || gu_e.type == T_IQ3_XXS || gu_e.type == T_IQ2_S);
                    const bool use_fused_moe = p.imma_moe && !p.moe_q8 && !has_ffn_lora && (gu_imma || use_hmma_fused) &&
                                               pf_imma_q8s_ok(L.sh_gu.s, N) && pf_imma_q8s_ok(L.sh_down.s, ffs) &&
                                               (pf_imma::act_2pass_bytes(C, N, true) <= PF_WH * sizeof(__half));
                    if (use_fused_moe) {
                        fused_moe_ran[c] = true;
                        // Quantize p.mixed ONCE into p.wh (shared read-only by routed GU on b.st AND shared GU on b.st2!)
                        const pf_imma::Act2Pass mix_act = pf_imma::act_2pass_view(p.wh, C, N, true);
                        pf_imma::launch_quant_2pass<0, true>(p.mixed, mix_act, C, N, s);
                        ckc(cudaEventRecord(p.ev_sh_go, s), "sh go");

                        // Shared expert on b.st2 concurrently with routed MoE: writes sigmoid(sh_logit)*sh_down directly to bo_f!
                        ckc(cudaStreamWaitEvent(b.st2, p.ev_sh_go, 0), "sh wait");
                        pf_dense_imma_act(L.sh_gu.s, 2 * ffs, N, mix_act, C, p.shg, 2 * ffs, b.st2);
                        const pf_imma::Act2Pass sh_act = pf_imma::act_2pass_view(p.sh_act, C, ffs, false);
                        pf_imma::launch_quant_2pass<2, false>(p.shg, sh_act, C, ffs, b.st2);
                        pf_dense_imma_act(L.sh_down.s, N, ffs, sh_act, C, p.bo_f, N, b.st2, p.logits, NEXP + 1, NEXP);
                        ckc(cudaEventRecord(p.ev_sh_done, b.st2), "sh done");

                        // Routed MoE routing + fused GU+SwiGLU on b.st (concurrent with shared expert on b.st2)
                        ckc(cudaMemsetAsync(p.cnt, 0, NEXP * 4, s), "cnt");
                        k_pf_count<<<(P + 255) / 256, 256, 0, s>>>(p.topi, P, p.cnt);
                        if (b.route_cnt) route_count(p.topi, P, b.route_cnt + (size_t) (NL + l) * NEXP, s);
                        k_pf_jobbase<<<1, NEXP, 0, s>>>(p.cnt, p.jbase, p.njobs);
                        k_pf_fill<<<NEXP, PF_FILL_THREADS, 0, s>>>(p.topi, P, p.cnt, p.jbase, p.jobs_gu, p.jobs_dn);
                        if (gu_imma) {
                            moe_gate_up_swiglu_imma(gu_e, L.gu_e_stride, p.jobs_gu, p.njobs, pf_jobs_,
                                                    mix_act.a_hi, mix_act.a_lo, mix_act.a_d, mix_act.a_s,
                                                    p.h_f32, s);
                            if (dn_imma) {
                                const pf_imma::Act2Pass h_act = pf_imma::act_2pass_view(p.h_act, P, ffs, true);
                                pf_imma::launch_quant_2pass<0, true>(p.h_f32, h_act, P, ffs, s);
                                // Wait for sh_down to finish initializing bo_f (and finish reading p.wh) before scatter-adding into bo_f
                                ckc(cudaStreamWaitEvent(s, p.ev_sh_done, 0), "sh join");
                                moe_down_scatter_imma(down_e, L.down_e_stride, p.jobs_dn, p.njobs, pf_jobs_,
                                                      h_act.a_hi, h_act.a_lo, h_act.a_d, h_act.a_s,
                                                      p.topw, TOPK, p.bo_f, s);
                            } else {
                                __half* h16_tmp = reinterpret_cast<__half*>(p.h_act);
                                k_f32_f16<<<grid_for((size_t) P * ffs), 256, 0, s>>>(p.h_f32, (size_t) P * ffs, h16_tmp);
                                ckc(cudaStreamWaitEvent(s, p.ev_sh_done, 0), "sh join");
                                moe_down_scatter_hmma(down_e, L.down_e_stride, p.jobs_dn, p.njobs, pf_jobs_,
                                                      reinterpret_cast<const uint16_t*>(h16_tmp), p.topw, TOPK, p.bo_f, s);
                            }
                        } else {
                            uint16_t* h16_tmp = reinterpret_cast<uint16_t*>(p.h_act);
                            moe_gate_up_swiglu_hmma(gu_e, L.gu_e_stride, p.jobs_gu, p.njobs, pf_jobs_,
                                                    reinterpret_cast<const uint16_t*>(p.xh), h16_tmp, s);
                            ckc(cudaStreamWaitEvent(s, p.ev_sh_done, 0), "sh join");
                            moe_down_scatter_hmma(down_e, L.down_e_stride, p.jobs_dn, p.njobs, pf_jobs_,
                                                  h16_tmp, p.topw, TOPK, p.bo_f, s);
                        }
                        if (staging && j == nk - 1) ckc(cudaEventRecord(p.ev_done[l & 1], s), "stage done");
                        ckc(cudaGetLastError(), "ffn fused");
                        return;
                    }
#endif
                    ckc(cudaMemsetAsync(p.cnt, 0, NEXP * 4, s), "cnt");
                    k_pf_count<<<(P + 255) / 256, 256, 0, s>>>(p.topi, P, p.cnt);
                    if (b.route_cnt) route_count(p.topi, P, b.route_cnt + (size_t) (NL + l) * NEXP, s);
                    k_pf_jobbase<<<1, NEXP, 0, s>>>(p.cnt, p.jbase, p.njobs);
                    k_pf_fill<<<NEXP, PF_FILL_THREADS, 0, s>>>(p.topi, P, p.cnt, p.jbase, p.jobs_gu, p.jobs_dn);
                    if (p.moe_q8) {
                        moe_gate_up_big(gu_e, L.gu_e_stride, p.jobs_gu, p.njobs, pf_jobs_, p.xq, p.gu, s);
                        if (ll && ll->moe.gate)
                            lora_moe_jobs_add<BigJob>(p.mixed, false, false, p.jobs_gu, p.njobs, pf_jobs_, *ll->moe.gate, p.gu, N, 2 * ffs, s);
                        if (ll && ll->moe.up)
                            lora_moe_jobs_add<BigJob>(p.mixed, false, false, p.jobs_gu, p.njobs, pf_jobs_, *ll->moe.up, p.gu + ffs, N, 2 * ffs, s);
                        moe_down_big(down_e, L.down_e_stride, p.jobs_dn, p.njobs, pf_jobs_, p.gu, p.part, s);
                        if (ll && ll->moe.down)
                            lora_moe_jobs_add<BigJob>(p.gu, false, true, p.jobs_dn, p.njobs, pf_jobs_, *ll->moe.down, p.part, 2 * ffs, N, s);
                    } else {
                        moe_gate_up_mma(gu_e, L.gu_e_stride, p.jobs_gu, p.njobs, pf_jobs_, reinterpret_cast<const uint16_t*>(p.xh), p.gu, s);
                        if (ll && ll->moe.gate)
                            lora_moe_jobs_add<BigJob>(p.xh, true, false, p.jobs_gu, p.njobs, pf_jobs_, *ll->moe.gate, p.gu, N, 2 * ffs, s);
                        if (ll && ll->moe.up)
                            lora_moe_jobs_add<BigJob>(p.xh, true, false, p.jobs_gu, p.njobs, pf_jobs_, *ll->moe.up, p.gu + ffs, N, 2 * ffs, s);
                        swiglu_h16(p.gu, ffs, P, p.h16, s);
                        moe_down_mma(down_e, L.down_e_stride, p.jobs_dn, p.njobs, pf_jobs_, p.h16, p.part, s);
                        if (ll && ll->moe.down)
                            lora_moe_jobs_add<BigJob>(p.h16, true, false, p.jobs_dn, p.njobs, pf_jobs_, *ll->moe.down, p.part, ffs, N, s);
                    }
                }
                if (staging && j == nk - 1) ckc(cudaEventRecord(p.ev_done[l & 1], s), "stage done");
                // the shared expert: rows P + t of part
                pf_dense_xh(p, L.sh_gu.s, 2 * ffs, N, C, p.shg, 2 * ffs, s);   // xh: still the f16 of mixed
                if (ll && ll->shexp.gate)
                    slender::kernels::lora_prefill_add_f16(p.xh, *ll->shexp.gate, p.shg, C, p.lora_h, N, 2 * ffs, p.blas, s);
                if (ll && ll->shexp.up)
                    slender::kernels::lora_prefill_add_f16(p.xh, *ll->shexp.up, p.shg + ffs, C, p.lora_h, N, 2 * ffs, p.blas, s);
                k_pf_swiglu<<<grid_for((size_t) C * ffs), 256, 0, s>>>(p.shg, ffs, C, p.shh);
#if !FNX_HIP
                if (pf_imma_can_run(p, L.sh_down.s, ffs)) {
                    pf_dense_imma_sliced<1>(p, L.sh_down.s, N, ffs, p.shh, C, p.part + (size_t) P * N, N, s);
                } else
#endif
                {
                    launch_q8s_f16(L.sh_down.s.q, L.sh_down.s.d, (size_t) N * ffs, p.wh, s);
                    pf_gemm(p, p.wh, N, ffs, p.shh, C, p.part + (size_t) P * N, N, s);
                }
                if (ll && ll->shexp.down)
                    slender::kernels::lora_prefill_add_f16(p.shh, *ll->shexp.down, p.part + (size_t) P * N, C, p.lora_h, ffs, N, p.blas, s);
                ckc(cudaGetLastError(), "ffn");
            });
            bool all_fused_moe = true;
            for (int c = 0; c < NCARD; ++c) all_fused_moe &= fused_moe_ran[c];
            if (pf_[0]->ring_sm) {
                each([&](int c, CardBuf& b, const CardW&, Pf& p) {
                    if (fused_moe_ran[c]) {
                        ring_sum(p.ring, p.bo_f, C, (const unsigned*) (p.ctl + 1), 2 * l + 1, b.st);
                        return;
                    }
                    RingMoe m;
                    m.part = p.part;
                    m.topw = p.topw;
                    m.logits = p.logits;
                    ring_sum(p.ring, p.bo_f, C, (const unsigned*) (p.ctl + 1), 2 * l + 1, b.st, m);
                });
            } else if (pf_[0]->overlap) {
                ring_async_all([&](int c) { return pf_[c]->bo_f; }, !all_fused_moe, j,
                               [&](int c) { return pf_[c]->ev_rf[j]; }, C, hs && l >= PLE_LAYER);
            } else {
                ring_sync_all([&](int c) { return pf_[c]->bo_f; }, !all_fused_moe, C);
            }
        }
    }
    static const bool draft8 = env_flag("FNX_PF_DRAFT8");
    if (mtp_ && !draft8)
        for (int j = 0; j < nk; ++j) {
            use(j);
            embed_token(chunks[(size_t) j].after, pos0[(size_t) j] + C, pf_after_[set]);
            if (hs)
                each([&](int, CardBuf& b, const CardW&, Pf& p) { ckc(cudaStreamWaitEvent(b.st, p.ev_rg[j], 0), "R swap"); });
            prefill_draft(C, set);
        }
    if (hs && mtp_ && draft8)
        for (int j = 0; j < nk; ++j)
            each([&](int, CardBuf& b, const CardW&, Pf& p) { ckc(cudaStreamWaitEvent(b.st, p.ev_rg[j], 0), "R swap"); });
    const auto t_enq = std::chrono::steady_clock::now();
    between();
    unsigned err = 0;
    // Flush user-mode command queues (critical on Windows WDDM) across all cards before waiting sequentially on card 0.
    each([&](int, CardBuf& b, const CardW&, Pf& p) {
        (void) cudaStreamQuery(b.st);
        if (b.st2) (void) cudaStreamQuery(b.st2);
        if (p.st3) (void) cudaStreamQuery(p.st3);
        if (p.ring_st && p.ring_st != b.st) (void) cudaStreamQuery(p.ring_st);
        if (p.ag_st) (void) cudaStreamQuery(p.ag_st);
    });
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    if (use_emb_p2p || use_ple_p2p) ple_p2p::prefill_flush_streams(this);
#endif
    // bounded: a copy-engine ring step waits on its flag without a timeout of its own
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    each([&](int, CardBuf& b, const CardW&, Pf&) {
        for (;;) {
            const cudaError_t q = cudaStreamQuery(b.st);
            if (q == cudaSuccess) break;
            if (q != cudaErrorNotReady) ckc(q, "prefill sync");
            if (std::chrono::steady_clock::now() > deadline)
                throw std::runtime_error("prefill: a pass did not finish in 120 s (a ring step's flag never came?)");
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        unsigned e = 0;
        ckc(cudaMemcpy(&e, b.ring.err, 4, cudaMemcpyDeviceToHost), "err");
        err |= e;
    });
    if (err) throw std::runtime_error("prefill: ring error " + std::to_string(err));
    const auto t_main = std::chrono::steady_clock::now();
    if (mtp_ && draft8)
        for (int j = 0; j < nk; ++j) {
            use(j);
            const std::vector<int>& tokens = chunks[(size_t) j].tokens;
            for (int r0 = 0; r0 < C; r0 += MAXT) {
                const int T = std::min(MAXT, C - r0);
                std::vector<const float*> src;
                for (Pf* p : pf_) src.push_back(p->R + (size_t) r0 * D);
                std::vector<int> next(tokens.begin() + r0 + 1, tokens.begin() + r0 + T);
                next.push_back(r0 + T < C ? tokens[(size_t) (r0 + T)] : chunks[(size_t) j].after);
                draft_rows(src, T, next, pos0[(size_t) j] + r0);
            }
        }
    use(0);
    for (const PfChunk& c : chunks) history_.insert(history_.end(), c.tokens.begin(), c.tokens.end());
    pos_ += rows;
#if FNX_DF2
    if (df2_) {   // the positions this pass tapped: [a, pos_) with a the later of the pass's start and the read's last kRing positions
        Df2Lane& L = df2_lane_[(size_t) cur_];
        const long a = std::max<long>(pos_ - rows, (long) df2_seg_end_ - df2::kRing), e = pos_;
        if (a < e) {
            if (L.hi == a && L.hi > L.lo) L.hi = e, L.lo = std::max<long>(L.lo, e - df2::kRing);
            else L.lo = a, L.hi = e;
        }
    }
#endif
    static const bool timing = env_flag("FNX_PF_TIMING");
    if (timing) {
        std::fprintf(stderr, "prefill pass at %d: %d chunks, %d rows in %.1f ms (embed + upload %.1f ms, enqueued in %.1f ms, draft layer %.1f ms)",
                     pos_ - rows, nk, rows, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pass).count(),
                     std::chrono::duration<double, std::milli>(t_up - t_pass).count(),
                     std::chrono::duration<double, std::milli>(t_enq - t_pass).count(),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_main).count());
        if (staging)
            for (int c = 0; c < NCARD; ++c)
                std::fprintf(stderr, "; card %d experts %zu MiB copied in, %zu MiB read in place", c, pf_[c]->staged >> 20, pf_[c]->in_place >> 20);
        std::fprintf(stderr, "\n");
    }
}

}  // namespace fnx
