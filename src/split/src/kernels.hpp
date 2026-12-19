// fnx kernels: launch wrappers. Activations are f32 rows of `n` values, one row per token (or per routed pair);
// quantized weights are raw ggml blocks, one weight row per output.
#pragma once

#include <cuda_runtime.h>
#if defined(__CUDACC__) || defined(__HIPCC__)
#include <cuda_fp16.h>
#endif

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "model.hpp"
#include "rope.hpp"  // Rope, rope_pos, rope_unit_freq

#include "fnx_ns.hpp"
namespace FNX_NS {

#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ __forceinline__ int fnx_dp4a(const int a, const int b, const int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
    int r = c;
    asm("vmad.s32.s32.s32 %0, %1.b0, %2.b0, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b1, %2.b1, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b2, %2.b2, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b3, %2.b3, %0;"
        : "+r"(r) : "r"(a), "r"(b));
    return r;
#else
    return __dp4a(a, b, c);
#endif
}
#endif

}  // namespace FNX_NS

namespace FNX_SHARED_NS {
// one matrix (or one expert's matrix) applied to up to MAXT activation rows
struct Job {
    int w;              // matrix index: an expert, or 0
    int n;              // rows of the job
    int y[MAXT];        // activation rows (q8_1)
    int out[MAXT];      // output rows
};

// the prompt path's expert jobs: up to PF_JOB rows of one expert (64: four 16-token tiles per job; 128: eight, the expert's weight tile is then
// dequantized once for twice the tokens; a build option, SLENDER_SPLIT_PF_JOB)
#ifndef FNX_PF_JOB
#define FNX_PF_JOB 64
#endif
constexpr int PF_JOB = FNX_PF_JOB;
static_assert(PF_JOB == 64 || PF_JOB == 128, "PF_JOB: 64 or 128");
struct BigJob {
    int w;
    int n;
    int y[PF_JOB];
    int out[PF_JOB];
};

// registers the split twin of a q8_1 activation buffer [q8, q8 + bytes): row r of n columns has its values at
// tq + r n and its scales at td + r n / 32. Writers into the buffer fill the twin too; the dense kernel reads it
void q8_twin(const void* q8, size_t bytes, int8_t* tq, float* td);
// forgets q8's twin: with the buffers it names when they are freed (the registry outlives an engine: a stale entry
// would hand the next engine's buffer at the same address a freed twin)
void q8_untwin(const void* q8);
// out[out_row][r] = W[job.w][r] . y[y_row] for every job in jobs[0..*njobs) (or njobs_host when njobs is null)
void mmvq(const DW& W, size_t w_stride, const Job* jobs, const int* njobs, int njobs_max, const void* y,
          float* out, int out_stride, void* st);
// out[t][r] = W[r] . y[t] for t < T: W in the split Q8_0 layout [rows][cols], y q8_1 rows of cols
void q8s_gemv(const Q8S& w, int rows, int cols, const void* y, float* out, int out_stride, int T, void* st);
// y[t][r] = W[r] . x[t] (f32 weights [rows][n], f32 x)
void gemv_f32(const float* W, const float* x, float* y, int rows, int n, int T, void* st);

// the hyper-connection read (build_hc_mix) with the previous half's write folded in when bo_prev is not null:
// R' = R + bo_prev * 2 sigmoid(inj_prev / HC); R <- R'; mixed = mean_c xn_c * sigmoid(up . silu(down . xn / HC));
// inject = w_inj . xn (when w_inj); mixed also as q8_1 rows into q8 when not null. scratch: hc_scratch_floats(MAXT)
// floats, zeroed once (its last float is the read's grid barrier counter). One launch of a block per SM (up to
// hc_blocks()) that needs every one of them resident: nothing else may run beside it. err: bit 4 set when its barrier
// timed out.
size_t hc_scratch_floats(int T);
int hc_blocks();    // the read's blocks of work; a card with fewer SMs runs them on one block per SM
// sizes the read's grid to the current card (before its first hc_read or hc_preset_barrier) and zeroes the barrier
// counter of scratch, the card's one hc scratch (the counter counts in generations of the grid it ran with); returns the
// grid. cap > 0: at most cap blocks, as a card with that many SMs would run (kbench)
int hc_prepare(float* scratch, int cap = 0);
int hc_grid();
bool hc_v2_on();
bool hc_v3_on();
int hc1_rows();   // FNX_HC1: windows of up to this many rows take the read's one-barrier form (read once; throws if bad)
void hc_read(float* R, const float* bo_prev, const float* inj_prev, const float* w_norm, const Q8S& w_down,
             const Q8S& w_up, const uint16_t* w_inj, float eps, float* mixed, float* inject, float* scratch, unsigned* err,
             int T, void* st, void* q8 = nullptr);
// sets the barrier counter in an hc scratch so that it wraps after barriers_left more barriers (2 per read): a test
// of the wrap (FNX_HC_BAR_WRAP)
void hc_preset_barrier(float* scratch, unsigned barriers_left);

size_t gdn_scratch_floats(int nv);
void gdn_core(const float* qkvz, const float* ab, float* hist, const float* convw, const float* dt, const float* a,
              const float* nw, float* S, void* yq, const int* ctl, float* scratch, float* snap, float* hsnap, int nk, int nv,
              const int* vmap, int T, float eps, void* st, float* y32 = nullptr);
void gdn_core_recover(const float* qkvz, const float* ab, float* hist, const float* convw, const float* dt, const float* a,
                      const float* nw, float* S, void* yq, const int* ctl, float* scratch,
                      float* rec_corr, float* rec_k_norm, float* rec_decay, float* hsnap,
                      int nk, int nv, const int* vmap, int T, float eps, void* st, float* y32 = nullptr);
void gdn_recover_ssm_commit_all(float* const* S_arr, const float* corr_all, const float* k_norm_all, const float* decay_all,
                                const int* vmap, int nk, int nv, int n_rec, int n_commit, void* st);
struct GdnLanes {
    float* const* S = nullptr;
    float* const* hist = nullptr;
    const int* const* ctl = nullptr;
    const int* row0 = nullptr;
    float* snap = nullptr;
    float* hsnap = nullptr;
};
void gdn_core_lanes(const float* qkvz, const float* ab, const float* convw, const float* dt, const float* a, const float* nw, void* yq,
                    float* scratch, int nk, int nv, const int* vmap, const GdnLanes& gl, int T, float eps, void* st, float* y32 = nullptr);
void gdn_core_segs(const float* qkvz, const float* ab, const float* convw, const float* dt, const float* a, const float* nw, void* yq,
                   float* scratch, int nk, int nv, const int* vmap, const GdnLanes& gl, int nseg, int T, float eps, void* st, float* y32 = nullptr);
void gdn_tc_set_default(bool on);
void attn_i8_set_default(bool on);
bool attn_i8_default();
void gdn_prompt(const float* qkvz, const float* ab, float* hist, const float* convw, const float* dt, const float* a,
                const float* nw, float* S, const int* ctl, int ng, int nk, int nv, const int* vmap, int C, float eps, float* xc,
                float* sq, float* y32, float* chw, void* st);
size_t gdn_prompt_work_floats(int C, int nv);

void router_route(const float* W, const float* x, float* logits, int T, int* topi, float* topw, Job* jobs_gu, Job* jobs_dn,
                  int* njobs, void* st, const ExpertCache* ec = nullptr, int layer = -1, int* list = nullptr, const Q8S* sh_gu = nullptr,
                  int sh_rows = 0, const void* sh_y = nullptr, float* sh_out = nullptr, const uint16_t* W_bf16 = nullptr);
void moe_gate_up(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const void* xq, float* gu, void* st,
                 const Q8S* sh_down = nullptr, int sh_ffs = 0, const float* sh_gu = nullptr, float* sh_out = nullptr,
                 bool fuse_act = false);
void moe_gate_up_jobs(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_cap, const void* xq, float* gu, void* st);
void moe_gate_up_big(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const void* xq, float* gu, void* st);
void moe_down_big(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const float* gu, float* part, void* st);
void moe_gate_up_mma(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const uint16_t* xh, float* gu, void* st);
void swiglu_h16(const float* gu, int ffs, int P, uint16_t* h16, void* st);
void moe_down_mma(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const uint16_t* h16, float* part, void* st);
void moe_down(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const float* gu, float* part, void* st,
              bool pre_hq = false);
void swiglu_stacked_q8_1(const float* gu, void* hq, int ffs, int T, void* st);
void q8s_gemv_segs(const Q8S* w, const int* rows, float* const* out, const int* out_stride, int n, int cols, const void* y, int T,
                   void* st);
void q8s_gemv_f32(const Q8S& w, int rows, int cols, const void* y, float* out, const float* W, const float* x, float* yf, int rf, int T,
                  void* st);
}  // namespace FNX_SHARED_NS

namespace FNX_NS {
#if FNX_USE_SHARED_KERNELS
using FNX_SHARED_NS::Job;
using FNX_SHARED_NS::PF_JOB;
using FNX_SHARED_NS::BigJob;
using FNX_SHARED_NS::q8_twin;
using FNX_SHARED_NS::q8_untwin;
using FNX_SHARED_NS::mmvq;
using FNX_SHARED_NS::q8s_gemv;
using FNX_SHARED_NS::gemv_f32;
using FNX_SHARED_NS::hc_scratch_floats;
using FNX_SHARED_NS::hc_blocks;
using FNX_SHARED_NS::hc_prepare;
using FNX_SHARED_NS::hc_grid;
using FNX_SHARED_NS::hc_v2_on;
using FNX_SHARED_NS::hc_v3_on;
using FNX_SHARED_NS::hc1_rows;
using FNX_SHARED_NS::hc_read;
using FNX_SHARED_NS::hc_preset_barrier;
using FNX_SHARED_NS::gdn_scratch_floats;
using FNX_SHARED_NS::gdn_core;
using FNX_SHARED_NS::gdn_core_recover;
using FNX_SHARED_NS::gdn_recover_ssm_commit_all;
using FNX_SHARED_NS::GdnLanes;
using FNX_SHARED_NS::gdn_core_lanes;
using FNX_SHARED_NS::gdn_core_segs;
using FNX_SHARED_NS::gdn_tc_set_default;
using FNX_SHARED_NS::attn_i8_set_default;
using FNX_SHARED_NS::attn_i8_default;
using FNX_SHARED_NS::gdn_prompt;
using FNX_SHARED_NS::gdn_prompt_work_floats;
using FNX_SHARED_NS::router_route;
using FNX_SHARED_NS::moe_gate_up;
using FNX_SHARED_NS::moe_gate_up_jobs;
using FNX_SHARED_NS::moe_gate_up_big;
using FNX_SHARED_NS::moe_down_big;
using FNX_SHARED_NS::moe_gate_up_mma;
using FNX_SHARED_NS::swiglu_h16;
using FNX_SHARED_NS::moe_down_mma;
using FNX_SHARED_NS::moe_down;
using FNX_SHARED_NS::swiglu_stacked_q8_1;
using FNX_SHARED_NS::q8s_gemv_segs;
using FNX_SHARED_NS::q8s_gemv_f32;
#endif

constexpr size_t q8_1_bytes(int n) { return (size_t) (n / 32) * 36; }

void quantize_q8_1(const float* x, void* q, int n, int rows, void* st);

// MoE routing: logits [T][NEXP] -> softmax, top-10, weights renormalized; jobs for the gate/up launch (rows = tokens,
// outputs = pairs t*TOPK+k) and for the down launch (rows = outputs = pairs), counts in njobs[0..1]
void route(const float* logits, int T, int* topi, float* topw, Job* jobs_gu, Job* jobs_down, int* njobs, void* st);
// h[r] = silu(g[r]) * u[r] quantized to q8_1, rows of n
void swiglu_q8_1(const float* g, const float* u, void* q, int n, int rows, void* st);
// out[t] = sum_k topw[t][k] * part[t*TOPK + k] + sigmoid(sh_logit[t]) * sh[t]
void moe_combine(const float* part, const float* topw, const float* sh, const float* sh_logit, float* out, int T, void* st);

// recurrent layer
void gdn_conv(const float* qkv, float* hist, const float* w, float* out, int ch, int T, void* st);
void gdn_qk_norm(float* conv, int nk, int ch, int T, void* st);
void gdn_gates(const float* alpha, const float* beta_raw, const float* dt_bias, const float* ssm_a, float* g, float* beta,
               int nv, int T, void* st);
void gdn_step(float* S, const float* conv, const float* g, const float* beta, float* o, int nk, int nv, int ch, int T, void* st);
void gdn_out_norm(const float* o, const float* z, const float* w, float* y, int nv, int T, float eps, void* st);
// (gdn_core*, gdn_prompt*, gdn_tc_set_default, attn_i8_* declared in FNX_SHARED_NS above)


// attention: per-head RMS norms and NEOX rotary on the first NROT dims, then causal attention over [0, pos+t]
// pos0: the window's first position, in device memory (graphs replay with the value it holds at launch)
void attn_prep(float* qg, float* k, const float* q_norm, const float* k_norm, int nq, int nkv, const int* pos0, int T,
               float eps, Rope base, void* st);
size_t attn_scratch_floats(int nq);
// The K/V cache is split by position: blocks of 4 positions dealt in turn to the cards (block j on card j % NCARD), so
// every card attends over 1 / NCARD of the positions. A card's local block of block j: its place among the card's
// blocks (j / NCARD); a position's local row: its local block * 4 + its place in the block.
__host__ __device__ inline int kv_card(int j) { return j % NCARD; }
__host__ __device__ inline int kv_local_block(int j) { return j / NCARD; }
// The paged K/V pool (per card): a page holds 192 positions (48 blocks, 48 / NCARD on each card: this card's kvp_rows local rows)
// for every attention layer and the draft layer: per layer its K rows, V rows (NKVH * HD f16 each) and the 48 pooled
// QSA keys (128 f16 each; every card holds every block's). A sequence's page table maps its logical pages to
// physical ones; a layer's K, V and pooled pointers are the pool plus their offsets in a page, and an index is placed
// by page: K/V local row r at page pt[r / rows], pooled block b at page pt[b / 48].
// int8 K/V (the default; FNX_KV8=0: f16): the K and V rows int8 in groups of 32 with an f16 scale each (llama.cpp's
// q8_0); a layer's slot holds its K rows (int8), their scales, the V rows, their scales, then the pooled keys (f16
// either way: QSA's block selection reads them). The pool then has as many more pages as fit in the f16 pool's bytes.
#if FNX_27B
// the 27B's pages hold S27_PP positions in S27_SLOTS slots, laid out as s27_attn.cuh says. The blocks and slots here are
// Flash-Next's, for the attention kernels of kernels.cu a 27B build compiles and never launches
constexpr int KVP_BLOCKS = 48, KVP_POS = S27_PP, KVP_SLOTS = 13;
#else
constexpr int KVP_BLOCKS = 48, KVP_POS = 192, KVP_SLOTS = NL / 4 + 1;   // slots: attention layers + the draft layer
#endif
static_assert(KVP_BLOCKS % NCARD == 0, "a page holds whole rounds of the cards");
constexpr float RING_MAX = 65504.0f;   // fp16's largest finite value: past it a sum between cards is out of range
constexpr int KV8_GROUP = 32;
constexpr int KV4_ROW_BYTES = 144;            // 128 B qs (256 E2M1 nibbles, adjacent pairs) + 16 B UE4M3 scales
constexpr int KV4_ROW_HALVES = KV4_ROW_BYTES / 2;   // 72 uint16_t halves per head-row
enum KvFmt : int { KV_F16 = 0, KV_Q8 = 1, KV_NVFP4 = 2 };
KvFmt kv_fmt();
inline bool kv_q8() { return kv_fmt() == KV_Q8; }
// FNX_QSA_HSHARD=1 (default on Qwen4 TP4): shard QSA/attention query heads across cards (w.nq heads per card)
// and replicate all KV positions locally, cutting wq weight reads 4x and removing all cross-card attention merges.
bool qsa_hshard();
inline int kvp_rows(int, bool hshard) { return hshard ? KVP_POS : KVP_BLOCKS / NCARD * 4; }
inline int kvp_rows(int card) { return kvp_rows(card, qsa_hshard()); }
// halves of one layer's K (or V) rows in a page, with their scales when int8 or 144 B/head-row when nvfp4
inline size_t kvp_rows_halves(int card, KvFmt fmt) {
    const size_t rows = (size_t) kvp_rows(card);
    if (fmt == KV_NVFP4) return rows * NKVH * KV4_ROW_HALVES;
    if (fmt == KV_Q8) return rows * NKVH * HD / 2 + rows * NKVH * HD / KV8_GROUP;
    return rows * NKVH * HD;
}
inline size_t kvp_slot(int card, KvFmt fmt) { return 2 * kvp_rows_halves(card, fmt) + (size_t) KVP_BLOCKS * 128; }   // halves
inline size_t kvp_page(int card, KvFmt fmt) { return KVP_SLOTS * kvp_slot(card, fmt); }                            // halves
inline size_t kvp_slot(int card) { return kvp_slot(card, kv_fmt()); }
inline size_t kvp_page(int card) { return kvp_page(card, kv_fmt()); }
struct KvPages {
    const int* pt = nullptr;   // device: logical page -> physical page
    size_t page = 0;           // halves per page (kvp_page of the card)
    int rows = 0;              // local rows per page (kvp_rows of the card)
    int q8 = 0;                // KvFmt: 0 = f16, 1 = int8, 2 = nvfp4
    int hshard = 0;            // 1: replicated KV (every position on every card), Q heads sharded by card
};
#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ __forceinline__ size_t kvp_row(const KvPages& g, int r) {
    return (size_t) g.pt[r / g.rows] * g.page + (size_t) (r % g.rows) * NKVH * HD;
}
// int8 rows: local row r's first byte from the layer's K (or V) pointer, and its first scale (halves from the
// pointer); a row's scales follow the layer's rows in the page
__device__ __forceinline__ size_t kvq_row(const KvPages& g, int r) {
    return (size_t) g.pt[r / g.rows] * g.page * 2 + (size_t) (r % g.rows) * NKVH * HD;
}
__device__ __forceinline__ size_t kvq_scale(const KvPages& g, int r) {
    return (size_t) g.pt[r / g.rows] * g.page + (size_t) g.rows * NKVH * HD / 2 + (size_t) (r % g.rows) * NKVH * HD / KV8_GROUP;
}
// nvfp4 rows: byte offset of local row r, KV head kvh (or single KV head in 1h layout)
__device__ __forceinline__ size_t kv4_row(const KvPages& g, int r, int kvh) {
    return (size_t) g.pt[r / g.rows] * g.page * 2 + ((size_t) (r % g.rows) * NKVH + (size_t) kvh) * KV4_ROW_BYTES;
}
__device__ __forceinline__ size_t kv4_row_1h(const KvPages& g, int r) {
    return (size_t) g.pt[r / g.rows] * g.page * 2 + (size_t) (r % g.rows) * KV4_ROW_BYTES;
}
__device__ __forceinline__ int8_t fnx_e2m1_x2_i8(uint32_t nib) {
    const int mag = (int) ((0xC8643210u >> ((nib & 7u) << 2)) & 0xFu);
    return (int8_t) ((nib & 8u) ? -mag : mag);
}
__device__ __forceinline__ float fnx_ue4m3_to_f32(uint8_t x) {
    if (x == 0 || x == 0x7Fu) return 0.f;
    const uint32_t e = (x >> 3) & 0xFu, m = x & 0x7u;
    if (e == 0) return (float) m * 0.001953125f;
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}
__device__ __forceinline__ uint8_t fnx_f32_to_ue4m3(float x) {
    if (!(x > 0.f)) return 0;
    if (x >= 448.f) return 0x7Eu;
    const uint32_t bits = __float_as_uint(x);
    const int exp_unbiased = (int) ((bits >> 23) & 0xFFu) - 127;
    if (exp_unbiased < -10) return 0;
    if (exp_unbiased < -6) {
        const uint32_t mant_full = (bits & 0x7FFFFFu) | 0x800000u;
        const uint32_t sh = (uint32_t) (14 - exp_unbiased);
        uint32_t q = mant_full >> sh;
        const uint32_t rem = mant_full & ((1u << sh) - 1u);
        const uint32_t half = 1u << (sh - 1u);
        if (rem > half || (rem == half && (q & 1u))) ++q;
        return q == 0u ? 0 : (q >= 8u ? 0x08u : (uint8_t) q);
    }
    const uint32_t mant = bits & 0x7FFFFFu;
    uint32_t e = (uint32_t) (exp_unbiased + 7);
    const uint32_t rem = mant & 0xFFFFFu;
    uint32_t m3 = mant >> 20;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
        ++m3;
        if (m3 == 8u) { m3 = 0u; ++e; }
    }
    if (e > 15u || (e == 15u && m3 >= 7u)) return 0x7Eu;
    return (uint8_t) ((e << 3) | m3);
}
__device__ __forceinline__ uint32_t fnx_f32_to_e2m1(float v) {
    const uint32_t sgn = (v < 0.f) ? 8u : 0u;
    const float a = fabsf(v);
    uint32_t c;
    if (a <= 0.25f) c = 0u;
    else if (a < 0.75f) c = 1u;
    else if (a <= 1.25f) c = 2u;
    else if (a < 1.75f) c = 3u;
    else if (a <= 2.5f) c = 4u;
    else if (a < 3.5f) c = 5u;
    else if (a <= 5.0f) c = 6u;
    else c = 7u;
    return sgn | c;
}
__device__ __forceinline__ void fnx_kv4_store_256(uint8_t* row_dst, int i, float x) {
    float amax = fabsf(x);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const uint8_t sb = fnx_f32_to_ue4m3(amax * (1.f / 6.f));
    const float sc = fnx_ue4m3_to_f32(sb);
    const float inv = sc > 0.f ? (1.f / sc) : 0.f;
    const uint32_t q = fnx_f32_to_e2m1(x * inv);
    const uint32_t q_hi = __shfl_xor_sync(0xffffffffu, q, 1);
    if ((i & 1) == 0) row_dst[i >> 1] = (uint8_t) (q | (q_hi << 4));
    if ((i & 15) == 0) row_dst[128 + (i >> 4)] = sb;
}
__device__ __forceinline__ float fnx_kv4_load1(const uint8_t* row_src, int i) {
    const uint8_t b = row_src[i >> 1];
    const uint32_t nib = (i & 1) ? (uint32_t) (b >> 4) : (uint32_t) (b & 0x0Fu);
    return (float) fnx_e2m1_x2_i8(nib) * (0.5f * fnx_ue4m3_to_f32(row_src[128 + (i >> 4)]));
}
__device__ __forceinline__ uint4 fnx_kv4_load8_h(const uint8_t* row_src, int d0) {
    const uint32_t w = *reinterpret_cast<const uint32_t*>(row_src + (d0 >> 1));
    const float sc = 0.5f * fnx_ue4m3_to_f32(row_src[128 + (d0 >> 4)]);
    __align__(16) __half h[8];
#pragma unroll
    for (int k = 0; k < 8; ++k)
        h[k] = __float2half_rn((float) fnx_e2m1_x2_i8((w >> (4 * k)) & 15u) * sc);
    return *reinterpret_cast<const uint4*>(h);
}
__device__ __forceinline__ size_t kvp_block(const KvPages& g, int b) {
    return (size_t) g.pt[b / KVP_BLOCKS] * g.page + (size_t) (b % KVP_BLOCKS) * 128;
}
#endif
// a batched window's rows, each from a lane of its own: device arrays of a row's lane's ctl (its first word is the
// row's position) and page table. Empty (pos null): the rows are one sequence's, at *pos0 + t, on the KvPages' table
struct LaneRows {
    const int* const* pos = nullptr;
    const int* const* pt = nullptr;
};
#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ __forceinline__ int row_pos(const LaneRows& lr, const int* pos0, int t) { return lr.pos ? *lr.pos[t] : *pos0 + t; }
__device__ __forceinline__ KvPages row_pages(KvPages g, const LaneRows& lr, int t) {
    if (lr.pt) g.pt = lr.pt[t];
    return g;
}
#endif
// QSA (see qsa.cuh): the indexer's projection (from wq/wk on x, or y already holding it when wq is null), its query,
// the raw key into ring (QSA_RING x 128 f16), a completed block's pooled key into pooled (f16 rows of 128), and for
// rows seeing more than 512 blocks the scores and the selected positions: cells[t] (qsa_maxsel() each), n_cells[t]
// (-1: dense)
int qsa_maxsel();
int qsa_rows();
int qsa_ring_rows();
// the prompt path's rows per chunk, before any raw-key ring is allocated (the rings hold a chunk and a block back)
void set_prompt_rows(int rows);
// the indexer's per-row steps alone, for rows already projected (y): the query, the raw keys, the completed blocks
void qsa_index(const float* y, const float* qn, const float* kn, uint16_t* ring, uint16_t* pooled, const KvPages& g, float* q, const int* pos0, int T,
               float eps, Rope base, void* st);
// the scores and the selection of rows whose query is in q
void qsa_select(const float* q, const uint16_t* pooled, const KvPages& g, float* scores, int* cells, int* n_cells, int max_pools, const int* pos0, int T,
                int card, void* st);
// the same with the decode path's scores (qsa's), for a batched window's T rows of their own lanes (lr)
void qsa_select_lanes(const float* q, const uint16_t* pooled, const KvPages& g, float* scores, int* cells, int* n_cells, int max_pools,
                      const LaneRows& lr, int T, int card, void* st);
void qsa(const uint16_t* wq, const uint16_t* wk, const float* x, float* y, const float* qn, const float* kn, uint16_t* ring,
         uint16_t* pooled, const KvPages& g, float* q, float* scores, int* cells, int* n_cells, int max_pools, const int* pos0, int T, float eps,
         Rope base, int card, void* st);
// the merge of the cards' attention partials: this card's receive slots ([2 sets][NCARD - 1 steps][ATT_ROWS][ATT_OWN heads][HD + 2] fp32
// words) and the next card's
struct AttRing {
    int card = 0;
    void* in = nullptr;
    void* next_in = nullptr;
    void* peer_in[NCARD] = {};   // every card's `in` (the one-hop merge pushes each owner its partials: set when the engine links the cards)
    bool onehop = false;         // NCARD > 2: the partials go to their owners in one hop instead of NCARD - 1
    bool peer = false;           // true when peer_in[] points into P2P device memory (CUDA PLX P2P v2 uint4 + doorbell)
    unsigned* err = nullptr;
};
size_t att_ring_words();
int attn_rows();   // the most rows one attn call takes
// attention over this card's positions (the K/V cache split by position: block j on card j % NCARD, local index
// (j / NCARD) * 4 + p % 4), every head (qg: [T][NQH][q | gate]); cells/n_cells: QSA's selection as this card's local
// indices (n_cells[t] = -1: every owned position up to the row's). The cards' partials are merged on the ring: out
// gets this card's NQH / NCARD heads (heads card * NQH / NCARD ..), gated
void attn(const float* qg, const uint16_t* kc, const uint16_t* vc, const KvPages& g, float* out, const AttRing& ar, const unsigned* tag, int call,
          const int* pos0, int T, float* scratch, void* st, const int* cells = nullptr, const int* n_cells = nullptr);
// attn in two parts, for a window of several sequences: attn_part_lanes the partials of its T rows, each at its lane's
// position on its lane's pages (lr; cells / n_cells and qg indexed by the row), attn_finish the merge across the cards
void attn_part_lanes(const float* qg, const uint16_t* kc, const uint16_t* vc, const KvPages& g, const LaneRows& lr, int T, float* scratch,
                     void* st, const int* cells, const int* n_cells, int card);
void attn_finish(const float* qg, float* out, const AttRing& ar, const unsigned* tag, int call, int T, float* scratch, void* st);
// the indexer's projection alone (qsa with wq set does it first)
void qsa_proj(const uint16_t* wq, const uint16_t* wk, const float* x, float* y, int T, void* st);
// the same over a prompt chunk of C rows at positions *pos0 + t, in two parts around an exchange the caller makes:
// attn_prompt leaves every head's partial in part, in blocks per owner card ([NCARD][C][NQH / NCARD heads][HD + 2]: block k for card
// k); attn_prompt_merge merges this card's block with the others' (recv: [NCARD - 1][C][NQH / NCARD][HD + 2], from card + 1,
// card + 2, ...) and gates them into out ([C][NQH / NCARD][HD])
size_t attn_prompt_block_floats(int C);   // one block of part (one slot of recv)
void attn_prompt(const float* qg, const uint16_t* kc, const uint16_t* vc, const KvPages& g, const int* pos0, const int* cells, const int* n_cells,
                 int card, int C, int r0, int T, float* part, void* st);   // rows r0 .. r0 + T - 1 of the C
// Q-head-sharded prompt attention (g.hshard == 1): computes gated attention for this card's ATT_OWN heads directly
// into out ([C][ATT_OWN][HD]) with zero cross-card attention exchange.
void attn_prompt_local(const float* qg, const uint16_t* kc, const uint16_t* vc, const KvPages& g, const int* pos0, const int* cells,
                       const int* n_cells, int card, int C, int r0, int T, float* out, void* st);
void attn_prompt_merge(const float* own, const float* recv, const float* qg, float* out, int C, int card, void* st);
// the rows of the window's positions this card owns (block j on card j % NCARD) = k/v (both KV heads) rounded to f16, or
// quantized to int8 (g.q8)
void kv_append(const float* k, const float* v, uint16_t* kc, uint16_t* vc, const KvPages& g, int card, int T, const int* pos0, void* st);
// attn_prep (NQH, NKVH) and kv_append in one launch, the same values
void attn_prep_append(float* qg, float* k, const float* v, const float* q_norm, const float* k_norm, uint16_t* kc, uint16_t* vc,
                      const KvPages& g, int card, int T, const int* pos0, float eps, Rope base, void* st);
// cnt[e] += how many of the n picks in topi are expert e (FNX_ROUTE_COUNT's tallies)
void route_count(const int* topi, int n, unsigned* cnt, void* st);
// FNX_PREFETCH_PROBE: guess = the top 10 of T rows of NEXP logits; score: cnt[0..6] += the window's distinct experts
// picked, guessed, both, 1, and with slot_of (the layer's, or null) picked not in a slot, those guessed, guesses wasted
void probe_guess(const float* logits, int T, int* guess, void* st);
void probe_score(const int* topi, const int* guess, int T, const int* slot_of, unsigned long long* cnt, void* st);
// the n picks in order as layer << 16 | expert at trace[*len ..] (up to cap; *len counts on past it): FNX_ROUTE_TRACE
void route_trace(const int* topi, int n, int layer, unsigned* trace, unsigned long long* len, unsigned long long cap, void* st);
// owned positions of a card for a context of n_ctx (the cache's rows per card)
int kv_rows_per_card(int n_ctx);

// per-layer token embedding block (layer 1)
// hsnap [MAXT][9][D]: the history left by keeping only the first n rows (at n - 1), for cutting a window back
void ple_post(float* R, const float* key, const float* value, const float* nk, const float* nq, const float* nc,
              const float* convw, float* hist, float* hsnap, int T, float eps, void* st, float* scratch);   // scratch: 2 T D floats, apart from key

// (router_route, moe_gate_up*, moe_down*, swiglu_h16, swiglu_stacked_q8_1 declared in FNX_SHARED_NS above)
// a decode window's layer with an ExpertCache (model.hpp): the experts router_route's plan listed copied in from RAM to
// their new slots by a grid of the SMs (wide 16-byte reads; the MoE kernels' own reads over the link are latency-bound).
// With jobs, the plan runs here first, a launch of its own (when router_route did not plan)
void moe_cache(int layer, size_t gu_stride, size_t dn_stride, const ExpertCache& ec, int* list, void* st, const Job* jobs = nullptr,
               const int* njobs = nullptr);
// pool p's listed experts (list: device, its count then the experts' ids, each with its slot in ec.slot_of already) from
// their host copies into their slots, one kernel: the arena's fill
void cache_copy(const ExpertCache& ec, int p, const int* list, void* st);
// FNX_ARENA: the arena pool's first `to` slots lent where `from` were (from < to: slots [from, to) lent, their experts
// pointed back at RAM; from > to: slots [to, from) given back empty); the pool's lent count and hand follow
void arena_slots(const ExpertCache& ec, int from, int to, void* st);
// T rows of [gate (ffs) | up (ffs)] -> silu(gate) * up as fp32 rows of ffs (shared expert down LoRA)
void swiglu_stacked_f32(const float* gu, float* out_h, int ffs, int T, void* st);
// Re-route top-TOPK experts from logits [T][NEXP + 1] (after router LoRA) and rebuild Job lists (leaves njobs[1] = 0).
void route_from_logits(const float* logits, int T, int* topi, float* topw, Job* jobs_gu, Job* jobs_down, int* njobs, void* st);
// 3D MoE LoRA over Job / BigJob lists (CUDA-graph-safe, 0 spills):
//   - apply_swiglu_from_gu == true: reads FP32 [gate | up] from x (ldx = 2*in_dim), computes silu(gate)*up in registers.
//   - x_is_f16 == true: reads FP16 activations from x (e.g. prefill p.xh / p.h16).
//   - Adds B_T[e, r, out_dim] * (scales[r] * dot(h, A[e, r, in_dim])) into y[job.out[m] * ldy + 0..out_dim-1].
template <typename JobT>
void lora_moe_jobs_add(const void* x, bool x_is_f16, bool apply_swiglu_from_gu,
                       const JobT* jobs, const int* njobs, int njobs_cap,
                       const void* d_a, const void* d_b_t, const float* d_scales,
                       int in_dim, int out_dim, int rank, int n_expert,
                       float* y, int ldx, int ldy, void* st);
// the weighted sum of the expert rows, read by the ring in place of x when part is not null
struct RingMoe {
    const float* part = nullptr;
    const float* topw = nullptr;
    const float* logits = nullptr;
};

// the sum across the cards (ring; words of two fp16 values and a tag); bufs are this card's receive buffers, peers'
// via P2P
struct Ring {
    int card;
    void* in;            // this card: [2 sets][NCARD - 1 steps][MAXT][N / NCARD + 1] u64
    void* ag;            // this card: [2 sets][MAXT][N] u64
    void* next_in;       // card (card + 1) % NCARD's
    void* next_ag;
    void* peer_in[NCARD] = {};   // every card's `in` (the one-hop sum reads each card's mailbox)
    bool onehop = false;         // NCARD > 2 and fp16 words: one hop for a window's sum (k_ring_a2a), the ring's 2 (NCARD - 1) hops otherwise
    // FNX_PEER (AMD, src/hip/peer.h): the one-hop sum pushed into the other cards' device memory instead of read from host mailboxes. pk: this card's mailbox
    // [2 sets][NCARD sources][MAXT * N / 2] tagged words (fine-grained device memory); peer_pk[d]: card d's
    void* pk = nullptr;
    void* peer_pk[NCARD] = {};
    void* rtr_pk = nullptr;      // dedicated router AllGather mailbox (2 sets x NCARD x MAXT x (NEXP/NCARD) f32 + flags)
    void* peer_rtr_pk[NCARD] = {};
    void* hc_pk = nullptr;       // dedicated sharded-hc_down P2P mailbox (2 sets x NCARD x MAXT x (HS_OWN*65+1) uint4 + flags + sync)
    void* peer_hc_pk[NCARD] = {};
    bool peer = false;
    int pix_peer = -1;   // NCARD == 4 2x2 PIX topology: same-switch PIX partner
    int pxb_peer = -1;   // NCARD == 4 2x2 PIX topology: cross-switch PXB partner
    int hier_mode = 0;   // 0: flat all-to-all; 1: 2-phase PIX-first (-50% PXB); 2: 3-phase PIX-RS/PXB-exch/PIX-AG (-75% PXB)
    // NCARD == 3 NUMA-aware socket-local hierarchical reduction (e.g. V100 [S1] + 2x P100 [S2], zero CUDA peer calls):
    //   hier3_role: 0 = flat, 1 = remote_root (singleton socket), 2 = local_leader (pair socket), 3 = local_leaf (pair socket)
    int hier3_role = 0;
    int hier3_peer = -1;
    void* s2_local = nullptr;   // Node-B local mapped host buffer: [2 sets][2 slots][MAXT * NP] u64 (leaf<->leader)
    void* upi_xchg = nullptr;   // Node-A local mapped host buffer: [2 sets][2 slots][MAXT * NP] u64 (root<->leader)
    unsigned* err;       // bit 1: a peer's value never came; bit 2: a NaN or inf (on the fp16 ring: a value past its
                         // range); bit 4: an hc read's grid barrier timed out; bit 16: a NaN or inf among the head's
                         // logits (the window's argmax)
    bool f32 = false;    // fp32 words (buffers sized for them) instead of fp16 pairs
    int rows = MAXT;     // the row capacity the buffers were sized for
    // a ring for chunk-sized sums (plain fp16 words and a flag per block and hop): this card's flags and the next's
    unsigned* flags = nullptr;
    unsigned* next_flags = nullptr;
};
size_t ring_flag_words();
// the ring's buffers for a capacity of `rows` rows (fp32 words): words of in, of ag
size_t ring_in_words(int rows);
size_t ring_ag_words(int rows);
// the tag: *tag * 256 + call + 1, with *tag in device memory (one value per window) and call < 255 per window: a
// call of 255 or more would carry into the next tag's field and match that exchange's words (ring_call_check)
constexpr int RING_CALLS = 255;
// a window: two calls a layer (2 l, 2 l + 1); a prompt chunk the same on its own tag, and 128 + l on its groups' tags
static_assert(2 * NL <= 128 && 128 + NL <= RING_CALLS, "the ring calls of a window or a prompt chunk do not fit the tag's call field");
inline void ring_call_check(int call, const char* who) {
    if (call < 0 || call >= RING_CALLS)
        throw std::runtime_error(std::string(who) + ": ring call " + std::to_string(call) + " outside 0.." + std::to_string(RING_CALLS - 1));
}
// with m.part set, this card's addend is the experts' weighted sum (written into x with the result)
void ring_sum(const Ring& r, float* x, int T, const unsigned* tag, int call, void* st, const RingMoe& m = {});
// 2-chunk MoE down <-> ring_sum overlap (MG14, CUDA PLX P2P exact-FP32): AllReduces half 0 ([0, N/2)) or
// half 1 ([N/2, N)) directly from 2-chunk packed m.part using disjoint payload/doorbell/sync slots in r.pk.
void ring_sum_half(const Ring& r, float* x, int T, const unsigned* tag, int call, int half, void* st, const RingMoe& m);

// Stream-parallel sharded-hc_down Hyper-Connections (MG14, CUDA PLX P2P, Qwen4 TP2/TP4):
size_t hc_mailbox_bytes();
bool hc_down_shard_on(int T);
void hc_read_sharded(float* R, const float* bo_prev, const float* inj_prev, const float* w_norm, const Q8S& w_down,
                     const Q8S& w_up, const uint16_t* w_inj, float eps, float* mixed, float* inject, float* scratch,
                     const Ring& r, const unsigned* tag, int hc_call, int T, void* st, void* q8 = nullptr);

#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
// Total bytes for Ring::pk (exact-FP32 payload + per-src doorbells + multi-CTA sync + MG11 producer/HC-fusion counters)
constexpr size_t ring_pk_max_moe_tiles() { return (size_t) ((N + 31) / 32); }
constexpr size_t ring_pk_total_bytes() {
    constexpr size_t base = (size_t) 2 * NCARD * MAXT * (N / 2) * sizeof(unsigned long long);
    constexpr size_t flags_and_sync = ((size_t) 2 * NCARD * MAXT + 24u + 4u + (size_t) 2 * ring_pk_max_moe_tiles()) * 32u * sizeof(unsigned);
    return base + flags_and_sync;
}
#endif

#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
// MG11: Producer-epilogue direct exact-FP32 P2P push + fused receive-reduce into k_hc_v3 / k_hc_v2 prologue
void q8s_gemv_push(const Q8S& w, int rows, int cols, const void* y, int T, const Ring& r, const unsigned* tag, int call, void* st);
bool moe_down_push_supported(const DW& A, int T);
void moe_down_push(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const float* gu, float* part,
                   const Ring& r, const unsigned* tag, int call, const RingMoe& m, void* st, bool pre_hq = false);
void hc_read_fused_ring(float* R, float* bo, const float* inj_prev, const float* w_norm, const Q8S& w_down,
                        const Q8S& w_up, const uint16_t* w_inj, float eps, float* mixed, float* inject, float* scratch,
                        const Ring& r, const unsigned* tag, int call, int T, void* st, void* q8 = nullptr);
#endif

// Row-sharded exact FP32 router + 1-hop P2P AllGather (dedicated mailbox r.rtr_pk, 0-ULP bit-exact with full FP32)
size_t rtr_mailbox_bytes();
void router_route_sharded(const float* W_shard, int r0, int nr, const float* x, float* logits, int T,
                          int* topi, float* topw, Job* jobs_gu, Job* jobs_dn, int* njobs,
                          const Ring& r, const unsigned* tag, int rtr_layer, void* st,
                          const ExpertCache* ec = nullptr, int layer = -1, int* list = nullptr,
                          const Q8S* sh_gu = nullptr, int sh_rows = 0, const void* sh_y = nullptr, float* sh_out = nullptr);

// R += bo * 2 sigmoid(inj / HC) per stream: a pending write applied on its own (before the PLE block)
void hc_write(float* R, const float* bo, const float* inj, int T, void* st);

// y[r] = x[r] / sqrt(mean(x[r]^2) + eps) * w for rows of n
void rms_norm_rows(const float* x, const float* w, float* y, int rows, int n, float eps, void* st);
// the draft layer's input: R[t][c] = h[t][c] + e[t] for each of the HC streams (h rows of D, e rows of N)
void add_streams(const float* h, const float* e, float* R, int T, void* st);

// pull [p, p + bytes) into L2
void l2_prefetch(const void* p, size_t bytes, void* st);
// (q8s_gemv_segs, q8s_gemv_f32 declared in FNX_SHARED_NS above)

// device-to-device copies in one launch: jobs (device memory) of 16-byte aligned pointers and lengths
struct CopyJob {
    void* dst;
    const void* src;
    size_t bytes;
};
void copy_many(const CopyJob* jobs, int n, void* st);

// argmax over this card's vocab slice: best[t] = (value, index + v0). keys: MAXT words, zeroed once (left at zero).
// err bit 16: a logit was NaN or inf
void argmax(const float* logits, int rows, int T, int v0, float* best_v, int* best_i, unsigned long long* keys, unsigned* err, void* st);
// the sampler's penalties on one row of n logits, in place, as top_tokens applies them: pen = {count k, k indexes into
// the row, their k counts}, par = {repeat, freq, present}
void penalize_row(float* row, int n, const int* pen, const float* par, void* st);
// the sampler's candidates: per row t < T of logits (n of this card's vocabulary from token v0), the row's penalties
// applied in place (pen_tok / pen_cnt: pen_n[t] tokens and their counts at row t * pen_stride), then its TOPK_N highest
// into out_v / out_i (logit descending, id ascending on ties, however many tie); err bit 16: a logit was NaN or inf
// before the penalties
constexpr int TOPK_N = 64;
void top_tokens(float* logits, int n, int T, int v0, const int* pen_tok, const int* pen_cnt, const int* pen_n, int pen_stride,
                const float* pen_par, float* out_v, int* out_i, unsigned* err, void* st);   // pen_par: per row repeat, freq, present

}  // namespace fnx
