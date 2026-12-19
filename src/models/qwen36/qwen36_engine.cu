// src/models/qwen36/qwen36_engine.cu - strata-q36: the engine path for Qwen3.6-35B-A3B (GGUF architecture qwen35moe),
// NEW-MODELS-PLAN.md T1.  A driver of its own beside Flash-Next's (generate/verify/prefill stay untouched, so the
// Flash-Next identity gate cannot move), built from Strata's kernels:
//
//   * weights straight from the GGUF: dense Q8_0 / K-quant matrices in their blocks (native MMVQ), the 1-D tensors and
//     the F32 projections (ssm_alpha/beta, the router, the shared-expert gate) as f32, the routed experts repacked at
//     load into native expert blobs [gate | up | down] per (layer, expert) for `native_expert_grouped`;
//   * the plain pre-norm residual layer driver: x += mixer(rms(x) * attn_norm); x += moe(rms(x) * post_attention_norm);
//   * GDN: fused conv + L2 and the fused step with the SiLU-gated norm (per token, the state carried);
//   * attention without an indexer: dense, 16 query heads over 2 KV heads, split-K over 256-cell chunks with a
//     log-sum-exp merge, causal for a batch of queries (the prompt) and for one (decode);
//   * MoE: the native router (256 / top-8), the experts grouped per expert on the device (one weight read per expert
//     for the whole batch), the shared expert with its sigmoid gate, the native combine;
//   * the prompt read in chunks of --chunk tokens through the same driver (batched matmuls, ncols <= 8 per launch);
//   * decode one token at a time from a captured graph (positions on the device), or with --no-graph eagerly.
//
// Modes: --serve (serve/server.py's engine protocol: READY / GEN / T / DONE / STOP / PP), --tokens IDS [--n N]
// [--force IDS] [--dump-full-logits F] (tools/qwen35/kl.py's reference interface), --bench-pp N / --bench-tg N.
//
// MR-5: this file is src/qwen35/q36_engine.cu moved, line for line (the split's line map is
// refactor-baseline/mr5_split.py).  The model definition is src/models/model_types.hpp, the Inkling 2 loader and
// forward are src/models/inkling2/, and the allocation, KV geometry, expert streamer, blob cache and slot table are
// src/memory/.  The kernels, Engine, placement and the backend adapter stay together in this translation unit:
// Engine's 5,000-line definition is inline in the struct and every hot helper below is called through it, so a
// cut here would not be a move.

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/dequant.hpp"
#include "strata/models/backends.hpp"
#include "strata/models/qwen36.hpp"
#include "strata/runtime/backend.hpp"
#include "strata/runtime/driver.hpp"
#include "strata/runtime/registry.hpp"
#include "strata/runtime/serve.hpp"
#include <unordered_map>
#include <thread>
#include "strata/core/emulate.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/qwen35/engine.hpp"
#include "strata/qwen35/sampling.hpp"
#include "q36_kernels.cuh"
#if defined(STRATA_Q36_CPU_POOL)
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#endif
#if defined(STRATA_Q36_HAVE_VISION)
#include "strata/vision/encoder_cuda.hpp"
#include "strata/vision/encoder_region.hpp"
#include "strata/vision/mmproj.hpp"
#include "strata/vision/preprocess.hpp"
#endif

#include <cublas_v2.h>
#if !defined(STRATA_USE_HIP)
#include <algorithm>
#include "q36_gdn_tc.cuh"
#include "q36_fa2q.cuh"   // P-1: k_fa2q_prompt (STRATA_Q36_FA2Q)   // R2: the tensor-core delta-rule scan (STRATA_Q36_GDN_TC)
#endif
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if !defined(STRATA_USE_HIP)
#include <mma.h>
#endif
#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
#define ROCBLAS_BETA_FEATURES_API
#include <rocblas/rocblas.h>
#endif

#include <algorithm>
#include <cctype>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <array>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>
#if defined(_M_X64) || defined(__x86_64__)
#include <emmintrin.h>   // WH1: _mm_pause in the handoff's routing-flag spin (STRATA_Q36_HO_FAST)
#endif

void q36_swiglu_q8mmq(const float* gu, void* y, int64_t rows, int64_t n_ff, int lay, cudaStream_t st);   // q36_swq.cu (TP2)

// MR-5: the modules this translation unit's code moved to (see the note above), included by the same -I source root
#include "strata/runtime/cli.hpp"        // runtime::model_path (the backend lookup's --model)
#include "memory/alloc.hpp"
#include "memory/blob_store.hpp"
#include "memory/detail.hpp"
#include "memory/kv.hpp"
#include "memory/residency.hpp"
#include "memory/transfer.hpp"
#include "models/inkling2/inkling2.hpp"
#include "models/model_types.hpp"

namespace {

namespace K = strata::kernels;
namespace MMQ = strata::prefill::mmq;


// MR-5: the names the moved definitions had in this file.  Every call site below is unchanged.
using strata::models::expert_blob;
using strata::models::kMmqTail;
using strata::models::Layer;
using strata::models::Mat;
using strata::models::Mix;
using strata::models::Model;
using strata::memory::Clock;
using strata::memory::dalloc;
using strata::memory::dalloc_t;
using strata::memory::ExpertStreamer;
using strata::memory::kv_alloc;
using strata::memory::kv_bytes;
using strata::memory::kv_cfg;
using strata::memory::kv_dot8;
using strata::memory::kv_name;
using strata::memory::kv_qb;
using strata::memory::kv_ram;
using strata::memory::kv16;
using strata::memory::kvq8;
using strata::memory::KvCfg;
using strata::memory::KvMode;
using strata::memory::KvRam;
using strata::memory::KV_F16;
using strata::memory::KV_F32;
using strata::memory::KV_Q8;
using strata::memory::ms_since;
namespace blobcache = strata::memory::blobcache;

#if defined(_WIN32)
#include <psapi.h>   // K32GetProcessMemoryInfo (the summary's page faults)
#endif
/// SP1 (Q36-S), STRATA_Q36_GGML_MOE=<q36_ggml_moe.dll>: the prompt's expert GEMMs (MUL_MAT_ID, SwiGLU, MUL_MAT_ID) on a current
/// llama.cpp's ggml through that DLL (src/qwen35/q36_ggml_moe.cpp); the outputs in entry order t * K + k (no sorted rows)
struct Q36MoeArgs {
    int version;
    int type_gu, type_d;
    const void* w_gu;
    const void* w_d;
    size_t gu_row_bytes, d_row_bytes, expert_stride;
    int n_expert, n_embd, n_ff, k_used;
    int64_t n_tok;
    const float* x;
    const int32_t* ids;
    float* gu_out;
    float* h_out;
    float* out;
};
using q36moe_run_fn = int (*)(const Q36MoeArgs*);
q36moe_run_fn q36_ggml_moe() {
    static q36moe_run_fn fn = [] () -> q36moe_run_fn {
        const char* path = std::getenv("STRATA_Q36_GGML_MOE");
        if (!path || !path[0] || path[0] == '0') return nullptr;
        if (path[0] == '1' && path[1] == 0) path = std::getenv("STRATA_Q36_GGML_MOE_PATH");   // (=1: the path from there)
        if (!path || !path[0]) return nullptr;
#if defined(_WIN32)
        HMODULE h = LoadLibraryExA(path, nullptr, 0x00000008 /* LOAD_WITH_ALTERED_SEARCH_PATH */);
        if (!h) { std::fprintf(stderr, "slenderengine: STRATA_Q36_GGML_MOE: cannot load %s\n", path); std::exit(1); }
        auto init = (int (*)(int)) (void*) GetProcAddress(h, "q36moe_init");
        auto run = (q36moe_run_fn) (void*) GetProcAddress(h, "q36moe_run");
        int dev = 0;
        cudaGetDevice(&dev);
        if (!init || !run || init(dev) != 0) { std::fprintf(stderr, "slenderengine: STRATA_Q36_GGML_MOE: %s did not start\n", path); std::exit(1); }
        std::fprintf(stderr, "slenderengine: STRATA_Q36_GGML_MOE: prompt experts on %s\n", path);
        return run;
#else
        return nullptr;
#endif
    }();
    return fn;
}
/// V-TRIM (Q36-V, STRATA_Q36_TRIM=1): a host expert range out of the process's working set. The blob cache is a read-only
/// file mapping, so its pages go to the standby list with nothing written and come back from the cache file (or standby)
/// on the next read. Only whole pages inside the range, so a neighbour's pages stay.
static void q36_fault_mark(const char* where) {   // STRATA_Q36_FAULTS=1: the process's page faults so far
#if defined(_WIN32)
    static const bool on = [] { const char* v = std::getenv("STRATA_Q36_FAULTS"); return v && v[0] == '1'; }();
    if (!on) return;
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof(pmc);
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
        std::fprintf(stderr, "slenderengine: faults %s: %lu, working set %.2f GiB\n", where, (unsigned long) pmc.PageFaultCount,
                     pmc.WorkingSetSize / 1073741824.0);
#else
    (void) where;
#endif
}
static void q36_trim_range(const uint8_t* p, size_t n) {
#if defined(_WIN32)
    const uintptr_t pg = 4096, a = ((uintptr_t) p + pg - 1) & ~(pg - 1), b = ((uintptr_t) p + n) & ~(pg - 1);
    if (b > a) (void) VirtualUnlock((LPVOID) a, (SIZE_T) (b - a));   // pages not locked: removed from the working set
#else
    (void) p;
    (void) n;
#endif
}
/// V-TRIM: experts that just left VRAM, read ahead from the cache file (asynchronous I/O into the standby list), so the CPU
/// pool's first use of them is a soft fault, not a read from the SSD.
static void q36_prefetch_ranges(const std::vector<std::pair<const uint8_t*, size_t>>& r) {
#if defined(_WIN32)
    if (r.empty()) return;
    std::vector<WIN32_MEMORY_RANGE_ENTRY> e;
    e.reserve(r.size());
    for (const auto& [p, n] : r) e.push_back({(PVOID) p, (SIZE_T) n});
    (void) PrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) e.size(), e.data(), 0);
#else
    (void) r;
#endif
}
#if defined(_WIN32)
extern "C" __declspec(dllimport) unsigned long long __stdcall SetThreadAffinityMask(void* thread, unsigned long long mask);
extern "C" __declspec(dllimport) void* __stdcall GetCurrentThread();
extern "C" __declspec(dllimport) int __stdcall SetThreadPriority(void* thread, int priority);
#endif
/// STRATA_Q36_HO_PIN=<logical processor> / "host" (the pool's planned host core) and STRATA_Q36_HO_PRIO=1 (above normal):
/// the calling thread's placement, for the handoff worker (it runs a share of the pool's jobs itself)
void q36_pin_worker(const char* who) {
#if defined(_WIN32)
    if (const char* v = std::getenv("STRATA_Q36_HO_PIN")) {
#if defined(STRATA_Q36_CPU_POOL)
        const int lp = std::strcmp(v, "host") == 0 ? strata::kernels::cpu::planned_host_core() : std::atoi(v);
#else
        const int lp = std::atoi(v);
#endif
        if (lp >= 0 && lp < 64) {
            const unsigned long long old = SetThreadAffinityMask(GetCurrentThread(), 1ull << lp);
            std::fprintf(stderr, "slenderengine: %s pinned to logical processor %d (%s)\n", who, lp, old ? "ok" : "failed");
        }
    }
    if (const char* v = std::getenv("STRATA_Q36_HO_PRIO"); v && v[0] == '1') SetThreadPriority(GetCurrentThread(), 1);
#else
    (void) who;
#endif
}


constexpr int kThreads = 256;
constexpr int kChunkCells = 256;   // attention split-K chunk
constexpr int kConvTile = 16;     // tokens per block of the prompt conv (k_conv_seq tile mode)

// ------------------------------------------------------------------------------------------------ small kernels
__device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }
__device__ __forceinline__ float sigm(float v) { return 1.0f / (1.0f + expf(-v)); }
__device__ __forceinline__ float softplus(float v) { return v > 20.f ? v : log1pf(expf(v)); }

__device__ float block_sum(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}
__device__ float block_max(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}
/// One value of an 8-bit KV row (see kv_mode): blocks of qb values (32: llama.cpp's q8_0; 256: int8, one scale per
/// cell row) as int8 with the f16 scale amax / 127.  Thread i writes value i, the first thread of a block its scale.
/// Every thread of the block (qb 256: of the thread block, sh its kThreads floats) must call it.
__device__ __forceinline__ void q8_store(int8_t* row, __half* scales, int i, float v, int qb, float* sh) {
    float amax = fabsf(v);
    if (qb == 32)
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 32));
    else
        amax = block_max(amax, sh);
    const float d = amax / 127.f;
    row[i] = (int8_t) roundf(d != 0.f ? v / d : 0.f);
    if (i % qb == 0) scales[i / qb] = __float2half(d);
}

/// y[r] = rms(x[r]) * w, one block per row of n.
__global__ void k_rms(const float* x, const float* w, float* y, int n, float eps) {
    __shared__ float sh[kThreads];
    const float* xr = x + (size_t) blockIdx.x * n;
    float* yr = y + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * w[i];
}
/// x[r] += y[r]; h[r] = rms(x[r]) * w (one block per row of n): the residual add and the next norm in one launch.
/// out[r * ld_out + i] = rms(x[r * ldx + ..]) * w (one block per row of n): a norm into a slice of a wider row.
__global__ void k_rms_ld(const float* x, int ldx, const float* w, float* out, int ld_out, int n, float eps) {
    __shared__ float sh[kThreads];
    const float* xr = x + (size_t) blockIdx.x * ldx;
    float* yr = out + (size_t) blockIdx.x * ld_out;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * w[i];
}
__global__ void k_add_rms(float* x, const float* y, const float* w, float* h, int n, float eps) {
    __shared__ float sh[kThreads];
    float* xr = x + (size_t) blockIdx.x * n;
    const float* yr = y + (size_t) blockIdx.x * n;
    float* hr = h + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i] + yr[i];
        xr[i] = v;
        s += v * v;
    }
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) hr[i] = xr[i] * r * w[i];
}
/// The MoE block's end for one token row (block per row): x += sum_k w_k part_k (in pick order, FMA after the first
/// product, as native_moe_combine) + sigmoid(sgate) * shared; then, with `wn`, h = rms(x) * wn (the next layer's
/// attention norm).  Replaces combine + gate + add + rms.
__global__ void k_moe_out(float* x, const float* parts, const int32_t* prow, const float* wts, int K_,
                          const float* shared, const float* sgate, int sg_stride, const float* wn, float* h, int n,
                          float eps) {
    __shared__ float sh[kThreads];
    __shared__ const float* pk[16];
    const int t = blockIdx.x;
    float* xr = x + (size_t) t * n;
    if (threadIdx.x < K_)   // pick k's row: t * K + k, or its sorted row (`prow`, the prompt's MMQ order)
        pk[threadIdx.x] = parts + (size_t) (prow ? prow[t * K_ + threadIdx.x] : t * K_ + threadIdx.x) * n;
    __syncthreads();
    const float* wr = wts + (size_t) t * K_;
    const float gs = sigm(sgate[(size_t) t * sg_stride]);
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float acc = wr[0] * pk[0][i];
        for (int k = 1; k < K_; ++k) acc = fmaf(wr[k], pk[k][i], acc);
        acc += gs * shared[(size_t) t * n + i];
        const float v = xr[i] + acc;
        xr[i] = v;
        s += v * v;
    }
    if (wn == nullptr) return;
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) h[(size_t) t * n + i] = xr[i] * r * wn[i];
}
/// P-1 (STRATA_Q36_MOE_OUT2=1): k_moe_out for the prompt with K and n / kThreads fixed at compile time: the same element
/// ownership (i = threadIdx.x + j * kThreads), the same per-element arithmetic and order and the same block_sum, so the same
/// bits; every load of a thread (KK expert rows, the shared expert and x, NI elements each) is issued before the first
/// sum, where the runtime-K loop kept about one row's load in flight at a time.
template <int KK, int NI>
__global__ void __launch_bounds__(kThreads) k_moe_out2(float* x, const float* parts, const int32_t* prow, const float* wts,
                                                       const float* shared, const float* sgate, int sg_stride,
                                                       const float* wn, float* h, float eps) {
    constexpr int n = NI * kThreads;
    __shared__ float sh[kThreads];
    const int t = blockIdx.x;
    float* xr = x + (size_t) t * n;
    const float* pk[KK];
#pragma unroll
    for (int k = 0; k < KK; ++k) pk[k] = parts + (size_t) (prow ? prow[t * KK + k] : t * KK + k) * n;
    const float* wr = wts + (size_t) t * KK;
    float wk[KK];
#pragma unroll
    for (int k = 0; k < KK; ++k) wk[k] = wr[k];
    const float gs = sigm(sgate[(size_t) t * sg_stride]);
    float pv[NI][KK], sv[NI], xv[NI];
#pragma unroll
    for (int j = 0; j < NI; ++j) {
        const int i = threadIdx.x + j * kThreads;
#pragma unroll
        for (int k = 0; k < KK; ++k) pv[j][k] = ::__ldcs(pk[k] + i);
        sv[j] = shared[(size_t) t * n + i];
        xv[j] = xr[i];
    }
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < NI; ++j) {
        float acc = wk[0] * pv[j][0];
#pragma unroll
        for (int k = 1; k < KK; ++k) acc = fmaf(wk[k], pv[j][k], acc);
        acc += gs * sv[j];
        const float v = xv[j] + acc;
        xr[threadIdx.x + j * kThreads] = v;
        xv[j] = v;
        s += v * v;
    }
    if (wn == nullptr) return;
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
#pragma unroll
    for (int j = 0; j < NI; ++j) {
        const int i = threadIdx.x + j * kThreads;
        h[(size_t) t * n + i] = xv[j] * r * wn[i];
    }
}
/// GDN alpha and beta for T <= 8 rows in one launch, their epilogues applied: rows [0, HV) of the output are
/// softplus(alpha . x + dt) * ssm_a, rows [HV, 2 HV) sigmoid(beta . x).  Warp per row (grid (ceil(2 HV / 8), T)).
__global__ void k_gdn_ab(const float* Wa, const float* Wb, const float* x, const float* dt, const float* ssm_a,
                         float* alpha, float* beta, int n_in, int HV) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int o = blockIdx.x * 8 + warp;
    if (o >= 2 * HV) return;
    const bool isb = o >= HV;
    const int r = isb ? o - HV : o;
    const float4* wr = (const float4*) ((isb ? Wb : Wa) + (size_t) r * n_in);
    const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
    float acc = 0.f;
    for (int i = lane; i < n_in / 4; i += 32) {
        const float4 a = wr[i], b = xr[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane != 0) return;
    if (isb) beta[(size_t) blockIdx.y * HV + r] = sigm(acc);
    else alpha[(size_t) blockIdx.y * HV + r] = softplus(acc + dt[r]) * ssm_a[r];
}
__global__ void k_add(float* x, const float* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}
__global__ void k_swiglu(const float* g, const float* u, float* h, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = silu(g[i]) * u[i];
}
/// y[t][o] = W[o] . x[t] for f32 W [n_out][n_in], n_in a multiple of 128: one warp per row, float4 loads, 8 rows per
/// block (grid (ceil(n_out / 8), T)).
__global__ void k_gemv_f32(const float* W, const float* x, float* y, int n_in, int n_out) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int o = blockIdx.x * 8 + warp;
    if (o >= n_out) return;
    const float4* wr = (const float4*) (W + (size_t) o * n_in);
    const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
    float acc = 0.f;
    for (int i = lane; i < n_in / 4; i += 32) {
        const float4 a = wr[i], b = xr[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane == 0) y[(size_t) blockIdx.y * n_out + o] = acc;
}
/// R9 (STRATA_Q36_GEMV_ILP=1): k_gemv_f32 for n_in = NIN known at compile time: a lane's NIN / 128 float4 pairs loaded
/// first, then summed in k_gemv_f32's order (the same bits), so the loads overlap instead of one dependent chain a lane.
template <int NIN>
__global__ void k_gemv_f32_ilp(const float* W, const float* x, float* y, int n_out) {
    constexpr int IT = NIN / 4 / 32;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int o = blockIdx.x * 8 + warp;
    if (o >= n_out) return;
    const float4* wr = (const float4*) (W + (size_t) o * NIN);
    const float4* xr = (const float4*) (x + (size_t) blockIdx.y * NIN);
    float4 a[IT], b[IT];
#pragma unroll
    for (int k = 0; k < IT; ++k) {
        a[k] = wr[lane + 32 * k];
        b[k] = xr[lane + 32 * k];
    }
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < IT; ++k) acc += a[k].x * b[k].x + a[k].y * b[k].y + a[k].z * b[k].z + a[k].w * b[k].w;
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane == 0) y[(size_t) blockIdx.y * n_out + o] = acc;
}
unsigned rows8(int n) { return (unsigned) ((n + 7) / 8); }
/// GDN gate / beta in place for T rows of HV: alpha -> softplus(alpha + dt) * ssm_a, beta -> sigmoid(beta).
__global__ void k_gdn_gb(float* alpha, const float* dt, const float* ssm_a, float* beta, int HV, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= HV * T) return;
    const int h = i % HV;
    alpha[i] = softplus(alpha[i] + dt[h]) * ssm_a[h];
    beta[i] = sigm(beta[i]);
}
/// sh[t] *= sigmoid(gate[t]) (the shared expert's scalar gate), rows of n.
__global__ void k_gate_rows(float* sh, const float* gate, int n, int T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) n * T) return;
    sh[i] *= sigm(gate[i / n]);
}

/// The 8-bit cache in segments (STRATA_Q36_KV_RAM, see kv_ram): a layer's cells in segments of `seg` cells, segment s
/// at k[s] / v[s] (device pointers: VRAM for the window's segments, host-mapped memory past it), each laid out as the
/// contiguous cache with seg in place of ctx: [HKV][seg][HD] int8 values, then [HKV][seg][HD / qb] f16 scales.
/// k == nullptr: the contiguous cache.
struct KvTab {
    int8_t* const* k = nullptr;
    int8_t* const* v = nullptr;
    int shift = 0;   // log2(seg)
};
/// cell (kvh, pos)'s values and scales: in the segment table, or in the contiguous cache at base (ctx cells)
__device__ __forceinline__ int8_t* kv_row(int8_t* base, int8_t* const* tab, int shift, int kvh, int pos, int HKV, int ctx,
                                          int HD, int qb, __half** sc) {
    if (tab == nullptr) {
        const size_t cell = (size_t) kvh * ctx + pos;
        *sc = (__half*) (base + (size_t) HKV * ctx * HD) + cell * (HD / qb);
        return base + cell * HD;
    }
    const int seg = 1 << shift;
    int8_t* sb = tab[pos >> shift];
    const size_t cell = (size_t) kvh * seg + (pos & (seg - 1));
    *sc = (__half*) (sb + (size_t) HKV * seg * HD) + cell * (HD / qb);
    return sb + cell * HD;
}

/// Batch rows (several sessions decoded in one window, one token each): row t reads and writes the cache of session
/// slot[t] at cell[t]; its rotary position is cell[t] + delta[t].  Every field null: one session, the rows are its
/// consecutive cells *pos0 + t (the prompt, a verify window, a decode step).
struct RowSel {
    const int32_t* cell = nullptr;   // device [T]
    const int32_t* slot = nullptr;   // device [T]
    const int32_t* delta = nullptr;  // device [T]
    float* const* kc = nullptr;      // device [n_sessions]: this layer's K / V base of each session (f32 or f16
    float* const* vc = nullptr;      // cells, see kv16: the kernels cast to their element type)
};

/// The KV cache's element: f32, or f16 (STRATA_Q36_KV_F16, the default: half the VRAM per cell; the prompt's
/// attention GEMMs took FP16 operands already, so a prompt's arithmetic is unchanged and only decode reads rounded K/V)
__device__ __forceinline__ float kv_ld(float x) { return x; }
__device__ __forceinline__ float kv_ld(__half x) { return __half2float(x); }
__device__ __forceinline__ void kv_st(float& d, float v) { d = v; }
__device__ __forceinline__ void kv_st(__half& d, float v) { d = __float2half(v); }

/// The attention layer's per-token preparation for T rows at positions *pos0 + t: q (from the [q | gate] pairs) and k
/// RMS-normed per head with their weights, NEOX RoPE over the first n_rot dims, k / v into the cache, the gate kept.
/// Rotary position of a cell: the cell itself (text) plus *rdelta (what the pictures before a text run did not use
/// of their cells, see mrope), or, with `mtab` (a request's prompt cells, device int32 [cell][3] = t, h, w), the
/// interleaved M-RoPE position (llama.cpp's IMROPE with sections 11 / 11 / 10: pair p takes stream p % 3).
/// grid (H + HKV, T), block 256 (HD <= 256).
template <class KT>
__global__ void k_attn_prep(const float* qg, const float* kx, const float* vx, const float* qw, const float* kw,
                            float* q, float* gate, KT* kc, KT* vc, int H, int HKV, int HD, int n_rot,
                            const int32_t* pos0, int ctx, float base, float eps, const int32_t* rdelta,
                            const int32_t* mtab, RowSel rs, int qb = 32, KvTab kt = KvTab()) {
    __shared__ float sh[kThreads];
    __shared__ float buf[256];
    const int head = blockIdx.x, t = blockIdx.y;
    const int pos = rs.cell ? rs.cell[t] : *pos0 + t;
    const int dl = rs.delta ? rs.delta[t] : (rdelta ? *rdelta : 0);
    if (rs.kc) {
        kc = (KT*) rs.kc[rs.slot[t]];
        vc = (KT*) rs.vc[rs.slot[t]];
    }
    const bool isq = head < H;
    const float* src = isq ? qg + ((size_t) t * H + head) * 2 * HD : kx + ((size_t) t * HKV + head - H) * HD;
    const int i = threadIdx.x;
    const float v0 = i < HD ? src[i] : 0.f;
    const float s = block_sum(v0 * v0, sh);
    const float r = rsqrtf(s / (float) HD + eps);
    if (i < HD) buf[i] = v0 * r * (isq ? qw[i] : kw[i]);
    __syncthreads();
    if (i >= HD) return;
    float v = buf[i];
    const int half = n_rot / 2;
    if (i < n_rot) {
        const int p = i < half ? i : i - half;
        const int rp = mtab ? ::__ldg(mtab + (size_t) pos * 3 + p % 3) : pos + dl;
        const float theta = (float) rp * powf(base, -2.0f * (float) p / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        v = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    if (isq) {
        q[((size_t) t * H + head) * HD + i] = v;
        gate[((size_t) t * H + head) * HD + i] = qg[((size_t) t * H + head) * 2 * HD + HD + i];
    } else {
        const int kh = head - H;
        const size_t cell = (size_t) kh * ctx + pos;
        if constexpr (std::is_same<KT, int8_t>::value) {
            // q8_0 cells (see kv_mode): the values, then the scales of every cell after a layer's values (or the
            // segment's, see KvTab)
            if (kt.k) {
                __half *ks, *vs;
                int8_t* kr = kv_row(nullptr, kt.k, kt.shift, kh, pos, HKV, ctx, HD, qb, &ks);
                int8_t* vr = kv_row(nullptr, kt.v, kt.shift, kh, pos, HKV, ctx, HD, qb, &vs);
                q8_store(kr, ks, i, v, qb, sh);
                q8_store(vr, vs, i, vx[((size_t) t * HKV + kh) * HD + i], qb, sh);
            } else {
                __half* ks = (__half*) (kc + (size_t) HKV * ctx * HD);
                __half* vs = (__half*) (vc + (size_t) HKV * ctx * HD);
                q8_store(kc + cell * HD, ks + cell * (HD / qb), i, v, qb, sh);
                q8_store(vc + cell * HD, vs + cell * (HD / qb), i, vx[((size_t) t * HKV + kh) * HD + i], qb, sh);
            }
        } else {
            kv_st(kc[cell * HD + i], v);
            kv_st(vc[cell * HD + i], vx[((size_t) t * HKV + kh) * HD + i]);
        }
    }
}

/// Split-K attention, one block per (chunk of 256 cells, query row): query row qi = t * H + h (t from t0) sees the
/// cells [0, *pos0 + t].  Writes the chunk's partial accumulator, max and sum; chunks past the query's cells write
/// nothing (the merge stops before them).  grid (n_chunk, n_rows), block 256, HD == 256.
template <class KT>
__global__ void k_attn_part(const float* q, const KT* kc, const KT* vc, const int32_t* pos0, int t0, int H,
                            int HKV, int ctx, float scale, int n_chunk, float* pacc, float* pm, float* pl, RowSel rs,
                            int gmin = 0) {
    constexpr int HD = 256;
    __shared__ float qs[HD], sc[kChunkCells], sh[kThreads];
    const int c = blockIdx.x, row = blockIdx.y;
    const int t = t0 + row / H, h = row % H, kvh = h / (H / HKV);
    const int npos = (rs.cell ? rs.cell[t] : *pos0 + t) + 1;
    if (gmin > 0 && (npos + kChunkCells - 1) / kChunkCells >= gmin) return;   // k_attn_part_g's row (graph mode)
    if (rs.kc) {
        kc = (const KT*) rs.kc[rs.slot[t]];
        vc = (const KT*) rs.vc[rs.slot[t]];
    }
    const int p0 = c * kChunkCells;
    if (p0 >= npos) return;
    const int j = threadIdx.x;
    qs[j] = q[((size_t) t * H + h) * HD + j];
    __syncthreads();
    const int p = p0 + j;
    float s = -INFINITY;
#if defined(STRATA_USE_HIP)
    // the scores with coalesced K reads: each 32-lane group takes one cell at a time, every lane 8 of its 256 values
    // (one 16-byte load of an f16 cache row, two of an f32 one), summed across the group; cell c's score lands in
    // thread c's register through the shared buffer. (One thread per cell walking its own row read 512-byte strided
    // addresses across a wavefront.) Same products, summed in a different order.
    {
        const int lane = j & 31, grp = j >> 5, n_grp = kChunkCells / 32;
        const int n = min(kChunkCells, npos - p0);
        float qv[8];
        for (int i = 0; i < 8; ++i) qv[i] = qs[lane * 8 + i];
        for (int c = grp; c < n; c += n_grp) {
            const KT* kp = kc + ((size_t) kvh * ctx + p0 + c) * HD + lane * 8;
            float a = 0.f;
            for (int i = 0; i < 8; ++i) a += qv[i] * kv_ld(kp[i]);
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor(a, o, 32);
            if (lane == 0) sc[c] = a * scale;
        }
        __syncthreads();
        if (j < n) s = sc[j];
        __syncthreads();
    }
#else
    if (p < npos) {
        const KT* kp = kc + ((size_t) kvh * ctx + p) * HD;
        float a = 0.f;
        for (int i = 0; i < HD; ++i) a += qs[i] * kv_ld(kp[i]);
        s = a * scale;
    }
#endif
    const float m = block_max(s, sh);
    const float e = p < npos ? expf(s - m) : 0.f;
    sc[j] = e;
    const float l = block_sum(e, sh);
    const int n = min(kChunkCells, npos - p0);
    float acc = 0.f;
    const KT* vp = vc + ((size_t) kvh * ctx + p0) * HD + j;
    for (int k = 0; k < n; ++k) acc += sc[k] * kv_ld(vp[(size_t) k * HD]);
    const size_t o = (size_t) row * n_chunk + c;
    pacc[o * HD + j] = acc;
    if (j == 0) {
        pm[o] = m;
        pl[o] = l;
    }
}
/// STRATA_Q36_ATT_GF (SlenderEngine, f32 / f16 caches): k_attn_part with the G query heads of a KV head in one block.
/// The old kernel ran one block per query row: each thread walked its own cell's K row (1 KB apart across a warp in
/// f32: uncoalesced) and the G = 8 heads of a KV head each read the same K and V again (~16 GB a token at 50K). Here
/// each 16-value slice of the chunk's K rows is staged in shared memory with coalesced reads and thread j (cell j)
/// scores it against all G heads, in k_attn_part's order (i ascending, one FMA a product); the max / sum use the same
/// block reductions per head and each V row is read once for the G heads, summed in k_attn_part's order. The same bits
/// as k_attn_part, head by head (non-HIP path). min_chunks > 0 (graph mode): rows with fewer chunks are k_attn_part's.
/// grid (n_chunk, nt * HKV), block 256.
constexpr int kGfG = 8, kGfD = 16;
template <class KT>
__global__ void __launch_bounds__(256) k_attn_part_g(const float* q, const KT* kc, const KT* vc, const int32_t* pos0,
        int t0, int H, int HKV, int ctx, float scale, int n_chunk, float* pacc, float* pm, float* pl, RowSel rs,
        int min_chunks) {
    constexpr int HD = 256;
    __shared__ __align__(16) float qs[kGfG][HD];
    __shared__ float ks[kChunkCells][kGfD + 1];
    __shared__ float sc[kGfG][kChunkCells];
    __shared__ float sh[kThreads];
    const int c = blockIdx.x, tg = blockIdx.y;
    const int t = t0 + tg / HKV, kvh = tg % HKV;
    const int npos = (rs.cell ? rs.cell[t] : *pos0 + t) + 1;
    if (min_chunks > 0 && (npos + kChunkCells - 1) / kChunkCells < min_chunks) return;
    if (rs.kc) {
        kc = (const KT*) rs.kc[rs.slot[t]];
        vc = (const KT*) rs.vc[rs.slot[t]];
    }
    const int p0 = c * kChunkCells;
    if (p0 >= npos) return;
    const int j = threadIdx.x;
    const int n = min(kChunkCells, npos - p0);
    for (int i = j; i < kGfG * HD; i += kThreads)
        qs[i / HD][i % HD] = q[((size_t) t * H + kvh * kGfG + i / HD) * HD + i % HD];
    float a[kGfG];
#pragma unroll
    for (int g = 0; g < kGfG; ++g) a[g] = 0.f;
    const KT* kb = kc + ((size_t) kvh * ctx + p0) * HD;
    for (int d0 = 0; d0 < HD; d0 += kGfD) {
        __syncthreads();
        for (int e = j; e < kChunkCells * kGfD; e += kThreads) {
            const int cell = e / kGfD, d = e % kGfD;
            ks[cell][d] = cell < n ? kv_ld(kb[(size_t) cell * HD + d0 + d]) : 0.f;
        }
        __syncthreads();
        if (j < n) {
#pragma unroll
            for (int i = 0; i < kGfD; ++i) {
                const float kv = ks[j][i];
#pragma unroll
                for (int g = 0; g < kGfG; ++g) a[g] += qs[g][d0 + i] * kv;
            }
        }
    }
    float m[kGfG], l[kGfG];
#pragma unroll
    for (int g = 0; g < kGfG; ++g) {
        const float s = j < n ? a[g] * scale : -INFINITY;
        m[g] = block_max(s, sh);
        const float e = j < n ? expf(s - m[g]) : 0.f;
        sc[g][j] = e;
        l[g] = block_sum(e, sh);
    }
    float acc[kGfG];
#pragma unroll
    for (int g = 0; g < kGfG; ++g) acc[g] = 0.f;
    const KT* vp = vc + ((size_t) kvh * ctx + p0) * HD + j;
    for (int k = 0; k < n; ++k) {
        const float v = kv_ld(vp[(size_t) k * HD]);
#pragma unroll
        for (int g = 0; g < kGfG; ++g) acc[g] += sc[g][k] * v;
    }
#pragma unroll
    for (int g = 0; g < kGfG; ++g) {
        const size_t o = ((size_t) (t - t0) * H + kvh * kGfG + g) * n_chunk + c;
        pacc[o * HD + j] = acc[g];
        if (j == 0) {
            pm[o] = m[g];
            pl[o] = l[g];
        }
    }
}
/// k_attn_part over an 8-bit cache (kv_mode q8_0 / int8: a layer's [HKV][ctx][HD] int8 values, then the f16 scales of
/// their qb-value blocks, [HKV][ctx][HD / qb]).  The scores as in the HIP path above: each 32-lane group takes one cell
/// at a time, every lane 8 of its values (one 8-byte load).  DOT8: the query row's 32-value blocks are int8 too
/// (quantized in registers, scale amax / 127, as llama.cpp's q8_0 x q8_0 dot quantizes its activations) and a lane's 8
/// products are two dp4a (v_dot4_i32_i8 on RDNA2) times the two scales; else the cells are scaled against the float
/// query.  The values: thread j's column, its block's scale folded into the probability.
template <bool DOT8>
__global__ void k_attn_part_q8(const float* q, const int8_t* kc, const int8_t* vc, const int32_t* pos0, int t0, int H,
                               int HKV, int ctx, float scale, int n_chunk, float* pacc, float* pm, float* pl, RowSel rs,
                               int qb, KvTab kt = KvTab(), int c_base = 0, int npos_bias = 0, int slot_base = 0) {
    constexpr int HD = 256;
    __shared__ float qs[HD], sc[kChunkCells], sh[kThreads];
    const int c = blockIdx.x + c_base, row = blockIdx.y;   // c_base: a launch over a range of the chunks (KV_RAM rounds)
    const int t = t0 + row / H, h = row % H, kvh = h / (H / HKV);
    // npos_bias: a compact cache (STRATA_Q36_SPARSE: the selected pages, then the recent cells) where row t sees
    // cells [0, pos + t + 1 + bias); slot_base: its partials after the window's
    const int npos = (rs.cell ? rs.cell[t] : *pos0 + t) + 1 + npos_bias;
    if (rs.kc) {
        kc = (const int8_t*) rs.kc[rs.slot[t]];
        vc = (const int8_t*) rs.vc[rs.slot[t]];
    }
    int p0 = c * kChunkCells;
    if (p0 >= npos) return;
    const int nb = HD / qb;
    const int pend = npos;   // (npos counts from cell 0; p0 may move into a segment below)
    const int n = min(kChunkCells, pend - p0);
    if (kt.k) {   // the chunk's segment (a chunk never spans two: seg is a multiple of kChunkCells) as a small cache
        const int seg = 1 << kt.shift;
        kc = kt.k[p0 >> kt.shift];
        vc = kt.v[p0 >> kt.shift];
        ctx = seg;
        p0 &= seg - 1;
    }
    const __half* ks = (const __half*) (kc + (size_t) HKV * ctx * HD);
    const __half* vs = (const __half*) (vc + (size_t) HKV * ctx * HD);
    const int j = threadIdx.x;
    qs[j] = q[((size_t) t * H + h) * HD + j];
    __syncthreads();
    float s = -INFINITY;
    {
        const int lane = j & 31, grp = j >> 5, n_grp = kChunkCells / 32;
        const int kb = lane * 8 / qb;   // the lane's block of the cell's scales
        float qv[8];
        for (int i = 0; i < 8; ++i) qv[i] = qs[lane * 8 + i];
        int q0 = 0, q1 = 0;
        float dq = 1.f;
        if (DOT8) {   // the query's 32-value block (4 lanes) as int8
            float amax = 0.f;
            for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(qv[i]));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 32));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 32));
            dq = amax / 127.f;
            const float id = dq != 0.f ? 1.f / dq : 0.f;
            for (int i = 0; i < 4; ++i) {
                q0 |= ((int) (uint8_t) (int8_t) roundf(qv[i] * id)) << (8 * i);
                q1 |= ((int) (uint8_t) (int8_t) roundf(qv[4 + i] * id)) << (8 * i);
            }
        }
        for (int cc = grp; cc < n; cc += n_grp) {
            const size_t cell = (size_t) kvh * ctx + p0 + cc;
            const int2 kq = *(const int2*) (kc + cell * HD + lane * 8);
            const float dk = __half2float(ks[cell * nb + kb]);
            float a;
            if (DOT8) {
                a = (float) STRATA_DP4A(kq.y, q1, STRATA_DP4A(kq.x, q0, 0)) * dq * dk;
            } else {
                a = 0.f;
                for (int i = 0; i < 4; ++i) {
                    a += qv[i] * (float) (int8_t) (kq.x >> (8 * i));
                    a += qv[4 + i] * (float) (int8_t) (kq.y >> (8 * i));
                }
                a *= dk;
            }
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o, 32);
            if (lane == 0) sc[cc] = a * scale;
        }
        __syncthreads();
        if (j < n) s = sc[j];
        __syncthreads();
    }
    const float m = block_max(s, sh);
    const float e = j < n ? expf(s - m) : 0.f;
    sc[j] = e;
    const float l = block_sum(e, sh);
    float acc = 0.f;
    const size_t cell0 = (size_t) kvh * ctx + p0;
    const int8_t* vp = vc + cell0 * HD + j;
    const __half* vsp = vs + cell0 * nb + j / qb;
    for (int k = 0; k < n; ++k) acc += sc[k] * __half2float(vsp[(size_t) k * nb]) * (float) vp[(size_t) k * HD];
    const size_t o = (size_t) row * n_chunk + slot_base + c;
    pacc[o * HD + j] = acc;
    if (j == 0) {
        pm[o] = m;
        pl[o] = l;
    }
}
/// R6, STRATA_Q36_ATT_Q8G=1: k_attn_part_q8 with a block per (chunk, KV head) taking its 8 query heads: a lane's 8 bytes of a
/// cell's K are loaded once and scored against the 8 heads' queries (each head's int8 query, dp4a and shuffle order as
/// k_attn_part_q8), the 8 softmaxes run one after another on the same block reductions, and a thread's V value of a cell is
/// read once for the 8 heads ((p x scale) x v as k_attn_part_q8): the same bits, K / V read once instead of 8 times.
/// grid (chunks, rows x HKV), block 256 (= kChunkCells = HD).
template <bool DOT8, bool TR = false>
__global__ void __launch_bounds__(256) k_attn_part_q8g(const float* q, const int8_t* kc, const int8_t* vc, const int32_t* pos0,
                                                       int t0, int H, int HKV, int ctx, float scale, int n_chunk, float* pacc,
                                                       float* pm, float* pl, RowSel rs, int qb, KvTab kt = KvTab(), int c_base = 0,
                                                       int npos_bias = 0, int slot_base = 0) {
    constexpr int HD = 256, G = 8;
    __shared__ float qs[G][HD], sc[G][kChunkCells], sh[kThreads];
    const int c = blockIdx.x + c_base, row = blockIdx.y;
    const int t = t0 + row / HKV, kvh = row % HKV;
    const int npos = (rs.cell ? rs.cell[t] : *pos0 + t) + 1 + npos_bias;
    if (rs.kc) {
        kc = (const int8_t*) rs.kc[rs.slot[t]];
        vc = (const int8_t*) rs.vc[rs.slot[t]];
    }
    int p0 = c * kChunkCells;
    if (p0 >= npos) return;
    const int nb = HD / qb;
    const int n = min(kChunkCells, npos - p0);
    if (kt.k) {
        const int seg = 1 << kt.shift;
        kc = kt.k[p0 >> kt.shift];
        vc = kt.v[p0 >> kt.shift];
        ctx = seg;
        p0 &= seg - 1;
    }
    const __half* ks = (const __half*) (kc + (size_t) HKV * ctx * HD);
    const __half* vs = (const __half*) (vc + (size_t) HKV * ctx * HD);
    const int j = threadIdx.x;
#pragma unroll
    for (int g = 0; g < G; ++g) qs[g][j] = q[((size_t) t * H + kvh * G + g) * HD + j];
    __syncthreads();
    {
        const int lane = j & 31, grp = j >> 5, n_grp = kChunkCells / 32;
        const int kb = lane * 8 / qb;
        int q0[G], q1[G];
        float dq[G], qv[G][8];
#pragma unroll
        for (int g = 0; g < G; ++g) {
#pragma unroll
            for (int i = 0; i < 8; ++i) qv[g][i] = qs[g][lane * 8 + i];
            q0[g] = 0; q1[g] = 0; dq[g] = 1.f;
            if (DOT8) {
                float amax = 0.f;
                for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(qv[g][i]));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 32));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 32));
                dq[g] = amax / 127.f;
                const float id = dq[g] != 0.f ? 1.f / dq[g] : 0.f;
                for (int i = 0; i < 4; ++i) {
                    q0[g] |= ((int) (uint8_t) (int8_t) roundf(qv[g][i] * id)) << (8 * i);
                    q1[g] |= ((int) (uint8_t) (int8_t) roundf(qv[g][4 + i] * id)) << (8 * i);
                }
            }
        }
        if (DOT8 && TR) {   // D-2 SD6: the 8 heads' sums by a transposing butterfly (9 shuffles a cell instead of 40)
            // each lane's 8 partial sums are halved at each xor step (it keeps the heads of its bit, adds the partner's); the
            // pairs added are the plain butterfly's, so each head's sum has the same bits (IEEE addition commutes); after steps
            // 16 / 8 / 4 lane l holds head 4 b16 + 2 b8 + b4, steps 2 / 1 finish it, lanes l % 4 == 0 write the 8 heads
            const int b16 = (lane >> 4) & 1, b8 = (lane >> 3) & 1, b4 = (lane >> 2) & 1, hd = 4 * b16 + 2 * b8 + b4;
            for (int cc = grp; cc < n; cc += n_grp) {
                const size_t cell = (size_t) kvh * ctx + p0 + cc;
                const int2 kq = *(const int2*) (kc + cell * HD + lane * 8);
                const float dk = __half2float(ks[cell * nb + kb]);
                float a8[G];
#pragma unroll
                for (int g = 0; g < G; ++g) a8[g] = (float) STRATA_DP4A(kq.y, q1[g], STRATA_DP4A(kq.x, q0[g], 0)) * dq[g] * dk;
                float a4[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float send = b16 ? a8[i] : a8[4 + i], keep = b16 ? a8[4 + i] : a8[i];
                    a4[i] = keep + __shfl_xor_sync(0xffffffffu, send, 16, 32);
                }
                float a2[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const float send = b8 ? a4[i] : a4[2 + i], keep = b8 ? a4[2 + i] : a4[i];
                    a2[i] = keep + __shfl_xor_sync(0xffffffffu, send, 8, 32);
                }
                float a1;
                {
                    const float send = b4 ? a2[0] : a2[1], keep = b4 ? a2[1] : a2[0];
                    a1 = keep + __shfl_xor_sync(0xffffffffu, send, 4, 32);
                }
                a1 += __shfl_xor_sync(0xffffffffu, a1, 2, 32);
                a1 += __shfl_xor_sync(0xffffffffu, a1, 1, 32);
                if ((lane & 3) == 0) sc[hd][cc] = a1 * scale;
            }
        } else
        for (int cc = grp; cc < n; cc += n_grp) {
            const size_t cell = (size_t) kvh * ctx + p0 + cc;
            const int2 kq = *(const int2*) (kc + cell * HD + lane * 8);
            const float dk = __half2float(ks[cell * nb + kb]);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                float a;
                if (DOT8) {
                    a = (float) STRATA_DP4A(kq.y, q1[g], STRATA_DP4A(kq.x, q0[g], 0)) * dq[g] * dk;
                } else {
                    a = 0.f;
                    for (int i = 0; i < 4; ++i) {
                        a += qv[g][i] * (float) (int8_t) (kq.x >> (8 * i));
                        a += qv[g][4 + i] * (float) (int8_t) (kq.y >> (8 * i));
                    }
                    a *= dk;
                }
                for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o, 32);
                if (lane == 0) sc[g][cc] = a * scale;
            }
        }
        __syncthreads();
    }
    float mg[G], lg[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {   // each head's softmax on the same reductions as k_attn_part_q8
        const float s_ = j < n ? sc[g][j] : -INFINITY;
        const float m = block_max(s_, sh);
        const float e = j < n ? expf(s_ - m) : 0.f;
        __syncthreads();   // (every thread read sc[g][j] before it is overwritten)
        sc[g][j] = e;
        const float l = block_sum(e, sh);
        mg[g] = m;
        lg[g] = l;
    }
    __syncthreads();
    float acc[G];
#pragma unroll
    for (int g = 0; g < G; ++g) acc[g] = 0.f;
    const size_t cell0 = (size_t) kvh * ctx + p0;
    const int8_t* vp = vc + cell0 * HD + j;
    const __half* vsp = vs + cell0 * nb + j / qb;
    for (int k = 0; k < n; ++k) {
        const float sv = __half2float(vsp[(size_t) k * nb]), vv = (float) vp[(size_t) k * HD];
#pragma unroll
        for (int g = 0; g < G; ++g) acc[g] += sc[g][k] * sv * vv;
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const size_t o = ((size_t) (t - t0) * H + kvh * G + g) * n_chunk + slot_base + c;
        pacc[o * HD + j] = acc[g];
        if (j == 0) {
            pm[o] = mg[g];
            pl[o] = lg[g];
        }
    }
}
/// STRATA_Q36_ATT_GQA=1 (opt-in): k_attn_part_q8<true> with one block per (chunk, KV head) instead of per (chunk,
/// query row). The query heads sharing a KV head (8) times the rows (verify windows: 3) re-read the same K / V in the
/// old grid; here each cell is read once: its K row stays in registers (thread = cell) and is scored against all the
/// rows with int8 dot products (the queries as int8 blocks in shared memory, amax / 127 as the old kernel), then each
/// V row is read once for all of them (4 channels a thread, 8 rows a pass, the 4 channel groups summed in shared
/// memory). The same partials (pacc / pm / pl, the same slots), sums in another order. Rows in groups of kGqaR.
/// The old kernel was bound by its shared-memory reads more than by the re-reads (they mostly hit the Infinity
/// Cache), hence dp4a and the wider value loop. RX 6600, 54K prompt: decode 22.7 -> 26.1 tok/s (attention ~38 -> ~28
/// ms a step); 4K-14K even; below STRATA_Q36_ATT_GQA_MIN chunks the old grid (too few blocks). Wider value rows
/// (8 channels x 8 rows) ran out of registers: a launch failure that left the GPU runtime wedged until a reboot.
/// grid (chunks, HKV), block 256.
constexpr int kGqaR = 16;   // query rows scored at once (16: ~28 KB of shared memory, two blocks a CU) (the probabilities of all of them stay in shared memory)
__global__ void __launch_bounds__(256) k_attn_part_q8g(const float* q, const int8_t* kc, const int8_t* vc, const int32_t* pos0,
        int t0, int nt, int H, int HKV, int ctx, float scale, int n_chunk, float* pacc, float* pm, float* pl, int qb,
        KvTab kt, int c_base, int npos_bias, int slot_base) {
    constexpr int HD = 256;
    __shared__ __align__(16) int8_t qs[kGqaR][HD];
    __shared__ float qd[kGqaR][8];
    __shared__ __align__(16) float S[kGqaR][kChunkCells];
    __shared__ float rm[kGqaR], rl[kGqaR];
    __shared__ float red[8][HD];
    const int c = blockIdx.x + c_base, kvh = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int G = H / HKV, R = nt * G;
    const int cabs = c * kChunkCells;                       // the chunk's first cell (compact index with a bias)
    const int npos_last = *pos0 + t0 + nt + npos_bias;      // the last row sees cells [0, npos_last)
    if (cabs >= npos_last) return;
    const int nmax = min(kChunkCells, npos_last - cabs);    // cells any row of this block sees
    int p0 = cabs;
    if (kt.k) {
        const int seg = 1 << kt.shift;
        kc = kt.k[p0 >> kt.shift];
        vc = kt.v[p0 >> kt.shift];
        ctx = seg;
        p0 &= seg - 1;
    }
    const int nb = HD / qb;
    const __half* ks = (const __half*) (kc + (size_t) HKV * ctx * HD);
    const __half* vs = (const __half*) (vc + (size_t) HKV * ctx * HD);
    const size_t cell0 = (size_t) kvh * ctx + p0;
    // this thread's cell: its K row (64 words) and its 8 block scales, in registers
    int kr[64];
    float kd[8];
    if (tid < nmax) {
        const int4* src = (const int4*) (kc + (cell0 + tid) * HD);
        for (int i = 0; i < 16; ++i) {
            const int4 v = src[i];
            kr[i * 4] = v.x; kr[i * 4 + 1] = v.y; kr[i * 4 + 2] = v.z; kr[i * 4 + 3] = v.w;
        }
        for (int b = 0; b < 8; ++b) kd[b] = __half2float(ks[(cell0 + tid) * nb + b * 32 / qb]);
    }
    for (int r0 = 0; r0 < R; r0 += kGqaR) {
        const int rn = min(kGqaR, R - r0);
        // the queries as int8 blocks of 32 (a warp a row, a lane 8 values, 4 lanes a block), as k_attn_part_q8
        for (int r = w; r < rn; r += 8) {
            const int rr = r0 + r, t = t0 + rr / G, h = kvh * G + rr % G;
            const float* qp = q + ((size_t) t * H + h) * HD + lane * 8;
            float qv[8], amax = 0.f;
            for (int i = 0; i < 8; ++i) { qv[i] = qp[i]; amax = fmaxf(amax, fabsf(qv[i])); }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 32));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 32));
            const float dq = amax / 127.f, id = dq != 0.f ? 1.f / dq : 0.f;
            for (int i = 0; i < 8; ++i) qs[r][lane * 8 + i] = (int8_t) roundf(qv[i] * id);
            if ((lane & 3) == 0) qd[r][lane >> 2] = dq;
        }
        __syncthreads();
        // scores: thread = cell; the query words 16 bytes a shared read
        for (int r = 0; r < rn; ++r) {
            const int t = t0 + (r0 + r) / G;
            float a = -INFINITY;
            if (tid < nmax && cabs + tid < *pos0 + t + 1 + npos_bias) {
                const int4* qw = (const int4*) qs[r];
                float sacc = 0.f;
                for (int b = 0; b < 8; ++b) {
                    const int4 x = qw[b * 2], y = qw[b * 2 + 1];
                    int dot = STRATA_DP4A(kr[b * 8], x.x, 0);
                    dot = STRATA_DP4A(kr[b * 8 + 1], x.y, dot); dot = STRATA_DP4A(kr[b * 8 + 2], x.z, dot);
                    dot = STRATA_DP4A(kr[b * 8 + 3], x.w, dot); dot = STRATA_DP4A(kr[b * 8 + 4], y.x, dot);
                    dot = STRATA_DP4A(kr[b * 8 + 5], y.y, dot); dot = STRATA_DP4A(kr[b * 8 + 6], y.z, dot);
                    dot = STRATA_DP4A(kr[b * 8 + 7], y.w, dot);
                    sacc += (float) dot * qd[r][b] * kd[b];
                }
                a = sacc * scale;
            }
            S[r][tid] = a;
        }
        __syncthreads();
        // the rows' max and sum (a warp a row), S becomes the unnormalized probabilities
        for (int r = w; r < rn; r += 8) {
            float mx = -INFINITY;
            for (int i = lane; i < kChunkCells; i += 32) mx = fmaxf(mx, S[r][i]);
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o, 32));
            float l = 0.f;
            for (int i = lane; i < kChunkCells; i += 32) {
                const float e = S[r][i] == -INFINITY ? 0.f : expf(S[r][i] - mx);
                S[r][i] = e;
                l += e;
            }
            for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o, 32);
            if (lane == 0) { rm[r] = mx; rl[r] = l; }
        }
        __syncthreads();
        // values, 8 rows a pass: a thread 4 channels (one 32-bit load a cell) x a quarter of the cells, every
        // probability read used for 4 products; the quarters summed in shared memory
        const int cq = tid & 63, cg = tid >> 6;
        const int k_lo = cg * 64, k_hi = min(nmax, k_lo + 64);
        for (int pr = 0; pr < rn; pr += 8) {
            const int pn = min(8, rn - pr);
            for (int i = tid; i < 8 * HD; i += 256) red[i / HD][i % HD] = 0.f;
            __syncthreads();
            float acc[8][4];
            for (int r = 0; r < 8; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;
            for (int k = k_lo; k < k_hi; ++k) {
                const unsigned vq = *(const unsigned*) (vc + (cell0 + k) * HD + 4 * cq);
                const float sc = __half2float(vs[(cell0 + k) * nb + 4 * cq / qb]);
                const float v0 = (float) (int8_t) vq * sc, v1 = (float) (int8_t) (vq >> 8) * sc;
                const float v2 = (float) (int8_t) (vq >> 16) * sc, v3 = (float) (int8_t) (vq >> 24) * sc;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r < pn) {
                        const float pk = S[pr + r][k];
                        acc[r][0] += pk * v0; acc[r][1] += pk * v1; acc[r][2] += pk * v2; acc[r][3] += pk * v3;
                    }
                }
            }
            for (int r = 0; r < pn; ++r)
                for (int i = 0; i < 4; ++i) atomicAdd(&red[r][4 * cq + i], acc[r][i]);
            __syncthreads();
            for (int r = 0; r < pn; ++r) {
                const int rr = r0 + pr + r, orow = (rr / G) * H + kvh * G + rr % G;
                const size_t o = (size_t) orow * n_chunk + slot_base + c;
                pacc[o * HD + tid] = red[r][tid];
                if (tid == 0) { pm[o] = rm[pr + r]; pl[o] = rl[pr + r]; }
            }
            __syncthreads();
        }
    }
}
/// The chunks merged, times sigmoid(gate): grid (n_rows), block HD.
__global__ void k_attn_merge(const float* pacc, const float* pm, const float* pl, const float* gate,
                             const int32_t* pos0, int t0, int H, int n_chunk, float* out, RowSel rs,
                             int win_chunks = -1, int bias = 0, int tail_slot = -1) {
    constexpr int HD = 256;
    const int row = blockIdx.x, t = t0 + row / H, h = row % H, d = threadIdx.x;
    const int npos = (rs.cell ? rs.cell[t] : *pos0 + t) + 1;
    // sparse (win_chunks >= 0): the window's chunks, then the compact cache's for the cells [0, npos + bias)
    const int nc = win_chunks >= 0 ? win_chunks + (npos + bias + kChunkCells - 1) / kChunkCells
                                   : (npos + kChunkCells - 1) / kChunkCells;
    float M = -INFINITY;
    for (int c = 0; c < nc; ++c) M = fmaxf(M, pm[(size_t) row * n_chunk + c]);
    if (tail_slot >= 0) M = fmaxf(M, pm[(size_t) row * n_chunk + tail_slot]);
    float num = 0.f, den = 0.f;
    for (int c = 0; c < nc; ++c) {
        const size_t o = (size_t) row * n_chunk + c;
        const float w = expf(pm[o] - M);
        num += w * pacc[o * HD + d];
        den += w * pl[o];
    }
    if (tail_slot >= 0) {   // the sparse tail estimate (k_sp_tail)
        const size_t o = (size_t) row * n_chunk + tail_slot;
        if (pm[o] > -INFINITY) {
            const float w = expf(pm[o] - M);
            num += w * pacc[o * HD + d];
            den += w * pl[o];
        }
    }
    const size_t gi = ((size_t) t * H + h) * HD + d;
    out[gi] = num / den * sigm(gate[gi]);
}

/// The routed entries (T tokens x K picks, entry e = t * K + k) grouped per expert, on the device: one group per
/// expert used (ascending id), its blob address, its entries in entry order.  One block.
__global__ void k_group(const int32_t* ids, int n_ent, int K_, int n_expert, const uint8_t* blobs, unsigned long long blob,
                        unsigned long long* grp_ptr, int32_t* grp_start, int32_t* n_groups, int32_t* ent_dst,
                        int32_t* ent_tok) {
    __shared__ int cnt[512], off[512];
    for (int x = threadIdx.x; x < n_expert; x += blockDim.x) cnt[x] = 0;
    __syncthreads();
    for (int e = threadIdx.x; e < n_ent; e += blockDim.x) atomicAdd(&cnt[ids[e]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int g = 0, pos = 0;
        for (int x = 0; x < n_expert; ++x) {
            off[x] = pos;
            if (cnt[x] == 0) continue;
            grp_ptr[g] = (unsigned long long) (blobs + (size_t) x * blob);
            grp_start[g] = pos;
            pos += cnt[x];
            ++g;
        }
        grp_start[g] = pos;
        *n_groups = g;
        for (int e = 0; e < n_ent; ++e) {
            const int p = off[ids[e]]++;
            ent_dst[p] = e;
            ent_tok[p] = e / K_;
        }
    }
}
/// k_group for the hybrid mode: only the entries whose expert has a VRAM slot (slot_of[x] >= 0) are grouped, each
/// group's blob at blobs + slot * blob; the others are the CPU pool's (their rows come from k_merge_cpu).  One block.
__global__ void k_group_hy(const int32_t* ids, int n_ent, int K_, int n_expert, const int32_t* slot_of,
                           const uint8_t* blobs, unsigned long long blob, unsigned long long* grp_ptr, int32_t* grp_start,
                           int32_t* n_groups, int32_t* ent_dst, int32_t* ent_tok) {
    __shared__ int cnt[512], off[512];
    for (int x = threadIdx.x; x < n_expert; x += blockDim.x) cnt[x] = 0;
    __syncthreads();
    for (int e = threadIdx.x; e < n_ent; e += blockDim.x)
        if (slot_of[ids[e]] >= 0) atomicAdd(&cnt[ids[e]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int g = 0, pos = 0;
        for (int x = 0; x < n_expert; ++x) {
            off[x] = pos;
            if (cnt[x] == 0) continue;
            grp_ptr[g] = (unsigned long long) (blobs + (size_t) slot_of[x] * blob);
            grp_start[g] = pos;
            pos += cnt[x];
            ++g;
        }
        grp_start[g] = pos;
        *n_groups = g;
        for (int e = 0; e < n_ent; ++e) {
            if (slot_of[ids[e]] < 0) continue;
            const int p = off[ids[e]]++;
            ent_dst[p] = e;
            ent_tok[p] = e / K_;
        }
    }
}
/// The CPU pool's expert rows into the entries' rows: parts[e] = cpu[e] where miss[e].  grid (n_ent), block 256.
__global__ void k_merge_cpu(float* parts, const float* cpu, const int32_t* miss, int n) {
    const int e = blockIdx.x;
    if (!miss[e]) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) parts[(size_t) e * n + i] = cpu[(size_t) e * n + i];
}
/// The handoff mode (STRATA_Q36_HANDOFF): one thread waits until the host has set *flag to seq (host-mapped memory,
/// read volatile so every poll reaches it), then the stream goes on.
/// R1 (STRATA_Q36_HO_GRAPH): ep, when given, holds the expected value (a device epoch the captured step increments)
__global__ void k_ho_epoch(unsigned* ep) { *ep += 1u; }
__global__ void k_ho_wait(const unsigned* flag, unsigned seq, const unsigned* ep = nullptr) {
    if (threadIdx.x != 0) return;
    if (ep) seq = *(volatile const unsigned*) ep;
    while (*(volatile const unsigned*) flag != seq) {
#if defined(STRATA_USE_HIP)
        __builtin_amdgcn_s_sleep(2);
#endif
    }
    __threadfence_system();
}
/// The handoff mode's other direction: the routing's ids and the rows' hidden into host-mapped memory, then *flag =
/// seq after a system fence (the host polls it: on Windows an event queued behind a waiting kernel is not reported
/// until the whole submission ends, so events cannot carry this).  One block.
__global__ void k_ho_publish(const int32_t* ids, int n_ids, const float* h, int n_h, int32_t* dids, float* dh,
                             unsigned* flag, unsigned seq, const unsigned* ep = nullptr) {
    if (ep) seq = *(volatile const unsigned*) ep;
    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) dids[i] = ids[i];
    for (int i = threadIdx.x; i < n_h; i += blockDim.x) dh[i] = h[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile unsigned*) flag = seq;
    }
}
/// k_merge_cpu with the CPU rows and the miss flags read from host-mapped memory (volatile: the host wrote them
/// after the GPU last looked), the same values copied.
__global__ void k_merge_host(float* parts, const float* cpu, const int32_t* miss, int n) {
    const int e = blockIdx.x;
    if (!*(volatile const int32_t*) (miss + e)) return;
    const volatile float* src = cpu + (size_t) e * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) parts[(size_t) e * n + i] = src[i];
}
/// The prompt attention's FP16 operands: cells [0, P) of each KV head's K / V (cache rows ctx apart) into compact
/// [kvh][P][HD] halves.  grid1(HKV * P * HD).
__global__ void k_kv_f16(const float* kc, const float* vc, __half* k16, __half* v16, int ctx, int P, int HD, int HKV) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) HKV * P * HD) return;
    const int64_t per = (int64_t) P * HD;
    const int64_t kvh = i / per, rest = i % per;
    const size_t src = (size_t) kvh * ctx * HD + rest;
    k16[i] = __float2half(kc[src]);
    v16[i] = __float2half(vc[src]);
}
/// k_kv_f16 for an 8-bit cache (see k_attn_part_q8 for its layout): cells [0, P) dequantized.  grid1(HKV * P * HD).
__global__ void k_kv_q8_f16(const int8_t* kc, const int8_t* vc, __half* k16, __half* v16, int ctx, int P, int HD,
                            int HKV, int qb) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) HKV * P * HD) return;
    const int64_t per = (int64_t) P * HD;
    const int64_t kvh = i / per, rest = i % per;
    const size_t src = (size_t) kvh * ctx * HD + rest;
    const size_t sci = src / qb;   // the value's block: cells are HD values, HD a multiple of qb
    const __half* ks = (const __half*) (kc + (size_t) HKV * ctx * HD);
    const __half* vs = (const __half*) (vc + (size_t) HKV * ctx * HD);
    k16[i] = __float2half(__half2float(ks[sci]) * (float) kc[src]);
    v16[i] = __float2half(__half2float(vs[sci]) * (float) vc[src]);
}
/// R5 (STRATA_Q36_FA2_SEG): k_kv_q8_f16 for cells [lo, lo + n) into k16 / v16 of ld cells a KV head (the same values)
__global__ void k_kv_q8_f16_seg(const int8_t* kc, const int8_t* vc, __half* k16, __half* v16, int ctx, int lo, int n, int ld,
                                int HD, int HKV, int qb) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) HKV * n * HD) return;
    const int64_t per = (int64_t) n * HD;
    const int64_t kvh = i / per, rest = i % per;
    const size_t src = (size_t) kvh * ctx * HD + (size_t) lo * HD + rest;
    const size_t sci = src / qb;
    const __half* ks = (const __half*) (kc + (size_t) HKV * ctx * HD);
    const __half* vs = (const __half*) (vc + (size_t) HKV * ctx * HD);
    const size_t dst = (size_t) kvh * ld * HD + rest;
    k16[dst] = __float2half(__half2float(ks[sci]) * (float) kc[src]);
    v16[dst] = __float2half(__half2float(vs[sci]) * (float) vc[src]);
}
/// KV_RAM staging: segments [s0, s0 + n) of a layer's K (blockIdx.y < n) and V into the staging block (K at slot
/// s - s0, V at nwin + s - s0), read from host-mapped memory with 16-byte loads.  grid (64, 2 n), block 256.
__global__ void k_seg_gather(int8_t* const* ktab, int8_t* const* vtab, int s0, int n, int nwin, int seg_u4, int8_t* stage) {
    const int j = blockIdx.y % n;
    const bool v = blockIdx.y >= n;
    const uint4* src = (const uint4*) (v ? vtab : ktab)[s0 + j];
    uint4* dst = (uint4*) (stage + (size_t) ((v ? nwin : 0) + j) * seg_u4 * 16);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < seg_u4; i += gridDim.x * blockDim.x) dst[i] = src[i];
}
// ---- STRATA_Q36_SPARSE: sparse decode attention over the cells past the KV_RAM window (junkinfer's method: this
// model's attention is broad, so a large exact fraction, ranked by an estimate of each page's attention mass)
constexpr int kSpPage = 32;                         // cells a page
constexpr int kSpPagesSeg = 4096 / kSpPage;         // pages a KV_RAM segment
// ---- STRATA_Q36_KVR6: KVarN-6 records for the sealed far cells (KVarN, BeeLlama arXiv 2606.03458; the format of
// junkinfer's features/kvarn6-kv-cache.md). A tile is 128 cells of one KV head of K or V. Each 128-cell x 128-channel
// slice is balanced (row and column RMS equalised alternately, 16 rounds), then coded with 6-bit codes:
//   K[t][c] = Ck[s][t] * (Ak[c] * x + Bk[c])      (a per-token scale, a per-channel affine code)
//   V[t][c] = Cv[c] * (Av[s][t] * x + Bv[s][t])   (a per-channel scale, a per-token affine code)
// A record replaces the tile's q8 values in place (208 of 272 bytes a cell): codes 128 rows x 192 B (channel c at bit
// 6c of its row), then 2048 B of axes:
//   K: Ak f32[256] | Bk f16[256] | Ck f16[2][128]      V: Av f16[2][128] | Bv f16[2][128] | Cv f32[256]
constexpr int kR6Tile = 128, kR6Codes = kR6Tile * 192, kR6Bytes = kR6Codes + 2048;
/// the tile's values region in a q8 segment (HKV heads of 4096 cells, 256 B a cell): 32 KB, the record's place
__device__ __forceinline__ uint8_t* r6_tile(int8_t* seg, int kvh, int tile_in_seg) {
    return (uint8_t*) seg + ((size_t) kvh * 4096 + (size_t) tile_in_seg * kR6Tile) * 256;
}
/// value (t, c) of a record (kind 0: K, 1: V)
__device__ __forceinline__ float r6_value(const uint8_t* rec, int kind, int t, int c) {
    const int bit = 6 * c;
    const uint8_t* row = rec + (size_t) t * 192;
    const int x = (int) (((unsigned) row[bit >> 3] | ((unsigned) row[(bit >> 3) + 1] << 8)) >> (bit & 7)) & 63;
    const uint8_t* ax = rec + kR6Codes;
    const int sl = c >> 7;
    if (kind == 0) {
        const float A = ((const float*) ax)[c];
        const float B = __half2float(((const __half*) (ax + 1024))[c]);
        const float C = __half2float(((const __half*) (ax + 1536))[sl * 128 + t]);
        return C * (A * (float) x + B);
    }
    const float A = __half2float(((const __half*) ax)[sl * 128 + t]);
    const float B = __half2float(((const __half*) (ax + 512))[sl * 128 + t]);
    const float C = ((const float*) (ax + 1024))[c];
    return C * (A * (float) x + B);
}
/// Seal: tiles [t0, t0 + n) (absolute tile indices, 128 cells each) of one state: each (tile, head, kind, slice) read from
/// its q8 cells, balanced and coded into tmp (record (j, kvh, kind) at ((j * HKV + kvh) * 2 + kind) * kR6Bytes; the
/// copy into place follows, so no workgroup reads a tile another is writing).  grid (n * HKV, 2 kinds, 2 slices),
/// block 256.
__global__ void __launch_bounds__(256) k_r6_seal(int8_t* const* ktab, int8_t* const* vtab, int t0, int HKV, int qb,
                                                 uint8_t* tmp) {
    __shared__ __half M[kR6Tile][kR6Tile + 2];   // the slice, then divided by the scales
    __shared__ float rs[kR6Tile], cs[kR6Tile], red[256];
    const int j = blockIdx.x / HKV, kvh = blockIdx.x % HKV, kind = blockIdx.y, sl = blockIdx.z, tid = threadIdx.x;
    const int tile = t0 + j, seg = tile / (4096 / kR6Tile), tis = tile % (4096 / kR6Tile);
    int8_t* sp = (kind ? vtab : ktab)[seg];
    const uint8_t* vals = r6_tile(sp, kvh, tis);
    const __half* scl = (const __half*) (sp + (size_t) HKV * 4096 * 256) + ((size_t) kvh * 4096 + (size_t) tis * kR6Tile) * (256 / qb);
    for (int i = tid; i < kR6Tile * kR6Tile; i += 256) {
        const int t = i / kR6Tile, c = i % kR6Tile, cc = sl * 128 + c;
        M[t][c] = __float2half(__half2float(scl[t * (256 / qb) + cc / qb]) * (float) (int8_t) vals[(size_t) t * 256 + cc]);
    }
    if (tid < kR6Tile) { rs[tid] = 1.f; cs[tid] = 1.f; }
    __syncthreads();
    for (int it = 0; it < 16; ++it) {   // rows, then columns: RMS of the slice divided by the other axis' scales
        if (tid < kR6Tile) {
            float a = 0.f;
            for (int c = 0; c < kR6Tile; ++c) { const float v = __half2float(M[tid][c]) / cs[c]; a += v * v; }
            rs[tid] = fmaxf(sqrtf(a / kR6Tile), 1e-6f);
        }
        __syncthreads();
        if (tid < kR6Tile) {
            float a = 0.f;
            for (int t = 0; t < kR6Tile; ++t) { const float v = __half2float(M[t][tid]) / rs[t]; a += v * v; }
            cs[tid] = fmaxf(sqrtf(a / kR6Tile), 1e-6f);
        }
        __syncthreads();
    }
    uint8_t* rec = tmp + ((size_t) (j * HKV + kvh) * 2 + kind) * kR6Bytes;
    uint8_t* ax = rec + kR6Codes;
    // y = the slice divided by the token scale (K) or the channel scale (V); then the affine code along the other axis
    if (kind == 0) {
        if (tid < kR6Tile) ((__half*) (ax + 1536))[sl * 128 + tid] = __float2half(rs[tid]);
        __syncthreads();
        if (tid < kR6Tile) {   // a channel: lo / step over the tokens (with the scale as stored)
            const int c = tid;
            float lo = INFINITY, hi = -INFINITY;
            for (int t = 0; t < kR6Tile; ++t) {
                const float y = __half2float(M[t][c]) / __half2float(((__half*) (ax + 1536))[sl * 128 + t]);
                lo = fminf(lo, y); hi = fmaxf(hi, y);
            }
            const float A = hi > lo ? (hi - lo) / 63.f : 1.f;
            ((float*) ax)[sl * 128 + c] = A;
            ((__half*) (ax + 1024))[sl * 128 + c] = __float2half(lo);
        }
    } else {
        if (tid < kR6Tile) ((float*) (ax + 1024))[sl * 128 + tid] = cs[tid];
        __syncthreads();
        if (tid < kR6Tile) {   // a token: lo / step over the slice's channels
            const int t = tid;
            float lo = INFINITY, hi = -INFINITY;
            for (int c = 0; c < kR6Tile; ++c) {
                const float y = __half2float(M[t][c]) / cs[c];
                lo = fminf(lo, y); hi = fmaxf(hi, y);
            }
            const float A = hi > lo ? (hi - lo) / 63.f : 1.f;
            ((__half*) ax)[sl * 128 + t] = __float2half(A);
            ((__half*) (ax + 512))[sl * 128 + t] = __float2half(lo);
        }
    }
    __syncthreads();
    // codes: 4 channels (24 bits, 3 bytes) a thread-step; this slice owns bytes 96 sl .. 96 sl + 95 of every row
    (void) red;
    for (int i = tid; i < kR6Tile * 32; i += 256) {
        const int t = i / 32, g = i % 32;
        unsigned bits = 0;
        for (int k = 0; k < 4; ++k) {
            const int c = g * 4 + k, cc = sl * 128 + c;
            float A, B, y;
            if (kind == 0) {
                A = ((float*) ax)[cc];
                B = __half2float(((__half*) (ax + 1024))[cc]);
                y = __half2float(M[t][c]) / __half2float(((__half*) (ax + 1536))[sl * 128 + t]);
            } else {
                A = __half2float(((__half*) ax)[sl * 128 + t]);
                B = __half2float(((__half*) (ax + 512))[sl * 128 + t]);
                y = __half2float(M[t][c]) / ((float*) (ax + 1024))[cc];
            }
            const int x = min(63, max(0, (int) rintf((y - B) / A)));
            bits |= (unsigned) x << (6 * k);
        }
        uint8_t* o = rec + (size_t) t * 192 + sl * 96 + g * 3;
        o[0] = (uint8_t) bits; o[1] = (uint8_t) (bits >> 8); o[2] = (uint8_t) (bits >> 16);
    }
}
/// The sealed records from tmp into their tiles (the q8 values region), n tiles of one state.  grid (n * HKV * 2), block 256.
__global__ void k_r6_place(int8_t* const* ktab, int8_t* const* vtab, int t0, int HKV, const uint8_t* tmp) {
    const int b = blockIdx.x, kind = b % 2, kvh = (b / 2) % HKV, j = b / (2 * HKV);
    const int tile = t0 + j;
    uint8_t* dst = r6_tile((kind ? vtab : ktab)[tile / (4096 / kR6Tile)], kvh, tile % (4096 / kR6Tile));
    const uint4* src = (const uint4*) (tmp + ((size_t) (j * HKV + kvh) * 2 + kind) * kR6Bytes);
    for (int i = threadIdx.x; i < kR6Bytes / 16; i += blockDim.x) ((uint4*) dst)[i] = src[i];
}
/// rows [r0, r0 + n) of a record (in pinned memory) and its axes into shared memory, laid out as a record with
/// codes at sh (row r0 at row 0) and the axes at sh + kR6Codes. 16-byte loads: one PCIe round trip per wavefront.
__device__ __forceinline__ void r6_load(const uint8_t* rec, int r0, int n, uint8_t* sh) {
    const uint4* src = (const uint4*) (rec + (size_t) r0 * 192);
    for (int i = threadIdx.x; i < n * 192 / 16; i += blockDim.x) ((uint4*) sh)[i] = src[i];
    const uint4* ax = (const uint4*) (rec + kR6Codes);
    for (int i = threadIdx.x; i < 2048 / 16; i += blockDim.x) ((uint4*) (sh + kR6Codes))[i] = ax[i];
    __syncthreads();
}
/// value (t, c) of a shared-memory record loaded from row r0 (t relative to r0 for the codes, absolute for the axes)
__device__ __forceinline__ float r6_value_sh(const uint8_t* sh, int kind, int tr, int t, int c) {
    const int bit = 6 * c;
    const uint8_t* row = sh + (size_t) tr * 192;
    const int x = (int) (((unsigned) row[bit >> 3] | ((unsigned) row[(bit >> 3) + 1] << 8)) >> (bit & 7)) & 63;
    const uint8_t* ax = sh + kR6Codes;
    const int sl = c >> 7;
    if (kind == 0)
        return __half2float(((const __half*) (ax + 1536))[sl * 128 + t]) *
               (((const float*) ax)[c] * (float) x + __half2float(((const __half*) (ax + 1024))[c]));
    return ((const float*) (ax + 1024))[c] *
           (__half2float(((const __half*) ax)[sl * 128 + t]) * (float) x + __half2float(((const __half*) (ax + 512))[sl * 128 + t]));
}
/// One cell row of a shared-memory record back to q8_0 (32-value blocks; wave32: a warp a block). 256 threads.
__device__ __forceinline__ void r6_row_q8_sh(const uint8_t* sh, int kind, int tr, int t, int8_t* qv, __half* qs) {
    const int c = threadIdx.x;
    const float v = r6_value_sh(sh, kind, tr, t, c);
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o, 32));
    const float d = a / 127.f, id = d > 0.f ? 1.f / d : 0.f;
    qv[c] = (int8_t) rintf(v * id);
    if ((c & 31) == 0) qs[c >> 5] = __float2half(d);
}
/// One cell row (t of a sealed tile) back to q8_0 (32-value blocks; wave32: a warp a block): out values + scales.
/// Called by 256 threads, thread c = channel.
__device__ __forceinline__ void r6_row_q8(const uint8_t* rec, int kind, int t, int8_t* qv, __half* qs) {
    const int c = threadIdx.x;
    const float v = r6_value(rec, kind, t, c);
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o, 32));
    const float d = a / 127.f, id = d > 0.f ? 1.f / d : 0.f;
    qv[c] = (int8_t) rintf(v * id);
    if ((c & 31) == 0) qs[c >> 5] = __float2half(d);
}
/// Unseal: tiles [t0, t0 + n) of one state back to q8 cells (a reused prompt moved the position below them); the q8 rows
/// go to tmp first (values then scales per (tile, head, kind)), then k_r6_unplace writes them.  grid (n * HKV * 2), block 256.
__global__ void k_r6_unseal(int8_t* const* ktab, int8_t* const* vtab, int t0, int HKV, uint8_t* tmp) {
    const int b = blockIdx.x, kind = b % 2, kvh = (b / 2) % HKV, j = b / (2 * HKV);
    const int tile = t0 + j;
    const uint8_t* rec = r6_tile((kind ? vtab : ktab)[tile / (4096 / kR6Tile)], kvh, tile % (4096 / kR6Tile));
    uint8_t* o = tmp + (size_t) b * (kR6Tile * (256 + 16));
    for (int t = 0; t < kR6Tile; ++t)
        r6_row_q8(rec, kind, t, (int8_t*) o + (size_t) t * 256, (__half*) (o + kR6Tile * 256) + t * 8);
}
__global__ void k_r6_unplace(int8_t* const* ktab, int8_t* const* vtab, int t0, int HKV, const uint8_t* tmp) {
    const int b = blockIdx.x, kind = b % 2, kvh = (b / 2) % HKV, j = b / (2 * HKV);
    const int tile = t0 + j, seg = tile / (4096 / kR6Tile), tis = tile % (4096 / kR6Tile);
    int8_t* sp = (kind ? vtab : ktab)[seg];
    const uint8_t* src = tmp + (size_t) b * (kR6Tile * (256 + 16));
    uint8_t* dv = r6_tile(sp, kvh, tis);
    __half* dsc = (__half*) (sp + (size_t) HKV * 4096 * 256) + ((size_t) kvh * 4096 + (size_t) tis * kR6Tile) * 8;
    for (int i = threadIdx.x; i < kR6Tile * 256 / 16; i += blockDim.x) ((uint4*) dv)[i] = ((const uint4*) src)[i];
    for (int i = threadIdx.x; i < kR6Tile * 8; i += blockDim.x) dsc[i] = ((const __half*) (src + kR6Tile * 256))[i];
}
/// k_seg_gather for segments that may hold sealed tiles: q8 tiles copied, sealed ones decoded back to q8 (cells below
/// `sealed`).  grid (32 tiles * HKV, 2 n), block 256.
__global__ void k_seg_gather_r6(int8_t* const* ktab, int8_t* const* vtab, int s0, int n, int nwin, int HKV, int sealed,
                                int8_t* stage, size_t segbytes) {
    const int j = blockIdx.y % n, kind = blockIdx.y >= n;
    const int tis = blockIdx.x / HKV, kvh = blockIdx.x % HKV;
    int8_t* src = (kind ? vtab : ktab)[s0 + j];
    int8_t* dst = stage + (size_t) ((kind ? nwin : 0) + j) * segbytes;
    const int cell0 = (s0 + j) * 4096 + tis * kR6Tile;
    uint8_t* dv = r6_tile(dst, kvh, tis);
    __half* dsc = (__half*) (dst + (size_t) HKV * 4096 * 256) + ((size_t) kvh * 4096 + (size_t) tis * kR6Tile) * 8;
    const uint8_t* sv = r6_tile(src, kvh, tis);
    if (cell0 + kR6Tile <= sealed) {
        __shared__ __align__(16) uint8_t rsh[kR6Bytes];
        r6_load(sv, 0, kR6Tile, rsh);
        for (int t = 0; t < kR6Tile; ++t) r6_row_q8_sh(rsh, kind, t, t, (int8_t*) dv + (size_t) t * 256, dsc + t * 8);
    } else {
        const __half* ssc = (const __half*) (src + (size_t) HKV * 4096 * 256) + ((size_t) kvh * 4096 + (size_t) tis * kR6Tile) * 8;
        for (int i = threadIdx.x; i < kR6Tile * 256 / 16; i += blockDim.x) ((uint4*) dv)[i] = ((const uint4*) sv)[i];
        for (int i = threadIdx.x; i < kR6Tile * 8; i += blockDim.x) dsc[i] = ssc[i];
    }
}
/// Page statistics: the mean and the variance of each of K's 256 dims and the mean of V's over the page's 32 cells
/// (dequantized), as f16 at stab[seg][(page_in_seg * HKV + kvh) * kSpStat + {0: K mean, 256: K var, 512: V mean} + d].
/// Pages [pb, pb + n).  grid (n, HKV), block 256 (one thread a dim).
constexpr int kSpStat = 768;
__global__ void k_sp_stats(KvTab kt, __half* const* stab, int pb, int HKV, int qb) {
    const int page = pb + blockIdx.x, kvh = blockIdx.y, d = threadIdx.x;
    float m = 0.f, m2 = 0.f, mv = 0.f;
    for (int c = 0; c < kSpPage; ++c) {
        __half *sc, *sv;
        const int8_t* r = kv_row(nullptr, kt.k, kt.shift, kvh, page * kSpPage + c, HKV, 0, 256, qb, &sc);
        const int8_t* rv = kv_row(nullptr, kt.v, kt.shift, kvh, page * kSpPage + c, HKV, 0, 256, qb, &sv);
        const float x = __half2float(sc[d / qb]) * (float) r[d];
        const float dl = x - m;
        m += dl / (float) (c + 1);
        m2 += dl * (x - m);
        mv += __half2float(sv[d / qb]) * (float) rv[d];
    }
    __half* o = stab[page / kSpPagesSeg] + ((size_t) (page % kSpPagesSeg) * HKV + kvh) * kSpStat;
    o[d] = __float2half(m);
    o[256 + d] = __float2half(m2 / (float) kSpPage);
    o[512 + d] = __float2half(mv / (float) kSpPage);
}
/// Each page's estimated log attention mass for the step's rows: log n + q.mu / 16 + (q^2).var / 512 (junkinfer's
/// estimate, scale 1/sqrt(256)), the max over the T rows and the query heads of KV head kvh. Pages [pb, pb + n) ->
/// score[kvh][page - pb].  grid (n, HKV), block 256.
__global__ void k_sp_score(const float* q, int T, int H, int HKV, __half* const* stab, int pb, int n, float* score,
                           float* lm) {
    __shared__ float sh[kThreads];
    const int page = pb + blockIdx.x, kvh = blockIdx.y, d = threadIdx.x, G = H / HKV;
    const __half* st = stab[page / kSpPagesSeg] + ((size_t) (page % kSpPagesSeg) * HKV + kvh) * kSpStat;
    const float mu = __half2float(st[d]), var = __half2float(st[256 + d]);
    float best = -INFINITY;
    for (int t = 0; t < T; ++t)
        for (int g = 0; g < G; ++g) {
            const float qd = q[((size_t) t * H + kvh * G + g) * 256 + d];
            const float s = block_sum(qd * mu / 16.f + qd * qd * var / 512.f, sh);
            best = fmaxf(best, s);
            // the tail estimate's log-mass of this row and head (log 32 + s), lm[kvh][page][t * G + g]
            if (d == 0 && lm) lm[((size_t) kvh * n + blockIdx.x) * (T * G) + t * G + g] = s + 3.4657359f;
        }
    if (d == 0) score[(size_t) kvh * n + blockIdx.x] = best;
}
/// STRATA_Q36_SP_PREFILL: a prompt chunk's page scores. The estimate of k_sp_score for R sampled query rows of the chunk
/// (rows t = r / G * stride, head kvh * G + r % G), the max over them; a warp a sampled row, each lane 8 of the 256 dims.
/// grid (n, HKV), block 256.
__global__ void k_sp_score_pf(const float* q, int H, int HKV, int R, int stride, __half* const* stab, int pb, int n,
                              float* score) {
    __shared__ float wbest[8];
    const int page = pb + blockIdx.x, kvh = blockIdx.y, G = H / HKV;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const __half* st = stab[page / kSpPagesSeg] + ((size_t) (page % kSpPagesSeg) * HKV + kvh) * kSpStat;
    float mu[8], var[8];
    for (int i = 0; i < 8; ++i) { mu[i] = __half2float(st[lane * 8 + i]); var[i] = __half2float(st[256 + lane * 8 + i]); }
    float best = -INFINITY;
    for (int r = w; r < R; r += 8) {
        const int t = (r / G) * stride, g = r % G;
        const float* qr = q + ((size_t) t * H + kvh * G + g) * 256 + lane * 8;
        float a = 0.f, b = 0.f;
        for (int i = 0; i < 8; ++i) { const float qd = qr[i]; a += qd * mu[i]; b += qd * qd * var[i]; }
        float v = a / 16.f + b / 512.f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, 32);
        best = fmaxf(best, v);
    }
    if (lane == 0) wbest[w] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = -INFINITY;
        for (int i = 0; i < 8; ++i) m = fmaxf(m, wbest[i]);
        score[(size_t) kvh * n + blockIdx.x] = m;
    }
}
/// The sparse prompt's compact block in FP16 ([HKV][P][256], P = (S + nr) * 32): slot j < S the selected page sel[kvh][j],
/// then the nr pages from page rp (the local cells), each 32 cells dequantized from the segments.  grid (S + nr, HKV),
/// block 256.
__global__ void k_sp_gather_f16(KvTab kt, const int* sel, int S, int rp, int nr, int HKV, int qb, __half* k16, __half* v16,
                                int sealed = 0) {
    const int j = blockIdx.x, kvh = blockIdx.y, d = threadIdx.x;
    const int page = j < S ? sel[(size_t) kvh * S + j] : rp + (j - S);
    const int P = (S + nr) * kSpPage;
    if ((page + 1) * kSpPage <= sealed) {   // KVarN-6: from the tile's record
        const int cell = page * kSpPage, tile = cell / kR6Tile, t_in = cell % kR6Tile;
        __shared__ __align__(16) uint8_t rsh[kSpPage * 192 + 2048 + kR6Codes];
        for (int kind = 0; kind < 2; ++kind) {
            r6_load(r6_tile((kind ? kt.v : kt.k)[tile / (4096 / kR6Tile)], kvh, tile % (4096 / kR6Tile)), t_in, kSpPage, rsh);
            __half* dst = kind ? v16 : k16;
            for (int c = 0; c < kSpPage; ++c)
                dst[((size_t) kvh * P + (size_t) j * kSpPage + c) * 256 + d] = __float2half(r6_value_sh(rsh, kind, c, t_in + c, d));
            __syncthreads();
        }
        return;
    }
    for (int c = 0; c < kSpPage; ++c) {
        __half *sk, *sv;
        const int8_t* rk = kv_row(nullptr, kt.k, kt.shift, kvh, page * kSpPage + c, HKV, 0, 256, qb, &sk);
        const int8_t* rv = kv_row(nullptr, kt.v, kt.shift, kvh, page * kSpPage + c, HKV, 0, 256, qb, &sv);
        const size_t o = ((size_t) kvh * P + (size_t) j * kSpPage + c) * 256 + d;
        k16[o] = __float2half(__half2float(sk[d / qb]) * (float) rk[d]);
        v16[o] = __float2half(__half2float(sv[d / qb]) * (float) rv[d]);
    }
}
/// mark[kvh][page - pb] = 1 for the selected pages (sel), 0 for the rest.  grid (HKV), block 256.
__global__ void k_sp_mark(const int* sel, int S, int pb, int n, unsigned char* mark) {
    const int kvh = blockIdx.x;
    for (int i = threadIdx.x; i < n; i += blockDim.x) mark[(size_t) kvh * n + i] = 0;
    __syncthreads();
    for (int j = threadIdx.x; j < S; j += blockDim.x) mark[(size_t) kvh * n + sel[(size_t) kvh * S + j] - pb] = 1;
}
/// The tail estimate (STRATA_Q36_SP_TAIL): each unselected far page as one cell of its estimated mass (lm) and its
/// mean V, as one more partial of row (t, h) at slot `slot`: m = the largest log-mass, l = the sum of exp(lm - m),
/// acc = that sum weighted by the mean Vs.  grid (T * H), block 256.
__global__ void k_sp_tail(const float* lm, const unsigned char* mark, __half* const* stab, int pb, int n, int T, int H,
                          int HKV, int slot, int n_chunk, float* pacc, float* pm, float* pl) {
    __shared__ float sh[kThreads];
    const int row = blockIdx.x, t = row / H, h = row % H, G = H / HKV, kvh = h / G, g = h % G, d = threadIdx.x;
    const int TG = T * G;
    float mx = -INFINITY;
    for (int i = d; i < n; i += blockDim.x)
        if (!mark[(size_t) kvh * n + i]) mx = fmaxf(mx, lm[((size_t) kvh * n + i) * TG + t * G + g]);
    mx = block_max(mx, sh);
    float acc = 0.f, l = 0.f;
    if (mx > -INFINITY)
        for (int i = 0; i < n; ++i) {
            if (mark[(size_t) kvh * n + i]) continue;
            const int page = pb + i;
            const float w = expf(lm[((size_t) kvh * n + i) * TG + t * G + g] - mx);
            const __half* st = stab[page / kSpPagesSeg] + ((size_t) (page % kSpPagesSeg) * HKV + kvh) * kSpStat;
            acc += w * __half2float(st[512 + d]);
            l += w;
        }
    const size_t o = (size_t) row * n_chunk + slot;
    pacc[o * 256 + d] = acc;
    if (d == 0) { pm[o] = mx; pl[o] = l; }
}
/// The top S of score[kvh][0 .. n) per KV head, in page order: a threshold by bisection (count(>= t) >= S, 32
/// steps), then the pages at or above it in page order until S. Writes sel[kvh][0 .. S) (pages, pb added).
/// grid (HKV), block 1024.
__global__ void k_sp_select(const float* score, int n, int S, int pb, int* sel) {
    __shared__ float rlo[1024], rhi[1024];
    __shared__ int cnt[1024];
    const int kvh = blockIdx.x, tid = threadIdx.x;
    const float* sc = score + (size_t) kvh * n;
    float lo = INFINITY, hi = -INFINITY;
    for (int i = tid; i < n; i += 1024) { lo = fminf(lo, sc[i]); hi = fmaxf(hi, sc[i]); }
    rlo[tid] = lo; rhi[tid] = hi;
    __syncthreads();
    for (int o = 512; o > 0; o >>= 1) {
        if (tid < o) { rlo[tid] = fminf(rlo[tid], rlo[tid + o]); rhi[tid] = fmaxf(rhi[tid], rhi[tid + o]); }
        __syncthreads();
    }
    float t_lo = rlo[0], t_hi = rhi[0];
    __syncthreads();
    for (int it = 0; it < 32; ++it) {
        const float mid = 0.5f * (t_lo + t_hi);
        int c = 0;
        for (int i = tid; i < n; i += 1024) c += sc[i] >= mid;
        cnt[tid] = c;
        __syncthreads();
        for (int o = 512; o > 0; o >>= 1) { if (tid < o) cnt[tid] += cnt[tid + o]; __syncthreads(); }
        const int total = cnt[0];
        __syncthreads();
        if (total >= S) t_lo = mid; else t_hi = mid;
    }
    const float thr = t_lo;
    const int per = (n + 1023) / 1024, b = tid * per, e = min(n, b + per);
    int c = 0;
    for (int i = b; i < e; ++i) c += sc[i] >= thr;
    cnt[tid] = c;
    __syncthreads();
    if (tid == 0) {   // exclusive prefix over the threads' ranges
        int run = 0;
        for (int i = 0; i < 1024; ++i) { const int v = cnt[i]; cnt[i] = run; run += v; }
    }
    __syncthreads();
    int w = cnt[tid];
    for (int i = b; i < e && w < S; ++i)
        if (sc[i] >= thr) sel[(size_t) kvh * S + w++] = pb + i;
}
/// The compact cache: per KV head, slots 0 .. S - 1 the selected pages (sel[kvh][j]), then the recent pages from
/// page rp (nr of them), each 32 cells copied from the segments (values, then the scales) into a contiguous cache of
/// cap cells (the layout k_attn_part_q8 reads with ctx = cap).  grid (S + nr, HKV), block 256.
__global__ void k_sp_gather(KvTab kt, const int* sel, int S, int rp, int HKV, int qb, int cap, int8_t* ck, int8_t* cv,
                            int sealed = 0) {
    const int j = blockIdx.x, kvh = blockIdx.y, tid = threadIdx.x;
    const int page = j < S ? sel[(size_t) kvh * S + j] : rp + (j - S);
    const int nb = 256 / qb;
    if ((page + 1) * kSpPage <= sealed) {   // KVarN-6: the page's 32 rows decoded from its tile's record
        const int cell = page * kSpPage, tile = cell / kR6Tile, t_in = cell % kR6Tile;
        __shared__ __align__(16) uint8_t rsh[kSpPage * 192 + 2048 + kR6Codes];   // (codes rows, the axes at kR6Codes)
        for (int kind = 0; kind < 2; ++kind) {
            const uint8_t* rec = r6_tile((kind ? kt.v : kt.k)[tile / (4096 / kR6Tile)], kvh, tile % (4096 / kR6Tile));
            int8_t* dst = kind ? cv : ck;
            r6_load(rec, t_in, kSpPage, rsh);
            for (int c = 0; c < kSpPage; ++c)
                r6_row_q8_sh(rsh, kind, c, t_in + c, dst + ((size_t) kvh * cap + (size_t) j * kSpPage + c) * 256,
                             (__half*) (dst + (size_t) HKV * cap * 256) + ((size_t) kvh * cap + (size_t) j * kSpPage + c) * nb);
            __syncthreads();
        }
        return;
    }
    for (int kind = 0; kind < 2; ++kind) {
        int8_t* const* tab = kind ? kt.v : kt.k;
        int8_t* dst = kind ? cv : ck;
        __half* sc;
        const int8_t* src = kv_row(nullptr, tab, kt.shift, kvh, page * kSpPage, HKV, 0, 256, qb, &sc);
        // values: 32 cells x 256 B contiguous in the segment
        const uint4* s4 = (const uint4*) src;
        uint4* d4 = (uint4*) (dst + ((size_t) kvh * cap + (size_t) j * kSpPage) * 256);
        for (int i = tid; i < kSpPage * 256 / 16; i += blockDim.x) d4[i] = s4[i];
        // scales: 32 cells x nb halves, contiguous too
        __half* ds = (__half*) (dst + (size_t) HKV * cap * 256) + ((size_t) kvh * cap + (size_t) j * kSpPage) * nb;
        for (int i = tid; i < kSpPage * nb; i += blockDim.x) ds[i] = sc[i];
    }
}
/// k_kv_q8_f16 over a segmented cache (KvTab): cells [pb, pb + P) dequantized into compact [HKV][P][HD] halves.
__global__ void k_kv_q8_f16_tab(KvTab kt, __half* k16, __half* v16, int pb, int P, int HD, int HKV, int qb) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) HKV * P * HD) return;
    const int64_t per = (int64_t) P * HD;
    const int kvh = (int) (i / per), rest = (int) (i % per);
    const int p = pb + rest / HD, d = rest % HD;
    __half *ks, *vs;
    const int8_t* kr = kv_row(nullptr, kt.k, kt.shift, kvh, p, HKV, 0, HD, qb, &ks);
    const int8_t* vr = kv_row(nullptr, kt.v, kt.shift, kvh, p, HKV, 0, HD, qb, &vs);
    k16[i] = __float2half(__half2float(ks[d / qb]) * (float) kr[d]);
    v16[i] = __float2half(__half2float(vs[d / qb]) * (float) vr[d]);
}
/// STRATA_Q36_ATT_FAST: k_kv_q8_f16_tab with 8 cells' values a thread (one segment lookup, an 8-byte load, a 16-byte
/// store each for K and V): the same arithmetic.  HD % 8 == 0 and qb % 8 == 0.
__global__ void k_kv_q8_f16_tab8(KvTab kt, __half* k16, __half* v16, int pb, int P, int HD, int HKV, int qb) {
    const int64_t i8 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i8 * 8 >= (int64_t) HKV * P * HD) return;
    const int64_t per = (int64_t) P * HD, i = i8 * 8;
    const int kvh = (int) (i / per), rest = (int) (i % per);
    const int p = pb + rest / HD, d = rest % HD;
    __half *ks, *vs;
    const int8_t* kr = kv_row(nullptr, kt.k, kt.shift, kvh, p, HKV, 0, HD, qb, &ks);
    const int8_t* vr = kv_row(nullptr, kt.v, kt.shift, kvh, p, HKV, 0, HD, qb, &vs);
    const float kd = __half2float(ks[d / qb]), vd = __half2float(vs[d / qb]);
    const int2 kq = *reinterpret_cast<const int2*>(kr + d), vq = *reinterpret_cast<const int2*>(vr + d);
    const int8_t* kb = reinterpret_cast<const int8_t*>(&kq);
    const int8_t* vb = reinterpret_cast<const int8_t*>(&vq);
    __align__(16) __half ko[8], vo[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        ko[j] = __float2half(kd * (float) kb[j]);
        vo[j] = __float2half(vd * (float) vb[j]);
    }
    *reinterpret_cast<uint4*>(k16 + i) = *reinterpret_cast<const uint4*>(ko);
    *reinterpret_cast<uint4*>(v16 + i) = *reinterpret_cast<const uint4*>(vo);
}
/// The blocked prompt attention (a context past the FP16 operands' room, STRATA_Q36_KV_RAM): one block of cells
/// [b0, b0 + Pb) of row (h, t): S16 = exp(S * scale - m_b) over the cells the row sees (0 past them), and the row's
/// m_b / l_b (max, sum; -inf / 0 when it sees none of the block).  grid (T, H), block 256.
__global__ void k_attn_softmax16_blk(const float* S, __half* S16, int ld, int T, int Pb, int b0, int pos0, float scale,
                                     float* mb, float* lb) {
    __shared__ float sh[kThreads];
    const int t = blockIdx.x, h = blockIdx.y;
    const float* row = S + ((size_t) h * T + t) * ld;
    __half* out = S16 + ((size_t) h * T + t) * ld;
    const int n = max(0, min(Pb, pos0 + t + 1 - b0));
    float mx = -INFINITY;
    for (int p = threadIdx.x; p < n; p += blockDim.x) mx = fmaxf(mx, row[p] * scale);
    mx = block_max(mx, sh);
    float sum = 0.f;
    for (int p = threadIdx.x; p < n; p += blockDim.x) sum += expf(row[p] * scale - mx);
    sum = block_sum(sum, sh);
    for (int p = threadIdx.x; p < Pb; p += blockDim.x) out[p] = __float2half(p < n ? expf(row[p] * scale - mx) : 0.f);
    if (threadIdx.x == 0) {
        mb[(size_t) t * gridDim.y + h] = n > 0 ? mx : -INFINITY;
        lb[(size_t) t * gridDim.y + h] = sum;
    }
}
/// The blocked prompt attention's merge: row (t, h)'s block output ob (unnormalized, its m_b / l_b) into the running
/// acc / m / l (the online softmax); `first` starts them.  grid (T * H), block HD.
__global__ void k_attn_blk_merge(float* acc, const float* ob, float* m, float* l, const float* mb, const float* lb,
                                 int HD, bool first) {
    const int r = blockIdx.x, d = threadIdx.x;
    const float mo = first ? -INFINITY : m[r], lo = first ? 0.f : l[r];
    const float mbr = mb[r], lbr = lb[r];
    const float mn = fmaxf(mo, mbr);
    const float a = mo == -INFINITY ? 0.f : expf(mo - mn);
    const float b = mbr == -INFINITY ? 0.f : expf(mbr - mn);
    const size_t i = (size_t) r * HD + d;
    acc[i] = (first ? 0.f : acc[i] * a) + ob[i] * b;
    __syncthreads();
    if (d == 0) {
        m[r] = mn;
        l[r] = lo * a + lbr * b;
    }
}
/// The blocked prompt attention's end: acc / l times sigmoid(gate).  grid (T * H), block HD.
__global__ void k_attn_blk_end(float* acc, const float* l, const float* gate, int HD) {
    const size_t i = (size_t) blockIdx.x * HD + threadIdx.x;
    acc[i] = acc[i] / l[blockIdx.x] * sigm(gate[i]);
}
/// STRATA_Q36_FA=1: the prompt's attention fused (a flash-attention kernel; the GEMM path writes every score to memory
/// and reloads K / V per query head). A block takes kFaQ tokens x the kFaG query heads that share one KV head (64 rows),
/// walks the cells [b0, b0 + Pb) a row can see in tiles of kFaK, scores with FP16 dot products in FP32 (as the GEMMs),
/// an online softmax in FP32, and the values in FP32. q16 [T][H][256] f16; k16 / v16 [HKV][Pb][256] f16 (cells b0 ..).
/// FINAL: out [T][H][256] = O / l * sigmoid(gate); else the block of cells' unnormalized O, its max and sum (ob / mb / lb,
/// row t * H + h) for k_attn_blk_merge.  grid (ceil(T / kFaQ), HKV), block 256.
constexpr int kFaQ = 8, kFaG = 8, kFaK = 16, kFaHD = 256, kFaR = kFaQ * kFaG, kFaPad = 8;
template <bool FINAL>
__global__ void __launch_bounds__(256) k_fa_prompt(const __half* __restrict__ q16, const __half* __restrict__ k16,
                                                   const __half* __restrict__ v16, int T, int H, int Pb, int ld_cells, int b0, int pos0,
                                                   float scale, const float* __restrict__ gate, float* __restrict__ out,
                                                   float* __restrict__ mb, float* __restrict__ lb) {
#if defined(STRATA_USE_HIP)
    // CUDA: over the 48 KiB static shared-memory limit (HIP allows 64 KiB); the switch is refused on CUDA
    constexpr int HD = kFaHD, QS = HD + kFaPad;
    __shared__ __align__(16) __half sQ[kFaR * QS];
    __shared__ __align__(16) __half sK[kFaK * QS];
    __shared__ __align__(16) float sV[kFaK * HD];
    __shared__ float sS[kFaR][kFaK + 1];
    __shared__ float sM[kFaR], sL[kFaR], sA[kFaR];
    const int tid = threadIdx.x, kvh = blockIdx.y, t0 = blockIdx.x * kFaQ;
    // the Q tile: row r = token r / kFaG, head kvh * kFaG + r % kFaG (8 halves a load, 8 loads a thread)
    for (int i = tid; i < kFaR * HD / 8; i += 256) {
        const int r = i / (HD / 8), d = (i % (HD / 8)) * 8, t = t0 + r / kFaG;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < T) v = *(const uint4*) (q16 + ((size_t) t * H + kvh * kFaG + r % kFaG) * HD + d);
        *(uint4*) (sQ + r * QS + d) = v;
    }
    if (tid < kFaR) { sM[tid] = -INFINITY; sL[tid] = 0.f; }
    // O: rows ro, ro + 1, columns dg * 32 .. + 32 (64 accumulators)
    const int ro = (tid / 8) * 2, dg = tid % 8;
    float o0[32], o1[32];
    for (int i = 0; i < 32; ++i) o0[i] = o1[i] = 0.f;
    const int t_last = min(T - 1, t0 + kFaQ - 1);
    const int c_end = min(Pb, pos0 + t_last + 1 - b0);   // past it no row of the tile sees a cell
    const __half* kh = k16 + (size_t) kvh * ld_cells * HD;   // (a KV head's cells ld_cells apart: Pb, or ctx in place)
    const __half* vh = v16 + (size_t) kvh * ld_cells * HD;
    // scores: rows sr, sr + 1 x cells sc, sc + 1
    const int sr = (tid / 8) * 2, sc = (tid % 8) * 2;
    for (int c0 = 0; c0 < c_end; c0 += kFaK) {
        __syncthreads();   // (the previous tile's sV / sS reads are done; the Q tile and sM are written)
        for (int i = tid; i < kFaK * HD / 8; i += 256) {
            const int c = i / (HD / 8), d = (i % (HD / 8)) * 8;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (c0 + c < Pb) {
                kv = *(const uint4*) (kh + (size_t) (c0 + c) * HD + d);
                vv = *(const uint4*) (vh + (size_t) (c0 + c) * HD + d);
            }
            *(uint4*) (sK + c * QS + d) = kv;
            const __half* vp = (const __half*) &vv;
            for (int j = 0; j < 8; ++j) sV[c * HD + d + j] = __half2float(vp[j]);
        }
        __syncthreads();
        {   // S = Q K^T * scale, the causal mask
            float a00 = 0.f, a01 = 0.f, a10 = 0.f, a11 = 0.f;
            const __half* q0p = sQ + sr * QS;
            const __half* q1p = q0p + QS;
            const __half* k0p = sK + sc * QS;
            const __half* k1p = k0p + QS;
#pragma unroll 4
            for (int d = 0; d < HD; d += 8) {
                const uint4 qa = *(const uint4*) (q0p + d), qb = *(const uint4*) (q1p + d);
                const uint4 ka = *(const uint4*) (k0p + d), kb = *(const uint4*) (k1p + d);
                const __half2* qa2 = (const __half2*) &qa;
                const __half2* qb2 = (const __half2*) &qb;
                const __half2* ka2 = (const __half2*) &ka;
                const __half2* kb2 = (const __half2*) &kb;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
#if defined(STRATA_USE_HIP)
                    a00 = __builtin_amdgcn_fdot2(qa2[j], ka2[j], a00, false);
                    a01 = __builtin_amdgcn_fdot2(qa2[j], kb2[j], a01, false);
                    a10 = __builtin_amdgcn_fdot2(qb2[j], ka2[j], a10, false);
                    a11 = __builtin_amdgcn_fdot2(qb2[j], kb2[j], a11, false);
#else
                    const float2 fa = __half22float2(qa2[j]), fb = __half22float2(qb2[j]);
                    const float2 ga = __half22float2(ka2[j]), gb = __half22float2(kb2[j]);
                    a00 += fa.x * ga.x + fa.y * ga.y; a01 += fa.x * gb.x + fa.y * gb.y;
                    a10 += fb.x * ga.x + fb.y * ga.y; a11 += fb.x * gb.x + fb.y * gb.y;
#endif
                }
            }
            const int p0r = pos0 + t0 + sr / kFaG, p1r = pos0 + t0 + (sr + 1) / kFaG;   // the rows' cells
            const int ca = b0 + c0 + sc, cb = ca + 1;
            const bool okc_a = c0 + sc < Pb, okc_b = c0 + sc + 1 < Pb;
            sS[sr][sc] = (okc_a && ca <= p0r) ? a00 * scale : -INFINITY;
            sS[sr][sc + 1] = (okc_b && cb <= p0r) ? a01 * scale : -INFINITY;
            sS[sr + 1][sc] = (okc_a && ca <= p1r) ? a10 * scale : -INFINITY;
            sS[sr + 1][sc + 1] = (okc_b && cb <= p1r) ? a11 * scale : -INFINITY;
        }
        __syncthreads();
        {   // the online softmax: 4 threads a row, 4 cells each
            const int r = tid / 4, q = tid % 4;
            float mx = -INFINITY;
            for (int c = q * 4; c < q * 4 + 4; ++c) mx = fmaxf(mx, sS[r][c]);
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2, 4));
            const float mo = sM[r];
            const float mn = fmaxf(mo, mx);
            float sum = 0.f;
            for (int c = q * 4; c < q * 4 + 4; ++c) {
                const float p = mn == -INFINITY ? 0.f : expf(sS[r][c] - mn);
                sS[r][c] = p;
                sum += p;
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1, 4);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2, 4);
            if (q == 0) {
                const float a = (mo == -INFINITY) ? 0.f : expf(mo - mn);
                sA[r] = a;
                sL[r] = sL[r] * a + sum;
                sM[r] = mn;
            }
        }
        __syncthreads();
        {   // O = O * alpha + P V
            const float al0 = sA[ro], al1 = sA[ro + 1];
            for (int i = 0; i < 32; ++i) { o0[i] *= al0; o1[i] *= al1; }
            const int nc = min(kFaK, c_end - c0);
            for (int c = 0; c < nc; ++c) {
                const float p0 = sS[ro][c], p1 = sS[ro + 1][c];
                const float4* vp = (const float4*) (sV + c * HD + dg * 32);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float4 v = vp[i];
                    o0[i * 4 + 0] += p0 * v.x; o0[i * 4 + 1] += p0 * v.y; o0[i * 4 + 2] += p0 * v.z; o0[i * 4 + 3] += p0 * v.w;
                    o1[i * 4 + 0] += p1 * v.x; o1[i * 4 + 1] += p1 * v.y; o1[i * 4 + 2] += p1 * v.z; o1[i * 4 + 3] += p1 * v.w;
                }
            }
        }
    }
    __syncthreads();
    for (int k = 0; k < 2; ++k) {
        const int r = ro + k, t = t0 + r / kFaG;
        if (t >= T) continue;
        const int h = kvh * kFaG + r % kFaG;
        const size_t base = ((size_t) t * H + h) * HD + dg * 32;
        const float* o = k ? o1 : o0;
        if (FINAL) {
            const float inv = sL[r] > 0.f ? 1.f / sL[r] : 0.f;
            for (int i = 0; i < 32; ++i) out[base + i] = o[i] * inv * sigm(gate[base + i]);
        } else {
            for (int i = 0; i < 32; ++i) out[base + i] = o[i];
            if (dg == 0) { mb[(size_t) t * H + h] = sM[r]; lb[(size_t) t * H + h] = sL[r]; }
        }
    }
#endif
}
/// The prompt's causal softmax: row (h, t) of S (ld floats, P cells) -> softmax(S * scale) over the cells
/// [0, pos0 + t], 0 past them, as FP16 probabilities (S16, the same row offsets, ld halves).  grid (T, H), block 256.
#if !defined(STRATA_USE_HIP)
/// STRATA_Q36_FA2=1 (SlenderEngine, CUDA, Q36-Q Q6): the prompt attention fused on tensor cores (WMMA m16n16k16, FP16
/// operands as the GEMM path's, FP32 accumulation), an online softmax in FP32 and no score buffer. A block takes 8 tokens
/// x the 8 query heads of one KV head (64 rows) and walks the cells they see in tiles of 64: S = Q K^T into shared memory,
/// the softmax step (4 threads a row) writes FP16 probabilities and each row's rescale, then O = O * alpha + P V in
/// registers. WMMA leaves the accumulator's element-to-row map unspecified, so it is read from a fragment loaded from a
/// matrix of row numbers. out[T][H][256] = O / l (k_gate_mul gates it, as on the GEMM path). The sums run in another
/// order than cuBLAS's and the probabilities are rounded before normalizing: rounding-level, KL-checked.
/// grid (ceil(T / 8), HKV), block 256, kSmem bytes of dynamic shared memory.
namespace fa2 {
constexpr int Q = 8, G = 8, R = Q * G, BK = 64, HD = 256, LDH = HD + 8, LDS = BK + 4, LDP = BK + 8;
constexpr size_t kSmem = (size_t) R * LDH * 2 + (size_t) BK * LDH * 2 + (size_t) R * LDS * 4 + (size_t) R * LDP * 2 + 3 * R * 4;
}  // namespace fa2
/// STRATA_Q36_FA2_Q8=1 (Q8 = true): the K / V tiles read from the 8-bit cache (int8 [HKV][ld_cells][HD], then the FP16
/// scales, one per qb values) and dequantized as k_kv_q8_f16 does (FP16 of scale x value): the same operands, no FP16
/// copy of the cache (2 x HKV x ctx x HD halves: 0.5 GiB at 262K).
template <bool Q8>
__device__ __forceinline__ uint4 fa2_load8(const __half* h16, const int8_t* c8, const __half* sc8, size_t idx, int qb) {
    if constexpr (!Q8) {
        return *(const uint4*) (h16 + idx);
    } else {
        const uint2 raw = *(const uint2*) (c8 + idx);
        const float sc = __half2float(sc8[idx / (size_t) qb]);
        const int8_t* b = (const int8_t*) &raw;
        uint4 v;
        __half* o = (__half*) &v;
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = __float2half(sc * (float) b[i]);
        return v;
    }
}
template <bool Q8 = false>
__global__ void __launch_bounds__(256) k_fa2_prompt(const __half* __restrict__ q16, const __half* __restrict__ k16,
                                                    const __half* __restrict__ v16, int T, int H, int ld_cells, int pos0,
                                                    float scale, float* __restrict__ out, const int8_t* __restrict__ k8 = nullptr,
                                                    const int8_t* __restrict__ v8 = nullptr, int qb = 32) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    using namespace fa2;
    // Q8: the layer's scales follow its HKV x ld_cells x HD values
    const __half* ks8 = Q8 ? (const __half*) (k8 + (size_t) gridDim.y * ld_cells * HD) : nullptr;
    const __half* vs8 = Q8 ? (const __half*) (v8 + (size_t) gridDim.y * ld_cells * HD) : nullptr;
    extern __shared__ __align__(16) unsigned char fa2_sm[];
    __half* sQ = (__half*) fa2_sm;
    __half* sKV = sQ + R * LDH;
    float* sS = (float*) (sKV + BK * LDH);
    __half* sP = (__half*) (sS + R * LDS);
    float* sM = (float*) (sP + R * LDP);
    float* sL = sM + R;
    float* sA = sL + R;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, kvh = blockIdx.y, t0 = blockIdx.x * Q;
    for (int i = tid; i < R * HD / 8; i += 256) {   // Q: row r = token t0 + r / G, head kvh * G + r % G
        const int r = i / (HD / 8), d = (i % (HD / 8)) * 8, t = t0 + r / G;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < T) v = *(const uint4*) (q16 + ((size_t) t * H + kvh * G + r % G) * HD + d);
        *(uint4*) (sQ + r * LDH + d) = v;
    }
    if (tid < R) {
        sM[tid] = -INFINITY;
        sL[tid] = 0.f;
    }
    sS[(tid / 16) * LDS + tid % 16] = (float) (tid / 16);   // the row-number matrix (256 threads: 16 x 16)
    __syncthreads();
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> rowf;
    wmma::load_matrix_sync(rowf, sS, LDS, wmma::mem_row_major);
    const int rb = w & 3, ch = w >> 2;   // this warp's O rows rb * 16 .. and columns ch * 128 .. (S: columns ch * 32 ..)
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o[8];
#pragma unroll
    for (int f = 0; f < 8; ++f) wmma::fill_fragment(o[f], 0.f);
    const int c_end = pos0 + min(T - 1, t0 + Q - 1) + 1;   // past it no row of the block sees a cell
    const size_t head_off = (size_t) kvh * ld_cells * HD;
    const __half* kh = Q8 ? nullptr : k16 + head_off;
    const __half* vh = Q8 ? nullptr : v16 + head_off;
    const int sr = tid >> 2, sc0 = (tid & 3) * 16, s_tok = t0 + sr / G;
    const int s_lim = s_tok < T ? pos0 + s_tok + 1 : 0;   // the cells row sr sees
    for (int kb = 0; kb < c_end; kb += BK) {
        __syncthreads();   // the previous tile's V and P are no longer read
        for (int i = tid; i < BK * HD / 8; i += 256) {
            const int c = i / (HD / 8), d = (i % (HD / 8)) * 8;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (kb + c < c_end) v = fa2_load8<Q8>(kh, k8, ks8, (Q8 ? head_off : 0) + (size_t) (kb + c) * HD + d, qb);
            *(uint4*) (sKV + c * LDH + d) = v;
        }
        __syncthreads();
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> s0, s1;
            wmma::fill_fragment(s0, 0.f);
            wmma::fill_fragment(s1, 0.f);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b0, b1;
#pragma unroll 4
            for (int k0 = 0; k0 < HD; k0 += 16) {
                wmma::load_matrix_sync(a, sQ + rb * 16 * LDH + k0, LDH);
                wmma::load_matrix_sync(b0, sKV + (ch * 32) * LDH + k0, LDH);
                wmma::load_matrix_sync(b1, sKV + (ch * 32 + 16) * LDH + k0, LDH);
                wmma::mma_sync(s0, a, b0, s0);
                wmma::mma_sync(s1, a, b1, s1);
            }
            wmma::store_matrix_sync(sS + rb * 16 * LDS + ch * 32, s0, LDS, wmma::mem_row_major);
            wmma::store_matrix_sync(sS + rb * 16 * LDS + ch * 32 + 16, s1, LDS, wmma::mem_row_major);
        }
        __syncthreads();
        {   // the online softmax step: 4 threads a row, 16 cells each
            float sv[16], mx = -INFINITY;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                sv[i] = kb + sc0 + i < s_lim ? sS[sr * LDS + sc0 + i] * scale : -INFINITY;
                mx = fmaxf(mx, sv[i]);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float m_old = sM[sr], m_new = fmaxf(m_old, mx);
            float sum = 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float pv = sv[i] == -INFINITY ? 0.f : expf(sv[i] - m_new);
                sP[sr * LDP + sc0 + i] = __float2half(pv);
                sum += pv;
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            if ((tid & 3) == 0) {
                const float al = m_new == -INFINITY ? 1.f : expf(m_old - m_new);
                sA[sr] = al;
                sL[sr] = sL[sr] * al + sum;
                sM[sr] = m_new;
            }
        }
        for (int i = tid; i < BK * HD / 8; i += 256) {   // V over K (S is in shared memory already)
            const int c = i / (HD / 8), d = (i % (HD / 8)) * 8;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (kb + c < c_end) v = fa2_load8<Q8>(vh, v8, vs8, (Q8 ? head_off : 0) + (size_t) (kb + c) * HD + d, qb);
            *(uint4*) (sKV + c * LDH + d) = v;
        }
        __syncthreads();
#pragma unroll
        for (int f = 0; f < 8; ++f)
            for (int e = 0; e < o[f].num_elements; ++e) o[f].x[e] *= sA[rb * 16 + (int) rowf.x[e]];
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
#pragma unroll
        for (int k0 = 0; k0 < BK; k0 += 16) {
            wmma::load_matrix_sync(pa, sP + rb * 16 * LDP + k0, LDP);
#pragma unroll
            for (int f = 0; f < 8; ++f) {
                wmma::load_matrix_sync(vb, sKV + k0 * LDH + ch * 128 + f * 16, LDH);
                wmma::mma_sync(o[f], pa, vb, o[f]);
            }
        }
    }
    __syncthreads();
    float* stg = sS + w * 256;   // a 16 x 16 staging tile a warp
#pragma unroll
    for (int f = 0; f < 8; ++f) {
        wmma::store_matrix_sync(stg, o[f], 16, wmma::mem_row_major);
        __syncwarp();
        for (int e = lane; e < 256; e += 32) {
            const int r = rb * 16 + e / 16, t = t0 + r / G;
            if (t < T) out[((size_t) t * H + kvh * G + r % G) * HD + ch * 128 + f * 16 + e % 16] = stg[e] / sL[r];
        }
        __syncwarp();
    }
#else
    (void) q16; (void) k16; (void) v16; (void) T; (void) H; (void) ld_cells; (void) pos0;
    (void) scale; (void) out; (void) k8; (void) v8; (void) qb;
#endif
}
#endif
#if !defined(STRATA_USE_HIP)
// R3: k_fa2p_prompt - k_fa2_prompt with 32-cell tiles, K and V alternating through two shared-memory buffers by cp.async:
// V_j lands while S = Q K_j^T and the softmax run, K_{j+1} while O += P V_j. The same WMMA m16n16k16 FP16 math with FP32
// accumulation; the online softmax steps every 32 cells (k_fa2_prompt: 64): rounding-level against it.
// grid (ceil(T / 8), HKV), block 256, fa2p::kSmem bytes of dynamic shared memory.
namespace fa2p {
constexpr int Q = 8, G = 8, R = Q * G, BK = 32, HD = 256, LDH = HD + 8, LDS = BK + 4, LDP = BK + 8;
constexpr size_t kSmem = (size_t) R * LDH * 2 + 2 * (size_t) BK * LDH * 2 + (size_t) R * LDS * 4 + (size_t) R * LDP * 2 + 3 * R * 4;
__device__ __forceinline__ void cp16(void* smem, const void* gmem, bool valid) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    const int n = valid ? 16 : 0;   // 0: zero-fill
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(n));
#else   // before sm_80 (GTX 16, RTX 20): a plain copy, the same bytes (this kernel is off there by default: H3)
    *reinterpret_cast<uint4*>(smem) = valid ? *reinterpret_cast<const uint4*>(gmem) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void commit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void wait_all() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_all;\n" ::);
#endif
}
}  // namespace fa2p
// R5 segments (STRATA_Q36_FA2_SEG): cells [c_lo, c_hi) only, k16 / v16 holding those cells from c_lo (ld_cells apart a KV
// head); flags bit 0: the first segment (start from nothing), bit 1: the last (out = O / l). Between segments out holds the
// unnormalized O and sml the rows' (m, l), both FP32: the same arithmetic as one pass (segments are multiples of BK).
__global__ void __launch_bounds__(256) k_fa2p_prompt(const __half* __restrict__ q16, const __half* __restrict__ k16,
                                                     const __half* __restrict__ v16, int T, int H, int ld_cells, int pos0,
                                                     float scale, float* __restrict__ out, int c_lo = 0, int c_hi = 0x7fffffff,
                                                     int flags = 3, float* __restrict__ sml = nullptr) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    using namespace fa2p;
    extern __shared__ __align__(16) unsigned char fa2p_sm[];
    __half* sQ = (__half*) fa2p_sm;
    __half* sK = sQ + R * LDH;      // buffer 0: K tiles
    __half* sV = sK + BK * LDH;     // buffer 1: V tiles
    float* sS = (float*) (sV + BK * LDH);
    __half* sP = (__half*) (sS + R * LDS);
    float* sM = (float*) (sP + R * LDP);
    float* sL = sM + R;
    float* sA = sL + R;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, kvh = blockIdx.y, t0 = blockIdx.x * Q;
    const int c_end = min(pos0 + min(T - 1, t0 + Q - 1) + 1, c_hi);   // (this segment's end)
    const __half* kh = k16 + (size_t) kvh * ld_cells * HD;
    const __half* vh = v16 + (size_t) kvh * ld_cells * HD;
    auto stage = [&](__half* dst, const __half* src, int kb) {   // a 32-cell tile, 4 16-B pieces a thread
#pragma unroll
        for (int m = 0; m < BK * HD / 8 / 256; ++m) {
            const int i = tid + 256 * m, c = i / (HD / 8), d = (i % (HD / 8)) * 8;
            const bool ok = kb + c < c_end;
            cp16(dst + c * LDH + d, src + (size_t) (ok ? kb + c - c_lo : 0) * HD + d, ok);
        }
        commit();
    };
    if (c_lo < c_end) stage(sK, kh, c_lo);
    for (int i = tid; i < R * HD / 8; i += 256) {   // Q: row r = token t0 + r / G, head kvh * G + r % G
        const int r = i / (HD / 8), d = (i % (HD / 8)) * 8, t = t0 + r / G;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < T) v = *(const uint4*) (q16 + ((size_t) t * H + kvh * G + r % G) * HD + d);
        *(uint4*) (sQ + r * LDH + d) = v;
    }
    const bool first = flags & 1, last = flags & 2;
    if (tid < R) {
        const int t = t0 + tid / G;
        const size_t ri = (size_t) t * H + kvh * G + tid % G;
        sM[tid] = !first && t < T ? sml[2 * ri] : -INFINITY;
        sL[tid] = !first && t < T ? sml[2 * ri + 1] : 0.f;
    }
    sS[(tid / 16) * LDS + tid % 16] = (float) (tid / 16);   // the row-number matrix (16 x 16, LDS >= 16)
    __syncthreads();
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> rowf;
    wmma::load_matrix_sync(rowf, sS, LDS, wmma::mem_row_major);
    const int rb = w & 3, ch = w >> 2;   // O rows rb * 16.., columns ch * 128..; S: rows rb * 16, cells ch * 16..
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o[8];
#pragma unroll
    for (int f = 0; f < 8; ++f) wmma::fill_fragment(o[f], 0.f);
    __syncthreads();   // the row map read (sS is reused as staging below)
    if (!first) {   // the unnormalized O of the segments before, through a 16 x 16 staging tile a warp
        float* stg = sS + w * 256;
#pragma unroll
        for (int f = 0; f < 8; ++f) {
            for (int e = lane; e < 256; e += 32) {
                const int r = rb * 16 + e / 16, t = t0 + r / G;
                stg[e] = t < T ? out[((size_t) t * H + kvh * G + r % G) * HD + ch * 128 + f * 16 + e % 16] : 0.f;
            }
            __syncwarp();
            wmma::load_matrix_sync(o[f], stg, 16, wmma::mem_row_major);
            __syncwarp();
        }
    }
    const int sr = tid >> 2, sc0 = (tid & 3) * 8, s_tok = t0 + sr / G;
    const int s_lim = s_tok < T ? pos0 + s_tok + 1 : 0;
    wait_all();
    __syncthreads();   // K_0 and the row map read (sS is written below)
    for (int kb = c_lo; kb < c_end; kb += BK) {
        stage(sV, vh, kb);   // V_j while S and the softmax run
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> s0;
            wmma::fill_fragment(s0, 0.f);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b0;
#pragma unroll 8
            for (int k0 = 0; k0 < HD; k0 += 16) {
                wmma::load_matrix_sync(a, sQ + rb * 16 * LDH + k0, LDH);
                wmma::load_matrix_sync(b0, sK + (ch * 16) * LDH + k0, LDH);
                wmma::mma_sync(s0, a, b0, s0);
            }
            wmma::store_matrix_sync(sS + rb * 16 * LDS + ch * 16, s0, LDS, wmma::mem_row_major);
        }
        __syncthreads();   // S complete; every read of K_j done
        {   // the online softmax step: 4 threads a row, 8 cells each
            float sv[8], mx = -INFINITY;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sv[i] = kb + sc0 + i < s_lim ? sS[sr * LDS + sc0 + i] * scale : -INFINITY;
                mx = fmaxf(mx, sv[i]);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float m_old = sM[sr], m_new = fmaxf(m_old, mx);
            float sum = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float pv = sv[i] == -INFINITY ? 0.f : expf(sv[i] - m_new);
                sP[sr * LDP + sc0 + i] = __float2half(pv);
                sum += pv;
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            if ((tid & 3) == 0) {
                const float al = m_new == -INFINITY ? 1.f : expf(m_old - m_new);
                sA[sr] = al;
                sL[sr] = sL[sr] * al + sum;
                sM[sr] = m_new;
            }
        }
        wait_all();        // V_j (this thread's pieces)
        __syncthreads();   // V_j complete, P and the rescales written
        if (kb + BK < c_end) stage(sK, kh, kb + BK);   // K_{j+1} while O += P V_j
#pragma unroll
        for (int f = 0; f < 8; ++f)
            for (int e = 0; e < o[f].num_elements; ++e) o[f].x[e] *= sA[rb * 16 + (int) rowf.x[e]];
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
#pragma unroll
        for (int k0 = 0; k0 < BK; k0 += 16) {
            wmma::load_matrix_sync(pa, sP + rb * 16 * LDP + k0, LDP);
#pragma unroll
            for (int f = 0; f < 8; ++f) {
                wmma::load_matrix_sync(vb, sV + k0 * LDH + ch * 128 + f * 16, LDH);
                wmma::mma_sync(o[f], pa, vb, o[f]);
            }
        }
        wait_all();        // K_{j+1}
        __syncthreads();   // K_{j+1} complete; every read of V_j, P and sA done
    }
    __syncthreads();   // (sS as staging; sM / sL final)
    float* stg = sS + w * 256;   // a 16 x 16 staging tile a warp (R x LDS = 2304 floats >= 8 x 256)
#pragma unroll
    for (int f = 0; f < 8; ++f) {
        wmma::store_matrix_sync(stg, o[f], 16, wmma::mem_row_major);
        __syncwarp();
        for (int e = lane; e < 256; e += 32) {
            const int r = rb * 16 + e / 16, t = t0 + r / G;
            if (t < T) out[((size_t) t * H + kvh * G + r % G) * HD + ch * 128 + f * 16 + e % 16] = last ? stg[e] / sL[r] : stg[e];
        }
        __syncwarp();
    }
    if (!last && tid < R) {
        const int t = t0 + tid / G;
        if (t < T) {
            const size_t ri = (size_t) t * H + kvh * G + tid % G;
            sml[2 * ri] = sM[tid];
            sml[2 * ri + 1] = sL[tid];
        }
    }
#else
    (void) q16; (void) k16; (void) v16; (void) T; (void) H; (void) ld_cells; (void) pos0;
    (void) scale; (void) out; (void) c_lo; (void) c_hi; (void) flags; (void) sml;
#endif
}
#endif
__global__ void k_attn_softmax16(const float* S, __half* S16, int ld, int T, int P, int pos0, float scale) {
    __shared__ float sh[kThreads];
    const int t = blockIdx.x, h = blockIdx.y;
    const float* row = S + ((size_t) h * T + t) * ld;
    __half* out = S16 + ((size_t) h * T + t) * ld;
    const int n = min(P, pos0 + t + 1);
    float mx = -INFINITY;
    for (int p = threadIdx.x; p < n; p += blockDim.x) mx = fmaxf(mx, row[p] * scale);
    mx = block_max(mx, sh);
    float sum = 0.f;
    for (int p = threadIdx.x; p < n; p += blockDim.x) sum += expf(row[p] * scale - mx);
    sum = block_sum(sum, sh);
    const float inv = 1.0f / sum;
    for (int p = threadIdx.x; p < P; p += blockDim.x) out[p] = __float2half(p < n ? expf(row[p] * scale - mx) * inv : 0.f);
}
/// STRATA_Q36_ATT_F16: k_attn_softmax16 over FP16 scores already scaled (the GEMM's alpha), in place: row (h, t) of S16.
__global__ void k_attn_softmax16_h(__half* S16, int ld, int T, int P, int pos0) {
    __shared__ float sh[kThreads];
    const int t = blockIdx.x, h = blockIdx.y;
    __half* row = S16 + ((size_t) h * T + t) * ld;
    const int n = min(P, pos0 + t + 1);
    float mx = -INFINITY;
    for (int p = threadIdx.x; p < n; p += blockDim.x) mx = fmaxf(mx, __half2float(row[p]));
    mx = block_max(mx, sh);
    float sum = 0.f;
    for (int p = threadIdx.x; p < n; p += blockDim.x) sum += expf(__half2float(row[p]) - mx);
    sum = block_sum(sum, sh);
    const float inv = 1.0f / sum;
    for (int p = threadIdx.x; p < P; p += blockDim.x) row[p] = __float2half(p < n ? expf(__half2float(row[p]) - mx) * inv : 0.f);
}
/// STRATA_Q36_ATT_FAST: k_attn_softmax16_h in two passes instead of three - one read for the row's max and sum (online:
/// a running max, the sum rescaled when it grows), one read + write of the probabilities - 8 halves a load.  The same
/// probabilities up to the rounding of the sum.  ld % 8 == 0 (rows 16-byte aligned).  grid (T, H), block 256.
__device__ __forceinline__ void ms_merge(float& m, float& s, float m2, float s2) {
    const float mn = fmaxf(m, m2);
    s = (m == -INFINITY ? 0.f : s * __expf(m - mn)) + (m2 == -INFINITY ? 0.f : s2 * __expf(m2 - mn));
    m = mn;
}
__global__ void __launch_bounds__(256) k_attn_softmax16_h8(__half* S16, int ld, int T, int P, int pos0) {
    __shared__ float shm[8], shs[8];
    const int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    __half* row = S16 + ((size_t) h * T + t) * ld;
    const int n = min(P, pos0 + t + 1);
    float m = -INFINITY, sm = 0.f;
    for (int p0 = tid * 8; p0 < n; p0 += 256 * 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row + p0);
        const __half* hv = reinterpret_cast<const __half*>(&raw);
        float x[8], lm = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            x[j] = p0 + j < n ? __half2float(hv[j]) : -INFINITY;
            lm = fmaxf(lm, x[j]);
        }
        float ls = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) ls += x[j] == -INFINITY ? 0.f : __expf(x[j] - lm);
        ms_merge(m, sm, lm, ls);
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float m2 = __shfl_xor_sync(0xffffffffu, m, o, 32), s2 = __shfl_xor_sync(0xffffffffu, sm, o, 32);
        ms_merge(m, sm, m2, s2);
    }
    if ((tid & 31) == 0) { shm[tid >> 5] = m; shs[tid >> 5] = sm; }
    __syncthreads();
    if (tid < 32) {
        m = tid < 8 ? shm[tid] : -INFINITY;
        sm = tid < 8 ? shs[tid] : 0.f;
        for (int o = 4; o > 0; o >>= 1) {
            const float m2 = __shfl_xor_sync(0xffffffffu, m, o, 32), s2 = __shfl_xor_sync(0xffffffffu, sm, o, 32);
            ms_merge(m, sm, m2, s2);
        }
        if (tid == 0) { shm[0] = m; shs[0] = sm; }
    }
    __syncthreads();
    const float mx = shm[0], inv = 1.0f / shs[0];
    for (int p0 = tid * 8; p0 < P; p0 += 256 * 8) {
        __align__(16) __half out[8];
        if (p0 < n) {
            const uint4 raw = *reinterpret_cast<const uint4*>(row + p0);
            const __half* hv = reinterpret_cast<const __half*>(&raw);
#pragma unroll
            for (int j = 0; j < 8; ++j) out[j] = __float2half(p0 + j < n ? __expf(__half2float(hv[j]) - mx) * inv : 0.f);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) out[j] = __float2half(0.f);
        }
        if (p0 + 8 <= P) {
            *reinterpret_cast<uint4*>(row + p0) = *reinterpret_cast<const uint4*>(out);
        } else {
            for (int j = 0; j < 8 && p0 + j < P; ++j) row[p0 + j] = out[j];
        }
    }
}
/// The blocked variant (KV_RAM): the block's softmax over the cells the row sees, normalized within the block (an FP16
/// output stays in range), and m_b / l_b; k_h2f_rows multiplies the block's output by l_b again before the merge.
__global__ void k_attn_softmax16_h_blk(__half* S16, int ld, int T, int Pb, int b0, int pos0, float* mb, float* lb) {
    __shared__ float sh[kThreads];
    const int t = blockIdx.x, h = blockIdx.y;
    __half* row = S16 + ((size_t) h * T + t) * ld;
    const int n = max(0, min(Pb, pos0 + t + 1 - b0));
    float mx = -INFINITY;
    for (int p = threadIdx.x; p < n; p += blockDim.x) mx = fmaxf(mx, __half2float(row[p]));
    mx = block_max(mx, sh);
    float sum = 0.f;
    for (int p = threadIdx.x; p < n; p += blockDim.x) sum += expf(__half2float(row[p]) - mx);
    sum = block_sum(sum, sh);
    const float inv = sum > 0.f ? 1.0f / sum : 0.f;
    for (int p = threadIdx.x; p < Pb; p += blockDim.x) row[p] = __float2half(p < n ? expf(__half2float(row[p]) - mx) * inv : 0.f);
    if (threadIdx.x == 0) {
        mb[(size_t) t * gridDim.y + h] = n > 0 ? mx : -INFINITY;
        lb[(size_t) t * gridDim.y + h] = sum;
    }
}
/// STRATA_Q36_ATT_FAST: k_attn_softmax16_h_blk in two passes, 8 halves a load (as k_attn_softmax16_h8), with the block's
/// m_b / l_b.  grid (T, H), block 256.
__global__ void __launch_bounds__(256) k_attn_softmax16_h8_blk(__half* S16, int ld, int T, int Pb, int b0, int pos0,
                                                               float* mb, float* lb) {
    __shared__ float shm[8], shs[8];
    const int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    __half* row = S16 + ((size_t) h * T + t) * ld;
    const int n = max(0, min(Pb, pos0 + t + 1 - b0));
    float m = -INFINITY, sm = 0.f;
    for (int p0 = tid * 8; p0 < n; p0 += 256 * 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row + p0);
        const __half* hv = reinterpret_cast<const __half*>(&raw);
        float x[8], lm = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            x[j] = p0 + j < n ? __half2float(hv[j]) : -INFINITY;
            lm = fmaxf(lm, x[j]);
        }
        float ls = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) ls += x[j] == -INFINITY ? 0.f : __expf(x[j] - lm);
        ms_merge(m, sm, lm, ls);
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float m2 = __shfl_xor_sync(0xffffffffu, m, o, 32), s2 = __shfl_xor_sync(0xffffffffu, sm, o, 32);
        ms_merge(m, sm, m2, s2);
    }
    if ((tid & 31) == 0) { shm[tid >> 5] = m; shs[tid >> 5] = sm; }
    __syncthreads();
    if (tid < 32) {
        m = tid < 8 ? shm[tid] : -INFINITY;
        sm = tid < 8 ? shs[tid] : 0.f;
        for (int o = 4; o > 0; o >>= 1) {
            const float m2 = __shfl_xor_sync(0xffffffffu, m, o, 32), s2 = __shfl_xor_sync(0xffffffffu, sm, o, 32);
            ms_merge(m, sm, m2, s2);
        }
        if (tid == 0) { shm[0] = m; shs[0] = sm; }
    }
    __syncthreads();
    const float mx = shm[0], sum = shs[0], inv = sum > 0.f ? 1.0f / sum : 0.f;
    for (int p0 = tid * 8; p0 < Pb; p0 += 256 * 8) {
        __align__(16) __half out[8];
        if (p0 < n) {
            const uint4 raw = *reinterpret_cast<const uint4*>(row + p0);
            const __half* hv = reinterpret_cast<const __half*>(&raw);
#pragma unroll
            for (int j = 0; j < 8; ++j) out[j] = __float2half(p0 + j < n ? __expf(__half2float(hv[j]) - mx) * inv : 0.f);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) out[j] = __float2half(0.f);
        }
        if (p0 + 8 <= Pb) *reinterpret_cast<uint4*>(row + p0) = *reinterpret_cast<const uint4*>(out);
        else for (int j = 0; j < 8 && p0 + j < Pb; ++j) row[p0 + j] = out[j];
    }
    if (tid == 0) {
        mb[(size_t) t * gridDim.y + h] = n > 0 ? mx : -INFINITY;
        lb[(size_t) t * gridDim.y + h] = sum;
    }
}
/// FP16 attention output to FP32: out = o16 * sigmoid(gate) (gated) or out = o16, n values.
__global__ void k_h2f_gate(const __half* o16, const float* gate, float* out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = gate ? __half2float(o16[i]) * sigm(gate[i]) : __half2float(o16[i]);
}
/// out[r][d] = o16[r][d] * scale[r] (rows of HD): a block's normalized FP16 output back to k_attn_blk_merge's form.
__global__ void k_h2f_rows(const __half* o16, const float* scale, float* out, int HD, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(o16[i]) * scale[i / HD];
}
/// att *= sigmoid(gate) (the attention output gate), n values.
__global__ void k_gate_mul(float* att, const float* gate, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) att[i] *= sigm(gate[i]);
}

/// Picture rows over the embeddings of a chunk: x[r] = img[map[r]] for the rows with map[r] >= 0 (the rows of a picture's
/// <|image_pad|> cells).  grid (T), block 256.
__global__ void k_put_rows(float* x, const float* img, const int32_t* map, int n) {
    const int r = blockIdx.x;
    const int m = map[r];
    if (m < 0) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) x[(size_t) r * n + i] = img[(size_t) m * n + i];
}

/// The prompt's routed entries sorted by expert for MMQ: bounds[x] .. bounds[x + 1] are expert x's rows; sorted row r
/// holds entry dst[r] (= t * K + k, the row of the per-slot outputs) of token src[r].  The order inside an expert is the
/// atomics' (no output depends on it: every row's products are its own).  cnt / cur: n_expert ints of scratch.
__global__ void k_route_count(const int32_t* ids, int n_ent, int32_t* cnt) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n_ent) atomicAdd(&cnt[ids[e]], 1);
}
__global__ void k_route_scan(const int32_t* cnt, int n_expert, int32_t* bounds, int32_t* cur, int32_t* max_rows) {
    if (threadIdx.x != 0) return;
    int pos = 0, mx = 0;
    for (int x = 0; x < n_expert; ++x) {
        bounds[x] = pos;
        cur[x] = pos;
        pos += cnt[x];
        mx = max(mx, cnt[x]);
    }
    bounds[n_expert] = pos;
    *max_rows = mx;
}
__global__ void k_route_scatter(const int32_t* ids, int n_ent, int K_, int32_t* cur, int32_t* dst, int32_t* src,
                                int32_t* inv) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_ent) return;
    const int r = atomicAdd(&cur[ids[e]], 1);
    dst[r] = e;
    src[r] = e / K_;
    inv[e] = r;   // entry e's sorted row: where its down product lands
}

/// The greedy pick of one logits row: out = argmax (lowest id on ties).  Stage 1: `gridDim.x` blocks each write the
/// best of their stride into (pv, pi); stage 2 (one block, n = the stage-1 block count) reads those.
__global__ void k_argmax(const float* x, int n, int32_t* out, float* pv, int32_t* pi, bool stage2) {
    __shared__ float bv[kThreads];
    __shared__ int bi[kThreads];
    // row blockIdx.y: its logits (stage 1, n = the vocabulary) and its kArgBlocks partials
    x += (size_t) blockIdx.y * (stage2 ? 0 : n);
    pv += (size_t) blockIdx.y * 128;
    pi += (size_t) blockIdx.y * 128;
    out += blockIdx.y;
    float v = -INFINITY;
    int id = 0x7fffffff;
    if (stage2) {
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (pv[i] > v || (pv[i] == v && pi[i] < id)) { v = pv[i]; id = pi[i]; }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
            if (x[i] > v) { v = x[i]; id = i; }
    }
    bv[threadIdx.x] = v;
    bi[threadIdx.x] = id;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) {
            const float ov = bv[threadIdx.x + s];
            const int oi = bi[threadIdx.x + s];
            if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) {
                bv[threadIdx.x] = ov;
                bi[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (stage2) *out = bi[0];
        else { pv[blockIdx.x] = bv[0]; pi[blockIdx.x] = bi[0]; }
    }
}
constexpr int kArgBlocks = 128;   // (the row stride of k_argmax's partials)

/// M6 (STRATA_Q36_DRAFT_PMIN): a draft row's top probability, *out = 1 / sum_i exp(x_i - max) over x[0 .. n).
/// One block, blockDim a multiple of 32 (<= 1024). Float math: it only decides whether to draft.
__global__ void k_pmax(const float* x, int n, float* out) {
    __shared__ float sh[32];
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = (blockDim.x + 31) >> 5;
    float mx = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) mx = fmaxf(mx, x[i]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (l == 0) sh[w] = mx;
    __syncthreads();
    mx = sh[0];
    for (int k = 1; k < nw; ++k) mx = fmaxf(mx, sh[k]);
    __syncthreads();
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += __expf(x[i] - mx);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (l == 0) sh[w] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int k = 0; k < nw; ++k) t += sh[k];
        *out = t > 0.f ? 1.f / t : 0.f;
    }
}

// TD1 (Q36-T, STRATA_Q36_GPU_TOPK=1): the sampler's candidates on the GPU. A logit's key orders the logits by value, high
// first, ties by the lowest id (the host sampler's order); k_topk_chunk sorts a chunk of 2048 keys (bitonic, one block)
// and keeps its first K, run again on the kept keys until one chunk is left: the row's exact top K in order.
// TP2 (Q36-T, STRATA_Q36_SWQ=1): the prompt experts' SwiGLU and its q8_1 MMQ image in one pass (q36_swq.cu: compiled
// with --use_fast_math like MMQ::swiglu and quantize_mmq_q8_1, whose bytes it reproduces). lay: 1 D4, 2 DS4.
// (declared above the anonymous namespace: q36_swiglu_q8mmq)
// ggml type -> the q8_1 MMQ layout k_swiglu_q8mmq writes: 1 D4, 2 DS4, 0 neither (the two-pass path)
inline int swq_layout(int t) {
    switch (t) {
        case 8: case 6: case 11: case 14: return 1;   // Q8_0, Q5_0, Q3_K, Q6_K
        case 2: case 3: case 7: case 12: case 13: return 2;   // Q4_0, Q4_1, Q5_1, Q4_K, Q5_K
        default: return 0;
    }
}
constexpr int kTkN = 2048, kTkMax = 512;
__device__ __forceinline__ unsigned long long tk_key(float v, int i) {
    if (v == 0.f) v = 0.f;   // -0 ties +0 on the host
    unsigned u = __float_as_uint(v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);   // ascending with v
    return ((unsigned long long) (~u) << 32) | (unsigned) i;
}
__global__ void __launch_bounds__(1024) k_topk_chunk(const float* __restrict__ x, const unsigned long long* __restrict__ kin,
                                                     int n, int K, unsigned long long* __restrict__ kout) {
    __shared__ unsigned long long s[kTkN];
    const int base = blockIdx.x * kTkN;
    for (int i = threadIdx.x; i < kTkN; i += blockDim.x) {
        const int gi = base + i;
        s[i] = gi < n ? (x ? tk_key(x[gi], gi) : kin[gi]) : ~0ull;
    }
    __syncthreads();
    for (int k = 2; k <= kTkN; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < kTkN; i += blockDim.x) {
                const int l = i ^ j;
                if (l > i) {
                    const unsigned long long a = s[i], b = s[l];
                    if ((a > b) == ((i & k) == 0)) { s[i] = b; s[l] = a; }
                }
            }
            __syncthreads();
        }
    for (int i = threadIdx.x; i < K; i += blockDim.x) kout[(size_t) blockIdx.x * K + i] = s[i];
}
__global__ void k_gather_f(const float* __restrict__ x, const int32_t* __restrict__ ids, int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[ids[i]];
}

unsigned grid1(int64_t n, int b = kThreads) { return (unsigned) ((n + b - 1) / b); }

/// out[t][o] = W[o] . x[t] in FP32 for a prompt chunk's small F32 projections (the router, the GDN alpha / beta,
/// the shared expert's gate: n_out <= 256): a (16 TM) x 64 output tile per block, K in steps of 16 through shared
/// memory, TM x 4 outputs per thread (TM = 4 for the router, 1 for the 32-wide alpha / beta: more blocks).  hipBLAS
/// picked 8 x 8 / 16 x 16 tiles for these shapes (~10% of a prompt).  K % 4 == 0.
template <int TM>
__global__ void __launch_bounds__(256) k_sgemm_nt(const float* __restrict__ W, const float* __restrict__ x,
                                                  float* __restrict__ out, int K, int n_out, int T, int ldo, int kz) {
    constexpr int BM = 16 * TM, BN = 64, BK = 16;
    const int kb = blockIdx.z * kz, ke = min(K, kb + kz);   // split-K: this block's K range, its own partial
    out += (size_t) blockIdx.z * T * ldo;
    __shared__ float As[BK][BM + 4], Bs[BK][BN + 4];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int tm = (tid / 16) * TM, tn = (tid % 16) * 4;
    const int lr = tid / 4, lk = (tid % 4) * 4;   // this thread's loads: row lr of each tile, k lk .. lk + 3
    float acc[TM][4] = {};
    for (int k0 = kb; k0 < ke; k0 += BK) {
        if (lr < BM) {
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            if (m0 + lr < T && k0 + lk < ke) a = *reinterpret_cast<const float4*>(x + (size_t) (m0 + lr) * K + k0 + lk);
            As[lk][lr] = a.x; As[lk + 1][lr] = a.y; As[lk + 2][lr] = a.z; As[lk + 3][lr] = a.w;
        }
        float4 b = make_float4(0.f, 0.f, 0.f, 0.f);
        if (n0 + lr < n_out && k0 + lk < ke) b = *reinterpret_cast<const float4*>(W + (size_t) (n0 + lr) * K + k0 + lk);
        Bs[lk][lr] = b.x; Bs[lk + 1][lr] = b.y; Bs[lk + 2][lr] = b.z; Bs[lk + 3][lr] = b.w;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float ar[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) ar[i] = As[k][tm + i];
            const float4 bv = *reinterpret_cast<const float4*>(&Bs[k][tn]);
            const float br[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (m0 + tm + i < T && n0 + tn + j < n_out) out[(size_t) (m0 + tm + i) * ldo + n0 + tn + j] = acc[i][j];
}

/// P-1 (STRATA_Q36_SGEMM8=1): k_sgemm_nt for the router at prompt size without split-K (one K range): a 128 x 64 tile,
/// 8 x 4 outputs a thread, the next K step's global loads in registers while this one is summed. Every output is still
/// the sequential fmaf over k = 0 .. K-1 from 0, so the same bits as k_sgemm_nt with one split.  K % 16 == 0.
__global__ void __launch_bounds__(256) k_sgemm_nt8(const float* __restrict__ W, const float* __restrict__ x,
                                                   float* __restrict__ out, int K, int n_out, int T, int ldo) {
    constexpr int TM = 8, BM = 128, BN = 64, BK = 16;
    __shared__ float As[BK][BM + 4], Bs[BK][BN + 4];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int tm = (tid / 16) * TM, tn = (tid % 16) * 4;
    const int lr = tid / 4, lk = (tid % 4) * 4;   // loads: rows lr and lr + 64 of x's tile, row lr of W's; k lk .. lk + 3
    float acc[TM][4] = {};
    float4 a0, a1, b;
    auto fetch = [&](int k0) {
        const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
        a0 = m0 + lr < T ? *reinterpret_cast<const float4*>(x + (size_t) (m0 + lr) * K + k0 + lk) : z;
        a1 = m0 + lr + 64 < T ? *reinterpret_cast<const float4*>(x + (size_t) (m0 + lr + 64) * K + k0 + lk) : z;
        b = n0 + lr < n_out ? *reinterpret_cast<const float4*>(W + (size_t) (n0 + lr) * K + k0 + lk) : z;
    };
    fetch(0);
    for (int k0 = 0; k0 < K; k0 += BK) {
        As[lk][lr] = a0.x; As[lk + 1][lr] = a0.y; As[lk + 2][lr] = a0.z; As[lk + 3][lr] = a0.w;
        As[lk][lr + 64] = a1.x; As[lk + 1][lr + 64] = a1.y; As[lk + 2][lr + 64] = a1.z; As[lk + 3][lr + 64] = a1.w;
        Bs[lk][lr] = b.x; Bs[lk + 1][lr] = b.y; Bs[lk + 2][lr] = b.z; Bs[lk + 3][lr] = b.w;
        __syncthreads();
        if (k0 + BK < K) fetch(k0 + BK);
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            const float4 a4 = *reinterpret_cast<const float4*>(&As[k][tm]);
            const float4 a5 = *reinterpret_cast<const float4*>(&As[k][tm + 4]);
            const float ar[TM] = {a4.x, a4.y, a4.z, a4.w, a5.x, a5.y, a5.z, a5.w};
            const float4 bv = *reinterpret_cast<const float4*>(&Bs[k][tn]);
            const float br[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (m0 + tm + i < T && n0 + tn + j < n_out) out[(size_t) (m0 + tm + i) * ldo + n0 + tn + j] = acc[i][j];
}

/// P-1 (STRATA_Q36_SGEMM8=1 too): the delta-net alpha and beta products (32 outputs each, FP32) in one pass over x: k_sgemm_nt<1>'s
/// 16 x 64 tile with W rows 0-31 alpha's and 32-63 beta's, outputs to their own arrays. Each output the sequential fmaf
/// over k from 0, as k_sgemm_nt<1> with one split: the same bits, x read once instead of twice.
__global__ void __launch_bounds__(256) k_sgemm_ab(const float* __restrict__ Wa, const float* __restrict__ Wb,
                                                  const float* __restrict__ x, float* __restrict__ oa, float* __restrict__ ob,
                                                  int K, int T) {
    constexpr int BM = 16, BN = 64, BK = 16, HV = 32;
    __shared__ float As[BK][BM + 4], Bs[BK][BN + 4];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * BM;
    const int tm = tid / 16, tn = (tid % 16) * 4;
    const int lr = tid / 4, lk = (tid % 4) * 4;
    const float* wrow = lr < HV ? Wa + (size_t) lr * K : Wb + (size_t) (lr - HV) * K;
    float acc[4] = {};
    for (int k0 = 0; k0 < K; k0 += BK) {
        if (lr < BM) {
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            if (m0 + lr < T) a = *reinterpret_cast<const float4*>(x + (size_t) (m0 + lr) * K + k0 + lk);
            As[lk][lr] = a.x; As[lk + 1][lr] = a.y; As[lk + 2][lr] = a.z; As[lk + 3][lr] = a.w;
        }
        const float4 b = *reinterpret_cast<const float4*>(wrow + k0 + lk);
        Bs[lk][lr] = b.x; Bs[lk + 1][lr] = b.y; Bs[lk + 2][lr] = b.z; Bs[lk + 3][lr] = b.w;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            const float ar = As[k][tm];
            const float4 bv = *reinterpret_cast<const float4*>(&Bs[k][tn]);
            acc[0] = fmaf(ar, bv.x, acc[0]);
            acc[1] = fmaf(ar, bv.y, acc[1]);
            acc[2] = fmaf(ar, bv.z, acc[2]);
            acc[3] = fmaf(ar, bv.w, acc[3]);
        }
        __syncthreads();
    }
    if (m0 + tm >= T) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = tn + j;
        if (c < HV) oa[(size_t) (m0 + tm) * HV + c] = acc[j];
        else ob[(size_t) (m0 + tm) * HV + c - HV] = acc[j];
    }
}

/// P-1 (STRATA_Q36_SGEMM8=1 too): one output a row (the shared expert's sigmoid gate, n_out 1) at prompt size: a thread a row,
/// x staged 64 rows x 32 k at a time through shared memory (coalesced), the row's sum the sequential fmaf over k from 0 as
/// k_sgemm_nt<1> with one split: the same bits. k_sgemm_nt<1> ran a 16 x 64 tile for it (63 of 64 columns idle, 128 blocks).
__global__ void __launch_bounds__(64) k_gemv_rows1(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ out,
                                                   int K, int T) {
    __shared__ float xs[64][33];
    __shared__ float ws[32];
    const int t0 = blockIdx.x * 64, tid = threadIdx.x;
    float acc = 0.f;
    for (int k0 = 0; k0 < K; k0 += 32) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {   // 64 rows x 32 k = 512 float4 / 64 threads
            const int i = tid + 64 * m, r = i / 8, c = (i % 8) * 4;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t0 + r < T) v = *reinterpret_cast<const float4*>(x + (size_t) (t0 + r) * K + k0 + c);
            xs[r][c] = v.x; xs[r][c + 1] = v.y; xs[r][c + 2] = v.z; xs[r][c + 3] = v.w;
        }
        if (tid < 32) ws[tid] = w[k0 + tid];
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 32; ++k) acc = fmaf(xs[tid][k], ws[k], acc);
        __syncthreads();
    }
    if (t0 + tid < T) out[t0 + tid] = acc;
}

/// SP9: the one-expert bounds of the dense MMQ path, [0, rows).
__global__ void k_dm_bounds(int32_t* d, int32_t rows) {
    d[0] = 0;
    d[1] = rows;
}

/// out[i] = the sum of the split-K partials part[z][i] in order (deterministic), n values each.
__global__ void k_sum_splits(const float* part, float* out, int64_t n, int splits) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = 0.f;
    for (int z = 0; z < splits; ++z) a += part[(size_t) z * n + i];
    out[i] = a;
}

/// x f32 -> FP16 bits (the prompt GEMMs' activations).
__global__ void k_to_f16(const float* x, __half* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

/// The GDN conv for T tokens in ONE launch (the prompt): one block per 128-channel head, thread = channel, the
/// 3-entry history carried in registers across the tokens and written back at the end; SiLU, then the L2 norm of the
/// q/k heads (block < qk_heads) per token - fused_gdn_conv_l2's arithmetic, token after token.  History [channel][3].
__global__ void __launch_bounds__(128) k_conv_seq(float* hist, const float* qkv, const float* w, float* h, int C,
                                                  int qk_heads, float eps, int T, bool write,
                                                  float* const* hist_tab = nullptr, const int32_t* slot_rows = nullptr,
                                                  const int32_t* grow0 = nullptr, const int32_t* gcnt = nullptr) {
    __shared__ float part[4];
    if (hist_tab) {   // batch rows, grid y = group: group g's history is session slot_rows[g]'s; its rows are
                      // grow0[g] .. + gcnt[g] - 1 (one row at row g when there are no group arrays)
        const int g = blockIdx.y, r0 = grow0 ? grow0[g] : g;
        hist = hist_tab[slot_rows[g]];
        if (gcnt) T = gcnt[g];
        qkv += (size_t) r0 * C;
        h += (size_t) r0 * C;
    }
    const int c = blockIdx.x * 128 + threadIdx.x;
    float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2];
    // TILE mode (a prompt chunk: grid y > 1, no batch tables): the tiles of kConvTile tokens run side by side.  A tile's history
    // is the three inputs before its first token (exactly the values the sequential loop carries); tile 0 reads the old history,
    // and, as the only writer, stores the new one: the last three of (old history, inputs).  The arithmetic per token is the same.
    int t_first = 0, t_end = T;
    const bool tiled = hist_tab == nullptr && gridDim.y > 1;
    if (tiled) {
        t_first = (int) blockIdx.y * kConvTile;
        t_end = min(T, t_first + kConvTile);
        if (t_first == 0 && write) {
            const float o0 = v0, o1 = v1, o2 = v2;
            const float old3[3] = {o0, o1, o2};
            for (int k = 0; k < 3; ++k) {
                const int idx = T - 3 + k;
                hist[c * 3 + k] = idx >= 0 ? qkv[(size_t) idx * C + c] : old3[idx + 3];
            }
        }
        if (t_first > 0) {
            v0 = qkv[(size_t) (t_first - 3) * C + c];
            v1 = qkv[(size_t) (t_first - 2) * C + c];
            v2 = qkv[(size_t) (t_first - 1) * C + c];
        }
        if (t_first >= T) return;
    }
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    const bool qk = (int) blockIdx.x < qk_heads;
    for (int t = t_first; t < t_end; ++t) {
        const float x = qkv[(size_t) t * C + c];
        const float sum = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        v0 = v1;
        v1 = v2;
        v2 = x;
        float y = sum / (1.0f + __expf(-sum));
        if (qk) {
            float sq = y * y;
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
            __syncthreads();
            const float ss = part[0] + part[1] + part[2] + part[3];
            __syncthreads();
            y *= rsqrtf(ss + eps);
        }
        h[(size_t) t * C + c] = y;
    }
    if (!write || tiled) return;   // a verify window: the history is commit()'s to move; tiles: tile 0 stored it
    hist[c * 3] = v0;
    hist[c * 3 + 1] = v1;
    hist[c * 3 + 2] = v2;
}

/// The gated delta rule + SiLU-gated norm for T tokens in ONE launch (the prompt): fused_gdn_step_norm's kernel
/// (block = one V head, 128 columns x 4 row groups, state [row][head][col]) with its 32 state rows per thread kept in
/// registers across the tokens.  h (T, C) = q | k | v, gate / beta (T, HV), z / y (T, ZV).
__global__ void __launch_bounds__(512) k_gdn_seq(float* state, const float* h, int C, const float* gate,
                                                 const float* beta, const float* z, const float* gamma, float eps,
                                                 float* y, int h_k, int h_v, int T, bool write,
                                                 float* const* state_tab = nullptr, const int32_t* slot_rows = nullptr,
                                                 const int32_t* grow0 = nullptr, const int32_t* gcnt = nullptr) {
    constexpr int S = 128, RG = 4, RPG = 32;
    if (state_tab) {   // batch rows, grid y = group (see k_conv_seq)
        const int g = blockIdx.y, r = grow0 ? grow0[g] : g;
        state = state_tab[slot_rows[g]];
        if (gcnt) T = gcnt[g];
        h += (size_t) r * C;
        gate += (size_t) r * h_v;
        beta += (size_t) r * h_v;
        z += (size_t) r * h_v * S;
        if (y) y += (size_t) r * h_v * S;
    }
    __shared__ float sk[S], sq[S];
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[S * RG / 32];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col;
    const int qh = head % h_k;
    const int ZV = h_v * S;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < T; ++t) {
        const float* ht = h + (size_t) t * C;
        if (tid < S) { sk[tid] = ht[h_k * S + qh * S + tid]; sq[tid] = ht[qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (ht[2 * h_k * S + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        red_o[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
        __syncthreads();
        if (rg == 0 && y != nullptr) {   // (the commit runs without outputs)
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * ZV + head * S + col];
            y[(size_t) t * ZV + head * S + col] = oc * scale * gamma[col] * (zz / (1.0f + __expf(-zz)));
        }
        __syncthreads();   // sk / sq / the reductions are rewritten by the next token
    }
    if (!write) return;   // a verify window: the state is commit()'s to write
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
}

/// The prompt's gated delta rule with more parallelism: a state column's update needs only that column (kv, delta and
/// the output o all reduce over the rows), so a V head splits into kGdnColGroups blocks of 128 / kGdnColGroups columns,
/// each with 16 row groups of 8 rows (512 threads, 8 state values per thread in registers).  Writes the raw outputs
/// o (T, HV * 128); k_gdn_norm applies the SiLU-gated RMS norm.  grid (HV, kGdnColGroups), block (32, 16).
/// STRATA_Q36_GDN_COLS=8 / 16 (Q9): the same kernel with a V head in 8 or 16 column blocks (256 / 128 threads, more
/// blocks in flight, cheaper barriers); every column's sums are the same (16 row groups of 8 rows): the same bits.
constexpr int kGdnColGroups = 4;
template <int CG = kGdnColGroups>
__global__ void __launch_bounds__(512) k_gdn_seq_cols(float* state, const float* h, int C, const float* gate,
                                                      const float* beta, float* o_raw, int h_k, int h_v, int T) {
    constexpr int S = 128, NC = S / CG, RG = 16, RPG = S / RG;
    static_assert(NC * RG >= S, "the k / q loads need 128 threads");
    // two barriers per token (was three): sk / sq are double-buffered, and the output sum of token t is done after token t + 1's first
    // barrier, off the chain of the recurrence (red_o is read between that barrier and the next one, written after it)
    __shared__ float sk[2][S], sq[2][S];
    __shared__ float red_kv[RG][NC];
    __shared__ float red_o[RG][NC];
    const int head = blockIdx.x, cl = threadIdx.x, rg = threadIdx.y, tid = rg * NC + cl;
    const int col = blockIdx.y * NC + cl;
    const int qh = head % h_k;
    float sv[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) sv[r] = base[r * row_stride];
    // the next token's inputs are loaded while this one is computed (the loads were the head of every iteration)
    float nsk = 0.0f, nsq = 0.0f, nvv = 0.0f, ngate = 0.0f, nbeta = 0.0f;
    auto load = [&](int t) {
        const float* ht = h + (size_t) t * C;
        if (tid < S) { nsk = ht[h_k * S + qh * S + tid]; nsq = ht[qh * S + tid]; }
        nvv = ht[2 * h_k * S + head * S + col];
        ngate = gate[(size_t) t * h_v + head];
        nbeta = beta[(size_t) t * h_v + head];
    };
    if (T > 0) load(0);
    for (int t = 0; t < T; ++t) {
        const int par = t & 1;
        if (tid < S) { sk[par][tid] = nsk; sq[par][tid] = nsq; }
        const float vcur = nvv, gcur = ngate, bcur = nbeta;
        if (t + 1 < T) load(t + 1);
        __syncthreads();
        if (t > 0 && rg == 0) {   // token t - 1's output
            float oc = 0.0f;
#pragma unroll
            for (int i = 0; i < RG; ++i) oc += red_o[i][cl];
            o_raw[(size_t) (t - 1) * h_v * S + head * S + col] = oc * rsqrtf((float) S);
        }
        const float g = __expf(gcur);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(sv[r], sk[par][rg * RPG + r], kv);
        red_kv[rg][cl] = kv;
        __syncthreads();
        float kv_col = 0.0f;
#pragma unroll
        for (int i = 0; i < RG; ++i) kv_col += red_kv[i][cl];
        const float delta = (vcur - g * kv_col) * bcur;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            sv[r] = fmaf(g, sv[r], sk[par][rg * RPG + r] * delta);
            o = fmaf(sv[r], sq[par][rg * RPG + r], o);
        }
        red_o[rg][cl] = o;
    }
    __syncthreads();
    if (T > 0 && rg == 0) {   // the last token's output
        float oc = 0.0f;
#pragma unroll
        for (int i = 0; i < RG; ++i) oc += red_o[i][cl];
        o_raw[(size_t) (T - 1) * h_v * S + head * S + col] = oc * rsqrtf((float) S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = sv[r];
}
/// STRATA_Q36_GDN_CHUNK=1 (opt-in): the prompt's gated delta rule in blocks of kGcC tokens (the chunkwise form of
/// Yang et al., "Gated Delta Networks"): with the state S (128 x 128, rows = k, columns = v) at a block's start, the
/// cumulative log-decay lb_t (g_t = exp(gate_t)), and u_t = beta_t (v_t - g_t S_{t-1}^T k_t) the delta vectors,
///   (I + A) U = diag(beta) (V - diag(b) K S),  A[t][i] = beta_t e^{lb_t - lb_i} (k_t . k_i) (i < t),  b_t = e^{lb_t}
///   O = diag(b) Q S + P U,                      P[t][i] = e^{lb_t - lb_i} (q_t . k_i) (i <= t)
///   S' = b_C S + K^T diag(e^{lb_C - lb_t}) U
/// The same recurrence as k_gdn_seq_cols in another summation order (FP32 throughout).  k_gdn_chunk_prep makes
/// W = (I + A)^-1 diag(beta), P, b and the decays of every block at once (no state); k_gdn_chunk_scan walks the
/// blocks per (V head, 32 state columns) with the state slice in shared memory.  Writes the raw outputs o (as
/// k_gdn_seq_cols: times 1 / sqrt(128)); k_gdn_norm follows.
/// Measured (RX 6600, 8K prompt, STRATA_Q36_PROF=2): correct (KL 0.144 / 0.125 against the token walk, the chunk-size
/// floor 0.141) but NOT faster yet: prep 402 ms + scan 603 ms against k_gdn_seq_cols' 962 ms.  A scan with
/// warp-broadcast k / q loads was slower still (2010 ms).  The way forward is flash-linear-attention's split: W V and
/// W diag(b) K in the parallel prep, the outputs in a parallel pass from stored block states, only U and the state in
/// the serial scan (~2K FMA a thread a block).  Kept opt-in as a correct starting point.
constexpr int kGcC = 64;                                   // tokens a block
constexpr int kGcPer = 2 * kGcC * kGcC + 2 * kGcC + 1;     // floats a (block, head): W, P, b, d, b_C
/// grid (blocks, HV), block 256.  scratch: kGcPer floats per (block, head), (block * HV + head) * kGcPer.
__global__ void __launch_bounds__(256) k_gdn_chunk_prep(const float* h, int C, const float* gate, const float* beta,
                                                        float* scratch, int h_k, int h_v, int T) {
    constexpr int S = 128;
#if defined(STRATA_USE_HIP)
    __shared__ float ks[kGcC][S + 1];   // the block's k rows (+1: no bank conflicts on the column reads); later W
    __shared__ float kk[kGcC][kGcC];    // k_t . k_i, then A
    __shared__ float lb[kGcC], bt[kGcC];
#else
    // CUDA: over the 48 KiB static limit: the same arrays in dynamic shared memory (kGcPrepSmem bytes)
    extern __shared__ __align__(16) float gc_sm[];
    float (*ks)[S + 1] = reinterpret_cast<float (*)[S + 1]>(gc_sm);
    float (*kk)[kGcC] = reinterpret_cast<float (*)[kGcC]>(gc_sm + kGcC * (S + 1));
    float* lb = gc_sm + kGcC * (S + 1) + kGcC * kGcC;
    float* bt = lb + kGcC;
#endif
    const int blk = blockIdx.x, head = blockIdx.y, tid = threadIdx.x, qh = head % h_k;
    const int t0 = blk * kGcC, nt = min(kGcC, T - t0);
    float* out = scratch + ((size_t) blk * h_v + head) * kGcPer;
    float* oW = out;
    float* oP = out + kGcC * kGcC;
    float* ob = out + 2 * kGcC * kGcC;
    float* od = ob + kGcC;
    for (int e = tid; e < kGcC * S; e += 256) {
        const int t = e / S, i = e % S;
        ks[t][i] = t < nt ? h[(size_t) (t0 + t) * C + h_k * S + qh * S + i] : 0.0f;
    }
    if (tid == 0) {   // the cumulative log-decay (a pad token: gate 0, beta 0 - the identity)
        float a = 0.0f;
        for (int t = 0; t < kGcC; ++t) {
            if (t < nt) a += gate[(size_t) (t0 + t) * h_v + head];
            lb[t] = a;
            bt[t] = t < nt ? beta[(size_t) (t0 + t) * h_v + head] : 0.0f;
        }
    }
    __syncthreads();
    // P[t][i] = e^{lb_t - lb_i} (q_t . k_i), i <= t (written straight out); kk[t][i] = k_t . k_i
    {
        const int t = tid >> 2, part = tid & 3;   // a thread: one row t, the 16 columns i = part * 16 ..
        const float* qp = h + (size_t) (t0 + t) * C + qh * S;
        float pq[16], pk[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) { pq[j] = 0.0f; pk[j] = 0.0f; }
        for (int d0 = 0; d0 < S; d0 += 16) {
            float qv[16];
#pragma unroll
            for (int d = 0; d < 16; ++d) qv[d] = t < nt ? qp[d0 + d] : 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int i = part * 16 + j;
                float aq = 0.0f, ak = 0.0f;
#pragma unroll
                for (int d = 0; d < 16; ++d) {
                    aq = fmaf(qv[d], ks[i][d0 + d], aq);
                    ak = fmaf(ks[t][d0 + d], ks[i][d0 + d], ak);
                }
                pq[j] += aq;
                pk[j] += ak;
            }
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int i = part * 16 + j;
            oP[t * kGcC + i] = i <= t ? __expf(lb[t] - lb[i]) * pq[j] : 0.0f;
            kk[t][i] = pk[j];
        }
    }
    __syncthreads();
    // A[t][j] = beta_t e^{lb_t - lb_j} (k_t . k_j), j < t (in place)
    for (int e = tid; e < kGcC * kGcC; e += 256) {
        const int t = e / kGcC, j = e % kGcC;
        kk[t][j] = j < t ? bt[t] * __expf(lb[t] - lb[j]) * kk[t][j] : 0.0f;
    }
    __syncthreads();
    // W = (I + A)^-1 diag(beta), row by row: W[t][i] = beta_t [t == i] - sum_{j<t} A[t][j] W[j][i].  A thread: column
    // i = tid / 4 and every 4th j; the 4 partial sums meet by shuffles (lanes 4i .. 4i + 3 of one warp).  W lives in ks.
    {
        float (*Wl)[kGcC + 1] = reinterpret_cast<float (*)[kGcC + 1]>(&ks[0][0]);
        const int i = tid >> 2, part = tid & 3;
        for (int t = 0; t < kGcC; ++t) {
            float acc = 0.0f;
            for (int j = part; j < t; j += 4) acc = fmaf(kk[t][j], Wl[j][i], acc);
            acc += __shfl_xor_sync(0xffffffffu, acc, 1, 32);
            acc += __shfl_xor_sync(0xffffffffu, acc, 2, 32);
            if (part == 0) Wl[t][i] = (t == i ? bt[t] : 0.0f) - acc;
            __syncthreads();
        }
        for (int e = tid; e < kGcC * kGcC; e += 256) oW[e] = Wl[e / kGcC][e % kGcC];
    }
    if (tid < kGcC) {
        ob[tid] = __expf(lb[tid]);
        od[tid] = __expf(lb[kGcC - 1] - lb[tid]);
    }
    if (tid == 0) od[kGcC] = __expf(lb[kGcC - 1]);   // b_C (the slot after d)
}
constexpr size_t kGcPrepSmem = (size_t) (kGcC * (128 + 1) + kGcC * kGcC + 2 * kGcC) * 4;
/// grid (HV, 4), block 256: a V head's 32 state columns cg * 32 .. through every block in order.
__global__ void __launch_bounds__(256) k_gdn_chunk_scan(float* state, const float* h, int C, const float* scratch,
                                                        float* o_raw, int h_k, int h_v, int T) {
    constexpr int S = 128, NC = 32;
    __shared__ float st[S][NC + 1];       // the state slice
    __shared__ float rs[kGcC][NC + 1];    // V - b (K S), then U
    const int head = blockIdx.x, cg = blockIdx.y, tid = threadIdx.x, qh = head % h_k;
    const size_t row_stride = (size_t) h_v * S;
    for (int e = tid; e < S * NC; e += 256) {
        const int r = e / NC, c = e % NC;
        st[r][c] = state[(size_t) r * row_stride + (size_t) head * S + cg * NC + c];
    }
    __syncthreads();
    const int nblk = (T + kGcC - 1) / kGcC;
    const int t = tid >> 2, c0 = (tid & 3) * 8;   // a thread: token t of the block, columns c0 .. c0 + 7
    for (int blk = 0; blk < nblk; ++blk) {
        const int t0 = blk * kGcC, nt = min(kGcC, T - t0);
        const float* W = scratch + ((size_t) blk * h_v + head) * kGcPer;
        const float* P = W + kGcC * kGcC;
        const float* b = P + kGcC * kGcC;
        const float* d = b + kGcC;
        const float bC = d[kGcC];
        const bool live = t < nt;
        const float* ht = h + (size_t) (t0 + (live ? t : 0)) * C;
        // KS and QS for (t, c0 ..): k_t / q_t from global, the state from shared memory
        float ksv[8], qsv[8];
        for (int c = 0; c < 8; ++c) { ksv[c] = 0.0f; qsv[c] = 0.0f; }
        if (live) {
            const float* kp = ht + h_k * S + qh * S;
            const float* qp = ht + qh * S;
            for (int r = 0; r < S; ++r) {
                const float kv = kp[r], qv = qp[r];
                for (int c = 0; c < 8; ++c) {
                    ksv[c] = fmaf(kv, st[r][c0 + c], ksv[c]);
                    qsv[c] = fmaf(qv, st[r][c0 + c], qsv[c]);
                }
            }
        }
        const float bt_ = b[t];
        for (int c = 0; c < 8; ++c) {
            const float v = live ? ht[2 * h_k * S + head * S + cg * NC + c0 + c] : 0.0f;
            rs[t][c0 + c] = v - bt_ * ksv[c];
        }
        __syncthreads();
        // U[t] = sum_{i <= t} W[t][i] R[i]
        float u[8];
        for (int c = 0; c < 8; ++c) u[c] = 0.0f;
        for (int i = 0; i <= t; ++i) {
            const float w = W[t * kGcC + i];
            for (int c = 0; c < 8; ++c) u[c] = fmaf(w, rs[i][c0 + c], u[c]);
        }
        __syncthreads();   // every R read
        for (int c = 0; c < 8; ++c) rs[t][c0 + c] = u[c];
        __syncthreads();
        // O[t] = b_t (q_t S) + sum_{i <= t} P[t][i] U[i]
        if (live) {
            float o[8];
            for (int c = 0; c < 8; ++c) o[c] = bt_ * qsv[c];
            for (int i = 0; i <= t; ++i) {
                const float pw = P[t * kGcC + i];
                for (int c = 0; c < 8; ++c) o[c] = fmaf(pw, rs[i][c0 + c], o[c]);
            }
            float* op = o_raw + (size_t) (t0 + t) * h_v * S + (size_t) head * S + cg * NC + c0;
            for (int c = 0; c < 8; ++c) op[c] = o[c] * rsqrtf((float) S);
        }
        // S' = b_C S + K^T diag(d) U: a thread holds row r = tid / 2, 16 columns
        {
            const int r = tid >> 1, cc = (tid & 1) * 16;
            float acc[16];
            for (int c = 0; c < 16; ++c) acc[c] = bC * st[r][cc + c];
            for (int i = 0; i < nt; ++i) {
                const float kd = h[(size_t) (t0 + i) * C + h_k * S + qh * S + r] * d[i];
                for (int c = 0; c < 16; ++c) acc[c] = fmaf(kd, rs[i][cc + c], acc[c]);
            }
            __syncthreads();   // every thread's QS / KS read of the old state is done (above), and U is read here
            for (int c = 0; c < 16; ++c) st[r][cc + c] = acc[c];
        }
        __syncthreads();
    }
    for (int e = tid; e < S * NC; e += 256) {
        const int r = e / NC, c = e % NC;
        state[(size_t) r * row_stride + (size_t) head * S + cg * NC + c] = st[r][c];
    }
}
/// y = rms(o) * gamma * SiLU(z) per (token, V head): grid (HV, T), block 128.
__global__ void __launch_bounds__(128) k_gdn_norm(const float* o_raw, const float* z, const float* gamma, float eps,
                                                  float* y, int h_v) {
    __shared__ float part[4];
    const size_t i = ((size_t) blockIdx.y * h_v + blockIdx.x) * 128 + threadIdx.x;
    const float oc = o_raw[i];
    float sq = oc * oc;
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
    __syncthreads();
    const float ss = part[0] + part[1] + part[2] + part[3];
    const float scale = rsqrtf(ss / 128.0f + eps);
    const float zz = z[i];
    y[i] = oc * scale * gamma[threadIdx.x] * (zz / (1.0f + __expf(-zz)));
}

// ------------------------------------------------------------------------------------------------ the model

size_t gcd_sz(size_t a, size_t b) { return b ? gcd_sz(b, a % b) : a; }
size_t lcm_sz(size_t a, size_t b) { return a / gcd_sz(a, b) * b; }
size_t block_bytes(int type) {
    int be = 0, bb = 0;
    return strata::block_geometry((uint32_t) type, be, bb) ? (size_t) bb : 1;
}   // zeroed bytes after the last expert (MMQ reads a little past a matrix)

size_t row_bytes(int type, int64_t n) {
    int be = 0, bb = 0;
    if (!strata::block_geometry((uint32_t) type, be, bb)) return 0;
    return (size_t) (n / be) * (size_t) bb;
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// IEEE binary16 -> f32 by hand. __ushort_as_half is a __device__ intrinsic and
// upload_f32 runs on the host, so a CUDA toolkit older than 12.5 refuses the
// call; widen the bits here instead, the way bf16_to_f32 does.
float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000) << 16;
    const uint32_t exponent = (h >> 10) & 0x1f;
    const uint32_t mantissa = h & 0x3ff;
    uint32_t u;
    if (exponent == 0) {
        if (mantissa == 0) {
            u = sign;                                               // +-0
        } else {
            uint32_t m = mantissa, shift = 0;                        // subnormal: normalize it
            while ((m & 0x400) == 0) {
                m <<= 1;
                ++shift;
            }
            u = sign | ((uint32_t) (127 - 14 - shift) << 23) | ((m & 0x3ff) << 13);
        }
    } else if (exponent == 0x1f) {
        u = sign | 0x7f800000u | (mantissa << 13);                   // inf / nan
    } else {
        u = sign | ((exponent + (127 - 15)) << 23) | (mantissa << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// A tensor as f32 on the device (F32 as it is, BF16 / F16 widened).
float* upload_f32(const strata::TensorInfo& t, const uint8_t* src) {
    std::vector<float> h((size_t) t.elements());
    if (t.type == 0) std::memcpy(h.data(), src, h.size() * 4);
    else if (t.type == 30)
        for (size_t i = 0; i < h.size(); ++i) h[i] = bf16_to_f32((uint16_t) (src[2 * i] | (src[2 * i + 1] << 8)));
    else if (t.type == 1)   // F16
        for (size_t i = 0; i < h.size(); ++i)
            h[i] = f16_to_f32((uint16_t) (src[2 * i] | (src[2 * i + 1] << 8)));
    else if (t.type == 8 && h.size() % 32 == 0) {
        // Q8_0 (the Q8_0 file stores ssm_alpha / ssm_beta so): blocks of an fp16 scale and 32 int8, widened here
        for (size_t b = 0; b < h.size() / 32; ++b) {
            const uint8_t* q = src + b * 34;
            const float d = f16_to_f32((uint16_t) (q[0] | (q[1] << 8)));
            for (int j = 0; j < 32; ++j) h[b * 32 + j] = d * (float) (int8_t) q[2 + j];
        }
    } else {
        std::fprintf(stderr, "slenderengine: %s is %s, expected F32, BF16, F16 or Q8_0\n", t.name.c_str(), t.type_name());
        std::exit(1);
    }
    float* d = nullptr;
    CK(cudaMalloc(&d, h.size() * 4));
    CK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    return d;
}

/// MM2b-2: Gemma 4 26B-A4B (gemma4) into the same Model (src/gemma4/g4ref.cu is the reference forward).  Per layer:
/// GemmaSWA (head 256, 8 KV heads, RoPE base 1e4 over 256) or GemmaGlobal (head 512, 2 KV heads, no attn_v, RoPE base
/// 1e6 over 512 with rope_freqs); the dense FFN in sh_*; the experts' fused gate_up as the blob's [gate | up]
/// (src_gstride), GeGLU (L.act 1).  The tied head (token_embd, Q8_0) is the embedding table too, one copy on the GPU.
bool load_gemma4(Model& m, std::string& err) {
    const auto t0 = Clock::now();
    const strata::GgufModel& gm = *m.file;
    const strata::GgufFile& meta = gm.meta();
    const std::string p = "gemma4.";
    auto num = [&](const char* k, double dflt) {
        const strata::MetaValue* v = meta.get(p + k);
        return v && v->is_num() ? v->num() : dflt;
    };
    auto arr = [&](const char* k, int n, std::vector<int>& out) {
        const strata::MetaValue* v = meta.get(p + k);
        if (!v) return false;
        out.assign((size_t) n, 0);
        if (v->type == strata::MetaType::ARRAY) {
            if ((int) v->items.size() < n) return false;
            for (int i = 0; i < n; ++i) out[(size_t) i] = (int) v->items[(size_t) i].u;
        } else
            for (int i = 0; i < n; ++i) out[(size_t) i] = (int) v->u;
        return true;
    };
    if (num("embedding_length_per_layer_input", 0) != 0 || num("attention.shared_kv_layers", 0) != 0) {
        err = "Gemma 4 with per-layer embeddings / shared-KV layers (E2B / E4B) is not in this engine";
        return false;
    }
    auto& g = m.g;
    g = strata::core::ModelGeometry{};
    g.family = strata::ModelFamily::Unknown;
    g.n_layers = (int64_t) num("block_count", 0);
    g.n_embd = (int64_t) num("embedding_length", 0);
    g.n_head = (int64_t) num("attention.head_count", 0);
    g.n_expert = (int64_t) num("expert_count", 0);
    m.top_k = (int64_t) num("expert_used_count", 0);
    g.n_expert_used = m.top_k;
    g.n_ff = (int64_t) num("expert_feed_forward_length", 0);
    g.n_ff_shexp = (int64_t) num("feed_forward_length", 0);
    const int hd_full = (int) num("attention.key_length", 0), hd_swa = (int) num("attention.key_length_swa", 0);
    const int rot_full = (int) num("rope.dimension_count", hd_full), rot_swa = (int) num("rope.dimension_count_swa", hd_swa);
    const float base_full = (float) num("rope.freq_base", 1e6), base_swa = (float) num("rope.freq_base_swa", 1e4);
    m.eps = (float) num("attention.layer_norm_rms_epsilon", 1e-6);
    m.rope_base = base_full;
    m.n_rot = rot_full;
    m.window = (int) num("attention.sliding_window", 0);
    m.softcap = (float) num("final_logit_softcapping", 0);
    if (const strata::MetaValue* v = meta.get("tokenizer.ggml.tokens")) g.n_vocab = (int64_t) v->count;
    // no delta-net, no indexer, no hyper-connections, no MTP block
    g.ssm_state_size = g.ssm_k_heads = g.ssm_v_heads = g.ssm_d_conv = g.ssm_conv_channels = g.ssm_value_dim = 0;
    g.idx_q_heads = g.idx_key_dim = g.hc = g.hc_lr = 0;
    g.n_mtp_layers = 0;
    g.qsa_interval = 1;
    std::vector<int> nkv, pat;
    if (!arr("attention.head_count_kv", (int) g.n_layers, nkv) || !arr("attention.sliding_window_pattern", (int) g.n_layers, pat)) {
        err = "gemma4: attention.head_count_kv / sliding_window_pattern missing";
        return false;
    }
    g.n_head_kv = *std::max_element(nkv.begin(), nkv.end());
    g.head_dim = std::max(hd_full, hd_swa);   // the per-row buffers' width (the cache is per layer: Layer::hd, n_kv)
    g.n_rot = rot_full;
    if (g.n_layers <= 0 || g.n_embd % 256 || g.n_expert <= 0 || g.n_expert > 512 || m.top_k <= 0 || m.top_k > 15 ||
        g.n_vocab <= 0 || m.window <= 0 || hd_full > 512 || hd_swa > 512) {
        err = "gemma4: a geometry this engine does not take";
        return false;
    }
    m.arch = Model::Arch::Gemma4;
    m.has_mtp = false;
    uint64_t bytes = 0;
    auto find = [&](const std::string& name, size_t& sh) -> const strata::TensorInfo* {
        const strata::TensorInfo* t = gm.find(name, &sh);
        if (!t) {
            std::fprintf(stderr, "slenderengine: missing %s\n", name.c_str());
            std::exit(1);
        }
        return t;
    };
    auto f32 = [&](const std::string& name) -> const float* {
        size_t sh = 0;
        const strata::TensorInfo* t = find(name, sh);
        bytes += t->elements() * 4;
        return upload_f32(*t, gm.shard(sh).tensor_data(*t));
    };
    // the dense weights as they are in the file (no packed Q8_0 copies: on a 12 GB card the VRAM goes to the experts)
    auto mat = [&](const std::string& name) -> Mat {
        size_t sh = 0;
        const strata::TensorInfo* t = find(name, sh);
        Mat w;
        w.type = (int) t->type;
        w.n_in = (int) t->shape[0];
        w.n_out = (int) t->shape[1];
        if (!K::native_mmvq_supported(w.type)) {
            std::fprintf(stderr, "slenderengine: %s is %s, which the native MMVQ does not take\n", name.c_str(), t->type_name());
            std::exit(1);
        }
        const uint64_t nb = strata::tensor_payload_bytes(*t);
        uint8_t* d = nullptr;
        CK(cudaMalloc(&d, nb));
        const uint8_t* src = gm.shard(sh).tensor_data(*t);
        CK(cudaMemcpy(d, src, nb, cudaMemcpyHostToDevice));
        q36_trim_range(src, nb);   // the file's pages out of the working set once copied (read-only: nothing written)
        bytes += nb;
        w.d = d;
        return w;
    };
    auto L = [](int64_t l, const char* s) { return "blk." + std::to_string(l) + "." + s; };
    m.layers.resize((size_t) g.n_layers);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        Layer& y = m.layers[(size_t) l];
        const bool swa = pat[(size_t) l] != 0;
        y.attn = true;   // a K / V cache, no recurrent state
        y.mix = swa ? Mix::GemmaSWA : Mix::GemmaGlobal;
        y.hd = swa ? hd_swa : hd_full;
        y.n_kv = nkv[(size_t) l];
        y.n_rot = swa ? rot_swa : rot_full;
        y.rope_base = swa ? base_swa : base_full;
        y.attn_norm = f32(L(l, "attn_norm.weight"));
        y.post_norm = f32(L(l, "post_attention_norm.weight"));
        y.wq = mat(L(l, "attn_q.weight"));
        y.wk = mat(L(l, "attn_k.weight"));
        {
            size_t sh = 0;
            if (gm.find(L(l, "attn_v.weight"), &sh)) y.wv = mat(L(l, "attn_v.weight"));   // global layers: none (V = K)
        }
        y.wo = mat(L(l, "attn_output.weight"));
        y.q_norm = f32(L(l, "attn_q_norm.weight"));
        y.k_norm = f32(L(l, "attn_k_norm.weight"));
        y.ffn_norm = f32(L(l, "ffn_norm.weight"));
        y.post_ffw_norm = f32(L(l, "post_ffw_norm.weight"));
        y.post_ffw_norm_1 = f32(L(l, "post_ffw_norm_1.weight"));
        y.post_ffw_norm_2 = f32(L(l, "post_ffw_norm_2.weight"));
        y.pre_ffw_norm_2 = f32(L(l, "pre_ffw_norm_2.weight"));
        y.gate_inp_scale = f32(L(l, "ffn_gate_inp.scale"));
        y.down_scale = f32(L(l, "ffn_down_exps.scale"));
        y.out_scale = f32(L(l, "layer_output_scale.weight"));
        y.sh_gate = mat(L(l, "ffn_gate.weight"));
        y.sh_up = mat(L(l, "ffn_up.weight"));
        y.sh_down = mat(L(l, "ffn_down.weight"));
        y.router = f32(L(l, "ffn_gate_inp.weight"));
        // router_ext: the router and a zero row (Qwen's shared-expert gate row; Gemma has none)
        CK(cudaMalloc(&y.router_ext, (size_t) (g.n_expert + 1) * g.n_embd * 4));
        CK(cudaMemset(y.router_ext, 0, (size_t) (g.n_expert + 1) * g.n_embd * 4));
        CK(cudaMemcpy(y.router_ext, y.router, (size_t) g.n_expert * g.n_embd * 4, cudaMemcpyDeviceToDevice));
        bytes += (size_t) (g.n_expert + 1) * g.n_embd * 4;
        size_t sgu = 0, sd = 0;
        const strata::TensorInfo* tgu = find(L(l, "ffn_gate_up_exps.weight"), sgu);
        const strata::TensorInfo* td = find(L(l, "ffn_down_exps.weight"), sd);
        if (!K::native_expert_supported((int) tgu->type, (int) td->type, g.n_embd, g.n_ff)) {
            err = L(l, "experts are ") + tgu->type_name() + "/" + td->type_name() + ", which the native expert kernels do not take";
            return false;
        }
        y.L = K::native_expert_layout((int) tgu->type, (int) td->type, g.n_embd, g.n_ff);
        y.L.act = 1;   // GeGLU
        const size_t gsz = (size_t) g.n_ff * y.L.gu_row, dsz = (size_t) g.n_embd * y.L.d_row;
        const size_t al = lcm_sz(lcm_sz(block_bytes(y.L.gu_type), block_bytes(y.L.d_type)), 16);
        y.stride = (y.L.bytes + al - 1) / al * al;
        y.src_g = gm.shard(sgu).tensor_data(*tgu);
        y.src_u = y.src_g + gsz;   // expert e: gate rows, then its up rows
        y.src_gstride = 2 * gsz;
        y.src_d = gm.shard(sd).tensor_data(*td);
        y.src_gsz = gsz;
        y.src_dsz = dsz;
    }
    m.rope_freqs = f32("rope_freqs.weight");
    m.out_norm = f32("output_norm.weight");
    {
        size_t sh = 0;
        if (gm.find("output.weight", &sh)) m.head = mat("output.weight");
        else m.head = mat("token_embd.weight");   // tied
        const strata::TensorInfo* t = find("token_embd.weight", sh);
        m.embd_type = (int) t->type;
        m.embd_row = row_bytes(m.embd_type, (int64_t) t->shape[0]);
        m.embd = gm.find("output.weight", &sh) ? mat("token_embd.weight").d : m.head.d;
    }
    int n_swa = 0;
    for (const Layer& y : m.layers) n_swa += y.mix == Mix::GemmaSWA ? 1 : 0;
    std::fprintf(stderr, "slenderengine: %s: Gemma 4, %lld layers (%d sliding, window %d; %lld global), %lld experts (top %lld), "
                 "%.2f GiB on the GPU in %.1f s (the routed experts are placed after the engine's buffers)\n", m.path.c_str(),
                 (long long) g.n_layers, n_swa, m.window, (long long) g.n_layers - n_swa, (long long) g.n_expert,
                 (long long) m.top_k, (double) bytes / (1 << 30), ms_since(t0) / 1000.0);
    return true;
}


bool load(const std::string& path, Model& m, std::string& err, bool want_mtp) {
    const auto t0 = Clock::now();
    m.file = std::make_shared<strata::GgufModel>(strata::GgufModel::open(path));
    m.path = path;
    if (const strata::MetaValue* a = m.file->meta().get("general.architecture"); a && a->s == "gemma4") {
        (void) t0;
        (void) want_mtp;
        return load_gemma4(m, err);
    }
    if (const strata::MetaValue* a = m.file->meta().get("general.architecture"); a && a->s == "inkling2") {
        (void) t0;
        (void) want_mtp;
#ifdef STRATA_HAVE_INKLING2
        return strata::models::load_inkling2(m, err);
#else
        err = "inkling2 is not in this build (HIP: -DSTRATA_HIP_INKLING2=ON)";
        return false;
#endif
    }
    const strata::GgufModel& gm = *m.file;
    if (!strata::core::geometry_from_gguf(gm.meta(), m.g, m.top_k, err)) return false;
    if (m.g.family != strata::ModelFamily::Qwen35Moe) {
        err = "strata-q36 runs Qwen3.6-35B-A3B (qwen35moe) files only";
        return false;
    }
    size_t checked = 0;
    if (!strata::core::check_gguf_layout(gm, m.g, err, &checked)) return false;
    const auto& g = m.g;
    if (g.head_dim != 256 || g.ssm_state_size != 128 || g.ssm_d_conv != 4 || g.n_expert > 512 || m.top_k > 15) {
        err = "a geometry this driver's kernels do not take (head 256, state 128, conv 4, <= 512 experts, top-k <= 15)";
        return false;
    }
    const std::string p = "qwen35moe.";
    if (const strata::MetaValue* v = gm.meta().get(p + "attention.layer_norm_rms_epsilon")) m.eps = (float) v->num();
    if (const strata::MetaValue* v = gm.meta().get(p + "rope.freq_base")) m.rope_base = (float) v->num();
    if (const strata::MetaValue* v = gm.meta().get(p + "rope.dimension_count")) m.n_rot = (int) v->u;
    uint64_t bytes = 0;
    auto find = [&](const std::string& name, size_t& s) -> const strata::TensorInfo* {
        const strata::TensorInfo* t = gm.find(name, &s);
        if (!t) {
            std::fprintf(stderr, "slenderengine: missing %s\n", name.c_str());
            std::exit(1);
        }
        return t;
    };
    auto f32 = [&](const std::string& name) -> const float* {
        size_t s = 0;
        const strata::TensorInfo* t = find(name, s);
        bytes += t->elements() * 4;
        return upload_f32(*t, gm.shard(s).tensor_data(*t));
    };
    auto mat = [&](const std::string& name) -> Mat {
        size_t s = 0;
        const strata::TensorInfo* t = find(name, s);
        Mat w;
        w.type = (int) t->type;
        w.n_in = (int) t->shape[0];
        w.n_out = (int) t->shape[1];
        if (!K::native_mmvq_supported(w.type)) {
            std::fprintf(stderr, "slenderengine: %s is %s, which the native MMVQ does not take\n", name.c_str(), t->type_name());
            std::exit(1);
        }
        const uint64_t nb = strata::tensor_payload_bytes(*t);
        uint8_t* d = nullptr;
        CK(cudaMalloc(&d, nb));
        CK(cudaMemcpy(d, gm.shard(s).tensor_data(*t), nb, cudaMemcpyHostToDevice));
        bytes += nb;
        w.d = d;
        // STRATA_Q8_PACKED (on by default here): the lossless qs / d plane copy the Q8_0 decode kernels read instead,
        // bitwise the same outputs
        if (w.type == 8 && K::native_q8_0_packed_enabled() && K::native_q8_0_packed_eligible(w.n_in, w.n_out)) {
            std::vector<uint8_t> packed(nb);
            K::native_q8_0_pack_host(gm.shard(s).tensor_data(*t), packed.data(), w.n_in, w.n_out);
            uint8_t* pd = nullptr;
            CK(cudaMalloc(&pd, nb));
            CK(cudaMemcpy(pd, packed.data(), nb, cudaMemcpyHostToDevice));
            K::native_q8_0_packed_register(d, pd, w.n_in, w.n_out);
            m.packed.emplace_back(d, pd, (size_t) nb);
            bytes += nb;
        }
        return w;
    };
    auto L = [](int64_t l, const char* s) { return "blk." + std::to_string(l) + "." + s; };
    m.layers.resize((size_t) g.n_layers);
    // the MTP block whenever the file has one, with or without drafts (--mtp): the VRAM it takes is then the same
    // either way, so the hybrid mode's slot tables - and with them the greedy text - do not depend on --mtp
    (void) want_mtp;
    m.has_mtp = g.n_mtp_layers > 0;
    for (int64_t l = 0; l < g.n_layers + (m.has_mtp ? 1 : 0); ++l) {
        const bool is_mtp = l == g.n_layers;
        Layer& y = is_mtp ? m.mtp : m.layers[(size_t) l];
        y.attn = is_mtp || strata::core::is_qsa_layer(g, l);
        y.mix = y.attn ? Mix::QwenAttn : Mix::GDN;
        y.attn_norm = f32(L(l, "attn_norm.weight"));
        y.post_norm = f32(L(l, "post_attention_norm.weight"));
        if (!y.attn) {
            y.qkv = mat(L(l, "attn_qkv.weight"));
            y.zg = mat(L(l, "attn_gate.weight"));
            y.ssm_out = mat(L(l, "ssm_out.weight"));
            y.alpha = f32(L(l, "ssm_alpha.weight"));
            y.beta = f32(L(l, "ssm_beta.weight"));
            y.dt = f32(L(l, "ssm_dt.bias"));
            y.ssm_a = f32(L(l, "ssm_a"));
            y.conv = f32(L(l, "ssm_conv1d.weight"));
            y.ssm_norm = f32(L(l, "ssm_norm.weight"));
        } else {
            y.wq = mat(L(l, "attn_q.weight"));
            y.wk = mat(L(l, "attn_k.weight"));
            y.wv = mat(L(l, "attn_v.weight"));
            y.wo = mat(L(l, "attn_output.weight"));
            y.q_norm = f32(L(l, "attn_q_norm.weight"));
            y.k_norm = f32(L(l, "attn_k_norm.weight"));
        }
        y.router = f32(L(l, "ffn_gate_inp.weight"));
        y.sh_gate = mat(L(l, "ffn_gate_shexp.weight"));
        y.sh_up = mat(L(l, "ffn_up_shexp.weight"));
        y.sh_down = mat(L(l, "ffn_down_shexp.weight"));
        y.sh_gate_inp = f32(L(l, "ffn_gate_inp_shexp.weight"));
        CK(cudaMalloc(&y.router_ext, (size_t) (g.n_expert + 1) * g.n_embd * 4));
        CK(cudaMemcpy(y.router_ext, y.router, (size_t) g.n_expert * g.n_embd * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(y.router_ext + (size_t) g.n_expert * g.n_embd, y.sh_gate_inp, (size_t) g.n_embd * 4,
                      cudaMemcpyDeviceToDevice));
        bytes += (size_t) (g.n_expert + 1) * g.n_embd * 4;
        // the routed experts: [gate | up | down] per expert, the native expert layout
        size_t sg = 0, su = 0, sd = 0;
        const strata::TensorInfo* tg = find(L(l, "ffn_gate_exps.weight"), sg);
        const strata::TensorInfo* tu = find(L(l, "ffn_up_exps.weight"), su);
        const strata::TensorInfo* td = find(L(l, "ffn_down_exps.weight"), sd);
        if (tg->type != tu->type) {
            err = L(l, "ffn_gate_exps / ffn_up_exps differ in type");
            return false;
        }
        if (!K::native_expert_supported((int) tg->type, (int) td->type, g.n_embd, g.n_ff)) {
            err = L(l, "experts are ") + tg->type_name() + "/" + td->type_name() + ", which the native expert kernels " +
                  "do not take (build with -DSTRATA_Q6K_EXPERTS=ON for Q6_K)";
            return false;
        }
        y.L = K::native_expert_layout((int) tg->type, (int) td->type, g.n_embd, g.n_ff);
        const size_t gsz = (size_t) g.n_ff * y.L.gu_row, dsz = (size_t) g.n_embd * y.L.d_row;
        // a stride in whole blocks of both parts' types (MMQ steps over the experts by blocks), 16-byte aligned
        const size_t al = lcm_sz(lcm_sz(block_bytes(y.L.gu_type), block_bytes(y.L.d_type)), 16);
        y.stride = (y.L.bytes + al - 1) / al * al;
        y.src_g = gm.shard(sg).tensor_data(*tg);
        y.src_u = gm.shard(su).tensor_data(*tu);
        y.src_d = gm.shard(sd).tensor_data(*td);
        y.src_gsz = gsz;
        y.src_dsz = dsz;
    }
    if (m.has_mtp) {
        const int64_t l = g.n_layers;
        m.eh_proj = mat(L(l, "nextn.eh_proj.weight"));
        m.mtp_enorm = f32(L(l, "nextn.enorm.weight"));
        m.mtp_hnorm = f32(L(l, "nextn.hnorm.weight"));
        m.mtp_shnorm = f32(L(l, "nextn.shared_head_norm.weight"));
    }
    m.out_norm = f32("output_norm.weight");
    m.head = mat("output.weight");
    {
        size_t s = 0;
        const strata::TensorInfo* t = find("token_embd.weight", s);
        m.embd_type = (int) t->type;
        m.embd_row = row_bytes(m.embd_type, (int64_t) t->shape[0]);
        const uint64_t nb = strata::tensor_payload_bytes(*t);
        // STRATA_Q36_EMBD_HOST (default: on a card under 12 GiB): the token embedding table (0.5 GiB for UD-Q4_K_M) in
        // pinned host memory, read by the embedding kernel through its device-mapped address (one ~2 KB row per token
        // over PCIe) instead of taking VRAM the expert slots and the prompt chunk can use. Same bytes, same rows.
        bool host_embd = false;
        {
            const char* v = std::getenv("STRATA_Q36_EMBD_HOST");
            size_t fr = 0, tot = 0;
            CK(cudaMemGetInfo(&fr, &tot));
            host_embd = v ? v[0] == '1' : tot < ((size_t) 12 << 30);
        }
        uint8_t* d = nullptr;
        if (host_embd) {
            uint8_t* hp = nullptr;
            if (cudaHostAlloc((void**) &hp, nb, cudaHostAllocMapped) == cudaSuccess &&
                cudaHostGetDevicePointer((void**) &d, hp, 0) == cudaSuccess) {
                std::memcpy(hp, gm.shard(s).tensor_data(*t), nb);
                std::fprintf(stderr, "slenderengine: token embeddings in pinned host memory (%.2f GiB of VRAM left to the "
                             "experts)\n", (double) nb / (1 << 30));
            } else {
                (void) cudaGetLastError();
                if (hp) CK(cudaFreeHost(hp));
                d = nullptr;
                host_embd = false;
            }
        }
        if (!host_embd) {
            CK(cudaMalloc(&d, nb));
            CK(cudaMemcpy(d, gm.shard(s).tensor_data(*t), nb, cudaMemcpyHostToDevice));
            bytes += nb;
        }
        m.embd = d;
    }
    std::fprintf(stderr, "slenderengine: %s: %zu tensors (layout checked), %.2f GiB on the GPU in %.1f s (the routed "
                 "experts are placed after the engine's buffers)\n", path.c_str(), checked, (double) bytes / (1 << 30),
                 ms_since(t0) / 1000.0);
    return true;
}

/// A picture in a prompt: its first cell, its rows, and the hash the conversation cache compares it by.
struct ImgKey {
    int64_t cell = 0, n = 0;
    uint64_t hash = 0;
    bool operator==(const ImgKey& o) const { return cell == o.cell && n == o.n && hash == o.hash; }
};


struct Engine {
    const Model* m = nullptr;
    cudaStream_t st = nullptr;
    int ctx = 32768, tmax = 512;
    int64_t pos = 0;   // cells holding a processed token
    // activations [tmax][...]
    float *x, *h, *y, *qkv, *hc, *z, *alpha, *beta, *gdn_y, *qg, *kx, *vx, *q, *gate, *att, *logits_r, *eparts, *moe_out,
        *sg, *su, *shh, *sy, *sgate, *ewts, *logits;
    float* hmain = nullptr;   // [tmax][N] the main model's final normed hidden of each row (the MTP seeds)
    float* hlast = nullptr;   // [N] that of the last processed position (zeros before the first): the current session's
    void *q8, *xq, *escr;
    int32_t *ids, *grp_start, *n_groups, *ent_dst, *ent_tok, *tok, *pos0, *pick;
    int32_t* hpin = nullptr;   // pinned staging: [0] decode token, [1] position, [2..9] picks, [10] max rows, [16..] tokens
    unsigned long long* grp_ptr;
    float *pacc, *pm, *pl, *amv;
    int32_t* ami;
    int n_chunk = 0, att_rows = 0;   // attention partials: att_rows query rows x n_chunk chunks
    std::vector<float*> conv, S, kc, vc;   // per layer; the MTP block's K / V at index n_layers: the CURRENT session's (select)
    // verify windows (T <= kVerify): the GDN inputs of every row per layer, kept for the commit
    static constexpr int kVerify = 8;
    std::vector<float*> v_qkv, v_hc, v_alpha, v_beta;
    // the MTP block (when loaded)
    float *mtp_cat = nullptr, *hmtp = nullptr, *logits_m = nullptr;
    int32_t *tok_m = nullptr, *pos0_m = nullptr, *pick_m = nullptr;
    // M6 (STRATA_Q36_DRAFT_PMIN=p, default 0 = off): after each draft, its top probability under the draft head (pmax_m,
    // copied with the pick to hpmax); below p no later draft is run this step (the verify window gets fewer rows)
    static float draft_pmin() {
        static const float p = [] { const char* v = std::getenv("STRATA_Q36_DRAFT_PMIN"); return v ? (float) std::atof(v) : 0.f; }();
        return p;
    }
    float* pmax_m = nullptr;   // device: the last draft row's top probability
    float* hpmax = nullptr;    // pinned: its host copy
    int last_skipped = 0;      // drafts the last speculative step did not run
    long long pmin_skip = 0, pmin_all = 0;   // per request: drafts skipped, drafts that would have run
    // graphs: [0] the decode step, [T] a verify window of T rows, mtp1 the MTP draft step
    // (the graphs hold the current session's state pointers as kernel arguments: one set per session)
    struct GSet {
        cudaGraphExec_t g1 = nullptr, gv[kVerify + 1] = {}, gm1 = nullptr;
        std::map<int, cudaGraphExec_t> g1b;   // R1: decode graphs by chunk bucket
        std::map<int, cudaGraphExec_t> gvb;   // SD7: verify-window graphs by (T, chunk bucket)
        std::map<int, cudaGraphExec_t> gmb;   // WD1: MTP draft passes by (draft head, T, chunk bucket)
        cudaGraphExec_t gc[kVerify + 1] = {};   // WC1: commit() by kept rows
    };
    std::vector<GSet> gsets;
    GSet& gs() { return gsets[(size_t) cur]; }
    strata::prefill::Gemm gemm;
    cublasHandle_t blas = nullptr;
    float* att_s = nullptr;            // the prompt attention's scores / probabilities, kAttScoreFloats floats
    static constexpr int kSplitK = 16;
    float* sk_part = nullptr;          // the split-K partials of the F32 projections: [kSplitK][tmax][<= 257]
    __half* att_p16 = nullptr;         // the probabilities in FP16 (kAttScoreFloats halves)
    __half *k16 = nullptr, *v16 = nullptr, *q16 = nullptr;   // the prompt attention's FP16 operands
    // 256 MB (16 M floats when the experts' fit is close); STRATA_Q36_ATT_MFLOATS sets it (millions of floats): more
    // query rows per attention GEMM at a long context (64 M: ~200 rows at 20K cells)
    size_t kAttScoreFloats = [] {
        const char* v = std::getenv("STRATA_Q36_ATT_MFLOATS");
        return (size_t) (v ? std::max(4, std::atoi(v)) : 64) << 20;
    }();
    // the prompt's MMQ experts
    bool use_mmq = false;
    std::unique_ptr<MMQ::Context> mctx;
    int32_t *rcnt = nullptr, *rcur = nullptr, *rbounds = nullptr, *rmax = nullptr, *ident = nullptr, *rinv = nullptr;
    void *mq_x = nullptr, *mq_hq = nullptr;
    float *mq_gu = nullptr, *mq_h = nullptr;
    __half* x16 = nullptr;
    bool use_graph = true;
    int mtp_d = 0;   // MTP drafts per speculative step (0: none; greedy requests only)

    // ---- sessions: the conversation states.  One for a single-request engine; --batch N keeps N, each with its own
    // recurrent state and KV cache, so N requests run at once: their rows share one decode window (forward_rows).  The
    // members conv / S / kc / vc / pos / hlast above are the CURRENT session's (select() swaps them).
    struct Sess {
        std::vector<float*> conv, S, kc, vc;
        float* hlast = nullptr;
        int64_t pos = 0;
        int32_t rdelta = 0;                 // rotary offset of the text after the last picture (see k_attn_prep)
        std::vector<int32_t> live;          // the tokens whose state it holds (cell i = live[i])
        std::vector<ImgKey> imgs;           // the pictures among them
        bool active = false;                // a batch slot is decoding in it
        uint64_t used = 0;                  // when it was last used (the LRU pick)
    };
    std::vector<Sess> sess;
    int n_sess = 1, cur = 0;
    uint64_t use_clock = 0;
    // device tables for batch rows: per state index (layer, then the MTP block) the session pointers
    float **d_conv_tab = nullptr, **d_S_tab = nullptr, **d_kc_tab = nullptr, **d_vc_tab = nullptr;
    int32_t *d_rcell = nullptr, *d_rslot = nullptr, *d_rdelta = nullptr;   // [kVerify] the rows' cell / session / rotary offset
    // the GDN layers run a slot's rows in sequence: per group (a slot) its session, its first row and its row count
    int32_t *d_gslot = nullptr, *d_grow0 = nullptr, *d_gcnt = nullptr;
    int rows_G = 0;                                                        // groups of the rows being run
    int32_t* hrow = nullptr;                                                // pinned staging for the rows
    bool rows_mode = false;                                                 // layer(): the rows are sessions' (not consecutive cells)
    bool bmtp = false;                                                      // --batch-mtp: batch windows verify MTP proposals
    int64_t rows_pmax = 0;                                                  // (eager) the highest cell of the rows
    // pictures (--vision): the request's rows replace the embeddings of its <|image_pad|> cells; M-RoPE
    bool vision = false;
    int32_t* d_mtab = nullptr;          // [ctx][3] t, h, w of the current request's prompt cells (vision)
    const int32_t* mtab_now = nullptr;  // set for a forward over prompt cells that need it, else null
    int32_t* d_delta = nullptr;         // device scalar: the current session's rotary offset (decode graphs read it)
    float* d_img = nullptr;             // the request's picture rows [n][N]
    size_t img_cap = 0;                 // floats
    int32_t* d_map = nullptr;           // [tmax] a chunk's row -> picture row (or -1)
    int32_t* h_map = nullptr;           // pinned
    bool map_on = false;                // this forward's embeddings take picture rows
    std::vector<int32_t> img_map;       // the request's cell -> picture row (-1: text)
    int64_t img_prompt_cells = 0;       // the request's prompt length: cells below it use the table
#if defined(STRATA_Q36_HAVE_VISION)
    std::unique_ptr<strata::vision::CudaEncoder> vision_enc;   // staged in host RAM (0 MiB VRAM at rest)
#endif
    int vision_max_tokens = 4096;

    // ---- the hybrid mode (Model::hybrid): per state index (the layers, then the MTP block) the slot tables; a
    // batch of up to hybrid_t rows runs its VRAM-resident experts on the GPU and the others on the CPU pool, side by
    // side; a bigger prompt chunk streams each layer's experts into a staging buffer for MMQ (two, double-buffered)
    // MR-5: the slot table moved to src/memory/residency.hpp; Engine::Hy stays the same type and the same name.
    using Hy = strata::memory::Hy;
    std::vector<Hy> hy;
    bool xs_active = false;   // the extra slots (in the staging buffers) hold experts: no streamed forward since
    int hybrid_t = 32;
    bool main_hybrid = false;   // some main layer is hybrid (else only the MTP block is: the decode graph stays)
    bool mtp_graph = true;      // the MTP draft step may be a graph (not when its layer is hybrid)
    /// state index li's layer runs hybrid (its experts not all in VRAM)
    bool lhy(size_t li) const {
        if (!m->hybrid) return false;
        const Layer& L = li < m->layers.size() ? m->layers[li] : m->mtp;
        return L.n_slots < (int) m->g.n_expert;
    }
#if defined(STRATA_Q36_CPU_POOL)
    std::unique_ptr<strata::kernels::cpu::ExpertPool> pool;
    std::vector<strata::kernels::cpu::ExpertJobMulti> jobs;
#endif
    float *h_h = nullptr, *cpu_out = nullptr, *ecpu = nullptr;
    int32_t *h_ids = nullptr, *h_miss = nullptr, *d_miss = nullptr, *h_cnt = nullptr;
    uint8_t* acts = nullptr;   // per token: its quantized activation (kNativeActBytes)
    cudaEvent_t ev_route = nullptr;
    // STRATA_Q36_HANDOFF=1 (opt-in): a small forward (decode, verify, MTP; <= kHoRows rows) is enqueued whole before
    // the CPU pool runs. Each hybrid layer's GPU work waits in a kernel for that layer's flag in host-mapped memory,
    // then merges the CPU rows straight from it; the host computes the layers' CPU experts in order afterwards and
    // sets each flag. The next layer's launches and the CPU rows' upload leave the critical path. The arithmetic is
    // the same in both modes (the same rows, the same merge), so the output is bitwise the plain mode's.
    static constexpr int kHoRows = 16;
    bool ho = false;
    std::vector<int32_t*> ho_ids;    // per state index: the routing's ids, mapped (written by k_ho_publish)
    std::vector<float*> ho_h;        // per state index: the rows' hidden, mapped
    std::vector<int32_t*> ho_ids_d;  // their device pointers
    std::vector<float*> ho_h_d;
    unsigned *ho_rflag_h = nullptr, *ho_rflag_d = nullptr;   // [state] the routing published (k_ho_publish)
    float *ho_out_h = nullptr, *ho_out_d = nullptr;       // [state][kHoRows * K][N] CPU rows, mapped
    int32_t *ho_miss_h = nullptr, *ho_miss_d = nullptr;   // [state][kHoRows * K] miss flags, mapped
    unsigned *ho_flag_h = nullptr, *ho_flag_d = nullptr;  // [state] the sequence number a layer's GPU part waits for
    struct HoJob { int li, T; unsigned seq; };
    std::vector<HoJob> ho_pending;
    unsigned ho_seq = 0;
    bool cur_graph_mode = false;     // layer()'s graph_mode, for the hybrid halves
    /// R1, STRATA_Q36_HO_GRAPH=1 (with HANDOFF): the hybrid decode step as a CUDA graph. The host only answers the
    /// device's flags, so the step is captured whole; the flags' expected value is a device epoch the graph bumps at its
    /// start (k_ho_epoch), mirrored by ho_ep on the host. A graph's CPU jobs (layer, rows) are recorded at capture and
    /// queued again at every launch. The decode attention's chunk grid (fixed in a graph) is bucketed by context:
    /// graph_nc, a power of two of 256-cell chunks, one graph per bucket.
    bool ho_graph = false;
    unsigned* ho_ep_d = nullptr;
    unsigned ho_ep = 0x40000000u;
    struct HoTmpl { std::vector<std::pair<int, int>> jobs; int eps = 0; };
    std::map<const void*, HoTmpl> ho_tmpls;
    HoTmpl* ho_tmpl_cur = nullptr;   // set while capturing
    int graph_nc = 0;                // the bucket the graph being captured / run uses (0: the whole context)
    /// STRATA_Q36_HO_THREAD=1 (with HANDOFF): the CPU parts run on a host thread of their own, in layer order, while the
    /// calling thread keeps enqueueing; the calling thread waits for them only at the end of a forward. Without it the one
    /// host thread launched a layer's ~30 kernels and ran the layer before's CPU experts in turn (decode was host-bound:
    /// hybrid mode has no CUDA graphs). The same jobs in the same order: the same bits.
    struct HoWorker {
        static constexpr unsigned kCap = 512;   // (ROWS-SPLIT: 4 parts x 40 layers of jobs a window, queued at once)
        std::thread thr;
        std::mutex mu;
        std::condition_variable cv;
        HoJob ring[kCap];
        std::atomic<unsigned> head{0}, done{0};
        unsigned tail = 0;   // the worker's own
        bool sleeping = false, stop = false;
        ~HoWorker() {
            if (!thr.joinable()) return;
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv.notify_all();
            thr.join();
        }
    } hw;
    bool ho_thread = false;
    /// SD7 debug (STRATA_Q36_HO_LOG=1): handoff jobs, graph launches and speculative-step stages to stderr.
    static bool ho_log() {
        static const bool on = [] { const char* v = std::getenv("STRATA_Q36_HO_LOG"); return v && v[0] == '1'; }();
        return on;
    }
    /// WH1 (STRATA_Q36_HO_FAST=1, opt-in): host-side only, the same jobs in the same order (the same bits): cpu_part's
    /// per-call heap scratch reused (wh_open / wh_touched / wh_quant), a graph launch's CPU jobs queued before
    /// cudaGraphLaunch, _mm_pause in the routing-flag spin.
    static bool ho_fast() {
        static const bool on = [] { const char* v = std::getenv("STRATA_Q36_HO_FAST"); return v && v[0] == '1'; }();
        return on;
    }
    std::vector<int> wh_open;       // expert -> its job with room (-1: none), reset for wh_touched after each call
    std::vector<int> wh_touched;    // the experts set in wh_open this call
    std::vector<char> wh_quant;     // row t's activations quantized this call
    static inline void ho_relax() {
#if defined(_M_X64) || defined(__x86_64__)
        _mm_pause();
#endif
    }
    void ho_push(const HoJob& j) {
        if (ho_log()) std::fprintf(stderr, "HOLOG push li %d T %d seq %u\n", j.li, j.T, j.seq), std::fflush(stderr);
        const unsigned h = hw.head.load(std::memory_order_relaxed);
        hw.ring[h % HoWorker::kCap] = j;
        hw.head.store(h + 1, std::memory_order_release);
        bool wake;
        {
            std::lock_guard<std::mutex> lk(hw.mu);
            wake = hw.sleeping;
        }
        if (wake) hw.cv.notify_one();
    }
    void ho_worker_loop() {
        for (;;) {
            unsigned h = hw.head.load(std::memory_order_acquire);
            if (h == hw.tail) {   // spin a while (decode steps follow each other closely), then sleep
                const auto t0 = Clock::now();
                while ((h = hw.head.load(std::memory_order_acquire)) == hw.tail &&
                       std::chrono::duration<double, std::milli>(Clock::now() - t0).count() < 20.0)
                    std::this_thread::yield();
                if (h == hw.tail) {
                    std::unique_lock<std::mutex> lk(hw.mu);
                    hw.sleeping = true;
                    hw.cv.wait(lk, [&] { return hw.stop || hw.head.load(std::memory_order_acquire) != hw.tail; });
                    hw.sleeping = false;
                    if (hw.head.load(std::memory_order_acquire) == hw.tail) return;   // stop
                    continue;
                }
            }
            ho_one(hw.ring[hw.tail % HoWorker::kCap]);
            ++hw.tail;
            hw.done.store(hw.tail, std::memory_order_release);
        }
    }
    /// D-1 (STRATA_Q36_HO_DMA=1): the CPU rows and miss flags copied to VRAM by DMA (a copy node in the graph) and merged
    /// there (k_merge_cpu), instead of k_merge_host reading host-mapped memory a float at a time (~33 us a layer): the same values
    void ho_merge(size_t slot, int n_ent, int N) {
        static const bool dma = [] { const char* v = std::getenv("STRATA_Q36_HO_DMA"); return v && v[0] == '1'; }();
        if (dma) {
            CK(cudaMemcpyAsync(ecpu, ho_out_h + slot * N, (size_t) n_ent * N * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(d_miss, ho_miss_h + slot, (size_t) n_ent * 4, cudaMemcpyHostToDevice, st));
            k_merge_cpu<<<n_ent, kThreads, 0, st>>>(eparts, ecpu, d_miss, N);
        } else {
            k_merge_host<<<n_ent, kThreads, 0, st>>>(eparts, ho_out_d + slot * N, ho_miss_d + slot, N);
        }
    }
    // ROWS-HO (STRATA_Q36_ROWS_HO=1): batch windows of several sessions (rows_mode) use the handoff too
    static bool rows_ho() { static const bool on = [] { const char* v = std::getenv("STRATA_Q36_ROWS_HO"); return v && v[0] == '1'; }(); return on; }
    bool ho_active(size_t li, int T, bool graph_mode) const { return ho && (!graph_mode || ho_graph) && (!rows_mode || rows_ho()) && T <= kHoRows && li < ho_ids.size(); }
    /// Q36-B4P ROWS-SPLIT (STRATA_Q36_ROWS_SPLIT=1, opt-in, with ROWS_HO): a plain batch window of G >= 2 groups (sessions)
    /// runs as P parts (STRATA_Q36_SPLIT_PARTS, 2 by default, at most kParts and G; part i = groups [G i / P, G (i+1) / P)),
    /// software-pipelined layer by layer so that the CPU pool's missed experts of one part run while the GPU runs the
    /// others' layer work. Enqueue order (P = 2):
    ///   pre(H0,0) pre(H1,0) | post(H0,0) pre(H0,1) | post(H1,0) pre(H1,1) | ...   CPU jobs: H0_0, H1_0, H0_1, H1_1, ...
    /// pre = the layer up to the routing's publish, the slot experts and the shared expert; post = the handoff wait, the
    /// merge and moe_end (the residual and the next layer's norm). Rows of different sessions are independent and the
    /// kernels compute a row the same way whatever the rows count (checked: STRATA_Q36_SPLIT_CHECK), so each session gets
    /// the same logits bit for bit. Part i > 0 uses its own handoff slots (state index + i * ho_ns), its own copies of the
    /// non-row-indexed buffers and, with STRATA_Q36_SPLIT_STREAMS=2 (default), a stream of its own.
    static constexpr int kParts = 4;
    static bool rows_split() { static const bool on = [] { const char* v = std::getenv("STRATA_Q36_ROWS_SPLIT"); return v && v[0] == '1'; }(); return on; }
    size_t ho_ns = 0;          // the real state indices (the handoff arrays hold kParts * ho_ns with ROWS_SPLIT)
    int ho_off = 0;            // the part being enqueued: its first handoff slot (i * ho_ns)
    int ho_ahead = 0;          // eager split windows: routings published and not yet waited for
    bool split_on = false;     // the layers of a split window are being enqueued
    int lphase = 0;            // layer(): 0 the whole layer, 1 stop before its post part (layer_post)
    int split_np = 0;          // run_rows -> forward: the parts of this window (0: no split)
    int split_gb[kParts + 1] = {}, split_rb[kParts + 1] = {};   // their first groups / rows (and the ends)
    int32_t* d_grow0b = nullptr;   // the groups' first rows relative to their part
    cudaEvent_t ev_fork = nullptr;
    static constexpr int kMaxLayers = 64;
    cudaEvent_t split_pub[kParts][kMaxLayers] = {};   // per part and layer: its routing published (multi-stream order edges)
    cudaEvent_t pub_ev = nullptr;   // layers_split -> moe_hybrid_gpu: record it right after the publish
    bool pub_done = false;
    int split_streams_force = 0;   // SPLIT_BENCH: 1 or 2 overrides the switch
    int split_parts_force = 0;     // SPLIT_BENCH: overrides STRATA_Q36_SPLIT_PARTS
    bool bench_nocpu = false;      // SPLIT_BENCH: windows captured without the CPU experts (timing only)
    /// STRATA_Q36_SPLIT_STREAMS: 2 (default) each part on a stream of its own (the parts' GPU work may overlap too: every
    /// buffer a part writes is its own); 1 every part on the engine's stream in the pipelined order
    int split_streams() const {
        static const int n = [] { const char* v = std::getenv("STRATA_Q36_SPLIT_STREAMS"); return v && v[0] == '1' ? 1 : 2; }();
        return split_streams_force ? split_streams_force : n;
    }
    int split_parts() const {
        static const int n = [] { const char* v = std::getenv("STRATA_Q36_SPLIT_PARTS"); return v ? std::max(2, std::min(kParts, std::atoi(v))) : 2; }();
        return split_parts_force ? split_parts_force : n;
    }
    uint8_t* stage[2] = {};
    cudaStream_t cst = nullptr;
    cudaEvent_t ev_copy[2] = {}, ev_used[2] = {};
    std::vector<int> stream_seq;   // the state indices a streamed forward visits, in order
    int stream_pos = 0;
    bool host_pinned = true;                    // the experts' host arena is pinned (else: the streamer's ring)
    std::unique_ptr<ExpertStreamer> streamer;   // pageable arena: the copier thread and its pinned ring
    uint64_t kick_job[2] = {};                  // the streamer job that fills staging buffer b
    long long hy_cpu = 0, hy_gpu = 0, hy_swaps = 0;   // entries computed on the CPU / GPU, slot replacements
    double hy_cpu_ms = 0;
    // Q36-W W0 / W0c (diagnostics, never defaults). STRATA_Q36_W0=1: a speculative step's parts timed on the host with a
    // sync at each part's end, and the CPU experts' time of a call against its jobs. STRATA_Q36_W0C=1: each draft head's
    // logits kept on the host for the serve loop's acceptance counters.
    bool w0t = std::getenv("STRATA_Q36_W0") != nullptr, w0c = std::getenv("STRATA_Q36_W0C") != nullptr;
    double w0_ms[6] = {};
    long long w0_steps = 0, w0_acc = 0, w0_rows0 = 0, w0_d = 0;
    struct W0Cpu {
        long long n = 0, zero = 0, bn[9] = {};
        double sx = 0, sy = 0, sxx = 0, sxy = 0, sm = 0, bms[9] = {};
    } w0_cpu[3];   // [0] one row, [1] 2-4 rows, [2] the MTP block's layer
    std::vector<std::vector<float>> w0_dl;
    void w0_grab(int d) {
        if (draft_n != 0) return;
        if ((int) w0_dl.size() <= d) w0_dl.resize((size_t) d + 1);
        w0_dl[(size_t) d].resize((size_t) m->g.n_vocab);
        CK(cudaMemcpyAsync(w0_dl[(size_t) d].data(), logits_m, (size_t) m->g.n_vocab * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    }
    void w0_cpu_add(size_t li, int T, int n_jobs, int n_miss, double ms) {
        if (T > 4) return;
        W0Cpu& c = w0_cpu[li >= m->layers.size() ? 2 : (T == 1 ? 0 : 1)];
        if (n_miss == 0) { ++c.zero; return; }
        ++c.n;
        c.sx += n_jobs; c.sy += ms; c.sxx += (double) n_jobs * n_jobs; c.sxy += n_jobs * ms; c.sm += n_miss;
        const int b = n_jobs < 8 ? n_jobs : 8;
        ++c.bn[b]; c.bms[b] += ms;
    }
    void w0_print_reset(double ms_copy, double ms_samp) {
        if (w0_steps > 0) {
            const double n = (double) w0_steps;
            std::fprintf(stderr, "slenderengine: W0 %lld speculative steps, %.2f drafts offered, %.2f accepted, first MTP call %.2f rows; "
                         "ms a step: tail of the last step %.3f, draft pass 0 %.3f, later draft passes %.3f, verify window %.3f, "
                         "draws %.3f (logits copy %.3f, sample %.3f), commit %.3f; sum %.3f\n", w0_steps, (double) w0_d / n,
                         (double) w0_acc / n, (double) w0_rows0 / n, w0_ms[0] / n, w0_ms[1] / n, w0_ms[2] / n, w0_ms[3] / n,
                         w0_ms[4] / n, ms_copy / n, ms_samp / n, w0_ms[5] / n,
                         (w0_ms[0] + w0_ms[1] + w0_ms[2] + w0_ms[3] + w0_ms[4] + w0_ms[5]) / n);
        }
        static const char* nm[3] = {"1 row", "2-4 rows", "MTP layer"};
        for (int k = 0; k < 3; ++k) {
            const W0Cpu& c = w0_cpu[k];
            if (c.n + c.zero == 0) continue;
            const double n = (double) c.n, den = n * c.sxx - c.sx * c.sx;
            const double slope = den > 0 ? (n * c.sxy - c.sx * c.sy) / den : 0.0, icpt = n > 0 ? (c.sy - slope * c.sx) / n : 0.0;
            std::fprintf(stderr, "slenderengine: W0 CPU experts (%s): %lld calls with misses, %lld with none; a call: %.2f jobs, "
                         "%.2f missed entries, %.1f us; fit %.1f us + %.1f us a job; us by jobs 1..8+:", nm[k], c.n, c.zero,
                         n > 0 ? c.sx / n : 0.0, n > 0 ? c.sm / n : 0.0, n > 0 ? 1000.0 * c.sy / n : 0.0, 1000.0 * icpt, 1000.0 * slope);
            for (int b = 1; b <= 8; ++b) std::fprintf(stderr, " %.0f(%lld)", c.bn[b] ? 1000.0 * c.bms[b] / c.bn[b] : 0.0, c.bn[b]);
            std::fprintf(stderr, "\n");
        }
        for (double& v : w0_ms) v = 0;
        w0_steps = w0_acc = w0_rows0 = w0_d = 0;
        for (W0Cpu& c : w0_cpu) c = W0Cpu();
    }
    double rebal_ms = 0;   // host time in after_rows' rebalances (their copies run on the engine stream)
    long long rebal_n = 0;
    /// STRATA_Q36_REBAL_ASYNC=1: a decode rebalance's expert copies (pageable, file-mapped host memory: ~40 ms of copies
    /// every 32 tokens, on the engine stream with the host waiting) run on a host thread and a stream of their own. The
    /// evicted experts leave their slots at once (the CPU pool takes them); the incoming ones take the slots
    /// STRATA_Q36_REBAL_LAG (4) tokens later, waiting for the copies then if they are not done. A fixed lag: the same
    /// placement every run. Placement only (GPU and CPU experts round differently): not the same tokens as the
    /// synchronous rebalance.
    struct RaCopy { void* dst; const void* src; size_t bytes; };
    struct RaPend { int li, x, s, y = -1, k = -1; };   // (V-TIER: y, evicted from s, copied to tier slot k by DMA)
    struct RaWorker {
        std::thread thr;
        std::mutex mu;
        std::condition_variable cv;
        std::vector<RaCopy> work;
        std::vector<std::pair<const uint8_t*, size_t>> trims;   // V-TRIM: host ranges to drop from the working set
        bool has = false, stop = false, aux = false;
        std::atomic<bool> done{true};
        cudaStream_t rs = nullptr;
        int dev = 0;
        ~RaWorker() {
            if (!thr.joinable()) return;
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv.notify_all();
            thr.join();
        }
    } ra;
    bool ra_on = false;
    int ra_lag = 4;
    std::vector<RaPend> ra_pend;
    std::vector<RaCopy> ra_build;
    int64_t ra_commit_at = -1;
    double ra_wait_ms = 0;
    void ra_loop() {
        CK(cudaSetDevice(ra.dev));
        for (;;) {
            std::vector<RaCopy> w;
            std::vector<std::pair<const uint8_t*, size_t>> tr;
            bool copy = false;
            {
                std::unique_lock<std::mutex> lk(ra.mu);
                ra.cv.wait(lk, [&] { return ra.stop || ra.has || ra.aux; });
                if (!ra.has && !ra.aux) return;
                if (ra.has) {
                    w.swap(ra.work);
                    ra.has = false;
                    copy = true;
                }
                tr.swap(ra.trims);
                ra.aux = false;
            }
            if (copy) {
                for (const RaCopy& c : w) CK(cudaMemcpyAsync(c.dst, c.src, c.bytes, cudaMemcpyDefault, ra.rs));   // (V-TIER: D2H too)
                CK(cudaStreamSynchronize(ra.rs));
                ra.done.store(true, std::memory_order_release);
            }
            for (const auto& [p, n] : tr) q36_trim_range(p, n);
        }
    }
    /// V-TRIM (STRATA_Q36_TRIM=1, set at load with the file-mapped blob cache): the host copies of experts in a main VRAM slot
    /// stay out of the working set. Nothing reads them while the expert is resident (prompts stream resident experts from
    /// their slots under it, the TS1 copy list); if the expert leaves VRAM they come back from the cache file. Extra slots
    /// (staging, given up at every streamed prompt) are left alone. Placement and every output are unchanged.
    bool trim_on = false;
    int trim_mode = 0;          // 1: also on every decode swap (V-TRIM, slower); 2: at load and after streamed prompts (V-TRIM2)
    bool trim_streamed = false; // V-TRIM2: a prompt streamed whole layers from host memory (resident experts' pages read again)
    long long trim_n = 0, trim_pf = 0, trim_prompts = 0;
    void trim_post(std::vector<std::pair<const uint8_t*, size_t>>& v) {   // off the engine thread when the rebalance worker runs
        if (v.empty()) return;
        trim_n += (long long) v.size();
        if (ra.thr.joinable()) {
            {
                std::lock_guard<std::mutex> lk(ra.mu);
                ra.trims.insert(ra.trims.end(), v.begin(), v.end());
                ra.aux = true;
            }
            ra.cv.notify_one();
        } else {
            for (const auto& [p, n] : v) q36_trim_range(p, n);
        }
        v.clear();
    }
    void trim_prefetch(std::vector<std::pair<const uint8_t*, size_t>>& v) {
        if (v.empty()) return;
        trim_pf += (long long) v.size();
        q36_prefetch_ranges(v);
        v.clear();
    }
    /// V-TRIM2 (STRATA_Q36_TRIM=2): after a prompt that streamed whole layers (which reads every resident expert's host copy
    /// again), the main-slot residents' host copies leave the working set once more. Decode swaps are left alone.
    void trim_after_prompt() {
        if (trim_mode != 2 || !trim_streamed) return;
        trim_streamed = false;
        ++trim_prompts;
        std::vector<std::pair<const uint8_t*, size_t>> v;
        for (size_t li = 0; li < hy.size(); ++li) {
            const Hy& H = hy[li];
            const Layer& L = layer_at((int) li);
            if (!L.hblobs) continue;
            for (int s_ = 0; s_ < H.n_main && s_ < (int) H.exp_in_slot.size(); ++s_) {
                const int x = H.exp_in_slot[(size_t) s_];
                if (x >= 0) v.push_back({L.hblobs + (size_t) x * L.stride, L.L.bytes});
            }
        }
        trim_post(v);
    }
    /// V-TIER (Q36-V, STRATA_Q36_TIER_GIB=<GiB>, with the file-mapped blob cache): pinned host copies of the experts that are
    /// not in a VRAM slot, up to the budget, per layer (Hy::tier). The CPU pool, slot uploads and the prompt stream read an
    /// expert from its tier copy when it has one (pinned: the stream and the uploads go by DMA), else from the mapped file.
    /// At every rebalance an expert that entered VRAM gives its tier slot back and the free slots (then, with a budget under
    /// all the non-resident experts, the lowest scores) go to the highest-scoring experts without a copy, filled from the
    /// mapped file on a thread of their own (the mapped pages dropped from the working set after). The same bytes everywhere:
    /// placement and every output are unchanged. The engine holds the tier and what it streams of the rest, a fixed amount,
    /// instead of the whole mapped file.
    bool tier_on = false;
    int tier_swaps = 8;   // replacements a layer a rebalance when the budget is under the non-resident experts
    struct TierFill { int li, x, k; };
    struct TierWorker {
        std::thread thr;
        std::mutex mu;
        std::condition_variable cv;
        std::vector<TierFill> todo, done;
        std::vector<std::pair<const uint8_t*, size_t>> trims;   // mapped ranges of committed fills
        bool stop = false;
        ~TierWorker() {
            if (!thr.joinable()) return;
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv.notify_all();
            thr.join();
        }
    } tw;
    long long tier_fills = 0, tier_released = 0, tier_replaced = 0, tier_dma = 0;
    int tier_fill_cap = 256;   // fills from the mapped file a rebalance (a burst of CPU copies slows the CPU pool)
    static int tier_take(Hy& H) {
        if (H.tier_free.empty()) return -1;
        const int k = H.tier_free.back();
        H.tier_free.pop_back();
        return k;
    }
    /// A tier slot for expert y, which is leaving VRAM (its copy goes there by DMA from its old slot): a free one, else the
    /// coldest member's if that is colder than y (the member reads the mapped file from here, its pages read ahead); -1: y
    /// itself is the coldest (its mapped pages read ahead instead). Experts whose tier copy an async upload reads are kept.
    int tier_slot_for(size_t li, int y) {
        Hy& H = hy[li];
        if (!tier_on || H.tier_n <= 0 || H.tier_of[(size_t) y] >= 0) return -1;
        int k = tier_take(H);
        const Layer& L = layer_at((int) li);
        std::vector<std::pair<const uint8_t*, size_t>> pf;
        if (k < 0) {
            int best = -1;
            double bs = H.score[(size_t) y];
            for (int kk = 0; kk < H.tier_n; ++kk) {
                const int v = H.tier_exp[(size_t) kk];
                if (v < 0 || H.score[(size_t) v] >= bs) continue;
                bool busy = false;
                for (const RaPend& q : ra_pend)
                    if ((size_t) q.li == li && q.x == v) busy = true;
                if (busy) continue;
                best = kk;
                bs = H.score[(size_t) v];
            }
            if (best >= 0) {
                const int v = H.tier_exp[(size_t) best];
                H.tier_of[(size_t) v] = -1;
                H.tier_exp[(size_t) best] = -1;
                ++tier_replaced;
                pf.push_back({L.hblobs + (size_t) v * L.stride, L.L.bytes});
                k = best;
            } else {
                pf.push_back({L.hblobs + (size_t) y * L.stride, L.L.bytes});
            }
        }
        if (!pf.empty()) q36_prefetch_ranges(pf);
        return k;
    }
    const uint8_t* hptr(size_t li, const Layer& L, int x) const {
        if (tier_on) {
            const Hy& H = hy[li];
            if (!H.tier_of.empty()) {
                const int k = H.tier_of[(size_t) x];
                if (k >= 0) return H.tier + (size_t) k * L.stride;
            }
        }
        return L.hblobs + (size_t) x * L.stride;
    }
    void tier_loop() {
        for (;;) {
            TierFill f{};
            bool have = false;
            std::vector<std::pair<const uint8_t*, size_t>> tr;
            {
                std::unique_lock<std::mutex> lk(tw.mu);
                tw.cv.wait(lk, [&] { return tw.stop || !tw.todo.empty() || !tw.trims.empty(); });
                if (tw.todo.empty() && tw.trims.empty()) return;
                tr.swap(tw.trims);
                if (!tw.todo.empty()) {
                    f = tw.todo.back();
                    tw.todo.pop_back();
                    have = true;
                }
            }
            for (const auto& [p, n] : tr) q36_trim_range(p, n);   // committed: the CPU pool reads the tier copy now
            if (!have) continue;
            const Layer& L = layer_at(f.li);
            const Hy& H = hy[(size_t) f.li];
            std::memcpy(H.tier + (size_t) f.k * L.stride, L.hblobs + (size_t) f.x * L.stride, L.L.bytes);
            std::lock_guard<std::mutex> lk(tw.mu);
            tw.done.push_back(f);
        }
    }
    void tier_commit() {   // finished fills into the tables (engine thread, between steps)
        if (!tier_on) return;
        std::vector<TierFill> d;
        {
            std::lock_guard<std::mutex> lk(tw.mu);
            d.swap(tw.done);
        }
        if (d.empty()) return;
        std::vector<std::pair<const uint8_t*, size_t>> tr;
        for (const TierFill& f : d) {
            Hy& H = hy[(size_t) f.li];
            H.tier_pend[(size_t) f.x] = 0;
            if (H.slot_of[(size_t) f.x] >= 0 || H.tier_of[(size_t) f.x] >= 0) {
                H.tier_free.push_back(f.k);
                continue;
            }
            H.tier_of[(size_t) f.x] = f.k;
            H.tier_exp[(size_t) f.k] = f.x;
            ++tier_fills;
            const Layer& L = layer_at(f.li);
            tr.push_back({L.hblobs + (size_t) f.x * L.stride, L.L.bytes});
        }
        if (tr.empty()) return;
        {
            std::lock_guard<std::mutex> lk(tw.mu);
            tw.trims.insert(tw.trims.end(), tr.begin(), tr.end());
        }
        tw.cv.notify_all();
    }
    void tier_plan() {   // after a rebalance's uploads: give back, fill, replace
        static const bool frozen = [] { const char* v = std::getenv("STRATA_Q36_TIER_ADAPT"); return v && v[0] == '0'; }();
        if (!tier_on || frozen) return;   // STRATA_Q36_TIER_ADAPT=0: the first fill only (tests)
        const int ne = (int) m->g.n_expert;
        std::vector<TierFill> add;
        for (size_t li = 0; li < hy.size(); ++li) {
            Hy& H = hy[li];
            if (H.tier_n <= 0) continue;
            for (int k = 0; k < H.tier_n; ++k) {   // residents (slot_of is set only after their uploads) give their slots back
                const int x = H.tier_exp[(size_t) k];
                if (x >= 0 && H.slot_of[(size_t) x] >= 0) {
                    H.tier_of[(size_t) x] = -1;
                    H.tier_exp[(size_t) k] = -1;
                    H.tier_free.push_back(k);
                    ++tier_released;
                }
            }
            std::vector<char> busy((size_t) ne, 0);   // an async upload still reads its tier copy
            for (const RaPend& q : ra_pend)
                if ((size_t) q.li == li) busy[(size_t) q.x] = 1;
            std::vector<int> want;
            for (int x = 0; x < ne; ++x)
                if (H.slot_of[(size_t) x] < 0 && H.tier_of[(size_t) x] < 0 && !H.tier_pend[(size_t) x] && !busy[(size_t) x])
                    want.push_back(x);
            if (want.empty()) continue;
            std::stable_sort(want.begin(), want.end(), [&](int a, int b) { return H.score[(size_t) a] > H.score[(size_t) b]; });
            size_t wi = 0;
            for (; wi < want.size() && !H.tier_free.empty() && (int) add.size() < tier_fill_cap; ++wi) {
                const int k = H.tier_free.back();
                H.tier_free.pop_back();
                H.tier_pend[(size_t) want[wi]] = 1;
                add.push_back({(int) li, want[wi], k});
            }
            if (wi < want.size()) {
                std::vector<int> mem;
                for (int k = 0; k < H.tier_n; ++k) {
                    const int x = H.tier_exp[(size_t) k];
                    if (x >= 0 && !busy[(size_t) x]) mem.push_back(k);
                }
                std::stable_sort(mem.begin(), mem.end(), [&](int a, int b) {
                    return H.score[(size_t) H.tier_exp[(size_t) a]] < H.score[(size_t) H.tier_exp[(size_t) b]];
                });
                int cap = tier_swaps;
                for (size_t mi = 0; mi < mem.size() && wi < want.size() && cap > 0 && (int) add.size() < tier_fill_cap;
                     ++mi, ++wi, --cap) {
                    const int k = mem[mi], v = H.tier_exp[(size_t) k], x = want[wi];
                    if (H.score[(size_t) v] >= H.score[(size_t) x]) break;
                    H.tier_of[(size_t) v] = -1;   // v reads the mapped file from here
                    H.tier_exp[(size_t) k] = -1;
                    H.tier_pend[(size_t) x] = 1;
                    add.push_back({(int) li, x, k});
                    ++tier_replaced;
                }
            }
        }
        if (add.empty()) return;
        {
            std::lock_guard<std::mutex> lk(tw.mu);
            tw.todo.insert(tw.todo.end(), add.begin(), add.end());
        }
        tw.cv.notify_all();
    }
    void ra_start() {   // the copies planned by rebalance(.., async) to the worker
        if (ra_build.empty()) return;
        ra.done.store(false, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(ra.mu);
            ra.work.swap(ra_build);
            ra.has = true;
        }
        ra.cv.notify_one();
        ra_build.clear();
        ra_commit_at = pos + ra_lag;
    }
    /// The pending incoming experts into their slots (waiting for their copies first).
    void ra_finish() {
        if (ra_pend.empty()) return;
        const auto t0 = Clock::now();
        while (!ra.done.load(std::memory_order_acquire)) std::this_thread::yield();
        ra_wait_ms += ms_since(t0);
        CK(cudaStreamSynchronize(st));   // (no upload of a slot table still in flight)
        std::vector<char> ch(hy.size(), 0);
        std::vector<std::pair<const uint8_t*, size_t>> tr;
        for (const RaPend& q : ra_pend) {
            Hy& H = hy[(size_t) q.li];
            H.slot_of[(size_t) q.x] = q.s;
            H.exp_in_slot[(size_t) q.s] = q.x;
            ch[(size_t) q.li] = 1;
            if (q.k >= 0 && H.tier_of[(size_t) q.y] < 0 && H.slot_of[(size_t) q.y] < 0) {   // V-TIER: y's copy from its old slot is in
                H.tier_of[(size_t) q.y] = q.k;
                H.tier_exp[(size_t) q.k] = q.y;
                ++tier_dma;
            } else if (q.k >= 0) {
                H.tier_free.push_back(q.k);
            }
            if (trim_mode == 1 && q.s < H.n_main) {   // V-TRIM: resident now, the CPU pool no longer reads it
                const Layer& L = layer_at(q.li);
                tr.push_back({L.hblobs + (size_t) q.x * L.stride, L.L.bytes});
            }
        }
        trim_post(tr);
        for (size_t li = 0; li < hy.size(); ++li)
            if (ch[li]) CK(cudaMemcpyAsync(hy[li].slot_of_d, hy[li].slot_of.data(), (size_t) m->g.n_expert * 4,
                                           cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));
        ra_pend.clear();
        ra_commit_at = -1;
    }
    double hy_wait_ms = 0, fwd_small_ms = 0;   // the hybrid layers' wait for the routing; small forwards' host time
    long long fwd_small_n = 0;
    // decode / verify rows: their routing is counted once the rows are kept (commit), so a verify window's rejected
    // drafts never move the slots; the slots follow the counts at every rebal_every()-th position exactly (a
    // window never steps over one), so plain and speculative decoding see the same slot tables at every position
    // STRATA_Q36_REBAL_EVERY (32) and STRATA_Q36_SWAPS (2): how often the slots follow the counts, and how many
    // evictions per layer one rebalance may make (filling an empty slot evicts nothing and is not limited)
    static int rebal_every() {
        static const int v = [] { const char* e = std::getenv("STRATA_Q36_REBAL_EVERY"); return e ? std::max(1, std::atoi(e)) : 32; }();
        return v;
    }
    static int rebal_swaps() {
        static const int v = [] { const char* e = std::getenv("STRATA_Q36_SWAPS"); return e ? std::max(1, std::atoi(e)) : 2; }();
        return v;
    }
    bool rows_deferred = false;          // set while a decode step or a verify window runs
    std::vector<std::vector<int32_t>> row_ids;   // [main layer][row * top_k + k] of the last such call
    void count_rows(int n) {
        const int Kp = (int) m->top_k;
        for (size_t li = 0; li < row_ids.size() && li < hy.size(); ++li)
            if (!row_ids[li].empty())
                for (int e = 0; e < n * Kp; ++e) {
                    const size_t x = (size_t) row_ids[li][(size_t) e];
                    hy[li].score[x] += 1.0;
                    if (!hy[li].cum.empty()) hy[li].cum[x] += 1.0;
                }
    }
    /// Q14: STRATA_Q36_SLOT_SAVE=<file> keeps every layer's decode routing counts (never halved) and writes them at each
    /// decode rebalance; STRATA_Q36_SLOT_LOAD=<file> places the first slots on the experts with the highest saved counts
    /// and, after the warm-up, seeds the scores with them as STRATA_Q36_SLOT_WEIGHT (32) tokens' worth of routing.
    std::string slot_save;
    std::vector<std::vector<double>> slot_seed;   // [layer][expert], from STRATA_Q36_SLOT_LOAD
    void slot_write() {
        if (slot_save.empty()) return;
        const std::string tmp = slot_save + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "w");
        if (!f) return;
        std::fprintf(f, "q36slots 1 %zu %lld\n", hy.size(), (long long) m->g.n_expert);
        for (const Hy& H : hy) {
            for (size_t x = 0; x < H.cum.size(); ++x) std::fprintf(f, x ? " %.0f" : "%.0f", H.cum[x]);
            std::fputc('\n', f);
        }
        std::fclose(f);
        std::remove(slot_save.c_str());
        std::rename(tmp.c_str(), slot_save.c_str());
    }
    void slot_apply_seed() {   // after the warm-up's score reset
        if (slot_seed.empty()) return;
        static const double w = [] { const char* e = std::getenv("STRATA_Q36_SLOT_WEIGHT"); return e ? std::atof(e) : 32.0; }();
        const double want = w * (double) m->top_k;
        for (size_t li = 0; li < hy.size() && li < slot_seed.size(); ++li) {
            double sum = 0;
            for (double v : slot_seed[li]) sum += v;
            if (sum <= 0 || slot_seed[li].size() != hy[li].score.size()) continue;
            for (size_t x = 0; x < hy[li].score.size(); ++x) hy[li].score[x] = slot_seed[li][x] * want / sum;
        }
    }
    void after_rows(int n) {   // a decode step / verify window kept n rows: count them, rebalance at the boundary
        if (!m->hybrid) return;
        count_rows(n);
        tier_commit();   // V-TIER: finished fills take over at once (they read the mapped file until then)
        if (!ra_pend.empty() && pos >= ra_commit_at) {
            const auto t0 = Clock::now();
            ra_finish();
            rebal_ms += ms_since(t0);
        }
        if (pos % rebal_every() == 0) {
            const auto t0 = Clock::now();
            CK(cudaStreamSynchronize(st));
            rebalance(std::max(rebal_swaps(), decode_swaps_once), true, ra_on);
            decode_swaps_once = 0;
            rebal_ms += ms_since(t0);
            ++rebal_n;
            slot_write();
        }
    }

    // ---- STRATA_Q36_KV_RAM (see kv_ram): the cache in segments; the window's in VRAM (the session's kc / vc, one
    // block each), the rest pinned host memory mapped for the GPU, allocated as the context reaches it
    bool kvr_on = false;
    int kvr_nseg = 0, kvr_nwin = 0, kvr_upto = 0;   // segments in all / in VRAM / with memory
    size_t kvr_segbytes = 0;
    std::vector<int8_t*> kvr_tab_h;                 // [state][K, V][segment] device pointers
    std::vector<int8_t*> kvr_hseg;                  // [state][K, V][segment] host pointers (host segments only)
    int8_t** d_kvtab = nullptr;
    std::vector<void*> kvr_host;
    // the cells past the window are read in rounds of kvr_nwin segments: DMA copies of the host segments into this VRAM
    // staging block (K segments, then V), and the kernels read them there through d_stab (a GPU reading pinned memory
    // directly ran at ~0.5 GB/s; the copy engine near the link's rate)
    int8_t* kvr_stage = nullptr;
    int8_t** d_stab = nullptr;
    /// the table that maps segments [s0, s0 + kvr_nwin) to the staging block
    KvTab stage_tab(int s0) const {
        KvTab t;
        t.k = d_stab - s0;
        t.v = d_stab + kvr_nwin - s0;
        t.shift = KvRam::kShift;
        return t;
    }
    /// state li's host segments [s0, s1) (s1 - s0 <= kvr_nwin) into the staging block, on the engine's stream
    void stage_copy(size_t li, int s0, int s1) {
        // STRATA_Q36_KVR_GATHER (default on): a GPU kernel reads the host segments through their mapped pointers with
        // 16-byte loads (6.8 GB/s on this PCIe 3.0 x8 link, tools/hip/pcie_gather_bench; the DMA copies ran at ~3-4)
        static const bool gk = [] { const char* v = std::getenv("STRATA_Q36_KVR_GATHER"); return !(v && v[0] == '0'); }();
        if (r6_on && s1 > s0) {   // KVarN-6: sealed tiles decoded back to q8 on the way (k_seg_gather_r6)
            k_seg_gather_r6<<<dim3(32 * (unsigned) m->g.n_head_kv, 2 * (s1 - s0)), 256, 0, st>>>(
                d_kvtab + (li * 2) * (size_t) kvr_nseg, d_kvtab + (li * 2 + 1) * (size_t) kvr_nseg, s0, s1 - s0, kvr_nwin,
                (int) m->g.n_head_kv, r6_sealed, kvr_stage, kvr_segbytes);
            return;
        }
        if (gk && s1 > s0) {
            k_seg_gather<<<dim3(64, 2 * (s1 - s0)), 256, 0, st>>>(d_kvtab + (li * 2) * (size_t) kvr_nseg,
                d_kvtab + (li * 2 + 1) * (size_t) kvr_nseg, s0, s1 - s0, kvr_nwin, (int) (kvr_segbytes / 16), kvr_stage);
            return;
        }
        for (int s = s0; s < s1; ++s) {
            CK(cudaMemcpyAsync(kvr_stage + (size_t) (s - s0) * kvr_segbytes, kvr_hseg[(li * 2) * kvr_nseg + s], kvr_segbytes,
                               cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(kvr_stage + (size_t) (kvr_nwin + s - s0) * kvr_segbytes,
                               kvr_hseg[(li * 2 + 1) * kvr_nseg + s], kvr_segbytes, cudaMemcpyHostToDevice, st));
        }
    }
    // ---- STRATA_Q36_SPARSE=1 (opt-in, with KV_RAM): sparse decode attention past the window. Per decode step and
    // attention layer: the window's cells and the most recent STRATA_Q36_SP_RECENT (4096) cells exactly, plus the
    // fraction STRATA_Q36_SP_FRAC (0.5) of the pages in between with the highest estimated attention mass (k_sp_score
    // from per-page K statistics), gathered from pinned memory into a compact cache. Prompts stay dense.
    // ---- STRATA_Q36_KVR6=1 (opt-in, with KV_RAM and a q8_0 cache): KVarN-6 records for the far cells. Tiles of 128
    // cells below r6_sealed (and past the window) hold records in place of their q8 values (k_r6_seal); everything that
    // reads far cells decodes them (the gather into the staging block, the sparse gathers). Sealed at the start of a
    // decode step and after a prompt, up to 4 cells below the position (speculative drafts never reach a record).
    bool r6_on = false;
    int r6_sealed = 0;                     // cells below it (from the window's end) are records, in whole tiles
    uint8_t* r6_tmp = nullptr;
    static constexpr int kR6Batch = 64;    // tiles a seal / unseal launch
    int8_t* const* ktab_of(size_t li) const { return d_kvtab + (li * 2) * (size_t) kvr_nseg; }
    int8_t* const* vtab_of(size_t li) const { return d_kvtab + (li * 2 + 1) * (size_t) kvr_nseg; }
    /// the tiles below `limit` (cells) sealed, every attention state
    void r6_seal_upto(int64_t limit) {
        if (!r6_on) return;
        if (sp_on) limit = std::min<int64_t>(limit, (int64_t) sp_built_min * kSpPage);   // (the page statistics read q8)
        const int t_new = (int) (limit / kR6Tile);
        int t = r6_sealed / kR6Tile;
        const int HKV = (int) m->g.n_head_kv;
        for (; t < t_new; t += kR6Batch) {
            const int n = std::min(kR6Batch, t_new - t);
            for (size_t li = 0; li < sess[0].kc.size(); ++li) {
                if (!sess[0].kc[li]) continue;
                k_r6_seal<<<dim3(n * HKV, 2, 2), 256, 0, st>>>(ktab_of(li), vtab_of(li), t, HKV, kv_qb(), r6_tmp);
                k_r6_place<<<n * HKV * 2, 256, 0, st>>>(ktab_of(li), vtab_of(li), t, HKV, r6_tmp);
            }
        }
        if (t_new * kR6Tile > r6_sealed) r6_sealed = t_new * kR6Tile;
    }
    /// the position went back to p (a reused or new prompt): the tile it falls in decoded back to q8 (its cells below p
    /// stay readable), the boundary moved down; the tiles above are rewritten cell by cell before anything reads them
    void r6_rewind(int64_t p) {
        if (!r6_on || p >= r6_sealed) return;
        const int W = kvr_nwin * KvRam::kSeg;
        const int t = (int) (std::max<int64_t>(p, W) / kR6Tile);
        const int HKV = (int) m->g.n_head_kv;
        if (p % kR6Tile && (int64_t) t * kR6Tile >= W)
            for (size_t li = 0; li < sess[0].kc.size(); ++li) {
                if (!sess[0].kc[li]) continue;
                k_r6_unseal<<<HKV * 2, 256, 0, st>>>(ktab_of(li), vtab_of(li), t, HKV, r6_tmp);
                k_r6_unplace<<<HKV * 2, 256, 0, st>>>(ktab_of(li), vtab_of(li), t, HKV, r6_tmp);
            }
        r6_sealed = std::max(W, t * kR6Tile);
    }
    /// after a prompt: the page statistics, then the tiles the prompt passed sealed (KVarN-6)
    void r6_after_prompt() {
        if (!r6_on) return;
        sp_build(pos);
        r6_seal_upto(pos - 4);
    }
    bool sp_on = false, sp_pf = false;
    float sp_frac = 0.5f, sp_pf_frac = 0.5f;
    int sp_recent = 4096, sp_maxsel = 0, sp_cap = 0;
    std::vector<int> sp_built;   // per attention state: the pages below it have statistics
    std::vector<__half*> sp_stats_h;   // [state][segment] page statistics (device), host segments only
    __half** d_sp_stab = nullptr;
    float* sp_score = nullptr;
    float* sp_lm = nullptr;              // per page and row-head log-mass (the tail estimate)
    unsigned char* sp_mark = nullptr;    // the selected pages (the tail estimate)
    int* sp_sel = nullptr;
    int8_t *sp_ck = nullptr, *sp_cv = nullptr;
    struct SpPlan { int pb = 0, n_cand = 0, S = 0, rp = 0, nr = 0, bias = 0; };
    /// the sparse layout for rows that see the cells [0, p_end): false = dense
    bool sp_plan(int64_t p_end, SpPlan& o) const {
        if (!sp_on) return false;
        const int64_t win_cells = (int64_t) kvr_nwin * KvRam::kSeg;
        const int64_t rs_ = std::max<int64_t>(win_cells, (p_end - sp_recent) / kSpPage * kSpPage);
        o.pb = (int) (win_cells / kSpPage);
        o.rp = (int) (rs_ / kSpPage);
        o.n_cand = o.rp - o.pb;
        if (o.n_cand * kSpPage < 8192 || o.rp > sp_built_min) return false;   // too few far cells, or stats missing
        o.S = std::max(1, std::min(sp_maxsel, (int) std::ceil(sp_frac * o.n_cand)));
        o.nr = (int) ((p_end - rs_ + kSpPage - 1) / kSpPage);
        if ((int64_t) (o.S + o.nr) * kSpPage > sp_cap) return false;
        o.bias = (int) ((int64_t) o.S * kSpPage - rs_);
        return true;
    }
    int sp_built_min = 0;   // the least of sp_built (the decode plan needs every state's)
    /// the page statistics of state li's complete pages below the cell `upto` (layer-major prompts write one state's
    /// cells ahead of the others', so each state keeps its own progress)
    void sp_build_state(size_t li, int64_t upto) {
        const int up = (int) (upto / kSpPage), wp = kvr_nwin * kSpPagesSeg;
        int& b = sp_built[li];
        if (up < b) b = std::max(wp, up);   // the position went back (a reused prompt): rebuild from there
        if (up <= b) return;
        k_sp_stats<<<dim3(up - b, (unsigned) m->g.n_head_kv), 256, 0, st>>>(kvtab(li), d_sp_stab + li * (size_t) kvr_nseg, b,
                                                                          (int) m->g.n_head_kv, kv_qb());
        b = up;
    }
    /// every state's statistics below `upto` (a decode step: all states hold the cells below its first position)
    void sp_build(int64_t upto) {
        if (!sp_on) return;
        int mn = INT32_MAX;
        for (size_t li = 0; li < sess[0].kc.size(); ++li)
            if (sess[0].kc[li]) { sp_build_state(li, upto); mn = std::min(mn, sp_built[li]); }
        sp_built_min = mn;
    }
    /// the cells a session's window holds (per K or V of an attention state)
    size_t kv_cells() const { return kvr_on ? (size_t) std::min(ctx, kv_ram().win) : (size_t) ctx; }
    KvTab kvtab(size_t li) const {
        if (!kvr_on) return KvTab();
        KvTab t;
        t.k = d_kvtab + (li * 2) * (size_t) kvr_nseg;
        t.v = d_kvtab + (li * 2 + 1) * (size_t) kvr_nseg;
        t.shift = KvRam::kShift;
        return t;
    }
    void kvr_init() {
        const auto& g = m->g;
        const size_t ns = sess[0].kc.size();
        kvr_nseg = ctx / KvRam::kSeg;
        kvr_nwin = (int) (kv_cells() / KvRam::kSeg);
        kvr_segbytes = kv_bytes((size_t) g.n_head_kv * KvRam::kSeg * g.head_dim);
        kvr_tab_h.assign(ns * 2 * (size_t) kvr_nseg, nullptr);
        for (size_t li = 0; li < ns; ++li) {
            if (!sess[0].kc[li]) continue;
            for (int s = 0; s < kvr_nwin; ++s) {
                kvr_tab_h[(li * 2) * kvr_nseg + s] = (int8_t*) sess[0].kc[li] + (size_t) s * kvr_segbytes;
                kvr_tab_h[(li * 2 + 1) * kvr_nseg + s] = (int8_t*) sess[0].vc[li] + (size_t) s * kvr_segbytes;
            }
        }
        kvr_upto = kvr_nwin;
        kvr_hseg.assign(kvr_tab_h.size(), nullptr);
        CK(cudaMalloc(&d_kvtab, kvr_tab_h.size() * sizeof(int8_t*)));
        CK(cudaMemcpy(d_kvtab, kvr_tab_h.data(), kvr_tab_h.size() * sizeof(int8_t*), cudaMemcpyHostToDevice));
        if (kvr_nseg > kvr_nwin) {   // the staging block (2 x kvr_nwin segments) and its table
            CK(cudaMalloc(&kvr_stage, 2 * (size_t) kvr_nwin * kvr_segbytes));
            std::vector<int8_t*> t(2 * (size_t) kvr_nwin);
            for (size_t i = 0; i < t.size(); ++i) t[i] = kvr_stage + i * kvr_segbytes;
            CK(cudaMalloc(&d_stab, t.size() * sizeof(int8_t*)));
            CK(cudaMemcpy(d_stab, t.data(), t.size() * sizeof(int8_t*), cudaMemcpyHostToDevice));
        }
        if (const char* v = std::getenv("STRATA_Q36_SPARSE"); v && v[0] == '1' && kvr_nseg > kvr_nwin) {
            if (const char* f = std::getenv("STRATA_Q36_SP_FRAC")) sp_frac = std::max(0.05f, std::min(1.0f, (float) std::atof(f)));
            if (const char* r = std::getenv("STRATA_Q36_SP_RECENT")) sp_recent = std::max(kSpPage, std::atoi(r) / kSpPage * kSpPage);
            const int maxp = (kvr_nseg - kvr_nwin) * kSpPagesSeg;
            sp_maxsel = (int) std::ceil(sp_frac * maxp) + 1;
            sp_cap = (sp_maxsel + sp_recent / kSpPage + 2) * kSpPage;
            sp_ck = (int8_t*) kv_alloc((size_t) g.n_head_kv * sp_cap * g.head_dim);
            sp_cv = (int8_t*) kv_alloc((size_t) g.n_head_kv * sp_cap * g.head_dim);
            sp_score = dalloc((size_t) g.n_head_kv * maxp);
            if (const char* tv = std::getenv("STRATA_Q36_SP_TAIL"); !(tv && tv[0] == '0')) {   // the tail estimate (default on)
                sp_lm = dalloc((size_t) g.n_head_kv * maxp * kGemmT * (g.n_head / g.n_head_kv));
                sp_mark = dalloc_t<unsigned char>((size_t) g.n_head_kv * maxp);
            }
            sp_sel = dalloc_t<int>((size_t) g.n_head_kv * sp_maxsel);
            sp_stats_h.assign(ns * (size_t) kvr_nseg, nullptr);
            CK(cudaMalloc(&d_sp_stab, sp_stats_h.size() * sizeof(__half*)));
            CK(cudaMemset(d_sp_stab, 0, sp_stats_h.size() * sizeof(__half*)));
            sp_built.assign(ns, kvr_nwin * kSpPagesSeg);   // (KVarN-6 below reads sp_built_min)
            sp_built_min = kvr_nwin * kSpPagesSeg;
            sp_on = true;
            if (const char* pv = std::getenv("STRATA_Q36_SP_PREFILL"); pv && pv[0] == '1') {
                sp_pf = true;
                if (const char* f = std::getenv("STRATA_Q36_SP_PF_FRAC")) sp_pf_frac = std::max(0.05f, std::min(1.0f, (float) std::atof(f)));
                std::fprintf(stderr, "slenderengine: STRATA_Q36_SP_PREFILL=1: prompt chunks past the window read the 4096 cells "
                             "before them and %.0f%% of the other far pages (up to the FP16 block)\n", sp_pf_frac * 100.0);
            }
            std::fprintf(stderr, "slenderengine: STRATA_Q36_SPARSE=1: decode past the window reads the recent %d cells and %.0f%% of the "
                         "other far pages (by estimated attention mass); compact cache %.0f MiB\n", sp_recent, sp_frac * 100.0,
                         (double) kv_bytes((size_t) g.n_head_kv * sp_cap * g.head_dim) * 2 / (1 << 20));
        }
        if (const char* rv = std::getenv("STRATA_Q36_KVR6"); rv && rv[0] == '1' && kvr_nseg > kvr_nwin) {
            if (kv_qb() != 32) {
                std::fprintf(stderr, "slenderengine: STRATA_Q36_KVR6=1 needs STRATA_Q36_KV=q8_0\n");
                std::exit(1);
            }
            r6_on = true;
            r6_sealed = kvr_nwin * KvRam::kSeg;
            CK(cudaMalloc(&r6_tmp, (size_t) kR6Batch * g.n_head_kv * 2 * std::max(kR6Bytes, kR6Tile * (256 + 16))));
            std::fprintf(stderr, "slenderengine: STRATA_Q36_KVR6=1: far cells sealed into KVarN-6 records (208 of 272 bytes a "
                         "cell) as the context passes them\n");
        }
        size_t n_attn = 0;
        for (size_t li = 0; li < ns; ++li) n_attn += sess[0].kc[li] ? 1 : 0;
        std::fprintf(stderr, "slenderengine: STRATA_Q36_KV_RAM=1: %d of %d cells in VRAM (%.2f GiB), the rest in pinned RAM as "
                     "the context reaches it (%.2f GiB at the full context)\n", kvr_nwin * KvRam::kSeg, ctx,
                     (double) kvr_nwin * kvr_segbytes * 2 * n_attn / (1 << 30),
                     (double) (kvr_nseg - kvr_nwin) * kvr_segbytes * 2 * n_attn / (1 << 30));
    }
    /// cells [0, end) with memory: the host segments up to end allocated (pinned, mapped), the table updated
    /// R7, STRATA_Q36_KV_GROW=1 (with KV_RAM): the window grows into slot VRAM as the context reaches past it: segment s of
    /// every attention layer takes kv_grow_k adjacent main slots at the top of a donor layer's slot array (round robin over the
    /// hybrid layers, their experts evicted, the slots out of rebalance for good), so no cell is ever read from RAM while
    /// each layer keeps STRATA_Q36_KV_GROW_MIN (8) main slots; past that the host segments as before.
    static bool kv_grow_env() {
        static const bool on = [] { const char* v = std::getenv("STRATA_Q36_KV_GROW"); return v && v[0] == '1'; }();
        return on;
    }
    size_t kv_grow_rr = 0;
    int kv_grow_n = 0;   // segments promoted
    bool kv_promote(int sg) {
        static const int min_main = [] { const char* v = std::getenv("STRATA_Q36_KV_GROW_MIN"); return v ? std::max(1, std::atoi(v)) : 8; }();
        const size_t ns = sess[0].kc.size();
        const size_t vb = (kvr_segbytes + 255) / 256 * 256;   // K at the base, V 256-B aligned after it
        std::vector<size_t> attn;
        for (size_t li = 0; li < ns; ++li)
            if (sess[0].kc[li]) attn.push_back(li);
        // donors: the next attention-count hybrid layers round robin that keep min_main main slots after giving k
        std::vector<size_t> donors;
        for (size_t tries = 0; tries < hy.size() && donors.size() < attn.size(); ++tries) {
            const size_t d = kv_grow_rr++ % hy.size();
            const Layer& D = layer_at((int) d);
            if (!D.blobs || D.stride == 0) continue;
            const int k = (int) ((2 * vb + D.stride - 1) / D.stride);
            if (hy[d].n_main - k < min_main) continue;
            donors.push_back(d);
        }
        if (donors.size() < attn.size()) return false;
        ra_finish();
        CK(cudaStreamSynchronize(st));
        for (size_t a = 0; a < attn.size(); ++a) {
            const size_t d = donors[a];
            const Layer& D = layer_at((int) d);
            Hy& H = hy[d];
            const int k = (int) ((2 * vb + D.stride - 1) / D.stride);
            const int top = H.n_main - k;   // slot ids [top, n_main): the main ids are 0 .. n_main - 1, first in H.slots
            std::vector<std::pair<const uint8_t*, size_t>> pf;   // V-TRIM: the evicted experts read ahead for the CPU pool
            for (int id = top; id < H.n_main; ++id) {
                const int y = H.exp_in_slot[(size_t) id];
                if (y >= 0) {
                    H.slot_of[(size_t) y] = -1;
                    if (trim_mode == 1) pf.push_back({D.hblobs + (size_t) y * D.stride, D.L.bytes});
                    const int tk = tier_slot_for(d, y);   // V-TIER: its copy to the tier by DMA, before the slot is cleared
                    if (tk >= 0) {
                        CK(cudaMemcpyAsync(H.tier + (size_t) tk * D.stride, D.blobs + (size_t) id * D.stride, D.L.bytes,
                                           cudaMemcpyDeviceToHost, st));
                        H.tier_of[(size_t) y] = tk;
                        H.tier_exp[(size_t) tk] = y;
                        ++tier_dma;
                    }
                }
                H.exp_in_slot[(size_t) id] = -1;
            }
            if (tier_on) CK(cudaStreamSynchronize(st));
            trim_prefetch(pf);
            H.slots.erase(H.slots.begin() + top, H.slots.begin() + H.n_main);
            H.n_main = top;
            CK(cudaMemcpy(H.slot_of_d, H.slot_of.data(), (size_t) m->g.n_expert * 4, cudaMemcpyHostToDevice));
            uint8_t* base = D.blobs + (size_t) top * D.stride;
            CK(cudaMemset(base, 0, 2 * vb));
            const size_t li = attn[a];
            kvr_tab_h[(li * 2) * kvr_nseg + sg] = (int8_t*) base;
            kvr_tab_h[(li * 2 + 1) * kvr_nseg + sg] = (int8_t*) (base + vb);
        }
        ++kv_grow_n;
        return true;
    }
    void kvr_ensure(int64_t end) {
        if (!kvr_on) return;
        const int need = (int) std::min<int64_t>(kvr_nseg, (end + KvRam::kSeg - 1) / KvRam::kSeg);
        if (need <= kvr_upto) return;
        const size_t ns = sess[0].kc.size();
        CK(cudaStreamSynchronize(st));   // (the table is read by queued kernels)
        if (kv_grow_env()) {   // R7: the window grows (contiguous: a segment past a host one stays on the host)
            while (kvr_upto < need && kvr_upto == kvr_nwin && kv_promote(kvr_upto)) {
                ++kvr_nwin;
                ++kvr_upto;
            }
            if (kvr_upto >= need) {
                CK(cudaMemcpy(d_kvtab, kvr_tab_h.data(), kvr_tab_h.size() * sizeof(int8_t*), cudaMemcpyHostToDevice));
                return;
            }
        }
        for (int s = kvr_upto; s < need; ++s)
            for (size_t li = 0; li < ns; ++li) {
                if (!sess[0].kc[li]) continue;
                for (int kv = 0; kv < 2; ++kv) {
                    void* hp = nullptr;
                    void* dp = nullptr;
                    if (cudaHostAlloc(&hp, kvr_segbytes, cudaHostAllocMapped) != cudaSuccess ||
                        cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess) {
                        std::fprintf(stderr, "slenderengine: STRATA_Q36_KV_RAM: no pinned host memory for cells %d+ (%.0f MiB)\n",
                                     s * KvRam::kSeg, (double) kvr_segbytes / (1 << 20));
                        std::exit(1);
                    }
                    std::memset(hp, 0, kvr_segbytes);
                    kvr_host.push_back(hp);
                    kvr_tab_h[(li * 2 + kv) * kvr_nseg + s] = (int8_t*) dp;
                    kvr_hseg[(li * 2 + kv) * kvr_nseg + s] = (int8_t*) hp;
                }
                if (sp_on && !sp_stats_h[li * kvr_nseg + s])   // the segment's page statistics (VRAM)
                    sp_stats_h[li * kvr_nseg + s] =
                        dalloc_t<__half>((size_t) kSpPagesSeg * m->g.n_head_kv * kSpStat);
            }
        kvr_upto = need;
        CK(cudaMemcpy(d_kvtab, kvr_tab_h.data(), kvr_tab_h.size() * sizeof(int8_t*), cudaMemcpyHostToDevice));
        if (sp_on) CK(cudaMemcpy(d_sp_stab, sp_stats_h.data(), sp_stats_h.size() * sizeof(__half*), cudaMemcpyHostToDevice));
    }

    /// A layer's K (or V) cache in values: Qwen's every attention layer n_head_kv x cells x head_dim; Gemma's its own
    /// heads and width, a sliding layer a ring of the window's cells (MM2b-2)
    size_t kv_layer_vals(const Layer& L) const {
        const auto& g = m->g;
        if (L.mix == Mix::GemmaSWA) return (size_t) L.n_kv * std::min(kv_cells(), (size_t) m->window) * (size_t) L.hd;
        if (L.mix == Mix::GemmaGlobal) return (size_t) L.n_kv * kv_cells() * (size_t) L.hd;
        return (size_t) g.n_head_kv * kv_cells() * g.head_dim;
    }
    void alloc_session(Sess& ss) const {
        const auto& g = m->g;
        const size_t C = (size_t) g.ssm_conv_channels;
        for (const Layer& L : m->layers) {
            if (L.attn) {
                ss.conv.push_back(nullptr);
                ss.S.push_back(nullptr);
                ss.kc.push_back(kv_alloc(kv_layer_vals(L)));
                ss.vc.push_back(kv_alloc(kv_layer_vals(L)));
            } else {
                ss.conv.push_back(dalloc(C * (g.ssm_d_conv - 1)));
                ss.S.push_back(dalloc((size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size));
                ss.kc.push_back(nullptr);
                ss.vc.push_back(nullptr);
            }
        }
        if (m->has_mtp) {   // the MTP block's own K / V (an attention layer at index n_layers)
            ss.conv.push_back(nullptr);
            ss.S.push_back(nullptr);
            ss.kc.push_back(kv_alloc((size_t) g.n_head_kv * kv_cells() * g.head_dim));
            ss.vc.push_back(kv_alloc((size_t) g.n_head_kv * kv_cells() * g.head_dim));
        }
        ss.hlast = dalloc((size_t) g.n_embd);
    }

    /// The current session: `i`'s state, cache and position become the engine's (conv / S / kc / vc / pos / hlast).
    void select(int i) {
        if (i == cur) return;
        sess[(size_t) cur].pos = pos;
        cur = i;
        load_cur();
    }
    void load_cur() {
        Sess& ss = sess[(size_t) cur];
        conv = ss.conv; S = ss.S; kc = ss.kc; vc = ss.vc;
        hlast = ss.hlast;
        pos = ss.pos;
        ss.used = ++use_clock;
        set_delta(ss.rdelta);
    }
    /// The rotary offset the decode graphs read (a device scalar), for the current session.
    void set_delta(int32_t d) {
        sess[(size_t) cur].rdelta = d;
        if (!d_delta) return;
        hpin[60] = d;
        CK(cudaMemcpyAsync(d_delta, hpin + 60, 4, cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));   // (the pinned word is reused)
    }

    // ---- the chunk-sized buffers (see init): two sets when the prompt chunk is above kSmallT rows
    static constexpr int kSmallT = 128;
    struct BufSet {
        float *qkv = nullptr, *hc = nullptr, *z = nullptr, *gdn_y = nullptr, *qg = nullptr, *q = nullptr, *gate = nullptr,
              *att = nullptr, *eparts = nullptr, *mq_gu = nullptr, *mq_h = nullptr;
        float* base = nullptr;
        size_t floats = 0;
    };
    BufSet small_set, big_set;
    /// ROWS-SPLIT: part i > 0's own buffers (kVerify rows; the row-indexed others are used at its first row)
    struct PartBufs {
        BufSet set;
        float *logits = nullptr, *ewts = nullptr, *sy = nullptr, *sgate = nullptr;
        int32_t* ids = nullptr;
        void *q8 = nullptr, *xq = nullptr, *escr = nullptr;
        unsigned long long* grp_ptr = nullptr;
        int32_t *grp_start = nullptr, *n_groups = nullptr, *ent_dst = nullptr, *ent_tok = nullptr;
        cudaStream_t st = nullptr;
        cudaEvent_t ev = nullptr;   // the join
    } pb[kParts];
    bool split_bufs = false, big_on = false;
    size_t big_T = 0;
    static size_t al64(size_t n) { return (n + 63) & ~(size_t) 63; }   // 256-byte steps
    size_t mix_floats(size_t T) const {
        const auto& g = m->g;
        const size_t C = (size_t) g.ssm_conv_channels, Kp = (size_t) m->top_k, FF = (size_t) g.n_ff;
        return std::max({al64(T * C) * 2 + al64(T * g.ssm_value_dim) * 2,
                         al64(T * 2 * g.n_head * g.head_dim) + 3 * al64(T * g.n_head * g.head_dim),
                         al64(T * Kp * 2 * FF) + al64(T * Kp * FF)});
    }
    size_t set_floats(size_t T) const { return mix_floats(T) + al64(T * (size_t) m->top_k * m->g.n_embd); }
    void alloc_set(BufSet& b, size_t T, float* base) {
        const auto& g = m->g;
        const size_t C = (size_t) g.ssm_conv_channels, Kp = (size_t) m->top_k, FF = (size_t) g.n_ff;
        b.base = base;
        b.floats = set_floats(T);
        float* p = base;
        b.qkv = p; p += al64(T * C); b.hc = p; p += al64(T * C); b.z = p; p += al64(T * g.ssm_value_dim); b.gdn_y = p;
        p = base;
        b.qg = p; p += al64(T * 2 * g.n_head * g.head_dim); b.q = p; p += al64(T * g.n_head * g.head_dim);
        b.gate = p; p += al64(T * g.n_head * g.head_dim); b.att = p;
        b.mq_gu = base; b.mq_h = base + al64(T * Kp * 2 * FF);
        b.eparts = base + mix_floats(T);
    }
    void use_set(const BufSet& b) {
        qkv = b.qkv; hc = b.hc; z = b.z; gdn_y = b.gdn_y; qg = b.qg; q = b.q; gate = b.gate; att = b.att;
        eparts = b.eparts; mq_gu = b.mq_gu; mq_h = b.mq_h;
    }
    /// the chunk-sized set (allocated by place_experts after the slots, so that it can hold extra slots)
    void alloc_big() {
        if (!split_bufs || big_set.base) return;
        size_t f0 = 0, f1 = 0, tot = 0;
        CK(cudaMemGetInfo(&f0, &tot));
        alloc_set(big_set, big_T, dalloc(set_floats(big_T)));
        CK(cudaMemGetInfo(&f1, &tot));
        std::fprintf(stderr, "slenderengine: prompt-chunk buffers %.2f GiB (VRAM free %.2f -> %.2f GiB)\n",
                     (double) set_floats(big_T) * 4 / (1 << 30), (double) f0 / (1 << 30), (double) f1 / (1 << 30));
    }
    /// before a batch of T rows: the chunk-sized set above kSmallT rows (its extra slots given up first), else the small one
    void ensure_set(int T) {
        if (!split_bufs) return;
        const bool want_big = T > kSmallT;
        if (want_big) {
            drop_xslots();   // every time: a rebalance since the last big batch may have refilled them
            if (!big_on) use_set(big_set);
        } else if (big_on) {
            use_set(small_set);   // no sync: the sets do not overlap (and this can run inside a graph capture)
        }
        big_on = want_big;
    }
    void init(const Model& model, int ctx_, int tmax_, int n_sessions = 1, bool vision_ = false) {
        m = &model;
        ctx = ctx_;
        n_sess = std::max(1, std::min(n_sessions, kVerify));
        vision = vision_;
        tmax = std::max(tmax_, kVerify);
        kvr_on = kv_ram().on;
        if (kvr_on) {
            if (!kvq8()) {
                std::fprintf(stderr, "slenderengine: STRATA_Q36_KV_RAM=1 needs an 8-bit cache: STRATA_Q36_KV=q8_0 or int8\n");
                std::exit(1);
            }
            if (n_sess > 1) {
                std::fprintf(stderr, "slenderengine: STRATA_Q36_KV_RAM=1 runs one session (no --batch / \"parallel\")\n");
                std::exit(1);
            }
            ctx = (ctx + KvRam::kSeg - 1) / KvRam::kSeg * KvRam::kSeg;   // whole segments
        }
        const auto& g = m->g;
        const size_t T = (size_t) tmax, N = (size_t) g.n_embd, Kp = (size_t) m->top_k, FF = (size_t) g.n_ff;
        const size_t C = (size_t) g.ssm_conv_channels;
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        x = dalloc(T * N); h = dalloc(T * N); y = dalloc(T * N); hmain = dalloc(T * N);
        // the mixer's buffers share one region: a layer is a delta-net layer (qkv, hc, z, gdn_y) or an attention layer
        // (qg, q, gate, att), each set dead after its output projection into y, and the prompt's MMQ expert buffers
        // (mq_gu, mq_h) live only while the routed experts run, after both (bit-identical outputs; ~0.5 GiB less at a
        // 4096-row chunk). With a prompt chunk above kSmallT rows (STRATA_Q36_SPLIT_BUFS, default 1) there are two such
        // sets: a small one (kSmallT rows) for decode, verify windows and short prompts, and the chunk-sized one, only
        // for bigger batches; place_experts allocates the latter after the slots, so between prompts it holds extra
        // decode slots like the staging buffers (use_set / ensure_set switch, drop_xslots first).
        {
            const char* sv = std::getenv("STRATA_Q36_SPLIT_BUFS");
            split_bufs = !(sv && sv[0] == '0') && T > (size_t) kSmallT;
            big_T = T;
            const size_t sT = split_bufs ? (size_t) kSmallT : T;
            alloc_set(small_set, sT, dalloc(set_floats(sT)));
            use_set(small_set);
            if (!split_bufs) big_set = small_set;
            // the chunk-sized set right away, before the slots: allocated after them (to hold extra slots between prompts)
            // it ran every prompt kernel ~2.4x slower on Windows (pp4096 298 vs 972 tok/s, RX 6600): the late
            // allocation near the budget is likely placed in system memory. STRATA_Q36_BIG_LATE=1 keeps the late one.
            else if (!std::getenv("STRATA_Q36_BIG_LATE")) alloc_big();
        }
        alpha = dalloc(T * g.ssm_v_heads); beta = dalloc(T * g.ssm_v_heads);
        kx = dalloc(T * g.n_head_kv * g.head_dim); vx = dalloc(T * g.n_head_kv * g.head_dim);
        logits_r = dalloc(T * (g.n_expert + 1));
        moe_out = dalloc(T * N);
        sg = dalloc(T * g.n_ff_shexp); su = dalloc(T * g.n_ff_shexp); shh = dalloc(T * g.n_ff_shexp); sy = dalloc(T * N);
        sgate = dalloc(T); ewts = dalloc(T * Kp); logits = dalloc((size_t) kVerify * g.n_vocab);
        const int max_in = (int) std::max<int64_t>({2 * g.n_embd, g.ssm_value_dim, g.n_head * g.head_dim, g.n_ff_shexp});
        CK(cudaMalloc(&q8, K::native_q8_1_bytes(max_in, 1) * T));
        CK(cudaMalloc(&xq, K::native_q8_1_bytes((int) N, 1) * T));
        x16 = dalloc_t<__half>(T * (size_t) max_in);
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(blas, st) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "slenderengine: cuBLAS handle failed\n");
            std::exit(1);
        }
        if (model.arch == Model::Arch::Gemma4 && std::getenv("STRATA_Q36_ATT_MFLOATS") == nullptr)
            kAttScoreFloats = (size_t) 16 << 20;   // MM2b-2: 64 MB (+ 32 MB FP16) on the 12 GB card
        att_s = dalloc(kAttScoreFloats);
        sk_part = dalloc((size_t) kSplitK * T * (g.n_expert + 1));
        att_p16 = dalloc_t<__half>(kAttScoreFloats);
        if (fa2q8_on()) {   // STRATA_Q36_FA2_Q8: the prompt attention reads the 8-bit cache itself
            std::fprintf(stderr, "slenderengine: STRATA_Q36_FA2_Q8=1: no FP16 copy of the cache (%.2f GiB left to the experts)\n",
                         2.0 * (double) g.n_head_kv * (double) ctx * (double) g.head_dim * 2.0 / (1 << 30));
        } else if (!kv16()) {   // the f32 / 8-bit cache's FP16 copy for the prompt GEMMs (an f16 cache is read in place)
            size_t cells = kvr_on ? (size_t) std::min(ctx, kv_ram().win) : (size_t) ctx;   // KV_RAM: one block
            if (fa2seg() > 0) {   // R5: one segment (KV_RAM: the window's room, for the blocked path)
                cells = kvr_on ? std::max(cells, (size_t) std::min(ctx, fa2seg())) : (size_t) std::min(ctx, fa2seg());
                fa2_sml = dalloc(T * g.n_head * 2);
                std::fprintf(stderr, "slenderengine: STRATA_Q36_FA2_SEG=%d: the prompt attention in segments (FP16 copy %.2f GiB instead of %.2f)\n",
                             fa2seg(), 4.0 * (double) g.n_head_kv * (double) cells * (double) g.head_dim / (1 << 30),
                             4.0 * (double) g.n_head_kv * (double) ctx * (double) g.head_dim / (1 << 30));
            }
            size_t vals16 = (size_t) g.n_head_kv * cells * g.head_dim;
            if (model.arch == Model::Arch::Gemma4) {   // MM2b-2: the biggest layer's cache (MM2b-5 sizes the prompt path)
                vals16 = 0;
                for (const Layer& L : m->layers) vals16 = std::max(vals16, kv_layer_vals(L));
            }
            k16 = dalloc_t<__half>(vals16);
            v16 = dalloc_t<__half>(vals16);
        }
        q16 = dalloc_t<__half>(T * g.n_head * g.head_dim);
        if (att16_on()) ensure_o16(T * g.n_head * g.head_dim);   // (allocated before the slots)
        if (const char* lv = std::getenv("STRATA_Q36_LM"); lv && lv[0] == '1') {   // layer-major prompts (forward_lm)
            if (const char* c = std::getenv("STRATA_Q36_LM_CHUNKS")) lm_chunks = std::max(2, std::min(32, std::atoi(c)));
            lm_on = true;
            if (const char* tv = std::getenv("STRATA_Q36_LM_TAIL"); tv && tv[0] == '1') lm_tail = true;
            const size_t cap = (size_t) lm_chunks + (lm_tail ? 1 : 0);
            lm_X = dalloc(cap * T * N);
            lm_H = dalloc(cap * T * N);
            lm_tok = dalloc_t<int32_t>(cap * T);
            lm_pos = dalloc_t<int32_t>(cap);
            std::fprintf(stderr, "slenderengine: STRATA_Q36_LM=1: prompts layer-major in super-chunks of %d x %zu tokens "
                         "(%.2f GiB of VRAM)\n", lm_chunks, T, (double) lm_chunks * T * N * 8 / (1 << 30));
        }
        // (Gemma 4: the prompt experts on the native grouped kernels until MM2b-5 gives MMQ the GeGLU)
        use_mmq = MMQ::built() && std::getenv("STRATA_Q36_NO_MMQ") == nullptr && model.arch != Model::Arch::Gemma4;
        auto mmq_ok = [&](const Layer& L) {
            return MMQ::supported(L.L.gu_type) && MMQ::supported(L.L.d_type) && MMQ::fits(L.L.gu_type, 2 * g.n_ff) &&
                   MMQ::fits(L.L.d_type, g.n_embd);
        };
        for (const Layer& L : m->layers) use_mmq = use_mmq && mmq_ok(L);
        if (m->has_mtp) use_mmq = use_mmq && mmq_ok(m->mtp);
        if (use_mmq) {
            const int64_t ne = (int64_t) T * Kp;
            mctx = std::make_unique<MMQ::Context>();
            rcnt = dalloc_t<int32_t>((size_t) g.n_expert);
            rcur = dalloc_t<int32_t>((size_t) g.n_expert);
            rbounds = dalloc_t<int32_t>((size_t) g.n_expert + 1);
            rmax = dalloc_t<int32_t>(1);
            ident = dalloc_t<int32_t>((size_t) ne);
            rinv = dalloc_t<int32_t>((size_t) ne);
            CK(cudaDeviceSynchronize());   // ident's cudaMemset (legacy stream) before the iota on the non-blocking stream
            MMQ::iota(ident, ne, st);
            CK(cudaMalloc(&mq_x, MMQ::q8_bytes(ne, g.n_embd)));
            CK(cudaMalloc(&mq_hq, MMQ::q8_bytes(ne, g.n_ff)));
            // mq_gu / mq_h: in the buffer sets (alloc_set)
        }
        std::fprintf(stderr, "slenderengine: prompt experts on %s\n", use_mmq ? "MMQ (int8)" : "the native grouped kernels");
        {
            std::string gerr;
            int64_t big = 0;
            auto take = [&](const Layer& L) {
                for (const Mat* w : {&L.qkv, &L.zg, &L.ssm_out, &L.wq, &L.wk, &L.wv, &L.wo, &L.sh_gate, &L.sh_up, &L.sh_down})
                    big = std::max<int64_t>(big, (int64_t) w->n_in * w->n_out);
            };
            for (const Layer& L : m->layers) take(L);
            if (m->has_mtp) {
                take(m->mtp);
                big = std::max<int64_t>(big, (int64_t) m->eh_proj.n_in * m->eh_proj.n_out);
            }
            if (!gemm.init(st, big, gerr)) {
                std::fprintf(stderr, "slenderengine: prompt GEMM: %s\n", gerr.c_str());
                std::exit(1);
            }
        }
        CK(cudaMalloc(&escr, K::native_expert_scratch_bytes((int64_t) (T * Kp), (int64_t) FF)));
        ids = dalloc_t<int32_t>(T * Kp);
        grp_ptr = dalloc_t<unsigned long long>(std::min<size_t>(T * Kp, (size_t) g.n_expert) + 1);
        grp_start = dalloc_t<int32_t>(std::min<size_t>(T * Kp, (size_t) g.n_expert) + 1);
        n_groups = dalloc_t<int32_t>(1);
        ent_dst = dalloc_t<int32_t>(T * Kp);
        ent_tok = dalloc_t<int32_t>(T * Kp);
        tok = dalloc_t<int32_t>(T);
        pos0 = dalloc_t<int32_t>(1);
        pick = dalloc_t<int32_t>(kVerify);
        amv = dalloc((size_t) kArgBlocks * kVerify);
        ami = dalloc_t<int32_t>((size_t) kArgBlocks * kVerify);
        CK(cudaHostAlloc((void**) &hpin, 64 * sizeof(int32_t), cudaHostAllocDefault));
        n_chunk = (ctx + kChunkCells - 1) / kChunkCells;
        att_rows = (int) (g.n_head * std::min<int64_t>((int64_t) T, 64));   // 64 query tokens per attention batch
        // KV_RAM: the split-K path runs only batches of <= kGemmT rows (decode, verify) - their partials at a long
        // context would be ~1 GiB with 64 query tokens
        if (kvr_on) att_rows = (int) (g.n_head * std::min<int64_t>((int64_t) T, kGemmT));
        // MM2b-2 Gemma 4: decode / verify batches only (its prompt attention is MM2b-5's)
        if (model.arch == Model::Arch::Gemma4) att_rows = (int) (g.n_head * kVerify);
        pacc = dalloc((size_t) att_rows * n_chunk * g.head_dim);
        pm = dalloc((size_t) att_rows * n_chunk);
        pl = dalloc((size_t) att_rows * n_chunk);
        for (const Layer& L : m->layers) {   // the verify windows' GDN inputs (one set, whichever session runs)
            if (L.attn) {
                for (auto* v : {&v_qkv, &v_hc, &v_alpha, &v_beta}) v->push_back(nullptr);
            } else {
                v_qkv.push_back(dalloc((size_t) kVerify * C));
                v_hc.push_back(dalloc((size_t) kVerify * C));
                v_alpha.push_back(dalloc((size_t) kVerify * g.ssm_v_heads));
                v_beta.push_back(dalloc((size_t) kVerify * g.ssm_v_heads));
            }
        }
        if (m->has_mtp) {
            mtp_cat = dalloc(T * 2 * N);
            hmtp = dalloc(T * N);
            logits_m = dalloc((size_t) g.n_vocab);
            tok_m = dalloc_t<int32_t>(T);
            pos0_m = dalloc_t<int32_t>(1);
            pick_m = dalloc_t<int32_t>(1);
            if (draft_pmin() > 0) {   // M6
                pmax_m = dalloc(1);
                CK(cudaHostAlloc((void**) &hpmax, 4 * sizeof(float), cudaHostAllocDefault));
            }
        }
        sess.resize((size_t) n_sess);
        gsets.resize((size_t) n_sess);
        {   // the sessions' caches: said before they fail (a slot's K / V at the context, fp32, for the attention layers and
            // the MTP block (see kv_cfg), and its recurrent state)
            size_t n_attn = m->has_mtp ? 1 : 0, n_gdn = 0;
            for (const Layer& L : m->layers) (L.attn ? n_attn : n_gdn) += 1;
            const size_t per = kv_bytes((size_t) g.n_head_kv * g.head_dim * ctx) * 2 * n_attn +
                               (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4 * n_gdn;
            size_t fr0 = 0, tot0 = 0;
            CK(cudaMemGetInfo(&fr0, &tot0));
            if (n_sess > 1)
                std::fprintf(stderr, "slenderengine: %d sessions (--batch): %.2f GiB of VRAM each at a context of %d (%.2f GiB in "
                             "all), %.2f GiB free before them\n", n_sess, (double) per / (1 << 30), ctx,
                             (double) per * n_sess / (1 << 30), (double) fr0 / (1 << 30));
            if (n_sess > 1 && per * (size_t) n_sess + ((size_t) 1 << 30) > fr0) {
                std::fprintf(stderr, "slenderengine: not enough VRAM for %d slots at a context of %d (%.2f GiB each, %.2f GiB "
                             "free): use fewer slots (\"parallel\" / --batch) or a shorter --max-context\n", n_sess, ctx,
                             (double) per / (1 << 30), (double) fr0 / (1 << 30));
                std::exit(1);
            }
        }
        for (Sess& ss : sess) alloc_session(ss);
        if (kvr_on) kvr_init();
        if (model.arch == Model::Arch::Gemma4) {
            size_t b = 0;
            for (const Layer& L : m->layers) b += kv_bytes(kv_layer_vals(L)) * 2;
            std::fprintf(stderr, "slenderengine: KV cache %s, %.2f GiB per session at a context of %d (sliding layers: a ring "
                         "of %d cells)\n", kv_name(), (double) b / (1 << 30), ctx, m->window);
        } else {
            size_t n_attn = m->has_mtp ? 1 : 0;
            for (const Layer& L : m->layers) n_attn += L.attn ? 1 : 0;
            std::fprintf(stderr, "slenderengine: KV cache %s%s, %.2f GiB per session at a context of %d\n", kv_name(),
                         kvq8() ? (kv_dot8() ? " (int8 dot scores)" : " (float scores)") : "",
                         (double) kv_bytes((size_t) g.n_head_kv * g.head_dim * ctx) * 2 * n_attn / (1 << 30), ctx);
        }
        if (n_sess > 1) {   // the batch rows' tables: per state index the session pointers, on the device
            const size_t ns = sess[0].conv.size();
            std::vector<float*> hc(ns * (size_t) n_sess), hs(hc), hk(hc), hv(hc);
            for (size_t li = 0; li < ns; ++li)
                for (int s_ = 0; s_ < n_sess; ++s_) {
                    hc[li * n_sess + s_] = sess[(size_t) s_].conv[li];
                    hs[li * n_sess + s_] = sess[(size_t) s_].S[li];
                    hk[li * n_sess + s_] = sess[(size_t) s_].kc[li];
                    hv[li * n_sess + s_] = sess[(size_t) s_].vc[li];
                }
            const std::pair<float***, std::vector<float*>*> tabs[4] = {{&d_conv_tab, &hc}, {&d_S_tab, &hs},
                                                                          {&d_kc_tab, &hk}, {&d_vc_tab, &hv}};
            for (const auto& tb : tabs) {
                CK(cudaMalloc((void**) tb.first, tb.second->size() * sizeof(float*)));
                CK(cudaMemcpy((void*) *tb.first, tb.second->data(), tb.second->size() * sizeof(float*),
                              cudaMemcpyHostToDevice));
            }
            d_rcell = dalloc_t<int32_t>(kVerify);
            d_rslot = dalloc_t<int32_t>(kVerify);
            d_rdelta = dalloc_t<int32_t>(kVerify);
            d_gslot = dalloc_t<int32_t>(kVerify);
            d_grow0 = dalloc_t<int32_t>(kVerify);
            d_gcnt = dalloc_t<int32_t>(kVerify);
            CK(cudaHostAlloc((void**) &hrow, 128 * sizeof(int32_t), cudaHostAllocDefault));
            if (rows_split()) {   // Q36-B4P: the parts' own buffers (kVerify rows each)
                const size_t R = (size_t) kVerify;
                d_grow0b = dalloc_t<int32_t>(R);
                size_t max_in1 = N;
                for (const Layer& L : m->layers)
                    for (const Mat* w : {&L.qkv, &L.zg, &L.ssm_out, &L.wq, &L.wk, &L.wv, &L.wo, &L.sh_gate, &L.sh_up, &L.sh_down})
                        max_in1 = std::max(max_in1, (size_t) w->n_in);
                for (int i = 1; i < kParts; ++i) {
                    PartBufs& b = pb[i];
                    b.ids = dalloc_t<int32_t>(R * Kp);
                    b.logits = dalloc(R * (g.n_expert + 1));
                    b.ewts = dalloc(R * Kp);
                    b.sy = dalloc(R * N);
                    b.sgate = dalloc(R);
                    alloc_set(b.set, R, dalloc(set_floats(R)));
                    CK(cudaMalloc(&b.q8, K::native_q8_1_bytes((int) max_in1, 1) * R));
                    CK(cudaMalloc(&b.xq, K::native_q8_1_bytes((int) N, 1) * R));
                    CK(cudaMalloc(&b.escr, K::native_expert_scratch_bytes((int64_t) (R * Kp), (int64_t) FF)));
                    b.grp_ptr = dalloc_t<unsigned long long>(std::min<size_t>(R * Kp, (size_t) g.n_expert) + 1);
                    b.grp_start = dalloc_t<int32_t>(std::min<size_t>(R * Kp, (size_t) g.n_expert) + 1);
                    b.n_groups = dalloc_t<int32_t>(1);
                    b.ent_dst = dalloc_t<int32_t>(R * Kp);
                    b.ent_tok = dalloc_t<int32_t>(R * Kp);
                    CK(cudaStreamCreateWithFlags(&b.st, cudaStreamNonBlocking));
                    CK(cudaEventCreateWithFlags(&b.ev, cudaEventDisableTiming));
                }
                CK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
                for (auto& row : split_pub)
                    for (auto& e : row) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
                std::fprintf(stderr, "slenderengine: STRATA_Q36_ROWS_SPLIT=1: batch windows as %d pipelined parts (%d stream%s)\n",
                             split_parts(), split_streams(), split_streams() > 1 ? "s" : "");
            }
        }
        if (vision) {
            d_mtab = dalloc_t<int32_t>((size_t) ctx * 3);
            d_map = dalloc_t<int32_t>(T);
            CK(cudaHostAlloc((void**) &h_map, T * sizeof(int32_t), cudaHostAllocDefault));
        }
        d_delta = dalloc_t<int32_t>(1);
        cur = 0;
        load_cur();
        CK(cudaDeviceSynchronize());   // every legacy-stream cudaMemset of the buffers above is done
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        std::fprintf(stderr, "slenderengine: context %d cells, prompt chunk %d%s, %.2f GiB of VRAM free\n", ctx, tmax,
                     m->has_mtp ? ", MTP block loaded" : "", (double) fr / (1 << 30));
    }

    /// The recurrent state and the cache to a fresh sequence.
    void reset() {
        const auto& g = m->g;
        for (size_t l = 0; l < conv.size(); ++l) {
            if (conv[l]) CK(cudaMemsetAsync(conv[l], 0, (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4, st));
            if (S[l]) CK(cudaMemsetAsync(S[l], 0, (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4, st));
        }
        CK(cudaMemsetAsync(hlast, 0, (size_t) g.n_embd * 4, st));
        CK(cudaStreamSynchronize(st));
        pos = 0;
        sess[(size_t) cur].pos = 0;
        set_delta(0);
    }

    /// y [T][n_out] = W x [T][n_in] on the native MMVQ, 8 columns per launch.
    void mm(const Mat& w, const float* xin, float* out, int T) {
        prep(xin, w.n_in, T, q8);
        apply(w, q8, out, T);
    }
    /// y [T][n_out] = W [n_out][n_in] (f32) x [T][n_in]: a decode batch on the warp-per-row kernel, a prompt chunk on
    /// cuBLAS's FP32 GEMM (the router and the GDN alpha / beta stay in FP32, as llama.cpp keeps them).
    void f32mm(const float* W, const float* xin, float* out, int n_in, int n_out, int T) {
        if (T <= kGemmT) {
            static const bool ilp = [] { const char* v = std::getenv("STRATA_Q36_GEMV_ILP"); return v && v[0] == '1'; }();
            if (ilp && n_in == 2048) k_gemv_f32_ilp<2048><<<dim3(rows8(n_out), T), kThreads, 0, st>>>(W, xin, out, n_out);
            else k_gemv_f32<<<dim3(rows8(n_out), T), kThreads, 0, st>>>(W, xin, out, n_in, n_out);
            return;
        }
        static const bool blas_f32 = std::getenv("STRATA_Q36_BLAS_F32") != nullptr;   // the hipBLAS / cuBLAS SGEMM (A/B)
        if (!blas_f32 && n_in % 4 == 0) {
            // K split so that about 128 blocks run (the partials summed in a fixed order: deterministic); TM = 4 rows per
            // thread for the 256-wide router, 1 for the narrow ones (alpha / beta 32, the gate 1)
            const int tm = n_out > 64 ? 4 : 1;
            const int gx = (n_out + 63) / 64, gy = (T + 16 * tm - 1) / (16 * tm);
            const int want = std::max(1, std::min(kSplitK, 128 / std::max(1, gx * gy)));
            const int kz = (n_in / want + 15) / 16 * 16;
            const int splits = (n_in + kz - 1) / kz;
            float* dst = splits > 1 ? sk_part : out;
            static const bool sg8 = [] { const char* v = std::getenv("STRATA_Q36_SGEMM8"); return v && v[0] == '1'; }();
            if (sg8 && n_out == 1 && splits == 1 && n_in % 32 == 0) {   // P-1: one output a row, a thread a row (same sums)
                k_gemv_rows1<<<(T + 63) / 64, 64, 0, st>>>(W, xin, out, n_in, T);
                return;
            }
            if (sg8 && tm == 4 && splits == 1 && n_in % 16 == 0) {   // P-1: the same sums, a bigger tile
                k_sgemm_nt8<<<dim3(gx, (T + 127) / 128), 256, 0, st>>>(W, xin, out, n_in, n_out, T, n_out);
                return;
            }
            if (tm == 4) k_sgemm_nt<4><<<dim3(gx, gy, splits), 256, 0, st>>>(W, xin, dst, n_in, n_out, T, n_out, kz);
            else k_sgemm_nt<1><<<dim3(gx, gy, splits), 256, 0, st>>>(W, xin, dst, n_in, n_out, T, n_out, kz);
            if (splits > 1)
                k_sum_splits<<<grid1((int64_t) T * n_out), kThreads, 0, st>>>(sk_part, out, (int64_t) T * n_out, splits);
            return;
        }
        const float one = 1.0f, zero = 0.0f;
        if (cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n_out, T, n_in, &one, W, n_in, xin, n_in, &zero, out, n_out) !=
            CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "slenderengine: cublasSgemm failed\n");
            std::exit(1);
        }
    }

    /// A batch above kGemmT tokens (a prompt chunk) runs its projections as GEMMs (prefill::Gemm::native: the GGUF
    /// blocks dequantized to FP16, the activations FP16); a decode batch on the native MMVQ (q8_1 activations).
    static constexpr int kGemmT = 8;
    // Q36-CEIL2 TO1 / TO2 (STRATA_Q36_ORACLE, diagnostic only: the output is garbage, timing only, never a default):
    // nocpu: decode without the CPU experts (no handoff wait, no merge: their rows left as they are); noattn: prompt
    // chunks without the full-attention kernels; nomoe: prompt chunks without the routed experts' products (the expert
    // stream still copied); nomoecopy: without the products and the stream; nodense: prompt chunks without the dense
    // projections (apply() returns at once for T > kGemmT)
    static int oracle() {
        static const int o = [] {
            const char* v = std::getenv("STRATA_Q36_ORACLE");
            if (!v) return 0;
            const std::string s(v);
            const int r = s == "noattn" ? 1 : s == "nomoe" ? 2 : s == "nomoecopy" ? 3 : s == "nocpu" ? 4 : s == "nodense" ? 5 : 0;
            if (r) std::fprintf(stderr, "slenderengine: STRATA_Q36_ORACLE=%s: diagnostic run, the output is garbage (timing only)\n", v);
            return r;
        }();
        return o;
    }
    // TP1 (Q36-T, STRATA_Q36_LAZY_F16=1, with SP9 on): the FP16 copy of a prompt chunk's input is made only when a
    // projection falls back to gemm.native (the dense MMQ path reads the FP32 input): x16_src is the input still to convert
    const float* x16_src = nullptr;
    int64_t x16_n = 0;
    static bool lazy_f16() {
        static const bool on = [] { const char* v = std::getenv("STRATA_Q36_LAZY_F16"); return v && v[0] == '1'; }() && dm_on();
        return on;
    }
    static bool dm_on() {
        static const bool on = [] { const char* v = std::getenv("STRATA_Q36_DENSE_MMQ"); return v && v[0] == '1'; }();
        return on;
    }
    void to_f16(const float* xin, int64_t n) {
        if (lazy_f16()) { x16_src = xin; x16_n = n; return; }
        k_to_f16<<<grid1(n), kThreads, 0, st>>>(xin, x16, n);
    }
    void prep(const float* xin, int n, int T, void* q) {
        if (T > kGemmT) {
            to_f16(xin, (int64_t) n * T);
            dm_x = xin;            // SP9: the FP32 input, for the dense MMQ path
            dm_q_type = -1;        // (its q8_1 image is made on the first product that needs it)
        } else quant(xin, n, T, q);
    }
    void apply(const Mat& w, const void* q, float* out, int T) {
        if (T > kGemmT && oracle() == 5) return;   // TO2 (c)
        if (T > kGemmT) {
            if (!dense_mmq(w, out, T)) {
                if (x16_src) {
                    k_to_f16<<<grid1(x16_n), kThreads, 0, st>>>(x16_src, x16, x16_n);
                    x16_src = nullptr;
                }
                gemm.native((const uint16_t*) x16, w.type, w.d, out, T, w.n_out, w.n_in);
            }
        } else mmq(w, q, out, T);
    }
    /// P-3 SP9 (STRATA_Q36_DENSE_MMQ=1): a prompt chunk's dense projection on llama.cpp's int8 MMQ (q8_1 activations from
    /// the FP32 input, as the experts and as decode's MMVQ) instead of FP16 activations on cuBLAS / CUTLASS: one "expert"
    /// of all T rows. Another rounding of the activations: an output change, behind the KL gate. The q8_1 image goes into
    /// the experts' mq_x (free until the layer's routed experts quantize into it), made once per prep() and weight type.
    const float* dm_x = nullptr;
    int dm_q_type = -1, dm_q_k = 0;
    int32_t* dm_bounds = nullptr;
    bool dense_mmq(const Mat& w, float* out, int T) {
        if (!dm_on() || !use_mmq || !mq_x || !mctx || !dm_x || w.n_in % 256 != 0 || !MMQ::fits(w.type, w.n_out)) return false;
        if (!dm_bounds) CK(cudaMalloc((void**) &dm_bounds, 64));
        if (dm_q_type != w.type || dm_q_k != w.n_in) {
            MMQ::quantize(dm_x, nullptr, mq_x, w.type, w.n_in, w.n_in, T, st);
            dm_q_type = w.type;
            dm_q_k = w.n_in;
        }
        k_dm_bounds<<<1, 1, 0, st>>>(dm_bounds, T);   // (mmq::set_bounds is built for HIP only)
        MMQ::Product p;
        p.w = w.d; p.type = w.type; p.w_rows = w.n_out; p.w_cols = w.n_in;
        p.expert_bytes = MMQ::matrix_bytes(w.type, w.n_out, w.n_in);
        p.n = 1; p.xq = mq_x; p.bounds = dm_bounds; p.ids = ident; p.total_rows = T; p.max_rows = T;
        p.dst = out; p.ld_dst = w.n_out;
        mctx->run(p, st);
        return true;
    }
    /// x [T][n] -> its q8_1 image (T contiguous columns: one vector of T * n), for every matrix that reads x.
    void quant(const float* xin, int n, int T, void* q) { K::native_quantize_q8_1(xin, q, n * T, 1, st); }
    // ---- decode kernels of this engine (q36_kernels.cuh), each the old kernel's bits (STRATA_Q36_VERIFY=1 compares)
    bool fast_k = std::getenv("STRATA_Q36_OLD_KERNELS") == nullptr;
    bool verify_k = std::getenv("STRATA_Q36_VERIFY") != nullptr;
    float* vbuf = nullptr;                       // verify scratch
    long long v_calls = 0, v_bad = 0;
    std::map<std::string, long long> v_by;   // mismatches per check
    void verify_cmp(const char* what, const float* a, const float* b, size_t n, const std::string& tag = "") {
        CK(cudaStreamSynchronize(st));
        std::vector<float> ha(n), hb(n);
        CK(cudaMemcpy(ha.data(), a, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hb.data(), b, n * 4, cudaMemcpyDeviceToHost));
        ++v_calls;
        if (std::memcmp(ha.data(), hb.data(), n * 4) != 0) {
            ++v_bad;
            size_t i = 0;
            while (i < n && std::memcmp(&ha[i], &hb[i], 4) == 0) ++i;
            if (++v_by[what] <= 3)
                std::fprintf(stderr, "strata-q36 VERIFY MISMATCH %s%s: first at %zu of %zu: new %g old %g (bits %08x %08x)\n", what,
                             tag.c_str(), i, n, (double) ha[i], (double) hb[i], *(unsigned*) &ha[i], *(unsigned*) &hb[i]);
        }
    }
    /// A Q8_0 matrix that is not on the packed decode kernel (the shared expert, attention k / v: fewer than 2048
    /// rows) for T <= 8 columns: one warp per row (q36k::k_q8_rows) in place of the 4-warp block of
    /// native_small_mmvq_kernel; the same bits.
    bool q8_small(const Mat& w, const void* q, float* out, int T) {
        if (!fast_k || w.type != 8 || T < 1 || T > 8 || w.n_in % 32 != 0) return false;
        if (K::native_q8_0_packed_eligible(w.n_in, w.n_out) && K::native_q8_0_packed_enabled()) return false;
        const int nb = w.n_in / 32;
        if (nb > 64) return false;
        const void* wp = w.d;
        const half* dpl = nullptr;
        const int NJ = nb <= 32 ? 1 : 2;
        // SD1 (STRATA_Q36_Q8ST=1): the row read as aligned 16-byte words through shared memory, the same bits
        static const bool q8st = [] { const char* v = std::getenv("STRATA_Q36_Q8ST"); return v && v[0] == '1'; }();
#define Q36_Q8(NCV)                                                                                          \
    case NCV:                                                                                                \
        if (q8st && (NJ == 1 ? q36k::launch_q8_rows_s<NCV, 1>(wp, q, out, nb, w.n_out, st)                   \
                             : q36k::launch_q8_rows_s<NCV, 2>(wp, q, out, nb, w.n_out, st)))                 \
            break;                                                                                           \
        if (NJ == 1) q36k::launch_q8_rows<NCV, 1, false>(wp, dpl, q, out, nb, w.n_out, st);                  \
        else q36k::launch_q8_rows<NCV, 2, false>(wp, dpl, q, out, nb, w.n_out, st);                          \
        break;
        switch (T) { Q36_Q8(1) Q36_Q8(2) Q36_Q8(3) Q36_Q8(4) Q36_Q8(5) Q36_Q8(6) Q36_Q8(7) Q36_Q8(8) }
#undef Q36_Q8
        if (verify_k) {
            if (!vbuf) CK(cudaMalloc((void**) &vbuf, (size_t) 8 * 16384 * 4));
            const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
            for (int c0 = 0; c0 < T; c0 += 8) {
                const int nc = std::min(8, T - c0);
                K::native_mmvq(w.type, w.d, (const char*) q + (size_t) c0 * qb, vbuf + (size_t) c0 * w.n_out, w.n_in, w.n_out,
                               nc, st);
            }
            verify_cmp("q8_small", out, vbuf, (size_t) T * w.n_out,
                       " n_in " + std::to_string(w.n_in) + " n_out " + std::to_string(w.n_out) + " T " + std::to_string(T));
        }
        return true;
    }
    // ---- the q8_1 images produced by the norm kernels themselves (fast_k, T <= kGemmT): xq_ready = the layer's input h is
    // already quantized in xq (k_moe_out_small of the layer before), xq_post = the MoE input h is (k_add_rms_q)
    bool xq_ready = false, xq_post = false;
    void* vq = nullptr;
    void verify_q8(const char* what, const float* hsrc, int T, const std::string& tag) {
        const int N = (int) m->g.n_embd;
        const size_t qb = K::native_q8_1_bytes(N, 1);
        if (!vq) CK(cudaMalloc(&vq, qb * 8));
        K::native_quantize_q8_1(hsrc, vq, N * T, 1, st);
        const long long before = v_bad;
        verify_cmp(what, (const float*) xq, (const float*) vq, qb * (size_t) T / 4, tag);
        if (v_bad != before && std::getenv("STRATA_Q36_VDEBUG") && v_by[what] <= 2) {   // a mismatching block, on the host
            std::vector<uint8_t> a(qb * (size_t) T), b(qb * (size_t) T);
            std::vector<float> hv((size_t) N * T);
            CK(cudaMemcpy(a.data(), xq, a.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), vq, b.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hv.data(), hsrc, hv.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t o = 0; o < a.size(); o += 36)
                if (std::memcmp(&a[o], &b[o], 36) != 0) {
                    const size_t blk = o / 36;
                    float v[32], t[32];
                    for (int l = 0; l < 32; ++l) v[l] = t[l] = hv[blk * 32 + (size_t) l];
                    for (int off = 16; off > 0; off >>= 1) {   // the xor butterfly, lane by lane
                        float u[32];
                        for (int l = 0; l < 32; ++l) u[l] = t[l] + t[l ^ off];
                        std::memcpy(t, u, sizeof(u));
                    }
                    unsigned ds_a, ds_b;
                    const __half t0h = __float2half(t[0]);   // host side: __half_as_ushort is __device__ only
                    unsigned short t0bits;
                    std::memcpy(&t0bits, &t0h, sizeof(t0bits));
                    std::memcpy(&ds_a, &a[o], 4);
                    std::memcpy(&ds_b, &b[o], 4);
                    std::fprintf(stderr, "VDEBUG block %zu: ds new %08x old %08x, qs bytes %s, cpu butterfly sum %.9g (half %04x)\n",
                                 blk, ds_a, ds_b, std::memcmp(&a[o + 4], &b[o + 4], 32) == 0 ? "equal" : "DIFFER", (double) t[0],
                                 (unsigned) t0bits);
                    break;
                }
        }
    }
    void prep_in(int T) {
        if (xq_ready && T <= kGemmT) {
            xq_ready = false;
            return;
        }
        xq_ready = false;
        prep(h, (int) m->g.n_embd, T, xq);
    }
    void add_rms_post(const Layer& L, int T) {
        const int N = (int) m->g.n_embd;
        xq_post = false;
        if (fast_k && T <= kGemmT) {
            if (verify_k) {
                if (!vx_) {
                    CK(cudaMalloc((void**) &vx_, (size_t) 8 * 2048 * 4));
                    CK(cudaMalloc((void**) &vh_, (size_t) 8 * 2048 * 4));
                }
                CK(cudaMemcpyAsync(vx_, x, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, st));
                k_add_rms<<<T, kThreads, 0, st>>>(vx_, y, L.post_norm, vh_, N, m->eps);
            }
            q36k::k_add_rms_q<<<T, 256, 0, st>>>(x, y, L.post_norm, h, (q36k::QB*) xq, N, m->eps);
            xq_post = true;
            if (verify_k) {
                verify_cmp("add_rms x", x, vx_, (size_t) T * N, " T " + std::to_string(T));
                verify_cmp("add_rms h", h, vh_, (size_t) T * N, " T " + std::to_string(T));
                verify_q8("add_rms q8", h, T, " T " + std::to_string(T));
            }
            return;
        }
        k_add_rms<<<T, kThreads, 0, st>>>(x, y, L.post_norm, h, N, m->eps);
    }
    /// The shared expert's gate + up + SwiGLU + q8_1 image (into q8) for T <= 4 rows in one launch (q36k::k_sh_gu), else false.
    bool shared_gu(const Layer& L, int T) {
        const int FS = (int) m->g.n_ff_shexp;
        const Mat &a = L.sh_gate, &b = L.sh_up;
        if (!fast_k || T < 1 || T > 4 || a.type != 8 || b.type != 8 || a.n_in != b.n_in || a.n_out != FS || b.n_out != FS ||
            a.n_in % 32 != 0 || a.n_in / 32 > 64 || a.n_in / 32 <= 32 || FS % 32 != 0 ||
            (K::native_q8_0_packed_eligible(a.n_in, a.n_out) && K::native_q8_0_packed_enabled()))
            return false;
        const int nb = a.n_in / 32;
        const dim3 grid((unsigned) (FS / 32));
        const bool pkd = false;
        const uint8_t* wa = a.d;
        const uint8_t* wb = b.d;
        const half* da = nullptr;
        const half* db = nullptr;
#define Q36_SH(NCV)                                                                                          \
    case NCV:                                                                                                \
        if (pkd)                                                                                             \
            q36k::k_sh_gu<NCV, 2, true><<<grid, 1024, 0, st>>>(wa, da, wb, db, (const q36k::QB*) xq,        \
                                                               (q36k::QB*) q8, nb, FS);                      \
        else                                                                                                 \
            q36k::k_sh_gu<NCV, 2, false><<<grid, 1024, 0, st>>>(wa, nullptr, wb, nullptr, (const q36k::QB*) xq, \
                                                                (q36k::QB*) q8, nb, FS);                     \
        break;
        switch (T) { Q36_SH(1) Q36_SH(2) Q36_SH(3) Q36_SH(4) }
#undef Q36_SH
        if (verify_k) {
            if (!vbuf) CK(cudaMalloc((void**) &vbuf, (size_t) 8 * 16384 * 4));
            if (!vq) CK(cudaMalloc(&vq, K::native_q8_1_bytes(m->g.n_embd, 1) * 8));
            float* vg = vbuf;
            float* vu = vbuf + (size_t) 8 * FS;
            mmq_ref(a, xq, vg, T);
            mmq_ref(b, xq, vu, T);
            K::native_swiglu_quantize_q8_1(vg, vu, vq, FS, T, st);
            verify_cmp("shared_gu q8", (const float*) q8, (const float*) vq, K::native_q8_1_bytes(FS, 1) * (size_t) T / 4,
                       " T " + std::to_string(T));
        }
        return true;
    }
    /// The old products (native MMVQ), for the checks.
    void mmq_ref(const Mat& w, const void* q, float* out, int T) {
        const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
        for (int c0 = 0; c0 < T; c0 += 8) {
            const int nc = std::min(8, T - c0);
            K::native_mmvq(w.type, w.d, (const char*) q + (size_t) c0 * qb, out + (size_t) c0 * w.n_out, w.n_in, w.n_out, nc, st);
        }
    }
    void group_old(const Layer& L, const int32_t* slot_of, int T, unsigned long long* o_ptr, int32_t* o_start, int32_t* o_ng,
                   int32_t* o_dst, int32_t* o_tok) {
        const int Kp = (int) m->top_k, n_ent = T * Kp;
        if (slot_of)
            k_group_hy<<<1, kThreads, 0, st>>>(ids, n_ent, Kp, (int) m->g.n_expert, slot_of, L.blobs, L.stride, o_ptr, o_start,
                                               o_ng, o_dst, o_tok);
        else
            k_group<<<1, kThreads, 0, st>>>(ids, n_ent, Kp, (int) m->g.n_expert, L.blobs, L.stride, o_ptr, o_start, o_ng, o_dst,
                                            o_tok);
    }
    /// VERIFY: the old grouping of the current `ids` into scratch, compared with grp_ptr / grp_start / n_groups / ent_dst / ent_tok.
    void group_verify(const Layer& L, const int32_t* slot_of, int T) {
        if (!vgrp) CK(cudaMalloc((void**) &vgrp, 2048));
        unsigned long long* o_ptr = (unsigned long long*) vgrp;
        int32_t* o_start = (int32_t*) (o_ptr + 65);
        int32_t* o_ng = o_start + 66;
        int32_t* o_dst = o_ng + 2;
        int32_t* o_tok = o_dst + 64;
        group_old(L, slot_of, T, o_ptr, o_start, o_ng, o_dst, o_tok);
        CK(cudaStreamSynchronize(st));
        int nn = 0, no = 0;
        CK(cudaMemcpy(&nn, n_groups, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&no, o_ng, 4, cudaMemcpyDeviceToHost));
        ++v_calls;
        bool bad = nn != no;
        if (!bad) {
            std::vector<unsigned long long> a((size_t) nn + 1), b((size_t) nn + 1);
            std::vector<int32_t> sa((size_t) nn + 1), sb((size_t) nn + 1), da(64), db(64), ta(64), tb(64);
            CK(cudaMemcpy(a.data(), grp_ptr, (size_t) nn * 8, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), o_ptr, (size_t) nn * 8, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sa.data(), grp_start, ((size_t) nn + 1) * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sb.data(), o_start, ((size_t) nn + 1) * 4, cudaMemcpyDeviceToHost));
            const int tot = sa[(size_t) nn];
            CK(cudaMemcpy(da.data(), ent_dst, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(db.data(), o_dst, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ta.data(), ent_tok, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(tb.data(), o_tok, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            bad = std::memcmp(a.data(), b.data(), (size_t) nn * 8) != 0 ||
                  std::memcmp(sa.data(), sb.data(), ((size_t) nn + 1) * 4) != 0 ||
                  std::memcmp(da.data(), db.data(), (size_t) tot * 4) != 0 ||
                  std::memcmp(ta.data(), tb.data(), (size_t) tot * 4) != 0;
        }
        if (bad) {
            ++v_bad;
            if (v_bad <= 20) std::fprintf(stderr, "strata-q36 VERIFY MISMATCH group (T %d, groups %d vs %d)\n", T, nn, no);
        }
    }
    bool grouped_by_route = false;   // route_group already filled the group arrays of this layer
    /// The router's top-k and the grouping of the picks in one launch (T <= 8, 256 experts, 8 picks); the logits are in logits_r.
    /// `slot_of`: the hybrid mode's slot table (null: every expert resident).  Returns false when the old kernels must run.
    bool route_group(const Layer& L, const int32_t* slot_of, int T, int ld) {
        const int Kp = (int) m->top_k;
        grouped_by_route = false;
        if (!fast_k || T > 8 || m->g.n_expert != 256 || Kp != 8) return false;
        if (slot_of)
            q36k::k_route_group<true><<<1, dim3(32, 8), 0, st>>>(logits_r, ids, ewts, T, ld, slot_of, L.blobs, L.stride, grp_ptr,
                                                                 grp_start, n_groups, ent_dst, ent_tok);
        else
            q36k::k_route_group<false><<<1, dim3(32, 8), 0, st>>>(logits_r, ids, ewts, T, ld, nullptr, L.blobs, L.stride, grp_ptr,
                                                                  grp_start, n_groups, ent_dst, ent_tok);
        grouped_by_route = true;
        if (verify_k) {
            // the old top-k into scratch, the ids / weights compared, then the old grouping of the new ids
            if (!vbuf) CK(cudaMalloc((void**) &vbuf, (size_t) 8 * 16384 * 4));
            int32_t* vid = (int32_t*) (vbuf + 8 * 8192);
            float* vw = vbuf + 8 * 8192 + 64;
            K::native_router_topk(logits_r, vid, vw, 256, Kp, T, st);
            verify_cmp("route ids", (const float*) ids, (const float*) vid, (size_t) T * Kp, " T " + std::to_string(T));
            verify_cmp("route weights", ewts, vw, (size_t) T * Kp, " T " + std::to_string(T));
            group_verify(L, slot_of, T);
        }
        return true;
    }
    /// The routed entries of T rows grouped per expert (k_group; with slot_of the hybrid mode's k_group_hy).
    void group_entries(const Layer& L, const int32_t* slot_of, int T) {
        if (grouped_by_route) {   // route_group did it
            grouped_by_route = false;
            return;
        }
        const int Kp = (int) m->top_k, n_ent = T * Kp;
        if (fast_k && n_ent <= 64) {
            if (slot_of)
                q36k::k_group_small<true><<<1, 64, 0, st>>>(ids, n_ent, Kp, slot_of, L.blobs, L.stride, grp_ptr, grp_start,
                                                            n_groups, ent_dst, ent_tok);
            else
                q36k::k_group_small<false><<<1, 64, 0, st>>>(ids, n_ent, Kp, nullptr, L.blobs, L.stride, grp_ptr, grp_start,
                                                             n_groups, ent_dst, ent_tok);
            if (verify_k) group_verify(L, slot_of, T);
            return;
        }
        group_old(L, slot_of, T, grp_ptr, grp_start, n_groups, ent_dst, ent_tok);
    }
    /// P-1 (STRATA_Q36_EXPERT_HIST=1): the prompt's rows an expert at each MMQ pass (a layer, a chunk), as buckets of
    /// experts and of entries, and the tiles' fill at 128 rows a tile (entries / (tiles x 128)): what the skewed routing
    /// costs the MMQ. Printed at exit. Nothing else changes.
    static bool ehist_on() {
        static const bool on = [] { const char* v = std::getenv("STRATA_Q36_EXPERT_HIST"); return v && v[0] == '1'; }();
        return on;
    }
    static constexpr int kEhB = 10;   // rows: 0, 1-7, 8-15, 16-31, 32-63, 64-127, 128-255, 256-511, 512-1023, >= 1024
    long long eh_exp[kEhB] = {}, eh_ent[kEhB] = {}, eh_tiles = 0, eh_rows = 0, eh_passes = 0, eh_tok = 0;
    void ehist_add(const int32_t* cnt, int ne, int T) {
        ++eh_passes;
        eh_tok += T;
        for (int x = 0; x < ne; ++x) {
            const int r = cnt[x];
            int b = 0;
            if (r > 0) { b = 1; for (int lim = 8; r >= lim && b < kEhB - 1; lim *= 2) ++b; }
            ++eh_exp[b];
            eh_ent[b] += r;
            eh_rows += r;
            eh_tiles += (r + 127) / 128;
        }
    }
    void ehist_print() const {
        if (!eh_passes) return;
        static const char* nm[kEhB] = {"0", "1-7", "8-15", "16-31", "32-63", "64-127", "128-255", "256-511", "512-1023", ">=1024"};
        long long ne = 0;
        for (long long v : eh_exp) ne += v;
        std::fprintf(stderr, "strata-q36 expert rows (prompt MMQ passes: %lld, %.0f tokens a pass): rows an expert -> share of experts / of entries\n",
                     eh_passes, (double) eh_tok / eh_passes);
        for (int b = 0; b < kEhB; ++b)
            std::fprintf(stderr, "  %-9s %6.2f%%  %6.2f%%\n", nm[b], 100.0 * eh_exp[b] / std::max(1LL, ne), 100.0 * eh_ent[b] / std::max(1LL, eh_rows));
        std::fprintf(stderr, "  tile fill at 128 rows a tile: %.1f%% (%lld entries in %lld tiles)\n", 100.0 * eh_rows / std::max(1LL, eh_tiles * 128),
                     eh_rows, eh_tiles);
    }
    void* vgrp = nullptr;
    float *vx_ = nullptr, *vh_ = nullptr;
    /// The MoE block's end (k_moe_out) for T rows.
    void moe_end(int T, const int32_t* prow, const float* shared, const float* sgate, const float* wn, float* hout, int sgs = 1) {
        const int N = (int) m->g.n_embd, Kp = (int) m->top_k;
        const bool small = fast_k && T <= 8 && N <= 2048 && N % 256 == 0 && Kp <= 15;
        if (small && verify_k) {
            if (!vx_) {
                CK(cudaMalloc((void**) &vx_, (size_t) 8 * 2048 * 4));
                CK(cudaMalloc((void**) &vh_, (size_t) 8 * 2048 * 4));
            }
            CK(cudaMemcpyAsync(vx_, x, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, st));
            k_moe_out<<<T, kThreads, 0, st>>>(vx_, eparts, prow, ewts, Kp, shared, sgate, sgs, wn, vh_, N, m->eps);
        }
        if (small) {
            const bool mkq = wn != nullptr && hout == h;   // the next layer's input, quantized here
            q36k::k_moe_out_small<<<T, 1024, 0, st>>>(x, eparts, prow, ewts, Kp, shared, sgate, sgs, wn, hout, N, m->eps,
                                                      mkq ? (q36k::QB*) xq : nullptr);
            xq_ready = mkq;
            if (verify_k) {
                if (mkq) verify_q8("moe_out q8", hout, T, " T " + std::to_string(T));
                verify_cmp("moe_out x", x, vx_, (size_t) T * N, " T " + std::to_string(T));
                if (wn) verify_cmp("moe_out h", hout, vh_, (size_t) T * N, " T " + std::to_string(T));
            }
            return;
        }
        xq_ready = false;
        static const bool mo2 = [] { const char* v = std::getenv("STRATA_Q36_MOE_OUT2"); return v && v[0] == '1'; }();
        if (mo2 && Kp == 8 && N == 8 * kThreads) {   // P-1: the same bits, all loads in flight
            k_moe_out2<8, 8><<<T, kThreads, 0, st>>>(x, eparts, prow, ewts, shared, sgate, sgs, wn, hout, m->eps);
            return;
        }
        k_moe_out<<<T, kThreads, 0, st>>>(x, eparts, prow, ewts, Kp, shared, sgate, sgs, wn, hout, N, m->eps);
    }
    /// y [T][n_out] = W x from x's q8_1 image, 8 columns per launch.
    void mmq(const Mat& w, const void* q, float* out, int T) {
        if (q8_small(w, q, out, T)) return;
        const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
        for (int c0 = 0; c0 < T; c0 += 8) {
            const int nc = std::min(8, T - c0);
            K::native_mmvq(w.type, w.d, (const char*) q + (size_t) c0 * qb, out + (size_t) c0 * w.n_out, w.n_in,
                           w.n_out, nc, st);
        }
    }

    /// STRATA_Q36_KV_RAM: a prompt chunk's attention over a context longer than the FP16 operands hold (kv_cells): the
    /// cells in blocks of kv_cells, each block's scores / exp / values as in the unblocked path (FP16 GEMMs, FP32
    /// accumulation), the blocks' outputs merged with an online softmax, then / l and the gate. q / gate / att as in
    /// layer(); att gets the gated output.
    /// STRATA_Q36_FA=1 (opt-in): the prompt attention on k_fa_prompt (needs 8 query heads a KV head and head_dim 256)
    bool fa_ok() const {
#if !defined(STRATA_USE_HIP)
        return false;   // k_fa_prompt is built on HIP only (shared memory)
#endif
        static const bool on = [] { const char* v = std::getenv("STRATA_Q36_FA"); return v && v[0] == '1'; }();
        return on && m->g.n_head == kFaG * m->g.n_head_kv && m->g.head_dim == kFaHD;
    }
    /// STRATA_Q36_ATT_F16=1 (opt-in): the prompt attention's two GEMMs write FP16 (FP32 compute): rocBLAS's tuned kernel
    /// family on RDNA2 (FP16 in, FP32 out ran at ~3.3 TFLOPS there, FP16 out at ~9-13)
    /// STRATA_Q36_ATT_GQA=1 (opt-in): decode attention reads each cell once per KV head (k_attn_part_q8g)
    static bool gqa_on() {
        static const bool on = [] { const char* v = std::getenv("STRATA_Q36_ATT_GQA"); return v && v[0] == '1'; }();
        return on;
    }
    /// STRATA_Q36_ATT_GQA_MIN (chunks of 256 cells, default 16): below it the old grid - (chunks x HKV) blocks leave
    /// most of the GPU idle at short contexts (1-3 chunks: 2-6 blocks on 28 CUs; 37.0 -> 33.9 t/s on short answers)
    static int gqa_min() {
        static const int n = [] { const char* v = std::getenv("STRATA_Q36_ATT_GQA_MIN"); return v ? std::atoi(v) : 16; }();
        return n;
    }
    /// STRATA_Q36_FA2=1 (CUDA): the prompt attention on k_fa2_prompt (8 query heads a KV head, head_dim 256)
    bool fa2_ok() const {
#if defined(STRATA_USE_HIP)
        return false;
#else
        static const bool on = [] {
            const char* v = std::getenv("STRATA_Q36_FA2");
            if (!(v && v[0] == '1')) return false;
            int dev = 0, major = 0, smem = 0;
            if (cudaGetDevice(&dev) != cudaSuccess ||
                cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
                cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (strata::cc_major_of(major) < 8 || (size_t) strata::smem_optin_of(smem) < fa2::kSmem) {
                return false;
            }
            CK(cudaFuncSetAttribute(k_fa2_prompt<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) fa2::kSmem));
            CK(cudaFuncSetAttribute(k_fa2_prompt<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) fa2::kSmem));
            CK(cudaFuncSetAttribute(k_fa2p_prompt, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) fa2p::kSmem));
            CK(cudaFuncSetAttribute(k_fa2q_prompt, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) fa2q::kSmem));
            return true;
        }();
        return on && m->g.n_head == fa2::G * m->g.n_head_kv && m->g.head_dim == fa2::HD;
#endif
    }
    /// R3, STRATA_Q36_FA2P=1 (with FA2): k_fa2p_prompt, 32-cell tiles with K / V staged by cp.async during the products
    static bool fa2q_on() {
#if defined(STRATA_USE_HIP)
        return false;
#else
        static const bool on = [] {
            const char* v = std::getenv("STRATA_Q36_FA2Q");
            if (!(v && v[0] == '1')) return false;
            int dev = 0, major = 0;
            if (cudaGetDevice(&dev) != cudaSuccess ||
                cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            return strata::cc_major_of(major) >= 8;
        }();
        return on;
#endif
    }
    bool fa2p_on() const {
#if defined(STRATA_USE_HIP)
        return false;
#else
        static const bool env = [] { const char* v = std::getenv("STRATA_Q36_FA2P"); return v && v[0] == '1'; }();
        return env && fa2_ok();
#endif
    }
    /// R5, STRATA_Q36_FA2_SEG=<cells> (with FA2P and a q8_0 cache, no KV_RAM): the prompt attention over segments of that many
    /// cells (a multiple of 32), each copied to FP16 into a segment-sized k16 / v16; the softmax state carried in FP32 (fa2_sml):
    /// the same bits as one pass, k16 / v16 of a segment instead of the whole context (0.5 GiB at 262K)
    int fa2seg() const {
#if defined(STRATA_USE_HIP)
        return 0;
#else
        static const int seg = [] { const char* v = std::getenv("STRATA_Q36_FA2_SEG"); return v ? std::max(0, std::atoi(v)) / 32 * 32 : 0; }();
        return seg > 0 && fa2p_on() && kvq8() && (!kvr_on || kv_grow_env()) && !fa2q8_on() ? seg : 0;
#endif
    }
    float* fa2_sml = nullptr;   // [tmax][H][2]: the rows' (m, l) between segments
    /// STRATA_Q36_FA2_Q8=1 (with FA2 and a q8_0 cache, no KV_RAM): FA2 reads the cache directly; no k16 / v16
    bool fa2q8_on() const {
#if defined(STRATA_USE_HIP)
        return false;
#else
        static const bool env = [] { const char* v = std::getenv("STRATA_Q36_FA2_Q8"); return v && v[0] == '1'; }();
        return env && fa2_ok() && kvq8() && !kvr_on && kv_qb() % 8 == 0;
#endif
    }
    /// STRATA_Q36_ATT_GF (f32 / f16 caches, not HIP): decode attention with a KV head's query heads in one block
    /// (k_attn_part_g, the same bits); STRATA_Q36_ATT_GF_MIN: from that many 256-cell chunks of context (below: k_attn_part)
    static bool gf_on() {
#if defined(STRATA_USE_HIP)
        return false;   // the HIP k_attn_part sums in another order
#endif
        static const bool on = [] { const char* v = std::getenv("STRATA_Q36_ATT_GF"); return v && v[0] == '1'; }();
        return on;
    }
    static int gf_min() {
        static const int n = [] { const char* v = std::getenv("STRATA_Q36_ATT_GF_MIN"); return v ? std::max(1, std::atoi(v)) : 1; }();
        return n;
    }
    /// STRATA_Q36_GDN_CHUNK=1 (opt-in): the prompt's delta rule in blocks of 64 tokens (k_gdn_chunk_prep / _scan)
    /// R2, STRATA_Q36_GDN_TC=1 (CUDA sm_80+): the prompt's delta rule on the split engine's tensor-core chunk scan
    static bool gdn_tc_on() {
#if defined(STRATA_USE_HIP)
        return false;
#else
        static const bool on = [] { const char* v = std::getenv("STRATA_Q36_GDN_TC"); return v && v[0] == '1'; }();
        return on;
#endif
    }
    int* gdn_vmap_d = nullptr;   // [HV]: vh % HK | (vh < HK) << 8
    const int* gdn_vmap(int HK, int HV) {
        if (!gdn_vmap_d) {
            std::vector<int> v((size_t) HV);
            for (int i = 0; i < HV; ++i) v[(size_t) i] = (i % HK) | ((i < HK ? 1 : 0) << 8);
            CK(cudaMalloc(&gdn_vmap_d, (size_t) HV * 4));
            CK(cudaMemcpy(gdn_vmap_d, v.data(), (size_t) HV * 4, cudaMemcpyHostToDevice));
        }
        return gdn_vmap_d;
    }
    static bool gdn_chunk_on() {
        static const bool on = [] {
            const char* v = std::getenv("STRATA_Q36_GDN_CHUNK");
            if (!(v && v[0] == '1')) return false;
#if !defined(STRATA_USE_HIP)
            CK(cudaFuncSetAttribute(k_gdn_chunk_prep, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kGcPrepSmem));
#endif
            return true;
        }();
        return on;
    }
    /// STRATA_Q36_ATT_FAST=1 (opt-in): the FP16 prompt attention trimmed per query slice (a slice's GEMMs and softmax
    /// cover only the cells its last row sees), a two-pass vectorized softmax, a vectorized q8 -> FP16 cell copy
    static bool att_fast_on() {
        static const bool on = [] { const char* v = std::getenv("STRATA_Q36_ATT_FAST"); return v && v[0] == '1'; }();
        return on;
    }
    static bool att16_on() {
        static const bool on = [] { const char* v = std::getenv("STRATA_Q36_ATT_F16"); return v && v[0] == '1'; }();
        return on;
    }
    /// STRATA_Q36_ATT_TUNING=<table> (opt-in; HIP, rocBLAS): the prompt attention's FP16-out GEMMs (STRATA_Q36_ATT_F16)
    /// run rocBLAS solutions from a table tools/hip/tune_attn_rocblas made on this card (rows: kind P_hi solution, for
    /// P in (the previous P_hi, P_hi]): rocBLAS's default kernel is up to 8x off its best one at some shapes. Each
    /// (GEMM, P, nt, solution) is first asked with rocblas_gemm_flags_check_solution_index (rocBLAS answers whether that
    /// kernel can run the shape and runs nothing; the answer is kept) and runs only where it can: run as given on a
    /// shape it cannot handle, a solution faulted the GPU. A refused shape, a failed call, or a table made for another
    /// card or rocBLAS build runs the default. The tool checked each solution against the default's output at ~25
    /// shapes per bucket (relative L2 <= 5e-5, within 1 FP16 step of the largest output).  kind 0: scores, 1: values.
    /// Returns false where the caller runs the default (cuBLAS / hipBLAS) call.
    bool att_tuned(int kind, int P, int nt, int ldp, int H, int HD, int G, float alpha, const __half* A, const __half* B,
                   __half* C) {
#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
        struct Table { std::vector<std::pair<int, int>> rows[2]; rocblas_handle rb = nullptr; bool on = false; };
        static Table t = [] {
            Table r;
            const char* path = std::getenv("STRATA_Q36_ATT_TUNING");
            if (!path || !*path) return r;
            std::ifstream f(path);
            char rver[128] = {0};
            hipDeviceProp_t prop{};
            if (!f || rocblas_get_version_string(rver, sizeof rver) != rocblas_status_success ||
                hipGetDeviceProperties(&prop, 0) != hipSuccess) {
                std::fprintf(stderr, "slenderengine: STRATA_Q36_ATT_TUNING: cannot read %s; default kernels\n", path);
                return r;
            }
            std::string dev(prop.gcnArchName), line, arch, ver;
            if (const auto k = dev.find(':'); k != std::string::npos) dev.resize(k);
            bool header = false;
            while (std::getline(f, line)) {
                if (const auto h = line.find('#'); h != std::string::npos) line.resize(h);
                std::istringstream in(line);
                std::string a, b, c;
                if (!(in >> a)) continue;
                if (!header) {
                    if (a != "STRATA_Q36_ATT_TUNING_V1" || !(in >> arch >> ver) || arch != dev || ver != rver) {
                        std::fprintf(stderr, "slenderengine: STRATA_Q36_ATT_TUNING: %s was made for %s / rocBLAS %s, this is "
                                     "%s / %s; default kernels\n", path, arch.c_str(), ver.c_str(), dev.c_str(), rver);
                        return r;
                    }
                    header = true;
                    continue;
                }
                if (!(in >> b >> c) || (a != "s" && a != "v")) continue;
                r.rows[a == "v"].push_back({std::atoi(b.c_str()), c == "default" ? 0 : std::atoi(c.c_str())});
            }
            for (auto& v : r.rows) std::sort(v.begin(), v.end());
            if (!header || rocblas_create_handle(&r.rb) != rocblas_status_success) return r;
            r.on = true;
            std::fprintf(stderr, "slenderengine: attention GEMM table %s: %zu scores rows, %zu values rows\n", path,
                         r.rows[0].size(), r.rows[1].size());
            return r;
        }();
        if (!t.on) return false;
        const auto& rows = t.rows[kind];
        const auto it = std::lower_bound(rows.begin(), rows.end(), std::make_pair(P, INT32_MIN));
        if (it == rows.end() || !it->second) return false;
        const int sol = it->second;
        static std::map<std::tuple<int, int, int, int>, bool> can;   // (kind, P, nt, solution) -> rocBLAS's answer
        const float zero = 0.0f;
        const auto f16t = rocblas_datatype_f16_r;
        rocblas_set_stream(t.rb, st);
        auto call = [&](uint32_t flags) {
            if (kind == 0)
                return rocblas_gemm_strided_batched_ex(t.rb, rocblas_operation_transpose, rocblas_operation_none, P, nt, HD,
                    &alpha, A, f16t, HD, 0, B, f16t, H * HD, HD, &zero, C, f16t, ldp, (rocblas_stride) nt * ldp, C, f16t, ldp,
                    (rocblas_stride) nt * ldp, G, rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, sol, flags);
            return rocblas_gemm_strided_batched_ex(t.rb, rocblas_operation_none, rocblas_operation_none, HD, nt, P, &alpha,
                A, f16t, HD, 0, B, f16t, ldp, (rocblas_stride) nt * ldp, &zero, C, f16t, H * HD, HD, C, f16t, H * HD, HD, G,
                rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, sol, flags);
        };
        const auto key = std::make_tuple(kind, P, nt, sol);
        auto c = can.find(key);
        if (c == can.end())
            c = can.emplace(key, call(rocblas_gemm_flags_check_solution_index) == rocblas_status_success).first;
        return c->second && call(0) == rocblas_status_success;
#else
        (void) kind; (void) P; (void) nt; (void) ldp; (void) H; (void) HD; (void) G; (void) alpha; (void) A; (void) B; (void) C;
        return false;
#endif
    }
    /// The attention values GEMM (FP16 out): out [nt][H * HD] per query head of KV head kvh = V . P16 (the table's
    /// solution where STRATA_Q36_ATT_TUNING names one).
    void attn_values16(const __half* V, const __half* P16, __half* out, int P, int nt, int ldp, int H, int HD, int G) {
        const float one = 1.0f, zero = 0.0f;
        if (att_tuned(1, P, nt, ldp, H, HD, G, one, V, P16, out)) return;
        if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, HD, nt, P, &one, V, CUDA_R_16F, HD, 0, P16, CUDA_R_16F,
                                       ldp, (long long) nt * ldp, &zero, out, CUDA_R_16F, H * HD, HD, G, CUBLAS_COMPUTE_32F,
                                       CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "slenderengine: attention values GEMM failed\n");
            std::exit(1);
        }
    }
    __half* o16_buf = nullptr;
    size_t o16_n = 0;
    __half* ensure_o16(size_t n) {
        if (n > o16_n) {
            if (o16_buf) CK(cudaFree(o16_buf));
            o16_buf = dalloc_t<__half>(n);
            o16_n = n;
        }
        return o16_buf;
    }
    float *blk_ob = nullptr, *blk_mb = nullptr, *blk_lb = nullptr, *blk_m = nullptr, *blk_l = nullptr;
    size_t blk_rows = 0;
    void attn_prompt_blocked(size_t li, int T, int64_t p0) {
        const auto& g = m->g;
        const int H = (int) g.n_head, HKV = (int) g.n_head_kv, HD = (int) g.head_dim, G = H / HKV;
        const int P = (int) p0 + T, B = (int) kv_cells();
        if (blk_rows < (size_t) T * H) {
            for (float** p : {&blk_ob, &blk_mb, &blk_lb, &blk_m, &blk_l})
                if (*p) CK(cudaFree(*p));
            blk_rows = (size_t) T * H;
            blk_ob = dalloc(blk_rows * HD);
            blk_mb = dalloc(blk_rows); blk_lb = dalloc(blk_rows);
            blk_m = dalloc(blk_rows); blk_l = dalloc(blk_rows);
        }
        const float one = 1.0f, zero = 0.0f, scale = 1.0f / sqrtf((float) HD);
        k_to_f16<<<grid1((int64_t) T * H * HD), kThreads, 0, st>>>(q, q16, (int64_t) T * H * HD);
        const KvTab kt = kvtab(li);
        // STRATA_Q36_SP_PREFILL: two blocks - the window [0, W) dense, then a compact block of the selected far pages and
        // the local cells (the 4096 before the chunk and the chunk); else the cells in blocks of B
        const int W = kvr_nwin * KvRam::kSeg;
        int sp_S = 0, sp_rp = 0, sp_nr = 0;
        bool sparse_pf = false;
        if (sp_pf && P > W) {
            sp_build_state(li, p0);
            const int ls = std::max(W, (int) ((p0 - sp_recent) / kSpPage * kSpPage));   // the local cells' start
            const int pb = W / kSpPage, n_cand = ls / kSpPage - pb;
            sp_rp = ls / kSpPage;
            sp_nr = (P - ls + kSpPage - 1) / kSpPage;
            const int cap = B / kSpPage - sp_nr;
            if (n_cand * kSpPage >= 8192 && sp_rp <= sp_built[li] && cap > 0) {
                sp_S = std::max(1, std::min(cap, (int) std::ceil(sp_pf_frac * n_cand)));
                const int R = std::min(16, T) * G, stride = std::max(1, T / 16);
                k_sp_score_pf<<<dim3(n_cand, HKV), 256, 0, st>>>(q, H, HKV, R, stride, d_sp_stab + li * (size_t) kvr_nseg, pb,
                                                                  n_cand, sp_score);
                k_sp_select<<<HKV, 1024, 0, st>>>(sp_score, n_cand, sp_S, pb, sp_sel);
                sparse_pf = true;
            }
        }
        const int n_blocks = sparse_pf ? 2 : (P + B - 1) / B;
        for (int bi = 0; bi < n_blocks; ++bi) {
            int b0 = bi * B;
            int Pb = std::min(B, P - b0);
            if (sparse_pf) {
                b0 = bi == 0 ? 0 : sp_rp * kSpPage - sp_S * kSpPage;   // (the compact block's causal origin)
                Pb = bi == 0 ? W : (sp_S + sp_nr) * kSpPage;
            }
            const int ldp = (Pb + 7) / 8 * 8;
            const int tq = (int) std::max<int64_t>(1, std::min<int64_t>(T, (int64_t) (kAttScoreFloats / ((size_t) H * ldp))));
            if (sparse_pf && bi == 1) {
                k_sp_gather_f16<<<dim3(sp_S + sp_nr, HKV), 256, 0, st>>>(kt, sp_sel, sp_S, sp_rp, sp_nr, HKV, kv_qb(), k16, v16,
                                                                         r6_on ? r6_sealed : 0);
            } else {
                KvTab kb = kt;   // a block past the window: its host segments staged in VRAM first (see stage_copy)
                if (b0 >= kvr_nwin * KvRam::kSeg) {
                    const int s0 = b0 / KvRam::kSeg, s1 = (b0 + Pb + KvRam::kSeg - 1) / KvRam::kSeg;
                    stage_copy(li, s0, s1);
                    kb = stage_tab(s0);
                }
                k_kv_q8_f16_tab<<<grid1((int64_t) HKV * Pb * HD), kThreads, 0, st>>>(kb, k16, v16, b0, Pb, HD, HKV, kv_qb());
            }
            const size_t kv_head = (size_t) Pb * HD;
            pmark("blocked attention: gather / stage / FP16 copies");
            if (att16_on()) {   // FP16-out GEMMs: the block normalized in the softmax, l_b put back after the values
                __half* o16b = ensure_o16((size_t) T * H * HD);
                for (int t0 = 0; t0 < T; t0 += tq) {
                    const int nt = std::min(tq, T - t0);
                    for (int kvh = 0; kvh < HKV; ++kvh) {
                        if (att_tuned(0, Pb, nt, ldp, H, HD, G, scale, k16 + (size_t) kvh * kv_head,
                                      q16 + ((size_t) t0 * H + kvh * G) * HD, att_p16 + (size_t) kvh * G * nt * ldp))
                            continue;
                        if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, Pb, nt, HD, &scale, k16 + (size_t) kvh * kv_head,
                                CUDA_R_16F, HD, 0, q16 + ((size_t) t0 * H + kvh * G) * HD, CUDA_R_16F, H * HD, HD, &zero,
                                att_p16 + (size_t) kvh * G * nt * ldp, CUDA_R_16F, ldp, (long long) nt * ldp, G,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                            std::fprintf(stderr, "slenderengine: attention scores GEMM failed\n");
                            std::exit(1);
                        }
                    }
                    pmark("blocked attention: scores GEMM");
                    if (att_fast_on())
                        k_attn_softmax16_h8_blk<<<dim3(nt, H), 256, 0, st>>>(att_p16, ldp, nt, Pb, b0, (int) p0 + t0,
                                                                             blk_mb + (size_t) t0 * H, blk_lb + (size_t) t0 * H);
                    else
                    k_attn_softmax16_h_blk<<<dim3(nt, H), kThreads, 0, st>>>(att_p16, ldp, nt, Pb, b0, (int) p0 + t0,
                                                                             blk_mb + (size_t) t0 * H, blk_lb + (size_t) t0 * H);
                    pmark("blocked attention: softmax");
                    for (int kvh = 0; kvh < HKV; ++kvh)
                        attn_values16(v16 + (size_t) kvh * kv_head, att_p16 + (size_t) kvh * G * nt * ldp,
                                      o16b + ((size_t) t0 * H + kvh * G) * HD, Pb, nt, ldp, H, HD, G);
                    pmark("blocked attention: values GEMM");
                }
                k_h2f_rows<<<grid1((int64_t) T * H * HD), kThreads, 0, st>>>(o16b, blk_lb, blk_ob, HD, (int64_t) T * H * HD);
                k_attn_blk_merge<<<T * H, HD, 0, st>>>(att, blk_ob, blk_m, blk_l, blk_mb, blk_lb, HD, bi == 0);
                pmark("blocked attention: merge");
                continue;
            }
            if (fa_ok()) {   // the fused kernel: the block's unnormalized output and its row stats
                k_fa_prompt<false><<<dim3((T + kFaQ - 1) / kFaQ, HKV), 256, 0, st>>>(q16, k16, v16, T, H, Pb, Pb, b0, (int) p0,
                                                                                      scale, nullptr, blk_ob, blk_mb, blk_lb);
                k_attn_blk_merge<<<T * H, HD, 0, st>>>(att, blk_ob, blk_m, blk_l, blk_mb, blk_lb, HD, bi == 0);
                continue;
            }
            for (int t0 = 0; t0 < T; t0 += tq) {
                const int nt = std::min(tq, T - t0);
                for (int kvh = 0; kvh < HKV; ++kvh) {
                    const __half* Kh = k16 + (size_t) kvh * kv_head;
                    const __half* Qh = q16 + ((size_t) t0 * H + kvh * G) * HD;
                    float* Sh = att_s + (size_t) kvh * G * nt * ldp;
                    if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, Pb, nt, HD, &one, Kh, CUDA_R_16F, HD, 0, Qh,
                                                   CUDA_R_16F, H * HD, HD, &zero, Sh, CUDA_R_32F, ldp, (long long) nt * ldp, G,
                                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                        std::fprintf(stderr, "slenderengine: attention scores GEMM failed\n");
                        std::exit(1);
                    }
                }
                // the slice's rows (t0 ..) of the block stats: mb / lb at row (t0 + t) * H + h
                k_attn_softmax16_blk<<<dim3(nt, H), kThreads, 0, st>>>(att_s, att_p16, ldp, nt, Pb, b0, (int) p0 + t0, scale,
                                                                       blk_mb + (size_t) t0 * H, blk_lb + (size_t) t0 * H);
                for (int kvh = 0; kvh < HKV; ++kvh) {
                    const __half* Vh = v16 + (size_t) kvh * kv_head;
                    const __half* Sh = att_p16 + (size_t) kvh * G * nt * ldp;
                    float* Oh = blk_ob + ((size_t) t0 * H + kvh * G) * HD;
                    if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, HD, nt, Pb, &one, Vh, CUDA_R_16F, HD, 0, Sh,
                                                   CUDA_R_16F, ldp, (long long) nt * ldp, &zero, Oh, CUDA_R_32F, H * HD, HD, G,
                                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                        std::fprintf(stderr, "slenderengine: attention values GEMM failed\n");
                        std::exit(1);
                    }
                }
            }
            k_attn_blk_merge<<<T * H, HD, 0, st>>>(att, blk_ob, blk_m, blk_l, blk_mb, blk_lb, HD, bi == 0);
        }
        k_attn_blk_end<<<T * H, HD, 0, st>>>(att, blk_l, gate, HD);
    }

    /// One layer for T rows: x (the residual) += mixer(h); then MoE; x += moe; `hout` = rms(x) * wn (the next norm).
    /// `li` indexes the layer's state; positions *dpos .. + T - 1 (device), p0 the same on the host (eager grids);
    /// `verify`: a verify window - the GDN state is read, not written (commit() writes it for the kept rows).
    /// MM1: a delta-net (GDN) layer's mixer, to y (moved out of layer() unchanged)
    void mix_gdn(const Layer& L, size_t li, int T, int64_t p0, const int32_t* dpos, bool graph_mode, bool verify) {
        const auto& g = m->g;
        [[maybe_unused]] const int N = (int) g.n_embd, Kp = (int) m->top_k, FF = (int) g.n_ff, FS = (int) g.n_ff_shexp;
        [[maybe_unused]] const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, D = (int) g.ssm_state_size;
        [[maybe_unused]] const int C = (int) g.ssm_conv_channels;
        [[maybe_unused]] const int H = (int) g.n_head, HKV = (int) g.n_head_kv, HD = (int) g.head_dim;
        float* qkv_b = verify ? v_qkv[li] : qkv;
        float* hc_b = verify ? v_hc[li] : hc;
        float* al_b = verify ? v_alpha[li] : alpha;
        float* be_b = verify ? v_beta[li] : beta;
        prep_in(T);
        apply(L.qkv, xq, qkv_b, T);
        apply(L.zg, xq, z, T);
        if (T <= kGemmT) {
            k_gdn_ab<<<dim3(rows8(2 * HV), T), kThreads, 0, st>>>(L.alpha, L.beta, h, L.dt, L.ssm_a, al_b, be_b, N,
                                                                  HV);
        } else {
            static const bool sg8 = [] { const char* v = std::getenv("STRATA_Q36_SGEMM8"); return v && v[0] == '1'; }();
            // P-1: alpha and beta in one pass when k_sgemm_nt would not split K (T >= 2048 here: 128+ blocks)
            if (sg8 && HV == 32 && N % 16 == 0 && (T + 15) / 16 >= 128) {
                k_sgemm_ab<<<dim3(1, (T + 15) / 16), 256, 0, st>>>(L.alpha, L.beta, h, al_b, be_b, N, T);
            } else {
                f32mm(L.alpha, h, al_b, N, HV, T);
                f32mm(L.beta, h, be_b, N, HV, T);
            }
            k_gdn_gb<<<grid1((int64_t) HV * T), kThreads, 0, st>>>(al_b, L.dt, L.ssm_a, be_b, HV, T);
        }
        pmark("delta-net: qkv / z / a / b projections");
        if (rows_mode) {   // batch rows: a slot's rows (one, or a verify window's two) in sequence on its own state
            k_conv_seq<<<dim3(C / 128, rows_G), 128, 0, st>>>(nullptr, qkv_b, L.conv, hc_b, C, 2 * HK, m->eps, 1,
                                                              !verify, d_conv_tab + li * n_sess, d_gslot, d_grow0, d_gcnt);
            k_gdn_seq<<<dim3(HV, rows_G), dim3(128, 4), 0, st>>>(nullptr, hc_b, C, al_b, be_b, z, L.ssm_norm, m->eps,
                                                                 gdn_y, HK, HV, 1, !verify, d_S_tab + li * n_sess,
                                                                 d_gslot, d_grow0, d_gcnt);
        } else {
            // one token, a window or a chunk: the same kernels (every token in one launch each), so a decode step and a
            // verify window compute bitwise the same rows and the MTP's greedy text is the plain greedy text.  (Strata's
            // fused single-token kernels are not used here: fused_gdn_conv_l2's 4-tap sum contracts into FMAs
            // differently from k_conv_seq's, a 1-ulp difference in h that the Q8_1 activation rounding can turn into a
            // flipped near-tie later; with them the KL is the same, 1.05x / 0.81x the floor, but MTP would not be exact.)
            // a prompt chunk: tiles of kConvTile tokens side by side (tile mode); else one block per head walks the tokens
            const int tiles = (fast_k && T > kGemmT && !verify) ? (T + kConvTile - 1) / kConvTile : 1;
            k_conv_seq<<<dim3(C / 128, tiles), 128, 0, st>>>(conv[li], qkv_b, L.conv, hc_b, C, 2 * HK, m->eps, T, !verify);
            pmark("delta-net: conv + q/k norm");
            if (T > kGemmT && !verify) {   // a prompt chunk: the column-split delta rule, then the norm
                const int nblk = (T + kGcC - 1) / kGcC;
#if !defined(STRATA_USE_HIP)
                if (gdn_tc_on() && D == 128 && att_s != nullptr &&
                    q36tc::run(S[li], hc_b, C, al_b, be_b, gdn_y, HK, HV, T, gdn_vmap(HK, HV), att_s, kAttScoreFloats * 4, st)) {
                    // R2: the tensor-core scan (att_s is free in a delta-net layer: its scratch)
                } else
#endif
                if (gdn_chunk_on() && D == 128 && att_s != nullptr && (size_t) nblk * HV * kGcPer <= kAttScoreFloats) {
                    // STRATA_Q36_GDN_CHUNK: blocks of kGcC tokens (att_s is free in a delta-net layer: scratch)
#if defined(STRATA_USE_HIP)
                    k_gdn_chunk_prep<<<dim3(nblk, HV), 256, 0, st>>>(hc_b, C, al_b, be_b, att_s, HK, HV, T);
#else
                    k_gdn_chunk_prep<<<dim3(nblk, HV), 256, kGcPrepSmem, st>>>(hc_b, C, al_b, be_b, att_s, HK, HV, T);
#endif
                    pmark("delta-net: chunk prep (W, P)");
                    k_gdn_chunk_scan<<<dim3(HV, 4), 256, 0, st>>>(S[li], hc_b, C, att_s, gdn_y, HK, HV, T);
                } else
                {
                    static const int cg = [] { const char* v = std::getenv("STRATA_Q36_GDN_COLS"); return v ? std::atoi(v) : 4; }();
                    if (cg == 16)
                        k_gdn_seq_cols<16><<<dim3(HV, 16), dim3(8, 16), 0, st>>>(S[li], hc_b, C, al_b, be_b, gdn_y, HK, HV, T);
                    else if (cg == 8)
                        k_gdn_seq_cols<8><<<dim3(HV, 8), dim3(16, 16), 0, st>>>(S[li], hc_b, C, al_b, be_b, gdn_y, HK, HV, T);
                    else
                        k_gdn_seq_cols<<<dim3(HV, kGdnColGroups), dim3(128 / kGdnColGroups, 16), 0, st>>>(S[li], hc_b, C,
                                                                                al_b, be_b, gdn_y, HK, HV, T);
                }
                pmark("delta-net: recurrence (k_gdn_seq_cols)");
                k_gdn_norm<<<dim3(HV, T), 128, 0, st>>>(gdn_y, z, L.ssm_norm, m->eps, gdn_y, HV);
            } else {   // decode, verify windows and commits: one kernel, so a window's rows are a decode step's rows
                k_gdn_seq<<<HV, dim3(128, 4), 0, st>>>(S[li], hc_b, C, al_b, be_b, z, L.ssm_norm, m->eps, gdn_y, HK, HV,
                                                       T, !verify);
            }
        }
        pmark("delta-net: gated norm (decode: + recurrence)");
        mm(L.ssm_out, gdn_y, y, T);
    }

    /// MM1: a Qwen3.6 gated full-attention layer's mixer, to y (moved out of layer() unchanged); false: the K / V
    /// only pass (kv_only_pass) stopped after k_attn_prep, and layer() returns at once
    bool mix_qattn(const Layer& L, size_t li, int T, int64_t p0, const int32_t* dpos, bool graph_mode, bool verify) {
        const auto& g = m->g;
        [[maybe_unused]] const int N = (int) g.n_embd, Kp = (int) m->top_k, FF = (int) g.n_ff, FS = (int) g.n_ff_shexp;
        [[maybe_unused]] const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, D = (int) g.ssm_state_size;
        [[maybe_unused]] const int C = (int) g.ssm_conv_channels;
        [[maybe_unused]] const int H = (int) g.n_head, HKV = (int) g.n_head_kv, HD = (int) g.head_dim;
        prep_in(T);
        apply(L.wq, xq, qg, T);
        apply(L.wk, xq, kx, T);
        apply(L.wv, xq, vx, T);
        RowSel rs;
        if (rows_mode) {
            rs.cell = d_rcell;
            rs.slot = d_rslot;
            rs.delta = d_rdelta;
            rs.kc = d_kc_tab + li * n_sess;
            rs.vc = d_vc_tab + li * n_sess;
        }
        if (kvq8())
            k_attn_prep<int8_t><<<dim3(H + HKV, T), kThreads, 0, st>>>(qg, kx, vx, L.q_norm, L.k_norm, q, gate,
                rows_mode ? nullptr : (int8_t*) kc[li], rows_mode ? nullptr : (int8_t*) vc[li], H, HKV, HD, m->n_rot,
                dpos, ctx, m->rope_base, m->eps, d_delta, mtab_now, rs, kv_qb(), rows_mode ? KvTab() : kvtab(li));
        else if (kv16())
            k_attn_prep<__half><<<dim3(H + HKV, T), kThreads, 0, st>>>(qg, kx, vx, L.q_norm, L.k_norm, q, gate,
                rows_mode ? nullptr : (__half*) kc[li], rows_mode ? nullptr : (__half*) vc[li], H, HKV, HD, m->n_rot,
                dpos, ctx, m->rope_base, m->eps, d_delta, mtab_now, rs);
        else
            k_attn_prep<float><<<dim3(H + HKV, T), kThreads, 0, st>>>(qg, kx, vx, L.q_norm, L.k_norm, q, gate,
                rows_mode ? nullptr : kc[li], rows_mode ? nullptr : vc[li], H, HKV, HD, m->n_rot, dpos, ctx,
                m->rope_base, m->eps, d_delta, mtab_now, rs);
        // WK1 (STRATA_Q36_MTP_KVONLY=1): the MTP block's prompt pass needs only the K / V cells k_attn_prep just
        // wrote (the same projections and kernel as the full pass): no attention, output projection, residual or MoE
        if (kv_only_pass) return false;
        if (T > kGemmT) {
            // a prompt chunk: scores = Q K^T and out = P V as FP16 GEMMs (FP32 accumulation, FP32 scores) per KV
            // head (its query heads one strided batch over the shared K / V), the causal softmax in between writing
            // FP16 probabilities; the queries in slices whose scores fit
            const int P = (int) p0 + T;
            if (kvr_on && P > (fa2seg() > 0 ? kvr_nwin * KvRam::kSeg : (int) kv_cells())) {   // KV_RAM past the FP16 operands' room: blocks of it
                attn_prompt_blocked(li, T, p0);
            } else {
            const int ldp = (P + 7) / 8 * 8;
            const int tq = (int) std::max<int64_t>(1, std::min<int64_t>(T, (int64_t) (kAttScoreFloats / ((size_t) H * ldp))));
            const int G = H / HKV;
            const float one = 1.0f, zero = 0.0f;
            // f16 cache: the GEMMs read its cells in place (a KV head's cells are contiguous, ctx rows apart per head)
            const bool in_place = kv16();
            if (kvq8() && fa2seg() > 0) {
                // (R5: copied a segment at a time below; R7: through the KV_RAM table)
            } else if (kvq8() && kvr_on && att_fast_on() && HD % 8 == 0 && kv_qb() % 8 == 0)
                k_kv_q8_f16_tab8<<<grid1((int64_t) HKV * P * HD / 8), kThreads, 0, st>>>(kvtab(li), k16, v16, 0, P, HD,
                                                                                          HKV, kv_qb());
            else if (kvq8() && kvr_on)
                k_kv_q8_f16_tab<<<grid1((int64_t) HKV * P * HD), kThreads, 0, st>>>(kvtab(li), k16, v16, 0, P, HD, HKV,
                                                                                     kv_qb());
            else if (kvq8() && fa2q8_on()) {
                // (FA2 reads the 8-bit cells itself)
            } else if (kvq8() && fa2seg() > 0) {
                // (R5: copied a segment at a time below)
            } else if (kvq8())
                k_kv_q8_f16<<<grid1((int64_t) HKV * P * HD), kThreads, 0, st>>>((const int8_t*) kc[li],
                    (const int8_t*) vc[li], k16, v16, ctx, P, HD, HKV, kv_qb());
            else if (!in_place)
                k_kv_f16<<<grid1((int64_t) HKV * P * HD), kThreads, 0, st>>>(kc[li], vc[li], k16, v16, ctx, P, HD, HKV);
            const __half* kbase = in_place ? (const __half*) kc[li] : k16;
            const __half* vbase = in_place ? (const __half*) vc[li] : v16;
            const size_t kv_head = in_place ? (size_t) ctx * HD : (size_t) P * HD;
            k_to_f16<<<grid1((int64_t) T * H * HD), kThreads, 0, st>>>(q, q16, (int64_t) T * H * HD);
            pmark("prompt attention: q / k / v projections, prep, FP16 copies");
            static const bool fa2_check = std::getenv("STRATA_Q36_FA2_CHECK") != nullptr;
            std::vector<float> fa2_out;
            if (oracle() == 1) {   // TO2 (a): no attention kernels (att left as it is)
            } else if (fa2_ok()) {   // STRATA_Q36_FA2: tensor cores, online softmax (then gated by k_gate_mul)
#if !defined(STRATA_USE_HIP)
                if (fa2q8_on())
                    k_fa2_prompt<true><<<dim3((T + fa2::Q - 1) / fa2::Q, HKV), 256, fa2::kSmem, st>>>(q16, nullptr, nullptr, T,
                        H, ctx, (int) p0, 1.0f / sqrtf((float) HD), att, (const int8_t*) kc[li], (const int8_t*) vc[li], kv_qb());
                else if (fa2seg() > 0) {   // R5: segments, each copied to FP16 then attended, the state carried
                    const int seg = fa2seg();
                    for (int lo = 0; lo < P; lo += seg) {
                        const int hi = std::min(P, lo + seg), n = hi - lo;
                        int ld = seg;
                        if (kvr_on) {   // R7: the segment's cells through the table (the same values), ld = n
                            k_kv_q8_f16_tab<<<grid1((int64_t) HKV * n * HD), kThreads, 0, st>>>(kvtab(li), k16, v16, lo, n, HD,
                                                                                                HKV, kv_qb());
                            ld = n;
                        } else {
                            k_kv_q8_f16_seg<<<grid1((int64_t) HKV * n * HD), kThreads, 0, st>>>((const int8_t*) kc[li],
                                (const int8_t*) vc[li], k16, v16, ctx, lo, n, seg, HD, HKV, kv_qb());
                        }
                        if (fa2q_on())   // P-1: two blocks a SM, the same bits
                            k_fa2q_prompt<<<dim3((T + fa2q::Q - 1) / fa2q::Q, HKV), 256, fa2q::kSmem, st>>>(q16, k16, v16, T, H, ld,
                                (int) p0, 1.0f / sqrtf((float) HD), att, lo, hi, (lo == 0 ? 1 : 0) | (hi >= P ? 2 : 0), fa2_sml);
                        else
                        k_fa2p_prompt<<<dim3((T + fa2p::Q - 1) / fa2p::Q, HKV), 256, fa2p::kSmem, st>>>(q16, k16, v16, T, H, ld,
                            (int) p0, 1.0f / sqrtf((float) HD), att, lo, hi, (lo == 0 ? 1 : 0) | (hi >= P ? 2 : 0), fa2_sml);
                    }
                } else if (fa2p_on() && fa2q_on())   // P-1
                    k_fa2q_prompt<<<dim3((T + fa2q::Q - 1) / fa2q::Q, HKV), 256, fa2q::kSmem, st>>>(q16, kbase, vbase, T, H,
                        (int) (kv_head / HD), (int) p0, 1.0f / sqrtf((float) HD), att);
                else if (fa2p_on())   // R3
                    k_fa2p_prompt<<<dim3((T + fa2p::Q - 1) / fa2p::Q, HKV), 256, fa2p::kSmem, st>>>(q16, kbase, vbase, T, H,
                        (int) (kv_head / HD), (int) p0, 1.0f / sqrtf((float) HD), att);
                else
                    k_fa2_prompt<<<dim3((T + fa2::Q - 1) / fa2::Q, HKV), 256, fa2::kSmem, st>>>(q16, kbase, vbase, T, H,
                        (int) (kv_head / HD), (int) p0, 1.0f / sqrtf((float) HD), att);
                CK(cudaGetLastError());
                if (fa2_check) {   // STRATA_Q36_FA2_CHECK: the GEMM path below too, compared
                    fa2_out.resize((size_t) T * H * HD);
                    CK(cudaMemcpyAsync(fa2_out.data(), att, fa2_out.size() * 4, cudaMemcpyDeviceToHost, st));
                    CK(cudaStreamSynchronize(st));
                }
#endif
            }
            if (fa2_ok() && !fa2_check) {   // (k_gate_mul is inside the GEMM path's block below)
                k_gate_mul<<<grid1((int64_t) T * H * HD), kThreads, 0, st>>>(att, gate, (int64_t) T * H * HD);
            } else if (fa_ok()) {   // STRATA_Q36_FA: the fused kernel (the gate in its epilogue)
                k_fa_prompt<true><<<dim3((T + kFaQ - 1) / kFaQ, HKV), 256, 0, st>>>(q16, kbase, vbase, T, H, P,
                    (int) (kv_head / HD), 0, (int) p0, 1.0f / sqrtf((float) HD), gate, att, nullptr, nullptr);
            } else if (att16_on()) {   // STRATA_Q36_ATT_F16: both GEMMs FP16 out (FP32 compute), the scale in alpha
                const float sc = 1.0f / sqrtf((float) HD);
                __half* o16b = ensure_o16((size_t) T * H * HD);
                for (int t0 = 0; t0 < T; t0 += tq) {
                    const int nt = std::min(tq, T - t0);
                    // STRATA_Q36_ATT_FAST: the cells this slice's last row sees (the rest were masked to 0 anyway)
                    const int Ps = att_fast_on() ? (int) std::min<int64_t>(P, p0 + t0 + nt) : P;
                    for (int kvh = 0; kvh < HKV; ++kvh) {
                        if (att_tuned(0, Ps, nt, ldp, H, HD, G, sc, kbase + (size_t) kvh * kv_head,
                                      q16 + ((size_t) t0 * H + kvh * G) * HD, att_p16 + (size_t) kvh * G * nt * ldp))
                            continue;
                        if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, Ps, nt, HD, &sc, kbase + (size_t) kvh * kv_head,
                                CUDA_R_16F, HD, 0, q16 + ((size_t) t0 * H + kvh * G) * HD, CUDA_R_16F, H * HD, HD, &zero,
                                att_p16 + (size_t) kvh * G * nt * ldp, CUDA_R_16F, ldp, (long long) nt * ldp, G,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                            std::fprintf(stderr, "slenderengine: attention scores GEMM failed\n");
                            std::exit(1);
                        }
                    }
                    pmark("prompt attention: scores GEMM");
                    if (att_fast_on())
                        k_attn_softmax16_h8<<<dim3(nt, H), 256, 0, st>>>(att_p16, ldp, nt, Ps, (int) p0 + t0);
                    else
                        k_attn_softmax16_h<<<dim3(nt, H), kThreads, 0, st>>>(att_p16, ldp, nt, P, (int) p0 + t0);
                    pmark("prompt attention: softmax");
                    for (int kvh = 0; kvh < HKV; ++kvh)
                        attn_values16(vbase + (size_t) kvh * kv_head, att_p16 + (size_t) kvh * G * nt * ldp,
                                      o16b + ((size_t) t0 * H + kvh * G) * HD, Ps, nt, ldp, H, HD, G);
                    pmark("prompt attention: values GEMM");
                }
                k_h2f_gate<<<grid1((int64_t) T * H * HD), kThreads, 0, st>>>(o16b, gate, att, (int64_t) T * H * HD);
            } else {
            for (int t0 = 0; t0 < T; t0 += tq) {
                const int nt = std::min(tq, T - t0);
                for (int kvh = 0; kvh < HKV; ++kvh) {
                    const __half* Kh = kbase + (size_t) kvh * kv_head;
                    const __half* Qh = q16 + ((size_t) t0 * H + kvh * G) * HD;
                    float* Sh = att_s + (size_t) kvh * G * nt * ldp;
                    if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, P, nt, HD, &one, Kh, CUDA_R_16F, HD,
                                                   0, Qh, CUDA_R_16F, H * HD, HD, &zero, Sh, CUDA_R_32F, ldp,
                                                   (long long) nt * ldp, G, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) !=
                        CUBLAS_STATUS_SUCCESS) {
                        std::fprintf(stderr, "slenderengine: attention scores GEMM failed\n");
                        std::exit(1);
                    }
                }
                k_attn_softmax16<<<dim3(nt, H), kThreads, 0, st>>>(att_s, att_p16, ldp, nt, P, (int) p0 + t0,
                                                                   1.0f / sqrtf((float) HD));
                for (int kvh = 0; kvh < HKV; ++kvh) {
                    const __half* Vh = vbase + (size_t) kvh * kv_head;
                    const __half* Sh = att_p16 + (size_t) kvh * G * nt * ldp;
                    float* Oh = att + ((size_t) t0 * H + kvh * G) * HD;
                    if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, HD, nt, P, &one, Vh, CUDA_R_16F, HD,
                                                   0, Sh, CUDA_R_16F, ldp, (long long) nt * ldp, &zero, Oh, CUDA_R_32F,
                                                   H * HD, HD, G, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) !=
                        CUBLAS_STATUS_SUCCESS) {
                        std::fprintf(stderr, "slenderengine: attention values GEMM failed\n");
                        std::exit(1);
                    }
                }
            }
            if (!fa2_out.empty()) {
                std::vector<float> ref(fa2_out.size());
                CK(cudaMemcpyAsync(ref.data(), att, ref.size() * 4, cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
                double md = 0, mr = 0;
                size_t at = 0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    const double d = std::fabs((double) ref[i] - fa2_out[i]);
                    if (d > md || d != d) { md = d; at = i; }
                    mr = std::max(mr, (double) std::fabs(ref[i]));
                }
                std::fprintf(stderr, "strata-q36 fa2 check: layer %zu T %d at %lld: max |diff| %.5f at row %zu head %zu (max |ref| %.3f; %f vs %f)\n",
                             li, T, (long long) p0, md, at / ((size_t) H * HD), at / HD % H, mr, ref[at], fa2_out[at]);
            }
            k_gate_mul<<<grid1((int64_t) T * H * HD), kThreads, 0, st>>>(att, gate, (int64_t) T * H * HD);
            }   // (the GEMM path)
            }   // (the unblocked prompt attention)
        } else {
            // split-K over 256-cell chunks; the chunk grid covers every cell a row can see (graph mode: the whole
            // context, past-the-end chunks return at once)
            const int rows_per = att_rows / H;
            for (int t0 = 0; t0 < T; t0 += rows_per) {
                const int nt = std::min(rows_per, T - t0);
                const int nc = graph_mode ? (graph_nc > 0 ? std::min(n_chunk, graph_nc) : n_chunk)
                                          : (int) std::min<int64_t>(n_chunk, (p0 + t0 + nt + kChunkCells - 1) / kChunkCells);
                int m_win = -1, m_bias = 0;   // the merge's sparse layout (STRATA_Q36_SPARSE)
                if (kvq8()) {
                    const int8_t* kq = rows_mode ? nullptr : (const int8_t*) kc[li];
                    const int8_t* vq = rows_mode ? nullptr : (const int8_t*) vc[li];
                    const KvTab kt = rows_mode ? KvTab() : kvtab(li);
                    // the KV-head-shared kernel: eager steps with enough chunks (graph mode: the grid is fixed)
                    const bool gqa_use = gqa_on() && kv_dot8() && !rows_mode && !graph_mode && nc >= gqa_min();
                    auto part = [&](const KvTab& tb, int c0, int c1) {   // chunks [c0, c1)
                        if (c1 <= c0) return;
                        if (gqa_use) {
                            k_attn_part_q8g<<<dim3(c1 - c0, HKV), 256, 0, st>>>(q, kq, vq, dpos, t0, nt, H, HKV, ctx,
                                1.0f / sqrtf((float) HD), n_chunk, pacc, pm, pl, kv_qb(), tb, c0, 0, 0);
                            return;
                        }
                        static const bool q8g = [] { const char* v = std::getenv("STRATA_Q36_ATT_Q8G"); return v && v[0] == '1'; }();
                        // D-1: from STRATA_Q36_ATT_Q8G_MIN (64) chunks only (at short contexts its grid is too small)
                        static const int q8g_min = [] { const char* v = std::getenv("STRATA_Q36_ATT_Q8G_MIN"); return v ? std::atoi(v) : 64; }();
                        if (q8g && kv_dot8() && H == 8 * HKV && c1 - c0 >= q8g_min) {   // R6: a block per (chunk, KV head), the same bits
                            static const bool tr = [] { const char* v = std::getenv("STRATA_Q36_ATT_TR"); return v && v[0] == '1'; }();
                            if (tr)   // D-2 SD6: the transposing butterfly for the 8 heads' scores (the same bits)
                                k_attn_part_q8g<true, true><<<dim3(c1 - c0, nt * HKV), kChunkCells, 0, st>>>(q, kq, vq, dpos, t0, H,
                                    HKV, ctx, 1.0f / sqrtf((float) HD), n_chunk, pacc, pm, pl, rs, kv_qb(), tb, c0);
                            else
                            k_attn_part_q8g<true><<<dim3(c1 - c0, nt * HKV), kChunkCells, 0, st>>>(q, kq, vq, dpos, t0, H, HKV,
                                ctx, 1.0f / sqrtf((float) HD), n_chunk, pacc, pm, pl, rs, kv_qb(), tb, c0);
                            return;
                        }
                        if (kv_dot8())
                            k_attn_part_q8<true><<<dim3(c1 - c0, nt * H), kChunkCells, 0, st>>>(q, kq, vq, dpos, t0, H, HKV,
                                ctx, 1.0f / sqrtf((float) HD), n_chunk, pacc, pm, pl, rs, kv_qb(), tb, c0);
                        else
                            k_attn_part_q8<false><<<dim3(c1 - c0, nt * H), kChunkCells, 0, st>>>(q, kq, vq, dpos, t0, H, HKV,
                                ctx, 1.0f / sqrtf((float) HD), n_chunk, pacc, pm, pl, rs, kv_qb(), tb, c0);
                    };
                    const int win_c = kvr_on ? kvr_nwin * (KvRam::kSeg / kChunkCells) : nc;
                    // sparse: the window's cells, the best-scored far pages and the recent cells (see sp_plan)
                    SpPlan sp;
                    if (!rows_mode && nc > win_c && sp_plan(p0 + t0 + nt, sp)) {
                        part(kt, 0, win_c);
                        k_sp_score<<<dim3(sp.n_cand, HKV), 256, 0, st>>>(q + (size_t) t0 * H * HD, nt, H, HKV,
                            d_sp_stab + li * (size_t) kvr_nseg, sp.pb, sp.n_cand, sp_score, sp_lm);
                        k_sp_select<<<HKV, 1024, 0, st>>>(sp_score, sp.n_cand, sp.S, sp.pb, sp_sel);
                        if (sp_lm) {   // the unselected pages as one estimated partial, in the last slot
                            k_sp_mark<<<HKV, 256, 0, st>>>(sp_sel, sp.S, sp.pb, sp.n_cand, sp_mark);
                            k_sp_tail<<<nt * H, 256, 0, st>>>(sp_lm, sp_mark, d_sp_stab + li * (size_t) kvr_nseg, sp.pb,
                                sp.n_cand, nt, H, HKV, n_chunk - 1, n_chunk, pacc, pm, pl);
                        }
                        k_sp_gather<<<dim3(sp.S + sp.nr, HKV), 256, 0, st>>>(kt, sp_sel, sp.S, sp.rp, HKV, kv_qb(), sp_cap,
                                                                                sp_ck, sp_cv, r6_on ? r6_sealed : 0);
                        const int cc = (p0 + t0 + nt + sp.bias + kChunkCells - 1) / kChunkCells;
                        if (gqa_use)
                            k_attn_part_q8g<<<dim3(cc, HKV), 256, 0, st>>>(q, sp_ck, sp_cv, dpos, t0, nt, H, HKV, sp_cap,
                                1.0f / sqrtf((float) HD), n_chunk, pacc, pm, pl, kv_qb(), KvTab(), 0, sp.bias, win_c);
                        else if (kv_dot8())
                            k_attn_part_q8<true><<<dim3(cc, nt * H), kChunkCells, 0, st>>>(q, sp_ck, sp_cv, dpos, t0, H, HKV,
                                sp_cap, 1.0f / sqrtf((float) HD), n_chunk, pacc, pm, pl, rs, kv_qb(), KvTab(), 0, sp.bias, win_c);
                        else
                            k_attn_part_q8<false><<<dim3(cc, nt * H), kChunkCells, 0, st>>>(q, sp_ck, sp_cv, dpos, t0, H, HKV,
                                sp_cap, 1.0f / sqrtf((float) HD), n_chunk, pacc, pm, pl, rs, kv_qb(), KvTab(), 0, sp.bias, win_c);
                        m_win = win_c;
                        m_bias = sp.bias;
                    } else if (!kvr_on || rows_mode || nc <= win_c) {
                        part(kt, 0, nc);
                    } else {   // KV_RAM past the window: the window's chunks, then the host cells in staged rounds
                        part(kt, 0, win_c);
                        const int cps = KvRam::kSeg / kChunkCells;   // chunks a segment
                        const int s_end = (nc + cps - 1) / cps;
                        for (int s0 = kvr_nwin; s0 < s_end; s0 += kvr_nwin) {
                            const int s1 = std::min(s_end, s0 + kvr_nwin);
                            stage_copy(li, s0, s1);
                            part(stage_tab(s0), s0 * cps, std::min(nc, s1 * cps));
                        }
                    }
                } else {
                    // f32 / f16: k_attn_part_g (a KV head's G query heads a block) from gf_min() chunks; in graph mode
                    // both run, each returning at once for the other's rows (the same bits either way)
                    const bool gf = gf_on() && H == kGfG * HKV;
                    const bool g_all = gf && graph_mode, g_eager = gf && !graph_mode && nc >= gf_min();
                    const int gmin = g_all ? gf_min() : 0;
                    const float sc_ = 1.0f / sqrtf((float) HD);
                    if (kv16()) {
                        const __half* k16 = rows_mode ? nullptr : (const __half*) kc[li];
                        const __half* v16 = rows_mode ? nullptr : (const __half*) vc[li];
                        if (!g_eager)
                            k_attn_part<__half><<<dim3(nc, nt * H), kChunkCells, 0, st>>>(q, k16, v16, dpos, t0, H, HKV, ctx,
                                sc_, n_chunk, pacc, pm, pl, rs, gmin);
                        if (g_all || g_eager)
                            k_attn_part_g<__half><<<dim3(nc, nt * HKV), kThreads, 0, st>>>(q, k16, v16, dpos, t0, H, HKV,
                                ctx, sc_, n_chunk, pacc, pm, pl, rs, gmin);
                    } else {
                        const float* k32 = rows_mode ? nullptr : kc[li];
                        const float* v32 = rows_mode ? nullptr : vc[li];
                        if (!g_eager)
                            k_attn_part<float><<<dim3(nc, nt * H), kChunkCells, 0, st>>>(q, k32, v32, dpos, t0, H, HKV, ctx,
                                sc_, n_chunk, pacc, pm, pl, rs, gmin);
                        if (g_all || g_eager)
                            k_attn_part_g<float><<<dim3(nc, nt * HKV), kThreads, 0, st>>>(q, k32, v32, dpos, t0, H, HKV,
                                ctx, sc_, n_chunk, pacc, pm, pl, rs, gmin);
                    }
                }
                pmark("attention: decode partials");
                k_attn_merge<<<nt * H, HD, 0, st>>>(pacc, pm, pl, gate, dpos, t0, H, n_chunk, att, rs, m_win, m_bias,
                                                    m_win >= 0 && sp_lm ? n_chunk - 1 : -1);
            }
        }
        pmark("attention: merge (decode) / prompt attention");
        mm(L.wo, att, y, T);
        return true;
    }

    void layer(const Layer& L, size_t li, int T, int64_t p0, const int32_t* dpos, bool graph_mode, bool verify,
               const float* wn, float* hout) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k, FF = (int) g.n_ff, FS = (int) g.n_ff_shexp;
        const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, D = (int) g.ssm_state_size;
        const int C = (int) g.ssm_conv_channels;
        const int H = (int) g.n_head, HKV = (int) g.n_head_kv, HD = (int) g.head_dim;
        cur_graph_mode = graph_mode;
        pmark("(between layers: the host reaching the next layer)");
        switch (L.mix) {
        case Mix::GDN: mix_gdn(L, li, T, p0, dpos, graph_mode, verify); break;
        case Mix::QwenAttn: if (!mix_qattn(L, li, T, p0, dpos, graph_mode, verify)) return; break;
        }
        pmark(L.attn ? "attention layer: projections + attention" : "delta-net: out projection");
        add_rms_post(L, T);
        // routed experts (one token: the router and the shared expert's gate in one product, the gate its last row)
        const bool one = T == 1;
        // a decode batch of up to 8 rows takes the router and the shared expert's gate in one product too (rows of 257) when the fused
        // router follows; the prompt chunks and the checks keep the separate products
        const bool ext = moe_ext(T);
        if (ext) f32mm(L.router_ext, h, logits_r, N, (int) g.n_expert + 1, T);
        else f32mm(L.router, h, logits_r, N, (int) g.n_expert, T);
        // the hybrid rows path: a batch of up to hybrid_t rows; when only the MTP block is hybrid, its every batch
        // (its prompt pass too: no staging buffers then)
        const bool hy_rows = hy_rows_at(li, T);
        const bool mmq_rows = !hy_rows && T > kGemmT && use_mmq;
        if (!(!mmq_rows && route_group(L, hy_rows ? hy[li].slot_of_d : nullptr, T, ext ? (int) g.n_expert + 1 : (int) g.n_expert)))
            K::native_router_topk(logits_r, ids, ewts, (int) g.n_expert, Kp, T, st);
        pmark("norm + router + top-k");
        const int64_t n_ent = (int64_t) T * Kp;
        const int32_t* prow = nullptr;
        if (hy_rows) {
            moe_hybrid_gpu(L, li, T);
        } else if (T > kGemmT && use_mmq && (oracle() == 2 || oracle() == 3)) {   // TO2 (b): no expert products
            if (oracle() == 2 && lhy(li)) {   // the stream still copied and waited for
                if (!lm_active) stream_take((int) li);
                else if (lm_first) lm_wbase = stream_take((int) li);
                if (!lm_active || lm_last) stream_done();
            }
            prow = nullptr;
        } else if (T > kGemmT && use_mmq) {
            // a prompt chunk: the experts on llama.cpp's MMQ (int8, the weights read once per expert): the entries
            // sorted by expert on the device, gate+up as one [2 FF] product per expert, SwiGLU, down into rows the
            // combine reads through entry -> sorted row
            const int ne = (int) g.n_expert;
            CK(cudaMemsetAsync(rcnt, 0, (size_t) ne * 4, st));
            k_route_count<<<grid1(n_ent), kThreads, 0, st>>>(ids, (int) n_ent, rcnt);
            k_route_scan<<<1, 32, 0, st>>>(rcnt, ne, rbounds, rcur, rmax);
            k_route_scatter<<<grid1(n_ent), kThreads, 0, st>>>(ids, (int) n_ent, Kp, rcur, ent_dst, ent_tok, rinv);
            CK(cudaMemcpyAsync(hpin + 10, rmax, 4, cudaMemcpyDeviceToHost, st));
            if (lhy(li)) CK(cudaMemcpyAsync(h_cnt + li * g.n_expert, rcnt, (size_t) ne * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            if (lhy(li))
                for (int x = 0; x < ne; ++x) hy[li].score[(size_t) x] += h_cnt[li * g.n_expert + x];
            if (lhy(li) && ehist_on()) ehist_add(h_cnt + li * g.n_expert, ne, T);
            const int64_t maxr = hpin[10];
            pmark("moe: routing sort + host sync");
            // layer-major prompts (STRATA_Q36_LM): a layer's streamed experts are taken by its first chunk of the
            // super-chunk and given back after its last
            const uint8_t* wbase = !lhy(li) ? L.blobs
                                 : !lm_active ? stream_take((int) li)
                                 : lm_first ? (lm_wbase = stream_take((int) li)) : lm_wbase;
            pmark("moe: waiting for the stream");
            if (q36moe_run_fn gm = q36_ggml_moe()) {   // SP1: the current llama.cpp's MUL_MAT_ID (outputs in entry order)
                Q36MoeArgs ga{1, L.L.gu_type, L.L.d_type, wbase, wbase + L.L.down_off, 0, 0, L.stride, ne, N, FF, Kp,
                              (int64_t) T, h, ids, mq_gu, mq_h, eparts};
                CK(cudaStreamSynchronize(st));
                if (gm(&ga) != 0) { std::fprintf(stderr, "slenderengine: STRATA_Q36_GGML_MOE: the expert product failed\n"); std::exit(1); }
                pmark("moe: experts (ggml MUL_MAT_ID)");
                if (lhy(li) && (!lm_active || lm_last)) stream_done();
                prow = nullptr;
            } else {
            // TP3 (STRATA_Q36_QSCATTER=1): each token's h quantized once and stored at its entries' sorted rows (rinv: the
            // inverse of ent_tok), not once per entry: the same bytes
            static const bool qscatter = [] { const char* v = std::getenv("STRATA_Q36_QSCATTER"); return v && v[0] == '1'; }();
            if (qscatter) MMQ::quantize_scatter(h, rinv, ent_tok, mq_x, L.L.gu_type, N, N, T, Kp, st);
            else MMQ::quantize(h, ent_tok, mq_x, L.L.gu_type, N, N, n_ent, st);
            dm_q_type = -1;   // (SP9: mq_x now holds the experts' rows)
            MMQ::Product gu;
            gu.w = wbase; gu.type = L.L.gu_type; gu.w_rows = 2 * FF; gu.w_cols = N; gu.expert_bytes = L.stride;
            gu.n = ne; gu.xq = mq_x; gu.bounds = rbounds; gu.ids = ident; gu.total_rows = n_ent; gu.max_rows = maxr;
            gu.dst = mq_gu; gu.ld_dst = 2 * FF;
            mctx->run(gu, st);
            pmark("moe: quantize + gate/up MMQ");
            static const bool swq = [] { const char* v = std::getenv("STRATA_Q36_SWQ"); return v && v[0] == '1'; }();
            if (const int lay = swq && FF % 4 == 0 ? swq_layout(L.L.d_type) : 0) {   // TP2: one pass, the same bytes
                q36_swiglu_q8mmq(mq_gu, mq_hq, n_ent, FF, lay, st);
            } else {
                MMQ::swiglu(mq_gu, mq_h, n_ent, FF, false, st);
                MMQ::quantize(mq_h, nullptr, mq_hq, L.L.d_type, FF, FF, n_ent, st);
            }
            MMQ::Product dn;
            dn.w = wbase + L.L.down_off; dn.type = L.L.d_type; dn.w_rows = N; dn.w_cols = FF;
            dn.expert_bytes = L.stride; dn.n = ne; dn.xq = mq_hq; dn.bounds = rbounds; dn.ids = ident;
            dn.total_rows = n_ent; dn.max_rows = maxr; dn.dst = eparts; dn.ld_dst = N;
            mctx->run(dn, st);
            pmark("moe: swiglu + down MMQ");
            if (lhy(li) && (!lm_active || lm_last)) stream_done();
            prow = rinv;
            }
        } else {
            group_entries(L, nullptr, T);
            if (!xq_post) quant(h, N, T, xq);   // the experts' and the shared expert's input
            K::native_expert_grouped(L.L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                                     std::min<int64_t>(n_ent, g.n_expert), n_ent, xq, escr, eparts, st);
        }
        pmark("routed experts (incl. waiting for the stream)");
        // the shared expert, scaled by sigmoid(w . h)
        if (T > kGemmT) {
            to_f16(h, (int64_t) N * T);
            dm_x = h;              // (SP9: the shared expert's input)
            dm_q_type = -1;
        }
        if (T <= kGemmT) {
            if (!shared_gu(L, T)) {
                apply(L.sh_gate, xq, sg, T);
                apply(L.sh_up, xq, su, T);
                K::native_swiglu_quantize_q8_1(sg, su, q8, FS, T, st);   // SwiGLU and its q8_1 image in one launch
            }
            mmq(L.sh_down, q8, sy, T);
        } else {
            apply(L.sh_gate, xq, sg, T);
            apply(L.sh_up, xq, su, T);
            k_swiglu<<<grid1((int64_t) T * FS), kThreads, 0, st>>>(sg, su, shh, (int64_t) T * FS);
            mm(L.sh_down, shh, sy, T);
        }
        if (!ext) f32mm(L.sh_gate_inp, h, sgate, N, 1, T);
        if (lphase == 1) return;   // ROWS-SPLIT: layer_post later (prow is null: T <= kGemmT)
        layer_post(li, T, hy_rows, prow, ext, wn, hout);
    }
    /// The router and the shared expert's gate in one product (see layer())
    bool moe_ext(int T) const {
        const auto& g = m->g;
        const int Kp = (int) m->top_k;
        return T == 1 || (fast_k && std::getenv("STRATA_Q36_NO_EXT") == nullptr && !verify_k && T <= kGemmT && g.n_expert == 256 && Kp == 8);
    }
    /// layer(): the hybrid rows path (a batch of up to hybrid_t rows; when only the MTP block is hybrid, its every batch)
    bool hy_rows_at(size_t li, int T) const { return lhy(li) && (T <= hybrid_t || !main_hybrid); }
    /// layer()'s end: the CPU pool's experts merged (the handoff wait), then the combine, the shared expert's gate, the
    /// residual add and the next norm in one launch
    void layer_post(size_t li, int T, bool hy_rows, const int32_t* prow, bool ext, const float* wn, float* hout) {
        const auto& g = m->g;
        if (hy_rows) moe_hybrid_cpu(li, T);   // the CPU pool's experts (while the GPU runs the rest), merged
        moe_end(T, prow, sy, ext ? logits_r + g.n_expert : sgate, wn, hout, ext ? (int) g.n_expert + 1 : 1);
        pmark("shared expert + combine");
    }

    /// STRATA_Q36_LM=1 (opt-in): layer-major prompts. A prompt's full chunks run in super-chunks of up to
    /// STRATA_Q36_LM_CHUNKS (4) chunks: every layer over all of a super-chunk's chunks before the next layer, so each
    /// layer's experts cross PCIe once per super-chunk instead of once per chunk (the chunk-major order streamed all
    /// 18.7 GiB of experts for every 2048 tokens). Within a layer the chunks run in order, so the recurrent state and the
    /// cache see what the chunk-major order gives them: the same arithmetic. The super-chunk's residual and normed rows
    /// live in lm_X / lm_H. The MTP block's pass over the prompt runs the same way.
    bool lm_on = false, lm_active = false, lm_first = false, lm_last = false;
    int lm_chunks = 4;
    /// STRATA_Q36_LM_TAIL=1: the prompt's last super-chunk may take one chunk more than lm_chunks for a partial last
    /// chunk (a prompt of whole super-chunks plus a tail read the tail chunk-major: every expert streamed again, ~1.2 s).
    /// With CKPT the checkpoint is then taken inside the layer-major pass (each delta-net layer's state copied as the
    /// layer passes the checkpoint's chunk boundary), so the server reads a prompt in one call instead of two.
    bool lm_tail = false;
    int lm_ck_chunk = -1;                // forward_lm: copy the states after this many chunks of the super-chunk
    int64_t ck_req = -1;                 // process(): the absolute position to take the checkpoint at (-1: none)
    const int32_t* ck_req_ids = nullptr; // the whole prompt's ids (the checkpoint's live cells)
    bool ck_req_done = false;
    const uint8_t* lm_wbase = nullptr;
    float *lm_X = nullptr, *lm_H = nullptr;
    int32_t *lm_tok = nullptr, *lm_pos = nullptr;
    /// ns rows at p0 (chunks of tmax rows, the last one may be shorter but above hybrid_t), their tokens on the host;
    /// the last row's logits when `head`
    void forward_lm(int ns, int64_t p0, const int32_t* toks, bool head) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, T = tmax;
        const int nsub = (ns + T - 1) / T;
        auto rows = [&](int j) { return std::min(T, ns - j * T); };
        kvr_ensure(p0 + ns);
        r6_rewind(p0);
        ensure_set(T);
        CK(cudaStreamSynchronize(st));   // (the pinned words are reused)
        for (int j = 0; j < nsub; ++j) hpin[16 + j] = (int32_t) (p0 + (int64_t) j * T);
        CK(cudaMemcpyAsync(lm_tok, toks, (size_t) ns * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(lm_pos, hpin + 16, (size_t) nsub * 4, cudaMemcpyHostToDevice, st));
        drop_xslots();
        std::vector<int> seq;
        for (size_t l = 0; l < m->layers.size(); ++l)
            if (lhy(l)) seq.push_back((int) l);
        stream_begin(seq);
        float* const x0 = x;
        float* const h0 = h;
        for (int j = 0; j < nsub; ++j) {
            x = lm_X + (size_t) j * T * N;
            h = lm_H + (size_t) j * T * N;
            K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, lm_tok + (size_t) j * T, rows(j), N, x, st);
            k_rms<<<rows(j), kThreads, 0, st>>>(x, m->layers[0].attn_norm, h, N, m->eps);
        }
        lm_active = true;
        const auto lm_t0 = Clock::now();
        if (prof_on()) { pmark_on = true; pmark_n = 0; }   // STRATA_Q36_PROF=2: the super-chunk's stages, summed
        for (size_t l = 0; l < m->layers.size(); ++l) {
            const bool last = l + 1 == m->layers.size();
            for (int j = 0; j < nsub; ++j) {
                x = lm_X + (size_t) j * T * N;
                h = lm_H + (size_t) j * T * N;
                lm_first = j == 0;
                lm_last = j == nsub - 1;
                layer(m->layers[l], l, rows(j), p0 + (int64_t) j * T, lm_pos + j, false, false,
                      last ? m->out_norm : m->layers[l + 1].attn_norm, h);
                if (j + 1 == lm_ck_chunk) ck_copy_layer(l);   // the layer's state at the checkpoint's boundary
            }
        }
        if (lm_ck_chunk > 0)   // the checkpoint's last row after the last layer
            CK(cudaMemcpyAsync(ckpt[(size_t) cur].hlast, lm_H + ((size_t) lm_ck_chunk * T - 1) * N, (size_t) N * 4,
                               cudaMemcpyDeviceToHost, st));
        lm_active = false;
        x = x0;
        h = h0;
        if (head) head_rows(lm_H + (size_t) (ns - 1) * N, 1, logits, pick);
        if (pmark_on) {
            CK(cudaDeviceSynchronize());
            std::map<std::string, float> by;
            for (size_t i = 1; i < pmark_n; ++i) {
                float ms = 0.f;
                CK(cudaEventElapsedTime(&ms, pmarks[i - 1].second, pmarks[i].second));
                by[pmarks[i].first] += ms;
            }
            for (const auto& kv : by) std::fprintf(stderr, "strata-q36 lm prof:   GPU %7.0f ms  %s\n", kv.second, kv.first.c_str());
            std::fprintf(stderr, "strata-q36 lm prof: %d x %d rows at %lld: %.0f ms\n", nsub, T, (long long) p0, ms_since(lm_t0));
            pmark_on = false;
        }
    }
    /// The MTP block over the super-chunk forward_lm just ran (its K / V cells for those positions)
    void forward_mtp_lm(int ns, int64_t p0) {
        const int N = (int) m->g.n_embd, T = tmax;
        const int nsub = (ns + T - 1) / T;
        lm_active = true;
        for (int j = 0; j < nsub; ++j) {
            const float* seeds;
            if (j == 0) {   // h_{q-1} for each row q: hlast, then the super-chunk's rows 0 .. T - 2
                CK(cudaMemcpyAsync(mtp_seed(), hlast, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(mtp_seed() + N, lm_H, (size_t) (T - 1) * N * 4, cudaMemcpyDeviceToDevice, st));
                seeds = mtp_seed();
            } else {
                seeds = lm_H + ((size_t) j * T - 1) * N;
            }
            const int Tj = std::min(T, ns - j * T);
            CK(cudaMemcpyAsync(tok_m, lm_tok + (size_t) j * T, (size_t) Tj * 4, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(pos0_m, lm_pos + j, 4, cudaMemcpyDeviceToDevice, st));
            lm_first = j == 0;
            lm_last = j == nsub - 1;
            forward_mtp(Tj, p0 + (int64_t) j * T, seeds, false, false, mtp_kvonly_on());
        }
        lm_active = false;
    }

    /// The main model over T rows (device `tok`, positions p0 .. p0 + T - 1, also at *pos0): hmain gets every row's
    /// final normed hidden; `heads` rows from the end get logits (rows [T - heads, T): logits row r - (T - heads)) and
    /// their greedy picks (`pick`).  `verify`: a verify window (the GDN state left for commit()).
    void forward(int T, int64_t p0, int heads, bool graph_mode, bool verify) {
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        if (T > 1) ra_finish();   // (a prompt chunk may use the buffers the extra slots live in)
        ensure_set(T);
        if (graph_mode && ho_graph) {   // R1: the step's epoch
            k_ho_epoch<<<1, 1, 0, st>>>(ho_ep_d);
            if (ho_tmpl_cur) ++ho_tmpl_cur->eps;
        }
        kvr_ensure(p0 + T);   // KV_RAM: memory for the cells this forward writes
        r6_rewind(p0);        // KVarN-6: cells below p0 readable as q8 or records, nothing sealed at or above it
        if (T <= kGemmT) {
            sp_build(p0);          // sparse decode: the statistics of the pages completed so far
            r6_seal_upto(p0 - 4);  // KVarN-6: the tiles the context has passed
        }
        const bool streamed = main_hybrid && T > hybrid_t && use_mmq;
        const auto prof_t0 = Clock::now();
        // STRATA_Q36_PROF=3: the small forwards' (decode, verify) GPU timeline split by stage, summed over the run and
        // printed at exit; no host syncs between the stages, so a stage's time includes the GPU idling on the host
        const bool dprof = !streamed && T <= 16 && dprof_on();
        if (dprof) {
            pmark_on = true;
            pmark_n = 0;
        }
        if (streamed) {
            std::vector<int> seq;
            for (size_t l = 0; l < m->layers.size(); ++l)
                if (lhy(l)) seq.push_back((int) l);
            prof_n = 0;
            prof_host_ms = 0.0;
            prof_wait_ms = 0.0;
            drop_xslots();
            pmark_on = prof_on();
            pmark_n = 0;
            stream_begin(seq);
        }
        K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok, T, N, x, st);
        if (map_on) k_put_rows<<<T, kThreads, 0, st>>>(x, d_img, d_map, N);   // a picture's cells take its rows
        k_rms<<<T, kThreads, 0, st>>>(x, m->layers[0].attn_norm, h, N, m->eps);   // later layers: from k_moe_out
        if (split_np > 1 && rows_mode && !verify) layers_split(T, p0, graph_mode);
        else
        for (size_t l = 0; l < m->layers.size(); ++l) {
            const bool last = l + 1 == m->layers.size();
            layer(m->layers[l], l, T, p0, pos0, graph_mode, verify, last ? m->out_norm : m->layers[l + 1].attn_norm,
                  last ? hmain : h);
        }
        if (heads > 0) head_rows(hmain + (size_t) (T - heads) * N, heads, logits, pick);
        ho_run();   // the handoff mode: the CPU experts of the forward just enqueued
        if (dprof) {
            pmark("output norm + head");
            CK(cudaStreamSynchronize(st));
            for (size_t i = 1; i < pmark_n; ++i) {
                float ms = 0.f;
                CK(cudaEventElapsedTime(&ms, pmarks[i - 1].second, pmarks[i].second));
                dprof_by[pmarks[i].first] += ms;
                dprof_host[pmarks[i].first] += std::chrono::duration<double, std::milli>(pmark_t[i] - pmark_t[i - 1]).count();
            }
            ++dprof_n;
            pmark_on = false;
        }
        if (!streamed && T <= 16) {
            fwd_small_ms += ms_since(prof_t0);
            ++fwd_small_n;
        }
        if (streamed && prof_on()) {
            CK(cudaDeviceSynchronize());
            std::map<std::string, float> by;
            std::map<std::string, double> by_host;
            for (size_t i = 1; i < pmark_n; ++i) {
                float ms = 0.f;
                CK(cudaEventElapsedTime(&ms, pmarks[i - 1].second, pmarks[i].second));
                by[pmarks[i].first] += ms;
                by_host[pmarks[i].first] += std::chrono::duration<double, std::milli>(pmark_t[i] - pmark_t[i - 1]).count();
            }
            for (const auto& kv : by) std::fprintf(stderr, "strata-q36 prof:   GPU %7.0f ms  host %7.0f ms  %s\n", kv.second, by_host[kv.first], kv.first.c_str());
            pmark_on = false;
            float copy_ms = 0.f;
            for (size_t i = 0; i < prof_n; ++i) {
                float ms = 0.f;
                CK(cudaEventElapsedTime(&ms, prof_ev[i].first, prof_ev[i].second));
                copy_ms += ms;
            }
            std::fprintf(stderr, "strata-q36 prof: T %d at %lld: forward %.0f ms, expert copies %.0f ms on the GPU, %.0f ms on the host, %.0f ms waited (%zu layers)\n", T,
                         (long long) p0, ms_since(prof_t0), copy_ms, prof_host_ms, prof_wait_ms, prof_n);
        }
    }
    /// ROWS-SPLIT (see rows_split): the main layers of a plain batch window as split_np parts (part i: groups
    /// [split_gb[i], split_gb[i+1]), rows [split_rb[i], split_rb[i+1])), enqueued in the pipelined order
    /// pre(0,0) .. pre(P-1,0), then per layer l: post(0,l) pre(0,l+1) post(1,l) pre(1,l+1) ... (the handoff worker takes
    /// the CPU jobs in that order). A part's rows: the row-indexed buffers (x, h, hmain, y, alpha / beta, k / v, the shared
    /// expert's, the attention partials, the CPU rows' upload) at its first row, its row and group tables; part i > 0 has
    /// its own copies of the rest (pb[i]: the mixer's set, the q8_1 images, the routing and grouping, the expert parts and
    /// scratch, the shared expert's output and gate) and its own handoff slots. With split_streams() > 1 part i > 0 runs
    /// on pb[i].st, forked from and joined back to the engine's stream: no buffer is written by two parts.
    void layers_split(int T, int64_t p0, bool graph_mode) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k, H = (int) g.n_head;
        const size_t nL = m->layers.size();
        const int P = split_np;
        (void) T;
        // the engine's pointers, put back at the end
        cudaStream_t const st0 = st;
        float* const x0 = x;
        float* const h0 = h;
        float* const y0 = y;
        float* const al0 = alpha;
        float* const be0 = beta;
        float* const kx0 = kx;
        float* const vx0 = vx;
        float* const sgb0 = sg;
        float* const sub0 = su;
        float* const shh0 = shh;
        float* const pacc0 = pacc;
        float* const pm0 = pm;
        float* const pl0 = pl;
        float* const ecpu0 = ecpu;
        int32_t* const dmiss0 = d_miss;
        PartBufs b0;
        b0.logits = logits_r; b0.ids = ids; b0.ewts = ewts; b0.sy = sy; b0.sgate = sgate; b0.q8 = q8; b0.xq = xq;
        b0.escr = escr; b0.grp_ptr = grp_ptr; b0.grp_start = grp_start; b0.n_groups = n_groups; b0.ent_dst = ent_dst;
        b0.ent_tok = ent_tok; b0.st = st0;
        b0.set.qkv = qkv; b0.set.hc = hc; b0.set.z = z; b0.set.gdn_y = gdn_y; b0.set.qg = qg; b0.set.q = q;
        b0.set.gate = gate; b0.set.att = att; b0.set.eparts = eparts; b0.set.mq_gu = mq_gu; b0.set.mq_h = mq_h;
        int32_t* const rc0 = d_rcell;
        int32_t* const rs0 = d_rslot;
        int32_t* const rd0 = d_rdelta;
        int32_t* const gs0 = d_gslot;
        int32_t* const gr0 = d_grow0;
        int32_t* const gc0 = d_gcnt;
        const int G0 = rows_G;
        const bool multi = split_streams() > 1;
        const size_t HV = (size_t) g.ssm_v_heads, KVD = (size_t) g.n_head_kv * g.head_dim, FS = (size_t) g.n_ff_shexp;
        auto use = [&](int k) {
            const size_t r = (size_t) split_rb[k];
            const PartBufs& b = k ? pb[k] : b0;
            st = (k && multi) ? b.st : st0;
            x = x0 + r * N;
            h = h0 + r * N;
            y = y0 + r * N;
            alpha = al0 + r * HV;
            beta = be0 + r * HV;
            kx = kx0 + r * KVD;
            vx = vx0 + r * KVD;
            sg = sgb0 + r * FS;
            su = sub0 + r * FS;
            shh = shh0 + r * FS;
            pacc = pacc0 + r * H * n_chunk * g.head_dim;   // (rows (t - t0) * H + head, n_chunk partials each)
            pm = pm0 + r * H * n_chunk;
            pl = pl0 + r * H * n_chunk;
            ecpu = ecpu0 + r * Kp * N;
            d_miss = dmiss0 + r * Kp;
            use_set(b.set);
            logits_r = b.logits; ids = b.ids; ewts = b.ewts; sy = b.sy; sgate = b.sgate; q8 = b.q8; xq = b.xq;
            escr = b.escr; grp_ptr = b.grp_ptr; grp_start = b.grp_start; n_groups = b.n_groups; ent_dst = b.ent_dst;
            ent_tok = b.ent_tok;
            d_rcell = rc0 + r;
            d_rslot = rs0 + r;
            d_rdelta = rd0 + r;
            d_gslot = gs0 + split_gb[k];
            d_grow0 = d_grow0b + split_gb[k];
            d_gcnt = gc0 + split_gb[k];
            rows_G = split_gb[k + 1] - split_gb[k];
            ho_off = k * (int) ho_ns;
        };
        auto rows = [&](int k) { return split_rb[k + 1] - split_rb[k]; };
        auto wn = [&](size_t l) { return l + 1 == nL ? m->out_norm : m->layers[l + 1].attn_norm; };
        auto hout = [&](int k, size_t l) { return l + 1 == nL ? hmain + (size_t) split_rb[k] * N : h; };   // (after use(k))
        // the publish events (multi): part k's post of layer l waits for the routing of the CPU job before it in the
        // worker's order to be published, so that no part's handoff wait can be scheduled ahead of a publish the worker
        // needs first (the parts' streams then cannot deadlock even if the GPU ran them one after the other)
        bool pub_rec[kParts][kMaxLayers] = {};
        auto pre = [&](int k, size_t l) {
            use(k);
            pub_ev = multi && l < (size_t) kMaxLayers ? split_pub[k][l] : nullptr;
            pub_done = false;
            lphase = 1;
            layer(m->layers[l], l, rows(k), p0, pos0, graph_mode, false, wn(l), hout(k, l));
            lphase = 0;
            if (pub_ev && pub_done) pub_rec[k][l] = true;
            pub_ev = nullptr;
        };
        auto post = [&](int k, size_t l) {
            use(k);
            if (multi) {   // the job before (k, l) in the worker's order
                int pk = k - 1, plr = (int) l;
                if (split_serial) { pk = k; plr = (int) l - 1; if (plr < 0) { pk = k - 1; plr = (int) nL - 1; } }
                else if (pk < 0) { pk = P - 1; plr = (int) l - 1; }
                if (pk >= 0 && plr >= 0 && pk != k && plr < kMaxLayers && pub_rec[pk][plr])
                    CK(cudaStreamWaitEvent(st, split_pub[pk][plr], 0));
            }
            layer_post(l, rows(k), hy_rows_at(l, rows(k)), nullptr, moe_ext(rows(k)), wn(l), hout(k, l));
        };
        if (multi) {   // the parts' streams after everything enqueued so far (the embeddings, the first norm)
            CK(cudaEventRecord(ev_fork, st0));
            for (int k = 1; k < P; ++k) CK(cudaStreamWaitEvent(pb[k].st, ev_fork, 0));
        }
        split_on = true;
        if (split_serial) {   // (SPLIT_CHECK B: the parts one after the other)
            for (int k = 0; k < P; ++k)
                for (size_t l = 0; l < nL; ++l) pre(k, l), post(k, l);
        } else {
            for (int k = 0; k < P; ++k) pre(k, 0);
            for (size_t l = 0; l < nL; ++l)
                for (int k = 0; k < P; ++k) {
                    post(k, l);
                    if (l + 1 < nL) pre(k, l + 1);
                }
        }
        split_on = false;
        if (multi) {   // the engine's stream waits for the parts' rows
            for (int k = 1; k < P; ++k) {
                CK(cudaEventRecord(pb[k].ev, pb[k].st));
                CK(cudaStreamWaitEvent(st0, pb[k].ev, 0));
            }
        }
        st = st0;
        x = x0; h = h0; y = y0; alpha = al0; beta = be0; kx = kx0; vx = vx0; sg = sgb0; su = sub0; shh = shh0;
        pacc = pacc0; pm = pm0; pl = pl0; ecpu = ecpu0; d_miss = dmiss0;
        use_set(b0.set);
        logits_r = b0.logits; ids = b0.ids; ewts = b0.ewts; sy = b0.sy; sgate = b0.sgate; q8 = b0.q8; xq = b0.xq;
        escr = b0.escr; grp_ptr = b0.grp_ptr; grp_start = b0.grp_start; n_groups = b0.n_groups; ent_dst = b0.ent_dst;
        ent_tok = b0.ent_tok;
        d_rcell = rc0; d_rslot = rs0; d_rdelta = rd0; d_gslot = gs0; d_grow0 = gr0; d_gcnt = gc0;
        rows_G = G0;
        ho_off = 0;
    }
    /// logits [n][V] = W_out hn rows, and each row's greedy pick.
    void head_rows(const float* hn, int n, float* lg, int32_t* pk) {
        const auto& g = m->g;
        mm(m->head, hn, lg, n);
        k_argmax<<<dim3(kArgBlocks, n), kThreads, 0, st>>>(lg, (int) g.n_vocab, pk, amv, ami, false);
        k_argmax<<<dim3(1, n), kThreads, 0, st>>>(lg, kArgBlocks, pk, amv, ami, true);
    }

    /// The draft head: the MTP block's pick over the first `draft_n` rows of the output matrix only (the lowest token ids are
    /// the most frequent ones).  A draft only proposes: the verify window decides, so a token outside the subset is a
    /// rejected draft and nothing else - the answer is the plain greedy answer whatever draft_n is.  0 = the whole vocabulary.
    int draft_n = 0;
    void head_draft(const float* hn) {
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        const Mat& hd = m->head;
        if (draft_n > 0 && draft_n < g.n_vocab && draft_n % 8 == 0 && hd.type != 8) {
            // any other head format (Q6_K in UD-Q4_K_M): its first draft_n rows are contiguous, so the plain row
            // product over a view with fewer rows; the same rows as the full head computes, only fewer of them
            Mat v = hd;
            v.n_out = draft_n;
            mm(v, hn, logits_m, 1);
            k_argmax<<<dim3(kArgBlocks, 1), kThreads, 0, st>>>(logits_m, draft_n, pick_m, amv, ami, false);
            k_argmax<<<dim3(1, 1), kThreads, 0, st>>>(logits_m, kArgBlocks, pick_m, amv, ami, true);
            draft_pmax(draft_n);
            return;
        }
        if (!fast_k || draft_n <= 0 || draft_n >= g.n_vocab || draft_n % 8 != 0 || hd.type != 8 || hd.n_in != N || N / 32 != 64) {
            head_rows(hn, 1, logits_m, pick_m);
            draft_pmax((int) g.n_vocab);
            return;
        }
        quant(hn, N, 1, q8);
        const uint8_t* pk = nullptr;
        for (const auto& p : m->packed)
            if (std::get<0>(p) == hd.d) pk = std::get<1>(p);
        if (pk) {
            const half* dpl = reinterpret_cast<const half*>(pk + (size_t) hd.n_in * hd.n_out);
            q36k::launch_q8_rows<1, 2, true>(pk, dpl, q8, logits_m, 64, draft_n, st);
        } else {
            q36k::launch_q8_rows<1, 2, false>(hd.d, nullptr, q8, logits_m, 64, draft_n, st);
        }
        k_argmax<<<dim3(kArgBlocks, 1), kThreads, 0, st>>>(logits_m, draft_n, pick_m, amv, ami, false);
        k_argmax<<<dim3(1, 1), kThreads, 0, st>>>(logits_m, kArgBlocks, pick_m, amv, ami, true);
        draft_pmax(draft_n);
    }
    /// M6: the top probability over the n logits the draft's argmax read (off: no launch)
    void draft_pmax(int n) {
        if (pmax_m) k_pmax<<<1, 1024, 0, st>>>(logits_m, n, pmax_m);
    }

    /// The MTP block over T rows: row t reads token tok_m[t] at position p0 + t (also at *pos0_m) and the seed hidden
    /// seeds[t] (the main model's normed hidden of the position before, or the block's own for a chained draft);
    /// hmtp gets each row's normed output.  `draft`: logits of the last row and its pick (`pick_m`).
    /// WK1 (STRATA_Q36_MTP_KVONLY=1, opt-in): the MTP block's prompt passes (forward_mtp_lm and the chunk-major prompt
    /// loop; never a draft, never the speculative step's catch-up) compute only the block's K / V cells: embed, the two
    /// norms, eh_proj, attn_norm, then the attention layer's Q / K / V projections and k_attn_prep (which writes the
    /// cells), and stop there. The prompt rows' hmtp is never read, so nothing else changes; the MTP layer's experts are
    /// not streamed nor routed for prompts (its expert-hit counts no longer grow from prompts: a placement-only effect).
    static bool mtp_kvonly_on() {
        static const bool on = [] { const char* v = std::getenv("STRATA_Q36_MTP_KVONLY"); return v && v[0] == '1'; }();
        return on;
    }
    bool kv_only_pass = false;   // layer(): return after the attention branch's k_attn_prep (set only by forward_mtp)
    void forward_mtp(int T, int64_t p0, const float* seeds, bool draft, bool graph_mode, bool kv_only = false) {
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        kv_only = kv_only && !draft && !graph_mode && m->mtp.attn;
        kvr_ensure(p0 + T);
        r6_rewind(p0);
        if (T <= kGemmT) sp_build(p0);
        ensure_set(T);
        if (graph_mode && ho_graph) {   // WD1: the pass's epoch, as forward()'s
            k_ho_epoch<<<1, 1, 0, st>>>(ho_ep_d);
            if (ho_tmpl_cur) ++ho_tmpl_cur->eps;
        }
        if (kv_only) {   // WK1: no expert stream for the MTP layer (its MoE is skipped), nothing takes or waits for it
            K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok_m, T, N, y, st);
            if (map_on) k_put_rows<<<T, kThreads, 0, st>>>(y, d_img, d_map, N);
            k_rms_ld<<<T, kThreads, 0, st>>>(y, N, m->mtp_enorm, mtp_cat, 2 * N, N, m->eps);
            k_rms_ld<<<T, kThreads, 0, st>>>(seeds, N, m->mtp_hnorm, mtp_cat + N, 2 * N, N, m->eps);
            mm(m->eh_proj, mtp_cat, x, T);
            k_rms<<<T, kThreads, 0, st>>>(x, m->mtp.attn_norm, h, N, m->eps);
            kv_only_pass = true;
            layer(m->mtp, m->layers.size(), T, p0, pos0_m, false, false, m->mtp_shnorm, hmtp);
            kv_only_pass = false;
            ho_run();
            return;
        }
        if (main_hybrid && lhy(m->layers.size()) && T > hybrid_t && use_mmq && (!lm_active || lm_first)) {
            drop_xslots();   // the stream overwrites the staging buffers that hold extra slots
            stream_begin({(int) m->layers.size()});
        }
        K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok_m, T, N, y, st);
        if (map_on) k_put_rows<<<T, kThreads, 0, st>>>(y, d_img, d_map, N);
        k_rms_ld<<<T, kThreads, 0, st>>>(y, N, m->mtp_enorm, mtp_cat, 2 * N, N, m->eps);              // [e | ...]
        k_rms_ld<<<T, kThreads, 0, st>>>(seeds, N, m->mtp_hnorm, mtp_cat + N, 2 * N, N, m->eps);      // [... | h]
        mm(m->eh_proj, mtp_cat, x, T);
        k_rms<<<T, kThreads, 0, st>>>(x, m->mtp.attn_norm, h, N, m->eps);
        layer(m->mtp, m->layers.size(), T, p0, pos0_m, graph_mode, false, m->mtp_shnorm, hmtp);
        if (draft) head_draft(hmtp + (size_t) (T - 1) * N);
        ho_run();
    }

    /// After a verify window of T rows: the GDN state takes the first n_keep rows (conv history and recurrence run
    /// again over the rows' kept inputs).
    /// WC1 (STRATA_Q36_COMMIT_GRAPH=1): the same 60 launches as one graph per n_keep (the same kernels and arguments).
    void commit(int n_keep) {
        static const bool cg = [] { const char* v = std::getenv("STRATA_Q36_COMMIT_GRAPH"); return v && v[0] == '1'; }();
        if (cg && use_graph && n_keep >= 1 && n_keep <= kVerify) graph_run(gs().gc[n_keep], [&] { commit_rows(n_keep); });
        else commit_rows(n_keep);
    }
    void commit_rows(int n_keep) {
        const auto& g = m->g;
        const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, C = (int) g.ssm_conv_channels;
        for (size_t l = 0; l < m->layers.size(); ++l) {
            const Layer& L = m->layers[l];
            if (L.attn) continue;
            k_conv_seq<<<C / 128, 128, 0, st>>>(conv[l], v_qkv[l], L.conv, hc, C, 2 * HK, m->eps, n_keep, true);
            k_gdn_seq<<<HV, dim3(128, 4), 0, st>>>(S[l], v_hc[l], C, v_alpha[l], v_beta[l], z, L.ssm_norm, m->eps,
                                                   nullptr, HK, HV, n_keep, true);
        }
    }

    // ---- the hybrid mode
    const Layer& layer_at(int li) const { return li < (int) m->layers.size() ? m->layers[(size_t) li] : m->mtp; }

    /// A streamed forward over the state indices `seq`: the first two layers' experts start copying now.
    void stream_begin(const std::vector<int>& seq) {
        if (oracle() == 3) { stream_seq = seq; stream_pos = 0; return; }   // TO2 (b): no expert stream
        stream_seq = seq;
        stream_pos = 0;
        for (int i = 0; i < 2 && i < (int) seq.size(); ++i) stream_kick(i);
    }
    // STRATA_Q36_PROF=1: each streamed prompt forward prints the GPU time of its expert copies against its wall time
    std::vector<std::pair<cudaEvent_t, cudaEvent_t>> prof_ev;
    size_t prof_n = 0;
    double prof_host_ms = 0.0;   // host time inside stream_kick (a pageable source is copied by the calling thread)
    double prof_wait_ms = 0.0;   // host time in stream_take waiting for the streamer
    static bool prof_on() {
        static const bool on = [] { const char* v = std::getenv("STRATA_Q36_PROF"); return v && v[0] != '3'; }();
        return on;
    }
    static bool dprof_on() {
        static const bool on = [] { const char* v = std::getenv("STRATA_Q36_PROF"); return v && v[0] == '3'; }();
        return on;
    }
    std::map<std::string, double> dprof_by, dprof_host;   // STRATA_Q36_PROF=3: per stage, summed over the small forwards
    long long dprof_n = 0;
    // STRATA_Q36_PROF=1 also splits a streamed prompt forward's GPU time by stage: events between the stages of each
    // layer, summed per stage name at the end of the forward
    std::vector<std::pair<const char*, cudaEvent_t>> pmarks;
    std::vector<Clock::time_point> pmark_t;   // the host's time at each mark
    size_t pmark_n = 0;
    bool pmark_on = false;   // set for the streamed forwards while profiling
    void pmark(const char* name) {
        if (!pmark_on) return;
        if (pmark_n == pmarks.size()) {
            pmarks.emplace_back(name, nullptr);
            CK(cudaEventCreate(&pmarks.back().second));
        }
        pmarks[pmark_n].first = name;
        static const bool sync = [] { const char* v = std::getenv("STRATA_Q36_PROF"); return v && v[0] == '2'; }();
        if (sync) CK(cudaStreamSynchronize(st));   // STRATA_Q36_PROF=2: exact per-stage times (the host waits each time)
        CK(cudaEventRecord(pmarks[pmark_n].second, st));
        if (pmark_t.size() <= pmark_n) pmark_t.resize(pmark_n + 1);
        pmark_t[pmark_n] = Clock::now();
        ++pmark_n;
    }
    void stream_kick(int i) {   // the i-th layer of the sequence into staging buffer i % 2, after its last reader
        const int b = i % 2;
        const Layer& L = layer_at(stream_seq[(size_t) i]);
        CK(cudaStreamWaitEvent(cst, ev_used[b], 0));
        const auto kick_t0 = Clock::now();
        if (prof_on()) {
            if (prof_n == prof_ev.size()) {
                prof_ev.emplace_back();
                CK(cudaEventCreate(&prof_ev.back().first));
                CK(cudaEventCreate(&prof_ev.back().second));
            }
            CK(cudaEventRecord(prof_ev[prof_n].first, cst));
        }
        // the experts with a VRAM slot come from it (device to device, at VRAM speed), only the others over PCIe; runs
        // of consecutive experts from the same source in one copy each.  STRATA_Q36_STREAM_ALL=1: the whole layer from
        // host memory (the first version: PCIe-bound)
        static const bool all = std::getenv("STRATA_Q36_STREAM_ALL") != nullptr;
        // TS1 (Q36-T, STRATA_Q36_STREAM_SPLIT=1): the copy list (resident experts from their slots, the rest from host memory)
        // even when under half the layer is resident
        // STRATA_Q36_STREAM_SPLIT=N > 1: a resident run of under N consecutive-slot experts is copied from host memory with its
        // neighbours (fewer, longer copies: after a long prompt's rebalance the resident experts sit in short runs)
        static const int split_n = [] { const char* v = std::getenv("STRATA_Q36_STREAM_SPLIT"); return v ? std::max(0, std::atoi(v)) : 0; }();
        // V-TRIM: the resident experts' host copies are out of the working set, so they come from their slots too
        const bool split_res = split_n > 0 || trim_mode == 1;
        const int ne = (int) m->g.n_expert;
        const Hy& H = hy[(size_t) stream_seq[(size_t) i]];
        if (tier_on && !all) {   // V-TIER: each expert from its VRAM slot, its pinned tier copy (both by DMA) or the mapped file
            std::vector<ExpertStreamer::Seg> segs;
            for (int x = 0; x < ne; ++x) {
                const uint8_t* src;
                bool direct = true;
                const int s_ = H.slot_of[(size_t) x];
                if (s_ >= 0) src = L.blobs + (size_t) s_ * L.stride;
                else if (!H.tier_of.empty() && H.tier_of[(size_t) x] >= 0) src = H.tier + (size_t) H.tier_of[(size_t) x] * L.stride;
                else {
                    src = L.hblobs + (size_t) x * L.stride;
                    direct = false;
                }
                uint8_t* dst = stage[b] + (size_t) x * L.stride;
                if (!segs.empty() && segs.back().dev == direct && segs.back().src + segs.back().n == src &&
                    segs.back().dst + segs.back().n == dst)
                    segs.back().n += L.stride;
                else
                    segs.push_back({dst, src, L.stride, direct});
            }
            if (streamer) {
                kick_job[b] = streamer->submit(std::move(segs), ev_used[b], ev_copy[b]);
                if (prof_on()) prof_host_ms += ms_since(kick_t0);
                return;
            }
            for (const auto& sg : segs)
                CK(cudaMemcpyAsync(sg.dst, sg.src, sg.n, sg.dev ? cudaMemcpyDefault : cudaMemcpyHostToDevice, cst));
            if (prof_on()) {
                CK(cudaEventRecord(prof_ev[prof_n++].second, cst));
                prof_host_ms += ms_since(kick_t0);
            }
            CK(cudaEventRecord(ev_copy[b], cst));
            return;
        }
        // the copy list: runs [x, y) from the VRAM slots (dev) or from host memory
        std::vector<std::array<int, 3>> runs;
        {
            std::vector<char> fd((size_t) ne, 0);
            for (int x = 0; x < ne;) {
                int y = x + 1;
                if (H.slot_of[(size_t) x] >= 0) {
                    while (y < ne && H.slot_of[(size_t) y] == H.slot_of[(size_t) y - 1] + 1) ++y;
                    if (y - x >= std::max(1, split_n)) std::fill(fd.begin() + x, fd.begin() + y, (char) 1);
                }
                x = y;
            }
            for (int x = 0; x < ne;) {
                int y = x + 1;
                if (fd[(size_t) x])
                    while (y < ne && fd[(size_t) y] && H.slot_of[(size_t) y] == H.slot_of[(size_t) y - 1] + 1) ++y;
                else
                    while (y < ne && !fd[(size_t) y]) ++y;
                runs.push_back({x, y, (int) fd[(size_t) x]});
                x = y;
            }
        }
        // fewer than half the experts resident (a 12 GB card): the one whole-layer copy is faster than many small ones
        // (RTX 3060, UD-Q4_K_XL at 37 of 256: pp2048 1970 whole vs 1540 in runs)
        if (streamer) {   // a pageable arena: the same copy list, run by the copier thread through the pinned ring
            std::vector<ExpertStreamer::Seg> segs;
            if (all || (!split_res && 2 * L.n_slots < ne)) {
                segs.push_back({stage[b], L.hblobs, L.stride * (size_t) ne, false});
                trim_streamed = true;
            } else {
                for (const auto& [x, y, dev] : runs) {
                    const size_t n = (size_t) (y - x) * L.stride;
                    segs.push_back({stage[b] + (size_t) x * L.stride,
                                    dev ? L.blobs + (size_t) H.slot_of[(size_t) x] * L.stride : L.hblobs + (size_t) x * L.stride,
                                    n, dev != 0});
                }
            }
            kick_job[b] = streamer->submit(std::move(segs), ev_used[b], ev_copy[b]);
            if (prof_on()) prof_host_ms += ms_since(kick_t0);
            return;
        }
        if (all || (!split_res && 2 * L.n_slots < ne)) {
            CK(cudaMemcpyAsync(stage[b], L.hblobs, L.stride * (size_t) ne, cudaMemcpyHostToDevice, cst));
            trim_streamed = true;
        } else {
            for (const auto& [x, y, dev] : runs) {   // (consecutive slots holding consecutive experts, or host runs)
                const size_t n = (size_t) (y - x) * L.stride;
                if (dev)
                    CK(cudaMemcpyAsync(stage[b] + (size_t) x * L.stride, L.blobs + (size_t) H.slot_of[(size_t) x] * L.stride,
                                       n, cudaMemcpyDeviceToDevice, cst));
                else
                    CK(cudaMemcpyAsync(stage[b] + (size_t) x * L.stride, L.hblobs + (size_t) x * L.stride, n,
                                       cudaMemcpyHostToDevice, cst));
            }
        }
        if (prof_on()) {
            CK(cudaEventRecord(prof_ev[prof_n++].second, cst));
            prof_host_ms += ms_since(kick_t0);
        }
        CK(cudaEventRecord(ev_copy[b], cst));
    }
    const uint8_t* stream_take(int li) {
        if (stream_pos >= (int) stream_seq.size() || stream_seq[(size_t) stream_pos] != li) {
            std::fprintf(stderr, "slenderengine: the expert stream is out of step (layer %d)\n", li);
            std::exit(1);
        }
        const int b = stream_pos % 2;
        if (streamer) {
            const auto w0 = Clock::now();
            streamer->wait(kick_job[b]);   // its copies are queued and ev_copy[b] recorded
            if (prof_on()) prof_wait_ms += ms_since(w0);
        }
        CK(cudaStreamWaitEvent(st, ev_copy[b], 0));
        return stage[b];
    }
    void stream_done() {
        const int b = stream_pos % 2;
        CK(cudaEventRecord(ev_used[b], st));
        if (stream_pos + 2 < (int) stream_seq.size()) stream_kick(stream_pos + 2);
        ++stream_pos;
    }

    /// The GPU half of a hybrid MoE: the routing to the host, the resident experts' entries grouped and run.
    void moe_hybrid_gpu(const Layer& L, size_t li, int T) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k;
        const int64_t n_ent = (int64_t) T * Kp;
        if (ho_active(li, T, cur_graph_mode)) {   // the routing to mapped memory and its flag (see k_ho_publish)
            const size_t hi = li + (size_t) ho_off;   // (ROWS_SPLIT: H1's own slot)
            if (pub_ev) pub_done = true;
            k_ho_publish<<<1, 1024, 0, st>>>(ids, (int) n_ent, h, T * N, ho_ids_d[hi], ho_h_d[hi], ho_rflag_d + hi,
                                             ho_seq + 1 + (unsigned) ho_ahead, cur_graph_mode ? ho_ep_d : nullptr);
            if (pub_ev) CK(cudaEventRecord(pub_ev, st));   // (ROWS-SPLIT: see layers_split)
            if (split_on && !cur_graph_mode) ++ho_ahead;   // (eager split: the other half publishes before this one waits)
        } else {
            CK(cudaMemcpyAsync(h_ids, ids, (size_t) n_ent * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(h_h, h, (size_t) T * N * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaEventRecord(ev_route, st));
        }
        group_entries(L, hy[li].slot_of_d, T);
        if (!xq_post) quant(h, N, T, xq);   // the experts' and the shared expert's input
        K::native_expert_grouped(L.L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                                 std::min<int64_t>(n_ent, g.n_expert), n_ent, xq, escr, eparts, st);
    }
    /// The CPU half: the entries without a slot on the pool (ggml-cpu's arithmetic for the layer's formats), their
    /// rows uploaded and merged into the entries' rows.
    void moe_hybrid_cpu(size_t li, int T) {
        if (oracle() == 4 || bench_nocpu) return;   // TO1: the GPU-only step (no CPU experts, no handoff wait); SPLIT_BENCH
#if defined(STRATA_Q36_CPU_POOL)
        namespace C = strata::kernels::cpu;
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k;
        const int n_ent = T * Kp;
        const size_t hi = li + (size_t) ho_off;   // the handoff slot (ROWS_SPLIT: H1's after the real state indices)
        if (ho_active(li, T, cur_graph_mode) && cur_graph_mode) {   // R1: captured; the jobs queued at each launch
            const size_t slot = hi * (size_t) kHoRows * Kp;
            k_ho_wait<<<1, 32, 0, st>>>(ho_flag_d + hi, 0, ho_ep_d);
            ho_merge(slot, n_ent, N);
            if (ho_tmpl_cur) ho_tmpl_cur->jobs.push_back({(int) hi, T});
            return;
        }
        if (ho_active(li, T, cur_graph_mode)) {   // the GPU waits for this layer's flag; the host fills it in ho_run()
            const unsigned seq = ++ho_seq;
            if (ho_ahead > 0) --ho_ahead;
            const size_t slot = hi * (size_t) kHoRows * Kp;
            k_ho_wait<<<1, 32, 0, st>>>(ho_flag_d + hi, seq);
            ho_merge(slot, n_ent, N);
            if (ho_thread) {   // the worker thread takes it; the queued launches to the GPU now (WDDM batches them)
                ho_push({(int) hi, T, seq});
                (void) cudaStreamQuery(st);
                return;
            }
            ho_pending.push_back({(int) hi, T, seq});
            // CUDA: the earlier layers' CPU parts now, one layer behind the enqueue. A whole forward queued first (~1,200
            // launches) filled the launch queue: the host blocked in a launch while the GPU waited at layer 0's flag.
            ho_run(1);
            return;
        }
        const auto tw = Clock::now();
        while (cudaEventQuery(ev_route) == cudaErrorNotReady) {
        }
        hy_wait_ms += ms_since(tw);
        const int n_miss = cpu_part(li, T, h_ids, h_h, cpu_out, h_miss);
        if (n_miss == 0) return;
        CK(cudaMemcpyAsync(ecpu, cpu_out, (size_t) n_ent * N * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_miss, h_miss, (size_t) n_ent * 4, cudaMemcpyHostToDevice, st));
        k_merge_cpu<<<n_ent, kThreads, 0, st>>>(eparts, ecpu, d_miss, N);
#else
        (void) li;
        (void) T;
#endif
    }
    /// The handoff mode's host half: each pending layer's CPU experts in order, its rows and miss flags written to
    /// mapped memory, then its flag (the GPU's wait kernel lets the merge run). Called right after a small forward is
    /// enqueued, before anything waits for the stream.
    void ho_run(size_t keep = 0) {   // keep: the newest pending layers left for later
#if defined(STRATA_Q36_CPU_POOL)
        if (ho_tmpl_cur) return;   // R1: capturing (nothing was queued)
        if (ho_thread) {   // the end of a forward: wait for the worker to finish what was queued
            if (keep) return;
            const unsigned h = hw.head.load(std::memory_order_relaxed);
            if (hw.done.load(std::memory_order_acquire) == h) return;
            (void) cudaStreamQuery(st);
            while (hw.done.load(std::memory_order_acquire) != h) std::this_thread::yield();
            return;
        }
        if (ho_pending.size() <= keep) return;
        (void) cudaStreamQuery(st);   // the queued work to the GPU now (the HIP runtime batches launches)
        const size_t n_run = ho_pending.size() - keep;
        for (size_t ji = 0; ji < n_run; ++ji) ho_one(ho_pending[ji]);
        ho_pending.erase(ho_pending.begin(), ho_pending.begin() + (long) n_run);
#endif
    }
    /// One pending layer: wait for its routing in mapped memory, its CPU experts, then its flag.
    void ho_one(const HoJob& j) {
#if defined(STRATA_Q36_CPU_POOL)
        const int Kp = (int) m->top_k, N = (int) m->g.n_embd;
        const auto tw = Clock::now();
        if (ho_log()) std::fprintf(stderr, "HOLOG job li %d T %d seq %u: waiting for routing (rflag %u)\n", j.li, j.T, j.seq,
                                   *(volatile unsigned*) (ho_rflag_h + j.li)), std::fflush(stderr);
        if (ho_fast()) {
            while (*(volatile unsigned*) (ho_rflag_h + j.li) != j.seq) ho_relax();
        } else {
            while (*(volatile unsigned*) (ho_rflag_h + j.li) != j.seq) {
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        hy_wait_ms += ms_since(tw);
        const size_t slot = (size_t) j.li * kHoRows * Kp;
        const bool later = ho_ns > 0 && (size_t) j.li >= ho_ns;   // ROWS_SPLIT: a later part's job (its layer j.li % ho_ns)
        cpu_part(later ? (size_t) j.li % ho_ns : (size_t) j.li, j.T, ho_ids[(size_t) j.li], ho_h[(size_t) j.li], ho_out_h + slot * N,
                 ho_miss_h + slot, later);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        *(volatile unsigned*) (ho_flag_h + j.li) = j.seq;
#else
        (void) j;
#endif
    }
    /// The entries without a slot of layer li on the pool: ids / hh the routing's copies on the host, the rows into
    /// out (entry e at e * N) and miss[e] set for each; returns how many there were.
    int cpu_part(size_t li, int T, const int32_t* h_ids, const float* h_h, float* cpu_out, int32_t* h_miss, bool append = false) {
#if defined(STRATA_Q36_CPU_POOL)
        namespace C = strata::kernels::cpu;
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k;
        const int n_ent = T * Kp;
        Hy& H = hy[li];
        const Layer& L = layer_at((int) li);
        const auto t0 = Clock::now();
        // the missed entries per expert (up to MAXT tokens per job)
        jobs.clear();
        int n_miss = 0;
        const bool defer = rows_deferred && li < m->layers.size();
        if (ho_fast()) {   // WH1: the same loop on reused scratch (no map, no per-call vector); jobs in the same order
            if (wh_open.size() < H.slot_of.size()) wh_open.resize(H.slot_of.size(), -1);
            wh_quant.assign((size_t) T, 0);   // (no allocation once the capacity is there)
            wh_touched.clear();
            if (defer) {
                if (row_ids.size() < m->layers.size()) row_ids.resize(m->layers.size());
                if (append) row_ids[li].insert(row_ids[li].end(), h_ids, h_ids + n_ent);   // (ROWS_SPLIT: H1 after H0)
                else row_ids[li].assign(h_ids, h_ids + n_ent);
            }
            for (int e = 0; e < n_ent; ++e) {
                const int x = h_ids[e];
                if (!defer) H.score[(size_t) x] += 1.0;
                h_miss[e] = H.slot_of[(size_t) x] < 0;
                if (!h_miss[e]) continue;
                ++n_miss;
                const int t = e / Kp;
                if (!wh_quant[(size_t) t]) {
                    C::native_quant_act(H.fmt, h_h + (size_t) t * N, acts + (size_t) t * C::kNativeActBytes);
                    wh_quant[(size_t) t] = 1;
                }
                int& oj = wh_open[(size_t) x];
                if (oj < 0 || jobs[(size_t) oj].nt == C::MAXT) {
                    if (oj < 0) wh_touched.push_back(x);
                    C::ExpertJobMulti j;
                    j.blob = hptr(li, L, x);   // (V-TIER: its pinned copy when it has one)
                    jobs.push_back(j);
                    oj = (int) jobs.size() - 1;
                }
                C::ExpertJobMulti& j = jobs[(size_t) oj];
                j.nact[j.nt] = acts + (size_t) t * C::kNativeActBytes;
                j.out[j.nt] = cpu_out + (size_t) e * N;
                ++j.nt;
            }
            for (const int x : wh_touched) wh_open[(size_t) x] = -1;
        } else {
        std::vector<char> quantized((size_t) T, 0);
        std::map<int, size_t> open;   // expert -> its job with room
        if (defer) {
            if (row_ids.size() < m->layers.size()) row_ids.resize(m->layers.size());
            if (append) row_ids[li].insert(row_ids[li].end(), h_ids, h_ids + n_ent);
            else row_ids[li].assign(h_ids, h_ids + n_ent);
        }
        for (int e = 0; e < n_ent; ++e) {
            const int x = h_ids[e];
            if (!defer) H.score[(size_t) x] += 1.0;
            h_miss[e] = H.slot_of[(size_t) x] < 0;
            if (!h_miss[e]) continue;
            ++n_miss;
            const int t = e / Kp;
            if (!quantized[(size_t) t]) {
                C::native_quant_act(H.fmt, h_h + (size_t) t * N, acts + (size_t) t * C::kNativeActBytes);
                quantized[(size_t) t] = 1;
            }
            auto it = open.find(x);
            if (it == open.end() || jobs[it->second].nt == C::MAXT) {
                C::ExpertJobMulti j;
                j.blob = hptr(li, L, x);   // (V-TIER: its pinned copy when it has one)
                jobs.push_back(j);
                it = open.insert_or_assign(x, jobs.size() - 1).first;
            }
            C::ExpertJobMulti& j = jobs[it->second];
            j.nact[j.nt] = acts + (size_t) t * C::kNativeActBytes;
            j.out[j.nt] = cpu_out + (size_t) e * N;
            ++j.nt;
        }
        }   // (the map version, STRATA_Q36_HO_FAST off)
        hy_cpu += n_miss;
        hy_gpu += n_ent - n_miss;
        if (n_miss == 0) {
            if (w0t) w0_cpu_add(li, T, 0, 0, 0.0);
            return 0;
        }
        pool->run_split_multi_native(H.fmt, jobs.data(), (int) jobs.size());
        const double w0ms = ms_since(t0);
        hy_cpu_ms += w0ms;
        if (w0t) w0_cpu_add(li, T, (int) jobs.size(), n_miss, w0ms);
        return n_miss;
#else
        (void) li; (void) T; (void) h_ids; (void) h_h; (void) cpu_out; (void) h_miss;
        return 0;
#endif
    }

    /// The slots to the experts the routing used most (the counts halved each time): at most max_swaps replacements
    /// over all layers, between forwards (the copies are on the engine's stream).
    /// The slots to the experts the routing used most (the counts halved each time): per layer at most max_swaps
    /// evictions, empty slots filled freely, between forwards (the copies are on the engine's stream). The extra slots
    /// (staging VRAM) become usable again here after a streamed prompt dropped them.
    /// with_extras: the extra slots (staging and chunk-buffer VRAM) are taken back into use here; only the decode-side
    /// rebalances do that, so that a long prompt read in several calls does not refill them between its chunks.
    void rebalance(int max_swaps, bool with_extras = true, bool async = false) {
        static const bool off = std::getenv("STRATA_Q36_FIXED_SLOTS") != nullptr;   // the slots as placed (tests)
        if (!m->hybrid || off || warming) return;
        ra_finish();
        const int64_t ne = m->g.n_expert;
        std::vector<std::pair<const uint8_t*, size_t>> tr_in, pf_out;   // V-TRIM: incoming main-slot experts, evicted ones
        if (!xs_active && with_extras) {
            for (Hy& H : hy) H.slots.insert(H.slots.end(), H.xslots.begin(), H.xslots.end());
            xs_active = true;
        }
        for (size_t li = 0; li < hy.size(); ++li) {
            Hy& H = hy[li];
            const Layer& L = layer_at((int) li);
            const int S = (int) H.slots.size();
            if (S <= 0 || S >= ne) {
                for (double& v : H.score) v *= 0.5;
                continue;
            }
            std::vector<int> order((size_t) ne);
            for (int x = 0; x < ne; ++x) order[(size_t) x] = x;
            std::sort(order.begin(), order.end(), [&](int a, int b) { return H.score[(size_t) a] > H.score[(size_t) b]; });
            // the slots to give away: empty ones first, then the residents with the lowest scores
            std::vector<int> victims = H.slots;
            auto sc = [&](int slot) {
                const int y = H.exp_in_slot[(size_t) slot];
                return y < 0 ? -1.0 : H.score[(size_t) y];
            };
            std::stable_sort(victims.begin(), victims.end(), [&](int a, int b) { return sc(a) < sc(b); });
            size_t vi = 0;
            int left = max_swaps;
            bool changed = false;
            for (int i = 0; i < S && vi < victims.size(); ++i) {
                const int x = order[(size_t) i];
                if (H.slot_of[(size_t) x] >= 0) continue;
                const int s_ = victims[vi];
                const int y = H.exp_in_slot[(size_t) s_];
                if (y >= 0) {
                    if (H.score[(size_t) y] >= H.score[(size_t) x] || left <= 0) break;
                    --left;
                    H.slot_of[(size_t) y] = -1;
                    if (trim_mode == 1 && s_ < H.n_main) pf_out.push_back({L.hblobs + (size_t) y * L.stride, L.L.bytes});
                }
                ++vi;
                int tk = -1;   // V-TIER: the evicted expert's tier slot, filled from its VRAM slot by DMA
                if (tier_on && y >= 0) tk = tier_slot_for(li, y);
                if (async) {   // the slot stays empty until ra_finish(); x on the CPU pool until then
                    H.exp_in_slot[(size_t) s_] = -1;
                    if (tk >= 0) ra_build.push_back({H.tier + (size_t) tk * L.stride, L.blobs + (size_t) s_ * L.stride, L.L.bytes});
                    ra_build.push_back({L.blobs + (size_t) s_ * L.stride, hptr(li, L, x), L.L.bytes});
                    ra_pend.push_back({(int) li, x, s_, y, tk});
                    ++hy_swaps;
                    changed = changed || y >= 0;
                    continue;
                }
                if (tk >= 0) {   // (stream order: this copy lands before the upload below overwrites the slot)
                    CK(cudaMemcpyAsync(H.tier + (size_t) tk * L.stride, L.blobs + (size_t) s_ * L.stride, L.L.bytes,
                                       cudaMemcpyDeviceToHost, st));
                    H.tier_of[(size_t) y] = tk;   // (read only after this rebalance's synchronize)
                    H.tier_exp[(size_t) tk] = y;
                    ++tier_dma;
                }
                const int kx = tier_on && H.tier_n > 0 ? H.tier_of[(size_t) x] : -1;
                H.slot_of[(size_t) x] = s_;
                H.exp_in_slot[(size_t) s_] = x;
                CK(cudaMemcpyAsync(L.blobs + (size_t) s_ * L.stride, hptr(li, L, x), L.L.bytes, cudaMemcpyHostToDevice, st));
                if (kx >= 0) {   // x's tier slot is free once its upload is done: stream order covers a later DMA into it
                    H.tier_of[(size_t) x] = -1;
                    H.tier_exp[(size_t) kx] = -1;
                    H.tier_free.push_back(kx);
                    ++tier_released;
                }
                if (trim_mode == 1 && s_ < H.n_main) tr_in.push_back({L.hblobs + (size_t) x * L.stride, L.L.bytes});
                ++hy_swaps;
                changed = true;
            }
            if (changed)
                CK(cudaMemcpyAsync(H.slot_of_d, H.slot_of.data(), (size_t) ne * 4, cudaMemcpyHostToDevice, st));
            for (double& v : H.score) v *= 0.5;
        }
        CK(cudaStreamSynchronize(st));   // slot_of's host copy is pageable: the upload is done before it changes
        if (async) ra_start();           // (after the evictions' tables: no forward reads those slots any more)
        trim_prefetch(pf_out);           // V-TRIM (the synchronous copies above are done: their sources can go)
        trim_post(tr_in);
        tier_commit();                   // V-TIER
        tier_plan();
    }
    /// A streamed prompt forward overwrites the staging buffers: the extra slots there give their experts up first
    /// (those experts are read from host memory again until rebalance() refills them).
    void drop_xslots() {
        ra_finish();
        if (!xs_active) return;
        CK(cudaStreamSynchronize(st));
        const int64_t ne = m->g.n_expert;
        for (size_t li = 0; li < hy.size(); ++li) {
            Hy& H = hy[li];
            if (H.xslots.empty()) continue;
            const Layer& L = layer_at((int) li);
            for (int s_ : H.xslots) {
                const int y = H.exp_in_slot[(size_t) s_];
                if (y >= 0 && tier_on) {   // V-TIER: its copy to the tier by DMA
                    const int k = tier_slot_for(li, y);
                    if (k >= 0) {
                        CK(cudaMemcpyAsync(H.tier + (size_t) k * L.stride, L.blobs + (size_t) s_ * L.stride, L.L.bytes,
                                           cudaMemcpyDeviceToHost, st));
                        H.tier_of[(size_t) y] = k;
                        H.tier_exp[(size_t) k] = y;
                        ++tier_dma;
                    }
                }
                if (y >= 0) H.slot_of[(size_t) y] = -1;
                H.exp_in_slot[(size_t) s_] = -1;
            }
            if (tier_on) CK(cudaStreamSynchronize(st));
            H.slots.resize((size_t) H.n_main);
            CK(cudaMemcpy(H.slot_of_d, H.slot_of.data(), (size_t) ne * 4, cudaMemcpyHostToDevice));
        }
        xs_active = false;
    }

    void shrink_att(size_t floats) {
        CK(cudaDeviceSynchronize());
        CK(cudaFree(att_s));
        CK(cudaFree(att_p16));
        kAttScoreFloats = floats;
        att_s = dalloc(kAttScoreFloats);
        att_p16 = dalloc_t<__half>(kAttScoreFloats);
        CK(cudaDeviceSynchronize());
    }
    void reset_graphs() {
        for (GSet& gset : gsets) {
            for (cudaGraphExec_t* g : {&gset.g1, &gset.gm1})
                if (*g) { CK(cudaGraphExecDestroy(*g)); *g = nullptr; }
            for (auto& g : gset.gv)
                if (g) { CK(cudaGraphExecDestroy(g)); g = nullptr; }
        }
        for (auto& kv : row_graphs)
            if (kv.second) CK(cudaGraphExecDestroy(kv.second));
        row_graphs.clear();
        for (GSet& gset : gsets)
            for (auto& kv : gset.g1b)
                if (kv.second) CK(cudaGraphExecDestroy(kv.second));
        for (GSet& gset : gsets)
            for (auto& kv : gset.gvb)
                if (kv.second) CK(cudaGraphExecDestroy(kv.second));
        for (GSet& gset : gsets) {
            for (auto& kv : gset.gmb)
                if (kv.second) CK(cudaGraphExecDestroy(kv.second));
            gset.gmb.clear();
            for (auto& g : gset.gc)
                if (g) { CK(cudaGraphExecDestroy(g)); g = nullptr; }
        }
        for (GSet& gset : gsets) gset.g1b.clear(), gset.gvb.clear();
        ho_tmpls.clear();
    }

    /// WD1 (STRATA_Q36_MTP_GRAPH=1): an MTP pass of T rows at p0 as a graph per (draft head, T, context bucket), with the
    /// handoff of its hybrid layer captured as the verify windows' are (HO_GRAPH); past the KV_RAM window eager, as there.
    /// A draft only proposes: the main model's logits do not depend on this path.
    void mtp_run(int T, int64_t p0, const float* seeds, bool draft) {
        static const bool on = [] { const char* v = std::getenv("STRATA_Q36_MTP_GRAPH"); return v && v[0] == '1'; }();
        if (!(on && ho_graph && use_graph) || T > kVerify) { forward_mtp(T, p0, seeds, draft, false); return; }
        int b = 16;
        const int need = (int) ((p0 + T + kChunkCells - 1) / kChunkCells);
        while (b < need) b *= 2;
        b = std::min(b, (int) ((ctx + kChunkCells - 1) / kChunkCells));
        kvr_ensure(p0 + T);
        if (kvr_on) b = std::max(need, std::min(b, kvr_nwin * (KvRam::kSeg / kChunkCells)));
        if (kvr_on && (int64_t) b * kChunkCells > (int64_t) kvr_nwin * KvRam::kSeg) {
            forward_mtp(T, p0, seeds, draft, false);
            return;
        }
        graph_nc = b;
        graph_run(gs().gmb[(draft ? 1 << 28 : 0) + T * (1 << 22) + b], [&] { forward_mtp(T, p0, seeds, draft, true); });
        graph_nc = 0;
    }

    /// The verify window [x, drafts] through the main model. SD7: with HO_GRAPH a graph per (T, context bucket) and the
    /// window grown first, as the decode step does (R1 / R7), past the window eager. The one graph per T it used before
    /// covered the whole context (graph_nc 0: every chunk of a 262K cache, the KV_RAM window's too) and hung at the
    /// first verify window (--mtp N with HO_GRAPH stalled at warm-up). STRATA_Q36_GV_BUCKET=0: that old path.
    void verify_run(int T) {
        static const bool bucket = [] { const char* v = std::getenv("STRATA_Q36_GV_BUCKET"); return !(v && v[0] == '0'); }();
        if (!(bucket && ho_graph)) { graph_run(gs().gv[T], [&] { forward(T, pos, T, use_graph, true); }); return; }
        int b = 16;
        const int need = (int) ((pos + T + kChunkCells - 1) / kChunkCells);
        while (b < need) b *= 2;
        b = std::min(b, (int) ((ctx + kChunkCells - 1) / kChunkCells));
        kvr_ensure(pos + T);
        if (kvr_on) b = std::max(need, std::min(b, kvr_nwin * (KvRam::kSeg / kChunkCells)));
        if (kvr_on && (int64_t) b * kChunkCells > (int64_t) kvr_nwin * KvRam::kSeg) {
            forward(T, pos, T, false, true);
            return;
        }
        graph_nc = b;
        graph_run(gs().gvb[T * 65536 + b], [&] { forward(T, pos, T, use_graph, true); });
        graph_nc = 0;
    }
    template <class F> void graph_run(cudaGraphExec_t& gx, F body) {
        if (!use_graph) { body(); return; }
        if (!gx) {
            HoTmpl& tm = ho_tmpls[&gx];
            tm = HoTmpl();
            if (ho_graph) ho_tmpl_cur = &tm;
            cudaGraph_t graph = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            body();
            CK(cudaStreamEndCapture(st, &graph));
            ho_tmpl_cur = nullptr;
            CK(cudaGraphInstantiate(&gx, graph, 0));
            CK(cudaGraphDestroy(graph));
        }
        if (ho_graph && ho_thread && ho_fast()) {   // WH1: the worker gets this launch's jobs before the launch call
            // Safe: each job's seq is the epoch this launch's k_ho_epoch leaves on the device (ho_ep_d mirrors ho_ep), and
            // the worker spins until k_ho_publish of this launch writes exactly that value to the layer's routing flag;
            // earlier launches wrote smaller epochs, so nothing runs before this launch's routing is in mapped memory.
            const auto it = ho_tmpls.find(&gx);
            if (it != ho_tmpls.end() && it->second.eps > 0) {
                const unsigned ep0 = ho_ep;
                ho_ep += (unsigned) it->second.eps;
                for (const auto& j : it->second.jobs) ho_push({j.first, j.second, ho_ep});
                CK(cudaGraphLaunch(gx, st));
                if (ho_log())
                    std::fprintf(stderr, "HOLOG graph launch eps %d jobs %zu ho_ep %u\n", it->second.eps, it->second.jobs.size(), ep0),
                        std::fflush(stderr);
                ho_run();
                return;
            }
        }
        CK(cudaGraphLaunch(gx, st));
        if (ho_log()) {
            const auto it = ho_tmpls.find(&gx);
            std::fprintf(stderr, "HOLOG graph launch eps %d jobs %zu ho_ep %u\n", it != ho_tmpls.end() ? it->second.eps : -1,
                         it != ho_tmpls.end() ? it->second.jobs.size() : (size_t) 0, ho_ep), std::fflush(stderr);
        }
        if (ho_graph) {   // R1: this launch's epoch; its CPU jobs, then wait for them (as ho_run() at a forward's end)
            const auto it = ho_tmpls.find(&gx);
            if (it != ho_tmpls.end() && it->second.eps > 0) {
                ho_ep += (unsigned) it->second.eps;
                for (const auto& j : it->second.jobs) {
                    if (ho_thread) ho_push({j.first, j.second, ho_ep});
                    else ho_pending.push_back({j.first, j.second, ho_ep});
                }
                ho_run();
            }
        }
    }

    // ---- pictures (--vision).  A request with pictures hands the engine its rows (the encoder's, in prompt order), the
    // cell -> row map of its <|image_pad|> cells and the M-RoPE table of its prompt cells; the cells below the prompt
    // length take their rotary positions from the table, the text after it continues at cell + delta (what the pictures
    // did not use of their cells: llama.cpp's mtmd advances the text position by max(nx, ny) per picture).
    bool img_active = false;
    void set_images(const std::vector<float>& rows, const std::vector<int32_t>& cell_row, const std::vector<int32_t>& mrope,
                    int64_t n_prompt, int32_t delta) {
        const size_t need = rows.size();
        if (need > img_cap) {
            CK(cudaDeviceSynchronize());
            if (d_img) CK(cudaFree(d_img));
            CK(cudaMalloc((void**) &d_img, need * 4));
            img_cap = need;
        }
        CK(cudaMemcpy(d_img, rows.data(), need * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_mtab, mrope.data(), mrope.size() * 4, cudaMemcpyHostToDevice));
        img_map = cell_row;
        img_prompt_cells = n_prompt;
        img_active = true;
        set_delta(delta);
    }
    void clear_images() {
        img_map.clear();
        img_active = false;
        img_prompt_cells = 0;
        mtab_now = nullptr;
        map_on = false;
        set_delta(0);
    }
    /// A forward over the cells [c0, c0 + T): the picture rows of its cells, and the table when it is a prompt's.
    void chunk_pictures(int64_t c0, int T) {
        mtab_now = nullptr;
        map_on = false;
        if (!img_active) return;
        if (c0 < img_prompt_cells) mtab_now = d_mtab;
        bool any = false;
        for (int j = 0; j < T; ++j) {
            const int64_t c = c0 + j;
            const int32_t v = c < (int64_t) img_map.size() ? img_map[(size_t) c] : -1;
            h_map[j] = v;
            any = any || v >= 0;
        }
        if (any) {
            CK(cudaMemcpyAsync(d_map, h_map, (size_t) T * 4, cudaMemcpyHostToDevice, st));
            map_on = true;
        }
    }

    /// The tokens at the current position: a prompt in chunks (eager), one token from the decode graph.  The last
    /// token's logits stay in `logits` (its greedy pick in `pick`), hlast its normed hidden.  With the MTP block the
    /// prompt also runs through it (its K / V for every position: row q reads h_{q-1} and token q).  on_chunk(done) runs
    /// after every chunk; false ends the read there (a cancelled request): the tokens processed are returned.
    template <class F> int64_t process(const int32_t* toks, int64_t n, F on_chunk_) {
        const int N = (int) m->g.n_embd;
        auto on_chunk = [&](int64_t done) -> bool {   // a callback returning void never cancels
            if constexpr (std::is_void_v<decltype(on_chunk_(done))>) {
                on_chunk_(done);
                return true;
            } else {
                return on_chunk_(done);
            }
        };
        if (n == 1) {
            CK(cudaStreamSynchronize(st));   // the pinned staging is free again
            hpin[0] = toks[0];
            hpin[1] = (int32_t) pos;
            CK(cudaMemcpyAsync(tok, hpin, 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(pos0, hpin + 1, 4, cudaMemcpyHostToDevice, st));
            chunk_pictures(pos, 1);
            rows_deferred = true;
            // a prompt cell of a picture request (its rotary position is in the table, its row a picture's) runs eagerly
            if (mtab_now || map_on) forward(1, pos, 1, false, false);
            else if (ho_graph) {   // R1: a graph per power-of-two bucket of the context's chunks
                int b = 16;
                const int need = (int) ((pos + 1 + kChunkCells - 1) / kChunkCells);
                while (b < need) b *= 2;
                b = std::min(b, (int) ((ctx + kChunkCells - 1) / kChunkCells));
                kvr_ensure(pos + 1);   // (R7: the window grows before the graph runs; its replay skips forward())
                if (kvr_on)   // the bucket capped at the window (it covers the position once grown): a graph per window size past it
                    b = std::max(need, std::min(b, kvr_nwin * (KvRam::kSeg / kChunkCells)));
                if (kvr_on && (int64_t) b * kChunkCells > (int64_t) kvr_nwin * KvRam::kSeg) {
                    forward(1, pos, 1, false, false);   // KV_RAM past the window: its staging copies are host-driven, eager
                } else {
                    graph_nc = b;
                    graph_run(gs().g1b[b], [&] { forward(1, pos, 1, use_graph, false); });
                    graph_nc = 0;
                }
            } else graph_run(gs().g1, [&] { forward(1, pos, 1, use_graph, false); });
            mtab_now = nullptr;
            map_on = false;
            rows_deferred = false;
            CK(cudaMemcpyAsync(hlast, hmain, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
            pos += 1;
            after_rows(1);
            on_chunk(1);
            return 1;
        }
        for (int64_t i = 0; i < n;) {
            // layer-major: the full chunks in super-chunks (no pictures; a partial last chunk takes the path below)
            if (lm_on && !img_active && m->hybrid && n - i >= 2 * (int64_t) tmax) {
                // whole chunks; the prompt's last super-chunk also takes a partial last chunk above hybrid_t rows
                const int64_t rem = n - i;
                int ns = (int) std::min<int64_t>((int64_t) lm_chunks * tmax, rem / tmax * tmax);
                const int64_t tail = rem - ns;
                if (tail > hybrid_t && tail < tmax && ns + tail <= (int64_t) (lm_chunks + (lm_tail ? 1 : 0)) * tmax)
                    ns += (int) tail;
                lm_ck_chunk = -1;
                if (ck_req > pos && ck_req < pos + ns && (ck_req - pos) % tmax == 0) {
                    ck_alloc();
                    lm_ck_chunk = (int) ((ck_req - pos) / tmax);
                }
                forward_lm(ns, pos, toks + i, i + ns == n);
                if (lm_ck_chunk > 0) {   // the copies are in: the checkpoint's cells
                    CK(cudaStreamSynchronize(st));
                    ckpt[(size_t) cur].live.assign(ck_req_ids, ck_req_ids + ck_req);
                    ck_req_done = true;
                    lm_ck_chunk = -1;
                }
                if (m->has_mtp && mtp_d > 0) forward_mtp_lm(ns, pos);
                CK(cudaMemcpyAsync(hlast, lm_H + (size_t) (ns - 1) * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
                pos += ns;
                i += ns;
                CK(cudaStreamSynchronize(st));
                if (ck_req == pos && !ck_req_done) { ck_save(ck_req_ids, ck_req); ck_req_done = true; }
                if (!on_chunk(i)) {
                    if (m->hybrid) { rebalance(hybrid_swaps_after_prompt, false); prompt_decay(n); } r6_after_prompt(); trim_after_prompt(); q36_fault_mark("after a prompt");
                    return i;
                }
                continue;
            }
            const int T = (int) std::min<int64_t>(tmax, n - i);
            CK(cudaStreamSynchronize(st));
            hpin[1] = (int32_t) pos;
            CK(cudaMemcpyAsync(tok, toks + i, (size_t) T * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(pos0, hpin + 1, 4, cudaMemcpyHostToDevice, st));
            chunk_pictures(pos, T);
            forward(T, pos, i + T == n ? 1 : 0, false, false);
            if (m->has_mtp && mtp_d > 0) {
                // seeds: h_{q-1} for each row q: hlast, then this chunk's rows 0 .. T - 2 (in `y`, free here)
                CK(cudaMemcpyAsync(mtp_seed(), hlast, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
                if (T > 1)
                    CK(cudaMemcpyAsync(mtp_seed() + N, hmain, (size_t) (T - 1) * N * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(tok_m, toks + i, (size_t) T * 4, cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(pos0_m, hpin + 1, 4, cudaMemcpyHostToDevice, st));
                forward_mtp(T, pos, mtp_seed(), false, false, mtp_kvonly_on());   // (a prompt pass: WK1 applies)
            }
            CK(cudaMemcpyAsync(hlast, hmain + (size_t) (T - 1) * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
            pos += T;
            CK(cudaStreamSynchronize(st));
            if (ck_req == pos && !ck_req_done) { ck_save(ck_req_ids, ck_req); ck_req_done = true; }
            mtab_now = nullptr;
            map_on = false;
            if (!on_chunk(i + T)) {
                if (m->hybrid) { rebalance(hybrid_swaps_after_prompt, false); prompt_decay(n); } r6_after_prompt(); trim_after_prompt(); q36_fault_mark("after a prompt");
                return i + T;
            }
            i += T;
        }
        if (m->hybrid) { rebalance(hybrid_swaps_after_prompt, false); prompt_decay(n); } r6_after_prompt(); trim_after_prompt(); q36_fault_mark("after a prompt");
        return n;
    }
    /// STRATA_Q36_PROMPT_DECAY=1 (opt-in): after a prompt of more than a few hundred tokens, its routing counts are
    /// scaled down to about one rebalance period's worth, and the first decode rebalance may swap 16 experts a layer:
    /// the slots then follow what the answer uses within ~32 tokens instead of keeping the prompt's experts for hundreds
    /// (after a 24K-token prompt 32% of decode's entries hit a slot, against 52% on a short question). Which experts sit
    /// in VRAM changes only where an expert is computed, not what is computed.
    int decode_swaps_once = 0;
    void prompt_decay(int64_t n) {
        static const bool on = [] { const char* v = std::getenv("STRATA_Q36_PROMPT_DECAY"); return v && v[0] == '1'; }();
        if (!on || n < 256) return;
        const double want = (double) rebal_every() * (double) m->top_k;
        for (Hy& H : hy) {
            double sum = 0.0;
            for (double v : H.score) sum += v;
            if (sum > want)
                for (double& v : H.score) v *= want / sum;
        }
        decode_swaps_once = 16;
    }

    // ---- batch rows: one decode window for the next token of several sessions
    struct Row { int slot; int32_t tok; };
    long long win_count = 0;
    std::map<int, cudaGraphExec_t> row_graphs;   // by (rows, groups, kind): graphs of the batch windows
    /// A slot's rows of one window: `n` consecutive cells from the session's position (1: the next token; 2: also an MTP
    /// proposal the window verifies).
    struct Group { int slot; int n; int32_t tok[2]; };
    int32_t rows_pick[kVerify] = {};
    int rows_G_last = 0;   // groups of the window run last (commit_rows takes their keep counts)

    void run_graph_key(int key, const std::function<void()>& body) {
        if (!use_graph) { body(); return; }
        if (!rows_graph()) {   // eager (the body reads use_graph as its graph_mode)
            use_graph = false;
            body();
            use_graph = true;
            return;
        }
        graph_run(row_graphs[key], body);
    }
    /// A batch window as a graph only where its hybrid layers can be captured: with the handoff in rows mode (ROWS-HO), or
    /// with no hybrid main layer. Else eager: the plain hybrid path copies the routing to the host and waits inside the layer,
    /// which a capture cannot hold (the crash of 2026-11-15 with HO_GRAPH and two slots).
    bool rows_graph() const { return use_graph && (!main_hybrid || (rows_ho() && ho_graph)); }

    /// One window over the groups' rows.  `verify`: a verify window - the GDN state is read, not written (commit_rows writes
    /// it for the kept rows) and the sessions' positions stay.  The greedy picks end up in rows_pick (one per row), every
    /// row's logits in `logits`.  Without verify the sessions' positions advance by their rows.
    void run_rows(const Group* gr, int G, bool verify) {
        sess[(size_t) cur].pos = pos;
        CK(cudaStreamSynchronize(st));   // the pinned staging is free again
        int64_t pmax = 0;
        int T = 0;
        for (int g = 0; g < G; ++g) {
            const Sess& ss = sess[(size_t) gr[g].slot];
            hrow[40 + g] = gr[g].slot;
            hrow[48 + g] = T;
            hrow[56 + g] = gr[g].n;
            for (int j = 0; j < gr[g].n; ++j) {
                hrow[T] = gr[g].tok[j];
                hrow[8 + T] = (int32_t) (ss.pos + j);
                hrow[16 + T] = gr[g].slot;
                hrow[24 + T] = ss.rdelta;
                ++T;
            }
            pmax = std::max<int64_t>(pmax, ss.pos + gr[g].n - 1);
        }
        CK(cudaMemcpyAsync(tok, hrow, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rcell, hrow + 8, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rslot, hrow + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rdelta, hrow + 24, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_gslot, hrow + 40, (size_t) G * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_grow0, hrow + 48, (size_t) G * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_gcnt, hrow + 56, (size_t) G * 4, cudaMemcpyHostToDevice, st));
        // ROWS-SPLIT: a plain window of an even number of groups as two pipelined halves (only with the rows' handoff)
        // (odd G: only with more than two parts, where each session can be a part of its own)
        const bool split = rows_split() && d_grow0b && !verify && G >= 2 && ho && rows_ho() && ho_ns > 0 &&
                           ho_ids.size() >= (size_t) kParts * ho_ns && main_hybrid && (G % 2 == 0 || split_parts() > 2);
        if (split) split_plan(G, T);
        mtab_now = nullptr;
        map_on = false;
        rows_mode = true;
        rows_G = G;
        rows_deferred = true;
        const bool chk = split && split_check_due();
        if (chk) split_snap(gr, G, true);
        static const bool rt_on = std::getenv("STRATA_Q36_ROWS_TIME") != nullptr;   // Q36-B4P diagnostics: windows timed
        const auto rt0 = Clock::now();
        const double rt_cpu0 = hy_cpu_ms, rt_wait0 = hy_wait_ms;
        run_graph_key((split ? split_key() : 0) + (verify ? 1000 : 0) + G * 10 + (T - G), [&] { forward(T, pmax, T, use_graph, verify); });
        if (chk) split_check_run(gr, G, T, pmax);
        if (split && split_bench_due()) split_bench(gr, G, T, pmax);
        split_np = 0;
        rows_deferred = false;
        rows_mode = false;
        CK(cudaMemcpyAsync(hrow + 32, pick, (size_t) T * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        if (rt_on && !chk && !verify) {
            RowsTime& r = rows_time[(split ? 100 : 0) + G];
            ++r.n;
            r.wall += ms_since(rt0);
            r.cpu += hy_cpu_ms - rt_cpu0;
            r.wait += hy_wait_ms - rt_wait0;
            if (r.n % 256 == 0) {
                std::fprintf(stderr, "strata-q36 rows time: split %d G %d: %lld windows, %.2f ms a window, CPU experts %.2f ms, "
                             "handoff worker waiting for routing %.2f ms\n", split ? 1 : 0, G, r.n, r.wall / r.n, r.cpu / r.n, r.wait / r.n);
                r = RowsTime();
            }
        }
        for (int r = 0; r < T; ++r) rows_pick[r] = hrow[32 + r];
        if (!verify)
            for (int g = 0; g < G; ++g) sess[(size_t) gr[g].slot].pos += gr[g].n;
        pos = sess[(size_t) cur].pos;
        rows_G_last = G;
        if (m->hybrid) {
            count_rows(T);
            tier_commit();
            if (++win_count % rebal_every() == 0) rebalance(rebal_swaps());
        }
    }
    /// ROWS-SPLIT check (STRATA_Q36_SPLIT_CHECK=N, test only): the first N split windows (then every 64th) run four times
    /// from the same state (the windows' sessions' delta-net states saved to the host and put back; the K / V cells are
    /// rewritten with the same cells): A the pipelined split, A2 it again, B the halves one after the other (no pipelining:
    /// the same kernels, T of a half), C unsplit. A = A2 = B bitwise says the pipelining reads and writes the right
    /// buffers; C - A is what the rows count changes in the kernels. The window then goes on with C's picks.
    int split_chk_n = -1, split_chk_i = 0;
    struct RowsTime { long long n = 0; double wall = 0, cpu = 0, wait = 0; };
    std::map<int, RowsTime> rows_time;   // STRATA_Q36_ROWS_TIME: by (split, groups)
    bool split_serial = false;
    std::vector<std::vector<uint8_t>> split_saved;
    bool split_check_due() {
        if (split_chk_n < 0) {
            const char* v = std::getenv("STRATA_Q36_SPLIT_CHECK");
            split_chk_n = v ? std::max(0, std::atoi(v)) : 0;
        }
        if (split_chk_n == 0) return false;
        const int i = split_chk_i++;
        return i < split_chk_n || i % 64 == 0;
    }
    void split_snap(const Group* gr, int G, bool save) {
        CK(cudaStreamSynchronize(st));
        size_t k = 0;
        if (save) split_saved.clear();
        for (int g = 0; g < G; ++g) {
            Sess& ss = sess[(size_t) gr[g].slot];
            for (size_t l = 0; l < m->layers.size(); ++l) {
                if (m->layers[l].attn) continue;
                void* ptr[2] = {ss.conv[l], ss.S[l]};
                const size_t nb[2] = {conv_bytes(), s_bytes()};
                for (int j = 0; j < 2; ++j, ++k) {
                    if (save) {
                        split_saved.emplace_back(nb[j]);
                        CK(cudaMemcpy(split_saved.back().data(), ptr[j], nb[j], cudaMemcpyDeviceToHost));
                    } else {
                        CK(cudaMemcpy(ptr[j], split_saved[k].data(), nb[j], cudaMemcpyHostToDevice));
                    }
                }
            }
        }
        CK(cudaDeviceSynchronize());
    }
    /// SPLIT_BENCH (STRATA_Q36_SPLIT_BENCH=W, diagnostics): at the W-th split window, the window replayed from the same state
    /// (restored before each replay) 16 times per variant, each timed from the launch to the stream's end: unsplit, split on
    /// two streams, split on one, and the same three captured without the CPU experts (the GPU's own time; garbage rows)
    int split_bench_w = -1, split_bench_i = 0;
    bool split_bench_due() {
        if (split_bench_w < 0) {
            const char* v = std::getenv("STRATA_Q36_SPLIT_BENCH");
            split_bench_w = v ? std::max(0, std::atoi(v)) : 0;
        }
        return split_bench_w > 0 && ++split_bench_i == split_bench_w;
    }
    void split_bench(const Group* gr, int G, int T, int64_t pmax) {
        split_snap(gr, G, true);   // (the state after the window: the replays start from it, and it is put back at the end)
        std::vector<float> keep_lg((size_t) T * m->g.n_vocab);
        std::vector<int32_t> keep_pk((size_t) T);
        CK(cudaMemcpy(keep_lg.data(), logits, keep_lg.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(keep_pk.data(), pick, keep_pk.size() * 4, cudaMemcpyDeviceToHost));
        const int key = G * 10 + (T - G);
        struct V { const char* name; int parts; int streams; bool nocpu; };
        const V vs[] = {{"unsplit", 0, 0, false}, {"2 parts, streams", 2, 2, false}, {"2 parts, one stream", 2, 1, false},
                        {"4 parts, streams", 4, 2, false}, {"3 parts, streams", 3, 2, false},
                        {"unsplit, no CPU", 0, 0, true}, {"2 parts, streams, no CPU", 2, 2, true},
                        {"2 parts, one stream, no CPU", 2, 1, true}, {"4 parts, streams, no CPU", 4, 2, true}};
        for (const V& v : vs) {
            if (v.parts > G) continue;
            double tot = 0, mn = 1e9;
            const double cpu0 = hy_cpu_ms, wait0 = hy_wait_ms;
            for (int rep = 0; rep < 17; ++rep) {
                split_snap(gr, G, false);
                split_parts_force = v.parts;
                split_streams_force = v.streams;
                bench_nocpu = v.nocpu;
                if (v.parts) split_plan(G, T);
                else split_np = 0;
                const int k = v.parts ? split_key() + key : (v.nocpu ? 20000 : 0) + key;
                const auto t0 = Clock::now();
                run_graph_key(k, [&] { forward(T, pmax, T, use_graph, false); });
                CK(cudaStreamSynchronize(st));
                const double ms = ms_since(t0);
                if (rep > 0) tot += ms, mn = std::min(mn, ms);   // (the first: the capture)
                bench_nocpu = false;
                split_streams_force = split_parts_force = 0;
                split_np = 0;
            }
            std::fprintf(stderr, "strata-q36 split bench: G %d T %d at %lld: %-28s %.2f ms a window (min %.2f), CPU experts %.2f ms, "
                         "worker waiting %.2f ms\n", G, T, (long long) pmax, v.name, tot / 16, mn, (hy_cpu_ms - cpu0) / 17,
                         (hy_wait_ms - wait0) / 17);
        }
        split_snap(gr, G, false);
        CK(cudaMemcpy(logits, keep_lg.data(), keep_lg.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(pick, keep_pk.data(), keep_pk.size() * 4, cudaMemcpyHostToDevice));
    }
    void split_check_run(const Group* gr, int G, int T, int64_t pmax) {
        const size_t V = (size_t) m->g.n_vocab;
        auto grab = [&](std::vector<float>& lg, std::vector<int32_t>& pk) {
            CK(cudaStreamSynchronize(st));
            lg.resize((size_t) T * V);
            pk.resize((size_t) T);
            CK(cudaMemcpy(lg.data(), logits, lg.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(pk.data(), pick, pk.size() * 4, cudaMemcpyDeviceToHost));
        };
        std::vector<float> la, la2, lb, lc;
        std::vector<int32_t> pa, pa2, pb_, pc;
        grab(la, pa);
        const int key = G * 10 + (T - G);
        split_snap(gr, G, false);
        run_graph_key(split_key() + key, [&] { forward(T, pmax, T, use_graph, false); });
        grab(la2, pa2);
        split_snap(gr, G, false);
        split_serial = true;
        run_graph_key(split_key() + key, [&] { forward(T, pmax, T, use_graph, false); });
        split_serial = false;
        grab(lb, pb_);
        split_snap(gr, G, false);
        const int np = split_np;
        split_np = 0;
        run_graph_key(key, [&] { forward(T, pmax, T, use_graph, false); });
        split_np = np;
        grab(lc, pc);
        auto cmp = [&](const std::vector<float>& a, const std::vector<float>& b, int& rows_eq) {
            double md = 0;
            rows_eq = 0;
            for (int r = 0; r < T; ++r) {
                bool eq = std::memcmp(a.data() + (size_t) r * V, b.data() + (size_t) r * V, V * 4) == 0;
                rows_eq += eq;
                for (size_t i = 0; i < V; ++i) md = std::max(md, (double) std::fabs(a[(size_t) r * V + i] - b[(size_t) r * V + i]));
            }
            return md;
        };
        int e_a2, e_b, e_c;
        const double d_a2 = cmp(la, la2, e_a2), d_b = cmp(la, lb, e_b), d_c = cmp(la, lc, e_c);
        int pk_c = 0, pk_b = 0;
        for (int r = 0; r < T; ++r) pk_c += pa[(size_t) r] == pc[(size_t) r], pk_b += pa[(size_t) r] == pb_[(size_t) r];
        std::fprintf(stderr, "strata-q36 split check %d: %d parts, G %d T %d at %lld: A2 rows bitwise %d/%d (max |d| %.3g), B serial %d/%d "
                     "(%.3g, picks %d/%d), C unsplit %d/%d (%.3g, picks %d/%d)\n", split_chk_i - 1, split_np, G, T, (long long) pmax,
                     e_a2, T, d_a2, e_b, T, d_b, pk_b, T, e_c, T, d_c, pk_c, T);
    }
    /// ROWS-SPLIT: this window's parts (split_parts(), at most G) from run_rows's staging (hrow), their first rows relative
    /// to the part uploaded to d_grow0b
    void split_plan(int G, int T) {
        split_np = std::min(split_parts(), G);
        for (int i = 0; i <= split_np; ++i) {
            split_gb[i] = G * i / split_np;
            split_rb[i] = split_gb[i] < G ? hrow[48 + split_gb[i]] : T;
        }
        for (int i = 0; i < split_np; ++i)
            for (int g = split_gb[i]; g < split_gb[i + 1]; ++g) hrow[64 + g] = hrow[48 + g] - split_rb[i];
        CK(cudaMemcpyAsync(d_grow0b, hrow + 64, (size_t) G * 4, cudaMemcpyHostToDevice, st));
    }
    /// the graph key's split part: 5000 + 100 * parts (+ 1000 for the serial check order, + 3000 for one stream, + 20000
    /// without the CPU experts)
    int split_key() const {
        return 5000 + 100 * split_np + (split_serial ? 1000 : 0) + (split_streams() == 1 ? 3000 : 0) + (bench_nocpu ? 20000 : 0);
    }
    /// One window for the next token of each of the rows' sessions (no proposals): the greedy picks in rows_pick.
    void step_rows(const Row* rows, int nb) {
        Group gr[kVerify];
        for (int r = 0; r < nb; ++r) gr[r] = {rows[r].slot, 1, {rows[r].tok, 0}};
        run_rows(gr, nb, false);
    }
    /// After run_rows(.., verify = true): the GDN state of group g takes its first keep[g] rows (the conv history and the
    /// recurrence run again over the rows' kept inputs, as commit() does) and the session advances by keep[g].
    void commit_rows(const Group* gr, const int* keep, int G) {
        const auto& g = m->g;
        const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, C = (int) g.ssm_conv_channels;
        sess[(size_t) cur].pos = pos;
        for (int i = 0; i < G; ++i) hrow[56 + i] = keep[i];   // (hrow's slot / first-row words are the window's, unchanged)
        CK(cudaMemcpyAsync(d_gcnt, hrow + 56, (size_t) G * 4, cudaMemcpyHostToDevice, st));
        rows_mode = true;
        rows_G = G;
        run_graph_key(2000 + G, [&] {
            for (size_t l = 0; l < m->layers.size(); ++l) {
                const Layer& L = m->layers[l];
                if (L.attn) continue;
                k_conv_seq<<<dim3(C / 128, G), 128, 0, st>>>(nullptr, v_qkv[l], L.conv, hc, C, 2 * HK, m->eps, 1, true,
                                                             d_conv_tab + l * n_sess, d_gslot, d_grow0, d_gcnt);
                k_gdn_seq<<<dim3(HV, G), dim3(128, 4), 0, st>>>(nullptr, v_hc[l], C, v_alpha[l], v_beta[l], z, L.ssm_norm,
                                                                m->eps, nullptr, HK, HV, 1, true, d_S_tab + l * n_sess,
                                                                d_gslot, d_grow0, d_gcnt);
            }
        });
        rows_mode = false;
        CK(cudaStreamSynchronize(st));
        for (int i = 0; i < G; ++i) sess[(size_t) gr[i].slot].pos += keep[i];
        pos = sess[(size_t) cur].pos;
    }

    /// The MTP block over rows of several sessions: row r reads token tok at cell `cell` of session `slot` and the seed
    /// hidden at `seed` (device, n_embd floats); its draft - the block's greedy pick after that row - ends up in
    /// mtp_pick[r], and the block's K / V cells are written.
    struct MtpRow { int slot; int32_t tok; int64_t cell; const float* seed; };
    int32_t mtp_pick[kVerify] = {};
    float* logits_mr = nullptr;
    int32_t* pick_mr = nullptr;
    void mtp_rows(const MtpRow* rows, int T) {
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        if (!logits_mr) {
            logits_mr = dalloc((size_t) kVerify * g.n_vocab);
            pick_mr = dalloc_t<int32_t>(kVerify);
        }
        sess[(size_t) cur].pos = pos;
        CK(cudaStreamSynchronize(st));
        int64_t pmax = 0;
        for (int r = 0; r < T; ++r) {
            hrow[r] = rows[r].tok;
            hrow[8 + r] = (int32_t) rows[r].cell;
            hrow[16 + r] = rows[r].slot;
            hrow[24 + r] = sess[(size_t) rows[r].slot].rdelta;
            pmax = std::max<int64_t>(pmax, rows[r].cell);
            CK(cudaMemcpyAsync(mtp_seed() + (size_t) r * N, rows[r].seed, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
        }
        CK(cudaMemcpyAsync(tok_m, hrow, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rcell, hrow + 8, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rslot, hrow + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rdelta, hrow + 24, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        mtab_now = nullptr;
        map_on = false;
        rows_mode = true;
        rows_G = T;
        rows_deferred = true;
        run_graph_key(3000 + T, [&] {
            K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok_m, T, N, y, st);
            k_rms_ld<<<T, kThreads, 0, st>>>(y, N, m->mtp_enorm, mtp_cat, 2 * N, N, m->eps);                 // [e | ...]
            k_rms_ld<<<T, kThreads, 0, st>>>(mtp_seed(), N, m->mtp_hnorm, mtp_cat + N, 2 * N, N, m->eps);   // [... | h]
            mm(m->eh_proj, mtp_cat, x, T);
            k_rms<<<T, kThreads, 0, st>>>(x, m->mtp.attn_norm, h, N, m->eps);
            layer(m->mtp, m->layers.size(), T, pmax, pos0_m, use_graph, false, m->mtp_shnorm, hmtp);
            mm(m->head, hmtp, logits_mr, T);
            k_argmax<<<dim3(kArgBlocks, T), kThreads, 0, st>>>(logits_mr, (int) g.n_vocab, pick_mr, amv, ami, false);
            k_argmax<<<dim3(1, T), kThreads, 0, st>>>(logits_mr, kArgBlocks, pick_mr, amv, ami, true);
        });
        rows_deferred = false;
        rows_mode = false;
        CK(cudaMemcpyAsync(hrow + 32, pick_mr, (size_t) T * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (int r = 0; r < T; ++r) mtp_pick[r] = hrow[32 + r];
    }
    /// Row r's logits of the last step_rows, on the host.
    void host_logits_row(int r, std::vector<float>& out) {
        out.resize((size_t) m->g.n_vocab);
        CK(cudaMemcpyAsync(out.data(), logits + (size_t) r * m->g.n_vocab, out.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    }

    /// Session dst takes session src's state: the recurrent state, the cache's first src.pos cells, the position, the
    /// pictures' offset (for a conversation read in one session that continues in another).
    void copy_session(int src, int dst) {
        if (src == dst) return;
        ck_drop(dst);
        sess[(size_t) cur].pos = pos;
        const auto& g = m->g;
        const Sess& a = sess[(size_t) src];
        Sess& b = sess[(size_t) dst];
        const size_t C = (size_t) g.ssm_conv_channels;
        // per KV head: its cells' values a row of ctx cells; an 8-bit cache's scales after all values, rows likewise
        const size_t es = kvq8() ? 1 : kv16() ? 2 : 4;
        const size_t row = (size_t) ctx * g.head_dim * es;
        const size_t nb = kvq8() ? (size_t) g.head_dim / kv_qb() : 0;
        const size_t srow = (size_t) ctx * nb * 2, sbase = (size_t) g.n_head_kv * row;
        for (size_t l = 0; l < a.conv.size(); ++l) {
            if (a.conv[l]) {
                CK(cudaMemcpyAsync(b.conv[l], a.conv[l], C * (g.ssm_d_conv - 1) * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(b.S[l], a.S[l], (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4,
                                   cudaMemcpyDeviceToDevice, st));
            }
            if (a.kc[l] && a.pos > 0) {
                for (float* const* pp : {&a.kc[l], &a.vc[l]}) {
                    const char* src = (const char*) *pp;
                    char* dst = (char*) (pp == &a.kc[l] ? b.kc[l] : b.vc[l]);
                    CK(cudaMemcpy2DAsync(dst, row, src, row, (size_t) a.pos * g.head_dim * es, (size_t) g.n_head_kv,
                                         cudaMemcpyDeviceToDevice, st));
                    if (nb)
                        CK(cudaMemcpy2DAsync(dst + sbase, srow, src + sbase, srow, (size_t) a.pos * nb * 2,
                                             (size_t) g.n_head_kv, cudaMemcpyDeviceToDevice, st));
                }
            }
        }
        CK(cudaMemcpyAsync(b.hlast, a.hlast, (size_t) g.n_embd * 4, cudaMemcpyDeviceToDevice, st));
        CK(cudaStreamSynchronize(st));
        b.pos = a.pos;
        b.rdelta = a.rdelta;
        b.live = a.live;
        b.imgs = a.imgs;
        if (dst == cur) load_cur();
    }
    // ---- STRATA_Q36_CKPT=1 (SlenderEngine, Q36-Q Q8): the recurrent state at a prompt's last <|im_start|>, so a
    // follow-up (whose history drops the answer's thinking, so the held tokens never match) continues from the end of
    // the previous user turn instead of reading the whole conversation again. The K/V cells before that point are never
    // rewritten while the checkpoint stands (a read from an earlier cell drops it). Pinned host memory (~63 MB), one a session.
    struct Ckpt {
        std::vector<float*> conv, S;
        float* hlast = nullptr;
        std::vector<int32_t> live;   // the tokens it holds (empty: none)
    };
    std::vector<Ckpt> ckpt;
    static bool ck_on() {
        static const bool on = [] { const char* v = std::getenv("STRATA_Q36_CKPT"); return v && v[0] == '1'; }();
        return on;
    }
    size_t conv_bytes() const { return (size_t) m->g.ssm_conv_channels * (m->g.ssm_d_conv - 1) * 4; }
    size_t s_bytes() const { return (size_t) m->g.ssm_v_heads * m->g.ssm_state_size * m->g.ssm_state_size * 4; }
    /// the current session's state at cell `n` (= pos) as session cur's checkpoint of ids[0, n)
    void ck_alloc() {
        if (ckpt.size() < sess.size()) ckpt.resize(sess.size());
        Ckpt& c = ckpt[(size_t) cur];
        if (c.conv.empty()) {
            c.conv.assign(conv.size(), nullptr);
            c.S.assign(S.size(), nullptr);
            for (size_t l = 0; l < conv.size(); ++l) {
                if (!conv[l]) continue;
                CK(cudaHostAlloc((void**) &c.conv[l], conv_bytes(), cudaHostAllocDefault));
                CK(cudaHostAlloc((void**) &c.S[l], s_bytes(), cudaHostAllocDefault));
            }
            CK(cudaHostAlloc((void**) &c.hlast, (size_t) m->g.n_embd * 4, cudaHostAllocDefault));
        }
    }
    /// STRATA_Q36_CK_DUMP=<file> (tests): the checkpoint's buffers (every layer's conv and S, then hlast) written raw
    void ck_dump() {
        const char* path = std::getenv("STRATA_Q36_CK_DUMP");
        if (!path || (size_t) cur >= ckpt.size()) return;
        const Ckpt& c = ckpt[(size_t) cur];
        if (c.conv.empty()) return;
        CK(cudaStreamSynchronize(st));
        std::FILE* f = std::fopen(path, "wb");
        if (!f) return;
        for (size_t l = 0; l < c.conv.size(); ++l) {
            if (!c.conv[l]) continue;
            std::fwrite(c.conv[l], 1, conv_bytes(), f);
            std::fwrite(c.S[l], 1, s_bytes(), f);
        }
        std::fwrite(c.hlast, 4, (size_t) m->g.n_embd, f);
        std::fclose(f);
    }
    void ck_copy_layer(size_t l) {   // (ck_alloc first; on the stream, between the layer's chunks)
        Ckpt& c = ckpt[(size_t) cur];
        if (l >= conv.size() || !conv[l]) return;
        CK(cudaMemcpyAsync(c.conv[l], conv[l], conv_bytes(), cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(c.S[l], S[l], s_bytes(), cudaMemcpyDeviceToHost, st));
    }
    void ck_save(const int32_t* ids, int64_t n) {
        if (ckpt.size() < sess.size()) ckpt.resize(sess.size());
        Ckpt& c = ckpt[(size_t) cur];
        if (c.conv.empty()) {
            c.conv.assign(conv.size(), nullptr);
            c.S.assign(S.size(), nullptr);
            for (size_t l = 0; l < conv.size(); ++l) {
                if (!conv[l]) continue;
                CK(cudaHostAlloc((void**) &c.conv[l], conv_bytes(), cudaHostAllocDefault));
                CK(cudaHostAlloc((void**) &c.S[l], s_bytes(), cudaHostAllocDefault));
            }
            CK(cudaHostAlloc((void**) &c.hlast, (size_t) m->g.n_embd * 4, cudaHostAllocDefault));
        }
        for (size_t l = 0; l < conv.size(); ++l) {
            if (!conv[l]) continue;
            CK(cudaMemcpyAsync(c.conv[l], conv[l], conv_bytes(), cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(c.S[l], S[l], s_bytes(), cudaMemcpyDeviceToHost, st));
        }
        CK(cudaMemcpyAsync(c.hlast, hlast, (size_t) m->g.n_embd * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        c.live.assign(ids, ids + n);
    }
    const std::vector<int32_t>* ck_live(int s) const {
        return (size_t) s < ckpt.size() && !ckpt[(size_t) s].live.empty() ? &ckpt[(size_t) s].live : nullptr;
    }
    void ck_drop(int s) {
        if ((size_t) s < ckpt.size()) ckpt[(size_t) s].live.clear();
    }
    /// session cur back to its checkpoint (pos = its length)
    void ck_restore() {
        const Ckpt& c = ckpt[(size_t) cur];
        for (size_t l = 0; l < conv.size(); ++l) {
            if (!conv[l]) continue;
            CK(cudaMemcpyAsync(conv[l], c.conv[l], conv_bytes(), cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(S[l], c.S[l], s_bytes(), cudaMemcpyHostToDevice, st));
        }
        CK(cudaMemcpyAsync(hlast, c.hlast, (size_t) m->g.n_embd * 4, cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));
        pos = (int64_t) c.live.size();
        sess[(size_t) cur].pos = pos;
    }
    /// where a prompt is split for its checkpoint: the last whole-chunk boundary (from `from`, in prompt chunks of tmax)
    /// before its last <|im_start|> (the answer's own header follows; it must be within the last 64 tokens), so the read
    /// runs the same chunks as without the split (the same arithmetic) and a follow-up re-reads under a chunk of the old
    /// turn; at least 512 tokens kept; -1: no split
    int64_t ck_cut(const int32_t* ids, int64_t n, int64_t from) const {
        constexpr int32_t kImStart = 248045;
        for (int64_t i = n - 1; i > from && i >= n - 64; --i)
            if (ids[i] == kImStart) {
                const int64_t at = ck_exact() ? i : from + (i - from) / tmax * tmax;
                return at - from >= 512 ? at : -1;
            }
        return -1;
    }
    // TS5 (Q36-T, STRATA_Q36_CK_EXACT=1): the checkpoint at the prompt's last <|im_start|> itself, not the chunk boundary
    // below it: the read is split there (the few tokens after it go through the rows path), so a follow-up reads only the
    // answer and its own text, not the ~tmax / 2 prompt tokens before the cut again. The prompt's tail is grouped
    // differently: a rounding-level change
    static bool ck_exact() {
        static const bool on = [] { const char* v = std::getenv("STRATA_Q36_CK_EXACT"); return v && v[0] == '1'; }();
        return on;
    }
    int hybrid_swaps_after_prompt = 2048;
    /// the MTP seed rows of a prompt chunk: a buffer the block's own forward does not use (`moe_out`, [tmax][N])
    float* mtp_seed() { return moe_out; }

    /// One speculative step with D MTP drafts (greedy): `x` is the next token (decided, not processed); `fix` the
    /// tokens of the rows the block must redo first (the drafts the last window accepted, seeded by hmain rows
    /// 0 .. fix.size() - 1 of that window).  Drafts d1 .. dD, then the window [x, d1 .. dD] through the main model;
    /// returns the accepted count a and writes the picks of rows 0 .. a (row a's pick is the token after them).
    /// `cancel`: a stop asked for before the state moves keeps only x (the caller then emits no draft), so that a request
    /// stopped mid-answer leaves the state at the tokens it has shown: a conversation that continues from them (the server's
    /// hand-over of a stopped request to a batch slot) reuses it instead of reading them again.
    /// `sample_row` (sampled requests): the token for verify row r is drawn from that row's logits by the request's
    /// sampler instead of taken greedily; the drafts are accepted while the drawn token equals them and the first
    /// draw that differs is the next token (sample-and-match, as llama.cpp's speculative decoding without draft
    /// probabilities: every token comes from the target model's distribution given the tokens before it).
    /// Q16, STRATA_Q36_LOOKUP=D (server): drafts copied from the context (the tokens that followed the latest earlier
    /// occurrence of the last n tokens, n = STRATA_Q36_LOOKUP_N (4) down to 2), checked in one verify window of x and
    /// the drafts (the MTP path's window, commit and per-row sampling). Returns how many drafts were kept; drafts is
    /// cut to what was offered.
    static int lookup_drafts(const std::vector<int32_t>& ctx_toks, int D, std::vector<int32_t>& drafts) {
        drafts.clear();
        static const int nmax = [] { const char* v = std::getenv("STRATA_Q36_LOOKUP_N"); return v ? std::max(1, std::atoi(v)) : 4; }();
        const int64_t L = (int64_t) ctx_toks.size();
        for (int n = std::min<int64_t>(nmax, L - 1); n >= 2; --n) {
            const int32_t* tail = ctx_toks.data() + L - n;
            for (int64_t i = L - n - 1; i >= 0; --i) {   // the latest earlier match
                if (ctx_toks[(size_t) i] != tail[0] || std::memcmp(ctx_toks.data() + i, tail, (size_t) n * 4) != 0) continue;
                for (int64_t j = i + n; j < L && (int) drafts.size() < D; ++j) drafts.push_back(ctx_toks[(size_t) j]);
                return (int) drafts.size();
            }
        }
        return 0;
    }
    int verify_drafts(int x_tok, std::vector<int32_t>& drafts, int32_t* picks, const std::atomic<bool>* cancel,
                      const std::function<int(int)>* sample_row) {
        int D = (int) drafts.size();
        if (main_hybrid) D = std::min<int>(D, (int) (rebal_every() - pos % rebal_every()) - 1);
        D = std::max(0, std::min(D, kVerify - 1));
        drafts.resize((size_t) D);
        CK(cudaStreamSynchronize(st));
        const int T = D + 1;
        hpin[16] = x_tok;
        for (int d = 0; d < D; ++d) hpin[17 + d] = drafts[(size_t) d];
        hpin[1] = (int32_t) pos;
        CK(cudaMemcpyAsync(tok, hpin + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(pos0, hpin + 1, 4, cudaMemcpyHostToDevice, st));
        rows_deferred = true;
        if (ho_log()) std::fprintf(stderr, "HOLOG verify window T %d\n", T), std::fflush(stderr);
        verify_run(T);
        if (ho_log()) std::fprintf(stderr, "HOLOG verify window done\n"), std::fflush(stderr);
        rows_deferred = false;
        int a = 0;
        if (sample_row) {
            int t = (*sample_row)(0);
            while (a < D && t == drafts[(size_t) a]) {
                ++a;
                t = (*sample_row)(a);
            }
            if (cancel != nullptr && cancel->load() && a > 0) {
                a = 0;
                t = (*sample_row)(0);
            }
            for (int i = 0; i < a; ++i) picks[i] = drafts[(size_t) i];
            picks[a] = t;
        } else {
            CK(cudaMemcpyAsync(hpin + 2, pick, (size_t) T * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            while (a < D && hpin[2 + a] == drafts[(size_t) a]) ++a;
            if (cancel != nullptr && cancel->load()) a = 0;
            for (int i = 0; i <= a; ++i) picks[i] = hpin[2 + i];
        }
        commit(a + 1);
        CK(cudaMemcpyAsync(hlast, hmain + (size_t) a * N_embd(), (size_t) N_embd() * 4, cudaMemcpyDeviceToDevice, st));
        pos += a + 1;
        after_rows(a + 1);
        return a;
    }
    int N_embd() const { return (int) m->g.n_embd; }
    int spec_step(int x_tok, const std::vector<int32_t>& fix, int D, std::vector<int32_t>& drafts, int32_t* picks,
                  const std::atomic<bool>* cancel = nullptr, const std::function<int(int)>* sample_row = nullptr) {
        const int N = (int) m->g.n_embd;
        if (main_hybrid) D = std::min<int>(D, (int) (rebal_every() - pos % rebal_every()) - 1);
        const int T0 = (int) fix.size() + 1;   // the redo rows and the row of x
        auto w0a = Clock::now();
        CK(cudaStreamSynchronize(st));
        auto w0lap = [&](int k) {   // (W0: the part ends when its GPU work has)
            if (!w0t) return;
            CK(cudaStreamSynchronize(st));
            w0_ms[k] += ms_since(w0a);
            w0a = Clock::now();
        };
        w0lap(0);
        // rows of the first MTP call: (hmain row i, fix[i]) at positions pos - fix.size() + i, then (hlast, x) at pos
        for (int i = 0; i < (int) fix.size(); ++i) hpin[16 + i] = fix[(size_t) i];
        hpin[16 + fix.size()] = x_tok;
        hpin[1] = (int32_t) (pos - (int64_t) fix.size());
        CK(cudaMemcpyAsync(tok_m, hpin + 16, (size_t) T0 * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(pos0_m, hpin + 1, 4, cudaMemcpyHostToDevice, st));
        // seeds: hmain rows 0 .. fix - 1 are the h of the positions before the fixed rows; hlast is that before x
        float* seeds = mtp_seed();
        if (!fix.empty())
            CK(cudaMemcpyAsync(seeds, hmain, fix.size() * (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(seeds + fix.size() * (size_t) N, hlast, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
        if (ho_log()) std::fprintf(stderr, "HOLOG spec: first MTP call T0 %d at %lld\n", T0, (long long) pos), std::fflush(stderr);
        mtp_run(T0, pos - (int64_t) fix.size(), seeds, D > 0);
        if (ho_log()) std::fprintf(stderr, "HOLOG spec: first MTP call queued\n"), std::fflush(stderr);
        drafts.assign((size_t) D, 0);
        // M6: draft d's top probability below the switch's p: the drafts after it are not run (D becomes d + 1)
        const bool pm = pmax_m != nullptr;
        last_skipped = 0;
        if (pm) pmin_all += D;
        auto pmin_cut = [&](int d) {
            if (!pm || d + 1 >= D || hpmax[0] >= draft_pmin()) return false;
            last_skipped = D - (d + 1);
            pmin_skip += last_skipped;
            D = d + 1;
            drafts.resize((size_t) D);
            return true;
        };
        if (D > 0) {
            CK(cudaMemcpyAsync(hpin + 2, pick_m, 4, cudaMemcpyDeviceToHost, st));
            if (pm) CK(cudaMemcpyAsync(hpmax, pmax_m, 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            drafts[0] = hpin[2];
        }
        w0lap(1);
        if (w0c && D > 0) w0_grab(0);
        if (D > 0) pmin_cut(0);
        int last_row = T0 - 1;   // the row of the previous MTP call whose output seeds the next draft
        for (int d = 1; d < D; ++d) {   // chained: (the block's own output, the last draft) at the next position
            hpin[0] = drafts[(size_t) d - 1];
            hpin[1] = (int32_t) (pos + d);
            CK(cudaMemcpyAsync(tok_m, hpin, 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(pos0_m, hpin + 1, 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(seeds, hmtp + (size_t) last_row * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
            last_row = 0;
            if (mtp_graph) graph_run(gs().gm1, [&] { forward_mtp(1, pos + d, seeds, true, use_graph); });
            else mtp_run(1, pos + d, seeds, true);
            CK(cudaMemcpyAsync(hpin + 2, pick_m, 4, cudaMemcpyDeviceToHost, st));
            if (pm) CK(cudaMemcpyAsync(hpmax, pmax_m, 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            drafts[(size_t) d] = hpin[2];
            if (w0c) w0_grab(d);
            if (pmin_cut(d)) break;
        }
        w0lap(2);
        // the verify window
        const int T = D + 1;
        hpin[16] = x_tok;
        for (int d = 0; d < D; ++d) hpin[17 + d] = drafts[(size_t) d];
        hpin[1] = (int32_t) pos;
        CK(cudaMemcpyAsync(tok, hpin + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(pos0, hpin + 1, 4, cudaMemcpyHostToDevice, st));
        rows_deferred = true;
        if (ho_log()) std::fprintf(stderr, "HOLOG verify window T %d\n", T), std::fflush(stderr);
        verify_run(T);
        if (ho_log()) std::fprintf(stderr, "HOLOG verify window done\n"), std::fflush(stderr);
        rows_deferred = false;
        w0lap(3);
        int a = 0;
        if (sample_row) {
            int t = (*sample_row)(0);
            while (a < D && t == drafts[(size_t) a]) {
                ++a;
                t = (*sample_row)(a);
            }
            if (cancel != nullptr && cancel->load() && a > 0) {
                a = 0;
                t = (*sample_row)(0);   // only x is kept: row 0's draw is the next token (drawn again: the rng moves on)
            }
            for (int i = 0; i < a; ++i) picks[i] = drafts[(size_t) i];
            picks[a] = t;
        } else {
            CK(cudaMemcpyAsync(hpin + 2, pick, (size_t) T * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            while (a < D && hpin[2 + a] == drafts[(size_t) a]) ++a;
            if (cancel != nullptr && cancel->load()) a = 0;
            for (int i = 0; i <= a; ++i) picks[i] = hpin[2 + i];
        }
        w0lap(4);
        commit(a + 1);
        CK(cudaMemcpyAsync(hlast, hmain + (size_t) a * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
        pos += a + 1;
        after_rows(a + 1);
        w0lap(5);
        if (w0t) { ++w0_steps; w0_acc += a; w0_rows0 += T0; w0_d += D; }
        return a;
    }

    /// The first prompt after load ran at about half speed (pp4096 rep 0: ~1770 tok/s against ~3290): the GPU's code
    /// objects, the BLAS handles' kernels and the decode graph are made on first use.  A throw-away prompt of one
    /// chunk, a decode step and (with drafts) a speculative step at load do that before the first request; then the
    /// state, the cache position and the hybrid counters are as after load.
    bool warming = false;
    void warmup() {
        const auto t0 = Clock::now();
        warming = true;
        const int32_t filler = 198;   // a newline: any token works
        // #4708: the prompt chunk may equal or exceed the context (--context 2048 with a 2048-token chunk): warm only cells that
        // exist, and start the small-prompt, decode and speculative probes in a fresh sequence instead of appending past the cache.
        std::vector<int32_t> toks((size_t) std::max(1, std::min(tmax, ctx)), filler);
        process(toks.data(), (int64_t) toks.size(), [](int64_t) {});
        reset();
        if (tmax > kGemmT + 1 && ctx > kGemmT + 1) process(toks.data(), kGemmT + 1, [](int64_t) {});   // the smallest GEMM chunk too
        process(&filler, 1, [](int64_t) {});
        if (mtp_d > 0) {
            std::vector<int32_t> fix, drafts;
            int32_t picks[16];
            spec_step(filler, fix, mtp_d, drafts, picks);
            pmin_skip = pmin_all = 0;
        }
        CK(cudaStreamSynchronize(st));
        warming = false;
        for (Hy& H : hy) std::fill(H.score.begin(), H.score.end(), 0.0);
        slot_apply_seed();
        hy_cpu = hy_gpu = hy_swaps = 0;
        hy_cpu_ms = 0;
        hy_wait_ms = fwd_small_ms = 0;
        fwd_small_n = 0;
        reset();
        std::fprintf(stderr, "slenderengine: warmed up in %.1f s (one prompt chunk, a decode step%s)\n",
                     ms_since(t0) / 1000.0, mtp_d > 0 ? ", a speculative step" : "");
    }

    int greedy() {
        CK(cudaMemcpyAsync(hpin + 2, pick, 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        return hpin[2];
    }
    void host_logits(std::vector<float>& out) {
        out.resize((size_t) m->g.n_vocab);
        CK(cudaMemcpyAsync(out.data(), logits, out.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    }
    // TD1: the logits row's top K keys (K <= kTkMax, see k_topk_chunk) and the logits of P token ids (P <= kTkMax), on the
    // host after one sync; about K * 8 + P * 8 bytes over PCIe instead of the 248,320-float row
    unsigned long long *tk_a = nullptr, *tk_b = nullptr, *tk_h = nullptr;
    int32_t *tk_did = nullptr, *tk_hid = nullptr;
    float *tk_dv = nullptr, *tk_hv = nullptr;
    const unsigned long long* host_topk(int K, const int32_t* ids, int P, const float** vals, int row = 0) {
        const int n = (int) m->g.n_vocab;
        const float* lrow = logits + (size_t) row * n;   // (WS1: row r of a verify window)
        if (!tk_a) {
            const size_t cap = (size_t) ((n + kTkN - 1) / kTkN) * kTkMax;
            CK(cudaMalloc(&tk_a, cap * 8));
            CK(cudaMalloc(&tk_b, cap * 8));
            CK(cudaMalloc(&tk_did, kTkMax * 4));
            CK(cudaMalloc(&tk_dv, kTkMax * 4));
            CK(cudaHostAlloc((void**) &tk_h, kTkMax * 8, cudaHostAllocDefault));
            CK(cudaHostAlloc((void**) &tk_hid, kTkMax * 4, cudaHostAllocDefault));
            CK(cudaHostAlloc((void**) &tk_hv, kTkMax * 4, cudaHostAllocDefault));
        }
        if (P > 0) {
            std::memcpy(tk_hid, ids, (size_t) P * 4);
            CK(cudaMemcpyAsync(tk_did, tk_hid, (size_t) P * 4, cudaMemcpyHostToDevice, st));
            k_gather_f<<<grid1(P), kThreads, 0, st>>>(lrow, tk_did, P, tk_dv);
            CK(cudaMemcpyAsync(tk_hv, tk_dv, (size_t) P * 4, cudaMemcpyDeviceToHost, st));
        }
        int cnt = n;
        const float* x = lrow;
        const unsigned long long* kin = nullptr;
        unsigned long long* out = tk_a;
        for (;;) {
            const int nb = (cnt + kTkN - 1) / kTkN;
            k_topk_chunk<<<nb, 1024, 0, st>>>(x, kin, cnt, K, out);
            x = nullptr;
            kin = out;
            cnt = nb * K;
            out = out == tk_a ? tk_b : tk_a;
            if (nb == 1) break;
        }
        CK(cudaMemcpyAsync(tk_h, kin, (size_t) K * 8, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        *vals = tk_hv;
        return tk_h;
    }
};

// ------------------------------------------------------------------------------------------------ expert placement
/// The routed experts after the engine's buffers: all in VRAM when they fit in `vram_gib` (< 0: the free VRAM less a
/// reserve), else the hybrid mode - every expert in host memory, the same number of VRAM slots per layer, a decode
/// batch's other experts on the CPU pool and a prompt chunk's streamed through two staging buffers.

bool place_experts(Model& m, Engine& E, double vram_gib, int threads, int hybrid_t, int slots, std::string& err) {
    const auto t0 = Clock::now();
    const auto& g = m.g;
    const int64_t ne = g.n_expert;
    std::vector<Layer*> all;
    for (Layer& L : m.layers) all.push_back(&L);
    if (m.has_mtp) all.push_back(&m.mtp);
    size_t total = 0, per_slot = 0, max_layer = 0;
    for (Layer* L : all) {
        total += L->stride * (size_t) ne + kMmqTail;
        per_slot += L->stride;
        max_layer = std::max(max_layer, L->stride * (size_t) ne);
    }
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    // STRATA_Q36_VRAM_RESERVE_MIB (default 768): VRAM left free below the expert slots (CUDA's own allocations, graphs)
    static const size_t reserve_mib = [] { const char* v = std::getenv("STRATA_Q36_VRAM_RESERVE_MIB"); return v ? (size_t) std::max(128, std::atoi(v)) : (size_t) 768; }();
    const size_t reserve = reserve_mib << 20;
    const size_t budget = vram_gib >= 0 ? (size_t) (vram_gib * (double) (1ull << 30))
                                        : (fr > reserve ? fr - reserve : 0);
    // every expert fits once the packed Q8_0 decode copies are given back (a file a few GiB larger than the card's
    // room, UD-Q6_K_XL on 32 GB): drop them - the decode reads the GGUF layout then, bitwise the same outputs, a little
    // slower - rather than run the hybrid mode with its CPU share and streamed prompt layers.  STRATA_Q36_KEEP_PACKED=1
    // keeps them (and the hybrid mode).
    size_t packed_bytes = 0;
    for (const auto& pk : m.packed) packed_bytes += std::get<2>(pk);
    size_t main_need = 0;   // the main layers' experts (the MTP block's can go to the CPU, see below)
    for (Layer& L : m.layers) main_need += L.stride * (size_t) ne + kMmqTail;
    const size_t slack = ((size_t) 512 << 20) + (E.kAttScoreFloats - ((size_t) 16 << 20)) * 6;   // reserve + scores
    const bool mtp_cpu_ok = m.has_mtp && std::getenv("STRATA_Q36_NO_MTP_CPU") == nullptr;
    if (slots <= 0 && vram_gib < 0 && total > budget && packed_bytes > 0 &&
        (total <= budget + packed_bytes || (mtp_cpu_ok && main_need <= budget + packed_bytes + slack)) &&
        std::getenv("STRATA_Q36_KEEP_PACKED") == nullptr) {
        CK(cudaDeviceSynchronize());
        for (const auto& pk : m.packed) {
            K::native_q8_0_packed_unregister(std::get<0>(pk));
            CK(cudaFree(std::get<1>(pk)));
        }
        m.packed.clear();
        E.reset_graphs();
        CK(cudaMemGetInfo(&fr, &tot));
        std::fprintf(stderr, "slenderengine: the packed Q8_0 decode copies (%.2f GiB) given back so that every routed "
                     "expert fits in VRAM (STRATA_Q36_KEEP_PACKED=1 keeps them and runs the hybrid mode)\n",
                     (double) packed_bytes / (1 << 30));
    }
    size_t budget2 = vram_gib >= 0 ? budget : (fr > reserve ? fr - reserve : 0);
    // the MAIN layers' experts fit, the MTP block's not all (UD-Q6_K_XL on 32 GB): the main layers all in VRAM - the
    // text is the all-in-VRAM text, the decode graph stays - and the MTP block's experts on slots + the CPU pool (its
    // drafts only).  When that needs it: the attention scores buffer at 64 MB instead of 256 MB (more, smaller
    // slices in a long prompt) and the reserve at 256 MiB instead of 768 (said in the log; --expert-vram sets the
    // budget instead).  STRATA_Q36_NO_MTP_CPU=1: the plain hybrid mode for every layer.
    size_t total_main = 0;
    for (Layer& L : m.layers) total_main += L.stride * (size_t) ne + kMmqTail;
    bool mtp_only = false;
    if (slots <= 0 && vram_gib < 0 && m.has_mtp && total > budget2 && std::getenv("STRATA_Q36_NO_MTP_CPU") == nullptr) {
        const size_t att_save = (E.kAttScoreFloats - ((size_t) 16 << 20)) * 6;   // att_s (4 B) + att_p16 (2 B)
        const size_t small_reserve = (size_t) 256 << 20;
        const size_t room = fr + att_save > small_reserve ? fr + att_save - small_reserve : 0;
        if (total_main + ((size_t) 64 << 20) <= budget2) {
            mtp_only = true;
        } else if (total_main + ((size_t) 64 << 20) <= room) {
            E.shrink_att((size_t) 16 << 20);
            CK(cudaMemGetInfo(&fr, &tot));
            budget2 = fr > small_reserve ? fr - small_reserve : 0;
            mtp_only = total_main + ((size_t) 64 << 20) <= budget2;
            std::fprintf(stderr, "slenderengine: the experts nearly fit: the attention scores buffer at 64 MB and the VRAM "
                         "reserve at 256 MiB (instead of 768) so that every main layer's experts fit; a driver or "
                         "another program needing more VRAM later can make it fail - --expert-vram GiB sets the experts' "
                         "budget instead\n");
        }
    }
    // full[li]: layer li keeps every expert in VRAM (the MTP-only case: every main layer).  MM2b-2 Gemma 4 on a card
    // the experts do not fit: whole layers in VRAM while they fit beside a 1 GiB reserve (at 512 MiB the driver moved
    // GPU memory to system RAM: decode 11 -> 0.3 tok/s, MM2a p5), the other layers' experts in pinned host memory on
    // the CPU pool, no slots.  Host memory holds only those layers (the q36 hybrid mode pins every expert).
    std::vector<char> full(all.size(), 0);
    if (mtp_only)
        for (size_t li = 0; li < all.size(); ++li) full[li] = all[li] != &m.mtp;
    bool split = false;
    if (m.arch == Model::Arch::Gemma4 && slots <= 0 && vram_gib < 0) {
        const size_t g_res = std::max(reserve, (size_t) 1 << 30);
        budget2 = fr > g_res ? fr - g_res : 0;
        if (total > budget2) {
            const size_t Tn = (size_t) E.tmax, Nn = (size_t) g.n_embd, Kn = (size_t) m.top_k;
            size_t used = Tn * Kn * Nn * 4 + Tn * Kn * 4;   // the CPU part's outputs on the GPU (ecpu, d_miss)
            for (size_t li = 0; li < all.size(); ++li) {
                const size_t lb = all[li]->stride * (size_t) ne + kMmqTail;
                if (used + lb > budget2) break;
                full[li] = 1;
                used += lb;
            }
            split = true;
        }
    }
    if (slots <= 0 && total <= budget2 && total + ((size_t) 256 << 20) <= fr) {
        std::vector<uint8_t> blob;
        for (Layer* L : all) {
            CK(cudaMalloc(&L->blobs, L->stride * (size_t) ne + kMmqTail));
            CK(cudaMemset(L->blobs, 0, L->stride * (size_t) ne + kMmqTail));
            blob.assign(L->L.bytes, 0);
            for (int64_t e = 0; e < ne; ++e) {
                expert_blob(*L, e, blob.data());
                CK(cudaMemcpy(L->blobs + (size_t) e * L->stride, blob.data(), L->L.bytes, cudaMemcpyHostToDevice));
            }
            L->n_slots = (int) ne;
        }
        std::fprintf(stderr, "slenderengine: every routed expert in VRAM (%.2f GiB) in %.1f s\n", (double) total / (1 << 30),
                     ms_since(t0) / 1000.0);
        return true;
    }
#if !defined(STRATA_Q36_CPU_POOL)
    (void) threads;
    (void) hybrid_t;
    err = "the routed experts (" + std::to_string(total >> 20) + " MiB) do not fit in VRAM, and this build has no CPU "
          "expert pool (STRATA_NATIVE_EXPERTS=OFF)";
    return false;
#else
    namespace C = strata::kernels::cpu;
    m.hybrid = true;
    E.main_hybrid = !mtp_only;
    const bool graph_flag = E.use_graph;      // (R1: HO_GRAPH turns it back on with the handoff)
    if (E.main_hybrid) E.use_graph = false;   // the host takes part in every layer
    E.mtp_graph = false;                      // the MTP block's layer is hybrid either way
    E.hybrid_t = std::max(1, std::min(hybrid_t, E.use_mmq ? E.tmax : E.tmax));
    if (!E.use_mmq) E.hybrid_t = E.tmax;   // no streamed prompt path: every batch on slots + the pool
    const size_t staging = E.use_mmq && E.main_hybrid ? 2 * (max_layer + kMmqTail) : 0;
    // the prompt-only VRAM: the staging pair and the chunk-sized buffer set (alloc_big, after the slots)
    // WB1 (STRATA_Q36_SLOT_FIX=1): the chunk-sized set allocated in init() (not BIG_LATE) is already out of `fr`: not
    // subtracted a second time (the slot count: placement only)
    static const bool slot_fix = [] { const char* v = std::getenv("STRATA_Q36_SLOT_FIX"); return v && v[0] == '1'; }();
    const size_t big_bytes = E.split_bufs && !(slot_fix && E.big_set.base) ? E.set_floats(E.big_T) * 4 + ((size_t) 1 << 20) : 0;
    const size_t prompt_only = staging + big_bytes;
    size_t slot_bytes = budget2 > prompt_only ? budget2 - prompt_only : 0;
    if (slot_bytes + prompt_only + ((size_t) 256 << 20) > fr)
        slot_bytes = fr > prompt_only + ((size_t) 512 << 20) ? fr - prompt_only - ((size_t) 512 << 20) : 0;
    // --expert-slots: that many per layer (tests: the same split with and without the MTP block)
    int S = slots > 0 ? (int) std::min<int64_t>(ne, slots) : (int) std::min<size_t>((size_t) ne, slot_bytes / per_slot);
    // the extra slots (staging) are addressed from a layer's own slots: at least one each when there is staging
    if (S == 0 && staging && slots <= 0 && !mtp_only && !split && fr > per_slot + staging + ((size_t) 256 << 20)) {
        const char* xv = std::getenv("STRATA_Q36_XSLOTS");
        if (!(xv && xv[0] == '0')) S = 1;
    }
    if (mtp_only) {   // the main layers all, the MTP block what is left
        const size_t left = budget2 > total_main ? budget2 - total_main : 0;
        S = (int) std::min<size_t>((size_t) ne, left / m.mtp.stride);
    } else if (split) {
        S = 0;   // (MM2b-4: slots for the host layers' hot experts)
    }
    {   // what the hybrid mode allocates next (the staging pair, the CPU part's outputs, the slots) against the VRAM the
        // sessions and the context left: said with the numbers instead of a cudaMalloc failure (8 slots on a 12 GB card)
        const size_t Tn = (size_t) E.tmax, Nn = (size_t) g.n_embd, Kn = (size_t) m.top_k;
        size_t need = prompt_only + Tn * Kn * Nn * 4 + Tn * Kn * 4;
        for (size_t li = 0; li < all.size(); ++li) {
            const Layer* L = all[li];
            if (full[li]) need += L->stride * (size_t) ne + kMmqTail;
            else need += (S > 0 ? (size_t) S * L->stride + kMmqTail : 0);
        }
        if (need > fr) {
            err = "not enough VRAM left for the hybrid experts' buffers and slots (" + std::to_string((need >> 20)) +
                  " MiB needed, " + std::to_string(fr >> 20) + " MiB free after the weights, the context and the sessions): use "
                  "fewer slots (\"parallel\" / --batch), a shorter --max-context" +
                  (slots > 0 ? ", or fewer --expert-slots" : "");
            return false;
        }
    }
    // host memory: every expert, pinned where the driver allows it (the prompt's stream and the slot copies)
    size_t host = 0;
    for (size_t li = 0; li < all.size(); ++li)
        if (!full[li]) host += all[li]->stride * (size_t) ne + kMmqTail;
    if (m.arch == Model::Arch::Gemma4) {
        // STRATA_Q36_HOST_CAP_GIB (Gemma, default 7.5): the pinned host experts' ceiling, checked before anything is
        // pinned (the first MM2b-2 load pinned 9.82 GiB and, with the file's pages, left 5 MB of RAM available)
        const char* hv = std::getenv("STRATA_Q36_HOST_CAP_GIB");
        const double cap = hv ? std::atof(hv) : 7.5;
        if ((double) host > cap * (double) (1ull << 30)) {
            char b[320];
            std::snprintf(b, sizeof b, "Gemma 4: the CPU layers' experts need %.2f GiB of pinned host memory, over "
                          "STRATA_Q36_HOST_CAP_GIB %.1f (VRAM free after the engine's buffers: %.2f GiB); a smaller prompt "
                          "chunk (STRATA_Q36_CHUNK) or --max-context leaves more VRAM to the experts", (double) host / (1 << 30), cap,
                          (double) fr / (1 << 30));
            err = b;
            return false;
        }
    }
    uint8_t* arena = nullptr;
    bool pinned = cudaHostAlloc((void**) &arena, host, cudaHostAllocDefault) == cudaSuccess;
    bool mapped = false;   // the arena is the read-only blob cache file (filled already)
    if (!pinned) {
        (void) cudaGetLastError();
        std::vector<Layer*> hl;
        for (size_t li = 0; li < all.size(); ++li)
            if (!full[li]) hl.push_back(all[li]);
        blobcache::Map bm;
        std::string why;
        if (blobcache::arena(m.path, hl, ne, host, bm, why)) {
            arena = const_cast<uint8_t*>(bm.base);   // never written below: `mapped` skips the fill
            mapped = true;
        } else {
            std::fprintf(stderr, "slenderengine: no expert blob cache (%s): a private copy in RAM\n", why.c_str());
            arena = (uint8_t*) std::malloc(host);
        }
        if (!arena) {
            err = "no host memory for the experts (" + std::to_string(host >> 20) + " MiB)";
            return false;
        }
    }
    size_t off = 0;
    E.hy.resize(all.size());
    if (const char* sv = std::getenv("STRATA_Q36_SLOT_SAVE")) E.slot_save = sv;
    if (const char* lv = std::getenv("STRATA_Q36_SLOT_LOAD")) {
        if (std::FILE* f = std::fopen(lv, "r")) {
            int ver = 0;
            size_t nl = 0;
            long long nx = 0;
            if (std::fscanf(f, "q36slots %d %zu %lld", &ver, &nl, &nx) == 3 && nl == all.size() && nx == ne) {
                E.slot_seed.assign(nl, std::vector<double>((size_t) ne, 0.0));
                bool ok = true;
                for (size_t li = 0; li < nl && ok; ++li)
                    for (int64_t x = 0; x < ne && ok; ++x) ok = std::fscanf(f, "%lf", &E.slot_seed[li][(size_t) x]) == 1;
                if (!ok) E.slot_seed.clear();
            }
            std::fclose(f);
        }
        std::fprintf(stderr, "slenderengine: STRATA_Q36_SLOT_LOAD %s: %s\n", lv,
                     E.slot_seed.empty() ? "not read (missing or another layout): slots as usual" : "first slots from the saved counts");
    }
    for (size_t li = 0; li < all.size(); ++li) {
        Layer& L = *all[li];
        if (full[li]) {   // every expert in VRAM, as in the all-in-VRAM placement (an MTP-only main layer, a Gemma split layer)
            CK(cudaMalloc(&L.blobs, L.stride * (size_t) ne + kMmqTail));
            CK(cudaMemset(L.blobs, 0, L.stride * (size_t) ne + kMmqTail));
            std::vector<uint8_t> blob(L.L.bytes, 0);
            for (int64_t e = 0; e < ne; ++e) {
                expert_blob(L, e, blob.data());
                CK(cudaMemcpy(L.blobs + (size_t) e * L.stride, blob.data(), L.L.bytes, cudaMemcpyHostToDevice));
            }
            if (m.arch == Model::Arch::Gemma4) {
                q36_trim_range(L.src_g, (L.src_gstride ? L.src_gstride : L.src_gsz) * (size_t) ne);
                q36_trim_range(L.src_d, L.src_dsz * (size_t) ne);
            }
            L.n_slots = (int) ne;
            continue;
        }
        L.hblobs = arena + off;
        off += L.stride * (size_t) ne + kMmqTail;
        if (!mapped) {
            std::memset(L.hblobs, 0, L.stride * (size_t) ne + kMmqTail);
            for (int64_t e = 0; e < ne; ++e) expert_blob(L, e, L.hblobs + (size_t) e * L.stride);
            if (m.arch == Model::Arch::Gemma4) {
                q36_trim_range(L.src_g, (L.src_gstride ? L.src_gstride : L.src_gsz) * (size_t) ne);
                q36_trim_range(L.src_d, L.src_dsz * (size_t) ne);
            }
        }
        L.n_slots = S;
        // the first slots: experts 0..S-1, or the S with the highest saved counts (STRATA_Q36_SLOT_LOAD)
        std::vector<int> pick((size_t) ne);
        for (int64_t x = 0; x < ne; ++x) pick[(size_t) x] = (int) x;
        const bool seeded = li < E.slot_seed.size();
        if (seeded)
            std::stable_sort(pick.begin(), pick.end(), [&](int a, int b) { return E.slot_seed[li][(size_t) a] > E.slot_seed[li][(size_t) b]; });
        if (S > 0) {
            CK(cudaMalloc(&L.blobs, L.stride * (size_t) S + kMmqTail));
            CK(cudaMemset(L.blobs, 0, L.stride * (size_t) S + kMmqTail));
            if (!seeded) CK(cudaMemcpy(L.blobs, L.hblobs, L.stride * (size_t) S, cudaMemcpyHostToDevice));
            else
                for (int s_ = 0; s_ < S; ++s_)
                    CK(cudaMemcpy(L.blobs + (size_t) s_ * L.stride, L.hblobs + (size_t) pick[(size_t) s_] * L.stride, L.stride,
                                  cudaMemcpyHostToDevice));
        }
        Engine::Hy& H = E.hy[li];
        H.slot_of.assign((size_t) ne, -1);
        H.exp_in_slot.assign((size_t) S, -1);
        H.n_main = S;
        H.slots.clear();
        for (int s_ = 0; s_ < S; ++s_) {
            H.slot_of[(size_t) pick[(size_t) s_]] = s_;
            H.exp_in_slot[(size_t) s_] = pick[(size_t) s_];
            H.slots.push_back(s_);
        }
        H.score.assign((size_t) ne, 0.0);
        if (!E.slot_save.empty()) H.cum.assign((size_t) ne, 0.0);
        CK(cudaMalloc(&H.slot_of_d, (size_t) ne * 4));
        CK(cudaMemcpy(H.slot_of_d, H.slot_of.data(), (size_t) ne * 4, cudaMemcpyHostToDevice));
        if (!C::native_fmt(L.L.gu_type, L.L.d_type, g.n_embd, g.n_ff, H.fmt, err)) return false;
        H.fmt.act = L.L.act;   // GeGLU for Gemma 4 (MM2b-1)
        if (H.fmt.up_off != L.L.up_off || H.fmt.down_off != L.L.down_off || H.fmt.bytes != L.L.bytes) {
            err = "the CPU and GPU expert layouts differ";
            return false;
        }
    }
    // V-TIER (Q36-V, STRATA_Q36_TIER_GIB=<GiB>): pinned copies of the non-resident experts up to the budget; see Engine::tier_on
    if (const char* gv = std::getenv("STRATA_Q36_TIER_GIB"); gv && std::atof(gv) > 0) {
        if (!mapped) {
            std::fprintf(stderr, "slenderengine: STRATA_Q36_TIER_GIB needs the file-mapped blob cache (the experts are %s): off\n",
                         pinned ? "pinned" : "a private copy");
        } else {
            const auto tt0 = Clock::now();
            const double budget = std::atof(gv) * 1073741824.0;
            size_t per_all = 0;
            int max_non = 0;
            for (size_t li = 0; li < all.size() && li < E.hy.size(); ++li)
                if (all[li]->hblobs) {
                    per_all += all[li]->stride;
                    max_non = std::max(max_non, (int) ne - E.hy[li].n_main);
                }
            const int K = per_all ? (int) std::min<double>((double) max_non, budget / (double) per_all) : 0;
            struct Job { size_t li; int x, k; };
            std::vector<Job> fill;
            size_t got = 0;
            int layers = 0, layers_short = 0;
            for (size_t li = 0; li < all.size() && li < E.hy.size() && K > 0; ++li) {
                const Layer& L = *all[li];
                Engine::Hy& H = E.hy[li];
                if (!L.hblobs) continue;
                static const int spare = [] { const char* v = std::getenv("STRATA_Q36_TIER_SPARE"); return v ? std::max(0, std::atoi(v)) : 4; }();
                const int k = std::min(K, (int) ne - H.n_main) + spare;   // + spares: the slots evicted experts are copied into
                if (k <= spare) continue;
                if (cudaHostAlloc((void**) &H.tier, (size_t) k * L.stride, cudaHostAllocDefault) != cudaSuccess) {
                    (void) cudaGetLastError();
                    H.tier = nullptr;
                    ++layers_short;
                    continue;
                }
                H.tier_n = k;
                H.tier_of.assign((size_t) ne, -1);
                H.tier_exp.assign((size_t) k, -1);
                H.tier_pend.assign((size_t) ne, 0);
                H.tier_free.clear();
                int kk = 0;
                for (int x = 0; x < (int) ne && kk < k; ++x)
                    if (H.slot_of[(size_t) x] < 0) {
                        H.tier_of[(size_t) x] = kk;
                        H.tier_exp[(size_t) kk] = x;
                        fill.push_back({li, x, kk});
                        ++kk;
                    }
                for (int r = k - 1; r >= kk; --r) H.tier_free.push_back(r);
                got += (size_t) k * L.stride;
                ++layers;
            }
            {   // the first fill from the mapped file, in parallel; then its pages and the residents' leave the working set
                const int nt = 8;
                std::atomic<size_t> next{0};
                std::vector<std::thread> th;
                for (int t = 0; t < nt; ++t)
                    th.emplace_back([&] {
                        for (size_t j; (j = next.fetch_add(1)) < fill.size();) {
                            const Layer& L = *all[fill[j].li];
                            const uint8_t* src = L.hblobs + (size_t) fill[j].x * L.stride;
                            std::memcpy(E.hy[fill[j].li].tier + (size_t) fill[j].k * L.stride, src, L.L.bytes);
                            q36_trim_range(src, L.L.bytes);
                        }
                    });
                for (auto& t : th) t.join();
            }
            // (the VRAM residents' mapped pages stay: an expert leaving VRAM is read from them until its tier copy is filled, and
            // the fill drops them then; trimming them here made every eviction a read from the SSD)
            if (const char* sv = std::getenv("STRATA_Q36_TIER_SWAPS")) E.tier_swaps = std::max(0, std::atoi(sv));
            if (const char* fv = std::getenv("STRATA_Q36_TIER_FILLS")) E.tier_fill_cap = std::max(0, std::atoi(fv));
            E.tier_on = layers > 0;
            if (E.tier_on) {
                Engine* pe = &E;
                E.tw.thr = std::thread([pe] { pe->tier_loop(); });
            }
            q36_fault_mark("after the tier fill");
            std::fprintf(stderr, "slenderengine: STRATA_Q36_TIER_GIB=%s: %d of up to %d non-resident experts a layer in pinned memory "
                         "(%.2f GiB, %d layers%s), %zu filled in %.1f s\n", gv, K, max_non, got / 1073741824.0, layers,
                         layers_short ? ", some layers without: pinning failed" : "", fill.size(), ms_since(tt0) / 1000.0);
        }
    }
    // V-TRIM (Q36-V, STRATA_Q36_TRIM=1): with the file-mapped blob cache, the first slots' host copies (just read by the
    // uploads above) leave the working set; see Engine::trim_on
    if (const char* tv = std::getenv("STRATA_Q36_TRIM"); tv && (tv[0] == '1' || tv[0] == '2')) {
        if (!mapped) {
            std::fprintf(stderr, "slenderengine: STRATA_Q36_TRIM=1 needs the file-mapped blob cache (the experts are %s): off\n",
                         pinned ? "pinned" : "a private copy");
        } else {
            E.trim_on = true;
            E.trim_mode = tv[0] - '0';
            size_t n = 0, bytes = 0;
            for (size_t li = 0; li < all.size() && li < E.hy.size(); ++li) {
                const Layer& L = *all[li];
                const Engine::Hy& H = E.hy[li];
                if (!L.hblobs) continue;
                for (int s_ = 0; s_ < H.n_main && s_ < (int) H.exp_in_slot.size(); ++s_) {
                    const int x = H.exp_in_slot[(size_t) s_];
                    if (x < 0) continue;
                    q36_trim_range(L.hblobs + (size_t) x * L.stride, L.L.bytes);
                    ++n;
                    bytes += L.L.bytes;
                }
            }
            std::fprintf(stderr, "slenderengine: STRATA_Q36_TRIM=%d: %zu resident experts' host copies out of the working set "
                         "(%.2f GiB); %s\n", E.trim_mode, n, bytes / 1073741824.0,
                         E.trim_mode == 1 ? "prompts stream them from their slots, decode swaps trimmed"
                                          : "again after each streamed prompt, decode swaps left alone");
        }
    }
    const size_t T = (size_t) E.tmax, N = (size_t) g.n_embd, Kp = (size_t) m.top_k;
    CK(cudaHostAlloc((void**) &E.h_h, T * N * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.cpu_out, T * Kp * N * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.h_ids, T * Kp * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.h_miss, T * Kp * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.h_cnt, all.size() * (size_t) ne * 4, cudaHostAllocDefault));
    CK(cudaMalloc(&E.ecpu, T * Kp * N * 4));
    CK(cudaMalloc(&E.d_miss, T * Kp * 4));
    E.acts = (uint8_t*) std::malloc(T * C::kNativeActBytes + 64);
    CK(cudaEventCreateWithFlags(&E.ev_route, cudaEventDisableTiming));
    if (const char* hv = std::getenv("STRATA_Q36_HANDOFF"); hv && hv[0] == '1') {   // see Engine::ho
        const size_t ns = all.size() * (Engine::rows_split() ? Engine::kParts : 1), R = (size_t) Engine::kHoRows;   // (ROWS_SPLIT: the parts' slots after)
        E.ho_ns = all.size();
        E.ho_ids.assign(ns, nullptr);
        E.ho_h.assign(ns, nullptr);
        E.ho_ids_d.assign(ns, nullptr);
        E.ho_h_d.assign(ns, nullptr);
        for (size_t i = 0; i < ns; ++i) {
            CK(cudaHostAlloc((void**) &E.ho_ids[i], R * Kp * 4, cudaHostAllocMapped));
            CK(cudaHostGetDevicePointer((void**) &E.ho_ids_d[i], E.ho_ids[i], 0));
            CK(cudaHostAlloc((void**) &E.ho_h[i], R * N * 4, cudaHostAllocMapped));
            CK(cudaHostGetDevicePointer((void**) &E.ho_h_d[i], E.ho_h[i], 0));
        }
        CK(cudaHostAlloc((void**) &E.ho_rflag_h, ns * 4, cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer((void**) &E.ho_rflag_d, E.ho_rflag_h, 0));
        std::memset(E.ho_rflag_h, 0, ns * 4);
        CK(cudaHostAlloc((void**) &E.ho_out_h, ns * R * Kp * N * 4, cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer((void**) &E.ho_out_d, E.ho_out_h, 0));
        CK(cudaHostAlloc((void**) &E.ho_miss_h, ns * R * Kp * 4, cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer((void**) &E.ho_miss_d, E.ho_miss_h, 0));
        CK(cudaHostAlloc((void**) &E.ho_flag_h, ns * 4, cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer((void**) &E.ho_flag_d, E.ho_flag_h, 0));
        std::memset(E.ho_flag_h, 0, ns * 4);
        E.ho = true;
        if (const char* tv = std::getenv("STRATA_Q36_HO_THREAD"); tv && tv[0] == '1') {
            Engine* pe = &E;
            E.ho_thread = true;
            E.hw.thr = std::thread([pe] {
                q36_pin_worker("the handoff worker");
                pe->ho_worker_loop();
            });
            std::fprintf(stderr, "slenderengine: STRATA_Q36_HO_THREAD=1: the CPU experts on a host thread of their own\n");
        }
        std::fprintf(stderr, "slenderengine: STRATA_Q36_HANDOFF=1: small forwards enqueued whole, each hybrid layer's GPU part "
                     "waits for its CPU rows in mapped memory (%.1f MiB)\n", (double) (ns * R * Kp * (N + 1) * 4) / (1 << 20));
    }
    if (const char* gv = std::getenv("STRATA_Q36_HO_GRAPH"); gv && gv[0] == '1' && E.ho && graph_flag) {   // (KV_RAM: graphs only while the context is inside the window)
        CK(cudaMalloc(&E.ho_ep_d, 4));
        CK(cudaMemcpy(E.ho_ep_d, &E.ho_ep, 4, cudaMemcpyHostToDevice));
        E.ho_graph = true;
        E.use_graph = true;
        std::fprintf(stderr, "slenderengine: STRATA_Q36_HO_GRAPH=1: the hybrid decode step as a CUDA graph\n");
    }
    if (const char* rv = std::getenv("STRATA_Q36_REBAL_ASYNC"); rv && rv[0] == '1') {
        if (const char* lv = std::getenv("STRATA_Q36_REBAL_LAG")) E.ra_lag = std::max(1, std::atoi(lv));
        CK(cudaGetDevice(&E.ra.dev));
        CK(cudaStreamCreateWithFlags(&E.ra.rs, cudaStreamNonBlocking));
        Engine* pe = &E;
        E.ra_on = true;
        E.ra.thr = std::thread([pe] { pe->ra_loop(); });
        std::fprintf(stderr, "slenderengine: STRATA_Q36_REBAL_ASYNC=1: decode rebalance copies on their own thread and stream, "
                     "the incoming experts used %d tokens later\n", E.ra_lag);
    }
    E.host_pinned = pinned;
    if (staging) {
        CK(cudaStreamCreateWithFlags(&E.cst, cudaStreamNonBlocking));
        const char* rv = std::getenv("STRATA_Q36_RING");
        if (!pinned && !(rv && rv[0] == '0')) {
            const char* mv = std::getenv("STRATA_Q36_RING_MIB");
            const char* tv = std::getenv("STRATA_Q36_RING_THREADS");
            const size_t mib = mv ? (size_t) std::max(1, std::atoi(mv)) : 16;
            const int thr = tv ? std::max(1, std::atoi(tv)) : 3;
            const char* sv = std::getenv("STRATA_Q36_RING_STREAMS");
            const int nstr = sv ? std::max(1, std::atoi(sv)) : 1;   // two streams measured slower (pp4096 467 vs 515)
            E.streamer = std::make_unique<ExpertStreamer>(E.cst, mib << 20, 6, thr, nstr);
            std::fprintf(stderr, "slenderengine: prompt expert stream through a pinned ring (6 x %zu MiB, %d copy threads)\n",
                         mib, thr);
        }
        for (int b = 0; b < 2; ++b) {
            CK(cudaMalloc(&E.stage[b], max_layer + kMmqTail));
            CK(cudaMemset(E.stage[b], 0, max_layer + kMmqTail));
            CK(cudaEventCreateWithFlags(&E.ev_copy[b], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&E.ev_used[b], cudaEventDisableTiming));
            CK(cudaEventRecord(E.ev_used[b], E.st));
        }
        // the extra slots: between streamed prompts the two staging buffers (a whole layer's experts each) hold
        // decode experts too. A slot's address is L.blobs + id * stride in every kernel, so each extra slot is put at
        // a stride-aligned offset from its layer's slots (id > 0 needs staging above them); they are dropped before
        // a streamed forward (drop_xslots) and refilled by rebalance(). STRATA_Q36_XSLOTS=0 leaves them out.
        E.alloc_big();   // the chunk-sized buffer set, above the slots: the third region of extra slots
        const char* xv = std::getenv("STRATA_Q36_XSLOTS");
        if (!(xv && xv[0] == '0') && !mtp_only) {
            std::vector<std::pair<uint8_t*, uint8_t*>> regs = {{E.stage[0], E.stage[0] + max_layer + kMmqTail},
                                                              {E.stage[1], E.stage[1] + max_layer + kMmqTail}};
            if (E.split_bufs && E.big_set.base)
                regs.push_back({(uint8_t*) E.big_set.base, (uint8_t*) (E.big_set.base + E.big_set.floats)});
            size_t total = 0;
            for (const auto& rg : regs) total += (size_t) (rg.second - rg.first);
            size_t sum = 0;
            for (Layer* L : all)
                if (L->blobs) sum += L->stride;
            const int nreg = (int) regs.size();
            const int per = sum ? (int) std::max<int64_t>(0, (int64_t) total / (int64_t) sum - nreg) : 0;
            int r = 0, placed = 0, layers_with = 0;
            uint8_t* cur = regs[0].first;
            for (size_t li = 0; li < all.size() && per > 0 && r < nreg; ++li) {
                Layer& L = *all[li];
                Engine::Hy& H = E.hy[li];
                if (!L.blobs) continue;
                int got = 0;
                while (got < per && r < nreg) {
                    uint8_t* end = regs[(size_t) r].second;
                    if (cur <= L.blobs) {   // a region below this layer's slots: no positive id there
                        if (++r < nreg) cur = regs[(size_t) r].first;
                        continue;
                    }
                    uint8_t* a = cur;
                    const size_t rem = (size_t) (a - L.blobs) % L.stride;
                    if (rem) a += L.stride - rem;
                    if (a + L.stride + kMmqTail > end) {   // the next region
                        if (++r < nreg) cur = regs[(size_t) r].first;
                        continue;
                    }
                    const size_t id = (size_t) (a - L.blobs) / L.stride;
                    if (id > (size_t) 0x7fffffff) break;
                    H.xslots.push_back((int) id);
                    if (H.exp_in_slot.size() <= id) H.exp_in_slot.resize(id + 1, -1);
                    cur = a + L.stride;
                    ++got;
                }
                placed += got;
                layers_with += got > 0;
            }
            std::fprintf(stderr, "slenderengine: %d extra decode slots in the staging buffers%s (%d per layer on %d layers), "
                         "dropped while a prompt streams\n", placed, nreg > 2 ? " and the prompt-chunk buffers" : "", per,
                         layers_with);
        }
    }
    E.pool = std::make_unique<C::ExpertPool>(threads);
    if (std::getenv("STRATA_Q36_POOL_INFO")) std::fprintf(stderr, "slenderengine: %s\n", E.pool->placement_line().c_str());
    CK(cudaDeviceSynchronize());
    if (split) {
        size_t vram = 0;
        int nf = 0;
        for (size_t li = 0; li < all.size(); ++li)
            if (full[li]) {
                vram += all[li]->stride * (size_t) ne + kMmqTail;
                ++nf;
            }
        std::fprintf(stderr, "slenderengine: Gemma 4 layer split: the experts of %d layers in VRAM (%.2f GiB), of %d layers in %s "
                     "host memory (%.2f GiB) on %d CPU threads; %.1f s\n", nf, (double) vram / (1 << 30), (int) all.size() - nf,
                     pinned ? "pinned" : mapped ? "file-mapped" : "pageable", (double) host / (1 << 30),
                     E.pool->workers() + (E.pool->host_works() ? 1 : 0), ms_since(t0) / 1000.0);
    } else if (mtp_only)
        std::fprintf(stderr, "slenderengine: every main layer's routed experts in VRAM (%.2f GiB); the MTP block's: %d of "
                     "%lld in VRAM, the rest on the CPU pool (its drafts only)\n", (double) total_main / (1 << 30), S,
                     (long long) ne);
    else
    std::fprintf(stderr, "slenderengine: hybrid experts: %d of %lld per layer in VRAM (%.2f GiB), all %.2f GiB in %s host "
                 "memory, the rest of a batch of <= %d rows on %d CPU threads, bigger prompt chunks streamed (%.2f GiB "
                 "staging); %.1f s\n", S, (long long) ne, (double) S * per_slot / (1 << 30), (double) host / (1 << 30),
                 pinned ? "pinned" : mapped ? "file-mapped" : "pageable", E.hybrid_t, E.pool->workers() + (E.pool->host_works() ? 1 : 0),
                 (double) staging / (1 << 30), ms_since(t0) / 1000.0);
    return true;
#endif
}

// ------------------------------------------------------------------------------------------------ sampling
using strata::runtime::Sampling;
// MR-2: the sampler lives in src/runtime/sampling.cpp now; these keep every call site in this file unchanged.
using strata::runtime::draw_cands;
using strata::runtime::sample;

/// Q36-W W0c (diagnostic): sample()'s distribution as (id, probability), the most likely first
std::vector<std::pair<int, double>> cand_dist(std::vector<float> lg, const Sampling& s, const std::vector<int32_t>& hist) {
    strata::qwen35::apply_penalties(lg, s, hist);
    std::vector<std::pair<int, double>> out;
    if (s.temperature <= 0.f) {
        out.push_back({(int) (std::max_element(lg.begin(), lg.end()) - lg.begin()), 1.0});
        return out;
    }
    const int kk = std::max(1, std::min(s.top_k > 0 ? s.top_k : 64, (int) lg.size()));
    std::vector<int> idx(lg.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int) i;
    std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    idx.resize((size_t) kk);
    std::vector<double> p(idx.size());
    const double mx = lg[(size_t) idx[0]];
    double sum = 0;
    for (size_t i = 0; i < idx.size(); ++i) sum += (p[i] = std::exp((lg[(size_t) idx[i]] - mx) / s.temperature));
    size_t keep = idx.size();
    double cum = 0;
    for (size_t i = 0; i < idx.size(); ++i) {
        if (p[i] / sum < s.min_p * (p[0] / sum)) { keep = i; break; }
        cum += p[i] / sum;
        if (cum >= s.top_p) { keep = i + 1; break; }
    }
    keep = std::max<size_t>(1, keep);
    double tot = 0;
    for (size_t i = 0; i < keep; ++i) tot += p[i];
    for (size_t i = 0; i < keep; ++i) out.push_back({idx[i], p[i] / tot});
    return out;
}
/// Q36-W W0c: a verify row's acceptance probability under three draft rules, on the same context: the raw argmax (today),
/// the argmax after the request's penalties (WA1), a draft sampled like the main token and kept with min(1, p / q) (WA2);
/// top = the main distribution's largest probability (the bound of any one-token draft)
struct W0cStat {
    long long n[4] = {}, same[4] = {}, bad[4] = {};
    double raw[4] = {}, pen[4] = {}, ss[4] = {}, top[4] = {};
};
void w0c_row(W0cStat& S, int r, const std::vector<float>& lg_main, const std::vector<float>& lg_draft, int draft, const Sampling& s,
             const std::vector<int32_t>& hist) {
    r = std::max(0, std::min(r, 3));
    const auto p = cand_dist(lg_main, s, hist);
    const auto q = cand_dist(lg_draft, s, hist);
    std::vector<float> dp = lg_draft;
    strata::qwen35::apply_penalties(dp, s, hist);
    const int d_pen = (int) (std::max_element(dp.begin(), dp.end()) - dp.begin());
    const int d_raw = (int) (std::max_element(lg_draft.begin(), lg_draft.end()) - lg_draft.begin());
    auto P = [&](int id) {
        for (const auto& [i, v] : p)
            if (i == id) return v;
        return 0.0;
    };
    double ss = 0;
    for (const auto& [i, v] : q) ss += std::min(v, P(i));
    ++S.n[r];
    S.raw[r] += P(draft);
    S.pen[r] += P(d_pen);
    S.ss[r] += ss;
    S.top[r] += p[0].second;
    S.same[r] += d_pen == draft;
    S.bad[r] += d_raw != draft;
}

static bool batch_topk() {
    static const bool on = [] { const char* v = std::getenv("STRATA_Q36_BATCH_TOPK"); return v && v[0] == '1'; }();
    return on;
}
bool sample_gpu(Engine& E, const Sampling& s, const std::vector<int32_t>& hist, std::mt19937_64& rng, int& pick, int row);

/// TD1 (STRATA_Q36_GPU_TOPK=1): sample() from the GPU's candidates: the raw top kk + P logits and the P penalized
/// history tokens' logits. The penalties only lower a logit here (repeat >= 1, freq >= 0, present >= 0), so the penalized
/// row's top kk is among them: the same candidates, order and draw as sample() on the whole row. false: not this case
/// (the caller reads the whole row).
bool sample_gpu(Engine& E, const Sampling& s, const std::vector<int32_t>& hist, std::mt19937_64& rng, int& pick, int row = 0) {
    if (s.repeat < 1.f || s.freq < 0.f || s.present < 0.f) return false;
    const int n = (int) E.m->g.n_vocab;
    std::vector<int32_t> pid;
    std::vector<int> pc;
    if (s.last_n != 0 && (s.repeat != 1.f || s.freq != 0.f || s.present != 0.f)) {
        std::map<int, int> cnt;
        const size_t from = s.last_n < 0 || (size_t) s.last_n >= hist.size() ? 0 : hist.size() - (size_t) s.last_n;
        for (size_t i = from; i < hist.size(); ++i) ++cnt[hist[i]];
        for (const auto& [id, c] : cnt)
            if (id >= 0 && id < n) { pid.push_back(id); pc.push_back(c); }
    }
    const int P = (int) pid.size();
    const int kk = s.temperature <= 0.f ? 1 : std::max(1, std::min(s.top_k > 0 ? s.top_k : 64, n));
    const int K = kk + P;
    if (K > kTkMax) return false;
    const float* pv = nullptr;
    const unsigned long long* keys = E.host_topk(K, pid.data(), P, &pv, row);
    std::vector<std::pair<float, int>> c;
    c.reserve((size_t) K + P);
    auto penalized = [&](int id) { return std::binary_search(pid.begin(), pid.end(), id); };   // (pid ascending: a map's order)
    for (int i = 0; i < K; ++i) {
        const int id = (int) (unsigned) (keys[i] & 0xffffffffull);
        if (penalized(id)) continue;   // its penalized logit below
        unsigned o = ~(unsigned) (keys[i] >> 32);
        o = (o & 0x80000000u) ? (o & 0x7fffffffu) : ~o;
        float v;
        std::memcpy(&v, &o, 4);
        c.push_back({v, id});
    }
    for (int j = 0; j < P; ++j) {   // apply_penalties' arithmetic on the raw logit
        float v = pv[j];
        if (s.repeat != 1.f) v = v > 0 ? v / s.repeat : v * s.repeat;
        v -= (float) pc[(size_t) j] * s.freq + s.present;
        c.push_back({v, pid[(size_t) j]});
    }
    std::sort(c.begin(), c.end(), [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    if (s.temperature <= 0.f) { pick = c[0].second; return true; }
    std::vector<int> idx((size_t) kk);
    std::vector<float> v((size_t) kk);
    for (int i = 0; i < kk; ++i) { idx[(size_t) i] = c[(size_t) i].second; v[(size_t) i] = c[(size_t) i].first; }
    pick = draw_cands(idx, v, s, rng);
    return true;
}

std::vector<int32_t> parse_ids(const char* s) {
    std::vector<int32_t> v;
    while (*s) {
        while (*s == ',' || *s == ' ') ++s;
        if (!*s) break;
        char* e = nullptr;
        const long x = std::strtol(s, &e, 10);
        if (e == s) break;
        v.push_back((int32_t) x);
        s = e;
    }
    return v;
}

bool is_eos(int t) { return t == 248044 || t == 248046; }

// ------------------------------------------------------------------------------------------------ pictures
constexpr int32_t kImagePad = 248056;   // <|image_pad|>

uint64_t fnv1a(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

/// A request's pictures: the encoder's rows in prompt order, each picture's cell run, and the positions.
struct ImgReq {
    std::vector<float> rows;
    std::vector<ImgKey> imgs;
    std::vector<int32_t> cell_row;   // per prompt cell: its row in `rows`, or -1 (text)
    std::vector<int32_t> mrope;      // [cell][3] t, h, w of every prompt cell (llama.cpp's mtmd positions)
    int32_t delta = 0;               // the text after the prompt: rotary position = cell + delta
};

std::vector<std::string> split_media_paths(const std::string& spec) {
    std::vector<std::string> out;
    if (spec.empty()) return out;
    std::error_code ec;
    if (std::filesystem::is_regular_file(spec, ec)) {
        out.push_back(spec);
        return out;
    }
    const char sep = (spec.find('|') != std::string::npos) ? '|'
                   : (spec.find(';') != std::string::npos) ? ';' : ',';
    if (spec.find(sep) == std::string::npos) {
        out.push_back(spec);
        return out;
    }
    size_t p = 0;
    while (p <= spec.size()) {
        const size_t c = spec.find(sep, p);
        std::string item = spec.substr(p, c == std::string::npos ? std::string::npos : c - p);
        if (!item.empty()) out.push_back(std::move(item));
        if (c == std::string::npos) break;
        p = c + 1;
    }
    if (out.empty()) out.push_back(spec);
    return out;
}

/// Reads either an SVE1 vision embeddings file (magic 0x31455653) or `|`-delimited raw image file(s) (encoded on
/// demand via in-process CudaEncoder with 0 MiB VRAM at rest) and lays the pictures over the prompt's <|image_pad|>
/// runs.  If `allow_expand_single_pad` is true and every <|image_pad|> run in `ids` has length 1, expands each single
/// placeholder token in-place to match the image's token count.  Positions as mtmd's: text counts up by one; a
/// picture's cells take (t, h, w) = (p, p + row, p + column) and the text after it continues at p + max(nx, ny).
std::string build_images(const std::string& path, std::vector<int32_t>& ids, int64_t n_embd,
                         const std::vector<uint64_t>& keys, ImgReq& r,
                         Engine* eng = nullptr, bool allow_expand_single_pad = true) {
    struct Img { int64_t n, nx, ny; size_t off; uint64_t raw_hash; bool has_raw_hash; };
    std::vector<Img> imgs;
    const std::vector<std::string> media_paths = split_media_paths(path);
    if (media_paths.empty()) return "empty image path list";

    uint32_t magic = 0;
    {
        std::FILE* f = std::fopen(media_paths[0].c_str(), "rb");
        if (!f) return "cannot open " + media_paths[0];
        (void) std::fread(&magic, sizeof(uint32_t), 1, f);
        std::fclose(f);
    }

    if (magic == 0x31455653u) {
        std::string ve;
        for (const std::string& mp_path : media_paths) {
            std::FILE* f = std::fopen(mp_path.c_str(), "rb");
            if (!f) { ve = "cannot open " + mp_path; break; }
            while (ve.empty()) {
                int32_t hdr[5] = {};
                const size_t got = std::fread(hdr, sizeof(int32_t), 5, f);
                if (got == 0) break;
                if (got != 5 || (uint32_t) hdr[0] != 0x31455653u || hdr[1] < 1 || hdr[2] < 1 || hdr[3] < 1 ||
                    (int64_t) hdr[2] * (int64_t) hdr[3] != (int64_t) hdr[1] || hdr[4] != (int32_t) n_embd) {
                    ve = "bad embeddings file (expected SVE1 vision embeddings of width " +
                         std::to_string((long long) n_embd) + ")";
                    break;
                }
                const size_t off = r.rows.size(), cnt = (size_t) hdr[1] * (size_t) hdr[4];
                r.rows.resize(off + cnt);
                if (std::fread(r.rows.data() + off, sizeof(float), cnt, f) != cnt) {
                    ve = "short embeddings file";
                    break;
                }
                imgs.push_back({hdr[1], hdr[2], hdr[3], off, 0, false});
            }
            std::fclose(f);
            if (!ve.empty()) break;
        }
        if (!ve.empty()) return ve;
    } else {
#if defined(STRATA_Q36_HAVE_VISION)
        if (eng == nullptr || !eng->vision_enc || !eng->vision_enc->available()) {
            return "raw image input requires --mmproj <path> (or sibling mmproj-F16.gguf / mmproj-BF16.gguf)";
        }
        strata::vision::CudaEncoder& enc = *eng->vision_enc;
        {
            std::string serr;
            if (!enc.ensure_staged(serr)) {
                return "vision projector staging failed: " + serr;
            }
        }
        const size_t K = media_paths.size();
        strata::vision::Geometry vg;
        vg.patch = enc.hp().patch;
        vg.merge = enc.hp().merge;
        const int64_t fside = (int64_t) vg.patch * (int64_t) vg.merge;
        const int64_t cell_px = fside * fside;
        vg.min_tokens = (enc.hp().min_pixels > 0 && cell_px > 0) ? (int) (enc.hp().min_pixels / cell_px) : 64;
        vg.max_tokens = eng->vision_max_tokens > 0 ? eng->vision_max_tokens : 4096;

        std::vector<strata::vision::Image> dec_imgs(K);
        std::vector<strata::vision::Size> canvases(K);
        std::vector<int64_t> grid_nx(K, 0), grid_ny(K, 0), grid_rows(K, 0);
        std::vector<uint64_t> raw_hashes(K, 0);
        int max_tok = 0;
        for (size_t k = 0; k < K; ++k) {
            std::FILE* f = std::fopen(media_paths[k].c_str(), "rb");
            if (!f) return "cannot open " + media_paths[k];
            if (std::fseek(f, 0, SEEK_END) != 0) { std::fclose(f); return "cannot seek " + media_paths[k]; }
            const long sz = std::ftell(f);
            if (sz <= 0 || sz > (256l << 20)) { std::fclose(f); return "invalid or oversized image: " + media_paths[k]; }
            std::rewind(f);
            std::vector<uint8_t> raw((size_t) sz);
            const size_t got = std::fread(raw.data(), 1, (size_t) sz, f);
            std::fclose(f);
            if (got != (size_t) sz) return "short read on " + media_paths[k];

            std::vector<uint8_t> alpha;
            std::string derr;
            if (!strata::vision::decode_image(raw.data(), raw.size(), dec_imgs[k], derr,
                                              strata::vision::kMaxImagePixels, &alpha)) {
                return media_paths[k] + ": " + derr;
            }
            if (!alpha.empty()) dec_imgs[k] = strata::vision::composite_alpha_white(dec_imgs[k], alpha);
            canvases[k] = strata::vision::fit_size(dec_imgs[k].w, dec_imgs[k].h, vg);
            if (canvases[k].w <= 0 || canvases[k].h <= 0) return media_paths[k] + ": fit_size failed";
            grid_nx[k] = (int64_t) canvases[k].w / fside;
            grid_ny[k] = (int64_t) canvases[k].h / fside;
            grid_rows[k] = grid_nx[k] * grid_ny[k];
            raw_hashes[k] = fnv1a(raw.data(), raw.size());
            max_tok = (std::max)(max_tok, (int) grid_rows[k]);
        }

        std::string verr;
        if (!enc.create(verr, eng->blas, eng->st)) {
            return "vision encoder create failed: " + verr;
        }
        size_t free_b = 0, tot_b = 0;
        if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return "cudaMemGetInfo failed before vision encode";
        }
        const size_t floor_b = (size_t) (128ull << 20);
        const size_t avail_b = (free_b > floor_b) ? (free_b - floor_b) : 0u;
        strata::vision::EncoderPlan enc_plan =
            enc.select_plan(max_tok, avail_b, (int) K, strata::vision::ExecMode::Auto, 0, 0);
        if (enc_plan.vram_bytes == 0 || enc_plan.vram_bytes > avail_b) {
            const size_t tight_floor = (size_t) (64ull << 20);
            const size_t tight_avail = (free_b > tight_floor) ? (free_b - tight_floor) : 0u;
            enc_plan = enc.select_plan(max_tok, tight_avail, (int) K,
                                       strata::vision::ExecMode::Streaming2Slot, 0, 0);
            if (enc_plan.vram_bytes == 0 || enc_plan.vram_bytes > tight_avail) {
                return "insufficient free VRAM for transient vision encoder (" +
                       std::to_string((unsigned long long) (free_b >> 20)) + " MiB free, need " +
                       std::to_string((unsigned long long) (enc_plan.vram_bytes >> 20)) + " MiB)";
            }
        }
        void* vis_arena = nullptr;
        if (cudaMalloc(&vis_arena, enc_plan.vram_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return "cudaMalloc failed for transient vision encoder arena (" +
                   std::to_string((unsigned long long) (enc_plan.vram_bytes >> 20)) + " MiB)";
        }
        strata::vision::EncoderRegion reg;
        struct VisCleanup {
            strata::vision::EncoderRegion* r;
            void** arena;
            ~VisCleanup() {
                r->release(true);
                if (*arena) {
                    (void) cudaFree(*arena);
                    *arena = nullptr;
                }
            }
        } cleanup{&reg, &vis_arena};
        if (!reg.open_borrowed(enc, vis_arena, enc_plan.vram_bytes, max_tok, (int) K, verr, enc_plan.mode)) {
            return "vision encoder attach failed: " + verr;
        }
        for (size_t k = 0; k < K; ++k) {
            std::vector<float> img_out;
            int out_rows = 0;
            if (!enc.encode_rgb(dec_imgs[k].rgb.data(), dec_imgs[k].w, dec_imgs[k].h, canvases[k], img_out, out_rows)) {
                return media_paths[k] + ": vision encode failed: " + enc.last_error();
            }
            if ((int64_t) out_rows != grid_rows[k] || img_out.size() != (size_t) out_rows * (size_t) n_embd) {
                return media_paths[k] + ": unexpected vision output shape";
            }
            const size_t off = r.rows.size();
            r.rows.insert(r.rows.end(), img_out.begin(), img_out.end());
            imgs.push_back({grid_rows[k], grid_nx[k], grid_ny[k], off, raw_hashes[k], true});
        }
#else
        (void) eng;
        return "raw image input requires CUDA build with strata_vision (--mmproj)";
#endif
    }

    // Optional single-<|image_pad|> expansion (matching g4_forward / generate.cpp): when caller sends 1 pad token per image.
    if (allow_expand_single_pad && !imgs.empty()) {
        std::vector<std::pair<int64_t, int64_t>> runs;
        for (int64_t ti = 0; ti < (int64_t) ids.size();) {
            if (ids[(size_t) ti] != kImagePad) { ++ti; continue; }
            int64_t tj = ti + 1;
            while (tj < (int64_t) ids.size() && ids[(size_t) tj] == kImagePad) ++tj;
            runs.emplace_back(ti, tj - ti);
            ti = tj;
        }
        if (runs.size() == imgs.size()) {
            bool all_single = true;
            bool need_expand = false;
            int64_t extra = 0;
            for (size_t k = 0; k < imgs.size(); ++k) {
                if (runs[k].second != 1) all_single = false;
                if (imgs[k].n != runs[k].second) need_expand = true;
                extra += imgs[k].n - 1;
            }
            if (all_single && need_expand) {
                std::vector<int32_t> expanded;
                expanded.reserve(ids.size() + (size_t) (std::max)((int64_t) 0, extra));
                size_t rk = 0;
                for (int64_t ti = 0; ti < (int64_t) ids.size(); ++ti) {
                    if (rk < runs.size() && ti == runs[rk].first) {
                        expanded.insert(expanded.end(), (size_t) imgs[rk].n, kImagePad);
                        ++rk;
                    } else {
                        expanded.push_back(ids[(size_t) ti]);
                    }
                }
                ids = std::move(expanded);
            }
        }
    }

    const int64_t n = (int64_t) ids.size();
    r.cell_row.assign((size_t) n, -1);
    r.mrope.assign((size_t) n * 3, 0);
    auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) {
        r.mrope[(size_t) c * 3] = (int32_t) t;
        r.mrope[(size_t) c * 3 + 1] = (int32_t) h;
        r.mrope[(size_t) c * 3 + 2] = (int32_t) w;
    };
    int64_t p = 0, i = 0;
    size_t k = 0;
    while (i < n) {
        if (ids[(size_t) i] != kImagePad) { put(i, p, p, p); ++p; ++i; continue; }
        if (k >= imgs.size()) return "the prompt has more images than the image inputs";
        const Img& im = imgs[k++];
        uint64_t h;
        {   // what the conversation cache compares: a picture is its grid and its key (or its embeddings/raw hash)
            const int64_t grid[3] = {im.n, im.nx, im.ny};
            h = fnv1a(grid, sizeof grid);
            if (keys.size() == imgs.size()) h = fnv1a(&keys[k - 1], sizeof(uint64_t), h);
            else if (im.has_raw_hash) h = fnv1a(&im.raw_hash, sizeof(uint64_t), h);
            else h = fnv1a(r.rows.data() + im.off, (size_t) im.n * (size_t) n_embd * sizeof(float), h);
        }
        r.imgs.push_back({i, im.n, h});
        for (int64_t j = 0; j < im.n; ++j)
            if (i + j >= n || ids[(size_t) (i + j)] != kImagePad)
                return "image " + std::to_string(k) + " has " + std::to_string((long long) im.n) +
                       " rows but fewer <|image_pad|> tokens";
        for (int64_t j = 0; j < im.n; ++j) {
            const int64_t y = j / im.nx, x = j % im.nx;
            put(i + j, p, p + y, p + x);
            r.cell_row[(size_t) (i + j)] = (int32_t) ((im.off / (size_t) n_embd) + (size_t) j);
        }
        i += im.n;
        p += (std::max)(im.nx, im.ny);
    }
    if (k != imgs.size()) return "there are more image inputs than <|image_pad|> spans in the prompt";
    if (n > 0 && ids[(size_t) (n - 1)] == kImagePad) return "the prompt cannot end in an image";
    r.delta = (int32_t) (p - n);
    return "";
}

// ------------------------------------------------------------------------------------------------ serve
// MR-3c: the engine protocol moved to src/runtime/serve.cpp, over the model-backend contract.  serve() below is the
// entry point run() uses; the loop itself, its messages and its bookkeeping are the shared one now.

}  // namespace

// --------------------------------------------------------------------------------- the q36 engine's own entry points
// MR-3a: the command line and "arguments -> ready engine" sequence, lifted out of run() unchanged so that the backend
// factory (MR-3b, strata::runtime) can open the same model the same way.  A pure move: same parsing order, same
// messages, same auto-chunk rule, same load/init/place/reset/warm-up order.
namespace strata::qwen35::detail {

struct QwenOpts {
    std::string model, tokens, force, dump_full, emb_file, mmproj_path;
    std::vector<std::string> image_files;
    int ctx = 32768, chunk = 0, n_gen = 64, bench_pp = 0, bench_tg = 0, mtp_d = 0, cpu_threads = 0, hybrid_rows = 128;
    int vision_max_tokens = 4096;
    double expert_vram = -1.0;
    bool warm = true;
    int expert_slots = 0, batch = 0, draft_vocab = -1;
    bool serve_mode = false, graph = true, vision = false, no_mmproj = false, batch_mtp = false;
    /// U1: the model-agnostic `--kv <fmt>`, canonicalised by strata::runtime::kv_name_for.  Empty when the command line
    /// named none.  qwen_preflight() turns it into STRATA_Q36_KV, which is the one place this engine reads the cache
    /// format from (memory/kv.cu), so the alias and the variable cannot disagree.
    std::string kv;
};

/// 0 = parsed, 2 = usage (printed).  serve ignores flags this engine does not have (the config passes a few of its own).
int qwen_parse_args(int argc, char** argv, QwenOpts& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "slenderengine: %s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        // strata's names where they mean the same thing (the family switch passes strata's command line on)
        if (a == "--model" || a == "--native") o.model = next();
        else if (a == "--max-new") o.n_gen = std::atoi(next().c_str());
        else if (a == "--no-token-graph") o.graph = false;
        else if (a == "--pool-workers") o.cpu_threads = std::atoi(next().c_str());
        else if (a == "--gpu") (void) next();   // applied by strata before the switch (CUDA/HIP_VISIBLE_DEVICES)
        else if (a == "--greedy") {}            // --tokens decodes greedily here anyway
        else if (a == "--serve") o.serve_mode = true;
        else if (a == "--max-context" || a == "--ctx") o.ctx = std::atoi(next().c_str());
        else if (a == "--chunk" || a == "--prefill") { const std::string v = next(); o.chunk = v == "auto" ? 0 : std::atoi(v.c_str()); }
        else if (a == "--tokens") {   // ids, or @file with the ids (long prompts past the command line's limit)
            o.tokens = next();
            if (!o.tokens.empty() && o.tokens[0] == '@') {
                std::ifstream tf(o.tokens.substr(1));
                o.tokens.assign(std::istreambuf_iterator<char>(tf), std::istreambuf_iterator<char>());
            }
        }
        else if (a == "--n") o.n_gen = std::atoi(next().c_str());
        else if (a == "--force") o.force = next();
        else if (a == "--emb") o.emb_file = next();   // --tokens with pictures: a strata-vision file (the ids carry <|image_pad|> runs)
        else if (a == "--dump-full-logits") o.dump_full = next();
        else if (a == "--bench-pp") o.bench_pp = std::atoi(next().c_str());
        else if (a == "--bench-tg") o.bench_tg = std::atoi(next().c_str());
        else if (a == "--no-graph") o.graph = false;
        else if (a == "--no-warmup") o.warm = false;
        else if (a == "--mtp") {
            // a number of drafts; Flash-Next's "--mtp <draft layer dir>" means nothing for this family
            const std::string v = next();
            if (!v.empty() && std::isdigit((unsigned char) v[0])) o.mtp_d = std::atoi(v.c_str());
            else std::fprintf(stderr, "slenderengine: ignoring --mtp %s (this family's MTP is the GGUF's own block: --mtp N "
                                      "drafts)\n", v.c_str());
        }
        else if (a == "--draft-vocab") o.draft_vocab = std::atoi(next().c_str());   // the MTP drafts pick among the first N token ids
        else if (a == "--mmproj") { o.mmproj_path = next(); o.vision = true; o.no_mmproj = false; }
        else if (a == "--no-mmproj" || a == "--no-vision") { o.no_mmproj = true; o.vision = false; o.mmproj_path.clear(); }
        else if (a == "--vision") {
            o.vision = true;
            o.no_mmproj = false;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                const std::string cand = argv[i + 1];
                std::error_code ec;
                const bool looks_gguf = cand.size() >= 5 && cand.compare(cand.size() - 5, 5, ".gguf") == 0;
                if (looks_gguf || std::filesystem::is_regular_file(cand, ec) ||
                    std::filesystem::is_directory(cand, ec)) {
                    o.mmproj_path = cand;
                    ++i;
                }
            }
        }
        else if (a == "--image") { o.image_files.push_back(next()); o.vision = true; }
        else if (a == "--vision-max-tokens") o.vision_max_tokens = std::atoi(next().c_str());
        else if (a == "--batch" || a == "--slots") o.batch = std::atoi(next().c_str());   // sessions decoding together
        else if (a == "--batch-mtp") o.batch_mtp = true;                                  // ... each verifying an MTP proposal
        else if (a == "--expert-vram") o.expert_vram = std::atof(next().c_str());   // GiB for the routed experts
        else if (a == "--cpu-threads") o.cpu_threads = std::atoi(next().c_str());
        else if (a == "--expert-slots") o.expert_slots = std::atoi(next().c_str());
        else if (a == "--hybrid-rows") o.hybrid_rows = std::atoi(next().c_str());
        // ---- U1: the model-agnostic aliases.  `--kv <fmt>` is this family's KV storage (the names this engine's own
        // parser takes: q8_0 / q4_0 / f32 / int8 / k8v4 / fp16), applied in qwen_preflight() through STRATA_Q36_KV;
        // `--drafter auto|none|mtp|dspark|<path>` is `--mtp`; `--vram-budget auto|<GiB>` is `--expert-vram`.  An alias
        // is read after the old name, so a command line that carries both behaves as written.  A flag this family has
        // no concept of (--sparse-kv, --sparse-topk: the paged-sparse store is Inkling 2's) is refused here rather than
        // silently accepted, because the sees-`--` serve rule below only applies in serve mode.
        else if (a == "--kv") o.kv = strata::runtime::kv_name_for(next());
        else if (a == "--drafter") {
            const std::string v = next();
            if (v == "auto") o.mtp_d = std::max(o.mtp_d, 1);
            else if (v == "none" || v == "off") o.mtp_d = 0;
            else if (std::isdigit((unsigned char) v[0])) o.mtp_d = std::atoi(v.c_str());
            else if (v != "mtp" && v != "dspark" && v != "dflash2") {
                std::fprintf(stderr, "slenderengine: ignoring --drafter %s (this family's drafter is the GGUF's own MTP "
                                     "block: --drafter auto or --drafter N)\n", v.c_str());
            }
        }
        else if (a == "--vram-budget") {
            const std::string v = next();
            o.expert_vram = (v == "auto") ? -1.0 : std::atof(v.c_str());
        }
        else if (a == "--config") {
            // `strata` expands --config before it switches here (so this path normally never sees it); a direct
            // `strata-q36 --config f` reads the file's flags as if typed first, then this loop's own flags win
            const std::string path = next();
            std::string err;
            std::vector<std::string> args;
            if (!strata::runtime::load_config(path, args, err)) {
                std::fprintf(stderr, "slenderengine: %s\n", err.c_str());
                return 2;
            }
            std::vector<std::string> merged(args);
            merged.emplace_back("strata-q36");
            for (int j = 1; j < argc; ++j) {
                if (std::strcmp(argv[j], "--config") == 0) { ++j; continue; }
                merged.emplace_back(argv[j]);
            }
            std::vector<char*> margv;
            margv.reserve(merged.size());
            for (auto& s : merged) margv.push_back(s.data());
            return qwen_parse_args((int) margv.size(), margv.data(), o);   // the merged line, once
        }
        else if (o.serve_mode && a.rfind("--", 0) == 0) {
            // serve passes the config's args plus a few of its own: one this engine does not have is said and skipped
            // (with its value), not fatal
            const bool val = i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0;
            std::fprintf(stderr, "slenderengine: ignoring %s%s%s (not an option of this engine)\n", a.c_str(),
                         val ? " " : "", val ? argv[i + 1] : "");
            if (val) ++i;
        } else {
            std::fprintf(stderr,
                         "usage: strata-q36 --model GGUF [--max-context 32768] [--chunk 512] [--no-graph]\n"
                         "       (--serve | --tokens IDS [--n 64] [--force IDS] [--dump-full-logits F] | --bench-pp N "
                         "--bench-tg N)\n");
            return 2;
        }
    }
    if (o.model.empty()) { std::fprintf(stderr, "slenderengine: --model is required\n"); return 2; }
    return 0;
}

/// The environment defaults this path sets before anything reads them, and the argument range checks.  0 = ok.
int qwen_preflight(QwenOpts& o) {
    auto set_default = [](const char* k, const char* v) {   // unless the variable is set already
        if (std::getenv(k) != nullptr) return;
#if !defined(_WIN32)
        setenv(k, v, 0);
#else
        _putenv_s(k, v);
#endif
    };
    set_default("CUDA_MODULE_LOADING", "EAGER");   // every kernel loaded with the context, not in the first prompt
    set_default("STRATA_MMQ_KQ", "1");      // the K-quant MMQ prompt kernels (every expert of this family is a K-quant)
    // the card decides two defaults (each overridden by setting the variable):
    //  - STRATA_Q8_PACKED: the packed Q8_0 decode copy (+2.3% decode, S26) costs ~0.9 GiB for UD-Q4_K_M; under 12 GiB of
    //    VRAM that VRAM holds more expert slots and a bigger prompt chunk instead (RX 6600: 2 -> 19 slots per layer)
    //  - STRATA_DENSE_MMQ: RDNA2 (gfx103x): rocBLAS has tuned kernels only for FP16-in / FP16-out GEMMs, and the dense
    //    prompt projections (FP16 in, FP32 out) ran its generic ones; llama.cpp's MMQ (q8_1 activations, as for the
    //    experts) took pp4096 from 533 to 917 tok/s on an RX 6600 (KL within the chunk-regrouping floor)
    {
        bool small_card = false, rdna2 = false;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            dev = 0;
        }
        cudaDeviceProp pr{};
        if (cudaGetDeviceProperties(&pr, dev) == cudaSuccess) {
            small_card = pr.totalGlobalMem < ((size_t) 12 << 30);
#if defined(STRATA_USE_HIP)
            rdna2 = std::strncmp(pr.gcnArchName, "gfx103", 6) == 0;
#endif
        } else {
            (void) cudaGetLastError();
        }
        set_default("STRATA_Q8_PACKED", small_card ? "0" : "1");
        if (rdna2) set_default("STRATA_DENSE_MMQ", "1");
        if (small_card || rdna2)
            std::fprintf(stderr, "slenderengine: %s%s: STRATA_Q8_PACKED=%s%s\n", small_card ? "a card under 12 GiB" : "",
                         rdna2 ? (small_card ? ", RDNA2" : "RDNA2") : "", std::getenv("STRATA_Q8_PACKED"),
                         rdna2 ? (std::string(", STRATA_DENSE_MMQ=") + std::getenv("STRATA_DENSE_MMQ")).c_str() : "");
    }
    if (o.mtp_d < 0 || o.mtp_d > 7) { std::fprintf(stderr, "slenderengine: --mtp takes 0 .. 7 drafts\n"); return 2; }
    // U1: the model-agnostic --kv lands where this engine (and src/memory/kv.cu) already reads the cache format, so a
    // `--kv q8_0` at the front of `strata` behaves exactly as `STRATA_Q36_KV=q8_0` does.  The set is the one
    // memory/kv.cu accepts - f16 / f32 / q8_0 / int8 - not the wider cross-family name table, because a format this
    // family has no cache for must be refused here and not by an exit() deeper in.  An explicit variable still wins
    // over the flag, the way every other fork default here does.
    if (!o.kv.empty()) {
        std::string k = o.kv;
        if (k == "fp16") k = "f16";                       // kv_name_for's spelling -> this engine's
        if (k != "q8_0" && k != "f32" && k != "f16" && k != "int8") {
            std::fprintf(stderr, "slenderengine: --kv takes q8_0, f32, f16 (fp16) or int8 (got %s)\n", o.kv.c_str());
            return 2;
        }
        if (std::getenv("STRATA_Q36_KV") == nullptr) {
#if defined(_WIN32)
            _putenv_s("STRATA_Q36_KV", k.c_str());
#else
            setenv("STRATA_Q36_KV", k.c_str(), 1);
#endif
        } else {
            std::fprintf(stderr, "slenderengine: --kv %s ignored: STRATA_Q36_KV=%s is set\n", o.kv.c_str(),
                         std::getenv("STRATA_Q36_KV"));
        }
    }
    if (o.chunk < 0 || o.chunk > 4096 || o.ctx < 256) { std::fprintf(stderr, "slenderengine: bad --chunk / --max-context\n"); return 2; }
    return 0;
}

enum OpenStatus { kOpenOk = 0, kOpenError = 1, kOpenNoForward = 3 };   // 3: loaded and placed, but its forward is not in this build

/// Arguments -> ready engine: the model, the auto-chunk rule, the buffers, the experts, the fresh session state, the
/// draft settings and the warm-up, in the order the tokens/bench/serve paths expect.  Prints its own diagnostics.
int qwen_open(QwenOpts& o, Model& m, Engine& E) {
    std::string err;
    try {
        if (!load(o.model, m, err, o.mtp_d > 0)) { std::fprintf(stderr, "slenderengine: %s\n", err.c_str()); return kOpenError; }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "slenderengine: %s\n", e.what());
        return kOpenError;
    }
    E.use_graph = o.graph;
#if defined(STRATA_Q36_HAVE_VISION)
    if (!o.no_mmproj && m.arch != Model::Arch::Gemma4) {
        std::string diag;
        std::vector<std::string> search_dirs;
        {
            const std::filesystem::path mp_dir = std::filesystem::path(o.model).parent_path();
            if (!mp_dir.empty()) search_dirs.push_back(mp_dir.string());
        }
        const std::string found = strata::vision::resolve_mmproj_path(
            o.mmproj_path, search_dirs, strata::vision::ProjectorKind::Qwen3VL, (int) m.g.n_embd, &diag);
        if (!found.empty()) {
            std::string verr;
            auto enc = std::make_unique<strata::vision::CudaEncoder>();
            if (strata::vision::lazy_vision_enabled()) {
                int vdev = 0;
                (void) cudaGetDevice(&vdev);
                if (!enc->prepare_lazy(found, "qwen3vl_merger", (int) m.g.n_embd, true, vdev, verr)) {
                    std::fprintf(stderr, "slenderengine vision: cannot prepare mmproj %s: %s\n", found.c_str(), verr.c_str());
                    return kOpenError;
                }
                std::fprintf(stderr,
                             "slenderengine vision: projector validated from %s (%.1f MiB deferred staging, 0 MiB VRAM at rest, "
                             "patch=%d, merge=%dx%d, proj=%d)\n",
                             found.c_str(), (double) enc->weights_bytes() / 1048576.0,
                             enc->hp().patch, enc->hp().merge, enc->hp().merge, enc->hp().proj);
            } else {
                strata::vision::Mmproj mp;
                if (!mp.open(found, verr, "qwen3vl_merger")) {
                    std::fprintf(stderr, "slenderengine vision: cannot open mmproj %s: %s\n", found.c_str(), verr.c_str());
                    return kOpenError;
                }
                if (mp.hp().proj != (int) m.g.n_embd) {
                    std::fprintf(stderr, "slenderengine vision: mmproj projection width (%d) differs from model n_embd (%lld)\n",
                                 mp.hp().proj, (long long) m.g.n_embd);
                    return kOpenError;
                }
                if (!enc->stage(mp, true, verr)) {
                    std::fprintf(stderr, "slenderengine vision: staging mmproj failed: %s\n", verr.c_str());
                    return kOpenError;
                }
                const int vp = mp.hp().patch;
                const int vm = mp.hp().merge;
                const int vproj = mp.hp().proj;
                mp.release();
                std::fprintf(stderr,
                             "slenderengine vision: projector staged from %s (%.1f MiB %s host RAM, 0 MiB VRAM at rest, patch=%d, "
                             "merge=%dx%d, proj=%d)\n",
                             found.c_str(), (double) enc->weights_bytes() / 1048576.0,
                             enc->is_pinned() ? "pinned" : "pageable", vp, vm, vm, vproj);
            }
            E.vision_enc = std::move(enc);
            E.vision_max_tokens = o.vision_max_tokens;
            o.vision = true;
        } else if (!o.mmproj_path.empty()) {
            std::fprintf(stderr, "slenderengine vision: %s\n",
                         diag.empty() ? ("cannot resolve mmproj: " + o.mmproj_path).c_str() : diag.c_str());
            return kOpenError;
        }
    }
#else
    if (!o.mmproj_path.empty()) {
        std::fprintf(stderr, "slenderengine vision: --mmproj requires CUDA build with strata_vision\n");
        return kOpenError;
    }
#endif
    if (o.chunk == 0) {
        // auto: the largest chunk (4096 .. 1024) that fits beside every expert in VRAM; 2048 when they will not all fit (a prompt chunk streams every layer's
        // experts over PCIe once, so a bigger chunk pays that once for more tokens)
        size_t fr = 0, tot = 0, experts = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        for (const Layer& L : m.layers) experts += L.stride * (size_t) m.g.n_expert;
        const size_t fr_raw = fr;   // before the packed Q8_0 copies count as given back
        // (the MTP block's experts can go to the CPU, the packed Q8_0 copies can be given back: see place_experts)
        size_t packed = 0;
        for (const auto& pk : m.packed) packed += std::get<2>(pk);
        fr += packed;
        // the engine's buffers at 512 (~1.1 GiB on gfx1201 at 8K, less the scores buffer's shrink) + the small reserve
        const double want = (double) experts + 1.1 * (1ull << 30);
        const bool fits = o.expert_slots <= 0 && (o.expert_vram < 0 ? want <= (double) fr
                                                                   : (double) experts <= o.expert_vram * (double) (1ull << 30));
        o.chunk = fits ? 512 : 2048;
        const double GiB = (double) (1ull << 30);
        if (fits && o.expert_vram < 0) {
            // a bigger prompt chunk feeds the MMQ expert kernels more rows per expert (R9700, UD-Q4_K_XL, pp4096: 512 3390, 1024
            // 4495, 2048 5353, 4096 5750 tok/s): the largest that fits beside the experts.  Its buffers grow by about 0.5 MiB per
            // token (measured 0.47: 1.66 GiB more at 4096 than at 512), the sessions' K / V caches by 50 KB per cell and session.
            // With several slots a long prompt would hold the other slots' windows for a whole chunk: 1024 at most there.
            // (measured on a 32 GB R9700 at 8192 cells, 512 chunk: 1.77 GiB of buffers + K / V; the free room after init must still hold
            // every expert and the 0.77 GiB reserve, or place_experts gives the packed decode copies back - slower decode - or goes hybrid)
            const int ns = std::max(1, o.batch);
            const double kv_one = 45056.0, kv_shared = 5120.0;   // per cell: a session's K / V, and the fp16 copies the prompt attention keeps
            const double sess_extra = std::max(0.0, (double) o.ctx * (kv_one * ns + kv_shared) - 8192.0 * (kv_one + kv_shared));
            const int cap = ns > 1 ? 1024 : 4096;
            for (int c : {4096, 2048, 1024})
                if (c <= cap && (double) experts + 2.75 * GiB + (double) (c - 512) * 0.5 * 1048576.0 + sess_extra <= (double) fr_raw) {   // (no give-back of the packed decode copies for a bigger chunk)
                    o.chunk = c;
                    break;
                }
        } else if (!fits) {
            // the hybrid mode: 2048 (a chunk streams every layer's experts over PCIe once); a small card, where the chunk's buffers
            // would take the slots' room, falls back to less
            const double fr_gib = (double) fr / GiB;
            o.chunk = fr_gib >= 7.5 ? 2048 : fr_gib >= 5.5 ? 1024 : 512;
        }
        if (const char* cv = std::getenv("STRATA_Q36_CHUNK")) o.chunk = std::max(256, std::min(8192, std::atoi(cv)));   // force a chunk (512: the old default; up to 8192 by hand)
        if (std::getenv("STRATA_Q36_PLACE_DEBUG"))
            std::fprintf(stderr, "slenderengine: chunk rule: free %.2f GiB (raw %.2f, with %.2f packed), main experts %.2f GiB, chunk %d\n",
                         fr / 1073741824.0, fr_raw / 1073741824.0, packed / 1073741824.0, experts / 1073741824.0, o.chunk);
    }
    size_t fr_init0 = 0;
    {
        size_t tot = 0;
        CK(cudaMemGetInfo(&fr_init0, &tot));
    }
    E.init(m, o.ctx, o.chunk, o.batch, o.vision);
    if (m.arch == Model::Arch::Gemma4) {
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        std::fprintf(stderr, "slenderengine: the engine's buffers took %.2f GiB of VRAM (chunk %d, context %d)\n",
                     (double) (fr_init0 - fr) / (1 << 30), o.chunk, o.ctx);
    }
    if (!place_experts(m, E, o.expert_vram, o.cpu_threads, o.hybrid_rows, o.expert_slots, err)) {
        std::fprintf(stderr, "slenderengine: %s\n", err.c_str());
        return kOpenError;
    }
    if (m.arch == Model::Arch::Gemma4) {   // MM2b-2: load and placement only (the Gemma forward is MM2b-3)
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        std::fprintf(stderr, "slenderengine: Gemma 4 loaded: %.2f GiB of VRAM free (of %.2f)\n", (double) fr / (1 << 30),
                     (double) tot / (1 << 30));
#if defined(_WIN32)
        PROCESS_MEMORY_COUNTERS pmc{};
        pmc.cb = sizeof(pmc);
        if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
            std::fprintf(stderr, "slenderengine: process: working set %.2f GiB (peak %.2f), committed %.2f GiB\n",
                         pmc.WorkingSetSize / 1073741824.0, pmc.PeakWorkingSetSize / 1073741824.0, pmc.PagefileUsage / 1073741824.0);
#endif
        std::fprintf(stderr, "slenderengine: the Gemma 4 forward is not in this build yet (MM2b-3)\n");
        return kOpenNoForward;
    }
    E.reset();
    E.mtp_d = m.has_mtp ? o.mtp_d : 0;
    if (o.draft_vocab < 0 && std::getenv("STRATA_Q36_DRAFT_VOCAB") != nullptr) o.draft_vocab = std::atoi(std::getenv("STRATA_Q36_DRAFT_VOCAB"));
    E.draft_n = std::max(0, o.draft_vocab);
    E.bmtp = (o.batch_mtp || (std::getenv("STRATA_BATCH_MTP") != nullptr && std::string(std::getenv("STRATA_BATCH_MTP")) != "0")) && E.n_sess > 1 && E.mtp_d > 0;
    if (o.batch_mtp && !E.bmtp) std::fprintf(stderr, "slenderengine: --batch-mtp needs --batch N (2 or more) and --mtp N: ignored\n");
    if (o.warm) E.warmup();
#if defined(STRATA_Q36_HAVE_VISION)
    if (o.serve_mode && E.vision_enc && !E.vision_enc->staged()) E.vision_enc->start_stage_async();
#endif
    return kOpenOk;
}

// ---- the backend the runtime sees (MR-3, extended in MR-3c) -------------------------------------------------------
// A thin forward to the engine's own path: prefill is Engine::process, decode is its one-token path, step is
// Engine::run_rows, pick is Engine::greedy (the device argmax) or Engine::rows_pick, logits is
// Engine::host_logits_row, reset is Engine::reset.  No state layout, buffer or kernel changes - which is what makes
// the gate bitwise.  A session holds a slot index, not a copy of the state.
//
// MR-3c added what the serve loop used to read out of `Engine` directly (the held tokens, the capacity, busy and the
// LRU stamp, the seed hidden state, the device top-k) and the three optional capability interfaces this engine
// implements: MTP drafts, pictures, prompt checkpoints.  Each hook forwards to the same engine call the loop made
// before the move, so the arithmetic is unchanged.

class NoopSink final : public strata::runtime::ChunkSink {
public:
    bool on_chunk(int64_t) override { return true; }
};

/// GENI's pictures: the strata-vision file walk (the engine's `build_images`) and `Engine::set_images` /
/// `clear_images`.  The protocol owns the request; the file format and the cells are this engine's.
class QwenPictures final : public strata::runtime::PictureHooks {
public:
    QwenPictures(Engine& E, int slot, std::vector<strata::runtime::PictureRef>& imgs)
        : E_(E), slot_(slot), imgs_(imgs) {}

    std::string load(const std::string& path, const std::vector<int32_t>& ids,
                     const std::vector<uint64_t>& keys) override {
        std::vector<int32_t> tmp = ids;
        return load_expand(path, tmp, keys);
    }

    std::string load_expand(const std::string& path, std::vector<int32_t>& ids,
                            const std::vector<uint64_t>& keys) override {
        ImgReq ir;
        const std::string ve = build_images(path, ids, E_.m->g.n_embd, keys, ir, &E_, true);
        if (!ve.empty()) return ve;
        E_.select(slot_);
        E_.set_images(ir.rows, ir.cell_row, ir.mrope, (int64_t) ids.size(), ir.delta);
        imgs_.clear();
        for (const ImgKey& k : ir.imgs) imgs_.push_back({k.cell, k.n, k.hash});
        return {};
    }

    void clear() override {
        E_.select(slot_);
        E_.clear_images();
        imgs_.clear();
    }

private:
    Engine& E_;
    int slot_;
    std::vector<strata::runtime::PictureRef>& imgs_;
};

class QwenSession final : public strata::runtime::Session {
public:
    QwenSession(Engine& E, int slot) : E_(E), slot_(slot), pics_(E, slot, imgs_) {}

    int slot() const override { return slot_; }
    int64_t position() const override { return E_.sess[(size_t) slot_].pos; }
    /// Engine::Sess::live: the tokens whose state the session holds (a decode appends the cell it fed, a prompt read
    /// appends what it read, a checkpoint restore rewrites the start, reset clears).
    std::vector<int32_t>& held() override { return E_.sess[(size_t) slot_].live; }
    std::vector<strata::runtime::PictureRef>& held_pictures() override { return imgs_; }
    /// The cells of the context.  A cache window (STRATA_Q36_KV_RAM) is the same count: the window decides where a
    /// cell lives, not whether it exists.
    int64_t capacity() const override { return E_.ctx; }
    bool busy() const override { return E_.sess[(size_t) slot_].active; }
    uint64_t stamp() const override { return E_.sess[(size_t) slot_].used; }

    bool prefill(const int32_t* ids, int64_t n, strata::runtime::ChunkSink& sink) override {
        E_.select(slot_);
        const int64_t got = E_.process(ids, n, [&sink](int64_t done) { return sink.on_chunk(done); });
        E_.sess[(size_t) slot_].pos = E_.pos;   // (the loop's position: Engine::process moves E.pos, not the session's copy)
        window_ = false;
        return got == n;
    }

    bool step(const strata::runtime::Row* rows, int n_rows) override {
        if (n_rows <= 0) return false;
        if (n_rows == 1) {   // the decode path the tokens CLI and the serve loop use
            E_.select(rows[0].session);
            int32_t one = rows[0].tok[0];
            E_.process(&one, 1, [](int64_t) {});
            E_.sess[(size_t) rows[0].session].pos = E_.pos;   // (as above: the same sync the serve loop made after a request)
            window_ = false;
            return true;
        }
        if (rows[0].n == 1) {   // the batch window: one row per session
            Engine::Row rr[Engine::kVerify];
            const int G = std::min(n_rows, (int) Engine::kVerify);
            for (int i = 0; i < G; ++i) rr[i] = {rows[i].session, rows[i].tok[0]};
            E_.step_rows(rr, G);
        } else {                // a window carrying 2-token rows (the draft-verification path)
            Engine::Group gr[Engine::kVerify];
            const int G = std::min(n_rows, (int) Engine::kVerify);
            for (int i = 0; i < G; ++i) gr[i] = {rows[i].session, rows[i].n, {rows[i].tok[0], rows[i].tok[1]}};
            E_.run_rows(gr, G, false);
        }
        window_ = true;
        return true;
    }

    int32_t pick(int row) const override {
        if (window_) return E_.rows_pick[(size_t) std::min(row, (int) Engine::kVerify - 1)];
        return E_.greedy();
    }

    bool logits(int row, float* dst, int64_t n) const override {
        std::vector<float> tmp;
        E_.host_logits_row(row, tmp);
        const int64_t m = std::min<int64_t>(n, (int64_t) tmp.size());
        std::memcpy(dst, tmp.data(), (size_t) m * sizeof(float));
        return m == n;
    }

    /// TD1's contract: the row's K highest logits with their token ids, then the P penalized ids' logits.  The engine
    /// carries K * 8 + P * 8 bytes over PCIe instead of the whole 248,320-float row.
    bool topk(int row, int k, std::vector<std::pair<int, float>>& cands, const int32_t* ids, int n_ids,
              std::vector<float>& vals) const override {
        k = std::min(k, 512);   // (Engine::kTkMax: past it the engine reads the row itself)
        n_ids = std::min(n_ids, 512);
        const float* pv = nullptr;
        const unsigned long long* keys = E_.host_topk(k, ids, n_ids, &pv, row);
        if (keys == nullptr || pv == nullptr) return false;
        cands.clear();
        cands.reserve((size_t) k);
        for (int i = 0; i < k; ++i) {
            const int id = (int) (unsigned) (keys[i] & 0xffffffffull);
            unsigned o = ~(unsigned) (keys[i] >> 32);   // (the key's high word: the logit's bits, inverted)
            o = (o & 0x80000000u) ? (o & 0x7fffffffu) : ~o;
            float v;
            std::memcpy(&v, &o, 4);
            cands.push_back({id, v});
        }
        vals.assign(pv, pv + n_ids);
        return true;
    }

    /// Engine::Sess::hlast: the hidden state the MTP block's next proposal reads.
    const float* seed() const override {
        E_.select(slot_);
        return E_.sess[(size_t) slot_].hlast;
    }
    strata::runtime::PictureHooks* pictures() override { return E_.vision ? &pics_ : nullptr; }

    void reset() override {
        E_.select(slot_);
        E_.reset();
        imgs_.clear();
    }

private:
    Engine& E_;
    int slot_;
    bool window_ = false;
    std::vector<strata::runtime::PictureRef> imgs_;   // the pictures among the held tokens (the protocol's bookkeeping)
    QwenPictures pics_;
};

/// The MTP block behind the contract: Engine::spec_step / verify_drafts / run_rows(verify) / commit_rows / mtp_rows.
/// The drafts, the verify windows, the lookup drafting and the block's own bookkeeping stay in the engine; every hook
/// here is one window and a few picks.
class QwenProposals final : public strata::runtime::ProposalHooks {
public:
    explicit QwenProposals(Engine& E) : E_(E) {}

    int max_rows() const override { return Engine::kVerify; }
    int drafts() const override { return E_.mtp_d; }

    int speculate(int session, int32_t x, const std::vector<int32_t>& fix, std::vector<int32_t>& drafts, int32_t* picks,
                   const std::atomic<bool>* cancel, const std::function<int(int)>* sample_row) override {
        E_.select(session);
        return E_.spec_step(x, fix, E_.mtp_d, drafts, picks, cancel, sample_row);
    }

    int verify_drafts(int session, int32_t x, std::vector<int32_t>& drafts, int32_t* picks,
                      const std::atomic<bool>* cancel, const std::function<int(int)>* sample_row) override {
        E_.select(session);
        return E_.verify_drafts(x, drafts, picks, cancel, sample_row);
    }

    bool window(const strata::runtime::Row* rows, int n_rows, int32_t* picks) override {
        Engine::Group gr[Engine::kVerify];
        const int G = std::min(n_rows, (int) Engine::kVerify);
        for (int i = 0; i < G; ++i) gr[i] = {rows[i].session, rows[i].n, {rows[i].tok[0], rows[i].tok[1]}};
        E_.run_rows(gr, G, true);   // (verify: the sessions' positions stay until commit())
        int r = 0;
        for (int i = 0; i < G; ++i) {
            for (int j = 0; j < gr[i].n; ++j) picks[r + j] = E_.rows_pick[(size_t) (r + j)];
            r += gr[i].n;
        }
        return true;
    }

    void commit(const strata::runtime::Row* rows, const int* keep, int n_rows) override {
        Engine::Group gr[Engine::kVerify];
        const int G = std::min(n_rows, (int) Engine::kVerify);
        for (int i = 0; i < G; ++i) gr[i] = {rows[i].session, rows[i].n, {rows[i].tok[0], rows[i].tok[1]}};
        E_.commit_rows(gr, keep, G);
    }

    void drafts_for(const Seed* seeds, int n_seeds) override {
        Engine::MtpRow rr[Engine::kVerify];
        const int T = std::min(n_seeds, (int) Engine::kVerify);
        for (int i = 0; i < T; ++i) rr[i] = {seeds[i].session, seeds[i].tok, seeds[i].cell, seeds[i].seed};
        E_.mtp_rows(rr, T);
    }

    int32_t draft_pick(int r) const override { return E_.mtp_pick[(size_t) std::min(r, (int) Engine::kVerify - 1)]; }

    /// A window's row r is cell (its position) of session rows[r].session; its hidden state is hmain's row r.
    const float* seed_at(int, int row) const override { return E_.hmain + (size_t) row * E_.m->g.n_embd; }

    void keep_seed(int session, int row) override {
        E_.sess[(size_t) session].hlast = E_.hmain + (size_t) row * E_.m->g.n_embd;
        if (session == E_.cur) E_.hlast = E_.sess[(size_t) session].hlast;
    }

    int skipped() const override { return E_.last_skipped; }
    float draft_pmin() const override { return Engine::draft_pmin(); }
    void draft_stats(long long& skipped, long long& total) const override {
        skipped = E_.pmin_skip;
        total = E_.pmin_all;
    }
    void reset_draft_stats() override { E_.pmin_skip = E_.pmin_all = 0; }

private:
    Engine& E_;
};

/// STRATA_Q36_CKPT behind the contract: Engine::ck_cut / ck_save / ck_restore / ck_live / ck_drop and the LM_TAIL
/// request fields (ck_req / ck_req_ids / ck_req_done).
class QwenCheckpoints final : public strata::runtime::CheckpointHooks {
public:
    explicit QwenCheckpoints(Engine& E) : E_(E) {}

    int64_t cut(int, const int32_t* ids, int64_t n, int64_t from) const override { return E_.ck_cut(ids, n, from); }
    void save(int session, const int32_t* ids, int64_t cut) override {
        E_.select(session);
        E_.ck_save(ids, cut);
    }
    void restore(int session, const int32_t* ids, int64_t n) override {
        E_.select(session);
        E_.ck_restore();
        E_.sess[(size_t) session].live.assign(ids, ids + n);
    }
    const std::vector<int32_t>* live(int session) const override { return E_.ck_live(session); }
    void drop(int session) override { E_.ck_drop(session); }
    bool inline_cut() const override { return E_.lm_tail && !Engine::ck_exact(); }
    void arm(int session, int64_t cut, const int32_t* ids) override {
        E_.select(session);
        E_.ck_req = cut;
        E_.ck_req_ids = ids;
        E_.ck_req_done = false;
    }
    bool taken() const override { return E_.ck_req_done; }
    void disarm(int session) override {
        if (!E_.ck_req_done) E_.ck_drop(session);
        E_.ck_req = -1;
        E_.ck_req_ids = nullptr;
    }

private:
    Engine& E_;
};

class QwenBackend final : public strata::runtime::ModelBackend {
public:
    QwenOpts o;
    Model m;
    Engine E;
    int64_t vocab_ = 0;
    std::unique_ptr<QwenProposals> proposals_;
    std::unique_ptr<QwenCheckpoints> checkpoints_;

    const strata::runtime::BackendInfo& info() const override {
        static const strata::runtime::BackendInfo i{"qwen35moe", "Qwen3.6-35B-A3B"};
        return i;
    }
    strata::runtime::BackendCaps caps() const override {
        strata::runtime::BackendCaps c;
        c.max_slots = E.n_sess;
        c.batching = E.n_sess > 1;
        c.speculative = m.has_mtp && E.mtp_d > 0;
        c.vision = o.vision;
        c.checkpoints = Engine::ck_on();
        return c;
    }
    int64_t vocab() const override { return vocab_; }
    int slots() const override { return E.n_sess; }
    strata::runtime::Session* session(int slot) override {
        if (slot < 0 || slot >= E.n_sess) return nullptr;
        if (sessions_.empty()) {
            sessions_.reserve((size_t) E.n_sess);
            for (int i = 0; i < E.n_sess; ++i) sessions_.push_back(std::make_unique<QwenSession>(E, i));
        }
        return sessions_[(size_t) slot].get();
    }
    bool copy_session(int src, int dst) override { E.copy_session(src, dst); return true; }
    strata::runtime::ProposalHooks* proposals() override {
        if (!m.has_mtp || E.mtp_d <= 0) return nullptr;
        if (!proposals_) proposals_ = std::make_unique<QwenProposals>(E);
        return proposals_.get();
    }
    strata::runtime::CheckpointHooks* checkpoints() override {
        if (!Engine::ck_on()) return nullptr;
        if (!checkpoints_) checkpoints_ = std::make_unique<QwenCheckpoints>(E);
        return checkpoints_.get();
    }
    void reset_all() override { E.reset(); }
    void sync() override { CK(cudaStreamSynchronize(E.st)); }

private:
    std::vector<std::unique_ptr<QwenSession>> sessions_;
};

/// The plain modes and the serve loop driven through the contract: `--bench-*` and `--tokens` (MR-4), `--serve`
/// (MR-3c, the loop in src/runtime/serve.cpp).  The MTP drafts, the pictures and the checkpoints are capability
/// interfaces the Qwen backend implements; a backend without one is refused for the request that needs it, not for
/// every request.
int qwen_run_backend(strata::runtime::ModelBackend& be, int argc, char** argv) {
    // The gate's evidence that the request is served through the contract (a log line, no arithmetic).
    std::fprintf(stderr, "slenderengine: %s (%s) opened through the runtime backend contract: %d slot(s), vocab %lld\n",
                 be.info().title, be.info().arch, be.slots(), (long long) be.vocab());
    // The plain modes are the runtime's now (MR-4): --tokens / --bench-* over Session, for any backend.
    if (const int rc = strata::runtime::run_plain(be, argc, argv); rc != strata::runtime::kNoPlainMode) return rc;
    if (!strata::runtime::has_flag(argc, argv, "--serve")) {
        std::fprintf(stderr, "slenderengine: --tokens, --serve or --bench-pp is required\n");
        return 2;
    }
    // MR-3c: the same loop the engine hand-rolled, over the contract, for any backend.
    return strata::runtime::run_serve(be, strata::runtime::parse_serve_opts(argc, argv));
}

std::string qwen_arch_of(const std::string& path) {
    if (::strata::artifact::is_directory_path(path)) return ::strata::artifact::probe_native_arch(path);
    try {
        const strata::GgufFile meta(strata::gguf_split_paths(path).front());
        if (const strata::MetaValue* a = meta.get("general.architecture")) return a->s;
    } catch (const std::exception&) {
        // not readable here: the legacy path below reports it properly
    }
    return {};
}

}  // namespace strata::qwen35::detail

namespace strata::models {

std::unique_ptr<strata::runtime::ModelBackend> qwen36_open(const strata::runtime::OpenRequest& req, std::string& err) {
    namespace qd = strata::qwen35::detail;
    auto be = std::make_unique<qd::QwenBackend>();
    if (const int st = qd::qwen_parse_args(req.argc, req.argv, be->o); st) {
        err = "bad arguments";
        return nullptr;
    }
    // MR-3c: the capabilities the serve loop needs now have hooks (drafts, pictures, checkpoints, batch windows), so
    // serve takes them all.  The *plain* modes (`--tokens`) still decode inside run()'s own path when they ask for
    // one of them (an MTP speculative loop, the picture rows, the checkpoint split, the batch admission), and that
    // path opens its own engine; the factory sends exactly those requests to it.  Checked before qwen_preflight so a
    // fallback does not print the card defaults twice.
    const bool plain = !be->o.serve_mode;
    if (plain && (be->o.mtp_d > 0 || be->o.vision || !be->o.emb_file.empty() || !be->o.image_files.empty() || be->o.batch > 1 || be->o.batch_mtp ||
                  std::getenv("STRATA_Q36_CKPT") != nullptr)) {
        err = kNeedsLegacyPath;
        return nullptr;
    }
    if (const int st = qd::qwen_preflight(be->o); st) {
        err = "bad arguments";
        return nullptr;
    }
    const int st = qd::qwen_open(be->o, be->m, be->E);
    if (st == qd::kOpenNoForward) {
        err = "the model's forward is not in this build";
        return nullptr;
    }
    if (st != qd::kOpenOk) {
        err = "could not open the model";
        return nullptr;
    }
    be->vocab_ = be->m.g.n_vocab;
    return be;
}

}  // namespace strata::models

int strata::qwen35::run(int argc, char** argv) {
    namespace qd = strata::qwen35::detail;
    // MR-3: a registered backend owns its model.  Today that is qwen35moe; inkling2/gemma4 keep the direct path below
    // until their backends land (MR-4), and a capability without a runtime hook yet also falls back to it.
    strata::models::register_backends();
    const std::string backend_path = strata::runtime::model_path(argc, argv);
    if (!backend_path.empty()) {
        if (const strata::runtime::BackendEntry* e = strata::runtime::find_backend(qd::qwen_arch_of(backend_path))) {
            std::string err;
            std::unique_ptr<strata::runtime::ModelBackend> be = e->open({argc, argv}, err);
            if (be) return qd::qwen_run_backend(*be, argc, argv);
            if (err != strata::models::kNeedsLegacyPath) {
                std::fprintf(stderr, "slenderengine: %s\n", err.c_str());
                return err == "bad arguments" ? 2 : 1;
            }
        }
    }
    qd::QwenOpts o;
    if (const int st = qd::qwen_parse_args(argc, argv, o); st) return st;
    if (const int st = qd::qwen_preflight(o); st) return st;
    Model m;
    Engine E;
    if (const int st = qd::qwen_open(o, m, E); st) return st == qd::kOpenNoForward ? 0 : 1;
    const std::string& tokens = o.tokens;
    const std::string& force = o.force;
    const std::string& dump_full = o.dump_full;
    const std::string& emb_file = o.emb_file;
    int n_gen = o.n_gen;
    const int bench_pp = o.bench_pp, bench_tg = o.bench_tg, mtp_d = o.mtp_d;
    const bool serve_mode = o.serve_mode, batch_mtp = o.batch_mtp, vision = o.vision;
    struct Report {
        Engine& E;
        ~Report() {
            if (E.verify_k) std::fprintf(stderr, "strata-q36 VERIFY: %lld comparisons, %lld mismatches\n", E.v_calls, E.v_bad);
            if (E.verify_k)
                for (const auto& kv : E.v_by)
                    std::fprintf(stderr, "strata-q36 VERIFY   %s: %lld mismatches\n", kv.first.c_str(), kv.second);
            if (E.dprof_n > 0) {
                std::fprintf(stderr, "strata-q36 dprof: %lld small forwards, GPU timeline per stage (ms total, ms per forward; host ms):\n", E.dprof_n);
                for (const auto& kv : E.dprof_by)
                    std::fprintf(stderr, "strata-q36 dprof: %8.0f %7.2f  host %8.0f  %s\n", kv.second, kv.second / E.dprof_n,
                                 E.dprof_host[kv.first], kv.first.c_str());
            }
            E.ehist_print();
            if (!E.m->hybrid) return;
            const long long n = E.hy_cpu + E.hy_gpu;
            std::fprintf(stderr, "slenderengine: hybrid experts: %lld of %lld batch entries on the GPU (%.1f%%), %lld on the "
                         "CPU pool in %.0f ms, %lld slot replacements\n", E.hy_gpu, n, n ? 100.0 * E.hy_gpu / n : 0.0,
                         E.hy_cpu, E.hy_cpu_ms, E.hy_swaps);
#if defined(_WIN32)
            {   // V-TIER diagnosis: the process's page faults and working set
                PROCESS_MEMORY_COUNTERS pmc{};
                pmc.cb = sizeof(pmc);
                if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
                    std::fprintf(stderr, "slenderengine: process: %lu page faults, working set %.2f GiB (peak %.2f), pagefile %.2f GiB\n",
                                 (unsigned long) pmc.PageFaultCount, pmc.WorkingSetSize / 1073741824.0,
                                 pmc.PeakWorkingSetSize / 1073741824.0, pmc.PagefileUsage / 1073741824.0);
            }
#endif
            if (E.tier_on)
                std::fprintf(stderr, "slenderengine: STRATA_Q36_TIER_GIB: %lld fills, %lld by DMA from VRAM, %lld slots given back to VRAM residents, %lld "
                             "replacements (since load)\n", E.tier_fills, E.tier_dma, E.tier_released, E.tier_replaced);
            if (E.trim_on)
                std::fprintf(stderr, "slenderengine: STRATA_Q36_TRIM: %lld host copies trimmed, %lld evicted experts read ahead, %lld "
                             "prompt trims (since load)\n", E.trim_n, E.trim_pf, E.trim_prompts);
#if defined(STRATA_Q36_CPU_POOL)
            if (E.pool && std::getenv("STRATA_POOL_PHASE_TIMING")) {   // SD2: the pool's phases (work vs synchronisation)
                const auto& P = *E.pool;
                std::fprintf(stderr, "slenderengine: pool phases: gate/up %.0f ms, h quant %.0f ms, down %.0f ms; %lld phases: wall %.0f ms "
                             "(tail %.0f), park waits %.0f ms, threads busy %.0f%% of %d\n", P.ms_multi_gu, P.ms_multi_q, P.ms_multi_down,
                             (long long) P.pt_phases, P.pt_wall_ms, P.pt_tail_ms, P.pt_park_ms,
                             100.0 * P.pt_busy_ms / std::max(1e-9, P.pt_wall_ms * P.pt_threads()), P.pt_threads());
            }
#endif
            std::fprintf(stderr, "slenderengine: %lld small forwards (decode, verify, MTP) in %.0f ms host time (%.1f ms each), "
                         "of it %.0f ms waiting for the GPU's routing; %lld decode rebalances in %.0f ms (%.0f ms waiting for async copies)\n", E.fwd_small_n,
                         E.fwd_small_ms, E.fwd_small_n ? E.fwd_small_ms / E.fwd_small_n : 0.0, E.hy_wait_ms, E.rebal_n, E.rebal_ms,
                         E.ra_wait_ms);
        }
    } report{E};
    if (serve_mode) {
        // MR-3c: --serve is served by the shared loop (src/runtime/serve.cpp) over the backend contract.  The factory
        // already had its chance (`run()` asks the registry first); reaching here means the request was one the
        // factory refuses - a capability that has no hook yet.  Those are the cases the engine's own path served
        // before, and they still need its engine, so this is the one place that keeps the direct route: it is reached
        // only for `--serve` beside such a flag, and the loop is still the shared one.
        std::fprintf(stderr, "slenderengine: --serve with a capability that has no contract hook yet is not available "
                             "(%s); serve without it\n", "MR-3c");
        return 2;
    }
    if (bench_pp > 0 || bench_tg > 0) {
        // llama-bench's shapes: a prompt of bench_pp tokens from a fresh state, then bench_tg tokens one at a time
        std::vector<int32_t> toks((size_t) std::max(bench_pp, 1));
        std::mt19937 rng(1234);
        for (auto& t : toks) t = (int32_t) (rng() % 200000u);
        for (int rep = 0; rep < 3; ++rep) {
            E.reset();
            const auto t0 = Clock::now();
            E.process(toks.data(), (int64_t) toks.size(), [](int64_t) {});
            CK(cudaStreamSynchronize(E.st));
            const double pp_ms = ms_since(t0);
            const auto t1 = Clock::now();
            int nx = E.greedy();
            for (int i = 0; i < bench_tg; ++i) {
                const int32_t one = nx;
                E.process(&one, 1, [](int64_t) {});
                nx = E.greedy();
            }
            const double tg_ms = ms_since(t1);
            std::printf("bench %d: pp%d %.1f tok/s, tg%d %.1f tok/s\n", rep, (int) toks.size(),
                        (double) toks.size() / (pp_ms / 1000.0), bench_tg,
                        bench_tg > 0 ? (double) bench_tg / (tg_ms / 1000.0) : 0.0);
            std::fflush(stdout);
        }
        return 0;
    }
    std::vector<int32_t> prompt = parse_ids(tokens.c_str());
    const std::vector<int32_t> forced = parse_ids(force.c_str());
    if (prompt.empty()) { std::fprintf(stderr, "slenderengine: --tokens, --serve or --bench-pp is required\n"); return 2; }
    if (!forced.empty()) n_gen = (int) forced.size() + 1;
    FILE* ff = dump_full.empty() ? nullptr : std::fopen(dump_full.c_str(), "wb");
    std::vector<float> lg;
    std::vector<int32_t> gen;
    std::string media_spec = emb_file;
    if (media_spec.empty() && !o.image_files.empty()) {
        for (size_t k = 0; k < o.image_files.size(); ++k) {
            if (k > 0) media_spec.push_back('|');
            media_spec += o.image_files[k];
        }
    }
    if (!media_spec.empty()) {
        if (!vision) { std::fprintf(stderr, "slenderengine: --emb / --image needs --vision or --mmproj\n"); return 2; }
        ImgReq ir;
        const std::string ve = build_images(media_spec, prompt, m.g.n_embd, {}, ir, &E, true);
        if (!ve.empty()) { std::fprintf(stderr, "slenderengine: %s\n", ve.c_str()); return 2; }
        E.set_images(ir.rows, ir.cell_row, ir.mrope, (int64_t) prompt.size(), ir.delta);
        std::fprintf(stderr, "slenderengine: %zu picture(s), %zu rows, text after them at cell + %d\n", ir.imgs.size(),
                     ir.rows.size() / (size_t) m.g.n_embd, (int) ir.delta);
    }
    const auto t0 = Clock::now();
    if (const int64_t cut = Engine::ck_on() && emb_file.empty() ? E.ck_cut(prompt.data(), (int64_t) prompt.size(), 0) : -1;
        cut > 0 && E.lm_tail && !Engine::ck_exact()) {   // STRATA_Q36_CKPT + LM_TAIL: one read, the checkpoint taken inside it
        E.ck_req = cut;
        E.ck_req_ids = prompt.data();
        E.ck_req_done = false;
        E.process(prompt.data(), (int64_t) prompt.size(), [](int64_t) {});
        E.ck_dump();
        std::fprintf(stderr, "slenderengine: prompt read in one part, checkpoint at %lld %s\n", (long long) cut,
                     E.ck_req_done ? "taken" : "not taken");
        E.ck_req = -1;
    } else if (const int64_t cut2 = Engine::ck_on() && emb_file.empty() ? E.ck_cut(prompt.data(), (int64_t) prompt.size(), 0) : -1;
               cut2 > 0) {   // STRATA_Q36_CKPT: read as the server does (split at the checkpoint)
        const int64_t cut = cut2;
        E.process(prompt.data(), cut, [](int64_t) {});
        E.ck_save(prompt.data(), cut);
        E.ck_dump();
        E.process(prompt.data() + cut, (int64_t) prompt.size() - cut, [](int64_t) {});
        std::fprintf(stderr, "slenderengine: prompt read in two parts at the checkpoint (%lld + %lld)\n", (long long) cut,
                     (long long) prompt.size() - cut);
    } else {
        E.process(prompt.data(), (int64_t) prompt.size(), [](int64_t) {});
    }
    const double pp_ms = ms_since(t0);
    const auto t1 = Clock::now();
    if (E.mtp_d > 0 && forced.empty() && !ff) {
        long long offered = 0, accepted = 0;
        std::vector<int32_t> fix, drafts;
        int32_t picks[16];
        int nx = E.greedy();
        while ((int) gen.size() < n_gen) {
            gen.push_back(nx);
            if ((int) gen.size() >= n_gen) break;
            const int a = E.spec_step(nx, fix, E.mtp_d, drafts, picks);
            offered += E.mtp_d - E.last_skipped;
            accepted += a;
            fix.assign(drafts.begin(), drafts.begin() + a);
            for (int i = 0; i < a && (int) gen.size() < n_gen; ++i) gen.push_back(drafts[(size_t) i]);
            nx = picks[a];
        }
        gen.resize((size_t) n_gen);
        std::printf("gen:");
        for (int t : gen) std::printf(" %d", t);
        std::printf("\n");
        std::fprintf(stderr, "slenderengine: prompt %zu tokens in %.1f ms, %zu generated in %.1f ms (%.1f tok/s), MTP %d drafts: "
                     "%lld of %lld accepted (%.0f%%)\n", prompt.size(), pp_ms, gen.size(), ms_since(t1),
                     gen.size() / (ms_since(t1) / 1000.0), E.mtp_d, accepted, offered,
                     offered ? 100.0 * accepted / offered : 0.0);
        return 0;
    }
    for (int i = 0; i < n_gen; ++i) {
        const int a = E.greedy();
        gen.push_back(a);
        if (ff) {
            E.host_logits(lg);
            std::fwrite(lg.data(), 4, lg.size(), ff);
        }
        if (i + 1 == n_gen) break;
        const int32_t nx = i < (int) forced.size() ? forced[(size_t) i] : a;
        E.process(&nx, 1, [](int64_t) {});
    }
    if (ff) std::fclose(ff);
    std::printf("gen:");
    for (int t : gen) std::printf(" %d", t);
    std::printf("\n");
    std::fprintf(stderr, "slenderengine: prompt %zu tokens in %.1f ms (%.1f tok/s), %zu generated in %.1f ms (%.1f tok/s)\n",
                 prompt.size(), pp_ms, prompt.size() / (pp_ms / 1000.0), gen.size(), ms_since(t1),
                 gen.size() / (ms_since(t1) / 1000.0));
    return 0;
}
