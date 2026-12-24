// src/prefill/prefill.cpp - see include/slender/prefill/prefill.hpp.
#include "slender/kernels/fused_gr.hpp"
#include "slender/prefill/prefill.hpp"
#if defined(SLENDER_ENABLE_CUDA) && !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
#include "slender/prefill/moe_nvfp4_tc.hpp"
#endif
#include "slender/prefill/copy_events.hpp"
#include "slender/prefill/loan_rules.hpp"
#include "slender/prefill/pf_fused_override.hpp"
#include "slender/prefill/pf_wmma_policy.hpp"
#include "slender/platform/gpu_numa.hpp"
#if defined(SLENDER_HAVE_DFLASH2)
#include "slender/core/tap_plan.hpp"
#include "slender/kernels/dflash2.hpp"
#endif
#include "slender/prefill/warm_policy.hpp"
#include "slender/prefill/share_rules.hpp"
#include "slender/prefill/staged_fo_rule.hpp"
#include "slender/prefill/share_own_rule.hpp"
#include "slender/core/arch_defaults.hpp"
#include <atomic>
#if defined(__cpp_lib_atomic_wait)
#define SLENDER_ATOMIC_WAIT 1   // #1488: std::atomic::wait / notify_all are a GCC 11 library feature; GCC 10 spins instead
#endif
#include "mmq_resident_sort.hpp"
#include "wmma_gemm.h"
#include "slender/core/conversation_memory.hpp"
#include "slender/core/mtp.hpp"
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#elif defined(_MSC_VER) && defined(_M_ARM64)
#include <intrin.h>
#endif
#include "slender/core/pinned_ring.hpp"
#include "slender/core/progress.hpp"
#include "slender/core/on_device.hpp"
#include "slender/core/layer_split_p2p.hpp"
#include "slender/core/expert_cache.hpp"
#include "slender/core/dma_batch.hpp"
#include "slender/platform/aux_cpus.hpp"
#include "slender/platform/fork_defaults.hpp"
#include "slender/platform/memory.hpp"
#include "slender/platform/slender_env.hpp"

#include "slender/core/layout.hpp"
#include "slender/core/shared_kv_pool.hpp"
#include "slender/kernels/cpu/expert.hpp"
#include "slender/kernels/native_qsa.hpp"
#include "slender/kernels/cpu/native_expert.hpp"
#include "slender/kernels/cpu/pool.hpp"
#include "slender/kernels/native_qsa_indexer.hpp"
#include "slender/kernels/ngram.hpp"
#include "slender/kernels/ple.hpp"
#if !defined(SLENDER_GPU_METAL)
#include "slender/kernels/ple_p2p.hpp"
#endif
#include "slender/kernels/native_ple_postops.hpp"
#include "slender/kernels/iq_kernels.hpp"
#include "slender/kernels/exl3_kernels.hpp"
#include "slender/kernels/cpu/expert_layout.hpp"
#include "slender/kernels/cpu/hadamard.hpp"
#include "slender/kernels/qsa.hpp"
#include "slender/kernels/kv_stream.hpp"
#include "slender/kernels/cvec.hpp"
#include "slender/kernels/kv_q4.hpp"
#include "slender/kernels/kv_nvfp4.hpp"
#include "slender/core/layer.hpp"
#include "slender/core/native_dense.hpp"
#include "slender/core/native_head.hpp"
#include "slender/kernels/verify_kernels.hpp"
#include "slender/kernels/lora.hpp"
#include "slender/kernels/qsa_decode_attn.hpp"
#include "slender/kernels/qsa_pattn.hpp"
#include "slender/kernels/qsa_prompt_attn.hpp"
#include "slender/kernels/qsa_select.hpp"
#include "slender/prefill/gemm.hpp"
#if !defined(SLENDER_GPU_METAL)
#include "slender/kernels/q8_tc_gemm.hpp"
#endif
#include "slender/prefill/moe_fused.hpp"
#include "slender/prefill/moe_ws.hpp"
#include "slender/prefill/moe_fused_iq.hpp"
#include "slender/prefill/moe_mmq.hpp"
#include "slender/prefill/routed_stream.hpp"
#include "slender/core/peer_experts.hpp"
#include "slender/core/p2p.hpp"
#include "slender/core/expert_nibble.hpp"
#include "slender/core/sm120_series.hpp"

namespace {
// SLENDER_PLE_BATCH for the prompt path: the user's variable wins; unset, it is on except for an engine built with CUDA 12.8 on a compute capability 12.0 card
// (sm120_series.hpp ple_batch_default), which says so once.
bool ple_batch_enabled() {
#if defined(CUDART_VERSION) && !defined(SLENDER_USE_HIP) && !defined(__HIPCC__)
    constexpr int kRt = CUDART_VERSION;
    constexpr bool kHip = false;
#else
    constexpr int kRt = 0;
    constexpr bool kHip = true;
#endif
    static const char* env = std::getenv("SLENDER_PLE_BATCH");
    int dev = 0, major = 0, minor = 0;
    if (env == nullptr && !kHip) {
        if (cudaGetDevice(&dev) == cudaSuccess) {
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        }
        (void) cudaGetLastError();
    }
    const bool on = slender::ple_batch_resolve(env, kRt, kHip, major, minor);
    static std::atomic<bool> said{false};
    if (!on && env == nullptr && !said.exchange(true))
        std::fprintf(stderr, "slenderengine prefill: the batched PLE post-ops are off by default here: this engine was built with CUDA 12.8, whose build faults in the prompt path on a "
                             "compute capability 12.0 card (issues #220, #224). Use an engine built with CUDA 13.0 or newer; SLENDER_PLE_BATCH=1 turns it on anyway.\n");
    return on;
}
}  // namespace
#include "slender/core/defaults_026.hpp"
#include "slender/prefill/kernels.hpp"
#include "slender/prefill/kva.hpp"   // SLENDER_KVA: the optional approximate-prefill plan (research, off by default)

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <map>
#include <string>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <future>
#include <memory>
#include <optional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#ifndef SLENDER_PREFILL_MMQ
// A build without the llama.cpp sources (no SLENDER_NATIVE_EXPERTS): no MMQ, the FP16 expert path everywhere.
namespace slender::prefill::mmq {
bool built() { return false; }
bool supported(int) { return false; }
bool fits(int, int64_t) { return false; }
size_t matrix_bytes(int, int64_t, int64_t) { return 0; }
size_t q8_bytes(int64_t, int64_t) { return 0; }
void quantize(const float*, const int32_t*, void*, int, int64_t, int64_t, int64_t, void*, float*) {}
bool fp4_activations(int) { return false; }
void quantize_scatter(const float*, const int32_t*, const int32_t*, void*, int, int64_t, int64_t, int64_t, int, void*) {}
Context::Context() {}
Context::~Context() {}
void Context::run(const Product&, void*) {}
void gather_native(const void*, const void*, size_t, const void*, size_t, void*, void*, void*, const void*, void*, size_t) {}
bool gather_native_group(const GatherGroup&, size_t, size_t, size_t, size_t, void*, size_t, void*, size_t, void*, size_t,
                         void*, size_t) { return false; }
void gather_slender_q2(const uint8_t*, void*, void*, void*) {}
void swiglu(const float*, float*, int64_t, int64_t, bool, void*) {}
bool swiglu_quant_ok(int) { return false; }
void swiglu_quant(const float*, void*, int64_t, bool, void*) {}
void swiglu_quant(const float*, void*, int64_t, int64_t, bool, void*) {}
void swiglu_quant(const float*, void*, int, int64_t, int64_t, bool, void*) {}
void swiglu_scaled_quant(const float*, void*, int, int64_t, int64_t, const int32_t*, int, const float*, int64_t, void*) {}
void swiglu_scaled(const float*, float*, int64_t, int64_t, const int32_t*, int, const float*, int64_t, void*) {}
void down_row_scales(float*, const int32_t*, int, const float*, int64_t, void*) {}
void iota(int32_t*, int64_t, void*) {}
bool tab_built() { return false; }
bool tab_fits(int, int64_t) { return false; }
size_t overread_bytes(int, int64_t) { return 0; }
bool whole_tiles(int, int64_t, int) { return false; }
int direct_mode() { return 0; }
bool ptr_table_enabled() { return false; }
size_t direct_slot_guard() { return 0; }
void prep_group(const GuardTab&, size_t, void*, void*, size_t, void*) {}
}  // namespace slender::prefill::mmq
#endif
#ifndef SLENDER_PREFILL_FUSED
// #136: the fused int8 experts are CUDA-only (HIP and builds without MMQ keep the MMQ / FP16 paths)
namespace slender::prefill::fused {
bool built() { return false; }
bool gfx12_iq2s_default() { return false; }   // AMD-Q: a HIP build without the fused kernels (SLENDER_PREFILL_MMQ off) still links prefill.cpp's share-limit call
bool available() { return false; }
bool enabled() { return false; }
bool requested() { return false; }
size_t act_bytes(int64_t, int64_t) { return 0; }
size_t group_bytes(int64_t, int) { return 0; }
void quantize_act(const float*, int64_t, int64_t, void*, void*) {}
void group(const int32_t*, int64_t, int, int, void*, int32_t*, int32_t*, void*) {}
void group_bounds(const int32_t*, int, void*, void*) {}
void experts(const Batch&, int, int64_t, const void*, const void*, const int32_t*, void*, float*, void*) {}
bool native_supported(int, int, int, int) { return false; }
void quantize_act_native(const float*, int64_t, int64_t, void*, void*) {}
void scatter_row_weights(const int32_t*, const float*, float*, int64_t, void*) {}
void experts_native(const Batch&, const NativeGeom&, int, int64_t, const void*, const void*, const int32_t*, void*,
                    float*, void*) {}
bool native_wide() { return false; }
void experts_native(const WideBatch&, const NativeGeom&, int, int64_t, const void*, const void*, const int32_t*, void*,
                    float*, void*) {}
}  // namespace slender::prefill::fused
namespace slender::prefill::imma2 {
bool moe_enabled() { return false; }
bool moe_force_all() { return false; }
bool moe_supported(int, int, int, int) { return false; }
void quantize_act_f32(const float*, int64_t, int64_t, void*, void*) {}
void experts_native(const fused::Batch&, const fused::NativeGeom&, int, int64_t, const void*, const void*,
                    const int32_t*, void*, float*, void*, const void*) {}
void experts_native(const fused::WideBatch&, const fused::NativeGeom&, int, int64_t, const void*, const void*,
                    const int32_t*, void*, float*, void*, const void*) {}
}  // namespace slender::prefill::imma2
#endif
#ifndef SLENDER_PREFILL_WS
// the weight-stationary experts (moe_ws.hpp) are in the CUDA SLENDER_EXPERIMENTAL_SM60 build only
namespace slender::prefill::ws {
int mode() { return 0; }
bool supported(int, int) { return false; }
bool faster(int, double) { return false; }
size_t chunks(const int32_t*, size_t, const int32_t*, const int32_t*, Chunk*) { return 0; }
bool gate_up(const Layer&, void*) { return false; }
void down(const Layer&, void*) {}
}  // namespace slender::prefill::ws
#endif

#if defined(SLENDER_GPU_METAL)
// The Metal backend reads a prompt through its decode window (metal/src/engine/window.cpp): init keeps the chunk, run
// hands over, draft_kv declines (the MTP hook reads the window's rows itself).
namespace slender::metal_engine {
bool window_ensure(const slender::core::ModelGeometry& g, slender::core::SessionState& ss, int64_t max_cells, std::string& err);
bool prompt_taps(const std::vector<int>& layers, int64_t first_pos, const std::function<bool(const float*, int64_t, int64_t, std::string&)>& cb, std::string& err);   // dflash2.inc
bool prompt_run(const int64_t* tokens, int64_t n, int64_t pos0, const float* const* embd_rows,
                const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk, std::string& err);
}  // namespace slender::metal_engine
#endif

namespace {
// SLENDER_PLE_COMPACT (default 1, =0 disables): the prompt chunk's PLE rows go up raw and are dequantized on the device
// (IQ4_NL and Q8_0 tables held in memory); 0-ULP identical to host dequant, 3.8x-7x fewer bytes over PCIe.
bool ple_compact_on() {
    static const bool on = [] { const char* v = std::getenv("SLENDER_PLE_COMPACT"); return !(v != nullptr && v[0] == '0'); }();
    return on;
}
// Pillar F06: Unpin prefill helper threads (PLE gather, issuer, lm_issuer, stager, handoff, warmer) when
// `--aux-cpus` is off: threads spawned from the host thread inherit its single-core `--host-core first` pin
// (Core 0), trapping helpers on Core 0 and preempting CUDA dispatch threads.
// Excludes both the host CPU and its SMT sibling(s) so helpers never contend with Core 0.
inline void prepare_helper_thread() {
    if (slender::aux_cpus::enabled()) {
        slender::aux_cpus::pin_current_thread();
        return;
    }
    static const bool unpin_on = [] {
        const char* v = std::getenv("SLENDER_PREFILL_UNPIN_HELPERS");
        return !(v != nullptr && v[0] == '0');
    }();
    if (!unpin_on) return;
#if defined(__linux__)
    cpu_set_t cur;
    CPU_ZERO(&cur);
    if (sched_getaffinity(0, sizeof(cur), &cur) != 0) return;
    if (CPU_COUNT(&cur) > 1) return;
    int pinned_cpu = -1;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &cur)) { pinned_cpu = c; break; }
    }
    long n_cpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (n_cpus <= 1) return;
    if (n_cpus > CPU_SETSIZE) n_cpus = CPU_SETSIZE;
    cpu_set_t excluded;
    CPU_ZERO(&excluded);
    if (pinned_cpu >= 0) {
        CPU_SET(pinned_cpu, &excluded);
        char path[128];
        std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", pinned_cpu);
        if (std::FILE* f = std::fopen(path, "r")) {
            char buf[256] = {0};
            if (std::fgets(buf, sizeof buf, f) != nullptr) {
                const char* p = buf;
                while (*p != '\0') {
                    while (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r') ++p;
                    if (*p < '0' || *p > '9') break;
                    char* e1 = nullptr;
                    long lo = std::strtol(p, &e1, 10);
                    long hi = lo;
                    p = e1;
                    if (*p == '-') {
                        char* e2 = nullptr;
                        hi = std::strtol(p + 1, &e2, 10);
                        p = e2;
                    }
                    for (long c = lo; c <= hi; ++c) {
                        if (c >= 0 && c < (int) n_cpus) CPU_SET((int) c, &excluded);
                    }
                }
            }
            std::fclose(f);
        }
    }
    cpu_set_t wide;
    CPU_ZERO(&wide);
    int added = 0;
    for (int c = 0; c < (int) n_cpus; ++c) {
        if (CPU_ISSET(c, &excluded)) continue;
        CPU_SET(c, &wide);
        ++added;
    }
    if (added == 0) {
        for (int c = 0; c < (int) n_cpus; ++c) {
            if (c == pinned_cpu) continue;
            CPU_SET(c, &wide);
            ++added;
        }
    }
    if (added > 0) (void) sched_setaffinity(0, sizeof(wide), &wide);
#endif
}
inline void prepare_ple_thread() { prepare_helper_thread(); }
// SLENDER_QSA_DENSE_FAST (default 1, =0 disables): skip redundant indexer block-score launches when every query in a
// selection batch sits in the dense prefix (n_kv <= width, where qsa_block_topk ignores scores and emits 0..n_kv-1).
bool qsa_dense_fast_on() {
    static const bool on = [] { const char* v = std::getenv("SLENDER_QSA_DENSE_FAST"); return !(v != nullptr && v[0] == '0'); }();
    return on;
}
// SLENDER_HC_Q8_TC (default 1, =0 disables): when SLENDER_HC_Q8 is active without BF16 copies, run hc_down / hc_up
// directly on INT8 Tensor Cores (q8tc::gemm_q8_0) instead of dequantizing Q8_0 -> BF16 scratch 80-160x per chunk.
bool hc_q8_tc_on() {
    static const bool on = [] { const char* v = std::getenv("SLENDER_HC_Q8_TC"); return v == nullptr || v[0] == '\0' || std::atoi(v) != 0; }();
    return slender::prefill::pf_imma_2pass_force_all() || on;
}
// SLENDER_PLE_COPY_STREAM (default 1, =0 disables): PLE rows go up on a stream of their own beside layer 0
// instead of blocking the compute stream; 0-ULP identical bytes and kernels.
bool ple_copy_stream_on() {
    static const bool on = [] { const char* v = std::getenv("SLENDER_PLE_COPY_STREAM"); return !(v != nullptr && v[0] == '0'); }();
    return on;
}
// SLENDER_KV_HOST_DMA: on CUDA and HIP RDNA defaults ON (1) so streamed KV appends DMA from the staging pool to
// host RAM instead of slow kernel PCIe stores; on gfx906/Metal defaults OFF (0). "1..." forces on, "0..." forces off.
bool kv_host_dma_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("SLENDER_KV_HOST_DMA");
        if (e != nullptr && e[0] == '1') return true;
        if (e != nullptr && e[0] == '0') return false;
#if defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
        return false;
#else
        return true;
#endif
    }();
    return on;
}
// SLENDER_KV_UNSTAGE_ASYNC / SLENDER_KV_UNSTAGE_ASYNC (default 1 on Linux; on Windows WDDM default ON for
// T >= 8192 and OFF for smaller chunks to avoid WDDM 3-stream D2H/H2D serialization on 2K/4K prompts;
// =1 forces on, =0 forces off): run kv_unstage_to_host D2H copies on m.kv_copy overlapped with attention/MoE.
int kv_unstage_async_mode() {
    static const int mode = [] {
        const char* e = std::getenv("SLENDER_KV_UNSTAGE_ASYNC");
        if (e == nullptr || e[0] == '\0') e = std::getenv("SLENDER_KV_UNSTAGE_ASYNC");
        if (e != nullptr && e[0] != '\0') return std::atoi(e) != 0 ? 1 : 0;
        return -1;
    }();
    return mode;
}
bool kv_unstage_async_enabled(int64_t tokens) {
    const int mode = kv_unstage_async_mode();
    if (mode >= 0) return mode != 0;
#if defined(_WIN32)
    return tokens >= 8192;
#else
    (void) tokens;
    return true;
#endif
}
// Windows WDDM batches CUDA stream launches in a user-mode command buffer; a lightweight cudaStreamQuery()
// forces immediate submission so cross-stream events (m.copied / m.used / ev_ids) reach the other engine
// without waiting for the batch threshold (no-op on Linux, macOS, and HIP).
inline void wddm_flush_stream(cudaStream_t st) {
#if defined(_WIN32) && !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
    (void) cudaStreamQuery(st);
#else
    (void) st;
#endif
}
// SLENDER_DMA_WINDOW (default 48; 0 disables GPU-side pacing): maximum uncompleted expert H2D copies kept in flight
// on m.copy ahead of actual GPU DMA completion. Prevents issuer threads from flooding the CUDA/HIP driver GPFIFO
// command ring while the compute stream enqueues layers far ahead of GPU execution.
inline int dma_window_depth() {
    static const int w = [] {
        const char* v = std::getenv("SLENDER_DMA_WINDOW");
        if (v != nullptr && v[0] != '\0') return std::clamp(std::atoi(v), 0, 1024);
        return 48;
    }();
    return w;
}
// SLENDER_PF_DMA_BATCH (default 1 on Windows + CUDA 13+, 0 otherwise; falls back to SLENDER_DMA_BATCH when set):
// batches up to 16 consecutive pinned expert H2D copies in slender-issue / slender-lm into one cudaMemcpyBatchAsync
// submission via slender::core::copy_blobs(), cutting WDDM kernel-mode interrupts by up to 16x.
inline int pf_dma_batch_mode() {
    static const int mode = [] {
        const char* v = std::getenv("SLENDER_PF_DMA_BATCH");
        if (v == nullptr || v[0] == '\0') v = std::getenv("SLENDER_DMA_BATCH");
        if (v != nullptr && v[0] != '\0') return std::atoi(v);
#if defined(_WIN32) && !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && \
    defined(CUDART_VERSION) && CUDART_VERSION >= 13000
        return 1;
#else
        return 0;
#endif
    }();
    return mode;
}
inline void stager_cpu_pause() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(_MSC_VER) && defined(_M_ARM64)
    __yield();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}
// SLENDER_PF_PLE_ASYNC (default 1, =0 disables): double-buffered asynchronous PLE/Engram gather on a helper thread
// overlapping chunk i+1's host gather with chunk i's GPU layers (0-ULP identical rows).
bool ple_async_on() {
    static const bool on = [] { const char* v = std::getenv("SLENDER_PF_PLE_ASYNC"); return !(v != nullptr && v[0] == '0'); }();
    return on;
}
}  // namespace
namespace slender::prefill {
#if !defined(SLENDER_GPU_METAL)
bool gdn_conv_recurrence_fused_will_run(int64_t T, int64_t ld16, bool state_bf16);
bool gdn_conv_recurrence_fused_ex(float* history, const float* qkv, const float* conv_w, float* hbuf, float* state,
                                  const float* gate, const float* beta, const float* z, const float* gamma, float eps,
                                  float l2eps, float* y, uint16_t* y16, int64_t T, void* stream, int64_t ld16,
                                  bool state_bf16);
#endif
namespace {

using Clock = std::chrono::steady_clock;
constexpr float EPS = 1e-6f;
constexpr int64_t HC = 4, kMaxNE = 512;
int64_t N = 2560, D = N * HC, LR = 320, K = 10, NE = 512;
int64_t FF = 640, FF2 = 1280;
int64_t C = 10240, ZV = 6144, HV = 48, NH = 24, QDIM = 6144, QFDIM = 12288;
void pf_set_geom(const core::ModelGeometry& g, int64_t k) {
    N = g.n_embd;
    D = N * HC;
    LR = g.hc_lr;
    K = k > 0 ? k : g.n_expert_used;
    NE = g.n_expert;
    FF = g.n_ff;
    FF2 = 2 * g.n_ff;
    C = g.ssm_conv_channels;
    ZV = g.ssm_value_dim;
    HV = g.ssm_v_heads;
    NH = g.n_head;
    QDIM = g.n_head * g.head_dim;
    QFDIM = 2 * QDIM;
    set_prefill_geom((int) g.n_embd, (int) g.hc, (int) g.hc_lr, (int) g.ssm_k_heads, (int) g.ssm_v_heads,
                     (int) g.ssm_conv_channels, (int) g.n_ff, (int) g.n_head, (int) K);
}
// plan v0.3 P6: staging holds the largest blob of the pack (a native pack's blobs differ per layer)
inline int64_t MAXBLOB() { return (int64_t) slender::kernels::cpu::expert_layout().max_blob; }
constexpr int STAGE = 8;           // host->device expert staging ring (chunks below stream_all_min())
// The staged walk's ring when its MMQ groups take the staged experts too: two groups, so a slot is refilled only after
// the group that read it was gathered (the walk stages at most STAGE_GRP - MMQ_GROUP - 1 entries ahead)
constexpr int STAGE_GRP = 32;
constexpr int kSplitHelpRing = 48;  // layer split help: the helper stage's ring slots it streams through (at most)
// The staged walk's batched group entry (fz_staged): on by default in a CUDA build (unless SLENDER_PF_FUSED=0 or
// SLENDER_PF_STAGED_FUSED=0), opt-in (SLENDER_PF_FUSED=1) in a HIP build.
inline bool staged_group_entry_on() {
    static const bool on = [] {
        const char* sf = std::getenv("SLENDER_PF_STAGED_FUSED");
        if (sf != nullptr && sf[0] == '0') return false;
        const char* env = std::getenv("SLENDER_PF_FUSED");
#if defined(SLENDER_USE_HIP) || defined(__HIPCC__) || defined(SLENDER_HIP_GFX906)
        return env != nullptr && env[0] == '1';
#else
        return env == nullptr || env[0] != '0';
#endif
    }();
    return on && slender::prefill::pf_fused_override().load(std::memory_order_relaxed) != 0;
}
inline bool staged_group_gather() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_PREFILL_GROUP_GATHER");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}
// Fused-only layers below stream_all_min() also take fz_staged when staged_group_gather && staged_group_entry_on
// (SLENDER_PF_STAGED_FO=0 disables, =1 forces).
inline bool staged_fo_on() {
    static const char* const env = std::getenv("SLENDER_PF_STAGED_FO");
    return slender::prefill::staged_fo_decide(env, staged_group_gather() && staged_group_entry_on());
}
// Allow fused INT8-TC GPU MoE (fz_staged) to run simultaneously with the CPU ExpertPool hybrid share (rows_cpu > 0):
// default ON (SLENDER_PF_SHARE_OWN=0 restores the old MMQ-only rule when rows_cpu > 0).
inline bool share_keeps_own_kernels(int64_t rows_cpu) {
    static const char* const env = std::getenv("SLENDER_PF_SHARE_OWN");
    return slender::prefill::share_layer_keeps_own_kernels(/*default_on=*/true, env, rows_cpu);
}
// SLENDER_PREFILL_CPU_SHARE_AUTO (BW-H): link-aware limit and expert width (share_rules::link_rule).
inline int link_rule_env() {
    static const int env = [] {
        return slender::prefill::share_rules::env_state(std::getenv("SLENDER_PREFILL_CPU_SHARE_AUTO"));
    }();
    return env;
}
// SLENDER_PREFILL_STREAM_AHEAD=0 keeps the previous routed-only upload schedule (A/B).
inline bool stream_ahead_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_PREFILL_STREAM_AHEAD");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}
// Step 3: from this chunk size on, every non-resident expert of every layer streams in a fixed order through a
// ring_slots()-slot ring (nearly all 512 are routed at such a chunk), so the copy engine keeps working through the
// attention halves instead of waiting for each layer's routing.
// #828: SLENDER_TEST_PAGEABLE=1 makes every pinned host allocation with a pageable fallback in Prefill::init fail, so the
// fallbacks (what an LXC container's memlock limit forces) run on a PC that can pin - for ASan / MALLOC_CHECK_=3 runs.
inline bool force_pageable() {
    static const bool v = [] { const char* e = std::getenv("SLENDER_TEST_PAGEABLE"); return e != nullptr && e[0] == '1'; }();
    return v;
}
// #1057: the Stager threads do a brief pause/yield fast-path and then sleep (atomic wait, blocking-sync events)
// instead of burning 100% CPU across every stager thread on Windows 11 (which fought PleReader and CPU experts
// for cores).  Because the fast-path polls cudaEventQuery before blocking, already-finished DMAs return in ~50 ns
// with zero OS wakeup latency.  Same output either way.  SLENDER_STAGER_SLEEP=0 forces yield/backoff without blocking events.
inline bool stager_sleep() {
    static const bool v = [] {
        const char* e = std::getenv("SLENDER_STAGER_SLEEP");
        if (e != nullptr && e[0] != '\0') return e[0] != '0';
        return true;
    }();
    return v;
}
constexpr int RING_MAX = 1024;          // the arrays; the ring itself is ring_slots(), at most ring_cap()
// The chunk size from which every expert streams: 1024 since 0.1.30 (was 2048).  Measured on the 5070, Q2_0 / IQ2_XS,
// fixed cache: 1,500-token prompts 621 -> 785 / 612 -> 735 tok/s, 2,000 727 -> 934 / 712 -> 892, 4,000 (its last
// chunk) 779 -> 912 / 766 -> 844, the same output.  Below ~1,000 tokens the output changed on Q2_0 (a smaller chunk
// takes other kernels), so 1024 is the floor.  SLENDER_PREFILL_STREAM_MIN overrides (A/B).  With the CPU share armed
// (Prefill::arm_cpu_share) it is the share's own limit instead: the share applies to staged chunks only.
constexpr int64_t kStreamAllMinDefault = 1024;   // the default above (and the CPU share's default limit)
int64_t g_stream_min_share = 0;
inline int64_t stream_all_min() {
    static const int64_t env = [] { const char* e = std::getenv("SLENDER_PREFILL_STREAM_MIN"); return e ? (int64_t) std::atoll(e) : (int64_t) -1; }();
    if (env >= 0) return env;
    return g_stream_min_share > 0 ? g_stream_min_share : kStreamAllMinDefault;
}
// SLENDER_PREFILL_CPU_SHARE (opt-in; set_cpu_pool): a chunk below stream_all_min() hands the decode CPU pool - idle
// while a prompt is read - the non-resident experts few of its tokens route to, instead of streaming them over PCIe.
// `auto`: the share measured, each layer's CPU time per expert and the GPU's per streamed expert (CUDA events around
// its expert work, read after the next layer's routing sync - the host reaches the combine long before the GPU does)
// as running means, and the next layers hand the CPU g / (c + g) of them, where both sides end together - so a small
// CPU takes a small share - and only while the layers that share are measured cheaper than the ones that do not (the
// gate at cpu_maybe).  x: a fixed x.  Unset or 0: every expert on the GPU (the default).  RTX 5090 + 9950X3D,
// 600-token prompts: UD-Q4_K_XL 1,528-1,548 -> 1,296-1,369 ms (share 0.65), Q2_0 472-491 -> 445-448, IQ2_XS 507 -> 490
// (250 tokens 402 -> 368); IQ2_XS on 2 AVX2 workers 512 -> 487 (share 0.49).
// 0.1.41: ON BY DEFAULT where it was measured (CUDA builds, one GPU, no batch slots): SLENDER_PREFILL_CPU_SHARE unset
// behaves as `auto` with SLENDER_PREFILL_CPU_SHARE_MAX=1024 (chunks below 1024 tokens: -20..-35% at 512 and 1000 tokens
// on an RTX 3060, a Tesla P100 and an RTX 5070, 8/8 pairs each; mean KL against the share off about 0.004).
// SLENDER_PREFILL_CPU_SHARE=0 turns it off: the output is then the 0.1.40.3 bytes.  g_share_default is set by
// Prefill::arm_cpu_share(.., true) from the paths that qualify; the layer split and batch slots stay off, and HIP except a single gfx12 card (AMD-Q, arm_cpu_share).
bool g_share_default = false;
inline double cpu_share_explicit() {   // -2: the variable is not set; -1: measured
    static const double v = [] {
        const char* e = std::getenv("SLENDER_PREFILL_CPU_SHARE");
        if (e == nullptr) return -2.0;
        if (std::strcmp(e, "auto") == 0) return -1.0;
        return std::clamp(std::atof(e), 0.0, 1.0);
    }();
    return v;
}
inline double cpu_share_env() {   // -1: measured
    const double v = cpu_share_explicit();
    return v == -2.0 ? (g_share_default ? -1.0 : 0.0) : v;
}
inline bool cpu_share_on() { return cpu_share_env() != 0.0; }
// SLENDER_PREFILL_CPU_SHARE_NT (BW-3 / BW-4): max tokens of a chunk one expert may route and still go to the CPU share.
// Default 0 = link_rule's nt (32..64 when armed) or the pool's MAXT (8); clamped to 256. Keyed per device for mismatched multi-GPU.
inline int share_cur_dev() {
    int dev = 0;
#if !defined(SLENDER_GPU_METAL)
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        dev = 0;
    }
#endif
    return dev;
}
std::atomic<int> g_share_nt_arch[64]{};
inline int cpu_share_nt() {
    static const bool explicit_nt = std::getenv("SLENDER_PREFILL_CPU_SHARE_NT") != nullptr;
    static const int env_n = [] {
        const char* e = std::getenv("SLENDER_PREFILL_CPU_SHARE_NT");
        return e ? std::atoi(e) : 0;
    }();
    const int nt_dev = g_share_nt_arch[share_cur_dev()].load(std::memory_order_acquire);
    const int n = (!explicit_nt && nt_dev > 0 && g_share_default && cpu_share_explicit() == -2.0) ? nt_dev : env_n;
    const int maxt = (int) slender::kernels::cpu::MAXT;
    return n <= maxt ? maxt : (std::min)(n, 256);
}
constexpr int64_t kShareRowsMax = 16384;   // max CPU-shared rows per layer (16384 x 2560 floats = 160 MiB pinned)
// SLENDER_PREFILL_CPU_SHARE_MAX (default 3072, at least 1024): with the share on, chunks below it are staged after their
// routing - so they can hand the CPU its share - instead of streaming every expert the cards do not hold.  The share pays
// on chunks up to ~3K tokens, where few tokens route to many of the streamed experts; 1024 keeps the old limit.
std::atomic<int64_t> g_share_limit_arch[64]{};   // AMD-Q / BW-H: per-device default limit set by arm_cpu_share
inline int64_t cpu_share_max() {
    static const int64_t v = [] {
        const char* e = std::getenv("SLENDER_PREFILL_CPU_SHARE_MAX");
        return e ? (std::max)(kStreamAllMinDefault, (int64_t) std::atoll(e)) : (int64_t) 3072;
    }();
    static const bool explicit_max = std::getenv("SLENDER_PREFILL_CPU_SHARE_MAX") != nullptr;
    if (g_share_default && cpu_share_explicit() == -2.0 && !explicit_max) {   // the default-armed share: share_rules::default_share_limit (SLENDER_PREFILL_CPU_SHARE_MAX=1024 restores the old 1,024)
        const int64_t lim_dev = g_share_limit_arch[share_cur_dev()].load(std::memory_order_acquire);
        return lim_dev > 0 ? lim_dev : slender::prefill::share_rules::default_share_limit();
    }
    return v;
}
// On a layer split every stage may have the pool (set_cpu_pool), and the stages read different chunks at the same time:
// one stage at a time takes it for a chunk, the other reads its chunk with the GPU alone.
std::atomic<bool> g_cpu_pool_busy{false};
// SLENDER_PREFILL_CPU_SHARE_BATCH: a slot is decoding beside this read (Prefill::set_share_blocked): the pool is its windows'
std::atomic<bool> g_share_blocked{false};
double g_pinned_share = 1.0;
// The streamed ring: 384 slots when (nearly) every streamed expert is DMA'd from pinned RAM - measured on Q2_0,
// 8192-token chunks: 96 slots 1153 tok/s, 384 1294 (the next layer's experts arrive during its attention half) -
// and 96 when a large share goes through host copies (IQ3_S on 64 GB, a third unpinned: 96 slots 1216, 256 1070 -
// the host copies are the limit and the bigger ring only takes cache slots).  SLENDER_PREFILL_RING overrides.
//
// Those are slots on the pack they were measured on, and a slot is one WHOLE expert blob - a Q2_0 blob is
// 1,382,400 B, so 384 slots is 506 MiB.  On a pack with bigger blobs the same slot count is a different amount of
// memory: 1,912 MiB on Q8_0 (5,222,400 B), which is more than half of an 8 GB card's expert cache and what held
// that card at a 1,024-token chunk when its own buffers would have fitted 6,144.  Measured on the 4-way rig, one
// env var and nothing else: chunk 1,024 -> 6,144, prefill 87 -> 402 tok/s.  So the budget is kept in BYTES and the
// slot count is derived from the pack (`ring_budget_slots`); Q2_0 still resolves to exactly 1024 (fused) and 384,
// so the pack all of this was tuned on does not move.
int g_ring_override = 0;   // #340: set by a layer split (Prefill::set_ring_override); 0 = the rule below
// #583 (0.1.39b): the auto chunk scan's byte-budget ring (Prefill::set_ring_budget), for requests whose chunk is above
// g_ring_small_max - the chunk 0.1.39's rule would have picked.  A prompt that fits that chunk keeps 0.1.39's ring:
// on one chunk the smaller ring only slowed it (RTX 5070, 4K prompts: Coder -15%, IQ3_S -5%, IQ3_XXS -2%).
int g_ring_budget = 0;
int64_t g_ring_small_max = 0;
// #136: the fused experts (SLENDER_PF_FUSED=1) launch on a batch of a layer's streamed experts at once, so the ring
// should hold a whole layer's (~460 of 512 on Q2_0): with 384 slots a layer's last batch waits for slots its own
// first batch frees.  Measured on the 5070, Q2_0, the 4K / 32K code-agent prompts (one run each): fused at 384 slots
// +5% / +3% over MMQ, at 512 +19-22% / +11-12% (MMQ itself at 512: -2% / -1%).  P3: with the fused path's smaller
// buffers (moe_bufs) 1024 slots - two layers' experts - fit too; 2 pairs each, prompt tok/s at 512 / 1024 slots: 4K
// 1,512 / 1,605, 32K 2,485 / 2,660 (both chunk 8192), 128K with KV streaming 2,346 / 2,392 (the chunk falls from
// 8192 to 6144, but more experts stay resident).  A native pack likewise when the native kernels (moe_fused_iq.hpp)
// take any of its layers: IQ2_XS, 4K / 32K, their first version at 384 slots -3% / -6% against MMQ, at 512 +8% / 0%.
inline bool fused_nat_geom(int64_t n, int64_t ff) {
    return (n == 2560 && ff == 640) || (n == 2048 && ff == 512);
}
inline bool fused_nat_types_ok(int gu_type, int d_type, int n_embd, int n_ff) {
    if (slender::prefill::imma2::moe_enabled() && slender::prefill::imma2::moe_supported(gu_type, d_type, n_embd, n_ff))
        return true;
    return slender::prefill::fused::native_supported(gu_type, d_type, n_embd, n_ff);
}
inline bool layer_use_imma2(const slender::kernels::cpu::ExpertLayout& lay, int64_t l, int n_embd, int n_ff,
                            bool has_gu_lora) {
    if (!slender::prefill::imma2::moe_enabled() || !lay.native || l < 0 || (size_t) l >= lay.fmt.size()) return false;
    const int nt = lay.num_tiers(l);
    bool all_legacy = true;
    for (int ti = 0; ti < nt; ++ti) {
        const auto& f = lay.tier_format(l, ti);
        if (f.mixed_gu() || f.tail_off || !slender::prefill::imma2::moe_supported(f.gu_type, f.d_type, n_embd, n_ff))
            return false;
        if (!slender::prefill::fused::native_supported(f.gu_type, f.d_type, n_embd, n_ff)) all_legacy = false;
    }
    if (slender::prefill::imma2::moe_force_all() || has_gu_lora) return true;
    return !all_legacy;   // hybrid auto: engage 2-pass IMMA for all UD types legacy 1-pass doesn't cover
}
inline bool any_layer_uses_imma2() {
    if (!slender::prefill::imma2::moe_enabled()) return false;
    if (slender::prefill::imma2::moe_force_all()) return true;
    bool any_lora_gu = false;
#if defined(SLENDER_HAVE_LORA)
    if (const core::LoraSet* al = core::active_lora(); al != nullptr && al->has_any_moe_gu()) any_lora_gu = true;
#endif
    const slender::kernels::cpu::ExpertLayout& lay = slender::kernels::cpu::expert_layout();
    if (!lay.native || lay.fmt.empty()) return false;
    const int64_t n_embd = lay.fmt[0].n_embd > 0 ? lay.fmt[0].n_embd : N;
    const int64_t n_ff = lay.fmt[0].n_ff > 0 ? lay.fmt[0].n_ff : FF;
    for (int64_t l = 0; l < (int64_t) lay.fmt.size(); ++l) {
        const auto& f = lay.fmt[(size_t) l];
        const int fn = f.n_embd > 0 ? (int) f.n_embd : (int) n_embd;
        const int fff = f.n_ff > 0 ? (int) f.n_ff : (int) n_ff;
        if (layer_use_imma2(lay, l, fn, fff, any_lora_gu)) return true;
    }
    return false;
}
inline size_t fused_nat_act_bytes_for(bool use_imma2, int64_t rows, int64_t cols) {
    return use_imma2 ? slender::prefill::imma2::act_bytes(rows, cols)
                     : slender::prefill::fused::act_bytes(rows, cols);
}
inline size_t fused_nat_act_bytes(int64_t rows, int64_t cols) {
    return fused_nat_act_bytes_for(any_layer_uses_imma2(), rows, cols);
}
inline void fused_nat_quantize_act(bool use_imma2, const float* x, int64_t rows, int64_t cols, void* out, void* stream) {
    if (use_imma2)
        slender::prefill::imma2::quantize_act_f32(x, rows, cols, out, stream);
    else
        slender::prefill::fused::quantize_act_native(x, rows, cols, out, stream);
}
inline bool layer_fused_native_ok(const slender::kernels::cpu::ExpertLayout& lay, int64_t l, int n_embd, int n_ff) {
    if (!lay.native || l < 0 || (size_t) l >= lay.fmt.size()) return false;
    const int nt = lay.num_tiers(l);
    bool all_legacy = true, all_imma2 = slender::prefill::imma2::moe_enabled();
    for (int ti = 0; ti < nt; ++ti) {
        const auto& f = lay.tier_format(l, ti);
        if (f.mixed_gu() || f.tail_off) return false;
        if (!slender::prefill::fused::native_supported(f.gu_type, f.d_type, n_embd, n_ff)) all_legacy = false;
        if (!all_imma2 || !slender::prefill::imma2::moe_supported(f.gu_type, f.d_type, n_embd, n_ff)) all_imma2 = false;
    }
    return all_legacy || all_imma2;
}

inline bool layer_all_exl3(const slender::kernels::cpu::ExpertLayout& lay, int64_t l) {
    if (!lay.native || l < 0 || (size_t) l >= lay.fmt.size()) return false;
    const int nt = lay.num_tiers(l);
    for (int ti = 0; ti < nt; ++ti) {
        const auto& tf = lay.tier_format(l, ti);
        if (!slender::kernels::is_exl3_type(tf.gu_type) ||
            !slender::kernels::is_exl3_type(tf.eff_up_type()) ||
            !slender::kernels::is_exl3_type(tf.d_type))
            return false;
    }
    return true;
}

// True only when EVERY expert layer uses EXL3 and the fused EXL3 Tensor-Core prefill kernel is enabled and
// supported on the target device (false on HIP, pre-sm_80 CUDA, SLENDER_EXL3_FUSED_PF=0, LoRA MoE,
// or Hadamard-folded layers). Allows omitting legacy FP16 staging buffers (m.Xs, m.dq_gu, m.dq_d) and sizing
// m.GU tightly to the fused EXL3 tile tables.
// Note (MG16): EXL3 never uses legacy MMQ PeerPrefill, so peer_portable() must NOT disable fused EXL3
// (which broke --prefill-gpu / --peer-device on EXL3 packs).
inline bool all_exl3_fused(int device = -1) {
    if (slender::prefill::pf_fused_override().load(std::memory_order_relaxed) == 0) return false;
#if defined(SLENDER_HAVE_LORA)
    if (const core::LoraSet* al = core::active_lora(); al != nullptr && al->has_any_moe_gu()) return false;
#endif
    const slender::kernels::cpu::ExpertLayout& lay = slender::kernels::cpu::expert_layout();
    if (!lay.native || !lay.has_exl3 || lay.fmt.empty()) return false;
    if (NE <= 0 || NE > 1024) return false;
    const int64_t n_embd = lay.fmt[0].n_embd > 0 ? lay.fmt[0].n_embd : N;
    const int64_t n_ff = lay.fmt[0].n_ff > 0 ? lay.fmt[0].n_ff : FF;
    int prev_dev = -1;
    if (device >= 0) {
        int cur = -1;
        if (cudaGetDevice(&cur) == cudaSuccess && cur != device) {
            if (cudaSetDevice(device) == cudaSuccess) prev_dev = cur;
            else { (void) cudaGetLastError(); return false; }
        } else {
            (void) cudaGetLastError();
        }
    }
    bool ok = true;
    for (int64_t l = 0; l < (int64_t) lay.fmt.size(); ++l) {
        const auto& f = lay.fmt[(size_t) l];
        const int64_t fn = f.n_embd > 0 ? f.n_embd : n_embd;
        const int64_t fff = f.n_ff > 0 ? f.n_ff : n_ff;
        if (f.had_gu || f.had_d || !layer_all_exl3(lay, l) ||
            !slender::kernels::exl3_prefill_fused_enabled(fn, fff)) {
            ok = false;
            break;
        }
    }
    if (prev_dev >= 0) (void) cudaSetDevice(prev_dev);
    return ok;
}

static std::atomic<bool> g_p2p_peer_hint{false};

inline bool fused_ring() {
    if (slender::prefill::pf_fused_override().load(std::memory_order_relaxed) == 0) return false;   // the small-card prompt path decided on MMQ's layout
    if (all_exl3_fused()) return true;
    if (core::peer_portable() && !g_p2p_peer_hint.load(std::memory_order_relaxed)) return false;   // multi-GPU: legacy non-P2P --peer-device keeps MMQ buffer sizes
    const slender::kernels::cpu::ExpertLayout& lay = slender::kernels::cpu::expert_layout();
    const int64_t n_embd = (lay.native && !lay.fmt.empty() && lay.fmt[0].n_embd > 0) ? lay.fmt[0].n_embd : N;
    const int64_t n_ff = (lay.native && !lay.fmt.empty() && lay.fmt[0].n_ff > 0) ? lay.fmt[0].n_ff : FF;
    // the Q2_0 pack (moe_fused.cu): only (2560, 640).  A native pack (moe_fused_iq.cu): (2560, 640) or (2048, 512).
    if (!lay.native) return n_embd == 2560 && n_ff == 640 && fused::enabled();
    if (!fused_nat_geom(n_embd, n_ff)) return false;
    // EVERY layer: fused_layout() shrinks the MoE buffers to the fused path's needs, so a layer the native kernels do
    // not cover (Unsloth UD-IQ4_XS's Q8_0 down projections) would run MMQ in them at the full chunk and overflow them
    // (garbage, an illegal memory access or a hung prompt on gfx1151).  A pack with such a layer keeps MMQ's buffers;
    // its covered layers still take the fused kernels.
    // PER DEVICE: native_supported() asks the CURRENT device (the SM count and compute capability of moe_fused_iq.cu's
    // dev_info()), so on a layer split over unlike cards the answer differs by stage: an 84-SM 5080 takes the fused
    // kernels at 12.0, a 70-SM 5070 Ti beside it does not.  Cached as one global bool, the answer came from whichever
    // card happened to be current at the first call: on a split whose first stage was the 5080 the MoE buffers were
    // shrunk for every stage, and each 5070 Ti stage then failed every chunk >= stream_all_min() with "Prefill: the
    // fused layout's MoE buffers are too small for layer 25's expert path at a chunk of 8192 tokens" (measured
    // 2026-10-26, 2x 5080 + 2x 5070 Ti, --layer-split 12,25,37 - layer 25 opens the first 5070 Ti stage).  Atomic
    // because the batch-slot threads read this too; a lost race recomputes the same per-device answer.
    static std::atomic<int8_t> per_dev[32];   // 0 unknown, 1 every layer covered on this device, 2 not
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) { (void) cudaGetLastError(); dev = 0; }
    const int8_t known = per_dev[dev].load(std::memory_order_relaxed);
    if (known != 0) return known == 1;
    bool all = !lay.fmt.empty();
    for (int64_t l = 0; l < (int64_t) lay.fmt.size(); ++l) {
        const auto& f = lay.fmt[(size_t) l];
        const int fn = f.n_embd > 0 ? (int) f.n_embd : (int) n_embd;
        const int fff = f.n_ff > 0 ? (int) f.n_ff : (int) n_ff;
        if (!layer_fused_native_ok(lay, l, fn, fff)) { all = false; break; }
    }
    per_dev[dev].store(all ? 1 : 2, std::memory_order_relaxed);
    return all;
}
// the largest ring: 512 slots; 1024 with the Q2_0 pack's fused experts (P3's smaller buffers, measured there) - the
// native packs' fused layers were measured at 512
inline int ring_cap() { return fused_ring() && !slender::kernels::cpu::expert_layout().native ? RING_MAX : 512; }
// The ring's budget in bytes: the measured slot counts above, at the blob size they were measured with.  It is
// bytes and not slots because a slot is one whole blob and the blob is the pack's - see the note above.
inline constexpr uint64_t Q2_0_BLOB = 1382400ull;   // the blob of the pack the ring was tuned on
inline uint64_t ring_bytes() {
    const uint64_t slots = fused_ring() ? 1024ull : 384ull;   // #136: a fused ring holds two layers' experts
    return (g_pinned_share >= 0.9 ? slots : slots / 4) * Q2_0_BLOB;
}
// ...and what that buys on THIS pack, never past ring_cap(): the slot count `init` lays out, and what the auto
// chunk scan treats as a full ring.  A pack whose blobs are larger than Q2_0's gets fewer slots for the same
// bytes, which is the point - the ring competes with the expert cache for the same VRAM.
// 0.1.39b: on by default (#583); SLENDER_RING_BYTES=0 restores 0.1.39's ring, loan and auto chunk list.  It moves the
// prompt path's loan on a native pack (fewer ring slots, the rest kept as cache slots, a larger auto chunk), so a long
// prompt's experts are read through a different mix of resident and streamed groups and its bits differ from 0.1.39's
// (RTX 5070, IQ3_XXS, 32K prompt: +14% to +26%; teacher-forced against the FP16 prompt path in the same band).
// #1454: `bo` shares `emb`'s storage (carve), which frees T * N floats per chunk.  The planner keeps counting them by
// default, so the auto chunk and the borrowed cache slots (and with them the prompt path's bits) are exactly 0.1.40.3's;
// SLENDER_EMB_REUSE_ACCOUNT=1 lets it use the saved bytes: a larger chunk or more borrowed slots where VRAM is the limit
// (RTX 3060, IQ3_XXS: chunk 6400 -> 6656, prompt +3.9%), with other rounding in the prompt path.
inline bool emb_reuse_account() {
    static const bool on = [] { const char* v = std::getenv("SLENDER_EMB_REUSE_ACCOUNT"); return v == nullptr || std::atoi(v) != 0; }();
    return on;
}
inline bool mmq_swiglu_quant_enabled() {
    static const bool on = [] {
        const char* vf = std::getenv("SLENDER_MMQ_FUSED_SWIGLU");
        if (vf != nullptr && vf[0] != '\0' && std::atoi(vf) == 0) return false;
        const char* v = std::getenv("SLENDER_MMQ_NO_SWIGLU_QUANT");
        return v == nullptr || std::atoi(v) == 0;
    }();
    return on;
}
inline bool ring_bytes_on() {
    static const bool on = [] { const char* v = std::getenv("SLENDER_RING_BYTES"); return v == nullptr || v[0] != '0'; }();
    return on;
}
// Default ring depth for fused_ring(): 96 slots (3 stages x 32 streamed experts/batch gives full PCIe overlap
// while freeing ~850-1,024 MiB / +416 resident VRAM slots vs 512). SLENDER_PREFILL_RING still overrides up to ring_cap().
inline constexpr int kFusedDefaultRing = 96;
#if defined(SLENDER_USE_HIP)
inline bool hip_is_gfx12() {
    static const bool g12 = slender::kernels::qsa_prompt_attn_matrix_cores_gfx12();
    return g12;
}
#endif
inline int64_t default_ring_slots() {
    int64_t r = fused_ring() ? (int64_t) kFusedDefaultRing
                             : (g_pinned_share >= 0.9 ? (int64_t) 384 : (int64_t) 96);
    r = (std::min)(r, (int64_t) ring_cap());
    if (!fused_ring() && NE > 0) r = (std::min)(r, (std::max)(int64_t{64}, NE / 2 + 32));
#if defined(SLENDER_USE_HIP)
    // Cap non-gfx12 HIP streaming ring (e.g., 8 GB RX 6600M gfx1030) to 64 slots to preserve VRAM for chunk & LM buffers.
    if (!hip_is_gfx12()) r = (std::min)(r, int64_t{64});
#endif
    return r;
}
inline int ring_budget_slots() {
    const int64_t per = MAXBLOB();
    const int64_t n = per > 0 ? (int64_t) (ring_bytes() / (uint64_t) per) : 0;
    int cap = fused_ring() ? (std::min)(ring_cap(), kFusedDefaultRing) : ring_cap();
#if defined(SLENDER_USE_HIP)
    if (!hip_is_gfx12()) cap = (std::min)(cap, 64);
#endif
    return (int) (n <= 0 ? 0 : (n > cap ? cap : n));
}
inline int ring_slots(size_t T) {
    const char* v = std::getenv("SLENDER_PREFILL_RING");
#if defined(SLENDER_USE_HIP)
    // S6: with the matrix-core attention (the gfx12 default since 148-amd; SLENDER_HIP_WMMA=1 or auto elsewhere / forced, on a card that
    // has it) a 96-slot ring: measured with it, 9070 XT 4K prompts 718 -> 1,211 tok/s (16K 1,949 -> 2,032), R9700 4K 2,426 -> 2,483 (16K the same)
    static const bool wmma = slender::kernels::qsa_prompt_attn_matrix_cores_requested();
    if (!v && g_ring_override <= 0 && wmma) {
        if ((int64_t) T < stream_all_min()) return STAGE;
        // R9700 (gfx1201) 11-03, IQ3_S fused kernels and UD-Q4_K_XL MMQ: a layer's streamed experts want a deeper ring than 96 at chunks
        // up to 8K tokens (ring 256 / 192 / 96, 3 rounds x 2 reps interleaved, prompt tok/s: 4K +12.5% / +11.8% / base, 8K +2.4% / +4.4% /
        // base; UD-Q4 ring 192: 4K +6.9%, 8K +9.5%, 20K +4.0%), while at 16K chunks the extra loan only costs (32K prompt: 256 -0.4%,
        // 192 -1.3%).  The ring is staging depth only; capped at ~800 MiB of blobs (UD-Q4's 3.99 MB blobs: 200 slots).
        // SLENDER_PREFILL_RING=96 restores the old value; so does SLENDER_GFX12_RING=0.
        // gfx12 only: the ring was measured on an R9700.  Non-gfx12 HIP cards cap to 64 slots to conserve VRAM.
        static const bool deeper = [] {
            const char* e = std::getenv("SLENDER_GFX12_RING");
            return !(e != nullptr && e[0] == '0') && slender::kernels::qsa_prompt_attn_matrix_cores_gfx12();
        }();
        if (!hip_is_gfx12()) return 64;
        if (!deeper || (int64_t) T >= 12288) return 96;
        const int64_t per = MAXBLOB();
        const int cap = per > 0 ? (int) std::max<int64_t>(96, (int64_t) (800u << 20) / per) : 96;
        return std::min(cap, (int64_t) T <= 6144 ? 256 : 192);
    }
#endif
    // the byte budget as this pack's slots: 1024 fused / 384 not on Q2_0, fewer on a pack with bigger blobs.  The
    // unpinned arm stays a slot count (96): it was measured where the host copies are the limit, and there the ring
    // is not what is competing for VRAM.
    // 0.1.39's ring (1024 fused / 384 pinned, 96 when a large share goes through host copies), and the #583 byte
    // budget the auto scan chose for chunks past the size 0.1.39's rule would have picked (set_ring_budget)
    const int pinned_ring = (int) default_ring_slots();
    const bool budget = ring_bytes_on() && g_ring_budget > 0 && (int64_t) T > g_ring_small_max;
    const int r = v ? std::atoi(v) : g_ring_override > 0 ? g_ring_override : budget ? g_ring_budget : pinned_ring;
    if (v && r == STAGE) return STAGE; // Explicit opt-in to routed-only staging, including large chunks.
    const int big = r < 16 ? 16 : r > ring_cap() ? ring_cap() : r;
    return (int64_t) T >= stream_all_min() ? big : STAGE;
}
// The staging buffers a layout holds: the ring, and at least STAGE_GRP for the staged walk's grouped gather.  Counted
// and taken through this one place, so the bytes the prompt path borrows cover every buffer it writes.
inline int stage_slots(size_t T) { return std::max(ring_slots(T), STAGE_GRP); }
constexpr int DQ = 2;              // dequantized-expert ring (FP16 gate/up + down)
// The BF16-weight projections (hyper-connection, SSM alpha/beta, indexer, router, shared gate, PLE key/value) take
// BF16 activations here and FP32 ones in decode. SLENDER_PREFILL_BF16X2=1 adds each activation's BF16 remainder as a
// second GEMM (Y = W.hi + W.lo, ~16 mantissa bits): a router that picks its top 10 from the same x decode would.
// 2 = all but the hyper-connection's; 1 = the hyper-connection's too (its activations are 10240 wide and its up
// projection writes as much: slower); 0 (the default: opt-in, it changes the prompt path's numbers) = off.
// `f16_io`: the stage's FP16 prompt path (Prefill::init decides it once per stage, on the stage's own device): FP16
// activations carry 11 mantissa bits, so the BF16 low part does not apply there.
inline int bf16x2_mode(bool f16_io) {
    static const int v = [] {
        const char* e = std::getenv("SLENDER_PREFILL_BF16X2");
        return e != nullptr ? std::atoi(e) : 0;
    }();
    return f16_io ? 0 : v;
}
inline bool bf16x2(bool f16_io) { return bf16x2_mode(f16_io) != 0; }
// SLENDER_HANDOFF_PIPE=P (opt-in, 2..16; unset/0/1 = the one copy): a layer split hands a chunk's rows on in P row pieces.
// The stage records an event when its chunk's work is done and one after each piece's copy into the pinned hand-off
// buffer, waits on the host only for the first (what on_stage_chunk's checkpoint parts and the error check need), and
// starts the next stage at once: that stage's upload of piece i waits on piece i's event on the GPU, so its uploads
// overlap the remaining downloads (separate PCIe links; the 3090s here have no P2P) and the thread start is hidden
// behind them.  The same bytes land in the same rows before the next stage's first kernel: exact.  No device memory;
// the events and the existing two pinned buffers per stage only.
static constexpr int kHandPiecesMax = 16;
static int handoff_pipe_pieces() {
    static const int v = [] {
        const char* e = std::getenv("SLENDER_HANDOFF_PIPE");
        const int p = e ? std::atoi(e) : 0;
        return p >= 2 ? std::min(p, kHandPiecesMax) : 0;
    }();
    return v;
}
// rows [r0, r0 + nr) of piece i of a T-row chunk in P pieces (the same split on both sides of a hand-off)
static void handoff_piece(int64_t T, int P, int i, int64_t& r0, int64_t& nr) {
    const int64_t per = (T + P - 1) / P;
    r0 = std::min<int64_t>(T, (int64_t) i * per);
    nr = std::min<int64_t>(T, r0 + per) - r0;
}
// SLENDER_HANDOFF_PIPE: the next stage's chunks run on one thread of the stage's own, started once and pinned once
// (std::async started a thread per chunk: ~1 ms from the hand-off to the next stage's first call, measured with nsys).
// The futures are the same (run_impl's result, or what it threw), so the chain's waits do not change.
// (SLENDER_HANDOFF_PIPE_WORKER=0: a thread per chunk again, for an A/B of the two halves.)
static bool handoff_worker_enabled() {
    static const bool v = [] { const char* e = std::getenv("SLENDER_HANDOFF_PIPE_WORKER"); return !e || std::atoi(e) != 0; }();
    return v;
}
static bool handoff_pipe_worker() {
    return handoff_pipe_pieces() > 0 && handoff_worker_enabled();
}
static bool p2p_prefill_disabled() {
    static const bool v = [] { const char* e = std::getenv("SLENDER_NO_P2P_PREFILL"); return e != nullptr && std::atoi(e) != 0; }();
    return v || !slender::core::layer_split_p2p::enabled_by_env();
}
struct HandWorker {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::packaged_task<bool()>> jobs;
    bool stop = false;
    std::thread th;
    HandWorker() {
        th = std::thread([this] {
            slender::platform::name_this_thread("slender-hand");
            prepare_helper_thread();
            for (;;) {
                std::packaged_task<bool()> job;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [this] { return stop || !jobs.empty(); });
                    if (jobs.empty()) return;   // stopped, and every job taken has run (no broken promise)
                    job = std::move(jobs.front());
                    jobs.pop_front();
                }
                job();
            }
        });
    }
    std::future<bool> submit(std::packaged_task<bool()> job) {
        std::future<bool> f = job.get_future();
        {
            std::lock_guard<std::mutex> lk(mu);
            jobs.push_back(std::move(job));
        }
        cv.notify_one();
        return f;
    }
    ~HandWorker() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_one();
        if (th.joinable()) th.join();
    }
};

// S23 (opt-in SLENDER_HC_UPMIX=1): the hyper-connection read's up projection and gr_mix_r as one kernel (gr_upmix: gfx11,
// and CUDA sm_80+ on chunks of 33+ tokens - there, with CUDA 13.3 on an RTX 5090, cuBLAS's up GEMM sums K in the fused
// kernel's order and the read is the default pair's bits: gr_upmix_parity, SLENDER_HC_UPMIX_CHECK);
// SLENDER_HC_UPMIX_CHECK=N also runs the default pair on the first N reads and reports the difference of `mixed`
// Test build only, uncommitted: SLENDER_ROUTE_DUMP=<path> writes each prompt-path router call, on both prompt paths:
// {layer, T, N, NE, K, full} int32, p0 int64, T*K ids, T*K weights, and for layers below SLENDER_ROUTE_DUMP_FULL
// (default 12) the T*N router input and the T*NE router scores.  It reads only; the sync doesn't change any value.
static void route_dump_tap(int64_t l, int64_t p0, int64_t T, int64_t n, int64_t ne, int64_t k, const float* mixed, const float* logits,
                           const int32_t* ids, const float* w, cudaStream_t s) {
    static std::FILE* f = [] { const char* e = std::getenv("SLENDER_ROUTE_DUMP"); return e ? std::fopen(e, "wb") : nullptr; }();
    if (f == nullptr) return;
    static const int64_t full_below = [] { const char* e = std::getenv("SLENDER_ROUTE_DUMP_FULL"); return e ? (int64_t) std::atoll(e) : (int64_t) 12; }();
    cudaStreamSynchronize(s);
    const bool full = l < full_below;
    const int32_t h[6] = {(int32_t) l, (int32_t) T, (int32_t) n, (int32_t) ne, (int32_t) k, full ? 1 : 0};
    std::fwrite(h, 4, 6, f);
    std::fwrite(&p0, 8, 1, f);
    std::vector<int32_t> hi((size_t) (T * k));
    std::vector<float> hw((size_t) (T * k));
    cudaMemcpy(hi.data(), ids, hi.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hw.data(), w, hw.size() * 4, cudaMemcpyDeviceToHost);
    std::fwrite(hi.data(), 4, hi.size(), f);
    std::fwrite(hw.data(), 4, hw.size(), f);
    if (full) {
        std::vector<float> a((size_t) (T * n)), b((size_t) (T * ne));
        cudaMemcpy(a.data(), mixed, a.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), logits, b.size() * 4, cudaMemcpyDeviceToHost);
        std::fwrite(a.data(), 4, a.size(), f);
        std::fwrite(b.data(), 4, b.size(), f);
    }
    std::fflush(f);
}
static int64_t pf_switch_min_t() {   // S23: SLENDER_PF_SWITCH_MIN_T=N - the rounding-level prompt switches only on chunks of
    // N or more tokens (shorter prompts keep the default numerics, and their outputs; the switches pay on long ones)
    static const int64_t v = [] { const char* e = std::getenv("SLENDER_PF_SWITCH_MIN_T"); return e ? (int64_t) std::atoll(e) : (int64_t) 0; }();
    return v;
}
// SLENDER_PF_SG_DOT (CUDA default ON = 1, =0 opts out): vectorized BF16 dot-product kernel for shared-expert scalar gate m.sg.
inline bool pf_sg_dot() {
#if !defined(__HIPCC__) && !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    static const bool on = [] {
        const char* e = std::getenv("SLENDER_PF_SG_DOT");
        return e == nullptr || e[0] == '\0' || e[0] != '0';
    }();
    return on;
#else
    return false;
#endif
}
// SLENDER_PF_FUSE_INJECT (CUDA default ON = 1, =0 opts out, =2 live parity check vs bf16_proj): fuse next half's HC inject
// dot product (xn16 @ wi^T) into gr_write_norm_rs_tok_kernel, skipping the separate bf16_proj GEMM over xn16.
inline int pf_fuse_inject_mode() {
#if !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    static const int mode = [] {
        const char* e = std::getenv("SLENDER_PF_FUSE_INJECT");
        if (e == nullptr || e[0] == '\0') return 1;
        if (e[0] == '0') return 0;
        return e[0] == '2' ? 2 : 1;
    }();
    return mode;
#else
    return 0;
#endif
}
inline bool hc_upmix() {
#if (defined(__HIPCC__) || defined(SLENDER_USE_HIP)) && !defined(SLENDER_HIP_GFX906)
    static const bool v = [] {
        const char* e = std::getenv("SLENDER_HC_UPMIX");
        if (e != nullptr && e[0] != '\0') return e[0] != '0';
        return true;   // Pillar A11: default ON on HIP Wave32 RDNA2/3/4 (kernels self-gate on supported arch)
    }();
    return v;
#else
    static const bool v = [] { const char* e = std::getenv("SLENDER_HC_UPMIX"); return e != nullptr && e[0] == '1'; }();
    return v;
#endif
}
// CUDA: the fused read from 2+ tokens (small-M kernel covers T=2..32; main kernel covers 33+)
inline int64_t hc_upmix_min_t() {
#if defined(__HIPCC__)
    return 0;
#else
    return 2;
#endif
}
inline bool bf16x2_hc(bool f16_io) { return bf16x2_mode(f16_io) == 1; }
// S23 (opt-in SLENDER_CVEC_FUSE=1): a steered layer's FFN write + control vector + the next half's norm in one pass
// over R (gr_write_cvec_norm_rs; bitwise the gr_write + cvec_apply + gr_norm_rs it replaces)
// S23 (opt-in SLENDER_PF_HCDOWN=1, on chunks of SLENDER_PF_SWITCH_MIN_T+ tokens): the hyper-connection read's down and
// inject projections as one WMMA GEMM over xn16 (slender_pf_hcdown_bf16), xn16 written with token stride
// 10240 + 64.  Rounding-level (another k order than hipBLASLt): quality-gated.
inline bool pf_hcdown() {
    static const bool v = [] { const char* e = std::getenv("SLENDER_PF_HCDOWN"); return e && e[0] == '1'; }();
    return v;
}
constexpr int64_t XN_PAD = 64;
// S (opt-in SLENDER_HCD_EXACT=1, on chunks of SLENDER_PF_SWITCH_MIN_T+ tokens): the HC down projection by a WMMA kernel with
// hipBLASLt's own k order (bitwise: slender_pf_hcdown_exact_bf16), xn16 written with token stride 10240 + 64 (the inject
// projection stays on hipBLASLt, reading that stride)
inline bool hcd_exact() {
    static const bool v = [] { const char* e = std::getenv("SLENDER_HCD_EXACT"); return e && e[0] == '1'; }();
    return v;
}
inline bool hc_pad() { return pf_hcdown() || hcd_exact(); }
// SLENDER_QSA_FUSE_NR (default on, =0 runs rms_rows + rope [+ split_q] as separate kernels): the QSA layer's K, query and
// indexer-query norm + rotary in one pass each (slender::prefill::rms_rope_rows; the same bits as the chain it replaces).
// SLENDER_QSA_FUSE_GATE (default on, =0 keeps the separate gate_attn pass): the attention output gate sigmoid(gate) * O in the
// epilogue of the matrix-core prompt attention (qsa_prompt_attn_batch_gated; the same bits as gate_attn).  Only where that
// kernel runs and the output is not rotated back (kv_rot / hybrid K8V4 rotate it before the gate).
inline bool qsa_fuse_gate() {
    static const bool v = [] { const char* e = std::getenv("SLENDER_QSA_FUSE_GATE"); return !(e != nullptr && e[0] == '0'); }();
    return v;
}
inline bool qsa_fuse_nr() {
    static const bool v = [] { const char* e = std::getenv("SLENDER_QSA_FUSE_NR"); return !(e != nullptr && e[0] == '0'); }();
    return v;
}
// SLENDER_PF_QSA_FUSE_NR (default 1, =0 falls back to 3x rms_rope_rows): fuses QSA split_q + RMSNorm + partial RoPE
// for Q, K, and Indexer Q into a single kernel launch (qsa_norm_rope_prefill, bit-identical to rms_rope_rows).
inline bool pf_qsa_fuse_nr() {
    static const bool v = [] { const char* e = std::getenv("SLENDER_PF_QSA_FUSE_NR"); return !(e != nullptr && e[0] == '0'); }();
    return v;
}
inline bool cvec_fuse() {
    static const bool v = [] { const char* e = std::getenv("SLENDER_CVEC_FUSE"); return e && e[0] == '1'; }();
    return v;
}
// S23 (opt-in SLENDER_PF_PAD=1 with SLENDER_PF_GEMM=1): the FP16 activations of the two K 6144 projections (ssm_out's
// y_h, attn_output's attn_h) with row stride 6144 + 64, so the GEMM's rows do not camp on the memory channels (the
// 4 KB-multiple stride; Gemm::native pads the weight the same way).  Same bits.
inline bool pf_pad() {
    static const bool v = [] {
        const char* p = std::getenv("SLENDER_PF_PAD"); const char* g = std::getenv("SLENDER_PF_GEMM");
        if (!(p && p[0] == '1' && g && g[0] == '1')) return false;
        // The padded stride pays only for slender_pf_gemm_f16_ld, which is built for the gfx11 matrix cores.  On another
        // card nothing takes a padded X (it used to end the engine: "a padded X ... needs SLENDER_PF_PAD's path", #1237):
        // do not pad, and say so once.
        if (!slender_pf_padded_gemm_available()) {
            std::fprintf(stderr, "prefill gemm: SLENDER_PF_PAD needs the padded gfx11 product, which this card does not run; "
                                 "not padding\n");
            return false;
        }
        return true;
    }();
    return v;
}
constexpr int64_t ZV_PAD = 64;

// F-1: SLENDER_GR_UNFUSED=1 keeps the FP32 copy of the normalized rows (gr_norm + gr_mix), the A/B arm
inline bool gr_unfused() {
    static const bool v = [] { const char* e = std::getenv("SLENDER_GR_UNFUSED"); return e && e[0] == '1'; }();
    return v;
}

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// Either cudaMalloc (owned, freed with the object) or a bump allocation from a borrowed region; with no base and
// no region it only counts, which is how `bytes_needed` sizes the region.
struct Alloc {
    uint8_t* base = nullptr;
    uint64_t cap = 0, used = 0;
    uint64_t failed_bytes = 0;          ///< the take that could not be allocated; the failure message names it
    uint64_t granule = 0;               ///< count_only: each take rounds up to this (cudaMalloc's 2 MiB pages: owned buffers)
    bool count_only = false;
    bool spill = false, spilled = false;
    std::vector<void*>* owned = nullptr;
    // SLENDER_DF2_ROOM_CHUNK / _HEAD: regions a take continues in when `base` cannot hold it (lenders' bytes, for one prompt), first fit
    static constexpr int kRooms = 4;
    uint8_t* rbase[kRooms] = {};
    uint64_t rcap[kRooms] = {}, rused[kRooms] = {};
    template <typename T> T* take(size_t n, bool& ok) {
        uint64_t bytes = ((uint64_t) n * sizeof(T) + 256 + 255) & ~255ull;
        if (count_only) {
            if (granule > 0) bytes = (bytes + granule - 1) / granule * granule;
            used += bytes;
            return nullptr;
        }
        if (base != nullptr && !spilled && used + bytes <= cap) {
            T* p = (T*) (base + used);
            used += bytes;
            return p;
        }
        for (int r = 0; r < kRooms; ++r)
            if (rbase[r] != nullptr && rused[r] + bytes <= rcap[r]) {
                T* p = (T*) (rbase[r] + rused[r]);
                rused[r] += bytes;
                return p;
            }
        if (base != nullptr && !spill) { ok = false; failed_bytes = bytes; return nullptr; }
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) { ok = false; failed_bytes = bytes; return nullptr; }
        spilled = true;
        owned->push_back(p);
        used += bytes;
        return (T*) p;
    }
};

}  // namespace

// Step 4 of the prompt-speed plan: the experts the arena could not pin (a third of the streamed ones on IQ3_S) are
// copied into pinned buffers by these threads, ahead of the launches.  Copied in line by the launching thread they
// left the GPU without queued work while each ~2 MB memcpy ran (~15 s of a 32K prompt on IQ3_S).  Job j - a layer's
// j-th unpinned expert, in launch order - lands in host buffer j % kRing, which is free again once the DMA of job
// j - kRing (recorded by the launching thread, `issued`) is done.
struct Stager {
    // D-5: the pinned ring's depth (SLENDER_STAGER_RING, default 64 on >36 GiB RAM, 32 on <=36 GiB RAM) - how far the
    // host copies can run ahead of the DMAs of the unpinned experts' blobs
    int kRing = 32;
    // pp-opt: the jobs a thread claims at once (SLENDER_STAGER_BATCH; set by init's caller, at most kMaxBatch and kRing)
    static constexpr int kMaxBatch = 32;
    int batch = 1;
    // `from` set: the blob is copied by the source itself (CS-T: a GGUF read in place assembles it from its three
    // role slices; a pointer to it would not live as long as the queue)
    struct Job { const uint8_t* src; size_t bytes; core::ExpertSource* from = nullptr; int32_t l = 0, e = 0; };
    std::vector<uint8_t*> buf;
    // PF-STAGE (SLENDER_STAGER_IN_PLACE=1): a source's blob is read straight into its buffer at its sector offset
    // (copy_blob_aligned), so a buffer has 8 KiB more room and the blob starts at buf + skip_of
    bool in_place = false;
    std::vector<uint32_t> skip_of;
    std::vector<char> pinned;
    std::vector<std::vector<uint8_t>> pageable;   // the fallback when no more RAM can be pinned
    std::vector<cudaEvent_t> dma_done;
    std::vector<Job> jobs;
    std::unique_ptr<std::atomic<int>[]> ready;
    // layer-major prefill: a job the routing turned out not to need (`skip`) is not read once nobody has claimed it
    std::unique_ptr<std::atomic<char>[]> skipped;
    size_t ready_cap = 0;
    // gen << 32 | n << 16 | next index: a claim is a CAS on the generation it woke for (a thread late from the
    // previous layer can never take a job of this one - the expert pool's issue #29 lesson)
    std::atomic<uint64_t> head{0};
    std::atomic<int> issued{0}, active{0};
    uint32_t gen = 0;
    bool quit = false;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::thread> threads;
    int device = 0;
    size_t buf_bytes = 0;

    bool init(size_t blob_bytes, int nthreads) {
        if (const char* v = std::getenv("SLENDER_STAGER_RING")) kRing = std::clamp(std::atoi(v), 2, 256);
        {
            const char* v = std::getenv("SLENDER_STAGER_IN_PLACE");
            in_place = v != nullptr && v[0] == '1';
        }
        if (in_place) blob_bytes += 8192;   // the aligned read's sector rounding on both ends
        buf_bytes = blob_bytes;
        cudaGetDevice(&device);
        const int numa_node = slender::platform::gpu_numa_node(device);
        skip_of.assign((size_t) kRing, 0);
        buf.assign((size_t) kRing, nullptr);
        pinned.assign((size_t) kRing, 0);
        dma_done.assign((size_t) kRing, nullptr);
        pageable.resize(kRing);
        for (int i = 0; i < kRing; ++i) {
            pinned[i] = !force_pageable() &&
                        slender::platform::numa_alloc_pinned((void**) &buf[i], blob_bytes, numa_node, cudaHostRegisterDefault) == cudaSuccess;
            if (!pinned[i]) {
                cudaGetLastError();
                pageable[(size_t) i].resize(blob_bytes);
                buf[i] = pageable[(size_t) i].data();
            }
            if (cudaEventCreateWithFlags(&dma_done[i], stager_sleep() ? (cudaEventDisableTiming | cudaEventBlockingSync)
                                                                      : cudaEventDisableTiming) != cudaSuccess) return false;
        }
        for (int t = 0; t < nthreads; ++t)
            threads.emplace_back([this] {
                // --aux-cpus: the copy threads go to the spare CPUs with the other helpers; SLENDER_AUX_STAGER=0 leaves them where
                // they were created (a small spare set would then hold all of them: it limits the copy rate of a long read)
                slender::platform::name_this_thread("slender-stage");
                static const bool keep = [] { const char* v = std::getenv("SLENDER_AUX_STAGER"); return v != nullptr && std::atoi(v) == 0; }();
                if (keep) slender::aux_cpus::note_owned_thread();
                else prepare_helper_thread();
                work();
            });
        return true;
    }
    ~Stager() {
        finish();
        { std::lock_guard<std::mutex> lk(mu); quit = true; }
        cv.notify_all();
        for (auto& t : threads) t.join();
        for (int i = 0; i < kRing; ++i) {
            if (dma_done[i]) cudaEventDestroy(dma_done[i]);
            if (buf[i] && pinned[i]) slender::platform::numa_free_pinned(buf[i], buf_bytes);
        }
    }
    void work() {
        cudaSetDevice(device);
        uint32_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || gen != seen; });
                if (quit) return;
                seen = gen;
            }
            for (;;) {
                active.fetch_add(1, std::memory_order_acq_rel);
                // pp-opt: a run of up to `batch` consecutive jobs (batch <= kRing, so the earliest unfinished run
                // never waits for a buffer of its own)
                int k = 1;
                const int j = claim(seen, batch, k);
                if (j < 0) { active.fetch_sub(1, std::memory_order_acq_rel); break; }
                for (int i = j; i < j + k; ++i) {
                    // The copies run ahead of the DMAs, so most of these threads spend most of a prompt waiting here:
                    // do a brief pause+yield burst for hot completions, then sleep cleanly (atomic wait / blocking-sync
                    // event / 50 us backoff) so stager threads never fight PleReader or CPU expert threads for cores.
                    if (i >= kRing) {   // job i - kRing's DMA from this buffer is queued
                        const int need = i - kRing;
                        int spins = 0;
                        while (issued.load(std::memory_order_acquire) <= need) {
                            if (spins < 32) { stager_cpu_pause(); ++spins; continue; }
                            if (spins < 48) { std::this_thread::yield(); ++spins; continue; }
#if defined(SLENDER_ATOMIC_WAIT)
                            if (stager_sleep()) {
                                const int x = issued.load(std::memory_order_acquire);
                                if (x <= need) issued.wait(x);
                                continue;
                            }
#endif
                            std::this_thread::sleep_for(std::chrono::microseconds(50));
                        }
                        // ...and its own copy into the buffer is done: `issued` is a watermark, so a job nobody waits for
                        // (the layer-major prefetch reads experts the routing may skip) can be passed while its thread still
                        // writes the buffer this job is about to fill
                        int rspins = 0;
                        while (!ready[(size_t) need].load(std::memory_order_acquire)) {
                            if (rspins < 32) { stager_cpu_pause(); ++rspins; }
                            else if (rspins < 160) { std::this_thread::yield(); ++rspins; }
                            else std::this_thread::sleep_for(std::chrono::microseconds(50));
                        }
                    }
                    // and done - fast-path cudaEventQuery avoids OS sleep latency when the DMA is already complete.
                    cudaEvent_t ev = dma_done[i % kRing];
                    if (cudaEventQuery(ev) == cudaErrorNotReady) {
                        bool done_fast = false;
                        for (int s = 0; s < 16; ++s) {
                            stager_cpu_pause();
                            if (cudaEventQuery(ev) != cudaErrorNotReady) { done_fast = true; break; }
                        }
                        if (!done_fast) {
                            if (stager_sleep()) {
                                cudaEventSynchronize(ev);
                            } else {
                                int espins = 0;
                                while (cudaEventQuery(ev) == cudaErrorNotReady) {
                                    if (espins < 16) { std::this_thread::yield(); ++espins; }
                                    else std::this_thread::sleep_for(std::chrono::microseconds(50));
                                }
                            }
                        }
                    }
                }
                int32_t rl[kMaxBatch], re[kMaxBatch];
                uint8_t* rd[kMaxBatch];
                size_t nr = 0;
                core::ExpertSource* from = nullptr;
                for (int i = j; i < j + k; ++i) {
                    if (skipped[(size_t) i].load(std::memory_order_acquire)) continue;   // nothing will read it: no copy
                    const Job& jb = jobs[(size_t) i];
                    skip_of[(size_t) (i % kRing)] = 0;
                    if (jb.from == nullptr) { std::memcpy(buf[i % kRing], jb.src, jb.bytes); continue; }
                    if (in_place) {   // PF-STAGE: straight into the buffer, one blob a request (published by ready below)
                        const int64_t sk = jb.from->copy_blob_aligned(jb.l, jb.e, buf[i % kRing]);
                        if (sk < 0) {
                            std::fprintf(stderr, "prefill: the expert source could not copy expert %d of layer %d\n", jb.e, jb.l);
                            std::abort();
                        }
                        skip_of[(size_t) (i % kRing)] = (uint32_t) sk;
                        continue;
                    }
                    from = jb.from;
                    rl[nr] = jb.l; re[nr] = jb.e; rd[nr] = buf[i % kRing]; ++nr;
                }
                if (nr > 0 && !from->copy_blobs(rl, re, rd, nr)) {
                    std::fprintf(stderr, "prefill: the expert source could not copy experts %d.. of layer %d\n", re[0], rl[0]);
                    std::abort();
                }
                for (int i = j; i < j + k; ++i) ready[(size_t) i].store(1, std::memory_order_release);
                active.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
    }
    int claim(uint32_t g, int want, int& k) {
        uint64_t cur = head.load(std::memory_order_acquire);
        for (;;) {
            if ((uint32_t) (cur >> 32) != g) return -1;
            const int n = (int) ((cur >> 16) & 0xffff), j = (int) (cur & 0xffff);
            if (j >= n) return -1;
            k = std::min(want, n - j);
            if (head.compare_exchange_weak(cur, cur + (uint64_t) k, std::memory_order_acq_rel, std::memory_order_acquire))
                return j;
        }
    }
    /// A layer's jobs; the previous layer's are finished (finish()).
    void start(std::vector<Job>&& js) {
        if (js.empty()) return;
        std::lock_guard<std::mutex> lk(mu);
        jobs = std::move(js);
        if (ready_cap < jobs.size()) {
            ready_cap = jobs.size() * 2;
            ready.reset(new std::atomic<int>[ready_cap]);
            skipped.reset(new std::atomic<char>[ready_cap]);
        }
        for (size_t i = 0; i < jobs.size(); ++i) {
            ready[i].store(0, std::memory_order_relaxed);
            skipped[i].store(0, std::memory_order_relaxed);
        }
        issued.store(0);
        ++gen;
        head.store((uint64_t) gen << 32 | (uint64_t) jobs.size() << 16, std::memory_order_release);
        cv.notify_all();
    }
    /// Layer-major prefill: job j's bytes are not needed after all (the routing skipped the expert) - a thread that has not
    /// started it yet marks it ready without reading.  Never waited for, so its buffer's content does not matter.
    void skip(int j) { skipped[(size_t) j].store(1, std::memory_order_release); }
    /// Layer-major prefill, before wait(j): the launching thread stages its jobs in increasing order, so a job below j
    /// it has not issued was skipped and never gets a DMA - the watermark moves to j.  A skipped job is never issued,
    /// so without this a routed job after about a ring's depth of skipped ones waits for `issued` forever.
    void pass(int j) {
        if (issued.load(std::memory_order_relaxed) < j) {
            issued.store(j, std::memory_order_release);
#if defined(SLENDER_ATOMIC_WAIT)
            issued.notify_all();
#endif
        }
    }
    /// Job j's bytes, in a pinned buffer (waits for the copy).
    const uint8_t* wait(int j) {
        int spins = 0;
        while (!ready[(size_t) j].load(std::memory_order_acquire)) {
            if (spins < 32) { stager_cpu_pause(); ++spins; }
            else if (spins < 256) { std::this_thread::yield(); ++spins; }
            else std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        return buf[j % kRing] + skip_of[(size_t) (j % kRing)];
    }
    /// The launching thread queued job j's DMA on `copy`: its buffer is free once that is done.
    void issued_one(int j, cudaStream_t copy) {
        cudaEventRecord(dma_done[j % kRing], copy);
        issued.store(j + 1, std::memory_order_release);
#if defined(SLENDER_ATOMIC_WAIT)
        issued.notify_all();
#endif
    }
    /// No job is running after this (the end of a layer, or an early return in the middle of one).
    void finish() {
        head.store((uint64_t) gen << 32, std::memory_order_release);   // n = 0: nothing more to claim
        issued.store(1 << 30, std::memory_order_release);
#if defined(SLENDER_ATOMIC_WAIT)
        issued.notify_all();
#endif
        while (active.load(std::memory_order_acquire) != 0) std::this_thread::yield();
    }
};

// multi-GPU: the peer GPU's share of a prompt chunk's experts.  Per MoE layer the primary copies its normed
// activations over P2P, the peer quantizes the rows routed to the experts it holds, runs the same MMQ products the
// primary would (gathered from its own slots), and copies the result rows back into the primary's Dm rows - the rows
// are laid out local-first, so the peer's are one contiguous block at the end.
struct PeerPrefill {
    core::PeerExperts* peer = nullptr;
    int dev = -1;
    int64_t cap_rows = 0, T_max = 0;
    cudaStream_t s = nullptr;
    cudaEvent_t ev_in = nullptr;    // on the primary: the activations and the row tables are ready
    cudaEvent_t ev_done = nullptr;  // on the peer: its rows have landed in the primary's Dm
    // multi-GPU: the result rows go back group by group on a second stream while the next group computes
    cudaStream_t s_out = nullptr;
    static constexpr int kGrpEv = kMaxNE / 16 + 2;
    cudaEvent_t ev_grp[kGrpEv] = {};
    bool out_pending = false;       // s_out may still read Dm (the next layer's products wait for it)
    bool out_pipe = true;
    // multi-GPU COMPACT: the peer's per-row buffers hold one GROUP's rows instead of the layer's (a group
    // = up to 16 experts and at most G rows), the result rows double-buffered: ~0.9 GB -> ~0.26 GB on the helper
    // card at 8192-token chunks, and no row cap (every peer-held expert's rows go to the peer).
    // SLENDER_PF_PEER_COMPACT=0: the layer-sized buffers (the A/B).
    bool compact = true;
    int64_t G = 0;
    void *Xq_g = nullptr, *Hq_g = nullptr;
    float *GU_g = nullptr, *H_g = nullptr, *Dm_b[2] = {};
    cudaEvent_t ev_dm[2] = {};
    bool dm_live[2] = {};
    std::vector<std::pair<size_t, size_t>> groups;
    // multi-GPU PEER STREAMING: a share of the experts the primary would stream over ITS PCIe link in a
    // big chunk is streamed by the peer over its own link instead (into its own ring) and computed there - it halves
    // the primary's copy load and moves expert work to the card that idles through most of the MoE half.
    // SLENDER_PF_PEER_STREAM = the share (0 = off), SLENDER_PF_PEER_RING = its ring slots.
    double ps_frac = 0.0;
    int RP = 0;
    std::vector<uint8_t*> pstage;
    std::vector<cudaEvent_t> pcopied, pused;
    std::vector<char> plive;
    cudaStream_t s_cp = nullptr;
    struct PsEntry { int32_t l, e; const uint8_t* blob; };
    std::vector<PsEntry> pseq;            // this chunk's peer-streamed experts, layer by layer in id order
    std::vector<size_t> pseq_start;
    std::vector<char> ps_flag;            // [layer * NE + e]: streamed by the peer in this chunk
    size_t p_issued = 0, pk = 0;
    int64_t ps_experts = 0;
    float *mixed = nullptr, *GU = nullptr, *H = nullptr, *Dm = nullptr;
    void *Xq = nullptr, *Hq = nullptr;
    int32_t *src = nullptr, *bounds = nullptr, *ident = nullptr;
    uint8_t *grp_gu = nullptr, *grp_d = nullptr;
    std::unique_ptr<mmq::Context> ctx;
    mmq::Context* run_ctx = nullptr;      // the context its products run in: ctx, or a layer split helper stage's
    // Without P2P (a layer split's helper) the activations and the result rows go through MAPPED pinned host buffers: the device that needs them reads them with a copy kernel.  A copy-engine
    // upload would queue behind the expert blobs that device's streams already hold (up to a ring of them, ~70 us
    // each - the grouping tables' reason for mapped memory too), and cudaMemcpyPeerAsync would be staged by the
    // driver.  `back_at` / `back_rows`: the rows this layer sends back.
    bool p2p = true;
    // The row table and the group bounds go the same way: the primary's are pinned for its own device only (or
    // pageable), and a copy from them on the peer's stream would hold up the host until that stream is idle.
    float* host_x = nullptr;              // T x N activations (mapped, portable)
    float* host_rows = nullptr;           // the peer's result rows (mapped, portable)
    int32_t* host_src = nullptr;          // the peer's rows' tokens (mapped, portable)
    int32_t* host_bounds = nullptr;       // its group bounds (mapped, portable)
    size_t host_x_cap = 0, host_rows_cap = 0, host_src_cap = 0;   // elements
    static constexpr size_t kHostBounds = 2 * (kMaxNE + kMaxNE / 16 + 2) + 64;
    int64_t back_at = 0, back_rows = 0;
    // SUMS (the host route's default, SLENDER_PF_PEER_SUMS=0: rows): the peer adds its rows into one weighted sum per
    // token (`sum`, from the routing weights `wk` and each row's routed pair `pair`) and sends that back (`host_sum`,
    // T x N) instead of its rows (rows_peer x N, up to K times more over the primary's link); the primary's combine
    // adds it to its own experts' rows (eddoursul/Slender's second-GPU prompt path, f8de703).
    bool sums = false;
    cudaStream_t x_stream = nullptr;      // primary: the host route's copies beside its compute stream
    cudaEvent_t ev_x = nullptr;
    bool f16 = false;                     // the sums mode's transfers in FP16 (SLENDER_PF_PEER_F16=0: FP32)
    // the sums in one launch per group (SLENDER_PF_PEER_GATHER=0: per expert): per group [tokens | starts | rows] at
    // adds_at[g], built on the host from the rows' pairs, uploaded once per layer
    bool gather = false;
    int32_t *adds = nullptr, *host_adds = nullptr;
    size_t adds_cap = 0;
    std::vector<size_t> adds_at;
    std::vector<int32_t> ntok, tcur, touched;
    uint16_t *sum16 = nullptr, *host_x16 = nullptr, *host_sum16 = nullptr;
    float *sum = nullptr, *wk = nullptr;
    int32_t* pair = nullptr;
    float *host_w = nullptr, *host_sum = nullptr;
    int32_t* host_pair = nullptr;
    std::vector<int32_t> bounds_host;
    core::PinnedRing up_ring;             // #1996: this device's pageable uploads (bounds, routed rows) go up from pinned slots
    // APR (prism.hadamard): per layer, this device's copy of the down projection's sign vector (nullptr: identity or
    // not folded).  The gate/up input arrives already rotated (the primary sends its rotated copy, m.Xr).
    std::vector<const float*> had_sh;
    std::vector<void*> owned;
    int64_t layers = 0, experts = 0, rows = 0, over_cap = 0;   // stats
    ~PeerPrefill() {
        if (dev < 0) return;
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(dev);
        if (s) cudaStreamSynchronize(s);
        ctx.reset();
        up_ring.release();
        for (void* p : owned) cudaFree(p);
        if (ev_done) cudaEventDestroy(ev_done);
        if (s_out) cudaStreamSynchronize(s_out);
        for (cudaEvent_t e : ev_grp) if (e) cudaEventDestroy(e);
        for (cudaEvent_t e : ev_dm) if (e) cudaEventDestroy(e);
        if (s_cp) cudaStreamSynchronize(s_cp);
        for (cudaEvent_t e : pcopied) if (e) cudaEventDestroy(e);
        for (cudaEvent_t e : pused) if (e) cudaEventDestroy(e);
        if (s_cp) cudaStreamDestroy(s_cp);
        if (s_out) cudaStreamDestroy(s_out);
        if (s) cudaStreamDestroy(s);
        cudaSetDevice(prev);
        if (ev_in) cudaEventDestroy(ev_in);
        if (x_stream) { cudaStreamSynchronize(x_stream); cudaStreamDestroy(x_stream); }
        if (ev_x) cudaEventDestroy(ev_x);
        if (host_x) cudaFreeHost(host_x);
        if (host_rows) cudaFreeHost(host_rows);
        if (host_src) cudaFreeHost(host_src);
        if (host_bounds) cudaFreeHost(host_bounds);
        if (host_w) cudaFreeHost(host_w);
        if (host_sum) cudaFreeHost(host_sum);
        if (host_pair) cudaFreeHost(host_pair);
        if (host_x16) cudaFreeHost(host_x16);
        if (host_sum16) cudaFreeHost(host_sum16);
        if (host_adds) cudaFreeHost(host_adds);
    }
};

// #1712: a chunk's small int32 tables (the QSA step records, the token ids) go up from a pinned buffer.  A cudaMemcpyAsync
// from pageable memory is staged by the runtime; on gfx1100 the first text prompt after a picture one was seen to read stale
// step records that way.  The event holds the next upload back until the last one has left the buffer.  No pinned RAM:
// the copy is made from the caller's memory, as before.
struct PinnedUpload {
    static constexpr int kSlots = 16;
    int32_t* p = nullptr;
    size_t n = 0;
    int slots = 0;
    int next = 0;
    cudaEvent_t ev[kSlots] = {};
    bool pending[kSlots] = {};
    void init(size_t count) {
        if (p || count == 0 || force_pageable()) return;
        int want_slots = kSlots;
        if (cudaHostAlloc((void**) &p, (size_t) want_slots * count * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            want_slots = 1;
            if (cudaHostAlloc((void**) &p, count * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
                cudaGetLastError();
                p = nullptr;
                return;
            }
        }
        n = count;
        slots = want_slots;
        next = 0;
        for (int i = 0; i < slots; ++i) {
            pending[i] = false;
            if (cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                release();
                return;
            }
        }
    }
    bool upload(void* dst, const int32_t* src, size_t count, cudaStream_t s) {
        const size_t bytes = count * sizeof(int32_t);
        if (!p || slots <= 0 || count > n) return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s) == cudaSuccess;
        const int idx = next;
        next = (next + 1) % slots;
        if (pending[idx]) {
            pending[idx] = false;
            if (cudaEventSynchronize(ev[idx]) != cudaSuccess) return false;   // the previous upload in this slot is out
        }
        int32_t* slot_p = p + (size_t) idx * n;
        std::memcpy(slot_p, src, bytes);
        if (cudaMemcpyAsync(dst, slot_p, bytes, cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaEventRecord(ev[idx], s) != cudaSuccess) {
            return false;
        }
        pending[idx] = true;
        return true;
    }
    void release() {
        for (int i = 0; i < kSlots; ++i) {
            if (pending[i] && ev[i]) (void) cudaEventSynchronize(ev[i]);
            if (ev[i]) cudaEventDestroy(ev[i]);
            ev[i] = nullptr;
            pending[i] = false;
        }
        if (p) cudaFreeHost(p);
        p = nullptr;
        n = 0;
        slots = 0;
        next = 0;
    }
};

// SLENDER_PREFILL_WARM=1: chunks below stream_all_min() take the per-layer walk, where each layer's file-tier
// experts are page faults of the stager's few threads (128 KiB of read-ahead each).  This thread hands the source a
// layer's whole list at once (madvise(WILLNEED) - the drive sees one deep queue), and the next layer's list from
// the previous chunk while this layer computes.  Only warms pages: what the stager copies is unchanged.
struct PrefillWarmer {
    core::ExpertSource* src = nullptr;
    struct Job { int64_t layer; std::vector<int64_t> experts; };
    std::vector<Job> queue;
    bool quit = false;
    std::mutex mu;
    std::condition_variable cv;
    std::thread thread;
    std::atomic<int64_t> warmed{0}, dropped{0};

    explicit PrefillWarmer(core::ExpertSource* s) : src(s) {
        thread = std::thread([this] {
            prepare_helper_thread();
            for (;;) {
                Job j;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return quit || !queue.empty(); });
                    if (quit) return;
                    j = std::move(queue.front());
                    queue.erase(queue.begin());
                }
                src->warm(j.layer, j.experts.data(), (int64_t) j.experts.size());
                warmed.fetch_add((int64_t) j.experts.size(), std::memory_order_relaxed);
            }
        });
    }
    ~PrefillWarmer() {
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
        }
        cv.notify_all();
        if (thread.joinable()) thread.join();
    }
    void submit(int64_t layer, std::vector<int64_t> experts) {
        if (experts.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            while (queue.size() >= 4) {   // behind: the oldest layer is done or nearly so
                dropped.fetch_add((int64_t) queue.front().experts.size(), std::memory_order_relaxed);
                queue.erase(queue.begin());
            }
            queue.push_back({layer, std::move(experts)});
        }
        cv.notify_one();
    }
};

struct Prefill::Impl {
    const core::WeightTable* wt = nullptr;
    const core::ModelGeometry* g = nullptr;
    core::SessionState* ss = nullptr;
    core::ExpertSource* src = nullptr;
    const core::ExpertCache* cache = nullptr;
    const int32_t* host_res = nullptr;
    int64_t T = 0, T_max = 0;
    bool borrowed = false, borrow_spill = false;
    void* borrow_base = nullptr;
    uint64_t borrow_bytes = 0;
    uint64_t ws_used = 0;
    bool ws_spilled = false;
    cudaStream_t cs = nullptr, copy = nullptr;
    Gemm gemm;
    std::vector<void*> owned;
    // chunk buffers
    float *emb = nullptr, *R = nullptr, *xn = nullptr, *lo = nullptr, *gated = nullptr, *inj = nullptr, *inj_next = nullptr;
    float* grs = nullptr;                    // F-1: the hyper-connection read's row scales (T x 4)
    uint16_t *xn16 = nullptr, *lo16 = nullptr;
    float* mixed = nullptr;
    uint16_t *mixed_bf = nullptr, *mixed_h = nullptr;
    bool f16_io = false;   // HIP, SLENDER_HIP_PROMPT_F16=1: this stage's 16-bit GEMMs run FP16 in and out (set in init)
    bool xn_f16 = false;   // Turing, BF16 on FP16 tensor cores: xn16 written as the FP16 values the GEMM would convert
    uint16_t *xn16_lo = nullptr, *lo16_lo = nullptr, *mixed_bf_lo = nullptr;   // bf16x2(): the BF16 GEMMs' low parts
    float* bo = nullptr;
    // GDN
    float *qkv = nullptr, *z = nullptr, *ab = nullptr, *gate = nullptr, *beta = nullptr, *hbuf = nullptr, *y = nullptr;
    size_t hbuf_rows = 0;
    uint16_t* y_h = nullptr;
    // QSA
    float *Kc = nullptr, *Vc = nullptr, *Qf = nullptr, *q = nullptr, *idx_raw = nullptr, *q_idx = nullptr, *attn = nullptr;
    uint16_t* attn_h = nullptr;
    int32_t* steps_dev = nullptr;
    std::vector<int32_t> steps_host;
    PinnedUpload steps_up;
    int32_t* sel_ids = nullptr;
    float* sel_scores = nullptr;          // [sel_batch, max_blocks]
    int64_t sel_batch = 256, max_blocks = 0;
    float* attn_scratch = nullptr;
    int64_t attn_batch = 32, cap = 0;
    // MoE
    float *logits = nullptr, *w = nullptr, *GU = nullptr, *Dm = nullptr, *sgate = nullptr, *sup = nullptr,
          *shared = nullptr, *sg = nullptr, *row_w = nullptr;
    int32_t *ids = nullptr, *slot_dev = nullptr, *src_dev = nullptr;
    uint16_t *Xs = nullptr, *Hh = nullptr, *sh_h = nullptr;
    float* Xr = nullptr;   // APR: Hadamard-rotated copy of `mixed` for the MMQ path
    // step 2b (MMQ): the activations quantized per layer, H in FP32 and its group's quantized rows, the identity
    // row map, the group bounds, the group buffers of gathered experts
    void *Xq = nullptr, *Hq = nullptr;
    float* H = nullptr;
    size_t h_bytes = 0, xq_bytes = 0, gu_bytes = 0;
    int32_t *ids_identity = nullptr, *bounds_dev = nullptr;
    uint8_t *grp_gu = nullptr, *grp_d = nullptr;
    float *Xscale = nullptr, *Hscale = nullptr, *grp_tail = nullptr;   // NVFP4: activation scales, expert tails
    float* row_sd = nullptr;          // NVFP4 in MMQ: each Dm row's s_down, applied by the combine as it reads the row
    std::vector<int32_t> bounds_host;
    // SLENDER_MMQ_WS=1 (moe_ws.hpp): a layer whose experts are all resident - their byte offsets from the expert cache's
    // base in MMQ order and the CTAs' chunks, built on the host per layer and uploaded with the bounds (the device
    // buffers exist only where ws::mode() != 0; the host copies are the unmapped path's)
    int64_t* xoff_dev = nullptr;
    std::vector<int64_t> xoff_host;
    ws::Chunk* ws_chunks = nullptr;
    std::vector<ws::Chunk> ws_chunks_host;
    // SLENDER_PF_GROUP_SCRATCH: per group, its first entry in sub (-1: the group fits the scratch); a sub-range is
    // experts [a, b) of `order` and the offset of its relative bounds in bounds_host / bounds_dev
    struct SubRange { int32_t a, b, rel; };
    std::vector<int32_t> sub_first;
    std::vector<SubRange> sub;
    int64_t group_cap = 0;
    std::unique_ptr<mmq::Context> mmq_ctx;
    std::vector<int32_t> ids_host, slot_host, src_host, cnt, off;
    // set_cpu_pool: a small chunk's CPU experts. The layer's MoE input (T x N, from `mixed`), the rows the pool writes
    // (Dm's tail, in Dm's row order), ones for row_sd (the CPU's rows carry s_down already), all pinned; and the
    // pool's per-token activations and jobs.
    float *cpu_x = nullptr, *cpu_rows = nullptr, *cpu_ones = nullptr;
    size_t cpu_x_n = 0, cpu_rows_n = 0, cpu_ones_n = 0;
    bool cpu_dead = false;   // a pinned buffer of the share could not be had (host memory is short): the GPU does it all
    cudaStream_t cpu_x_stream = nullptr;
    cudaEvent_t cpu_x_ready = nullptr, cpu_x_done = nullptr;
    std::vector<uint8_t> cpu_nact;
    std::vector<kernels::cpu::ActQ> cpu_actq;   // a Q2_0 layer's activations (the pool's Q2_0 kernels read ActQ)
    std::vector<kernels::cpu::ExpertJobMulti> cpu_jobs;
    // the measured share: running means of the CPU's ms per expert and the GPU's per streamed expert, and the share
    // they balance at (cpu_share_env)
    double cpu_c_ms = 0, cpu_g_ms = 0, cpu_share_now = 0.5;
    cudaEvent_t cpu_ev[2] = {};   // the GPU's expert work of the last CPU-sharing layer, read once the stream is done
    bool cpu_pend = false;
    double pend_cpu_ms = 0;
    int64_t pend_n_cpu = 0, pend_n_gpu = 0;
    // ... and whether sharing pays at all (auto): an eligible layer's wall time per non-resident expert, from before
    // its routing sync to its combine (CUDA events, two sets: a layer's start is recorded before the last one's is
    // read); two adjacent layers of the two arms give a ratio (with / without), and the median of the last
    // CPU_RATIOS decides.  Layers differ up to 8x in that cost, the same in every run, which is why adjacent layers
    // are compared rather than a running mean per arm.
    static constexpr int CPU_RATIOS = 5;
    int64_t cpu_layers = 0;   // the eligible layers so far (the arms' schedule)
    int64_t cpu_first_l = -1;   // the model's first eligible layer: 2x the others' cost in both arms, never read
    cudaEvent_t cpu_wall[4] = {};
    int pend_wall = 0, pend_set = 0, pend_l = 0;   // pend_wall 1: the last eligible layer ran without the share, 2: with
    int64_t pend_wall_n = 0;
    int last_arm = 0, last_l = 0;
    double last_w = 0;
    double cpu_ratio[CPU_RATIOS] = {};
    int cpu_nratio = 0;
    bool cpu_gate = false;   // the median ratio is below 1: the layers that share are the cheaper ones
    // GGUF LoRA prefill scratch (allocated ONLY when lora_ != nullptr && !lora_->empty(); freed in release()).
    void* pf_lora_h = nullptr;
    size_t pf_lora_h_bytes = 0;
    int32_t* pf_lora_eids = nullptr;
    size_t pf_lora_eids_cap = 0;
    // The grouping tables in mapped pinned memory, [ids | slot | src] of T_max * K each, then the MMQ bounds: kernels
    // read and write them in place.  A cudaMemcpyAsync of them queues behind the expert blobs the copy stream already
    // holds (up to `ring` of them, ~70 us each), and the GPU idles meanwhile - measured 4.2 s of a 128K prompt's
    // 70 s at the default ring, 0.7 s with a 16-slot one.  SLENDER_GROUP_COPY=1: the copies (the A/B arm).
    int32_t* grp_host = nullptr;
    int32_t* grp_dev = nullptr;          // its device alias
    size_t grp_n = 0, grp_tk = 0;        // int32s allocated; T_max * K (the offset of slot, and of src past it)
    uint16_t* dq_gu[DQ] = {};
    uint16_t* dq_d[DQ] = {};
    uint8_t* stage_dev[RING_MAX] = {};
    int ring = STAGE;                        // the slots of this layout's ring (ring_slots)
    // THE PROMPT ROOM's resolved counts for this layout (carve): the rule's ring, the room's first slot (past the
    // staging buffers this layout holds), and the lender's slots on top of them.  `ring` is `room_at` + `room` while
    // a roomed prompt runs and `rule` alone otherwise (set_ring_room_active).
    int ring_rule = 0, ring_room = 0, ring_room_at = 0;
    // this layout's GU, H and Xq are the fused path's (moe_bufs' `fused`), so a layer that runs MMQ or the FP16 path may
    // only write stream_all_min() - 1 of its rows into them; fused_layout() keeps the two in step (#583, #954)
    bool fused_bufs = false;
    int64_t layout_tail = -1;                // loan_rules::segment_tail requested when carved (-1: full floor - 1)
    int64_t tail_room = 0;                   // max tokens below stream_all_min() that fit MMQ scratch in this layout
    std::unique_ptr<Stager> stager;          // the unpinned experts' host copies (step 4)
    std::unique_ptr<PrefillWarmer> warmer;   // SLENDER_PREFILL_WARM=1: the per-layer walk's page warming
    std::vector<std::vector<int64_t>> warm_prev;   // per layer: the file-tier experts of the previous chunk
    cudaEvent_t copied[RING_MAX] = {}, used[RING_MAX] = {};
    bool stage_live[RING_MAX] = {};
    // the event that releases each ring slot: its own `used`, or - when an MMQ group is gathered in one launch - the
    // `used` of the last slot gathered with it, recorded once for all of them (a later record only waits longer)
    int used_of[RING_MAX] = {};
    // PLE
    float* ple_emb = nullptr;
    std::vector<float> ple_pageable[2];      // the fallback when no more RAM can be pinned
    std::vector<uint8_t> ple_gather_stage[2]; // HIP cacheable fallback staging when cudaHostRegister is unavailable
    float* ple_emb_host[2] = {};             // pinned, double-buffered: the next chunk's rows are read while this
    size_t ple_emb_host_bytes[2] = {0, 0};   // byte capacity currently allocated in ple_emb_host[b]
    bool ple_emb_host_registered[2] = {false, false}; // true when ple_emb_host[b] is posix_memalign + cudaHostRegister
    void free_ple_emb_host(int b) {
        if (ple_emb_host[b] != nullptr) {
            if (!ple_pageable[b].empty()) {
                // owned by ple_pageable[b]
            } else if (ple_emb_host_registered[b]) {
                (void) cudaHostUnregister(ple_emb_host[b]);
                std::free(ple_emb_host[b]);
            } else {
                (void) cudaFreeHost(ple_emb_host[b]);
            }
        }
        ple_emb_host[b] = nullptr;
        ple_pageable[b].clear();
        ple_emb_host_registered[b] = false;
        ple_emb_host_bytes[b] = 0;
    }
    size_t ple_host_need_bytes(size_t need_T, size_t N, const slender::kernels::PleTable* tbl) const {
        if (need_T == 0 || N == 0) return 0;
        if (ple_compact_on() && ple_raw_dev[0] != nullptr && tbl != nullptr && tbl->is_open()) {
            const auto fid = tbl->format_id();
            if (fid == slender::kernels::PleFormat::IQ4_NL ||
                fid == slender::kernels::PleFormat::Q8_0 ||
                fid == slender::kernels::PleFormat::Q5_0) {
                const size_t compact_bytes =
                    need_T * (size_t) slender::kernels::PLE_N_HEADS * (size_t) tbl->row_bytes();
                if (compact_bytes > 0 && compact_bytes <= ple_raw_dev_bytes) return compact_bytes;
            }
        }
        return need_T * N * sizeof(float);
    }
    void ensure_ple_emb_host_bytes(int b, size_t need_bytes) {
        if (need_bytes == 0) return;
        if (ple_emb_host[b] != nullptr && ple_emb_host_bytes[b] >= need_bytes) return;
        free_ple_emb_host(b);
        bool ok = false;
        if (!force_pageable()) {
#if (defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906)) && !defined(_WIN32)
            // On ROCm/HIP, allocate WB-cached page-aligned RAM, pre-fault pages, and register for async SDMA DMA
            // so 72-byte strided PLE gathers hit CPU caches without first-touch page-fault/pinning stalls.
            const size_t aligned_bytes = (need_bytes + 4095u) & ~size_t(4095u);
            void* p = nullptr;
            if (posix_memalign(&p, 4096, aligned_bytes) == 0 && p != nullptr) {
                std::memset(p, 0, aligned_bytes);
                if (cudaHostRegister(p, aligned_bytes, cudaHostRegisterDefault) == cudaSuccess) {
                    ple_emb_host[b] = static_cast<float*>(p);
                    ple_emb_host_registered[b] = true;
                    ple_emb_host_bytes[b] = aligned_bytes;
                    ok = true;
                } else {
                    (void) cudaGetLastError();
                    std::free(p);
                }
            }
#endif
            if (!ok) {
                void* p = nullptr;
                if (cudaHostAlloc(&p, need_bytes, cudaHostAllocDefault) == cudaSuccess) {
                    ple_emb_host[b] = static_cast<float*>(p);
                    ple_emb_host_bytes[b] = need_bytes;
                    ok = true;
                } else {
                    (void) cudaGetLastError();
                }
            }
        }
        if (!ok) {
            const size_t n_floats = (need_bytes + sizeof(float) - 1) / sizeof(float);
            ple_pageable[b].resize(n_floats);
            ple_emb_host[b] = ple_pageable[b].data();
            ple_emb_host_bytes[b] = n_floats * sizeof(float);
        }
    }
    cudaEvent_t ple_copied[2] = {};          // one runs; the event marks that buffer's upload done
    std::vector<uint32_t> ple_rows[2];
    uint8_t ple_compact[2] = {0, 0};         // SLENDER_PLE_COMPACT: 0 = FP32, 1 = raw IQ4_NL, 2 = raw Q8_0, 3 = raw Q5_0
    uint8_t* ple_raw_dev[2] = {};            // Pillar F06: double-buffered device raw PLE staging (zero host sync!)
    size_t ple_raw_dev_bytes = 0;            // capacity of each ple_raw_dev[b] in bytes
    cudaStream_t ple_copy = nullptr;         // SLENDER_PLE_COPY_STREAM: the raw rows' upload stream (null: on cs)
    cudaEvent_t ple_raw_free[2] = {};        // cs has dequantized ple_raw_dev[b]: the next upload may overwrite [b]
    uint8_t* ple_super_host[2] = {};         // Pillar F06: pinned whole-prompt / super-chunk raw PLE host buffers
    size_t ple_super_host_bytes[2] = {};
    bool ple_super_host_registered[2] = {false, false};
    cudaEvent_t ple_super_done[2] = {};      // ple_copy finished reading ple_super_host[b] (for multi-super reuse)
    int32_t* kv_sel_host = nullptr;          // Pillar F06: reusable pinned D2H buffer for sparse-union continuation sel_ids
    size_t kv_sel_host_n = 0;
    std::vector<int32_t> kv_sel_pageable;
    std::vector<uint8_t> kv_sparse_need;
    bool ple_has_raw_dev() const { return ple_raw_dev[0] != nullptr; }
    int ple_dev_slot(int idx) const { return (ple_raw_dev[1] != nullptr) ? (idx & 1) : 0; }
    void free_ple_super_host(int b) {
        if (ple_super_host[b] != nullptr) {
            if (ple_super_host_registered[b]) {
                (void) cudaHostUnregister(ple_super_host[b]);
                std::free(ple_super_host[b]);
            } else {
                (void) cudaFreeHost(ple_super_host[b]);
            }
            ple_super_host[b] = nullptr;
        }
        ple_super_host_bytes[b] = 0;
        ple_super_host_registered[b] = false;
    }
    bool ensure_ple_super_host_bytes(int b, size_t need_bytes) {
        if (need_bytes == 0) return true;
        if (ple_super_host[b] != nullptr && ple_super_host_bytes[b] >= need_bytes) return true;
        if (force_pageable()) return false;
        free_ple_super_host(b);
#if (defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906)) && !defined(_WIN32)
        {
            const size_t aligned_bytes = (need_bytes + 4095u) & ~size_t(4095u);
            void* p_hip = nullptr;
            if (posix_memalign(&p_hip, 4096, aligned_bytes) == 0 && p_hip != nullptr) {
                std::memset(p_hip, 0, aligned_bytes);
                if (cudaHostRegister(p_hip, aligned_bytes, cudaHostRegisterDefault) == cudaSuccess) {
                    ple_super_host[b] = static_cast<uint8_t*>(p_hip);
                    ple_super_host_registered[b] = true;
                    ple_super_host_bytes[b] = aligned_bytes;
                    return true;
                }
                (void) cudaGetLastError();
                std::free(p_hip);
            }
        }
#endif
        void* p = nullptr;
        if (cudaHostAlloc(&p, need_bytes, cudaHostAllocDefault) == cudaSuccess) {
            ple_super_host[b] = static_cast<uint8_t*>(p);
            ple_super_host_bytes[b] = need_bytes;
            ple_super_host_registered[b] = false;
            return true;
        }
        (void) cudaGetLastError();
        return false;
    }
    int32_t* ensure_kv_sel_host(size_t need_n) {
        if (need_n == 0) return nullptr;
        if (kv_sel_host != nullptr && kv_sel_host_n >= need_n) return kv_sel_host;
        if (!force_pageable()) {
            if (kv_sel_host != nullptr && kv_sel_pageable.empty()) {
                (void) cudaFreeHost(kv_sel_host);
                kv_sel_host = nullptr;
                kv_sel_host_n = 0;
            }
            void* p = nullptr;
            if (cudaHostAlloc(&p, need_n * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess) {
                kv_sel_pageable.clear();
                kv_sel_host = static_cast<int32_t*>(p);
                kv_sel_host_n = need_n;
                return kv_sel_host;
            }
            (void) cudaGetLastError();
        }
        kv_sel_pageable.resize(need_n);
        kv_sel_host = kv_sel_pageable.data();
        kv_sel_host_n = need_n;
        return kv_sel_host;
    }
    float* ple_norm = nullptr;
    uint8_t* region = nullptr;               // the attention/MoE scratch region (idle while the PLE block runs)
    uint64_t region_bytes = 0;
    PrefillStats* stats = nullptr;
    // KV streaming: one layer's whole K/V, staged from the host copy per layer and chunk (identity layout)
    slender::kernels::KvHostPools stage;
    uint8_t* stage_base = nullptr;
    uint64_t stage_buf_bytes = 0;
    int32_t* ident_table = nullptr;
    cudaStream_t kv_copy = nullptr;
    cudaEvent_t kv_released = nullptr, kv_ready = nullptr;
    cudaEvent_t kv_unstage_start = nullptr, kv_unstage_done = nullptr;
    // layer split: the device, and the hand-off to the next stage (two pinned chunk buffers, used in turn)
    int device = -1;
    float* hand[2] = {};
    size_t hand_bytes = 0;
    // direct P2P stage hand-off (CUDA, when p2p_verified(device, next->device) and VRAM allows; opt-out SLENDER_NO_P2P_PREFILL=1):
    // double-buffered device-resident hand-off buffers allocated on p2p_dst_dev so Stage i copies via cudaMemcpyPeerAsync
    // instead of bouncing D2H + H2D through pinned host memory.
    int p2p_dst_dev = -1;
    int64_t p2p_hand_rows = 0;            // capacity of each p2p_hand[b] in rows (D floats per row)
    bool p2p_hand_tried = false;          // attempted one-time setup for this stage -> next_ hop
    float* p2p_hand[2] = {};              // device pointers on p2p_dst_dev
    cudaEvent_t p2p_ready[2] = {};        // on `device`: peer copy into p2p_hand[b] completed
    cudaEvent_t p2p_compute_done[2] = {}; // on `device`: chunk compute completed before peer copy (for on_stage_chunk)
    cudaEvent_t p2p_consumed[2] = {};     // on `p2p_dst_dev`: next_ finished reading p2p_hand[b]
    bool p2p_consumed_live[2] = {false, false};
    // MG17: dedicated P2P copy stream + send staging buffer so Stage i overlaps chunk k+1 compute on m.cs
    // with chunk k's PLX DMA on p2p_cs; plus zero-extra-VRAM direct-to-next_->R fallback.
    cudaStream_t p2p_cs = nullptr;        // on `device`: dedicated async P2P copy stream
    float* p2p_send_buf = nullptr;        // on `device`: staging copy of m.R for async PLX DMA
    cudaEvent_t p2p_send_ev[2] = {};      // on `device`: D2D m.R -> p2p_send_buf completed on m.cs
    cudaEvent_t p2p_send_free = nullptr;  // on `device`: p2p_cs finished reading p2p_send_buf
    bool p2p_send_free_live = false;
    bool p2p_direct_ok = false;           // p2p_ready[0] & p2p_consumed[0] ready for zero-copy direct-to-next_->R
    // SLENDER_HANDOFF_PIPE: per hand-off buffer, "the chunk's work is done" and one "landed" event per piece
    int hand_pieces = 0;
    cudaEvent_t hand_done[2] = {};
    cudaEvent_t hand_ev[2][kHandPiecesMax] = {};
    std::unique_ptr<HandWorker> hand_worker;   // SLENDER_HANDOFF_PIPE: the next stage's chunks' thread (lazily)
    // C-4: the chunk's token ids on the device, for one batched embedding gather
    int32_t* tok_dev = nullptr;
    std::vector<int32_t> tok_host;
    PinnedUpload tok_up;
    core::PinnedRing up_ring;                // #1996: every other upload of the prompt path whose host side is pageable
    // APR (prism.hadamard): per layer, this device's copies of the gate/up (n_embd) and down (n_ff) sign vectors
    // (nullptr: identity signs or not folded), resolved once in init so a prompt chunk reads a pointer
    std::vector<const float*> had_sx, had_sh;
    std::unique_ptr<PeerPrefill> pp;         // multi-GPU: the peer GPU's expert share (set_peer)
    std::unique_ptr<P2pPrefillPool> p2p_pool; // multi-GPU (MG16): GPU-direct P2P parallel peer prefill pool
    // layer split: the next stage's GPU as a stream-only peer (set_stage_helper); its buffers are that stage's own
    // prompt buffers, bound per prompt, and it takes the place of `pp` for a run it helps
    std::unique_ptr<PeerPrefill> help_pp;
    // layer-major prefill (SLENDER_PREFILL_LAYER_MAJOR=1): a super-chunk's state between a layer's attention halves
    // and its experts - device buffers per prompt (lm_prepare / lm_release), pinned host buffers kept
    struct LmBufs {
        int64_t S = 0;                       // tokens of a super-chunk (0: not allocated)
        int64_t tsub = 0;                    // sub-chunk size (<= m.T; smaller when carving lb.* from m.region tail)
        bool r_dev = false;                  // its residual rows in VRAM (else R_host, copied per sub-chunk)
        void* dev = nullptr;                 // optional extra device allocation (nullptr when carved from m.region/m.R)
        float *mixed = nullptr, *acc = nullptr, *inj = nullptr, *R = nullptr, *w = nullptr;
        uint16_t* mixed_h = nullptr;         // the FFN half's FP16 rows (the FP16 path's inputs, port 2026-10-24)
        void* xa = nullptr;                  // fused native int8 activations for the super-chunk (act_bytes(S, N))
        size_t xa_bytes = 0;
        int32_t *ids = nullptr, *tab = nullptr;
        size_t tab_n = 0;
        bool region_carved = false;          // true when m.region was temporarily sub-carved to tsub for lm_run
        uint64_t region_saved = 0;           // saved m.region_bytes to restore in lm_release
        int64_t group_cap_saved = 0;         // saved m.group_cap to restore in lm_release
        bool stage_carved = false;           // true when m.stage was temporarily shrunk to min(max_cells, pos0+L)
        int lm_stage_n = 0;                  // active expert ring slots for lm_run (64 when ring tail reclaimed)
        bool ring_tail_used = false;         // true when m.stage_dev[lm_stage_n..m.ring) backs lb.*
        bool direct_scatter = false;         // F01: fused weighted scatter-add into lb.acc (zero m.Dm)
        struct P3Evict { int32_t layer, expert, slot; };
        std::vector<P3Evict> p3_evicted;     // Pool-3 borrowed expert-cache slots refilled in lm_release
        int32_t p3_slot_limit = INT32_MAX;   // slots >= p3_slot_limit are treated as non-resident during lm_run
        uint64_t p3_bytes = 0;               // bytes borrowed from ExpertCache Pool 3
        bool p3_dirty = false;               // true once lm_run writes to Pool-3 memory (skip refill if aborted earlier)
        float* R_host = nullptr;
        size_t R_host_n = 0;
        int32_t* tab_host = nullptr;
        size_t tab_host_n = 0;
        int32_t* idsw_host = nullptr;
        size_t idsw_host_n = 0;
        bool gpu_route = false;              // SLENDER_LM_GPU_ROUTE=1: GPU-side deterministic routing + float4 scatter-add
        int32_t* cnt_host = nullptr;         // pinned (NE + 1) int32s: per-expert counts + OOR flag
        size_t cnt_host_n = 0;
        int32_t* bounds_host[2] = {};        // double-buffered pinned (2 * E_max) int32s: per-group bounds
        size_t bounds_host_n[2] = {};
        int64_t free_mib = 0;                // VRAM free when the buffers were sized (the log line)
        // host mode: the residual rows of two sub-chunks on the device in turn (the chunk's R and R2), so the copy
        // stream uploads the next one and downloads the last one while the compute stream works on this one
        float* R2 = nullptr;
        cudaEvent_t ev_in[2] = {}, ev_done[2] = {}, ev_out[2] = {};
    } lm;
};

namespace {
// the staging pool of a streamed session: every page of one layer (same sequence in init and bytes_needed)
// SLENDER_KV_STAGE_OWN (A/B only): the staging pool gets its own allocation instead of borrowed expert slots, so a
// streamed run lends the prompt path exactly the slots a resident one does (a lent expert runs on the CPU, which
// rounds differently: without this an A/B compares two expert placements as well as two KV placements)
bool stage_own() { static const bool v = std::getenv("SLENDER_KV_STAGE_OWN") != nullptr; return v; }
bool kv_stage_off() {
    static const bool off = [] {
        const char* e = std::getenv("SLENDER_KV_STAGE");
        return e != nullptr && e[0] == '0';
    }();
    return off;
}
uint64_t stage_bytes_for(const core::QsaState& q0, const slender::kernels::QsaShapes& s, int64_t n_pages) {
    if (q0.kv_mode != 1 || kv_stage_off() || n_pages <= 0) return 0;
    Alloc a;
    a.count_only = true;
    bool ok = true;
    const size_t rows = (size_t) n_pages * (size_t) s.n_head_kv * (size_t) s.page_size;
    if (q0.kv_hybrid) {
        a.take<int8_t>(rows * s.head_dim, ok);
        a.take<uint16_t>(rows * (s.head_dim / 64), ok);
        a.take<uint8_t>(rows * slender::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_nvfp4) {
        a.take<uint8_t>(rows * slender::kernels::kv_nvfp4_bytes_per_head((int) s.head_dim), ok);
        a.take<uint8_t>(rows * slender::kernels::kv_nvfp4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_q4) {
        a.take<uint8_t>(rows * slender::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
        a.take<uint8_t>(rows * slender::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_int8) {
        a.take<int8_t>(rows * s.head_dim, ok);
        a.take<int8_t>(rows * s.head_dim, ok);
        a.take<uint16_t>(rows * (s.head_dim / 64), ok);
        a.take<uint16_t>(rows * (s.head_dim / 64), ok);
    } else {
        a.take<uint16_t>(rows * s.head_dim, ok);
        a.take<uint16_t>(rows * s.head_dim, ok);
    }
    return a.used;
}
void carve_stage_ptrs(const core::QsaState& q0, const slender::kernels::QsaShapes& s, uint8_t* base, uint64_t cap,
                      int64_t n_pages, slender::kernels::KvHostPools& st, bool& ok) {
    st = slender::kernels::KvHostPools{};
    if (base == nullptr || cap == 0 || n_pages <= 0) return;
    Alloc a;
    a.base = base;
    a.cap = cap;
    const size_t rows = (size_t) n_pages * (size_t) s.n_head_kv * (size_t) s.page_size;
    if (q0.kv_hybrid) {   // K8V4: the three runs of kKvHybrid; pools_of() then reads as the hybrid pools (mode 3)
        st.k_q = a.take<int8_t>(rows * s.head_dim, ok);
        st.k_scale = a.take<uint16_t>(rows * (s.head_dim / 64), ok);
        st.v_q4 = a.take<uint8_t>(rows * slender::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_nvfp4) {
        st.k_nvfp4 = a.take<uint8_t>(rows * slender::kernels::kv_nvfp4_bytes_per_head((int) s.head_dim), ok);
        st.v_nvfp4 = a.take<uint8_t>(rows * slender::kernels::kv_nvfp4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_q4) {
        st.k_q4 = a.take<uint8_t>(rows * slender::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
        st.v_q4 = a.take<uint8_t>(rows * slender::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_int8) {
        st.k_q = a.take<int8_t>(rows * s.head_dim, ok);
        st.v_q = a.take<int8_t>(rows * s.head_dim, ok);
        st.k_scale = a.take<uint16_t>(rows * (s.head_dim / 64), ok);
        st.v_scale = a.take<uint16_t>(rows * (s.head_dim / 64), ok);
    } else {
        st.k_pool = a.take<uint16_t>(rows * s.head_dim, ok);
        st.v_pool = a.take<uint16_t>(rows * s.head_dim, ok);
    }
}
void take_stage(Alloc& o_borrowed, const core::SessionState& ss, const slender::kernels::QsaShapes& s,
                slender::kernels::KvHostPools& st, bool& ok,
                uint8_t** out_base = nullptr, uint64_t* out_bytes = nullptr) {
    if (out_base) *out_base = nullptr;
    if (out_bytes) *out_bytes = 0;
    st = slender::kernels::KvHostPools{};
    const core::QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
    if (q0.kv_mode != 1) return;
    if (kv_stage_off()) return;
    if (stage_own() && o_borrowed.count_only) return;
    const uint64_t total_b = stage_bytes_for(q0, s, q0.n_pages);
    if (total_b == 0) return;
    Alloc own;
    own.owned = o_borrowed.owned;
    Alloc& o = stage_own() ? own : o_borrowed;
    uint8_t* base = o.take<uint8_t>((size_t) total_b, ok);
    if (o.count_only) return;
    if (base == nullptr) { ok = false; return; }
    if (out_base) *out_base = base;
    if (out_bytes) *out_bytes = total_b;
    carve_stage_ptrs(q0, s, base, total_b, q0.n_pages, st, ok);
}
slender::kernels::QsaAttnPools pools_of(const slender::kernels::KvHostPools& h, const int32_t* table) {
    slender::kernels::QsaAttnPools p;
    p.k_pool = h.k_pool; p.v_pool = h.v_pool; p.k_q = h.k_q; p.v_q = h.v_q; p.k_scale = h.k_scale; p.v_scale = h.v_scale;
    p.k_q4 = h.k_q4; p.v_q4 = h.v_q4;
    p.k_nvfp4 = h.k_nvfp4; p.v_nvfp4 = h.v_nvfp4;
    p.page_table = table;
    return p;
}

// Pillar F06: Sparse-union continuation KV prefetch (`SLENDER_KV_SPARSE_CONT=1` default ON, `=0` A/B disable, `=2` force).
// For long multi-turn continuations (`kv_mode == 1`, true continuation `seg_pos0 > 32K`, `T < p0 / 4`, and
// either `!kv_prefetch` or `prefix_layer_bytes >= 64 MiB` so tiny async-hidden prefixes like 50K nvfp4 never pay
// a synchronous cs stall), run `qsa_select` first and stage ONLY the exact sparse union of selected KV blocks
// from `st.host` into `m.stage` (0-ULP bit-exact, 3-6x less continuation PCIe).
int kv_sparse_cont_mode() {
    static const int mode = [] {
        const char* e = std::getenv("SLENDER_KV_SPARSE_CONT");
        if (e == nullptr || e[0] == '\0') return 1;
        return std::atoi(e);
    }();
    return mode;
}

bool kv_sparse_cont_eligible(int64_t seg_pos0, int64_t p0, int64_t T, const slender::kernels::QsaShapes& s,
                             int fmt, bool kv_prefetch) {
    const int mode = kv_sparse_cont_mode();
    if (mode <= 0) return false;
    if (seg_pos0 <= 32768 || p0 <= 32768 || T <= 0 || T >= p0 / 4) return false;
    if (mode >= 2 || !kv_prefetch) return true;
    const int64_t page_sz = (std::max)(s.page_size, int64_t{1});
    const uint64_t prefix_layer_bytes = (uint64_t) (p0 / page_sz) * slender::kernels::kv_block_bytes(s, fmt);
    // Below 64 MiB/layer (e.g. 50K nvfp4 = 27.5 MiB/layer = 1.9 ms), async m.kv_copy prefetch behind 3 GDN+MoE
    // layers already hides 100% of staging (0 ms exposed); above 64 MiB/layer (50K+ f16, 150K nvfp4/f16),
    // sparse-union continuation cuts PCIe by 3-6x.
    return prefix_layer_bytes >= (64ull << 20);
}

struct KvPoolRuns {
    const uint8_t* src[4] = {};
    uint8_t* dst[4] = {};
    size_t len[4] = {};
    int n = 0;
};

KvPoolRuns kv_pool_runs_of(const slender::kernels::KvHostPools& stage, const slender::kernels::KvHostPools& host,
                           int fmt, const slender::kernels::QsaShapes& s) {
    const size_t rows = (size_t) s.n_head_kv * (size_t) s.page_size;
    KvPoolRuns r{};
    if (fmt == slender::kernels::kKvHybrid) {
        const size_t codes = rows * (size_t) s.head_dim;
        const size_t scales = rows * (size_t) (s.head_dim / 64) * 2u;
        const size_t v = rows * (size_t) slender::kernels::kv_q4_bytes_per_head((int) s.head_dim);
        r.src[0] = reinterpret_cast<const uint8_t*>(host.k_q);     r.dst[0] = reinterpret_cast<uint8_t*>(stage.k_q);     r.len[0] = codes;
        r.src[1] = reinterpret_cast<const uint8_t*>(host.k_scale); r.dst[1] = reinterpret_cast<uint8_t*>(stage.k_scale); r.len[1] = scales;
        r.src[2] = reinterpret_cast<const uint8_t*>(host.v_q4);    r.dst[2] = reinterpret_cast<uint8_t*>(stage.v_q4);    r.len[2] = v;
        r.n = 3;
    } else if (fmt == slender::kernels::kKvNvfp4) {
        const size_t bytes = rows * (size_t) slender::kernels::kv_nvfp4_bytes_per_head((int) s.head_dim);
        r.src[0] = reinterpret_cast<const uint8_t*>(host.k_nvfp4); r.dst[0] = reinterpret_cast<uint8_t*>(stage.k_nvfp4); r.len[0] = bytes;
        r.src[1] = reinterpret_cast<const uint8_t*>(host.v_nvfp4); r.dst[1] = reinterpret_cast<uint8_t*>(stage.v_nvfp4); r.len[1] = bytes;
        r.n = 2;
    } else if (fmt == slender::kernels::kKvQ4) {
        const size_t bytes = rows * (size_t) slender::kernels::kv_q4_bytes_per_head((int) s.head_dim);
        r.src[0] = reinterpret_cast<const uint8_t*>(host.k_q4); r.dst[0] = reinterpret_cast<uint8_t*>(stage.k_q4); r.len[0] = bytes;
        r.src[1] = reinterpret_cast<const uint8_t*>(host.v_q4); r.dst[1] = reinterpret_cast<uint8_t*>(stage.v_q4); r.len[1] = bytes;
        r.n = 2;
    } else if (fmt == slender::kernels::kKvInt8) {
        const size_t codes = rows * (size_t) s.head_dim;
        const size_t scales = rows * (size_t) (s.head_dim / 64) * 2u;
        r.src[0] = reinterpret_cast<const uint8_t*>(host.k_q);     r.dst[0] = reinterpret_cast<uint8_t*>(stage.k_q);     r.len[0] = codes;
        r.src[1] = reinterpret_cast<const uint8_t*>(host.v_q);     r.dst[1] = reinterpret_cast<uint8_t*>(stage.v_q);     r.len[1] = codes;
        r.src[2] = reinterpret_cast<const uint8_t*>(host.k_scale); r.dst[2] = reinterpret_cast<uint8_t*>(stage.k_scale); r.len[2] = scales;
        r.src[3] = reinterpret_cast<const uint8_t*>(host.v_scale); r.dst[3] = reinterpret_cast<uint8_t*>(stage.v_scale); r.len[3] = scales;
        r.n = 4;
    } else {
        const size_t bytes = rows * (size_t) s.head_dim * 2u;
        r.src[0] = reinterpret_cast<const uint8_t*>(host.k_pool); r.dst[0] = reinterpret_cast<uint8_t*>(stage.k_pool); r.len[0] = bytes;
        r.src[1] = reinterpret_cast<const uint8_t*>(host.v_pool); r.dst[1] = reinterpret_cast<uint8_t*>(stage.v_pool); r.len[1] = bytes;
        r.n = 2;
    }
    return r;
}

bool kv_stage_single_block(const slender::kernels::KvHostPools& stage, const slender::kernels::KvHostPools& host,
                           int fmt, int64_t blk, const slender::kernels::QsaShapes& s, cudaStream_t stream,
                           std::string& err) {
    if (blk < 0) return true;
    const KvPoolRuns r = kv_pool_runs_of(stage, host, fmt, s);
    for (int a = 0; a < r.n; ++a) {
        const size_t off = (size_t) blk * r.len[a];
        if (cudaMemcpyAsync(r.dst[a] + off, r.src[a] + off, r.len[a], cudaMemcpyDefault, stream) != cudaSuccess) {
            err = std::string("prefill: staging partial continuation KV block failed: ") +
                  cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    return true;
}

bool kv_stage_block_runs(const slender::kernels::KvHostPools& stage, const slender::kernels::KvHostPools& host,
                         int fmt, const std::vector<std::pair<int64_t, int64_t>>& runs,
                         const slender::kernels::QsaShapes& s, cudaStream_t stream, std::string& err) {
    if (runs.empty()) return true;
    const KvPoolRuns r = kv_pool_runs_of(stage, host, fmt, s);
    const size_t total_ops = runs.size() * (size_t) r.n;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && \
    defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    static std::atomic<bool> kv_batch_disabled{false};
    if (total_ops > 1 && stream != nullptr && !kv_batch_disabled.load(std::memory_order_relaxed)) {
        constexpr size_t kCap = 128;
        std::array<void*, kCap> dsts{};
        std::array<const void*, kCap> srcs{};
        std::array<size_t, kCap> sizes{};
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); dev = 0; }
        cudaMemcpyAttributes attr{};
        attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        attr.srcLocHint.type = cudaMemLocationTypeHost;
        attr.srcLocHint.id = 0;
        attr.dstLocHint.type = cudaMemLocationTypeDevice;
        attr.dstLocHint.id = dev;
        size_t n_q = 0;
        auto flush = [&]() -> bool {
            if (n_q == 0) return true;
            if (n_q == 1 || kv_batch_disabled.load(std::memory_order_relaxed)) {
                for (size_t i = 0; i < n_q; ++i) {
                    if (cudaMemcpyAsync(dsts[i], srcs[i], sizes[i], cudaMemcpyDefault, stream) != cudaSuccess) {
                        err = std::string("prefill: sparse-union KV stage copy failed: ") +
                              cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                }
                n_q = 0;
                return true;
            }
            size_t first = 0;
            const cudaError_t e = cudaMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), n_q,
                                                       &attr, &first, 1, stream);
            if (e == cudaSuccess) {
                n_q = 0;
                return true;
            }
            (void) cudaGetLastError();
            if (!kv_batch_disabled.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "slenderengine prefill: sparse-union KV batch copy fell back to cudaMemcpyAsync (%s)\n",
                             cudaGetErrorString(e));
            }
            for (size_t i = 0; i < n_q; ++i) {
                if (cudaMemcpyAsync(dsts[i], srcs[i], sizes[i], cudaMemcpyDefault, stream) != cudaSuccess) {
                    err = std::string("prefill: sparse-union KV stage copy failed: ") +
                          cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            }
            n_q = 0;
            return true;
        };
        for (int a = 0; a < r.n; ++a) {
            for (const auto& run : runs) {
                dsts[n_q] = r.dst[a] + (size_t) run.first * r.len[a];
                srcs[n_q] = r.src[a] + (size_t) run.first * r.len[a];
                sizes[n_q] = (size_t) run.second * r.len[a];
                if (++n_q == kCap && !flush()) return false;
            }
        }
        return flush();
    }
#endif
    (void) total_ops;
    for (int a = 0; a < r.n; ++a) {
        for (const auto& run : runs) {
            const size_t off = (size_t) run.first * r.len[a];
            const size_t sz = (size_t) run.second * r.len[a];
            if (cudaMemcpyAsync(r.dst[a] + off, r.src[a] + off, sz, cudaMemcpyDefault, stream) != cudaSuccess) {
                err = std::string("prefill: sparse-union KV stage copy failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
    }
    return true;
}

struct SparseKvStats {
    int64_t layers = 0;
    int64_t staged_blocks = 0;
    int64_t full_blocks = 0;
    uint64_t staged_bytes = 0;
    uint64_t full_bytes = 0;
};

template <typename ImplT>
bool kv_stage_sparse_union(ImplT& m, const slender::kernels::KvHostPools& host, int fmt, int64_t p0, int64_t T,
                           const slender::kernels::QsaShapes& s, cudaStream_t cs, std::vector<uint8_t>* staged_bitmap,
                           SparseKvStats& skv, std::string& err) {
    const int64_t page_sz = (std::max)(s.page_size, int64_t{1});
    const int64_t n_prefix_complete = p0 / page_sz;
    if (n_prefix_complete <= 0 || T <= 0 || m.cap <= 0) return true;
    const size_t n_ids = (size_t) T * (size_t) m.cap;
    int32_t* const sel_h = m.ensure_kv_sel_host(n_ids);
    if (sel_h == nullptr ||
        cudaMemcpyAsync(sel_h, m.sel_ids, n_ids * sizeof(int32_t), cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
        cudaStreamSynchronize(cs) != cudaSuccess) {
        err = std::string("prefill: sparse-union KV selection readback failed: ") +
              cudaGetErrorString(cudaGetLastError());
        return false;
    }
    m.kv_sparse_need.assign((size_t) n_prefix_complete, 0);
    uint8_t* const need = m.kv_sparse_need.data();
    for (int64_t t = 0; t < T; ++t) {
        const int64_t w = (std::min<int64_t>)(
            m.cap, (int64_t) m.steps_host[(size_t) t * slender::kernels::kStepCount + slender::kernels::kStepWidth]);
        const int32_t* row = sel_h + (size_t) t * (size_t) m.cap;
        for (int64_t j = 0; j < w; ++j) {
            const int32_t cell = row[j];
            if (cell < 0) continue;
            const int64_t blk = (int64_t) cell / page_sz;
            if (blk < n_prefix_complete) need[(size_t) blk] = 1;
        }
    }
    int64_t n_need = 0;
    if (staged_bitmap != nullptr) {
        if ((int64_t) staged_bitmap->size() < n_prefix_complete) staged_bitmap->resize((size_t) n_prefix_complete, 0);
        const uint8_t* const already = staged_bitmap->data();
        for (int64_t b = 0; b < n_prefix_complete; ++b) {
            if (already[(size_t) b]) need[(size_t) b] = 0;
            else if (need[(size_t) b]) ++n_need;
        }
    } else {
        for (int64_t b = 0; b < n_prefix_complete; ++b) n_need += need[(size_t) b];
    }
    const uint64_t blk_bytes = slender::kernels::kv_block_bytes(s, fmt);
    skv.layers += 1;
    skv.full_blocks += n_prefix_complete;
    skv.full_bytes += (uint64_t) n_prefix_complete * blk_bytes;
    if (n_need == 0) return true;
    // Adaptive fallback: if >= 50% of prefix blocks are referenced (less than 2x savings), stage contiguously at
    // full bulk PCIe bandwidth instead of issuing fragmented small copies.
    if (staged_bitmap == nullptr && n_need * 2 >= n_prefix_complete) {
        slender::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), host, fmt, n_prefix_complete, s, cs);
        skv.staged_blocks += n_prefix_complete;
        skv.staged_bytes += (uint64_t) n_prefix_complete * blk_bytes;
        return true;
    }
    // Coalesce strictly contiguous needed blocks into maximal runs within each 16K LazyHostKv slice (zero gap bloat,
    // 100% 0-ULP bit-exact).
    const int64_t slice_blocks = (std::max)(int64_t{1}, int64_t{16384} / page_sz);
    std::vector<std::pair<int64_t, int64_t>> runs;
    runs.reserve(512);
    int64_t staged_blocks = 0;
    for (int64_t sl0 = 0; sl0 < n_prefix_complete; sl0 += slice_blocks) {
        const int64_t sl1 = (std::min)(n_prefix_complete, sl0 + slice_blocks);
        int64_t b = sl0;
        while (b < sl1) {
            while (b < sl1 && !need[(size_t) b]) ++b;
            if (b >= sl1) break;
            const int64_t r0 = b;
            while (b < sl1 && need[(size_t) b]) ++b;
            const int64_t r1 = b;
            runs.emplace_back(r0, r1 - r0);
            staged_blocks += (r1 - r0);
            if (staged_bitmap != nullptr) {
                std::fill(staged_bitmap->begin() + r0, staged_bitmap->begin() + r1, uint8_t{1});
            }
        }
    }
    if (!kv_stage_block_runs(m.stage, host, fmt, runs, s, cs, err)) return false;
    skv.staged_blocks += staged_blocks;
    skv.staged_bytes += (uint64_t) staged_blocks * blk_bytes;
    return true;
}
}  // namespace

Prefill::Prefill() : impl_(new Impl) {}
Prefill::~Prefill() {
    clear_taps();
    release();
}

bool Prefill::reserve_taps(const std::vector<int>& layers, int64_t cap_rows, int64_t n_embd, std::string& err, bool block_input) {
#if defined(SLENDER_HAVE_DFLASH2)
    tap_layers_ = layers;
    tap_cap_ = cap_rows;
    tap_block_ = block_input;
    if (tap_dev_ != nullptr) return true;
    const auto style = block_input ? slender::core::tap_plan::Style::BlockInput : slender::core::tap_plan::Style::Output;
    size_t mine = 0;   // a layer split's stage keeps the taps of the layers it runs (the others arrive from the other stages)
    for (int r : layers) {
        if (r < 0) continue;
        const int l = slender::core::tap_plan::layer_of(r, style);
        if (l >= stage_lb_ && (stage_le_ < 0 || l < stage_le_)) ++mine;
    }
    if (mine == 0) return true;
    if (cudaMalloc((void**) &tap_dev_, (size_t) cap_rows * mine * (size_t) n_embd * 4) != cudaSuccess) {
        (void) cudaGetLastError();
        tap_dev_ = nullptr;
        err = "the prompt staging of the DFlash2 taps does not fit in VRAM";
        return false;
    }
    return true;
#else
    (void) layers; (void) cap_rows; (void) n_embd; (void) block_input;
    err = "no DFlash2 in this build";
    return false;
#endif
}

void Prefill::clear_taps() {
    if (tap_dev_ != nullptr) {
        cudaFree(tap_dev_);
        tap_dev_ = nullptr;
    }
    tap_layers_.clear();
    on_taps = nullptr;
}

void Prefill::reset() {
    release();
    impl_.reset(new Impl);
    stats_ = PrefillStats{};
    last_prompt_counts_.clear();
    hand_p2p_ = false;
    hand_p2p_ready_ = nullptr;
    hand_p2p_consumed_ = nullptr;
}

void Prefill::release() {
    if (!impl_) return;
    impl_->hand_worker.reset();   // idle here (run drains the chain before it returns); joins its thread
    if (impl_->cs) cudaStreamSynchronize(impl_->cs);
    if (impl_->copy) cudaStreamSynchronize(impl_->copy);
    if (impl_->kv_copy) cudaStreamSynchronize(impl_->kv_copy);
    if (impl_->ple_copy) (void) cudaStreamSynchronize(impl_->ple_copy);
    if (impl_->cpu_x_stream) (void) cudaStreamSynchronize(impl_->cpu_x_stream);
    for (int i = 0; i < RING_MAX; ++i) {
        if (impl_->copied[i]) cudaEventDestroy(impl_->copied[i]);
        if (impl_->used[i]) cudaEventDestroy(impl_->used[i]);
    }
    if (impl_->p2p_pool) {
        impl_->p2p_pool->close();
        impl_->p2p_pool.reset();
    }
    if (impl_->p2p_dst_dev >= 0) {
        const core::OnDevice on_dst(impl_->p2p_dst_dev);
        for (int b = 0; b < 2; ++b) {
            if (impl_->p2p_hand[b]) { cudaFree(impl_->p2p_hand[b]); impl_->p2p_hand[b] = nullptr; }
            if (impl_->p2p_consumed[b]) { cudaEventDestroy(impl_->p2p_consumed[b]); impl_->p2p_consumed[b] = nullptr; }
        }
        impl_->p2p_dst_dev = -1;
        impl_->p2p_hand_rows = 0;
    }
    if (impl_->device >= 0) {
        const core::OnDevice on_src(impl_->device);
        if (impl_->p2p_cs) { (void) cudaStreamSynchronize(impl_->p2p_cs); cudaStreamDestroy(impl_->p2p_cs); impl_->p2p_cs = nullptr; }
        if (impl_->p2p_send_buf) { cudaFree(impl_->p2p_send_buf); impl_->p2p_send_buf = nullptr; }
        if (impl_->p2p_send_free) { cudaEventDestroy(impl_->p2p_send_free); impl_->p2p_send_free = nullptr; }
        for (int b = 0; b < 2; ++b) {
            if (impl_->p2p_send_ev[b]) { cudaEventDestroy(impl_->p2p_send_ev[b]); impl_->p2p_send_ev[b] = nullptr; }
            if (impl_->p2p_ready[b]) { cudaEventDestroy(impl_->p2p_ready[b]); impl_->p2p_ready[b] = nullptr; }
            if (impl_->p2p_compute_done[b]) { cudaEventDestroy(impl_->p2p_compute_done[b]); impl_->p2p_compute_done[b] = nullptr; }
        }
        impl_->p2p_send_free_live = false;
        impl_->p2p_direct_ok = false;
        impl_->p2p_hand_tried = false;
    }
    for (int b = 0; b < 2; ++b) {
        if (impl_->hand[b]) slender::platform::numa_free_pinned(impl_->hand[b], impl_->hand_bytes);
        if (impl_->hand_done[b]) cudaEventDestroy(impl_->hand_done[b]);
        for (cudaEvent_t& e : impl_->hand_ev[b])
            if (e) cudaEventDestroy(e);
        if (impl_->ple_copied[b]) cudaEventDestroy(impl_->ple_copied[b]);
        if (impl_->ple_raw_free[b]) (void) cudaEventDestroy(impl_->ple_raw_free[b]);
        if (impl_->ple_super_done[b]) (void) cudaEventDestroy(impl_->ple_super_done[b]);
        impl_->free_ple_emb_host(b);
        impl_->free_ple_super_host(b);
        impl_->ple_gather_stage[b].clear();
        if (impl_->ple_raw_dev[b]) { (void) cudaFree(impl_->ple_raw_dev[b]); impl_->ple_raw_dev[b] = nullptr; }
    }
    impl_->ple_raw_dev_bytes = 0;
    if (impl_->kv_sel_host != nullptr && impl_->kv_sel_pageable.empty()) {
        (void) cudaFreeHost(impl_->kv_sel_host);
    }
    impl_->kv_sel_host = nullptr;
    impl_->kv_sel_host_n = 0;
    impl_->kv_sel_pageable.clear();
    impl_->kv_sparse_need.clear();
    if (impl_->copy) cudaStreamDestroy(impl_->copy);
    if (impl_->kv_copy) cudaStreamDestroy(impl_->kv_copy);
    if (impl_->ple_copy) (void) cudaStreamDestroy(impl_->ple_copy);
    if (impl_->kv_released) cudaEventDestroy(impl_->kv_released);
    if (impl_->kv_ready) cudaEventDestroy(impl_->kv_ready);
    if (impl_->kv_unstage_start) cudaEventDestroy(impl_->kv_unstage_start);
    if (impl_->kv_unstage_done) cudaEventDestroy(impl_->kv_unstage_done);
    if (impl_->grp_host) cudaFreeHost(impl_->grp_host);
    if (impl_->lm.dev) cudaFree(impl_->lm.dev);
    if (impl_->lm.R_host) slender::platform::numa_free_pinned(impl_->lm.R_host, impl_->lm.R_host_n * 4);
    if (impl_->lm.tab_host) slender::platform::numa_free_pinned(impl_->lm.tab_host, impl_->lm.tab_host_n * 4);
    if (impl_->lm.idsw_host) slender::platform::numa_free_pinned(impl_->lm.idsw_host, impl_->lm.idsw_host_n * 4);
    if (impl_->lm.cnt_host) slender::platform::numa_free_pinned(impl_->lm.cnt_host, impl_->lm.cnt_host_n * 4);
    for (int b = 0; b < 2; ++b)
        if (impl_->lm.bounds_host[b]) slender::platform::numa_free_pinned(impl_->lm.bounds_host[b], impl_->lm.bounds_host_n[b] * 4);
    for (int b = 0; b < 2; ++b)
        for (cudaEvent_t e : {impl_->lm.ev_in[b], impl_->lm.ev_done[b], impl_->lm.ev_out[b]})
            if (e) cudaEventDestroy(e);
    impl_->steps_up.release();
    impl_->tok_up.release();
    impl_->up_ring.release();
    for (float* p : {impl_->cpu_x, impl_->cpu_rows, impl_->cpu_ones})
        if (p) cudaFreeHost(p);
    if (impl_->cpu_x_stream) { (void) cudaStreamDestroy(impl_->cpu_x_stream); impl_->cpu_x_stream = nullptr; }
    if (impl_->cpu_x_ready) { (void) cudaEventDestroy(impl_->cpu_x_ready); impl_->cpu_x_ready = nullptr; }
    if (impl_->cpu_x_done) { (void) cudaEventDestroy(impl_->cpu_x_done); impl_->cpu_x_done = nullptr; }
    for (cudaEvent_t e : impl_->cpu_ev)
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : impl_->cpu_wall)
        if (e) cudaEventDestroy(e);
    if (impl_->pf_lora_h) { cudaFree(impl_->pf_lora_h); impl_->pf_lora_h = nullptr; impl_->pf_lora_h_bytes = 0; }
    if (impl_->pf_lora_eids) { cudaFree(impl_->pf_lora_eids); impl_->pf_lora_eids = nullptr; impl_->pf_lora_eids_cap = 0; }
    for (void* p : impl_->owned) cudaFree(p);
}

void* Prefill::cublas_handle() const {
    return impl_ ? impl_->gemm.cublas_handle() : nullptr;
}

void Prefill::set_lora(const core::LoraSet* lora) {
    lora_ = (lora != nullptr && !lora->empty()) ? lora : nullptr;
    if (next_ != nullptr) next_->set_lora(lora);
}

namespace {
constexpr int64_t GEMM_SCRATCH = 32ll << 20;        // FP16 elements for the largest dequantized dense weight
constexpr size_t GEMM_WS = 32u << 20;               // cuBLAS workspace
int64_t gemm_scratch_elems(int64_t chunk, int device = -1) {
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_GPU_METAL)
    static const int64_t env_mib = [] {
        const char* v = std::getenv("SLENDER_GEMM_SCRATCH_MIB");
        return v && v[0] != '\0' ? (int64_t) std::atoll(v) : (int64_t) -1;
    }();
    if (env_mib > 0) return (std::max)(GEMM_SCRATCH, (env_mib << 20) / 2);
    // For T > 8192 (16K..32K chunks on >13 GiB sm_80+ cards), 64 MiB (32M FP16) forces 2-slice activation
    // re-quantization on K=6144 at 16K (120 MiB) and K=2560 at 32K (100 MiB, breaking act_cache across Q/K/V,
    // QKV/Z/BA, and sh_gate/sh_up). 128 MiB (64M FP16) fits both in one slice. For <=13 GiB cards (e.g. 12 GB),
    // T <= 8192, and low-VRAM profiles (kv_stage_off), keep 64 MiB so decode expert-cache sizing is unchanged.
    if (env_mib != 0 && chunk > 8192 && !kv_stage_off() && slender::kernels::q8tc::available(device)) {
        static std::atomic<int8_t> big_vram[32];   // 0 unknown, 1 > 13 GiB, 2 <= 13 GiB
        int dev = device;
        if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            dev = -1;
        }
        bool large_card = false;
        if (dev >= 0 && dev < 32) {
            int8_t known = big_vram[dev].load(std::memory_order_relaxed);
            if (known == 0) {
                cudaDeviceProp prop{};
                if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
                    known = prop.totalGlobalMem > (13ull << 30) ? 1 : 2;
                } else {
                    (void) cudaGetLastError();
                    known = 2;
                }
                big_vram[dev].store(known, std::memory_order_relaxed);
            }
            large_card = (known == 1);
        } else if (dev >= 32) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
                large_card = prop.totalGlobalMem > (13ull << 30);
            } else {
                (void) cudaGetLastError();
            }
        }
        if (large_card) return 64ll << 20;
    }
#else
    (void) chunk;
    (void) device;
#endif
    return GEMM_SCRATCH;
}

// THE ATTENTION HALF AND THE MoE HALF SHARE THEIR BUFFERS.  A layer runs its attention (GDN or QSA), writes it back
// into the residual, and only then its MoE, so the three sets of scratch are never live at once: one region the size
// of the largest holds them all.  That is ~260 KB of the ~680 KB a prompt token cost - which is what lets a chunk
// grow (every expert is streamed once per chunk, so a bigger chunk streams fewer bytes per token).  The sizes are
// counted with the same `take` sequence `init` uses; a mismatch makes `init` fail with "do not fit", never overlap.
// F01: Direct weighted-scatter-add from Down-GEMM epilogue into acc[tok] (red.relaxed.gpu.global.add.f32).
// Default ON on CUDA when --deterministic is NOT active; SLENDER_PF_DIRECT_SCATTER=0 disables (A/B).
bool pf_direct_scatter_enabled() {
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
    return false;
#else
    const char* v = std::getenv("SLENDER_PF_DIRECT_SCATTER");
    if (v != nullptr && v[0] != '\0' && std::atoi(v) == 0) return false;
    const char* det = std::getenv("SLENDER_DETERMINISTIC");
    if (det != nullptr && det[0] != '\0' && std::atoi(det) != 0) return false;
    return true;
#endif
}

// F01: On CUDA sm_80+ with fused FP32/TC WY GDN active (T >= 32) and !KVA, gdn_fp32_wy_launch never touches m.hbuf.
// Keep 32 rows (~1 MiB) for T < 32 tail chunks instead of T * C * 4 (256 MiB at T=8192).
size_t gdn_hbuf_rows(size_t T, int device = -1) {
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    if (T > 32 && !kva_config().on && gdn_conv_recurrence_fused_will_run(32, 0, false)) {
        int dev = device;
        if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            dev = -1;
        }
        if (dev >= 0) {
            int maj = 0;
            if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
                if (slender::cc_major_of(maj) >= 8) return 32;
            } else {
                (void) cudaGetLastError();
            }
        }
    }
#else
    (void) device;
#endif
    return T;
}

uint64_t gdn_set_bytes(size_t T, int device = -1) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * C, ok); a.take<float>(T * ZV, ok); a.take<float>(T * 2 * HV, ok); a.take<float>(T * HV, ok);
    a.take<float>(T * HV, ok); a.take<float>(gdn_hbuf_rows(T, device) * C, ok); a.take<float>(T * ZV, ok);
    a.take<uint16_t>(T * (ZV + (pf_pad() ? ZV_PAD : 0)), ok);
    return a.used;
}
uint64_t qsa_set_bytes(size_t T, int64_t cap, int64_t max_blocks, int64_t sel_batch, int64_t attn_batch,
                       const slender::kernels::QsaShapes& s) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * 512, ok); a.take<float>(T * 512, ok); a.take<float>(T * QFDIM, ok); a.take<float>(T * QDIM, ok);
    a.take<float>(T * 128, ok); a.take<float>(T * 512, ok); a.take<float>(T * QDIM, ok);
    a.take<uint16_t>(T * (QDIM + (pf_pad() ? ZV_PAD : 0)), ok);
    a.take<int32_t>(T * (size_t) cap, ok);
    a.take<float>((size_t) sel_batch * (size_t) max_blocks, ok);
    a.take<float>((size_t) attn_batch * slender::kernels::qsa_decode_attn_scratch_floats(cap, s), ok);
    return a.used;
}
// Step 2b: which layers' experts go through MMQ (both weight types covered; the Slender Q2_0 pack always - its blob
// is converted to GGUF Q2_0 blocks on the gather), whether any layer keeps the FP16 path (IQ1_M), and the largest
// gate/up and down matrices a group buffer slot holds.  SLENDER_PREFILL_MMQ=0: the FP16 path everywhere (the A/B).
constexpr int MMQ_GROUP = 16;                  // experts per MMQ launch (the gather is per expert, as blobs arrive)
// MMQ reads up to one 256-value tile past a matrix's last row when the row length is not a multiple of it (the down
// product: 640 values).  Those bytes meet zero activations, which is harmless only if they decode to finite numbers -
// llama.cpp zero-pads after every tensor, and so does a group buffer: this many zeroed bytes follow its last expert.
constexpr size_t MMQ_TAIL = 4096;
struct MmqPlan {
    bool any = false, fallback = true;
    std::vector<char> layer;                   // per layer: MMQ
    std::vector<char> wmma_only;               // per layer: in the MMQ grouping for the WMMA tiles only (pf_wmma: IQ1_M)
    std::vector<char> fo;                      // per layer: no MMQ here but the native fused kernels cover its formats
                                               // (gfx11: UD-Q4_K_XL's Q4_K / Q5_K and Q5_1 / Q8_0 experts, SLENDER_PF_FUSED=1)
    size_t gu_max = 0, d_max = 0;
    // SLENDER_MMQ_DIRECT=1: per layer, whether resident experts are read in their cache slots (pointer-table MMQ),
    // and the bytes the down product reads past its matrix there (zeroed in the slot's guard before each group)
    std::vector<char> direct;
    std::vector<uint32_t> d_over;
    // SLENDER_MMQ_GROUP_SORT=1 (without SLENDER_MMQ_RESIDENT_SORT_NE): per MMQ layer, whether both products' 16-expert
    // launches run whole tiles on every visible GPU (mmq::whole_tiles), so its full groups may be taken in row-count order
    std::vector<char> group_sort;
};
// Volta (sm_70): MMQ runs on dp4a there (no int8 tensor cores).  pf_wmma_on(device): per-device Tensor-Core WMMA
// grouped expert prefill (slender::kernels::gemm_iq_f16_grouped: each weight superblock dequantized once into shared
// memory, FP16 activations, FP32 sums).  Per-device so mixed Volta (sm_70) + Pascal (sm_60) rigs run PF_WMMA on
// V100 stages while P100 stages cleanly stay on non-WMMA paths.
int resolve_pf_device(int device) {
#if defined(__HIPCC__) || defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
    return (device >= 0 && device < 64) ? device : 0;
#else
    if (device < 0) {
        if (cudaGetDevice(&device) != cudaSuccess) {
            (void) cudaGetLastError();
            device = 0;
        }
    }
    return (device >= 0 && device < 64) ? device : 0;
#endif
}

bool pf_wmma_on(int device = -1) {
#if defined(__HIPCC__) || defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
    (void) device;
    return false;
#else
    const int d = resolve_pf_device(device);
    static int cached_cc[64] = {};   // 0 = unknown, >0 = emaj * 10 + emin + 1, -1 = query failed
    int c = cached_cc[d];
    if (c == 0) {
        int maj = 0, min = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess) {
            const int emaj = slender::cc_major_of(maj), emin = slender::cc_minor_of(min);
            c = emaj * 10 + emin + 1;
        } else {
            (void) cudaGetLastError();
            c = -1;
        }
        cached_cc[d] = c;
    }
    if (c <= 0) return false;
    const int emaj = (c - 1) / 10, emin = (c - 1) % 10;
    return slender::prefill::pf_wmma_enabled_for_cc(slender::env_get("PF_WMMA"), emaj, emin, slender::qwen_defaults_026());
#endif
}
// Whether gemm_iq_f16_grouped covers a native layer's gate/up (n_out = 2*n_ff, K = n_embd) and down (n_out = n_embd, K = n_ff).
// Q2_0 (42) and IQ4_NL (20) have WK=128 paths (K % 128 == 0, e.g. n_ff = 640); every other dq_dispatch type (iq_supported:
// IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0, ...) uses the WK=256 superblock path (K % 256 == 0, e.g. n_embd = 2048, n_ff = 512).
bool wmma_layer_fits(int gt, int dt, int64_t n_embd, int64_t n_ff, size_t tail_off) {
    if (tail_off != 0 || n_embd <= 0 || n_ff <= 0 || n_embd % 128 != 0 || (2 * n_ff) % 128 != 0) return false;
    auto ok = [](int t, int64_t k) {
        const bool small_k = (t == 42 || t == 20);
        if (small_k ? (k % 128 != 0) : (k % 256 != 0 || !slender::kernels::iq_supported(t))) return false;
        return slender::kernels::iq_row_bytes(t, k) > 0;
    };
    return ok(gt, n_embd) && ok(dt, n_ff);
}
const MmqPlan& mmq_plan(int device = -1) {
    struct CachedPlan {
        MmqPlan plan;
        bool built = false;
        bool cached_native = false;
        bool cached_mixed = false;
        bool cached_exl3 = false;
        bool cached_wmma = false;
        int64_t cached_layers = -1, cached_n = -1, cached_ff = -1;
        size_t cached_fmt_sz = 0;
    };
    static std::mutex mu;
    static CachedPlan slots[64];
    const int d = resolve_pf_device(device);
    const bool wmma_d = pf_wmma_on(d);
    const auto& lay = slender::kernels::cpu::expert_layout();
    const int64_t n_embd = (lay.native && !lay.fmt.empty() && lay.fmt[0].n_embd > 0) ? lay.fmt[0].n_embd : N;
    const int64_t n_ff = (lay.native && !lay.fmt.empty() && lay.fmt[0].n_ff > 0) ? lay.fmt[0].n_ff : FF;
    const int64_t n_ff2 = 2 * n_ff;
    const int64_t layers = lay.native ? (int64_t) lay.fmt.size() : lay.n_layers;
    std::lock_guard<std::mutex> lk(mu);
    CachedPlan& cp = slots[d];
    if (cp.built && cp.cached_native == lay.native && cp.cached_mixed == lay.mixed_experts &&
        cp.cached_exl3 == lay.has_exl3 && cp.cached_wmma == wmma_d && cp.cached_layers == layers &&
        cp.cached_fmt_sz == lay.fmt.size() && cp.cached_n == n_embd && cp.cached_ff == n_ff)
        return cp.plan;
    MmqPlan p;
    const char* env = std::getenv("SLENDER_PREFILL_MMQ");
    const bool on = mmq::built() && !lay.mixed_experts && (env == nullptr || std::atoi(env) != 0);
    p.layer.assign((size_t) (std::max)(layers, int64_t{0}), 0);
    p.fo.assign(p.layer.size(), 0);
    p.wmma_only.assign(p.layer.size(), 0);
    p.fallback = !on || layers <= 0;
    if (lay.mixed_experts && lay.native && fused::built() && fused_nat_geom(n_embd, n_ff)) {
        for (int64_t l = 0; l < layers; ++l) {
            if (layer_fused_native_ok(lay, l, (int) n_embd, (int) n_ff)) {
                p.fo[(size_t) l] = 1;
                p.any = true;
            }
        }
    }
    for (int64_t l = 0; on && l < layers; ++l) {
        if (lay.native && (lay.fmt[(size_t) l].mixed_gu() || lay.is_exl3_layer(l))) {
            // Mixed gate_type != up_type or EXL3 trellis layer: use the FP16 dequant/reconstruct + GEMM path.
            p.fallback = true;
            continue;
        }
        const int gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42, dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
        // #420: a tile on every GPU for these shapes (gate+up: 2*n_ff rows, down: n_embd rows), else the FP16 path
        if (!mmq::fits(gt, n_ff2) || !mmq::fits(dt, n_embd)) {
            // pf_wmma: a format dq_dispatch takes (IQ1_M, Q2_0/IQ4_NL down, or any iq_supported format with K % 256 == 0) rides the MMQ grouping on WMMA tiles
            if (wmma_d && lay.native && wmma_layer_fits(gt, dt, n_embd, n_ff, lay.fmt[(size_t) l].tail_off)) {
                p.layer[(size_t) l] = 1;
                p.wmma_only[(size_t) l] = 1;
                p.any = true;
                p.gu_max = (std::max)(p.gu_max, mmq::matrix_bytes(gt, n_ff2, n_embd));
                p.d_max = (std::max)(p.d_max, mmq::matrix_bytes(dt, n_embd, n_ff));
                continue;
            }
            p.fallback = true;
            // the fused path's buffers (Xq, H) exist for it; a chunk it does not take (a small one) keeps the FP16 path
            if (on && lay.native && fused_nat_geom(n_embd, n_ff) && fused_nat_types_ok(gt, dt, (int) n_embd, (int) n_ff)) { p.fo[(size_t) l] = 1; p.any = true; }
            continue;
        }
        p.layer[(size_t) l] = 1;
        p.any = true;
        p.gu_max = (std::max)(p.gu_max, mmq::matrix_bytes(gt, n_ff2, n_embd));
        p.d_max = (std::max)(p.d_max, mmq::matrix_bytes(dt, n_embd, n_ff));
    }
    // SLENDER_MMQ_DIRECT=1: a native layer's resident experts are read in place when the pointer-table MMQ covers
    // both products, gate/up reads nothing past its matrix, the down over-read fits the slot guard, and the blob
    // is exactly [gate | up | down] in MMQ's matrix sizes (the bytes a gather would copy)
    p.direct.assign(p.layer.size(), 0);
    p.d_over.assign(p.layer.size(), 0);
    if (on && lay.native && mmq::direct_mode() == 1) {
        int64_t nd = 0;
        for (int64_t l = 0; l < layers; ++l) {
            if (!p.layer[(size_t) l]) continue;
            const auto& f = lay.fmt[(size_t) l];
            const int gt = f.gu_type, dt = f.d_type;
            if (!mmq::tab_fits(gt, n_ff2) || !mmq::tab_fits(dt, n_embd)) continue;
            if (mmq::overread_bytes(gt, n_embd) != 0 || mmq::overread_bytes(dt, n_ff) > mmq::kSlotGuard) continue;
            if (f.up_off != mmq::matrix_bytes(gt, n_ff2, n_embd) / 2 || f.down_off != 2 * f.up_off) continue;
            if (mmq::matrix_bytes(dt, n_embd, n_ff) != f.bytes - f.down_off) continue;
            p.direct[(size_t) l] = 1;
            p.d_over[(size_t) l] = (uint32_t) mmq::overread_bytes(dt, n_ff);
            ++nd;
        }
        if (nd > 0)
            std::fprintf(stderr, "slenderengine: prompt MMQ reads experts in place via pointer table (SLENDER_MMQ_PTR_TABLE=1): %lld of %lld "
                                 "layers (SLENDER_MMQ_PTR_TABLE=0 disables)\n", (long long) nd, (long long) layers);
    }
    // the verdict depends only on the layer's formats and the visible GPUs: taken once here, not per chunk
    static const char* const group_sort_env = std::getenv("SLENDER_MMQ_GROUP_SORT");
    static const bool group_sort_on = group_sort_env == nullptr || std::atoi(group_sort_env) != 0;
    p.group_sort.assign(p.layer.size(), 0);
    if (on && group_sort_on && !detail::mmq_resident_sort_requested()) {
        int64_t ns = 0;
        for (int64_t l = 0; l < layers; ++l) {
            if (!p.layer[(size_t) l]) continue;
            const int gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42, dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
            p.group_sort[(size_t) l] = mmq::whole_tiles(gt, n_ff2, MMQ_GROUP) && mmq::whole_tiles(dt, n_embd, MMQ_GROUP);
            ns += p.group_sort[(size_t) l];
        }
        if (ns > 0 || group_sort_env != nullptr)
            std::fprintf(stderr, "slenderengine: prompt MMQ sorts the full expert groups (SLENDER_MMQ_GROUP_SORT=1): %lld of %lld "
                                 "layers\n", (long long) ns, (long long) layers);
    }
    cp.plan = std::move(p);
    cp.built = true;
    cp.cached_native = lay.native;
    cp.cached_mixed = lay.mixed_experts;
    cp.cached_exl3 = lay.has_exl3;
    cp.cached_wmma = wmma_d;
    cp.cached_layers = layers;
    cp.cached_fmt_sz = lay.fmt.size();
    cp.cached_n = n_embd;
    cp.cached_ff = n_ff;
    return cp.plan;
}
// the FP16 buffers (Xs, Hh): the FP16 path's, or pf_wmma's activations and down input
bool fp16_bufs(const MmqPlan& mp, int device = -1) { return mp.fallback || pf_wmma_on(device); }
// Fused EXL3 prefill reads m.mixed_h directly and computes weights on the fly (never touches m.Xs or m.dq_gu/m.dq_d).
bool need_fp16_xs(const MmqPlan& mp, int device = -1) { return fp16_bufs(mp, device) && !(all_exl3_fused(device) && share_keeps_own_kernels(1)); }
bool need_fp16_dq(const MmqPlan& mp, int device = -1) { return fp16_bufs(mp, device) && !(all_exl3_fused(device) && share_keeps_own_kernels(1)); }
// Sequential single-expert FP16 staging (e.g. EXL3 on HIP when fused EXL3 is unavailable): every layer runs the
// one-expert-at-a-time FP16 GEMM path, so m.GU and m.Hh only hold at most T rows at once instead of T * K (10x smaller).
bool fp16_single_bufs(const MmqPlan& mp, int device = -1) {
#if defined(SLENDER_HAVE_LORA)
    if (const core::LoraSet* al = core::active_lora(); al != nullptr && al->has_any_moe()) return false;
#endif
    if (std::getenv("SLENDER_DBG_NAN") != nullptr) return false;
    if (mp.any || pf_wmma_on(device) || all_exl3_fused(device)) return false;
    const slender::kernels::cpu::ExpertLayout& lay = slender::kernels::cpu::expert_layout();
    if (!lay.native || !lay.has_exl3 || lay.fmt.empty()) return false;
    const int64_t n_embd = lay.fmt[0].n_embd > 0 ? lay.fmt[0].n_embd : N;
    const int64_t n_ff = lay.fmt[0].n_ff > 0 ? lay.fmt[0].n_ff : FF;
    int prev_dev = -1;
    if (device >= 0) {
        int cur = -1;
        if (cudaGetDevice(&cur) == cudaSuccess && cur != device) {
            if (cudaSetDevice(device) == cudaSuccess) prev_dev = cur;
            else { (void) cudaGetLastError(); return false; }
        } else {
            (void) cudaGetLastError();
        }
    }
    const bool exl3_fz = slender::kernels::exl3_prefill_fused_enabled(n_embd, n_ff);
    if (prev_dev >= 0) (void) cudaSetDevice(prev_dev);
    return !exl3_fz;
}
// SLENDER_PF_GROUP_SCRATCH=1 (opt-in): on a layout whose every layer takes MMQ (no fused experts, no FP16 fallback or pf_wmma), the
// gate/up output, its SwiGLU and its q8_1 copy (GU, H, Hq) hold one expert group's rows instead of the whole chunk's:
// a group's products read them and are done with them before the next group starts, so the products and the bits are
// the ones of the chunk-sized buffers.  ~84 KB a token less, which lets a bigger chunk fit in the slots the prompt
// path borrows (fewer chunks: every streamed expert crosses PCIe fewer times per token).  A group whose rows pass the
// cap runs as sub-ranges of its experts (one expert holds at most T rows: a token routes to an expert once).
bool pf_group_scratch(int device = -1) {
    static const char* const env = std::getenv("SLENDER_PF_GROUP_SCRATCH");
    static const bool on = env == nullptr || std::atoi(env) != 0;
    if (!on) return false;
    const MmqPlan& mp = mmq_plan(device);
    const char* why = nullptr;
    if (!mp.any || fp16_bufs(mp, device)) why = "the prompt path runs the FP16 path or pf_wmma here, not MMQ";   // the FP16 path's or pf_wmma's buffers
    else for (char c : mp.layer) if (!c) { why = "a layer does not take MMQ"; break; }
    if (why == nullptr && ws::mode() != 0) why = "SLENDER_MMQ_WS is on (needs chunk-sized GU/Hq)";
    if (why == nullptr && (!core::peer_portable() || g_p2p_peer_hint.load(std::memory_order_relaxed))) {
        const slender::kernels::cpu::ExpertLayout& lay = slender::kernels::cpu::expert_layout();
        if (lay.native) {
            const bool nat_geom = fused_nat_geom(N, FF);
            for (int64_t l = 0; l < (int64_t) lay.fmt.size(); ++l) {
                const auto& f = lay.fmt[(size_t) l];
                if (f.had_gu || f.had_d) continue;
                const int fn = f.n_embd > 0 ? (int) f.n_embd : (int) N;
                const int fff = f.n_ff > 0 ? (int) f.n_ff : (int) FF;
                if ((nat_geom || fused_nat_geom(fn, fff)) && layer_fused_native_ok(lay, l, fn, fff)) {
                    why = "a layer can take the fused expert kernels";
                    break;
                }
#if defined(SLENDER_ENABLE_CUDA) && !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
                if (!f.mixed_gu() && !lay.has_cold(l) && nvfp4_tc::available() && nvfp4_tc::supported(fn, fff, f.gu_type, f.d_type)) {
                    why = "a layer can take the NVFP4 Tensor Core expert kernels";
                    break;
                }
#endif
            }
        } else if (N == 2560 && FF == 640 && fused::enabled()) {
            why = "a layer can take the fused expert kernels";
        }
    }
    if (why != nullptr && env != nullptr) {
        static bool said = false;
        if (!said) {
            said = true;
            std::fprintf(stderr, "slenderengine prefill: SLENDER_PF_GROUP_SCRATCH=1 is ignored: %s%s", why, "\n");
        }
    }
    return why == nullptr;
}
// one MMQ product range: experts [a, b) of the layer's order, and its relative bounds' offset in the bounds table
struct MoeRange { int32_t a, b, rel; };
// the rows one group's scratch holds: T (a single expert's most) plus three times a group's average
int64_t group_cap_rows(size_t T, int64_t n_expert) {
    // SLENDER_PF_GROUP_CAP=<rows> (a test knob, at least T): a smaller cap, so that most groups run as sub-ranges
    static const int64_t forced = [] { const char* v = std::getenv("SLENDER_PF_GROUP_CAP"); return v ? (int64_t) std::atoll(v) : 0; }();
    if (forced > 0) return std::max<int64_t>(forced, (int64_t) T);
    const int64_t avg = (int64_t) T * K * MMQ_GROUP / std::max<int64_t>(n_expert, 1);
    return ((int64_t) T + 3 * avg + 63) / 64 * 64;
}
// the bounds table's int32s: the absolute bounds, one relative table per group and, with SLENDER_PF_GROUP_SCRATCH, the
// relative tables of the sub-ranges of the groups that pass the cap (at most one per expert, each with an end entry)
size_t bounds_ints(int64_t n_expert, int device = -1) {
    return (size_t) (2 * (n_expert + n_expert / MMQ_GROUP + 2)) + (pf_group_scratch(device) ? (size_t) (3 * n_expert + 64) : 0);
}
// SLENDER_PF_HC_REGION=1 (opt-in): the hyper-connection read's scratch (xn16, lo, lo16, gated and the BF16x2 low halves) in the
// region the attention half and the MoE half share, as a fourth set: a half's read is done with it before that half's
// set is written, and the fused write at a half's end (gr_write_norm_rs: the next half's xn16) runs after the half's last
// region reader on the same stream.  The same kernels on the same values: the same bits.  ~63 KB a token outside the
// region less (the region already holds more than this set).
bool pf_hc_region() {
    static const bool on = [] { const char* v = std::getenv("SLENDER_PF_HC_REGION"); return v == nullptr || std::atoi(v) != 0; }();
    return on && !gr_unfused();
}
uint64_t hc_set_bytes(size_t T, bool f16_io) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<uint16_t>(T * (D + (hc_pad() ? XN_PAD : 0)), ok); a.take<float>(T * LR, ok); a.take<uint16_t>(T * LR, ok);
    a.take<float>(T * D, ok);
    if (bf16x2_hc(f16_io)) { a.take<uint16_t>(T * D, ok); a.take<uint16_t>(T * LR, ok); }
    return a.used;
}
// #136 P3: a layout whose chunks run the fused experts (SLENDER_PF_FUSED=1, the Q2_0 pack, a streamed chunk of
// stream_all_min() tokens or more).  Its GU, H and Xq hold only the fused path's grouping tables, int8 H and per-token
// int8 activations, and Hq nothing: ~100 KB a token less than MMQ's FP32 GU / H and per-slot q8_1 rows, which is what
// lets a bigger chunk or ring fit in the slots the prompt path borrows.  A last chunk below stream_all_min() still runs
// MMQ in the same buffers, so each keeps MMQ's size for stream_all_min() - 1 tokens.  `src`: the layout streams experts
// (Prefill::init got an ExpertSource; without one no chunk takes the streamed walk, so no chunk is fused).
bool fused_layout(size_t T, bool src, int device = -1) {
#if defined(SLENDER_HAVE_LORA)
    if (const core::LoraSet* al = core::active_lora(); al != nullptr && al->has_any_moe_gu()) {
        if (!imma2::moe_enabled() || !slender::kernels::cpu::expert_layout().native) return false;
    }
#endif
    if (all_exl3_fused(device)) return true;
    return src && fused_ring() && mmq_plan(device).any && ring_slots(T) > STAGE && (int64_t) T >= stream_all_min();
}
// The MoE buffers MMQ and the fused path share: GU and H in floats, Xq and Hq in bytes.  Without `fused` (the
// default): MMQ's, for T tokens.
struct MoeBufs { size_t gu, h, xq, hq; };
MoeBufs moe_bufs(size_t T, int64_t n_expert, bool fused, int64_t tail = -1, int device = -1) {
    if (fused && all_exl3_fused(device)) {
        // First-class EXL3 fused layout: m.GU holds only exl3_prefill_group / exl3_prefill_group_bounds tile tables
        // (+ staged bounds tail); m.H / m.Xq / m.Hq are unused (mp.any is false).
        const int ne = (int) (std::max<int64_t>)(n_expert, 1);
        const size_t grp_b = (slender::kernels::exl3_prefill_group_bytes((int64_t) (T * (size_t) K), ne) + 255u) & ~size_t(255u);
        const size_t bnd_b = (((size_t) ne + 1u) * sizeof(int32_t) + 255u) & ~size_t(255u);
        const size_t gu_floats = (grp_b + bnd_b + sizeof(float) - 1u) / sizeof(float);
        return {gu_floats, 0, 0, 0};
    }
    if (!fused && fp16_single_bufs(mmq_plan(device), device)) {
        // Sequential single-expert FP16 path (e.g., EXL3 on HIP): one expert processes <= T rows at a time.
        return {T * (size_t) FF2, 0, 0, 0};
    }
    if (!fused && pf_group_scratch(device)) {   // GU, H, Hq: one group's rows (Xq keeps every row; keep room for fz_staged too)
        const size_t gc = (size_t) group_cap_rows(T, n_expert);
        const bool fz_room = fused::built() && fused_nat_geom(N, FF);
        const size_t gu_min = fz_room ? (size_t) ((fused::group_bytes((int64_t) (T * K), (int) n_expert) + 3) / 4) : 0;
        const size_t h_min = fz_room ? (size_t) ((fused_nat_act_bytes((int64_t) (T * K), FF) + 3) / 4) : 0;
        const size_t xq_min = fz_room ? fused_nat_act_bytes((int64_t) T, N) : 0;
        return {(std::max)(gc * (size_t) FF2, gu_min),
                (std::max)(gc * (size_t) FF, h_min),
                (std::max)(mmq::q8_bytes((int64_t) (T * K), N), xq_min),
                mmq::q8_bytes((int64_t) gc, FF)};
    }
    if (!fused) return {T * (size_t) K * (size_t) FF2, T * (size_t) K * (size_t) FF, mmq::q8_bytes((int64_t) (T * K), N), mmq::q8_bytes((int64_t) (T * K), FF)};
    const int64_t floor_cap = (std::max)(int64_t{0}, stream_all_min() - 1);
    const int64_t tail_tokens = tail >= 0 ? (std::min)(tail, floor_cap) : floor_cap;
    const size_t ts = (size_t) (std::min)((int64_t) T, tail_tokens);   // MMQ's last small chunk (loan_rules.hpp)
    return {(std::max)(ts * (size_t) K * (size_t) FF2, (size_t) ((fused::group_bytes((int64_t) (T * K), (int) n_expert) + 3) / 4)),
            (std::max)(ts * (size_t) K * (size_t) FF, (size_t) ((fused_nat_act_bytes((int64_t) (T * K), FF) + 3) / 4)),
            (std::max)(mmq::q8_bytes((int64_t) (ts * K), N), fused_nat_act_bytes((int64_t) T, N)),
            mmq::q8_bytes((int64_t) (ts * K), FF)};
}
// F01: True when every MoE layer on this device executes via fused direct weighted-scatter-add
// (moe_fused_iq or exl3_prefill_fused) and m.Dm (T * K * N * 4 = 512 MiB at T=8192) is completely unused.
bool can_omit_dm(size_t T, bool fz, int device = -1) {
    (void) T;
    if (!fz || !pf_direct_scatter_enabled() || !share_keeps_own_kernels(1)) return false;
    if (core::peer_portable() || g_p2p_peer_hint.load(std::memory_order_relaxed)) return false;
    if (ws::mode() != 0) return false;
    if (std::getenv("SLENDER_DBG_NAN") != nullptr) return false;
    if (!staged_group_gather() || !staged_group_entry_on()) return false;
#if defined(SLENDER_HAVE_LORA)
    if (const core::LoraSet* al = core::active_lora(); al != nullptr && al->has_any_moe()) return false;
#endif
    const slender::kernels::cpu::ExpertLayout& lay = slender::kernels::cpu::expert_layout();
    if (!lay.native || lay.fmt.empty()) return false;
#if SLENDER_EXPERT_NIBBLE_BUILT
    for (size_t l = 0; l < lay.fmt.size(); ++l)
        if (core::nibble::layer((int64_t) l).on) return false;
#endif
    if (all_exl3_fused(device)) return true;
    if (!fused_nat_geom(N, FF)) return false;
    const MmqPlan& mp = mmq_plan(device);
    if (mp.layer.size() < lay.fmt.size()) return false;
    for (size_t l = 0; l < lay.fmt.size(); ++l) {
        const auto& f = lay.fmt[l];
        if (f.mixed_gu() || f.had_gu || f.had_d || f.tail_off != 0 || mmq::fp4_activations(f.gu_type)) return false;
        if (!mp.layer[l] && !mp.fo[l]) return false;
        if (l < mp.wmma_only.size() && mp.wmma_only[l]) return false;
        if (!layer_fused_native_ok(lay, (int64_t) l, (int) N, (int) FF)) return false;
    }
    return true;
}

uint64_t moe_set_bytes(size_t T, int64_t n_expert, bool fused, int64_t tail = -1, int device = -1,
                       int omit_dm_override = -1) {
    const MmqPlan& mp = mmq_plan(device);
    const MoeBufs mb = moe_bufs(T, n_expert, fused, tail, device);
    const bool omit_dm = (omit_dm_override >= 0) ? (omit_dm_override != 0) : can_omit_dm(T, fused, device);
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * n_expert, ok); a.take<float>(T * K, ok); a.take<int32_t>(T * K, ok); a.take<int32_t>(T * K, ok);
    a.take<int32_t>(T * K, ok);
    a.take<float>(T * K, ok);   // m.row_w (expert-sorted routing weights for direct scatter-add)
    if (need_fp16_xs(mp, device)) a.take<uint16_t>(T * K * N, ok);
    a.take<float>(mb.gu, ok);
    if (fp16_bufs(mp, device)) a.take<uint16_t>((fp16_single_bufs(mp, device) ? T : T * K) * FF, ok);
    if (!omit_dm) a.take<float>(T * K * N, ok);
    a.take<float>(T * FF, ok);
    a.take<float>(T * FF, ok); a.take<uint16_t>(T * FF, ok); a.take<float>(T * N, ok); a.take<float>(T, ok);
    if (mp.any) {
        a.take<uint8_t>(mb.xq, ok);
        a.take<float>(mb.h, ok);
        a.take<uint8_t>(mb.hq, ok);
        a.take<float>(T * K, ok); a.take<float>(T * K, ok); a.take<float>(MMQ_GROUP * 4, ok);
        a.take<float>(T * K, ok);
        // APR: the rotated copy of `mixed` for the MMQ path (carve's m.Xr) - it must be counted here too, or the MoE
        // set outgrows the region `carve` sizes from this, and `init` fails with "do not fit" at any chunk
        if (slender::kernels::cpu::hadamard_spec().any()) a.take<float>(T * N, ok);
    }
    return a.used;
}
}

// The first BF16 and the first FP16 GEMM of a process each pay a one-time library / code-object load in hipBLAS (1.2 s and
// 1.0 s on an R9700, hipBLASLt 1.2.0: SLENDER_COLD_TRACE), which the first prompt then carries (a 700-token prompt: 5.9 s,
// 3.5 s of it these).  One tiny product of each type, on a handle and stream of its own, moves that cost out of the first
// request; generate.cpp starts it on a thread before the expert arena loads, so it costs no start-up time, and
// Prefill::init waits for it.  The outputs go to scratch buffers of their own, so no later result changes.
// SLENDER_PREFILL_WARM=0 turns it off.
void warm_gemm_libraries(int device) {
    static const bool off = [] { const char* e = std::getenv("SLENDER_PREFILL_WARM"); return e != nullptr && e[0] == '0'; }();
    if (off) return;
#if defined(SLENDER_USE_HIP)
    // #3204: not when the process sees cards of more than one architecture (gfx1151 + gfx1201: prompts -25%); see
    // warm_policy.hpp.  SLENDER_PREFILL_WARM=1 asks for it anyway.
    static const bool arch_ok = [] {
        std::vector<std::string> archs;
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess) { (void) cudaGetLastError(); return true; }
        for (int i = 0; i < n && i < 32; ++i) {
            cudaDeviceProp p{};
            if (cudaGetDeviceProperties(&p, i) == cudaSuccess) archs.emplace_back(p.gcnArchName);
            else (void) cudaGetLastError();
        }
        const bool wanted = warm_gemm_wanted(archs, std::getenv("SLENDER_PREFILL_WARM"));
        if (!wanted)
            std::fprintf(stderr, "slenderengine prefill: no hipBLAS warm-up: the cards are of more than one architecture "
                                 "(it slows prompts there, #3204); the first prompt loads the libraries (SLENDER_PREFILL_WARM=1 asks for it)\n");
        return wanted;
    }();
    if (!arch_ok) return;
    static std::mutex mu;
    static unsigned done_mask = 0;   // per device: each card loads its own code objects
    if (device < 0 || device >= 32) return;
    std::lock_guard<std::mutex> lk(mu);
    if (done_mask & (1u << device)) return;
    done_mask |= 1u << device;
    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess) { (void) cudaGetLastError(); return; }
    if (prev != device && cudaSetDevice(device) != cudaSuccess) { (void) cudaGetLastError(); return; }
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int64_t T = 64, Nn = 64, K = 320;
    uint16_t *x = nullptr, *w = nullptr;
    float* y = nullptr;
    cudaStream_t st = nullptr;
    bool ok = cudaStreamCreate(&st) == cudaSuccess && cudaMalloc((void**) &x, (size_t) T * K * 2) == cudaSuccess &&
              cudaMalloc((void**) &w, (size_t) Nn * K * 2) == cudaSuccess && cudaMalloc((void**) &y, (size_t) T * Nn * 4) == cudaSuccess;
    if (ok) {
        Gemm gm;
        std::string err;
        ok = gm.init((void*) st, T * K, err);
        if (ok) {
            cudaMemsetAsync(x, 0, (size_t) T * K * 2, st);
            cudaMemsetAsync(w, 0, (size_t) Nn * K * 2, st);
            gm.bf16(x, w, y, T, Nn, K);
            gm.f16(x, w, y, T, Nn, K);
            cudaStreamSynchronize(st);
        }
    }
    (void) cudaGetLastError();
    if (x) cudaFree(x);
    if (w) cudaFree(w);
    if (y) cudaFree(y);
    if (st) cudaStreamDestroy(st);
    if (prev != device) cudaSetDevice(prev);
    if (ok)
        std::fprintf(stderr, "slenderengine prefill: warmed the BF16 and FP16 GEMM libraries on GPU %d in %.0f ms (SLENDER_PREFILL_WARM=0 skips)\n",
                     device, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
#elif !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    static std::mutex mu;
    static unsigned done_mask = 0;
    if (device < 0 || device >= 32) return;
    std::lock_guard<std::mutex> lk(mu);
    if (done_mask & (1u << device)) return;
    done_mask |= 1u << device;
    const auto t0 = std::chrono::steady_clock::now();
    if (Gemm::warm_cublas(device) && slender::env_verbose())
        std::fprintf(stderr, "slenderengine prefill: warmed cuBLAS on GPU %d in %.0f ms (SLENDER_PREFILL_WARM=0 skips)\n",
                     device, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
#else
    (void) device;
#endif
}

bool Prefill::init(const core::WeightTable& wt, const core::ModelGeometry& g, core::SessionState& ss,
                   core::ExpertSource* src, const core::ExpertCache* cache, const int32_t* host_res, int64_t chunk,
                   void* stream, std::string& err, void* borrow, uint64_t borrow_bytes, bool borrow_spill) {
    Impl& m = *impl_;
#if defined(SLENDER_GPU_METAL)
    (void) wt; (void) src; (void) cache; (void) host_res; (void) stream; (void) borrow;
    (void) borrow_bytes;
    m.T = chunk > 0 ? chunk : 1;
    return slender::metal_engine::window_ensure(g, ss, ss.qsa_states[ss.qsa_primary()].max_cells, err);
#endif
    m.wt = &wt; m.g = &g; m.ss = &ss; m.src = src; m.cache = cache; m.host_res = host_res;
    m.T = chunk; m.cs = (cudaStream_t) stream; m.stats = &stats_;
    pf_set_geom(g, ss.k);
    if (g.hc != HC || g.n_expert < 1 || ss.k < 1) {
        err = "prefill: geometry differs from the artifact's"; return false;
    }
    {   // a native pack's experts: this path's expert buffers and products (and so their Hadamard rotations) are
        // N wide in and FF wide in the middle; the sign vectors are looked up at the layout's own widths
        const slender::kernels::cpu::ExpertLayout& lay = slender::kernels::cpu::expert_layout();
        for (size_t l = 0; lay.native && l < lay.fmt.size(); ++l)
            if (lay.fmt[l].n_embd != N || lay.fmt[l].n_ff != FF) {
                err = "prefill: layer " + std::to_string(l) + "'s experts are " + std::to_string(lay.fmt[l].n_embd) +
                      " x " + std::to_string(lay.fmt[l].n_ff) + ", not the model's " + std::to_string(N) + " x " +
                      std::to_string(FF);
                return false;
            }
        // APR: the sign vectors on this device, once (hadamard_device_signs takes a mutex and, the first time per
        // device, cudaMallocs its copy): run_impl reads m.had_sx / m.had_sh
        m.had_sx.assign(lay.native ? lay.fmt.size() : 0, nullptr);
        m.had_sh.assign(m.had_sx.size(), nullptr);
        for (size_t l = 0; l < m.had_sx.size(); ++l) {
            if (lay.fmt[l].had_gu)
                m.had_sx[l] = slender::kernels::hadamard_device_signs(lay.fmt[l].gu_signs, (int) lay.fmt[l].n_embd);
            if (lay.fmt[l].had_d)
                m.had_sh[l] = slender::kernels::hadamard_device_signs(lay.fmt[l].d_signs, (int) lay.fmt[l].n_ff);
        }
    }
    cudaGetDevice(&m.device);
    if (stage_le_ < 0) stage_le_ = g.n_layers;
    if (stage_lb_ < 0 || stage_lb_ >= stage_le_ || stage_le_ > g.n_layers || (stage_le_ < g.n_layers) != (next_ != nullptr)) {
        err = "prefill: the stage's layer range is wrong";
        return false;
    }
    // the CPU share's staged-chunk limit, before the ring is sized below (a caller that sizes loans first armed it)
    arm_cpu_share(cpu_pool_ != nullptr);
    // SLENDER_DF2_ROOM_CHUNK: the host side (and m.T_max) is sized for the largest chunk a roomed relayout asks for
    const int64_t tmax = (std::max)(chunk, max_chunk_hint_);
    const int hand_numa = slender::platform::gpu_numa_node(m.device);
    m.hand_bytes = (size_t) tmax * D * 4;
    for (int b = 0; next_ != nullptr && b < 2; ++b)
        if (!m.hand[b] && slender::platform::numa_alloc_pinned((void**) &m.hand[b], m.hand_bytes, hand_numa, cudaHostRegisterPortable) != cudaSuccess) {
            err = "prefill: the layer split's hand-off buffers";
            return false;
        }
    if (next_ != nullptr && handoff_pipe_pieces() > 0 && m.hand_pieces == 0) {   // events only: no device memory
        bool ok = true;
        auto make = [](cudaEvent_t& e) { return e != nullptr || cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess; };
        for (int b = 0; b < 2; ++b) {   // (a retry after a failed init keeps the events it made)
            ok = ok && make(m.hand_done[b]);
            for (int i = 0; ok && i < handoff_pipe_pieces(); ++i) ok = make(m.hand_ev[b][i]);
        }
        if (!ok) { err = "prefill: the layer split's hand-off events (SLENDER_HANDOFF_PIPE)"; return false; }
        m.hand_pieces = handoff_pipe_pieces();
    }
    if (m.tok_dev == nullptr) {
        if (const cudaError_t e = cudaMalloc((void**) &m.tok_dev, (size_t) tmax * sizeof(int32_t)); e != cudaSuccess) {
            err = std::string("prefill: the token id buffer (") + cudaGetErrorString(e) + ")";
            return false;
        }
        m.owned.push_back(m.tok_dev);
        m.tok_host.resize((size_t) tmax);
        m.tok_up.init((size_t) tmax);
    }
    if (cudaStreamCreateWithFlags(&m.copy, cudaStreamNonBlocking) != cudaSuccess) { err = "prefill: copy stream"; return false; }
    const size_t T = (size_t) tmax;   // the host buffers below: the largest chunk (the device layout is `chunk`'s, carved at the end)
    m.T_max = tmax;
    m.borrowed = borrow != nullptr;
    m.borrow_spill = m.borrowed && borrow_spill;
    bool ok = true;
    // one-time: events, the stager, the host buffers (for the largest chunk), the identity page table
    for (int i = 0; i < ring_cap(); ++i) {
        if (cudaEventCreateWithFlags(&m.copied[i], cudaEventDisableTiming) != cudaSuccess) ok = false;
        if (cudaEventCreateWithFlags(&m.used[i], cudaEventDisableTiming) != cudaSuccess) ok = false;
    }
    if (!m.stager) {
        m.stager = std::make_unique<Stager>();
        const int hw = (int) std::thread::hardware_concurrency();
        const char* stv = std::getenv("SLENDER_STAGER_THREADS");   // D-5: the host copy threads of unpinned blobs
        // A GGUF read in place (UD-Q4_K_XL beyond its RAM budget): most of a chunk's blobs are page faults on the
        // SSD, so the copies need many reads in flight - 32 threads and a 128-deep ring read a 4K chunk in 29 s
        // instead of 71 s on an RTX 5070 / NVMe PC (4 threads, 16 deep: the defaults, kept for every other source)
        bool files = false;
        for (int64_t l = 0; src != nullptr && !files && l < g.n_layers; ++l)
            for (int64_t e = 0; !files && e < g.n_expert; ++e) files = src->transient(l, e);
        // #1353: ... but a source answers transient() for every blob it copies out of the GGUF, including the ones whose
        // pages are already in the page cache (a Q8 pack on a big-RAM box with a warm cache).  Those copies are memcpy
        // from RAM, where 32 threads and a 128-deep ring ran 4-7x slower than the defaults.  So ask the OS: the SSD
        // profile only when fewer than 90% of a sample of the blobs' pages are resident (-1: it cannot tell, keep it).
        if (files && !stv) {
            const char* ev = std::getenv("SLENDER_STAGER_SSD");   // 1 / 0: force the profile (A/B, support)
            if (ev != nullptr && ev[0] != '\0') files = ev[0] != '0';
            else if (const double warm = src->cached_share(256); warm >= 0.9) {
                files = false;
                std::fprintf(stderr, "prefill: the GGUF experts are %.0f%% in the page cache; the stager takes the RAM profile\n", warm * 100.0);
            }
        }
        // RAM-mode staging defaults: 8 threads / 64-deep ring on > 36 GiB RAM, 6 threads / 32-deep ring on <= 36 GiB RAM
        // (fast PCIe staging without bloating pinned host RAM); SLENDER_STAGER_THREADS / SLENDER_STAGER_RING override.
        const uint64_t host_ram = slender::platform::total_physical_memory();
        const bool big_ram = (host_ram == 0 || host_ram > (36ull << 30));
        const int ram_threads_cap = big_ram ? 8 : 6;
        const int ram_ring_def = big_ram ? 64 : 32;
        const int hw_cap = hw > 0 ? (std::max)(2, hw) : ram_threads_cap;
        const int threads = stv ? std::clamp(std::atoi(stv), 1, 32) : files ? 32
                          : (std::min)(ram_threads_cap, hw_cap);
        if (std::getenv("SLENDER_STAGER_RING") == nullptr) {
            m.stager->kRing = files ? (4 * threads) : ram_ring_def;
        }
        // pp-opt: with files, each thread claims runs of neighbouring blobs and reads them as one request (copy_blobs);
        // SLENDER_STAGER_BATCH=1 is the A/B arm (one blob per request, as before)
        {
            const char* bv = std::getenv("SLENDER_STAGER_BATCH");
            const int want = bv ? std::atoi(bv) : files ? 8 : 1;
            m.stager->batch = std::clamp(want, 1, Stager::kMaxBatch);
        }
        if (!m.stager->init((size_t) MAXBLOB(), threads)) ok = false;
        m.stager->batch = std::min(m.stager->batch, m.stager->kRing);
    }
    if (!m.warmer && src != nullptr && src->warms()) {
        const char* wv = std::getenv("SLENDER_PREFILL_WARM");
        if (wv != nullptr && std::atoi(wv) != 0) {
            m.warmer = std::make_unique<PrefillWarmer>(src);
            m.warm_prev.assign((size_t) g.n_layers, {});
            std::fprintf(stderr, "prefill: SLENDER_PREFILL_WARM=1: the per-layer walk warms this layer's and the next "
                                 "layer's file-tier experts\n");
        }
    }
    m.steps_host.resize(T * slender::kernels::kStepCount);
    m.steps_up.init(T * slender::kernels::kStepCount);
    // Pre-reserve all PinnedRing slots in one contiguous slab at init so lm_run/run_impl never call
    // cudaHostAlloc() under the global driver lock while lm_issuer is actively streaming experts on m.copy.
    (void) m.up_ring.reserve((size_t) (std::max)(T * slender::kernels::kStepCount, T * K) * sizeof(int32_t));
    m.ids_host.resize(T * K); m.slot_host.resize(T * K); m.src_host.resize(T * K); m.cnt.resize(m.g->n_expert); m.off.resize(m.g->n_expert + 1);
    {
        // the routing tables, the MMQ group bounds (bounds_ints: with SLENDER_PF_GROUP_SCRATCH, the sub-ranges' tables too);
        // SLENDER_MMQ_WS: the in-place offsets (n_expert int64) and the weight-stationary layers' chunks (4 int32 each,
        // 16-byte aligned)
        const size_t need = 3 * T * K + bounds_ints(m.g->n_expert, m.device) +
                            (ws::mode() != 0 ? 2 * (size_t) m.g->n_expert + 4 * ws::max_chunks((int64_t) T * K, m.g->n_expert) + 3 : 0);
        const char* gc = std::getenv("SLENDER_GROUP_COPY");
        if (m.grp_n < need && !(gc && gc[0] == '1')) {
            if (m.grp_host) cudaFreeHost(m.grp_host);
            m.grp_host = m.grp_dev = nullptr;
            m.grp_n = m.grp_tk = 0;
            void *h = nullptr, *d = nullptr;
            if (!force_pageable() &&
                cudaHostAlloc(&h, need * 4, cudaHostAllocMapped | (core::peer_portable() ? cudaHostAllocPortable : 0)) == cudaSuccess &&
                cudaHostGetDevicePointer(&d, h, 0) == cudaSuccess) {
                m.grp_host = (int32_t*) h;
                m.grp_dev = (int32_t*) d;
                m.grp_n = need;
                m.grp_tk = T * K;
            } else {                              // the copies, as before
                if (h) cudaFreeHost(h);
                cudaGetLastError();
            }
        }
    }
    const bool ple_can_compact =
        ple_compact_on() && ss.ple.table != nullptr && ss.ple.table->is_open() &&
        (ss.ple.table->format_id() == slender::kernels::PleFormat::IQ4_NL ||
         ss.ple.table->format_id() == slender::kernels::PleFormat::Q8_0 ||
         ss.ple.table->format_id() == slender::kernels::PleFormat::Q5_0);
    const size_t ple_rb = (ss.ple.table != nullptr && ss.ple.table->is_open())
                              ? (size_t) ss.ple.table->row_bytes()
                              : (size_t) slender::kernels::PLE_ROW_BYTES;
    const size_t ple_need = (size_t) T * slender::kernels::PLE_N_HEADS * ple_rb;
    if (ple_can_compact && ple_need > 0 && m.ple_raw_dev[0] == nullptr) {
        if (cudaMalloc((void**) &m.ple_raw_dev[0], ple_need) == cudaSuccess) {
            m.ple_raw_dev_bytes = ple_need;
            // Pillar F06: allocate second raw PLE staging buffer for zero-sync double-buffered GPU pipelining.
            // Falls back gracefully to single-buffered m.ple_raw_dev[0] if VRAM is tight.
            if (cudaMalloc((void**) &m.ple_raw_dev[1], ple_need) != cudaSuccess) {
                m.ple_raw_dev[1] = nullptr;
                (void) cudaGetLastError();
            }
        } else {
            m.ple_raw_dev[0] = nullptr;
            m.ple_raw_dev[1] = nullptr;
            m.ple_raw_dev_bytes = 0;
            (void) cudaGetLastError();
        }
    }
    const size_t init_ple_T = ss.ple.ready()
                                  ? (ple_can_compact ? (size_t) T : (std::min<size_t>)((size_t) T, 4096u))
                                  : 0u;
    const size_t init_ple_bytes = init_ple_T > 0 ? m.ple_host_need_bytes(init_ple_T, N, ss.ple.table) : 0u;
    for (int b = 0; b < 2; ++b) {
        if (init_ple_bytes > 0 && m.ple_emb_host_bytes[b] < init_ple_bytes) {
            m.ensure_ple_emb_host_bytes(b, init_ple_bytes);
        }
        if (!m.ple_copied[b] && cudaEventCreateWithFlags(&m.ple_copied[b], cudaEventDisableTiming) != cudaSuccess)
            ok = false;
        if (!m.ple_super_done[b] && cudaEventCreateWithFlags(&m.ple_super_done[b], cudaEventDisableTiming) != cudaSuccess)
            ok = false;
        m.ple_rows[b].resize(T * slender::kernels::PLE_N_HEADS);
    }
    // A10 / W32: Pre-allocate and pre-register ple_super_host[0] at init for compact PLE (up to 64K tokens / 128 MiB,
    // RAM-clamped) so first 4K-64K prompts never stall on lazy cudaHostAlloc/hipHostRegister inside timed lm_run.
    if (ple_can_compact && m.ple_has_raw_dev() && ss.ple.ready() && !force_pageable()) {
        const size_t ple_stride = (size_t) slender::kernels::PLE_N_HEADS * ple_rb;
        uint64_t pre_cap = 128ull << 20;
        if (const auto avail_host = slender::core::available_host_bytes(); avail_host && *avail_host > 0) {
            pre_cap = (std::min<uint64_t>)(pre_cap, *avail_host / 16ull);
        } else if (const uint64_t total_ram = slender::platform::total_physical_memory(); total_ram > 0) {
            pre_cap = (std::min<uint64_t>)(pre_cap, total_ram / 16ull);
        }
        const size_t max_pre_T = ple_stride > 0 ? (size_t) (pre_cap / (uint64_t) ple_stride) : 0u;
        const size_t pre_super_T = (std::min)(max_pre_T, (std::max<size_t>)((size_t) T, 65536u));
        const size_t pre_super_bytes = pre_super_T * ple_stride;
        if (pre_super_bytes > 0 && m.ple_super_host_bytes[0] < pre_super_bytes) {
            (void) m.ensure_ple_super_host_bytes(0, pre_super_bytes);
        }
    }
    // SLENDER_PLE_COPY_STREAM: a stream of its own, not the expert copy stream - that one may hold a ring of blobs and
    // waits on their slots' release, so a wait on it could idle the compute stream for longer than the DMA itself
    if (ple_copy_stream_on() && ss.ple.ready() &&
        ((!m.ple_copy && cudaStreamCreateWithFlags(&m.ple_copy, cudaStreamNonBlocking) != cudaSuccess) ||
         (!m.ple_raw_free[0] && cudaEventCreateWithFlags(&m.ple_raw_free[0], cudaEventDisableTiming) != cudaSuccess) ||
         (!m.ple_raw_free[1] && cudaEventCreateWithFlags(&m.ple_raw_free[1], cudaEventDisableTiming) != cudaSuccess))) {
        // an optional optimization: the PLE rows go up on the compute stream instead
        if (m.ple_copy) { (void) cudaStreamDestroy(m.ple_copy); m.ple_copy = nullptr; }
        (void) cudaGetLastError();
        std::fprintf(stderr, "prefill: SLENDER_PLE_COPY_STREAM: the upload stream could not be created, the PLE rows go up on the compute stream\n");
    }
    if (ss.qsa_states[ss.qsa_primary()].kv_mode == 1) {   // KV streaming: the staging pool's identity page table
        const int64_t pages = ss.qsa_states[ss.qsa_primary()].n_pages;
        std::vector<int32_t> ident((size_t) pages);
        for (int64_t i = 0; i < pages; ++i) ident[(size_t) i] = (int32_t) i;
        if (cudaMalloc((void**) &m.ident_table, ident.size() * 4) != cudaSuccess ||
            cudaMemcpy(m.ident_table, ident.data(), ident.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
            ok = false;
        else
            m.owned.push_back(m.ident_table);
    }
    if (cpu_pool_ != nullptr && cpu_share_on() && !force_pageable()) {
        const size_t ts = (size_t) (std::min)((int64_t) T, (std::max)(int64_t{1}, stream_all_min() - 1));
        const int64_t nt_cap = (std::max)((int64_t) cpu_share_nt(), (int64_t) slender::kernels::cpu::MAXT);
        const size_t rows = (size_t) (std::min)((std::min)((int64_t) ts * K, nt_cap * g.n_expert), kShareRowsMax);
        auto pin = [](float*& p, size_t& n, size_t want) {
            if (want == 0 || (p != nullptr && n >= want)) return;
            if (p != nullptr) { cudaFreeHost(p); p = nullptr; n = 0; }
            if (cudaHostAlloc((void**) &p, want * sizeof(float), cudaHostAllocDefault) == cudaSuccess) {
                n = want;
            } else {
                p = nullptr;
                n = 0;
                (void) cudaGetLastError();
            }
        };
        pin(m.cpu_x, m.cpu_x_n, ts * (size_t) N);
        pin(m.cpu_rows, m.cpu_rows_n, rows * (size_t) N);
        const bool ones_new = m.cpu_ones == nullptr || m.cpu_ones_n < rows;
        pin(m.cpu_ones, m.cpu_ones_n, rows);
        if (ones_new && m.cpu_ones != nullptr) std::fill(m.cpu_ones, m.cpu_ones + rows, 1.0f);
        if (!m.cpu_x_stream) {
            if (cudaStreamCreateWithFlags(&m.cpu_x_stream, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&m.cpu_x_ready, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&m.cpu_x_done, cudaEventDisableTiming) != cudaSuccess) {
                if (m.cpu_x_stream) { (void) cudaStreamDestroy(m.cpu_x_stream); m.cpu_x_stream = nullptr; }
                if (m.cpu_x_ready) { (void) cudaEventDestroy(m.cpu_x_ready); m.cpu_x_ready = nullptr; }
                if (m.cpu_x_done) { (void) cudaEventDestroy(m.cpu_x_done); m.cpu_x_done = nullptr; }
                (void) cudaGetLastError();
            }
        }
    }
    if (!ok) { err = "prefill: host buffers or events for a chunk of " + std::to_string(chunk) + " tokens"; return false; }
    Alloc o;
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.spill = m.borrow_spill;
    o.owned = &m.owned;
    m.borrow_base = borrow;
    m.borrow_bytes = borrow_bytes;
    {
        const size_t gemm_ws = kv_stage_off() ? (size_t) (8u << 20) : GEMM_WS;
        const int64_t gs_elems = gemm_scratch_elems(chunk, m.device);
        uint16_t* gs = o.take<uint16_t>((size_t) gs_elems, ok);
        void* ws = o.take<uint8_t>(gemm_ws, ok);
        // SLENDER_DEQUANT_SIDE: the second dequant scratch (counted by bytes_needed_impl, retaken by relayout;
        // side_scratch_ never uses q8tc activation caching and only needs GEMM_SCRATCH <= 64 MiB)
        uint16_t* gs2 = gemm_dequant_side() ? o.take<uint16_t>((size_t) GEMM_SCRATCH, ok) : nullptr;
        if (!ok) { err = "prefill: GEMM scratch does not fit"; return false; }
        if (!m.gemm.init_external(stream, gs, gs_elems, ws, gemm_ws, err)) return false;
        m.gemm.set_act_cache_enabled(true);
        { std::string side_err; if (!m.gemm.set_dequant_side(gs2, side_err)) std::fprintf(stderr, "prefill: SLENDER_DEQUANT_SIDE=1 not taken (%s): the dense weights are dequantized in front of their GEMMs\n", side_err.c_str()); }
        // this stage's device decides, once, here (init runs on the stage's own device): its gr_* kernels write the
        // image its GEMMs read, and set_act_f16 writes that device's symbol
        const core::OnDevice on_stage(m.device);
        m.f16_io = prompt_f16();
        m.gemm.set_f16_io(m.f16_io);
        set_act_f16(m.f16_io);
        static const bool f16_range = std::getenv("SLENDER_F16_RANGE") != nullptr;   // what reaches FP16's range
        if (f16_range) { set_f16_range(true); gemm_set_f16_range(true); }
        // the hyper-connection's xn16 straight as the FP16 the tensor-core GEMM reads (its two readers then skip the
        // conversion pass; the same values): SLENDER_XN_F16=0 keeps the BF16 image
        static const bool xn_env = [] { const char* e = std::getenv("SLENDER_XN_F16"); return e == nullptr || e[0] != '0'; }();
        m.xn_f16 = xn_env && !m.f16_io && m.gemm.bf16_converts_x();
    }
    if (!carve((size_t) chunk, &o)) {
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        (void) cudaGetLastError();
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit (" +
              std::to_string(fb >> 20) + " of " + std::to_string(tb >> 20) + " MiB free at the failure; " +
              std::to_string(o.used >> 20) + " MiB taken, the failing buffer wanted " +
              std::to_string(o.failed_bytes >> 20) + " MiB)";
        return false;
    }
    { int wd = 0; if (cudaGetDevice(&wd) == cudaSuccess) warm_gemm_libraries(wd); else (void) cudaGetLastError(); }
#if defined(SLENDER_USE_HIP)
    // A10: Pre-allocate NativeDense::hc_bf16_view scratch slots (0 and 1, cls=0) and warm fused_gr_dequant_q8_0
    // during Prefill::init so Layer 0 of the first prompt never pays a lazy hipMalloc driver stall (+704 ms on RDNA2).
    {
        const core::WeightRef* max_hc_q8 = nullptr;
        static constexpr const char* kHcNames[4] = {
            "hc_attn_down.weight", "hc_attn_up.weight", "hc_ffn_down.weight", "hc_ffn_up.weight"
        };
        for (int64_t l_i = 0; l_i < g.n_layers; ++l_i) {
            const core::LayerView lv(wt, l_i);
            for (const char* nm : kHcNames) {
                const core::WeightRef* wr = lv.get(nm);
                if (wr != nullptr && wr->data == nullptr && wr->hc_q8 != nullptr && wr->elements > 0) {
                    if (max_hc_q8 == nullptr || wr->elements > max_hc_q8->elements) max_hc_q8 = wr;
                }
            }
        }
        if (max_hc_q8 != nullptr) {
            const core::OnDevice on_hc_warm(m.device);
            (void) core::NativeDense::hc_bf16_view(*max_hc_q8, m.cs, 0, 0);
            core::NativeDense::hc_bf16_release(m.cs, 0, 0);
            (void) core::NativeDense::hc_bf16_view(*max_hc_q8, m.cs, 1, 0);
            core::NativeDense::hc_bf16_release(m.cs, 1, 0);
            (void) cudaStreamSynchronize(m.cs);
            (void) cudaGetLastError();
        }
    }
#endif
    return true;
}

namespace {
template <class ImplT>
uint64_t region_bytes_for(const ImplT& m, size_t T, bool fz, int64_t tail_req,
                          const slender::kernels::QsaShapes& s, int omit_dm_override = -1) {
    const uint64_t a = gdn_set_bytes(T, m.device);
    const uint64_t b = qsa_set_bytes(T, m.cap, m.max_blocks, m.sel_batch, m.attn_batch, s);
    const uint64_t c = moe_set_bytes(T, m.g->n_expert, fz, tail_req, m.device, omit_dm_override);
    const uint64_t h = pf_hc_region() ? hc_set_bytes(T, m.f16_io) : (uint64_t) 0;
    return (std::max)((std::max)(a, b), (std::max)(c, h));
}

template <class ImplT>
void carve_region_ptrs(ImplT& m, size_t T, uint8_t* base, uint64_t region, bool fz, int64_t tail_req,
                       const slender::kernels::QsaShapes& s, std::vector<void*>* owned, bool& ok,
                       int omit_dm_override = -1) {
    const MoeBufs mb = moe_bufs(T, m.g->n_expert, fz, tail_req, m.device);
    const bool omit_dm = (omit_dm_override >= 0) ? (omit_dm_override != 0) : can_omit_dm(T, fz, m.device);
    const bool hcr = pf_hc_region();
    m.region = base;
    m.region_bytes = region;
    Alloc a;
    a.base = base; a.cap = region; a.owned = owned;
    const size_t hbuf_r = gdn_hbuf_rows(T, m.device);
    m.qkv = a.take<float>(T * C, ok); m.z = a.take<float>(T * ZV, ok); m.ab = a.take<float>(T * 2 * HV, ok);
    m.gate = a.take<float>(T * HV, ok); m.beta = a.take<float>(T * HV, ok); m.hbuf = a.take<float>(hbuf_r * C, ok);
    m.hbuf_rows = hbuf_r;
    m.y = a.take<float>(T * ZV, ok); m.y_h = a.take<uint16_t>(T * (ZV + (pf_pad() ? ZV_PAD : 0)), ok);
    Alloc b;
    b.base = base; b.cap = region; b.owned = owned;
    m.Kc = b.take<float>(T * 512, ok); m.Vc = b.take<float>(T * 512, ok); m.Qf = b.take<float>(T * QFDIM, ok);
    m.q = b.take<float>(T * QDIM, ok); m.idx_raw = b.take<float>(T * 128, ok); m.q_idx = b.take<float>(T * 512, ok);
    m.attn = b.take<float>(T * QDIM, ok); m.attn_h = b.take<uint16_t>(T * (QDIM + (pf_pad() ? ZV_PAD : 0)), ok);
    m.sel_ids = b.take<int32_t>(T * (size_t) m.cap, ok);
    m.sel_scores = b.take<float>((size_t) m.sel_batch * (size_t) m.max_blocks, ok);
    m.attn_scratch = b.take<float>((size_t) m.attn_batch * slender::kernels::qsa_decode_attn_scratch_floats(m.cap, s), ok);
    Alloc c;
    c.base = base; c.cap = region; c.owned = owned;
    m.logits = c.take<float>(T * m.g->n_expert, ok); m.w = c.take<float>(T * K, ok); m.ids = c.take<int32_t>(T * K, ok);
    m.slot_dev = c.take<int32_t>(T * K, ok); m.src_dev = c.take<int32_t>(T * K, ok);
    m.row_w = c.take<float>(T * K, ok);
    const MmqPlan& mp = mmq_plan(m.device);
    m.Xs = need_fp16_xs(mp, m.device) ? c.take<uint16_t>(T * K * N, ok) : nullptr;
    m.GU = c.take<float>(mb.gu, ok);
    m.gu_bytes = mb.gu * sizeof(float);
    m.Hh = fp16_bufs(mp, m.device) ? c.take<uint16_t>((fp16_single_bufs(mp, m.device) ? T : T * K) * FF, ok) : nullptr;
    m.Dm = omit_dm ? nullptr : c.take<float>(T * K * N, ok);
    m.sgate = c.take<float>(T * FF, ok); m.sup = c.take<float>(T * FF, ok); m.sh_h = c.take<uint16_t>(T * FF, ok);
    m.shared = c.take<float>(T * N, ok); m.sg = c.take<float>(T, ok);
    if (mp.any) {
        m.Xq = c.take<uint8_t>(mb.xq, ok);
        m.H = c.take<float>(mb.h, ok);
        m.xq_bytes = mb.xq;
        m.h_bytes = mb.h * sizeof(float);
        m.Hq = c.take<uint8_t>(mb.hq, ok);
        m.Xscale = c.take<float>(T * K, ok); m.Hscale = c.take<float>(T * K, ok);
        m.grp_tail = c.take<float>(MMQ_GROUP * 4, ok);
        m.row_sd = c.take<float>(T * K, ok);
        // APR: the rotated expert input (only for Hadamard-folded packs)
        m.Xr = slender::kernels::cpu::hadamard_spec().any() ? c.take<float>(T * N, ok) : nullptr;
    }
    if (hcr) {   // SLENDER_PF_HC_REGION: place lo/lo16/gated at region start and xn16 at region end (dead post-MoE
                 // tail m.Xq/m.H/m.Hq) so fused moe_combine+gr_write_norm_rs writes xn16 disjoint from Dm/w/slot_dev/shared/sg
        Alloc h;
        h.base = base; h.cap = region; h.owned = owned;
        m.lo = h.take<float>(T * LR, ok);
        m.lo16 = h.take<uint16_t>(T * LR, ok);
        m.gated = h.take<float>(T * D, ok);
        if (bf16x2_hc(m.f16_io)) { m.xn16_lo = h.take<uint16_t>(T * D, ok); m.lo16_lo = h.take<uint16_t>(T * LR, ok); }
        const size_t xn16_elems = T * (D + (hc_pad() ? XN_PAD : 0));
        const size_t xn16_bytes = (xn16_elems * sizeof(uint16_t) + 255) & ~(size_t) 255;
        const size_t end_al = (size_t) region & ~(size_t) 255;
        if (end_al >= h.used + xn16_bytes) {
            m.xn16 = reinterpret_cast<uint16_t*>(base + end_al - xn16_bytes);
        } else {
            m.xn16 = h.take<uint16_t>(xn16_elems, ok);
        }
    }
}

bool kv_prefetch_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("SLENDER_KV_PREFETCH");
#if defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
        return e ? std::atoi(e) != 0 : false;
#else
        return e ? std::atoi(e) != 0 : true;
#endif
    }();
    return on;
}
}  // namespace

// Every device buffer of a chunk of T tokens, from the Alloc `alloc` (after the GEMM scratch and workspace): `init`
// once, and `relayout` for a request's own chunk.  The order is `bytes_needed`'s.
bool Prefill::carve(size_t T, void* alloc) {
    Impl& m = *impl_;
    Alloc& o = *static_cast<Alloc*>(alloc);
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    bool ok = true;
    m.emb = o.take<float>(T * N, ok); m.R = o.take<float>(T * D, ok);
    m.xn = gr_unfused() ? o.take<float>(T * D, ok) : nullptr;   // F-1: not needed (gr_mix_r reads R)
    m.grs = o.take<float>(T * HC, ok);
    const bool hcr = pf_hc_region();   // SLENDER_PF_HC_REGION: xn16 / lo / lo16 / gated (and their _lo) are taken in the region
    if (!hcr) {
        m.xn16 = o.take<uint16_t>(T * (D + (hc_pad() ? XN_PAD : 0)), ok); m.lo = o.take<float>(T * LR, ok); m.lo16 = o.take<uint16_t>(T * LR, ok);
        m.gated = o.take<float>(T * D, ok);
    }
    m.inj = o.take<float>(T * HC, ok);
    m.inj_next = pf_fuse_inject_mode() > 0 ? o.take<float>(T * HC, ok) : nullptr;
    m.mixed = o.take<float>(T * N, ok); m.mixed_bf = o.take<uint16_t>(T * N, ok);
    m.mixed_h = o.take<uint16_t>(T * N, ok);
    // Embedding rows are dead after gr_broadcast on m.cs; subsequent half outputs use the same stream.
    m.bo = m.emb;
    if (!hcr && bf16x2_hc(m.f16_io)) { m.xn16_lo = o.take<uint16_t>(T * D, ok); m.lo16_lo = o.take<uint16_t>(T * LR, ok); }
    if (bf16x2(m.f16_io)) m.mixed_bf_lo = o.take<uint16_t>(T * N, ok);
    m.steps_dev = o.take<int32_t>(T * slender::kernels::kStepCount, ok);
    slender::kernels::QsaShapes s = core::qsa_shapes(g);
    m.cap = slender::kernels::qsa_selection_width(slender::kernels::kTopkMaxCells, s);
    m.max_blocks = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    if (kv_stage_off()) m.sel_batch = 32;
    {
        // one region for the attention half's and the MoE half's scratch (see gdn_set_bytes)
        const bool fz = fused_layout(T, m.src != nullptr, m.device);
        const bool exl3_fz = fz && all_exl3_fused(m.device);
        const int64_t tail_req = slender::prefill::loan_rules::scoped_tail();
        const int64_t floor_cap = (std::max)(int64_t{0}, stream_all_min() - 1);
        m.fused_bufs = fz;
        m.layout_tail = fz ? tail_req : -1;
        m.tail_room = exl3_fz ? (int64_t) T
                    : fz ? (std::min)((int64_t) T, tail_req >= 0 ? (std::min)(tail_req, floor_cap) : floor_cap)
                         : (int64_t) T;
        const uint64_t region = region_bytes_for(m, T, fz, tail_req, s);
        uint8_t* base = o.take<uint8_t>((size_t) region, ok);
        // No region: the sub-allocators below would each cudaMalloc their share (hundreds of MiB) on a card that has just
        // shown it has no room, and leave those buffers in `owned`. The failure is reported by the caller.
        if (base == nullptr) return false;
        carve_region_ptrs(m, T, base, region, fz, tail_req, s, &m.owned, ok);
        if (base == nullptr) ok = false;
    }
    const MmqPlan& mp_carve = mmq_plan(m.device);
    const bool need_dq = need_fp16_dq(mp_carve, m.device);
    for (int i = 0; i < DQ; ++i) {
        m.dq_gu[i] = need_dq ? o.take<uint16_t>((size_t) FF2 * (size_t) N, ok) : nullptr;
        m.dq_d[i] = need_dq ? o.take<uint16_t>((size_t) N * (size_t) FF, ok) : nullptr;
    }
    if (mp_carve.any) {
        const MmqPlan& mp = mp_carve;
        m.ids_identity = o.take<int32_t>(T * K, ok);
        m.bounds_dev = o.take<int32_t>(bounds_ints(m.g->n_expert, m.device), ok);
        m.grp_gu = o.take<uint8_t>(MMQ_GROUP * mp.gu_max + MMQ_TAIL, ok);
        m.grp_d = o.take<uint8_t>(MMQ_GROUP * mp.d_max + MMQ_TAIL, ok);
        if (ws::mode() != 0) {   // SLENDER_MMQ_WS: the offsets and chunks (bytes_needed_impl takes the same)
            m.xoff_dev = o.take<int64_t>((size_t) m.g->n_expert, ok);
            m.ws_chunks = (ws::Chunk*) o.take<int32_t>(4 * ws::max_chunks((int64_t) T * K, m.g->n_expert), ok);
        }
        // (written at every run's start, not here: when serving, these are live expert-cache slots until a request
        // lends them - a write now would corrupt a resident expert)
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<mmq::Context>();
    }
    m.ring = ring_slots(T);
    const int nstage = stage_slots(T);   // the staged walk may use STAGE_GRP of them
    m.ring_rule = m.ring;    // the rule's ring: inside the region, because the loan was sized for it
    m.ring_room = 0;         // THE PROMPT ROOM's slots on top of it (set_ring_room), the lender's own bytes
    m.ring_room_at = nstage; // the room starts past the layout's staging buffers (stage_slots(T) of them)
    // THE PROMPT ROOM (set_ring_room + set_ring_room_base): another device user's bytes - the MTP drafter's 512
    // routed experts, which only the decode reads - pointed at as so many more ring slots for one prompt.  The slots
    // ARE those bytes: nothing is allocated, nothing is owned, nothing spills, and the last layout of this path
    // keeps them, so a prompt takes them by moving `m.ring` alone (set_ring_room_active) and the lender's own bytes
    // are never left out of VRAM.  Never past ring_cap() (`copied`/`used` exist for i < ring_cap(), and the arrays
    // are RING_MAX) and never past what the lender said it has (one slot is one max_blob).
    if (ring_room_ > 0 && m.ring > STAGE && ring_room_base_ != nullptr) {
        const int64_t cap = std::min<int64_t>((int64_t) ring_cap() - m.ring_room_at,
                                              (int64_t) (ring_room_bytes_ / (uint64_t) MAXBLOB()));
        const int64_t room = std::min<int64_t>((int64_t) ring_room_, cap);
        if (room > 0) {
            m.ring_room = (int) room;
            if (ring_room_active_) m.ring = m.ring_room_at + (int) room;   // the room is this prompt's: the ring counts it
        }
    }
    if (o.base == nullptr && nstage > 0) {
        // OWNED buffers: the ring in ONE allocation.  384 separate 2.7 MiB cudaMallocs each round up to a 2 MiB page
        // (~1.3 MiB a slot, ~0.5 GiB in all) that no count ever saw.  A borrowed region keeps its per-slot layout (and
        // so its price, `bytes_needed`: the loans' slot counts do not move).
        uint8_t* ring_base = o.take<uint8_t>((size_t) nstage * (size_t) MAXBLOB(), ok);
        for (int i = 0; ok && i < nstage; ++i) {
            m.stage_dev[i] = ring_base + (size_t) i * (size_t) MAXBLOB();
            m.stage_live[i] = false;
            m.used_of[i] = i;
        }
    } else {
        for (int i = 0; i < nstage; ++i) {
            m.stage_dev[i] = o.take<uint8_t>((size_t) MAXBLOB(), ok);
            m.stage_live[i] = false;                        // a new buffer: nothing of an earlier layout to wait for
            m.used_of[i] = i;
        }
    }
    if (m.ring_room > 0) {   // THE PROMPT ROOM's slots: the lender's bytes, at the lender's address, taken from nobody
        for (int i = m.ring_room_at; i < m.ring_room_at + m.ring_room; ++i) {
            m.stage_dev[i] = (uint8_t*) ring_room_base_ + (size_t) (i - m.ring_room_at) * (size_t) MAXBLOB();
            m.stage_live[i] = false;                        // the lender's bytes are live experts, not a staged blob
            m.used_of[i] = i;
        }
    }
    m.ple_emb = o.take<float>(T * N, ok);
    m.ple_norm = o.take<float>((size_t) g.hc_dim(), ok);
    take_stage(o, ss, s, m.stage, ok, &m.stage_base, &m.stage_buf_bytes);
    m.T = (int64_t) T;
    m.group_cap = pf_group_scratch(m.device) && !m.fused_bufs ? group_cap_rows(T, m.g->n_expert) : 0;
    if (m.group_cap > 0 || hcr) {   // activation evidence: once per layout (a chunk size), what the switches took
        std::fprintf(stderr, "slenderengine prefill: chunk %zu tokens:%s%s\n", T,
                     m.group_cap > 0 ? (" SLENDER_PF_GROUP_SCRATCH on (GU/H/Hq hold " + std::to_string(m.group_cap) + " rows, not " +
                                        std::to_string((long long) (T * K)) + ");").c_str() : "",
                     hcr ? " SLENDER_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);" : "");
    }
    m.ws_used = o.used;      // effb88b9: the narrow loan's workspace size (SLENDER_LOAN_TRACE)
    m.ws_spilled = o.spilled;
    return ok;
}

bool Prefill::relayout(int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err) {
    return relayout(chunk, borrow, borrow_bytes, err, nullptr, 0);
}

bool Prefill::relayout(int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err, void* room, uint64_t room_bytes) {
    void* const rooms[1] = {room};
    const uint64_t sizes[1] = {room != nullptr ? room_bytes : 0};
    return relayout(chunk, borrow, borrow_bytes, err, rooms, sizes, room != nullptr ? 1 : 0);
}

bool Prefill::relayout(int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err, void* const* rooms, const uint64_t* room_bytes, int n_rooms) {
    Impl& m = *impl_;
    if (m.borrow_spill) {
        err = "prefill: a hybrid borrowed/owned layout cannot be changed between requests";
        return false;
    }
    if (!m.borrowed || borrow == nullptr || chunk <= 0 || chunk > m.T_max) {
        err = "prefill: relayout needs borrowed buffers and a chunk of at most " + std::to_string(m.T_max);
        return false;
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess || cudaStreamSynchronize(m.copy) != cudaSuccess ||
        (m.kv_copy && cudaStreamSynchronize(m.kv_copy) != cudaSuccess) ||
        (m.ple_copy && cudaStreamSynchronize(m.ple_copy) != cudaSuccess)) {
        err = "prefill: relayout: the stream failed";
        return false;
    }
    bool ok = true;
    Alloc o;
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.owned = &m.owned;
    m.borrow_base = borrow;
    m.borrow_bytes = borrow_bytes;
    if (n_rooms > Alloc::kRooms) { err = "prefill: relayout takes at most 4 rooms"; return false; }
    for (int r = 0; r < n_rooms; ++r) {   // SLENDER_DF2_ROOM_CHUNK / _HEAD: what the loan cannot hold continues in the lenders' bytes
        o.rbase[r] = (uint8_t*) rooms[r];
        o.rcap[r] = rooms[r] != nullptr ? room_bytes[r] : 0;
    }
    const int64_t gs_elems = gemm_scratch_elems(chunk, m.device);
    uint16_t* gs = o.take<uint16_t>((size_t) gs_elems, ok);
    void* ws = o.take<uint8_t>(GEMM_WS, ok);
    uint16_t* gs2 = gemm_dequant_side() ? o.take<uint16_t>((size_t) GEMM_SCRATCH, ok) : nullptr;   // SLENDER_DEQUANT_SIDE
    if (ok) m.gemm.rebind(gs, gs_elems, ws, GEMM_WS);
    if (ok) { std::string side_err; if (!m.gemm.set_dequant_side(gs2, side_err)) std::fprintf(stderr, "prefill: SLENDER_DEQUANT_SIDE=1 not taken (%s): the dense weights are dequantized in front of their GEMMs\n", side_err.c_str()); }
    if (!ok || !carve((size_t) chunk, &o)) {
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        (void) cudaGetLastError();
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit (" +
              std::to_string(fb >> 20) + " of " + std::to_string(tb >> 20) + " MiB free at the failure; " +
              std::to_string(o.used >> 20) + " MiB taken, the failing buffer wanted " +
              std::to_string(o.failed_bytes >> 20) + " MiB)";
        return false;
    }
    return true;
}

int64_t Prefill::chunk() const { return impl_->T; }
uint64_t Prefill::workspace_used() const { return impl_->ws_used; }
bool Prefill::workspace_spilled() const { return impl_->ws_spilled; }

void Prefill::set_ring_room_active(bool on) {
    ring_room_active_ = on;
    Impl& m = *impl_;
    // the slots' own pointers do not move: the room is taken and given back by the ring's count alone
    if (m.ring_room > 0) m.ring = on ? m.ring_room_at + m.ring_room : m.ring_rule;
}

bool Prefill::idle(std::string& err) {
    Impl& m = *impl_;
    if ((m.cs && cudaStreamSynchronize(m.cs) != cudaSuccess) ||
        (m.copy && cudaStreamSynchronize(m.copy) != cudaSuccess) ||
        (m.kv_copy && cudaStreamSynchronize(m.kv_copy) != cudaSuccess) ||
        (m.ple_copy && cudaStreamSynchronize(m.ple_copy) != cudaSuccess)) {
        (void) cudaGetLastError();
        err = "prefill: the prompt path's streams failed";
        return false;
    }
    return true;
}

bool Prefill::draft_kv(core::MtpDrafter& mtp, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0,
                       std::string& err, const char** why) {
    Impl& m = *impl_;
#if defined(SLENDER_GPU_METAL)
    (void) m; (void) mtp; (void) R_rows; (void) next_tokens; (void) n; (void) cell0; (void) err;
    if (why) *why = "the Metal window feeds the draft layer itself";
    return false;
#endif
    const core::OnDevice on_device(m.device);   // the stage's own GPU current (a layer split's drafter: the last stage)
    auto decline = [&](const char* reason) { if (why != nullptr) *why = reason; return false; };
    static const bool off = [] { const char* v = std::getenv("SLENDER_MTP_BATCH"); return v != nullptr && v[0] == '0'; }();
    // A ring (KV streaming: the drafter's window, page p in slot p % n_slots over a host copy) takes the same appends
    // with its own page table and host copy, as a streamed main layer does; the cells written are those the window can
    // still reach (r0 below), which the ring holds, so no two of them share a slot.  SLENDER_MTP_BATCH_RING=0: the
    // drafter's own pass for a ring (the A/B).
    static const bool ring_ok = [] { const char* v = std::getenv("SLENDER_MTP_BATCH_RING"); return v == nullptr || v[0] != '0'; }();
    core::QsaState& st = mtp.kv_state_rw_async();
    if (off) return decline("SLENDER_MTP_BATCH=0");
    if (n <= 0 || m.g == nullptr || m.region == nullptr) return decline("no prompt scratch region on this path");
    if (st.kv_mode != 0 && !(st.kv_mode == 2 && ring_ok))
        return decline(st.kv_mode == 2 ? "the drafter's K/V is a ring and SLENDER_MTP_BATCH_RING=0" : "the drafter's K/V mode is not paged/ring");
    if (st.kv_hybrid) return decline("the drafter's K/V is hybrid (kv_hybrid)");
    if (mtp.device() != m.device) return decline("the drafter is on another device than this prefill path");
    const auto t0 = Clock::now();
    const core::ModelGeometry& g = *m.g;
    const int64_t Nn = g.n_embd, HCN = g.hc * g.n_embd, KV = g.n_head_kv * g.head_dim;
    constexpr int kQ8_0 = 8;   // GGML_TYPE_Q8_0
    const float* w_ne = mtp.tensor_f32("pre_fc_norm_embedding.weight");
    const void* w_fe = mtp.tensor_q8("fc_embedding.weight");
    const float* w_nh = mtp.tensor_f32("pre_fc_norm_hidden.weight");
    const void* w_fh = mtp.tensor_q8("fc_hidden.weight");
    const float* w_hn = mtp.tensor_f32("attn_hyper_connection.hc_norm.weight");
    const uint16_t* w_dn = mtp.tensor_bf16("attn_hyper_connection.input_mix_weight_down.weight");
    const uint16_t* w_up = mtp.tensor_bf16("attn_hyper_connection.input_mix_weight_up.weight");
    const void* w_k = mtp.tensor_q8("self_attn.k_proj.weight");
    const void* w_v = mtp.tensor_q8("self_attn.v_proj.weight");
    const float* w_kn = mtp.tensor_f32("self_attn.k_norm.weight");
    if (!w_ne || !w_fe || !w_nh || !w_fh || !w_hn || !w_dn || !w_up || !w_k || !w_v || !w_kn)
        return decline("a drafter tensor is missing (Q8_0 projections / norms)");
    const core::NativeEmbed* nemb = core::native_embed();
    const core::WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
    if (!nemb && (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
                  (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
        return decline("the token embedding is not gatherable on this path");
    // the cells the drafter's window can still reach
    const int64_t r0 = std::max<int64_t>(0, mtp.first_needed() - cell0);
    if (r0 >= n) return true;
    // per row: emb/e2 (N), en16 (N half), hn/h2/Rm/gated (HCN), hn16/xn16 (HCN half), lo (LR) + lo16, grs, mixed (N) +
    // mixed_h, K and V (KV each), the token id
    // E-9: the drafter's Q8_0 matrices through cached q8tc INT8 Tensor Cores when available (so k_proj & v_proj share
    // one quantization of mixed_h and zero MMQ scratch is carved in m.region), else Q8_1 x Q8_0 MMQ; SLENDER_MTP_BATCH_F16=1: FP16 GEMMs
    static const bool f16_only = [] { const char* v = std::getenv("SLENDER_MTP_BATCH_F16"); return v && v[0] == '1'; }();
    static const bool q8_tc_env = [] { const char* v = std::getenv("SLENDER_PF_Q8_TC"); return v == nullptr || v[0] == '\0' || std::atoi(v) != 0; }();
    const bool use_q8tc =
#if !defined(SLENDER_GPU_METAL)
        !f16_only && q8_tc_env && Nn >= 256 && (Nn % 256) == 0 &&
        ((uintptr_t) w_fe & 15u) == 0 && ((uintptr_t) w_fh & 15u) == 0 &&
        ((uintptr_t) w_k & 15u) == 0 && ((uintptr_t) w_v & 15u) == 0 &&
        m.gemm.scratch() != nullptr &&
        (size_t) m.gemm.scratch_elems() * 2 >= slender::kernels::q8tc::act_bytes(1, (int) Nn) &&
        slender::kernels::q8tc::available(m.device);
#else
        false;
#endif
    const bool q8 = !f16_only && !use_q8tc && mmq::built() && mmq::fits(kQ8_0, Nn) && mmq::fits(kQ8_0, KV);   // #420
    const uint64_t per_row = 4 * (2 * Nn + 4 * HCN + LR + HC + Nn + 2 * KV + 1) + 2 * (Nn + 2 * HCN + LR + Nn) + 64 +
                             (q8 ? (uint64_t) mmq::q8_bytes(g.hc, Nn) + 4 * g.hc : 0);
    int64_t B = std::min<int64_t>(n - r0, (int64_t) (m.region_bytes / per_row) & ~(int64_t) 63);
    if (st.kv_mode == 2)   // a ring: one batch's cells must not share a slot (a batch can straddle one page more)
        B = std::min<int64_t>(B, ((st.n_slots - 1) * slender::kernels::qsa_real_shapes().page_size) & ~(int64_t) 63);
    if (B < 64) return decline("too little scratch for a 64-row batch");
    uint8_t* q = m.region;
    auto carve = [&](size_t bytes) { void* p = q; q += (bytes + 255) & ~(size_t) 255; return p; };
    float* emb = (float*) carve((size_t) B * Nn * 4);
    float* e2 = (float*) carve((size_t) B * Nn * 4);
    uint16_t* en16 = (uint16_t*) carve((size_t) B * Nn * 2);
    float* hn = (float*) carve((size_t) B * HCN * 4);
    float* h2 = (float*) carve((size_t) B * HCN * 4);
    float* Rm = (float*) carve((size_t) B * HCN * 4);
    float* gated = (float*) carve((size_t) B * HCN * 4);
    uint16_t* hn16 = (uint16_t*) carve((size_t) B * HCN * 2);
    uint16_t* xn16 = (uint16_t*) carve((size_t) B * HCN * 2);
    float* lo = (float*) carve((size_t) B * LR * 4);
    uint16_t* lo16 = (uint16_t*) carve((size_t) B * LR * 2);
    float* grs = (float*) carve((size_t) B * HC * 4);
    float* mixed = (float*) carve((size_t) B * Nn * 4);
    uint16_t* mixed_h = (uint16_t*) carve((size_t) B * Nn * 2);
    float* Kc = (float*) carve((size_t) B * KV * 4);
    float* Vc = (float*) carve((size_t) B * KV * 4);
    int32_t* tok = (int32_t*) carve((size_t) B * 4);
    void* xq = q8 ? carve(mmq::q8_bytes(B * g.hc, Nn)) : nullptr;
    int32_t* ident = q8 ? (int32_t*) carve((size_t) B * g.hc * 4) : nullptr;
    int32_t* bnd = q8 ? (int32_t*) carve(16) : nullptr;
    if ((uint64_t) (q - m.region) > m.region_bytes) return decline("the batch buffers do not fit the scratch region");
    static const bool timing = std::getenv("SLENDER_DRAFT_TIMING") != nullptr;   // debug: where this pass's time goes
    if (timing) cudaStreamSynchronize(m.cs);
    const auto ti0 = Clock::now();
    // Order m.cs after any pending work on mtp.cs_ via a GPU event (zero host sync) before writing mtp's K/V.
    if (!mtp.wait_on_stream(m.cs, err)) return false;
    const double ms_idle = ms_since(ti0);
    const auto tl0 = Clock::now();
    slender::kernels::QsaShapes s = core::qsa_shapes(g);
    std::vector<int32_t> tk((size_t) B);
    if (q8) {
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<mmq::Context>();
        mmq::iota(ident, B * g.hc, m.cs);
    }
    // y[rows, n_out] = x[rows, k] . w^T for a Q8_0 matrix: MMQ from the FP32 rows (bounds slot 0: rows, 1: rows*hc)
    auto proj = [&](const float* x, const uint16_t* x16, const void* w, float* y, int64_t rows, int64_t n_out,
                    int64_t k, int slot) {
        if (!q8) { m.gemm.native(x16, kQ8_0, w, y, rows, n_out, k); return; }
        mmq::quantize(x, nullptr, xq, kQ8_0, k, k, rows, m.cs);
        mmq::Product p;
        p.w = w; p.type = kQ8_0; p.w_rows = n_out; p.w_cols = k; p.expert_bytes = mmq::matrix_bytes(kQ8_0, n_out, k);
        p.n = 1; p.xq = xq; p.bounds = bnd + 2 * slot; p.ids = ident; p.total_rows = rows; p.max_rows = rows;
        p.dst = y; p.ld_dst = n_out;
        m.mmq_ctx->run(p, m.cs);
    };
    for (int64_t b0 = r0; b0 < n; b0 += B) {
        const int64_t nb = std::min(B, n - b0), c0 = cell0 + b0;
        for (int64_t i = 0; i < nb; ++i) tk[(size_t) i] = next_tokens[b0 + i];
        const int32_t bh[4] = {0, (int32_t) nb, 0, (int32_t) (nb * g.hc)};
        // #1996: bh is on this stack and tk is refilled every pass: both go up through pinned slots
        if (q8 && m.up_ring.h2d(bnd, bh, sizeof bh, m.cs) != cudaSuccess) {
            err = "prefill: the draft bounds' upload failed";
            return false;
        }
        if (m.up_ring.h2d(tok, tk.data(), (size_t) nb * 4, m.cs) != cudaSuccess) {
            err = "prefill: the draft tokens' upload failed";
            return false;
        }
        // the input branches: the next token's embedding, and this cell's final residual rows
        if (nemb) {
            nemb->gather_dev(tok, nb, emb, m.cs);
        } else {
            const auto* codes = (const uint8_t*) wemb->data;
            const auto* scales = (const float*) (codes + wemb->codes_bytes);
            const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                   : nullptr;
            slender::kernels::embedding_gather_dev(codes, scales, offsets, tok, (int) nb, wemb->ne0, wemb->code_bits,
                                                  wemb->code_bias, wemb->group_elems,
                                                  (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                  (uint64_t) (wemb->ne0 / wemb->group_elems), emb, m.cs);
        }
        rms_rows(emb, w_ne, nb, Nn, Nn, EPS, m.cs);
        if (!q8) { to_f16(emb, en16, nb * Nn, m.cs); m.gemm.invalidate_act_cache(); }
        proj(emb, en16, w_fe, e2, nb, Nn, Nn, 0);
        cudaMemcpyAsync(hn, R_rows + (size_t) b0 * HCN, (size_t) nb * HCN * 4, cudaMemcpyDeviceToDevice, m.cs);
        if (mtp.hnorm_per_stream())   // --mtp-hnorm stream: as the drafter's own pass (mtp.cpp)
            slender::kernels::native_qsa_rms_norm_grouped(hn, w_nh, hn, (int) Nn, (int) g.hc, (int) (nb * g.hc), EPS, m.cs);
        else
            rms_rows(hn, w_nh, nb, HCN, HCN, EPS, m.cs);
        if (!q8) { to_f16(hn, hn16, nb * HCN, m.cs); m.gemm.invalidate_act_cache(); }
        proj(hn, hn16, w_fh, h2, nb * g.hc, Nn, Nn, 1);   // every stream through fc_hidden
        slender::kernels::add_streams_broadcast(h2, e2, Rm, Nn, (int) g.hc, (int) nb, m.cs);
        // the attention hyper-connection's read (its mixed input only: this pass writes nothing back)
        gr_norm_rs(Rm, w_hn, EPS, grs, xn16, nb, m.cs);
        m.gemm.bf16(xn16, w_dn, lo, nb, LR, HCN);
        gr_silu(lo, lo16, nb, m.cs);
        m.gemm.bf16(lo16, w_up, gated, nb, HCN, LR);
        gr_mix_r(Rm, grs, w_hn, gated, mixed, nullptr, nb, m.cs, mixed_h);
        m.gemm.invalidate_act_cache();
        // K and V into the drafter's cache, as the prompt path's QSA layers append theirs
        proj(mixed, mixed_h, w_k, Kc, nb, KV, Nn, 0);
        proj(mixed, mixed_h, w_v, Vc, nb, KV, Nn, 0);
        rms_rows(Kc, w_kn, nb * g.n_head_kv, g.head_dim, g.head_dim, EPS, m.cs);
        rope(Kc, nb, g.n_head_kv, g.head_dim, KV, c0, slender::kernels::rope_scaling(), m.cs);
        if (st.kv_rot) {   // rotated as the drafter's own decode stores them (mtp.cpp)
            slender::kernels::fwht256_inplace_cuda(Kc, nb * g.n_head_kv, m.cs);
            slender::kernels::fwht256_inplace_cuda(Vc, nb * g.n_head_kv, m.cs);
        }
        if (st.kv_nvfp4) {
            slender::kernels::kv_append_nvfp4(st.k_nvfp4, st.v_nvfp4, st.page_table, c0, nb, Kc, Vc, s, m.cs, &st.host);
        } else if (st.kv_q4) {
            slender::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, c0, nb, Kc, Vc, s, m.cs, &st.host);
        } else {
            kv_append(Kc, Vc, nb, c0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs, &st.host);
        }
    }
    m.gemm.invalidate_act_cache();
    if (timing) {
        if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
            err = std::string("prefill: the draft layer's K/V: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    if (!mtp.order_after_stream(m.cs, err)) return false;
    mtp.ms_prefill += ms_since(t0);
    if (timing)
        std::fprintf(stderr, "slender draft kv: %lld cells from %lld (first needed %lld), batch %lld: drafter idle %.1f ms, "
                     "the batches %.1f ms, all %.1f ms\n", (long long) n, (long long) cell0, (long long) (cell0 + r0),
                     (long long) B, ms_idle, ms_since(tl0), ms_since(t0));
    return true;
}
namespace {
// Layer split: SLENDER_PREFILL_HELP=1 lends the idle stage's GPU (opt-in: the helped rows are computed in another MMQ
// grouping and round differently from the default, like SLENDER_SPLIT_OWN). Unset or 0: every stage's prompt experts on
// its own GPU, as before.
bool split_help_env() {
    static const bool v = [] { const char* e = std::getenv("SLENDER_PREFILL_HELP"); return e != nullptr && std::atoi(e) != 0; }();
    return v;
}
// The share of a stage's streamed experts the idle stage's GPU takes for a one-chunk prompt of T tokens (0: none).
// The streamed bytes are the same at any T; the hand-over (the activations there, the rows back) grows with T and is
// paid per layer whatever the share.  Measured on 2x RTX 3090 (UD-Q4_K_XL, PCIe 4.0 x16 each, no P2P), fixed shares
// 0.2 / 0.3 / 0.4 against none: 1.5K tokens 749 / 820 / 908 (none 675), 3K 1335 / 1437 / 1328 (1262), 4K 1622 / 1620 /
// 1440 (1609), 6K 1811 / 1660 / 1471 (2038), 8K 1895 / 1804 / 1663 (2230) - the best share falls with T and from ~4K
// none pays, which this rule follows (0.41 at 1.5K, 0.32 at 3K, off from ~3.3K).
// SLENDER_PREFILL_HELP_FRAC sets the share for every T.
double split_help_frac(int64_t T) {
    static const double fixed = [] {
        const char* e = std::getenv("SLENDER_PREFILL_HELP_FRAC");
        return e ? std::clamp(std::atof(e), 0.0, 1.0) : -1.0;
    }();
    if (fixed >= 0.0) return fixed;
    const double f = std::min(0.45, 0.5 - (double) T / 16384.0);
    return f >= 0.3 ? f : 0.0;
}
}  // namespace

namespace {
// APR: the down projections' sign vectors on the current device (the peer's or the helper's), one per layer,
// resolved once at setup (hadamard_device_signs: a mutex and, the first time on that device, a cudaMalloc) into
// P.had_sh, which a prompt chunk reads directly.  The gate/up signs are not needed there: the primary sends its
// already rotated input (m.Xr).
void peer_had_signs(PeerPrefill& P) {
    const auto& lay = slender::kernels::cpu::expert_layout();
    P.had_sh.assign(lay.native ? lay.fmt.size() : 0, nullptr);
    for (size_t l = 0; l < P.had_sh.size(); ++l)
        if (lay.fmt[l].had_d)
            P.had_sh[l] = slender::kernels::hadamard_device_signs(lay.fmt[l].d_signs, (int) lay.fmt[l].n_ff);
}
}  // namespace

bool Prefill::set_stage_helper(Prefill* helper, std::string& err) {
    Impl& m = *impl_;
    m.help_pp.reset();
    if (helper == nullptr || helper == this || !split_help_env()) return true;
    const Impl& h = *helper->impl_;
    if (m.device < 0 || h.device < 0 || h.device == m.device || !mmq_plan(m.device).any) return true;
    auto pp = std::make_unique<PeerPrefill>();
    pp->peer = nullptr;   // stream-only: it holds no experts, it streams a share of this stage's
    pp->compact = true;
    pp->p2p = false;      // the mapped host route, whether or not the cards could reach each other (measured there)
    pp->out_pipe = true;
    bool ok;
    {
        const core::OnDevice on(m.device);
        ok = cudaEventCreateWithFlags(&pp->ev_in, cudaEventDisableTiming) == cudaSuccess;
    }
    int prev = 0;
    cudaGetDevice(&prev);
    pp->dev = h.device;
    cudaSetDevice(pp->dev);
    ok = ok && cudaStreamCreateWithFlags(&pp->s, cudaStreamNonBlocking) == cudaSuccess &&
         cudaStreamCreateWithFlags(&pp->s_out, cudaStreamNonBlocking) == cudaSuccess &&
         cudaStreamCreateWithFlags(&pp->s_cp, cudaStreamNonBlocking) == cudaSuccess &&
         cudaEventCreateWithFlags(&pp->ev_done, cudaEventDisableTiming) == cudaSuccess;
    for (int i = 0; ok && i < PeerPrefill::kGrpEv; ++i)
        ok = cudaEventCreateWithFlags(&pp->ev_grp[i], cudaEventDisableTiming) == cudaSuccess;
    for (int b = 0; ok && b < 2; ++b) ok = cudaEventCreateWithFlags(&pp->ev_dm[b], cudaEventDisableTiming) == cudaSuccess;
    // the ring's events; its slots are the helper stage's own ring, bound per prompt (bind_stage_helper)
    pp->pcopied.assign((size_t) kSplitHelpRing, nullptr);
    pp->pused.assign((size_t) kSplitHelpRing, nullptr);
    for (int i = 0; ok && i < kSplitHelpRing; ++i)
        ok = cudaEventCreateWithFlags(&pp->pcopied[(size_t) i], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&pp->pused[(size_t) i], cudaEventDisableTiming) == cudaSuccess;
    if (ok) peer_had_signs(*pp);   // APR: on the helper's device
    cudaSetDevice(prev);
    if (!ok) { err = "prefill: the layer split's prompt help (streams and events)"; return false; }
    helper_ = helper;
    m.help_pp = std::move(pp);
    return true;
}

// A one-chunk prompt of T tokens on a layer split: binds the stream-only peer to the helper stage's prompt buffers
// (that stage idles until this one hands its rows over).  False when it cannot help this prompt.
bool Prefill::bind_stage_helper(int64_t T) {
    Impl& m = *impl_;
    if (!m.help_pp || helper_ == nullptr || m.pp) return false;
    const double frac = split_help_frac(T);
    if (frac <= 0.0 || T < stream_all_min() || m.src == nullptr || m.ring <= STAGE || fused_ring()) return false;
    const slender::kernels::cpu::ExpertLayout& lay = slender::kernels::cpu::expert_layout();
    for (int64_t l = stage_lb_; l < stage_le_; ++l) {
        if (!(mmq_plan(m.device).any && mmq_plan(m.device).layer[(size_t) l])) return false;   // the peer computes on MMQ only
        if (lay.native && fused_nat_geom(N, FF) &&
            fused_nat_types_ok(lay.fmt[(size_t) l].gu_type, lay.fmt[(size_t) l].d_type, (int) N, (int) FF)) return false;
    }
    Impl& h = *helper_->impl_;
    // the helper's buffers must be laid out for this chunk (the serve path lends every stage's at once)
    if (h.T < T || h.mixed == nullptr || h.Xq == nullptr || h.Hq == nullptr || h.GU == nullptr || h.H == nullptr ||
        h.Dm == nullptr || h.src_dev == nullptr || h.ids_identity == nullptr || h.bounds_dev == nullptr ||
        h.grp_gu == nullptr || h.grp_d == nullptr || !h.mmq_ctx || h.ring <= STAGE)
        return false;
    PeerPrefill& P = *m.help_pp;
    P.T_max = T;
    P.cap_rows = T * K;
    P.G = T;                                  // one expert never has more rows than the chunk has tokens
    P.mixed = h.mixed;
    P.Xq_g = h.Xq;                            // the helper's per-layer buffers hold T * K rows: a group's T fit
    P.Hq_g = h.Hq;
    P.GU_g = h.GU;
    P.H_g = h.H;
    P.Dm_b[0] = h.Dm;
    P.Dm_b[1] = h.Dm + (size_t) T * N;
    P.src = h.src_dev;
    P.ident = h.ids_identity;
    P.bounds = h.bounds_dev;
    P.grp_gu = h.grp_gu;
    P.grp_d = h.grp_d;
    P.run_ctx = h.mmq_ctx.get();
    P.RP = std::min(h.ring, kSplitHelpRing);
    P.pstage.assign(h.stage_dev, h.stage_dev + P.RP);
    P.plive.assign((size_t) P.RP, 0);
    P.dm_live[0] = P.dm_live[1] = false;
    P.out_pending = false;
    P.ps_frac = frac;
    if (!P.p2p) {   // grown once to the largest chunk it helped
        auto grow = [](auto*& p, size_t& cap, size_t n) {
            if (cap >= n) return true;
            if (p) cudaFreeHost(p);
            p = nullptr;
            cap = 0;
            if (cudaHostAlloc((void**) &p, n * sizeof(*p), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
                cudaGetLastError();
                p = nullptr;
                return false;
            }
            cap = n;
            return true;
        };
        size_t bounds_cap = P.host_bounds ? PeerPrefill::kHostBounds : 0;
        if (!grow(P.host_x, P.host_x_cap, (size_t) T * N) || !grow(P.host_rows, P.host_rows_cap, (size_t) T * K * N) ||
            !grow(P.host_src, P.host_src_cap, (size_t) T * K) || !grow(P.host_bounds, bounds_cap, PeerPrefill::kHostBounds))
            return false;
    }
    const core::OnDevice on(P.dev);
    mmq::iota(P.ident, T * K, P.s);           // the helper's row table: a refill may have overwritten its slots
    return true;
}

bool Prefill::set_peer(core::PeerExperts* peer, int64_t cap_rows, std::string& err) {
    Impl& m = *impl_;
    if (peer == nullptr || !peer->valid()) { m.pp.reset(); return true; }
    // Without P2P the activations and the result rows take the mapped host route of the layer split's helper
    // (SLENDER_PF_PEER_HOST=0: refuse as before, the prompt path then stays on the primary)
    const bool host_route_ok = [] { const char* v = std::getenv("SLENDER_PF_PEER_HOST"); return v == nullptr || std::atoi(v) != 0; }();
    if (!peer->p2p() && !host_route_ok) { err = "prefill peer: the two GPUs cannot access each other (no P2P)"; return false; }
    if (!mmq_plan(m.device).any) { err = "prefill peer: needs the MMQ prompt path"; return false; }
    {   // NVFP4: the peer's MMQ products have no per-expert scales (grp_tail, row_sd); its decode rows do
        const auto& lay = slender::kernels::cpu::expert_layout();
        for (const auto& f : lay.fmt)
            if (lay.native && f.tail_off) { err = "prefill peer: not for NVFP4 experts yet"; return false; }
    }
    if (slender::kernels::cpu::hadamard_spec().any()) {   // APR: the peer's MMQ share does not rotate; declined
        std::fprintf(stderr, "slenderengine: prefill peer: not used for a Hadamard-folded (APR) pack\n");
        m.pp.reset();
        return true;
    }
    auto pp = std::make_unique<PeerPrefill>();
    pp->peer = peer;
    pp->p2p = peer->p2p();
    pp->T_max = m.T_max;
    pp->cap_rows = std::max<int64_t>(1, std::min<int64_t>(cap_rows, m.T_max * K));
    const int64_t R = pp->cap_rows;
    const MmqPlan& mp = mmq_plan(m.device);
    if (cudaEventCreateWithFlags(&pp->ev_in, cudaEventDisableTiming) != cudaSuccess) { err = "prefill peer: event"; return false; }
    if (!pp->p2p) {   // the host route's copies on a stream of their own (SLENDER_PF_PEER_XSTREAM=0: the compute stream)
        const char* xv = std::getenv("SLENDER_PF_PEER_XSTREAM");
        if ((xv == nullptr || std::atoi(xv) != 0) &&
            (cudaStreamCreateWithFlags(&pp->x_stream, cudaStreamNonBlocking) != cudaSuccess ||
             cudaEventCreateWithFlags(&pp->ev_x, cudaEventDisableTiming) != cudaSuccess)) {
            err = "prefill peer: copy stream";
            return false;
        }
    }
    int prev = 0;
    cudaGetDevice(&prev);
    pp->dev = peer->device();
    cudaSetDevice(pp->dev);
    bool ok = cudaStreamCreateWithFlags(&pp->s, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreateWithFlags(&pp->ev_done, cudaEventDisableTiming) == cudaSuccess;
    {
        const char* v = std::getenv("SLENDER_PF_PEER_OUT_PIPE");   // =0: one copy after the last group (the A/B)
        pp->out_pipe = (v == nullptr || std::atoi(v) != 0) || pp->compact;   // compact always pipes
    }
    if (ok && pp->out_pipe) {
        ok = cudaStreamCreateWithFlags(&pp->s_out, cudaStreamNonBlocking) == cudaSuccess;
        for (int i = 0; ok && i < PeerPrefill::kGrpEv; ++i)
            ok = cudaEventCreateWithFlags(&pp->ev_grp[i], cudaEventDisableTiming) == cudaSuccess;
    }
    auto take = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, bytes) != cudaSuccess) { ok = false; return nullptr; }
        pp->owned.push_back(p);
        return p;
    };
    pp->mixed = (float*) take((size_t) m.T_max * N * 4);
    {
        const char* v = std::getenv("SLENDER_PF_PEER_COMPACT");
        pp->compact = (v == nullptr || std::atoi(v) != 0) || !pp->p2p;   // the layer-sized path copies over P2P only
    }
    if (pp->compact) {
        pp->cap_rows = m.T_max * K;   // no row cap: only the row tables grow with it
        pp->G = m.T_max;              // one expert never has more rows than the chunk has tokens
        const int64_t Gr = pp->G;
        pp->Xq_g = take(mmq::q8_bytes(Gr, N));
        pp->Hq_g = take(mmq::q8_bytes(Gr, FF));
        pp->GU_g = (float*) take((size_t) Gr * (size_t) FF2 * 4);
        pp->H_g = (float*) take((size_t) Gr * (size_t) FF * 4);
        pp->Dm_b[0] = (float*) take((size_t) Gr * N * 4);
        pp->Dm_b[1] = (float*) take((size_t) Gr * N * 4);
        for (int b = 0; b < 2 && ok; ++b) ok = cudaEventCreateWithFlags(&pp->ev_dm[b], cudaEventDisableTiming) == cudaSuccess;
        const char* fs = std::getenv("SLENDER_PF_PEER_STREAM");
        pp->ps_frac = fs ? std::atof(fs) : 0.35;   // measured: 0.25-0.5 all ~1950-1970 at 32K, 0.35 best
        if (pp->ps_frac > 0.0 && !mp.fallback && m.T_max >= stream_all_min()) {
            pp->RP = 48;
            if (const char* pr = std::getenv("SLENDER_PF_PEER_RING"); pr != nullptr) pp->RP = std::atoi(pr);
            pp->pstage.assign((size_t) pp->RP, nullptr);
            pp->pcopied.assign((size_t) pp->RP, nullptr);
            pp->pused.assign((size_t) pp->RP, nullptr);
            pp->plive.assign((size_t) pp->RP, 0);
            ok = ok && cudaStreamCreateWithFlags(&pp->s_cp, cudaStreamNonBlocking) == cudaSuccess;
            for (int i = 0; ok && i < pp->RP; ++i) {
                pp->pstage[(size_t) i] = (uint8_t*) take((size_t) MAXBLOB());
                ok = ok && cudaEventCreateWithFlags(&pp->pcopied[(size_t) i], cudaEventDisableTiming) == cudaSuccess &&
                     cudaEventCreateWithFlags(&pp->pused[(size_t) i], cudaEventDisableTiming) == cudaSuccess;
            }
        } else {
            pp->ps_frac = 0.0;
        }
    } else {
        pp->Xq = take(mmq::q8_bytes(R, N));
        pp->Hq = take(mmq::q8_bytes(R, FF));
        pp->GU = (float*) take((size_t) R * (size_t) FF2 * 4);
        pp->H = (float*) take((size_t) R * (size_t) FF * 4);
        pp->Dm = (float*) take((size_t) R * N * 4);
    }
    const int64_t Rt = pp->cap_rows;
    if (!pp->p2p && pp->compact) {
        const char* v = std::getenv("SLENDER_PF_PEER_SUMS");
        pp->sums = v == nullptr || std::atoi(v) != 0;
    }
    if (pp->sums) {
        const char* v = std::getenv("SLENDER_PF_PEER_F16");
        // Strict FP32 on P2P-verified links (retire lossy FP16 truncation on P2P; non-P2P host route unchanged).
        pp->f16 = !pp->p2p && (v == nullptr || std::atoi(v) != 0) && N % 8 == 0;
        if (pp->f16) pp->sum16 = (uint16_t*) take((size_t) m.T_max * N * 2);
        const char* gv = std::getenv("SLENDER_PF_PEER_GATHER");
        pp->gather = gv == nullptr || std::atoi(gv) != 0;
        if (pp->gather) {   // tokens and starts (<= 2 rows + 1 per group) and rows: <= 3 x the rows + 2 per expert
            pp->adds_cap = 3 * (size_t) Rt + 2 * NE + 64;
            pp->adds = (int32_t*) take(pp->adds_cap * 4);
            pp->tcur.assign((size_t) m.T_max, 0);
        }
        pp->sum = (float*) take((size_t) m.T_max * N * 4);
        pp->wk = (float*) take((size_t) m.T_max * K * 4);
        pp->pair = (int32_t*) take((size_t) Rt * 4);
    }
    pp->src = (int32_t*) take((size_t) Rt * 4);
    pp->ident = (int32_t*) take((size_t) Rt * 4);
    pp->bounds = (int32_t*) take((size_t) (2 * (NE + NE / MMQ_GROUP + 2)) * 4);
    pp->grp_gu = (uint8_t*) take(MMQ_GROUP * mp.gu_max + MMQ_TAIL);
    pp->grp_d = (uint8_t*) take(MMQ_GROUP * mp.d_max + MMQ_TAIL);
    if (ok) {
        pp->ctx = std::make_unique<mmq::Context>();
        pp->run_ctx = pp->ctx.get();
        mmq::iota(pp->ident, pp->cap_rows, pp->s);
        peer_had_signs(*pp);   // APR: on the peer's device
        ok = cudaStreamSynchronize(pp->s) == cudaSuccess;
    }
    if (ok && !pp->p2p) {   // the host route's mapped buffers, sized for the largest chunk
        auto host = [&](auto*& ptr, size_t& cap, size_t n) {
            if (cudaHostAlloc((void**) &ptr, n * sizeof(*ptr), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
                cudaGetLastError();
                ptr = nullptr;
                ok = false;
                return;
            }
            cap = n;
        };
        size_t bounds_cap = 0, w_cap = 0, sum_cap = 0, pair_cap = 0;
        size_t x16_cap = 0, sum16_cap = 0;
        if (pp->f16) host(pp->host_x16, x16_cap, (size_t) m.T_max * N);
        else host(pp->host_x, pp->host_x_cap, (size_t) m.T_max * N);
        if (ok && pp->sums) {
            host(pp->host_w, w_cap, (size_t) m.T_max * K);
            if (ok && pp->f16) host(pp->host_sum16, sum16_cap, (size_t) m.T_max * N);
            else if (ok) host(pp->host_sum, sum_cap, (size_t) m.T_max * N);
            if (ok) host(pp->host_pair, pair_cap, (size_t) pp->cap_rows);
            size_t adds_cap = 0;
            if (ok && pp->gather) host(pp->host_adds, adds_cap, pp->adds_cap);
        } else if (ok) {
            host(pp->host_rows, pp->host_rows_cap, (size_t) pp->cap_rows * N);
        }
        if (ok) host(pp->host_src, pp->host_src_cap, (size_t) pp->cap_rows);
        if (ok) host(pp->host_bounds, bounds_cap, PeerPrefill::kHostBounds);
        if (!ok) {
            cudaSetDevice(prev);
            err = "prefill peer: the host route's pinned buffers (" +
                  std::to_string(((size_t) pp->cap_rows * N * 4 + (size_t) m.T_max * N * 4) >> 20) + " MiB) do not fit in RAM";
            return false;
        }
    }
    size_t fb = 0, tb = 0;
    cudaMemGetInfo(&fb, &tb);
    cudaSetDevice(prev);
    if (!ok) { err = "prefill peer: the peer's buffers do not fit (raise --peer-reserve-mib or lower --peer-prefill-rows)"; return false; }
    std::fprintf(stderr, "slenderengine prefill: peer GPU %d computes its experts' rows of each prompt chunk (up to %lld rows per "
                         "layer%s%s); %zu MiB left free on it\n", pp->dev, (long long) pp->cap_rows,
                 pp->p2p ? "" : (pp->sums ? (pp->f16 ? ", no P2P: through mapped host memory in FP16, one weighted sum per token back"
                                                     : ", no P2P: through mapped host memory, one weighted sum per token back")
                                          : ", no P2P: through mapped host memory"),
                 pp->compact ? (pp->ps_frac > 0.0 ? (", compact group buffers, streams " + std::to_string((int) (pp->ps_frac * 100 + 0.5)) +
                                                    "% of the primary's streamed experts through a " + std::to_string(pp->RP) + "-slot ring").c_str()
                                                 : ", compact group buffers") : "", fb >> 20);
    // APR: this path rotates on the peer too (peer_had_signs), but no P2P pair has run it end to end with a
    // Hadamard-folded pack yet (the validated two-GPU runs had no P2P, so their prompts stayed on the first GPU)
    if (slender::kernels::cpu::hadamard_spec().any())
        std::fprintf(stderr, "slenderengine prefill: warning: prompt processing on a P2P peer GPU is not validated end to end "
                             "with Hadamard-folded experts yet\n");
    m.pp = std::move(pp);
    return true;
}

void Prefill::set_p2p_peer_hint(bool on) { g_p2p_peer_hint.store(on, std::memory_order_relaxed); }
bool Prefill::p2p_peer_hint() { return g_p2p_peer_hint.load(std::memory_order_relaxed); }

bool Prefill::set_p2p_peers(const std::vector<P2pPeerSource>& peers, std::string& err) {
    Impl& m = *impl_;
    if (m.p2p_pool) {
        m.p2p_pool->close();
        m.p2p_pool.reset();
    }
    if (peers.empty() || m.g == nullptr || m.device < 0 || m.T_max <= 0) return false;
    if (P2pPrefillPool::env_disabled()) return false;
    if (slender::kernels::cpu::hadamard_spec().any()) return false;
    auto pool = std::make_unique<P2pPrefillPool>();
    if (!pool->init(m.device, peers, m.g->n_layers, m.g->n_expert, m.T_max, K, N, FF, err)) {
        return false;
    }
    m.p2p_pool = std::move(pool);
    // Supersede legacy host-staged/MMQ PeerPrefill when P2pPrefillPool is active.
    m.pp.reset();
    return true;
}

void Prefill::set_pinned_share(double share) { g_pinned_share = share; }
void Prefill::set_ring_override(int slots) { g_ring_override = slots > 0 ? slots : 0; }
void Prefill::set_ring_budget(int slots, int64_t small_max) {
    g_ring_budget = slots > 0 ? slots : 0;
    g_ring_small_max = small_max > 0 ? small_max : 0;
}
double Prefill::pinned_share() { return g_pinned_share; }
int64_t Prefill::stream_all_min_tokens() { return stream_all_min(); }

// --prefill-pipe (opt-in; SLENDER_PREFILL_PIPE): a layer split reads a prompt as a pipeline - stage s reads chunk c while
// stage s+1 reads chunk c-1. A stage-chunk costs its layers x (b + a C): a fixed part per chunk (b: the pass over the
// layer's experts - dequantized, or streamed over PCIe where they are not in VRAM) and a part per token (a). The prompt
// then takes about sum_i (b + a C_i) + (S - 1) max_i (b + a C_i) for chunks C_i over S stages: few large or uneven
// chunks keep the later stages waiting (a 10.7K prompt in a 7680 and a 3011 chunk over four GP100 dies: the first
// stage carried 24 of 36 s), many small ones pay b again and again. In units of a that is k r + n + (S - 1)(r + C) for
// k chunks of C tokens (the last one the rest) and r = b/a, so the rule tries every chunk count from the fewest the
// buffers allow, each chunk evened out on the 256-token grid and at least 512, and keeps the cheapest - when it beats
// today's split (chunks of `cap`, the last the rest) by 3%. r differs by an order of magnitude between rigs: ~700 tokens
// on four GP100 dies (every expert in VRAM, slow arithmetic), ~5000 on two RTX 3090 Ti (fast arithmetic, part of the
// experts streamed per chunk), and a wrong r costs (1024 on two RTX 4090: 22-36% slower). The engine neither guesses r
// nor learns it from the prompts it serves - that made a prompt's chunks, and so its output bits, depend on how busy
// the PC happened to be: setup's --calibrate measures it once (tools/calibrate.py) and writes `--prefill-pipe <r>`.
// `--prefill-pipe 1` needs no r: SLENDER_PREFILL_EQUAL's rule - today's chunk count evened out, only when today's last
// chunk has stream_all_min() tokens or more.  A chunk that size streams every expert its stage does not hold, a shorter
// one only the experts it routes to: a tail of a few tokens is nearly free, and evening it out would add a full pass
// (two RTX 4090, a prompt 25 tokens past 8192: 25% slower).  --calibrate tries it like the other values.
namespace {
double g_pipe = -1.0;       // --prefill-pipe; < 0: not given (SLENDER_PREFILL_PIPE, else auto on multi-GPU)
double g_pipe_req = -1.0;   // the `pipe=` request key; < 0: none
double pipe_value() {
    if (g_pipe_req >= 0.0) return g_pipe_req;
    if (g_pipe >= 0.0) return g_pipe;
    static const double env = [] {
        const char* v = std::getenv("SLENDER_PREFILL_PIPE");
        return v != nullptr && v[0] != '\0' ? std::max(0.0, std::atof(v)) : -1.0;
    }();
    return env;
}
}  // namespace
void Prefill::set_pipe(double value) { g_pipe = value; }
void Prefill::set_pipe_request(double value) { g_pipe_req = value; }
double Prefill::pipe_setting() { return pipe_value(); }
namespace {
// b/a in whole tokens: 0 for none (or NaN), at most 2^20 (llround of an infinity is undefined - `pipe=inf` parses)
int64_t ratio_tokens(double ratio) { return ratio > 0.0 ? (int64_t) std::llround(std::min(ratio, 1048576.0)) : 0; }
}  // namespace
int64_t Prefill::pipe_key(double value) {
    if (value < 0.0) return -2;   // auto multi-GPU pipeline balancing
    return !(value > 0.0) ? -1 : value <= 1.0 ? 0 : ratio_tokens(value);
}
// In whole tokens (r rounded): integer sums and a 97/100 test, so a near-tie cannot fall one way in one build and the
// other way in another (the same chunks as the double version for every whole r: an exact 97% is not better).
int64_t Prefill::pipeline_chunk(int64_t n, int64_t cap, int stages, double ratio) {
    if (stages < 2 || n <= 0 || cap <= 0) return cap;
    const int64_t r = ratio_tokens(ratio), S1 = stages - 1;
    if (r == 0) {
        // `--prefill-pipe 1`: SLENDER_PREFILL_EQUAL's rule (#693, generate.cpp equal_chunk) - today's chunk count, evened
        // out on the 256-token grid, only when today's last chunk streams every expert anyway (stream_all_min tokens or
        // more): evening a short tail out would add a full pass over the experts (two RTX 4090: 25% slower)
        const int64_t k = (n + cap - 1) / cap;
        const int64_t last = n - (k - 1) * cap;
        if (k <= 1 || last < stream_all_min()) return cap;
        const int64_t per = (n + k - 1) / k;
        return std::min(cap, ((per + 255) / 256) * 256);
    }
    auto cost = [&](int64_t c) {   // chunks of c tokens, the last the rest
        const int64_t k = (n + c - 1) / c;
        return k * r + n + S1 * (r + std::min(c, n));
    };
    const int64_t today = std::min(n, cap);
    const int64_t today_cost = cost(today);
    const int64_t k_min = (n + cap - 1) / cap;
    const int64_t k_max = ratio > 0.0 ? std::max<int64_t>(k_min, std::min<int64_t>(64, (n + 511) / 512)) : k_min;
    int64_t best = today;
    int64_t best_cost = today_cost;
    for (int64_t k = k_min; k <= k_max; ++k) {
        const int64_t c = std::min(cap, std::max<int64_t>(512, (((n + k - 1) / k + 255) / 256) * 256));
        const int64_t v = cost(c);
        if (v < best_cost) { best_cost = v; best = c; }
    }
    return (best < today && 100 * best_cost < 97 * today_cost) ? best : cap;
}
int Prefill::stage_count() const {
    int stages = 1;
    for (const Prefill* p = next_; p != nullptr; p = p->next_) ++stages;
    return stages;
}
double Prefill::chain_residency() const {
    int64_t total = 0, res = 0;
    for (const Prefill* p = this; p != nullptr; p = p->next_) {
        if (!p->impl_ || !p->impl_->g) continue;
        const Impl& pm = *p->impl_;
        const int64_t ne = pm.g->n_expert;
        const int64_t lb = std::max<int64_t>(0, p->stage_lb_);
        const int64_t le = p->stage_le_ > 0 ? std::min<int64_t>(pm.g->n_layers, p->stage_le_) : pm.g->n_layers;
        for (int64_t l = lb; l < le; ++l) {
            total += ne;
            if (pm.src == nullptr) {
                res += ne;
            } else if (pm.host_res && pm.cache) {
                const int32_t* row = pm.host_res + (size_t) l * (size_t) ne;
                for (int64_t e = 0; e < ne; ++e)
                    if (row[e] >= 0) ++res;
            }
        }
    }
    return total > 0 ? (double) res / (double) total : 0.0;
}
int64_t Prefill::plan_chunk(int64_t n) const {
    const double pipe = pipe_value();
    const int stages = stage_count();
    if (hand_in_ != nullptr || stages < 2 || !impl_) return 0;
    if (pipe == 0.0 || std::isnan(pipe)) return 0;   // explicitly disabled (--prefill-pipe 0 / SLENDER_PREFILL_PIPE=0)
    if (pipe < 0.0) {
        // Auto-enabled multi-GPU pipeline chunk balancing when n_stages >= 2 and SLENDER_PREFILL_PIPE is unset.
        // Clamped to >= 512 tokens inside pipeline_chunk() so Tensor Core GEMMs stay saturated.
        if (n < 1024) return 0;
        bool any_borrowed = false;
        for (const Prefill* p = this; p != nullptr; p = p->next_)
            if (p->impl_ && p->impl_->borrowed) { any_borrowed = true; break; }
        if (any_borrowed || chain_residency() < 0.999)
            return n <= impl_->T ? 0 : pipeline_chunk(n, impl_->T, stages, 0.0);
        return pipeline_chunk(n, impl_->T, stages, 200.0);
    }
    return pipeline_chunk(n, impl_->T, stages, pipe > 1.0 ? pipe : 0.0);
}
void Prefill::force_chunk(int64_t chunk, bool single, bool planned) {
    force_chunk_ = chunk;
    force_single_ = single;
    force_planned_ = planned;
}
void Prefill::log_plan(int64_t n, int64_t chunk, int stages) {
    const double pipe = pipe_value();
    std::fprintf(stderr, "slenderengine prefill: %lld tokens in %lld-token chunks over %d stages (--prefill-pipe %s)\n",
                 (long long) n, (long long) chunk, stages,
                 pipe < 0.0 ? "auto"
                            : pipe > 1.0 ? (std::to_string((long long) ratio_tokens(pipe)) + ": b/a").c_str()
                                         : "1: today's chunk count, evened out");
}
int64_t Prefill::chain_experts_streamed() const {
    int64_t sum = 0;
    for (const Prefill* p = this; p != nullptr; p = p->next_) sum += p->stats_.experts_streamed;
    return sum;
}

uint64_t Prefill::bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk, bool src) {
    return bytes_needed_impl(g, ss, chunk, false, src);
}

// What `init` really allocates when the prompt path owns its buffers (no loan): every cudaMalloc rounds up to a 2 MiB
// page, and the ring is one allocation (carve).  `bytes_needed` stays the borrowed region's sum.
uint64_t Prefill::bytes_needed_owned(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                      bool src) {
    return bytes_needed_impl(g, ss, chunk, true, src);
}

uint64_t Prefill::bytes_needed_impl(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                    bool owned_pages, bool src) {
    pf_set_geom(g, ss.k);
    // the same allocation sequence as `init` (`carve`), counted - with the MoE layout `carve` picks for the same source
    const size_t T = (size_t) chunk;
    bool ok = true;
    Alloc o;
    o.count_only = true;
    if (owned_pages) o.granule = 2ull << 20;
    const int64_t gs_elems = gemm_scratch_elems(chunk);
    o.take<uint16_t>((size_t) gs_elems, ok);
    o.take<uint8_t>(GEMM_WS, ok);
    if (gemm_dequant_side()) o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);   // SLENDER_DEQUANT_SIDE: the second scratch
    auto f = [&](size_t n) { o.take<float>(n, ok); };
    // `carve`'s order, buffer for buffer: emb, R, xn, grs, xn16, lo, lo16, gated, inj, mixed, mixed_bf, mixed_h,
    // bo aliases emb. This counted `xn` unconditionally (carve takes it only under SLENDER_GR_UNFUSED) and never counted
    // `grs`.  Net over-count T*(D-HC)*4 bytes: 42 MB at a 1024-token chunk, 252 MB (48 Q8_0 slots) at 6144 - the
    // prompt path was told it had less room than it did.  Safe - the direction is over-estimating, and `take`
    // still bounds-checks - but it under-sizes every loan, so every chunk the scan picks is one step smaller.
    if (ring_bytes_on()) {
        f(T * N); f(T * D);
        if (gr_unfused()) f(T * D);
        f(T * HC);
    } else {   // SLENDER_RING_BYTES=0: 0.1.39's count
        f(T * N); f(T * D); f(T * D);
    }
    const bool hcr = pf_hc_region();
    if (!hcr) { o.take<uint16_t>(T * (D + (hc_pad() ? XN_PAD : 0)), ok); f(T * LR); o.take<uint16_t>(T * LR, ok); f(T * D); }
    f(T * HC);
    if (pf_fuse_inject_mode() > 0) f(T * HC);
    f(T * N); o.take<uint16_t>(T * N, ok); o.take<uint16_t>(T * N, ok);
    if (!emb_reuse_account()) f(T * N);   // bo: aliases emb in carve; still counted unless SLENDER_EMB_REUSE_ACCOUNT=1
    const bool f16_io = prompt_f16();   // the current device's mode (the stage's), as Prefill::init will decide it
    if (!hcr && bf16x2_hc(f16_io)) { o.take<uint16_t>(T * D, ok); o.take<uint16_t>(T * LR, ok); }
    if (bf16x2(f16_io)) o.take<uint16_t>(T * N, ok);
    o.take<int32_t>(T * slender::kernels::kStepCount, ok);
    slender::kernels::QsaShapes s = core::qsa_shapes(g);
    const int64_t cap = slender::kernels::qsa_selection_width(slender::kernels::kTopkMaxCells, s);
    const int64_t max_blocks = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    const int64_t tail_req = slender::prefill::loan_rules::scoped_tail();
    o.take<uint8_t>((size_t) std::max({gdn_set_bytes(T), qsa_set_bytes(T, cap, max_blocks, 256, 32, s),
                                       moe_set_bytes(T, g.n_expert, fused_layout(T, src), tail_req),
                                       hcr ? hc_set_bytes(T, f16_io) : (uint64_t) 0}), ok);
    if (need_fp16_dq(mmq_plan()))
        for (int i = 0; i < DQ; ++i) { o.take<uint16_t>((size_t) FF2 * (size_t) N, ok); o.take<uint16_t>((size_t) N * (size_t) FF, ok); }
    if (mmq_plan().any) {
        const MmqPlan& mp = mmq_plan();
        o.take<int32_t>(T * K, ok);
        o.take<int32_t>(bounds_ints(g.n_expert), ok);
        o.take<uint8_t>(MMQ_GROUP * mp.gu_max + MMQ_TAIL, ok);
        o.take<uint8_t>(MMQ_GROUP * mp.d_max + MMQ_TAIL, ok);
        if (ws::mode() != 0) {   // carve's SLENDER_MMQ_WS offsets and chunks
            o.take<int64_t>((size_t) g.n_expert, ok);
            o.take<int32_t>(4 * ws::max_chunks((int64_t) T * K, g.n_expert), ok);
        }
    }
    if (owned_pages) {
        if (stage_slots(T) > 0) o.take<uint8_t>((size_t) stage_slots(T) * (size_t) MAXBLOB(), ok);   // one allocation
    } else {
        for (int i = 0; i < stage_slots(T); ++i) o.take<uint8_t>((size_t) MAXBLOB(), ok);
    }
    f(T * N);
    f((size_t) g.hc_dim());
    slender::kernels::KvHostPools stage;
    take_stage(o, ss, s, stage, ok);
    return o.used + (8u << 20);   // alignment slack
}

uint64_t Prefill::bytes_needed_no_ring(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                        bool src) {
    return bytes_needed(g, ss, chunk, src) - (uint64_t) stage_slots((size_t) chunk) * (uint64_t) MAXBLOB();
}

int64_t Prefill::ring_default_slots() {
    return default_ring_slots();
}

int64_t Prefill::ring_cap_for(int64_t old_chunk) {
    // 0.1.39b (#583, measured on the RTX 5070): giving up ring slots for a bigger chunk paid where 0.1.39's ring held
    // the chunk at 4096 or less (IQ3_XXS 32K prompts +14% to +26%: 4096/384 -> 6656/56) and lost where 0.1.39 already
    // read 6144-token chunks (the Coder: 6144/384 -> 7936/199, 32K -12%).  From kKeepRingChunk on the ring keeps its
    // 0.1.39 size and the scan only looks for a bigger chunk next to it (IQ3_XXS unpinned 6144/96 -> 6912/96: +9%).
    constexpr int64_t kKeepRingChunk = 6144;
    return old_chunk >= kKeepRingChunk ? ring_default_slots() : ring_max_slots();
}

// the unpinned arm keeps its measured 96 (the PR's rule; the byte budget would have been ~49 slots on IQ3_S)
int64_t Prefill::ring_max_slots() {
    int64_t r = g_pinned_share >= 0.9 ? (int64_t) ring_budget_slots() : (int64_t) (std::min)(96, ring_cap());
    if (fused_ring()) r = (std::min)(r, (int64_t) kFusedDefaultRing);
    if (!fused_ring() && NE > 0) r = (std::min)(r, (std::max)(int64_t{64}, NE / 2 + 32));
#if defined(SLENDER_USE_HIP)
    if (!hip_is_gfx12()) r = (std::min)(r, int64_t{64});
#endif
    return r;
}

int64_t Prefill::ring_slots_for(int64_t chunk) { return ring_slots((size_t) chunk); }
void Prefill::set_cpu_pool(kernels::cpu::ExpertPool* pool) { cpu_pool_ = pool; }
void Prefill::arm_cpu_share(bool applies, bool by_default) {
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
    if (applies && by_default && cpu_share_explicit() == -2.0) {
        const int sdev = share_cur_dev();
        const bool first_arm = !g_share_default;
        g_share_default = true;
        // BW-H: the link-aware limit and expert width (sm_120, sm_89, sm_86 by default; SLENDER_PREFILL_CPU_SHARE_AUTO=0 keeps 3,072 / 8)
        const auto& cctx = slender::prefill::share_rules::card_share_context();
        const int64_t res = cctx.resident.load(std::memory_order_acquire);
        if (g_share_limit_arch[sdev].load(std::memory_order_acquire) == 0 && res >= 0 && cctx.link_gbps > 0.0) {
            int dev = sdev, major = 0, minor = 0, integrated = 1;
            if (cudaGetDevice(&dev) == cudaSuccess) {
                cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
                cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev);
            }
            (void) cudaGetLastError();
            if (slender::prefill::share_rules::link_rule_enabled(true, integrated == 0, cctx.link_gbps > 0.0, major, minor, link_rule_env())) {
                slender::prefill::share_rules::LinkRuleIn in;
                in.link_gbps = cctx.link_gbps;
                in.pool_workers = cctx.pool_workers;
                in.resident = res;
                in.total = cctx.total.load(std::memory_order_relaxed);
                in.blob_mb = cctx.blob_mb;
                const auto r = slender::prefill::share_rules::link_rule(in);
                if (r.arm) {
                    g_share_limit_arch[sdev].store(r.limit, std::memory_order_release);
                    g_share_nt_arch[sdev].store(r.nt, std::memory_order_release);
                    std::fprintf(stderr, "prefill: CPU share rule: link %.1f GB/s, %lld of %lld experts not on card (%.1f GB, stream floor %.0f ms), %d pool threads: "
                                         "chunks up to %lld tokens take the share, experts of up to %d tokens go to CPU. "
                                         "SLENDER_PREFILL_CPU_SHARE_AUTO=0 keeps 3,072 and 8; SLENDER_PREFILL_CPU_SHARE_MAX / _NT override.\n",
                                 in.link_gbps, (long long) (in.total - in.resident), (long long) in.total,
                                 (double) (in.total - in.resident) * in.blob_mb / 1000.0, r.floor_ms, in.pool_workers,
                                 (long long) r.limit, (std::max)(r.nt, (int) slender::kernels::cpu::MAXT));
                }
            }
        }
        if (first_arm) {
            std::fprintf(stderr, "prefill: the CPU share is ON by default for prompt chunks up to %lld tokens (the idle CPU "
                                 "takes some of the experts the GPU would stream; answers can differ slightly from 0.1.40.3, "
                                 "mean KL ~0.004 below 1024 tokens, ~0.011 at 1-3K). SLENDER_PREFILL_CPU_SHARE=0 turns it off, "
                                 "SLENDER_PREFILL_CPU_SHARE_MAX=1024 keeps the old limit.\n", (long long) cpu_share_max());
        }
    }
#elif defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
    // Pillar A02: unlock link_rule on discrete HIP GPUs (RDNA2/3/4: gfx10xx/11xx/12xx) so slow PCIe links
    // (e.g. PCIe 3.0x8 ~6.5 GB/s) get link-probed CPU prefill sharing (NT=64, calibrated for 6C AVX2) with
    // 100% lossless FP32 accumulation; keep AMD-Q gfx12 fallback when link wasn't probed or _AUTO=0.
    if (applies && by_default && cpu_share_explicit() == -2.0) {
        const int sdev = share_cur_dev();
        if (g_share_limit_arch[sdev].load(std::memory_order_acquire) == 0) {
            cudaDeviceProp prop{};
            const bool have_prop = (cudaGetDeviceProperties(&prop, sdev) == cudaSuccess);
            if (!have_prop) (void) cudaGetLastError();
            const bool discrete = have_prop && (prop.integrated == 0);
            const auto& cctx = slender::prefill::share_rules::card_share_context();
            const int64_t res = cctx.resident.load(std::memory_order_acquire);
            bool armed_by_link = false;
            if (res >= 0 && cctx.link_gbps > 0.0 &&
                slender::prefill::share_rules::link_rule_enabled(false, discrete, true, prop.major, prop.minor, link_rule_env())) {
                slender::prefill::share_rules::LinkRuleIn in;
                in.link_gbps = cctx.link_gbps;
                in.pool_workers = cctx.pool_workers;
                in.resident = res;
                in.total = cctx.total.load(std::memory_order_relaxed);
                in.blob_mb = cctx.blob_mb;
                const auto r = slender::prefill::share_rules::link_rule(in);
                if (r.arm) {
                    g_share_default = true;
                    g_share_limit_arch[sdev].store(r.limit, std::memory_order_release);
                    g_share_nt_arch[sdev].store(r.nt, std::memory_order_release);
                    armed_by_link = true;
                    std::fprintf(stderr, "prefill: CPU share rule (HIP): link %.1f GB/s, %lld of %lld experts not on card (%.1f GB, stream floor %.0f ms), %d pool threads: "
                                         "chunks up to %lld tokens take the share, experts of up to %d tokens go to CPU. "
                                         "SLENDER_PREFILL_CPU_SHARE_AUTO=0 / SLENDER_PREFILL_CPU_SHARE=0 turn it off.\n",
                                 in.link_gbps, (long long) (in.total - in.resident), (long long) in.total,
                                 (double) (in.total - in.resident) * in.blob_mb / 1000.0, r.floor_ms, in.pool_workers,
                                 (long long) r.limit, (std::max)(r.nt, (int) slender::kernels::cpu::MAXT));
                }
            }
            if (!armed_by_link && have_prop && slender::core::gfx12_prefill_share_default(prop.gcnArchName)) {
                g_share_default = true;
                g_share_limit_arch[sdev].store(slender::prefill::share_rules::gfx12_share_limit(fused::gfx12_iq2s_default()), std::memory_order_release);
                std::fprintf(stderr, "prefill: the CPU share is ON by default for prompt chunks up to %lld tokens on this gfx12 card (the idle CPU "
                                     "takes some of the experts the GPU would stream; answers can differ slightly: first-token KL ~0.02 at 1K tokens, "
                                     "prompts of 500-1,000 tokens +18..+31%%, 2K and up unchanged). SLENDER_PREFILL_CPU_SHARE=0 or SLENDER_GFX12_DEFAULTS=0 turns it off, "
                                     "SLENDER_PREFILL_CPU_SHARE_MAX=1024 keeps a 1,024 limit.\n", (long long) cpu_share_max());
            }
        }
    }
#else
    (void) by_default;
#endif
    if (applies && cpu_share_on()) g_stream_min_share = cpu_share_max();
}

void Prefill::set_share_blocked(bool blocked) { g_share_blocked.store(blocked, std::memory_order_release); }
bool Prefill::ring_bytes_enabled() { return ring_bytes_on(); }
size_t Prefill::slot_guard_bytes() { return mmq::direct_slot_guard(); }

bool Prefill::nibble_prompt_check(std::string& why) {
    const auto& lay = slender::kernels::cpu::expert_layout();
    if (mmq::direct_mode() != 0) {
        why = "SLENDER_MMQ_DIRECT (the prompt MMQ would read the 4-bit slots in place)";
        return false;
    }
    for (int64_t l = 0; lay.native && l < (int64_t) lay.fmt.size(); ++l) {
        if (!core::nibble::layer(l).on) continue;
        const auto& f = lay.fmt[(size_t) l];
        const char* w = !mmq_plan().any || (size_t) l >= mmq_plan().layer.size() || !mmq_plan().layer[(size_t) l]
                            ? "no prompt MMQ for it (the FP16 path dequantizes GGUF blocks)"
                        : mmq_plan().wmma_only[(size_t) l] ? "the WMMA tiles read GGUF blocks"
                        : (fused_nat_geom(f.n_embd, f.n_ff) && fused_nat_types_ok(f.gu_type, f.d_type, (int) f.n_embd, (int) f.n_ff))
                              ? "the fused prompt kernels read GGUF blocks"
                        : mmq::matrix_bytes(f.gu_type, 2 * f.n_ff, f.n_embd) != (size_t) core::nibble::kRows * f.gu_row ||
                                  mmq::matrix_bytes(f.d_type, f.n_embd, f.n_ff) != f.bytes - f.down_off
                            ? "MMQ's matrices are not the blob's [gate | up] and down"
                            : nullptr;
        if (w != nullptr) {
            why = "layer " + std::to_string(l) + ": " + w;
            return false;
        }
    }
    return true;
}

namespace {

const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err) {
    const core::WeightRef* r = v.get(suffix);
    if (!r) err = v.name(suffix) + " is missing";
    return r;
}
// SLENDER_COLD_TRACE=1 (diagnostic): the wall time of the first 80 dense projections of the process, each synchronized, to show
// which first calls pay a one-time cost (library / code object loads).
struct ColdTrace {
    bool on; int n = 0; std::chrono::steady_clock::time_point t0;
    ColdTrace() { const char* e = std::getenv("SLENDER_COLD_TRACE"); on = e != nullptr && e[0] == '1'; }
    bool begin() {
        if (!on || n >= 80) return false;
        cudaDeviceSynchronize();
        t0 = std::chrono::steady_clock::now();
        return true;
    }
    void end(const char* what, const std::string& name, int64_t T, int64_t N, int64_t K) {
        cudaDeviceSynchronize();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++n;
        std::fprintf(stderr, "slender cold-trace: #%d %s %s T=%lld N=%lld K=%lld %.2f ms\n", n, what, name.c_str(), (long long) T,
                     (long long) N, (long long) K, ms);
    }
};
ColdTrace g_cold;
#if defined(SLENDER_HAVE_LORA)
thread_local void* g_pf_lora_h = nullptr;
struct PfLoraScope {
    void* prev;
    explicit PfLoraScope(void* h) : prev(g_pf_lora_h) { g_pf_lora_h = h; }
    ~PfLoraScope() { g_pf_lora_h = prev; }
};
bool ensure_pf_lora_h(void*& buf, size_t& cap_bytes, const core::LoraSet* lora, int64_t max_t, std::string& err) {
    if (lora == nullptr || lora->empty() || lora->max_rank() <= 0 || max_t <= 0) return true;
    const size_t need = (size_t) max_t * (size_t) lora->max_rank() * sizeof(uint16_t);
    if (buf != nullptr && cap_bytes >= need) return true;
    if (buf != nullptr) { cudaFree(buf); buf = nullptr; cap_bytes = 0; }
    if (cudaMalloc(&buf, need) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "prefill: failed to allocate LoRA scratch buffer (" + std::to_string(need) + " bytes)";
        return false;
    }
    cap_bytes = need;
    return true;
}
#endif
bool native_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
                 std::string& err, int64_t ldy = 0, int64_t ldx = 0) {
    if (!w->native_data) { err = "prefill: " + name + " has no native GGUF blocks (run with --native)"; return false; }
    const bool ct = g_cold.begin();
    gm.native(X, w->native_type, w->native_data, Y, T, w->ne1, w->ne0, ldy, 0.0f, ldx);
#if defined(SLENDER_HAVE_LORA)
    if (w->lora != nullptr && g_pf_lora_h != nullptr) {
        slender::kernels::lora_prefill_add_f16(X, *w->lora, Y, (int) T, g_pf_lora_h,
                                              (int) ldx, (int) ldy, gm.cublas_handle(), gm.stream());
    }
#endif
    if (ct) g_cold.end("native", name, T, w->ne1, w->ne0);
    return true;
}
bool native_proj_multi(Gemm& gm, const core::WeightRef* const* ws, float* const* ys, int nsegs,
                       const uint16_t* X, int64_t T, std::string& err, int64_t ldx = 0) {
    NativeMultiSeg segs[3]{};
    const int64_t K = ws[0]->ne0;
    for (int i = 0; i < nsegs; ++i) {
        if (!ws[i]->native_data) {
            err = "prefill: native_proj_multi weight has no native GGUF blocks (run with --native)";
            return false;
        }
        segs[i] = {ws[i]->native_type, ws[i]->native_data, ys[i], ws[i]->ne1, 0};
    }
    const bool ct = g_cold.begin();
    gm.native_multi(X, segs, nsegs, T, K, ldx);
#if defined(SLENDER_HAVE_LORA)
    if (g_pf_lora_h != nullptr) {
        for (int i = 0; i < nsegs; ++i) {
            if (ws[i]->lora != nullptr) {
                slender::kernels::lora_prefill_add_f16(X, *ws[i]->lora, ys[i], (int) T, g_pf_lora_h,
                                                      (int) ldx, 0, gm.cublas_handle(), gm.stream());
            }
        }
    }
#endif
    if (ct) g_cold.end("native_multi", "multi", T, segs[0].N, K);
    return true;
}
bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
               std::string& err, int64_t ldy = 0, const uint16_t* X_lo = nullptr, int64_t ldx = 0,
               void* stream = nullptr, bool x_f16 = false) {
    if (w->kind != core::WeightKind::Bf16InF32 || !w->data) { err = "prefill: " + name + " is not a resident BF16 tensor"; return false; }
    const uint16_t* wb = (const uint16_t*) w->data;
    if (w->q8_scale != nullptr) {
        // SLENDER_HC_REQ8: the GEMM takes bf16, so the int8 codes are expanded into one reused scratch on this stream
        static uint16_t* scratch = nullptr;
        static int64_t cap = 0;
        if (w->elements > cap) {
            if (scratch) cudaFree(scratch);
            if (cudaMalloc((void**) &scratch, (size_t) w->elements * 2) != cudaSuccess) {
                scratch = nullptr; cap = 0; err = "prefill: the SLENDER_HC_REQ8 scratch"; return false;
            }
            cap = w->elements;
        }
        slender::kernels::hc_q8_to_bf16(w->data, w->q8_scale, scratch, (long long) w->elements, stream);
        wb = scratch;
    }
    const bool ct = g_cold.begin();
    gm.bf16(X, wb, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy, 0.0f, ldx, x_f16);
    if (ct) g_cold.end("bf16", name, T, w->ne1, w->ne0);
    if (X_lo) gm.bf16(X_lo, wb, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy, 1.0f);
#if defined(SLENDER_HAVE_LORA)
    if (w->lora != nullptr && g_pf_lora_h != nullptr) {
        if (x_f16) {
            slender::kernels::lora_prefill_add_f16(X, *w->lora, Y, (int) T, g_pf_lora_h,
                                                  (int) ldx, (int) ldy, gm.cublas_handle(), gm.stream());
        } else {
            slender::kernels::lora_prefill_add_bf16(X, *w->lora, Y, (int) T, g_pf_lora_h,
                                                   (int) ldx, (int) ldy, gm.cublas_handle(), gm.stream());
        }
    }
#endif
    return true;
}
bool bf16_proj_pair(Gemm& gm, const core::WeightRef* wa, const core::WeightRef* wb, const uint16_t* X, float* Ya,
                    float* Yb, int64_t T, const std::string& na, const std::string& nb, std::string& err,
                    int64_t ldy = 0, const uint16_t* X_lo = nullptr) {
    if (wa->kind == core::WeightKind::Bf16InF32 && wb->kind == core::WeightKind::Bf16InF32 && wa->data && wb->data &&
        wa->q8_scale == nullptr && wb->q8_scale == nullptr && wa->ne0 == wb->ne0) {
        const BF16MultiSeg segs[2] = {
            {(const uint16_t*) wa->data, Ya, wa->ne1 > 0 ? wa->ne1 : 1, ldy},
            {(const uint16_t*) wb->data, Yb, wb->ne1 > 0 ? wb->ne1 : 1, ldy},
        };
        const bool ct = g_cold.begin();
        gm.bf16_multi(X, segs, 2, T, wa->ne0, 0.0f);
        if (ct) g_cold.end("bf16_multi", na + "+" + nb, T, segs[0].N + segs[1].N, wa->ne0);
        if (X_lo) gm.bf16_multi(X_lo, segs, 2, T, wa->ne0, 1.0f);
#if defined(SLENDER_HAVE_LORA)
        if (g_pf_lora_h != nullptr) {
            if (wa->lora != nullptr)
                slender::kernels::lora_prefill_add_bf16(X, *wa->lora, Ya, (int) T, g_pf_lora_h, 0, (int) ldy,
                                                       gm.cublas_handle(), gm.stream());
            if (wb->lora != nullptr)
                slender::kernels::lora_prefill_add_bf16(X, *wb->lora, Yb, (int) T, g_pf_lora_h, 0, (int) ldy,
                                                       gm.cublas_handle(), gm.stream());
        }
#endif
        return true;
    }
    if (!bf16_proj(gm, wa, X, Ya, T, na, err, ldy, X_lo)) return false;
    if (!bf16_proj(gm, wb, X, Yb, T, nb, err, ldy, X_lo)) return false;
    return true;
}

}  // namespace

namespace {
// SLENDER_PREFILL_TIMING=1: the prompt path's GPU time by phase.  Events are recorded on the compute stream in order;
// the time between two consecutive marks is charged to the phase of the first, so a gap where the GPU waits (for the
// host's expert grouping, or for an expert's copy) lands on the phase that was waiting.  Events are reused: the marks
// are folded at every MoE layer's host sync, after which all of them have completed.
enum PfPhase { kPfStart, kPfHc, kPfGdn, kPfQsa, kPfQsaIdx, kPfQsaSel, kPfQsaAttn, kPfRouter, kPfHostGroup, kPfGather,
               kPfWaitCopy, kPfDequant, kPfGemmGU, kPfGemmD, kPfCombine, kPfPle, kPfKvStage, kPfGdnConv, kPfGdnRec, kPfGdnOut, kPfHcWrite,
               kPfHcDown, kPfHcUp, kPfHcInj, kPfHcMix, kPfQsaIdxG, kPfQsaPrep,
               kPfCount };
const char* const kPfNames[kPfCount] = {"embed+steps", "hc read", "gdn", "qsa proj", "qsa indexer", "qsa select",
                                        "qsa attn", "router+shared", "host grouping", "gather", "wait copy", "dequant",
                                        "gemm gate/up", "gemm down", "combine", "ple", "kv stage", "gdn conv+gates",
                                        "gdn recurrence", "gdn out proj", "hc write", "hc read: down+silu", "hc read: up", "hc read: inject", "hc read: mix", "qsa: indexer gemms", "qsa: norm/rope/kv append/q prep"};
struct PfTimer {
    bool on = std::getenv("SLENDER_PREFILL_TIMING") != nullptr;
    std::vector<cudaEvent_t> ev;
    std::vector<int> ph;
    size_t used = 0;
    double ms[kPfCount] = {};
    void mark(int phase, cudaStream_t s) {
        if (!on) return;
        if (used == ev.size()) {
            cudaEvent_t e = nullptr;
            cudaEventCreate(&e);
            ev.push_back(e);
            ph.push_back(0);
        }
        ph[used] = phase;
        cudaEventRecord(ev[used], s);
        ++used;
    }
    // every recorded mark has completed (the stream was synchronized): charge the gaps, keep the last mark
    void fold() {
        if (!on || used < 2) return;
        for (size_t i = 0; i + 1 < used; ++i) {
            float t = 0.0f;
            if (cudaEventElapsedTime(&t, ev[i], ev[i + 1]) == cudaSuccess) ms[ph[i]] += t;
        }
        std::swap(ev[0], ev[used - 1]);
        std::swap(ph[0], ph[used - 1]);
        used = 1;
    }
    ~PfTimer() {
        for (cudaEvent_t e : ev) cudaEventDestroy(e);
    }
};
// multi-GPU: the peer's own timeline (SLENDER_PREFILL_TIMING): marks on the peer stream, folded with the primary's
enum PePhase { kPeIdle, kPeMoeIn, kPeMoeGemm, kPeMoeOut, kPeCount };
const char* const kPeNames[kPeCount] = {"idle", "moe in", "moe gemm", "moe out"};
struct PeTimer {
    bool on = std::getenv("SLENDER_PREFILL_TIMING") != nullptr;
    int dev = -1;
    std::vector<cudaEvent_t> ev;
    std::vector<int> ph;
    size_t used = 0;
    double ms[kPeCount] = {};
    void mark(int phase, cudaStream_t s) {   // the peer device is current
        if (!on) return;
        if (used == ev.size()) {
            cudaEvent_t e = nullptr;
            cudaEventCreate(&e);
            ev.push_back(e);
            ph.push_back(0);
        }
        ph[used] = phase;
        cudaEventRecord(ev[used], s);
        ++used;
    }
    void fold() {   // every mark has completed
        if (!on || used < 2) return;
        for (size_t i = 0; i + 1 < used; ++i) {
            float t = 0.0f;
            if (cudaEventElapsedTime(&t, ev[i], ev[i + 1]) == cudaSuccess) ms[ph[i]] += t;
        }
        std::swap(ev[0], ev[used - 1]);
        std::swap(ph[0], ph[used - 1]);
        used = 1;
    }
    ~PeTimer() {
        if (dev < 0) return;
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(dev);
        for (cudaEvent_t e : ev) cudaEventDestroy(e);
        cudaSetDevice(prev);
    }
};

// ---- KVA (SLENDER_KVA, research): the capture and oracle taps of the late layers' block inputs ---------------
//
// A capture run writes, for every layer at or after the split and every chunk, the chunk's multi-stream residual
// R [T, hc*n_embd] as it ENTERS the layer - exactly the vector a projector would have to produce.  One file per
// layer (`L<layer>.bin`), rows in position order, bf16 (fp32 with SLENDER_KVA_CAPTURE_FP32, for parity runs): a
// reader seeks straight to a position.  The oracle mode replays such a file in place of a projector, which is how
// the state-only path is checked against the full one before any weights are fitted.
struct KvaTap {
    std::string dir;
    bool fp32 = false;
    std::vector<std::FILE*> f;      // one per layer, opened on first use
    std::vector<int64_t> next_pos;  // where the next record must start (0: nothing written yet)
    std::vector<float> host;        // one chunk's rows, fp32
    std::vector<uint16_t> bf;       // their bf16 image
    std::string err;

    bool open(const std::string& d, bool is_fp32) {
        dir = d;
        fp32 = is_fp32;
        f.assign(128, nullptr);
        next_pos.assign(128, 0);
        return true;
    }
    void close() {
        for (std::FILE*& p : f) { if (p != nullptr) std::fclose(p); p = nullptr; }
    }
    /// A new cold read starts: a capture file holds one prompt's rows, so every layer starts over.
    void begin_prompt() {
        close();
        if (next_pos.empty()) next_pos.assign(f.size(), 0);
        for (int64_t& p : next_pos) p = 0;
    }
    std::string path(int64_t layer) const { return dir + "/L" + std::to_string((long long) layer) + ".bin"; }

    /// The chunk's rows of `layer` from the device residual `R` - a capture.
    bool write(int64_t layer, const float* R, int64_t T, int64_t p0, int64_t D, cudaStream_t cs) {
        if (layer < 0 || layer >= (int64_t) f.size()) { err = "kva capture: layer out of range"; return false; }
        if (next_pos[(size_t) layer] != p0) {
            err = "kva capture: layer " + std::to_string((long long) layer) + " expects position " +
                  std::to_string((long long) next_pos[(size_t) layer]) + ", got " + std::to_string((long long) p0) +
                  " (a capture needs one cold, in-order read)";
            return false;
        }
        host.resize((size_t) T * D);
        if (cudaMemcpyAsync(host.data(), R, (size_t) T * D * 4, cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
            cudaStreamSynchronize(cs) != cudaSuccess) {
            err = "kva capture: the residual copy failed";
            return false;
        }
        std::FILE*& p = f[(size_t) layer];
        if (p == nullptr) {
            p = std::fopen(path(layer).c_str(), "wb");
            if (p == nullptr) { err = "kva capture: cannot write " + path(layer); return false; }
        }
        if (fp32) {
            std::fwrite(host.data(), 4, (size_t) T * D, p);
        } else {
            bf.resize((size_t) T * D);
            for (size_t i = 0; i < bf.size(); ++i) {   // round to nearest even, as SLENDER_PREFILL_DUMP_R_ALL does
                uint32_t u;
                std::memcpy(&u, &host[i], 4);
                if ((u & 0x7fffffffu) > 0x7f800000u) {      // a NaN stays a quiet NaN (bf16_bits.hpp)
                    bf[i] = (uint16_t) ((u >> 16) | 64u);
                    continue;
                }
                u += 0x7fffu + ((u >> 16) & 1u);
                bf[i] = (uint16_t) (u >> 16);
            }
            std::fwrite(bf.data(), 2, bf.size(), p);
        }
        std::fflush(p);
        next_pos[(size_t) layer] = p0 + T;
        return true;
    }

    /// The chunk's rows of `layer` into the device residual `R` - an oracle replay.
    bool read(int64_t layer, float* R, int64_t T, int64_t p0, int64_t D, cudaStream_t cs) {
        if (layer < 0 || layer >= (int64_t) f.size()) { err = "kva oracle: layer out of range"; return false; }
        std::FILE*& p = f[(size_t) layer];
        if (p == nullptr) {
            p = std::fopen(path(layer).c_str(), "rb");
            if (p == nullptr) { err = "kva oracle: cannot read " + path(layer); return false; }
        }
        const int64_t n = T * D;
        const int64_t esz = fp32 ? 4 : 2;
        const long long off = (long long) ((int64_t) p0 * D * esz);
#if defined(_WIN32)
        const bool seek_ok = _fseeki64(p, off, SEEK_SET) == 0;
#else
        const bool seek_ok = fseeko(p, (off_t) off, SEEK_SET) == 0;
#endif
        if (!seek_ok) { err = "kva oracle: cannot seek " + path(layer); return false; }
        host.resize((size_t) n);
        if (fp32) {
            const size_t got = std::fread(host.data(), 4, (size_t) n, p);
            if (got != (size_t) n) {
                err = "kva oracle: short read of " + path(layer) + " at position " + std::to_string((long long) p0) +
                      ": wanted " + std::to_string((long long) n) + " values, got " + std::to_string((long long) got);
                return false;
            }
        } else {
            bf.resize((size_t) n);
            const size_t got = std::fread(bf.data(), 2, (size_t) n, p);
            if (got != (size_t) n) {
                err = "kva oracle: short read of " + path(layer) + " at position " + std::to_string((long long) p0) +
                      ": wanted " + std::to_string((long long) n) + " values, got " + std::to_string((long long) got);
                return false;
            }
            for (size_t i = 0; i < bf.size(); ++i) {   // bf16 -> fp32: the top half, exactly
                const uint32_t u = (uint32_t) bf[i] << 16;
                std::memcpy(&host[i], &u, 4);
            }
        }
        if (cudaMemcpyAsync(R, host.data(), (size_t) n * 4, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            err = "kva oracle: the upload failed";
            return false;
        }
        return true;
    }
};
}  // namespace

bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    err.clear();
    if (!core::qsa_kv_host_ensure(pos0 + n)) {
        err = "prefill: lazy host KV growth failed";
        return false;
    }
    // force_chunk is for this run only: taken before any early return can leave it to the next one
    const int64_t forced = hand_in_ == nullptr ? std::exchange(force_chunk_, 0) : 0;
    const bool forced_single = force_single_, forced_planned = force_planned_;
    Impl& m = *impl_;
    const core::OnDevice on_device(m.device);
#if defined(SLENDER_HAVE_LORA)
    if (!ensure_pf_lora_h(m.pf_lora_h, m.pf_lora_h_bytes, lora_, (std::max)(m.T_max, m.T), err)) return false;
    PfLoraScope pf_lora_scope(lora_ ? m.pf_lora_h : nullptr);
#endif
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    const auto t_start = Clock::now();
    const int64_t LB = stage_lb_, LE = stage_le_;
    // SLENDER_KVA: the approximate-prefix plan of this run, if it qualifies (a cold read of one long prompt, one
    // stage, no capture).  Positions [0, kva_frontier) are approximated in the layers at and after the split.
    const KvaConfig& kva = kva_config();
    const KvaEngine& kva_eng = kva_engine();
    const int64_t kva_suffix = kva.effective_suffix();
    bool kva_routine = false;
    const char* kva_why_not = kva.decline(kva_eng, pos0, n, LB, LE < 0 ? -1 : LE, (int64_t) g.n_layers,
                                          embd_rows != nullptr || has_device_images(), !tap_layers_.empty(), &kva_routine,
                                          g.n_layers != 48 || g.n_expert != 512);
    if (kva_why_not == nullptr && (g.n_layers != 48 || g.n_expert != 512)) {
        // SLENDER_KVA_ANY_MODEL=1 (research): allowed on a shape KVA was not measured on, with a warning once
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true))
            std::fprintf(stderr, "slenderengine prefill: WARNING: SLENDER_KVA_ANY_MODEL=1: KVA was only measured on Qwen3.8-Flash-Next "
                                 "(48 layers, 512 experts); this model has %lld layers and %lld experts\n",
                         (long long) g.n_layers, (long long) g.n_expert);
    }
    const bool kva_run = kva_why_not == nullptr;
    const int64_t kva_split = std::min<int64_t>(std::max<int64_t>(kva.split, 1), g.n_layers);
    const int64_t kva_frontier = std::max<int64_t>(0, n - kva_suffix);
    static KvaTap kva_capture;   // process-wide: one cold read at a time, so the per-layer position is enough
    static KvaTap kva_oracle;
    int64_t kva_positions = 0, kva_chunks = 0;   // what actually took the approximate path (diagnostics)
    kva_floor_ = 0;   // this run's: raised below as chunks are approximated
    if (kva.capture && kva_capture.f.empty()) kva_capture.open(kva.capture_dir, kva.capture_fp32);
    if (kva.capture && pos0 == 0 && hand_in_ == nullptr) kva_capture.begin_prompt();   // one prompt per capture
    if (kva_run && kva.mode == KvaConfig::Mode::Oracle && kva_oracle.f.empty())
        kva_oracle.open(kva.oracle_dir, kva.oracle_fp32);
    // The direct successor's future lives on the Prefill object. Intermediate
    // stages therefore do not drain the complete remaining GPU chain here.
    double host_sync_ms = 0, host_chunk_ms = 0, host_setup_ms = 0;   // SLENDER_PREFILL_TIMING: the host's share
    slender::kernels::QsaShapes s = core::qsa_shapes(g);
    const bool kv_prefetch = kv_prefetch_enabled();
    const bool kv_unstage_async = kv_host_dma_enabled() && kv_unstage_async_enabled((std::max)(n, m.T)) && m.stage.present();
    if (kv_prefetch || kv_unstage_async) {
        if ((!m.kv_copy && cudaStreamCreateWithFlags(&m.kv_copy, cudaStreamNonBlocking) != cudaSuccess) ||
            (kv_prefetch && !m.kv_released && cudaEventCreateWithFlags(&m.kv_released, cudaEventDisableTiming) != cudaSuccess) ||
            (kv_prefetch && !m.kv_ready && cudaEventCreateWithFlags(&m.kv_ready, cudaEventDisableTiming) != cudaSuccess) ||
            (kv_unstage_async && !m.kv_unstage_start && cudaEventCreateWithFlags(&m.kv_unstage_start, cudaEventDisableTiming) != cudaSuccess) ||
            (kv_unstage_async && !m.kv_unstage_done && cudaEventCreateWithFlags(&m.kv_unstage_done, cudaEventDisableTiming) != cudaSuccess)) {
            err = "prefill: KV copy stream/events";
            return false;
        }
    }
    // An early return must drain DMA before the caller refills the borrowed expert slots.
    struct KvDrain {
        cudaStream_t stream;
        ~KvDrain() { if (stream) cudaStreamSynchronize(stream); }
    } kv_drain{(kv_prefetch || kv_unstage_async) ? m.kv_copy : nullptr};
    KvDrain ple_drain{m.ple_copy};   // SLENDER_PLE_COPY_STREAM: no upload left in flight from a buffer the next run refills
    int64_t kv_prefetches = 0;
    bool kv_unstage_inflight = false;
    SparseKvStats skv_stats{};
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
    // layer split: a prompt of one chunk runs the stages one after the other, so the next stage's GPU idles while
    // this one reads; it streams and computes a share of this stage's experts then (set_stage_helper), in the
    // place of a --peer-device peer, and gives the stage back its own buffers when the run ends
    // the chunk this prompt is read in: the buffers' size, or with --prefill-pipe on a layer split the one that keeps
    // every stage busy (pipeline_chunk: 1 evens today's chunk count out, a number > 1 is the rig's b/a). Only the first
    // stage chooses: a later one is handed one chunk at a time. A run the engine forced (force_chunk: one part of a
    // segment it planned on its whole length) reads in that chunk and keeps the segment's single/planned flags.
    if (forced > m.T) {
        err = "prefill: a forced chunk of " + std::to_string((long long) forced) + " tokens is larger than the buffers' " +
              std::to_string((long long) m.T);
        return false;
    }
    const int64_t planned_C = forced > 0 ? 0 : plan_chunk(n);
    const int64_t C = forced > 0 ? forced : planned_C > 0 ? planned_C : m.T;
    if (planned_C > 0 && C < std::min(n, m.T)) log_plan(n, C, stage_count());
    const bool single_chunk = hand_in_ == nullptr ? (forced > 0 ? forced_single : n <= C) : single_chunk_;
    // a read the pipe chunked takes no CPU share: its chunks overlap on the stages by design, and which stage won the
    // pool would decide which experts the CPU computed (other bits) - timing, where the chunks are a function of n
    const bool pipe_chunked = hand_in_ == nullptr ? (forced > 0 ? forced_planned : planned_C > 0 && C < std::min(n, m.T))
                                                  : pipe_chunked_;
    const bool helped = single_chunk && bind_stage_helper(n);
    if (helped) std::swap(m.pp, m.help_pp);
    struct HelpScope {
        Impl& m;
        bool on;
        ~HelpScope() {
            if (!on) return;
            const core::OnDevice d(m.pp->dev);   // its work is done before the stage hands over; settle its streams
            cudaStreamSynchronize(m.pp->s_cp);
            cudaStreamSynchronize(m.pp->s_out);
            cudaStreamSynchronize(m.pp->s);
            std::swap(m.pp, m.help_pp);
        }
    } help_scope{m, helped};
    PfTimer pt;
    PeTimer pe;
    if (m.pp) pe.dev = m.pp->dev; else pe.on = false;
    const cudaStream_t cs = (cudaStream_t) m.cs;
    // the MMQ row table lives in the borrowed cache slots, which the refill after a prompt overwrites with experts:
    // write it again for every prompt (a layout is reused as long as the chunk and the slots are the same)
    if (m.ids_identity != nullptr) mmq::iota(m.ids_identity, m.T * K, m.cs);
    // The PLE rows of a chunk are read from the model file on the host (an SSD read per missed row): the chunk
    // after this one is read on a thread while the GPU runs this one, into the other of two buffers.  The rows
    // depend only on the tokens (the two before a position name its n-grams), so this is the same data.
    const bool ple_on = ss.ple.ready() && LB <= 1 && 1 < LE;
    // the PLE block batched over the chunk: the pinned postops and a BF16 or GGUF-native key (else token by token);
    // SLENDER_PLE_BATCH=0 keeps the per-token block (the A/B)
    const bool ple_batch_env = ple_batch_enabled();
    const bool ple_batch = ple_on && ple_batch_env && slender::kernels::ple_native_postops_enabled() &&
                           (ss.ple.w.key_bf16 != nullptr || ss.ple.w.key_native_data != nullptr) &&
                           m.region_bytes / ((uint64_t) (3 * D + N + 4) * 4 + (uint64_t) N * 2 + 4096) >= 64;
    const int32_t prev0[2] = {prev[0], prev[1]};
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    const bool ple_p2p = ple_on && ss.ple.p2p_pool != nullptr && ss.ple.p2p_pool->valid();
#else
    const bool ple_p2p = false;
#endif
    const bool ple_async = !ple_p2p && ple_async_on();
    int ple_dev = 0;
    (void) cudaGetDevice(&ple_dev);
    // Grow ple_emb_host[0..n_ple_bufs-1] up front on the main thread before spawning any async ple_next helper so
    // ple_gather NEVER calls cudaFreeHost/cudaHostAlloc concurrently with active GPU prefill.
    // Pillar F06: When compact raw PLE fits in pinned host memory (<= 384 MiB & <= avail/8), pre-gather the whole
    // prompt asynchronously in chunk order into m.ple_super_host[0] and double-buffer H2D into m.ple_raw_dev[2] with
    // pure GPU-side event ordering (ZERO host cudaEventSynchronize stalls!).
    bool ple_whole_on = false;
    uint8_t ple_whole_kind = 0;
    size_t ple_whole_stride = 0;
    if (ple_on && !ple_p2p && ple_async && ple_compact_on() && m.ple_has_raw_dev() &&
        ss.ple.table != nullptr && ss.ple.table->is_open() && n > 0 && C > 0 && !force_pageable()) {
        const auto fid = ss.ple.table->format_id();
        ple_whole_kind = fid == slender::kernels::PleFormat::IQ4_NL ? 1
                       : fid == slender::kernels::PleFormat::Q8_0   ? 2
                       : fid == slender::kernels::PleFormat::Q5_0   ? 3 : 0;
        ple_whole_stride = (size_t) slender::kernels::PLE_N_HEADS * (size_t) ss.ple.table->row_bytes();
        const size_t max_chunk_bytes = (size_t) (std::min)(C, n) * ple_whole_stride;
        constexpr uint64_t kPleWholeMaxBytes = 384ull << 20;
        uint64_t ple_whole_cap = kPleWholeMaxBytes;
        if (const auto avail_host = slender::core::available_host_bytes(); avail_host && *avail_host > 0) {
            ple_whole_cap = (std::min<uint64_t>)(ple_whole_cap, *avail_host / 8ull);
        } else if (const uint64_t total_ram = slender::platform::total_physical_memory(); total_ram > 0) {
            ple_whole_cap = (std::min<uint64_t>)(ple_whole_cap, total_ram / 8ull);
        }
        if (ple_whole_kind != 0 && ple_whole_stride > 0 && max_chunk_bytes <= m.ple_raw_dev_bytes &&
            (uint64_t) n <= ple_whole_cap / (uint64_t) ple_whole_stride) {
            const size_t whole_bytes = (size_t) n * ple_whole_stride;
            if (m.ensure_ple_super_host_bytes(0, whole_bytes)) {
                ple_whole_on = true;
            }
        }
    }
    if (ple_on && !ple_p2p && !ple_whole_on && n > 0 && C > 0) {
        const size_t ple_need_T = (size_t) (std::min)(C, n);
        const int n_ple_bufs = (n > C) ? 2 : 1;
        const size_t ple_need_bytes = m.ple_host_need_bytes(ple_need_T, (size_t) m.g->n_embd, ss.ple.table);
        for (int b = 0; b < n_ple_bufs; ++b) {
            if (ple_need_bytes > m.ple_emb_host_bytes[b]) {
                m.ensure_ple_emb_host_bytes(b, ple_need_bytes);
            }
            const size_t need_rows = ple_need_T * (size_t) slender::kernels::PLE_N_HEADS;
            if (m.ple_rows[b].size() < need_rows) m.ple_rows[b].resize(need_rows);
        }
    }
    std::mutex ple_whole_mu;
    std::condition_variable ple_whole_cv;
    std::atomic<int64_t> ple_whole_ready{0};
    std::atomic<bool> ple_whole_failed{false};
    std::atomic<bool> ple_whole_stop{false};
    std::string ple_whole_err;
    std::future<void> ple_whole_fut;
    struct PleWholeGuard {
        std::atomic<bool>* stop = nullptr;
        std::future<void>* fut = nullptr;
        ~PleWholeGuard() {
            if (stop) stop->store(true, std::memory_order_release);
            if (fut && fut->valid()) fut->wait();
        }
    } ple_whole_guard{&ple_whole_stop, &ple_whole_fut};
    if (ple_whole_on) {
        ple_whole_fut = std::async(
            std::launch::async,
            [&m, &ss, tokens, n, prev0, C, ple_whole_stride,
             &ple_whole_mu, &ple_whole_cv, &ple_whole_ready, &ple_whole_failed, &ple_whole_stop, &ple_whole_err] {
                prepare_helper_thread();
                std::vector<uint32_t> chunk_rows((size_t) (std::min)(C, n) * (size_t) slender::kernels::PLE_N_HEADS);
                auto at = [&](int64_t i) { return i < 2 ? prev0[i] : (int32_t) tokens[i - 2]; };
                int64_t ci = 0;
                for (int64_t c0 = 0; c0 < n; c0 += C, ++ci) {
                    if (ple_whole_stop.load(std::memory_order_acquire)) return;
                    const int64_t T_c = (std::min)(C, n - c0);
                    int32_t pv[2] = {at(c0), at(c0 + 1)};
                    for (int64_t t = 0; t < T_c; ++t) {
                        const int32_t tok = (int32_t) tokens[c0 + t];
                        slender::kernels::ngram_rows(&tok, pv, 1, ss.ple.consts,
                                                    chunk_rows.data() + (size_t) t * slender::kernels::PLE_N_HEADS);
                        pv[0] = pv[1];
                        pv[1] = tok;
                    }
                    std::string local_err;
                    uint8_t* dst = m.ple_super_host[0] + (size_t) c0 * ple_whole_stride;
                    if (!ss.ple.table->gather_raw_batch(chunk_rows.data(), (size_t) T_c, dst, local_err)) {
                        {
                            std::lock_guard<std::mutex> lk(ple_whole_mu);
                            ple_whole_err = local_err.empty() ? "prefill: whole-prompt PLE gather failed" : local_err;
                            ple_whole_failed.store(true, std::memory_order_release);
                        }
                        ple_whole_cv.notify_all();
                        return;
                    }
                    {
                        std::lock_guard<std::mutex> lk(ple_whole_mu);
                        ple_whole_ready.store(ci + 1, std::memory_order_release);
                    }
                    ple_whole_cv.notify_all();
                }
            });
    }
    auto ple_gather = [&m, &ss, tokens, n, prev0, C, ple_dev](int64_t c0, int buf, std::string& e,
                                                              bool wait_copied = false) -> bool {
        const int64_t T = (std::min)(C, n - c0);
        auto at = [&](int64_t i) { return i < 2 ? prev0[i] : (int32_t) tokens[i - 2]; };   // prev0, then the tokens
        int32_t pv[2] = {at(c0), at(c0 + 1)};
        for (int64_t t = 0; t < T; ++t) {
            const int32_t tok = (int32_t) tokens[c0 + t];
            slender::kernels::ngram_rows(&tok, pv, 1, ss.ple.consts,
                                        m.ple_rows[buf].data() + t * slender::kernels::PLE_N_HEADS);
            pv[0] = pv[1];
            pv[1] = tok;
        }
        // Wait for any prior H2D upload of staging buffer `buf` on the helper thread (after ngram_rows, before
        // overwriting ple_emb_host[buf]) so the main thread never stalls before launching layer 1.
        if (wait_copied) {
            if (cudaSetDevice(ple_dev) != cudaSuccess ||
                cudaEventSynchronize(m.ple_copied[buf]) != cudaSuccess) {
                e = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        // SLENDER_PLE_COMPACT (default ON): upload raw IQ4_NL, Q8_0, or Q5_0 rows (both Direct and Mmap) into the host
        // buffer and dequantize on the GPU (0-ULP identical to host dequant, 3.8x-7x fewer PCIe bytes, zero CPU dequant).
        if (ple_compact_on() && m.ple_has_raw_dev() && ss.ple.table != nullptr) {
            const size_t rb = (size_t) ss.ple.table->row_bytes();
            const size_t need_bytes = (size_t) T * (size_t) slender::kernels::PLE_N_HEADS * rb;
            const auto fid = ss.ple.table->format_id();
            const uint8_t kind = fid == slender::kernels::PleFormat::IQ4_NL ? 1
                               : fid == slender::kernels::PleFormat::Q8_0   ? 2
                               : fid == slender::kernels::PleFormat::Q5_0   ? 3 : 0;
            if (kind != 0 && need_bytes <= m.ple_raw_dev_bytes && need_bytes <= m.ple_emb_host_bytes[buf]) {
                uint8_t* dst = reinterpret_cast<uint8_t*>(m.ple_emb_host[buf]);
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906)
                const bool stage_hip = !m.ple_emb_host_registered[buf] && m.ple_pageable[buf].empty();
                if (stage_hip) {
                    if (m.ple_gather_stage[buf].size() < need_bytes) m.ple_gather_stage[buf].resize(need_bytes);
                    dst = m.ple_gather_stage[buf].data();
                }
#endif
                if (ss.ple.table->gather_raw_batch(m.ple_rows[buf].data(), (size_t) T, dst, e)) {
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906)
                    if (stage_hip && need_bytes > 0) std::memcpy(m.ple_emb_host[buf], dst, need_bytes);
#endif
                    m.ple_compact[buf] = kind;
                    return true;
                }
                if (!e.empty()) return false;
            }
        }
        const size_t fp32_bytes = (size_t) T * (size_t) m.g->n_embd * sizeof(float);
        if (fp32_bytes > m.ple_emb_host_bytes[buf]) {
            e = "prefill: PLE host buffer undersized";
            return false;
        }
        m.ple_compact[buf] = 0;
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906)
        if (!m.ple_emb_host_registered[buf] && m.ple_pageable[buf].empty()) {
            if (m.ple_gather_stage[buf].size() < fp32_bytes) m.ple_gather_stage[buf].resize(fp32_bytes);
            if (!ss.ple.table->gather_batch(m.ple_rows[buf].data(), (size_t) T,
                                            reinterpret_cast<float*>(m.ple_gather_stage[buf].data()), e)) {
                return false;
            }
            if (fp32_bytes > 0) std::memcpy(m.ple_emb_host[buf], m.ple_gather_stage[buf].data(), fp32_bytes);
            return true;
        }
#endif
        return ss.ple.table->gather_batch(m.ple_rows[buf].data(), (size_t) T, m.ple_emb_host[buf], e);
    };
    std::string ple_next_err;
    std::future<bool> ple_next;             // declared after everything it reads: an early return waits for it
    int ple_buf = 0;
    // Early PLE launch: start chunk 0's async PLE gather immediately before DFlash2 tap allocation,
    // embedding upload, QSA step prep, and Layer 0 so host I/O overlaps the entire chunk-0 setup.
    if (ple_on && !ple_whole_on && ple_async && n > 0) {
        ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err] {
            prepare_ple_thread();
            return ple_gather(0, 0, ple_next_err, false);
        });
    }

    if (hand_in_ == nullptr) stopped_at_ = -1;
#if defined(SLENDER_HAVE_DFLASH2)
    std::vector<int> tap_slot;
    // the taps of the layers THIS stage runs (the whole model without a split), at [row][its taps][n_embd]; on a split the callback of each stage
    // gets its own share and the engine lands them on the drafter's card
    tap_local_.clear();
    {
        const auto style = tap_block_ ? slender::core::tap_plan::Style::BlockInput : slender::core::tap_plan::Style::Output;
        const int le_lim = stage_le_ < 0 ? (int) g.n_layers : (int) stage_le_;
        tap_local_ = slender::core::tap_plan::stage_layers(tap_layers_, style, (int) stage_lb_, le_lim, (int) g.n_layers);
    }
    if (!tap_local_.empty()) {
        if (tap_dev_ == nullptr && tap_cap_ > C) tap_cap_ = C;
        if (tap_dev_ == nullptr &&
            cudaMalloc((void**) &tap_dev_, (size_t) tap_cap_ * tap_local_.size() * (size_t) g.n_embd * 4) != cudaSuccess) {
            (void) cudaGetLastError();
            tap_dev_ = nullptr;
            err = "prefill: the DFlash2 tap staging does not fit in VRAM";
            return false;
        }
        tap_slot.assign((size_t) g.n_layers, -1);
        for (size_t i = 0; i < tap_local_.size(); ++i) tap_slot[(size_t) tap_local_[i]] = (int) i;
    }
#endif
    for (int64_t c0 = 0; c0 < n; c0 += C) {
        if (should_stop && should_stop()) { err = "cancelled"; return false; }
        // the first stage: end the run before this chunk (every chunk before it is handed on; the caller's drain
        // waits for the later stages to read them)
        if (c0 > 0 && hand_in_ == nullptr && stop_at_chunk && stop_at_chunk()) {
            stopped_at_ = c0;
            break;
        }
        if (std::getenv("SLENDER_TRACE")) {
            static Clock::time_point t0;   // process-wide: the stages run on different threads
            static bool set = false;
            if (!set) { t0 = Clock::now(); set = true; }
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            std::fprintf(stderr, "slenderengine trace: prompt chunk %lld of %lld stage [%lld,%lld) %.1f ms\n", (long long) c0,
                         (long long) n, (long long) stage_lb_, (long long) stage_le_, ms);
            std::fflush(stderr);
        }
        const int64_t T = (std::min)(C, n - c0), p0 = pos0 + c0;
        if (m.fused_bufs && T < stream_all_min() && T > m.tail_room) {
            err = "prefill: a chunk of " + std::to_string((long long) T) +
                  " tokens below the stream floor does not fit the fused layout's tail of " +
                  std::to_string((long long) m.tail_room) + " tokens";
            return false;
        }
        // SLENDER_KVA: this chunk is approximated in the layers at and after the split when its last position is
        // before the request's full-computation suffix; a chunk in the suffix runs the ordinary path everywhere.
        const bool kva_approx = kva_run && (p0 + T <= kva_frontier);
        if (kva_approx) {
            kva_positions += T;
            ++kva_chunks;
            kva_floor_ = p0 + T;   // the chunks are a prefix of the run: this is the first position with real rows
        }
        core::progress_at("reading the prompt (batched): preparing the chunk from token", p0);   // #251
#if defined(SLENDER_HAVE_DFLASH2)
        // DFlash2 prompt taps: the rows of this chunk at positions >= tap_first_ (the drafter looks back one window)
        const int64_t tap_t0 = tap_dev_ != nullptr && !tap_local_.empty() ? std::min<int64_t>(T, std::max<int64_t>(0, tap_first_ - p0)) : T;
        const int64_t tap_rows = T - tap_t0;
        if (tap_rows > tap_cap_) { err = "prefill: the DFlash2 tap staging is smaller than the chunk's tapped rows"; return false; }
#else
        const int64_t tap_t0 = 0, tap_rows = 0;
#endif
        ++stats_.chunks;
        pt.mark(kPfStart, cs);
        const auto tsetup = Clock::now();
        // ---- embeddings, broadcast to the four streams - or, in a later stage of a layer split, the rows the
        // previous stage handed on
        if (hand_in_ != nullptr && hand_p2p_) {
            // Direct P2P hand-off: hand_in_ is already resident on this stage's GPU.
            // Wait for the previous stage's cudaMemcpyPeerAsync event. When hand_in_ == m.R
            // (zero-copy direct-to-R mode), skip the local D2D copy and release hand_p2p_consumed_
            // after this stage finishes its layers; otherwise copy D2D into m.R and release immediately.
            const bool zero_copy_in = (hand_in_ + (size_t) c0 * D == m.R);
            bool ok = true;
            if (c0 == 0 && hand_p2p_ready_ != nullptr)
                ok = cudaStreamWaitEvent(m.cs, static_cast<cudaEvent_t>(const_cast<void*>(hand_p2p_ready_)), 0) == cudaSuccess;
            if (ok && !zero_copy_in)
                ok = cudaMemcpyAsync(m.R, hand_in_ + (size_t) c0 * D, (size_t) T * D * 4,
                                     cudaMemcpyDeviceToDevice, m.cs) == cudaSuccess;
            if (ok && !zero_copy_in && c0 + T >= n && hand_p2p_consumed_ != nullptr)
                ok = cudaEventRecord(static_cast<cudaEvent_t>(hand_p2p_consumed_), m.cs) == cudaSuccess;
            if (!ok) {
                err = std::string("prefill: the layer split's P2P hand-off receive failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
        } else if (hand_in_ != nullptr && hand_ev_ != nullptr) {
            // SLENDER_HANDOFF_PIPE: each piece's upload waits on the GPU for its download on the stage before.  The
            // stage before split the chunk it handed on (n rows); one chunk here is all of it, otherwise (a smaller
            // chunk here) every piece is waited for before the one copy.
            const auto* ev = static_cast<const cudaEvent_t*>(hand_ev_);
            const bool whole = c0 == 0 && T == n;
            bool ok = true;
            for (int i = 0; ok && i < hand_pieces_; ++i) {
                int64_t r0 = 0, nr = 0;
                handoff_piece(n, hand_pieces_, i, r0, nr);
                ok = cudaStreamWaitEvent(m.cs, ev[i], 0) == cudaSuccess;
                if (ok && whole && nr > 0)
                    ok = cudaMemcpyAsync(m.R + (size_t) r0 * D, hand_in_ + (size_t) r0 * D, (size_t) nr * D * 4,
                                         cudaMemcpyHostToDevice, m.cs) == cudaSuccess;
            }
            if (ok && !whole)
                ok = cudaMemcpyAsync(m.R, hand_in_ + (size_t) c0 * D, (size_t) T * D * 4, cudaMemcpyHostToDevice,
                                     m.cs) == cudaSuccess;
            if (!ok) {
                err = std::string("prefill: the layer split's hand-off upload failed (SLENDER_HANDOFF_PIPE): ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
        } else if (hand_in_ != nullptr) {
            if (cudaMemcpyAsync(m.R, hand_in_ + (size_t) c0 * D, (size_t) T * D * 4, cudaMemcpyHostToDevice, m.cs) !=
                cudaSuccess) {
                err = "prefill: the layer split's hand-off upload failed";
                return false;
            }
        }
        // C-4: the whole chunk's rows in one gather (the same per-element arithmetic as the per-token path, so the
        // same bits); a chunk with picture rows, or a token outside the table, takes the per-token path
        bool batched = hand_in_ == nullptr && m.tok_dev != nullptr;
        const core::NativeEmbed* nemb = core::native_embed();
        const core::WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
        if (batched && nemb == nullptr &&
            (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
             (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
            batched = false;
        for (int64_t t = 0; batched && t < T; ++t) {
            const int64_t tok = tokens[c0 + t];
            if ((embd_rows && embd_rows[p0 + t]) || tok < 0 || (wemb && tok >= wemb->ne1)) batched = false;
            else m.tok_host[(size_t) t] = (int32_t) tok;
        }
        if (batched) {
            if (!m.tok_up.upload(m.tok_dev, m.tok_host.data(), (size_t) T, m.cs)) {
                err = "prefill: the token id upload failed";
                return false;
            }
            if (nemb) {
                nemb->gather_dev(m.tok_dev, T, m.emb, m.cs);
            } else {
                const auto* codes = (const uint8_t*) wemb->data;
                const auto* scales = (const float*) (codes + wemb->codes_bytes);
                const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                       : nullptr;
                slender::kernels::embedding_gather_dev(codes, scales, offsets, m.tok_dev, (int) T, wemb->ne0,
                                                      wemb->code_bits, wemb->code_bias, wemb->group_elems,
                                                      (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                      (uint64_t) (wemb->ne0 / wemb->group_elems), m.emb, m.cs);
            }
        }
        for (int64_t t = 0; hand_in_ == nullptr && !batched && t < T;) {
            const float* row = embd_rows ? embd_rows[p0 + t] : nullptr;
            if (row) {
                // #1996: the picture's rows live in the caller's (pageable) memory.  A run of consecutive rows is
                // gathered into one pinned slot and goes up as one copy; the slot is guarded by its event.
                const int64_t row_bytes = N * 4, run_max = std::max<int64_t>(1, (4 << 20) / row_bytes);
                int64_t t1 = t + 1;
                while (t1 < T && t1 - t < run_max && embd_rows[p0 + t1]) ++t1;
                void* stage = m.up_ring.acquire((size_t) ((t1 - t) * row_bytes));
                cudaError_t e = cudaSuccess;
                if (stage != nullptr) {
                    for (int64_t r = t; r < t1; ++r)
                        std::memcpy((char*) stage + (size_t) ((r - t) * row_bytes), embd_rows[p0 + r], (size_t) row_bytes);
                    e = m.up_ring.submit(m.emb + t * N, stage, (size_t) ((t1 - t) * row_bytes), m.cs);
                } else {   // no pinned RAM: row by row from the caller's memory, each waited for
                    for (int64_t r = t; r < t1 && e == cudaSuccess; ++r)
                        e = core::PinnedRing::direct(m.emb + r * N, embd_rows[p0 + r], (size_t) row_bytes, m.cs);
                }
                if (e != cudaSuccess) {
                    err = "prefill: the image embedding upload failed";
                    return false;
                }
                t = t1;
            } else {
                if (!core::embed_row(*m.wt, g, tokens[c0 + t], m.emb + t * N, m.cs, err)) return false;
                ++t;
            }
        }
        if (hand_in_ == nullptr) {
#if defined(SLENDER_HAVE_LORA)
            if (lora_ && lora_->token_embd() && m.tok_dev != nullptr) {
                if (!batched) {
                    for (int64_t t = 0; t < T; ++t) {
                        const bool is_img = (embd_rows != nullptr && embd_rows[p0 + t] != nullptr);
                        m.tok_host[(size_t) t] = is_img ? -1 : (int32_t) tokens[c0 + t];
                    }
                    if (!m.tok_up.upload(m.tok_dev, m.tok_host.data(), (size_t) T, m.cs)) {
                        err = "prefill: the LoRA token id upload failed";
                        return false;
                    }
                }
                slender::kernels::lora_embd_add_f32(m.tok_dev, *lora_->token_embd(), m.emb, (int) T, m.cs);
            }
#endif
            gr_broadcast(m.emb, m.R, T, m.cs);
            if (has_device_images()) {
                for (const DeviceImageSpan& sp : dev_img_spans_) {
                    if (sp.count <= 0) continue;
                    const int64_t lo = (std::max)(sp.pos_start, p0);
                    const int64_t hi = (std::min)(sp.pos_start + sp.count, p0 + T);
                    if (lo < hi) {
                        const float* src = d_img_embd_ + (sp.img_offset + (lo - sp.pos_start)) * N;
                        overlay_img_emb(m.R, src, lo - p0, hi - lo, N, HC, m.cs);
                    }
                }
            }
        }
        // ---- the PLE rows of the whole chunk, one batched SSD request on a thread (see ple_gather).  A later chunk's
        // were read ahead during the previous chunk; the first chunk's are read beside layer 0 - they are needed from
        // layer 1 on, and gathering them here first left the GPU idle for the whole read (~0.4 s of a 32K prompt)
        if (ple_on && !ple_whole_on && ple_async && !ple_next.valid())
            ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c0, b = ple_buf] {
                prepare_ple_thread();
                return ple_gather(c0, b, ple_next_err, false);
            });
        const int64_t ple_ci = c0 / C;
        bool ple_pending = ple_on;
        cudaEvent_t ple_wait = nullptr;
        int ple_wait_compact = 0;   // 0 = FP32 in m.ple_emb, 1 = IQ4_NL, 2 = Q8_0, 3 = Q5_0 in m.ple_raw_dev[ple_wait_dev_b]
        int ple_wait_dev_b = 0;
        // the chunk's rows onto the device (beside layer 0 when already gathered, or right before layer 1), and the next chunk's gather started
        auto ple_land = [&]() -> bool {
            if (!ple_pending) return true;
            ple_pending = false;
            const auto tp = Clock::now();
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
            if (ple_p2p) {
                const size_t need_rows = (size_t) T * slender::kernels::PLE_N_HEADS;
                if (m.ple_rows[0].size() < need_rows) m.ple_rows[0].resize(need_rows);
                auto at = [&](int64_t i) { return i < 2 ? prev0[i] : (int32_t) tokens[i - 2]; };
                int32_t pv[2] = {at(c0), at(c0 + 1)};
                for (int64_t t = 0; t < T; ++t) {
                    const int32_t tok = (int32_t) tokens[c0 + t];
                    slender::kernels::ngram_rows(&tok, pv, 1, ss.ple.consts,
                                                m.ple_rows[0].data() + t * slender::kernels::PLE_N_HEADS);
                    pv[0] = pv[1];
                    pv[1] = tok;
                }
                if (!ss.ple.p2p_pool->gather_dequant(ple_dev, m.ple_rows[0].data(),
                                                     T * slender::kernels::PLE_N_HEADS, m.ple_emb, m.cs)) {
                    err = "prefill: PLE P2P gather_dequant failed";
                    return false;
                }
                stats_.ms_ple += ms_since(tp);
                return true;
            }
#endif
            if (ple_whole_on) {
                if (ple_whole_ready.load(std::memory_order_acquire) <= ple_ci &&
                    !ple_whole_failed.load(std::memory_order_acquire)) {
                    std::unique_lock<std::mutex> lk(ple_whole_mu);
                    ple_whole_cv.wait(lk, [&] {
                        return ple_whole_ready.load(std::memory_order_acquire) > ple_ci ||
                               ple_whole_failed.load(std::memory_order_acquire);
                    });
                }
                if (ple_whole_failed.load(std::memory_order_acquire)) {
                    std::lock_guard<std::mutex> lk(ple_whole_mu);
                    err = ple_whole_err;
                    return false;
                }
                const int dev_b = m.ple_dev_slot((int) ple_ci);
                const size_t raw_bytes = (size_t) T * ple_whole_stride;
                const uint8_t* src_ptr = m.ple_super_host[0] + (size_t) c0 * ple_whole_stride;
                const bool ple_side = m.ple_copy != nullptr;
                const cudaStream_t ple_up = ple_side ? m.ple_copy : m.cs;
                if ((ple_side && cudaStreamWaitEvent(m.ple_copy, m.ple_raw_free[dev_b], 0) != cudaSuccess) ||
                    cudaMemcpyAsync(m.ple_raw_dev[dev_b], src_ptr, raw_bytes, cudaMemcpyHostToDevice, ple_up) != cudaSuccess ||
                    cudaEventRecord(m.ple_copied[dev_b], ple_up) != cudaSuccess) {
                    err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                if (ple_side) {
                    ple_wait = m.ple_copied[dev_b];
                    ple_wait_compact = (int) ple_whole_kind;
                    ple_wait_dev_b = dev_b;
                } else {
                    if (ple_whole_kind == 3) {
                        slender::kernels::ple_q5_0_dequant(m.ple_raw_dev[dev_b], T * slender::kernels::PLE_N_HEADS, m.ple_emb, m.cs,
                                                          ss.ple.table->head_dim());
                    } else if (ple_whole_kind == 2) {
                        slender::kernels::ple_q8_0_dequant(m.ple_raw_dev[dev_b], T * slender::kernels::PLE_N_HEADS, m.ple_emb, m.cs,
                                                          ss.ple.table->head_dim());
                    } else {
                        slender::kernels::ple_iq4nl_dequant(m.ple_raw_dev[dev_b], T * slender::kernels::PLE_N_HEADS, m.ple_emb, m.cs,
                                                           ss.ple.table->head_dim());
                    }
                }
                stats_.ms_ple += ms_since(tp);
                return true;
            }
            if (ple_async) {
                if (!ple_next.get()) {
                    err = ple_next_err;
                    return false;
                }
            } else {
                if (!ple_gather(c0, ple_buf, err, c0 > 0)) return false;
            }
            // #1996: the pageable fallback (no RAM to pin) goes up through a pinned slot; the pinned buffers as before
            const size_t ple_rb = (ss.ple.table != nullptr && ss.ple.table->is_open())
                                      ? (size_t) ss.ple.table->row_bytes()
                                      : (size_t) slender::kernels::PLE_ROW_BYTES;
            const size_t raw_bytes = (size_t) T * slender::kernels::PLE_N_HEADS * ple_rb;
            // SLENDER_PLE_COPY_STREAM: the PLE rows go up on m.ple_copy once the previous chunk is done reading the
            // device buffer (ple_raw_free[dev_b]), and m.cs waits on ple_wait right before layer 1 - overlapping layer 0.
            const int compact_kind = m.ple_compact[ple_buf];
            const bool is_compact = compact_kind != 0;
            const int dev_b = is_compact ? m.ple_dev_slot(ple_buf) : 0;
            const bool is_pinned = m.ple_pageable[ple_buf].empty();
            const bool ple_side = m.ple_copy != nullptr && is_pinned;
            const cudaStream_t ple_up = ple_side ? m.ple_copy : m.cs;
            if ((ple_side && cudaStreamWaitEvent(m.ple_copy, m.ple_raw_free[dev_b], 0) != cudaSuccess) ||
                (is_compact
                     ? (is_pinned
                            ? cudaMemcpyAsync(m.ple_raw_dev[dev_b], m.ple_emb_host[ple_buf], raw_bytes, cudaMemcpyHostToDevice, ple_up)
                            : m.up_ring.h2d(m.ple_raw_dev[dev_b], m.ple_emb_host[ple_buf], raw_bytes, m.cs))
                     : (is_pinned
                            ? cudaMemcpyAsync(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) T * N * 4, cudaMemcpyHostToDevice, ple_up)
                            : m.up_ring.h2d(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) T * N * 4, m.cs))) !=
                    cudaSuccess ||
                cudaEventRecord(m.ple_copied[ple_buf], ple_up) != cudaSuccess) {
                err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (ple_side) {
                ple_wait = m.ple_copied[ple_buf];
                ple_wait_compact = compact_kind;
                ple_wait_dev_b = dev_b;
            } else if (is_compact) {
                if (compact_kind == 3) {
                    slender::kernels::ple_q5_0_dequant(m.ple_raw_dev[dev_b], T * slender::kernels::PLE_N_HEADS, m.ple_emb, m.cs,
                                                      ss.ple.table->head_dim());
                } else if (compact_kind == 2) {
                    slender::kernels::ple_q8_0_dequant(m.ple_raw_dev[dev_b], T * slender::kernels::PLE_N_HEADS, m.ple_emb, m.cs,
                                                      ss.ple.table->head_dim());
                } else {
                    slender::kernels::ple_iq4nl_dequant(m.ple_raw_dev[dev_b], T * slender::kernels::PLE_N_HEADS, m.ple_emb, m.cs,
                                                       ss.ple.table->head_dim());
                }
            }
            if (ple_async && c0 + C < n) {
                ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c1 = c0 + C, b = ple_buf ^ 1] {
                    prepare_ple_thread();
                    return ple_gather(c1, b, ple_next_err, true);
                });
            }
            ple_buf ^= 1;
            stats_.ms_ple += ms_since(tp);
            return true;
        };
        // Async PLE upload beside Layer 0: when this chunk's rows are already gathered (every chunk after the first,
        // or a fast cached gather), launch their H2D DMA on m.ple_copy before Layer 0 and the expert issuer run;
        // Layer 1 waits on ple_wait right before dequant / reading m.ple_emb.
        if (ple_on && ple_pending && !ple_p2p && m.ple_copy != nullptr && ple_async &&
            (ple_whole_on
                 ? (ple_whole_ready.load(std::memory_order_acquire) > ple_ci)
                 : (ple_next.valid() && ple_next.wait_for(std::chrono::seconds(0)) == std::future_status::ready))) {
            if (!ple_land()) return false;
        }
        for (int64_t t = 0; t < T; ++t) { prev[0] = prev[1]; prev[1] = (int32_t) tokens[c0 + t]; }
        // ---- the QSA step records of every position in the chunk
        for (int64_t t = 0; t < T; ++t) slender::kernels::qsa_step_fill(m.steps_host.data() + t * slender::kernels::kStepCount, p0 + t, s);
        if (!m.steps_up.upload(m.steps_dev, m.steps_host.data(), (size_t) T * slender::kernels::kStepCount, m.cs)) {
            err = "prefill: the QSA step records' upload failed";
            return false;
        }

        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < LB; ++l) (core::is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        int64_t kv_pending = -1;
        auto kv_prefetch_after = [&](int64_t layer, int64_t ordinal) -> bool {
            if (!kv_prefetch || !m.stage.present() || p0 <= 0) return true;
            if (kv_pending >= 0) return true;   // one staging pool: the pending prefetch has not been consumed yet
            for (int64_t l = layer; l < LE; ++l) {
                if (!core::is_qsa_layer(g, l)) continue;
                const core::QsaState& state = ss.qsa_states[ordinal];
                if (state.kv_mode != 1) { ++ordinal; continue; }
                // Pillar F06: For eligible long multi-turn continuations, skip eager full-[0, p0) KV prefetch;
                // each QSA layer runs qsa_select first and stages ONLY the exact sparse union of selected blocks.
                if (kv_sparse_cont_eligible(pos0, p0, T, s, core::qsa_kv_format(state), kv_prefetch)) return true;
                // Reuse one KV pool only after its last attention reader completes. The next layer's
                // [0, p0) host prefix is immutable throughout this chunk; its new rows are appended later.
                if (cudaEventRecord(m.kv_released, cs) != cudaSuccess ||
                    cudaStreamWaitEvent(m.kv_copy, m.kv_released, 0) != cudaSuccess) {
                    err = "prefill: releasing KV staging pool";
                    return false;
                }
                slender::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), state.host,
                    core::qsa_kv_format(state), (p0 + s.page_size - 1) / s.page_size, s, m.kv_copy);
                if (cudaPeekAtLastError() != cudaSuccess ||
                    cudaEventRecord(m.kv_ready, m.kv_copy) != cudaSuccess) {
                    err = "prefill: enqueueing KV prefetch";
                    return false;
                }
                kv_pending = ordinal;
                ++kv_prefetches;
                break;
            }
            return true;
        };
        if (!kv_prefetch_after(LB, qsa_index)) return false;
        // step 3: this chunk's stream - every non-resident expert of every layer, layer by layer in id order (entry
        // k lands in ring slot k % ring); a copy is issued once the entry `ring` before it is consumed (its slot's
        // `used` event recorded), so the copy stream never waits on an event that is not queued yet
        const slender::kernels::cpu::ExpertLayout& lay0 = slender::kernels::cpu::expert_layout();
        const bool stream_all = m.ring > STAGE && T >= stream_all_min() && m.src != nullptr;
        // the CPU share: this chunk takes the pool if no other stage of a layer split has it now (released at the end
        // of the chunk, after the last layer's CPU thread is joined)
        struct PoolHold {
            bool held = false;
            ~PoolHold() { if (held) g_cpu_pool_busy.store(false, std::memory_order_release); }
        } pool_hold;
        if (cpu_pool_ != nullptr && cpu_share_on() && !stream_all && !pipe_chunked &&
            !g_share_blocked.load(std::memory_order_acquire)) {
            bool expect = false;
            pool_hold.held = g_cpu_pool_busy.compare_exchange_strong(expect, true, std::memory_order_acq_rel);
        }
        const bool p2p_pool_active = (m.p2p_pool != nullptr && m.p2p_pool->active());
        if (p2p_pool_active) {
            if (!m.p2p_pool->refresh_residency(m.host_res, g.n_layers, m.g->n_expert, m.cs, err)) return false;
        }
        auto p2p_layer_mode = [&](int64_t l) -> P2pLayerMode {
            if (!p2p_pool_active || m.group_cap != 0 || !m.p2p_pool->layer_has_peer(l)) return P2pLayerMode::None;
            if (!lay0.native || l < 0 || (size_t) l >= lay0.fmt.size()) return P2pLayerMode::None;
            const auto& f = lay0.fmt[(size_t) l];
            if (f.had_gu || f.had_d) return P2pLayerMode::None;
#if defined(SLENDER_HAVE_LORA)
            if (lora_ != nullptr) {
                const core::LoraLayer* ll = lora_->layer((int) l);
                if (ll != nullptr && (ll->moe.gate != nullptr || ll->moe.up != nullptr)) return P2pLayerMode::None;
            }
#endif
            if (layer_all_exl3(lay0, l) && slender::kernels::exl3_prefill_fused_enabled(N, FF) &&
                m.mixed_h != nullptr && m.GU != nullptr && m.Hh != nullptr && m.Dm != nullptr &&
                m.gu_bytes >= slender::kernels::exl3_prefill_group_bytes(T * K, (int) m.g->n_expert)) {
                return P2pLayerMode::Exl3Fused;
            }
            const bool use_mmq_l = mmq_plan(m.device).any && mmq_plan(m.device).layer[(size_t) l];
            const bool fo_l = mmq_plan(m.device).any && mmq_plan(m.device).fo[(size_t) l];
            if (!layer_use_imma2(lay0, l, (int) N, (int) FF, false) && !f.mixed_gu() && (use_mmq_l || fo_l) && fused_nat_geom(N, FF) &&
                layer_fused_native_ok(lay0, l, (int) N, (int) FF) &&
                m.Xq != nullptr && m.GU != nullptr && m.H != nullptr && m.Dm != nullptr &&
                m.xq_bytes >= fused::act_bytes(T, N) &&
                m.gu_bytes >= fused::group_bytes(T * K, (int) m.g->n_expert) &&
                m.h_bytes >= fused::act_bytes(T * K, FF)) {
                return P2pLayerMode::GgufFusedNative;
            }
            return P2pLayerMode::None;
        };
        const bool ps_on = stream_all && m.pp && m.pp->ps_frac > 0.0;
        if (m.pp && !ps_on) m.pp->ps_flag.clear();
        // multi-GPU: the peer's ring - issue its copies up to `limit` / give entries back (the peer device is current)
        auto p_issue_until = [&](size_t limit) {
            PeerPrefill& P = *m.pp;
            limit = std::min(limit, P.pseq.size());
            while (P.p_issued < limit) {
                const PeerPrefill::PsEntry& en = P.pseq[P.p_issued];
                const size_t sl = P.p_issued % (size_t) P.RP;
                if (P.plive[sl]) cudaStreamWaitEvent(P.s_cp, P.pused[sl], 0);
                cudaMemcpyAsync(P.pstage[sl], en.blob, (size_t) slender::kernels::cpu::expert_layout().blob_bytes(en.l),
                                cudaMemcpyHostToDevice, P.s_cp);
                cudaEventRecord(P.pcopied[sl], P.s_cp);
                P.plive[sl] = 1;
                ++P.p_issued;
            }
        };
        auto p_release_to = [&](int64_t l, int32_t e_stop, cudaStream_t ps) {
            PeerPrefill& P = *m.pp;
            while (P.pk < P.pseq_start[(size_t) l + 1] && P.pseq[P.pk].e < e_stop) {
                cudaEventRecord(P.pused[P.pk % (size_t) P.RP], ps);
                ++P.pk;
                p_issue_until(P.pk + (size_t) P.RP);
            }
        };
        struct StreamEntry { int32_t l, e; const uint8_t* blob; int job; };
        std::vector<StreamEntry> seq;
        std::vector<size_t> seq_start;
        size_t issued = 0, consumed = 0;
        if (stream_all) {
            seq_start.assign((size_t) g.n_layers + 1, 0);
            std::vector<Stager::Job> js;
            if (ps_on) {
                m.pp->pseq.clear();
                m.pp->pseq_start.assign((size_t) g.n_layers + 1, 0);
                m.pp->ps_flag.assign((size_t) g.n_layers * m.g->n_expert, 0);
                m.pp->p_issued = m.pp->pk = 0;
            }
            double ps_acc = 0.0;
            // SLENDER_KVA: a layer that will not run its MoE half must not queue expert transfers either - the
            // transfer plan is where the avoidable cost lives (the research handoff's "expert transfers must be
            // skipped too").  `kva_skips_layer` is the one place the two conditions meet.
            auto kva_skips_layer = [&](int64_t l) {
                return kva_approx && l >= kva_split &&
                       (kva.only == KvaConfig::Only::All ||
                        (kva.only == KvaConfig::Only::Gdn) == !core::is_qsa_layer(g, l));
            };
            for (int64_t l = LB; l < LE; ++l) {
                seq_start[(size_t) l] = seq.size();
                if (ps_on) m.pp->pseq_start[(size_t) l] = m.pp->pseq.size();
                if (kva_skips_layer(l)) continue;   // no transfer for a layer whose MoE half is skipped
                const P2pLayerMode p2p_seq_mode = p2p_layer_mode(l);
                for (int32_t e = 0; e < m.g->n_expert; ++e) {
                    if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                    if (m.pp && m.pp->peer && m.pp->peer->has(l, e)) continue;   // multi-GPU: computed on (or read from) the peer
                    if (p2p_pool_active && m.p2p_pool->has_peer_expert(l, e)) {
                        if (p2p_seq_mode != P2pLayerMode::None) continue;        // MG16: computed directly on peer GPU over P2P
                        seq.push_back({(int32_t) l, e, nullptr, -2});            // MG16: non-fused layer direct P2P blob pull
                        continue;
                    }
                    int job = -1;
                    const uint8_t* b = nullptr;
                    if (m.src->transient(l, e)) {   // CS-T: copied by the source into the stager's buffer
                        job = (int) js.size();
                        js.push_back({nullptr, (size_t) lay0.blob_bytes(l, e), m.src, (int32_t) l, e});
                    } else {
                        b = m.src->blob_stable(l, e);
                        if (!b) { err = "prefill: expert source has no blob"; return false; }
                        if (ps_on && m.src->pinned(l, e)) {   // multi-GPU: every ps_frac-th one goes to the peer's ring
                            ps_acc += m.pp->ps_frac;
                            if (ps_acc >= 1.0) {
                                ps_acc -= 1.0;
                                m.pp->pseq.push_back({(int32_t) l, e, b});
                                m.pp->ps_flag[(size_t) l * m.g->n_expert + e] = 1;
                                continue;
                            }
                        }
                        if (!m.src->pinned(l, e)) {
                            job = (int) js.size();
                            js.push_back({b, (size_t) lay0.blob_bytes(l, e)});
                        }
                    }
                    seq.push_back({(int32_t) l, e, b, job});
                }
            }
            for (int64_t l = LE; l <= g.n_layers; ++l) {
                seq_start[(size_t) l] = seq.size();
                if (ps_on) m.pp->pseq_start[(size_t) l] = m.pp->pseq.size();
            }
            m.stager->start(std::move(js));
        }
        struct StagerDone {
            Stager* st;
            ~StagerDone() { if (st) st->finish(); }
        } chunk_stager_done{stream_all ? m.stager.get() : nullptr};
        auto issue_until = [&](size_t limit) {
            limit = std::min(limit, seq.size());
            while (issued < limit) {
                const StreamEntry& en = seq[issued];
                const int sl = (int) (issued % (size_t) m.ring);
                const auto th = Clock::now();
                const size_t bytes = (size_t) lay0.blob_bytes(en.l, en.e);
                if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0);
                if (en.job == -2 && m.p2p_pool && m.p2p_pool->copy_blob_p2p(en.l, en.e, m.stage_dev[sl], bytes, m.copy)) {
                    ++stats_.experts_dma;
                } else if (en.job < 0) {
                    cudaMemcpyAsync(m.stage_dev[sl], en.blob, bytes, cudaMemcpyHostToDevice, m.copy);
                    ++stats_.experts_dma;
                } else {
                    const uint8_t* hb = m.stager->wait(en.job);
                    cudaMemcpyAsync(m.stage_dev[sl], hb, bytes, cudaMemcpyHostToDevice, m.copy);
                    m.stager->issued_one(en.job, m.copy);
                }
                cudaEventRecord(m.copied[sl], m.copy);
                m.stage_live[sl] = true;
                stats_.ms_experts_host += ms_since(th);
                ++stats_.experts_streamed;
                ++issued;
            }
        };
        // D-5: the stream is issued by its own host thread, so the thread launching the layers' kernels never waits
        // behind a host copy of an unpinned blob (that wait left the GPU idle: the 'wait copy' / 'dequant' time of the
        // i-quant prompts).  The same copies in the same order into the same slots, and a slot is refilled only once
        // the compute stream has recorded that it is done with it: the same results.  SLENDER_PREFILL_ISSUER=0: inline.
        static const bool issuer_on = [] {
            const char* v = std::getenv("SLENDER_PREFILL_ISSUER");
            return v == nullptr || std::atoi(v) != 0;
        }();
        static const bool rs_env = routed_stream::enabled_from(std::getenv("SLENDER_PREFILL_ROUTED_STREAM"));
        static const int rs_depth = routed_stream::depth_from(std::getenv("SLENDER_PREFILL_ROUTED_STREAM_DEPTH"));
        static const int copy_event_every = [] {
            const char* v = std::getenv("SLENDER_PREFILL_COPY_EVENT_EVERY");
            if (v != nullptr && v[0] != '\0') return slender::prefill::copy_event_every_from(std::atoi(v));
            return rs_env ? 1 : 16;
        }();
        static const bool copy_wait_dedupe = [] {
            const char* v = std::getenv("SLENDER_PREFILL_COPY_WAIT_DEDUPE");
            if (v != nullptr && v[0] != '\0') return std::atoi(v) != 0;
            return !rs_env;
        }();
        // SLENDER_PREFILL_ROUTED_STREAM=1 (opt-in, routed_stream.hpp): the issuer keeps at most a few copies queued
        // ahead of the link (SLENDER_PREFILL_ROUTED_STREAM_DEPTH, default 16), each layer's routing is published once
        // its router has run (host grouping below), and an entry not yet issued that no token of the chunk routes to
        // is dropped.  Routed entries are copied as below, into the same slots: the same bits.  The threaded issuer
        // on one GPU only (no peer prompt ring), and not with SLENDER_PREFILL_COPY_EVENT_EVERY > 1 or
        // SLENDER_PREFILL_COPY_WAIT_DEDUPE=1, whose copy records the routed walk does not write (routed_stream::eligible);
        // unset, nothing here runs and the loop below is the walk.  Declared
        // before the issuer thread, so they outlive it on every return (IssuerJoin joins it first).
        const bool rs_on = rs_env && routed_stream::eligible(
            stream_all, issuer_on, m.pp != nullptr, copy_event_every, copy_wait_dedupe);
        routed_stream::RouteGate rs_gate;
        size_t rs_dropped = 0;
        if (rs_on) {
            rs_gate.reset(g.n_layers, (int32_t) m.g->n_expert);
            if (static bool said = false; !said) {
                said = true;
                std::fprintf(stderr, "slenderengine: SLENDER_PREFILL_ROUTED_STREAM=1: a streamed prompt chunk drops the experts no token "
                                     "routes to before they are copied (at most %d copies queued ahead of the link)\n", rs_depth);
            }
        } else if (rs_env && stream_all) {
            if (static bool said_off = false; !said_off) {
                said_off = true;
                std::fprintf(stderr, "slenderengine: SLENDER_PREFILL_ROUTED_STREAM=1 is not used: %s\n",
                             routed_stream::held_off(issuer_on, m.pp != nullptr, copy_event_every, copy_wait_dedupe));
            }
        }
        std::atomic<size_t> a_issued{0}, a_consumed{0};
        std::atomic<bool> a_stop{false};
        double iss_ms = 0;
        int64_t iss_streamed = 0, iss_dma = 0;
        std::thread issuer;
        struct IssuerJoin {
            std::atomic<bool>* stop;
            std::thread* t;
            ~IssuerJoin() { if (t->joinable()) { stop->store(true); t->join(); } }
        } issuer_join{&a_stop, &issuer};
        const bool threaded_issue = stream_all && issuer_on;
        // Opt-in, the threaded issuer only: under WDDM every cudaEventRecord and cross-stream wait is a
        // submission of its own (~80 / ~45 us each on a 6900 XT under Windows 11, ~3 / ~0 us on Linux), and the
        // streamed walk paid one record and one wait per expert although a group gathers after ONE wait on its last
        // copy and is released by ONE event.  SLENDER_PREFILL_COPY_EVENT_EVERY=N records the copied event every N-th
        // entry (and before the issuer waits, and on the last), and the consumer waits on the first recorded entry at or
        // after the one it needs (the copy stream is in order).  SLENDER_PREFILL_COPY_WAIT_DEDUPE=1 skips the copy
        // stream's wait on a slot's release event when the previous slot was released by the same event (one flush).
        // The same copies into the same slots: the same bytes.
        const bool sparse_copied = threaded_issue && copy_event_every > 1;
        if (threaded_issue && (sparse_copied || copy_wait_dedupe)) {
            static bool said = false;
            if (!said) {
                said = true;
                std::fprintf(stderr, "slenderengine: prompt copies: a copied event every %d streamed experts "
                                     "(SLENDER_PREFILL_COPY_EVENT_EVERY), %s (SLENDER_PREFILL_COPY_WAIT_DEDUPE)\n",
                             copy_event_every, copy_wait_dedupe ? "one wait per release event" : "a wait per slot");
            }
        }
        std::vector<std::atomic<int64_t>> rec_of(sparse_copied ? (size_t) m.ring : 0);   // the entry a slot's event marks
        for (auto& r : rec_of) r.store(-1, std::memory_order_relaxed);
        std::atomic<size_t> a_rec{0};   // 1 + the last entry whose copied event is recorded
        int64_t iss_waits = 0, iss_dedup = 0;
        if (threaded_issue) {
            issuer = std::thread([&] {
                slender::platform::name_this_thread("slender-issue");
                prepare_helper_thread();
                const core::OnDevice od(m.device);
                if (rs_on) {
                    auto ops = routed_stream::make_ops(
                        [&] { return a_consumed.load(std::memory_order_acquire); },
                        [&] { return a_stop.load(std::memory_order_acquire); },
                        [&](int sl) { return cudaEventQuery(m.copied[sl]) != cudaErrorNotReady; },
                        [](const StreamEntry& en) { return en.job < 0; },
                        [&](size_t idx, int sl) {   // the copy of the loop below, unchanged
                            const StreamEntry& en = seq[idx];
                            const auto th = Clock::now();
                            const size_t bytes = (size_t) lay0.blob_bytes(en.l, en.e);
                            if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0);
                            if (en.job == -2 && m.p2p_pool && m.p2p_pool->copy_blob_p2p(en.l, en.e, m.stage_dev[sl], bytes, m.copy)) {
                                ++iss_dma;
                            } else if (en.job < 0) {
                                cudaMemcpyAsync(m.stage_dev[sl], en.blob, bytes, cudaMemcpyHostToDevice, m.copy);
                                ++iss_dma;
                            } else {
                                const uint8_t* hb = m.stager->wait(en.job);
                                cudaMemcpyAsync(m.stage_dev[sl], hb, bytes, cudaMemcpyHostToDevice, m.copy);
                                m.stager->issued_one(en.job, m.copy);
                            }
                            cudaEventRecord(m.copied[sl], m.copy);
                            m.stage_live[sl] = true;
                            iss_ms += ms_since(th);
                            ++iss_streamed;
                        },
                        [] { std::this_thread::yield(); });
                    rs_dropped = routed_stream::issue_walk(seq, (size_t) m.ring, rs_depth, rs_gate, a_issued, ops).dropped;
                    return;
                }
                const int pace_w_env = dma_window_depth();
                const size_t pace_win = (pace_w_env > 0 && m.ring > 1)
                                            ? (size_t) (std::min)(pace_w_env, m.ring - 1)
                                            : (size_t) 0;
                const int batch_mode = pf_dma_batch_mode();
                const int dedupe_group = (std::max)((int) MMQ_GROUP, (std::max)(1, m.ring / 3));
                int64_t last_rec = -1;   // sparse_copied: the last entry whose copied event is recorded
                int prev_rel = -1;       // dedupe: the release event the copy stream waited on for the previous entry
                std::deque<std::pair<size_t, int>> pace_q;   // (entry_idx, ring_slot) for recorded m.copied events
                size_t completed_idx = 0;
                auto push_pace = [&](size_t i, int rsl) {
                    if (pace_win > 0) pace_q.push_back({i, rsl});
                };
                auto record = [&](size_t i) {
                    const int rsl = (int) (i % (size_t) m.ring);
                    cudaEventRecord(m.copied[rsl], m.copy);
                    rec_of[(size_t) rsl].store((int64_t) i, std::memory_order_release);
                    a_rec.store(i + 1, std::memory_order_release);
                    last_rec = (int64_t) i;
                    push_pace(i, rsl);
                };
                // before the issuer waits: what it issued is covered, so no consumer waits on an entry with no event
                auto cover = [&](size_t idx) { if (sparse_copied && idx > 0 && last_rec < (int64_t) idx - 1) record(idx - 1); };
                auto drain_pace = [&]() {
                    while (!pace_q.empty()) {
                        const auto [pi, psl] = pace_q.front();
                        if (cudaEventQuery(m.copied[psl]) == cudaErrorNotReady) break;
                        pace_q.pop_front();
                        completed_idx = pi + 1;
                    }
                };
                for (size_t idx = 0; idx < seq.size();) {
                    size_t cons_snap = a_consumed.load(std::memory_order_acquire);
                    if (idx >= cons_snap + (size_t) m.ring) {
                        cover(idx);
                        wddm_flush_stream(m.copy);
                        int rspins = 0;
                        while (idx >= (cons_snap = a_consumed.load(std::memory_order_acquire)) + (size_t) m.ring) {
                            if (a_stop.load(std::memory_order_acquire)) return;
                            if (rspins < 32) { stager_cpu_pause(); ++rspins; }
                            else if (rspins < 48) { std::this_thread::yield(); ++rspins; }
                            else std::this_thread::sleep_for(std::chrono::microseconds(50));
                        }
                    }
                    // GPU-paced window (SLENDER_DMA_WINDOW, default 48): keep at most `pace_win` uncompleted copies
                    // in flight on m.copy so the issuer never floods the CUDA/HIP driver GPFIFO command ring.
                    if (pace_win > 0 && idx >= completed_idx + pace_win) {
                        drain_pace();
                        if (idx >= completed_idx + pace_win) {
                            cover(idx);
                            wddm_flush_stream(m.copy);
                            int pspins = 0;
                            while (idx >= completed_idx + pace_win && !pace_q.empty()) {
                                if (a_stop.load(std::memory_order_acquire)) return;
                                drain_pace();
                                if (idx < completed_idx + pace_win) break;
                                if (pspins < 32) { stager_cpu_pause(); ++pspins; }
                                else if (pspins < 48) { std::this_thread::yield(); ++pspins; }
                                else std::this_thread::sleep_for(std::chrono::microseconds(50));
                            }
                        }
                    }
                    const StreamEntry& en = seq[idx];
                    const int sl = (int) (idx % (size_t) m.ring);
                    const auto th = Clock::now();
                    const size_t bytes = (size_t) lay0.blob_bytes(en.l, en.e);
                    if (m.stage_live[sl]) {
                        // Both this slot and the previous one must have been released in THIS walk (idx - 1 >= ring: the
                        // previous slot's event of an earlier walk could be re-recorded by this walk's first flush), and
                        // the ring must be longer than one MMQ group (a flush of a whole ring would re-record the event
                        // after the previous slot's wait).  Then the same event means the same flush, and the wait for
                        // the previous slot already covers this one.
                        const int rel = m.used_of[sl];
                        if (copy_wait_dedupe && slender::prefill::copy_wait_dedupe_ok(idx, m.ring, dedupe_group, rel, prev_rel)) {
                            ++iss_dedup;
                        } else {
                            cudaStreamWaitEvent(m.copy, m.used[rel], 0);
                            ++iss_waits;
                        }
                        prev_rel = rel;
                    } else {
                        prev_rel = -1;
                    }
                    if (en.job == -2 && m.p2p_pool && m.p2p_pool->copy_blob_p2p(en.l, en.e, m.stage_dev[sl], bytes, m.copy)) {
                        ++iss_dma;
                        m.stage_live[sl] = true;
                        if (!sparse_copied) {
                            cudaEventRecord(m.copied[sl], m.copy);
                            push_pace(idx, sl);
                        } else if (slender::prefill::copy_event_due(idx, seq.size(), copy_event_every)) {
                            record(idx);
                        }
                        iss_ms += ms_since(th);
                        ++iss_streamed;
                        ++idx;
                        a_issued.store(idx, std::memory_order_release);
                        continue;
                    }
                    if (en.job < 0) {
                        size_t run = 1;
                        if (batch_mode != 0 && sparse_copied) {
                            void* b_dst[16];
                            const void* b_src[16];
                            size_t b_sz[16];
                            b_dst[0] = m.stage_dev[sl];
                            b_src[0] = en.blob;
                            b_sz[0] = bytes;
                            const size_t max_run = (std::min<size_t>)(16u, (size_t) m.ring);
                            while (run < max_run) {
                                const size_t k = idx + run;
                                if (k >= seq.size()) break;
                                if (slender::prefill::copy_event_due(k - 1, seq.size(), copy_event_every)) break;
                                if (k >= cons_snap + (size_t) m.ring) break;
                                if (pace_win > 0 && k >= completed_idx + pace_win) break;
                                const StreamEntry& ek = seq[k];
                                if (ek.job != -1) break;
                                const int ksl = (int) (k % (size_t) m.ring);
                                if (m.stage_live[ksl]) {
                                    const int rel = m.used_of[ksl];
                                    if (!(copy_wait_dedupe &&
                                          slender::prefill::copy_wait_dedupe_ok(k, m.ring, dedupe_group, rel, prev_rel)))
                                        break;
                                    ++iss_dedup;
                                    prev_rel = rel;
                                } else {
                                    prev_rel = -1;
                                }
                                b_dst[run] = m.stage_dev[ksl];
                                b_src[run] = ek.blob;
                                b_sz[run] = (size_t) lay0.blob_bytes(ek.l, ek.e);
                                ++run;
                            }
                            if (run > 1) {
                                (void) core::copy_blobs(b_dst, b_src, b_sz, run, m.copy, batch_mode);
                                (void) cudaGetLastError();
                            } else {
                                cudaMemcpyAsync(m.stage_dev[sl], en.blob, bytes, cudaMemcpyHostToDevice, m.copy);
                            }
                        } else {
                            cudaMemcpyAsync(m.stage_dev[sl], en.blob, bytes, cudaMemcpyHostToDevice, m.copy);
                        }
                        iss_dma += (int64_t) run;
                        iss_streamed += (int64_t) run;
                        for (size_t bi = 0; bi < run; ++bi) m.stage_live[(idx + bi) % (size_t) m.ring] = true;
                        const size_t last_i = idx + run - 1;
                        if (!sparse_copied) {
                            cudaEventRecord(m.copied[sl], m.copy);
                            push_pace(idx, sl);
                        } else if (slender::prefill::copy_event_due(last_i, seq.size(), copy_event_every)) {
                            record(last_i);
                        }
                        if ((last_i & 15) == 15 || last_i + 1 == seq.size()) wddm_flush_stream(m.copy);
                        iss_ms += ms_since(th);
                        idx += run;
                        a_issued.store(idx, std::memory_order_release);
                    } else {
                        cover(idx);   // the stager may make the issuer wait
                        const uint8_t* hb = m.stager->wait(en.job);
                        cudaMemcpyAsync(m.stage_dev[sl], hb, bytes, cudaMemcpyHostToDevice, m.copy);
                        m.stager->issued_one(en.job, m.copy);
                        if (!sparse_copied) {
                            cudaEventRecord(m.copied[sl], m.copy);
                            push_pace(idx, sl);
                        } else if (slender::prefill::copy_event_due(idx, seq.size(), copy_event_every)) {
                            record(idx);
                        }
                        wddm_flush_stream(m.copy);
                        m.stage_live[sl] = true;
                        iss_ms += ms_since(th);
                        ++iss_streamed;
                        ++idx;
                        a_issued.store(idx, std::memory_order_release);
                    }
                }
            });
        } else if (stream_all) {
            issue_until((size_t) m.ring);   // layer 0's first experts, behind the embedding and the PLE
        }
        // the consumer's side: entry k's copy is on the copy stream (the thread issued it), then k is given back
        auto wait_issued = [&](size_t k) {
            if (!threaded_issue) return;
            while (a_issued.load(std::memory_order_acquire) <= k) std::this_thread::yield();
        };
        // the compute stream waits for entry k's copy: on its slot's event (`slot`, as before this switch existed), or
        // (sparse_copied) on the first recorded entry at or after it.  That event's slot cannot be re-recorded before k
        // is given back (the issuer stays a ring ahead).
        auto wait_copied = [&](size_t k, size_t slot) {
            if (!sparse_copied) {
                cudaStreamWaitEvent(m.cs, m.copied[slot], 0);
                return;
            }
            while (a_rec.load(std::memory_order_acquire) <= k) std::this_thread::yield();
            const size_t hi = a_rec.load(std::memory_order_acquire);
            // (hi - 1 is always recorded, so the last entry is only the fallback that covers k all the same)
            const size_t r = slender::prefill::copy_event_entry(k, hi, [&](size_t e) {
                return rec_of[e % (size_t) m.ring].load(std::memory_order_acquire) == (int64_t) e;
            });
            cudaStreamWaitEvent(m.cs, m.copied[r % (size_t) m.ring], 0);
        };
        auto give_back = [&](size_t upto) {
            if (threaded_issue) {
                wddm_flush_stream(m.cs);
                a_consumed.store(upto, std::memory_order_release);
            } else {
                issue_until(upto + (size_t) m.ring);
            }
        };
        if (ps_on) {
            int pd = 0;
            cudaGetDevice(&pd);
            cudaSetDevice(m.pp->dev);
            p_issue_until((size_t) m.pp->RP);
            cudaSetDevice(pd);
        }
        host_setup_ms += ms_since(tsetup);
        bool normed = false;   // F-2: the previous half's write already normed R for this half (grs, xn16)
        bool inj_ready = false;   // K9-C2: the previous half's write already computed this half's inj into inj_cur
        float* inj_cur = m.inj;
        float* inj_alt = m.inj_next;
#if !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
        // F03 / A11: L2/IC-tiled strip HC prefill state (when defer_hc_write is true, the previous half's write is folded
        // strip-by-strip into the next half's HC read so R_strip and xn16_strip stay pinned in L2/Infinity Cache).
        const int64_t hc_strip_tok = pf_hc_strip_tokens();
        bool defer_hc_write = false;
        const float* defer_hc_bo = nullptr;
        const float* defer_hc_inj = nullptr;
        auto hc_strip_weights_ok = [&](const core::WeightRef* wn_, const core::WeightRef* wd_,
                                       const core::WeightRef* wu_, const core::WeightRef* wi_) -> bool {
            if (!wn_ || !wd_ || !wu_ || !wi_ || !wn_->data) return false;
            if (!((N == 2048 && LR == 256) || (N == 2560 && LR == 320))) return false;
            if (wd_->q8_scale != nullptr || wu_->q8_scale != nullptr || wi_->q8_scale != nullptr) return false;
            if (wd_->ne0 != D || wd_->ne1 != LR || wu_->ne0 != LR || wu_->ne1 != D || wi_->ne0 != D || wi_->ne1 != HC)
                return false;
            const bool wd_q8 = (!wd_->data && wd_->hc_q8 != nullptr);
            const bool wu_q8 = (!wu_->data && wu_->hc_q8 != nullptr);
            return (wd_q8 || (wd_->kind == core::WeightKind::Bf16InF32 && wd_->data != nullptr)) &&
                   (wu_q8 || (wu_->kind == core::WeightKind::Bf16InF32 && wu_->data != nullptr)) &&
                   (wi_->kind == core::WeightKind::Bf16InF32 && wi_->data != nullptr);
        };
        auto hc_strip_half_ok = [&](int64_t layer_idx, int half_idx) -> bool {
            if (hc_strip_tok <= 0 || gr_unfused() || !hc_upmix()) return false;
            if (T < (std::max)(pf_switch_min_t(), hc_upmix_min_t())) return false;
            if (m.xn16_lo || m.lo16_lo || m.mixed_bf_lo || m.xn_f16 || m.f16_io || hc_pad()) return false;
            if (pf_fuse_inject_mode() == 2) return false;
            const core::LayerView lv(*m.wt, layer_idx);
            const char* pr = half_idx == 0 ? "hc_attn_" : "hc_ffn_";
            const core::WeightRef* wn_ = lv.get((std::string(pr) + "norm.weight").c_str());
            const core::WeightRef* wd_ = lv.get((std::string(pr) + "down.weight").c_str());
            const core::WeightRef* wu_ = lv.get((std::string(pr) + "up.weight").c_str());
            const core::WeightRef* wi_ = lv.get((std::string(pr) + "inject.weight").c_str());
            return hc_strip_weights_ok(wn_, wd_, wu_, wi_);
        };
#endif
        // #579 #613 (opt-in diagnosis, SLENDER_PF_STEP_SYNC=1): the compute and copy streams are waited for after each
        // step named below, a step that took over 250 ms is logged, and a stall's report names the step it is in.
        // Slower (a sync per step); the bytes are the same.
        static const bool step_sync = [] { const char* e = std::getenv("SLENDER_PF_STEP_SYNC"); return e && e[0] == '1'; }();
        auto pf_step = [&](const char* what, int64_t layer) {
            if (!step_sync) return;
            core::progress_at(what, layer, p0);
            const auto ts = Clock::now();
            const cudaError_t a = cudaStreamSynchronize(m.cs), b = cudaStreamSynchronize(m.copy);
            const double ms = ms_since(ts);
            if (ms > 250.0 || a != cudaSuccess || b != cudaSuccess)
                std::fprintf(stderr, "slender pf-step: chunk from token %lld, layer %lld: %s took %.0f ms (%s / %s)\n",
                             (long long) p0, (long long) layer, what, ms, cudaGetErrorString(a), cudaGetErrorString(b));
        };
        for (int64_t l = LB; l < LE; ++l) {
            core::progress_beat();   // the serve watchdog: a prompt chunk of 8192 tokens is still moving
            if (l > LB) pf_step("reading the prompt (batched, step sync): the experts and the rest of layer", l - 1);
            core::progress_at("reading the prompt (batched): layer", l, p0);   // #251: a stall names layer and chunk
            const core::LayerView v(*m.wt, l);
            // SLENDER_KVA: `kva_layer` means this layer's output has no consumer left for this chunk, so only its
            // state advances; `kva_subst` means the block input itself is replayed from a capture (oracle mode).
            const bool kva_layer = kva_approx && l >= kva_split &&
                                   (kva.only == KvaConfig::Only::All ||
                                    (kva.only == KvaConfig::Only::Gdn) == !core::is_qsa_layer(g, l));
            // SLENDER_KVA_SKIP=moe: the layer's attention half (GDN or QSA, outputs included) runs in full and only the MoE
            // half is skipped; `kva_state_only` is the default form, where only the state advances
            const bool kva_moe_only = kva_layer && kva.skip == KvaConfig::Skip::Moe;
            const bool kva_state_only = kva_layer && !kva_moe_only;
            const bool kva_subst = kva_layer && kva.mode == KvaConfig::Mode::Oracle;
            const bool kva_cap_layer = kva.capture && LB == 0 && (LE < 0 || LE == g.n_layers) && l >= kva_split;
            bool ple_record_free_after_l1 = false;
            if (l == (std::max)(LB, int64_t{1})) {   // the PLE rows, read from layer 1 on (a wait for the SSD read of the first chunk lands on "ple")
                pt.mark(kPfPle, cs);
                if (!ple_land()) return false;
                if (ple_wait != nullptr) {
                    if (cudaStreamWaitEvent(m.cs, ple_wait, 0) != cudaSuccess) {
                        err = std::string("prefill: the PLE rows' upload wait failed: ") + cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                    ple_wait = nullptr;
                    if (ple_wait_compact != 0) {
                        if (ple_wait_compact == 3) {
                            slender::kernels::ple_q5_0_dequant(m.ple_raw_dev[ple_wait_dev_b], T * slender::kernels::PLE_N_HEADS, m.ple_emb, m.cs,
                                                              ss.ple.table->head_dim());
                        } else if (ple_wait_compact == 2) {
                            slender::kernels::ple_q8_0_dequant(m.ple_raw_dev[ple_wait_dev_b], T * slender::kernels::PLE_N_HEADS, m.ple_emb, m.cs,
                                                              ss.ple.table->head_dim());
                        } else {
                            slender::kernels::ple_iq4nl_dequant(m.ple_raw_dev[ple_wait_dev_b], T * slender::kernels::PLE_N_HEADS, m.ple_emb, m.cs,
                                                               ss.ple.table->head_dim());
                        }
                        if (cudaEventRecord(m.ple_raw_free[ple_wait_dev_b], m.cs) != cudaSuccess) {
                            err = std::string("prefill: the PLE rows' release event failed: ") + cudaGetErrorString(cudaGetLastError());
                            return false;
                        }
                        ple_wait_compact = 0;
                    } else {
                        ple_record_free_after_l1 = true;
                    }
                }
            }
            // ---- the PLE block at layer 1, token by token (its conv reads the previous tokens' rows)
            if (l == 1 && ple_on && ple_batch) {
                // the whole chunk at once, in sub-batches carved from the idle scratch region: the key and value
                // projections as GEMMs (a token at a time they re-read ~52 MB of BF16 key per token on the IQ
                // files), the rest with the per-token kernels' arithmetic (native_ple_postops_batch)
                pt.mark(kPfPle, cs);
                const auto tp = Clock::now();
                slender::kernels::PleWeights pw = ss.ple.w;
                pw.n_embd = (int) N;
                const int64_t HD = D;
                const uint64_t per_token = (uint64_t) (3 * HD + N + 4) * 4 + (uint64_t) N * (bf16x2(m.f16_io) ? 4 : 2) + 4096;
                const int64_t SB = std::min<int64_t>(T, (int64_t) (m.region_bytes / per_token));
                for (int64_t s0 = 0; s0 < T; s0 += SB) {
                    const int64_t nb = std::min(SB, T - s0);
                    uint8_t* q = m.region;
                    auto carve_f = [&](size_t n) { float* p = (float*) q; q += (n * 4 + 255) & ~(size_t) 255; return p; };
                    float* key = carve_f((size_t) nb * HD);
                    float* qn = carve_f((size_t) nb * HD);
                    float* gated = carve_f((size_t) nb * HD);
                    float* val = carve_f((size_t) nb * N);
                    float* gate = carve_f((size_t) nb * 4);
                    uint16_t* e16 = (uint16_t*) carve_f((size_t) nb * N / 2);
                    uint16_t* e16_lo = bf16x2(m.f16_io) ? (uint16_t*) carve_f((size_t) nb * N / 2) : nullptr;
                    const float* emb = m.ple_emb + s0 * N;
                    if (pw.key_bf16 != nullptr) {
                        to_bf16(emb, e16, nb * N, m.cs, e16_lo);
                        m.gemm.bf16(e16, pw.key_bf16, key, nb, HD, N);
                        if (e16_lo) m.gemm.bf16(e16_lo, pw.key_bf16, key, nb, HD, N, 0, 1.0f);
                    } else {
                        to_f16(emb, e16, nb * N, m.cs);
                        m.gemm.invalidate_act_cache();
                        m.gemm.native(e16, pw.key_native_type, pw.key_native_data, key, nb, HD, N);
                        to_bf16(emb, e16, nb * N, m.cs, e16_lo);
                    }
                    m.gemm.bf16(e16, pw.value_bf16, val, nb, N, N);
                    if (e16_lo) m.gemm.bf16(e16_lo, pw.value_bf16, val, nb, N, N, 0, 1.0f);
                    try {
                        slender::kernels::native_ple_postops_batch(key, m.R + s0 * D, val, ss.ple.hist, pw, qn, gated,
                                                                  gate, (int) nb, m.cs);
                    } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                }
                stats_.ms_ple += ms_since(tp);
            } else if (l == 1 && ple_on) {
                pt.mark(kPfPle, cs);
                const auto tp = Clock::now();
                for (int64_t t = 0; t < T; ++t) {
                    slender::kernels::PleOut po;
                    po.normalized = m.ple_norm;
                    po.result = m.R + t * D;
                    try {
                        slender::kernels::ple_block(m.ple_emb + t * N, m.R + t * D, ss.ple.hist, ss.ple.w, po,
                                                   ss.ple.scratch, m.cs, (int) N);
                    } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                    slender::kernels::ple_history_advance(ss.ple.hist, m.ple_norm, m.cs, (int) N);
                }
                stats_.ms_ple += ms_since(tp);
            }
            if (ple_record_free_after_l1 && cudaEventRecord(m.ple_raw_free[0], m.cs) != cudaSuccess) {
                err = std::string("prefill: the PLE rows' release event failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            // SLENDER_KVA: the capture and the oracle hook the residual ENTERING the layer - the vector a projector
            // has to produce for it.  A capture run is an ordinary full read; the oracle replaces the input.
            if (kva_cap_layer && !kva_capture.write(l, m.R, T, p0, D, cs)) { err = kva_capture.err; return false; }
            if (kva_subst) {
                if (!kva_oracle.read(l, m.R, T, p0, D, cs)) { err = kva_oracle.err; return false; }
                normed = false;   // the previous half's norm of R is stale once the input is replaced
                inj_ready = false;
            }
            for (int half = 0; half < 2; ++half) {
#if !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
                bool moe_combine_deferred = false;
#endif
                if (kva_moe_only && half == 1) {
                    // KVA moe-skip: the attention half wrote its output into R; this layer's MoE half has no consumer
                    // left for an approximated chunk, so it (and its expert transfers) is skipped.  R is not normed for
                    // it (the write after the attention half normed it with this layer's FFN weights).
                    normed = false;
                    inj_ready = false;
                    consumed = std::max(consumed, seq_start[(size_t) l + 1]);
                    give_back(consumed);
                    break;
                }
                // ---- the hyper-connection read of this half
                const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
                const std::string sn = std::string(pre) + "norm.weight", sd = std::string(pre) + "down.weight",
                                  su = std::string(pre) + "up.weight", si = std::string(pre) + "inject.weight";
                const core::WeightRef *wn = need(v, sn.c_str(), err), *wd = need(v, sd.c_str(), err),
                                      *wu = need(v, su.c_str(), err), *wi = need(v, si.c_str(), err);
                if (!wn || !wd || !wu || !wi) return false;
                // SLENDER_HC_Q8 without a bf16 copy: on CUDA sm_80+ run hc_down / hc_up directly via q8tc::gemm_q8_0
                // (eliminates 80-160x Q8_0->BF16 dequants per chunk; SLENDER_HC_Q8_TC=0 or ineligible K falls back to hc_bf16_view).
                const bool wd_is_q8 = (!wd->data && wd->hc_q8 != nullptr);
                const bool wu_is_q8 = (!wu->data && wu->hc_q8 != nullptr);
                core::WeightRef wd_q8, wu_q8;
                pt.mark(kPfHc, cs);
                // the xn16 token stride of this chunk (the writers of both halves and of the fused write-backs use it)
                const int64_t ldx = hc_pad() && T >= std::max<int64_t>(pf_switch_min_t(), 64) && !gr_unfused() &&
                                            !m.xn16_lo ? D + XN_PAD : D;
                const bool xf16 = m.xn_f16 && !m.xn16_lo && ldx == D;   // xn16 holds FP16 (its writers and readers below)
                // On half == 0 (GDN / QSA) without a DFlash2 hidden-state tap on this layer, every consumer reads
                // m.mixed_h or m.mixed_bf; skipping the dead FP32 m.mixed write is 100% bit-exact.
                bool need_mixed_f32 = (half == 1);
#if defined(SLENDER_HAVE_DFLASH2)
                if (half == 0 && tap_block_ && tap_rows > 0 && tap_slot[(size_t) l] >= 0)
                    need_mixed_f32 = true;
#endif
                float* const mixed_out = need_mixed_f32 ? m.mixed : nullptr;
                static int upmix_checks = [] { const char* e = std::getenv("SLENDER_HC_UPMIX_CHECK"); return e ? std::atoi(e) : 0; }();
                bool hc_stripped = false;
#if !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
                if (hc_strip_tok > 0 && !gr_unfused() && hc_upmix() &&
                    T >= (std::max)(pf_switch_min_t(), hc_upmix_min_t()) &&
                    !m.xn16_lo && !m.lo16_lo && !m.mixed_bf_lo && !xf16 && !m.f16_io && ldx == D &&
                    (!normed || defer_hc_write) && upmix_checks <= 0 && pf_fuse_inject_mode() != 2 &&
                    hc_strip_weights_ok(wn, wd, wu, wi)) {
                    float* const inj_dst = (defer_hc_write && inj_alt != nullptr) ? inj_alt : inj_cur;
                    const float* wn_p = (const float*) wn->data;
                    const uint16_t* wi_p = (const uint16_t*) wi->data;
                    const int64_t split_floats = T * D;
                    bool ok_s = true;
                    for (int64_t s0 = 0; s0 < T; s0 += hc_strip_tok) {
                        const int64_t nr = (std::min)(hc_strip_tok, T - s0);
                        const bool pdl_prev = (s0 > 0);
                        float* R_s = m.R + s0 * D;
                        const float* bo_s = defer_hc_write ? (defer_hc_bo + s0 * N) : nullptr;
                        const float* ip_s = defer_hc_write ? (defer_hc_inj + s0 * HC) : nullptr;
                        float* inj_s = inj_dst + s0 * HC;
                        float* mx_s = mixed_out ? (mixed_out + s0 * N) : nullptr;
                        uint16_t* mbf_s = m.mixed_bf ? (m.mixed_bf + s0 * N) : nullptr;
                        uint16_t* mh_s = m.mixed_h ? (m.mixed_h + s0 * N) : nullptr;
                        if (!gr_strip_prep_inject(R_s, bo_s, ip_s, HC, wn_p, wi_p, EPS, m.grs, m.xn16, inj_s, nr, m.cs, pdl_prev)) {
                            ok_s = false; break;
                        }
                        const bool dn_ok = wd_is_q8
                            ? gr_down_silu_q8_0(m.xn16, wd->hc_q8, m.lo16, m.gated, split_floats, nr, m.cs, true)
                            : gr_down_silu(m.xn16, (const uint16_t*) wd->data, m.lo16, m.gated, split_floats, nr, m.cs, true);
                        if (!dn_ok) { ok_s = false; break; }
                        const bool up_ok = wu_is_q8
                            ? gr_upmix_q8_0(m.lo16, wu->hc_q8, R_s, m.grs, wn_p, mx_s, mbf_s, mh_s, nr, m.cs, true)
                            : gr_upmix(m.lo16, (const uint16_t*) wu->data, R_s, m.grs, wn_p, mx_s, mbf_s, mh_s, nr, m.cs, true);
                        if (!up_ok) { ok_s = false; break; }
                    }
                    if (ok_s) {
                        if (defer_hc_write && inj_alt != nullptr) std::swap(inj_cur, inj_alt);
                        defer_hc_write = false;
                        defer_hc_bo = nullptr;
                        defer_hc_inj = nullptr;
                        normed = false;
                        inj_ready = false;
                        hc_stripped = true;
                    } else if (defer_hc_write) {
                        gr_write(m.R, defer_hc_bo, defer_hc_inj, HC, T, m.cs);
                        defer_hc_write = false;
                        defer_hc_bo = nullptr;
                        defer_hc_inj = nullptr;
                    }
                } else if (defer_hc_write) {
                    gr_write(m.R, defer_hc_bo, defer_hc_inj, HC, T, m.cs);
                    defer_hc_write = false;
                    defer_hc_bo = nullptr;
                    defer_hc_inj = nullptr;
                }
#endif
                if (!hc_stripped) {
                if (gr_unfused()) {
                    gr_norm(m.R, (const float*) wn->data, EPS, m.xn, m.xn16, T, m.cs, m.xn16_lo, xf16);
                    inj_ready = false;
                } else if (!normed) {
                    gr_norm_rs(m.R, (const float*) wn->data, EPS, m.grs, m.xn16, T, m.cs, m.xn16_lo, ldx, xf16);
                    inj_ready = false;
                }
                normed = false;
                m.gemm.invalidate_act_cache();
                pt.mark(kPfHcDown, cs);   // SLENDER_PREFILL_TIMING: the hyper-connection read's parts on their own lines (norm stays on "hc read")
                bool hcd = false;
                bool hdown = false;
                if (wd_is_q8 && hc_q8_tc_on() && !m.xn16_lo && !xf16 && wd->q8_scale == nullptr &&
                    !(ldx != D && pf_hcdown())) {
                    const int64_t wd_n = wd->ne1 > 0 ? wd->ne1 : 1;
                    const int64_t wi_n = wi->ne1 > 0 ? wi->ne1 : 1;
                    if (!inj_ready && wi->kind == core::WeightKind::Bf16InF32 && wi->data != nullptr &&
                        wi->q8_scale == nullptr && wi->ne0 == wd->ne0 && wi_n == HC) {
                        hdown = m.gemm.bf16_q8_0_with_inject(m.xn16, wd->hc_q8, m.lo, (const uint16_t*) wi->data,
                                                             inj_cur, T, wd_n, wi_n, wd->ne0, 0, 0,
                                                             ldx != D ? ldx : 0);
                        if (hdown) hcd = true;
                    }
                    if (!hdown) {
                        hdown = m.gemm.bf16_q8_0(m.xn16, wd->hc_q8, m.lo, T, wd_n, wd->ne0, 0,
                                                 ldx != D ? ldx : 0);
                    }
                }
                bool hdown_silu = false;
#if (defined(__HIPCC__) || defined(SLENDER_USE_HIP)) && !defined(SLENDER_HIP_GFX906)
                if (!hdown && !m.xn16_lo && !m.lo16_lo && !xf16 && !m.f16_io && ldx == D &&
                    wd->q8_scale == nullptr && wd->ne0 == D && wd->ne1 == LR) {
                    const int64_t split_floats = T * D;
                    if (wd_is_q8 && hc_q8_tc_on()) {
                        hdown_silu = gr_down_silu_q8_0(m.xn16, wd->hc_q8, m.lo16, m.gated, split_floats, T, m.cs);
                    } else if (!wd_is_q8 && wd->kind == core::WeightKind::Bf16InF32 && wd->data != nullptr && hc_upmix()) {
                        hdown_silu = gr_down_silu(m.xn16, (const uint16_t*) wd->data, m.lo16, m.gated, split_floats, T, m.cs);
                    }
                    if (hdown_silu) hdown = true;
                }
#endif
                if (!hdown && wd_is_q8) {
                    wd_q8 = *wd;
                    wd_q8.data = core::NativeDense::hc_bf16_view(*wd, m.cs, 0, 0);
                    if (!wd_q8.data) { err = "prefill: the Q8_0 hyper-connection projections could not be dequantized"; return false; }
                    wd = &wd_q8;
                }
                if (!hdown && wd->q8_scale == nullptr && ldx != D && !pf_hcdown()) {   // not with SLENDER_HC_REQ8's int8 rows   // SLENDER_HCD_EXACT: the exact-order down kernel when hipBLASLt would take 1176 / 1177
                    hdown = wd->kind == core::WeightKind::Bf16InF32 && wd->data && wd->ne0 == D && wd->ne1 == LR &&
                            m.gemm.bf16_hcd_exact(m.xn16, ldx, (const uint16_t*) wd->data, m.lo, T, LR, D);
                } else if (!hdown && wd->q8_scale == nullptr && ldx != D) {
                    if (wd->kind != core::WeightKind::Bf16InF32 || !wd->data || wd->ne0 != D || wd->ne1 != LR ||
                        wi->kind != core::WeightKind::Bf16InF32 || !wi->data || wi->ne0 != D || wi->ne1 != HC ||
                        !slender_pf_hcdown_bf16(m.xn16, ldx, (const uint16_t*) wd->data, (const uint16_t*) wi->data, LR,
                                               HC, m.lo, inj_cur, T, D, m.cs)) {
                        err = "prefill: SLENDER_PF_HCDOWN could not run the hyper-connection projections";
                        return false;
                    }
                    hcd = true;
                }
                if (!hcd && !hdown && !bf16_proj(m.gemm, wd, m.xn16, m.lo, T, sd, err, 0, m.xn16_lo, ldx != D ? ldx : 0, m.cs, xf16)) return false;
                if (!hdown_silu) gr_silu(m.lo, m.lo16, T, m.cs, m.lo16_lo);
                m.gemm.invalidate_act_cache();
                pt.mark(kPfHcUp, cs);
                bool upmixed = false;
                bool hup_q8 = false;
                const bool want_upmix = wu->q8_scale == nullptr && hc_upmix() &&
                                        T >= (std::max)(pf_switch_min_t(), hc_upmix_min_t()) && !gr_unfused() &&
                                        !m.lo16_lo && !m.mixed_bf_lo && wu->kind == core::WeightKind::Bf16InF32 &&
                                        wu->ne0 == LR && wu->ne1 == D;
                if (wu_is_q8 && want_upmix && upmix_checks <= 0) {
                    upmixed = gr_upmix_q8_0(m.lo16, wu->hc_q8, m.R, m.grs, (const float*) wn->data,
                                            mixed_out, m.mixed_bf, m.mixed_h, T, m.cs);
                }
                if (!upmixed && wu_is_q8 && hc_q8_tc_on() && !want_upmix && !m.lo16_lo && wu->q8_scale == nullptr) {
                    hup_q8 = m.gemm.bf16_q8_0(m.lo16, wu->hc_q8, m.gated, T, wu->ne1 > 0 ? wu->ne1 : 1, wu->ne0, 0, 0);
                }
                if (!upmixed && !hup_q8 && wu_is_q8) {
                    wu_q8 = *wu;
                    wu_q8.data = core::NativeDense::hc_bf16_view(*wu, m.cs, 1, 0);
                    if (!wu_q8.data) { err = "prefill: the Q8_0 hyper-connection projections could not be dequantized"; return false; }
                    wu = &wu_q8;
                }
                if (!upmixed && !hup_q8 && want_upmix && wu->data) {
                    if (upmix_checks > 0) {   // the default pair first, kept for the comparison
                        --upmix_checks;
                        if (!bf16_proj(m.gemm, wu, m.lo16, m.gated, T, su, err)) return false;
                        gr_mix_r(m.R, m.grs, (const float*) wn->data, m.gated, m.mixed, m.mixed_bf, T, m.cs, m.mixed_h);
                        std::vector<float> ref((size_t) T * N), got((size_t) T * N);
                        cudaMemcpyAsync(ref.data(), m.mixed, ref.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        if (wu_is_q8)
                            upmixed = gr_upmix_q8_0(m.lo16, wu->hc_q8, m.R, m.grs, (const float*) wn->data,
                                                    m.mixed, m.mixed_bf, m.mixed_h, T, m.cs);
                        if (!upmixed)
                            upmixed = gr_upmix(m.lo16, (const uint16_t*) wu->data, m.R, m.grs, (const float*) wn->data,
                                               m.mixed, m.mixed_bf, m.mixed_h, T, m.cs);
                        cudaMemcpyAsync(got.data(), m.mixed, got.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        double e2 = 0, r2 = 0, emax = 0;
                        for (size_t i = 0; i < ref.size(); ++i) {
                            const double dd = (double) got[i] - ref[i];
                            e2 += dd * dd; r2 += (double) ref[i] * ref[i]; emax = (std::max)(emax, std::fabs(dd));
                        }
                        std::fprintf(stderr, "slenderengine: SLENDER_HC_UPMIX_CHECK layer %lld half %d T %lld: mixed rel RMS %.3e, "
                                     "max |diff| %.3e (%s)\n", (long long) l, half, (long long) T,
                                     std::sqrt(e2 / (std::max)(r2, 1e-30)), emax, upmixed ? "upmix" : "upmix refused");
                    } else {
                        upmixed = gr_upmix(m.lo16, (const uint16_t*) wu->data, m.R, m.grs, (const float*) wn->data,
                                           mixed_out, m.mixed_bf, m.mixed_h, T, m.cs);
                    }
                }
                if (!hup_q8 && !upmixed && !bf16_proj(m.gemm, wu, m.lo16, m.gated, T, su, err, 0, m.lo16_lo, 0, m.cs)) return false;
                pt.mark(kPfHcInj, cs);
#if !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
                if (!hcd && inj_ready && pf_fuse_inject_mode() == 2 && inj_alt != nullptr) {
                    if (!bf16_proj(m.gemm, wi, m.xn16, inj_alt, T, si, err, 0, m.xn16_lo, ldx != D ? ldx : 0, m.cs, xf16)) return false;
                    std::vector<float> got((size_t) T * HC), ref((size_t) T * HC);
                    cudaMemcpyAsync(got.data(), inj_cur, got.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                    cudaMemcpyAsync(ref.data(), inj_alt, ref.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                    cudaStreamSynchronize(m.cs);
                    double max_abs = 0.0, max_ref = 0.0;
                    int64_t bad_t = -1; int bad_j = -1;
                    for (int64_t ti = 0; ti < T; ++ti) {
                        for (int j = 0; j < HC; ++j) {
                            const double dd = std::fabs((double) got[(size_t) ti * HC + j] - (double) ref[(size_t) ti * HC + j]);
                            max_ref = (std::max)(max_ref, std::fabs((double) ref[(size_t) ti * HC + j]));
                            if (dd > max_abs) { max_abs = dd; bad_t = ti; bad_j = j; }
                        }
                    }
                    if (max_abs > 1e-4 || (l == 0 && half == 1) || (l == 1 && half == 1) || (l == LE - 1 && half == 1)) {
                        std::fprintf(stderr, "slenderengine fuse_inject_check p0=%lld T=%lld l=%lld h=%d: max_abs=%.3e rel=%.3e (tok=%lld j=%d got=%.6g ref=%.6g)\n",
                                     (long long) p0, (long long) T, (long long) l, half, max_abs, max_abs / (std::max)(max_ref, 1e-30),
                                     (long long) bad_t, bad_j, bad_t >= 0 ? got[(size_t) bad_t * HC + bad_j] : 0.f,
                                     bad_t >= 0 ? ref[(size_t) bad_t * HC + bad_j] : 0.f);
                    }
                }
#endif
                if (!hcd && !inj_ready && !bf16_proj(m.gemm, wi, m.xn16, inj_cur, T, si, err, 0, m.xn16_lo, ldx != D ? ldx : 0, m.cs, xf16)) return false;
                inj_ready = false;
                pt.mark(kPfHcMix, cs);
                if (upmixed) {
                } else if (gr_unfused()) {
                    gr_mix(m.xn, m.gated, mixed_out, m.mixed_bf, T, m.cs, m.mixed_h, m.mixed_bf_lo);
                } else {
                    gr_mix_r(m.R, m.grs, (const float*) wn->data, m.gated, mixed_out, m.mixed_bf, T, m.cs, m.mixed_h,
                             m.mixed_bf_lo);
                }
                }   // !hc_stripped
#if defined(SLENDER_HAVE_DFLASH2)
                if (half == 0 && tap_block_ && tap_rows > 0 && tap_slot[(size_t) l] >= 0)   // DFlash2 block-input tap: m.mixed before attention
                    slender::kernels::df2_tap_rows(m.mixed + (size_t) tap_t0 * N, tap_dev_ + (size_t) tap_slot[(size_t) l] * N,
                                                  (int64_t) tap_local_.size() * N, N, 1, (int) tap_rows, m.cs);
#endif
                m.gemm.invalidate_act_cache();

                if (wd_q8.data) core::NativeDense::hc_bf16_release(m.cs, 0, 0);
                if (wu_q8.data) core::NativeDense::hc_bf16_release(m.cs, 1, 0);
                if (half == 0 && !core::is_qsa_layer(g, l)) {
                    // ======================= GDN =======================
                    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                          *wsa = need(v, "ssm_a", err);
                    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                    pt.mark(kPfGdn, cs);
                    float* state = reinterpret_cast<float*>(ss.gdn_layer_state_ptr(g, gdn_index - ss.gdn_ord0));
                    float* conv = ss.gdn_layer_conv_ptr(g, gdn_index - ss.gdn_ord0);
                    const bool gdn_bf16 = ss.gdn_state_is_bf16();
                    // KVA: the gate projection feeds only the output normalization, which a state-only layer skips
                    // (SLENDER_KVA_GDN_NORM=1 keeps the full recurrence as the A/B control for the state-only one)
                    static const bool kva_gdn_norm = [] {
                        const char* v = std::getenv("SLENDER_KVA_GDN_NORM");
                        return v != nullptr && std::atoi(v) != 0;
                    }();
                    if (!kva_state_only || kva_gdn_norm) {
                        const core::WeightRef* ws[2] = {wqkv, wg};
                        float* ys[2] = {m.qkv, m.z};
                        if (!native_proj_multi(m.gemm, ws, ys, 2, m.mixed_h, T, err)) return false;
                    } else {
                        if (!native_proj(m.gemm, wqkv, m.mixed_h, m.qkv, T, v.name("attn_qkv.weight"), err)) return false;
                    }
                    if (!bf16_proj_pair(m.gemm, wa, wb, m.mixed_bf, m.ab, m.ab + HV, T, v.name("ssm_alpha.weight"),
                                        v.name("ssm_beta.weight"), err, 2 * HV, m.mixed_bf_lo))
                        return false;
                    pt.mark(kPfGdnConv, cs);   // "gdn" is the projections in; the rest on their own lines
                    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs);
                    const int64_t ld_y = pf_pad() && T >= std::max<int64_t>(pf_switch_min_t(), 64) ? ZV + ZV_PAD : 0;
                    bool fused_gdn = false;
                    bool try_fp32_wy_fused = false;
#if !defined(SLENDER_GPU_METAL)
                    if (!kva_state_only) try_fp32_wy_fused = gdn_conv_recurrence_fused_will_run(T, ld_y, gdn_bf16);
#endif
                    if (!try_fp32_wy_fused) {
#if defined(SLENDER_USE_HIP)
                        // gfx12, SLENDER_GDN_CHUNKED=1: conv and recurrence together, the conv output as FP16 (their time then shows in "gdn conv+gates")
                        if (!kva_state_only)
                            fused_gdn = gdn_conv_recurrence_fused(conv, m.qkv, (const float*) wc->data, m.hbuf, state, m.gate, m.beta, m.z,
                                                                  (const float*) wnm->data, EPS, EPS, m.y, m.y_h, T, m.cs, ld_y);
#endif
                        if (!fused_gdn) gdn_conv(conv, m.qkv, (const float*) wc->data, m.hbuf, T, EPS, m.cs);
                    }
                    pt.mark(kPfGdnRec, cs);
#if !defined(SLENDER_GPU_METAL)
                    if (try_fp32_wy_fused) {
                        fused_gdn = gdn_conv_recurrence_fused_ex(conv, m.qkv, (const float*) wc->data, m.hbuf, state, m.gate, m.beta, m.z,
                                                                 (const float*) wnm->data, EPS, EPS, m.y, m.y_h, T, m.cs, ld_y, gdn_bf16);
                        if (!fused_gdn) gdn_conv(conv, m.qkv, (const float*) wc->data, m.hbuf, T, EPS, m.cs);
                    }
#endif
                    if (fused_gdn) {
                    } else if (kva_state_only && !kva_gdn_norm)   // KVA: the recurrence without the output normalization
                        gdn_recurrence_state_only(state, m.hbuf, m.gate, m.beta, m.y, T, m.cs, gdn_bf16);
                    else
                        gdn_recurrence(state, m.hbuf, m.gate, m.beta, m.z, (const float*) wnm->data, EPS, m.y, m.y_h, T, m.cs,
                                       ld_y, gdn_bf16);
                    pt.mark(kPfGdnOut, cs);
                    m.gemm.invalidate_act_cache();
                    if (!kva_state_only)   // KVA: the out projection feeds only the residual write and the MoE half
                        if (!native_proj(m.gemm, wo, m.y_h, m.bo, T, v.name("ssm_out.weight"), err, 0, ld_y)) return false;
                    ++gdn_index;
                    if (kva_state_only) {
                        // the layer consumed no expert: its stream entries must still be released, or the issuer
                        // thread fills the ring and the next fully computed layer waits for a copy that never comes
                        consumed = std::max(consumed, seq_start[(size_t) l + 1]);
                        give_back(consumed);
                        break;   // state advanced: no gated residual write, no MoE half of this layer
                    }
                } else if (half == 0) {
                    // ======================= QSA =======================
                    const core::QsaState& st = ss.qsa_states[qsa_index];
                    const core::WeightRef *wq = need(v, "attn_q.weight", err), *wk = need(v, "attn_k.weight", err),
                                          *wv = need(v, "attn_v.weight", err), *wo = need(v, "attn_output.weight", err),
                                          *wik = need(v, "indexer.k_proj.weight", err),
                                          *wiq = need(v, "indexer.q_proj.weight", err),
                                          *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                          *wiqn = need(v, "indexer.q_norm.weight", err),
                                          *wikn = need(v, "indexer.k_norm.weight", err);
                    if (!wq || !wk || !wv || !wo || !wik || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                    pt.mark(kPfQsa, cs);
                    // KVA: the query projections have no consumer when only the KV/indexer state advances
                    if (!kva_state_only) {
                        const core::WeightRef* ws[3] = {wk, wv, wq};
                        float* ys[3] = {m.Kc, m.Vc, m.Qf};
                        if (!native_proj_multi(m.gemm, ws, ys, 3, m.mixed_h, T, err)) return false;
                    } else {
                        const core::WeightRef* ws[2] = {wk, wv};
                        float* ys[2] = {m.Kc, m.Vc};
                        if (!native_proj_multi(m.gemm, ws, ys, 2, m.mixed_h, T, err)) return false;
                    }
                    pt.mark(kPfQsaIdxG, cs);   // SLENDER_PREFILL_TIMING: "qsa proj" is the k, v and q projections
                    if (!bf16_proj(m.gemm, wik, m.mixed_bf, m.idx_raw, T, v.name("indexer.k_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
                    if (!kva_state_only && !bf16_proj(m.gemm, wiq, m.mixed_bf, m.q_idx, T, v.name("indexer.q_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
                    pt.mark(kPfQsaPrep, cs);
                    const bool pf_qsa_fused = qsa_fuse_nr() && pf_qsa_fuse_nr();
                    if (pf_qsa_fused) {
                        qsa_norm_rope_prefill(kva_state_only ? nullptr : m.Qf, kva_state_only ? nullptr : m.q,
                                              kva_state_only ? nullptr : (const float*) wqn->data, NH,
                                              m.Kc, (const float*) wkn->data, 2, 256,
                                              kva_state_only ? nullptr : m.q_idx,
                                              kva_state_only ? nullptr : (const float*) wiqn->data, 4, 128,
                                              64, T, EPS, p0, slender::kernels::rope_scaling(), m.cs);
                    } else if (qsa_fuse_nr()) {
                        rms_rope_rows(m.Kc, 512, 256, m.Kc, 512, (const float*) wkn->data, T, 2, 256, EPS, p0, slender::kernels::rope_scaling(), m.cs);
                    } else {
                        rms_rows(m.Kc, (const float*) wkn->data, T * 2, 256, 256, EPS, m.cs);
                        rope(m.Kc, T, 2, 256, 512, p0, slender::kernels::rope_scaling(), m.cs);
                    }
                    // KV streaming: this layer's cells [0, p0) come in from the host copy to the staging pool, and the
                    // chunk's cells go to the host copy, the staging pool, and the VRAM slots of resident blocks
                    const bool staged = st.kv_mode == 1 && m.stage.present();
                    const bool sparse_cont = staged && !kva_state_only && st.host.present() &&
                                             kv_sparse_cont_eligible(pos0, p0, T, s, core::qsa_kv_format(st), kv_prefetch);
                    if (st.kv_mode == 3 && st.shared_kv_pool != nullptr && st.shared_kv_slot >= 0) {
                        if (!st.shared_kv_pool->reserve_tokens(st.shared_kv_slot, p0 + T, m.cs)) {
                            err = "prefill: SharedKvPool::reserve_tokens failed (out of pooled KV blocks)";
                            return false;
                        }
                    }
                    if (staged) {
                        if (kv_unstage_inflight) {
                            if (cudaStreamWaitEvent(m.cs, m.kv_unstage_done, 0) != cudaSuccess) {
                                err = "prefill: waiting for KV host unstage";
                                return false;
                            }
                            kv_unstage_inflight = false;
                        }
                        pt.mark(kPfKvStage, cs);
                        if (sparse_cont) {
                            // Pillar F06: Only stage the single split boundary block (if p0 % page_size != 0) before
                            // kv_append so existing cells in that block are preserved; all other [0, p0/page_size)
                            // prefix blocks are staged AFTER qsa_select as the exact sparse union.
                            if ((p0 % s.page_size) != 0) {
                                if (!kv_stage_single_block(m.stage, st.host, core::qsa_kv_format(st),
                                                           p0 / s.page_size, s, m.cs, err))
                                    return false;
                            }
                        } else if (kv_pending == qsa_index) {
                            if (cudaStreamWaitEvent(cs, m.kv_ready, 0) != cudaSuccess) {
                                err = "prefill: waiting for KV prefetch";
                                return false;
                            }
                            kv_pending = -1;
                        } else slender::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), st.host,
                                                            core::qsa_kv_format(st),
                                                            (p0 + s.page_size - 1) / s.page_size, s, m.cs);
                        pt.mark(kPfQsa, cs);
                        pf_step("reading the prompt (batched, step sync): the K/V staged from RAM at layer", l);
                    }
                    // #579 #613 (SLENDER_KV_HOST_DMA): the append writes the staging pool and the resident slots only,
                    // and one DMA copies the chunk's blocks from the staging pool to the host copy - no kernel writes
                    // host memory over PCIe.  The bytes every reader sees are identical (0-ULP).  CUDA defaults ON;
                    // HIP/Metal default OFF.  SLENDER_KV_HOST_DMA=0 / 1 overrides.
                    const bool host_by_dma = staged && kv_host_dma_enabled() && m.stage.present();
                    const slender::kernels::KvHostPools* host_w = host_by_dma ? nullptr : &st.host;
                    if (st.kv_hybrid) {   // K8V4: K INT8 unrotated, V rotated Q4_0 (only V and the output rotate)
                        // streamed: each half writes its part of the host copy and of the staging pool
                        slender::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
                        const slender::kernels::KvHostPools hk = slender::kernels::kv_hybrid_k_half(st.host),
                                                           hv = slender::kernels::kv_hybrid_v_half(st.host),
                                                           sk = slender::kernels::kv_hybrid_k_half(m.stage),
                                                           sv = slender::kernels::kv_hybrid_v_half(m.stage);
                        const bool mirror = st.host.present();
                        kv_append(m.Kc, m.Kc, T, p0, st.page_table, s.page_size, nullptr, nullptr,
                                  st.k_q, st.k_q, st.k_scale, st.k_scale, m.cs, mirror ? &hk : nullptr,
                                  staged ? &sk : nullptr);
                        slender::kernels::kv_append_q4(st.v_q4, st.v_q4, st.page_table, p0, T, m.Vc, m.Vc, s, m.cs,
                                                      mirror ? &hv : nullptr, staged ? &sv : nullptr);
                    } else {
                        if (st.kv_rot) {   // rotated K and V (kv_q4.hpp), the queries below too, the output back
                            slender::kernels::fwht256_inplace_cuda(m.Kc, T * 2, m.cs);
                            slender::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
                        }
                        if (st.kv_nvfp4)
                            slender::kernels::kv_append_nvfp4(st.k_nvfp4, st.v_nvfp4, st.page_table, p0, T, m.Kc, m.Vc, s,
                                                             m.cs, host_w, staged ? &m.stage : nullptr);
                        else if (st.kv_q4)
                            slender::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, p0, T, m.Kc, m.Vc, s, m.cs,
                                                          host_w, staged ? &m.stage : nullptr);
                        else
                            kv_append(m.Kc, m.Vc, T, p0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs,
                                      host_w, staged ? &m.stage : nullptr);
                        if (host_by_dma) {
                            const int64_t ub0 = p0 / s.page_size;
                            const int64_t ub1 = (p0 + T + s.page_size - 1) / s.page_size;
                            if (kv_unstage_async && kv_unstage_async_enabled(T)) {
                                if (cudaEventRecord(m.kv_unstage_start, m.cs) != cudaSuccess ||
                                    cudaStreamWaitEvent(m.kv_copy, m.kv_unstage_start, 0) != cudaSuccess) {
                                    err = "prefill: starting KV host unstage";
                                    return false;
                                }
                                slender::kernels::kv_unstage_to_host(pools_of(m.stage, m.ident_table), st.host,
                                                                    core::qsa_kv_format(st), ub0, ub1, s, m.kv_copy);
                                if (cudaPeekAtLastError() != cudaSuccess ||
                                    cudaEventRecord(m.kv_unstage_done, m.kv_copy) != cudaSuccess) {
                                    err = "prefill: completing KV host unstage";
                                    return false;
                                }
                                wddm_flush_stream(m.kv_copy);
                                kv_unstage_inflight = true;
                            } else {
                                slender::kernels::kv_unstage_to_host(pools_of(m.stage, m.ident_table), st.host,
                                                                    core::qsa_kv_format(st), ub0, ub1, s, m.cs);
                            }
                        }
                    }
                    if (staged) pf_step("reading the prompt (batched, step sync): the K/V append at layer", l);
                    if (!pf_qsa_fused) {
                        if (qsa_fuse_nr()) {
                            rms_rope_rows(m.Qf, NH * 512, 512, m.q, QDIM, (const float*) wqn->data, T, NH, 256, EPS, p0, slender::kernels::rope_scaling(), m.cs);
                        } else {
                            split_q(m.Qf, m.q, T, m.cs);
                            rms_rows(m.q, (const float*) wqn->data, T * NH, 256, 256, EPS, m.cs);
                            rope(m.q, T, NH, 256, QDIM, p0, slender::kernels::rope_scaling(), m.cs);
                        }
                    }
                    if (st.kv_rot) slender::kernels::fwht256_inplace_cuda(m.q, T * NH, m.cs);
                    if (!pf_qsa_fused) {
                        if (qsa_fuse_nr()) {
                            rms_rope_rows(m.q_idx, 512, 128, m.q_idx, 512, (const float*) wiqn->data, T, 4, 128, EPS, p0, slender::kernels::rope_scaling(), m.cs);
                        } else {
                            rms_rows(m.q_idx, (const float*) wiqn->data, T * 4, 128, 128, EPS, m.cs);
                            rope(m.q_idx, T, 4, 128, 512, p0, slender::kernels::rope_scaling(), m.cs);
                        }
                    }
                    // the indexer appends, token by token; then scores + selection for many queries at once:
                    // a query reads completed blocks (final once completed) and `dead` for its own tail block
                    const slender::kernels::QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos, st.idx_fp16,
                                                                st.idx_wht_q8, st.idx_wht_meta};
                    pt.mark(kPfQsaIdx, cs);
                    // C-2: the chunk's appends in three launches instead of one per token (the same end state:
                    // the queries below read it only after the whole chunk is appended). SLENDER_INDEXER_PER_TOKEN=1: the old
                    try {
                        static const bool per_token = std::getenv("SLENDER_INDEXER_PER_TOKEN") != nullptr;
                        if (!per_token) {
                            slender::kernels::native_qsa_indexer_append_batch(m.idx_raw, T, p0, 0, (const float*) wikn->data,
                                                                             EPS, ib, s, st.max_cells,
                                                                             slender::kernels::rope_scaling(), m.cs);
                        }
                        for (int64_t t = 0; per_token && t < T; ++t) {
                            const int32_t* step_t = m.steps_dev + t * slender::kernels::kStepCount;
                            slender::kernels::native_qsa_indexer_append(m.idx_raw + t * 128, step_t + slender::kernels::kStepPos, 0,
                                                                       (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                                       slender::kernels::rope_scaling(), m.cs);
                        }
                    } catch (const std::exception& e) { err = std::string("prefill indexer: ") + e.what(); return false; }
                    // KVA: the KV pages and the indexer's keys/pool are complete for this chunk.  Nothing that
                    // reads them (query side, selection, attention, output projection, the MoE half) has a
                    // consumer left, so the layer ends here.
                    if (kva_state_only) {
                        ++qsa_index;
                        if (!kv_prefetch_after(l + 1, qsa_index)) return false;
                        // no expert is consumed here: release the stream entries so the issuer cannot stall
                        consumed = std::max(consumed, seq_start[(size_t) l + 1]);
                        give_back(consumed);
                        break;
                    }
                    pt.mark(kPfQsaSel, cs);
                    {
                        const int64_t chunk_last_blk =
                            (int64_t) m.steps_host[(size_t) ((T - 1) * slender::kernels::kStepCount +
                                                             slender::kernels::kStepNBid)];
                        const int64_t n_blks = chunk_last_blk + 1;
                        const uint64_t attn_bytes = (uint64_t) T * (uint64_t) (std::min)(QDIM, ZV) * 4ull;
                        static const bool old_sel = std::getenv("SLENDER_SELECT_OLD") != nullptr;
                        bool any_sparse_chunk = !qsa_dense_fast_on();
                        for (int64_t ti = 0; !any_sparse_chunk && ti < T; ++ti) {
                            const size_t base = (size_t) ti * slender::kernels::kStepCount;
                            if (m.steps_host[base + slender::kernels::kStepNKv] > m.steps_host[base + slender::kernels::kStepWidth])
                                any_sparse_chunk = true;
                        }
                        const int64_t p1_batch =
                            (any_sparse_chunk && !old_sel && slender::kernels::qsa_select_1pass_on() &&
                             n_blks >= slender::kernels::qsa_two_pass_min_blocks())
                                ? slender::kernels::qsa_select_1pass_batch_size(T, n_blks, attn_bytes)
                                : 0;
                        bool p1_done = false;
                        if (p1_batch > 0) {
                            const uint64_t key_bytes = slender::kernels::qsa_select_1pass_key_bytes(n_blks);
                            const uint64_t batch_bytes = attn_bytes - key_bytes;
                            void* const key_scratch = m.attn;
                            void* const batch_scratch = reinterpret_cast<uint8_t*>(m.attn) + key_bytes;
                            if (slender::kernels::qsa_select_1pass_pack_keys(st.idx_pooled, n_blks, key_scratch,
                                                                            key_bytes, m.cs, st.idx_fp16)) {
                                p1_done = true;
                                for (int64_t t0 = 0; t0 < T; t0 += p1_batch) {
                                    const int64_t nb = (std::min)(p1_batch, T - t0);
                                    const int32_t* steps0 = m.steps_dev + t0 * slender::kernels::kStepCount;
                                    const int64_t active =
                                        (int64_t) m.steps_host[(size_t) ((t0 + nb - 1) * slender::kernels::kStepCount +
                                                                         slender::kernels::kStepNBid)] + 1;
                                    bool all_dense = qsa_dense_fast_on();
                                    for (int64_t ti = t0; all_dense && ti < t0 + nb; ++ti) {
                                        const size_t base = (size_t) ti * slender::kernels::kStepCount;
                                        if (m.steps_host[base + slender::kernels::kStepNKv] > m.steps_host[base + slender::kernels::kStepWidth])
                                            all_dense = false;
                                    }
                                    if (all_dense) {
                                        slender::kernels::qsa_block_topk(m.sel_scores, steps0, nb, n_blks, m.cap, s,
                                                                        m.sel_ids + t0 * m.cap, m.cs, active);
                                    } else if (!slender::kernels::qsa_select_1pass(
                                                   st.idx_pooled, st.idx_dead, m.q_idx + t0 * 512, steps0, nb, n_blks, m.cap,
                                                   s, m.sel_ids + t0 * m.cap, key_scratch, key_bytes, batch_scratch,
                                                   batch_bytes, m.cs, active, st.idx_fp16)) {
                                        p1_done = false;
                                        break;
                                    }
                                }
                            }
                        }
                        if (!p1_done) {
                        const bool fp16_unpack_ok = !st.idx_fp16 || (st.idx_pooled != nullptr && s.idx_dim == 128 &&
                                                                     n_blks > 0 && (((uintptr_t) st.idx_pooled & 15u) == 0));
                        const uint64_t pool_f32_bytes =
                            (st.idx_fp16 && fp16_unpack_ok)
                                ? (((uint64_t) n_blks * (uint64_t) s.idx_dim * 4ull + 255ull) & ~255ull)
                                : 0ull;
                        const uint64_t tp_bytes = attn_bytes > pool_f32_bytes ? (attn_bytes - pool_f32_bytes) : 0ull;
                        const bool want_tp = fp16_unpack_ok && tp_bytes > 0 && slender::kernels::qsa_two_pass_on() &&
                                             n_blks >= slender::kernels::qsa_two_pass_min_blocks();
                        const auto sw = slender::kernels::qsa_select_window(
                            T, m.sel_batch, m.max_blocks, chunk_last_blk, want_tp ? tp_bytes : 0);
                        const bool tp_fits = !old_sel && want_tp &&
                                             tp_bytes >= slender::kernels::qsa_two_pass_scratch_bytes(sw.batch, sw.stride);
                        const float* pooled_tp = st.idx_pooled;
                        if (tp_fits && st.idx_fp16) {
                            f16_to_f32_wide(m.attn, reinterpret_cast<const uint16_t*>(st.idx_pooled),
                                            n_blks * s.idx_dim, m.cs);
                            pooled_tp = m.attn;
                        }
                        void* const tp_scratch = reinterpret_cast<uint8_t*>(m.attn) + pool_f32_bytes;
                        const bool tp_ready =
                            tp_fits &&
                            slender::kernels::qsa_two_pass_keys(pooled_tp, n_blks, sw.batch, sw.stride,
                                                               tp_scratch, tp_bytes, m.cs);
                        for (int64_t t0 = 0; t0 < T; t0 += sw.batch) {
                            const int64_t nb = (std::min)(sw.batch, T - t0);
                            const int32_t* steps0 = m.steps_dev + t0 * slender::kernels::kStepCount;
                            // C-1: the grid reaches the batch's last query's n_bid (they rise with the position)
                            const int64_t active = (int64_t) m.steps_host[(size_t) ((t0 + nb - 1) * slender::kernels::kStepCount +
                                                                                    slender::kernels::kStepNBid)] + 1;
                            bool all_dense = qsa_dense_fast_on();
                            for (int64_t ti = t0; all_dense && ti < t0 + nb; ++ti) {
                                const size_t base = (size_t) ti * slender::kernels::kStepCount;
                                if (m.steps_host[base + slender::kernels::kStepNKv] > m.steps_host[base + slender::kernels::kStepWidth])
                                    all_dense = false;
                            }
                            if (!all_dense) {
                                const bool tp_ok =
                                    !old_sel && tp_ready &&
                                    slender::kernels::qsa_block_scores_two_pass(
                                        pooled_tp, st.idx_dead, m.q_idx + t0 * 512, steps0, nb, sw.batch,
                                        sw.stride, s, m.sel_scores, tp_scratch, tp_bytes, m.cs, active);
                                if (!tp_ok && (old_sel || !slender::kernels::qsa_block_scores_tc(
                                                              st.idx_pooled, st.idx_dead, m.q_idx + t0 * 512,
                                                              steps0, nb, sw.stride, s, m.sel_scores,
                                                              m.cs, active, st.idx_fp16)))
                                    slender::kernels::qsa_block_scores(st.idx_pooled, st.idx_dead, m.q_idx + t0 * 512, steps0, nb,
                                                                      sw.stride, s, m.sel_scores, m.cs, active, st.idx_fp16);
                            }
                            slender::kernels::qsa_block_topk(m.sel_scores, steps0, nb, sw.stride, m.cap, s,
                                                            m.sel_ids + t0 * m.cap, m.cs, active);
                        }
                        }
                    }
                    // SLENDER_SEL_OVERLAP (debug, D-1's question): how much do neighbouring queries' selections share?
                    // Per tile of 16 queries: the union of their selected cells against the sum of their widths.
                    if (static const bool ovl = std::getenv("SLENDER_SEL_OVERLAP") != nullptr; ovl && qsa_index == 0) {
                        std::vector<int32_t> ids((size_t) (T * m.cap));
                        cudaMemcpyAsync(ids.data(), m.sel_ids, ids.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        double sum_w = 0, sum_u = 0;
                        for (int64_t t0 = 0; t0 + 16 <= T; t0 += 16) {
                            std::vector<int32_t> u;
                            for (int64_t t = t0; t < t0 + 16; ++t) {
                                const int64_t w = m.steps_host[(size_t) (t * slender::kernels::kStepCount + slender::kernels::kStepWidth)];
                                sum_w += (double) w;
                                u.insert(u.end(), ids.begin() + t * m.cap, ids.begin() + t * m.cap + w);
                            }
                            std::sort(u.begin(), u.end());
                            sum_u += (double) (std::unique(u.begin(), u.end()) - u.begin());
                        }
                        std::fprintf(stderr, "slenderengine prefill: selection overlap at %lld: 16-query tiles read %.1f%% of the "
                                             "cells one query at a time does\n", (long long) p0, sum_w > 0 ? 100.0 * sum_u / sum_w : 0.0);
                    }
                    // SLENDER_IDX_FP16_CHECK: would FP16 pooled indexer keys select the same cells? (the KV-streaming
                    // design's last question). Every query is selected again from the pooled keys and `dead` rounded
                    // to fp16 (exactly what an fp16 store reads back); the agreement with the fp32 selection is
                    // printed cumulatively after each chunk's last QSA layer. Debug: syncs per layer.
                    if (static const bool f16chk = std::getenv("SLENDER_IDX_FP16_CHECK") != nullptr; f16chk) {
                        static float *pooled16 = nullptr, *dead16 = nullptr;
                        static int32_t* ids16 = nullptr;
                        static double shared = 0, cells = 0;
                        static long long queries = 0, same = 0, sel_queries = 0;
                        const int64_t rows = st.idx_pooled_rows;
                        if (pooled16 == nullptr &&
                            (cudaMalloc((void**) &pooled16, (size_t) rows * s.idx_dim * 4) != cudaSuccess ||
                             cudaMalloc((void**) &dead16, (size_t) s.idx_dim * 4) != cudaSuccess ||
                             cudaMalloc((void**) &ids16, (size_t) (m.T * m.cap) * 4) != cudaSuccess)) {
                            err = "SLENDER_IDX_FP16_CHECK: no room for its buffers";
                            return false;
                        }
                        round_f16(st.idx_pooled, pooled16, rows * s.idx_dim, m.cs);
                        round_f16(st.idx_dead, dead16, s.idx_dim, m.cs);
                        for (int64_t t0 = 0; t0 < T; t0 += m.sel_batch) {
                            const int64_t nb = std::min(m.sel_batch, T - t0);
                            const int32_t* steps0 = m.steps_dev + t0 * slender::kernels::kStepCount;
                            slender::kernels::qsa_block_scores(pooled16, dead16, m.q_idx + t0 * 512, steps0, nb,
                                                              m.max_blocks, s, m.sel_scores, m.cs);
                            slender::kernels::qsa_block_topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s,
                                                            ids16 + t0 * m.cap, m.cs);
                        }
                        std::vector<int32_t> a((size_t) (T * m.cap)), b((size_t) (T * m.cap));
                        cudaMemcpyAsync(a.data(), m.sel_ids, a.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(b.data(), ids16, b.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        for (int64_t t = 0; t < T; ++t) {
                            const int64_t w = m.steps_host[(size_t) (t * slender::kernels::kStepCount + slender::kernels::kStepWidth)];
                            const int32_t *x = a.data() + t * m.cap, *y = b.data() + t * m.cap;
                            int64_t i = 0, j = 0, c = 0;
                            while (i < w && j < w) {
                                if (x[i] == y[j]) { ++c; ++i; ++j; } else if (x[i] < y[j]) ++i; else ++j;
                            }
                            ++queries;
                            same += c == w;
                            if (p0 + t + 1 > m.cap) { ++sel_queries; shared += (double) c; cells += (double) w; }
                        }
                        if (qsa_index + 1 == g.n_qsa_layers())
                            std::fprintf(stderr, "slenderengine prefill: FP16 indexer keys: %lld of %lld selections identical; "
                                                 "where the selection is sparse, %.4f%% of cells shared (%lld queries)\n",
                                         same, queries, cells > 0 ? 100.0 * shared / cells : 100.0, sel_queries);
                    }
                    // SLENDER_QSA_DUMP=<file>: append every QSA layer's selected cells for the prompt's last
                    // SLENDER_QSA_DUMP_LAST (4096) positions - records of int32 {qsa layer, pos0, T, cap} + T*cap cells,
                    // for tools/qsa_locality.py (how local the sparse attention's reads are: the KV-streaming question).
                    // SLENDER_QSA_DUMP_LAYER=i: QSA layer i only; SLENDER_QSA_DUMP_STEPS=1: each record then ends with the
                    // T * kStepCount steps too (tests/cuda/pa_bench.cpp replays such a record)
                    if (static const char* dump = std::getenv("SLENDER_QSA_DUMP"); dump != nullptr) {
                        static const long long last = std::getenv("SLENDER_QSA_DUMP_LAST")
                                                          ? std::atoll(std::getenv("SLENDER_QSA_DUMP_LAST")) : 4096;
                        static const int only = std::getenv("SLENDER_QSA_DUMP_LAYER") ? std::atoi(std::getenv("SLENDER_QSA_DUMP_LAYER")) : -1;
                        if (p0 + T > pos0 + n - last && (only < 0 || only == (int) qsa_index)) {
                            std::vector<int32_t> h((size_t) (T * m.cap));
                            cudaMemcpyAsync(h.data(), m.sel_ids, h.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                            cudaStreamSynchronize(m.cs);
                            if (std::FILE* f = std::fopen(dump, "ab")) {
                                const int32_t hdr[4] = {(int32_t) qsa_index, (int32_t) p0, (int32_t) T, (int32_t) m.cap};
                                std::fwrite(hdr, 4, 4, f);
                                std::fwrite(h.data(), 4, h.size(), f);
                                if (std::getenv("SLENDER_QSA_DUMP_STEPS")) {
                                    std::vector<int32_t> sv((size_t) (T * slender::kernels::kStepCount));
                                    cudaMemcpy(sv.data(), m.steps_dev, sv.size() * 4, cudaMemcpyDeviceToHost);
                                    std::fwrite(sv.data(), 4, sv.size(), f);
                                }
                                std::fclose(f);
                            }
                        }
                    }
                    if (sparse_cont) {
                        pt.mark(kPfKvStage, cs);
                        if (!kv_stage_sparse_union(m, st.host, core::qsa_kv_format(st), p0, T, s, m.cs, nullptr,
                                                   skv_stats, err))
                            return false;
                        pt.mark(kPfQsa, cs);
                    }
                    const slender::kernels::QsaAttnPools pools =
                        staged ? pools_of(m.stage, m.ident_table)
                               : (st.kv_mode == 1 ? pools_of(st.host, m.ident_table) : core::qsa_attn_pools(st));
                    pt.mark(kPfQsaAttn, cs);
                    // perf-review D-1: the whole chunk on tensor cores, one block per (query, KV head), FP32-level
                    // accuracy but not bitwise (qsa_prompt_attn.hpp). Q4_0 KV, or SLENDER_PROMPT_ATTN_OLD=1: the
                    // decode kernel, 32 queries at a time (K8V4 runs the tensor kernel's mode 3: INT8 K,
                    // V dequantized from its q4_0 blocks to fp16 at gather)
                    static const bool old_attn = std::getenv("SLENDER_PROMPT_ATTN_OLD") != nullptr;
                    const int64_t ld_a = pf_pad() && T >= std::max<int64_t>(pf_switch_min_t(), 64) ? ZV + ZV_PAD : 0;
                    const bool gated = !old_attn && !st.kv_rot && !st.kv_hybrid && qsa_fuse_gate() &&
                                       slender::kernels::qsa_prompt_attn_batch_gated(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s, m.Qf,
                                                                                    m.attn_h, ld_a > 0 ? ld_a : ZV, T, m.cs);
                    {
                        static bool told = false;   // once: which of the two fusions this run took
                        if (!told) {
                            told = true;
                            std::fprintf(stderr, "slenderengine prefill: QSA layers: norm + rope in one pass %s, attention gate in the attention epilogue %s\n",
                                         pf_qsa_fused ? "fused-1x" : (qsa_fuse_nr() ? "on" : "off"), gated ? "on" : "off");
                        }
                    }
                    // SLENDER_PATTN_SM60=1 (qsa_pattn.hpp, sm_6x, int8 K/V): the decode kernels' output bit for bit from a
                    // score kernel and a value kernel that merges as it folds (no partials, no merge kernel), ~100
                    // queries a batch in the same scratch; any refusal or launch failure runs the loop below
                    if (!gated && (old_attn || !slender::kernels::qsa_prompt_attn_batch(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s,
                                                                                        m.attn, T, m.cs)))
#if !defined(SLENDER_GPU_METAL)   // qsa_pattn.cu is in the CUDA / HIP kernel library only
                        if (!(slender::kernels::pattn_mode() != 0 &&
                              slender::kernels::qsa_pattn_batch(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s, m.attn_scratch,
                                                               (uint64_t) m.attn_batch *
                                                                   slender::kernels::qsa_decode_attn_scratch_floats(m.cap, s),
                                                               m.attn, T, m.cs)))
#endif
                        for (int64_t t0 = 0; t0 < T; t0 += m.attn_batch) {
                            const int64_t nb = std::min(m.attn_batch, T - t0);
                            slender::kernels::qsa_decode_attn_batch(m.q + t0 * ZV, pools, m.sel_ids + t0 * m.cap,
                                                                   m.steps_dev + t0 * slender::kernels::kStepCount, m.cap,
                                                                   s, m.attn_scratch, m.attn + t0 * ZV, nb, m.cs);
                        }
                    if (st.kv_rot || st.kv_hybrid) slender::kernels::fwht256_inplace_cuda(m.attn, T * NH, m.cs);
                    pt.mark(kPfQsa, cs);
                    if (!gated) gate_attn(m.attn, m.Qf, m.attn_h, T, m.cs, ld_a);
                    m.gemm.invalidate_act_cache();
                    if (!native_proj(m.gemm, wo, m.attn_h, m.bo, T, v.name("attn_output.weight"), err, 0, ld_a)) return false;
                    ++qsa_index;
                    if (!kv_prefetch_after(l + 1, qsa_index)) return false;
                } else {
                    // ======================= MoE =======================
                    const core::WeightRef *wr = need(v, "ffn_gate_inp.weight", err),
                                          *wgi = need(v, "ffn_gate_inp_shexp.weight", err),
                                          *wsg = need(v, "ffn_gate_shexp.weight", err),
                                          *wsu = need(v, "ffn_up_shexp.weight", err),
                                          *wsd = need(v, "ffn_down_shexp.weight", err);
                    if (!wr || !wgi || !wsg || !wsu || !wsd) return false;
                    pt.mark(kPfRouter, cs);
                    if (!bf16_proj(m.gemm, wr, m.mixed_bf, m.logits, T, v.name("ffn_gate_inp.weight"), err, 0, m.mixed_bf_lo)) return false;
                    route(m.logits, m.ids, m.w, T, m.g->n_expert, m.cs);
                    route_dump_tap(l, p0, T, N, m.g->n_expert, K, m.mixed, m.logits, m.ids, m.w, m.cs);   // test build only
                    // RESEARCH HOOK (141-research, opt-in, never on by default): SLENDER_DBG_FEAT=<file> dumps, per MoE layer and chunk,
                    // the routed ids + weights (and for the layers in SLENDER_DBG_FEAT_LAYERS the router-input hidden state, bf16);
                    // SLENDER_DBG_ROUTE_OVERRIDE=<file> replaces the routing of the layers listed in that file with the file's ids + weights.
                    {
                        static const char* feat_path = std::getenv("SLENDER_DBG_FEAT");
                        static const char* ovr_path = std::getenv("SLENDER_DBG_ROUTE_OVERRIDE");
                        if (feat_path != nullptr || ovr_path != nullptr) {
                            static std::FILE* ff = feat_path ? std::fopen(feat_path, "wb") : nullptr;
                            static std::vector<bool> featl = [] {
                                std::vector<bool> r(64, false);
                                const char* e = std::getenv("SLENDER_DBG_FEAT_LAYERS");
                                std::string s = e ? e : "3,4,15,16,27,28,39,40";
                                size_t i = 0;
                                while (i < s.size()) { size_t j = s.find(',', i); if (j == std::string::npos) j = s.size(); int v = std::atoi(s.substr(i, j - i).c_str()); if (v >= 0 && v < 64) r[(size_t) v] = true; i = j + 1; }
                                return r;
                            }();
                            static int64_t posl[64] = {};
                            struct Ovr { std::vector<int32_t> ids; std::vector<float> w; };
                            static std::map<std::pair<int32_t, int32_t>, Ovr> ovr = [] {
                                std::map<std::pair<int32_t, int32_t>, Ovr> mp;
                                const char* p = std::getenv("SLENDER_DBG_ROUTE_OVERRIDE");
                                std::FILE* f = p ? std::fopen(p, "rb") : nullptr;
                                if (f == nullptr) return mp;
                                int32_t h[3];
                                while (std::fread(h, 4, 3, f) == 3) {
                                    Ovr o; o.ids.resize((size_t) h[2] * 10); o.w.resize((size_t) h[2] * 10);
                                    if (std::fread(o.ids.data(), 4, o.ids.size(), f) != o.ids.size()) break;
                                    if (std::fread(o.w.data(), 4, o.w.size(), f) != o.w.size()) break;
                                    mp[{h[0], h[1]}] = std::move(o);
                                }
                                std::fclose(f);
                                std::fprintf(stderr, "route override: %zu records\n", mp.size());
                                return mp;
                            }();
                            const int32_t pos = (int32_t) posl[l & 63];
                            posl[l & 63] += T;
                            cudaStreamSynchronize((cudaStream_t) m.cs);
                            if (ff != nullptr) {
                                std::vector<int32_t> hid((size_t) T * K); std::vector<float> hw((size_t) T * K);
                                cudaMemcpy(hid.data(), m.ids, hid.size() * 4, cudaMemcpyDeviceToHost);
                                cudaMemcpy(hw.data(), m.w, hw.size() * 4, cudaMemcpyDeviceToHost);
                                std::vector<uint16_t> ids16(hid.size()), w16(hw.size());
                                for (size_t i = 0; i < hid.size(); ++i) { ids16[i] = (uint16_t) hid[i]; const uint32_t b = *(const uint32_t*) &hw[i]; w16[i] = (b & 0x7fffffffu) > 0x7f800000u ? (uint16_t) ((b >> 16) | 64u) : (uint16_t) ((b + 0x8000u) >> 16); }
                                const int32_t hd[4] = {(int32_t) l, pos, (int32_t) T, featl[(size_t) (l & 63)] ? 1 : 0};
                                std::fwrite(hd, 4, 4, ff);
                                std::fwrite(ids16.data(), 2, ids16.size(), ff);
                                std::fwrite(w16.data(), 2, w16.size(), ff);   // bf16 weights
                                if (hd[3]) {
                                    std::vector<uint16_t> hx((size_t) T * N);
                                    cudaMemcpy(hx.data(), m.mixed_bf, hx.size() * 2, cudaMemcpyDeviceToHost);
                                    std::fwrite(hx.data(), 2, hx.size(), ff);
                                }
                            }
                            auto it = ovr.find({(int32_t) l, pos});
                            if (it != ovr.end() && (int64_t) it->second.ids.size() == T * K) {
                                cudaMemcpy(m.ids, it->second.ids.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice);
                                cudaMemcpy(m.w, it->second.w.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice);
                            }
                        }
                    }
                    // the shared expert and its scalar gate
                    // Run m.sg first while m.mixed_bf is still warm in L2 from gr_upmix + router (bit-exact reorder).
                    auto shared_expert = [&]() -> bool {
                        if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
                        bool sg_done = false;
#if !defined(__HIPCC__) && !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
                        if (pf_sg_dot() && !m.mixed_bf_lo && !m.f16_io && wgi->data && wgi->ne0 == N && wgi->ne1 <= 1)
                            sg_done = bf16_dot_rows(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, m.cs);
#endif
                        if (!sg_done) {
                            m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
                            if (m.mixed_bf_lo) m.gemm.bf16(m.mixed_bf_lo, (const uint16_t*) wgi->data, m.sg, T, 1, N, 0, 1.0f);
                        }
                        const core::WeightRef* sh_ws[2] = {wsg, wsu};
                        float* sh_ys[2] = {m.sgate, m.sup};
                        if (!native_proj_multi(m.gemm, sh_ws, sh_ys, 2, m.mixed_h, T, err)) return false;
                        swiglu_pair(m.sgate, m.sup, m.sh_h, T, m.cs);
                        m.gemm.invalidate_act_cache();
                        if (!native_proj(m.gemm, wsd, m.sh_h, m.shared, T, v.name("ffn_down_shexp.weight"), err)) return false;
                        return true;
                    };
                    // #136: SLENDER_PF_FUSED=1 - the Q2_0 pack's experts on the fused int8 kernels (moe_fused.hpp),
                    // grouped on the GPU: no host sync.  Only where every expert's place is known before the routing -
                    // the streamed walk, in which every non-resident expert of the layer comes through the ring in id
                    // order - and where the MMQ buffers exist: they hold the fused path's own (the per-token int8
                    // activations in Xq, the int8 H in H, the grouping tables in GU).  Chunks below stream_all_min()
                    // keep MMQ; without the variable nothing here runs.  A native pack's layer takes the native kernels
                    // (moe_fused_iq.hpp) where they cover its two formats, else MMQ (or the FP16 path: IQ1_M).
                    const slender::kernels::cpu::ExpertLayout& lay = slender::kernels::cpu::expert_layout();
                    // APR (prism.hadamard): folded gate/up take H (s * x), folded down H (s * h), on the FP16 and MMQ
                    // paths and on the multi-GPU prompt paths (the peer, the layer split's helper: MMQ); the fused
                    // kernels do not rotate (and have no trellis types), so a folded layer takes MMQ instead
                    const bool had_gu = lay.native && lay.fmt[(size_t) l].had_gu;
                    const bool had_d = lay.native && lay.fmt[(size_t) l].had_d;
                    const bool use_mmq = mmq_plan(m.device).any && mmq_plan(m.device).layer[(size_t) l];
                    // SLENDER_EXPERT_NIBBLE=1: a layer whose gate/up experts are 4-bit codes in their slots is gathered
                    // for MMQ as the GGUF blocks rebuilt from them (core::nibble::gather_gguf); every other expert path
                    // reads GGUF blocks in the slot, so it stops there instead (never a wrong answer)
#if SLENDER_EXPERT_NIBBLE_BUILT   // every guard of this switch is compiled out of the other builds
                    const core::nibble::LayerVram& nib_l = core::nibble::layer(l);
#endif
                    const int had_block = lay.native ? lay.fmt[(size_t) l].had_block : 0;
                    const float* had_sx = had_gu ? m.had_sx[(size_t) l] : nullptr;   // resolved in init
                    const float* had_sh = had_d ? m.had_sh[(size_t) l] : nullptr;
                    const int mmq_gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42;
                    const int mmq_dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
                    // --peer-device: MMQ only on legacy non-P2P PeerPrefill; with P2pPrefillPool (MG16), fused EXL3 &
                    // fused native GGUF stay enabled on GPU 0 and run in parallel on peer GPUs over PLX P2P.
                    const P2pLayerMode p2p_mode_l = p2p_layer_mode(l);
                    const bool p2p_all_res_l = (p2p_mode_l != P2pLayerMode::None) && m.p2p_pool->layer_all_gpu_resident(l);
                    const bool no_peer = !core::peer_portable() || p2p_pool_active;
                    const bool fused_only = mmq_plan(m.device).any && mmq_plan(m.device).fo[(size_t) l];
                    const bool fused_geom = (N == 2560 && FF == 640);
#if defined(SLENDER_HAVE_LORA)
                    const core::LoraLayer* const ll_moe = lora_ ? lora_->layer((int) l) : nullptr;
                    const bool moe_lora_l = (ll_moe != nullptr && ll_moe->has_moe());
                    const bool moe_lora_gu = (ll_moe != nullptr && (ll_moe->moe.gate != nullptr || ll_moe->moe.up != nullptr));
                    const bool moe_lora_down = (ll_moe != nullptr && ll_moe->moe.down != nullptr);
#else
                    const bool moe_lora_l = false;
                    const bool moe_lora_gu = false;
                    const bool moe_lora_down = false;
#endif
                    const bool allow_fused = (m.group_cap == 0);
                    const bool mixed_gu = lay.native && lay.fmt[(size_t) l].mixed_gu();
                    const bool imma2_on = layer_use_imma2(lay, l, (int) N, (int) FF, moe_lora_gu);
                    const bool can_ds_run = pf_direct_scatter_enabled() && !moe_lora_down && !m.pp && !p2p_pool_active &&
                                            std::getenv("SLENDER_DBG_NAN") == nullptr && m.row_w != nullptr;
                    const bool fused_nat = allow_fused && !mixed_gu && (!moe_lora_gu || imma2_on) && (use_mmq || fused_only) &&
                                           (stream_all || p2p_all_res_l) && no_peer && lay.native && !had_gu && !had_d &&
                                           fused_nat_geom(N, FF) && layer_fused_native_ok(lay, l, (int) N, (int) FF) &&
                                           m.Xq != nullptr && m.GU != nullptr && m.H != nullptr && (m.Dm != nullptr || can_ds_run) &&
                                           m.xq_bytes >= fused_nat_act_bytes_for(imma2_on, T, N) &&
                                           m.gu_bytes >= fused::group_bytes(T * K, (int) m.g->n_expert) &&
                                           m.h_bytes >= fused_nat_act_bytes_for(imma2_on, T * K, FF);
#if defined(SLENDER_ENABLE_CUDA) && !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
                    const bool nvfp4_tc_l = allow_fused && !mixed_gu && !lay.has_cold(l) && !moe_lora_l && stream_all && no_peer && lay.native && !had_gu && !had_d &&
                                            nvfp4_tc::available() && nvfp4_tc::supported((int) N, (int) FF, mmq_gt, mmq_dt) &&
                                            m.Xq != nullptr && m.GU != nullptr && m.H != nullptr && m.Dm != nullptr &&
                                            m.xq_bytes >= nvfp4_tc::act_bytes((int) T, (int) N) &&
                                            m.gu_bytes >= nvfp4_tc::plan_bytes((int) m.g->n_expert) &&
                                            m.h_bytes >= nvfp4_tc::batch_work_bytes((int) (T * K), (int) FF, (std::min)((int) m.g->n_expert, nvfp4_tc::kMaxBatchExperts));
#else
                    const bool nvfp4_tc_l = false;
#endif
                    const bool exl3_fused_l = allow_fused && !moe_lora_gu && (stream_all || p2p_all_res_l) && !m.pp && lay.native &&
                                              !had_gu && !had_d && layer_all_exl3(lay, l) &&
                                              slender::kernels::exl3_prefill_fused_enabled(N, FF) &&
                                              m.mixed_h != nullptr && m.GU != nullptr && m.Hh != nullptr && (m.Dm != nullptr || can_ds_run) &&
                                              m.gu_bytes >= slender::kernels::exl3_prefill_group_bytes(T * K, (int) m.g->n_expert);
                    const bool fused_l = allow_fused && (((!moe_lora_gu && use_mmq && stream_all && no_peer && !lay.native && fused_geom && fused::enabled()) || fused_nat || nvfp4_tc_l) || exl3_fused_l);
                    // Only the router needs to finish before readback. Queue the shared expert afterwards on the
                    // host-grouped path (both staged and stream_all) so it overlaps CPU grouping and streaming DMA
                    // (shared_expert only reads constant mixed_h/mixed_bf and writes dedicated sgate/sup/sh_h/shared/sg
                    // on m.cs; fused_l has no host sync and runs shared_expert immediately).
                    const bool defer_shared = !fused_l && stream_ahead_enabled();
                    if (!defer_shared && !shared_expert()) return false;
                    if (m.group_cap > 0 && (fused_l || !use_mmq)) {   // GU / H / Hq are one group's size
                        err = "prefill: SLENDER_PF_GROUP_SCRATCH needs MMQ on every layer (a layer took the fused or FP16 path)";
                        return false;
                    }
                    // #583 / #954: the fused layout's GU/H/Xq hold the grouping tables and the int8 rows, sized for
                    // stream_all_min() - 1 tokens of MMQ's rows, so a layer that takes MMQ or the FP16 path at the FULL
                    // chunk would write T*K rows into a (stream_all_min() - 1)*K-row buffer: an illegal access, or a kernel
                    // that never returns (the first ck() to see it is `prefill mmq: iota`, one prompt later).  fused_layout()
                    // and fused_ring() keep the shrink and this decision in step; this is the backstop for anything that
                    // drifts: a clear error, never a hang.
                    // SLENDER_DBG_FORCE_SLOW_LAYER=1 (a test of the backstop): layer 0 counts as one the fused path does not take
                    static const bool force_slow = [] { const char* e = std::getenv("SLENDER_DBG_FORCE_SLOW_LAYER"); return e && e[0] == '1'; }();
                    if ((!fused_l || (force_slow && l == 0)) && m.fused_bufs && T >= stream_all_min() &&
                        !(all_exl3_fused(m.device) && !stream_all)) {
                        err = "prefill: the fused layout's MoE buffers are too small for layer " + std::to_string(l) +
                              "'s expert path at a chunk of " + std::to_string(T) + " tokens";
                        return false;
                    }
                    size_t n_order = 0;                   // the routed experts (the debug report; unknown when fused)
                    bool peer_now = false;                // multi-GPU: the peer computed rows of this layer (MMQ path only)
                    bool p2p_layer_active = false;        // multi-GPU (MG16): P2pPrefillPool dispatched peer experts on this layer
                    bool fz_staged_l = false;             // P4-SMALL: staged chunk ran on fused int8 kernels (GU/H hold tables & int8 rows)
                    bool direct_scattered = false;        // F01: Down-GEMM epilogue scattered directly into m.bo (skip moe_combine)
                    bool cpu_x_async = false;             // async D2H of mixed -> cpu_x on m.cpu_x_stream
                    // set_cpu_pool: this layer's CPU experts (rows [T * K - rows_cpu, T * K) of Dm), computed on a thread
                    // that reads on_cpu: declared first, so the future (which waits for the thread) goes first
                    std::vector<char> on_cpu;
                    std::vector<const uint8_t*> cpu_blob;   // the CPU experts' blobs, taken on this thread (the source is not thread-safe)
                    double cpu_ms = 0;                    // the thread's time (the measured share)
                    std::future<bool> cpu_fut;
                    int64_t rows_cpu = 0, n_cpu = 0, n_stream = 0;
                    bool cpu_arm = true;                  // auto: this layer may share (false: the arm without)
                    int cpu_set = -1;                     // auto: the wall events' set, -1 when not measured
                    bool cpu_cold = false;                // auto: one-time costs in the window (no reading)
#if SLENDER_EXPERT_NIBBLE_BUILT
                    if (fused_l && nib_l.on) core::nibble::fatal(l, "the prompt path's fused experts", "they read GGUF blocks");
#endif
                    if (fused_l) {
                        if (static bool said = false; !said) {
                            said = true;
                            std::fprintf(stderr, "slenderengine: prompt experts on the %s\n",
                                         exl3_fused_l ? "EXL3 Tensor-Core fused grouped kernel (SLENDER_EXL3_FUSED_PF=1)"
                                         : nvfp4_tc_l ? "NVFP4 Tensor Core grouped kernel (SLENDER_PF_NVFP4_TC=1)"
                                         : (fused_nat && imma2_on) ? "16-bit-exact 2-pass INT8 IMMA fused kernels (SLENDER_PF_IMMA_2PASS=1)"
                                                      : "fused int8 kernels (SLENDER_PF_FUSED=1, #136)");
                        }
                        pt.mark(kPfGather, cs);
                        // the layer's input to int8 once per token; the rows of each expert from the router's ids
                        if (exl3_fused_l) {
                            slender::kernels::exl3_prefill_group(m.ids, T * K, (int) K, (int) m.g->n_expert,
                                                                m.GU, m.slot_dev, m.src_dev, m.cs);
                        } else
#if defined(SLENDER_ENABLE_CUDA) && !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
                        if (nvfp4_tc_l) {
                            nvfp4_tc::prepare_act(m.mixed, (int) T, (int) N, m.Xq, m.cs);
                            nvfp4_tc::plan_from_ids(m.ids, (int) T, (int) K, (int) m.g->n_expert, m.GU, m.slot_dev, m.src_dev, m.cs);
                        } else
#endif
                        {
                            if (fused_nat) fused_nat_quantize_act(imma2_on, m.mixed, T, N, m.Xq, m.cs);
                            else fused::quantize_act(m.mixed, T, N, m.Xq, m.cs);
                            fused::group(m.ids, T * K, (int) K, (int) m.g->n_expert, m.GU, m.slot_dev, m.src_dev, m.cs);
                        }
                        // MG16: launch parallel P2P peer expert execution right after activations + ids are ready,
                        // overlapping peer compute & strict-FP32 tree reduction with GPU 0's local experts below.
                        if (p2p_mode_l != P2pLayerMode::None && (exl3_fused_l || fused_nat)) {
                            const void* p2p_act = exl3_fused_l ? static_cast<const void*>(m.mixed_h) : m.Xq;
                            if (!m.p2p_pool->launch_layer(l, p2p_mode_l, T, p2p_act, m.ids, m.w, m.cs, err)) return false;
                            p2p_layer_active = true;
                        }
                        const bool ds_fused_l = can_ds_run && (exl3_fused_l || fused_nat) && !nvfp4_tc_l && !p2p_layer_active;
                        if (ds_fused_l) {
                            moe_shared_init(m.shared, m.sg, m.bo, T, m.cs);
                            fused::scatter_row_weights(m.slot_dev, m.w, m.row_w, T * K, m.cs);
                            direct_scattered = true;
                        }
                        // launches over the experts in id order, each at most kMaxBatch experts (SLENDER_PF_BATCH: below)
                        // of which at most a third of the ring streamed: the next batch's blobs arrive while one computes.
                        // An expert the routing did not pick has no tiles; its ring slot is given back with its batch.
                        const size_t per = (size_t) std::max(1, m.ring / 3);
                        size_t k = stream_all ? seq_start[(size_t) l] : 0;
                        const size_t kend = stream_all ? seq_start[(size_t) l + 1] : 0;
                        // SLENDER_PF_BATCH=N (opt-in): experts per launch (the same rows, so the same bits; a launch is one
                        // persistent grid, so fewer launches leave fewer grid tails) - at most kMaxBatch, or up to
                        // kBatchRoom in a WideBatch on the native NT = 256 kernels (SLENDER_PF_FUSED_NT=256 or _F16=1) or
                        // the warp-specialized kernel (SLENDER_PF_FUSED_WS=1)
                        static const int pf_batch = [] {
                            const char* v = std::getenv("SLENDER_PF_BATCH");
                            const int n = v ? std::atoi(v) : 0;
                            return n > 0 ? std::min(n, fused::kBatchRoom) : fused::kMaxBatch;
                        }();
                        const bool wide = fused_nat && pf_batch > fused::kMaxBatch && (imma2_on || fused::native_wide());
                        const int per_launch = wide ? pf_batch : std::min(pf_batch, fused::kMaxBatch);
                        for (int32_t e = 0; e < m.g->n_expert;) {
                            fused::Batch b;
                            std::optional<fused::WideBatch> wb;   // wide: the launch's pointers (b keeps e0 / e1)
                            if (wide) wb.emplace();
                            const uint8_t** blob = wb ? wb->blob : b.blob;
                            b.e0 = e;
                            const size_t k0 = k;
                            bool any_local = false;
                            for (; e < m.g->n_expert && e - b.e0 < per_launch; ++e) {
                                if (p2p_layer_active && m.p2p_pool->has_peer_expert(l, e)) {
                                    blob[e - b.e0] = nullptr;   // MG16: computed in parallel on peer GPU
                                    continue;
                                }
                                if (k < kend && seq[k].e == e) {
                                    if (k - k0 == per) break;
                                    blob[e - b.e0] = m.stage_dev[k % (size_t) m.ring];
                                    any_local = true;
                                    ++k;
                                } else {                  // not streamed: resident (the walk streams all others)
                                    blob[e - b.e0] = m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]);
                                    any_local = true;
                                    // counted whether routed or not (the routing stays on the GPU): at a streamed
                                    // chunk's size (>= 1024 tokens x 10 of 512) nearly every expert is routed
                                    ++stats_.experts_resident;
                                }
                            }
                            b.e1 = e;
                            if (k > k0) {
                                // one copy stream, in order: the batch's last blob covers the others
                                pt.mark(kPfWaitCopy, cs);
                                wait_issued(k - 1);
                                wait_copied(k - 1, (k - 1) % (size_t) m.ring);
                            }
                            pt.mark(kPfGemmGU, cs);
                            if (!any_local) {
                                // All experts in [b.e0, b.e1) are owned by P2P peers; nothing for GPU 0 to compute.
                            } else if (exl3_fused_l) {
                                slender::kernels::Exl3PrefillBatch eb;
                                eb.e0 = b.e0;
                                eb.e1 = b.e1;
                                eb.keep_unrotated_h = moe_lora_down;
                                if (ds_fused_l) {
                                    eb.scatter_acc = m.bo;
                                    eb.scatter_tok = m.src_dev;
                                    eb.scatter_w = m.row_w;
                                }
                                const int eb_n = b.e1 - b.e0;
                                std::memcpy(eb.blob, blob, (size_t) eb_n * sizeof(const uint8_t*));
                                slender::kernels::exl3_prefill_experts(
                                    eb, (int) m.g->n_expert, T * K, N, FF, 0,
                                    m.GU, m.mixed_h, m.src_dev, m.Hh, m.Dm, m.cs);
                            } else
#if defined(SLENDER_ENABLE_CUDA) && !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
                            if (nvfp4_tc_l) {
                                nvfp4_tc::ExpertBatch nb;
                                nb.e0 = b.e0; nb.e1 = b.e1;
                                const int nb_n = std::min<int>(b.e1 - b.e0, nvfp4_tc::kMaxBatchExperts);
                                std::memcpy(nb.blob, blob, (size_t) nb_n * sizeof(const uint8_t*));
                                const auto& f = lay.fmt[(size_t) l];
                                nvfp4_tc::run_batch_dm(nb, (int) m.g->n_expert, (int) T, (int) K, (int) N, (int) FF,
                                                       f.up_off, f.down_off, m.GU, m.Xq, m.src_dev, m.H, m.h_bytes, m.Dm, m.cs);
                            } else
#endif
                            if (fused_nat) {
#if defined(SLENDER_HAVE_LORA)
                                core::MoePrefillLora moe_lora_desc{};
                                const void* moe_lora_ptr = nullptr;
                                if (imma2_on && moe_lora_gu) {
                                    moe_lora_desc.gate = ll_moe->moe.gate;
                                    moe_lora_desc.up = ll_moe->moe.up;
                                    moe_lora_desc.down = ll_moe->moe.down;
                                    moe_lora_desc.expert_ids = nullptr;
                                    moe_lora_ptr = &moe_lora_desc;
                                }
#else
                                const void* moe_lora_ptr = nullptr;
#endif
                                if (lay.has_cold(l)) {
                                    const int nt = lay.num_tiers(l);
                                    for (int ti = 0; ti < nt; ++ti) {
                                        const auto& tf = lay.tier_format(l, ti);
                                        const fused::NativeGeom ng{tf.gu_type, tf.d_type, tf.gu_row, tf.d_row, tf.up_off, tf.down_off, (int) N, (int) FF};
                                        bool any_t = false;
                                        if (wb) {
                                            fused::WideBatch wbt;
                                            wbt.e0 = b.e0;
                                            wbt.e1 = b.e1;
                                            if (ds_fused_l) {
                                                wbt.scatter_acc = m.bo;
                                                wbt.scatter_tok = m.src_dev;
                                                wbt.scatter_w = m.row_w;
                                            }
                                            for (int ee = b.e0; ee < b.e1; ++ee) {
                                                const bool match = (int) lay.expert_tier(l, ee) == ti;
                                                wbt.blob[ee - b.e0] = match ? blob[ee - b.e0] : nullptr;
                                                any_t = any_t || match;
                                            }
                                            if (any_t) {
                                                if (imma2_on)
                                                    imma2::experts_native(wbt, ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev,
                                                                          m.H, m.Dm, m.cs, moe_lora_ptr);
                                                else
                                                    fused::experts_native(wbt, ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev,
                                                                          m.H, m.Dm, m.cs);
                                            }
                                        } else {
                                            fused::Batch bt;
                                            bt.e0 = b.e0;
                                            bt.e1 = b.e1;
                                            if (ds_fused_l) {
                                                bt.scatter_acc = m.bo;
                                                bt.scatter_tok = m.src_dev;
                                                bt.scatter_w = m.row_w;
                                            }
                                            for (int ee = b.e0; ee < b.e1; ++ee) {
                                                const bool match = (int) lay.expert_tier(l, ee) == ti;
                                                bt.blob[ee - b.e0] = match ? blob[ee - b.e0] : nullptr;
                                                any_t = any_t || match;
                                            }
                                            if (any_t) {
                                                if (imma2_on)
                                                    imma2::experts_native(bt, ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H,
                                                                          m.Dm, m.cs, moe_lora_ptr);
                                                else
                                                    fused::experts_native(bt, ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H,
                                                                          m.Dm, m.cs);
                                            }
                                        }
                                    }
                                } else {
                                    const auto& f = lay.fmt[(size_t) l];
                                    const fused::NativeGeom ng{f.gu_type, f.d_type, f.gu_row, f.d_row, f.up_off, f.down_off, (int) N, (int) FF};
                                    if (wb) {
                                        wb->e0 = b.e0;
                                        wb->e1 = b.e1;
                                        if (ds_fused_l) {
                                            wb->scatter_acc = m.bo;
                                            wb->scatter_tok = m.src_dev;
                                            wb->scatter_w = m.row_w;
                                        }
                                        if (imma2_on)
                                            imma2::experts_native(*wb, ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev,
                                                                  m.H, m.Dm, m.cs, moe_lora_ptr);
                                        else
                                            fused::experts_native(*wb, ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev,
                                                                  m.H, m.Dm, m.cs);
                                    } else {
                                        if (ds_fused_l) {
                                            b.scatter_acc = m.bo;
                                            b.scatter_tok = m.src_dev;
                                            b.scatter_w = m.row_w;
                                        }
                                        if (imma2_on)
                                            imma2::experts_native(b, ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H,
                                                                  m.Dm, m.cs, moe_lora_ptr);
                                        else
                                            fused::experts_native(b, ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H,
                                                                  m.Dm, m.cs);
                                    }
                                }
                            } else {
                                fused::experts(b, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                            }
                            if (k > k0) {
                                const int rel = (int) ((k - 1) % (size_t) m.ring);
                                cudaEventRecord(m.used[rel], m.cs);
                                for (size_t kk = k0; kk < k; ++kk) m.used_of[kk % (size_t) m.ring] = rel;
                                consumed = k;
                                give_back(consumed);
                            }
                        }
#if defined(SLENDER_HAVE_LORA)
                        if (moe_lora_down) {
                            if (exl3_fused_l) {
                                slender::kernels::lora_moe_prefill_add(
                                    m.Hh, true, nullptr, reinterpret_cast<const int32_t*>(m.GU) + m.g->n_expert,
                                    (int) m.g->n_expert, *ll_moe->moe.down, m.Dm, (int) FF, (int) N, m.cs,
                                    nullptr, 1, 0, 0);
                            } else if (!nvfp4_tc_l) {
                                if (fused_nat && imma2_on) {
                                    slender::kernels::lora_moe_prefill_add_imma2(
                                        m.H, true, nullptr, reinterpret_cast<const int32_t*>(m.GU) + m.g->n_expert,
                                        (int) m.g->n_expert, *ll_moe->moe.down, m.Dm, (int) FF, (int) N, m.cs,
                                        nullptr, 1, 0, 0);
                                } else {
                                    const auto hk = (fused::act_bytes(1, 64) == 64u * sizeof(uint16_t))
                                                        ? slender::kernels::LoraXKind::F16
                                                        : slender::kernels::LoraXKind::FusedI8_80B;
                                    slender::kernels::lora_moe_prefill_add_kind(
                                        m.H, hk, nullptr, reinterpret_cast<const int32_t*>(m.GU) + m.g->n_expert,
                                        (int) m.g->n_expert, *ll_moe->moe.down, m.Dm, (int) FF, (int) N, m.cs,
                                        nullptr, 1, 0, 0);
                                }
                            }
                        }
#endif
                    } else {
                        // group the (token, k) pairs by expert on the host
                        pt.mark(kPfHostGroup, cs);
                        // (the sync below also orders this layer's writes of slot/src/bounds after the previous
                        // layer's kernels that read them)
                        const bool grp_mapped = m.grp_host != nullptr;
                        int32_t* ids_h = grp_mapped ? m.grp_host : m.ids_host.data();
                        int32_t* slot_h = grp_mapped ? m.grp_host + m.grp_tk : m.slot_host.data();
                        int32_t* src_h = grp_mapped ? m.grp_host + 2 * m.grp_tk : m.src_host.data();
                        if (grp_mapped) copy_i32(m.grp_dev, m.ids, T * K, m.cs);
                        else if (m.up_ring.d2h_sync(m.ids_host.data(), m.ids, (size_t) T * K * 4, m.cs) != cudaSuccess) {
                            err = "prefill: the routed ids' download failed";   // #1996
                            return false;
                        }
#if defined(SLENDER_USE_HIP)
                        // Pillar A02: EXL3 layers on HIP (all tiers use identical FP32 activations & Mode-9 AVX2)
                        // are eligible for 100%-lossless FP32 CPU prefill sharing alongside UD/GGUF packs.
                        const bool cpu_layer_ok = (!lay.mixed_experts && !lay.is_exl3_layer(l)) || layer_all_exl3(lay, l);
#else
                        const bool cpu_layer_ok = !lay.mixed_experts && !lay.is_exl3_layer(l);
#endif
                        bool cpu_maybe = pool_hold.held && !stream_all && m.src != nullptr && !m.cpu_dead && m.Dm != nullptr &&
                                         lay.native && cpu_layer_ok && !m.pp && !p2p_pool_active && !lay.fmt.empty() && !moe_lora_l;
                        // The share's two pinned buffers are small (~50 MB) but are had mid-request, when the host may have
                        // nothing left (0.1.41 report: tight RAM, chats failing).  A buffer that cannot be had ends the share
                        // for this engine - the GPU takes every expert, as with SLENDER_PREFILL_CPU_SHARE=0 - instead of
                        // failing the request.
                        auto cpu_share_off = [&](const char* what) {
                            m.cpu_dead = true;
                            cpu_maybe = false;
                            std::fprintf(stderr, "prefill: the CPU share is off for this run: the host could not give %s "
                                                 "(RAM is short); the GPU streams every expert\n", what);
                        };
                        // auto shares only while the layers that share cost less per non-resident expert than their
                        // neighbours that do not.  #1282 (RX 7900 GRE + 5700X3D): every share lost, auto's 0.47 by
                        // 4.5%, the host's issue time per streamed expert rising 107 -> 200 us with the CPU busy -
                        // a cost g / (c + g) cannot see, as both sides are measured with the share on.  The first
                        // eligible layers alternate, without first, until CPU_MIN_RATIOS ratios are in; then the
                        // cheaper arm, and every CPU_PROBE-th layer the other one (a prime: the probes move across
                        // the layers from one chunk to the next), so both stay measured.
                        if (cpu_maybe && cpu_share_env() < 0.0) {
                            constexpr int64_t CPU_PROBE = 29;
                            constexpr int CPU_MIN_RATIOS = 3;
                            const int64_t i = m.cpu_layers++;
                            cpu_arm = m.cpu_nratio < CPU_MIN_RATIOS ? (i & 1) != 0 : (i % CPU_PROBE == 0) != m.cpu_gate;
                            if (m.cpu_first_l < 0) m.cpu_first_l = l;
                            cpu_cold = l == m.cpu_first_l;
                            if (m.cpu_wall[0] == nullptr)
                                for (cudaEvent_t& e : m.cpu_wall) cudaEventCreate(&e);
                            cpu_set = (int) (i & 1);
                            cudaEventRecord(m.cpu_wall[2 * cpu_set], m.cs);
                        }
                        if (cpu_maybe && cpu_arm) {
                            const size_t want = (size_t) T * N;
                            if (m.cpu_x_n < want) {
                                cpu_cold = true;
                                if (m.cpu_x) cudaFreeHost(m.cpu_x);
                                m.cpu_x = nullptr;
                                m.cpu_x_n = 0;
                                if (cudaHostAlloc((void**) &m.cpu_x, want * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                                    (void) cudaGetLastError();
                                    m.cpu_x = nullptr;
                                    cpu_share_off("the activation buffer");
                                } else {
                                    m.cpu_x_n = want;
                                }
                            }
                            if (cpu_maybe) {
                                if (m.cpu_x_stream != nullptr && m.cpu_x_ready != nullptr && m.cpu_x_done != nullptr) {
                                    cudaEventRecord(m.cpu_x_ready, m.cs);
                                    cudaStreamWaitEvent(m.cpu_x_stream, m.cpu_x_ready, 0);
                                    cudaMemcpyAsync(m.cpu_x, m.mixed, want * sizeof(float), cudaMemcpyDeviceToHost, m.cpu_x_stream);
                                    cudaEventRecord(m.cpu_x_done, m.cpu_x_stream);
                                    cpu_x_async = true;
                                } else {
                                    cudaMemcpyAsync(m.cpu_x, m.mixed, want * sizeof(float), cudaMemcpyDeviceToHost, m.cs);
                                }
                            }
                        }
                        // #579: a stall here is the GPU (this layer's attention and router, or the previous layer's
                        // work), not the host: the watchdog's report says so (only its text changes)
                        core::progress_at("reading the prompt (batched): waiting for the GPU (attention, router) at layer",
                                          l, p0);
                        cudaStreamSynchronize(m.cs);
                        core::progress_at("reading the prompt (batched): layer", l, p0);
                        if (on_routes) on_routes(l, ids_h, T * K);   // 149-prefetch: the RAM policy's prompt seed
                        if (cpu_maybe) {   // the rows buffer, once, at its largest (an expert takes at most cpu_share_nt() tokens' rows)
                            const int64_t nt_cap = (std::max)((int64_t) cpu_share_nt(), (int64_t) slender::kernels::cpu::MAXT);
                            const size_t cap = (size_t) (std::min)((std::min)(T * K, nt_cap * m.g->n_expert), kShareRowsMax) * (size_t) N;
                            if (m.cpu_rows_n < cap) {
                                if (m.cpu_rows) cudaFreeHost(m.cpu_rows);
                                m.cpu_rows = nullptr;
                                m.cpu_rows_n = 0;
                                if (cudaHostAlloc((void**) &m.cpu_rows, cap * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                                    (void) cudaGetLastError();
                                    m.cpu_rows = nullptr;
                                    cpu_share_off("the rows buffer");
                                } else {
                                    m.cpu_rows_n = cap;
                                }
                            }
                        }
                        if (m.cpu_pend) {   // the measured share: the last CPU-sharing layer's GPU time is final now
                            m.cpu_pend = false;
                            float g_ms = 0;
                            if (cudaEventElapsedTime(&g_ms, m.cpu_ev[0], m.cpu_ev[1]) == cudaSuccess) {
                                constexpr double a = 0.25;
                                const double c = m.pend_cpu_ms / (double) m.pend_n_cpu, g = g_ms / (double) m.pend_n_gpu;
                                m.cpu_c_ms = m.cpu_c_ms > 0 ? m.cpu_c_ms + a * (c - m.cpu_c_ms) : c;
                                m.cpu_g_ms = m.cpu_g_ms > 0 ? m.cpu_g_ms + a * (g - m.cpu_g_ms) : g;
                                m.cpu_share_now = std::clamp(m.cpu_g_ms / (m.cpu_c_ms + m.cpu_g_ms), 0.05, 0.9);
                            }
                        }
                        if (m.pend_wall) {   // the last eligible layer's wall, and its ratio to the one before it
                            float w_ms = 0;
                            if (cudaEventElapsedTime(&w_ms, m.cpu_wall[2 * m.pend_set], m.cpu_wall[2 * m.pend_set + 1]) == cudaSuccess) {
                                const double w = w_ms / (double) m.pend_wall_n;
                                if (m.last_arm != 0 && m.last_arm != m.pend_wall && m.pend_l > m.last_l) {   // same chunk
                                    std::rotate(m.cpu_ratio, m.cpu_ratio + 1, m.cpu_ratio + Impl::CPU_RATIOS);
                                    m.cpu_ratio[Impl::CPU_RATIOS - 1] = m.pend_wall == 2 ? w / m.last_w : m.last_w / w;
                                    m.cpu_nratio = std::min(m.cpu_nratio + 1, Impl::CPU_RATIOS);
                                    double v[Impl::CPU_RATIOS];
                                    std::copy(m.cpu_ratio + Impl::CPU_RATIOS - m.cpu_nratio, m.cpu_ratio + Impl::CPU_RATIOS, v);
                                    std::nth_element(v, v + m.cpu_nratio / 2, v + m.cpu_nratio);   // even: the upper one
                                    m.cpu_gate = v[m.cpu_nratio / 2] < 1.0;
                                }
                                // debug: SLENDER_DBG_CPU_GATE=1 prints each reading and what the next layers do
                                if (static const bool dbg = std::getenv("SLENDER_DBG_CPU_GATE") != nullptr; dbg)
                                    std::fprintf(stderr, "cpu gate: layer %d %s, %lld non-resident, %.2f ms (%.4f a expert) -> %s\n",
                                                 m.pend_l, m.pend_wall == 2 ? "shared" : "not shared", (long long) m.pend_wall_n,
                                                 w_ms, w, m.cpu_gate ? "share" : "do not share");
                                m.last_arm = m.pend_wall;
                                m.last_l = m.pend_l;
                                m.last_w = w;
                            }
                            m.pend_wall = 0;
                        }
                        pt.fold();
                        if (pe.on) {   // the peer's marks so far are done: the primary waited for its last rows
                            int pd = 0; cudaGetDevice(&pd); cudaSetDevice(pe.dev); cudaStreamSynchronize(m.pp->s); pe.fold(); cudaSetDevice(pd);
                        }
                        if (defer_shared) {
                            pt.mark(kPfRouter, cs);   // keep the existing router+shared timing attribution
                            if (!shared_expert()) return false;
                            pt.mark(kPfHostGroup, cs);
                        }
                        std::fill(m.cnt.begin(), m.cnt.end(), 0);
                        for (int64_t i = 0; i < T * K; ++i) {
                            const int32_t e = ids_h[(size_t) i];
                            if (e < 0 || e >= m.g->n_expert) { err = "prefill: routed id out of range"; return false; }
                            ++m.cnt[(size_t) e];
                        }
                        if (const size_t base = (size_t) l * (size_t) m.g->n_expert;
                            base + (size_t) m.g->n_expert <= last_prompt_counts_.size()) {
                            for (int32_t e = 0; e < m.g->n_expert; ++e)
                                last_prompt_counts_[base + (size_t) e] += (uint32_t) m.cnt[(size_t) e];
                        }
                        // SLENDER_PREFILL_ROUTED_STREAM: this layer's routing to the issuer (it drops the unrouted entries
                        // it has not issued yet; the walk below gives every unrouted entry back without reading it)
                        if (rs_on) rs_gate.publish(l, m.cnt.data());
                        if (cpu_maybe) {
                            std::vector<std::pair<int32_t, int32_t>> cand;   // (tokens, expert)
                            int64_t nstream = 0;
                            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                const int32_t c = m.cnt[(size_t) e];
                                if (c == 0 || (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0))
                                    continue;
                                ++nstream;
                                // a blob the CPU reads from RAM: page-locked, or any other that is not assembled into a
                                // short-lived buffer (the arena's unpinned part, the mapped experts.bin's pages)
                                if (c <= cpu_share_nt() && (m.src->pinned(l, e) || !m.src->transient(l, e)))
                                    cand.emplace_back(c, e);
                            }
                            std::sort(cand.begin(), cand.end());
                            const double share = cpu_share_env() >= 0.0 ? cpu_share_env() : cpu_arm ? m.cpu_share_now : 0.0;
                            const size_t take = (std::min)(cand.size(), (size_t) std::llround(share * (double) nstream));
                            n_stream = nstream;
                            // The CPU thread touches no ExpertSource (its blob() counts reads without a lock, and its
                            // calls race with this thread's own blob_stable()/pinned() ones): the pointers are taken
                            // here, and an expert without a stable blob stays on the GPU.
                            for (size_t i = 0; i < cand.size() && n_cpu < (int64_t) take; ++i) {
                                const int32_t e = cand[i].second;
                                if (rows_cpu + cand[i].first > kShareRowsMax) break;
                                const uint8_t* b = m.src->blob_stable(l, e);
                                if (b == nullptr) continue;
                                if (on_cpu.empty()) {
                                    on_cpu.assign((size_t) m.g->n_expert, 0);
                                    cpu_blob.assign((size_t) m.g->n_expert, nullptr);
                                }
                                on_cpu[(size_t) e] = 1;
                                cpu_blob[(size_t) e] = b;
                                rows_cpu += cand[i].first;
                                ++n_cpu;
                            }
                        }
                        // multi-GPU: the rows of the experts the peer computes go last, as one block [rows_local, T*K)
                        const bool pre_mmq = mmq_plan(m.device).any && mmq_plan(m.device).layer[(size_t) l];
                        const bool p2p_staged_gguf_ok =
                            (p2p_mode_l == P2pLayerMode::GgufFusedNative) && !stream_all && !moe_lora_l && !m.pp &&
                            slender::prefill::staged_entry_layer(use_mmq, fused_only, staged_fo_on()) &&
                            !lay.fmt[(size_t) l].tail_off && ws::mode() == 0 &&
                            staged_group_gather() && staged_group_entry_on() &&
                            MMQ_GROUP <= mmq::kGatherGroupMax && MMQ_GROUP <= fused::kMaxBatch &&
#if SLENDER_EXPERT_NIBBLE_BUILT
                            !nib_l.on &&
#endif
                            !(use_mmq && pf_wmma_on(m.device) && wmma_layer_fits(mmq_gt, mmq_dt, N, FF, lay.fmt[(size_t) l].tail_off));
                        const bool p2p_staged_exl3_ok =
                            (p2p_mode_l == P2pLayerMode::Exl3Fused) && !stream_all && !moe_lora_l && !m.pp &&
                            m.g->n_expert <= 1024 &&
                            m.gu_bytes >= (((slender::kernels::exl3_prefill_group_bytes(T * K, (int) m.g->n_expert) + 255u) & ~size_t(255u)) +
                                           (((size_t) m.g->n_expert + 1u) * sizeof(int32_t) + 255u));
                        const bool p2p_staged_l = p2p_staged_gguf_ok || p2p_staged_exl3_ok;
                        std::vector<char> on_peer;
                        int64_t rows_local = T * K, rows_peer = 0;
                        if (p2p_staged_l) {
                            on_peer.assign((size_t) m.g->n_expert, 0);
                            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                const int32_t c = m.cnt[(size_t) e];
                                if (c > 0 && m.p2p_pool->has_peer_expert(l, e)) {
                                    on_peer[(size_t) e] = 1;
                                    rows_peer += c;
                                }
                            }
                            rows_local = T * K - rows_peer;
                        } else if (m.pp && pre_mmq && !moe_lora_l) {
                            on_peer.assign((size_t) m.g->n_expert, 0);
                            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                const int32_t c = m.cnt[(size_t) e];
                                if (c > 0 && !m.pp->ps_flag.empty() && m.pp->ps_flag[(size_t) l * m.g->n_expert + e]) {   // peer-streamed
                                    on_peer[(size_t) e] = 2;
                                    rows_peer += c;
                                    continue;
                                }
                                if (c == 0 || (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) ||
                                    !m.pp->peer || !m.pp->peer->has(l, e))
                                    continue;
                                if (rows_peer + c > m.pp->cap_rows) { ++m.pp->over_cap; continue; }
                                on_peer[(size_t) e] = 1;
                                rows_peer += c;
                            }
                            rows_local = T * K - rows_peer;
                        }
                        {
                            int32_t r = 0;
                            for (int32_t e = 0; e < m.g->n_expert; ++e)
                                if ((on_peer.empty() || !on_peer[(size_t) e]) && (on_cpu.empty() || !on_cpu[(size_t) e])) {
                                    m.off[(size_t) e] = r;
                                    r += m.cnt[(size_t) e];
                                }
                            // the peer's rows in order_peer's order (peer-held, then peer-streamed): its groups need them contiguous
                            for (int kind = 1; kind <= 2 && !on_peer.empty(); ++kind)
                                for (int32_t e = 0; e < m.g->n_expert; ++e)
                                    if (on_peer[(size_t) e] == kind) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
                            for (int32_t e = 0; e < m.g->n_expert && !on_cpu.empty(); ++e)   // the CPU's block, last
                                if (on_cpu[(size_t) e]) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
                            m.off[(size_t) m.g->n_expert] = r;
                            rows_local -= rows_cpu;
                        }
                        std::vector<int32_t> fill(m.off.begin(), m.off.end() - 1);
                        for (int64_t i = 0; i < T * K; ++i) {
                            const int32_t e = ids_h[(size_t) i];
                            const int32_t p = fill[(size_t) e]++;
                            slot_h[(size_t) i] = p;
                            src_h[(size_t) p] = (int32_t) (i / K);
                        }
                        // the experts, in id order: resident ones from VRAM, the others through the staging ring
                        std::vector<int32_t> order, order_peer;
                        for (int32_t e = 0; e < m.g->n_expert; ++e)
                            if (m.cnt[(size_t) e] > 0 && (on_peer.empty() || on_peer[(size_t) e] != 2) &&
                                (on_cpu.empty() || !on_cpu[(size_t) e]))
                                (!on_peer.empty() && on_peer[(size_t) e] ? order_peer : order).push_back(e);
                        for (int32_t e = 0; e < m.g->n_expert && !on_peer.empty(); ++e)   // the peer-streamed ones last:
                            if (on_peer[(size_t) e] == 2) order_peer.push_back(e);        // their copies get the most time
                        // Aurora (SLENDER_MMQ_RESIDENT_SORT_NE=1, opt-in): a layer whose experts are ALL resident and
                        // run through MMQ groups takes them in row-count order, so each 16-expert group's max_rows
                        // (its padded tile rows) is close to its experts' own; slot/src/off are rebuilt coherently
                        // before the upload, the routed ids, weights and the within-expert row order stay as they are.
                        // SLENDER_MMQ_GROUP_SORT=1 (opt-in, exact): the same order for the full groups only, where each
                        // tile is one block's whole K (MmqPlan::group_sort); the partial group keeps its ID order and bits.
                        // SLENDER_MMQ_RESIDENT_SORT_NE=1 takes precedence (it sorts the partial group too).
                        const bool sort_all = detail::mmq_resident_sort_requested();
                        const bool sort_full = !sort_all && use_mmq && mmq_plan(m.device).group_sort[(size_t) l] &&
                                               order.size() >= (size_t) MMQ_GROUP;
                        if (detail::mmq_resident_sort_eligible((sort_all || sort_full) && on_peer.empty(), use_mmq, lay.native,
                                m.cache != nullptr, m.host_res ? m.host_res + (size_t) l * m.g->n_expert : nullptr,
                                m.g->n_expert, stream_all, !stream_all || seq_start[(size_t) l] == seq_start[(size_t) l + 1]))
                            detail::mmq_resident_sort_rows(ids_h, T * K, (int32_t) K, m.cnt, m.off, order, slot_h, src_h,
                                                           detail::mmq_resident_sort_span(order.size(), MMQ_GROUP, sort_full));
                        if (grp_mapped) {
                            copy_i32(m.slot_dev, m.grp_dev + m.grp_tk, T * K, m.cs);
                            copy_i32(m.src_dev, m.grp_dev + 2 * m.grp_tk, T * K, m.cs);
                        } else {
                            if (m.up_ring.h2d(m.slot_dev, m.slot_host.data(), (size_t) T * K * 4, m.cs) != cudaSuccess ||   // #1996
                                m.up_ring.h2d(m.src_dev, m.src_host.data(), (size_t) T * K * 4, m.cs) != cudaSuccess) {
                                err = "prefill: the routing tables' upload failed";
                                return false;
                            }
                        }
                        // Diagnostics: SLENDER_DUMP_MOE_INPUT=path, SLENDER_DUMP_MOE_LAYER=l - the first chunk's MoE input
                        // of layer l ({T, N, K} int64, T x N floats, T x K expert ids) for testing products on real rows
                        static const char* dump_moe = std::getenv("SLENDER_DUMP_MOE_INPUT");
                        static bool dumped_moe = false;
                        if (dump_moe && !dumped_moe && l == std::atoi(std::getenv("SLENDER_DUMP_MOE_LAYER") ? std::getenv("SLENDER_DUMP_MOE_LAYER") : "0")) {
                            dumped_moe = true;
                            std::vector<float> x((size_t) (T * N));
                            cudaMemcpyAsync(x.data(), m.mixed, x.size() * sizeof(float), cudaMemcpyDeviceToHost, m.cs);
                            cudaStreamSynchronize(m.cs);
                            if (std::FILE* f = std::fopen(dump_moe, "wb")) {
                                const int64_t hdr[3] = {(int64_t) T, (int64_t) N, (int64_t) K};
                                std::fwrite(hdr, sizeof hdr, 1, f);
                                std::fwrite(x.data(), sizeof(float), x.size(), f);
                                std::fwrite(ids_h, sizeof(int32_t), (size_t) (T * K), f);
                                std::fclose(f);
                            }
                        }
                        n_order = order.size();
                        // set_cpu_pool: the CPU's experts on a thread while this one streams and runs the GPU's; their
                        // unweighted rows land in Dm's row order, so the combine weights them as any other row
                        if (rows_cpu > 0) {
                            const size_t want = (size_t) rows_cpu * N;
                            if (m.cpu_rows_n < want) {
                                cpu_cold = true;
                                if (m.cpu_rows) cudaFreeHost(m.cpu_rows);
                                m.cpu_rows = nullptr;
                                m.cpu_rows_n = 0;
                                const size_t cap_rows = (size_t) rows_cpu * 2;   // headroom: few reallocations
                                if (cudaHostAlloc((void**) &m.cpu_rows, cap_rows * N * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                                    err = "prefill: cannot allocate the CPU experts' rows";
                                    return false;
                                }
                                m.cpu_rows_n = cap_rows * N;
                            }
                            // this fork (NVFP4): row_sd 1 for the CPU's rows, which carry s_down already - sized on its
                            // own, as the rows buffer is now taken once at its largest above (0.1.42)
                            if (m.cpu_ones_n < (size_t) rows_cpu) {
                                if (m.cpu_ones) cudaFreeHost(m.cpu_ones);
                                m.cpu_ones = nullptr;
                                m.cpu_ones_n = 0;
                                const size_t n1 = std::max<size_t>((size_t) rows_cpu * 2, m.cpu_rows_n / N);
                                if (cudaHostAlloc((void**) &m.cpu_ones, n1 * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                                    err = "prefill: cannot allocate the CPU experts' row scales";
                                    return false;
                                }
                                std::fill(m.cpu_ones, m.cpu_ones + n1, 1.0f);
                                m.cpu_ones_n = n1;
                            }
                            const int64_t r0c = T * K - rows_cpu;
                            const slender::kernels::cpu::NativeFmt& cf = lay.fmt[(size_t) l];
                            if (cpu_share_env() < 0.0) {
                                if (m.cpu_ev[0] == nullptr) { cudaEventCreate(&m.cpu_ev[0]); cudaEventCreate(&m.cpu_ev[1]); }
                                cudaEventRecord(m.cpu_ev[0], m.cs);
                            }
                            cpu_fut = std::async(std::launch::async, [&m, &on_cpu, &cpu_blob, &cf, &cpu_ms, src_h, l, T, r0c, cpu_x_async, this]() -> bool {
                                const auto t0 = std::chrono::steady_clock::now();
                                constexpr size_t AB = slender::kernels::cpu::kNativeActBytes;
                                // a Q2_0 layer (gate/up on the pool's Q2_0 kernels): ActQ activations, as decode's
                                const bool q2 = !cf.mixed_gu() && slender::kernels::cpu::q2_native_kernels(cf.gu_type);
                                if (q2 && m.cpu_actq.size() < (size_t) T) m.cpu_actq.resize((size_t) T);
                                if (!q2 && m.cpu_nact.size() < (size_t) T * AB) m.cpu_nact.resize((size_t) T * AB);
                                std::vector<char> need((size_t) T, 0);
                                std::vector<int32_t> need_toks;
                                need_toks.reserve((size_t) T);
                                for (int32_t e = 0; e < m.g->n_expert; ++e)   // the tokens the CPU's experts read
                                    if (on_cpu[(size_t) e])
                                        for (int32_t r = 0; r < m.cnt[(size_t) e]; ++r) {
                                            const int32_t tok = src_h[(size_t) m.off[(size_t) e] + (size_t) r];
                                            if (!need[(size_t) tok]) { need[(size_t) tok] = 1; need_toks.push_back(tok); }
                                        }
                                if (cpu_x_async) {
                                    if (m.device >= 0) cudaSetDevice(m.device);
                                    cudaEventSynchronize(m.cpu_x_done);
                                }
                                const int n_need = (int) need_toks.size();
                                if (n_need >= 64 && cpu_pool_->workers() > 1) {
                                    constexpr int kTokChunk = 32;
                                    const int n_tasks = (n_need + kTokChunk - 1) / kTokChunk;
                                    struct QuantCtx {
                                        const int32_t* toks;
                                        int n_need;
                                        bool q2;
                                        const slender::kernels::cpu::NativeFmt* cf;
                                        const float* cpu_x;
                                        slender::kernels::cpu::ActQ* actq;
                                        uint8_t* nact;
                                    } qctx{need_toks.data(), n_need, q2, &cf, m.cpu_x,
                                           q2 ? m.cpu_actq.data() : nullptr,
                                           q2 ? nullptr : m.cpu_nact.data()};
                                    cpu_pool_->run_range(n_tasks, [](void* vp, int tidx) {
                                        const auto* c = static_cast<const QuantCtx*>(vp);
                                        const int i0 = tidx * kTokChunk;
                                        const int i1 = (std::min)(c->n_need, i0 + kTokChunk);
                                        for (int i = i0; i < i1; ++i) {
                                            const int64_t t = c->toks[i];
                                            if (c->q2)
                                                slender::kernels::cpu::act_quant_any(c->cpu_x + (size_t) t * N, (int) N, c->actq[(size_t) t]);
                                            else
                                                slender::kernels::cpu::native_quant_act(*c->cf, c->cpu_x + (size_t) t * N,
                                                                                       c->nact + (size_t) t * AB);
                                        }
                                    }, &qctx);
                                } else {
                                    for (int i = 0; i < n_need; ++i) {
                                        const int64_t t = need_toks[i];
                                        if (q2)
                                            slender::kernels::cpu::act_quant_any(m.cpu_x + (size_t) t * N, (int) N, m.cpu_actq[(size_t) t]);
                                        else
                                            slender::kernels::cpu::native_quant_act(cf, m.cpu_x + (size_t) t * N,
                                                                                   m.cpu_nact.data() + (size_t) t * AB);
                                    }
                                }
                                m.cpu_jobs.clear();
                                const auto& cpu_lay = slender::kernels::cpu::expert_layout();
                                for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                    if (!on_cpu[(size_t) e]) continue;
                                    // Wide experts (cnt[e] > MAXT, SLENDER_PREFILL_CPU_SHARE_NT): split into MAXT-token jobs sharing blob
                                    for (int r0j = 0; r0j < m.cnt[(size_t) e]; r0j += slender::kernels::cpu::MAXT) {
                                        slender::kernels::cpu::ExpertJobMulti j;
                                        j.blob = cpu_blob[(size_t) e];
                                        j.fmt = &cpu_lay.expert_fmt(l, e);
                                        j.nt = (std::min)((int) slender::kernels::cpu::MAXT, (int) m.cnt[(size_t) e] - r0j);
                                        for (int r = 0; r < j.nt; ++r) {
                                            const int64_t p = (int64_t) m.off[(size_t) e] + r0j + r;
                                            if (q2) j.act[r] = &m.cpu_actq[(size_t) src_h[(size_t) p]];
                                            else j.nact[r] = m.cpu_nact.data() + (size_t) src_h[(size_t) p] * AB;
                                            j.out[r] = m.cpu_rows + (size_t) (p - r0c) * N;
                                        }
                                        m.cpu_jobs.push_back(j);
                                    }
                                }
                                cpu_pool_->run_split_multi_native(cf, m.cpu_jobs.data(), (int) m.cpu_jobs.size());
                                cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                                return true;
                            });
                        } else if (cpu_x_async) {
                            // Ensure async D2H of mixed -> cpu_x finishes before next layer overwrites mixed / cpu_x.
                            cudaStreamWaitEvent(m.cs, m.cpu_x_done, 0);
                        }
                        // pf_wmma: this layer's groups on the FP16 tensor-core tiles (single GPU, native pack, Q2_0 / IQ4_NL or iq_supported with K % 256 == 0)
                        const bool wmma_l = use_mmq && pf_wmma_on(m.device) && !fused_l && on_peer.empty() && lay.native &&
                                            wmma_layer_fits(mmq_gt, mmq_dt, N, FF, lay.fmt[(size_t) l].tail_off);
                        if (use_mmq && mmq_plan(m.device).wmma_only[(size_t) l] && !wmma_l) {
                            err = "prefill: a layer in the MMQ grouping needs the WMMA tiles, which this chunk cannot take";
                            return false;
                        }
                        const size_t mmq_gub = use_mmq ? mmq::matrix_bytes(mmq_gt, FF2, N) : 0;
                        const size_t mmq_db = use_mmq ? mmq::matrix_bytes(mmq_dt, N, FF) : 0;
                        bool ws_layer = false;   // SLENDER_MMQ_WS: this layer's products weight-stationary (below)
                        ws::Layer wl;
                        pt.mark(kPfGather, cs);
                        // P4-SMALL (fz_staged): a staged chunk's (< stream_all_min()) routed experts of a native layer the fused
                        // int8 kernels cover run directly where they sit (VRAM slot or staging ring slot) via group_bounds +
                        // experts_native, simultaneously with the CPU ExpertPool hybrid share (share_keeps_own_kernels).
                        const bool fz_staged = (!moe_lora_gu || imma2_on) && !mixed_gu && !stream_all &&
                                               slender::prefill::staged_entry_layer(use_mmq, fused_only, staged_fo_on()) &&
                                               lay.native && !fused_l && !wmma_l && !had_gu && !had_d &&
                                               share_keeps_own_kernels(rows_cpu) &&
                                               (on_peer.empty() || p2p_staged_l) && !m.pp &&
                                               !lay.fmt[(size_t) l].tail_off && ws::mode() == 0 &&
                                               staged_group_gather() && staged_group_entry_on() &&
                                               MMQ_GROUP <= mmq::kGatherGroupMax && MMQ_GROUP <= fused::kMaxBatch &&
                                               fused_nat_geom(N, FF) &&
                                               m.GU != nullptr && m.Xq != nullptr && m.H != nullptr &&
                                               m.gu_bytes >= fused::group_bytes(rows_local, (int) (std::max)((size_t) 1, order.size())) &&
                                               m.h_bytes >= fused_nat_act_bytes_for(imma2_on, rows_local, FF) &&
                                               m.xq_bytes >= fused_nat_act_bytes_for(imma2_on, T, N) &&
#if SLENDER_EXPERT_NIBBLE_BUILT
                                               !nib_l.on &&
#endif
                                               layer_fused_native_ok(lay, l, (int) N, (int) FF);
                        const size_t exl3_grp_b = (slender::kernels::exl3_prefill_group_bytes(
                            rows_local, (int) (std::max)((size_t) 1, order.size())) + 255u) & ~size_t(255u);
                        const size_t exl3_bnd_b = ((order.size() + 1u) * sizeof(int32_t) + 255u) & ~size_t(255u);
                        const bool exl3_staged = !moe_lora_gu && !stream_all && lay.native && !fused_l && !fz_staged &&
                                                 !had_gu && !had_d && (on_peer.empty() || p2p_staged_l) && !m.pp &&
                                                 share_keeps_own_kernels(rows_cpu) &&
                                                 layer_all_exl3(lay, l) &&
                                                 slender::kernels::exl3_prefill_fused_enabled(N, FF) &&
                                                 order.size() <= 1024u &&
                                                 m.mixed_h != nullptr && m.GU != nullptr && m.Hh != nullptr && (m.Dm != nullptr || can_ds_run) &&
                                                 m.gu_bytes >= exl3_grp_b + exl3_bnd_b;
                        // the routed experts' input: `mixed`, or (APR) its rotated copy, which the peer / the layer
                        // split's helper also take (one rotation for both cards; `mixed` itself feeds the shared expert)
                        const float* xsrc = m.mixed;
                        if (fz_staged) {
                            fz_staged_l = true;
                            fused_nat_quantize_act(imma2_on, m.mixed, T, N, m.Xq, m.cs);
                        } else if (exl3_staged) {
                            fz_staged_l = true;
                        }
                        // MG16: launch parallel P2P peer execution on staged chunks (`!stream_all` with misses).
                        if (p2p_staged_l && !order_peer.empty() && ((p2p_mode_l == P2pLayerMode::Exl3Fused && exl3_staged) ||
                                                                    (p2p_mode_l == P2pLayerMode::GgufFusedNative && fz_staged))) {
                            const void* p2p_act = (p2p_mode_l == P2pLayerMode::Exl3Fused) ? static_cast<const void*>(m.mixed_h) : m.Xq;
                            if (!m.p2p_pool->launch_layer(l, p2p_mode_l, T, p2p_act, m.ids, m.w, m.cs, err)) return false;
                            p2p_layer_active = true;
                        }
                        const bool ds_staged = can_ds_run && (fz_staged || exl3_staged) && !p2p_layer_active && on_peer.empty();
                        if (ds_staged) {
                            moe_shared_init(m.shared, m.sg, m.bo, T, m.cs);
                            fused::scatter_row_weights(m.slot_dev, m.w, m.row_w, T * K, m.cs);
                            direct_scattered = true;
                        } else if (m.Dm == nullptr) {
                            err = "prefill: direct scatter-add disabled on a layer with omitted m.Dm";
                            return false;
                        }
                        if (use_mmq || fz_staged) {
                            // step 2b: the layer's activations as q8_1 rows in expert order, straight from `mixed` (APR:
                            // from its rotated copy `Xr`): each token quantized once and written to its K rows
                            // (slot_dev, the inverse of src_dev).
                            // NVFP4 w4a4 activations carry a per-row scale (Xscale): that mode keeps the gather.
                            if (wmma_l) {   // FP16 rows (pf_wmma); APR: Hadamard-folded gate/up take H, rotated in fp16 storage as the FP16 path does
                                gather_rows16(m.mixed_h, m.src_dev, m.Xs, T * K, N, m.cs);
                                if (had_gu) slender::kernels::hadamard_rows_f16(m.Xs, T * K, N, had_block, had_sx, m.cs);
                            } else {
                                if (had_gu) {
                                    slender::kernels::hadamard_rows(m.mixed, m.Xr, T, N, had_block, had_sx, m.cs);
                                    xsrc = m.Xr;
                                }
                                if (fz_staged) {
                                    // P4-SMALL: m.Xq already holds the per-token int8 rows (quantize_act_native above)
                                } else if (mmq::fp4_activations(mmq_gt))
                                    mmq::quantize(xsrc, m.src_dev, m.Xq, mmq_gt, N, N, T * K, m.cs, m.Xscale);
                                else
                                    mmq::quantize_scatter(xsrc, m.slot_dev, m.src_dev, m.Xq, mmq_gt, N, N, T, (int) K, m.cs);
                            }
                            // each group's rows: absolute bounds (gate/up reads the layer's rows), relative ones (down
                            // reads the group's own quantized H)
                            const size_t n = order.size(), ng = (n + MMQ_GROUP - 1) / MMQ_GROUP;
                            m.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
                            for (size_t j = 0; j < n; ++j) m.bounds_host[j] = m.off[(size_t) order[j]];
                            m.bounds_host[n] = (int32_t) rows_local;
                            for (size_t g = 0; g < ng; ++g)
                                for (size_t i = 0; i <= MMQ_GROUP; ++i)
                                    m.bounds_host[n + 1 + g * (MMQ_GROUP + 1) + i] =
                                        m.bounds_host[std::min(n, g * MMQ_GROUP + i)] - m.bounds_host[g * MMQ_GROUP];
                            // SLENDER_PF_GROUP_SCRATCH: a group whose rows pass the scratch's cap runs as sub-ranges of
                            // its experts, each with its own relative bounds (appended); every expert fits alone
                            m.sub_first.assign(ng, -1);
                            m.sub.clear();
                            if (m.group_cap > 0) {
                                for (size_t g = 0; g < ng; ++g) {
                                    const size_t j0 = g * MMQ_GROUP, j1 = std::min(n, j0 + MMQ_GROUP);
                                    if (m.bounds_host[j1] - m.bounds_host[j0] <= m.group_cap) continue;
                                    m.sub_first[g] = (int32_t) m.sub.size();
                                    for (size_t a = j0; a < j1;) {
                                        size_t b = a + 1;
                                        while (b < j1 && m.bounds_host[b + 1] - m.bounds_host[a] <= m.group_cap) ++b;
                                        const int32_t rel = (int32_t) m.bounds_host.size();
                                        for (size_t i = a; i <= b; ++i) m.bounds_host.push_back(m.bounds_host[i] - m.bounds_host[a]);
                                        m.sub.push_back({(int32_t) a, (int32_t) b, rel});
                                        a = b;
                                    }
                                }
                                if (m.bounds_host.size() > bounds_ints(m.g->n_expert, m.device)) {
                                    err = "prefill: SLENDER_PF_GROUP_SCRATCH's bounds table overflowed";
                                    return false;
                                }
                            }
                            if (grp_mapped) {
                                int32_t* bh = m.grp_host + 3 * m.grp_tk;
                                std::memcpy(bh, m.bounds_host.data(), m.bounds_host.size() * 4);
                                copy_i32(m.bounds_dev, m.grp_dev + 3 * m.grp_tk, (int64_t) m.bounds_host.size(), m.cs);
                            } else {
                                if (m.up_ring.h2d(m.bounds_dev, m.bounds_host.data(), m.bounds_host.size() * 4, m.cs) != cudaSuccess) {   // #1996
                                    err = "prefill: the group bounds' upload failed";
                                    return false;
                                }
                            }
                            // SLENDER_MMQ_WS=1 (moe_ws.hpp, GP100): a layer whose routed experts are ALL resident, on this
                            // GPU alone (no peer, CPU or streamed share), runs gate/up and down as one weight-stationary
                            // launch each, with ONE swiglu_quant over all its rows in between, instead of a gate/up,
                            // swiglu and down MMQ launch per 16-expert group - the same GU, H and Dm bits.  The experts
                            // are read where they lie in the expert cache (offsets from its base).  Only where both
                            // products beat the per-group MMQ at this layer's rows per expert, H can be q8_1 in one pass
                            // (no Hadamard, NVFP4 or FP4 rows; not SLENDER_DBG_NAN, which reads H in floats), and not the
                            // fused layout (its Hq holds stream_all_min() - 1 tokens' rows).
                            static const bool ws_dbg = std::getenv("SLENDER_DBG_NAN") != nullptr;
                            const double ws_u = n > 0 ? (double) rows_local / (double) n : 0.0;
                            if (!moe_lora_l && ws::mode() != 0 && N == 2560 && FF == 640 && m.xoff_dev != nullptr && m.ws_chunks != nullptr && n > 0 && !ws_dbg &&
                                lay.native && m.cache != nullptr && m.host_res != nullptr && !wmma_l &&
                                !mmq_plan(m.device).direct[(size_t) l] && lay.fmt[(size_t) l].up_off == mmq_gub / 2 &&
                                order_peer.empty() && rows_cpu == 0 && rows_local == T * K && !m.fused_bufs && m.group_cap == 0 &&
                                (!stream_all || seq_start[(size_t) l] == seq_start[(size_t) l + 1]) && !had_gu && !had_d &&
                                !lay.fmt[(size_t) l].tail_off && !mmq::fp4_activations(mmq_gt) &&
                                !mmq::fp4_activations(mmq_dt) && mmq::swiglu_quant_ok(mmq_dt) &&
                                ws::supported(mmq_gt, mmq_dt) && ws::faster(mmq_gt, ws_u) && ws::faster(mmq_dt, ws_u)) {
                                const uint8_t* ip_base = m.cache->device_slot(0);
                                m.xoff_host.assign(n, -1);
                                bool all = true;   // every expert resident
                                uint64_t at = 0;   // their offsets' low bits
                                for (size_t j = 0; j < n && all; ++j) {
                                    const int32_t s = m.host_res[(size_t) l * m.g->n_expert + order[j]];
                                    if (s < 0) { all = false; break; }
                                    m.xoff_host[j] = (int64_t) (m.cache->device_slot(s) - ip_base);
                                    at |= (uint64_t) m.xoff_host[j];
                                }
                                ws_layer = all && ((uint64_t) (uintptr_t) ip_base | at | lay.fmt[(size_t) l].down_off) % ws::kAlign == 0;
                                if (ws_layer) {
                                    if (static bool said_ws = false; !said_ws) {
                                        said_ws = true;
                                        std::fprintf(stderr, "slenderengine prefill: a resident layer's experts weight-stationary, one "
                                                             "launch per product (SLENDER_MMQ_WS=1)\n");
                                    }
                                    // the offsets after the bounds in the mapped table, the chunks after them (16-byte
                                    // aligned); or the host copies through pinned slots
                                    const size_t xo = 3 * m.grp_tk + bounds_ints(m.g->n_expert, m.device);
                                    ws::Chunk* ch = nullptr;
                                    if (grp_mapped) {
                                        int32_t* xh = m.grp_host + xo;
                                        std::memcpy(xh, m.xoff_host.data(), n * sizeof(int64_t));
                                        copy_i32((int32_t*) m.xoff_dev, m.grp_dev + xo, (int64_t) (2 * n), m.cs);
                                        ch = (ws::Chunk*) (m.grp_host + (xo + 2 * m.g->n_expert + 3) / 4 * 4);
                                    } else {
                                        m.ws_chunks_host.resize(ws::max_chunks(T * K, m.g->n_expert));
                                        ch = m.ws_chunks_host.data();
                                    }
                                    wl.nchunks = (int64_t) ws::chunks(order.data(), n, m.cnt.data(), m.bounds_host.data(), ch);
                                    if (grp_mapped) {
                                        copy_i32((int32_t*) m.ws_chunks, m.grp_dev + ((int32_t*) ch - m.grp_host), 4 * wl.nchunks, m.cs);
                                    } else if (m.up_ring.h2d(m.xoff_dev, m.xoff_host.data(), n * sizeof(int64_t), m.cs) != cudaSuccess ||
                                               m.up_ring.h2d(m.ws_chunks, ch, (size_t) wl.nchunks * sizeof(ws::Chunk), m.cs) != cudaSuccess) {
                                        err = "prefill: the weight-stationary tables' upload failed";
                                        return false;
                                    }
                                    wl.gu_type = mmq_gt; wl.d_type = mmq_dt; wl.w = ip_base; wl.xoff = m.xoff_dev;
                                    wl.down_off = (int64_t) lay.fmt[(size_t) l].down_off; wl.chunks = m.ws_chunks;
                                    wl.rows = T * K; wl.n = (int) n; wl.xq = m.Xq; wl.gu = m.GU; wl.hq = m.Hq; wl.dm = m.Dm;
                                }
                            }
                        } else if (!exl3_staged) {
                            if (m.Xs == nullptr || m.dq_gu[0] == nullptr || m.dq_d[0] == nullptr) {
                                err = "prefill: FP16 expert fallback buffers are missing for layer " + std::to_string(l);
                                return false;
                            }
                            gather_rows16(m.mixed_h, m.src_dev, m.Xs, T * K, N, m.cs);
                            // APR: Hadamard-folded gate/up take H (s * x); Xs is this layer's private gathered copy
                            // (rotated in fp16 storage, fp32 arithmetic: see the down projection's note below)
                            if (had_gu) slender::kernels::hadamard_rows_f16(m.Xs, T * K, N, had_block, had_sx, m.cs);
                        }
#if defined(SLENDER_HAVE_LORA)
                        if (moe_lora_l && !order.empty()) {
                            const size_t n_ord = order.size();
                            const size_t need_ints = use_mmq ? n_ord : (2u * n_ord + 1u);
                            if (m.pf_lora_eids_cap < need_ints) {
                                if (m.pf_lora_eids) { cudaFree(m.pf_lora_eids); m.pf_lora_eids = nullptr; m.pf_lora_eids_cap = 0; }
                                if (cudaMalloc((void**) &m.pf_lora_eids, need_ints * sizeof(int32_t)) != cudaSuccess) {
                                    err = "prefill: failed to allocate LoRA MoE expert id buffer";
                                    return false;
                                }
                                m.pf_lora_eids_cap = need_ints;
                            }
                            if (use_mmq) {
                                if (m.up_ring.h2d(m.pf_lora_eids, order.data(), n_ord * sizeof(int32_t), m.cs) != cudaSuccess) {
                                    err = "prefill: LoRA MoE expert id upload failed";
                                    return false;
                                }
                            } else {
                                std::vector<int32_t> eb(need_ints);
                                for (size_t i = 0; i < n_ord; ++i) eb[i] = order[i];
                                for (size_t i = 0; i < n_ord; ++i) eb[n_ord + i] = m.off[(size_t) order[i]];
                                eb[2u * n_ord] = (int32_t) rows_local;
                                if (m.up_ring.h2d(m.pf_lora_eids, eb.data(), need_ints * sizeof(int32_t), m.cs) != cudaSuccess) {
                                    err = "prefill: LoRA MoE expert id/bounds upload failed";
                                    return false;
                                }
                            }
                        }
#endif
                        // multi-GPU: the peer's share, enqueued before the primary's own experts so both cards work at once
                        peer_now = m.pp != nullptr && use_mmq && !order_peer.empty();
                        if (peer_now) {
                            PeerPrefill& P = *m.pp;
                            // the host route's copies beside the compute stream: the primary's own experts start at once
                            // (mixed_h and w are rewritten only after this layer's combine, which waits for the peer)
                            cudaStream_t xs = m.cs;
                            if (P.x_stream != nullptr) {
                                cudaEventRecord(P.ev_x, m.cs);
                                cudaStreamWaitEvent(P.x_stream, P.ev_x, 0);
                                xs = P.x_stream;
                            }
                            if (!P.p2p && P.f16) cudaMemcpyAsync(P.host_x16, m.mixed_h, (size_t) T * N * 2, cudaMemcpyDeviceToHost, xs);
                            else if (!P.p2p) cudaMemcpyAsync(P.host_x, m.mixed, (size_t) T * N * 4, cudaMemcpyDeviceToHost, xs);
                            if (P.sums) {   // the routing weights, and each peer row's routed pair (t * K + k)
                                cudaMemcpyAsync(P.host_w, m.w, (size_t) T * K * 4, cudaMemcpyDeviceToHost, xs);
                                for (int64_t i = 0; i < T * K; ++i)
                                    if (const int32_t r = slot_h[(size_t) i]; r >= rows_local) P.host_pair[r - rows_local] = (int32_t) i;
                            }
                            cudaEventRecord(P.ev_in, xs);
                            int prevd = 0;
                            cudaGetDevice(&prevd);
                            cudaSetDevice(P.dev);
                            const cudaStream_t ps = P.s;
                            cudaStreamWaitEvent(ps, P.ev_in, 0);
                            if (P.out_pending) { cudaStreamWaitEvent(ps, P.ev_done, 0); P.out_pending = false; }
                            pe.mark(kPeMoeIn, ps);
                            if (P.p2p) cudaMemcpyPeerAsync(P.mixed, P.dev, m.mixed, prevd, (size_t) T * N * 4, ps);
                            else if (P.f16) f16_to_f32_wide(P.mixed, P.host_x16, T * N, ps);
                            else copy_f32_wide(P.mixed, P.host_x, T * N, ps);
                            P.back_at = rows_local;
                            P.back_rows = rows_peer;
                            if (P.p2p) {
                                // multi-GPU: the mapped table when on; src_host (a pageable vector) goes up from a pinned slot (#1996)
                                if ((grp_mapped ? cudaMemcpyAsync(P.src, src_h + rows_local, (size_t) rows_peer * 4,
                                                                  cudaMemcpyHostToDevice, ps)
                                                : P.up_ring.h2d(P.src, src_h + rows_local, (size_t) rows_peer * 4, ps)) !=
                                    cudaSuccess) {
                                    cudaSetDevice(prevd);
                                    err = "prefill: the peer's routing table upload failed";
                                    return false;
                                }
                            } else {
                                std::memcpy(P.host_src, src_h + rows_local, (size_t) rows_peer * 4);
                                copy_i32(P.src, P.host_src, rows_peer, ps);
                            }
                            const size_t n = order_peer.size();
                            if (P.sums) {
                                copy_f32_wide(P.wk, P.host_w, T * K, ps);
                                copy_i32(P.pair, P.host_pair, rows_peer, ps);
                                cudaMemsetAsync(P.sum, 0, (size_t) T * N * 4, ps);
                            }
                            if (P.compact) {
                                // groups of up to MMQ_GROUP experts and at most G rows, each computed from its own rows
                                P.groups.clear();
                                {
                                    size_t g0 = 0;
                                    int64_t gr = 0;
                                    for (size_t j = 0; j < n; ++j) {
                                        const int64_t c = m.cnt[(size_t) order_peer[j]];
                                        if (j > g0 && (j - g0 == (size_t) MMQ_GROUP || gr + c > P.G)) { P.groups.push_back({g0, j}); g0 = j; gr = 0; }
                                        gr += c;
                                    }
                                    if (n > g0) P.groups.push_back({g0, n});
                                }
                                const size_t ng = P.groups.size();
                                P.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
                                for (size_t j = 0; j < n; ++j) P.bounds_host[j] = m.off[(size_t) order_peer[j]] - (int32_t) rows_local;
                                P.bounds_host[n] = (int32_t) rows_peer;
                                for (size_t g2 = 0; g2 < ng; ++g2)
                                    for (size_t i = 0; i <= MMQ_GROUP; ++i)
                                        P.bounds_host[n + 1 + g2 * (MMQ_GROUP + 1) + i] =
                                            P.bounds_host[std::min(P.groups[g2].second, P.groups[g2].first + i)] -
                                            P.bounds_host[P.groups[g2].first];
                                if (P.p2p || P.bounds_host.size() > PeerPrefill::kHostBounds) {
                                    if (P.up_ring.h2d(P.bounds, P.bounds_host.data(), P.bounds_host.size() * 4, ps) != cudaSuccess) {   // #1996
                                        cudaSetDevice(prevd);
                                        err = "prefill: the peer's group bounds upload failed";
                                        return false;
                                    }
                                } else {
                                    std::memcpy(P.host_bounds, P.bounds_host.data(), P.bounds_host.size() * 4);
                                    copy_i32(P.bounds, P.host_bounds, (int64_t) P.bounds_host.size(), ps);
                                }
                                if (P.sums && P.gather) {   // each group's tokens, their row lists in the experts' order
                                    P.adds_at.resize(ng);
                                    P.ntok.resize(ng);
                                    size_t at = 0;
                                    for (size_t g2 = 0; g2 < ng; ++g2) {
                                        const int32_t r0 = P.bounds_host[P.groups[g2].first], r1 = P.bounds_host[P.groups[g2].second];
                                        P.touched.clear();
                                        for (int32_t r = r0; r < r1; ++r) {
                                            const int32_t t = P.host_pair[r] / (int32_t) K;
                                            if (P.tcur[(size_t) t]++ == 0) P.touched.push_back(t);
                                        }
                                        const size_t nt = P.touched.size();
                                        int32_t* a = P.host_adds + at;   // [tokens nt | starts nt + 1 | rows]
                                        a[nt] = 0;
                                        for (size_t i = 0; i < nt; ++i) {
                                            const int32_t t = P.touched[i];
                                            a[i] = t;
                                            a[nt + 1 + i] = a[nt + i] + P.tcur[(size_t) t];
                                            P.tcur[(size_t) t] = a[nt + i];   // the fill cursor
                                        }
                                        int32_t* list = a + 2 * nt + 1;
                                        for (int32_t r = r0; r < r1; ++r)
                                            list[P.tcur[(size_t) (P.host_pair[r] / (int32_t) K)]++] = r;
                                        for (int32_t t : P.touched) P.tcur[(size_t) t] = 0;
                                        P.adds_at[g2] = at;
                                        P.ntok[g2] = (int32_t) nt;
                                        at += 2 * nt + 1 + (size_t) (r1 - r0);
                                    }
                                    if (at > P.adds_cap) {
                                        err = "prefill: the peer's group tables overflow";
                                        cudaSetDevice(prevd);
                                        return false;
                                    }
                                    copy_i32(P.adds, P.host_adds, (int64_t) at, ps);
                                }
                                pe.mark(kPeMoeGemm, ps);
                                const auto& f = lay.fmt[(size_t) l];
                                for (size_t g2 = 0; g2 < ng; ++g2) {
                                    const size_t j0 = P.groups[g2].first, j1 = P.groups[g2].second;
                                    const int ngx = (int) (j1 - j0);
                                    int64_t maxr = 0;
                                    for (size_t j = j0; j < j1; ++j) {
                                        const int32_t e = order_peer[j];
                                        maxr = std::max<int64_t>(maxr, m.cnt[(size_t) e]);
                                        const uint8_t* bd = nullptr;
                                        int psl = -1;
                                        if (on_peer[(size_t) e] == 2) {   // from the peer's ring
                                            p_release_to(l, e, ps);
                                            if (P.pk >= P.pseq_start[(size_t) l + 1] || P.pseq[P.pk].e != e) {
                                                err = "prefill: a peer-streamed expert is not next in the peer's ring";
                                                cudaSetDevice(prevd);
                                                return false;
                                            }
                                            psl = (int) (P.pk % (size_t) P.RP);
                                            cudaStreamWaitEvent(ps, P.pcopied[(size_t) psl], 0);
                                            bd = P.pstage[(size_t) psl];
                                            ++P.ps_experts;
                                        } else {
                                            bd = P.peer->slot_ptr(l, e);
                                        }
                                        const size_t q = j - j0;
                                        if (lay.native)
                                            mmq::gather_native(bd, bd + f.up_off, mmq_gub / 2, bd + f.down_off, mmq_db,
                                                               P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps);
                                        else
                                            mmq::gather_slender_q2(bd, P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps);
                                        if (psl >= 0) {   // the slot is free once gathered
                                            cudaEventRecord(P.pused[(size_t) psl], ps);
                                            ++P.pk;
                                            p_issue_until(P.pk + (size_t) P.RP);
                                        }
                                    }
                                    const int64_t r0 = P.bounds_host[j0], nr = P.bounds_host[j1] - r0;
                                    if (nr <= 0) continue;
                                    const int32_t* rel = P.bounds + n + 1 + g2 * (MMQ_GROUP + 1);
                                    cudaMemsetAsync(P.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, ps);
                                    cudaMemsetAsync(P.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, ps);
                                    mmq::quantize(P.mixed, P.src + r0, P.Xq_g, mmq_gt, N, N, nr, ps);
                                    mmq::Product gu;
                                    gu.w = P.grp_gu; gu.type = mmq_gt; gu.w_rows = FF2; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                    gu.n = ngx; gu.xq = P.Xq_g; gu.bounds = rel; gu.ids = P.ident;
                                    gu.total_rows = nr; gu.max_rows = maxr; gu.dst = P.GU_g; gu.ld_dst = FF2;
                                    P.run_ctx->run(gu, ps);
                                    if (mmq_swiglu_quant_enabled() && !had_d && (FF % 4) == 0 && mmq::swiglu_quant_ok(mmq_dt)) {
                                        mmq::swiglu_quant(P.GU_g, P.Hq_g, mmq_dt, nr, FF, !lay.native, ps);
                                    } else {
                                        mmq::swiglu(P.GU_g, P.H_g, nr, FF, !lay.native, ps);
                                        if (had_d)   // APR: folded down weights take H (s * h), on this card as on the primary
                                            slender::kernels::hadamard_rows(P.H_g, P.H_g, nr, FF, had_block, P.had_sh[(size_t) l], ps);
                                        mmq::quantize(P.H_g, nullptr, P.Hq_g, mmq_dt, FF, FF, nr, ps);
                                    }
                                    const int b = (int) (g2 & 1);
                                    if (P.dm_live[b]) cudaStreamWaitEvent(ps, P.ev_dm[b], 0);   // its last rows have left
                                    mmq::Product dn;
                                    dn.w = P.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = FF; dn.expert_bytes = mmq_db;
                                    dn.n = ngx; dn.xq = P.Hq_g; dn.bounds = rel;
                                    dn.ids = P.ident; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = P.Dm_b[b];
                                    dn.ld_dst = N;
                                    P.run_ctx->run(dn, ps);
                                    if (P.sums && P.gather) {   // into the per-token sums, one launch for the group
                                        const int32_t* a = P.adds + P.adds_at[g2];
                                        const int64_t nt = P.ntok[g2];
                                        peer_gather_add(P.sum, P.Dm_b[b], r0, P.wk, P.pair, a, a + nt, a + 2 * nt + 1, nt, ps);
                                        continue;
                                    }
                                    if (P.sums) {   // into the per-token sums on this stream: Dm_b[b] is free after it
                                        for (size_t j = j0; j < j1; ++j)
                                            peer_scatter_add(P.sum, P.Dm_b[b] + (size_t) (P.bounds_host[j] - r0) * N, P.wk,
                                                             P.pair + P.bounds_host[j], P.bounds_host[j + 1] - P.bounds_host[j], ps);
                                        continue;
                                    }
                                    cudaEventRecord(P.ev_grp[g2 % PeerPrefill::kGrpEv], ps);
                                    cudaStreamWaitEvent(P.s_out, P.ev_grp[g2 % PeerPrefill::kGrpEv], 0);
                                    if (P.p2p)
                                        cudaMemcpyPeerAsync(m.Dm + (size_t) (rows_local + r0) * N, prevd, P.Dm_b[b], P.dev,
                                                            (size_t) nr * N * 4, P.s_out);
                                    else   // the primary reads them when it combines (below)
                                        cudaMemcpyAsync(P.host_rows + (size_t) r0 * N, P.Dm_b[b], (size_t) nr * N * 4,
                                                        cudaMemcpyDeviceToHost, P.s_out);
                                    cudaEventRecord(P.ev_dm[b], P.s_out);
                                    P.dm_live[b] = true;
                                }
                            } else {
                                const size_t ng = (n + MMQ_GROUP - 1) / MMQ_GROUP;
                                P.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
                                for (size_t j = 0; j < n; ++j) P.bounds_host[j] = m.off[(size_t) order_peer[j]] - (int32_t) rows_local;
                                P.bounds_host[n] = (int32_t) rows_peer;
                                for (size_t g2 = 0; g2 < ng; ++g2)
                                    for (size_t i = 0; i <= MMQ_GROUP; ++i)
                                        P.bounds_host[n + 1 + g2 * (MMQ_GROUP + 1) + i] =
                                            P.bounds_host[std::min(n, g2 * MMQ_GROUP + i)] - P.bounds_host[g2 * MMQ_GROUP];
                                if (P.p2p || P.bounds_host.size() > PeerPrefill::kHostBounds) {
                                    if (P.up_ring.h2d(P.bounds, P.bounds_host.data(), P.bounds_host.size() * 4, ps) != cudaSuccess) {   // #1996
                                        cudaSetDevice(prevd);
                                        err = "prefill: the peer's group bounds upload failed";
                                        return false;
                                    }
                                } else {
                                    std::memcpy(P.host_bounds, P.bounds_host.data(), P.bounds_host.size() * 4);
                                    copy_i32(P.bounds, P.host_bounds, (int64_t) P.bounds_host.size(), ps);
                                }
                                mmq::quantize(P.mixed, P.src, P.Xq, mmq_gt, N, N, rows_peer, ps);
                                pe.mark(kPeMoeGemm, ps);
                                const auto& f = lay.fmt[(size_t) l];
                                for (size_t j = 0; j < n; ++j) {
                                    const int32_t e = order_peer[j];
                                    const uint8_t* bd = P.peer->slot_ptr(l, e);
                                    const size_t q = j % MMQ_GROUP;
                                    if (lay.native)
                                        mmq::gather_native(bd, bd + f.up_off, mmq_gub / 2, bd + f.down_off, mmq_db,
                                                           P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps);
                                    else
                                        mmq::gather_slender_q2(bd, P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps);
                                    if (q + 1 < MMQ_GROUP && j + 1 < n) continue;
                                    const size_t j0 = j - q, g2 = j0 / MMQ_GROUP;
                                    const int ngx = (int) (q + 1);
                                    const int64_t r0 = P.bounds_host[j0], nr = P.bounds_host[j + 1] - r0;
                                    int64_t maxr = 0;
                                    for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order_peer[i]]);
                                    cudaMemsetAsync(P.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, ps);
                                    cudaMemsetAsync(P.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, ps);
                                    mmq::Product gu;
                                    gu.w = P.grp_gu; gu.type = mmq_gt; gu.w_rows = FF2; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                    gu.n = ngx; gu.xq = P.Xq; gu.bounds = P.bounds + j0; gu.ids = P.ident;
                                    gu.total_rows = rows_peer; gu.max_rows = maxr; gu.dst = P.GU; gu.ld_dst = FF2;
                                    P.run_ctx->run(gu, ps);
                                    if (mmq_swiglu_quant_enabled() && !had_d && (FF % 4) == 0 && mmq::swiglu_quant_ok(mmq_dt)) {
                                        mmq::swiglu_quant(P.GU + r0 * FF2, P.Hq, mmq_dt, nr, FF, !lay.native, ps);
                                    } else {
                                        mmq::swiglu(P.GU + r0 * FF2, P.H + r0 * FF, nr, FF, !lay.native, ps);
                                        if (had_d)   // APR: as above
                                            slender::kernels::hadamard_rows(P.H + r0 * FF, P.H + r0 * FF, nr, FF, had_block,
                                                                           P.had_sh[(size_t) l], ps);
                                        mmq::quantize(P.H + r0 * FF, nullptr, P.Hq, mmq_dt, FF, FF, nr, ps);
                                    }
                                    mmq::Product dn;
                                    dn.w = P.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = FF; dn.expert_bytes = mmq_db;
                                    dn.n = ngx; dn.xq = P.Hq; dn.bounds = P.bounds + n + 1 + g2 * (MMQ_GROUP + 1);
                                    dn.ids = P.ident; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = P.Dm + r0 * N;
                                    dn.ld_dst = N;
                                    P.run_ctx->run(dn, ps);
                                    if (P.out_pipe && nr > 0) {   // this group's rows go back while the next group computes
                                        cudaEventRecord(P.ev_grp[g2], ps);
                                        cudaStreamWaitEvent(P.s_out, P.ev_grp[g2], 0);
                                        cudaMemcpyPeerAsync(m.Dm + (size_t) (rows_local + r0) * N, prevd, P.Dm + (size_t) r0 * N,
                                                            P.dev, (size_t) nr * N * 4, P.s_out);
                                    }
                                }
                            }
                            pe.mark(kPeMoeOut, ps);
                            if (P.sums) {   // the sums go back: T x N
                                if (P.f16) {
                                    sums_to_f16(P.sum, P.sum16, T * N, ps);
                                    cudaMemcpyAsync(P.host_sum16, P.sum16, (size_t) T * N * 2, cudaMemcpyDeviceToHost, ps);
                                } else {
                                    cudaMemcpyAsync(P.host_sum, P.sum, (size_t) T * N * 4, cudaMemcpyDeviceToHost, ps);
                                }
                                cudaEventRecord(P.ev_done, ps);
                                P.out_pending = true;
                            } else if (P.out_pipe) {
                                cudaEventRecord(P.ev_done, P.s_out);
                                P.out_pending = true;
                            } else {
                                cudaMemcpyPeerAsync(m.Dm + (size_t) rows_local * N, prevd, P.Dm, P.dev, (size_t) rows_peer * N * 4, ps);
                                cudaEventRecord(P.ev_done, ps);
                            }
                            pe.mark(kPeIdle, ps);
                            cudaSetDevice(prevd);
                            ++P.layers;
                            P.experts += (int64_t) n;
                            P.rows += rows_peer;
                        }
                        if (ps_on) {   // multi-GPU: this layer's peer-ring entries the routing did not pick give their slots back
                            int pd = 0;
                            cudaGetDevice(&pd);
                            cudaSetDevice(m.pp->dev);
                            p_release_to(l, (int32_t) m.g->n_expert, m.pp->s);
                            cudaSetDevice(pd);
                        }
                        // SLENDER_PREFILL_GROUP_GATHER=0: one gather, one wait and one record per expert.
                        static const bool group_env = [] {
                            const char* v = std::getenv("SLENDER_PREFILL_GROUP_GATHER");
                            return v == nullptr || std::atoi(v) != 0;
                        }();
                        const bool group_gather = group_env && stream_all && use_mmq && lay.native &&
                                                  MMQ_GROUP <= mmq::kGatherGroupMax;
                        // The staged walk (a short prompt) groups too, resident and staged experts alike: its ring is
                        // then STAGE_GRP slots, two groups, and it stages no further ahead than the open group allows,
                        // so a group's staged slots stay unread-over until its flush (one wait on the last copy, one
                        // event releasing them all, as in the streamed walk).
                        const bool group_resident = group_env && !stream_all && (use_mmq || fz_staged || exl3_staged) && lay.native &&
                                                    MMQ_GROUP <= mmq::kGatherGroupMax;
                        const bool gg_now = group_gather || group_resident;
                        const int stage_n = group_resident ? STAGE_GRP : STAGE;
                        // Stage ahead: the copy stream moves blobs host -> device while the compute stream works.
                        int stage_next = 0;
                        std::vector<int> stage_of(order.size(), -1);
                        // the unpinned ones are copied to pinned buffers by the stager's threads, in this order
                        std::vector<int> job_of(order.size(), -1);
                        if (!stream_all) {
                            std::vector<Stager::Job> js;
                            for (size_t j = 0; j < order.size(); ++j) {
                                const int32_t e = order[j];
                                if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                                if (p2p_pool_active && m.p2p_pool->has_peer_expert(l, e)) continue;   // MG16: direct P2P blob pull
                                if (m.src->pinned(l, e)) continue;
                                job_of[j] = (int) js.size();
                                if (m.src->transient(l, e)) {   // CS-T: copied by the source
                                    js.push_back({nullptr, (size_t) lay.blob_bytes(l, e), m.src, (int32_t) l, e});
                                    continue;
                                }
                                const uint8_t* b = m.src->blob_stable(l, e);
                                if (!b) { err = "prefill: expert source has no blob"; return false; }
                                js.push_back({b, (size_t) lay.blob_bytes(l, e)});
                            }
                            if (m.warmer) {
                                std::vector<int64_t> cur;
                                for (size_t j = 0; j < order.size(); ++j)
                                    if (job_of[j] >= 0) cur.push_back(order[j]);
                                m.warm_prev[(size_t) l] = cur;
                                m.warmer->submit(l, std::move(cur));
                                if (l + 1 < m.g->n_layers) {
                                    std::vector<int64_t> nxt;
                                    for (int64_t e : m.warm_prev[(size_t) (l + 1)]) {
                                        if (m.host_res && m.cache && m.host_res[(size_t) (l + 1) * m.g->n_expert + e] >= 0)
                                            continue;
                                        if (m.src->pinned(l + 1, (int32_t) e)) continue;
                                        nxt.push_back(e);
                                    }
                                    m.warmer->submit(l + 1, std::move(nxt));
                                }
                            }
                            m.stager->start(std::move(js));
                        }
                        StagerDone stager_done{stream_all ? nullptr : m.stager.get()};
                        auto stage_one = [&](size_t j) -> bool {
                            const int32_t e = order[j];
                            const bool resident = m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                            if (resident) return true;
                            const int sl = stage_next;
                            stage_next = (stage_next + 1) % stage_n;
                            const auto th = Clock::now();
                            const size_t bsz = (size_t) lay.blob_bytes(l, e);
                            if (p2p_pool_active && m.p2p_pool->has_peer_expert(l, e)) {
                                if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0);
                                if (!m.p2p_pool->copy_blob_p2p(l, e, m.stage_dev[sl], bsz, m.copy)) {
                                    err = "prefill: direct P2P peer blob copy failed";
                                    return false;
                                }
                                ++stats_.experts_dma;
                            } else {
                            const bool pinned = m.src->pinned(l, e);   // pinned: never transient
                            const uint8_t* b = pinned ? m.src->blob_stable(l, e) : nullptr;
                            if (pinned && !b) { err = "prefill: expert source has no blob"; return false; }
                            if (pinned) {
                                // DMA straight from the page-locked arena: the copy stream only waits for the slot
                                if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0);
                                cudaMemcpyAsync(m.stage_dev[sl], b, bsz, cudaMemcpyHostToDevice, m.copy);
                                ++stats_.experts_dma;
                            } else {
                                // copied to a pinned buffer by the stager (waits only if it is behind), then DMA
                                const uint8_t* hb = m.stager->wait(job_of[j]);
                                if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0);
                                cudaMemcpyAsync(m.stage_dev[sl], hb, bsz, cudaMemcpyHostToDevice, m.copy);
                                m.stager->issued_one(job_of[j], m.copy);
                            }
                            }
                            cudaEventRecord(m.copied[sl], m.copy);
                            m.stage_live[sl] = true;
                            stage_of[j] = sl;
                            stats_.ms_experts_host += ms_since(th);
                            ++stats_.experts_streamed;
                            return true;
                        };
                        // In the streamed walk an MMQ group is gathered in ONE launch, after ONE wait on its last
                        // streamed copy (the copy stream is in order), and its ring slots are released by ONE event.  A
                        // wait and a record per expert put ~10 us of GPU bubble each on the compute stream under WDDM
                        // (226 ms of a 32K prompt on an NVFP4 pack).  The same bytes into the same group slots.  A ring
                        // entry the routing skipped inside an open group first gathers what the group holds so far
                        // (`flush`), so no more than a group's entries are ever held back from the issuer.
                        // SLENDER_PREFILL_GROUP_GATHER=0: one gather, one wait and one record per expert.
                        mmq::GatherGroup gg;
                        int gg_slots[MMQ_GROUP];
                        size_t gg_ents[MMQ_GROUP];   // the streamed walk: their entries (wait_copied)
                        int gg_nslots = 0;   // ring slots gathered by the next flush
                        size_t cur_entry = 0;   // the streamed walk: the entry compute() is given
                        // P4-SMALL (fz_staged): open batch of expert pointers and native geometry; tables built once
                        // via fused::group_bounds before the walk, then batches close at kMaxBatch experts, MMQ_GROUP
                        // staged ring slots, or the layer's last expert.
                        fused::Batch fz_b;
                        size_t fz_j0 = 0;
                        fused::NativeGeom fz_geom{};
                        if (fz_staged) {
                            const auto& f = lay.fmt[(size_t) l];
                            fz_geom = fused::NativeGeom{f.gu_type, f.d_type, f.gu_row, f.d_row, f.up_off, f.down_off, (int) N, (int) FF};
                        }
                        // SLENDER_MMQ_PTR_TABLE / SLENDER_MMQ_DIRECT: resident and staged (!stream_all) experts read in
                        // place through pointer tables (zero D2D gather copies); any expert that cannot be read in
                        // place falls back to compact gather slots 0..ns-1.
                        const bool direct = use_mmq && lay.native && m.cache && mmq_plan(m.device).direct[(size_t) l] && !wmma_l;
                        mmq::WeightTab tgu, td;
                        mmq::GuardTab gd;
                        int ns = 0;
                        int direct_slots[MMQ_GROUP];
                        size_t direct_ents[MMQ_GROUP];
                        int direct_nslots = 0;
                        // `zero`: the MMQ tail zeroed after the gathered experts (the group's last flush); a direct
                        // group's tail is zeroed by prep_group
                        auto flush = [&](size_t zero) {
                            if (gg.n <= gg.first) return;
                            const auto& f = lay.fmt[(size_t) l];
                            if (gg_nslots > 0) {   // the copies land in order: the last one covers the others
                                pt.mark(kPfWaitCopy, cs);
                                wait_copied(gg_ents[gg_nslots - 1], (size_t) gg_slots[gg_nslots - 1]);
                                pt.mark(kPfDequant, cs);
                            }
#if SLENDER_EXPERT_NIBBLE_BUILT
                            if (nib_l.on) {   // the GGUF blocks rebuilt from the 4-bit slots: the bytes the copy gives
                                if (const int rc = core::nibble::gather_gguf(nib_l, gg.blob, gg.first, gg.n, m.grp_gu, mmq_gub,
                                                                             m.grp_d, mmq_db, zero, m.cs); rc != 0)
                                    core::nibble::fatal(l, "the prompt path's group gather", cudaGetErrorString((cudaError_t) rc));
                            } else
#endif
                            // NVFP4: each expert's scales go next to its group slot in the same launch
                            if (!mmq::gather_native_group(gg, f.up_off, mmq_gub / 2, f.down_off, mmq_db, m.grp_gu, mmq_gub,
                                                          m.grp_d, mmq_db, m.cs, f.tail_off,
                                                          f.tail_off ? m.grp_tail : nullptr, zero)) {
                                for (int i = gg.first; i < gg.n; ++i) {   // not 16-byte aligned: one at a time
                                    const uint8_t* b = gg.blob[i];
                                    mmq::gather_native(b, b + f.up_off, mmq_gub / 2, b + f.down_off, mmq_db,
                                                       m.grp_gu + i * mmq_gub, m.grp_d + i * mmq_db, m.cs,
                                                       f.tail_off ? b + f.tail_off : nullptr,
                                                       f.tail_off ? m.grp_tail + i * 4 : nullptr, i + 1 == gg.n ? zero : 0);
                                }
                            }
                            if (gg_nslots > 0) {
                                const int rel = gg_slots[gg_nslots - 1];
                                cudaEventRecord(m.used[rel], m.cs);
                                for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
                            }
                            gg_nslots = 0;
                            gg.first = gg.n;
                        };
                        // one expert's products from its blob on the device; `slot` (a ring slot, or -1 for a resident
                        // expert) is released once the blob is read; `cslot`: the expert-cache slot the blob is in (-1:
                        // a ring slot or the peer's), which SLENDER_MMQ_DIRECT reads in place
                        auto compute = [&](size_t j, const uint8_t* blob_dev, int slot, int32_t cslot) -> bool {
                            const int32_t e = order[j];
#if SLENDER_EXPERT_NIBBLE_BUILT
                            if (nib_l.on && (!use_mmq || direct || wmma_l || cslot < 0 || !lay.native ||
                                             mmq_gub != (size_t) core::nibble::kRows * nib_l.raw_gu_row ||
                                             mmq_db != nib_l.down_bytes))
                                core::nibble::fatal(l, "the prompt path",
                                                    !use_mmq ? "no MMQ for the layer (the FP16 path dequantizes GGUF blocks)"
                                                    : direct ? "SLENDER_MMQ_DIRECT reads the slots in place"
                                                    : wmma_l ? "the WMMA tiles read GGUF blocks"
                                                    : cslot < 0 ? "an expert not in this GPU's slots (streamed or the peer's)"
                                                                : "the MMQ group buffers are not the blob's [gate | up] and down");
#endif
                            pt.mark(kPfDequant, cs);
                            if (fz_staged || exl3_staged) {   // P4-SMALL / P2A: batch experts in place (VRAM slot or staging ring slot)
                                fz_b.blob[j - fz_j0] = blob_dev;
                                if (slot >= 0) { gg_ents[gg_nslots] = cur_entry; gg_slots[gg_nslots++] = slot; }
                                const size_t max_b = exl3_staged ? (size_t) slender::kernels::kExl3PrefillMaxBatch : (size_t) fused::kMaxBatch;
                                const int max_gg = group_resident ? MMQ_GROUP : 1;
                                if (j + 1 - fz_j0 < max_b && gg_nslots < max_gg && j + 1 < order.size()) return true;
                                if (gg_nslots > 0) {   // copies on m.copy land in order: waiting on the last covers the batch
                                    pt.mark(kPfWaitCopy, cs);
                                    wait_copied(gg_ents[gg_nslots - 1], (size_t) gg_slots[gg_nslots - 1]);
                                }
                                fz_b.e0 = (int) fz_j0;
                                fz_b.e1 = (int) (j + 1);
                                pt.mark(kPfGemmGU, cs);
                                if (exl3_staged) {
                                    slender::kernels::Exl3PrefillBatch eb;
                                    eb.e0 = fz_b.e0;
                                    eb.e1 = fz_b.e1;
                                    eb.keep_unrotated_h = moe_lora_down;
                                    if (ds_staged) {
                                        eb.scatter_acc = m.bo;
                                        eb.scatter_tok = m.src_dev;
                                        eb.scatter_w = m.row_w;
                                    }
                                    std::memcpy(eb.blob, fz_b.blob, (size_t) (eb.e1 - eb.e0) * sizeof(const uint8_t*));
                                    slender::kernels::exl3_prefill_experts(
                                        eb, (int) order.size(), rows_local, N, FF, 0,
                                        m.GU, m.mixed_h, m.src_dev, m.Hh, m.Dm, m.cs);
#if defined(SLENDER_HAVE_LORA)
                                    if (moe_lora_down) {
                                        slender::kernels::lora_moe_prefill_add(
                                            m.Hh, true, m.pf_lora_eids + eb.e0,
                                            m.pf_lora_eids + order.size() + eb.e0,
                                            eb.e1 - eb.e0, *ll_moe->moe.down, m.Dm, (int) FF, (int) N, m.cs,
                                            nullptr, 1, 0, 0);
                                    }
#endif
                                } else if (lay.has_cold(l)) {
#if defined(SLENDER_HAVE_LORA)
                                    core::MoePrefillLora fz_lora_desc{};
                                    const void* fz_lora_ptr = nullptr;
                                    if (imma2_on && moe_lora_gu) {
                                        fz_lora_desc.gate = ll_moe->moe.gate;
                                        fz_lora_desc.up = ll_moe->moe.up;
                                        fz_lora_desc.down = ll_moe->moe.down;
                                        fz_lora_desc.expert_ids = m.pf_lora_eids;
                                        fz_lora_ptr = &fz_lora_desc;
                                    }
#else
                                    const void* fz_lora_ptr = nullptr;
#endif
                                    const int nt = lay.num_tiers(l);
                                    for (int ti = 0; ti < nt; ++ti) {
                                        const auto& tf = lay.tier_format(l, ti);
                                        const fused::NativeGeom ng{tf.gu_type, tf.d_type, tf.gu_row, tf.d_row, tf.up_off, tf.down_off, (int) N, (int) FF};
                                        fused::Batch bt;
                                        bt.e0 = fz_b.e0;
                                        bt.e1 = fz_b.e1;
                                        if (ds_staged) {
                                            bt.scatter_acc = m.bo;
                                            bt.scatter_tok = m.src_dev;
                                            bt.scatter_w = m.row_w;
                                        }
                                        bool any_t = false;
                                        for (int idx = fz_b.e0; idx < fz_b.e1; ++idx) {
                                            const bool match = (int) lay.expert_tier(l, order[(size_t) idx]) == ti;
                                            bt.blob[idx - fz_b.e0] = match ? fz_b.blob[idx - fz_b.e0] : nullptr;
                                            any_t = any_t || match;
                                        }
                                        if (any_t) {
                                            if (imma2_on)
                                                imma2::experts_native(bt, ng, (int) order.size(), T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs, fz_lora_ptr);
                                            else
                                                fused::experts_native(bt, ng, (int) order.size(), T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                                        }
                                    }
                                } else {
#if defined(SLENDER_HAVE_LORA)
                                    core::MoePrefillLora fz_lora_desc{};
                                    const void* fz_lora_ptr = nullptr;
                                    if (imma2_on && moe_lora_gu) {
                                        fz_lora_desc.gate = ll_moe->moe.gate;
                                        fz_lora_desc.up = ll_moe->moe.up;
                                        fz_lora_desc.down = ll_moe->moe.down;
                                        fz_lora_desc.expert_ids = m.pf_lora_eids;
                                        fz_lora_ptr = &fz_lora_desc;
                                    }
#else
                                    const void* fz_lora_ptr = nullptr;
#endif
                                    if (ds_staged) {
                                        fz_b.scatter_acc = m.bo;
                                        fz_b.scatter_tok = m.src_dev;
                                        fz_b.scatter_w = m.row_w;
                                    }
                                    if (imma2_on)
                                        imma2::experts_native(fz_b, fz_geom, (int) order.size(), T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs, fz_lora_ptr);
                                    else
                                        fused::experts_native(fz_b, fz_geom, (int) order.size(), T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                                }
#if defined(SLENDER_HAVE_LORA)
                                if (!exl3_staged && moe_lora_down) {
                                    const int32_t* fz_bnd = use_mmq ? (m.bounds_dev + fz_b.e0)
                                                                    : (m.pf_lora_eids + order.size() + fz_b.e0);
                                    if (imma2_on) {
                                        slender::kernels::lora_moe_prefill_add_imma2(
                                            m.H, true, m.pf_lora_eids + fz_b.e0, fz_bnd,
                                            fz_b.e1 - fz_b.e0, *ll_moe->moe.down, m.Dm, (int) FF, (int) N, m.cs,
                                            nullptr, 1, 0, 0);
                                    } else {
                                        const auto hk = (fused::act_bytes(1, 64) == 64u * sizeof(uint16_t))
                                                            ? slender::kernels::LoraXKind::F16
                                                            : slender::kernels::LoraXKind::FusedI8_80B;
                                        slender::kernels::lora_moe_prefill_add_kind(
                                            m.H, hk, m.pf_lora_eids + fz_b.e0, fz_bnd,
                                            fz_b.e1 - fz_b.e0, *ll_moe->moe.down, m.Dm, (int) FF, (int) N, m.cs,
                                            nullptr, 1, 0, 0);
                                    }
                                }
#endif
                                if (gg_nslots > 0) {   // staged blobs read: one event releases all ring slots of this batch
                                    const int rel = gg_slots[gg_nslots - 1];
                                    cudaEventRecord(m.used[rel], m.cs);
                                    for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
                                }
                                gg_nslots = 0;
                                fz_j0 = j + 1;
                                return true;
                            }
                            if (use_mmq) {
                                // gather the expert into its group slot (GGUF blocks, unchanged or converted)
                                const size_t q = j % MMQ_GROUP;
                                // the group's last expert also zeroes the MMQ tail after its slot (see MMQ_TAIL)
                                const bool last_of_group = q + 1 == MMQ_GROUP || j + 1 == order.size();
                                if (direct) {
                                    const auto& f = lay.fmt[(size_t) l];
                                    const uint32_t d_over = mmq_plan(m.device).d_over[(size_t) l];
                                    const bool align16 = ((uintptr_t) blob_dev | (uintptr_t) f.down_off) % 16 == 0;
                                    bool in_place_ok = false;
                                    uint8_t* gp = nullptr;
                                    if (align16) {
                                        if (cslot >= 0) {
                                            if (d_over == 0) {
                                                in_place_ok = true;
                                            } else {
                                                gp = m.cache->slot_tail(cslot, f.bytes, d_over);
                                                in_place_ok = gp != nullptr;
                                            }
                                        } else if (!stream_all && slot >= 0) {
                                            // Staged walk ring slot: read in place without D2D gather copy (each slot is MAXBLOB() bytes).
                                            if (d_over == 0) {
                                                in_place_ok = true;
                                            } else if (f.bytes + d_over <= (size_t) MAXBLOB()) {
                                                gp = const_cast<uint8_t*>(blob_dev) + f.bytes;
                                                in_place_ok = true;
                                            }
                                        }
                                    }
                                    if (in_place_ok) {   // read in place (VRAM slot or staged ring slot)
                                        tgu.p[q] = blob_dev;
                                        td.p[q] = blob_dev + f.down_off;
                                        if (gp != nullptr) gd.p[gd.n++] = gp;
                                        if (slot >= 0) { direct_ents[direct_nslots] = cur_entry; direct_slots[direct_nslots++] = slot; }
                                        ++stats_.experts_direct;
                                    } else {
                                        const int c = ns++;
                                        tgu.p[q] = m.grp_gu + (size_t) c * mmq_gub;
                                        td.p[q] = m.grp_d + (size_t) c * mmq_db;
                                        if (gg_now) {
                                            gg.blob[c] = blob_dev;
                                            gg.n = c + 1;
                                            if (slot >= 0) { gg_ents[gg_nslots] = cur_entry; gg_slots[gg_nslots++] = slot; }
                                        } else {
                                            mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gub / 2, blob_dev + f.down_off,
                                                               mmq_db, m.grp_gu + (size_t) c * mmq_gub,
                                                               m.grp_d + (size_t) c * mmq_db, m.cs);
                                        }
                                        if (slot >= 0 && !gg_now) { cudaEventRecord(m.used[slot], m.cs); m.used_of[slot] = slot; }
                                    }
                                    if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
                                    if (gg_now) {   // also when the last entry was direct (a no-op without gathers)
                                        flush(0);
                                        gg = mmq::GatherGroup{};
                                    }
                                    if (direct_nslots > 0) {   // in-place staged ring slots: wait on last copy before MMQ reads them
                                        pt.mark(kPfWaitCopy, cs);
                                        wait_copied(direct_ents[direct_nslots - 1], (size_t) direct_slots[direct_nslots - 1]);
                                    }
                                } else {
                                if (gg_now) {
                                    gg.blob[q] = blob_dev;
                                    gg.n = (int) q + 1;
                                    if (slot >= 0) { gg_ents[gg_nslots] = cur_entry; gg_slots[gg_nslots++] = slot; }
                                    if (!last_of_group) return true;
                                    flush(MMQ_TAIL);
                                    gg = mmq::GatherGroup{};
                                } else if (lay.native) {
                                    const auto& f = lay.fmt[(size_t) l];
#if SLENDER_EXPERT_NIBBLE_BUILT
                                    if (nib_l.on) {   // as the group gather (flush), one expert at its group position q
                                        const uint8_t* one[mmq::kGatherGroupMax] = {};
                                        one[q] = blob_dev;
                                        if (const int rc = core::nibble::gather_gguf(nib_l, one, (int) q, (int) q + 1, m.grp_gu,
                                                                                     mmq_gub, m.grp_d, mmq_db,
                                                                                     last_of_group ? MMQ_TAIL : 0, m.cs); rc != 0)
                                            core::nibble::fatal(l, "the prompt path's gather", cudaGetErrorString((cudaError_t) rc));
                                    } else
#endif
                                    // NVFP4: this expert's scales go next to its group slot in the same launch
                                    mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gub / 2, blob_dev + f.down_off,
                                                       mmq_db, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs,
                                                       f.tail_off ? blob_dev + f.tail_off : nullptr,
                                                       f.tail_off ? m.grp_tail + q * 4 : nullptr, last_of_group ? MMQ_TAIL : 0);
                                } else {
                                    mmq::gather_slender_q2(blob_dev, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs);
                                    if (last_of_group) {
                                        cudaMemsetAsync(m.grp_gu + (size_t) (q + 1) * mmq_gub, 0, MMQ_TAIL, m.cs);
                                        cudaMemsetAsync(m.grp_d + (size_t) (q + 1) * mmq_db, 0, MMQ_TAIL, m.cs);
                                    }
                                }
                                if (slot >= 0 && !gg_now) { cudaEventRecord(m.used[slot], m.cs); m.used_of[slot] = slot; }
                                if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
                                }
                                // the group's products: gate/up, swiglu, the group's H to q8_1, down
                                const size_t j0 = j - q, g = j0 / MMQ_GROUP, n = order.size();
                                const int ngx = (int) (q + 1);
                                if (m.group_cap > 0) {
                                    // SLENDER_PF_GROUP_SCRATCH: GU / H / Hq hold this range's rows only (the same
                                    // products: gate/up writes its absolute rows at GU - ra; SwiGLU, the q8_1 copy and
                                    // down read them from 0)
                                    const MoeRange whole{(int32_t) j0, (int32_t) (j + 1), (int32_t) (n + 1 + g * (MMQ_GROUP + 1))};
                                    const int32_t s0 = m.sub_first[g];
                                    const size_t nsub = s0 < 0 ? 1 : (size_t) [&] { size_t c = 0; while (s0 + c < m.sub.size() && (size_t) m.sub[s0 + c].a < j + 1) ++c; return c; }();
                                    if (direct) {
                                        mmq::prep_group(gd, mmq_plan(m.device).d_over[(size_t) l],
                                                        ns ? m.grp_gu + (size_t) ns * mmq_gub : nullptr,
                                                        ns ? m.grp_d + (size_t) ns * mmq_db : nullptr, MMQ_TAIL, m.cs);
                                    }
                                    for (size_t si = 0; si < nsub; ++si) {
                                        const MoeRange rg = s0 < 0 ? whole : MoeRange{m.sub[s0 + si].a, m.sub[s0 + si].b, m.sub[s0 + si].rel};
                                        const int64_t ra = m.bounds_host[rg.a], nra = m.bounds_host[rg.b] - ra;
                                        if (nra <= 0) continue;
                                        if (nra > m.group_cap) {
                                            err = "prefill: SLENDER_PF_GROUP_SCRATCH: a range of " + std::to_string(nra) +
                                                  " rows passes the scratch's " + std::to_string(m.group_cap);
                                            return false;
                                        }
                                        const int nx = rg.b - rg.a;
                                        const size_t eo = (size_t) (rg.a - (int32_t) j0);   // the range's first slot in the group
                                        mmq::WeightTab tgu_sub, td_sub;
                                        if (direct) {
                                            for (int ki = 0; ki < nx; ++ki) {
                                                tgu_sub.p[ki] = tgu.p[eo + (size_t) ki];
                                                td_sub.p[ki] = td.p[eo + (size_t) ki];
                                            }
                                        }
                                        int64_t maxr = 0;
                                        for (int32_t i = rg.a; i < rg.b; ++i) maxr = (std::max)(maxr, (int64_t) m.cnt[(size_t) order[(size_t) i]]);
                                        pt.mark(kPfGemmGU, cs);
                                        mmq::Product gu;
                                        gu.w = m.grp_gu + eo * mmq_gub; gu.type = mmq_gt; gu.w_rows = FF2; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                        gu.n = nx; gu.xq = m.Xq; gu.bounds = m.bounds_dev + rg.a; gu.ids = m.ids_identity;
                                        gu.total_rows = T * K; gu.max_rows = maxr; gu.dst = m.GU - ra * FF2; gu.ld_dst = FF2;
                                        gu.y_scale = mmq::fp4_activations(mmq_gt) ? m.Xscale : nullptr;
                                        if (direct) gu.tab = &tgu_sub;
                                        m.mmq_ctx->run(gu, m.cs);
#if defined(SLENDER_HAVE_LORA)
                                        if (moe_lora_l) {
                                            const int col_st = lay.native ? 1 : 2;
                                            const int up_off = lay.native ? (int) FF : 1;
                                            if (ll_moe->moe.gate)
                                                slender::kernels::lora_moe_prefill_add(m.mixed, false, m.pf_lora_eids + rg.a, m.bounds_dev + rg.a,
                                                                                      nx, *ll_moe->moe.gate, m.GU, (int) N, (int) FF2, m.cs,
                                                                                      m.src_dev, col_st, 0, (int) ra);
                                            if (ll_moe->moe.up)
                                                slender::kernels::lora_moe_prefill_add(m.mixed, false, m.pf_lora_eids + rg.a, m.bounds_dev + rg.a,
                                                                                      nx, *ll_moe->moe.up, m.GU + up_off, (int) N, (int) FF2, m.cs,
                                                                                      m.src_dev, col_st, 0, (int) ra);
                                        }
#endif
                                        const bool scaled_l = lay.native && lay.fmt[(size_t) l].tail_off != 0;
                                        const bool sq = !moe_lora_l && mmq_swiglu_quant_enabled() && !had_d && (FF % 4) == 0 && mmq::swiglu_quant_ok(mmq_dt);
                                        if (sq) {
                                            pt.mark(kPfGemmD, cs);
                                            if (scaled_l)
                                                mmq::swiglu_scaled_quant(m.GU, m.Hq, mmq_dt, nra, FF, m.bounds_dev + rg.a, nx, m.grp_tail + eo * 4, ra, m.cs);
                                            else
                                                mmq::swiglu_quant(m.GU, m.Hq, mmq_dt, nra, FF, !lay.native, m.cs);
                                        } else {
                                            if (scaled_l)
                                                mmq::swiglu_scaled(m.GU, m.H, nra, FF, m.bounds_dev + rg.a, nx, m.grp_tail + eo * 4, ra, m.cs);
                                            else
                                                mmq::swiglu(m.GU, m.H, nra, FF, !lay.native, m.cs);
                                            if (had_d)   // per row, as the whole group's path
                                                slender::kernels::hadamard_rows(m.H, m.H, nra, FF, had_block, had_sh, m.cs);
                                            pt.mark(kPfGemmD, cs);
                                            mmq::quantize(m.H, nullptr, m.Hq, mmq_dt, FF, FF, nra, m.cs, m.Hscale);
                                        }
                                        mmq::Product dn;
                                        dn.w = m.grp_d + eo * mmq_db; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = FF; dn.expert_bytes = mmq_db;
                                        dn.n = nx; dn.xq = m.Hq; dn.bounds = m.bounds_dev + rg.rel;
                                        dn.ids = m.ids_identity; dn.total_rows = nra; dn.max_rows = maxr; dn.dst = m.Dm + ra * N;
                                        dn.ld_dst = N;
                                        dn.y_scale = mmq::fp4_activations(mmq_dt) ? m.Hscale : nullptr;
                                        if (direct) dn.tab = &td_sub;
                                        m.mmq_ctx->run(dn, m.cs);
#if defined(SLENDER_HAVE_LORA)
                                        if (moe_lora_l && ll_moe->moe.down) {
                                            slender::kernels::lora_moe_prefill_add(m.H, false, m.pf_lora_eids + rg.a, m.bounds_dev + rg.rel,
                                                                                  nx, *ll_moe->moe.down, m.Dm + ra * N, (int) FF, (int) N, m.cs,
                                                                                  nullptr, 1, 0, 0);
                                        }
#endif
                                        if (lay.native && lay.fmt[(size_t) l].tail_off)
                                            mmq::down_row_scales(m.row_sd + ra, dn.bounds, nx, m.grp_tail + eo * 4, nra, m.cs);
                                    }
                                    if (direct) {
                                        if (direct_nslots > 0) {
                                            const int rel = direct_slots[direct_nslots - 1];
                                            cudaEventRecord(m.used[rel], m.cs);
                                            for (int di = 0; di < direct_nslots; ++di) m.used_of[direct_slots[di]] = rel;
                                            direct_nslots = 0;
                                        }
                                        tgu = mmq::WeightTab{};
                                        td = mmq::WeightTab{};
                                        gd = mmq::GuardTab{};
                                        ns = 0;
                                    }
                                    return true;
                                }
                                const int64_t r0 = m.bounds_host[j0], nr = m.bounds_host[j + 1] - r0;
                                int64_t maxr = 0;
                                for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order[i]]);
                                pt.mark(kPfGemmGU, cs);
                                if (wmma_l) {   // pf_wmma: gate/up, SwiGLU to FP16, down - the group in 2 tile launches
                                    const int32_t* dnb = m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1);
                                    const bool ok1 = slender::kernels::gemm_iq_f16_grouped(
                                        mmq_gt, m.grp_gu, mmq_gub, (int) FF2, (int) N, m.Xs, (int) N, m.bounds_dev + j0, ngx,
                                        (int) maxr, m.GU, (int) FF2, m.cs);
#if defined(SLENDER_HAVE_LORA)
                                    if (moe_lora_l) {
                                        const int col_st = lay.native ? 1 : 2;
                                        const int up_off = lay.native ? (int) FF : 1;
                                        if (ll_moe->moe.gate)
                                            slender::kernels::lora_moe_prefill_add(m.mixed, false, m.pf_lora_eids + j0, m.bounds_dev + j0,
                                                                                  ngx, *ll_moe->moe.gate, m.GU, (int) N, (int) FF2, m.cs,
                                                                                  m.src_dev, col_st, 0, 0);
                                        if (ll_moe->moe.up)
                                            slender::kernels::lora_moe_prefill_add(m.mixed, false, m.pf_lora_eids + j0, m.bounds_dev + j0,
                                                                                  ngx, *ll_moe->moe.up, m.GU + up_off, (int) N, (int) FF2, m.cs,
                                                                                  m.src_dev, col_st, 0, 0);
                                    }
#endif
                                    swiglu_split_f16(m.GU + r0 * FF2, m.Hh + r0 * FF, nr, (int) FF, !lay.native, m.cs);
                                    if (had_d)   // APR: folded down weights take H (s * h), rotated in fp16 storage as the FP16 path does
                                        slender::kernels::hadamard_rows_f16(m.Hh + r0 * FF, nr, (int) FF, had_block, had_sh, m.cs);
                                    pt.mark(kPfGemmD, cs);
                                    const bool ok2 = slender::kernels::gemm_iq_f16_grouped(
                                        mmq_dt, m.grp_d, mmq_db, (int) N, (int) FF, m.Hh + r0 * FF, (int) FF, dnb, ngx, (int) maxr,
                                        m.Dm + r0 * N, (int) N, m.cs);
#if defined(SLENDER_HAVE_LORA)
                                    if (moe_lora_l && ll_moe->moe.down) {
                                        slender::kernels::lora_moe_prefill_add(m.Hh + r0 * FF, true, m.pf_lora_eids + j0, dnb,
                                                                              ngx, *ll_moe->moe.down, m.Dm + r0 * N, (int) FF, (int) N, m.cs,
                                                                              nullptr, 1, 0, 0);
                                    }
#endif
                                    if (!ok1 || !ok2) { err = "prefill: the WMMA expert tiles could not launch"; return false; }
                                    return true;
                                }
                                if (direct) {
                                    // one launch: the direct experts' guards (their down over-read) and the zeroed tail
                                    // after the last gathered expert (see MMQ_TAIL)
                                    mmq::prep_group(gd, mmq_plan(m.device).d_over[(size_t) l],
                                                    ns ? m.grp_gu + (size_t) ns * mmq_gub : nullptr,
                                                    ns ? m.grp_d + (size_t) ns * mmq_db : nullptr, MMQ_TAIL, m.cs);
                                }
                                mmq::Product gu;
                                gu.w = m.grp_gu; gu.type = mmq_gt; gu.w_rows = FF2; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                gu.n = ngx; gu.xq = m.Xq; gu.bounds = m.bounds_dev + j0; gu.ids = m.ids_identity;
                                gu.total_rows = T * K; gu.max_rows = maxr; gu.dst = m.GU; gu.ld_dst = FF2;
                                gu.y_scale = mmq::fp4_activations(mmq_gt) ? m.Xscale : nullptr;
                                if (direct) gu.tab = &tgu;
                                m.mmq_ctx->run(gu, m.cs);
#if defined(SLENDER_HAVE_LORA)
                                if (moe_lora_l) {
                                    const int col_st = lay.native ? 1 : 2;
                                    const int up_off = lay.native ? (int) FF : 1;
                                    if (ll_moe->moe.gate)
                                        slender::kernels::lora_moe_prefill_add(m.mixed, false, m.pf_lora_eids + j0, m.bounds_dev + j0,
                                                                              ngx, *ll_moe->moe.gate, m.GU, (int) N, (int) FF2, m.cs,
                                                                              m.src_dev, col_st, 0, 0);
                                    if (ll_moe->moe.up)
                                        slender::kernels::lora_moe_prefill_add(m.mixed, false, m.pf_lora_eids + j0, m.bounds_dev + j0,
                                                                              ngx, *ll_moe->moe.up, m.GU + up_off, (int) N, (int) FF2, m.cs,
                                                                              m.src_dev, col_st, 0, 0);
                                }
#endif
                                static const bool sq_dbg_nan = std::getenv("SLENDER_DBG_NAN") != nullptr;
                                const bool scaled_l = lay.native && lay.fmt[(size_t) l].tail_off != 0;
                                const bool sq = !moe_lora_l && mmq_swiglu_quant_enabled() && !sq_dbg_nan && !had_d &&
                                                (FF % 4) == 0 && mmq::swiglu_quant_ok(mmq_dt);
                                if (sq) {
                                    pt.mark(kPfGemmD, cs);
                                    if (scaled_l)
                                        mmq::swiglu_scaled_quant(m.GU + r0 * FF2, m.Hq, mmq_dt, nr, FF, m.bounds_dev + j0, ngx,
                                                                 m.grp_tail, r0, m.cs);
                                    else
                                        mmq::swiglu_quant(m.GU + r0 * FF2, m.Hq, mmq_dt, nr, FF, !lay.native, m.cs);
                                } else {
                                    if (scaled_l)   // gate/up scales applied as read
                                        mmq::swiglu_scaled(m.GU + r0 * FF2, m.H + r0 * FF, nr, FF, m.bounds_dev + j0, ngx,
                                                           m.grp_tail, r0, m.cs);
                                    else
                                        mmq::swiglu(m.GU + r0 * FF2, m.H + r0 * FF, nr, FF, !lay.native, m.cs);
                                    if (had_d)
                                        slender::kernels::hadamard_rows(m.H + r0 * FF, m.H + r0 * FF, nr, FF, had_block, had_sh, m.cs);
                                    pt.mark(kPfGemmD, cs);
                                    mmq::quantize(m.H + r0 * FF, nullptr, m.Hq, mmq_dt, FF, FF, nr, m.cs, m.Hscale);
                                }
                                mmq::Product dn;
                                dn.w = m.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = FF; dn.expert_bytes = mmq_db;
                                dn.n = ngx; dn.xq = m.Hq; dn.bounds = m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1);
                                dn.ids = m.ids_identity; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = m.Dm + r0 * N;
                                dn.ld_dst = N;
                                dn.y_scale = mmq::fp4_activations(mmq_dt) ? m.Hscale : nullptr;
                                if (direct) dn.tab = &td;
                                m.mmq_ctx->run(dn, m.cs);
#if defined(SLENDER_HAVE_LORA)
                                if (moe_lora_l && ll_moe->moe.down) {
                                    slender::kernels::lora_moe_prefill_add(m.H + r0 * FF, false, m.pf_lora_eids + j0, dn.bounds,
                                                                          ngx, *ll_moe->moe.down, m.Dm + r0 * N, (int) FF, (int) N, m.cs,
                                                                          nullptr, 1, 0, 0);
                                }
#endif
                                if (lay.native && lay.fmt[(size_t) l].tail_off)   // s_down: applied by the combine
                                    mmq::down_row_scales(m.row_sd + r0, dn.bounds, ngx, m.grp_tail, nr, m.cs);
                                if (direct) {
                                    if (direct_nslots > 0) {
                                        const int rel = direct_slots[direct_nslots - 1];
                                        cudaEventRecord(m.used[rel], m.cs);
                                        for (int di = 0; di < direct_nslots; ++di) m.used_of[direct_slots[di]] = rel;
                                        direct_nslots = 0;
                                    }
                                    tgu = mmq::WeightTab{};
                                    td = mmq::WeightTab{};
                                    gd = mmq::GuardTab{};
                                    ns = 0;
                                }
                                return true;
                            }
                            const int q = (int) (j % DQ);
                            if (lay.native) {
                                // plan v0.3 P6 / Wave E3b: dequantize native GGUF or reconstruct EXL3 trellis blob to FP16
                                const auto& f = lay.expert_fmt(l, e);
                                if (slender::kernels::is_exl3_type(f.gu_type)) {
                                    slender::kernels::exl3_reconstruct_gu_interleaved_f16(blob_dev, f.n_embd, f.n_ff, m.dq_gu[q], m.cs);
                                    slender::kernels::exl3_reconstruct_down_f16(blob_dev, f.n_embd, f.n_ff, m.dq_d[q], m.cs);
                                } else {
                                    slender::kernels::iq_dequant_gu_f16(f.gu_type, f.eff_up_type(), blob_dev, blob_dev + f.up_off, f.n_ff, f.n_embd,
                                                                       m.dq_gu[q], m.cs,
                                                                       f.tail_off ? (const float*) (blob_dev + f.tail_off) : nullptr);
                                    slender::kernels::iq_dequant_f16(f.d_type, blob_dev + f.down_off, f.n_embd * f.n_ff, m.dq_d[q], m.cs,
                                                                    f.tail_off ? (const float*) (blob_dev + f.tail_off) + 2 : nullptr);
                                }
                            } else {
                                blob_dequant_f16(blob_dev, m.dq_gu[q], m.dq_d[q], m.cs);
                            }
                            if (slot >= 0) { cudaEventRecord(m.used[slot], m.cs); m.used_of[slot] = slot; }
                            const int64_t o0 = m.off[(size_t) e], ne = m.cnt[(size_t) e];
                            const bool single_buf = fp16_single_bufs(mmq_plan(m.device), m.device);
                            if (single_buf && moe_lora_l) {
                                err = "prefill: MoE LoRA requires full FP16 scratch buffers";
                                return false;
                            }
                            const int64_t row_cap = single_buf ? (std::max<int64_t>)(1, T) : ne;
                            for (int64_t s0 = 0; s0 < ne; s0 += row_cap) {
                                const int64_t sub_ne = (std::min)(row_cap, ne - s0);
                                const int64_t xs_o = o0 + s0;
                                const int64_t gu_o = single_buf ? 0 : xs_o;
                                pt.mark(kPfGemmGU, cs);
                                m.gemm.f16(m.Xs + xs_o * N, m.dq_gu[q], m.GU + gu_o * FF2, sub_ne, FF2, N);
#if defined(SLENDER_HAVE_LORA)
                                if (moe_lora_l) {
                                    const int32_t* fp16_bounds = m.pf_lora_eids + order.size();
                                    if (ll_moe->moe.gate)
                                        slender::kernels::lora_moe_prefill_add(m.Xs, true, m.pf_lora_eids + j, fp16_bounds + j,
                                                                              1, *ll_moe->moe.gate, m.GU, (int) N, (int) FF2, m.cs,
                                                                              nullptr, 2, 0, 0);
                                    if (ll_moe->moe.up)
                                        slender::kernels::lora_moe_prefill_add(m.Xs, true, m.pf_lora_eids + j, fp16_bounds + j,
                                                                              1, *ll_moe->moe.up, m.GU + 1, (int) N, (int) FF2, m.cs,
                                                                              nullptr, 2, 0, 0);
                                }
#endif
                                if (FF == 640) swiglu_interleaved(m.GU + gu_o * FF2, m.Hh + gu_o * FF, sub_ne, m.cs);
                                else swiglu_split_f16(m.GU + gu_o * FF2, m.Hh + gu_o * FF, sub_ne, (int) FF, true, m.cs);
                                // APR, deliberately in place on the fp16 H: hadamard_rows_f16 reads fp16, runs the
                                // butterflies in fp32 and rounds once on the store, so against an fp32 rotation the only
                                // extra error is the one fp16 rounding of the SwiGLU output before it (~2^-11 relative per
                                // value; the GEMM reads fp16 either way).  An fp32 rotation would need a T*K*FF float
                                // buffer (~200 MiB at an 8k chunk) or a fused SwiGLU + rotation kernel, for the fallback
                                // of types and builds without MMQ (the MMQ path rotates fp32 H).  native_expert_parity
                                // bounds the fp16 rotation against the float one at relative L1 error < 2e-3.  The
                                // gate/up input (Xs above) is handled the same way.
                                if (had_d) slender::kernels::hadamard_rows_f16(m.Hh + gu_o * FF, sub_ne, (int) FF, had_block, had_sh, m.cs);
                                pt.mark(kPfGemmD, cs);
                                m.gemm.f16(m.Hh + gu_o * FF, m.dq_d[q], m.Dm + xs_o * N, sub_ne, N, FF);
#if defined(SLENDER_HAVE_LORA)
                                if (moe_lora_l && ll_moe->moe.down) {
                                    const int32_t* fp16_bounds = m.pf_lora_eids + order.size();
                                    slender::kernels::lora_moe_prefill_add(m.Hh, true, m.pf_lora_eids + j, fp16_bounds + j,
                                                                          1, *ll_moe->moe.down, m.Dm, (int) FF, (int) N, m.cs,
                                                                          nullptr, 1, 0, 0);
                                }
#endif
                            }
                            return true;
                        };
                        if (ws_layer) {
                            // SLENDER_MMQ_WS: the layer's gate/up in one launch, H of all its rows in one pass, its down
                            // in one launch (no expert of the layer is staged or streamed: nothing to wait for or give
                            // back beyond what the walk would)
                            stats_.experts_resident += (int64_t) order.size();
                            pt.mark(kPfGemmGU, cs);
                            if (!ws::gate_up(wl, m.cs)) {   // the layer was taken because ws::faster said so
                                err = "prefill: the weight-stationary gate/up declined a layer it was picked for";
                                return false;
                            }
                            mmq::swiglu_quant(m.GU, m.Hq, mmq_dt, T * K, FF, !lay.native, m.cs);
                            pt.mark(kPfGemmD, cs);
                            ws::down(wl, m.cs);
                            if (stream_all && group_gather) give_back(consumed);
                        } else if (!stream_all) {
                            size_t staged = 0;
                            size_t pending = 0;
                            // P4-SMALL / P2A: build layer tables from routed experts' row bounds once; each batch reads its tiles from them
                            if (fz_staged && !order.empty()) fused::group_bounds(m.bounds_dev, (int) order.size(), m.GU, m.cs);
                            if (exl3_staged && !order.empty()) {
                                const size_t n_ord = order.size();
                                m.bounds_host.resize(n_ord + 1);
                                for (size_t bi = 0; bi < n_ord; ++bi) m.bounds_host[bi] = m.off[(size_t) order[bi]];
                                m.bounds_host[n_ord] = (int32_t) rows_local;
                                int32_t* exl3_bnd_dev = reinterpret_cast<int32_t*>(
                                    reinterpret_cast<uint8_t*>(m.GU) + exl3_grp_b);
                                if (m.up_ring.h2d(exl3_bnd_dev, m.bounds_host.data(), (n_ord + 1) * sizeof(int32_t), m.cs) != cudaSuccess) {
                                    err = "prefill: EXL3 staged bounds upload failed";
                                    return false;
                                }
                                slender::kernels::exl3_prefill_group_bounds(exl3_bnd_dev, (int) n_ord, m.GU, m.cs);
                            }
                            const bool stream_ahead = stream_ahead_enabled();
                            const size_t lookahead = group_resident ? (size_t) (STAGE_GRP - MMQ_GROUP - 1) : STAGE - 1;
                            const size_t max_pending = group_resident ? (size_t) (STAGE_GRP - MMQ_GROUP) : (size_t) STAGE;
                            for (size_t j = 0; j < order.size(); ++j) {
                                // Resident experts occupy no staging slot. Keep max_pending actual transfers ahead,
                                // and when grouped do not block on a next-group Stager job before flushing the open group.
                                const size_t j1 = group_resident
                                                      ? (std::min)(order.size(), (j / MMQ_GROUP + 1) * (size_t) MMQ_GROUP)
                                                      : order.size();
                                while (staged < order.size() &&
                                       (stream_ahead ? pending < max_pending : staged <= j + lookahead) &&
                                       (staged < j1 || job_of[staged] < 0)) {
                                    if (!stage_one(staged)) return false;
                                    if (stage_of[staged] >= 0) ++pending;
                                    ++staged;
                                }
                                const int32_t e = order[j];
                                if (stage_of[j] < 0) {
                                    ++stats_.experts_resident;
                                    if (!compute(j, m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]), -1,
                                                 m.host_res[(size_t) l * m.g->n_expert + e])) return false;
                                } else {
                                    if (!group_resident) {   // grouped: the flush waits once, on the group's last copy
                                        pt.mark(kPfWaitCopy, cs);
                                        cudaStreamWaitEvent(m.cs, m.copied[stage_of[j]], 0);
                                    }
                                    if (!compute(j, m.stage_dev[stage_of[j]], stage_of[j], -1)) return false;
                                    --pending;   // compute recorded the slot's release event before any reuse
                                }
                            }
                        } else {
                            // the streamed walk: this layer's entries [k, kend) in id order; an entry the routing did not
                            // pick only gives its slot back
                            size_t k = seq_start[(size_t) l];
                            const size_t kend = seq_start[(size_t) l + 1];
                            auto release_to = [&](int32_t e_stop) {
                                while (k < kend && seq[k].e < e_stop) {
                                    if (gg_nslots > 0) flush(0);   // the open group's slots get their event first
                                    const int sl = (int) (k % (size_t) m.ring);
                                    cudaEventRecord(m.used[sl], m.cs);
                                    m.used_of[sl] = sl;
                                    consumed = ++k;
                                    give_back(consumed);
                                }
                            };
                            for (size_t j = 0; j < order.size(); ++j) {
                                const int32_t e = order[j];
                                release_to(e);
                                if (k < kend && seq[k].e == e) {
                                    const int sl = (int) (k % (size_t) m.ring);
                                    wait_issued(k);
                                    if (!group_gather) {
                                        pt.mark(kPfWaitCopy, cs);
                                        wait_copied(k, (size_t) sl);
                                    }
                                    cur_entry = k;
                                    if (!compute(j, m.stage_dev[sl], sl, -1)) return false;
                                    consumed = ++k;
                                    if (!group_gather || gg_nslots == 0) give_back(consumed);   // its group was gathered
                                } else {
                                    const bool r0 = m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                                    const uint8_t* bp = r0 ? m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e])
                                                           : (m.pp && m.pp->peer ? m.pp->peer->slot_ptr(l, e) : nullptr);   // over the cap: P2P
                                    if (bp == nullptr) { err = "prefill: an expert is neither resident, streamed nor on the peer"; return false; }
                                    ++stats_.experts_resident;
                                    if (!compute(j, bp, -1, r0 ? m.host_res[(size_t) l * m.g->n_expert + e] : -1)) return false;
                                    if (group_gather && gg_nslots == 0) give_back(consumed);
                                }
                            }
                            release_to(m.g->n_expert);
                        }
                    }
                    pt.mark(kPfCombine, cs);
                    if (cpu_fut.valid()) {   // set_cpu_pool: the CPU's rows into Dm's tail, row_sd 1 (s_down is in them)
                        if (cpu_share_env() < 0.0) cudaEventRecord(m.cpu_ev[1], m.cs);   // after the GPU's expert work
                        if (!cpu_fut.get()) { err = "prefill: a CPU expert has no blob"; return false; }
                        if (cpu_share_env() < 0.0 && n_stream > n_cpu) {
                            m.cpu_pend = true;
                            m.pend_cpu_ms = cpu_ms;
                            m.pend_n_cpu = n_cpu;
                            m.pend_n_gpu = n_stream - n_cpu;
                        }
                        stats_.cpu_share = cpu_share_env() >= 0.0 ? cpu_share_env() : m.cpu_share_now;
                        const int64_t r0c = T * K - rows_cpu;
                        if (direct_scattered) {
                            // F01 × A02: m.shared was already consumed by moe_shared_init; reuse it as a T-row H2D
                            // staging slice to direct-scatter CPU expert rows into m.bo without needing m.Dm.
                            for (int64_t off = 0; off < rows_cpu; off += T) {
                                const int64_t batch = (std::min)(T, rows_cpu - off);
                                cudaMemcpyAsync(m.shared, m.cpu_rows + (size_t) off * N,
                                                (size_t) batch * N * sizeof(float), cudaMemcpyHostToDevice, m.cs);
                                moe_rows_scatter_add(m.bo, m.shared, m.src_dev + r0c + off, m.row_w + r0c + off, batch, m.cs);
                            }
                        } else {
                            cudaMemcpyAsync(m.Dm + (size_t) r0c * N, m.cpu_rows, (size_t) rows_cpu * N * sizeof(float),
                                            cudaMemcpyHostToDevice, m.cs);
                            if (use_mmq && !fused_l && !fz_staged_l && lay.native && lay.fmt[(size_t) l].tail_off)
                                cudaMemcpyAsync(m.row_sd + r0c, m.cpu_ones, (size_t) rows_cpu * sizeof(float),
                                                cudaMemcpyHostToDevice, m.cs);
                        }
                        stats_.experts_cpu += n_cpu;
                    }
                    // no reading from a layer the share could not change (nothing taken) or with one-time costs
                    if (cpu_set >= 0 && n_stream > 0 && (!cpu_arm || n_cpu > 0) && !cpu_cold) {
                        cudaEventRecord(m.cpu_wall[2 * cpu_set + 1], m.cs);
                        m.pend_wall = cpu_arm ? 2 : 1;
                        m.pend_set = cpu_set;
                        m.pend_l = (int) l;
                        m.pend_wall_n = n_stream;
                    }
                    if (peer_now) {   // multi-GPU: the peer's rows are in Dm (or, without P2P, in host memory)
                        cudaStreamWaitEvent(m.cs, m.pp->ev_done, 0);
                        if (!m.pp->p2p && !m.pp->sums)
                            copy_f32_wide(m.Dm + (size_t) m.pp->back_at * N, m.pp->host_rows, m.pp->back_rows * N, m.cs);
                    }
                    // K9-C2 (CUDA): when the MoE combine feeds directly into gr_write_norm_rs on the next half, fuse
                    // moe_combine + gr_write_norm_rs [+ next-half HC inject] into one 1-block-per-token kernel (zero bo DRAM
                    // traffic, 100% bit-exact for FP32 Dm). Check eligibility before running standalone moe_combine.
                    static const bool dbg_nan = std::getenv("SLENDER_DBG_NAN") != nullptr;
                    const bool row_sd_on = use_mmq && !fused_l && !fz_staged_l && lay.native && lay.fmt[(size_t) l].tail_off;
                    bool combine_deferred = false;
                    if (!direct_scattered) {
#if !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
                        {
                            const bool next_ex_m = (l + 1 < LE);
                            const int64_t nl_m = l + 1;
                            const bool steered_m = slender::kernels::cvec().covers(l);
                            const bool fuse_m = !gr_unfused() && next_ex_m && !(nl_m == 1 && ple_on) && !steered_m;
                            auto ranges_overlap = [](const void* a, size_t asz, const void* b, size_t bsz) -> bool {
                                if (!a || !b || asz == 0 || bsz == 0) return false;
                                const uintptr_t a0 = reinterpret_cast<uintptr_t>(a), a1 = a0 + asz;
                                const uintptr_t b0 = reinterpret_cast<uintptr_t>(b), b1 = b0 + bsz;
                                return a0 < b1 && b0 < a1;
                            };
                            const size_t xn16_bytes = (size_t) T * (size_t) ldx * sizeof(uint16_t);
                            const bool xn16_safe =
                                !ranges_overlap(m.xn16, xn16_bytes, m.Dm, (size_t) T * K * N * sizeof(float)) &&
                                !ranges_overlap(m.xn16, xn16_bytes, m.slot_dev, (size_t) T * K * sizeof(int32_t)) &&
                                !ranges_overlap(m.xn16, xn16_bytes, m.w, (size_t) T * K * sizeof(float)) &&
                                !ranges_overlap(m.xn16, xn16_bytes, m.shared, (size_t) T * N * sizeof(float)) &&
                                !ranges_overlap(m.xn16, xn16_bytes, m.sg, (size_t) T * sizeof(float));
                            bool strip_defer_next_l0 = false;
                            if (fuse_m && !kva.capture && !kva_approx && hc_strip_half_ok(nl_m, 0)) {
                                bool tap_blocks_defer = false;
#if defined(SLENDER_HAVE_DFLASH2)
                                tap_blocks_defer = (!tap_block_ && tap_rows > 0 && tap_slot[(size_t) l] >= 0);
#endif
                                if (!tap_blocks_defer) strip_defer_next_l0 = true;
                            }
                            combine_deferred = !strip_defer_next_l0 && !peer_now && !p2p_layer_active && !dbg_nan &&
                                               !row_sd_on && !m.xn16_lo && xn16_safe &&
                                               pf_fuse_combine_write_on() && T >= 64 && fuse_m;
                        }
#endif
                        if (!combine_deferred) {
                            if (p2p_layer_active) {
                                if (!m.p2p_pool->finish_and_combine(l, T, m.Dm, m.ids, m.slot_dev, m.w, m.shared, m.sg,
                                                                    m.bo, m.cs, err)) {
                                    return false;
                                }
                            } else if (peer_now && m.pp->sums && m.pp->f16)
                                moe_combine_peer16(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.pp->host_sum16, m.pp->back_at, m.bo, T, m.cs);
                            else if (peer_now && m.pp->sums)
                                moe_combine_peer(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.pp->host_sum, m.pp->back_at, m.bo, T, m.cs);
                            else
                                moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, m.cs,
                                            row_sd_on ? m.row_sd : nullptr);
                        }
                    }
                    // debug: SLENDER_DBG_NAN=1 reports the first layer of a chunk whose MoE produced non-finite values
                    if (dbg_nan) {
                        cudaStreamSynchronize(m.cs);
                        auto bad = [&](const float* d, int64_t n) {
                            std::vector<float> h((size_t) n);
                            cudaMemcpy(h.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost);
                            int64_t c = 0;
                            for (float v : h) c += !std::isfinite(v);
                            return c;
                        };
                        // (fused: GU and H hold the grouping tables and int8 rows, not floats)
                        // (the CPU's rows, the last rows_cpu of GU and H, are never written by the GPU: not checked)
                        const int64_t gpu_rows = T * K - rows_cpu;
                        const int64_t bgu = fused_l || fz_staged_l || m.group_cap > 0 ? 0 : bad(m.GU, gpu_rows * FF2), bdm = bad(m.Dm, T * K * N),
                                      bbo = bad(m.bo, T * N);
                        const int64_t bh = m.H && !fused_l && !fz_staged_l && m.group_cap == 0 ? bad(m.H, gpu_rows * FF) : -1;   // (group scratch: the last range's rows)
                        static int64_t reported = -1;
                        if ((bgu || bdm || bbo || bh > 0) && reported != stats_.chunks) {
                            reported = stats_.chunks;
                            std::fprintf(stderr, "slender dbg: layer %lld (mmq %d, types %d/%d, %zu experts): non-finite GU %lld "
                                         "H %lld Dm %lld bo %lld of T %lld\n", (long long) l, (int) use_mmq, mmq_gt, mmq_dt,
                                         n_order, (long long) bgu, (long long) bh, (long long) bdm, (long long) bbo,
                                         (long long) T);
                        }
                    }
#if !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
                    moe_combine_deferred = combine_deferred;
#endif
                }
                pt.mark(kPfHcWrite, cs);   // the write-back (and the next half's norm) on its own line; it used to be charged to the phase before
                // ---- the hyper-connection write of this half; F-2: fused with the next half's norm when nothing else
                // touches R in between (not the stage's last half, not before the PLE block of layer 1, not under a
                // control vector)
                const int64_t nl = half == 0 ? l : l + 1;
                const bool steered = half == 1 && slender::kernels::cvec().covers(l);
                const float *cv_dir = nullptr, *cv_s = nullptr;
                const int* cv_on = nullptr;
                const bool cv_fused = steered && cvec_fuse() && !gr_unfused() && nl < LE && !(nl == 1 && ple_on) &&
                                      slender::kernels::cvec().n_embd == N && slender::kernels::cvec().hc == HC &&
                                      slender::kernels::cvec_tables(&cv_dir, &cv_s, &cv_on);
                const bool fuse = !gr_unfused() && nl < LE && !(half == 1 && nl == 1 && ple_on) && (!steered || cv_fused);
                const core::WeightRef* wnn = nullptr;
#if !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
                const core::WeightRef* win = nullptr;
#endif
                if (fuse) {
                    const core::LayerView vn(*m.wt, nl);
                    wnn = need(vn, half == 0 ? "hc_ffn_norm.weight" : "hc_attn_norm.weight", err);
                    if (!wnn) return false;
#if !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
                    if (!cv_fused && !m.xn16_lo && !xf16 && !m.f16_io && !pf_hcdown() && pf_fuse_inject_mode() > 0 && T >= 64 && inj_alt != nullptr) {
                        const core::WeightRef* cand = need(vn, half == 0 ? "hc_ffn_inject.weight" : "hc_attn_inject.weight", err);
                        if (!cand) return false;
                        if (cand->kind == core::WeightKind::Bf16InF32 && cand->data && cand->q8_scale == nullptr &&
                            cand->ne0 == D && cand->ne1 == HC) {
                            win = cand;
                        }
                    }
#endif
                }
                if (wnn && cv_fused) {
                    // SLENDER_CVEC_FUSE_CHECK=N: on the first N fused writes, also run the three-kernel path on a copy
                    // of R and report whether R, the row scales and the BF16 image are bit-identical
                    static int checks = [] { const char* e = std::getenv("SLENDER_CVEC_FUSE_CHECK"); return e ? std::atoi(e) : 0; }();
                    if (checks > 0) {
                        --checks;
                        float *Rc = nullptr, *rc = nullptr;
                        uint16_t* xc = nullptr;
                        cudaMalloc(&Rc, (size_t) T * D * 4); cudaMalloc(&rc, (size_t) T * HC * 4);
                        cudaMalloc(&xc, (size_t) T * D * 2);
                        cudaMemcpyAsync(Rc, m.R, (size_t) T * D * 4, cudaMemcpyDeviceToDevice, m.cs);
                        gr_write(Rc, m.bo, inj_cur, HC, T, m.cs);
                        slender::kernels::cvec_apply(Rc, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
                        gr_norm_rs(Rc, (const float*) wnn->data, EPS, rc, xc, T, m.cs, nullptr, D, xf16);
                        gr_write_cvec_norm_rs(m.R, m.bo, inj_cur, HC, cv_dir + l * N, cv_s + l, cv_on,
                                              slender::kernels::cvec().mode, (const float*) wnn->data, EPS, m.grs,
                                              m.xn16, T, m.cs, m.xn16_lo, ldx, xf16);
                        std::vector<float> a((size_t) T * D), b((size_t) T * D), ra((size_t) T * HC), rb((size_t) T * HC);
                        std::vector<uint16_t> xa((size_t) T * D), xb((size_t) T * D);
                        cudaMemcpyAsync(a.data(), m.R, a.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(b.data(), Rc, b.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(ra.data(), m.grs, ra.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(rb.data(), rc, rb.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(xa.data(), m.xn16, xa.size() * 2, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(xb.data(), xc, xb.size() * 2, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        cudaFree(Rc); cudaFree(rc); cudaFree(xc);
                        std::fprintf(stderr, "slenderengine: SLENDER_CVEC_FUSE_CHECK layer %lld T %lld: R %s, rs %s, xn16 %s\n",
                                     (long long) l, (long long) T,
                                     std::memcmp(a.data(), b.data(), a.size() * 4) ? "DIFFERS" : "identical",
                                     std::memcmp(ra.data(), rb.data(), ra.size() * 4) ? "DIFFERS" : "identical",
                                     std::memcmp(xa.data(), xb.data(), xa.size() * 2) ? "DIFFERS" : "identical");
                    } else
                    gr_write_cvec_norm_rs(m.R, m.bo, inj_cur, HC, cv_dir + l * N, cv_s + l, cv_on,
                                          slender::kernels::cvec().mode, (const float*) wnn->data, EPS, m.grs, m.xn16,
                                          T, m.cs, m.xn16_lo, ldx, xf16);
                    normed = true;
                } else if (wnn) {
                    bool wrote = false;
#if !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
                    {
                        bool can_defer = false;
                        if (half == 0) {
                            can_defer = !kva_moe_only && hc_strip_half_ok(l, 1);
                        } else if (!moe_combine_deferred && !kva.capture && !kva_approx && hc_strip_half_ok(nl, 0)) {
                            bool tap_blocks_defer = false;
#if defined(SLENDER_HAVE_DFLASH2)
                            tap_blocks_defer = (!tap_block_ && tap_rows > 0 && tap_slot[(size_t) l] >= 0);
#endif
                            can_defer = !tap_blocks_defer;
                        }
                        if (can_defer && upmix_checks <= 0) {
                            defer_hc_write = true;
                            defer_hc_bo = m.bo;
                            defer_hc_inj = inj_cur;
                            wrote = true;
                        }
                    }
                    if (!wrote && half == 1 && moe_combine_deferred) {
                        if (win) {
                            wrote = gr_combine_f32_write_norm_rs_inject(
                                m.R, m.Dm, m.slot_dev, m.w, m.shared, m.sg,
                                inj_cur, HC, (const float*) wnn->data, (const uint16_t*) win->data, EPS,
                                m.grs, m.xn16, inj_alt, T, m.cs, m.xn16_lo, ldx, xf16);
                            if (wrote) { std::swap(inj_cur, inj_alt); inj_ready = true; }
                        }
                        if (!wrote) {
                            wrote = gr_combine_f32_write_norm_rs(
                                m.R, m.Dm, m.slot_dev, m.w, m.shared, m.sg,
                                inj_cur, HC, (const float*) wnn->data, EPS,
                                m.grs, m.xn16, T, m.cs, m.xn16_lo, ldx, xf16);
                        }
                        if (!wrote) {
                            moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, m.cs, nullptr);
                        }
                    } else if (!wrote && win) {
                        wrote = gr_write_norm_rs_inject(m.R, m.bo, inj_cur, HC, (const float*) wnn->data,
                                                        (const uint16_t*) win->data, EPS, m.grs, m.xn16, inj_alt,
                                                        T, m.cs, m.xn16_lo, ldx, xf16);
                        if (wrote) { std::swap(inj_cur, inj_alt); inj_ready = true; }
                    }
#endif
                    if (!wrote) {
                        gr_write_norm_rs(m.R, m.bo, inj_cur, HC, (const float*) wnn->data, EPS, m.grs, m.xn16, T, m.cs,
                                         m.xn16_lo, ldx, xf16);
                    }
                    normed = true;
                } else {
                    gr_write(m.R, m.bo, inj_cur, HC, T, m.cs);
                }
                if (steered && !cv_fused)   // --control-vector-scaled
                    slender::kernels::cvec_apply(m.R, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
#if defined(SLENDER_HAVE_DFLASH2)
                if (half == 1 && !tap_block_ && tap_rows > 0 && tap_slot[(size_t) l] >= 0)   // DFlash2: this layer's completed output, mean of the streams
                    slender::kernels::df2_tap_rows(m.R + (size_t) tap_t0 * D, tap_dev_ + (size_t) tap_slot[(size_t) l] * N, (int64_t) tap_local_.size() * N, N,
                                                  (int) HC, (int) tap_rows, m.cs);
#endif
            }
        }
        if (!ple_land()) return false;   // a stage that ends before layer 1: the rows land anyway, the next gather starts
        if (issuer.joinable()) {
            issuer.join();
            stats_.ms_experts_host += iss_ms;
            stats_.experts_streamed += iss_streamed;
            stats_.experts_dma += iss_dma;
            if (rs_on && std::getenv("SLENDER_TRACE")) {
                std::fprintf(stderr, "slenderengine trace: routed stream: chunk from token %lld (%lld tokens): %lld of %zu ring entries "
                                     "copied, %zu dropped (no token routes to them), depth %d\n", (long long) p0, (long long) T,
                             (long long) iss_streamed, seq.size(), rs_dropped, rs_depth);
                std::fflush(stderr);
            }
            if (copy_wait_dedupe && pt.on)
                std::fprintf(stderr, "slender prefill copies: %lld slot waits, %lld skipped as the same release event\n",
                             (long long) iss_waits, (long long) iss_dedup);
        }
        stats_.tokens += T;
        core::progress_at("reading the prompt (batched): finishing the chunk from token", p0);
        pt.mark(kPfStart, cs);
        if (next_ != nullptr) {
#if SLENDER_HAS_CUDA_P2P
            if (!m.p2p_hand_tried) {
                m.p2p_hand_tried = true;
                if (next_->impl_ && !p2p_prefill_disabled()) {
                    const int src_dev = m.device;
                    const int dst_dev = next_->impl_->device;
                    const size_t row_bytes = (size_t) D * sizeof(float);
                    if (src_dev >= 0 && dst_dev >= 0 && row_bytes > 0 && m.T_max > 0 &&
                        slender::core::p2p_verified(src_dev, dst_dev)) {
                        // One-time startup setup (runs on first/warmup prefill, never inside a later timed prompt):
                        // 1. Lightweight cross-device events (for both direct-to-R and double-buffered P2P).
                        bool ev_ok = true;
                        {
                            const core::OnDevice on_dst(dst_dev);
                            for (int b = 0; ev_ok && b < 2; ++b)
                                ev_ok = cudaEventCreateWithFlags(&m.p2p_consumed[b], cudaEventDisableTiming) == cudaSuccess;
                            if (!ev_ok) {
                                (void) cudaGetLastError();
                                for (int b = 0; b < 2; ++b)
                                    if (m.p2p_consumed[b]) { cudaEventDestroy(m.p2p_consumed[b]); m.p2p_consumed[b] = nullptr; }
                            }
                        }
                        if (ev_ok) {
                            const core::OnDevice on_src(src_dev);
                            for (int b = 0; ev_ok && b < 2; ++b) {
                                ev_ok = cudaEventCreateWithFlags(&m.p2p_ready[b], cudaEventDisableTiming) == cudaSuccess &&
                                        cudaEventCreateWithFlags(&m.p2p_compute_done[b], cudaEventDisableTiming) == cudaSuccess;
                            }
                            if (!ev_ok) {
                                (void) cudaGetLastError();
                                for (int b = 0; b < 2; ++b) {
                                    if (m.p2p_ready[b]) { cudaEventDestroy(m.p2p_ready[b]); m.p2p_ready[b] = nullptr; }
                                    if (m.p2p_compute_done[b]) { cudaEventDestroy(m.p2p_compute_done[b]); m.p2p_compute_done[b] = nullptr; }
                                }
                                const core::OnDevice on_dst(dst_dev);
                                for (int b = 0; b < 2; ++b)
                                    if (m.p2p_consumed[b]) { cudaEventDestroy(m.p2p_consumed[b]); m.p2p_consumed[b] = nullptr; }
                            }
                        }
                        if (ev_ok) {
                            m.p2p_dst_dev = dst_dev;
                            m.p2p_direct_ok = true;
                            m.p2p_consumed_live[0] = m.p2p_consumed_live[1] = false;
                        }
                        // 2. Pre-allocate double-buffered p2p_hand[0..1] on dst_dev when headroom permits.
                        constexpr size_t kHeadroom = 256ull << 20;
                        size_t fb = 0, tb = 0;
                        bool mem_ok = false;
                        if (ev_ok) {
                            const core::OnDevice on_dst(dst_dev);
                            mem_ok = cudaMemGetInfo(&fb, &tb) == cudaSuccess;
                            if (!mem_ok) (void) cudaGetLastError();
                        }
                        if (ev_ok && mem_ok && fb > kHeadroom) {
                            const size_t avail = fb - kHeadroom;
                            const int64_t fit_rows = (int64_t) (avail / (2 * row_bytes));
                            const int64_t min_rows = std::min<int64_t>(m.T_max, 256);
                            int64_t alloc_rows = std::min<int64_t>(m.T_max, fit_rows);
                            if (alloc_rows < m.T_max && alloc_rows >= 256)
                                alloc_rows = (alloc_rows / 256) * 256;
                            if (alloc_rows >= min_rows) {
                                const size_t slot_bytes = (size_t) alloc_rows * row_bytes;
                                bool ok = true;
                                {
                                    const core::OnDevice on_dst(dst_dev);
                                    for (int b = 0; ok && b < 2; ++b) {
                                        if (cudaMalloc((void**) &m.p2p_hand[b], slot_bytes) != cudaSuccess) ok = false;
                                    }
                                    if (!ok) {
                                        (void) cudaGetLastError();
                                        for (int b = 0; b < 2; ++b)
                                            if (m.p2p_hand[b]) { cudaFree(m.p2p_hand[b]); m.p2p_hand[b] = nullptr; }
                                    }
                                }
                                if (ok) {
                                    m.p2p_hand_rows = alloc_rows;
                                    // 3. Dedicated async P2P copy stream + send staging buffer on src_dev ONLY for
                                    // <= 128 MiB chunks (<= 4096 rows) with >= 1 GiB free headroom on src_dev,
                                    // overlapping PLX DMA with Stage i's next chunk without pressuring tight 16 GB cards.
                                    size_t fb_src = 0, tb_src = 0;
                                    const core::OnDevice on_src(src_dev);
                                    if (slot_bytes <= (128ull << 20) &&
                                        cudaMemGetInfo(&fb_src, &tb_src) == cudaSuccess &&
                                        fb_src > (1024ull << 20) + slot_bytes) {
                                        bool ok_as = cudaStreamCreateWithFlags(&m.p2p_cs, cudaStreamNonBlocking) == cudaSuccess &&
                                                     cudaMalloc((void**) &m.p2p_send_buf, slot_bytes) == cudaSuccess &&
                                                     cudaEventCreateWithFlags(&m.p2p_send_free, cudaEventDisableTiming) == cudaSuccess &&
                                                     cudaEventCreateWithFlags(&m.p2p_send_ev[0], cudaEventDisableTiming) == cudaSuccess &&
                                                     cudaEventCreateWithFlags(&m.p2p_send_ev[1], cudaEventDisableTiming) == cudaSuccess;
                                        if (!ok_as) {
                                            (void) cudaGetLastError();
                                            if (m.p2p_cs) { cudaStreamDestroy(m.p2p_cs); m.p2p_cs = nullptr; }
                                            if (m.p2p_send_buf) { cudaFree(m.p2p_send_buf); m.p2p_send_buf = nullptr; }
                                            if (m.p2p_send_free) { cudaEventDestroy(m.p2p_send_free); m.p2p_send_free = nullptr; }
                                            for (int b = 0; b < 2; ++b)
                                                if (m.p2p_send_ev[b]) { cudaEventDestroy(m.p2p_send_ev[b]); m.p2p_send_ev[b] = nullptr; }
                                        }
                                    } else {
                                        (void) cudaGetLastError();
                                    }
                                    std::fprintf(stderr, "slenderengine prefill: GPU %d -> GPU %d direct P2P hand-off enabled "
                                                         "(2 x %lld rows = %zu MiB on GPU %d%s)\n",
                                                 src_dev, dst_dev, (long long) alloc_rows, (2 * slot_bytes) >> 20, dst_dev,
                                                 m.p2p_cs != nullptr ? ", async P2P copy stream" : "");
                                }
                            } else {
                                std::fprintf(stderr, "slenderengine prefill: GPU %d -> GPU %d using zero-extra-VRAM direct-to-R P2P "
                                                     "(%zu MiB free on GPU %d)\n", src_dev, dst_dev, fb >> 20, dst_dev);
                            }
                        } else if (ev_ok && mem_ok) {
                            std::fprintf(stderr, "slenderengine prefill: GPU %d -> GPU %d using zero-extra-VRAM direct-to-R P2P "
                                                 "(only %zu MiB free on GPU %d)\n", src_dev, dst_dev, fb >> 20, dst_dev);
                        }
                    }
                }
            }
            const bool use_p2p_buf = !single_chunk && m.p2p_hand[hand_buf_] != nullptr && T <= m.p2p_hand_rows;
            const bool use_p2p_direct = !use_p2p_buf && m.p2p_direct_ok && next_->impl_ != nullptr &&
                                        next_->impl_->R != nullptr && T <= next_->impl_->T && !pipe_chunked;
            const bool use_p2p = use_p2p_buf || use_p2p_direct;
#else
            constexpr bool use_p2p = false;
            constexpr bool use_p2p_buf = false;
            constexpr bool use_p2p_direct = false;
#endif
            if (use_p2p) {
#if SLENDER_HAS_CUDA_P2P
                if (use_p2p_direct) {
                    // Zero-extra-VRAM, zero-copy-on-receiver direct P2P hand-off into next_->impl_->R.
                    // Ensure next_ has finished submitting any previous chunk before overwriting next_->impl_->R.
                    if (next_run_.valid() && !next_run_.get()) { err = next_err_; return false; }
                    next_err_.clear();
                    float* dst_p = next_->impl_->R;
                    bool ok = true;
                    if (m.p2p_consumed_live[0])
                        ok = cudaStreamWaitEvent(m.cs, m.p2p_consumed[0], 0) == cudaSuccess;
                    if (ok && on_stage_chunk)
                        ok = cudaEventRecord(m.p2p_compute_done[0], m.cs) == cudaSuccess;
                    if (ok)
                        ok = cudaMemcpyPeerAsync(dst_p, m.p2p_dst_dev, m.R, m.device, (size_t) T * D * 4, m.cs) == cudaSuccess;
                    if (ok)
                        ok = cudaEventRecord(m.p2p_ready[0], m.cs) == cudaSuccess;
                    if (!ok) {
                        err = std::string("prefill: the layer split's direct P2P hand-off: ") + cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                    if (on_stage_chunk) {
                        if (cudaEventSynchronize(m.p2p_compute_done[0]) != cudaSuccess) {
                            err = std::string("prefill: the layer split's direct P2P hand-off sync: ") + cudaGetErrorString(cudaGetLastError());
                            return false;
                        }
                        if (!on_stage_chunk(p0 + T, err)) return false;
                    }
                    next_->hand_in_ = dst_p;
                    next_->hand_ev_ = nullptr;
                    next_->hand_pieces_ = 0;
                    next_->hand_p2p_ = true;
                    next_->hand_p2p_ready_ = static_cast<const void*>(m.p2p_ready[0]);
                    next_->hand_p2p_consumed_ = single_chunk ? nullptr : static_cast<void*>(m.p2p_consumed[0]);
                    m.p2p_consumed_live[0] = !single_chunk;
                    next_->single_chunk_ = single_chunk;
                    next_->pipe_chunked_ = pipe_chunked;
                    if (handoff_worker_enabled()) {
                        if (!m.hand_worker) m.hand_worker = std::make_unique<HandWorker>();
                        next_run_ = m.hand_worker->submit(std::packaged_task<bool()>([this, tokens, c0, T, p0] {
                            const bool r = next_->run_impl(tokens + c0, T, p0, next_err_);
                            (void) cudaGetLastError();
                            return r;
                        }));
                    } else {
                        next_run_ = std::async(std::launch::async, [this, tokens, c0, T, p0] {
                            slender::aux_cpus::pin_current_thread();
                            return next_->run_impl(tokens + c0, T, p0, next_err_);
                        });
                    }
                    continue;
                }
                // Direct P2P hand-off over PLX/NVLink into double-buffered p2p_hand[hand_buf_] on dst_dev.
                // When async P2P copy stream is active, D2D copy m.R -> p2p_send_buf (~0.14 ms) frees m.cs
                // immediately so Stage i starts chunk k+1 compute while p2p_cs streams chunk k over PLX.
                float* dst_p = m.p2p_hand[hand_buf_];
                bool ok = true;
                if (m.p2p_cs != nullptr && m.p2p_send_buf != nullptr) {
                    if (m.p2p_send_free_live)
                        ok = cudaStreamWaitEvent(m.cs, m.p2p_send_free, 0) == cudaSuccess;
                    if (ok && on_stage_chunk)
                        ok = cudaEventRecord(m.p2p_compute_done[hand_buf_], m.cs) == cudaSuccess;
                    if (ok)
                        ok = cudaMemcpyAsync(m.p2p_send_buf, m.R, (size_t) T * D * 4, cudaMemcpyDeviceToDevice, m.cs) == cudaSuccess;
                    if (ok)
                        ok = cudaEventRecord(m.p2p_send_ev[hand_buf_], m.cs) == cudaSuccess;
                    if (ok)
                        ok = cudaStreamWaitEvent(m.p2p_cs, m.p2p_send_ev[hand_buf_], 0) == cudaSuccess;
                    if (ok && m.p2p_consumed_live[hand_buf_])
                        ok = cudaStreamWaitEvent(m.p2p_cs, m.p2p_consumed[hand_buf_], 0) == cudaSuccess;
                    if (ok)
                        ok = cudaMemcpyPeerAsync(dst_p, m.p2p_dst_dev, m.p2p_send_buf, m.device, (size_t) T * D * 4, m.p2p_cs) == cudaSuccess;
                    if (ok)
                        ok = cudaEventRecord(m.p2p_ready[hand_buf_], m.p2p_cs) == cudaSuccess;
                    if (ok)
                        ok = cudaEventRecord(m.p2p_send_free, m.p2p_cs) == cudaSuccess;
                    if (ok) m.p2p_send_free_live = true;
                } else {
                    if (m.p2p_consumed_live[hand_buf_])
                        ok = cudaStreamWaitEvent(m.cs, m.p2p_consumed[hand_buf_], 0) == cudaSuccess;
                    if (ok && on_stage_chunk)
                        ok = cudaEventRecord(m.p2p_compute_done[hand_buf_], m.cs) == cudaSuccess;
                    if (ok)
                        ok = cudaMemcpyPeerAsync(dst_p, m.p2p_dst_dev, m.R, m.device, (size_t) T * D * 4, m.cs) == cudaSuccess;
                    if (ok)
                        ok = cudaEventRecord(m.p2p_ready[hand_buf_], m.cs) == cudaSuccess;
                }
                if (!ok) {
                    err = std::string("prefill: the layer split's P2P hand-off: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                if (on_stage_chunk) {
                    if (cudaEventSynchronize(m.p2p_compute_done[hand_buf_]) != cudaSuccess) {
                        err = std::string("prefill: the layer split's P2P hand-off sync: ") + cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                    if (!on_stage_chunk(p0 + T, err)) return false;
                }
                if (next_run_.valid() && !next_run_.get()) { err = next_err_; return false; }
                next_err_.clear();
                next_->hand_in_ = dst_p;
                next_->hand_ev_ = nullptr;
                next_->hand_pieces_ = 0;
                next_->hand_p2p_ = true;
                next_->hand_p2p_ready_ = static_cast<const void*>(m.p2p_ready[hand_buf_]);
                next_->hand_p2p_consumed_ = static_cast<void*>(m.p2p_consumed[hand_buf_]);
                m.p2p_consumed_live[hand_buf_] = true;
                next_->single_chunk_ = single_chunk;
                next_->pipe_chunked_ = pipe_chunked;
                if (handoff_worker_enabled()) {
                    if (!m.hand_worker) m.hand_worker = std::make_unique<HandWorker>();
                    next_run_ = m.hand_worker->submit(std::packaged_task<bool()>([this, tokens, c0, T, p0] {
                        const bool r = next_->run_impl(tokens + c0, T, p0, next_err_);
                        (void) cudaGetLastError();   // clear what a thread's end cleared (std::async)
                        return r;
                    }));
                } else {
                    next_run_ = std::async(std::launch::async, [this, tokens, c0, T, p0] {
                        slender::aux_cpus::pin_current_thread();
                        return next_->run_impl(tokens + c0, T, p0, next_err_);
                    });
                }
                hand_buf_ ^= 1;
                continue;   // the last stage reports the chunk (on_chunk)
#endif
            }
            // The current hand-off slot was used two chunks ago.
            float* h = m.hand[hand_buf_];
            const int hp = m.hand_pieces;
            if (hp > 0) {
                // SLENDER_HANDOFF_PIPE: the pieces' downloads stay queued; the host waits for the chunk's work only (the
                // state on_stage_chunk saves, the error check), the next stage's uploads wait on the pieces' events
                bool ok = cudaEventRecord(m.hand_done[hand_buf_], m.cs) == cudaSuccess;
                for (int i = 0; ok && i < hp; ++i) {
                    int64_t r0 = 0, nr = 0;
                    handoff_piece(T, hp, i, r0, nr);
                    if (nr > 0)
                        ok = cudaMemcpyAsync(h + (size_t) r0 * D, m.R + (size_t) r0 * D, (size_t) nr * D * 4,
                                             cudaMemcpyDeviceToHost, m.cs) == cudaSuccess;
                    ok = ok && cudaEventRecord(m.hand_ev[hand_buf_][i], m.cs) == cudaSuccess;
                }
                if (!ok || cudaEventSynchronize(m.hand_done[hand_buf_]) != cudaSuccess) {
                    err = std::string("prefill: the layer split's hand-off: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            } else if (cudaMemcpyAsync(h, m.R, (size_t) T * D * 4, cudaMemcpyDeviceToHost, m.cs) != cudaSuccess ||
                       cudaStreamSynchronize(m.cs) != cudaSuccess) {
                err = std::string("prefill: the layer split's hand-off: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            // Wait only for the DIRECT successor's previous chunk. That successor
            // may already have forwarded its older chunk to later GPUs.
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            if (next_run_.valid() && !next_run_.get()) { err = next_err_; return false; }
            next_err_.clear();
            next_->hand_in_ = h;
            next_->hand_ev_ = hp > 0 ? static_cast<const void*>(m.hand_ev[hand_buf_]) : nullptr;
            next_->hand_pieces_ = hp;
            next_->hand_p2p_ = false;
            next_->hand_p2p_ready_ = nullptr;
            next_->hand_p2p_consumed_ = nullptr;
            next_->single_chunk_ = single_chunk;
            next_->pipe_chunked_ = pipe_chunked;
            if (handoff_pipe_worker()) {
                if (!m.hand_worker) m.hand_worker = std::make_unique<HandWorker>();
                next_run_ = m.hand_worker->submit(std::packaged_task<bool()>([this, tokens, c0, T, p0] {
                    const bool r = next_->run_impl(tokens + c0, T, p0, next_err_);
                    (void) cudaGetLastError();   // clear what a thread's end cleared (std::async)
                    return r;
                }));
            } else
            next_run_ = std::async(std::launch::async, [this, tokens, c0, T, p0] {
                slender::aux_cpus::pin_current_thread();
                return next_->run_impl(tokens + c0, T, p0, next_err_);
            });
            hand_buf_ ^= 1;
            continue;   // the last stage reports the chunk (on_chunk)
        }
        if (const char* dump = std::getenv("SLENDER_PREFILL_DUMP_R")) {   // debug: the final residuals, every 64th
            cudaStreamSynchronize(m.cs);                                  // position (A/B quality of this path)
            if (std::FILE* f = std::fopen(dump, c0 == 0 ? "wb" : "ab")) {
                std::vector<float> row((size_t) D);
                static const int64_t dump_step = [] { const char* e = std::getenv("SLENDER_PREFILL_DUMP_R_STEP"); const int64_t v = e ? (int64_t) std::atoll(e) : (int64_t) 64; return v > 0 ? v : (int64_t) 64; }();
                for (int64_t t = (dump_step - p0 % dump_step) % dump_step; t < T; t += dump_step) {
                    cudaMemcpy(row.data(), m.R + t * D, (size_t) D * 4, cudaMemcpyDeviceToHost);
                    const int64_t pos = p0 + t;
                    std::fwrite(&pos, sizeof pos, 1, f);
                    std::fwrite(row.data(), 4, row.size(), f);
                }
                std::fclose(f);
            }
        }
        if (const char* dump = std::getenv("SLENDER_PREFILL_DUMP_R_ALL")) {
            // S25 (draft-layer distillation data, opt-in): every position's final multi-stream residual as BF16
            // (round-to-nearest-even), rows in position order, appended across chunks and requests: [n][hc*n_embd]
            cudaStreamSynchronize(m.cs);
            if (std::FILE* f = std::fopen(dump, "ab")) {
                constexpr int64_t kRows = 512;
                std::vector<float> rows((size_t) (kRows * D));
                std::vector<uint16_t> out((size_t) (kRows * D));
                for (int64_t t0 = 0; t0 < T; t0 += kRows) {
                    const int64_t nr = std::min<int64_t>(kRows, T - t0);
                    cudaMemcpy(rows.data(), m.R + t0 * D, (size_t) (nr * D) * 4, cudaMemcpyDeviceToHost);
                    for (int64_t i = 0; i < nr * D; ++i) {
                        uint32_t u;
                        std::memcpy(&u, &rows[(size_t) i], 4);
                        if ((u & 0x7fffffffu) > 0x7f800000u) {      // a NaN stays a quiet NaN (bf16_bits.hpp)
                            out[(size_t) i] = (uint16_t) ((u >> 16) | 64u);
                            continue;
                        }
                        u += 0x7fffu + ((u >> 16) & 1u);
                        out[(size_t) i] = (uint16_t) (u >> 16);
                    }
                    std::fwrite(out.data(), 2, (size_t) (nr * D), f);
                }
                std::fclose(f);
            }
        }
#if defined(SLENDER_HAVE_DFLASH2)
        if (tap_rows > 0 && on_taps) {
            if (cudaStreamSynchronize(m.cs) != cudaSuccess) { err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError()); return false; }
            if (!on_taps(tap_dev_, tap_rows, p0 + tap_t0, err)) return false;
        }
#endif
        if (on_chunk || on_stage_chunk) {
            const auto toc = Clock::now();
            if (kv_unstage_inflight) {
                if (cudaStreamSynchronize(m.kv_copy) != cudaSuccess) {
                    err = std::string("prefill: KV host unstage: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                kv_unstage_inflight = false;
            }
            if (on_stage_chunk) {
                if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
                    err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            }
            const auto toc2 = Clock::now();
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            if (on_chunk && !on_chunk(m.R, T, p0, err)) return false;
            host_sync_ms += std::chrono::duration<double, std::milli>(toc2 - toc).count();
            host_chunk_ms += ms_since(toc2);
        }
    }
    // Zero-copy direct-to-R P2P receive: signal prev stage that m.R is now free to overwrite.
    if (hand_p2p_ && hand_in_ == m.R && hand_p2p_consumed_ != nullptr) {
        if (cudaEventRecord(static_cast<cudaEvent_t>(hand_p2p_consumed_), m.cs) != cudaSuccess) {
            err = std::string("prefill: direct P2P consumed event failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    // Do not drain the successor here. This is the overlap: an intermediate
    // stage can return while later GPUs are still processing the previous chunk.
    ss.ple_prev[0] = prev[0];
    ss.ple_prev[1] = prev[1];
    if (std::getenv("SLENDER_DBG_NAN") != nullptr) {   // debug: the state the prompt leaves for the token path
        cudaStreamSynchronize(m.cs);
        auto bad = [&](const float* d, int64_t n) {
            std::vector<float> h((size_t) n);
            cudaMemcpy(h.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost);
            int64_t c = 0;
            double mx = 0;
            for (float v : h) { c += !std::isfinite(v); if (std::isfinite(v)) mx = std::max(mx, (double) std::fabs(v)); }
            std::fprintf(stderr, " %lld non-finite (max |x| %.3g)", (long long) c, mx);
        };
        const int64_t last = (n - 1) % C;
        std::fprintf(stderr, "slender dbg: prompt end: last residual row");
        bad(m.R + last * D, D);
        if (ss.ple.ready()) { std::fprintf(stderr, "; PLE history"); bad(ss.ple.hist, (int64_t) slender::kernels::NG_HIST * D); }
        std::fprintf(stderr, "; GDN state 0");
        bad(ss.gdn_state, 64 * 1024);
        std::fprintf(stderr, "\n");
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    // (PR #121) an expert copy that failed on the copy stream surfaces here, not in the next request
    if (const cudaError_t cst = cudaStreamSynchronize(m.copy); cst != cudaSuccess) {
        err = std::string("prefill: expert copy stream: ") + cudaGetErrorString(cst);
        return false;
    }
    if (m.kv_copy != nullptr && (kv_prefetch || kv_unstage_async)) {
        if (const cudaError_t cst = cudaStreamSynchronize(m.kv_copy); cst != cudaSuccess) {
            err = std::string("prefill: KV copy stream: ") + cudaGetErrorString(cst);
            return false;
        }
        if (kv_prefetch)
            std::fprintf(stderr, "slender KV prefetch: %lld layer prefixes, single existing staging pool\n",
                         (long long) kv_prefetches);
    }
    if (skv_stats.layers > 0 && skv_stats.full_bytes > 0) {
        const double pct = 100.0 * (double) skv_stats.staged_bytes / (double) skv_stats.full_bytes;
        const double red = skv_stats.staged_bytes > 0 ? (double) skv_stats.full_bytes / (double) skv_stats.staged_bytes : 0.0;
        std::fprintf(stderr,
                     "slenderengine prefill: sparse-union continuation KV: staged %lld / %lld blocks (%.1f%%, %.1f / %.1f MiB, %.2fx less PCIe)\n",
                     (long long) skv_stats.staged_blocks, (long long) skv_stats.full_blocks, pct,
                     (double) skv_stats.staged_bytes / (1024.0 * 1024.0),
                     (double) skv_stats.full_bytes / (1024.0 * 1024.0), red);
    }
    stats_.ms_total += ms_since(t_start);
    {
        static const bool f16_range = std::getenv("SLENDER_F16_RANGE") != nullptr;
        float xm = 0.0f, wy[2] = {0.0f, 0.0f}; unsigned long long xo = 0, wyo[2] = {0, 0};
        if (f16_range && f16_range_read(xm, xo, true) && gemm_f16_range_read(wy, wyo, true))
            std::fprintf(stderr, "slender f16 range: %lld tokens: activation images max |x| %.1f (%llu beyond 65504 or NaN), "
                                 "BF16 weights max |w| %.3f (%llu), FP16 GEMM outputs max |y| %.1f (%llu not finite)\n",
                         (long long) n, xm, xo, wy[0], wyo[0], wy[1], wyo[1]);
    }
    if (pt.on) {
        pt.fold();
        double total = 0.0;
        for (double v : pt.ms) total += v;
        std::string line;
        char b[96];
        for (int i = 0; i < kPfCount; ++i) {
            if (pt.ms[i] <= 0.0) continue;
            std::snprintf(b, sizeof b, " %s %.0f (%.1f%%)", kPfNames[i], pt.ms[i], total > 0 ? 100.0 * pt.ms[i] / total : 0.0);
            line += b;
        }
        std::fprintf(stderr, "slender prefill timing: %lld tokens, GPU timeline %.0f ms, wall %.0f ms, host staging %.0f ms:%s\n",
                     (long long) n, total, ms_since(t_start), stats_.ms_experts_host, line.c_str());
        std::fprintf(stderr, "slender prefill timing: host: chunk setup (PLE rows, the expert stream plan) %.0f ms, "
                             "waiting for each chunk %.0f ms, after each chunk (the draft layer, progress) %.0f ms, "
                             "PLE %.0f ms\n", host_setup_ms, host_sync_ms, host_chunk_ms, stats_.ms_ple);
        if (pe.on) {
            int pd = 0; cudaGetDevice(&pd); cudaSetDevice(pe.dev); cudaStreamSynchronize(m.pp->s); pe.fold(); cudaSetDevice(pd);
            std::string pl;
            for (int i = 0; i < kPeCount; ++i) {
                std::snprintf(b, sizeof b, " %s %.0f", kPeNames[i], pe.ms[i]);
                pl += b;
            }
            std::fprintf(stderr, "slender prefill timing (peer GPU, ms):%s; MoE layers %lld, rows/layer %.0f of %lld cap, experts/layer %.0f, "
                                 "over the cap %lld\n", pl.c_str(), (long long) m.pp->layers,
                         m.pp->layers ? (double) m.pp->rows / m.pp->layers : 0.0, (long long) m.pp->cap_rows,
                         m.pp->layers ? (double) m.pp->experts / m.pp->layers : 0.0, (long long) m.pp->over_cap);
            if (m.pp->ps_frac > 0.0)
                std::fprintf(stderr, "slender prefill timing: peer-streamed experts %lld (%.0f per MoE layer)\n",
                             (long long) m.pp->ps_experts, m.pp->layers ? (double) m.pp->ps_experts / m.pp->layers : 0.0);
        }
    }
    if (m.p2p_pool && m.p2p_pool->active()) {
        m.p2p_pool->sync_all();
    }
    if (kva_run || kva.capture) {
        const char* mode = kva.skip == KvaConfig::Skip::Moe ? "moe-skip"
                         : kva.mode == KvaConfig::Mode::Oracle ? "oracle"
                         : kva.mode == KvaConfig::Mode::Linear ? "linear" : "identity";
        const char* only = kva.only == KvaConfig::Only::Gdn ? ", gdn layers only"
                         : kva.only == KvaConfig::Only::Qsa ? ", qsa layers only" : "";
        std::fprintf(stderr, "slenderengine prefill: KVA %s: split %lld, suffix %lld, approximated %lld of %lld positions "
                             "in %lld of %lld chunks, mode %s%s%s\n",
                     kva_run ? "on" : "off (capture)", (long long) kva_split, (long long) kva_suffix,
                     (long long) kva_positions, (long long) n, (long long) kva_chunks,
                     (long long) (n > 0 && m.T > 0 ? (n + m.T - 1) / m.T : 0), mode, only,
                     kva.capture ? ", capturing the late layers' inputs" : "");
        if (kva_positions > 0) {
            // What a later turn does with this state (serve): it continues from the live session or a checkpoint of
            // it and reads only the new tokens, exactly, over the cells this read left; nothing is approximated twice.
            // The answer quality of those turns is that of this read.  SLENDER_KVA=0 reads exactly.
            static std::atomic<bool> said{false};
            if (!said.exchange(true))
                std::fprintf(stderr, "slenderengine prefill: KVA: the late layers (%lld and up) hold approximated cells for "
                                     "the first %lld positions of this prompt; a follow-up turn that continues from "
                                     "this state reads its new tokens exactly on top of them (nothing is approximated "
                                     "twice); SLENDER_KVA=0 reads every prompt exactly\n",
                             (long long) kva_split, (long long) kva_positions);
        }
    } else if (kva.on && (kva.explicit_on || (n >= kva.min_prompt && !kva_routine && kva_eng.blocked.empty()))) {
        // KVA-8 (observability): a run that was configured for KVA but fell back completely must say so and why,
        // or an operator cannot tell it apart from a run where the feature was never asked for.  (KVA only runs
        // when SLENDER_KVA=1 asked for it, so every reason is worth a line.)
        if (kva_why_not == kKvaShapeReason)
            std::fprintf(stderr, "slenderengine prefill: KVA configured but NOT applied: this model's shape (%lld layers, %lld experts) "
                                 "is not one KVA was measured on (SLENDER_KVA_ANY_MODEL=1 allows it)\n",
                         (long long) g.n_layers, (long long) g.n_expert);
        else
            std::fprintf(stderr, "slenderengine prefill: KVA configured but NOT applied: %s (prompt %lld positions, "
                                 "min_prompt %lld, suffix %lld, split %lld)\n",
                         kva_why_not != nullptr ? kva_why_not : "not applicable", (long long) n, (long long) kva.min_prompt,
                         (long long) kva_suffix, (long long) kva_split);
    }
    if (std::getenv("SLENDER_STATE_HASH_GDN") != nullptr) {   // debug: the GDN states as the prompt path leaves them
        cudaStreamSynchronize(m.cs);
        std::vector<uint8_t> b((size_t) gdn_floats * 4);
        std::string line;
        char h[8];
        for (int64_t i = 0; i < ss.gdn_alloc; ++i) {
            cudaMemcpy(b.data(), ss.gdn_state + (size_t) i * gdn_floats, b.size(), cudaMemcpyDeviceToHost);
            uint64_t x = 1469598103934665603ull;
            for (uint8_t c : b) x = (x ^ c) * 1099511628211ull;
            std::snprintf(h, sizeof(h), "%04llx ", (unsigned long long) (x & 0xffff));
            line += h;
        }
        std::fprintf(stderr, "slenderengine prefill: GDN_HASH %s\n", line.c_str());
    }
    return true;
}

// ============================================================================================================
// Layer-major prefill (SLENDER_PREFILL_LAYER_MAJOR=1).
//
// The default prompt path reads a chunk (here 512 tokens) through all 48 layers, so every chunk streams every routed
// expert of every layer to the GPU again - ~25-34 GB of expert blobs per chunk on Q2_0, which is what bounds a prompt
// on a small card (PCIe / NVMe).  This path reads a SUPER-CHUNK of S tokens layer by layer instead: for layer l it
// runs each sub-chunk's attention half, the FFN half's hyper-connection read, the router and the shared expert
// (in order, so the GDN / QSA / PLE state advance exactly as in the default path), parks what the experts need
// (the FFN input rows, the routing, the shared expert's part of the output) and then runs the layer's experts ONCE
// for all S tokens: each routed expert is staged once, its rows of every sub-chunk computed in one MMQ group, and
// the results added per token into the super-chunk's accumulator.  The FFN half's hyper-connection write of layer l
// runs at the start of the sub-chunk's layer l + 1 (or in the final pass).  Expert traffic drops by ~S / 512.
//
// The residual rows of the super-chunk live in VRAM when they fit (SLENDER_PREFILL_LM_R=vram) or in pinned host
// memory, copied in and out per sub-chunk and layer (host).  Only the experts' sum differs from the default path:
// it is added per expert group in id order, not in the router's k order (FP32 rounding), and the MMQ products run on
// other row groupings.  on_chunk reports every sub-chunk in order from the final pass; while it reports one before
// the super-chunk's end, layer_major_mid() is true (the session state is the super-chunk's end: no checkpoint).
namespace {
const char* lm_env_text() {   // SLENDER_PREFILL_LAYER_MAJOR as set (nullptr: unset)
    return std::getenv("SLENDER_PREFILL_LAYER_MAJOR");
}
bool lm_env_explicit() { const char* e = lm_env_text(); return e != nullptr && e[0] != '\0'; }

bool lm_force_env() {   // SLENDER_PREFILL_LM_FORCE=1 (research): the layer-major walk even for a prompt under two chunks (the identity reference of a multi-prompt read)
    static const bool v = [] { const char* e = std::getenv("SLENDER_PREFILL_LM_FORCE"); return e != nullptr && e[0] == '1'; }();
    return v;
}

bool lm_even_env() {   // even super-chunks (SLENDER_PREFILL_LM_EVEN=0: the largest that fits, then the rest)
    static const bool v = [] { const char* e = std::getenv("SLENDER_PREFILL_LM_EVEN"); return !(e && e[0] == '0'); }();
    return v;
}

bool lm_gpu_route_env() {   // SLENDER_LM_GPU_ROUTE (default 1): GPU-side deterministic routing + float4 direct scatter-add
    static const bool v = [] {
        const char* e = slender::env_get("LM_GPU_ROUTE");
        return e == nullptr ? true : slender::env_truthy(e);
    }();
    return v;
}

bool lm_issuer_env() {   // SLENDER_LM_ISSUER (default 1): cross-layer background expert issuer + group-level event coalescing
    static const bool v = [] {
        const char* e = slender::env_get("LM_ISSUER");
        return e == nullptr ? true : slender::env_truthy(e);
    }();
    return v;
}

int64_t lm_tokens_env() {   // the super-chunk's target size (0: the default)
    static const int64_t v = [] { const char* e = std::getenv("SLENDER_PREFILL_LM_TOKENS"); return e ? (int64_t) std::atoll(e) : (int64_t) 0; }();
    return v;
}
int lm_r_env() {            // 0 auto, 1 vram, 2 host
    static const int v = [] {
        const char* e = std::getenv("SLENDER_PREFILL_LM_R");
        if (!e) return 0;
        const std::string s(e);
        return s == "vram" ? 1 : s == "host" ? 2 : 0;
    }();
    return v;
}
// VRAM left free while a prompt runs (the verify windows, the driver): 128/96 MiB on Linux, 384 MiB on Windows WDDM
// CUDA (512 MiB when Pool-3 is available so Pool-4 cudaMalloc never pushes a 12 GB Win11 card over DXGI budget into
// PCIe shared GPU memory); zero cudaMalloc paths do not need any free-VRAM margin.
// (Prefill::lm_release frees the super-chunk buffer before verify graph capture or head repacking).
int64_t lm_margin_bytes(bool by_default, bool has_pool3 = false) {
    static const int64_t explicit_v = [] {
        const char* e = std::getenv("SLENDER_LM_MARGIN_MIB");
        if (e == nullptr || e[0] == '\0') e = std::getenv("SLENDER_PREFILL_LM_MARGIN_MIB");
        return (e != nullptr && e[0] != '\0') ? ((int64_t) std::atoll(e) << 20) : (int64_t) -1;
    }();
#if defined(_WIN32)
    (void) by_default;
    if (explicit_v >= 0) return explicit_v;
#if defined(SLENDER_USE_HIP)
    (void) has_pool3;
    return slender::core::dxgi_budget_active() ? ((int64_t) 128 << 20) : ((int64_t) 192 << 20);
#else
    return has_pool3 ? ((int64_t) 512 << 20) : ((int64_t) 384 << 20);
#endif
#else
    (void) has_pool3;
#if defined(SLENDER_USE_HIP)
    // A10: NativeDense::hc_bf16_view (2x8 = 16 MiB) is pre-allocated in Prefill::init on HIP, so 112 MiB preserves
    // the exact same post-init headroom as 128 MiB before pre-warming (avoiding unnecessary Pool-3 spill on 8 GB 50K).
    return explicit_v >= 0 ? explicit_v : ((int64_t) (by_default ? 112 : 96) << 20);
#else
    return explicit_v >= 0 ? explicit_v : ((int64_t) (by_default ? 128 : 96) << 20);
#endif
#endif
}
// F01: Default super-chunk targets: up to 262,144 when R fits in VRAM (r_dev=true + Elastic Pool 3) so 32K/50K/150K+
// prompts run in 1 single pass (super-chunks == 1) over cold experts; pinned host stays bounded to 65,536 (32,768 on <=36G).
constexpr int64_t kLmDefaultTokens = 65536;
constexpr int64_t kLmDefaultOnTokens = 262144;
// the device tables of one layer, in int32s: row_tok (rows) | bounds (2 E) | u_tok (rows) | u_off (rows + E) |
// u_rows (rows) | u_w (rows) | row_w (rows), E = the most entries a layer can split into
int64_t lm_entries_max(int64_t rows, int64_t G) { return NE + rows / (std::max)(G, (int64_t) 1) + 2; }
int64_t lm_table_ints(int64_t rows, int64_t G) { return 6 * rows + 3 * lm_entries_max(rows, G); }
// GPU-side routing device tables, in int32s: row_tok (rows) | slot_sorted (rows) | w_sorted (rows) | row_w (rows) |
// bounds (2 E) | cnt (NE + 1) | block_hist (128 * NE)
int64_t lm_gpu_table_ints(int64_t rows, int64_t G, int64_t ne) {
    return 4 * rows + 2 * lm_entries_max(rows, G) + (ne + 1) + 128 * ne;
}

template <class ImplT>
uint64_t lm_non_resident_bytes(const ImplT& m, int64_t lb, int64_t le) {
    if (m.src == nullptr) return 0;
    const slender::kernels::cpu::ExpertLayout& lay = slender::kernels::cpu::expert_layout();
    uint64_t total = 0;
    for (int64_t l = lb; l < le; ++l) {
        const uint64_t bb = (uint64_t) lay.blob_bytes(l);
        if (!m.host_res || !m.cache) {
            total += bb * (uint64_t) NE;
            continue;
        }
        for (int32_t e = 0; e < NE; ++e)
            if (m.host_res[(size_t) l * (size_t) NE + (size_t) e] < 0) total += bb;
    }
    return total;
}
}  // namespace

void Prefill::lm_release() {
    Impl& m = *impl_;
    const core::OnDevice on_device(m.device);
    if (m.lm.dev || m.lm.region_carved || m.lm.stage_carved || m.lm.ring_tail_used || !m.lm.p3_evicted.empty()) {
        cudaStreamSynchronize(m.cs);
    }
    if (m.lm.dev) cudaFree(m.lm.dev);
    if (m.lm.region_carved && m.g != nullptr && m.region != nullptr) {
        bool ok = true;
        const slender::kernels::QsaShapes s = core::qsa_shapes(*m.g);
        m.region_bytes = m.lm.region_saved;
        m.group_cap = m.lm.group_cap_saved;
        carve_region_ptrs(m, (size_t) m.T, m.region, m.region_bytes, m.fused_bufs, m.layout_tail, s, nullptr, ok);
    }
    if (m.lm.stage_carved && m.g != nullptr && m.ss != nullptr && m.stage_base != nullptr && m.stage_buf_bytes > 0) {
        bool ok = true;
        const slender::kernels::QsaShapes s = core::qsa_shapes(*m.g);
        const core::QsaState& q0 = m.ss->qsa_states[m.ss->qsa_primary()];
        carve_stage_ptrs(q0, s, m.stage_base, m.stage_buf_bytes, q0.n_pages, m.stage, ok);
    }
    if (m.lm.ring_tail_used) {
        for (int i = m.lm.lm_stage_n; i < m.ring && i < RING_MAX; ++i) m.stage_live[i] = false;
    }
    if (m.lm.p3_dirty && !m.lm.p3_evicted.empty() && m.lm.p3_slot_limit < INT32_MAX &&
        m.cache != nullptr && m.src != nullptr && m.g != nullptr) {
        const auto t_refill = Clock::now();
        const slender::kernels::cpu::ExpertLayout& lay = slender::kernels::cpu::expert_layout();
        const int batch_mode = pf_dma_batch_mode();
        cudaStream_t rstream = m.copy != nullptr ? m.copy : m.cs;
        constexpr size_t kRefillChunk = 128;
        void* b_dst[kRefillChunk];
        const void* b_src[kRefillChunk];
        size_t b_sz[kRefillChunk];
        size_t bn = 0;
        auto flush_pinned = [&]() {
            if (bn == 0) return;
            (void) core::copy_blobs(b_dst, b_src, b_sz, bn, rstream, batch_mode);
            wddm_flush_stream(rstream);
            (void) cudaGetLastError();
            bn = 0;
        };
        // Double-buffered pinned staging ring for non-pinned RAM and file-tier Pool-3 blobs: eliminates per-blob
        // cudaStreamSynchronize stalls and overlaps host staging with PCIe H2D DMA, followed by one final sync
        // before lm_release() returns (100% race-free with decode/verify).
        constexpr size_t kStageBatch = 16;
        constexpr size_t kStageBytes = 16u << 20;
        uint8_t* stage_buf[2] = {nullptr, nullptr};
        size_t stage_cap[2] = {0, 0};
        bool stage_pinned[2] = {false, false};
        cudaEvent_t stage_ev[2] = {nullptr, nullptr};
        bool stage_pending[2] = {false, false};
        int stage_cur = 0;
        auto free_stages = [&]() {
            for (int si = 0; si < 2; ++si) {
                if (stage_ev[si] != nullptr) {
                    (void) cudaEventDestroy(stage_ev[si]);
                    stage_ev[si] = nullptr;
                }
                stage_pending[si] = false;
                if (stage_buf[si] != nullptr) {
                    if (stage_pinned[si]) (void) cudaFreeHost(stage_buf[si]);
                    else std::free(stage_buf[si]);
                    stage_buf[si] = nullptr;
                    stage_cap[si] = 0;
                    stage_pinned[si] = false;
                }
            }
        };
        int32_t f_l[kStageBatch], f_e[kStageBatch];
        const uint8_t* f_sb[kStageBatch];
        uint8_t* f_dst_dev[kStageBatch];
        size_t f_sz[kStageBatch];
        size_t fn = 0;
        size_t f_total = 0;
        auto flush_stage = [&]() {
            if (fn == 0) return;
            const int si = stage_cur;
            if (stage_pending[si] && stage_ev[si] != nullptr) {
                (void) cudaEventSynchronize(stage_ev[si]);
                stage_pending[si] = false;
            }
            if (stage_cap[si] < f_total) {
                if (stage_buf[si] != nullptr) {
                    if (stage_pinned[si]) (void) cudaFreeHost(stage_buf[si]);
                    else std::free(stage_buf[si]);
                    stage_buf[si] = nullptr;
                    stage_cap[si] = 0;
                    stage_pinned[si] = false;
                }
                const size_t alloc_b = (std::max)(f_total, kStageBytes);
                if (!force_pageable() &&
                    cudaHostAlloc((void**) &stage_buf[si], alloc_b, cudaHostAllocDefault) == cudaSuccess) {
                    stage_pinned[si] = true;
                    stage_cap[si] = alloc_b;
                } else {
                    (void) cudaGetLastError();
                    stage_buf[si] = static_cast<uint8_t*>(std::malloc(f_total));
                    stage_pinned[si] = false;
                    stage_cap[si] = stage_buf[si] ? f_total : 0;
                }
            }
            if (stage_pinned[si] && stage_ev[si] == nullptr) {
                if (cudaEventCreateWithFlags(&stage_ev[si], cudaEventDisableTiming) != cudaSuccess) {
                    (void) cudaGetLastError();
                    stage_ev[si] = nullptr;
                }
            }
            if (stage_buf[si] != nullptr) {
                const void* h2d_src[kStageBatch];
                void* h2d_dst[kStageBatch];
                int32_t file_l[kStageBatch], file_e[kStageBatch];
                uint8_t* file_host[kStageBatch];
                size_t file_n = 0;
                size_t off = 0;
                for (size_t i = 0; i < fn; ++i) {
                    uint8_t* dst_h = stage_buf[si] + off;
                    h2d_src[i] = dst_h;
                    h2d_dst[i] = f_dst_dev[i];
                    if (f_sb[i] != nullptr) {
                        std::memcpy(dst_h, f_sb[i], f_sz[i]);
                    } else {
                        file_l[file_n] = f_l[i];
                        file_e[file_n] = f_e[i];
                        file_host[file_n] = dst_h;
                        ++file_n;
                    }
                    off += f_sz[i];
                }
                const bool file_ok = (file_n == 0) || m.src->copy_blobs(file_l, file_e, file_host, file_n);
                if (file_ok) {
                    (void) core::copy_blobs(h2d_dst, h2d_src, f_sz, fn, rstream, stage_pinned[si] ? batch_mode : 0);
                    if (stage_pinned[si] && stage_ev[si] != nullptr &&
                        cudaEventRecord(stage_ev[si], rstream) == cudaSuccess) {
                        stage_pending[si] = true;
                        wddm_flush_stream(rstream);
                        stage_cur ^= 1;
                    } else {
                        (void) cudaGetLastError();
                        if (rstream) (void) cudaStreamSynchronize(rstream);
                    }
                }
            }
            fn = 0;
            f_total = 0;
        };
        for (const auto& ev : m.lm.p3_evicted) {
            uint8_t* dst = const_cast<uint8_t*>(m.cache->device_slot(ev.slot));
            const size_t nb = (size_t) lay.blob_bytes(ev.layer, ev.expert);
            if (dst == nullptr || nb == 0) continue;
            const bool is_pin = m.src->pinned(ev.layer, ev.expert);
            const uint8_t* sb = (is_pin || !m.src->transient(ev.layer, ev.expert))
                                    ? m.src->blob_stable(ev.layer, ev.expert)
                                    : nullptr;
            if (sb != nullptr && is_pin) {
                b_dst[bn] = dst;
                b_src[bn] = sb;
                b_sz[bn] = nb;
                if (++bn == kRefillChunk) flush_pinned();
            } else {
                if (fn > 0 && (fn == kStageBatch || f_total + nb > kStageBytes)) flush_stage();
                f_l[fn] = ev.layer;
                f_e[fn] = ev.expert;
                f_sb[fn] = sb;
                f_dst_dev[fn] = dst;
                f_sz[fn] = nb;
                f_total += nb;
                if (++fn == kStageBatch) flush_stage();
            }
        }
        flush_pinned();
        flush_stage();
        if (rstream) (void) cudaStreamSynchronize(rstream);
        free_stages();
        (void) cudaGetLastError();
        std::fprintf(stderr, "slenderengine prefill: layer-major Pool-3 refilled %zu cache slots (%.1f MiB) in %.1f ms\n",
                     m.lm.p3_evicted.size(), (double) m.lm.p3_bytes / (1024.0 * 1024.0), ms_since(t_refill));
    }
    m.lm.dev = nullptr;
    m.lm.mixed = m.lm.acc = m.lm.inj = m.lm.R = m.lm.w = m.lm.R2 = nullptr;
    m.lm.mixed_h = nullptr;
    m.lm.xa = nullptr;
    m.lm.xa_bytes = 0;
    m.lm.ids = m.lm.tab = nullptr;
    m.lm.S = 0;
    m.lm.tsub = 0;
    m.lm.gpu_route = false;
    m.lm.region_carved = false;
    m.lm.region_saved = 0;
    m.lm.group_cap_saved = 0;
    m.lm.stage_carved = false;
    m.lm.lm_stage_n = 0;
    m.lm.ring_tail_used = false;
    m.lm.direct_scatter = false;
    m.lm.p3_evicted.clear();
    m.lm.p3_slot_limit = INT32_MAX;
    m.lm.p3_bytes = 0;
    m.lm.p3_dirty = false;
    m.gemm.layer_cache_release();   // SLENDER_PF_W16_LAYER_MIB: the arena is the prompt's, decode gets the VRAM back
}

int64_t Prefill::lm_prepare(int64_t n, std::string& why, int64_t cap, int64_t max_pos_end) {
    Impl& m = *impl_;
    if (m.g == nullptr) { why = "not initialized"; return 0; }
#if defined(SLENDER_HIP_GFX906)
    {
        static const bool lm_hip = [] { const char* v = std::getenv("SLENDER_LM_HIP"); return v != nullptr && v[0] == '1'; }();
        if (!lm_hip) {
            why = "layer-major prefill is opt-in on gfx906 (SLENDER_LM_HIP=1)";
            return 0;
        }
    }
#elif defined(SLENDER_USE_HIP)
    // Auto-enable layer-major on RDNA2/3/4 (gfx10xx / gfx11xx / gfx12xx); exclude gfx906/CDNA unless SLENDER_LM_HIP=1.
    // SLENDER_LM_HIP=0 disables on all HIP GPUs.
    {
        const char* v = std::getenv("SLENDER_LM_HIP");
        bool lm_hip = false;
        if (v != nullptr && v[0] != '\0') {
            lm_hip = (v[0] != '0');
        } else {
            cudaDeviceProp p{};
            if (cudaGetDeviceProperties(&p, m.device) == cudaSuccess) {
                const char* arch = p.gcnArchName;
                lm_hip = (std::strncmp(arch, "gfx10", 5) == 0 ||
                          std::strncmp(arch, "gfx11", 5) == 0 ||
                          std::strncmp(arch, "gfx12", 5) == 0);
            } else {
                (void) cudaGetLastError();
            }
        }
        if (!lm_hip) {
            why = "layer-major prefill is disabled on this HIP architecture (SLENDER_LM_HIP=1 overrides)";
            return 0;
        }
    }
#endif
    const core::ModelGeometry& g = *m.g;
    const core::OnDevice on_device(m.device);   // a layer split's later stage is sized on its own GPU
    // layer split (2026-10-24): each stage runs its own layers layer-major over the same super-chunk and hands the
    // super-chunk's rows to the next one (lm_prepare_chain); the peer GPU's expert share and the stage helper have
    // no layer-major form
    const bool split = stage_lb_ != 0 || stage_le_ != g.n_layers || next_ != nullptr;
    if (hand_in_ != nullptr) { why = "a layer split's chunk hand-off is in use"; return 0; }
    if (m.pp || helper_ != nullptr || (m.p2p_pool && m.p2p_pool->active()) ||
        (core::peer_portable() && !all_exl3_fused(m.device))) { why = "a peer GPU"; return 0; }
    // the PLE block (layer 1) reads the token history: on a split it runs in a first stage that holds layers 0 and 1
    // (a later stage never reaches it)
    if (split && m.ss->ple.ready() && stage_lb_ <= 1 && !(stage_lb_ == 0 && stage_le_ >= 2)) {
        why = "a layer split whose PLE layer is not in the first stage";
        return 0;
    }
    if (embd_rows != nullptr) { why = "an image prompt"; return 0; }
    // features of run_impl this walk does not carry: KVA's approximate late layers (a prompt that wants them takes the chunk-major path, which has it).
    // The DFlash2 drafter's prompt taps it carries for one stage and one prompt (DF-08: lm_run taps a layer's completed output when the next layer starts)
    if (!tap_layers_.empty() && (split || !on_taps || tap_cap_ <= 0)) { why = "the DFlash2 drafter's prompt taps on a layer split"; return 0; }
    if (kva_config().on) { why = "SLENDER_KVA is on"; return 0; }
    if (stop_at_chunk) { why = "a batch read that yields at chunk boundaries"; return 0; }
    if (force_chunk_ > 0) { why = "a --prefill-pipe plan sets the chunks of this read"; return 0; }   // (left set for run_impl)
#if SLENDER_EXPERT_NIBBLE_BUILT   // the 4-bit expert slots (SLENDER_EXPERT_NIBBLE) are gathered for MMQ only by run_impl
    for (int64_t l = 0; l < g.n_layers; ++l)
        if (core::nibble::layer(l).on) { why = "SLENDER_EXPERT_NIBBLE (the experts are 4-bit slots)"; return 0; }
#endif
    // run_impl's debug hooks on the routing and the rows have no layer-major form
    if (std::getenv("SLENDER_DBG_FEAT") || std::getenv("SLENDER_DBG_ROUTE_OVERRIDE") || std::getenv("SLENDER_PREFILL_DUMP_R_ALL")) {
        why = "a routing or row debug dump";
        return 0;
    }
    const MmqPlan& mp = mmq_plan(m.device);
    if ((int64_t) mp.layer.size() < g.n_layers) { why = "the expert plan has fewer layers than the model"; return 0; }
    const slender::kernels::cpu::ExpertLayout& lay = slender::kernels::cpu::expert_layout();
    // Classify layers on this stage: fused native (moe_fused_iq v2), fused EXL3, WMMA, MMQ, or FP16.
    int64_t n_mmq = 0;
    bool any_fp16 = false, any_fused = false, any_exl3_fused = false, any_wmma = false;
    bool all_lm_iq_fused = true, all_lm_exl3_fused = true;
    bool any_moe_lora_down = false;
    for (int64_t l = stage_lb_; l < stage_le_; ++l) {
#if defined(SLENDER_HAVE_LORA)
        if (lora_ != nullptr && lora_->layer((int) l) != nullptr && lora_->layer((int) l)->moe.down != nullptr)
            any_moe_lora_down = true;
#endif
        const bool wmma_only_l = l < (int64_t) mp.wmma_only.size() && mp.wmma_only[(size_t) l];
        if (lay.native) {
            const auto& f = lay.fmt[(size_t) l];
            if (f.had_gu || f.had_d) { why = "an APR (Hadamard-folded) layer"; return 0; }
            if (f.tail_off || mmq::fp4_activations(f.gu_type)) { why = "an NVFP4 layer"; return 0; }
        }
        if (mp.layer[(size_t) l] || mp.fo[(size_t) l]) {
            if (mp.layer[(size_t) l]) ++n_mmq;
            all_lm_exl3_fused = false;
#if defined(SLENDER_HAVE_LORA)
            const bool lora_moe_gu_mmq = !imma2::moe_enabled() && (lora_ != nullptr && lora_->layer((int) l) != nullptr && lora_->layer((int) l)->has_moe_gu());
#else
            const bool lora_moe_gu_mmq = false;
#endif
            const bool fz_l = !lora_moe_gu_mmq && !wmma_only_l && lay.native && fused_nat_geom(N, FF) &&
                              layer_fused_native_ok(lay, l, (int) N, (int) FF);
            const bool wmma_l = !fz_l && pf_wmma_on(m.device) && lay.native &&
                                wmma_layer_fits(lay.fmt[(size_t) l].gu_type, lay.fmt[(size_t) l].d_type, N, FF, lay.fmt[(size_t) l].tail_off);
            if (wmma_only_l && !wmma_l) { why = "a layer needs the WMMA tiles"; return 0; }
            if (fz_l) {
                any_fused = true;
            } else if (wmma_l) {
                any_wmma = true;
                all_lm_iq_fused = false;
            } else {
                all_lm_iq_fused = false;
            }
        } else {
            if (wmma_only_l) { why = "a layer needs the WMMA tiles"; return 0; }
            all_lm_iq_fused = false;
#if defined(SLENDER_HAVE_LORA)
            const bool lora_moe_gu_l = (lora_ != nullptr && lora_->layer((int) l) != nullptr &&
                                        (lora_->layer((int) l)->moe.gate != nullptr || lora_->layer((int) l)->moe.up != nullptr));
#else
            const bool lora_moe_gu_l = false;
#endif
            const bool exl3_l = !lora_moe_gu_l && m.group_cap == 0 && lay.native &&
                                layer_all_exl3(lay, l) &&
                                slender::kernels::exl3_prefill_fused_enabled(N, FF);
            if (exl3_l) {
                any_exl3_fused = true;
            } else {
                any_fp16 = true;
                all_lm_exl3_fused = false;
            }
        }
    }
    const bool all_lm_iq = all_lm_iq_fused && any_fused;
    const bool all_lm_exl3 = all_lm_exl3_fused && any_exl3_fused;
    const bool all_lm_fused = all_lm_iq || all_lm_exl3;
    const bool need_mixed_h = any_fp16 || any_wmma || any_exl3_fused;
    const bool lm_cpu_rows_off_early = [] {
        const char* v = std::getenv("SLENDER_LM_CPU_ROWS");
        return v == nullptr || v[0] == '\0' || std::atoi(v) <= 0;
    }();
    const bool want_direct_scatter = pf_direct_scatter_enabled() && all_lm_fused && !any_moe_lora_down && lm_cpu_rows_off_early;
    if (m.fused_bufs && !all_lm_fused) { why = "the fused expert layout"; return 0; }
    if (!all_lm_fused && n_mmq > 0 && (!m.grp_gu || !m.grp_d || !m.Xq || !m.H || !m.Hq)) { why = "the MMQ buffers are missing"; return 0; }
    if (any_fp16) {
        bool dq_ok = true;
        for (int i = 0; i < DQ; ++i) dq_ok = dq_ok && m.dq_gu[i] && m.dq_d[i];
        if (!m.Xs || !m.Hh || !dq_ok) { why = "the FP16 expert path's buffers are missing"; return 0; }
    }
    if (any_exl3_fused && !m.Hh) { why = "the EXL3 fused MoE buffers are missing"; return 0; }
    if ((any_wmma || (need_mixed_h && pf_wmma_on(m.device))) && (!m.Xs || !m.Hh)) { why = "the WMMA expert path's buffers are missing"; return 0; }
    if (!m.GU || (!want_direct_scatter && !m.Dm) || (!all_lm_fused && n_mmq > 0 && !m.ids_identity)) { why = "the MoE buffers are missing"; return 0; }
    if (all_lm_iq && !m.H) { why = "the fused MoE buffers are missing"; return 0; }
    const uint64_t nonres_b = lm_by_default_ ? lm_non_resident_bytes(m, stage_lb_, stage_le_) : 0ull;
    if (lm_by_default_) {
        if (nonres_b == 0) { why = "all experts are resident"; return 0; }
        // F01: Keep layer-major active whenever streaming cold experts across chunks is PCIe-meaningful:
        // >= 1 GiB non-resident AND >= 0.25 MiB/tok (1 << 18). Fixes the old 0.75 MiB/tok cliff that rejected
        // EXL3-16.5G on 16 GB 5060 Ti (5.2-5.9 GiB nonres at m.T=8192).
        if (nonres_b < (1ull << 30) || nonres_b < (uint64_t) m.T * (1ull << 18)) {
            why = "chunk-major is already compute-bound for this chunk size";
            return 0;
        }
    }

    // Minimum tokens for layer-major:
    // - auto mode: prompt must spill >= 128 tokens past m.T (so chunk-major would run >= 2 passes over cold experts;
    //   a 48K prompt with m.T=24576 has n=49151 which is 2 full chunks in chunk-major, not < 2*m.T)
    // - explicit mode: allow >= 1 with lm_force_, >= m.T with explicit SLENDER_PREFILL_LM_TOKENS, else > m.T
    if (!lm_force_ && !lm_force_env()) {
        if (lm_by_default_ && n < m.T + 128) { why = "a short prompt"; return 0; }
        if (!lm_by_default_ && lm_tokens_env() <= 0 && n <= m.T) { why = "a short prompt"; return 0; }
    }
    const int64_t chunks_cm = (n + m.T - 1) / m.T;
    const int64_t rem_cm = n - (chunks_cm - 1) * m.T;
    const double tail_frac_cm = (rem_cm >= stream_all_min() || NE <= 0)
                                    ? 1.0
                                    : (1.0 - std::pow((std::max)(0.0, 1.0 - (double) K / (double) NE), (double) rem_cm));
    const double cm_eff_passes = (double) (chunks_cm - 1) + tail_frac_cm;
    const int64_t want_vram = lm_tokens_env() > 0 ? lm_tokens_env() : kLmDefaultOnTokens;
    const int64_t want_host = lm_tokens_env() > 0 ? lm_tokens_env() : kLmDefaultTokens;
    const int64_t S_vram_max = cap > 0 ? (std::min)((std::min)(want_vram, n), cap) : (std::min)(want_vram, n);
    if (S_vram_max <= 0) { why = "a short prompt"; return 0; }

    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    free_b = (std::min)(free_b, (size_t) slender::core::device_free_bytes());
    m.lm.free_mib = (int64_t) (free_b >> 20);

    const slender::kernels::QsaShapes s_qsa = core::qsa_shapes(g);
    const auto align256 = [](size_t b) -> size_t { return (b + 255u) & ~(size_t) 255u; };
    const bool lm_omit_mixed_env = [] {
        const char* v = std::getenv("SLENDER_LM_OMIT_MIXED");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    const bool lm_cpu_rows_off = [] {
        const char* v = std::getenv("SLENDER_LM_CPU_ROWS");
        return v == nullptr || v[0] == '\0' || std::atoi(v) <= 0;
    }();
#if !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    const bool want_gpu_route = lm_gpu_route_env() && !on_routes && lm_cpu_rows_off &&
                                NE > 0 && NE <= 1024 &&
                                (N == 2048 || N == 2560) &&
                                (K == 8 || K == 10) && K <= 16;
#else
    const bool want_gpu_route = false;
#endif
    const bool all_lm_fp16 = any_fp16 && n_mmq == 0 && !any_fused && !any_wmma && !any_exl3_fused;
    const auto fused_bufs_ok_for = [&](int64_t tsub_c) -> bool {
        const int64_t G_c = tsub_c * K;
        const size_t gu_b = (tsub_c < m.T)
                                ? (moe_bufs((size_t) tsub_c, m.g->n_expert, m.fused_bufs, m.layout_tail, m.device).gu * sizeof(float))
                                : m.gu_bytes;
        if (all_lm_exl3) {
            return m.GU != nullptr && m.Hh != nullptr &&
                   gu_b >= slender::kernels::exl3_prefill_group_bytes(G_c, MMQ_GROUP);
        }
        const size_t h_b = (tsub_c < m.T)
                               ? (moe_bufs((size_t) tsub_c, m.g->n_expert, m.fused_bufs, m.layout_tail, m.device).h * sizeof(float))
                               : m.h_bytes;
        return m.GU != nullptr && m.H != nullptr &&
               gu_b >= fused::group_bytes(G_c, MMQ_GROUP) &&
               h_b >= fused_nat_act_bytes(G_c, FF);
    };
    const auto can_omit_mixed = [&](int64_t tsub_c) -> bool {
        if (!lm_omit_mixed_env || !lm_cpu_rows_off) return false;
        // FP16 expert path (e.g. EXL3 on HIP) reads only lb.mixed_h, never lb.mixed (saves 8 KiB/tok = 390-586 MiB).
        if (all_lm_fp16) return true;
        if (!all_lm_fused) return false;
        if (all_lm_iq) return !need_mixed_h && fused_bufs_ok_for(tsub_c) && fused_bufs_ok_for(m.T);
        if (all_lm_exl3) return fused_bufs_ok_for(tsub_c) && fused_bufs_ok_for(m.T);
        return false;
    };

    // F01: Dynamic m.stage tail reclamation (size m.stage to min(max_cells, pos0 + L) for this prompt -> -220..448 MiB)
    uint64_t stage_tail_bytes = 0;
    uint64_t sub_stage_bytes = 0;
    int64_t stage_need_pages = 0;
    if (!split && m.stage_base != nullptr && m.stage_buf_bytes > 0 && max_pos_end > 0) {
        const core::QsaState& q0 = m.ss->qsa_states[m.ss->qsa_primary()];
        if (q0.kv_mode == 1 && q0.n_pages > 0) {
            stage_need_pages = (std::min)(q0.n_pages, (std::max<int64_t>)(1, (max_pos_end + s_qsa.page_size - 1) / s_qsa.page_size));
            sub_stage_bytes = align256((size_t) stage_bytes_for(q0, s_qsa, stage_need_pages));
            if (sub_stage_bytes < m.stage_buf_bytes) {
                stage_tail_bytes = m.stage_buf_bytes - sub_stage_bytes;
            }
        }
    }
    // F01: Contiguous expert staging ring tail (keep 64 slots for slender-lm matching SLENDER_DMA_WINDOW=48,
    // reclaim remaining slots as zero-malloc/zero-refill VRAM pool when contiguous).
    constexpr int kLmRingKeep = 64;
    uint8_t* ring_tail_base = nullptr;
    uint64_t ring_tail_bytes = 0;
    if (!split && m.ring > kLmRingKeep && m.ring_room == 0 && m.stage_dev[0] != nullptr && m.stage_dev[1] != nullptr) {
        const uintptr_t s0 = reinterpret_cast<uintptr_t>(m.stage_dev[0]);
        const uintptr_t stride = reinterpret_cast<uintptr_t>(m.stage_dev[1]) - s0;
        if (stride >= (uintptr_t) MAXBLOB() && (stride & 255u) == 0u) {
            bool contig = true;
            for (int ri = 2; ri < m.ring && ri < RING_MAX; ++ri) {
                if (reinterpret_cast<uintptr_t>(m.stage_dev[ri]) != s0 + (uintptr_t) ri * stride) {
                    contig = false;
                    break;
                }
            }
            if (contig) {
                ring_tail_base = m.stage_dev[kLmRingKeep];
                ring_tail_bytes = (uint64_t) (m.ring - kLmRingKeep) * (uint64_t) stride;
            }
        }
    }
    // F01: Elastic Expert-Cache Pool 3 (contiguous tail of resident xcache [p3_min_slot, borrow_first), keeping >= 128
    // hottest slots untouched; only the exact coldest tail needed by used_p[5] is evicted and refilled in lm_release).
    const bool pool3_env_on = [] {
        const char* v = std::getenv("SLENDER_LM_POOL3");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    int32_t p3_borrow_first = 0;
    int32_t p3_min_slot = 0;
    uint64_t p3_max_bytes = 0;
#if defined(SLENDER_USE_HIP)
    const int64_t p3_min_cache_slots = (n >= 12288) ? 0 : 128;
#else
    const int64_t p3_min_cache_slots = 128;
#endif
    if (pool3_env_on && !split && m.cache != nullptr && m.cache->valid() && !m.cache->sealed() &&
        m.src != nullptr && m.host_res != nullptr && m.cache->slots() > p3_min_cache_slots) {
        p3_borrow_first = (int32_t) m.cache->slots();
        if (m.borrow_base != nullptr) {
            const uint8_t* cbase = m.cache->device_slot(0);
            const uint8_t* bptr = static_cast<const uint8_t*>(m.borrow_base);
            if (cbase != nullptr && bptr >= cbase && bptr <= cbase + m.cache->bytes()) {
                const uint64_t rel = (uint64_t) (bptr - cbase);
                int32_t lo = 0, hi = (int32_t) m.cache->slots();
                while (lo < hi) {
                    const int32_t mid = lo + (hi - lo) / 2;
                    if (m.cache->slot_offset(mid) < rel) lo = mid + 1;
                    else hi = mid;
                }
                p3_borrow_first = lo;
            }
        }
        // Defensive clamp: only borrow slots strictly below m.borrow_base AND <= max resident slot in host_res
        // (so we never overlap m.borrow_base AND never touch VMM-unmapped slots when L04 elastic K/V is active).
        int32_t max_res_slot = -1;
        for (int64_t l_i = 0; l_i < g.n_layers; ++l_i) {
            for (int32_t e_i = 0; e_i < NE; ++e_i) {
                const int32_t sl = m.host_res[(size_t) l_i * (size_t) NE + (size_t) e_i];
                if (sl > max_res_slot) max_res_slot = sl;
            }
        }
        p3_borrow_first = (std::min)(p3_borrow_first, max_res_slot + 1);
        if (p3_borrow_first > (int32_t) m.cache->slots()) p3_borrow_first = (int32_t) m.cache->slots();
        // A10: On HIP long prefills (n >= 12K), allow borrowing up to 100% of xcache [0, p3_borrow_first)
        // when needed (p3_first still steps down from p3_borrow_first by only exact pool3_bytes required),
        // enabling 1 super-chunk up to 65K and 2 super-chunks at 150K on 8 GB RX 6600 / RX 6600M.
        p3_min_slot = (std::min<int32_t>)((int32_t) p3_min_cache_slots, p3_borrow_first);
        if (p3_borrow_first > p3_min_slot) {
            p3_max_bytes = m.cache->slot_offset(p3_borrow_first) - m.cache->slot_offset(p3_min_slot);
        }
    }
    const int64_t room = (int64_t) free_b - lm_margin_bytes(lm_by_default_, p3_max_bytes > 0);

    // 6-pool placement for r_dev == true (0 B FP32 R_host PCIe traffic):
    //   Pool 0: m.region tail above sub_reg (when tsub < m.T, single-stage only)
    //   Pool 1: m.R (R_chunk, m.T * D * 4 bytes, completely unused while r_dev == true)
    //   Pool 2: m.stage tail above sub_stage_bytes (dynamic m.stage sizing to min(max_cells, pos0+L))
    //   Pool 3: m.stage_dev[64..m.ring) ring tail (zero-malloc, zero-refill)
    //   Pool 4: cudaMalloc from free VRAM (up to `room` bytes)
    //   Pool 5: Elastic Expert-Cache Pool 3 (contiguous coldest tail of xcache, refilled in lm_release)
    struct LmPlace {
        int64_t tsub = 0;
        int64_t s = 0;
        uint64_t sub_reg = 0;
        uint64_t malloc_bytes = 0;
        uint64_t pool3_bytes = 0;
        bool use_reg_tail = false;
        bool use_stage_tail = false;
        bool use_ring_tail = false;
        int pool[7] = {-1, -1, -1, -1, -1, -1, -1};
        size_t off[7] = {};
        size_t sz[7] = {};
    };
    const auto lm_group_rows = [&](int64_t tsub_c) -> int64_t {
        return (pf_group_scratch(m.device) && !m.fused_bufs)
                   ? (std::min)(tsub_c * K, group_cap_rows((size_t) tsub_c, m.g->n_expert))
                   : tsub_c * K;
    };
    const auto try_place_vram = [&](int64_t s, int64_t tsub, uint64_t reg_tail, uint64_t sub_reg, LmPlace& out) -> bool {
        const int64_t G_sub = lm_group_rows(tsub);
        const int64_t tab_ints = want_gpu_route ? lm_gpu_table_ints(s * K, G_sub, NE) : lm_table_ints(s * K, G_sub);
        const size_t tab_b = (size_t) tab_ints * 4u;
        const size_t xa_b = need_mixed_h ? (size_t) s * (size_t) N * 2u
                          : any_fused ? fused_nat_act_bytes(s, N) : (size_t) 0;
        const size_t idsw_b = align256((size_t) s * (size_t) K * 4u) + align256((size_t) s * (size_t) K * 4u);
        const bool drop_mixed = can_omit_mixed(tsub);
        out = LmPlace{};
        out.tsub = tsub;
        out.s = s;
        out.sub_reg = sub_reg;
        out.sz[0] = align256((size_t) s * (size_t) D * 4u);         // R
        out.sz[1] = drop_mixed ? (size_t) 0 : align256((size_t) s * (size_t) N * 4u); // mixed (omitted when 100% fused)
        out.sz[2] = align256((size_t) s * (size_t) N * 4u);         // acc
        out.sz[3] = xa_b > 0 ? align256(xa_b) : (size_t) 0;         // mixed_h / xa
        out.sz[4] = align256(tab_b);                                // tab
        out.sz[5] = align256((size_t) s * (size_t) HC * 4u);        // inj
        out.sz[6] = idsw_b;                                         // ids + w
        uint64_t cap_p[6] = {
            reg_tail,
            (uint64_t) m.T * (uint64_t) D * 4ull,
            stage_tail_bytes,
            ring_tail_bytes,
            room > 0 ? (uint64_t) room : (uint64_t) 0,
            p3_max_bytes,
        };
        uint64_t used_p[6] = {0, 0, 0, 0, 0, 0};
        // Largest-first greedy placement:
        //   Linux / HIP / no-Pool-3: zero-refill pools [reg_tail, R_chunk, stage_tail, ring_tail, cudaMalloc] first,
        //   spilling only overflow into Elastic Expert-Cache Pool 3.
        //   Win32 CUDA with Pool-3: prefer already-resident physical VRAM pools [reg_tail, R_chunk, stage_tail,
        //   ring_tail, Pool-3] BEFORE growing a new Pool-4 cudaMalloc near DXGI budget (preventing WDDM shared-VRAM paging).
#if defined(_WIN32) && !defined(SLENDER_USE_HIP)
        static constexpr int pool_order_win[6] = {0, 1, 2, 3, 5, 4};
        static constexpr int pool_order_std[6] = {0, 1, 2, 3, 4, 5};
        const int* const pool_order = (p3_max_bytes > 0) ? pool_order_win : pool_order_std;
#else
        static constexpr int pool_order[6] = {0, 1, 2, 3, 4, 5};
#endif
        constexpr int order[7] = {0, 1, 2, 3, 4, 6, 5};
        for (int oi = 0; oi < 7; ++oi) {
            const int idx = order[oi];
            if (out.sz[idx] == 0) continue;
            bool placed = false;
            for (int pi = 0; pi < 6; ++pi) {
                const int p = pool_order[pi];
                if (used_p[p] + out.sz[idx] <= cap_p[p]) {
                    out.pool[idx] = p;
                    out.off[idx] = (size_t) used_p[p];
                    used_p[p] += out.sz[idx];
                    placed = true;
                    break;
                }
            }
            if (!placed) return false;
        }
        out.use_reg_tail = used_p[0] > 0;
        out.use_stage_tail = used_p[2] > 0;
        out.use_ring_tail = used_p[3] > 0;
        out.malloc_bytes = used_p[4];
        out.pool3_bytes = used_p[5];
        return true;
    };

    const int mode = stage_lb_ > 0 ? 2 : lm_r_env();
    bool r_dev = false;
    int64_t s_use = 0;
    int64_t tsub_use = m.T;
    LmPlace best_vram{};
    bool have_vram = false;

    if (mode != 2) {
        // Candidate sub-chunk sizes: try full m.T first (zero region re-carve), then smaller sub-chunks on
        // single-stage runs to reclaim m.region tail for r_dev=true.
#if defined(SLENDER_USE_HIP)
        const int64_t min_auto_tsub = (std::min)(m.T, (int64_t) 2048);
        const int64_t min_carve_t = 2048;
#else
        // On CUDA auto mode, keep tsub >= min(m.T, 4096) so 55K is never fragmented into 27 tiny 2048-token
        // sub-chunks/expert-groups when 4096/8192 fits (explicit mode still allows 2048).
        const int64_t min_auto_tsub = (std::min)(m.T, (int64_t) 4096);
        const int64_t min_carve_t = 2048;
#endif
        int64_t cands[5] = {m.T, 0, 0, 0, 0};
        int ncands = 1;
        if (!split && m.region != nullptr && m.T > min_carve_t) {
            const int64_t half_t = ((m.T / 2) / 256) * 256;
            const int64_t sub_list[4] = {
                (half_t > 8192 && half_t < m.T) ? half_t : 0,
                8192,
                4096,
                2048,
            };
            for (int i = 0; i < 4; ++i) {
                const int64_t ct = sub_list[i];
                if (ct <= 0 || ct >= m.T) continue;
                if (lm_by_default_ && ct < min_auto_tsub) continue;
                if (m.fused_bufs && !all_lm_exl3 && ct < stream_all_min()) continue;
                bool dup = false;
                for (int j = 0; j < ncands; ++j) if (cands[j] == ct) { dup = true; break; }
                if (!dup && ncands < 5) cands[ncands++] = ct;
            }
        }
        for (int ci = 0; ci < ncands; ++ci) {
            const int64_t ct = cands[ci];
            uint64_t sub_reg = 0, reg_tail = 0;
            if (ct < m.T) {
                sub_reg = align256((size_t) region_bytes_for(m, (size_t) ct, m.fused_bufs, m.layout_tail, s_qsa,
                                                             want_direct_scatter ? 1 : 0));
                if (sub_reg >= m.region_bytes) continue;
                reg_tail = m.region_bytes - sub_reg;
            }
            if (all_lm_fused && !fused_bufs_ok_for(ct)) continue;
            const int64_t min_s_ct = (lm_force_ || lm_force_env()) ? 1
                                   : lm_tokens_env() > 0 ? ct
                                   : lm_by_default_ ? (m.T + 1)
                                   : (std::min)(n, 2 * ct);
            if (S_vram_max < min_s_ct) continue;
            // Find the largest s <= S_vram_max (first try S_vram_max directly, then step down by ct)
            LmPlace pl{};
            bool ok_ct = false;
            if (try_place_vram(S_vram_max, ct, reg_tail, sub_reg, pl)) {
                ok_ct = true;
            } else {
                int64_t s = (S_vram_max / ct) * ct;
                if (s == S_vram_max) s -= ct;
                while (s >= min_s_ct) {
                    if (try_place_vram(s, ct, reg_tail, sub_reg, pl)) { ok_ct = true; break; }
                    s -= ct;
                }
            }
            if (!ok_ct) continue;
            // F01 exact PCIe makespan check (fixing the old saved_b < n * 256 KiB cliff):
            //   CM PCIe = cm_eff_passes * nonres_b
            //   LM PCIe = supers_ct * nonres_b + (supers_ct + 1) * pool3_bytes (streamed + 1x refill)
            const int64_t supers_ct = (n + pl.s - 1) / pl.s;
            if (lm_by_default_) {
                if (supers_ct >= chunks_cm) continue;
                const double cm_stream_b = cm_eff_passes * (double) nonres_b;
                const double lm_stream_b = (double) supers_ct * (double) nonres_b +
                                           (double) (supers_ct + 1) * (double) pl.pool3_bytes;
                const double saved_b = cm_stream_b - lm_stream_b;
                if (saved_b < (double) (1ull << 30) || saved_b < 0.20 * cm_stream_b)
                    continue;
            }
            if (lm_by_default_ && pl.use_reg_tail) {
                const int64_t full_supers = n / pl.s;
                const int64_t rem_tok = n % pl.s;
                const int64_t subchunks_ct =
                    full_supers * ((pl.s + ct - 1) / ct) + (rem_tok > 0 ? (rem_tok + ct - 1) / ct : 0);
                if (ct < min_auto_tsub) continue;
                if (chunks_cm <= 3 && (subchunks_ct >= 3 * chunks_cm || ct < m.T / 2 || subchunks_ct > 7)) continue;
            }
            if (!have_vram) {
                best_vram = pl;
                have_vram = true;
            } else {
                const int64_t supers_best = (n + best_vram.s - 1) / best_vram.s;
                // Prefer strictly fewer super-chunks (1-pass S=L wins!); on equal super-chunks,
                // prefer zero Pool-3 refill (when tsub >= 4096), else larger tsub, then smaller Pool-3, then smaller cudaMalloc.
                const bool pl_better =
                    (supers_ct < supers_best) ||
                    (supers_ct == supers_best &&
                     ((pl.pool3_bytes == 0 && best_vram.pool3_bytes > 0 && pl.tsub >= 4096) ||
                      (!((best_vram.pool3_bytes == 0 && pl.pool3_bytes > 0 && best_vram.tsub >= 4096)) &&
                       (pl.tsub > best_vram.tsub ||
                        (pl.tsub == best_vram.tsub &&
                         (pl.pool3_bytes < best_vram.pool3_bytes ||
                          (pl.pool3_bytes == best_vram.pool3_bytes && pl.malloc_bytes < best_vram.malloc_bytes)))))));
                if (pl_better) {
                    best_vram = pl;
                }
            }
        }
    }

    if (have_vram) {
        r_dev = true;
        s_use = best_vram.s;
        tsub_use = best_vram.use_reg_tail ? best_vram.tsub : m.T;
    } else if (mode == 1) {
        why = "no VRAM for a super-chunk with R in VRAM (" + std::to_string(free_b >> 20) + " MiB free)";
        return 0;
    } else if (lm_by_default_) {
        // NEVER auto-fall-back to r_dev = false (FP32 R_host PCIe traffic is slower than chunk-major)
        why = "residual rows do not fit in VRAM for auto layer-major (" + std::to_string(free_b >> 20) + " MiB free)";
        return 0;
    } else {
        // Explicit SLENDER_PREFILL_LAYER_MAJOR=1 (or SLENDER_PREFILL_LM_R=host / multi-stage): pinned host fallback
        const int64_t min_s = (lm_force_ || lm_force_env()) ? 1 : (lm_tokens_env() > 0 ? m.T : 2 * m.T);
        if (n < min_s) { why = "a short prompt"; return 0; }
        int64_t want_host_safe = want_host;
        if (lm_tokens_env() <= 0) {
            const uint64_t total_ram = slender::platform::total_physical_memory();
            const bool tight_host = (total_ram > 0 && total_ram <= (36ull << 30));
            const auto avail_host = slender::core::available_host_bytes();
            if (tight_host) {
                // On <= 36 GiB hosts, keep host-resident R strictly bounded (<= 1.0 GiB and <= 32768 tokens).
                const int64_t cap_1gib = (int64_t) ((1ull << 30) / (uint64_t) (D * 4));
                want_host_safe = (std::min)(want_host_safe, (std::min<int64_t>)(32768, (std::max)(m.T, cap_1gib)));
            } else if (want_host_safe > 32768) {
                // Only lift host-resident R above 32768 when > 6 GiB free host RAM remains after the allocation.
                const uint64_t need_r_host = (uint64_t) want_host_safe * (uint64_t) D * 4ull;
                if (!avail_host || *avail_host < need_r_host + (6ull << 30)) {
                    want_host_safe = 32768;
                }
            }
        }
        int64_t S = (std::max)(min_s, want_host_safe / m.T * m.T);
        S = (std::min)(S, (n + m.T - 1) / m.T * m.T);
        if (cap > 0) {
            if ((split && !lm_force_ && cap % m.T != 0) || cap < min_s) { why = "the layer split's stages read different chunks"; return 0; }
            S = (std::min)(S, cap);
        }
        const int64_t G = lm_group_rows(m.T);
        const size_t xa_per = need_mixed_h ? (size_t) N * 2u : any_fused ? fused_nat_act_bytes(1, N) : (size_t) 0;
        const bool drop_mixed_host = can_omit_mixed(m.T);
        const auto host_dev_bytes = [&](int64_t s) {
            const uint64_t per = (uint64_t) ((drop_mixed_host ? N : 2 * N) + HC + 2 * K) * 4ull + (uint64_t) xa_per;
            const int64_t tab_ints = want_gpu_route ? lm_gpu_table_ints(s * K, G, NE) : lm_table_ints(s * K, G);
            return (uint64_t) s * per + (uint64_t) tab_ints * 4ull + 4096ull + (uint64_t) m.T * D * 4ull + 256ull;
        };
        int64_t s = S;
        while (s >= min_s && (int64_t) host_dev_bytes(s) > room) s -= m.T;
        if (s < min_s) {
            why = "no VRAM for a super-chunk (" + std::to_string(free_b >> 20) + " MiB free)";
            return 0;
        }
        r_dev = false;
        s_use = s;
        tsub_use = m.T;
    }

    Impl::LmBufs& lb = m.lm;
    const int64_t G = lm_group_rows(tsub_use);
    // pinned host (NUMA-local to this stage's GPU): the routing's copy, the tables, and (host mode) the residual rows
    const int lm_numa = slender::platform::gpu_numa_node(m.device);
    auto host_grow = [lm_numa](int32_t*& p, size_t& have, size_t want_n) -> bool {
        if (have >= want_n) return true;
        if (p) slender::platform::numa_free_pinned(p, have * 4);
        p = nullptr;
        have = 0;
        if (slender::platform::numa_alloc_pinned((void**) &p, want_n * 4, lm_numa, cudaHostRegisterDefault) != cudaSuccess) {
            cudaGetLastError();
            p = nullptr;
            return false;
        }
        have = want_n;
        return true;
    };
    // a super-chunk the pinned RAM cannot hold steps down (halving, in whole sub-chunks) before the walk is given up
    const int64_t min_pin = (lm_force_ || lm_force_env()) ? 1 : (lm_by_default_ ? (m.T + 1) : (lm_tokens_env() > 0 ? tsub_use : (std::min)(n, 2 * tsub_use)));
    for (;;) {
        bool ok = true;
        if (want_gpu_route) {
            const size_t b_want = (size_t) (2 * lm_entries_max(s_use * K, G));
            ok = host_grow(lb.cnt_host, lb.cnt_host_n, (size_t) (NE + 1)) &&
                 host_grow(lb.bounds_host[0], lb.bounds_host_n[0], b_want) &&
                 host_grow(lb.bounds_host[1], lb.bounds_host_n[1], b_want);
        } else {
            const size_t idsw = (size_t) (2 * s_use * K), tab = (size_t) lm_table_ints(s_use * K, G);
            ok = host_grow(lb.idsw_host, lb.idsw_host_n, idsw) && host_grow(lb.tab_host, lb.tab_host_n, tab);
        }
        if (ok && !r_dev) {
            int32_t* rh = (int32_t*) lb.R_host;
            ok = host_grow(rh, lb.R_host_n, (size_t) s_use * D);
            lb.R_host = ok ? (float*) rh : nullptr;
        }
        if (ok) break;
        const int64_t smaller = (s_use / 2) / tsub_use * tsub_use;
        if (smaller < min_pin) { why = "no pinned RAM for the routing tables or the residual rows"; return 0; }
        std::fprintf(stderr, "slenderengine prefill: layer-major: no pinned RAM for a %lld-token super-chunk, trying %lld\n",
                     (long long) s_use, (long long) smaller);
        s_use = smaller;
        if (r_dev) {
            const uint64_t reg_tail = best_vram.use_reg_tail ? (m.region_bytes - best_vram.sub_reg) : (uint64_t) 0;
            if (!try_place_vram(s_use, tsub_use, reg_tail, best_vram.sub_reg, best_vram)) {
                why = "no pinned RAM for the routing tables";
                return 0;
            }
        }
    }

    if (r_dev) {
        void* d = nullptr;
        if (best_vram.malloc_bytes > 0) {
            if (cudaMalloc(&d, best_vram.malloc_bytes) != cudaSuccess) {
                cudaGetLastError();
                why = "the super-chunk's buffers (" + std::to_string(best_vram.malloc_bytes >> 20) + " MiB) do not fit";
                return 0;
            }
        }
        lb.dev = d;
        uint8_t* reg_tail_base = nullptr;
        if (best_vram.use_reg_tail) {
            lb.region_saved = m.region_bytes;
            lb.group_cap_saved = m.group_cap;
            bool sub_ok = true;
            carve_region_ptrs(m, (size_t) tsub_use, m.region, best_vram.sub_reg, m.fused_bufs, m.layout_tail, s_qsa,
                              nullptr, sub_ok, want_direct_scatter ? 1 : 0);
            if (!sub_ok || ((any_wmma || (need_mixed_h && pf_wmma_on(m.device))) && (!m.Xs || !m.Hh)) ||
                (any_exl3_fused && !m.Hh)) {
                if (d) cudaFree(d);
                lb.dev = nullptr;
                bool rok = true;
                m.region_bytes = lb.region_saved;
                m.group_cap = lb.group_cap_saved;
                carve_region_ptrs(m, (size_t) m.T, m.region, m.region_bytes, m.fused_bufs, m.layout_tail, s_qsa, nullptr, rok);
                why = "sub-chunk region re-carve failed";
                return 0;
            }
            m.group_cap = pf_group_scratch(m.device) && !m.fused_bufs ? group_cap_rows((size_t) tsub_use, m.g->n_expert) : 0;
            lb.region_carved = true;
            reg_tail_base = m.region + best_vram.sub_reg;
        }
        uint8_t* stage_tail_ptr = nullptr;
        if (best_vram.use_stage_tail && m.stage_base != nullptr && stage_need_pages > 0) {
            bool st_ok = true;
            const core::QsaState& q0 = m.ss->qsa_states[m.ss->qsa_primary()];
            carve_stage_ptrs(q0, s_qsa, m.stage_base, sub_stage_bytes, stage_need_pages, m.stage, st_ok);
            if (!st_ok) {
                lm_release();
                why = "dynamic KV staging re-carve failed";
                return 0;
            }
            lb.stage_carved = true;
            stage_tail_ptr = m.stage_base + sub_stage_bytes;
        }
        uint8_t* ring_tail_ptr = nullptr;
        if (best_vram.use_ring_tail && ring_tail_base != nullptr) {
            lb.ring_tail_used = true;
            lb.lm_stage_n = kLmRingKeep;
            ring_tail_ptr = ring_tail_base;
        }
        uint8_t* p3_base = nullptr;
        lb.p3_evicted.clear();
        lb.p3_slot_limit = INT32_MAX;
        lb.p3_bytes = 0;
        if (best_vram.pool3_bytes > 0) {
            const uint64_t end_off = m.cache->slot_offset(p3_borrow_first);
            int32_t p3_first = p3_borrow_first;
            while (p3_first > p3_min_slot && (end_off - m.cache->slot_offset(p3_first)) < best_vram.pool3_bytes) {
                --p3_first;
            }
            if (end_off - m.cache->slot_offset(p3_first) < best_vram.pool3_bytes) {
                lm_release();
                why = "Pool-3 expert-cache span too small";
                return 0;
            }
            p3_base = const_cast<uint8_t*>(m.cache->device_slot(p3_first));
            lb.p3_slot_limit = p3_first;
            lb.p3_bytes = end_off - m.cache->slot_offset(p3_first);
            for (int64_t l_i = 0; l_i < g.n_layers; ++l_i) {
                for (int32_t e_i = 0; e_i < NE; ++e_i) {
                    const int32_t sl = m.host_res[(size_t) l_i * (size_t) NE + (size_t) e_i];
                    if (sl >= p3_first && sl < p3_borrow_first) {
                        lb.p3_evicted.push_back({(int32_t) l_i, e_i, sl});
                    }
                }
            }
        }
        uint8_t* pool_base[6] = {reg_tail_base, (uint8_t*) m.R, stage_tail_ptr, ring_tail_ptr, (uint8_t*) d, p3_base};
        auto ptr_of = [&](int idx) -> uint8_t* {
            return best_vram.pool[idx] >= 0 ? pool_base[best_vram.pool[idx]] + best_vram.off[idx] : nullptr;
        };
        lb.R = (float*) ptr_of(0);
        lb.mixed = (float*) ptr_of(1);
        lb.acc = (float*) ptr_of(2);
        if (need_mixed_h) {
            lb.mixed_h = (uint16_t*) ptr_of(3);
            // A pack with some FP16 layers (gate type != up type) and some fused ones: every layer writes this buffer in its own
            // format right before it reads it, on the same stream, so both views can share it.  lm_layer_fused checks the size.
            // With xa left null the three mixed layers of a Q4_K_XL pack put all 40 layers on the FP16 path.
            lb.xa = any_fused ? (void*) lb.mixed_h : nullptr;
            lb.xa_bytes = any_fused ? best_vram.sz[3] : 0;
        } else if (any_fused) {
            lb.mixed_h = nullptr;
            lb.xa = ptr_of(3);
            lb.xa_bytes = best_vram.sz[3];
        } else {
            lb.mixed_h = nullptr;
            lb.xa = nullptr;
            lb.xa_bytes = 0;
        }
        lb.tab = (int32_t*) ptr_of(4);
        lb.tab_n = (size_t) (want_gpu_route ? lm_gpu_table_ints(s_use * K, G, NE) : lm_table_ints(s_use * K, G));
        lb.inj = (float*) ptr_of(5);
        uint8_t* idsw_p = ptr_of(6);
        lb.ids = (int32_t*) idsw_p;
        lb.w = (float*) (idsw_p + align256((size_t) s_use * (size_t) K * 4u));
        lb.R2 = nullptr;
    } else {
        const size_t xa_b = need_mixed_h ? (size_t) s_use * (size_t) N * 2u
                          : any_fused ? fused_nat_act_bytes(s_use, N) : (size_t) 0;
        const size_t tab = (size_t) (want_gpu_route ? lm_gpu_table_ints(s_use * K, G, NE) : lm_table_ints(s_use * K, G));
        const bool drop_mixed_host = can_omit_mixed(m.T);
        const uint64_t bytes = (drop_mixed_host ? 1ull : 2ull) * align256((size_t) s_use * (size_t) N * 4u) +
                               (xa_b > 0 ? align256(xa_b) : 0ull) +
                               align256((size_t) s_use * (size_t) HC * 4u) +
                               align256((size_t) s_use * (size_t) K * 4u) * 2ull +
                               align256(tab * 4u) +
                               align256((size_t) m.T * (size_t) D * 4u) + 256ull;
        void* d = nullptr;
        if (cudaMalloc(&d, bytes) != cudaSuccess) {
            cudaGetLastError();
            why = "the super-chunk's buffers (" + std::to_string(bytes >> 20) + " MiB) do not fit";
            return 0;
        }
        lb.dev = d;
        uint8_t* q = (uint8_t*) d;
        auto carve_b = [&](size_t b) { uint8_t* p = q; q += align256(b); return p; };
        lb.mixed = drop_mixed_host ? nullptr : (float*) carve_b((size_t) s_use * N * 4);
        lb.acc = (float*) carve_b((size_t) s_use * N * 4);
        if (need_mixed_h) {
            lb.mixed_h = (uint16_t*) carve_b((size_t) s_use * N * 2);
            lb.xa = any_fused ? (void*) lb.mixed_h : nullptr;   // as above: shared with the fused layers
            lb.xa_bytes = any_fused ? align256((size_t) s_use * N * 2) : 0;
        } else if (any_fused) {
            lb.mixed_h = nullptr;
            lb.xa = carve_b(xa_b);
            lb.xa_bytes = align256(xa_b);
        } else {
            lb.mixed_h = nullptr;
            lb.xa = nullptr;
            lb.xa_bytes = 0;
        }
        lb.inj = (float*) carve_b((size_t) s_use * HC * 4);
        lb.ids = (int32_t*) carve_b((size_t) s_use * K * 4);
        lb.w = (float*) carve_b((size_t) s_use * K * 4);
        lb.R = nullptr;
        lb.tab = (int32_t*) carve_b(tab * 4);
        lb.tab_n = tab;
        lb.R2 = (float*) carve_b((size_t) m.T * D * 4);
    }
    for (int b = 0; b < 2; ++b)
        for (cudaEvent_t* e : {&lb.ev_in[b], &lb.ev_done[b], &lb.ev_out[b]})
            if (*e == nullptr && cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                *e = nullptr;
                why = "the copy events";
                lm_release();
                return 0;
            }
    lb.r_dev = r_dev;
    lb.S = s_use;
    lb.tsub = tsub_use;
    lb.gpu_route = want_gpu_route;
    lb.direct_scatter = want_direct_scatter;
    return s_use;
}

// A layer split: every stage gets the same super-chunk (the smallest any of them fits), re-sized until they agree.
int64_t Prefill::lm_prepare_chain(int64_t n, std::string& why, int64_t max_pos_end) {
    // a later stage's hand_in_ still points at the last chunk a chunk-major prompt handed it (run_impl never clears it):
    // with no hand-off in flight that is stale, not in use (a short prompt first would otherwise turn layer-major off
    // for every later prompt)
    for (Prefill* p = this; p->next_ != nullptr; p = p->next_)
        if (p->next_run_.valid()) { why = "a layer split's chunk hand-off is in flight"; return 0; }
    for (Prefill* p = next_; p != nullptr; p = p->next_) {
        p->hand_in_ = nullptr;
        p->hand_ev_ = nullptr;
        p->hand_pieces_ = 0;
        p->hand_p2p_ = false;
        p->hand_p2p_ready_ = nullptr;
        p->hand_p2p_consumed_ = nullptr;
    }
    int64_t cap = 0;
    for (int round = 0; round < 4; ++round) {
        bool same = true;
        for (Prefill* p = this; p != nullptr; p = p->next_) {
            Impl::LmBufs& lb = p->impl_->lm;
            if (lb.S > 0 && lb.S == cap) continue;
            if (lb.S > 0) p->lm_release();
            const int64_t s = p->lm_prepare(n, why, cap, max_pos_end);
            if (s <= 0) {
                if (p != this)
                    why = "layers " + std::to_string(p->stage_lb_) + ".." + std::to_string(p->stage_le_) + ": " + why;
                lm_release_chain();
                return 0;
            }
            if (cap > 0 && s != cap) same = false;
            cap = s;
        }
        if (same) {
            // even super-chunks (SLENDER_PREFILL_LM_EVEN, default on): n split into the same number of super-chunks
            // of near-equal size (32K at a 28K fit: 2 x 16K, not 28K + 4K), so a stage's residual rows fit VRAM
            // and a layer split's stages overlap on every super-chunk
            const int64_t T = impl_->lm.tsub > 0 ? impl_->lm.tsub : impl_->T;
            const int64_t k = (n + cap - 1) / cap;
            const int64_t even = ((n + k - 1) / k + T - 1) / T * T;
            if (k < 2 || even >= cap || !lm_even_env()) return cap;
            for (Prefill* p = this; p != nullptr; p = p->next_) {
                p->lm_release();
                if (p->lm_prepare(n, why, even, max_pos_end) != even) {
                    if (p != this)
                        why = "layers " + std::to_string(p->stage_lb_) + ".." + std::to_string(p->stage_le_) + ": " + why;
                    lm_release_chain();
                    return 0;
                }
            }
            return even;
        }
    }
    why = "the layer split's stages found no common super-chunk";
    lm_release_chain();
    return 0;
}

void Prefill::lm_release_chain() {
    for (Prefill* p = this; p != nullptr; p = p->next_)
        if (p->impl_) p->lm_release();
}

bool Prefill::run_layer_major(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    Seg one;
    one.tokens = tokens;
    one.n = n;
    one.pos0 = pos0;
    return lm_run(std::vector<Seg>{one}, 0, nullptr, err);
}

// Several prompts in ONE layer-major pass (PAR-H, 2026-10-30): the super-chunk is a list of sub-chunks, each from one
// prompt ("segment") with its own sessions; a layer's attention halves run per sub-chunk against that segment's
// session (GDN / QSA / PLE state), and the layer's experts are staged ONCE for every sub-chunk of the super-chunk -
// the streamed experts cost is shared by the prompts.  A single segment with no sessions given is exactly the usual run.
bool Prefill::run_multi(const std::vector<Seg>& segs, std::string& err) {
    err.clear();
    if (segs.empty()) { err = "prefill: no prompt"; return false; }
    {
        int64_t max_end = 0;
        for (const Seg& sg : segs) if (sg.pos0 + sg.n > max_end) max_end = sg.pos0 + sg.n;
        if (max_end > 0 && !core::qsa_kv_host_ensure(max_end)) {
            err = "prefill: lazy host KV growth failed";
            return false;
        }
    }
    int64_t total = 0;
    for (const Seg& sg : segs) total += sg.n;
    std::string why;
    if (hand_in_ != nullptr || !impl_) { err = "prefill: multi-prompt read declined (chunk hand-off in use)"; return false; }
    if (!slender::prefill::bco_taps_allowed(!tap_layers_.empty(), next_ != nullptr, static_cast<bool>(on_taps), tap_cap_)) {
        err = "prefill: multi-prompt read declined (the DFlash2 prompt taps are for one prompt)";
        return false;
    }
    if (has_device_images() && segs.size() > 1) { err = "prefill: multi-prompt read declined (device image embeddings are for one prompt)"; return false; }
    struct ForceOff {
        std::vector<std::pair<Prefill*, bool>> saved;
        explicit ForceOff(Prefill* h) {
            for (Prefill* q = h; q != nullptr; q = q->next_) {
                saved.emplace_back(q, q->lm_by_default_);
                q->lm_force_ = true;
                q->lm_by_default_ = false;
            }
        }
        ~ForceOff() {
            for (const auto& kv : saved) {
                kv.first->lm_force_ = false;
                kv.first->lm_by_default_ = kv.second;
            }
        }
    } force_off{this};
    int64_t max_pos_end = 0;
    for (const Seg& sg : segs) max_pos_end = (std::max)(max_pos_end, sg.pos0 + sg.n);
    if (lm_prepare_chain(total, why, max_pos_end) <= 0) { err = "prefill: multi-prompt read declined: " + why; return false; }
    reset_prompt_counts_chain();
    bool ok = lm_run(segs, 0, nullptr, err);
    std::string drain_err;
    if (!drain_pipeline(drain_err) && ok) {
        ok = false;
        err = drain_err;
    }
    merge_prompt_counts_chain();
    for (Prefill* q = this; q != nullptr; q = q->next_) q->lm_mid_ = false;
    lm_release_chain();
    return ok;
}

bool Prefill::lm_run(const std::vector<Seg>& segs, int depth, const std::vector<LmSub>* given_super, std::string& err) {
    err.clear();
    {
        int64_t max_end = 0;
        for (const Seg& sg : segs) {
            if (sg.pos0 + sg.n > max_end) max_end = sg.pos0 + sg.n;
        }
        if (max_end > 0 && !core::qsa_kv_host_ensure(max_end)) {
            err = "prefill (layer-major): lazy host KV growth failed";
            return false;
        }
    }
    Impl& m = *impl_;
    const core::OnDevice on_device(m.device);
#if defined(SLENDER_HAVE_LORA)
    if (!ensure_pf_lora_h(m.pf_lora_h, m.pf_lora_h_bytes, lora_, (std::max)(m.T_max, m.T), err)) return false;
    PfLoraScope pf_lora_scope(lora_ ? m.pf_lora_h : nullptr);
#endif
    const core::ModelGeometry& g = *m.g;
    // the session of segment i on THIS stage: the segment's own (stage depth `depth`), else this stage's main session
    auto ss_of = [&](size_t i) -> core::SessionState* {
        const Seg& sg = segs[i];
        return (size_t) depth < sg.stage_ss.size() && sg.stage_ss[(size_t) depth] != nullptr ? sg.stage_ss[(size_t) depth] : m.ss;
    };
    core::SessionState* ssp = ss_of(0);
    int64_t n = 0;                       // all the prompts' tokens
    for (const Seg& sg : segs) n += sg.n;
    const int64_t pos0 = segs[0].pos0;   // (only the progress line's)
    const auto t_start = Clock::now();
    const cudaStream_t cs = (cudaStream_t) m.cs;
    Impl::LmBufs& lb = m.lm;
    if (!lb.p3_evicted.empty()) lb.p3_dirty = true;
    const int64_t L = g.n_layers;
    // a layer split's stage (2026-10-24): its layers [LB, LE); a later stage's rows arrive in R_host, written by the
    // stage before it, and a stage before the last writes its final rows into the next stage's R_host, then runs
    // the next stage on that super-chunk on a thread while it reads its own next super-chunk (one hand-off buffer:
    // its final pass waits until the next stage has finished the previous one)
    const int64_t LB = stage_lb_, LE = stage_le_;
    if (hand_in_ == nullptr) stopped_at_ = -1;   // (stop_at_chunk is declined: this run reads every token)
    slender::kernels::QsaShapes s = core::qsa_shapes(g);   // as 0.2.2's run_impl
    std::vector<std::array<int32_t, 2>> prevs(segs.size());
    for (size_t i = 0; i < segs.size(); ++i) prevs[i] = {ss_of(i)->ple_prev[0], ss_of(i)->ple_prev[1]};
    PfTimer pt;
    // the MMQ row table lives in the borrowed cache slots when the prompt path borrows: written for every prompt
    // (none without an MMQ layer: the FP16 path has no such table)
    if (m.ids_identity) mmq::iota(m.ids_identity, m.T * K, m.cs);
    // ---- the PLE rows, read per chunk on a thread as run_impl does (the same state machine, in chunk order)
    const bool ple_on = m.ss->ple.ready();
    const bool ple_batch_env = ple_batch_enabled();
    const bool ple_batch = ple_on && ple_batch_env && slender::kernels::ple_native_postops_enabled() &&
                           (m.ss->ple.w.key_bf16 != nullptr || m.ss->ple.w.key_native_data != nullptr) &&
                           m.region_bytes / ((uint64_t) (3 * D + N + 4) * 4 + (uint64_t) N * 2 + 4096) >= 64;
    // ---- the plan.  A segment is cut into pieces of at most S tokens (the usual super-chunks), each piece into
    // sub-chunks of m.T tokens from the piece's start; pieces of several segments are packed into one super-chunk while
    // their rows fit S.  One segment: exactly the usual super-chunks.
    const int64_t S = m.lm.S;
    // the sub-chunk size of a multi-prompt read: what every stage of the chain can take (the stages' chunks may differ)
    int64_t tsub = lb.tsub > 0 ? lb.tsub : m.T;
    if (lm_force_)
        for (const Prefill* q = this; q != nullptr; q = q->next_) {
            const int64_t qt = q->impl_->lm.tsub > 0 ? q->impl_->lm.tsub : q->impl_->T;
            tsub = (std::min)(tsub, qt);
        }
    std::vector<std::vector<LmSub>> supers_own;
    const std::vector<std::vector<LmSub>>* supers_p = &supers_own;
    std::vector<std::vector<LmSub>> one_given;
    if (given_super != nullptr) {
        one_given.push_back(*given_super);
        supers_p = &one_given;
    } else {
        std::vector<LmSub> cur;
        int64_t cur_rows = 0;
        for (size_t si = 0; si < segs.size(); ++si)
            for (int64_t p0s = 0; p0s < segs[si].n; p0s += S) {
                const int64_t piece = std::min(S, segs[si].n - p0s);
                if (!cur.empty() && cur_rows + piece > S) {
                    supers_own.push_back(std::move(cur));
                    cur.clear();
                    cur_rows = 0;
                }
                for (int64_t c0s = 0; c0s < piece; c0s += tsub) {
                    LmSub sb;
                    sb.seg = (int) si;
                    sb.c0 = p0s + c0s;
                    sb.T = std::min(tsub, piece - c0s);
                    sb.t0 = cur_rows + c0s;
                    cur.push_back(sb);
                }
                cur_rows += piece;
            }
        if (!cur.empty()) supers_own.push_back(std::move(cur));
    }
    const std::vector<std::vector<LmSub>>& supers = *supers_p;
    std::vector<std::pair<int, int>> flat;   // every sub-chunk in order: (super-chunk, sub-chunk)
    for (size_t si = 0; si < supers.size(); ++si)
        for (size_t c = 0; c < supers[si].size(); ++c) flat.push_back({(int) si, (int) c});
    std::vector<int64_t> flat_base(supers.size(), 0);
    for (size_t si = 1; si < supers.size(); ++si) flat_base[si] = flat_base[si - 1] + (int64_t) supers[si - 1].size();
    auto sub_at = [&](int64_t gi) -> const LmSub& { return supers[(size_t) flat[(size_t) gi].first][(size_t) flat[(size_t) gi].second]; };
    const std::array<int32_t, 2> prev_none{-1, -1};
    (void) prev_none;
    std::vector<std::array<int32_t, 2>> prev0s = prevs;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    const bool ple_p2p = ple_on && m.ss->ple.p2p_pool != nullptr && m.ss->ple.p2p_pool->valid();
#else
    const bool ple_p2p = false;
#endif
    const bool ple_async = !ple_p2p && ple_async_on();
    int ple_dev = 0;
    (void) cudaGetDevice(&ple_dev);
    // Grow ple_emb_host[0..n_ple_bufs-1] up front on the main thread before spawning any async ple_next helper so
    // ple_gather NEVER calls cudaFreeHost/cudaHostAlloc concurrently with active GPU prefill.
    if (ple_on && !ple_p2p && !flat.empty()) {
        size_t ple_max_T = 0;
        for (size_t gi = 0; gi < flat.size(); ++gi)
            ple_max_T = (std::max)(ple_max_T, (size_t) sub_at((int64_t) gi).T);
        if (ple_max_T > 0) {
            const int n_ple_bufs = (flat.size() > 1) ? 2 : 1;
            const size_t ple_need_bytes = m.ple_host_need_bytes(ple_max_T, (size_t) m.g->n_embd, m.ss->ple.table);
            for (int b = 0; b < n_ple_bufs; ++b) {
                if (ple_need_bytes > m.ple_emb_host_bytes[b]) {
                    m.ensure_ple_emb_host_bytes(b, ple_need_bytes);
                }
                const size_t need_rows = ple_max_T * (size_t) slender::kernels::PLE_N_HEADS;
                if (m.ple_rows[b].size() < need_rows) m.ple_rows[b].resize(need_rows);
            }
        }
    }
    struct LmPleDrain {
        cudaStream_t stream;
        ~LmPleDrain() { if (stream) (void) cudaStreamSynchronize(stream); }
    } lm_ple_drain{m.ple_copy};
    // Whole-super-chunk double-buffered raw PLE gather for compact formats (IQ4_NL / Q8_0 / Q5_0):
    // 1 LBA-sorted, globally page-deduplicated Direct-IO batch per super-chunk (instead of nc separate queue drains),
    // with super-chunk sci+1 overlapping Layers 1..47 of super-chunk sci, and sub-chunk H2D uploads on m.ple_copy.
    size_t lm_ple_rb = 0;
    size_t lm_ple_row_stride = 0;
    uint8_t lm_ple_kind = 0;
    int64_t lm_ple_max_Sn = 0;
    bool lm_ple_super_on = false;
    if (ple_on && !ple_p2p && LB <= 1 && LE > 1 && !supers.empty() &&
        ple_compact_on() && m.ple_has_raw_dev() && m.ss->ple.table != nullptr && m.ss->ple.table->is_open() &&
        m.ple_pageable[0].empty() && (flat.size() <= 1 || m.ple_pageable[1].empty()) &&
        m.ple_emb_host[0] != nullptr && (flat.size() <= 1 || m.ple_emb_host[1] != nullptr)) {
        const auto fid = m.ss->ple.table->format_id();
        lm_ple_kind = fid == slender::kernels::PleFormat::IQ4_NL ? 1
                    : fid == slender::kernels::PleFormat::Q8_0   ? 2
                    : fid == slender::kernels::PleFormat::Q5_0   ? 3 : 0;
        lm_ple_rb = (size_t) m.ss->ple.table->row_bytes();
        lm_ple_row_stride = (size_t) slender::kernels::PLE_N_HEADS * lm_ple_rb;
        size_t max_sub_T = 0;
        for (const auto& ssubs : supers) {
            int64_t sn = 0;
            for (const LmSub& sb : ssubs) {
                sn = (std::max)(sn, sb.t0 + sb.T);
                max_sub_T = (std::max)(max_sub_T, (size_t) sb.T);
            }
            lm_ple_max_Sn = (std::max)(lm_ple_max_Sn, sn);
        }
        constexpr uint64_t kLmPleSuperMaxBytes = 384ull << 20;
        uint64_t ple_super_cap = kLmPleSuperMaxBytes;
        const uint64_t per_buf_div = supers.size() > 1 ? 16ull : 8ull;
        if (const auto avail_host = slender::core::available_host_bytes(); avail_host && *avail_host > 0) {
            ple_super_cap = (std::min)(ple_super_cap, *avail_host / per_buf_div);
        } else if (const uint64_t total_ram = slender::platform::total_physical_memory(); total_ram > 0) {
            ple_super_cap = (std::min)(ple_super_cap, total_ram / per_buf_div);
        }
        const size_t max_sub_bytes = max_sub_T * lm_ple_row_stride;
        const size_t host_cap_bytes =
            (flat.size() > 1) ? (std::min)(m.ple_emb_host_bytes[0], m.ple_emb_host_bytes[1]) : m.ple_emb_host_bytes[0];
        if (lm_ple_kind != 0 && lm_ple_row_stride > 0 && lm_ple_max_Sn > 0 &&
            max_sub_bytes <= m.ple_raw_dev_bytes && max_sub_bytes <= host_cap_bytes &&
            (uint64_t) lm_ple_max_Sn <= ple_super_cap / (uint64_t) lm_ple_row_stride) {
            lm_ple_super_on = true;
        }
    }
    std::vector<uint8_t> lm_ple_raw[2];
    std::vector<uint32_t> lm_ple_rows[2];
    bool lm_ple_super_pinned = false;
    if (lm_ple_super_on) {
        const size_t super_buf_count = supers.size() > 1 ? 2u : 1u;
        const size_t super_bytes = (size_t) lm_ple_max_Sn * lm_ple_row_stride;
        const size_t super_rows = (size_t) lm_ple_max_Sn * (size_t) slender::kernels::PLE_N_HEADS;
        // Pillar F06: Prefer pinned m.ple_super_host[b] so sub-chunk DMAs run directly into double-buffered
        // m.ple_raw_dev[2] with ZERO std::memcpy and ZERO host cudaEventSynchronize!
        bool all_pinned = !force_pageable();
        for (size_t b = 0; all_pinned && b < super_buf_count; ++b) {
            if (!m.ensure_ple_super_host_bytes((int) b, super_bytes)) all_pinned = false;
        }
        try {
            for (size_t b = 0; b < super_buf_count; ++b) {
                lm_ple_rows[b].resize(super_rows);
                if (!all_pinned) lm_ple_raw[b].resize(super_bytes);
            }
            lm_ple_super_pinned = all_pinned;
        } catch (const std::bad_alloc&) {
            lm_ple_raw[0].clear();
            lm_ple_raw[1].clear();
            lm_ple_rows[0].clear();
            lm_ple_rows[1].clear();
            lm_ple_super_on = false;
            lm_ple_super_pinned = false;
        }
    }
    struct LmPleSuperState {
        std::mutex mu;
        std::condition_variable cv;
        std::atomic<int64_t> ready_subs{0};
        std::atomic<bool> failed{false};
        std::atomic<bool> stop{false};
        std::string err;
        std::future<void> fut;
        void reset() {
            if (fut.valid()) {
                stop.store(true, std::memory_order_release);
                fut.wait();
            }
            ready_subs.store(0, std::memory_order_relaxed);
            failed.store(false, std::memory_order_relaxed);
            stop.store(false, std::memory_order_relaxed);
            err.clear();
        }
        ~LmPleSuperState() { reset(); }
    } lm_ple_state[2];
    // Sub-chunk-streaming producer-consumer PLE gather: gathers subs[0] first and signals immediately so Layer 1
    // sub-chunk 0 starts in ~150-300 ms instead of blocking on all 55K NVMe tokens, then streams remaining sub-chunks
    // in LBA-sorted <= 16K-token batches overlapped behind Layer 0/1 compute.
    auto ple_gather_super_run = [&m, &segs, &prev0s, &supers, &lm_ple_raw, &lm_ple_rows,
                                 lm_ple_super_pinned, lm_ple_row_stride, ple_dev, &lm_ple_state](
                                    size_t sci_idx, int buf, bool notify_streaming) {
        LmPleSuperState& st = lm_ple_state[buf];
        auto fail = [&](const std::string& msg) {
            {
                std::lock_guard<std::mutex> lk(st.mu);
                st.err = msg.empty() ? "prefill (layer-major): PLE gather failed" : msg;
                st.failed.store(true, std::memory_order_release);
            }
            st.cv.notify_all();
        };
        const std::vector<LmSub>& ssubs = supers[sci_idx];
        const int64_t nc_s = (int64_t) ssubs.size();
        if (nc_s <= 0) {
            {
                std::lock_guard<std::mutex> lk(st.mu);
                st.ready_subs.store(0, std::memory_order_release);
            }
            st.cv.notify_all();
            return;
        }
        // Multi-super-chunk reuse of m.ple_super_host[buf] (sci_idx >= 2): ensure ple_copy finished reading it.
        if (lm_ple_super_pinned && sci_idx >= 2 && m.ple_super_done[buf] != nullptr) {
            if (cudaSetDevice(ple_dev) != cudaSuccess ||
                cudaEventSynchronize(m.ple_super_done[buf]) != cudaSuccess) {
                fail(std::string("prefill (layer-major): waiting for super-chunk PLE buffer failed: ") +
                     cudaGetErrorString(cudaGetLastError()));
                return;
            }
        }
        uint8_t* const dst_base = lm_ple_super_pinned ? m.ple_super_host[buf] : lm_ple_raw[buf].data();
        constexpr int64_t kPleStreamBatchTok = 16384;
        int64_t c_lo = 0;
        while (c_lo < nc_s) {
            if (st.stop.load(std::memory_order_acquire)) return;
            int64_t c_hi = c_lo + 1;
            const int64_t t0_lo = ssubs[(size_t) c_lo].t0;
            int64_t batch_T = ssubs[(size_t) c_lo].T;
            if (!notify_streaming || c_lo > 0) {
                const int64_t tok_limit = notify_streaming ? kPleStreamBatchTok : INT64_MAX;
                while (c_hi < nc_s &&
                       ssubs[(size_t) c_hi].t0 == t0_lo + batch_T &&
                       batch_T + ssubs[(size_t) c_hi].T <= tok_limit) {
                    batch_T += ssubs[(size_t) c_hi].T;
                    ++c_hi;
                }
            }
            for (int64_t ci = c_lo; ci < c_hi; ++ci) {
                const LmSub& sb = ssubs[(size_t) ci];
                const int64_t* tokens = segs[(size_t) sb.seg].tokens;
                const int64_t c0 = sb.c0, T = sb.T, t0 = sb.t0;
                const std::array<int32_t, 2>& prev0 = prev0s[(size_t) sb.seg];
                auto at = [&](int64_t i) { return i < 2 ? prev0[(size_t) i] : (int32_t) tokens[i - 2]; };
                int32_t pv[2] = {at(c0), at(c0 + 1)};
                for (int64_t t = 0; t < T; ++t) {
                    const int32_t tok = (int32_t) tokens[c0 + t];
                    slender::kernels::ngram_rows(&tok, pv, 1, m.ss->ple.consts,
                                                lm_ple_rows[buf].data() + (size_t) (t0 + t) * slender::kernels::PLE_N_HEADS);
                    pv[0] = pv[1];
                    pv[1] = tok;
                }
            }
            std::string local_err;
            if (!m.ss->ple.table->gather_raw_batch(lm_ple_rows[buf].data() + (size_t) t0_lo * slender::kernels::PLE_N_HEADS,
                                                   (size_t) batch_T,
                                                   dst_base + (size_t) t0_lo * lm_ple_row_stride, local_err)) {
                fail(local_err);
                return;
            }
            {
                std::lock_guard<std::mutex> lk(st.mu);
                st.ready_subs.store(c_hi, std::memory_order_release);
            }
            st.cv.notify_all();
            c_lo = c_hi;
        }
    };
    const bool ple_is_direct = (m.ss != nullptr && m.ss->ple.table != nullptr &&
                                m.ss->ple.table->mode() == slender::kernels::PleIo::Direct);
    static const bool ple_direct_stream_env = [] {
        const char* v = std::getenv("SLENDER_PLE_DIRECT_STREAM");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    // Direct-IO (O_DIRECT / FILE_FLAG_NO_BUFFERING) relies on 1 global LBA-sorted sweep with 4 KiB page dedup
    // and 16 KiB adjacent-page coalescing across the whole super-chunk; splitting into multiple Direct-IO calls
    // causes ~22% extra disk IOPS from cross-batch same-page misses. For RAM/Mmap (OS-cached), stream subs[0]
    // first + <= 16K batches so Layer 1 sub-chunk 0 starts immediately with zero I/O penalty.
    const bool ple_stream_subs = !ple_is_direct || ple_direct_stream_env;
    auto launch_ple_super = [&](size_t sci_idx, int buf) {
        LmPleSuperState& st = lm_ple_state[buf];
        st.reset();
        st.fut = std::async(std::launch::async, [&ple_gather_super_run, sci_idx, buf, ple_stream_subs] {
            prepare_ple_thread();
            ple_gather_super_run(sci_idx, buf, /*notify_streaming=*/ple_stream_subs);
        });
    };
    auto wait_ple_sub = [&](int buf, int64_t need_c, std::string& e) -> bool {
        if (!ple_async) return true;
        LmPleSuperState& st = lm_ple_state[buf];
        if (st.ready_subs.load(std::memory_order_acquire) > need_c) return true;
        std::unique_lock<std::mutex> lk(st.mu);
        st.cv.wait(lk, [&] {
            return st.ready_subs.load(std::memory_order_acquire) > need_c ||
                   st.failed.load(std::memory_order_acquire);
        });
        if (st.failed.load(std::memory_order_acquire)) {
            e = st.err.empty() ? "prefill (layer-major): PLE gather failed" : st.err;
            return false;
        }
        return true;
    };
    // Early PLE launch: start super-chunk 0's sub-chunk-streaming raw PLE gather immediately before KV/tap/issuer setup.
    if (lm_ple_super_on && ple_async) {
        launch_ple_super(0, 0);
    }
    bool ple_host_inflight[2] = {false, false};
    auto ple_gather = [&m, &segs, &ss_of, &prev0s, &sub_at, ple_dev](int64_t gi, int buf, std::string& e,
                                                                     bool wait_copied = false) -> bool {
        const LmSub& sb = sub_at(gi);
        const int64_t* tokens = segs[(size_t) sb.seg].tokens;
        const int64_t c0 = sb.c0, T = sb.T;
        const std::array<int32_t, 2>& prev0 = prev0s[(size_t) sb.seg];
        auto at = [&](int64_t i) { return i < 2 ? prev0[(size_t) i] : (int32_t) tokens[i - 2]; };
        int32_t pv[2] = {at(c0), at(c0 + 1)};
        for (int64_t t = 0; t < T; ++t) {
            const int32_t tok = (int32_t) tokens[c0 + t];
            slender::kernels::ngram_rows(&tok, pv, 1, m.ss->ple.consts,
                                        m.ple_rows[buf].data() + t * slender::kernels::PLE_N_HEADS);
            pv[0] = pv[1];
            pv[1] = tok;
        }
        if (wait_copied) {
            if (cudaSetDevice(ple_dev) != cudaSuccess ||
                cudaEventSynchronize(m.ple_copied[buf]) != cudaSuccess) {
                e = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        m.ple_compact[buf] = 0;
        if (ple_compact_on() && m.ple_has_raw_dev() && m.ss->ple.table != nullptr) {
            const size_t rb = (size_t) m.ss->ple.table->row_bytes();
            const size_t need_bytes = (size_t) T * (size_t) slender::kernels::PLE_N_HEADS * rb;
            const auto fid = m.ss->ple.table->format_id();
            const uint8_t kind = fid == slender::kernels::PleFormat::IQ4_NL ? 1
                               : fid == slender::kernels::PleFormat::Q8_0   ? 2
                               : fid == slender::kernels::PleFormat::Q5_0   ? 3 : 0;
            if (kind != 0 && need_bytes <= m.ple_raw_dev_bytes && need_bytes <= m.ple_emb_host_bytes[buf]) {
                uint8_t* dst = reinterpret_cast<uint8_t*>(m.ple_emb_host[buf]);
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906)
                const bool stage_hip = !m.ple_emb_host_registered[buf] && m.ple_pageable[buf].empty();
                if (stage_hip) {
                    if (m.ple_gather_stage[buf].size() < need_bytes) m.ple_gather_stage[buf].resize(need_bytes);
                    dst = m.ple_gather_stage[buf].data();
                }
#endif
                if (m.ss->ple.table->gather_raw_batch(m.ple_rows[buf].data(), (size_t) T, dst, e)) {
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906)
                    if (stage_hip && need_bytes > 0) std::memcpy(m.ple_emb_host[buf], dst, need_bytes);
#endif
                    m.ple_compact[buf] = kind;
                    return true;
                }
                if (!e.empty()) return false;
            }
        }
        const size_t fp32_bytes = (size_t) T * (size_t) m.g->n_embd * sizeof(float);
        if (fp32_bytes > m.ple_emb_host_bytes[buf]) {
            e = "prefill: PLE host buffer undersized";
            return false;
        }
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906)
        if (!m.ple_emb_host_registered[buf] && m.ple_pageable[buf].empty()) {
            if (m.ple_gather_stage[buf].size() < fp32_bytes) m.ple_gather_stage[buf].resize(fp32_bytes);
            if (!m.ss->ple.table->gather_batch(m.ple_rows[buf].data(), (size_t) T,
                                               reinterpret_cast<float*>(m.ple_gather_stage[buf].data()), e)) {
                return false;
            }
            if (fp32_bytes > 0) std::memcpy(m.ple_emb_host[buf], m.ple_gather_stage[buf].data(), fp32_bytes);
            return true;
        }
#endif
        return m.ss->ple.table->gather_batch(m.ple_rows[buf].data(), (size_t) T, m.ple_emb_host[buf], e);
    };
    std::string ple_next_err;
    std::future<bool> ple_next;
    int ple_buf = 0;
    // Early PLE launch (non-super path): start sub-chunk 0's PLE gather before KV/tap/issuer setup and Layer 0.
    if (ple_on && !lm_ple_super_on && ple_async && !flat.empty() && LB <= 1 && LE > 1) {
        ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err] {
            prepare_ple_thread();
            return ple_gather(0, 0, ple_next_err, false);
        });
    }
    auto ple_land = [&](int64_t gi, int64_t T, bool& record_free_after_l1) -> bool {
        const auto tp = Clock::now();
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
        if (ple_p2p) {
            const LmSub& sb = sub_at(gi);
            const int64_t* tokens = segs[(size_t) sb.seg].tokens;
            const int64_t c0 = sb.c0;
            const std::array<int32_t, 2>& prev0 = prev0s[(size_t) sb.seg];
            const size_t need_rows = (size_t) T * slender::kernels::PLE_N_HEADS;
            if (m.ple_rows[0].size() < need_rows) m.ple_rows[0].resize(need_rows);
            auto at = [&](int64_t i) { return i < 2 ? prev0[(size_t) i] : (int32_t) tokens[i - 2]; };
            int32_t pv[2] = {at(c0), at(c0 + 1)};
            for (int64_t t = 0; t < T; ++t) {
                const int32_t tok = (int32_t) tokens[c0 + t];
                slender::kernels::ngram_rows(&tok, pv, 1, m.ss->ple.consts,
                                            m.ple_rows[0].data() + t * slender::kernels::PLE_N_HEADS);
                pv[0] = pv[1];
                pv[1] = tok;
            }
            if (!m.ss->ple.p2p_pool->gather_dequant(ple_dev, m.ple_rows[0].data(),
                                                    T * slender::kernels::PLE_N_HEADS, m.ple_emb, cs)) {
                err = "prefill: PLE P2P gather_dequant failed";
                return false;
            }
            stats_.ms_ple += ms_since(tp);
            return true;
        }
#endif
        if (ple_async && ple_next.valid()) {
            if (!ple_next.get()) { err = ple_next_err; return false; }
        } else {
            if (!ple_gather(gi, ple_buf, err, gi > 0)) return false;
        }
        const int compact_kind = m.ple_compact[ple_buf];
        const bool is_compact = compact_kind != 0;
        const int dev_b = is_compact ? m.ple_dev_slot(ple_buf) : 0;
        const bool is_pinned = m.ple_pageable[ple_buf].empty();
        const bool ple_side = m.ple_copy != nullptr && is_pinned;
        const cudaStream_t ple_up = ple_side ? m.ple_copy : cs;
        const size_t ple_rb = (m.ss->ple.table != nullptr && m.ss->ple.table->is_open())
                                  ? (size_t) m.ss->ple.table->row_bytes()
                                  : (size_t) slender::kernels::PLE_ROW_BYTES;
        const size_t raw_bytes = (size_t) T * slender::kernels::PLE_N_HEADS * ple_rb;
        // #1996: the pageable fallback (no RAM to pin) goes up through a pinned slot; compact uploads raw blocks
        if ((ple_side && cudaStreamWaitEvent(m.ple_copy, m.ple_raw_free[dev_b], 0) != cudaSuccess) ||
            (is_compact
                 ? (is_pinned
                        ? cudaMemcpyAsync(m.ple_raw_dev[dev_b], m.ple_emb_host[ple_buf], raw_bytes, cudaMemcpyHostToDevice, ple_up)
                        : m.up_ring.h2d(m.ple_raw_dev[dev_b], m.ple_emb_host[ple_buf], raw_bytes, cs))
                 : (is_pinned
                        ? cudaMemcpyAsync(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) T * N * 4, cudaMemcpyHostToDevice, ple_up)
                        : m.up_ring.h2d(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) T * N * 4, cs))) != cudaSuccess ||
            cudaEventRecord(m.ple_copied[ple_buf], ple_up) != cudaSuccess) {
            err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (ple_side && cudaStreamWaitEvent(cs, m.ple_copied[ple_buf], 0) != cudaSuccess) {
            err = std::string("prefill: the PLE rows' upload wait failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (compact_kind == 3) {
            slender::kernels::ple_q5_0_dequant(m.ple_raw_dev[dev_b], T * slender::kernels::PLE_N_HEADS, m.ple_emb, cs,
                                              m.ss->ple.table->head_dim());
        } else if (compact_kind == 2) {
            slender::kernels::ple_q8_0_dequant(m.ple_raw_dev[dev_b], T * slender::kernels::PLE_N_HEADS, m.ple_emb, cs,
                                              m.ss->ple.table->head_dim());
        } else if (compact_kind == 1) {
            slender::kernels::ple_iq4nl_dequant(m.ple_raw_dev[dev_b], T * slender::kernels::PLE_N_HEADS, m.ple_emb, cs,
                                               m.ss->ple.table->head_dim());
        }
        if (ple_side) {
            if (is_compact) {
                if (cudaEventRecord(m.ple_raw_free[dev_b], cs) != cudaSuccess) {
                    err = std::string("prefill: the PLE rows' release event failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            } else {
                record_free_after_l1 = true;
            }
        }
        if (ple_async && gi + 1 < (int64_t) flat.size()) {
            ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c1 = gi + 1, b = ple_buf ^ 1] {
                prepare_ple_thread();
                return ple_gather(c1, b, ple_next_err, true);
            });
        }
        ple_buf ^= 1;
        stats_.ms_ple += ms_since(tp);
        return true;
    };
    // the chunk buffers this path points into the super-chunk (restored on every return)
    struct Restore {
        Impl& m;
        float *R, *mixed, *inj;
        uint16_t* mixed_h;
        ~Restore() { m.R = R; m.mixed = mixed; m.inj = inj; m.mixed_h = mixed_h; }
    } restore{m, m.R, m.mixed, m.inj, m.mixed_h};
    float* const R_chunk = m.R;
    float* const mixed_chunk = m.mixed;
    uint16_t* const mixed_h_chunk = m.mixed_h;
    const slender::kernels::cpu::ExpertLayout& lay = slender::kernels::cpu::expert_layout();
    // KV streaming: track which (session, qsa_ordinal, cells) prefix currently sits in m.stage so consecutive
    // sub-chunks of the SAME QSA layer do NOT redundantly re-stage [0, p0) from host RAM (fixes O(L^2/T) PCIe copy).
    // When SLENDER_KV_PREFETCH=1, also asynchronously prefetch the next QSA layer's prefix on m.kv_copy during
    // lm_experts and intervening GDN layers.
    const bool kv_prefetch = kv_prefetch_enabled();
    const bool kv_unstage_async = kv_host_dma_enabled() && kv_unstage_async_enabled(n) && m.stage.present();
    if (kv_prefetch || kv_unstage_async) {
        if ((!m.kv_copy && cudaStreamCreateWithFlags(&m.kv_copy, cudaStreamNonBlocking) != cudaSuccess) ||
            (kv_prefetch && !m.kv_released && cudaEventCreateWithFlags(&m.kv_released, cudaEventDisableTiming) != cudaSuccess) ||
            (kv_prefetch && !m.kv_ready && cudaEventCreateWithFlags(&m.kv_ready, cudaEventDisableTiming) != cudaSuccess) ||
            (kv_unstage_async && !m.kv_unstage_start && cudaEventCreateWithFlags(&m.kv_unstage_start, cudaEventDisableTiming) != cudaSuccess) ||
            (kv_unstage_async && !m.kv_unstage_done && cudaEventCreateWithFlags(&m.kv_unstage_done, cudaEventDisableTiming) != cudaSuccess)) {
            err = "prefill (layer-major): KV copy stream/events";
            return false;
        }
    }
    struct LmKvDrain {
        cudaStream_t stream;
        ~LmKvDrain() { if (stream) cudaStreamSynchronize(stream); }
    } lm_kv_drain{(kv_prefetch || kv_unstage_async) ? m.kv_copy : nullptr};
    const core::SessionState* staged_ss = nullptr;
    int64_t staged_qsa = -1, staged_cells = -1;
    const core::SessionState* staged_sparse_ss = nullptr;
    int64_t staged_sparse_qsa = -1;
    std::vector<uint8_t> staged_sparse_bmp;
    const core::SessionState* kv_pend_ss = nullptr;
    int64_t kv_pend_qsa = -1, kv_pend_cells = -1;
    int64_t kv_prefetches = 0;
    bool kv_unstage_inflight = false;
    SparseKvStats skv_stats{};
    auto lm_kv_prefetch_after = [&](int64_t start_layer, int64_t start_qsa, core::SessionState* first_ss,
                                    int64_t first_seg_pos0, int64_t first_p0, int64_t first_T) -> bool {
        if (!kv_prefetch || !m.stage.present() || first_ss == nullptr || first_p0 <= 0) return true;
        if (kv_pend_qsa >= 0) return true;
        int64_t ord = start_qsa;
        for (int64_t l2 = start_layer; l2 < LE; ++l2) {
            if (!core::is_qsa_layer(g, l2)) continue;
            const core::QsaState& state = first_ss->qsa_states[ord];
            if (state.kv_mode != 1) { ++ord; continue; }
            // Pillar F06: Skip eager full-[0, first_p0) KV prefetch only for eligible true continuations.
            if (kv_sparse_cont_eligible(first_seg_pos0, first_p0, first_T, s, core::qsa_kv_format(state), kv_prefetch))
                return true;
            if (cudaEventRecord(m.kv_released, cs) != cudaSuccess ||
                cudaStreamWaitEvent(m.kv_copy, m.kv_released, 0) != cudaSuccess) {
                err = "prefill (layer-major): releasing KV staging pool";
                return false;
            }
            slender::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), state.host,
                                                core::qsa_kv_format(state),
                                                (first_p0 + s.page_size - 1) / s.page_size, s, m.kv_copy);
            if (cudaPeekAtLastError() != cudaSuccess ||
                cudaEventRecord(m.kv_ready, m.kv_copy) != cudaSuccess) {
                err = "prefill (layer-major): enqueueing KV prefetch";
                return false;
            }
            kv_pend_ss = first_ss;
            kv_pend_qsa = ord;
            kv_pend_cells = first_p0;
            staged_ss = nullptr;
            staged_qsa = -1;
            staged_cells = -1;
            ++kv_prefetches;
            break;
        }
        return true;
    };
    double ms_attn = 0, ms_experts = 0, ms_host_tables = 0, ms_wait_a = 0;
    const int lm_stage_n = (lb.lm_stage_n > 0) ? lb.lm_stage_n : (std::max)(STAGE, (std::min)(m.ring, (int) ring_cap()));
    int lm_stage_next = 0;
    std::vector<int> pf_job((size_t) NE, -1);     // the layer's prefetch: expert -> stager job (-1: not streamed)
    std::vector<int> pre_slot((size_t) NE, -1);   // the layer's pre-DMA ring slot on m.copy (-1: not pre-DMA'd)
    struct PreSlotGuard {
        Impl* m = nullptr;
        std::vector<int>* pre = nullptr;
        ~PreSlotGuard() {
            if (!m || !pre) return;
            for (int sl : *pre)
                if (sl >= 0 && sl < RING_MAX) m->stage_live[sl] = false;
        }
    } pre_slot_guard{&m, &pre_slot};
    struct EvIdsGuard {
        cudaEvent_t e = nullptr;
        EvIdsGuard() {
            if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming | cudaEventBlockingSync) != cudaSuccess) {
                (void) cudaGetLastError();
                e = nullptr;
            }
        }
        ~EvIdsGuard() { if (e) cudaEventDestroy(e); }
    } ev_ids_guard;
    const cudaEvent_t ev_ids = ev_ids_guard.e;
    static const int lm_cpu_rows = [] {
        const char* v = std::getenv("SLENDER_LM_CPU_ROWS");
        return std::clamp(v ? std::atoi(v) : 0, 0, 8 * (int) slender::kernels::cpu::MAXT);
    }();
    // every streamed expert of layer l, in id order: pinned blobs pre-DMA directly onto m.copy while layer l's
    // attention halves run (saturating PCIe across attention + experts), non-pinned blobs start on the stager
    static const bool pf_on = [] { const char* e = std::getenv("SLENDER_LM_PREFETCH"); return e == nullptr || e[0] != '0'; }();
    int64_t lm_streamed = 0, lm_resident = 0, lm_groups = 0, lm_supers = 0, lm_groups_f16 = 0, lm_groups_fused = 0,
            lm_groups_wmma = 0;
    int64_t lm_cpu_experts = 0, lm_cpu_rows_n = 0;   // SLENDER_LM_CPU_ROWS
    double ms_cpu_wait = 0;
    uint64_t lm_bytes = 0;
    const int64_t G = (m.group_cap > 0) ? (std::min)(tsub * K, m.group_cap) : tsub * K;   // the MoE buffers' rows (Xq, GU, H, Hq, Dm): a group's most
    auto lm_layer_fused = [&](int64_t l, int64_t Sn) -> bool {
        if (m.group_cap > 0) return false;
        bool has_gu_lora_l = false;
#if defined(SLENDER_HAVE_LORA)
        has_gu_lora_l = (lora_ != nullptr && lora_->layer((int) l) != nullptr && lora_->layer((int) l)->has_moe_gu());
#endif
        const bool imma2_l = layer_use_imma2(lay, l, (int) N, (int) FF, has_gu_lora_l);
        if (has_gu_lora_l && !imma2_l) return false;
        const auto& mp_lm = mmq_plan(m.device);
        if ((!mp_lm.layer[(size_t) l] && !mp_lm.fo[(size_t) l]) || !lay.native) return false;
        if (l < (int64_t) mp_lm.wmma_only.size() && mp_lm.wmma_only[(size_t) l]) return false;
        return fused_nat_geom(N, FF) &&
               layer_fused_native_ok(lay, l, (int) N, (int) FF) &&
               m.GU != nullptr && m.H != nullptr &&
               m.gu_bytes >= fused::group_bytes(G, MMQ_GROUP) &&
               m.h_bytes >= fused_nat_act_bytes_for(imma2_l, G, FF) &&
               lb.xa != nullptr && lb.xa_bytes >= fused_nat_act_bytes_for(imma2_l, Sn, N);
    };
    auto lm_prefetch = [&](int64_t l, int64_t Sn) -> bool {
        std::fill(pf_job.begin(), pf_job.end(), -1);
        for (int& sl : pre_slot) {
            if (sl >= 0 && sl < RING_MAX) m.stage_live[sl] = false;
            sl = -1;
        }
        if (m.src == nullptr || !pf_on) return true;
        const bool do_pre_dma = lb.r_dev && Sn >= stream_all_min() && lm_cpu_rows == 0;
        bool pre_dma_open = do_pre_dma;
        int n_pre = 0;
        std::vector<Stager::Job> js;
        const bool pdirect = false;   // (SLENDER_PREFILL_DIRECT, #1670's other commit, is not ported)
        for (int32_t e = 0; e < NE; ++e) {
            if (m.host_res && m.cache) {
                const int32_t sl_res = m.host_res[(size_t) l * NE + e];
                if (sl_res >= 0 && sl_res < lb.p3_slot_limit) continue;
            }
            const size_t bbytes = (size_t) lay.blob_bytes(l, e);
            if (m.src->pinned(l, e)) {
                if (pre_dma_open && n_pre < lm_stage_n) {
                    const uint8_t* b = m.src->blob_stable(l, e);
                    if (b) {
                        const auto tq = Clock::now();
                        const int sl = lm_stage_next;
                        lm_stage_next = (lm_stage_next + 1) % lm_stage_n;
                        if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0);
                        cudaMemcpyAsync(m.stage_dev[sl], b, bbytes, cudaMemcpyHostToDevice, m.copy);
                        cudaEventRecord(m.copied[sl], m.copy);
                        m.stage_live[sl] = true;
                        pre_slot[(size_t) e] = sl;
                        ++n_pre;
                        stats_.ms_experts_host += ms_since(tq);
                        ++stats_.experts_dma;
                        ++stats_.experts_streamed;
                        ++lm_streamed;
                        lm_bytes += (uint64_t) bbytes;
                    } else {
                        pre_dma_open = false;
                    }
                }
                continue;
            }
            // Stop pre-DMA on the first unpinned non-resident expert so `pre_slot` ONLY ever fills a contiguous
            // prefix of `uniq` and can never starve an earlier unpinned expert when `lm_held == lm_stage_n`.
            pre_dma_open = false;
            pf_job[(size_t) e] = (int) js.size();
            if (pdirect || m.src->transient(l, e)) {
                js.push_back({nullptr, bbytes, m.src, (int32_t) l, e});
                continue;
            }
            const uint8_t* b = m.src->blob_stable(l, e);
            if (!b) {   // #4695: no contiguous mapped blob (Windows, the mapping dropped for unbuffered reads): the source copies it itself
                js.push_back({nullptr, bbytes, m.src, (int32_t) l, e});
                continue;
            }
            js.push_back({b, bbytes});
        }
        if (!js.empty()) m.stager->start(std::move(js));
        return true;
    };
    struct StagerStop {
        Stager* st;
        ~StagerStop() { if (st) st->finish(); }   // an early return in a layer's attention halves
    } stager_stop{m.stager.get()};

    // Wave 2B-2: GPU-side deterministic routing layout + cross-layer background expert issuer
    const bool gpu_route = lb.gpu_route && !on_routes && lm_cpu_rows == 0;
    struct LmGpuTabPtrs {
        int32_t* row_tok = nullptr;
        int32_t* slot_sorted = nullptr;
        float* w_sorted = nullptr;
        float* row_w = nullptr;
        int32_t* bounds = nullptr;
        int32_t* cnt = nullptr;
        int32_t* block_hist = nullptr;
        int64_t e_max = 0;
        int64_t total_ints = 0;
    };
    auto lm_gpu_tab_ptrs = [&](int64_t rows) -> LmGpuTabPtrs {
        LmGpuTabPtrs p{};
        p.e_max = lm_entries_max(rows, G);
        p.row_tok = lb.tab;
        p.slot_sorted = p.row_tok + rows;
        p.w_sorted = reinterpret_cast<float*>(p.slot_sorted + rows);
        p.row_w = reinterpret_cast<float*>(p.slot_sorted + 2 * rows);
        p.bounds = p.slot_sorted + 3 * rows;
        p.cnt = p.bounds + 2 * p.e_max;
        p.block_hist = p.cnt + (NE + 1);
        p.total_ints = 4 * rows + 2 * p.e_max + (NE + 1) + 128 * NE;
        return p;
    };
    struct LmStreamEntry { int32_t l, e; const uint8_t* blob; int job; };
    struct LmIssuerCtx {
        const std::vector<LmStreamEntry>* seq = nullptr;
        const std::vector<size_t>* seq_start = nullptr;
        std::atomic<size_t>* a_issued = nullptr;
        std::atomic<size_t>* a_consumed = nullptr;
        std::atomic<size_t>* a_rec = nullptr;
        const std::atomic<int64_t>* rec_of = nullptr;
        bool sparse_copied = false;
        int64_t last_waited_rec = -1;
    };
    static const bool lm_issuer_on = lm_issuer_env();
    static const int lm_copy_event_every = [] {
        const char* v = std::getenv("SLENDER_PREFILL_COPY_EVENT_EVERY");
        if (v != nullptr && v[0] != '\0') return slender::prefill::copy_event_every_from(std::atoi(v));
        return 16;
    }();
    static const bool lm_copy_wait_dedupe = [] {
        const char* v = std::getenv("SLENDER_PREFILL_COPY_WAIT_DEDUPE");
        if (v != nullptr && v[0] != '\0') return std::atoi(v) != 0;
        return true;
    }();

    // ---- one layer's experts over the super-chunk's Sn tokens
    auto lm_experts = [&](int64_t l, int64_t Sn, bool ids_copied, bool already_quantized, LmIssuerCtx* iss_ctx) -> bool {
        const auto th0 = Clock::now();
        const int64_t rows = Sn * K;
        const bool use_issuer = (iss_ctx != nullptr);
        int32_t* idsw = lb.idsw_host;
        if (!gpu_route && !ids_copied) {
            cudaMemcpyAsync(idsw, lb.ids, (size_t) rows * 4, cudaMemcpyDeviceToHost, cs);
            cudaMemcpyAsync(idsw + rows, lb.w, (size_t) rows * 4, cudaMemcpyDeviceToHost, cs);
        }
        core::progress_at("reading the prompt (layer-major): waiting for the GPU (attention, router) at layer", l, pos0);
        cudaError_t sync_rc = cudaSuccess;
        if (ids_copied && ev_ids != nullptr) {
            const cudaError_t qrc = cudaEventQuery(ev_ids);
            sync_rc = (qrc == cudaErrorNotReady) ? cudaEventSynchronize(ev_ids) : qrc;
        } else {
            sync_rc = cudaStreamSynchronize(cs);
        }
        if (sync_rc != cudaSuccess) {
            (void) cudaGetLastError();
            err = std::string("prefill (layer-major): ") + cudaGetErrorString(sync_rc);
            return false;
        }
        core::progress_at("reading the prompt (layer-major): the experts of layer", l, pos0);
        if (!ids_copied) pt.fold();
        ms_wait_a += ms_since(th0);
        const auto th1 = Clock::now();
        const int32_t* ids_h = gpu_route ? nullptr : idsw;
        const float* w_h = gpu_route ? nullptr : (const float*) (idsw + rows);
        std::vector<int32_t> cnt((size_t) NE, 0), off((size_t) NE + 1, 0);
        if (gpu_route) {
            if (lb.cnt_host[NE] != 0) { err = "prefill (layer-major): routed id out of range"; return false; }
            for (int32_t e = 0; e < NE; ++e) cnt[(size_t) e] = lb.cnt_host[(size_t) e];
        } else {
            if (on_routes) on_routes(l, ids_h, rows);
            for (int64_t i = 0; i < rows; ++i) {
                const int32_t e = ids_h[(size_t) i];
                if (e < 0 || e >= NE) { err = "prefill (layer-major): routed id out of range"; return false; }
                ++cnt[(size_t) e];
            }
        }
        if (const size_t base = (size_t) l * (size_t) NE;
            base + (size_t) NE <= last_prompt_counts_.size()) {
            for (int32_t e = 0; e < NE; ++e)
                last_prompt_counts_[base + (size_t) e] += (uint32_t) cnt[(size_t) e];
        }
        for (int32_t e = 0; e < NE; ++e) off[(size_t) e + 1] = off[(size_t) e] + cnt[(size_t) e];
        auto resident = [&](int32_t e) {
            if (!m.host_res || !m.cache) return false;
            const int32_t sl = m.host_res[(size_t) l * NE + e];
            return sl >= 0 && sl < lb.p3_slot_limit;
        };
        // SLENDER_LM_CPU_ROWS=N (fork, opt-in, other bits): a streamed expert of at most N rows (N <= 8 MAXT) whose blob
        // is in RAM runs on the CPU pool while the GPU streams the others - its blob does not cross PCIe.  Its rows go
        // last in the row order, as their own groups, and go up into Dm for the same combine (chunk-major's CPU share)
        std::vector<const uint8_t*> cpu_blob;   // non-null: the expert runs on the CPU
        int64_t rows_cpu = 0;
        const slender::kernels::cpu::NativeFmt* cpu_fmt = lay.native ? &lay.fmt[(size_t) l] : nullptr;
        struct PoolLayer {   // the pool for this layer's CPU experts (released at the layer's end)
            bool held = false;
            ~PoolLayer() { if (held) g_cpu_pool_busy.store(false, std::memory_order_release); }
        } pool_layer;
#if defined(SLENDER_HAVE_LORA)
        const core::LoraLayer* const ll_moe = lora_ ? lora_->layer((int) l) : nullptr;
        const bool moe_lora_l = (ll_moe != nullptr && ll_moe->has_moe());
        const bool moe_lora_gu = (ll_moe != nullptr && (ll_moe->moe.gate != nullptr || ll_moe->moe.up != nullptr));
        const bool moe_lora_down = (ll_moe != nullptr && ll_moe->moe.down != nullptr);
#else
        const bool moe_lora_l = false;
        const bool moe_lora_gu = false;
        const bool moe_lora_down = false;
#endif
        if (lm_cpu_rows > 0 && !moe_lora_l && lb.mixed != nullptr && cpu_pool_ != nullptr && m.src != nullptr && cpu_fmt != nullptr && !lay.mixed_experts &&
            !lay.is_exl3_layer(l) &&
            (cpu_fmt->mixed_gu() || !slender::kernels::cpu::q2_native_kernels(cpu_fmt->gu_type))) {
            bool expect = false;
            pool_layer.held = g_cpu_pool_busy.compare_exchange_strong(expect, true, std::memory_order_acq_rel);
        }
        if (pool_layer.held) {
            for (int32_t e = 0; e < NE; ++e) {
                const int32_t c = cnt[(size_t) e];
                if (c == 0 || c > lm_cpu_rows || resident(e) || !(m.src->pinned(l, e) || !m.src->transient(l, e))) continue;
                const uint8_t* b = m.src->blob_stable(l, e);
                if (b == nullptr) continue;
                if (cpu_blob.empty()) cpu_blob.assign((size_t) NE, nullptr);
                cpu_blob[(size_t) e] = b;
                rows_cpu += c;
            }
            // pinned: the rows' inputs (copied down) and outputs (copied up), at most rows_cpu rows each
            auto grow = [](float*& p, size_t& have, size_t want) {
                if (have >= want) return true;
                if (p) cudaFreeHost(p);
                p = nullptr;
                have = 0;
                if (cudaHostAlloc((void**) &p, want * 3 / 2 * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                    (void) cudaGetLastError();
                    p = nullptr;
                    return false;
                }
                have = want * 3 / 2;
                return true;
            };
            if (rows_cpu > 0 && (rows_cpu > G || !grow(m.cpu_x, m.cpu_x_n, (size_t) rows_cpu * N) ||
                                 !grow(m.cpu_rows, m.cpu_rows_n, (size_t) rows_cpu * N))) {
                cpu_blob.clear();   // the GPU takes them all
                rows_cpu = 0;
            }
            if (rows_cpu > 0) {   // the GPU's experts in id order, then the CPU's
                int32_t r = 0;
                for (int pass = 0; pass < 2; ++pass)
                    for (int32_t e = 0; e < NE; ++e)
                        if ((cpu_blob[(size_t) e] != nullptr) == (pass == 1)) { off[(size_t) e] = r; r += cnt[(size_t) e]; }
            }
        }
        auto on_cpu = [&](int32_t e) { return !cpu_blob.empty() && cpu_blob[(size_t) e] != nullptr; };
        const int64_t r_cpu0 = rows - rows_cpu;   // the CPU's rows: [r_cpu0, rows)
        // ---- the routed experts in id order: resident ones from the cache, the others staged once (run_impl's walk)
        // (started before the tables are built: the stager's threads read while the host builds them)
        std::vector<int32_t> uniq;
        for (int32_t e = 0; e < NE; ++e)
            if (cnt[(size_t) e] > 0 && !on_cpu(e)) uniq.push_back(e);
        // the stager was started with every streamed expert of the layer when its attention halves began (the
        // prefetch); an expert the routing skipped is never waited for (a later job's issue covers its buffer)
        std::vector<int> job_of, stage_of;
        if (!use_issuer) {
            job_of.assign(uniq.size(), -1);
            stage_of.assign(uniq.size(), -1);
            for (size_t u = 0; u < uniq.size(); ++u) job_of[u] = pf_job[(size_t) uniq[u]];
            for (int32_t e = 0; e < NE; ++e)   // prefetched but not routed (or on the CPU): not read, if not started yet
                if ((cnt[(size_t) e] == 0 || on_cpu(e)) && pf_job[(size_t) e] >= 0) m.stager->skip(pf_job[(size_t) e]);
            if (!pf_on && m.src != nullptr) {   // SLENDER_LM_PREFETCH=0: the routed experts only, started now
                std::vector<Stager::Job> js;
                const bool pdirect = false;   // (SLENDER_PREFILL_DIRECT, #1670's other commit, is not ported)
                for (size_t u = 0; u < uniq.size(); ++u) {
                    const int32_t e = uniq[u];
                    if (resident(e) || m.src->pinned(l, e)) continue;
                    job_of[u] = (int) js.size();
                    if (pdirect || m.src->transient(l, e)) {
                        js.push_back({nullptr, (size_t) lay.blob_bytes(l, e), m.src, (int32_t) l, e});
                        continue;
                    }
                    const uint8_t* b = m.src->blob_stable(l, e);
                    if (!b) {   // #4695: as in lm_prefetch
                        js.push_back({nullptr, (size_t) lay.blob_bytes(l, e), m.src, (int32_t) l, e});
                        continue;
                    }
                    js.push_back({b, (size_t) lay.blob_bytes(l, e)});
                }
                m.stager->start(std::move(js));
            }
        }
        struct StagerDone {
            Stager* st;
            ~StagerDone() { if (st) st->finish(); }
        } stager_done{use_issuer ? nullptr : m.stager.get()};
        // the tables: rows sorted by expert (token order within one), then per group its bounds and per-token CSR
        // (under SLENDER_LM_GPU_ROUTE=1, row_tok / slot_sorted / w_sorted are already built on GPU; host only uploads bounds)
        int32_t* th = gpu_route ? nullptr : lb.tab_host;
        int32_t* row_tok = gpu_route ? nullptr : th;
        std::vector<float> row_w;
        if (!gpu_route) {
            row_w.resize((size_t) rows);
            std::vector<int32_t> fill(off.begin(), off.end() - 1);
            for (int64_t i = 0; i < rows; ++i) {
                const int32_t e = ids_h[(size_t) i];
                const int32_t p = fill[(size_t) e]++;
                row_tok[p] = (int32_t) (i / K);
                row_w[(size_t) p] = w_h[(size_t) i];
            }
        }
        struct Entry { int32_t e, r0, nr; };
        std::vector<Entry> ents;
        for (int pass = 0; pass < (rows_cpu > 0 ? 2 : 1); ++pass)   // (SLENDER_LM_CPU_ROWS: the CPU's entries last)
            for (int32_t e = 0; e < NE; ++e) {
                if (rows_cpu > 0 && on_cpu(e) != (pass == 1)) continue;
                const int32_t end = off[(size_t) e] + cnt[(size_t) e];
                for (int32_t r = off[(size_t) e]; r < end; r += (int32_t) G)
                    ents.push_back({e, r, (int32_t) std::min<int64_t>(G, end - r)});
            }
        size_t n_gpu_ents = ents.size();
        if (rows_cpu > 0)
            while (n_gpu_ents > 0 && on_cpu(ents[n_gpu_ents - 1].e)) --n_gpu_ents;
        const int mmq_gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42;
        const int mmq_dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
        const bool fp16_l = !mmq_plan(m.device).layer[(size_t) l];
        const bool lm_fused = !moe_lora_gu && lm_layer_fused(l, Sn);
        const bool lm_exl3_fused = !moe_lora_gu && !lm_fused && m.group_cap == 0 && lay.native &&
                                   layer_all_exl3(lay, l) &&
                                   slender::kernels::exl3_prefill_fused_enabled(N, FF) &&
                                   lb.mixed_h != nullptr && m.GU != nullptr && m.Hh != nullptr &&
                                   (m.Dm != nullptr || lb.direct_scatter) &&
                                   m.gu_bytes >= slender::kernels::exl3_prefill_group_bytes(G, MMQ_GROUP);
        if (lm_exl3_fused) {
            if (static bool said_lm_exl3 = false; !said_lm_exl3) {
                said_lm_exl3 = true;
                std::fprintf(stderr, "slenderengine: prompt experts (layer-major) on EXL3 Tensor-Core fused grouped kernel (SLENDER_EXL3_FUSED_PF=1)\n");
            }
        } else if (moe_lora_l && lay.native && layer_all_exl3(lay, l) &&
                   slender::kernels::exl3_prefill_fused_enabled(N, FF)) {
            if (static bool said_lm_exl3_lora_fb = false; !said_lm_exl3_lora_fb) {
                said_lm_exl3_lora_fb = true;
                std::fprintf(stderr, "slenderengine: prompt experts (layer-major) falling back from EXL3 fused kernel on layer %lld due to MoE gate/up LoRA\n",
                             (long long) l);
            }
        }
        const bool lm_fused_any = lm_fused || lm_exl3_fused;
        const bool wmma_only = l < (int64_t) mmq_plan(m.device).wmma_only.size() && mmq_plan(m.device).wmma_only[(size_t) l];
        const bool wmma_l = !fp16_l && !lm_fused_any && pf_wmma_on(m.device) && lay.native &&
                            wmma_layer_fits(mmq_gt, mmq_dt, N, FF, lay.fmt[(size_t) l].tail_off);
        if (!fp16_l && wmma_only && !wmma_l) {
            err = "prefill (layer-major): a layer in the MMQ grouping needs the WMMA tiles, which this read cannot take";
            return false;
        }
        int64_t gp_max_ents = MMQ_GROUP;
        int gp_max_stream = MMQ_GROUP;
        if (lm_fused_any) {
            const int64_t cap_e = (std::min)(
                lm_exl3_fused ? (int64_t) slender::kernels::kExl3PrefillMaxBatch : (int64_t) fused::kMaxBatch,
                (int64_t) NE);
            const size_t need_gb = lm_exl3_fused
                                       ? slender::kernels::exl3_prefill_group_bytes(G, (int) cap_e)
                                       : fused::group_bytes(G, (int) cap_e);
            gp_max_ents = (m.gu_bytes >= need_gb) ? cap_e : (int64_t) MMQ_GROUP;
            gp_max_stream = (std::min)(lm_stage_n, (std::max)(lm_stage_n / 2, MMQ_GROUP));
        }
        struct Grp { size_t j0, j1; int32_t r0, nr, maxr; int64_t b_at, u_at, uo_at, nu; };
        std::vector<Grp> grps;
        for (size_t j = 0; j < ents.size();) {
            Grp gp{};
            gp.j0 = j;
            gp.r0 = ents[j].r0;
            int32_t nr = 0, maxr = 0;
            int nstream = 0;
            const size_t j_end = j < n_gpu_ents ? n_gpu_ents : ents.size();   // a group is the GPU's or the CPU's
            while (j < j_end && (j >= n_gpu_ents || (int64_t) (j - gp.j0) < gp_max_ents) && nr + ents[j].nr <= G) {
                const bool is_str = (j < n_gpu_ents) && !resident(ents[j].e);
                if (lm_fused_any && is_str && nstream >= gp_max_stream && j > gp.j0) break;
                nr += ents[j].nr;
                maxr = (std::max)(maxr, ents[j].nr);
                if (is_str) ++nstream;
                ++j;
            }
            gp.j1 = j;
            gp.nr = nr;
            gp.maxr = maxr;
            grps.push_back(gp);
        }
        const int64_t E = (int64_t) ents.size();
        if (E > lm_entries_max(rows, G)) { err = "prefill (layer-major): more expert entries than the tables hold"; return false; }
        const int32_t* d_row_tok = nullptr;
        const int32_t* d_bounds = nullptr;
        const int32_t* d_u_tok = nullptr;
        const int32_t* d_u_off = nullptr;
        const int32_t* d_u_rows = nullptr;
        const float* d_u_w = nullptr;
        const int32_t* d_slot_sorted = nullptr;
        const float* d_w_sorted = nullptr;
        const float* d_row_w = nullptr;
        if (gpu_route) {
            const LmGpuTabPtrs gt = lm_gpu_tab_ptrs(rows);
            int32_t* bounds = lb.bounds_host[l & 1];
            int64_t b_used = 0;
            for (Grp& gp : grps) {
                gp.b_at = b_used;
                for (size_t j = gp.j0; j < gp.j1; ++j) bounds[b_used++] = ents[j].r0 - gp.r0;
                bounds[b_used++] = gp.nr;
            }
            if (b_used > (int64_t) lb.bounds_host_n[l & 1] || b_used > 2 * gt.e_max || gt.total_ints > (int64_t) lb.tab_n) {
                err = "prefill (layer-major): the tables overflow";
                return false;
            }
            if (b_used > 0)
                cudaMemcpyAsync(gt.bounds, bounds, (size_t) b_used * 4, cudaMemcpyHostToDevice, cs);
            d_row_tok = gt.row_tok;
            d_bounds = gt.bounds;
            d_slot_sorted = gt.slot_sorted;
            d_w_sorted = gt.w_sorted;
            d_row_w = gt.row_w;
        } else {
            int64_t at = rows;
            int32_t* bounds = th + at;
            int64_t b_used = 0;
            at += 2 * lm_entries_max(rows, G);
            int32_t* u_tok = th + at;
            at += rows;
            int32_t* u_off = th + at;
            at += rows + lm_entries_max(rows, G);
            int32_t* u_rows = th + at;
            at += rows;
            float* u_w = (float*) (th + at);
            at += rows;
            float* row_w_dst = (float*) (th + at);
            at += rows;
            if (at > (int64_t) lb.tab_n || at > (int64_t) lb.tab_host_n) { err = "prefill (layer-major): the tables overflow"; return false; }
            if (rows > 0) std::memcpy(row_w_dst, row_w.data(), (size_t) rows * sizeof(float));
            int64_t u_used = 0, uo_used = 0;
            // per group, the tokens in order of first appearance and each token's rows in row order (counting, O(rows));
            // `slot` maps a token to its place in the group (-1: not in it), reset through the group's own token list
            std::vector<int32_t> slot((size_t) Sn, -1), fillp;
            for (Grp& gp : grps) {
                gp.b_at = b_used;
                for (size_t j = gp.j0; j < gp.j1; ++j) bounds[b_used++] = ents[j].r0 - gp.r0;
                bounds[b_used++] = gp.nr;
                gp.u_at = u_used;
                gp.uo_at = uo_used;
                int32_t* ut = u_tok + u_used;
                int32_t* uo = u_off + uo_used;
                int64_t nu = 0;
                for (int32_t r = 0; r < gp.nr; ++r) {
                    const int32_t t = row_tok[gp.r0 + r];
                    if (slot[(size_t) t] < 0) { slot[(size_t) t] = (int32_t) nu; ut[nu] = t; uo[nu] = 0; ++nu; }
                    ++uo[slot[(size_t) t]];
                }
                fillp.assign((size_t) nu, 0);
                for (int64_t i = 0, acc_n = 0; i < nu; ++i) { const int32_t c = uo[i]; uo[i] = (int32_t) acc_n; fillp[(size_t) i] = (int32_t) acc_n; acc_n += c; }
                uo[nu] = gp.nr;
                for (int32_t r = 0; r < gp.nr; ++r) {
                    const int32_t p = fillp[(size_t) slot[(size_t) row_tok[gp.r0 + r]]]++;
                    u_rows[gp.r0 + p] = r;
                    u_w[gp.r0 + p] = row_w[(size_t) (gp.r0 + r)];
                }
                for (int64_t i = 0; i < nu; ++i) slot[(size_t) ut[i]] = -1;
                gp.nu = nu;
                u_used += nu;
                uo_used += nu + 1;
            }
            // (u_rows / u_w are indexed by the group's own row range [r0, r0 + nr) of the layer)
            cudaMemcpyAsync(lb.tab, th, (size_t) at * 4, cudaMemcpyHostToDevice, cs);
            d_row_tok = lb.tab;
            d_bounds = lb.tab + rows;
            d_u_tok = lb.tab + rows + 2 * lm_entries_max(rows, G);
            d_u_off = d_u_tok + rows;
            d_u_rows = d_u_off + rows + lm_entries_max(rows, G);
            d_u_w = (const float*) (d_u_rows + rows);
            d_row_w = (const float*) (d_u_rows + 2 * rows);
        }
        const bool lm_direct_scatter = lb.direct_scatter && lm_fused_any && !moe_lora_down && rows_cpu == 0 && d_row_w != nullptr;
        if (!lm_direct_scatter && m.Dm == nullptr) {
            err = "prefill (layer-major): direct scatter-add unavailable on a layer with omitted m.Dm";
            return false;
        }
        auto lm_scatter_group = [&](const Grp& gp) {
            pt.mark(kPfCombine, cs);
#if !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
            if (gpu_route) {
                moe_scatter_add_direct(m.Dm, d_slot_sorted, d_w_sorted, Sn, (int32_t) K,
                                       gp.r0, gp.r0 + gp.nr, lb.acc, cs);
                return;
            }
#endif
            moe_scatter_add(m.Dm, d_u_tok + gp.u_at, d_u_off + gp.uo_at, d_u_rows + gp.r0,
                            d_u_w + gp.r0, gp.nu, lb.acc, cs);
        };
        ms_host_tables += ms_since(th1);
        // SLENDER_LM_CPU_ROWS: the CPU's rows' inputs gathered from `mixed` into Dm (the groups write it only later on
        // this stream) and copied down; a thread quantizes them and runs the pool while this one streams the GPU's
        // experts.  The outputs (unweighted, in row order) land in cpu_rows and go up per group after the loop.
        struct EvHold {
            cudaEvent_t e = nullptr;
            ~EvHold() { if (e) cudaEventDestroy(e); }
        } cpu_down;   // (declared before the future: destroyed after it is joined)
        std::future<void> cpu_fut;
        if (rows_cpu > 0) {
            gather_rows16((const uint16_t*) lb.mixed, d_row_tok + r_cpu0, (uint16_t*) m.Dm, rows_cpu, 2 * N, cs);
            cudaMemcpyAsync(m.cpu_x, m.Dm, (size_t) rows_cpu * N * sizeof(float), cudaMemcpyDeviceToHost, cs);
            if (cudaEvent_t ev = nullptr; cudaEventCreateWithFlags(&ev, cudaEventDisableTiming | cudaEventBlockingSync) == cudaSuccess)
                cpu_down.e = ev;
            if (cpu_down.e == nullptr || cudaEventRecord(cpu_down.e, cs) != cudaSuccess) {   // no event: the copy is waited for here
                (void) cudaGetLastError();
                cudaStreamSynchronize(cs);
            }
            constexpr int MT = slender::kernels::cpu::MAXT;
            constexpr size_t AB = slender::kernels::cpu::kNativeActBytes;
            if (m.cpu_nact.size() < (size_t) rows_cpu * AB) m.cpu_nact.resize((size_t) rows_cpu * AB);
            m.cpu_jobs.clear();
            for (int32_t e = 0; e < NE; ++e) {
                if (!on_cpu(e)) continue;
                for (int32_t r0 = 0; r0 < cnt[(size_t) e]; r0 += MT) {   // a job takes MAXT rows: more read the blob again
                    slender::kernels::cpu::ExpertJobMulti j;
                    j.blob = cpu_blob[(size_t) e];
                    j.nt = std::min(MT, cnt[(size_t) e] - r0);
                    for (int r = 0; r < j.nt; ++r) {
                        const int64_t q = (int64_t) off[(size_t) e] + r0 + r - r_cpu0;   // the row's place in the CPU block
                        j.nact[r] = m.cpu_nact.data() + (size_t) q * AB;
                        j.out[r] = m.cpu_rows + (size_t) q * N;
                    }
                    m.cpu_jobs.push_back(j);
                }
            }
            int dev = 0;
            cudaGetDevice(&dev);
            cpu_fut = std::async(std::launch::async, [&m, ev = cpu_down.e, dev, cpu_fmt, rows_cpu, this]() {
                cudaSetDevice(dev);
                if (ev) cudaEventSynchronize(ev);
                for (int64_t q = 0; q < rows_cpu; ++q)
                    slender::kernels::cpu::native_quant_act(*cpu_fmt, m.cpu_x + (size_t) q * N, m.cpu_nact.data() + (size_t) q * AB);
                cpu_pool_->run_split_multi_native(*cpu_fmt, m.cpu_jobs.data(), (int) m.cpu_jobs.size());
            });
            lm_cpu_experts += (int64_t) std::count_if(cpu_blob.begin(), cpu_blob.end(), [](const uint8_t* b) { return b != nullptr; });
            lm_cpu_rows_n += rows_cpu;
        }
        // (the entries' last index per expert, for releasing a staged blob's ring slot)
        std::vector<size_t> last_ent;
        for (size_t j = 0; j < n_gpu_ents; ++j) {
            if (j == 0 || ents[j - 1].e != ents[j].e) last_ent.push_back(j);
            else last_ent.back() = j;
        }
        const size_t lm_lookahead = (size_t) lm_stage_n;
        std::vector<uint8_t> slot_busy;
        int lm_held = 0;
        if (!use_issuer) {
            slot_busy.assign((size_t) lm_stage_n, 0);
            for (int32_t e = 0; e < NE; ++e) {
                const int sl = pre_slot[(size_t) e];
                if (sl < 0) continue;
                if (cnt[(size_t) e] > 0 && !on_cpu(e)) {
                    slot_busy[(size_t) sl] = 1;
                    ++lm_held;
                } else {
                    m.stage_live[sl] = false;
                    pre_slot[(size_t) e] = -1;
                }
            }
            for (size_t u_i = 0; u_i < uniq.size(); ++u_i) {
                const int sl = pre_slot[(size_t) uniq[u_i]];
                if (sl >= 0) {
                    stage_of[u_i] = sl;
                    pre_slot[(size_t) uniq[u_i]] = -1;   // ownership transferred to stage_of[u_i]
                }
            }
        }
        auto stage_one = [&](size_t u) -> bool {
            const int32_t e = uniq[u];
            if (resident(e) || stage_of[u] >= 0) return true;
            if (m.src == nullptr) { err = "prefill (layer-major): an expert is neither resident nor in a source"; return false; }
            while (slot_busy[(size_t) lm_stage_next]) lm_stage_next = (lm_stage_next + 1) % lm_stage_n;
            const int sl = lm_stage_next;
            lm_stage_next = (lm_stage_next + 1) % lm_stage_n;
            slot_busy[(size_t) sl] = 1;
            const auto tq = Clock::now();
            const bool pinned = m.src->pinned(l, e);
            const uint8_t* b = pinned ? m.src->blob_stable(l, e) : nullptr;
            if (pinned && !b) { err = "prefill (layer-major): expert source has no blob"; return false; }
            if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0);
            const size_t bbytes = (size_t) lay.blob_bytes(l, e);
            if (pinned) {
                cudaMemcpyAsync(m.stage_dev[sl], b, bbytes, cudaMemcpyHostToDevice, m.copy);
                ++stats_.experts_dma;
            } else {
                m.stager->pass(job_of[u]);   // the prefetched jobs below it the routing skipped get no DMA
                const uint8_t* hb = m.stager->wait(job_of[u]);
                cudaMemcpyAsync(m.stage_dev[sl], hb, bbytes, cudaMemcpyHostToDevice, m.copy);
                m.stager->issued_one(job_of[u], m.copy);
            }
            cudaEventRecord(m.copied[sl], m.copy);
            m.stage_live[sl] = true;
            stage_of[u] = sl;
            ++lm_held;
            stats_.ms_experts_host += ms_since(tq);
            ++stats_.experts_streamed;
            ++lm_streamed;
            lm_bytes += (uint64_t) bbytes;
            return true;
        };
        // a layer MMQ does not take runs run_impl's FP16 path (port, 2026-10-24): each expert dequantized to FP16 once
        // per super-chunk, then per entry its rows' FP16 inputs (lb.mixed_h, the bits run_impl's gather reads) through
        // two FP16 GEMMs into the group's Dm rows; the group's rows are added per token as on the MMQ path
        const size_t mmq_gub = (fp16_l || lm_fused_any) ? 0 : mmq::matrix_bytes(mmq_gt, FF2, N);
        const size_t mmq_db = (fp16_l || lm_fused_any) ? 0 : mmq::matrix_bytes(mmq_dt, N, FF);
#if defined(SLENDER_HAVE_LORA)
        if (moe_lora_l && n_gpu_ents > 0) {
            if (m.pf_lora_eids_cap < n_gpu_ents) {
                if (m.pf_lora_eids) { cudaFree(m.pf_lora_eids); m.pf_lora_eids = nullptr; m.pf_lora_eids_cap = 0; }
                if (cudaMalloc((void**) &m.pf_lora_eids, n_gpu_ents * sizeof(int32_t)) != cudaSuccess) {
                    err = "prefill (layer-major): failed to allocate LoRA MoE expert id buffer";
                    return false;
                }
                m.pf_lora_eids_cap = n_gpu_ents;
            }
            std::vector<int32_t> eids(n_gpu_ents);
            for (size_t ei = 0; ei < n_gpu_ents; ++ei) eids[ei] = ents[ei].e;
            if (m.up_ring.h2d(m.pf_lora_eids, eids.data(), n_gpu_ents * sizeof(int32_t), cs) != cudaSuccess) {
                err = "prefill (layer-major): LoRA MoE expert id upload failed";
                return false;
            }
        }
#endif
        fused::NativeGeom fz_geom{};
        fused::Batch fz_b{};
        int fz_rel_slots[RING_MAX];
        int fz_n_rel = 0;
        const bool lm_imma2_on = layer_use_imma2(lay, l, (int) N, (int) FF, moe_lora_gu);
        if (lm_fused && n_gpu_ents > 0) {
            const auto& f = lay.fmt[(size_t) l];
            fz_geom = fused::NativeGeom{f.gu_type, f.d_type, f.gu_row, f.d_row, f.up_off, f.down_off, (int) N, (int) FF};
            if (!already_quantized) {
                if (lb.mixed == nullptr) {
                    err = "prefill (layer-major): missing mixed activations for fused quantization";
                    return false;
                }
                pt.mark(kPfGather, cs);
                fused_nat_quantize_act(lm_imma2_on, lb.mixed, Sn, N, lb.xa, cs);
            }
        } else if ((fp16_l || wmma_l || lm_exl3_fused) && n_gpu_ents > 0 && lb.mixed_h == nullptr) {
            err = "prefill (layer-major): missing FP16 mixed activations for layer " + std::to_string(l);
            return false;
        } else if (!lm_fused_any && !fp16_l && !wmma_l && n_gpu_ents > 0 && lb.mixed == nullptr) {
            err = "prefill (layer-major): missing mixed activations for MMQ layer " + std::to_string(l);
            return false;
        }
        size_t staged = 0, u = 0;
        const uint8_t* blob_dev = nullptr;
        size_t gi = 0;
        int dq = -1;   // FP16 path: the dequant slot of the current expert
        size_t ik = use_issuer ? (*iss_ctx->seq_start)[(size_t) l] : 0;
        const size_t ikend = use_issuer ? (*iss_ctx->seq_start)[(size_t) l + 1] : 0;
        size_t iconsumed = ik;
        size_t cur_k = SIZE_MAX;
        int cur_sl = -1;
        const int fz_dedupe_group = (std::min)(lm_stage_n, (std::max)(lm_stage_n / 2, (int) MMQ_GROUP));
        const size_t fz_span_limit = (size_t) fz_dedupe_group;
        int fz_sub_e0 = 0;
        bool fz_bounds_built = false;
        int64_t fz_last_stream_k = -1;
        auto iss_wait_issued = [&](size_t idx) {
            while (iss_ctx->a_issued->load(std::memory_order_acquire) <= idx) std::this_thread::yield();
        };
        auto iss_wait_copied = [&](size_t idx, size_t slot) {
            if ((int64_t) idx <= iss_ctx->last_waited_rec) return;
            if (!iss_ctx->sparse_copied) {
                cudaStreamWaitEvent(cs, m.copied[slot], 0);
                iss_ctx->last_waited_rec = (int64_t) idx;
                return;
            }
            while (iss_ctx->a_rec->load(std::memory_order_acquire) <= idx) std::this_thread::yield();
            const size_t hi = iss_ctx->a_rec->load(std::memory_order_acquire);
            const size_t r = slender::prefill::copy_event_entry(idx, hi, [&](size_t e_i) {
                return iss_ctx->rec_of[e_i % (size_t) lm_stage_n].load(std::memory_order_acquire) == (int64_t) e_i;
            });
            if ((int64_t) r > iss_ctx->last_waited_rec) {
                cudaStreamWaitEvent(cs, m.copied[r % (size_t) lm_stage_n], 0);
                iss_ctx->last_waited_rec = (int64_t) r;
            }
        };
        auto iss_release_to = [&](int32_t e_stop) {
            const std::vector<LmStreamEntry>& iseq = *iss_ctx->seq;
            bool released = false;
            while (ik < ikend && iseq[ik].e < e_stop) {
                const int sl = (int) (ik % (size_t) lm_stage_n);
                cudaEventRecord(m.used[sl], cs);
                m.used_of[sl] = sl;
                iconsumed = ++ik;
                released = true;
            }
            if (released) {
                wddm_flush_stream(cs);
                iss_ctx->a_consumed->store(iconsumed, std::memory_order_release);
            }
        };
        auto iss_flush_fz_sub = [&](const Grp& gp, int ngx, int sub_e1, size_t rel_end) {
            if (sub_e1 > fz_sub_e0) {
                if (fz_last_stream_k >= 0) {
                    pt.mark(kPfWaitCopy, cs);
                    iss_wait_issued((size_t) fz_last_stream_k);
                    iss_wait_copied((size_t) fz_last_stream_k, (size_t) fz_last_stream_k % (size_t) lm_stage_n);
                }
                pt.mark(kPfGemmGU, cs);
                if (!fz_bounds_built) {
                    if (lm_exl3_fused)
                        slender::kernels::exl3_prefill_group_bounds(d_bounds + gp.b_at, ngx, m.GU, cs);
                    else
                        fused::group_bounds(d_bounds + gp.b_at, ngx, m.GU, cs);
                    fz_bounds_built = true;
                }
                fz_b.e0 = fz_sub_e0;
                fz_b.e1 = sub_e1;
                if (lm_exl3_fused) {
                    slender::kernels::Exl3PrefillBatch eb;
                    eb.e0 = fz_b.e0;
                    eb.e1 = fz_b.e1;
                    eb.keep_unrotated_h = moe_lora_down;
                    if (lm_direct_scatter) {
                        eb.scatter_acc = lb.acc;
                        eb.scatter_tok = d_row_tok + gp.r0;
                        eb.scatter_w = d_row_w + gp.r0;
                    }
                    std::memcpy(eb.blob, fz_b.blob, (size_t) (eb.e1 - eb.e0) * sizeof(const uint8_t*));
                    slender::kernels::exl3_prefill_experts(
                        eb, ngx, gp.nr, N, FF, 0,
                        m.GU, lb.mixed_h, d_row_tok + gp.r0, m.Hh, m.Dm, cs);
                } else if (lay.has_cold(l)) {
#if defined(SLENDER_HAVE_LORA)
                    core::MoePrefillLora lm_lora_desc{};
                    const void* lm_lora_ptr = nullptr;
                    if (lm_imma2_on && moe_lora_gu) {
                        lm_lora_desc.gate = ll_moe->moe.gate;
                        lm_lora_desc.up = ll_moe->moe.up;
                        lm_lora_desc.down = ll_moe->moe.down;
                        lm_lora_desc.expert_ids = m.pf_lora_eids + gp.j0;
                        lm_lora_ptr = &lm_lora_desc;
                    }
#else
                    const void* lm_lora_ptr = nullptr;
#endif
                    const int nt = lay.num_tiers(l);
                    for (int ti = 0; ti < nt; ++ti) {
                        const auto& tf = lay.tier_format(l, ti);
                        const fused::NativeGeom ng{tf.gu_type, tf.d_type, tf.gu_row, tf.d_row, tf.up_off, tf.down_off, (int) N, (int) FF};
                        fused::Batch bt;
                        bt.e0 = fz_b.e0;
                        bt.e1 = fz_b.e1;
                        if (lm_direct_scatter) {
                            bt.scatter_acc = lb.acc;
                            bt.scatter_tok = d_row_tok + gp.r0;
                            bt.scatter_w = d_row_w + gp.r0;
                        }
                        bool any_t = false;
                        for (int idx = fz_b.e0; idx < fz_b.e1; ++idx) {
                            const bool match = (int) lay.expert_tier(l, ents[gp.j0 + (size_t) idx].e) == ti;
                            bt.blob[idx - fz_b.e0] = match ? fz_b.blob[idx - fz_b.e0] : nullptr;
                            any_t = any_t || match;
                        }
                        if (any_t) {
                            if (lm_imma2_on)
                                imma2::experts_native(bt, ng, ngx, gp.nr, m.GU, lb.xa, d_row_tok + gp.r0, m.H, m.Dm, cs, lm_lora_ptr);
                            else
                                fused::experts_native(bt, ng, ngx, gp.nr, m.GU, lb.xa, d_row_tok + gp.r0, m.H, m.Dm, cs);
                        }
                    }
                } else {
#if defined(SLENDER_HAVE_LORA)
                    core::MoePrefillLora lm_lora_desc{};
                    const void* lm_lora_ptr = nullptr;
                    if (lm_imma2_on && moe_lora_gu) {
                        lm_lora_desc.gate = ll_moe->moe.gate;
                        lm_lora_desc.up = ll_moe->moe.up;
                        lm_lora_desc.down = ll_moe->moe.down;
                        lm_lora_desc.expert_ids = m.pf_lora_eids + gp.j0;
                        lm_lora_ptr = &lm_lora_desc;
                    }
#else
                    const void* lm_lora_ptr = nullptr;
#endif
                    fz_b.scatter_acc = lm_direct_scatter ? lb.acc : nullptr;
                    fz_b.scatter_tok = lm_direct_scatter ? (d_row_tok + gp.r0) : nullptr;
                    fz_b.scatter_w = lm_direct_scatter ? (d_row_w + gp.r0) : nullptr;
                    if (lm_imma2_on)
                        imma2::experts_native(fz_b, fz_geom, ngx, gp.nr, m.GU, lb.xa, d_row_tok + gp.r0, m.H, m.Dm, cs, lm_lora_ptr);
                    else
                        fused::experts_native(fz_b, fz_geom, ngx, gp.nr, m.GU, lb.xa, d_row_tok + gp.r0, m.H, m.Dm, cs);
                }
                fz_sub_e0 = sub_e1;
                fz_last_stream_k = -1;
            }
            if (rel_end > iconsumed) {
                const int rel = (int) ((rel_end - 1) % (size_t) lm_stage_n);
                cudaEventRecord(m.used[rel], cs);
                for (size_t kk = iconsumed; kk < rel_end; ++kk)
                    m.used_of[kk % (size_t) lm_stage_n] = rel;
                iconsumed = rel_end;
                wddm_flush_stream(cs);
                iss_ctx->a_consumed->store(iconsumed, std::memory_order_release);
            }
        };
        for (size_t j = 0; j < n_gpu_ents; ++j) {
            const int32_t e = ents[j].e;
            const Grp& gp = grps[gi];
            const size_t q = j - gp.j0;
            if (j == 0 || ents[j - 1].e != e) {   // the next expert: staged ahead, waited for, its blob located
                if (j > 0) ++u;
                if (use_issuer) {
                    const std::vector<LmStreamEntry>& iseq = *iss_ctx->seq;
                    if (lm_fused_any) {
                        const int ngx = (int) (gp.j1 - gp.j0);
                        size_t k_next = ik;
                        while (k_next < ikend && iseq[k_next].e < e) ++k_next;
                        const bool is_stream = (k_next < ikend && iseq[k_next].e == e);
                        if (is_stream) {
                            if ((int) q > fz_sub_e0 && k_next >= iconsumed + fz_span_limit)
                                iss_flush_fz_sub(gp, ngx, (int) q, ik);
                            if ((int) q == fz_sub_e0) iss_release_to(e);
                            else ik = k_next;
                            cur_k = ik++;
                            cur_sl = (int) (cur_k % (size_t) lm_stage_n);
                            blob_dev = m.stage_dev[cur_sl];
                        } else {
                            if ((int) q == fz_sub_e0) {
                                iss_release_to(e);
                            } else if (k_next > ik) {
                                if (k_next - 1 >= iconsumed + fz_span_limit) {
                                    iss_flush_fz_sub(gp, ngx, (int) q, ik);
                                    iss_release_to(e);
                                } else {
                                    ik = k_next;
                                }
                            }
                            cur_k = SIZE_MAX;
                            cur_sl = -1;
                            if (!resident(e)) {
                                err = "prefill (layer-major): non-resident expert " + std::to_string(e) + " at layer " +
                                      std::to_string(l) + " missing from issuer sequence";
                                return false;
                            }
                            blob_dev = m.cache->device_slot(m.host_res[(size_t) l * NE + e]);
                            if (blob_dev == nullptr) {
                                err = "prefill (layer-major): resident expert " + std::to_string(e) + " at layer " +
                                      std::to_string(l) + " has null device slot";
                                return false;
                            }
                            ++stats_.experts_resident;
                            ++lm_resident;
                        }
                    } else {
                        iss_release_to(e);
                        if (ik < ikend && iseq[ik].e == e) {
                            cur_k = ik++;
                            cur_sl = (int) (cur_k % (size_t) lm_stage_n);
                            pt.mark(kPfWaitCopy, cs);
                            iss_wait_issued(cur_k);
                            iss_wait_copied(cur_k, (size_t) cur_sl);
                            blob_dev = m.stage_dev[cur_sl];
                        } else {
                            cur_k = SIZE_MAX;
                            cur_sl = -1;
                            if (!resident(e)) {
                                err = "prefill (layer-major): non-resident expert " + std::to_string(e) + " at layer " +
                                      std::to_string(l) + " missing from issuer sequence";
                                return false;
                            }
                            blob_dev = m.cache->device_slot(m.host_res[(size_t) l * NE + e]);
                            if (blob_dev == nullptr) {
                                err = "prefill (layer-major): resident expert " + std::to_string(e) + " at layer " +
                                      std::to_string(l) + " has null device slot";
                                return false;
                            }
                            ++stats_.experts_resident;
                            ++lm_resident;
                        }
                    }
                } else {
                    while (staged < uniq.size() &&
                           (resident(uniq[staged]) || stage_of[staged] >= 0 || lm_held < lm_stage_n) &&
                           staged <= u + lm_lookahead) {
                        if (!stage_one(staged)) return false;
                        ++staged;
                    }
                    if (stage_of[u] < 0) {
                        if (!resident(e)) {
                            err = "prefill (layer-major): non-resident expert " + std::to_string(e) + " at layer " +
                                  std::to_string(l) + " was not staged (held=" + std::to_string(lm_held) +
                                  ", stage_n=" + std::to_string(lm_stage_n) + ")";
                            return false;
                        }
                        blob_dev = m.cache->device_slot(m.host_res[(size_t) l * NE + e]);
                        if (blob_dev == nullptr) {
                            err = "prefill (layer-major): resident expert " + std::to_string(e) + " at layer " +
                                  std::to_string(l) + " has null device slot";
                            return false;
                        }
                        ++stats_.experts_resident;
                        ++lm_resident;
                    } else {
                        pt.mark(kPfWaitCopy, cs);
                        cudaStreamWaitEvent(cs, m.copied[stage_of[u]], 0);
                        blob_dev = m.stage_dev[stage_of[u]];
                    }
                }
            }
            if (lm_fused_any) {
                if (use_issuer) {
                    fz_b.blob[(int) q - fz_sub_e0] = blob_dev;
                    if (cur_k != SIZE_MAX) fz_last_stream_k = (int64_t) cur_k;
                    if (j + 1 < gp.j1) continue;
                    const int ngx = (int) (gp.j1 - gp.j0);
                    const size_t rel_end = (cur_k != SIZE_MAX && j < last_ent[u]) ? cur_k : ik;
                    iss_flush_fz_sub(gp, ngx, ngx, rel_end);
                    fz_sub_e0 = 0;
                    fz_bounds_built = false;
                    fz_last_stream_k = -1;
                } else {
                    fz_b.blob[q] = blob_dev;
                    if (j == last_ent[u] && stage_of[u] >= 0) fz_rel_slots[fz_n_rel++] = stage_of[u];
                    if (j + 1 < gp.j1) continue;
                    const int ngx = (int) (gp.j1 - gp.j0);
                    fz_b.e0 = 0;
                    fz_b.e1 = ngx;
                    pt.mark(kPfGemmGU, cs);
                    if (lm_exl3_fused) {
                        slender::kernels::exl3_prefill_group_bounds(d_bounds + gp.b_at, ngx, m.GU, cs);
                        slender::kernels::Exl3PrefillBatch eb;
                        eb.e0 = fz_b.e0;
                        eb.e1 = fz_b.e1;
                        eb.keep_unrotated_h = moe_lora_down;
                        if (lm_direct_scatter) {
                            eb.scatter_acc = lb.acc;
                            eb.scatter_tok = d_row_tok + gp.r0;
                            eb.scatter_w = d_row_w + gp.r0;
                        }
                        std::memcpy(eb.blob, fz_b.blob, (size_t) (eb.e1 - eb.e0) * sizeof(const uint8_t*));
                        slender::kernels::exl3_prefill_experts(
                            eb, ngx, gp.nr, N, FF, 0,
                            m.GU, lb.mixed_h, d_row_tok + gp.r0, m.Hh, m.Dm, cs);
                    } else {
                        fused::group_bounds(d_bounds + gp.b_at, ngx, m.GU, cs);
#if defined(SLENDER_HAVE_LORA)
                        core::MoePrefillLora lm_lora_desc{};
                        const void* lm_lora_ptr = nullptr;
                        if (lm_imma2_on && moe_lora_gu) {
                            lm_lora_desc.gate = ll_moe->moe.gate;
                            lm_lora_desc.up = ll_moe->moe.up;
                            lm_lora_desc.down = ll_moe->moe.down;
                            lm_lora_desc.expert_ids = m.pf_lora_eids + gp.j0;
                            lm_lora_ptr = &lm_lora_desc;
                        }
#else
                        const void* lm_lora_ptr = nullptr;
#endif
                        if (lay.has_cold(l)) {
                            const int nt = lay.num_tiers(l);
                            for (int ti = 0; ti < nt; ++ti) {
                                const auto& tf = lay.tier_format(l, ti);
                                const fused::NativeGeom ng{tf.gu_type, tf.d_type, tf.gu_row, tf.d_row, tf.up_off, tf.down_off, (int) N, (int) FF};
                                fused::Batch bt;
                                bt.e0 = fz_b.e0;
                                bt.e1 = fz_b.e1;
                                if (lm_direct_scatter) {
                                    bt.scatter_acc = lb.acc;
                                    bt.scatter_tok = d_row_tok + gp.r0;
                                    bt.scatter_w = d_row_w + gp.r0;
                                }
                                bool any_t = false;
                                for (int idx = fz_b.e0; idx < fz_b.e1; ++idx) {
                                    const bool match = (int) lay.expert_tier(l, ents[gp.j0 + (size_t) idx].e) == ti;
                                    bt.blob[idx - fz_b.e0] = match ? fz_b.blob[idx - fz_b.e0] : nullptr;
                                    any_t = any_t || match;
                                }
                                if (any_t) {
                                    if (lm_imma2_on)
                                        imma2::experts_native(bt, ng, ngx, gp.nr, m.GU, lb.xa, d_row_tok + gp.r0, m.H, m.Dm, cs, lm_lora_ptr);
                                    else
                                        fused::experts_native(bt, ng, ngx, gp.nr, m.GU, lb.xa, d_row_tok + gp.r0, m.H, m.Dm, cs);
                                }
                            }
                        } else {
                            fz_b.scatter_acc = lm_direct_scatter ? lb.acc : nullptr;
                            fz_b.scatter_tok = lm_direct_scatter ? (d_row_tok + gp.r0) : nullptr;
                            fz_b.scatter_w = lm_direct_scatter ? (d_row_w + gp.r0) : nullptr;
                            if (lm_imma2_on)
                                imma2::experts_native(fz_b, fz_geom, ngx, gp.nr, m.GU, lb.xa, d_row_tok + gp.r0, m.H, m.Dm, cs, lm_lora_ptr);
                            else
                                fused::experts_native(fz_b, fz_geom, ngx, gp.nr, m.GU, lb.xa, d_row_tok + gp.r0, m.H, m.Dm, cs);
                        }
                    }
                    if (fz_n_rel > 0) {
                        const int rel = fz_rel_slots[fz_n_rel - 1];
                        cudaEventRecord(m.used[rel], cs);
                        for (int ri = 0; ri < fz_n_rel; ++ri) {
                            const int rsl = fz_rel_slots[ri];
                            m.used_of[rsl] = rel;
                            slot_busy[(size_t) rsl] = 0;
                        }
                        lm_held -= fz_n_rel;
                        fz_n_rel = 0;
                    }
                }
#if defined(SLENDER_HAVE_LORA)
                if (moe_lora_down) {
                    const int ngx = (int) (gp.j1 - gp.j0);
                    if (lm_exl3_fused) {
                        slender::kernels::lora_moe_prefill_add(
                            m.Hh, true, m.pf_lora_eids + gp.j0, d_bounds + gp.b_at,
                            ngx, *ll_moe->moe.down, m.Dm, (int) FF, (int) N, cs,
                            nullptr, 1, 0, 0);
                    } else if (lm_imma2_on) {
                        slender::kernels::lora_moe_prefill_add_imma2(
                            m.H, true, m.pf_lora_eids + gp.j0, d_bounds + gp.b_at,
                            ngx, *ll_moe->moe.down, m.Dm, (int) FF, (int) N, cs,
                            nullptr, 1, 0, 0);
                    } else {
                        const auto hk = (fused::act_bytes(1, 64) == 64u * sizeof(uint16_t))
                                            ? slender::kernels::LoraXKind::F16
                                            : slender::kernels::LoraXKind::FusedI8_80B;
                        slender::kernels::lora_moe_prefill_add_kind(
                            m.H, hk, m.pf_lora_eids + gp.j0, d_bounds + gp.b_at,
                            ngx, *ll_moe->moe.down, m.Dm, (int) FF, (int) N, cs,
                            nullptr, 1, 0, 0);
                    }
                }
#endif
                if (!lm_direct_scatter) lm_scatter_group(gp);
                ++lm_groups;
                ++lm_groups_fused;
                ++gi;
                core::progress_beat();
                continue;
            }
            pt.mark(kPfDequant, cs);
            if (fp16_l) {
                if (j == 0 || ents[j - 1].e != e) {   // the expert's FP16 matrices, once (run_impl's dequant)
                    dq = (dq + 1) % DQ;
                    if (lay.native) {
                        const auto& f = lay.expert_fmt(l, e);
                        if (slender::kernels::is_exl3_type(f.gu_type)) {
                            slender::kernels::exl3_reconstruct_gu_interleaved_f16(blob_dev, f.n_embd, f.n_ff, m.dq_gu[dq], cs);
                            slender::kernels::exl3_reconstruct_down_f16(blob_dev, f.n_embd, f.n_ff, m.dq_d[dq], cs);
                        } else {
                            slender::kernels::iq_dequant_gu_f16(f.gu_type, f.eff_up_type(), blob_dev, blob_dev + f.up_off, f.n_ff, f.n_embd,
                                                               m.dq_gu[dq], cs, nullptr);
                            slender::kernels::iq_dequant_f16(f.d_type, blob_dev + f.down_off, f.n_embd * f.n_ff, m.dq_d[dq], cs,
                                                            nullptr);
                        }
                    } else {
                        blob_dequant_f16(blob_dev, m.dq_gu[dq], m.dq_d[dq], cs);
                    }
                    if (use_issuer) {
                        if (cur_sl >= 0) {
                            cudaEventRecord(m.used[cur_sl], cs);
                            m.used_of[cur_sl] = cur_sl;
                            iconsumed = cur_k + 1;
                            wddm_flush_stream(cs);
                            iss_ctx->a_consumed->store(iconsumed, std::memory_order_release);
                        }
                    } else if (stage_of[u] >= 0) {   // the blob is read by the dequant: its ring slot is free
                        cudaEventRecord(m.used[stage_of[u]], cs);
                        m.used_of[stage_of[u]] = stage_of[u];
                        slot_busy[(size_t) stage_of[u]] = 0;
                        --lm_held;
                    }
                }
                // this entry's rows (group-relative offset o): FP16 inputs, gate/up, SwiGLU, down
                const int64_t o = ents[j].r0 - gp.r0, nr = ents[j].nr;
                const bool single_buf = fp16_single_bufs(mmq_plan(m.device), m.device);
                if (single_buf && moe_lora_l) {
                    err = "prefill (layer-major): MoE LoRA requires full FP16 scratch buffers";
                    return false;
                }
                const int64_t row_cap = single_buf ? (std::max<int64_t>)(1, tsub) : nr;
                for (int64_t s0 = 0; s0 < nr; s0 += row_cap) {
                    const int64_t sub_nr = (std::min)(row_cap, nr - s0);
                    const int64_t xs_o = o + s0;
                    const int64_t gu_o = single_buf ? 0 : xs_o;
                    gather_rows16(lb.mixed_h, d_row_tok + ents[j].r0 + s0, m.Xs + xs_o * N, sub_nr, N, cs);
                    pt.mark(kPfGemmGU, cs);
                    m.gemm.f16(m.Xs + xs_o * N, m.dq_gu[dq], m.GU + gu_o * FF2, sub_nr, FF2, N);
#if defined(SLENDER_HAVE_LORA)
                    if (moe_lora_l) {
                        const int32_t* ent_b = d_bounds + gp.b_at + (j - gp.j0);
                        if (ll_moe->moe.gate)
                            slender::kernels::lora_moe_prefill_add(m.Xs, true, m.pf_lora_eids + j, ent_b,
                                                                  1, *ll_moe->moe.gate, m.GU, (int) N, (int) FF2, cs,
                                                                  nullptr, 2, 0, 0);
                        if (ll_moe->moe.up)
                            slender::kernels::lora_moe_prefill_add(m.Xs, true, m.pf_lora_eids + j, ent_b,
                                                                  1, *ll_moe->moe.up, m.GU + 1, (int) N, (int) FF2, cs,
                                                                  nullptr, 2, 0, 0);
                    }
#endif
                    if (FF == 640) swiglu_interleaved(m.GU + gu_o * FF2, m.Hh + gu_o * FF, sub_nr, cs);
                    else swiglu_split_f16(m.GU + gu_o * FF2, m.Hh + gu_o * FF, sub_nr, (int) FF, true, cs);
                    pt.mark(kPfGemmD, cs);
                    m.gemm.f16(m.Hh + gu_o * FF, m.dq_d[dq], m.Dm + xs_o * N, sub_nr, N, FF);
#if defined(SLENDER_HAVE_LORA)
                    if (moe_lora_l && ll_moe->moe.down) {
                        const int32_t* ent_b = d_bounds + gp.b_at + (j - gp.j0);
                        slender::kernels::lora_moe_prefill_add(m.Hh, true, m.pf_lora_eids + j, ent_b,
                                                              1, *ll_moe->moe.down, m.Dm, (int) FF, (int) N, cs,
                                                              nullptr, 1, 0, 0);
                    }
#endif
                }
                if (j + 1 < gp.j1) continue;
                lm_scatter_group(gp);
                ++lm_groups;
                ++lm_groups_f16;
                ++gi;
                core::progress_beat();
                continue;
            }
            if (lay.native) {
                const auto& f = lay.fmt[(size_t) l];
                mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gub / 2, blob_dev + f.down_off, mmq_db,
                                   m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, cs);
            } else {
                mmq::gather_slender_q2(blob_dev, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, cs);
            }
            if (use_issuer) {
                if (j == last_ent[u] && cur_sl >= 0) {   // the blob is read: its ring slot is free
                    cudaEventRecord(m.used[cur_sl], cs);
                    m.used_of[cur_sl] = cur_sl;
                    iconsumed = cur_k + 1;
                    wddm_flush_stream(cs);
                    iss_ctx->a_consumed->store(iconsumed, std::memory_order_release);
                }
            } else if (j == last_ent[u] && stage_of[u] >= 0) {   // the blob is read: its ring slot is free
                cudaEventRecord(m.used[stage_of[u]], cs);
                m.used_of[stage_of[u]] = stage_of[u];
                slot_busy[(size_t) stage_of[u]] = 0;
                --lm_held;
            }
            if (j + 1 < gp.j1) continue;
            // ---- the group's products over all of its rows of the super-chunk, then the rows added per token
            const int ngx = (int) (gp.j1 - gp.j0);
            if (wmma_l) {
                pt.mark(kPfGather, cs);
                gather_rows16(lb.mixed_h, d_row_tok + gp.r0, m.Xs, gp.nr, N, cs);
                pt.mark(kPfGemmGU, cs);
                const bool ok1 = slender::kernels::gemm_iq_f16_grouped(
                    mmq_gt, m.grp_gu, mmq_gub, (int) FF2, (int) N, m.Xs, (int) N, d_bounds + gp.b_at, ngx,
                    (int) gp.maxr, m.GU, (int) FF2, cs);
#if defined(SLENDER_HAVE_LORA)
                if (moe_lora_l) {
                    const int col_st = lay.native ? 1 : 2;
                    const int up_off = lay.native ? (int) FF : 1;
                    if (ll_moe->moe.gate)
                        slender::kernels::lora_moe_prefill_add(m.Xs, true, m.pf_lora_eids + gp.j0, d_bounds + gp.b_at,
                                                              ngx, *ll_moe->moe.gate, m.GU, (int) N, (int) FF2, cs,
                                                              nullptr, col_st, 0, 0);
                    if (ll_moe->moe.up)
                        slender::kernels::lora_moe_prefill_add(m.Xs, true, m.pf_lora_eids + gp.j0, d_bounds + gp.b_at,
                                                              ngx, *ll_moe->moe.up, m.GU + up_off, (int) N, (int) FF2, cs,
                                                              nullptr, col_st, 0, 0);
                }
#endif
                swiglu_split_f16(m.GU, m.Hh, gp.nr, (int) FF, !lay.native, cs);
                pt.mark(kPfGemmD, cs);
                const bool ok2 = slender::kernels::gemm_iq_f16_grouped(
                    mmq_dt, m.grp_d, mmq_db, (int) N, (int) FF, m.Hh, (int) FF, d_bounds + gp.b_at, ngx,
                    (int) gp.maxr, m.Dm, (int) N, cs);
#if defined(SLENDER_HAVE_LORA)
                if (moe_lora_l && ll_moe->moe.down) {
                    slender::kernels::lora_moe_prefill_add(m.Hh, true, m.pf_lora_eids + gp.j0, d_bounds + gp.b_at,
                                                          ngx, *ll_moe->moe.down, m.Dm, (int) FF, (int) N, cs,
                                                          nullptr, 1, 0, 0);
                }
#endif
                if (!ok1 || !ok2) { err = "prefill (layer-major): the WMMA expert tiles could not launch"; return false; }
                lm_scatter_group(gp);
                ++lm_groups;
                ++lm_groups_wmma;
                ++gi;
                core::progress_beat();
                continue;
            }
            pt.mark(kPfGemmGU, cs);
            cudaMemsetAsync(m.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, cs);
            cudaMemsetAsync(m.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, cs);
            mmq::quantize(lb.mixed, d_row_tok + gp.r0, m.Xq, mmq_gt, N, N, gp.nr, cs);
            mmq::Product gu;
            gu.w = m.grp_gu; gu.type = mmq_gt; gu.w_rows = FF2; gu.w_cols = N; gu.expert_bytes = mmq_gub;
            gu.n = ngx; gu.xq = m.Xq; gu.bounds = d_bounds + gp.b_at; gu.ids = m.ids_identity;
            gu.total_rows = gp.nr; gu.max_rows = gp.maxr; gu.dst = m.GU; gu.ld_dst = FF2;
            m.mmq_ctx->run(gu, cs);
#if defined(SLENDER_HAVE_LORA)
            if (moe_lora_l) {
                const int col_st = lay.native ? 1 : 2;
                const int up_off = lay.native ? (int) FF : 1;
                if (ll_moe->moe.gate)
                    slender::kernels::lora_moe_prefill_add(lb.mixed, false, m.pf_lora_eids + gp.j0, d_bounds + gp.b_at,
                                                          ngx, *ll_moe->moe.gate, m.GU, (int) N, (int) FF2, cs,
                                                          d_row_tok + gp.r0, col_st, 0, 0);
                if (ll_moe->moe.up)
                    slender::kernels::lora_moe_prefill_add(lb.mixed, false, m.pf_lora_eids + gp.j0, d_bounds + gp.b_at,
                                                          ngx, *ll_moe->moe.up, m.GU + up_off, (int) N, (int) FF2, cs,
                                                          d_row_tok + gp.r0, col_st, 0, 0);
            }
#endif
            if (!moe_lora_l && mmq_swiglu_quant_enabled() && (FF % 4) == 0 && mmq::swiglu_quant_ok(mmq_dt)) {
                pt.mark(kPfGemmD, cs);
                mmq::swiglu_quant(m.GU, m.Hq, mmq_dt, gp.nr, FF, !lay.native, cs);
            } else {
                mmq::swiglu(m.GU, m.H, gp.nr, FF, !lay.native, cs);
                pt.mark(kPfGemmD, cs);
                mmq::quantize(m.H, nullptr, m.Hq, mmq_dt, FF, FF, gp.nr, cs);
            }
            mmq::Product dn;
            dn.w = m.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = FF; dn.expert_bytes = mmq_db;
            dn.n = ngx; dn.xq = m.Hq; dn.bounds = d_bounds + gp.b_at; dn.ids = m.ids_identity;
            dn.total_rows = gp.nr; dn.max_rows = gp.maxr; dn.dst = m.Dm; dn.ld_dst = N;
            m.mmq_ctx->run(dn, cs);
#if defined(SLENDER_HAVE_LORA)
            if (moe_lora_l && ll_moe->moe.down) {
                slender::kernels::lora_moe_prefill_add(m.H, false, m.pf_lora_eids + gp.j0, d_bounds + gp.b_at,
                                                      ngx, *ll_moe->moe.down, m.Dm, (int) FF, (int) N, cs,
                                                      nullptr, 1, 0, 0);
            }
#endif
            lm_scatter_group(gp);
            ++lm_groups;
            ++gi;
            core::progress_beat();
        }
        if (use_issuer) iss_release_to((int32_t) NE);
        if (cpu_fut.valid()) {   // SLENDER_LM_CPU_ROWS: the CPU's groups, once its rows are done
            const auto tw = Clock::now();
            cpu_fut.get();
            ms_cpu_wait += ms_since(tw);
            pt.mark(kPfCombine, cs);
            for (; gi < grps.size(); ++gi) {
                const Grp& gp = grps[gi];
                cudaMemcpyAsync(m.Dm, m.cpu_rows + (size_t) (gp.r0 - r_cpu0) * N, (size_t) gp.nr * N * sizeof(float),
                                cudaMemcpyHostToDevice, cs);
                moe_scatter_add(m.Dm, d_u_tok + gp.u_at, d_u_off + gp.uo_at, d_u_rows + gp.r0, d_u_w + gp.r0, gp.nu, lb.acc, cs);
                ++lm_groups;
            }
        }
        ms_experts += ms_since(th0);
        return true;
    };

#if defined(SLENDER_HAVE_DFLASH2)
    // DFlash2 prompt taps (DF-08): one prompt, one stage (lm_prepare declined the rest).  A layer's completed output is the rows after the
    // hyper-connection write of its FFN half, which this walk does when the NEXT layer starts (or in the final pass for the last one);
    // each sub-chunk's tapped rows (positions >= tap_first_) go to their place in the staging, and the super-chunk's rows are handed to
    // on_taps, in position order, once all its layers are done
    std::vector<int> tap_slot;
    std::vector<int> lm_taps;
    const bool tap_on = !tap_layers_.empty() && on_taps && LB == 0 && LE == L && tap_cap_ > 0;
    if (tap_on) {
        const auto style = tap_block_ ? slender::core::tap_plan::Style::BlockInput : slender::core::tap_plan::Style::Output;
        lm_taps = slender::core::tap_plan::stage_layers(tap_layers_, style, 0, (int) g.n_layers, (int) g.n_layers);
        if (tap_dev_ == nullptr && !lm_taps.empty() &&
            cudaMalloc((void**) &tap_dev_, (size_t) tap_cap_ * lm_taps.size() * (size_t) g.n_embd * 4) != cudaSuccess) {
            (void) cudaGetLastError();
            tap_dev_ = nullptr;
            err = "prefill: the DFlash2 tap staging does not fit in VRAM";
            return false;
        }
        tap_slot.assign((size_t) g.n_layers, -1);
        for (size_t i = 0; i < lm_taps.size(); ++i) tap_slot[(size_t) lm_taps[i]] = (int) i;
    } else if (!tap_layers_.empty()) {
        err = "prefill (layer-major): the DFlash2 taps are not supported for this read";
        return false;
    }
#endif
    if (lm_ple_super_on && ple_async && !lm_ple_state[0].fut.valid()) {
        launch_ple_super(0, 0);
    }
    for (size_t sci = 0; sci < supers.size(); ++sci) {
        const std::vector<LmSub>& subs = supers[sci];
        int64_t Sn = 0;
        for (const LmSub& sb : subs) Sn = std::max(Sn, sb.t0 + sb.T);
        const int64_t nc = (int64_t) subs.size();
        int64_t last_seg0 = -1;
        for (int64_t c = 0; c < nc; ++c) if (subs[(size_t) c].seg == 0) last_seg0 = c;
#if defined(SLENDER_HAVE_DFLASH2)
        // the super-chunk's tapped rows of the lead segment (seg == 0): positions >= tap_first_
        // (seg 0 sub-chunks are always placed first in `subs`, covering rows [0, seg0_n))
        const int64_t seg0_n = last_seg0 >= 0 ? (subs[(size_t) last_seg0].t0 + subs[(size_t) last_seg0].T) : 0;
        const int64_t super_pos = last_seg0 >= 0 ? (segs[0].pos0 + subs[0].c0) : 0;
        const int64_t tap_s0 = (tap_on && seg0_n > 0) ? (std::min)(seg0_n, (std::max)(int64_t{0}, tap_first_ - super_pos)) : seg0_n;
        const int64_t tap_super_rows = seg0_n - tap_s0;
        if (tap_on && tap_super_rows > tap_cap_) { err = "prefill: the DFlash2 tap staging is smaller than the super-chunk's tapped rows"; return false; }
#endif
        core::SessionState* const first_ss = nc > 0 ? ss_of((size_t) subs[0].seg) : nullptr;
        const int64_t first_seg_pos0 = nc > 0 ? segs[(size_t) subs[0].seg].pos0 : 0;
        const int64_t first_p0 = nc > 0 ? (first_seg_pos0 + subs[0].c0) : 0;
        const int64_t first_T = nc > 0 ? subs[0].T : 0;
        {
            int64_t qsa_lb = 0;
            for (int64_t i = 0; i < (std::min)(LB, L); ++i) qsa_lb += core::is_qsa_layer(g, i) ? 1 : 0;
            if (!lm_kv_prefetch_after(LB, qsa_lb, first_ss, first_seg_pos0, first_p0, first_T)) return false;
        }
        ++lm_supers;
        lm_mid_ = true;
        // Component B (SLENDER_LM_ISSUER=1): cross-layer background expert issuer + group-level WDDM event coalescing.
        // Declared in strict RAII destruction order: sc_stager_done is destroyed LAST (after lm_issuer_join stops & joins
        // lm_issuer while stager workers are still alive, eliminating any possible deadlock on early return).
        struct LmStagerDone {
            Stager* st = nullptr;
            ~LmStagerDone() { if (st) st->finish(); }
        } sc_stager_done;
        std::vector<LmStreamEntry> lm_seq;
        std::vector<size_t> lm_seq_start;
        std::atomic<size_t> lm_a_issued{0}, lm_a_consumed{0}, lm_a_rec{0};
        std::atomic<bool> lm_a_stop{false};
        std::unique_ptr<std::atomic<int64_t>[]> lm_rec_of;
        double lm_iss_ms = 0.0;
        int64_t lm_iss_streamed = 0, lm_iss_dma = 0;
        uint64_t lm_iss_bytes = 0;
        std::thread lm_issuer;
        struct LmIssuerJoin {
            std::atomic<bool>* stop = nullptr;
            std::thread* t = nullptr;
            ~LmIssuerJoin() {
                if (t && t->joinable()) {
                    if (stop) stop->store(true, std::memory_order_release);
                    t->join();
                }
            }
        } lm_issuer_join{&lm_a_stop, &lm_issuer};
        bool lm_use_issuer = lm_issuer_on && lb.r_dev && Sn >= stream_all_min() && lm_cpu_rows == 0 &&
                             m.src != nullptr && m.stager != nullptr && pf_on && lm_stage_n >= 16;
        LmIssuerCtx lm_iss_ctx{};
        if (lm_use_issuer) {
            lm_seq_start.assign((size_t) g.n_layers + 1, 0);
            std::vector<Stager::Job> js;
            for (int64_t l_i = LB; l_i < LE; ++l_i) {
                lm_seq_start[(size_t) l_i] = lm_seq.size();
                for (int32_t e = 0; e < NE; ++e) {
                    if (m.host_res && m.cache) {
                        const int32_t sl_res = m.host_res[(size_t) l_i * NE + e];
                        if (sl_res >= 0 && sl_res < lb.p3_slot_limit) continue;
                    }
                    const size_t bbytes = (size_t) lay.blob_bytes(l_i, e);
                    int job = -1;
                    const uint8_t* b = nullptr;
                    if (m.src->pinned(l_i, e)) {
                        b = m.src->blob_stable(l_i, e);
                        if (!b) {
                            job = (int) js.size();
                            js.push_back({nullptr, bbytes, m.src, (int32_t) l_i, e});
                        }
                    } else if (m.src->transient(l_i, e)) {
                        job = (int) js.size();
                        js.push_back({nullptr, bbytes, m.src, (int32_t) l_i, e});
                    } else {
                        b = m.src->blob_stable(l_i, e);
                        if (!b) {
                            job = (int) js.size();
                            js.push_back({nullptr, bbytes, m.src, (int32_t) l_i, e});
                        } else {
                            job = (int) js.size();
                            js.push_back({b, bbytes});
                        }
                    }
                    lm_seq.push_back({(int32_t) l_i, e, b, job});
                }
            }
            for (int64_t l_i = LE; l_i <= g.n_layers; ++l_i) lm_seq_start[(size_t) l_i] = lm_seq.size();
            if (lm_seq.empty() || js.size() > 65535u) {
                lm_use_issuer = false;
            } else {
                const bool sc_sparse_copied = lm_copy_event_every > 1;
                if (sc_sparse_copied) {
                    lm_rec_of.reset(new std::atomic<int64_t>[(size_t) lm_stage_n]);
                    for (int ri = 0; ri < lm_stage_n; ++ri) lm_rec_of[(size_t) ri].store(-1, std::memory_order_relaxed);
                }
                if (!js.empty()) {
                    m.stager->start(std::move(js));
                    sc_stager_done.st = m.stager.get();
                }
                lm_iss_ctx.seq = &lm_seq;
                lm_iss_ctx.seq_start = &lm_seq_start;
                lm_iss_ctx.a_issued = &lm_a_issued;
                lm_iss_ctx.a_consumed = &lm_a_consumed;
                lm_iss_ctx.a_rec = &lm_a_rec;
                lm_iss_ctx.rec_of = lm_rec_of.get();
                lm_iss_ctx.sparse_copied = sc_sparse_copied;
                lm_iss_ctx.last_waited_rec = -1;
                const int lm_dedupe_group = (std::min)(lm_stage_n, (std::max)(lm_stage_n / 2, (int) MMQ_GROUP));
                lm_issuer = std::thread([&, sc_sparse_copied, lm_dedupe_group] {
                    slender::platform::name_this_thread("slender-lm");
                    prepare_helper_thread();
                    const core::OnDevice od(m.device);
                    const int pace_w_env = dma_window_depth();
                    const size_t pace_win = (pace_w_env > 0 && lm_stage_n > 1)
                                                ? (size_t) (std::min)(pace_w_env, lm_stage_n - 1)
                                                : (size_t) 0;
                    const int batch_mode = pf_dma_batch_mode();
                    int64_t last_rec = -1;
                    int prev_rel = -1;
                    std::deque<std::pair<size_t, int>> pace_q;
                    size_t completed_idx = 0;
                    auto push_pace = [&](size_t i, int rsl) {
                        if (pace_win > 0) pace_q.push_back({i, rsl});
                    };
                    auto record = [&](size_t i) {
                        const int rsl = (int) (i % (size_t) lm_stage_n);
                        cudaEventRecord(m.copied[rsl], m.copy);
                        lm_rec_of[(size_t) rsl].store((int64_t) i, std::memory_order_release);
                        lm_a_rec.store(i + 1, std::memory_order_release);
                        last_rec = (int64_t) i;
                        push_pace(i, rsl);
                    };
                    auto cover = [&](size_t idx) {
                        if (sc_sparse_copied && idx > 0 && last_rec < (int64_t) idx - 1) record(idx - 1);
                    };
                    auto drain_pace = [&]() {
                        while (!pace_q.empty()) {
                            const auto [pi, psl] = pace_q.front();
                            if (cudaEventQuery(m.copied[psl]) == cudaErrorNotReady) break;
                            pace_q.pop_front();
                            completed_idx = pi + 1;
                        }
                    };
                    for (size_t idx = 0; idx < lm_seq.size();) {
                        if (lm_a_stop.load(std::memory_order_acquire)) return;
                        size_t cons_snap = lm_a_consumed.load(std::memory_order_acquire);
                        if (idx >= cons_snap + (size_t) lm_stage_n) {
                            cover(idx);
                            wddm_flush_stream(m.copy);
                            int rspins = 0;
                            while (idx >= (cons_snap = lm_a_consumed.load(std::memory_order_acquire)) + (size_t) lm_stage_n) {
                                if (lm_a_stop.load(std::memory_order_acquire)) return;
                                if (rspins < 32) { stager_cpu_pause(); ++rspins; }
                                else if (rspins < 48) { std::this_thread::yield(); ++rspins; }
                                else std::this_thread::sleep_for(std::chrono::microseconds(50));
                            }
                        }
                        // GPU-paced window (SLENDER_DMA_WINDOW, default 48): keep at most `pace_win` uncompleted copies
                        // in flight on m.copy so slender-lm never floods the driver GPFIFO command ring.
                        if (pace_win > 0 && idx >= completed_idx + pace_win) {
                            drain_pace();
                            if (idx >= completed_idx + pace_win) {
                                cover(idx);
                                wddm_flush_stream(m.copy);
                                int pspins = 0;
                                while (idx >= completed_idx + pace_win && !pace_q.empty()) {
                                    if (lm_a_stop.load(std::memory_order_acquire)) return;
                                    drain_pace();
                                    if (idx < completed_idx + pace_win) break;
                                    if (pspins < 32) { stager_cpu_pause(); ++pspins; }
                                    else if (pspins < 48) { std::this_thread::yield(); ++pspins; }
                                    else std::this_thread::sleep_for(std::chrono::microseconds(50));
                                }
                            }
                        }
                        const LmStreamEntry& en = lm_seq[idx];
                        const int sl = (int) (idx % (size_t) lm_stage_n);
                        const auto th = Clock::now();
                        const size_t bytes = (size_t) lay.blob_bytes(en.l, en.e);
                        if (m.stage_live[sl]) {
                            const int rel = m.used_of[sl];
                            if (!(lm_copy_wait_dedupe &&
                                  slender::prefill::copy_wait_dedupe_ok(idx, lm_stage_n, lm_dedupe_group, rel, prev_rel))) {
                                cudaStreamWaitEvent(m.copy, m.used[rel], 0);
                            }
                            prev_rel = rel;
                        } else {
                            prev_rel = -1;
                        }
                        if (en.job < 0) {
                            size_t run = 1;
                            uint64_t batch_bytes = (uint64_t) bytes;
                            if (batch_mode != 0 && sc_sparse_copied) {
                                void* b_dst[16];
                                const void* b_src[16];
                                size_t b_sz[16];
                                b_dst[0] = m.stage_dev[sl];
                                b_src[0] = en.blob;
                                b_sz[0] = bytes;
                                const size_t max_run = (std::min<size_t>)(16u, (size_t) lm_stage_n);
                                while (run < max_run) {
                                    const size_t k = idx + run;
                                    if (k >= lm_seq.size()) break;
                                    if (slender::prefill::copy_event_due(k - 1, lm_seq.size(), lm_copy_event_every)) break;
                                    if (k >= cons_snap + (size_t) lm_stage_n) break;
                                    if (pace_win > 0 && k >= completed_idx + pace_win) break;
                                    const LmStreamEntry& ek = lm_seq[k];
                                    if (ek.job >= 0) break;
                                    const int ksl = (int) (k % (size_t) lm_stage_n);
                                    if (m.stage_live[ksl]) {
                                        const int rel = m.used_of[ksl];
                                        if (!(lm_copy_wait_dedupe &&
                                              slender::prefill::copy_wait_dedupe_ok(k, lm_stage_n, lm_dedupe_group, rel, prev_rel)))
                                            break;
                                        prev_rel = rel;
                                    } else {
                                        prev_rel = -1;
                                    }
                                    const size_t kb = (size_t) lay.blob_bytes(ek.l, ek.e);
                                    b_dst[run] = m.stage_dev[ksl];
                                    b_src[run] = ek.blob;
                                    b_sz[run] = kb;
                                    batch_bytes += (uint64_t) kb;
                                    ++run;
                                }
                                if (run > 1) {
                                    (void) core::copy_blobs(b_dst, b_src, b_sz, run, m.copy, batch_mode);
                                    (void) cudaGetLastError();
                                } else {
                                    cudaMemcpyAsync(m.stage_dev[sl], en.blob, bytes, cudaMemcpyHostToDevice, m.copy);
                                }
                            } else {
                                cudaMemcpyAsync(m.stage_dev[sl], en.blob, bytes, cudaMemcpyHostToDevice, m.copy);
                            }
                            lm_iss_dma += (int64_t) run;
                            lm_iss_streamed += (int64_t) run;
                            lm_iss_bytes += batch_bytes;
                            for (size_t bi = 0; bi < run; ++bi) m.stage_live[(idx + bi) % (size_t) lm_stage_n] = true;
                            const size_t last_i = idx + run - 1;
                            if (!sc_sparse_copied) {
                                cudaEventRecord(m.copied[sl], m.copy);
                                push_pace(idx, sl);
                            } else if (slender::prefill::copy_event_due(last_i, lm_seq.size(), lm_copy_event_every)) {
                                record(last_i);
                            }
                            if ((last_i & 15) == 15 || last_i + 1 == lm_seq.size()) wddm_flush_stream(m.copy);
                            lm_iss_ms += ms_since(th);
                            idx += run;
                            lm_a_issued.store(idx, std::memory_order_release);
                        } else {
                            cover(idx);   // the stager may make the issuer wait
                            if (lm_a_stop.load(std::memory_order_acquire)) return;
                            const uint8_t* hb = m.stager->wait(en.job);
                            if (lm_a_stop.load(std::memory_order_acquire)) return;
                            cudaMemcpyAsync(m.stage_dev[sl], hb, bytes, cudaMemcpyHostToDevice, m.copy);
                            m.stager->issued_one(en.job, m.copy);
                            if (!sc_sparse_copied) {
                                cudaEventRecord(m.copied[sl], m.copy);
                                push_pace(idx, sl);
                            } else if (slender::prefill::copy_event_due(idx, lm_seq.size(), lm_copy_event_every)) {
                                record(idx);
                            }
                            wddm_flush_stream(m.copy);
                            m.stage_live[sl] = true;
                            lm_iss_ms += ms_since(th);
                            ++lm_iss_streamed;
                            lm_iss_bytes += (uint64_t) bytes;
                            ++idx;
                            lm_a_issued.store(idx, std::memory_order_release);
                        }
                    }
                });
            }
        }
        for (int64_t l = LB; l <= LE; ++l) {
            const auto ta = Clock::now();
            if (!lm_use_issuer && l < LE && !lm_prefetch(l, Sn)) return false;
            bool ids_copied = false;
            // host mode: sub-chunk c's rows go up on the copy stream into buffer c % 2 (issued one sub-chunk ahead)
            auto r_buf = [&](int64_t c) { return (c & 1) ? lb.R2 : R_chunk; };
            auto issue_up = [&](int64_t c) {
                const int64_t TT = subs[(size_t) c].T;
                cudaMemcpyAsync(r_buf(c), lb.R_host + (size_t) subs[(size_t) c].t0 * D, (size_t) TT * D * 4, cudaMemcpyHostToDevice,
                                m.copy);
                cudaEventRecord(lb.ev_in[c & 1], m.copy);
            };
            if (!lb.r_dev && l > 0) issue_up(0);
            const int ple_super_buf = (int) (sci & 1u);
            const bool ple_super_side = m.ple_copy != nullptr;
            const bool ple_2buf_direct = lm_ple_super_pinned && ple_super_side && m.ple_raw_dev[1] != nullptr;
            auto issue_ple_sub = [&](int64_t ci) -> bool {
                const LmSub& sb = subs[(size_t) ci];
                const int dev_b = m.ple_dev_slot((int) ci);
                const size_t sub_bytes = (size_t) sb.T * lm_ple_row_stride;
                const cudaStream_t ple_up = ple_super_side ? m.ple_copy : cs;
                if (lm_ple_super_pinned) {
                    // Pillar F06: Zero host cudaEventSynchronize, zero std::memcpy! Pure GPU-side event pipelining
                    // directly from pinned m.ple_super_host[ple_super_buf] into double-buffered m.ple_raw_dev[dev_b].
                    const uint8_t* src_ptr = m.ple_super_host[ple_super_buf] + (size_t) sb.t0 * lm_ple_row_stride;
                    if ((ple_super_side && cudaStreamWaitEvent(m.ple_copy, m.ple_raw_free[dev_b], 0) != cudaSuccess) ||
                        cudaMemcpyAsync(m.ple_raw_dev[dev_b], src_ptr, sub_bytes, cudaMemcpyHostToDevice, ple_up) !=
                            cudaSuccess ||
                        cudaEventRecord(m.ple_copied[dev_b], ple_up) != cudaSuccess) {
                        err = std::string("prefill (layer-major): the PLE rows' upload failed: ") +
                              cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                    if (ci + 1 == nc && supers.size() > 1 && m.ple_super_done[ple_super_buf] != nullptr) {
                        if (cudaEventRecord(m.ple_super_done[ple_super_buf], ple_up) != cudaSuccess) {
                            err = std::string("prefill (layer-major): recording super-chunk PLE done event failed: ") +
                                  cudaGetErrorString(cudaGetLastError());
                            return false;
                        }
                    }
                    return true;
                }
                const int b = (int) (ci & 1);
                if (ple_host_inflight[b]) {
                    if (cudaEventSynchronize(m.ple_copied[b]) != cudaSuccess) {
                        err = std::string("prefill (layer-major): waiting for PLE staging buffer failed: ") +
                              cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                    ple_host_inflight[b] = false;
                }
                std::memcpy(m.ple_emb_host[b], lm_ple_raw[ple_super_buf].data() + (size_t) sb.t0 * lm_ple_row_stride,
                            sub_bytes);
                if ((ple_super_side && cudaStreamWaitEvent(m.ple_copy, m.ple_raw_free[dev_b], 0) != cudaSuccess) ||
                    cudaMemcpyAsync(m.ple_raw_dev[dev_b], m.ple_emb_host[b], sub_bytes, cudaMemcpyHostToDevice, ple_up) !=
                        cudaSuccess ||
                    cudaEventRecord(m.ple_copied[b], ple_up) != cudaSuccess) {
                    err = std::string("prefill (layer-major): the PLE rows' upload failed: ") +
                          cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                ple_host_inflight[b] = true;
                return true;
            };
            int64_t ple_issued_up_to = 0;
            if (l == 1 && lm_ple_super_on && nc > 0) {
                const auto tp = Clock::now();
                if (ple_async) {
                    if (!wait_ple_sub(ple_super_buf, 0, err)) return false;
                } else {
                    lm_ple_state[ple_super_buf].reset();
                    ple_gather_super_run(sci, ple_super_buf, /*notify_streaming=*/false);
                    if (lm_ple_state[ple_super_buf].failed.load(std::memory_order_acquire)) {
                        err = lm_ple_state[ple_super_buf].err;
                        return false;
                    }
                }
                if (ple_super_side) {
                    if (!issue_ple_sub(0)) return false;
                    ple_issued_up_to = 1;
                    if (ple_2buf_direct && nc > 1 &&
                        (!ple_async || lm_ple_state[ple_super_buf].ready_subs.load(std::memory_order_acquire) > 1)) {
                        if (!issue_ple_sub(1)) return false;
                        ple_issued_up_to = 2;
                    }
                }
                stats_.ms_ple += ms_since(tp);
            }
            int64_t qsa_index = 0, gdn_index = 0;
            for (int64_t i = 0; i < std::min(l, L); ++i) (core::is_qsa_layer(g, i) ? qsa_index : gdn_index) += 1;
            const int64_t qsa_index0 = qsa_index, gdn_index0 = gdn_index;
            for (int64_t c = 0; c < nc; ++c) {
                if (should_stop && should_stop()) { err = "cancelled"; return false; }
                core::progress_beat();
                const LmSub& sub = subs[(size_t) c];
                const Seg& sgm = segs[(size_t) sub.seg];
                const int64_t* const tokens = sgm.tokens;
                ssp = ss_of((size_t) sub.seg);
                core::progress_at("reading the prompt (layer-major): layer", l, sgm.pos0 + sub.c0);
                qsa_index = qsa_index0;
                gdn_index = gdn_index0;
                const int64_t c0 = sub.c0;                 // in this prompt's tokens
                const int64_t T = sub.T, p0 = sgm.pos0 + c0;
                const int64_t t0 = sub.t0;                 // in the super-chunk
                const int64_t gi = flat_base[sci] + c;     // in the whole run
                m.R = lb.r_dev ? lb.R + t0 * D : r_buf(c);
                if (!lb.r_dev) {
                    if (l > 0) {
                        if (c + 1 < nc) issue_up(c + 1);
                        cudaStreamWaitEvent(cs, lb.ev_in[c & 1], 0);
                    } else {
                        cudaStreamWaitEvent(cs, lb.ev_out[c & 1], 0);   // its last download (sub-chunk c - 2) is done
                    }
                }
                m.mixed = lb.mixed != nullptr ? (lb.mixed + t0 * N) : mixed_chunk;
                m.mixed_h = lb.mixed_h != nullptr ? (lb.mixed_h + t0 * N) : mixed_h_chunk;
                m.inj = lb.inj + t0 * HC;
                float* const inj_ffn = m.inj;
                float* const inj_attn = m.inj_next;
                float* const acc = lb.acc + t0 * N;
                bool normed = false;
                bool inj_ready = false;
#if !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
                // F03 / A11: L2/IC-tiled strip HC prefill state for layer-major sub-chunk.
                const int64_t hc_strip_tok = pf_hc_strip_tokens();
                bool defer_hc_write = false;
                const float* defer_hc_bo = nullptr;
                const float* defer_hc_inj = nullptr;
                auto hc_strip_weights_ok = [&](const core::WeightRef* wn_, const core::WeightRef* wd_,
                                               const core::WeightRef* wu_, const core::WeightRef* wi_) -> bool {
                    if (!wn_ || !wd_ || !wu_ || !wi_ || !wn_->data) return false;
                    if (!((N == 2048 && LR == 256) || (N == 2560 && LR == 320))) return false;
                    if (wd_->q8_scale != nullptr || wu_->q8_scale != nullptr || wi_->q8_scale != nullptr) return false;
                    if (wd_->ne0 != D || wd_->ne1 != LR || wu_->ne0 != LR || wu_->ne1 != D || wi_->ne0 != D || wi_->ne1 != HC)
                        return false;
                    const bool wd_q8 = (!wd_->data && wd_->hc_q8 != nullptr);
                    const bool wu_q8 = (!wu_->data && wu_->hc_q8 != nullptr);
                    return (wd_q8 || (wd_->kind == core::WeightKind::Bf16InF32 && wd_->data != nullptr)) &&
                           (wu_q8 || (wu_->kind == core::WeightKind::Bf16InF32 && wu_->data != nullptr)) &&
                           (wi_->kind == core::WeightKind::Bf16InF32 && wi_->data != nullptr);
                };
                auto hc_strip_half_ok = [&](int64_t layer_idx, int half_idx) -> bool {
                    if (hc_strip_tok <= 0 || gr_unfused() || !hc_upmix()) return false;
                    if (T < (std::max)(pf_switch_min_t(), hc_upmix_min_t())) return false;
                    if (m.xn16_lo || m.lo16_lo || m.mixed_bf_lo || m.f16_io) return false;
                    const core::LayerView lv(*m.wt, layer_idx);
                    const char* pr = half_idx == 0 ? "hc_attn_" : "hc_ffn_";
                    const core::WeightRef* wn_ = lv.get((std::string(pr) + "norm.weight").c_str());
                    const core::WeightRef* wd_ = lv.get((std::string(pr) + "down.weight").c_str());
                    const core::WeightRef* wu_ = lv.get((std::string(pr) + "up.weight").c_str());
                    const core::WeightRef* wi_ = lv.get((std::string(pr) + "inject.weight").c_str());
                    return hc_strip_weights_ok(wn_, wd_, wu_, wi_);
                };
#endif
                if (l == 0) {
                    // ---- embeddings, broadcast to the four streams (run_impl's C-4 batched gather, else per token)
                    pt.mark(kPfStart, cs);
                    bool batched = m.tok_dev != nullptr;
                    const core::NativeEmbed* nemb = core::native_embed();
                    const core::WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
                    if (batched && nemb == nullptr &&
                        (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
                         (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
                        batched = false;
                    for (int64_t t = 0; batched && t < T; ++t) {
                        const int64_t tok = tokens[c0 + t];
                        if (tok < 0 || (wemb && tok >= wemb->ne1)) batched = false;
                        else m.tok_host[(size_t) t] = (int32_t) tok;
                    }
                    if (batched) {
                        if (!m.tok_up.upload(m.tok_dev, m.tok_host.data(), (size_t) T, cs)) {
                            err = "prefill: the token id upload failed";
                            return false;
                        }
                        if (nemb) {
                            nemb->gather_dev(m.tok_dev, T, m.emb, cs);
                        } else {
                            const auto* codes = (const uint8_t*) wemb->data;
                            const auto* scales = (const float*) (codes + wemb->codes_bytes);
                            const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                                   : nullptr;
                            slender::kernels::embedding_gather_dev(codes, scales, offsets, m.tok_dev, (int) T, wemb->ne0,
                                                                  wemb->code_bits, wemb->code_bias, wemb->group_elems,
                                                                  (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                                  (uint64_t) (wemb->ne0 / wemb->group_elems), m.emb, cs);
                        }
                    }
                    for (int64_t t = 0; !batched && t < T; ++t)
                        if (!core::embed_row(*m.wt, g, tokens[c0 + t], m.emb + t * N, cs, err)) return false;
#if defined(SLENDER_HAVE_LORA)
                    if (lora_ && lora_->token_embd() && m.tok_dev != nullptr) {
                        if (!batched) {
                            for (int64_t t = 0; t < T; ++t) m.tok_host[(size_t) t] = (int32_t) tokens[c0 + t];
                            if (!m.tok_up.upload(m.tok_dev, m.tok_host.data(), (size_t) T, cs)) {
                                err = "prefill (layer-major): the LoRA token id upload failed";
                                return false;
                            }
                        }
                        slender::kernels::lora_embd_add_f32(m.tok_dev, *lora_->token_embd(), m.emb, (int) T, cs);
                    }
#endif
                    gr_broadcast(m.emb, m.R, T, cs);
                    if (has_device_images()) {
                        for (const DeviceImageSpan& sp : dev_img_spans_) {
                            if (sp.count <= 0) continue;
                            const int64_t lo = (std::max)(sp.pos_start, p0);
                            const int64_t hi = (std::min)(sp.pos_start + sp.count, p0 + T);
                            if (lo < hi) {
                                const float* src = d_img_embd_ + (sp.img_offset + (lo - sp.pos_start)) * N;
                                overlay_img_emb(m.R, src, lo - p0, hi - lo, N, HC, cs);
                            }
                        }
                    }
                    if (ple_on && !lm_ple_super_on && ple_async && !ple_next.valid())
                        ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, gi, b = ple_buf] {
                            prepare_ple_thread();
                            return ple_gather(gi, b, ple_next_err, false);
                        });
                    {
                        std::array<int32_t, 2>& pvv = prevs[(size_t) sub.seg];
                        for (int64_t t = 0; t < T; ++t) { pvv[0] = pvv[1]; pvv[1] = (int32_t) tokens[c0 + t]; }
                    }
                } else if (l > LB) {   // (a later stage's first layer: the stage before wrote layer LB - 1)
                    // the previous layer's experts: the hyper-connection write of its FFN half, fused with layer l's
                    // hc_attn_norm when nothing sits between them (matching run_impl's F-2 fusion)
                    const bool can_fuse_attn_norm = l < LE && !gr_unfused() && !(l == 1 && ple_on) &&
                                                    !slender::kernels::cvec().covers(l - 1);
                    const core::WeightRef* wn_a = nullptr;
                    if (can_fuse_attn_norm) {
                        wn_a = need(core::LayerView(*m.wt, l), "hc_attn_norm.weight", err);
                        if (!wn_a) return false;
                    }
                    pt.mark(kPfHcWrite, cs);
                    if (wn_a) {
                        bool wrote_inj = false;
#if !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
                        {
                            bool tap_blocks_defer = false;
#if defined(SLENDER_HAVE_DFLASH2)
                            tap_blocks_defer = (tap_on && sub.seg == 0 && !tap_block_ && tap_slot[(size_t) (l - 1)] >= 0);
#endif
                            if (!tap_blocks_defer && hc_strip_half_ok(l, 0)) {
                                defer_hc_write = true;
                                defer_hc_bo = acc;
                                defer_hc_inj = inj_ffn;
                                wrote_inj = true;
                            }
                        }
                        if (!wrote_inj && !m.xn16_lo && !m.f16_io && pf_fuse_inject_mode() > 0 && T >= 64 && inj_attn != nullptr) {
                            const core::WeightRef* win_a = need(core::LayerView(*m.wt, l), "hc_attn_inject.weight", err);
                            if (!win_a) return false;
                            if (win_a->kind == core::WeightKind::Bf16InF32 && win_a->data != nullptr &&
                                win_a->q8_scale == nullptr && win_a->ne0 == D && win_a->ne1 == HC) {
                                wrote_inj = gr_write_norm_rs_inject(m.R, acc, inj_ffn, HC, (const float*) wn_a->data,
                                                                    (const uint16_t*) win_a->data, EPS, m.grs, m.xn16,
                                                                    inj_attn, T, cs, m.xn16_lo, D, false);
                                if (wrote_inj) inj_ready = true;
                            }
                        }
#endif
                        if (!wrote_inj) {
                            gr_write_norm_rs(m.R, acc, inj_ffn, HC, (const float*) wn_a->data, EPS, m.grs, m.xn16, T, cs,
                                             m.xn16_lo);
                        }
                        normed = true;
                    } else {
                        gr_write(m.R, acc, inj_ffn, HC, T, cs);
                    }
                    if (slender::kernels::cvec().covers(l - 1))
                        slender::kernels::cvec_apply(m.R, l - 1, T, D, nullptr, 0, nullptr, 0, false, cs);
#if defined(SLENDER_HAVE_DFLASH2)
                    if (tap_on && sub.seg == 0 && !tap_block_ && tap_slot[(size_t) (l - 1)] >= 0) {   // layer l - 1 is complete: its tapped rows of this sub-chunk, mean of the streams
                        const int64_t lo = (std::min)(T, (std::max)((int64_t) 0, tap_s0 - t0));
                        if (lo < T)
                            slender::kernels::df2_tap_rows(m.R + lo * D,
                                                          tap_dev_ + (size_t) (t0 + lo - tap_s0) * lm_taps.size() * (size_t) N + (size_t) tap_slot[(size_t) (l - 1)] * (size_t) N,
                                                          (int64_t) lm_taps.size() * N, N, (int) HC, (int) (T - lo), cs);
                    }
#endif
                }
                if (l == LE && next_ != nullptr) {
                    // ---- a layer split: this sub-chunk's rows into the next stage's R_host (on the copy stream, as
                    // the per-layer download) once the next stage has finished the previous super-chunk
                    stats_.tokens += T;
                    ++stats_.chunks;
                    if (c == 0 && next_run_.valid() && !next_run_.get()) { err = next_err_; return false; }
                    cudaEventRecord(lb.ev_done[c & 1], cs);
                    cudaStreamWaitEvent(m.copy, lb.ev_done[c & 1], 0);
                    if (cudaMemcpyAsync(next_->impl_->lm.R_host + (size_t) t0 * D, m.R, (size_t) T * D * 4,
                                        cudaMemcpyDeviceToHost, m.copy) != cudaSuccess) {
                        err = "prefill (layer-major): the layer split's hand-off failed";
                        return false;
                    }
                    cudaEventRecord(lb.ev_out[c & 1], m.copy);
                    continue;
                }
                if (l == LE) {
                    // ---- the final rows of this sub-chunk: reported in order, as run_impl's chunks are
                    stats_.tokens += T;
                    ++stats_.chunks;
                    if (const char* dump = std::getenv("SLENDER_PREFILL_DUMP_R")) {   // debug: run_impl's dump format
                        cudaStreamSynchronize(cs);
                        if (std::FILE* f = std::fopen(dump, c0 == 0 ? "wb" : "ab")) {
                            std::vector<float> row((size_t) D);
                            static const int64_t dump_step = [] { const char* e = std::getenv("SLENDER_PREFILL_DUMP_R_STEP"); const int64_t v = e ? (int64_t) std::atoll(e) : (int64_t) 64; return v > 0 ? v : (int64_t) 64; }();
                            for (int64_t t = (dump_step - p0 % dump_step) % dump_step; t < T; t += dump_step) {
                                cudaMemcpy(row.data(), m.R + t * D, (size_t) D * 4, cudaMemcpyDeviceToHost);
                                const int64_t pos = p0 + t;
                                std::fwrite(&pos, sizeof pos, 1, f);
                                std::fwrite(row.data(), 4, row.size(), f);
                            }
                            std::fclose(f);
                        }
                    }
                    if (on_chunk || on_stage_chunk) {
                        if (cudaStreamSynchronize(cs) != cudaSuccess) {
                            err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
                            return false;
                        }
                        if (kv_unstage_inflight) {
                            if (cudaStreamSynchronize(m.kv_copy) != cudaSuccess) {
                                err = std::string("prefill (layer-major): KV host unstage: ") + cudaGetErrorString(cudaGetLastError());
                                return false;
                            }
                            kv_unstage_inflight = false;
                        }
                        lm_mid_ = c != last_seg0 && last_seg0 >= 0;
                        if (sub.seg == 0) {   // (the reports are the first prompt's; the others only fill their sessions)
                            if (on_stage_chunk && !lm_mid_ && !on_stage_chunk(p0 + T, err)) return false;
                            if (on_chunk && !on_chunk(m.R, T, p0, err)) return false;
                        }
                    }
                    continue;
                }
                const core::LayerView v(*m.wt, l);
                bool ple_record_free_after_l1 = false;
                if (l == 1 && ple_on) {
                    if (lm_ple_super_on) {
                        pt.mark(kPfPle, cs);
                        const auto tp = Clock::now();
                        const int dev_b = m.ple_dev_slot((int) c);
                        const int ev_b = lm_ple_super_pinned ? dev_b : (int) (c & 1);
                        if (!ple_super_side) {
                            if (!wait_ple_sub(ple_super_buf, c, err)) return false;
                            if (!issue_ple_sub(c)) return false;
                        } else {
                            if (c >= ple_issued_up_to) {
                                if (!wait_ple_sub(ple_super_buf, c, err)) return false;
                                if (!issue_ple_sub(c)) return false;
                                ple_issued_up_to = c + 1;
                            }
                            if (cudaStreamWaitEvent(cs, m.ple_copied[ev_b], 0) != cudaSuccess) {
                                err = std::string("prefill (layer-major): the PLE rows' upload wait failed: ") +
                                      cudaGetErrorString(cudaGetLastError());
                                return false;
                            }
                        }
                        if (lm_ple_kind == 3) {
                            slender::kernels::ple_q5_0_dequant(m.ple_raw_dev[dev_b], T * slender::kernels::PLE_N_HEADS, m.ple_emb,
                                                              cs, m.ss->ple.table->head_dim());
                        } else if (lm_ple_kind == 2) {
                            slender::kernels::ple_q8_0_dequant(m.ple_raw_dev[dev_b], T * slender::kernels::PLE_N_HEADS, m.ple_emb,
                                                              cs, m.ss->ple.table->head_dim());
                        } else {
                            slender::kernels::ple_iq4nl_dequant(m.ple_raw_dev[dev_b], T * slender::kernels::PLE_N_HEADS, m.ple_emb,
                                                               cs, m.ss->ple.table->head_dim());
                        }
                        if (ple_super_side) {
                            if (cudaEventRecord(m.ple_raw_free[dev_b], cs) != cudaSuccess) {
                                err = std::string("prefill (layer-major): the PLE rows' release event failed: ") +
                                      cudaGetErrorString(cudaGetLastError());
                                return false;
                            }
                            const int64_t max_issue = (std::min)(nc, c + (ple_2buf_direct ? 3 : 2));
                            while (ple_issued_up_to < max_issue &&
                                   (!ple_async ||
                                    lm_ple_state[ple_super_buf].ready_subs.load(std::memory_order_acquire) > ple_issued_up_to)) {
                                if (!issue_ple_sub(ple_issued_up_to)) return false;
                                ++ple_issued_up_to;
                            }
                        }
                        stats_.ms_ple += ms_since(tp);
                    } else if (!ple_land(gi, T, ple_record_free_after_l1)) {
                        return false;
                    }
                }
                // ---- the PLE block at layer 1 (run_impl's, batched or token by token)
                if (l == 1 && ple_on && ple_batch) {
                    pt.mark(kPfPle, cs);
                    const auto tp = Clock::now();
                    slender::kernels::PleWeights pw = m.ss->ple.w;
                    pw.n_embd = (int) N;
                    const int64_t HD = D;
                    const uint64_t per_token = (uint64_t) (3 * HD + N + 4) * 4 + (uint64_t) N * (bf16x2(m.f16_io) ? 4 : 2) + 4096;
                    const int64_t SB = std::min<int64_t>(T, (int64_t) (m.region_bytes / per_token));
                    for (int64_t s0 = 0; s0 < T; s0 += SB) {
                        const int64_t nb = std::min(SB, T - s0);
                        uint8_t* q = m.region;
                        auto carve_f = [&](size_t nn) { float* p = (float*) q; q += (nn * 4 + 255) & ~(size_t) 255; return p; };
                        float* key = carve_f((size_t) nb * HD);
                        float* qn = carve_f((size_t) nb * HD);
                        float* gated = carve_f((size_t) nb * HD);
                        float* val = carve_f((size_t) nb * N);
                        float* gate = carve_f((size_t) nb * 4);
                        uint16_t* e16 = (uint16_t*) carve_f((size_t) nb * N / 2);
                        uint16_t* e16_lo = bf16x2(m.f16_io) ? (uint16_t*) carve_f((size_t) nb * N / 2) : nullptr;
                        const float* emb = m.ple_emb + s0 * N;
                        if (pw.key_bf16 != nullptr) {
                            to_bf16(emb, e16, nb * N, cs, e16_lo);
                            m.gemm.bf16(e16, pw.key_bf16, key, nb, HD, N);
                            if (e16_lo) m.gemm.bf16(e16_lo, pw.key_bf16, key, nb, HD, N, 0, 1.0f);
                        } else {
                            to_f16(emb, e16, nb * N, cs);
                            m.gemm.invalidate_act_cache();
                            m.gemm.native(e16, pw.key_native_type, pw.key_native_data, key, nb, HD, N);
                            to_bf16(emb, e16, nb * N, cs, e16_lo);
                        }
                        m.gemm.bf16(e16, pw.value_bf16, val, nb, N, N);
                        if (e16_lo) m.gemm.bf16(e16_lo, pw.value_bf16, val, nb, N, N, 0, 1.0f);
                        try {
                            slender::kernels::native_ple_postops_batch(key, m.R + s0 * D, val, ssp->ple_hist, pw, qn, gated,
                                                                      gate, (int) nb, cs);
                        } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                    }
                    stats_.ms_ple += ms_since(tp);
                } else if (l == 1 && ple_on) {
                    pt.mark(kPfPle, cs);
                    const auto tp = Clock::now();
                    for (int64_t t = 0; t < T; ++t) {
                        slender::kernels::PleOut po;
                        po.normalized = m.ple_norm;
                        po.result = m.R + t * D;
                        try {
                            slender::kernels::ple_block(m.ple_emb + t * N, m.R + t * D, ssp->ple_hist, m.ss->ple.w, po,
                                                       m.ss->ple.scratch, cs, (int) N);
                        } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                        slender::kernels::ple_history_advance(ssp->ple_hist, m.ple_norm, cs, (int) N);
                    }
                    stats_.ms_ple += ms_since(tp);
                }
                if (ple_record_free_after_l1 && cudaEventRecord(m.ple_raw_free[0], cs) != cudaSuccess) {
                    err = std::string("prefill (layer-major): the PLE rows' release event failed: ") +
                          cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                if (core::is_qsa_layer(g, l)) {   // the QSA step records of this sub-chunk's positions
                    for (int64_t t = 0; t < T; ++t)
                        slender::kernels::qsa_step_fill(m.steps_host.data() + t * slender::kernels::kStepCount, p0 + t, s);
                    // the host table is rewritten by the next QSA sub-chunk: its upload has read it by then (#1996: from a
                    // pinned slot)
                    if (m.up_ring.h2d(m.steps_dev, m.steps_host.data(), (size_t) T * slender::kernels::kStepCount * 4, cs) !=
                        cudaSuccess) {
                        err = "prefill: the QSA step records' upload failed";
                        return false;
                    }
                }
                for (int half = 0; half < 2; ++half) {
                    // ---- the hyper-connection read of this half (run_impl's)
                    const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
                    const std::string sn = std::string(pre) + "norm.weight", sd = std::string(pre) + "down.weight",
                                      su = std::string(pre) + "up.weight", si = std::string(pre) + "inject.weight";
                    const core::WeightRef *wn = need(v, sn.c_str(), err), *wd = need(v, sd.c_str(), err),
                                          *wu = need(v, su.c_str(), err), *wi = need(v, si.c_str(), err);
                    if (!wn || !wd || !wu || !wi) return false;
                    // SLENDER_HC_Q8 without a bf16 copy (0.2.2's run_impl): on CUDA sm_80+ run hc_down / hc_up directly
                    // via q8tc::gemm_q8_0; SLENDER_HC_Q8_TC=0 or ineligible K falls back to hc_bf16_view + bf16_proj.
                    const bool wd_is_q8 = (!wd->data && wd->hc_q8 != nullptr);
                    const bool wu_is_q8 = (!wu->data && wu->hc_q8 != nullptr);
                    core::WeightRef wd_q8, wu_q8;
                    // the stream is not optional: under SLENDER_HC_REQ8 bf16_proj expands the int8 codes into one static
                    // scratch per call site, on the stream it is given.  Omitted, the GEMMs below read it out of order.
                    pt.mark(kPfHc, cs);
                    float* const cur_inj = (half == 0 && inj_attn != nullptr) ? inj_attn : inj_ffn;
                    bool need_mixed_f32_lm = (half == 1);
#if defined(SLENDER_HAVE_DFLASH2)
                    if (half == 0 && tap_on && sub.seg == 0 && tap_block_ && tap_slot[(size_t) l] >= 0)
                        need_mixed_f32_lm = true;
#endif
                    float* const mixed_out_lm = need_mixed_f32_lm ? m.mixed : nullptr;
                    bool hc_stripped = false;
#if !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
                    if (hc_strip_tok > 0 && !gr_unfused() && hc_upmix() &&
                        T >= (std::max)(pf_switch_min_t(), hc_upmix_min_t()) &&
                        !m.xn16_lo && !m.lo16_lo && !m.mixed_bf_lo && !m.f16_io &&
                        (!normed || defer_hc_write) &&
                        hc_strip_weights_ok(wn, wd, wu, wi)) {
                        const float* wn_p = (const float*) wn->data;
                        const uint16_t* wi_p = (const uint16_t*) wi->data;
                        const int64_t split_floats = T * D;
                        bool ok_s = true;
                        for (int64_t s0 = 0; s0 < T; s0 += hc_strip_tok) {
                            const int64_t nr = (std::min)(hc_strip_tok, T - s0);
                            const bool pdl_prev = (s0 > 0);
                            float* R_s = m.R + s0 * D;
                            const float* bo_s = defer_hc_write ? (defer_hc_bo + s0 * N) : nullptr;
                            const float* ip_s = defer_hc_write ? (defer_hc_inj + s0 * HC) : nullptr;
                            float* inj_s = cur_inj + s0 * HC;
                            float* mx_s = mixed_out_lm ? (mixed_out_lm + s0 * N) : nullptr;
                            uint16_t* mbf_s = m.mixed_bf ? (m.mixed_bf + s0 * N) : nullptr;
                            uint16_t* mh_s = m.mixed_h ? (m.mixed_h + s0 * N) : nullptr;
                            if (!gr_strip_prep_inject(R_s, bo_s, ip_s, HC, wn_p, wi_p, EPS, m.grs, m.xn16, inj_s, nr, cs, pdl_prev)) {
                                ok_s = false; break;
                            }
                            const bool dn_ok = wd_is_q8
                                ? gr_down_silu_q8_0(m.xn16, wd->hc_q8, m.lo16, m.gated, split_floats, nr, cs, true)
                                : gr_down_silu(m.xn16, (const uint16_t*) wd->data, m.lo16, m.gated, split_floats, nr, cs, true);
                            if (!dn_ok) { ok_s = false; break; }
                            const bool up_ok = wu_is_q8
                                ? gr_upmix_q8_0(m.lo16, wu->hc_q8, R_s, m.grs, wn_p, mx_s, mbf_s, mh_s, nr, cs, true)
                                : gr_upmix(m.lo16, (const uint16_t*) wu->data, R_s, m.grs, wn_p, mx_s, mbf_s, mh_s, nr, cs, true);
                            if (!up_ok) { ok_s = false; break; }
                        }
                        if (ok_s) {
                            defer_hc_write = false;
                            defer_hc_bo = nullptr;
                            defer_hc_inj = nullptr;
                            normed = false;
                            inj_ready = false;
                            hc_stripped = true;
                        } else if (defer_hc_write) {
                            gr_write(m.R, defer_hc_bo, defer_hc_inj, HC, T, cs);
                            defer_hc_write = false;
                            defer_hc_bo = nullptr;
                            defer_hc_inj = nullptr;
                        }
                    } else if (defer_hc_write) {
                        gr_write(m.R, defer_hc_bo, defer_hc_inj, HC, T, cs);
                        defer_hc_write = false;
                        defer_hc_bo = nullptr;
                        defer_hc_inj = nullptr;
                    }
#endif
                    if (!hc_stripped) {
                    if (gr_unfused()) gr_norm(m.R, (const float*) wn->data, EPS, m.xn, m.xn16, T, cs, m.xn16_lo);
                    else if (!normed) gr_norm_rs(m.R, (const float*) wn->data, EPS, m.grs, m.xn16, T, cs, m.xn16_lo);
                    normed = false;
                    m.gemm.invalidate_act_cache();
                    pt.mark(kPfHcDown, cs);
                    bool hcd = false;
                    bool hdown_q8 = false;
                    if (wd_is_q8 && hc_q8_tc_on() && !m.xn16_lo && wd->q8_scale == nullptr) {
                        const int64_t wd_n = wd->ne1 > 0 ? wd->ne1 : 1;
                        const int64_t wi_n = wi->ne1 > 0 ? wi->ne1 : 1;
                        if (!inj_ready && wi->kind == core::WeightKind::Bf16InF32 && wi->data != nullptr &&
                            wi->q8_scale == nullptr && wi->ne0 == wd->ne0 && wi_n == HC) {
                            hdown_q8 = m.gemm.bf16_q8_0_with_inject(m.xn16, wd->hc_q8, m.lo, (const uint16_t*) wi->data,
                                                                    cur_inj, T, wd_n, wi_n, wd->ne0, 0, 0, 0);
                            if (hdown_q8) hcd = true;
                        }
                        if (!hdown_q8) {
                            hdown_q8 = m.gemm.bf16_q8_0(m.xn16, wd->hc_q8, m.lo, T, wd_n, wd->ne0, 0, 0);
                        }
                    }
                    bool hdown_silu_lm = false;
#if (defined(__HIPCC__) || defined(SLENDER_USE_HIP)) && !defined(SLENDER_HIP_GFX906)
                    if (!hdown_q8 && !m.xn16_lo && !m.lo16_lo && !m.f16_io &&
                        wd->q8_scale == nullptr && wd->ne0 == D && wd->ne1 == LR) {
                        const int64_t split_floats = T * D;
                        if (wd_is_q8 && hc_q8_tc_on()) {
                            hdown_silu_lm = gr_down_silu_q8_0(m.xn16, wd->hc_q8, m.lo16, m.gated, split_floats, T, cs);
                        } else if (!wd_is_q8 && wd->kind == core::WeightKind::Bf16InF32 && wd->data != nullptr && hc_upmix()) {
                            hdown_silu_lm = gr_down_silu(m.xn16, (const uint16_t*) wd->data, m.lo16, m.gated, split_floats, T, cs);
                        }
                        if (hdown_silu_lm) hdown_q8 = true;
                    }
#endif
                    if (!hdown_q8 && wd_is_q8) {
                        wd_q8 = *wd;
                        wd_q8.data = core::NativeDense::hc_bf16_view(*wd, cs, 0, 0);
                        if (!wd_q8.data) { err = "prefill: the Q8_0 hyper-connection projections could not be dequantized"; return false; }
                        wd = &wd_q8;
                    }
                    if (!hcd && !hdown_q8 && !bf16_proj(m.gemm, wd, m.xn16, m.lo, T, sd, err, 0, m.xn16_lo, 0, cs)) return false;
                    if (!hdown_silu_lm) gr_silu(m.lo, m.lo16, T, cs, m.lo16_lo);
                    m.gemm.invalidate_act_cache();
                    pt.mark(kPfHcUp, cs);
                    bool upmixed = false;
                    bool hup_q8 = false;
                    const bool want_upmix = wu->q8_scale == nullptr && hc_upmix() &&
                                            T >= (std::max)(pf_switch_min_t(), hc_upmix_min_t()) && !gr_unfused() &&
                                            !m.lo16_lo && !m.mixed_bf_lo && wu->kind == core::WeightKind::Bf16InF32 &&
                                            wu->ne0 == LR && wu->ne1 == D;
                    if (wu_is_q8 && want_upmix) {
                        upmixed = gr_upmix_q8_0(m.lo16, wu->hc_q8, m.R, m.grs, (const float*) wn->data,
                                                mixed_out_lm, m.mixed_bf, m.mixed_h, T, cs);
                    }
                    if (!upmixed && wu_is_q8 && hc_q8_tc_on() && !want_upmix && !m.lo16_lo && wu->q8_scale == nullptr) {
                        hup_q8 = m.gemm.bf16_q8_0(m.lo16, wu->hc_q8, m.gated, T, wu->ne1 > 0 ? wu->ne1 : 1, wu->ne0, 0, 0);
                    }
                    if (!upmixed && !hup_q8 && wu_is_q8) {
                        wu_q8 = *wu;
                        wu_q8.data = core::NativeDense::hc_bf16_view(*wu, cs, 1, 0);
                        if (!wu_q8.data) { err = "prefill: the Q8_0 hyper-connection projections could not be dequantized"; return false; }
                        wu = &wu_q8;
                    }
                    if (!upmixed && !hup_q8 && want_upmix && wu->data) {
                        upmixed = gr_upmix(m.lo16, (const uint16_t*) wu->data, m.R, m.grs, (const float*) wn->data,
                                           mixed_out_lm, m.mixed_bf, m.mixed_h, T, cs);
                    }
                    if (!hup_q8 && !upmixed && !bf16_proj(m.gemm, wu, m.lo16, m.gated, T, su, err, 0, m.lo16_lo, 0, cs)) return false;
                    pt.mark(kPfHcInj, cs);
                    if (!hcd && !inj_ready && !bf16_proj(m.gemm, wi, m.xn16, cur_inj, T, si, err, 0, m.xn16_lo, 0, cs)) return false;
                    inj_ready = false;
                    pt.mark(kPfHcMix, cs);
                    if (upmixed) {
                    } else if (gr_unfused()) gr_mix(m.xn, m.gated, mixed_out_lm, m.mixed_bf, T, cs, m.mixed_h, m.mixed_bf_lo);
                    else gr_mix_r(m.R, m.grs, (const float*) wn->data, m.gated, mixed_out_lm, m.mixed_bf, T, cs, m.mixed_h,
                                  m.mixed_bf_lo);
                    }   // !hc_stripped
#if defined(SLENDER_HAVE_DFLASH2)
                    if (half == 0 && tap_on && sub.seg == 0 && tap_block_ && tap_slot[(size_t) l] >= 0) {   // DFlash2 block-input tap: m.mixed before attention
                        const int64_t lo = (std::min)(T, (std::max)((int64_t) 0, tap_s0 - t0));
                        if (lo < T)
                            slender::kernels::df2_tap_rows(m.mixed + (size_t) lo * N,
                                                          tap_dev_ + (size_t) (t0 + lo - tap_s0) * lm_taps.size() * (size_t) N + (size_t) tap_slot[(size_t) l] * (size_t) N,
                                                          (int64_t) lm_taps.size() * N, N, 1, (int) (T - lo), cs);
                    }
#endif
                    m.gemm.invalidate_act_cache();
                    if (wd_q8.data) core::NativeDense::hc_bf16_release(cs, 0, 0);
                    if (wu_q8.data) core::NativeDense::hc_bf16_release(cs, 1, 0);
                    if (half == 0 && !core::is_qsa_layer(g, l)) {
                        // ======================= GDN (run_impl's) =======================
                        const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                              *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                              *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                              *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                              *wsa = need(v, "ssm_a", err);
                        if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                        pt.mark(kPfGdn, cs);
                        float* state = reinterpret_cast<float*>(ssp->gdn_layer_state_ptr(g, gdn_index - ssp->gdn_ord0));
                        float* conv = ssp->gdn_layer_conv_ptr(g, gdn_index - ssp->gdn_ord0);
                        const bool gdn_bf16 = ssp->gdn_state_is_bf16();
                        {
                            const core::WeightRef* ws[2] = {wqkv, wg};
                            float* ys[2] = {m.qkv, m.z};
                            if (!native_proj_multi(m.gemm, ws, ys, 2, m.mixed_h, T, err)) return false;
                        }
                        if (!bf16_proj_pair(m.gemm, wa, wb, m.mixed_bf, m.ab, m.ab + HV, T, v.name("ssm_alpha.weight"),
                                            v.name("ssm_beta.weight"), err, 2 * HV, m.mixed_bf_lo))
                            return false;
                        pt.mark(kPfGdnConv, cs);
                        gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, cs);
                        bool fused_gdn = false;
                        bool try_fp32_wy_fused = false;
#if !defined(SLENDER_GPU_METAL)
                        try_fp32_wy_fused = gdn_conv_recurrence_fused_will_run(T, 0, gdn_bf16);
#endif
                        if (!try_fp32_wy_fused) {
#if defined(SLENDER_USE_HIP)
                            fused_gdn = gdn_conv_recurrence_fused(conv, m.qkv, (const float*) wc->data, m.hbuf, state, m.gate, m.beta, m.z,
                                                                  (const float*) wnm->data, EPS, EPS, m.y, m.y_h, T, cs, 0);
#endif
                            if (!fused_gdn) gdn_conv(conv, m.qkv, (const float*) wc->data, m.hbuf, T, EPS, cs);
                        }
                        pt.mark(kPfGdnRec, cs);
#if !defined(SLENDER_GPU_METAL)
                        if (try_fp32_wy_fused) {
                            fused_gdn = gdn_conv_recurrence_fused_ex(conv, m.qkv, (const float*) wc->data, m.hbuf, state, m.gate, m.beta, m.z,
                                                                     (const float*) wnm->data, EPS, EPS, m.y, m.y_h, T, cs, 0, gdn_bf16);
                            if (!fused_gdn) gdn_conv(conv, m.qkv, (const float*) wc->data, m.hbuf, T, EPS, cs);
                        }
#endif
                        if (!fused_gdn)
                            gdn_recurrence(state, m.hbuf, m.gate, m.beta, m.z, (const float*) wnm->data, EPS, m.y, m.y_h, T, cs, 0, gdn_bf16);
                        pt.mark(kPfGdnOut, cs);
                        m.gemm.invalidate_act_cache();
                        if (!native_proj(m.gemm, wo, m.y_h, m.bo, T, v.name("ssm_out.weight"), err)) return false;
                        ++gdn_index;
                    } else if (half == 0) {
                        // ======================= QSA (run_impl's, without its debug dumps) =======================
                        const core::QsaState& st = ssp->qsa_states[qsa_index];
                        const core::WeightRef *wq = need(v, "attn_q.weight", err), *wk = need(v, "attn_k.weight", err),
                                              *wv = need(v, "attn_v.weight", err), *wo = need(v, "attn_output.weight", err),
                                              *wik = need(v, "indexer.k_proj.weight", err),
                                              *wiq = need(v, "indexer.q_proj.weight", err),
                                              *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                              *wiqn = need(v, "indexer.q_norm.weight", err),
                                              *wikn = need(v, "indexer.k_norm.weight", err);
                        if (!wq || !wk || !wv || !wo || !wik || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                        pt.mark(kPfQsa, cs);
                        {
                            const core::WeightRef* ws[3] = {wk, wv, wq};
                            float* ys[3] = {m.Kc, m.Vc, m.Qf};
                            if (!native_proj_multi(m.gemm, ws, ys, 3, m.mixed_h, T, err)) return false;
                        }
                        if (!bf16_proj(m.gemm, wik, m.mixed_bf, m.idx_raw, T, v.name("indexer.k_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
                        if (!bf16_proj(m.gemm, wiq, m.mixed_bf, m.q_idx, T, v.name("indexer.q_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
                        const bool pf_qsa_fused = qsa_fuse_nr() && pf_qsa_fuse_nr();
                        if (pf_qsa_fused) {
                            qsa_norm_rope_prefill(m.Qf, m.q, (const float*) wqn->data, NH,
                                                  m.Kc, (const float*) wkn->data, 2, 256,
                                                  m.q_idx, (const float*) wiqn->data, 4, 128,
                                                  64, T, EPS, p0, slender::kernels::rope_scaling(), cs);
                        } else if (qsa_fuse_nr()) {
                            rms_rope_rows(m.Kc, 512, 256, m.Kc, 512, (const float*) wkn->data, T, 2, 256, EPS, p0, slender::kernels::rope_scaling(), cs);
                        } else {
                            rms_rows(m.Kc, (const float*) wkn->data, T * 2, 256, 256, EPS, cs);
                            rope(m.Kc, T, 2, 256, 512, p0, slender::kernels::rope_scaling(), cs);
                        }
                        const bool staged = st.kv_mode == 1 && m.stage.present();
                        const bool sparse_cont = staged && st.host.present() &&
                                                 kv_sparse_cont_eligible(sgm.pos0, p0, T, s, core::qsa_kv_format(st), kv_prefetch);
                        if (st.kv_mode == 3 && st.shared_kv_pool != nullptr && st.shared_kv_slot >= 0) {
                            if (!st.shared_kv_pool->reserve_tokens(st.shared_kv_slot, p0 + T, cs)) {
                                err = "prefill: SharedKvPool::reserve_tokens failed (out of pooled KV blocks)";
                                return false;
                            }
                        }
                        if (staged) {
                            if (kv_unstage_inflight) {
                                if (cudaStreamWaitEvent(cs, m.kv_unstage_done, 0) != cudaSuccess) {
                                    err = "prefill (layer-major): waiting for KV host unstage";
                                    return false;
                                }
                                kv_unstage_inflight = false;
                            }
                            // Only stage [0, p0) from host RAM when entering a new QSA layer (or segment / discontinuous p0):
                            // consecutive sub-chunks of the SAME layer & segment already have [0, p0) in m.stage!
                            const bool stage_hit = (staged_ss == ssp && staged_qsa == qsa_index && staged_cells == p0);
                            if (sparse_cont && !stage_hit) {
                                if (kv_pend_qsa >= 0) {
                                    if (cudaStreamWaitEvent(cs, m.kv_ready, 0) != cudaSuccess) {
                                        err = "prefill (layer-major): draining prior KV prefetch";
                                        return false;
                                    }
                                    kv_pend_qsa = -1;
                                    kv_pend_ss = nullptr;
                                    kv_pend_cells = -1;
                                }
                                if (staged_sparse_ss != ssp || staged_sparse_qsa != qsa_index) {
                                    staged_sparse_ss = ssp;
                                    staged_sparse_qsa = qsa_index;
                                    staged_sparse_bmp.clear();
                                }
                                if ((p0 % s.page_size) != 0) {
                                    const int64_t b_split = p0 / s.page_size;
                                    const bool have_split = (b_split < (int64_t) staged_sparse_bmp.size()) &&
                                                            staged_sparse_bmp[(size_t) b_split] != 0;
                                    if (!have_split) {
                                        pt.mark(kPfKvStage, cs);
                                        if (!kv_stage_single_block(m.stage, st.host, core::qsa_kv_format(st),
                                                                   b_split, s, cs, err))
                                            return false;
                                        pt.mark(kPfQsa, cs);
                                    }
                                }
                            } else if (!stage_hit) {
                                pt.mark(kPfKvStage, cs);
                                if (kv_pend_qsa == qsa_index && kv_pend_ss == ssp && kv_pend_cells == p0) {
                                    if (cudaStreamWaitEvent(cs, m.kv_ready, 0) != cudaSuccess) {
                                        err = "prefill (layer-major): waiting for KV prefetch";
                                        return false;
                                    }
                                    kv_pend_qsa = -1;
                                    kv_pend_ss = nullptr;
                                    kv_pend_cells = -1;
                                } else {
                                    if (kv_pend_qsa >= 0) {
                                        if (cudaStreamWaitEvent(cs, m.kv_ready, 0) != cudaSuccess) {
                                            err = "prefill (layer-major): draining prior KV prefetch";
                                            return false;
                                        }
                                        kv_pend_qsa = -1;
                                        kv_pend_ss = nullptr;
                                        kv_pend_cells = -1;
                                    }
                                    if (p0 > 0) {
                                        slender::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), st.host,
                                                                            core::qsa_kv_format(st),
                                                                            (p0 + s.page_size - 1) / s.page_size, s, cs);
                                    }
                                }
                                pt.mark(kPfQsa, cs);
                            }
                        }
                        const bool host_by_dma = staged && kv_host_dma_enabled() && m.stage.present();
                        const slender::kernels::KvHostPools* host_w = host_by_dma ? nullptr : &st.host;
                        if (st.kv_hybrid) {
                            // streamed: each half writes its part of the host copy and of the staging pool
                            slender::kernels::fwht256_inplace_cuda(m.Vc, T * 2, cs);
                            const slender::kernels::KvHostPools hk = slender::kernels::kv_hybrid_k_half(st.host),
                                                               hv = slender::kernels::kv_hybrid_v_half(st.host),
                                                               sk = slender::kernels::kv_hybrid_k_half(m.stage),
                                                               sv = slender::kernels::kv_hybrid_v_half(m.stage);
                            const bool mirror = st.host.present();
                            kv_append(m.Kc, m.Kc, T, p0, st.page_table, s.page_size, nullptr, nullptr,
                                      st.k_q, st.k_q, st.k_scale, st.k_scale, cs, mirror ? &hk : nullptr,
                                      staged ? &sk : nullptr);
                            slender::kernels::kv_append_q4(st.v_q4, st.v_q4, st.page_table, p0, T, m.Vc, m.Vc, s, cs,
                                                          mirror ? &hv : nullptr, staged ? &sv : nullptr);
                        } else {
                            if (st.kv_rot) {
                                slender::kernels::fwht256_inplace_cuda(m.Kc, T * 2, cs);
                                slender::kernels::fwht256_inplace_cuda(m.Vc, T * 2, cs);
                            }
                            if (st.kv_nvfp4)
                                slender::kernels::kv_append_nvfp4(st.k_nvfp4, st.v_nvfp4, st.page_table, p0, T, m.Kc,
                                                                 m.Vc, s, cs, host_w, staged ? &m.stage : nullptr);
                            else if (st.kv_q4)
                                slender::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, p0, T, m.Kc, m.Vc, s, cs,
                                                              host_w, staged ? &m.stage : nullptr);
                            else
                                kv_append(m.Kc, m.Vc, T, p0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                                          st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, cs,
                                          host_w, staged ? &m.stage : nullptr);
                            if (host_by_dma) {
                                const int64_t ub0 = p0 / s.page_size;
                                const int64_t ub1 = (p0 + T + s.page_size - 1) / s.page_size;
                                if (kv_unstage_async && kv_unstage_async_enabled(Sn)) {
                                    if (cudaEventRecord(m.kv_unstage_start, cs) != cudaSuccess ||
                                        cudaStreamWaitEvent(m.kv_copy, m.kv_unstage_start, 0) != cudaSuccess) {
                                        err = "prefill (layer-major): starting KV host unstage";
                                        return false;
                                    }
                                    slender::kernels::kv_unstage_to_host(pools_of(m.stage, m.ident_table), st.host,
                                                                        core::qsa_kv_format(st), ub0, ub1, s, m.kv_copy);
                                    if (cudaPeekAtLastError() != cudaSuccess ||
                                        cudaEventRecord(m.kv_unstage_done, m.kv_copy) != cudaSuccess) {
                                        err = "prefill (layer-major): completing KV host unstage";
                                        return false;
                                    }
                                    wddm_flush_stream(m.kv_copy);
                                    kv_unstage_inflight = true;
                                } else {
                                    slender::kernels::kv_unstage_to_host(pools_of(m.stage, m.ident_table), st.host,
                                                                        core::qsa_kv_format(st), ub0, ub1, s, cs);
                                }
                            }
                        }
                        const bool lm_sparse_needed = sparse_cont && !(staged_ss == ssp && staged_qsa == qsa_index && staged_cells == p0);
                        if (staged) {
                            if (lm_sparse_needed) {
                                const int64_t ub0 = p0 / s.page_size;
                                const int64_t ub1 = (p0 + T + s.page_size - 1) / s.page_size;
                                if ((int64_t) staged_sparse_bmp.size() < ub1) staged_sparse_bmp.resize((size_t) ub1, 0);
                                std::fill(staged_sparse_bmp.begin() + ub0, staged_sparse_bmp.begin() + ub1, uint8_t{1});
                                staged_ss = nullptr;
                                staged_qsa = -1;
                                staged_cells = -1;
                            } else {
                                staged_ss = ssp;
                                staged_qsa = qsa_index;
                                staged_cells = p0 + T;
                                staged_sparse_ss = nullptr;
                                staged_sparse_qsa = -1;
                            }
                        }
                        if (!pf_qsa_fused) {
                            if (qsa_fuse_nr()) {
                                rms_rope_rows(m.Qf, NH * 512, 512, m.q, QDIM, (const float*) wqn->data, T, NH, 256, EPS, p0, slender::kernels::rope_scaling(), cs);
                            } else {
                                split_q(m.Qf, m.q, T, cs);
                                rms_rows(m.q, (const float*) wqn->data, T * NH, 256, 256, EPS, cs);
                                rope(m.q, T, NH, 256, QDIM, p0, slender::kernels::rope_scaling(), cs);
                            }
                        }
                        if (st.kv_rot) slender::kernels::fwht256_inplace_cuda(m.q, T * NH, cs);
                        if (!pf_qsa_fused) {
                            if (qsa_fuse_nr()) {
                                rms_rope_rows(m.q_idx, 512, 128, m.q_idx, 512, (const float*) wiqn->data, T, 4, 128, EPS, p0, slender::kernels::rope_scaling(), cs);
                            } else {
                                rms_rows(m.q_idx, (const float*) wiqn->data, T * 4, 128, 128, EPS, cs);
                                rope(m.q_idx, T, 4, 128, 512, p0, slender::kernels::rope_scaling(), cs);
                            }
                        }
                        const slender::kernels::QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos, st.idx_fp16,
                                                                st.idx_wht_q8, st.idx_wht_meta};
                        pt.mark(kPfQsaIdx, cs);
                        try {
                            static const bool per_token = std::getenv("SLENDER_INDEXER_PER_TOKEN") != nullptr;
                            if (!per_token) {
                                slender::kernels::native_qsa_indexer_append_batch(m.idx_raw, T, p0, 0, (const float*) wikn->data,
                                                                                 EPS, ib, s, st.max_cells,
                                                                                 slender::kernels::rope_scaling(), cs);
                            }
                            for (int64_t t = 0; per_token && t < T; ++t) {
                                const int32_t* step_t = m.steps_dev + t * slender::kernels::kStepCount;
                                slender::kernels::native_qsa_indexer_append(m.idx_raw + t * 128, step_t + slender::kernels::kStepPos, 0,
                                                                           (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                                           slender::kernels::rope_scaling(), cs);
                            }
                        } catch (const std::exception& e) { err = std::string("prefill indexer: ") + e.what(); return false; }
                        pt.mark(kPfQsaSel, cs);
                        {
                            const int64_t chunk_last_blk =
                                (int64_t) m.steps_host[(size_t) ((T - 1) * slender::kernels::kStepCount +
                                                                 slender::kernels::kStepNBid)];
                            const int64_t n_blks = chunk_last_blk + 1;
                            const uint64_t attn_bytes = (uint64_t) T * (uint64_t) (std::min)(QDIM, ZV) * 4ull;
                            static const bool old_sel = std::getenv("SLENDER_SELECT_OLD") != nullptr;
                            bool sub_any_sparse = !qsa_dense_fast_on();
                            for (int64_t ti = 0; !sub_any_sparse && ti < T; ++ti) {
                                const size_t base = (size_t) ti * slender::kernels::kStepCount;
                                if (m.steps_host[base + slender::kernels::kStepNKv] > m.steps_host[base + slender::kernels::kStepWidth])
                                    sub_any_sparse = true;
                            }
                            const int64_t p1_batch =
                                (sub_any_sparse && !old_sel && slender::kernels::qsa_select_1pass_on() &&
                                 n_blks >= slender::kernels::qsa_two_pass_min_blocks())
                                    ? slender::kernels::qsa_select_1pass_batch_size(T, n_blks, attn_bytes)
                                    : 0;
                            bool p1_done = false;
                            if (p1_batch > 0) {
                                const uint64_t key_bytes = slender::kernels::qsa_select_1pass_key_bytes(n_blks);
                                const uint64_t batch_bytes = attn_bytes - key_bytes;
                                void* const key_scratch = m.attn;
                                void* const batch_scratch = reinterpret_cast<uint8_t*>(m.attn) + key_bytes;
                                if (slender::kernels::qsa_select_1pass_pack_keys(st.idx_pooled, n_blks, key_scratch,
                                                                                key_bytes, cs, st.idx_fp16)) {
                                    p1_done = true;
                                    for (int64_t q0 = 0; q0 < T; q0 += p1_batch) {
                                        const int64_t nb = (std::min)(p1_batch, T - q0);
                                        const int32_t* steps0 = m.steps_dev + q0 * slender::kernels::kStepCount;
                                        const int64_t active =
                                            (int64_t) m.steps_host[(size_t) ((q0 + nb - 1) * slender::kernels::kStepCount +
                                                                             slender::kernels::kStepNBid)] + 1;
                                        bool all_dense = qsa_dense_fast_on();
                                        for (int64_t ti = q0; all_dense && ti < q0 + nb; ++ti) {
                                            const size_t base = (size_t) ti * slender::kernels::kStepCount;
                                            if (m.steps_host[base + slender::kernels::kStepNKv] > m.steps_host[base + slender::kernels::kStepWidth])
                                                all_dense = false;
                                        }
                                        if (all_dense) {
                                            slender::kernels::qsa_block_topk(m.sel_scores, steps0, nb, n_blks, m.cap, s,
                                                                            m.sel_ids + q0 * m.cap, cs, active);
                                        } else if (!slender::kernels::qsa_select_1pass(
                                                       st.idx_pooled, st.idx_dead, m.q_idx + q0 * 512, steps0, nb, n_blks,
                                                       m.cap, s, m.sel_ids + q0 * m.cap, key_scratch, key_bytes,
                                                       batch_scratch, batch_bytes, cs, active, st.idx_fp16)) {
                                            p1_done = false;
                                            break;
                                        }
                                    }
                                }
                            }
                            if (!p1_done) {
                            const bool fp16_unpack_ok = !st.idx_fp16 || (st.idx_pooled != nullptr && s.idx_dim == 128 &&
                                                                         n_blks > 0 && (((uintptr_t) st.idx_pooled & 15u) == 0));
                            const uint64_t pool_f32_bytes =
                                (st.idx_fp16 && fp16_unpack_ok)
                                    ? (((uint64_t) n_blks * (uint64_t) s.idx_dim * 4ull + 255ull) & ~255ull)
                                    : 0ull;
                            const uint64_t tp_bytes = attn_bytes > pool_f32_bytes ? (attn_bytes - pool_f32_bytes) : 0ull;
                            const bool want_tp = fp16_unpack_ok && tp_bytes > 0 && slender::kernels::qsa_two_pass_on() &&
                                                 n_blks >= slender::kernels::qsa_two_pass_min_blocks();
                            const auto sw = slender::kernels::qsa_select_window(
                                T, m.sel_batch, m.max_blocks, chunk_last_blk, want_tp ? tp_bytes : 0);
                            const bool tp_fits = sub_any_sparse && !old_sel && want_tp &&
                                                 tp_bytes >= slender::kernels::qsa_two_pass_scratch_bytes(sw.batch, sw.stride);
                            const float* pooled_tp = st.idx_pooled;
                            if (tp_fits && st.idx_fp16) {
                                f16_to_f32_wide(m.attn, reinterpret_cast<const uint16_t*>(st.idx_pooled),
                                                n_blks * s.idx_dim, cs);
                                pooled_tp = m.attn;
                            }
                            void* const tp_scratch = reinterpret_cast<uint8_t*>(m.attn) + pool_f32_bytes;
                            const bool tp_ready =
                                tp_fits &&
                                slender::kernels::qsa_two_pass_keys(pooled_tp, n_blks, sw.batch, sw.stride,
                                                                   tp_scratch, tp_bytes, cs);
                            for (int64_t q0 = 0; q0 < T; q0 += sw.batch) {
                                const int64_t nb = (std::min)(sw.batch, T - q0);
                                const int32_t* steps0 = m.steps_dev + q0 * slender::kernels::kStepCount;
                                const int64_t active = (int64_t) m.steps_host[(size_t) ((q0 + nb - 1) * slender::kernels::kStepCount +
                                                                                        slender::kernels::kStepNBid)] + 1;
                                bool all_dense = qsa_dense_fast_on();
                                for (int64_t ti = q0; all_dense && ti < q0 + nb; ++ti) {
                                    const size_t base = (size_t) ti * slender::kernels::kStepCount;
                                    if (m.steps_host[base + slender::kernels::kStepNKv] > m.steps_host[base + slender::kernels::kStepWidth])
                                        all_dense = false;
                                }
                                if (!all_dense) {
                                    const bool tp_ok =
                                        !old_sel && tp_ready &&
                                        slender::kernels::qsa_block_scores_two_pass(
                                            pooled_tp, st.idx_dead, m.q_idx + q0 * 512, steps0, nb, sw.batch,
                                            sw.stride, s, m.sel_scores, tp_scratch, tp_bytes, cs, active);
                                    if (!tp_ok && (old_sel || !slender::kernels::qsa_block_scores_tc(
                                                                  st.idx_pooled, st.idx_dead, m.q_idx + q0 * 512,
                                                                  steps0, nb, sw.stride, s, m.sel_scores,
                                                                  cs, active, st.idx_fp16)))
                                        slender::kernels::qsa_block_scores(st.idx_pooled, st.idx_dead, m.q_idx + q0 * 512, steps0, nb,
                                                                          sw.stride, s, m.sel_scores, cs, active, st.idx_fp16);
                                }
                                slender::kernels::qsa_block_topk(m.sel_scores, steps0, nb, sw.stride, m.cap, s,
                                                                m.sel_ids + q0 * m.cap, cs, active);
                            }
                            }
                        }
                        if (lm_sparse_needed) {
                            pt.mark(kPfKvStage, cs);
                            if (!kv_stage_sparse_union(m, st.host, core::qsa_kv_format(st), p0, T, s, cs,
                                                       &staged_sparse_bmp, skv_stats, err))
                                return false;
                            pt.mark(kPfQsa, cs);
                        }
                        const slender::kernels::QsaAttnPools pools =
                            staged ? pools_of(m.stage, m.ident_table)
                                   : (st.kv_mode == 1 ? pools_of(st.host, m.ident_table) : core::qsa_attn_pools(st));
                        pt.mark(kPfQsaAttn, cs);
                        static const bool old_attn = std::getenv("SLENDER_PROMPT_ATTN_OLD") != nullptr;
                        const bool gated = !old_attn && !st.kv_rot && !st.kv_hybrid && qsa_fuse_gate() &&
                                           slender::kernels::qsa_prompt_attn_batch_gated(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s,
                                                                                        m.Qf, m.attn_h, ZV, T, cs);
                        if (!gated && (old_attn || !slender::kernels::qsa_prompt_attn_batch(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s,
                                                                                            m.attn, T, cs)))
                            for (int64_t q0 = 0; q0 < T; q0 += m.attn_batch) {
                                const int64_t nb = std::min(m.attn_batch, T - q0);
                                slender::kernels::qsa_decode_attn_batch(m.q + q0 * ZV, pools, m.sel_ids + q0 * m.cap,
                                                                       m.steps_dev + q0 * slender::kernels::kStepCount, m.cap,
                                                                       s, m.attn_scratch, m.attn + q0 * ZV, nb, cs);
                            }
                        if (st.kv_rot || st.kv_hybrid) slender::kernels::fwht256_inplace_cuda(m.attn, T * NH, cs);
                        pt.mark(kPfQsa, cs);
                        if (!gated) gate_attn(m.attn, m.Qf, m.attn_h, T, cs);
                        m.gemm.invalidate_act_cache();
                        if (!native_proj(m.gemm, wo, m.attn_h, m.bo, T, v.name("attn_output.weight"), err)) return false;
                        ++qsa_index;
                    } else {
                        // ======================= the FFN half: router + shared expert now, the experts later =========
                        const core::WeightRef *wr = need(v, "ffn_gate_inp.weight", err),
                                              *wgi = need(v, "ffn_gate_inp_shexp.weight", err),
                                              *wsg = need(v, "ffn_gate_shexp.weight", err),
                                              *wsu = need(v, "ffn_up_shexp.weight", err),
                                              *wsd = need(v, "ffn_down_shexp.weight", err);
                        if (!wr || !wgi || !wsg || !wsu || !wsd) return false;
                        pt.mark(kPfRouter, cs);
                        if (!bf16_proj(m.gemm, wr, m.mixed_bf, m.logits, T, v.name("ffn_gate_inp.weight"), err, 0, m.mixed_bf_lo)) return false;
                        route(m.logits, lb.ids + t0 * K, lb.w + t0 * K, T, m.g->n_expert, cs);
                        route_dump_tap(l, p0, T, N, m.g->n_expert, K, m.mixed, m.logits, lb.ids + t0 * K, lb.w + t0 * K, cs);   // test build only
                        if (c == nc - 1) {
#if !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
                            if (gpu_route) {
                                const int64_t rows_all = Sn * K;
                                const LmGpuTabPtrs gt = lm_gpu_tab_ptrs(rows_all);
                                if (gt.total_ints > (int64_t) lb.tab_n) {
                                    err = "prefill (layer-major): the tables overflow";
                                    return false;
                                }
                                lm_route_hist_scan(lb.ids, rows_all, (int32_t) NE, gt.block_hist, gt.cnt, cs);
                                cudaMemcpyAsync(lb.cnt_host, gt.cnt, (size_t) (NE + 1) * sizeof(int32_t),
                                                cudaMemcpyDeviceToHost, cs);
                                if (ev_ids != nullptr) {
                                    cudaEventRecord(ev_ids, cs);
                                    wddm_flush_stream(cs);
                                }
                                lm_route_scatter_sort(lb.ids, lb.w, gt.block_hist, Sn, (int32_t) K, (int32_t) NE,
                                                      gt.row_tok, gt.slot_sorted, gt.w_sorted, cs);
                                if (lb.direct_scatter) {
                                    fused::scatter_row_weights(gt.slot_sorted, gt.w_sorted, gt.row_w, rows_all, cs);
                                }
                                ids_copied = true;
                            } else
#endif
                            if (ev_ids != nullptr) {
                                const int64_t rows_all = Sn * K;
                                cudaMemcpyAsync(lb.idsw_host, lb.ids, (size_t) rows_all * 4, cudaMemcpyDeviceToHost, cs);
                                cudaMemcpyAsync(lb.idsw_host + rows_all, lb.w, (size_t) rows_all * 4, cudaMemcpyDeviceToHost, cs);
                                cudaEventRecord(ev_ids, cs);
                                wddm_flush_stream(cs);
                                ids_copied = true;
                            }
                        }
                        {
                            const core::WeightRef* sh_ws[2] = {wsg, wsu};
                            float* sh_ys[2] = {m.sgate, m.sup};
                            if (!native_proj_multi(m.gemm, sh_ws, sh_ys, 2, m.mixed_h, T, err)) return false;
                        }
                        swiglu_pair(m.sgate, m.sup, m.sh_h, T, cs);
                        m.gemm.invalidate_act_cache();
                        if (!native_proj(m.gemm, wsd, m.sh_h, m.shared, T, v.name("ffn_down_shexp.weight"), err)) return false;
                        if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
                        bool sg_done = false;
#if !defined(__HIPCC__) && !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
                        if (pf_sg_dot() && !m.mixed_bf_lo && !m.f16_io && wgi->data && wgi->ne0 == N && wgi->ne1 <= 1)
                            sg_done = bf16_dot_rows(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, cs);
#endif
                        if (!sg_done) {
                            m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
                            if (m.mixed_bf_lo) m.gemm.bf16(m.mixed_bf_lo, (const uint16_t*) wgi->data, m.sg, T, 1, N, 0, 1.0f);
                        }
                        moe_shared_init(m.shared, m.sg, acc, T, cs);
                        if (lb.mixed == nullptr && lb.xa != nullptr) {
                            bool sub_lora_gu = false;
#if defined(SLENDER_HAVE_LORA)
                            sub_lora_gu = (lora_ != nullptr && lora_->layer((int) l) != nullptr && lora_->layer((int) l)->has_moe_gu());
#endif
                            const bool sub_imma2 = layer_use_imma2(lay, l, (int) N, (int) FF, sub_lora_gu);
                            pt.mark(kPfGather, cs);
                            fused_nat_quantize_act(sub_imma2, m.mixed, T, N,
                                                   static_cast<uint8_t*>(lb.xa) + (size_t) t0 * fused_nat_act_bytes_for(sub_imma2, 1, N), cs);
                        }
                        break;   // the FFN half's write waits for the experts (the next layer, or the final pass)
                    }
                    // ---- the attention half's write, fused with the FFN half's norm (run_impl's F-2)
                    const core::WeightRef* wnn = nullptr;
                    if (!gr_unfused()) {
                        wnn = need(v, "hc_ffn_norm.weight", err);
                        if (!wnn) return false;
                    }
                    pt.mark(kPfHcWrite, cs);
                    if (wnn) {
                        bool wrote_inj = false;
#if !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
                        if (hc_strip_half_ok(l, 1)) {
                            defer_hc_write = true;
                            defer_hc_bo = m.bo;
                            defer_hc_inj = cur_inj;
                            wrote_inj = true;
                        }
                        if (!wrote_inj && !m.xn16_lo && !m.f16_io && pf_fuse_inject_mode() > 0 && T >= 64 && inj_attn != nullptr) {
                            const core::WeightRef* win_f = need(v, "hc_ffn_inject.weight", err);
                            if (!win_f) return false;
                            if (win_f->kind == core::WeightKind::Bf16InF32 && win_f->data != nullptr &&
                                win_f->q8_scale == nullptr && win_f->ne0 == D && win_f->ne1 == HC) {
                                wrote_inj = gr_write_norm_rs_inject(m.R, m.bo, cur_inj, HC, (const float*) wnn->data,
                                                                    (const uint16_t*) win_f->data, EPS, m.grs, m.xn16,
                                                                    inj_ffn, T, cs, m.xn16_lo, D, false);
                                if (wrote_inj) inj_ready = true;
                            }
                        }
#endif
                        if (!wrote_inj) {
                            gr_write_norm_rs(m.R, m.bo, cur_inj, HC, (const float*) wnn->data, EPS, m.grs, m.xn16, T, cs,
                                             m.xn16_lo);
                        }
                        normed = true;
                    } else {
                        gr_write(m.R, m.bo, cur_inj, HC, T, cs);
                    }
                }
                if (!lb.r_dev) {   // down on the copy stream once this sub-chunk's work is done
                    cudaEventRecord(lb.ev_done[c & 1], cs);
                    cudaStreamWaitEvent(m.copy, lb.ev_done[c & 1], 0);
                    if (cudaMemcpyAsync(lb.R_host + (size_t) t0 * D, m.R, (size_t) T * D * 4, cudaMemcpyDeviceToHost,
                                        m.copy) != cudaSuccess) {
                        err = "prefill (layer-major): the residual rows' download failed";
                        return false;
                    }
                    cudaEventRecord(lb.ev_out[c & 1], m.copy);
                }
            }
            if (l == 1 && lm_ple_super_on && ple_async && nc > 0 && sci + 1 < supers.size()) {
                if (lm_ple_state[ple_super_buf].fut.valid()) lm_ple_state[ple_super_buf].fut.wait();
                launch_ple_super(sci + 1, ple_super_buf ^ 1);
            }
            ms_attn += ms_since(ta);
            if (l == LE) break;
            if (core::is_qsa_layer(g, l) && !lm_kv_prefetch_after(l + 1, qsa_index0 + 1, first_ss, first_seg_pos0, first_p0, first_T)) return false;
            const bool sub_quantized = (lb.mixed == nullptr && lb.xa != nullptr);
            const bool already_q = sub_quantized || (ids_copied && lm_layer_fused(l, Sn));
            if (!sub_quantized && already_q) {
                bool q_lora_gu = false;
#if defined(SLENDER_HAVE_LORA)
                q_lora_gu = (lora_ != nullptr && lora_->layer((int) l) != nullptr && lora_->layer((int) l)->has_moe_gu());
#endif
                const bool q_imma2 = layer_use_imma2(lay, l, (int) N, (int) FF, q_lora_gu);
                pt.mark(kPfGather, cs);
                fused_nat_quantize_act(q_imma2, lb.mixed, Sn, N, lb.xa, cs);
            }
            if (!lm_experts(l, Sn, ids_copied, already_q, lm_use_issuer ? &lm_iss_ctx : nullptr)) return false;
        }
        if (lm_use_issuer) {
            if (lm_issuer.joinable()) {
                lm_a_stop.store(true, std::memory_order_release);
                lm_issuer.join();
            }
            stats_.ms_experts_host += lm_iss_ms;
            stats_.experts_streamed += lm_iss_streamed;
            stats_.experts_dma += lm_iss_dma;
            lm_streamed += lm_iss_streamed;
            lm_bytes += lm_iss_bytes;
            if (sc_stager_done.st) {
                sc_stager_done.st->finish();
                sc_stager_done.st = nullptr;
            }
        }
#if defined(SLENDER_HAVE_DFLASH2)
        if (tap_on && tap_super_rows > 0) {   // every layer of the super-chunk is done: its tapped rows, in position order (DF-08)
            if (cudaStreamSynchronize(cs) != cudaSuccess) { err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError()); return false; }
            if (!on_taps(tap_dev_, tap_super_rows, super_pos + tap_s0, err)) return false;
        }
#endif
        if (next_ != nullptr) {   // the super-chunk's rows are in the next stage's R_host: it reads them on a thread
            if (cudaStreamSynchronize(cs) != cudaSuccess || cudaStreamSynchronize(m.copy) != cudaSuccess ||
                (kv_unstage_inflight && cudaStreamSynchronize(m.kv_copy) != cudaSuccess)) {
                err = std::string("prefill (layer-major): the layer split's hand-off: ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
            kv_unstage_inflight = false;
            if (on_stage_chunk && last_seg0 >= 0 &&
                !on_stage_chunk(segs[0].pos0 + subs[(size_t) last_seg0].c0 + subs[(size_t) last_seg0].T, err))
                return false;
            next_err_.clear();
            next_run_ = std::async(std::launch::async, [this, segs_c = std::make_shared<std::vector<Seg>>(segs), depth,
                                                        sp_super = std::make_shared<std::vector<LmSub>>(supers[sci])] {
                prepare_helper_thread();
                return next_->lm_run(*segs_c, depth + 1, sp_super.get(), next_err_);
            });
        }
    }
    lm_mid_ = false;
    for (size_t i = 0; i < segs.size(); ++i) {
        ss_of(i)->ple_prev[0] = prevs[i][0];
        ss_of(i)->ple_prev[1] = prevs[i][1];
    }
    for (int b = 0; b < 2; ++b) lm_ple_state[b].reset();
    if (ple_next.valid()) ple_next.wait();
    if (cudaStreamSynchronize(cs) != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (m.ple_copy != nullptr) {
        if (const cudaError_t cst = cudaStreamSynchronize(m.ple_copy); cst != cudaSuccess) {
            err = std::string("prefill (layer-major): PLE copy stream: ") + cudaGetErrorString(cst);
            return false;
        }
    }
    if (const cudaError_t cst = cudaStreamSynchronize(m.copy); cst != cudaSuccess) {
        err = std::string("prefill: expert copy stream: ") + cudaGetErrorString(cst);
        return false;
    }
    if (m.kv_copy != nullptr && (kv_prefetch || kv_unstage_async)) {
        if (const cudaError_t cst = cudaStreamSynchronize(m.kv_copy); cst != cudaSuccess) {
            err = std::string("prefill (layer-major): KV copy stream: ") + cudaGetErrorString(cst);
            return false;
        }
        if (kv_prefetch && kv_prefetches > 0)
            std::fprintf(stderr, "slender KV prefetch (layer-major): %lld layer prefixes, single existing staging pool\n",
                         (long long) kv_prefetches);
    }
    if (skv_stats.layers > 0 && skv_stats.full_bytes > 0) {
        const double pct = 100.0 * (double) skv_stats.staged_bytes / (double) skv_stats.full_bytes;
        const double red = skv_stats.staged_bytes > 0 ? (double) skv_stats.full_bytes / (double) skv_stats.staged_bytes : 0.0;
        std::fprintf(stderr,
                     "slenderengine prefill (layer-major): sparse-union continuation KV: staged %lld / %lld blocks (%.1f%%, %.1f / %.1f MiB, %.2fx less PCIe)\n",
                     (long long) skv_stats.staged_blocks, (long long) skv_stats.full_blocks, pct,
                     (double) skv_stats.staged_bytes / (1024.0 * 1024.0),
                     (double) skv_stats.full_bytes / (1024.0 * 1024.0), red);
    }
    stats_.ms_total += ms_since(t_start);
    char lm_grp_desc[96];
    if (lm_groups_wmma > 0)
        std::snprintf(lm_grp_desc, sizeof lm_grp_desc, "%lld fused, %lld WMMA, %lld FP16",
                      (long long) lm_groups_fused, (long long) lm_groups_wmma, (long long) lm_groups_f16);
    else
        std::snprintf(lm_grp_desc, sizeof lm_grp_desc, "%lld fused, %lld FP16",
                      (long long) lm_groups_fused, (long long) lm_groups_f16);
    std::fprintf(stderr, "slenderengine prefill: layer-major (layers %lld..%lld): %lld tokens in %lld super-chunk(s) of up to %lld (sub %lld, R in %s, %lld MiB VRAM free before%s%s), "
                         "%lld expert blobs streamed (%.1f MB), %lld resident, %lld expert groups (%s); %.0f ms (host: "
                         "enqueueing the attention halves %.0f, the experts %.0f: waiting for the attention halves "
                         "%.0f, the routing tables %.0f)\n",
                 (long long) LB, (long long) LE, (long long) n, (long long) lm_supers, (long long) S, (long long) tsub,
                 lb.r_dev ? "VRAM" : "pinned RAM", (long long) lb.free_mib,
                 lb.direct_scatter ? ", direct-scatter" : "",
                 lb.p3_bytes > 0 ? (", pool3 " + std::to_string(lb.p3_bytes >> 20) + " MiB/" +
                                    std::to_string(lb.p3_evicted.size()) + " slots").c_str() : "",
                 (long long) lm_streamed, (double) lm_bytes / 1e6, (long long) lm_resident, (long long) lm_groups,
                 lm_grp_desc, ms_since(t_start), ms_attn, ms_experts, ms_wait_a, ms_host_tables);
    if (lm_cpu_experts > 0)
        std::fprintf(stderr, "slenderengine prefill: layer-major CPU share: %lld experts (%lld rows) on the CPU, %.0f ms waited for it\n",
                     (long long) lm_cpu_experts, (long long) lm_cpu_rows_n, ms_cpu_wait);
    if (pt.on) {
        pt.fold();
        double total = 0.0;
        for (double x : pt.ms) total += x;
        std::string line;
        char b[96];
        for (int i = 0; i < kPfCount; ++i) {
            if (pt.ms[i] <= 0.0) continue;
            std::snprintf(b, sizeof b, " %s %.0f (%.1f%%)", kPfNames[i], pt.ms[i], total > 0 ? 100.0 * pt.ms[i] / total : 0.0);
            line += b;
        }
        std::fprintf(stderr, "slender prefill timing (layer-major): %lld tokens, GPU timeline %.0f ms:%s\n",
                     (long long) n, total, line.c_str());
    }
    return true;
}

bool Prefill::drain_pipeline(std::string& err) {
    bool ok = true;

    if (next_run_.valid()) {
        if (!next_run_.get()) {
            err = next_err_;
            ok = false;
        }
    }

    if (next_ != nullptr) {
        std::string tail_err;
        if (!next_->drain_pipeline(tail_err)) {
            if (ok) err = tail_err;
            ok = false;
        }
    }

    if (impl_) {
        if (impl_->p2p_cs != nullptr && impl_->device >= 0) {
            const core::OnDevice on_src(impl_->device);
            (void) cudaStreamSynchronize(impl_->p2p_cs);
        }
        impl_->p2p_consumed_live[0] = false;
        impl_->p2p_consumed_live[1] = false;
        impl_->p2p_send_free_live = false;
    }

    return ok;
}

void Prefill::reset_prompt_counts_chain() {
    for (Prefill* p = this; p != nullptr; p = p->next_) {
        if (p->impl_ && p->impl_->g) {
            p->last_prompt_counts_.assign(
                (size_t) p->impl_->g->n_layers * (size_t) p->impl_->g->n_expert, 0u);
        } else {
            p->last_prompt_counts_.clear();
        }
    }
}

void Prefill::merge_prompt_counts_chain() {
    if (!impl_ || !impl_->g || last_prompt_counts_.empty()) return;
    const size_t ne = (size_t) impl_->g->n_expert;
    const int64_t nl = impl_->g->n_layers;
    for (const Prefill* p = next_; p != nullptr; p = p->next_) {
        if (p->last_prompt_counts_.size() != last_prompt_counts_.size()) continue;
        const int64_t lb = std::max<int64_t>(0, p->stage_lb_);
        const int64_t le = p->stage_le_ > 0 ? std::min<int64_t>(nl, p->stage_le_) : nl;
        for (int64_t l = lb; l < le; ++l) {
            const size_t off = (size_t) l * ne;
            for (size_t e = 0; e < ne; ++e)
                last_prompt_counts_[off + e] += p->last_prompt_counts_[off + e];
        }
    }
}

bool Prefill::reserve_uploads(int64_t T) {
    bool ok = true;
    if (impl_ != nullptr && T > 0) {
        Impl& m = *impl_;
        const core::OnDevice on_device(m.device);   // (the ring is the device's that is current at its first use)
        // a text chunk's largest pageable uploads through the ring: the routing tables (and their ids down, T x K
        // each); the PLE rows when they could not be pinned (T x N).  A picture's rows are not covered.
        size_t bytes = (size_t) (T * K) * sizeof(int32_t);
        if (!m.ple_pageable[0].empty() || !m.ple_pageable[1].empty())
            bytes = std::max(bytes, (size_t) (T * N) * sizeof(float));
        ok = m.up_ring.reserve(bytes);
    }
    if (next_ != nullptr) ok = next_->reserve_uploads(T) && ok;
    return ok;
}

bool Prefill::run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
#if defined(SLENDER_GPU_METAL)
    {
        const auto t0 = std::chrono::steady_clock::now();
        // DFlash2: the window writes the taps of the prompt rows at positions >= tap_first_ and hands them to on_taps after each chunk
        const bool taps = !tap_layers_.empty() && on_taps;
        if (taps && !slender::metal_engine::prompt_taps(tap_layers_, tap_first_, on_taps, err)) return false;
        const bool ok = slender::metal_engine::prompt_run(tokens, n, pos0, embd_rows, on_chunk, err);
        if (taps) {
            std::string off_err;
            slender::metal_engine::prompt_taps(tap_layers_, 0, {}, off_err);   // no callback after the prompt
        }
        stats_.tokens += n;
        stats_.chunks += 1;
        stats_.ms_total += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return ok;
    }
#endif
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906)
    constexpr bool lm_hip = true;
#else
    constexpr bool lm_hip = false;
#endif
    reset_prompt_counts_chain();
    if (pos0 + n > 0 && !core::qsa_kv_host_ensure(pos0 + n)) {
        err = "prefill: lazy host KV growth failed";
        return false;
    }
    // layer-major prefill: SLENDER_PREFILL_LAYER_MAJOR=1 / 0 win; unset, auto-enabled on single-card CUDA sm_80+ for
    // multi-chunk prompts (n > m.T) when residual rows fit in VRAM (r_dev=true, 0 B FP32 R_host PCIe traffic).
    int lm_cc = 0;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
    if (impl_) {
        int maj = 0, min = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, impl_->device) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, impl_->device) == cudaSuccess)
            lm_cc = slender::cc_major_of(maj) * 10 + slender::cc_minor_of(min);
        else
            (void) cudaGetLastError();
    }
#endif
    bool lm_try = hand_in_ == nullptr && impl_ &&
                  slender::prefill_layer_major_long_resolve(lm_env_text(), lm_hip, lm_cc, stage_count(), slender::qwen_defaults_026());
#if defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
    // Wave P1A: allow RDNA2/3/4 (checked inside lm_prepare) to enter auto layer-major when not explicitly disabled.
    if (!lm_try && hand_in_ == nullptr && impl_ && stage_count() == 1 && !slender::qwen_defaults_026()) {
        const char* env_lm = lm_env_text();
        const bool env_off = (env_lm != nullptr && env_lm[0] != '\0' && std::atoi(env_lm) == 0);
        const char* env_hip = std::getenv("SLENDER_LM_HIP");
        const bool hip_off = (env_hip != nullptr && env_hip[0] == '0');
        if (!env_off && !hip_off) lm_try = true;
    }
#endif
    if (lm_try) {
        const bool by_default = !lm_env_explicit();
        for (Prefill* p = this; p != nullptr; p = p->next_) p->lm_by_default_ = by_default;
        std::string why;
        if (lm_prepare_chain(n, why, pos0 + n) > 0) {
            if (by_default) {
                static bool noted = false;
                if (!noted) {
                    noted = true;
                    std::fprintf(stderr, "slenderengine prefill: layer-major prefill auto-enabled (each layer's experts read once per "
                                         "super-chunk of up to %lld tokens with R in VRAM; SLENDER_PREFILL_LAYER_MAJOR=0 or SLENDER_DEFAULTS=026 "
                                         "turns it off)\n", (long long) impl_->lm.S);
                }
            }
            bool ok = run_layer_major(tokens, n, pos0, err);
            std::string drain_err;   // a layer split: the later stages' last super-chunk
            if (!drain_pipeline(drain_err) && ok) {
                ok = false;
                err = drain_err;
            }
            merge_prompt_counts_chain();
            for (Prefill* p = this; p != nullptr; p = p->next_) p->lm_mid_ = false;
            lm_release_chain();
            return ok;
        }
        static std::string said;   // once per reason (a short prompt is the common one; not worth a line when nobody asked for the walk)
        if (why != said && !(by_default && (why == "a short prompt" || why == "all experts are resident"))) {
            said = why;
            std::fprintf(stderr, "slenderengine prefill: layer-major off for this prompt: %s\n", why.c_str());
        }
    }
    const bool body_ok = run_impl(tokens, n, pos0, err);
    if (impl_) impl_->gemm.layer_cache_release();   // SLENDER_PF_W16_LAYER_MIB (a chunk-major prompt)

    std::string drain_err;
    const bool drain_ok = drain_pipeline(drain_err);
    merge_prompt_counts_chain();

    if (!body_ok) return false;
    if (!drain_ok) {
        err = drain_err;
        return false;
    }
    // SLENDER_MMQ_DIRECT=1 with SLENDER_MMQ_DIRECT_LOG=1 (a check, not a default): each stage's totals so far - how many
    // resident experts its prompt MMQ read in their slots, of all its resident and streamed ones
    if (mmq::direct_mode() == 1) {
        static const bool log = [] { const char* v = std::getenv("SLENDER_MMQ_DIRECT_LOG"); return v && std::atoi(v) != 0; }();
        for (const Prefill* p = this; log && p != nullptr; p = p->next_)
            std::fprintf(stderr, "slenderengine prefill: layers %lld..%lld: %lld of %lld resident experts read in place, %lld "
                                 "streamed (SLENDER_MMQ_DIRECT, totals)\n", (long long) p->stage_lb_,
                         (long long) p->stage_le_, (long long) p->stats_.experts_direct,
                         (long long) p->stats_.experts_resident, (long long) p->stats_.experts_streamed);
    }
    return true;
}
bool bf16_proj_pair(Gemm& gm, const core::WeightRef* wa, const core::WeightRef* wb, const uint16_t* X, float* Ya,
                    float* Yb, int64_t T, const std::string& na, const std::string& nb, std::string& err,
                    int64_t ldy = 0, const uint16_t* X_lo = nullptr) {
    if (wa->kind == core::WeightKind::Bf16InF32 && wb->kind == core::WeightKind::Bf16InF32 && wa->data && wb->data &&
        wa->q8_scale == nullptr && wb->q8_scale == nullptr && wa->ne0 == wb->ne0) {
        const BF16MultiSeg segs[2] = {
            {(const uint16_t*) wa->data, Ya, wa->ne1 > 0 ? wa->ne1 : 1, ldy},
            {(const uint16_t*) wb->data, Yb, wb->ne1 > 0 ? wb->ne1 : 1, ldy},
        };
        const bool ct = g_cold.begin();
        gm.bf16_multi(X, segs, 2, T, wa->ne0, 0.0f);
        if (ct) g_cold.end("bf16_multi", na + "+" + nb, T, segs[0].N + segs[1].N, wa->ne0);
        if (X_lo) gm.bf16_multi(X_lo, segs, 2, T, wa->ne0, 1.0f);
#if defined(SLENDER_HAVE_LORA)
        if (g_pf_lora_h != nullptr) {
            if (wa->lora != nullptr)
                slender::kernels::lora_prefill_add_bf16(X, *wa->lora, Ya, (int) T, g_pf_lora_h, 0, (int) ldy,
                                                       gm.cublas_handle(), gm.stream());
            if (wb->lora != nullptr)
                slender::kernels::lora_prefill_add_bf16(X, *wb->lora, Yb, (int) T, g_pf_lora_h, 0, (int) ldy,
                                                       gm.cublas_handle(), gm.stream());
        }
#endif
        return true;
    }
    if (!bf16_proj(gm, wa, X, Ya, T, na, err, ldy, X_lo)) return false;
    if (!bf16_proj(gm, wb, X, Yb, T, nb, err, ldy, X_lo)) return false;
    return true;
}

}  // namespace slender::prefill

