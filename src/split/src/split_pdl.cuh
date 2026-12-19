// src/split/src/split_pdl.cuh - Programmatic Dependent Launch (PDL) & multi-GPU fast-path hooks for src/split.
//
// Mirrors include/slender/kernels/pdl.hpp cleanly for CUDA sm_90+ (RTX 5060 Ti sm_120, Hopper/Blackwell).
// On HIP, non-CUDA, or < sm_90 builds every device primitive compiles to a zero-cost no-op and every launch
// falls through to an ordinary `kernel<<<...>>>` launch.
//
// IMPORTANT LINKAGE NOTE:
// In unified `slenderengine` builds, NCARD-independent kernel partitions (FNX_KPART 1,2,3,4,6,7,8) live in
// `FNX_SHARED_NS` while `engine.cu`, `engine_common.cu`, and KPART 0/5 live in `FNX_NS` (`fnx_q4_2`, `fnx_q4_4`).
// All PDL scope/support helpers therefore live in the single un-namespaced `::fnx_pdl` namespace so every
// translation unit shares the exact same `thread_local` scope flag and per-device capability cache.
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <utility>
#include <vector>

#if defined(FNX_DF2) && FNX_DF2 && !defined(__HIPCC__) && (!defined(FNX_HIP) || !FNX_HIP)
#include "slender/kernels/pdl.hpp"
#endif

namespace fnx_pdl {

/// Active PDL capture scope on this thread (shared across FNX_NS and FNX_SHARED_NS).
inline bool& pdl_scope() {
    static thread_local bool on = false;
    return on;
}

/// FNX_PDL env mode:
///   -1 (unset): auto ON on sm_90+ CUDA (LaunchCompletion port upgrade enabled)
///    0: explicitly OFF (ordinary launches, zero programmatic edges)
///    1: explicitly ON with LaunchCompletion port upgrade (overlaps even non-triggering upstream kernels)
///    2: explicitly ON with PortProgrammatic only (no LaunchCompletion upgrade)
inline int pdl_env_mode() {
    static const int mode = [] {
        const char* v = std::getenv("FNX_PDL");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v);
    }();
    return mode;
}

/// Whether the current device supports PDL (CUDA 12.3+, sm_90+, not HIP, FNX_PDL != 0).
inline bool pdl_supported() {
#if defined(__HIPCC__) || (defined(FNX_HIP) && FNX_HIP) || !defined(CUDART_VERSION) || CUDART_VERSION < 12030
    return false;
#else
    if (pdl_env_mode() == 0) return false;
    static std::atomic<int> state[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return false;
    }
    int s = state[dev].load(std::memory_order_relaxed);
    if (s == 0) {
        int major = 0;
        const bool ok = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
                        (major >= 9);
        cudaGetLastError();
        s = ok ? 1 : 2;
        state[dev].store(s, std::memory_order_relaxed);
    }
    return s == 1;
#endif
}

/// RAII guard enabling PDL scope for both `fnx_pdl` and `slender::kernels` (e.g. `q8s_screen_topk`).
struct ScopeGuard {
    bool prev_split = false;
#if defined(FNX_DF2) && FNX_DF2 && !defined(__HIPCC__) && (!defined(FNX_HIP) || !FNX_HIP)
    bool prev_slender = false;
#endif
    explicit ScopeGuard(bool enable) {
        prev_split = pdl_scope();
        pdl_scope() = enable;
#if defined(FNX_DF2) && FNX_DF2 && !defined(__HIPCC__) && (!defined(FNX_HIP) || !FNX_HIP)
        prev_slender = slender::kernels::pdl_scope();
        slender::kernels::pdl_scope() = enable && slender::kernels::pdl_supported();
#endif
    }
    ~ScopeGuard() {
        pdl_scope() = prev_split;
#if defined(FNX_DF2) && FNX_DF2 && !defined(__HIPCC__) && (!defined(FNX_HIP) || !FNX_HIP)
        slender::kernels::pdl_scope() = prev_slender;
#endif
    }
    ScopeGuard(const ScopeGuard&) = delete;
    ScopeGuard& operator=(const ScopeGuard&) = delete;
};

#if !defined(__HIPCC__) && (!defined(FNX_HIP) || !FNX_HIP) && defined(CUDART_VERSION) && CUDART_VERSION >= 12030

struct PdlLaunchConfig {
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute attrs[1]{};
};

inline PdlLaunchConfig make_pdl_config(dim3 grid, dim3 block, size_t smem, cudaStream_t stream) {
    PdlLaunchConfig r{};
    r.cfg.gridDim = grid;
    r.cfg.blockDim = block;
    r.cfg.dynamicSmemBytes = smem;
    r.cfg.stream = stream;
    r.attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    r.attrs[0].val.programmaticStreamSerializationAllowed = 1;
    r.cfg.attrs = r.attrs;
    r.cfg.numAttrs = 1;
    return r;
}

/// Returns true iff `kernel` was compiled for sm_90+ (contains griddepcontrol.wait) AND every predecessor node
/// on capturing `stream` is a `cudaGraphNodeTypeKernel` with a default edge.
inline bool pdl_launch_ok(const void* kernel, cudaStream_t stream) {
    {
        static std::mutex mu;
        static std::vector<std::pair<std::pair<const void*, int>, bool>> seen;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        std::lock_guard<std::mutex> lock(mu);
        bool found = false, ok = false;
        for (const auto& e : seen) {
            if (e.first.first == kernel && e.first.second == dev) {
                found = true;
                ok = e.second;
                break;
            }
        }
        if (!found) {
            cudaFuncAttributes fa{};
            ok = (cudaFuncGetAttributes(&fa, kernel) == cudaSuccess) && fa.ptxVersion >= 90 && fa.binaryVersion >= 90;
            cudaGetLastError();
            seen.push_back({{kernel, dev}, ok});
        }
        if (!ok) return false;
    }

    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* deps = nullptr;
    const cudaGraphEdgeData* edges = nullptr;
    size_t n = 0;
#if CUDART_VERSION >= 13000
    const cudaError_t e = cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &deps, &edges, &n);
#else
    const cudaError_t e = cudaStreamGetCaptureInfo_v3(stream, &status, nullptr, nullptr, &deps, &edges, &n);
#endif
    if (e != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (status != cudaStreamCaptureStatusActive || n == 0 || deps == nullptr) return false;
    for (size_t i = 0; i < n; ++i) {
        if (edges != nullptr &&
            (edges[i].type != cudaGraphDependencyTypeDefault || edges[i].from_port != 0 || edges[i].to_port != 0)) {
            return false;
        }
        cudaGraphNodeType type;
        if (cudaGraphNodeGetType(deps[i], &type) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (type != cudaGraphNodeTypeKernel) return false;
    }
    return true;
}

/// Inspects a captured `cudaGraph_t`:
/// - Counts total edges and programmatic edges (`cudaGraphDependencyTypeProgrammatic`).
/// - In default mode (`FNX_PDL != 2`), upgrades programmatic kernel->kernel edges from
///   `cudaGraphKernelNodePortProgrammatic` to `cudaGraphKernelNodePortLaunchCompletion` so downstream
///   `griddepcontrol.wait`-equipped kernels overlap launch latency even when the upstream kernel does not
///   explicitly execute `griddepcontrol.launch_dependents`.
/// Returns number of active programmatic edges in `g`.
inline size_t upgrade_and_count_pdl_edges(cudaGraph_t g, size_t* out_total = nullptr, size_t* out_upgraded = nullptr) {
    if (out_total) *out_total = 0;
    if (out_upgraded) *out_upgraded = 0;
    if (!g) return 0;
    size_t ne = 0;
#if CUDART_VERSION >= 13000
    if (cudaGraphGetEdges(g, nullptr, nullptr, nullptr, &ne) != cudaSuccess || ne == 0) {
        cudaGetLastError();
        return 0;
    }
#else
    if (cudaGraphGetEdges_v2(g, nullptr, nullptr, nullptr, &ne) != cudaSuccess || ne == 0) {
        cudaGetLastError();
        return 0;
    }
#endif
    if (out_total) *out_total = ne;
    std::vector<cudaGraphNode_t> from(ne), to(ne);
    std::vector<cudaGraphEdgeData> ed(ne);
#if CUDART_VERSION >= 13000
    if (cudaGraphGetEdges(g, from.data(), to.data(), ed.data(), &ne) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
#else
    if (cudaGraphGetEdges_v2(g, from.data(), to.data(), ed.data(), &ne) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
#endif
    const bool want_lc = (pdl_env_mode() != 2) && (pdl_env_mode() != 0);
    size_t n_prog = 0;
    size_t n_upg = 0;
    std::vector<cudaGraphNode_t> rm_from, rm_to;
    std::vector<cudaGraphEdgeData> rm_ed, add_ed;
    for (size_t i = 0; i < ne; ++i) {
        if (ed[i].type != cudaGraphDependencyTypeProgrammatic) continue;
        ++n_prog;
        if (want_lc && ed[i].from_port == cudaGraphKernelNodePortProgrammatic && ed[i].to_port == 0) {
            cudaGraphNodeType ta, tb;
            if (cudaGraphNodeGetType(from[i], &ta) == cudaSuccess &&
                cudaGraphNodeGetType(to[i], &tb) == cudaSuccess &&
                ta == cudaGraphNodeTypeKernel && tb == cudaGraphNodeTypeKernel) {
                rm_from.push_back(from[i]);
                rm_to.push_back(to[i]);
                rm_ed.push_back(ed[i]);
                cudaGraphEdgeData ne_d{};
                ne_d.from_port = cudaGraphKernelNodePortLaunchCompletion;
                ne_d.to_port = 0;
                ne_d.type = cudaGraphDependencyTypeProgrammatic;
                add_ed.push_back(ne_d);
            } else {
                cudaGetLastError();
            }
        }
    }
    if (!rm_from.empty()) {
        // Replace edges one-by-one or in batch; batch is fastest, fall back cleanly on error.
#if CUDART_VERSION >= 13000
        cudaError_t e1 = cudaGraphRemoveDependencies(g, rm_from.data(), rm_to.data(), rm_ed.data(), rm_from.size());
        if (e1 == cudaSuccess) {
            cudaError_t e2 = cudaGraphAddDependencies(g, rm_from.data(), rm_to.data(), add_ed.data(), rm_from.size());
            if (e2 == cudaSuccess) {
                n_upg = rm_from.size();
            } else {
                // Restore original programmatic edges if LaunchCompletion wasn't accepted.
                cudaGetLastError();
                (void) cudaGraphAddDependencies(g, rm_from.data(), rm_to.data(), rm_ed.data(), rm_from.size());
                cudaGetLastError();
            }
        } else {
            cudaGetLastError();
        }
#else
        cudaError_t e1 = cudaGraphRemoveDependencies_v2(g, rm_from.data(), rm_to.data(), rm_ed.data(), rm_from.size());
        if (e1 == cudaSuccess) {
            cudaError_t e2 = cudaGraphAddDependencies_v2(g, rm_from.data(), rm_to.data(), add_ed.data(), rm_from.size());
            if (e2 == cudaSuccess) {
                n_upg = rm_from.size();
            } else {
                cudaGetLastError();
                (void) cudaGraphAddDependencies_v2(g, rm_from.data(), rm_to.data(), rm_ed.data(), rm_from.size());
                cudaGetLastError();
            }
        } else {
            cudaGetLastError();
        }
#endif
    }
    if (out_upgraded) *out_upgraded = n_upg;
    return n_prog;
}

#else

inline bool pdl_launch_ok(const void*, cudaStream_t) { return false; }
inline size_t upgrade_and_count_pdl_edges(cudaGraph_t, size_t* out_total = nullptr, size_t* out_upgraded = nullptr) {
    if (out_total) *out_total = 0;
    if (out_upgraded) *out_upgraded = 0;
    return 0;
}

#endif  // CUDA 12.3+ !HIP

#if defined(__CUDACC__) || defined(__HIPCC__)

__device__ __forceinline__ void pdl_wait() {
#if !defined(__HIPCC__) && (!defined(FNX_HIP) || !FNX_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if !defined(__HIPCC__) && (!defined(FNX_HIP) || !FNX_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

/// Compiler data-dependency barrier on a pointer AFTER `pdl_wait()`.
/// Prevents nvcc/ptxas from hoisting any read through `p` (even `__restrict__` / LDG.CI) above `griddepcontrol.wait`.
template <typename T>
__device__ __forceinline__ void pdl_barrier_ptr(T*& p) {
#if !defined(__HIPCC__) && (!defined(FNX_HIP) || !FNX_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("" : "+l"(p) :: "memory");
#else
    (void) p;
#endif
}

/// Launch `kernel` with `cudaLaunchAttributeProgrammaticStreamSerialization` when inside an active PDL capture
/// scope and all capturing predecessors are kernel nodes; otherwise ordinary `kernel<<<...>>>`.
template <typename... KArgs, typename... Args>
inline void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                       Args&&... args) {
#if !defined(__HIPCC__) && (!defined(FNX_HIP) || !FNX_HIP) && defined(CUDART_VERSION) && CUDART_VERSION >= 12030
    if (pdl_scope() && pdl_launch_ok((const void*) kernel, stream)) {
        PdlLaunchConfig plc = make_pdl_config(grid, block, smem, stream);
        (void) cudaLaunchKernelEx(&plc.cfg, kernel, std::forward<Args>(args)...);
        return;
    }
#endif
    kernel<<<grid, block, smem, stream>>>(std::forward<Args>(args)...);
}

#endif  // __CUDACC__ || __HIPCC__

}  // namespace fnx_pdl

// Per-Engine fast-path hooks (implemented in engine.cu, called from engine_common.cu).
// Kept out of engine.hpp / engine_impl.hpp / engine_parts.hpp to guarantee zero cross-pillar merge conflicts.
#ifdef FNX_NS
namespace FNX_NS {
class Engine;
struct CardBuf;

// Mapped pinned host output cacheline written by Card 0's `k_p2p_argmax_reduce`.
// Putting `err` + `seq` + first 14 tokens in the first 64-byte cacheline keeps T<=14 in ONE posted PCIe write.
struct alignas(64) P2pArgmaxHostOut {
    unsigned err;
    unsigned seq;
    int tok[16];  // MAXT == 16
};

// Returns true when 16B in-graph P2P argmax reduction is enabled for this Engine (CUDA peer + FNX_P2P_ARGMAX!=0).
bool split_p2p_argmax_on(const Engine* eng, const std::vector<CardBuf*>& cb);

// Returns true when 1-DMA contiguous packed H2D + L2 unpack ingest (`k_unpack_ingest`) is enabled.
bool split_pack_ingest_on(const Engine* eng, const std::vector<CardBuf*>& cb);

// Returns true when device-side `cudaGraphCondTypeWhile` T=1 persistent loop is enabled (`FNX_WHILE_T1`).
bool split_while_t1_on(const Engine* eng, const std::vector<CardBuf*>& cb, bool has_df2);

// Initializes (lazily) per-Engine P2P argmax, packed ingest & WHILE resources; returns mapped host output buffer pointer.
P2pArgmaxHostOut* split_fast_ensure(const Engine* eng, const std::vector<CardBuf*>& cb);

// Packs stream-0 of h_R0 + h_ple + h_ctl into 1 contiguous pinned buffer (16 KB/row instead of 40 KB/row).
void split_pack_ingest_prepare(const Engine* eng, const float* h_R0, const float* h_ple, const int* h_ctl, int T);

// Issues 1 single contiguous H2D cudaMemcpyAsync for card c (replaces 3 H2D calls and 2.5x fewer PCIe bytes).
void split_pack_ingest_upload(const Engine* eng, CardBuf& b, int c, int T);

// Emits `k_unpack_ingest` inside graph on card c (reads L2/VRAM d_in_pack -> fans 4 HC streams + ple + ctl).
void split_emit_unpack_ingest(const Engine* eng, CardBuf& b, int c, int T);

// Emits `k_mapped_ingest` on card `c` (used inside persistent WHILE T=1 loop only).
void split_emit_mapped_ingest(CardBuf& b, const float* h_R0, const float* h_ple, const int* h_ctl, int T);

// Zero-ioctl host wait for Card 0's mapped cacheline completion (`p2p_out->seq == tag`), with watchdog.
void split_host_wait_p2p_argmax(const Engine* eng, const std::vector<CardBuf*>& cb,
                                P2pArgmaxHostOut* p2p_out, unsigned tag);

// Tracks whether b.mtp_pen has ever been written non-zero so greedy draft() can skip redundant H2D memcpy.
bool split_mtp_pen_need_upload(const Engine* eng, bool has_pen);

// Emits `k_p2p_argmax_push` (cards 1..NCARD-1) and `k_p2p_argmax_reduce` (card 0) into each card's stream.
// `bv`, `bi`, `tagp`, `err` are per-card device pointers (for verify/step/verify_rows OR mtp draft).
void split_emit_p2p_argmax(const Engine* eng, const std::vector<CardBuf*>& cb, int T, bool is_draft,
                           const int* valid_cards = nullptr);

// Clears P2P argmax flags on ring tag wraparound (`clear_rings`).
void split_p2p_argmax_clear(const Engine* eng);

// Stops any active persistent WHILE T=1 loop cleanly and synchronizes all cards.
void split_while_t1_stop(const Engine* eng);

// Runs one T=1 verify step via the persistent CUDA `WHILE` graph (captures lazily if key changed).
// Returns true if executed via WHILE (fills `out_tok` and `out_err`); returns false to fall back to regular verify.
bool split_while_t1_run(const Engine* eng, const std::vector<CardBuf*>& cb,
                        const std::vector<int>& key, unsigned tag,
                        const float* h_R0, const float* h_ple, const int* h_ctl,
                        const std::function<void(const std::function<void(int)>&)>& on_cards_fn,
                        const std::function<void(int)>& enqueue_t1_body_fn,
                        int& out_tok, unsigned& out_err);

// Releases all per-Engine fast-path resources (called from ~Engine).
void split_fast_destroy(const Engine* eng);

// Thread-local flag indicating we are inside `verify(T=1)` so `embed_rows()` won't stop an active WHILE loop.
inline bool& split_in_verify_t1() {
    static thread_local bool v = false;
    return v;
}

// Thread-local flag indicating we are capturing `win_graphs[T]` with `k_unpack_ingest` (1) or `k_mapped_ingest` (2) at head.
inline int& split_capturing_ingest_mode() {
    static thread_local int v = 0;
    return v;
}

// Thread-local pointers to mapped pinned `h_.R0`, `h_.ple`, `h_.ctl` during `win_graphs[T]` capture.
struct SplitMappedCapturePtrs {
    const float* R0 = nullptr;
    const float* ple = nullptr;
    const int* ctl = nullptr;
};
inline SplitMappedCapturePtrs& split_mapped_capture_ptrs() {
    static thread_local SplitMappedCapturePtrs p{};
    return p;
}

// Thread-local flag controlling whether `enqueue*` emits P2P argmax tail inside capture.
inline bool& split_capturing_p2p_argmax() {
    static thread_local bool v = false;
    return v;
}

// Thread-local `Engine*` pointer during `enqueue*` so `engine.cu` can look up fast state cleanly.
inline const Engine*& split_active_engine() {
    static thread_local const Engine* e = nullptr;
    return e;
}

}  // namespace FNX_NS
#endif  // FNX_NS
