// include/slender/core/graph.hpp - P2.S5: the GraphRegistry.
//
// `GraphRegistry`: capture/replay wrappers keyed by `(layer_type, n_tokens)`, with static input/output
// buffers at fixed addresses.
//
// THREE THINGS ARE BAKED INTO THIS INTERFACE, and each one is a measurement rather than a preference.  All
// three come from `bench/micro/graph_capture.cu`, which was written to answer the phase's own instruction -
// "verify on the installed CUDA version with a minimal test before building on it".
//
// 1. **THE WAIT MUST POLL THE DRIVER, NOT MEMORY.**  The phase's host loop says "spin on
//    doorbell_seq == expected ... no cudaStreamSynchronize anywhere".  A spin that only reads memory NEVER
//    RUNS THE KERNEL: 5,907,703 spins over 500 ms, and the datum flips to 1 the instant anything calls into
//    the driver and never before.  On Windows the display driver model BATCHES command submission, and a
//    thread that only reads memory gives it no reason to flush.  Hence `wait_ms`, which polls an event -
//    a QUERY and not a blocking sync, so P2.X3's "zero synchronization calls in the layer loop" still holds,
//    and it costs 0.021 ms.
//
// 2. **A GRAPH RE-READS ITS INPUT BUFFERS AT REPLAY, BUT NOT ITS KERNEL ARGUMENTS.**  Verified: eight
//    replays with a different pinned input each time all tracked correctly, so the data path is live; but a
//    kernel argument is copied into the node at capture and is never re-read.  **Anything that changes per
//    step - a position, a page-table base, a token id - must be DATA in a device buffer, never an argument.**
//    This is the phase's "graph capture with pointers that change between steps silently replays stale
//    addresses" hazard, and it now has a measurement behind it.
//
// 3. **FIXED ADDRESSES ARE THE CALLER'S OBLIGATION.**  The registry cannot check them.  Every buffer a
//    captured body touches must be allocated before `record` and never reallocated; the registry holds the
//    graph, not the memory.
//
// What the registry is FOR: a layer's ops are the same every token, so recording them once and replaying
// removes the per-call host cost of submitting them individually.  Measured, that cost is 10-22 us PER CALL
// into the driver on this machine, and a layer with 8 submissions is ~0.1 ms of round trip.
#pragma once

#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace slender::core {

/// The two attention families.  `docs/semantics.md`: 36 GDN layers and 12 QSA, at indices 3, 7, ... 47.
enum class LayerType : int { GDN = 0, QSA = 1 };
inline const char* to_string(LayerType t) { return t == LayerType::GDN ? "GDN" : "QSA"; }

/// Execution phase for split CUDA graph grids (Queue 6 Item 6.16).
/// Isolates compact decode/verify graphs from larger prefill/chunk graphs so decode cache never thrashes or
/// over-allocates scratch for prefill batch sizes.
enum class GraphPhase : int { Decode = 0, Prefill = 1 };
inline const char* to_string(GraphPhase p) { return p == GraphPhase::Decode ? "decode" : "prefill"; }

/// Env toggle for split prefill/decode CUDA graph grids (default ON; `SLENDER_GRAPH_SPLIT_GRID=0` opts out).
bool graph_split_grid_enabled();

/// Compact split prefill/decode CUDA graph bucket policy (Queue 6 Item 6.16).
///
/// - Decode / speculative verify grid: exact compact buckets `[1, 2, 3, 4, 5, 6, 7, 8]` plus batch verify
///   buckets (default `[12, 16]`), keeping decode scratch and graph cache tight.
/// - Prefill / chunked prompt grid: power-of-2 chunk buckets `[1, 2, 4, 8, 16, 32, 64, 128]`.
/// - When `SLENDER_GRAPH_SPLIT_GRID=0`, both phases share one unified grid (`prefill_buckets` with exact `1..8`).
struct GraphGridPolicy {
    std::vector<int> decode_buckets = {1, 2, 3, 4, 5, 6, 7, 8, 12, 16};
    std::vector<int> prefill_buckets = {1, 2, 4, 8, 16, 32, 64, 128};

    /// Build a policy capped to `max_decode_batch` (e.g. 8 or 16) and `max_prefill_chunk` (e.g. 128).
    static GraphGridPolicy defaults(int max_decode_batch = 16, int max_prefill_chunk = 128);

    /// Return the smallest captured bucket `>= n_tokens` for `phase`, or 0 if `n_tokens <= 0` or above max.
    int bucket_for(GraphPhase phase, int n_tokens, bool respect_env = true) const;

    /// Maximum supported token count in `phase` (0 if empty).
    int max_tokens(GraphPhase phase, bool respect_env = true) const;

    /// Recommended scratch-sizing token budget for `phase` (never over-allocates decode scratch for prefill).
    int scratch_tokens(GraphPhase phase, bool respect_env = true) const;

    /// True if `n_tokens` maps to a valid captured bucket in `phase`.
    bool supports(GraphPhase phase, int n_tokens, bool respect_env = true) const {
        return bucket_for(phase, n_tokens, respect_env) > 0;
    }

    const std::vector<int>& buckets(GraphPhase phase) const {
        return phase == GraphPhase::Decode ? decode_buckets : prefill_buckets;
    }
};

/// Execution context exposed by `GraphRegistry` so captured graph bodies can schedule concurrent aux-stream work
/// (shared expert, GDN `in_proj_ba`, async quantized PLE prefetch) while following CUDA Graph capture rules.
struct GraphExecContext {
    void* main_stream = nullptr;
    void* aux_stream_ptr = nullptr;
    void* fork_event_ptr = nullptr;
    void* join_event_ptr = nullptr;

    void* stream() const { return main_stream; }
    void* aux_stream() const { return aux_stream_ptr; }
    void* fork_event() const { return fork_event_ptr; }
    void* join_event() const { return join_event_ptr; }
    bool has_aux() const {
        return main_stream != nullptr && aux_stream_ptr != nullptr && aux_stream_ptr != main_stream &&
               fork_event_ptr != nullptr && join_event_ptr != nullptr;
    }
};

/// One recorded graph.  Move-only: it owns a `cudaGraphExec_t` and an event, and two owners would
/// double-destroy.
class CapturedGraph {
public:
    CapturedGraph() = default;
    ~CapturedGraph() { reset(); }
    CapturedGraph(const CapturedGraph&) = delete;
    CapturedGraph& operator=(const CapturedGraph&) = delete;
    CapturedGraph(CapturedGraph&& o) noexcept { *this = std::move(o); }
    CapturedGraph& operator=(CapturedGraph&& o) noexcept;

    /// Start recording everything the caller launches into `stream`.
    bool begin(void* stream, std::string& err);

    /// Stop recording, instantiate, and record the completion event.  A capture that produced ZERO nodes is
    /// reported as an error: it means the body did nothing, which is a wiring mistake and NOT an empty graph
    /// to be replayed happily forever.
    bool end(void* stream, std::string& err);

    /// Replay.  Does not synchronise.
    bool launch(void* stream, std::string& err) const;

    /// The host loop's wait: poll `done_` until it completes or `timeout_ms` elapses.  Returns false on
    /// timeout, which the caller must treat as a hang and not as "probably fine".  See NOTE 1 above for why
    /// this exists instead of a memory spin.
    bool wait_ms(int timeout_ms) const;

    size_t nodes() const { return nodes_; }
    bool valid() const { return exec_ != nullptr; }

private:
    void reset();
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t exec_ = nullptr;
    cudaEvent_t done_ = nullptr;
    size_t nodes_ = 0;
};

/// Capture-once, replay-many, keyed by `(layer_type, n_tokens)`.
///
/// `record` is given a CALLABLE that launches the layer's ops.  On the first call for a key it captures;
/// afterwards it returns the cached graph and does NOT run the callable - so a caller that mutates state
/// inside the body will be surprised, which is why the body must only launch.
class GraphRegistry {
public:
    explicit GraphRegistry(void* stream) : stream_(stream), policy_(GraphGridPolicy::defaults()) {}
    GraphRegistry(void* stream, const GraphGridPolicy& policy) : stream_(stream), policy_(policy) {}
    ~GraphRegistry() { reset_aux_stream(); }
    GraphRegistry(const GraphRegistry&) = delete;
    GraphRegistry& operator=(const GraphRegistry&) = delete;

    /// Capture `body` for `key` if it is not already recorded.  Returns false and fills `err` on failure.
    /// Recording the same key twice is a no-op and is NOT an error - that is the point of a registry, and a
    /// regression test asserts that the body runs exactly once across many calls.
    bool record(LayerType type, int n_tokens, const std::function<void()>& body, std::string& err);

    const CapturedGraph* find(LayerType type, int n_tokens) const;

    /// Launch and wait, in that order, the two things the host loop does per layer.
    bool launch(LayerType type, int n_tokens, int timeout_ms, std::string& err) const;

    // ---- Split Prefill/Decode Graph Grids (Queue 6 Item 6.16) ----

    void set_grid_policy(const GraphGridPolicy& policy) { policy_ = policy; }
    const GraphGridPolicy& grid_policy() const { return policy_; }

    /// Resolve `n_tokens` to its captured bucket in `phase` (0 if out of range for that phase).
    int bucket_for(GraphPhase phase, int n_tokens) const { return policy_.bucket_for(phase, n_tokens); }

    /// Phase-scoped capture/lookup/launch using the split graph grid (`Decode` vs `Prefill`).
    /// When `SLENDER_GRAPH_SPLIT_GRID=0`, both phases share one unified cache namespace.
    bool record(GraphPhase phase, LayerType type, int n_tokens, const std::function<void()>& body, std::string& err);
    bool record_with_aux(GraphPhase phase, LayerType type, int n_tokens,
                         const std::function<void(const GraphExecContext&)>& body, std::string& err);
    const CapturedGraph* find(GraphPhase phase, LayerType type, int n_tokens) const;
    bool launch(GraphPhase phase, LayerType type, int n_tokens, int timeout_ms, std::string& err) const;

    /// Number of captured graphs across all phases, or for one specific phase (`Decode` vs `Prefill`).
    size_t size() const { return graphs_.size(); }
    size_t size(GraphPhase phase) const;
    /// Drop all captured graphs for `phase` without disturbing the other phase's cache.
    void clear(GraphPhase phase);
    /// How many times a BODY was actually captured.  With a working cache this equals `size()`.
    size_t captures() const { return captures_; }

    // ---- Aux-Stream & Fork/Join Event Context for CUDA Graph Capture (Queue 6 Item 6.16) ----

    /// Create an owned non-blocking aux stream + `cudaEventDisableTiming` fork/join events (outside capture).
    /// Idempotent if already initialized. `priority`: 0 for default, negative for high, positive for low.
    bool init_aux_stream(std::string& err, int priority = 0);

    /// Attach externally owned aux stream and `cudaEventDisableTiming` fork/join events (non-owning).
    void attach_aux_stream(void* aux_stream, void* fork_event, void* join_event);

    /// Destroy owned aux stream / events (or detach borrowed ones).
    void reset_aux_stream();

    void* stream() const { return stream_; }
    void* aux_stream() const { return aux_stream_; }
    void* fork_event() const { return fork_event_; }
    void* join_event() const { return join_event_; }
    bool has_aux_stream() const { return exec_context().has_aux(); }
    GraphExecContext exec_context() const {
        return GraphExecContext{stream_, aux_stream_, fork_event_, join_event_};
    }

private:
    struct Key {
        int phase = 0;
        int type = 0;
        int n_tokens = 0;
        bool operator<(const Key& o) const {
            if (phase != o.phase) return phase < o.phase;
            if (type != o.type) return type < o.type;
            return n_tokens < o.n_tokens;
        }
    };
    bool record_key(const Key& k, const std::function<void()>& body, std::string& err);
    int effective_phase(GraphPhase phase) const;

    void* stream_ = nullptr;
    void* aux_stream_ = nullptr;
    void* fork_event_ = nullptr;
    void* join_event_ = nullptr;
    bool owns_aux_ = false;
    GraphGridPolicy policy_;
    std::map<Key, CapturedGraph> graphs_;
    size_t captures_ = 0;
};

}  // namespace slender::core
