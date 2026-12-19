// src/core/graph.cpp - P2.S5: the GraphRegistry implementation.
#include "slender/core/graph.hpp"

#include "slender/platform/cpu_relax.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace slender::core {
namespace {

/// Fills `err` from the CUDA runtime, naming the call that failed.  A bare "invalid argument" with no call
/// site is the least useful error this API can produce and the easiest to avoid.
bool fail(std::string& err, const char* what, cudaError_t e) {
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

}  // namespace

CapturedGraph& CapturedGraph::operator=(CapturedGraph&& o) noexcept {
    if (this != &o) {
        reset();
        graph_ = o.graph_;
        exec_ = o.exec_;
        done_ = o.done_;
        nodes_ = o.nodes_;
        o.graph_ = nullptr;
        o.exec_ = nullptr;
        o.done_ = nullptr;
        o.nodes_ = 0;
    }
    return *this;
}

void CapturedGraph::reset() {
    // ORDER MATTERS: destroying a graph exec BLOCKS until the launch it is destroying has completed, so
    // destroying it before the event is harmless but destroying it after a spin that was supposed to observe
    // completion would silently become the thing that caused it.  `bench/micro/graph_capture.cu` was fooled by
    // exactly this once - it looked like captured graphs made a doorbell visible and direct launches did not.
    if (exec_) { cudaGraphExecDestroy(exec_); exec_ = nullptr; }
    if (graph_) { cudaGraphDestroy(graph_); graph_ = nullptr; }
    if (done_) { cudaEventDestroy(done_); done_ = nullptr; }
    nodes_ = 0;
}

bool CapturedGraph::begin(void* stream, std::string& err) {
    if (graph_ || exec_) { err = "begin: this CapturedGraph is already recorded"; return false; }
    const cudaError_t e = cudaStreamBeginCapture((cudaStream_t) stream, cudaStreamCaptureModeThreadLocal);
    if (e != cudaSuccess) return fail(err, "cudaStreamBeginCapture", e);
    return true;
}

bool CapturedGraph::end(void* stream, std::string& err) {
    cudaError_t e = cudaStreamEndCapture((cudaStream_t) stream, &graph_);
    if (e != cudaSuccess) { graph_ = nullptr; return fail(err, "cudaStreamEndCapture", e); }

    nodes_ = 0;
    e = cudaGraphGetNodes(graph_, nullptr, &nodes_);
    if (e != cudaSuccess) return fail(err, "cudaGraphGetNodes", e);
    // A capture that recorded NOTHING is a wiring mistake, and a graph that replays nothing produces no error
    // and no output - the silent kind of failure this project keeps paying for.
    if (nodes_ == 0) { err = "end: the capture recorded ZERO nodes - the body launched nothing"; reset(); return false; }

    e = cudaGraphInstantiate(&exec_, graph_, nullptr, nullptr, 0);
    if (e != cudaSuccess) return fail(err, "cudaGraphInstantiate", e);

    // The completion event is recorded ONCE and reused: `launch` records it again after each replay, which is
    // what makes `wait_ms` a query rather than a sync.
    e = cudaEventCreateWithFlags(&done_, cudaEventDisableTiming);
    if (e != cudaSuccess) return fail(err, "cudaEventCreateWithFlags", e);
    return true;
}

bool CapturedGraph::launch(void* stream, std::string& err) const {
    if (!exec_) { err = "launch: not recorded"; return false; }
    cudaError_t e = cudaGraphLaunch(exec_, (cudaStream_t) stream);
    if (e != cudaSuccess) return fail(err, "cudaGraphLaunch", e);
    e = cudaEventRecord(done_, (cudaStream_t) stream);
    if (e != cudaSuccess) return fail(err, "cudaEventRecord", e);
    return true;
}

bool CapturedGraph::wait_ms(int timeout_ms) const {
    if (!done_) return false;
    // A BOUNDED wait, and the bound is the point: an unbounded spin turns a protocol bug into a hung run, and
    // a hung run says nothing about which side is stuck.  `cudaEventQuery` is a QUERY - it does not block and
    // it does not synchronise - so this satisfies P2.X3 while still giving the driver the call it needs to
    // flush the submission.  See NOTE 1 in the header: without a driver call here the work never starts.
    //
    // The deadline is a REAL CLOCK, not a count of pause instructions: `_mm_pause` is a few cycles, so
    // counting pauses as microseconds would make the timeout tens of times longer than the caller asked for -
    // a timeout that does not time out is worse than none, because it reports a hang as a pass.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        const cudaError_t q = cudaEventQuery(done_);
        if (q == cudaSuccess) return true;
        if (q != cudaErrorNotReady) return false;   // a real error, not "not finished"
        if (std::chrono::steady_clock::now() >= deadline) return false;
        for (int i = 0; i < 64; ++i) slender_cpu_pause();
    }
}

bool GraphRegistry::record_key(const Key& k, const std::function<void()>& body, std::string& err) {
    if (graphs_.count(k)) return true;              // already recorded: the point of a registry

    CapturedGraph g;
    if (!g.begin(stream_, err)) return false;
    body();                                        // the caller launches into the captured stream
    // The body must not have failed silently.  An error state left on the stream would make EndCapture
    // succeed with a broken graph, so it is checked and cleared first.
    const cudaError_t body_err = cudaGetLastError();
    if (body_err != cudaSuccess) {
        // Abandon the capture without instantiating anything.
        cudaGraph_t junk = nullptr;
        cudaStreamEndCapture((cudaStream_t) stream_, &junk);
        if (junk) cudaGraphDestroy(junk);
        return fail(err, "the capture body left a CUDA error", body_err);
    }
    if (!g.end(stream_, err)) return false;

    graphs_.emplace(k, std::move(g));
    ++captures_;
    return true;
}

int GraphRegistry::effective_phase(GraphPhase phase) const {
    return graph_split_grid_enabled() ? (int) phase : (int) GraphPhase::Decode;
}

bool GraphRegistry::record(LayerType type, int n_tokens, const std::function<void()>& body, std::string& err) {
    return record_key(Key{(int) GraphPhase::Decode, (int) type, n_tokens}, body, err);
}

const CapturedGraph* GraphRegistry::find(LayerType type, int n_tokens) const {
    const auto it = graphs_.find(Key{(int) GraphPhase::Decode, (int) type, n_tokens});
    return it == graphs_.end() ? nullptr : &it->second;
}

bool GraphRegistry::launch(LayerType type, int n_tokens, int timeout_ms, std::string& err) const {
    const CapturedGraph* g = find(type, n_tokens);
    if (!g) {
        char buf[128];
        std::snprintf(buf, sizeof buf, "launch: no graph recorded for %s n=%d", to_string(type), n_tokens);
        err = buf;
        return false;
    }
    if (!g->launch(stream_, err)) return false;
    if (!g->wait_ms(timeout_ms)) { err = "launch: timed out waiting for the graph to complete"; return false; }
    return true;
}

// ================================ Split Prefill/Decode Graph Grids & Aux Stream (6.16) ================================

bool graph_split_grid_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_GRAPH_SPLIT_GRID");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

GraphGridPolicy GraphGridPolicy::defaults(int max_decode_batch, int max_prefill_chunk) {
    GraphGridPolicy p;
    p.decode_buckets.clear();
    // Compact decode/verify grid: exact 1..8 plus batch verify sizes (12, 16, 24, 32, ...)
    for (int n = 1; n <= 8 && n <= max_decode_batch; ++n) p.decode_buckets.push_back(n);
    static constexpr int kBatchVerify[] = {12, 16, 24, 32};
    for (int b : kBatchVerify) {
        if (b <= max_decode_batch) p.decode_buckets.push_back(b);
    }
    if (max_decode_batch > 0 && (p.decode_buckets.empty() || p.decode_buckets.back() < max_decode_batch)) {
        p.decode_buckets.push_back(max_decode_batch);
    }

    p.prefill_buckets.clear();
    // Separate prefill/chunk grid: powers of two [1, 2, 4, 8, 16, 32, 64, 128, ...]
    for (int b = 1; b <= max_prefill_chunk; b <<= 1) {
        p.prefill_buckets.push_back(b);
        if (b > (1 << 29)) break;
    }
    if (max_prefill_chunk > 0 && (p.prefill_buckets.empty() || p.prefill_buckets.back() < max_prefill_chunk)) {
        p.prefill_buckets.push_back(max_prefill_chunk);
    }
    return p;
}

int GraphGridPolicy::bucket_for(GraphPhase phase, int n_tokens, bool respect_env) const {
    if (n_tokens <= 0) return 0;
    const bool split = !respect_env || graph_split_grid_enabled();
    if (!split) {
        // Unified fallback when SLENDER_GRAPH_SPLIT_GRID=0: keep exact 1..8, otherwise snap to prefill buckets.
        if (n_tokens <= 8) return n_tokens;
        for (int b : prefill_buckets) {
            if (b >= n_tokens) return b;
        }
        return 0;
    }
    const std::vector<int>& grid = (phase == GraphPhase::Decode) ? decode_buckets : prefill_buckets;
    for (int b : grid) {
        if (b >= n_tokens) return b;
    }
    return 0;
}

int GraphGridPolicy::max_tokens(GraphPhase phase, bool respect_env) const {
    const bool split = !respect_env || graph_split_grid_enabled();
    if (!split) {
        int m = 8;
        if (!prefill_buckets.empty()) m = std::max(m, prefill_buckets.back());
        if (!decode_buckets.empty()) m = std::max(m, decode_buckets.back());
        return m;
    }
    const std::vector<int>& grid = (phase == GraphPhase::Decode) ? decode_buckets : prefill_buckets;
    return grid.empty() ? 0 : grid.back();
}

int GraphGridPolicy::scratch_tokens(GraphPhase phase, bool respect_env) const {
    return max_tokens(phase, respect_env);
}

bool GraphRegistry::record(GraphPhase phase, LayerType type, int n_tokens, const std::function<void()>& body,
                           std::string& err) {
    const int bucket = bucket_for(phase, n_tokens);
    if (bucket <= 0) {
        char buf[160];
        std::snprintf(buf, sizeof buf, "record: %s n_tokens=%d exceeds grid policy max=%d",
                      to_string(phase), n_tokens, policy_.max_tokens(phase));
        err = buf;
        return false;
    }
    return record_key(Key{effective_phase(phase), (int) type, bucket}, body, err);
}

bool GraphRegistry::record_with_aux(GraphPhase phase, LayerType type, int n_tokens,
                                    const std::function<void(const GraphExecContext&)>& body, std::string& err) {
    const GraphExecContext ctx = exec_context();
    return record(phase, type, n_tokens, [&] { body(ctx); }, err);
}

const CapturedGraph* GraphRegistry::find(GraphPhase phase, LayerType type, int n_tokens) const {
    const int bucket = bucket_for(phase, n_tokens);
    if (bucket <= 0) return nullptr;
    const auto it = graphs_.find(Key{effective_phase(phase), (int) type, bucket});
    return it == graphs_.end() ? nullptr : &it->second;
}

bool GraphRegistry::launch(GraphPhase phase, LayerType type, int n_tokens, int timeout_ms, std::string& err) const {
    const int bucket = bucket_for(phase, n_tokens);
    const CapturedGraph* g = (bucket > 0) ? find(phase, type, n_tokens) : nullptr;
    if (!g) {
        char buf[160];
        std::snprintf(buf, sizeof buf, "launch: no %s graph recorded for %s n=%d (bucket=%d)",
                      to_string(phase), to_string(type), n_tokens, bucket);
        err = buf;
        return false;
    }
    if (!g->launch(stream_, err)) return false;
    if (!g->wait_ms(timeout_ms)) { err = "launch: timed out waiting for the graph to complete"; return false; }
    return true;
}

size_t GraphRegistry::size(GraphPhase phase) const {
    const int p = (int) phase;
    size_t n = 0;
    for (const auto& kv : graphs_) {
        if (kv.first.phase == p) ++n;
    }
    return n;
}

void GraphRegistry::clear(GraphPhase phase) {
    const int p = (int) phase;
    for (auto it = graphs_.begin(); it != graphs_.end(); ) {
        if (it->first.phase == p) it = graphs_.erase(it);
        else ++it;
    }
}

bool GraphRegistry::init_aux_stream(std::string& err, int priority) {
    if (aux_stream_ && fork_event_ && join_event_) return true;
    reset_aux_stream();

    cudaStream_t st = nullptr;
    cudaError_t e = cudaSuccess;
    if (priority != 0) {
        int least = 0, greatest = 0;
        if (cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess) {
            int p = priority;
            if (p < greatest) p = greatest;
            if (p > least) p = least;
            e = cudaStreamCreateWithPriority(&st, cudaStreamNonBlocking, p);
        } else {
            cudaGetLastError();
            e = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
        }
    } else {
        e = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    }
    if (e != cudaSuccess) return fail(err, "GraphRegistry::init_aux_stream: stream create", e);

    cudaEvent_t fev = nullptr, jev = nullptr;
    e = cudaEventCreateWithFlags(&fev, cudaEventDisableTiming);
    if (e != cudaSuccess) {
        cudaStreamDestroy(st);
        return fail(err, "GraphRegistry::init_aux_stream: fork_event create", e);
    }
    e = cudaEventCreateWithFlags(&jev, cudaEventDisableTiming);
    if (e != cudaSuccess) {
        cudaEventDestroy(fev);
        cudaStreamDestroy(st);
        return fail(err, "GraphRegistry::init_aux_stream: join_event create", e);
    }
    aux_stream_ = st;
    fork_event_ = fev;
    join_event_ = jev;
    owns_aux_ = true;
    return true;
}

void GraphRegistry::attach_aux_stream(void* aux_stream, void* fork_event, void* join_event) {
    reset_aux_stream();
    aux_stream_ = aux_stream;
    fork_event_ = fork_event;
    join_event_ = join_event;
    owns_aux_ = false;
}

void GraphRegistry::reset_aux_stream() {
    if (owns_aux_) {
        if (join_event_) cudaEventDestroy((cudaEvent_t) join_event_);
        if (fork_event_) cudaEventDestroy((cudaEvent_t) fork_event_);
        if (aux_stream_) cudaStreamDestroy((cudaStream_t) aux_stream_);
    }
    aux_stream_ = nullptr;
    fork_event_ = nullptr;
    join_event_ = nullptr;
    owns_aux_ = false;
}

}  // namespace slender::core
