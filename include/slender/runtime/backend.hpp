// include/slender/runtime/backend.hpp - the model-backend contract (MR-3).
//
// Three layers: this contract (A), the model backends (B: src/models/<family>), and the shared execution
// infrastructure (C: src/runtime, src/memory, kernels, prefill, artifact).  The contract exists so the runtime can
// drive any model without knowing its mathematics:
//
//   * a backend identifies itself by the GGUF architecture it runs (`general.architecture`), loads and places the
//     model, and hands the runtime `Session`s;
//   * a Session owns every architecture-specific byte of state - the attention cache, the recurrent state, the loop
//     bank, whatever the model needs - and offers prompt prefill, stateful token steps and a logit row;
//   * nothing else.  There is no layer list, no graph DSL and no universal step order here: a backend builds its own
//     order (Inkling's prelude/loop/post-loop, Qwen's GDN/attention stack) and the runtime only coordinates.
//
// Cost rule (MR amendment 3): the virtual surface is O(1) per prompt chunk and per decode window, never per layer,
// per expert or per kernel.  A backend's hot path must not cross these calls.
//
// The signatures mirror the q36 engine's existing shapes on purpose (Engine::Group is Row; Engine::process is
// prefill/step; Engine::greedy and rows_pick are pick; host_logits_row is logits), so the Qwen adapter is a rename
// rather than a redesign and can be proven bitwise.
#pragma once

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace slender::runtime {

struct BackendInfo {
    const char* arch;    ///< GGUF general.architecture, e.g. "qwen35moe", "inkling2"
    const char* title;   ///< the model family's name, for logs and --families
};

struct BackendCaps {
    int max_slots = 1;          ///< sessions that can decode together
    bool batching = false;      ///< step() may carry rows of several sessions in one window
    bool speculative = false;   ///< the backend has draft/verify hooks of its own (proposals())
    bool vision = false;        ///< image rows may be fed (Session::pictures())
    bool checkpoints = false;   ///< the backend has prompt checkpoints (checkpoints())
    bool prompt_cancel = true;  ///< a prefill sink may return false to stop the read
};

/// One decode row: a session and the 1..2 tokens it consumes (2 only inside a draft-verification window).
struct Row {
    int session = 0;
    int32_t tok[2] = {0, 0};
    int n = 1;
};

/// A picture among a session's held tokens: its first cell, its cell count and the key the conversation cache
/// compares (the embeddings' hash, or the one the server sent).
struct PictureRef {
    int64_t cell = 0, n = 0;
    uint64_t hash = 0;
    bool operator==(const PictureRef& o) const { return cell == o.cell && n == o.n && hash == o.hash; }
};

/// A prompt chunk boundary.  Return false to stop the read; the tokens read so far stay in the session.
class ChunkSink {
public:
    virtual ~ChunkSink() = default;
    virtual bool on_chunk(int64_t done) = 0;
};

class ProposalHooks;    // serve.hpp: the MTP block's drafts and verify windows
class PictureHooks;     // serve.hpp: image rows laid over a prompt's cells
class CheckpointHooks;  // serve.hpp: the recurrent state at a prompt's <|im_start|>

class Session {
public:
    virtual ~Session() = default;
    /// The backend's slot index this session represents.
    virtual int slot() const = 0;
    /// Tokens the session holds (its next step's position).
    virtual int64_t position() const = 0;
    /// Read `n` prompt tokens from `position()`, reporting each chunk to `sink`; false on a load/step failure.
    virtual bool prefill(const int32_t* ids, int64_t n, ChunkSink& sink) = 0;
    /// One window over `rows` (all on this session's backend); the picks are in pick().
    virtual bool step(const Row* rows, int n_rows) = 0;
    /// The greedy pick of row `row` from the last step / prefill (the device argmax, no host logits needed).
    virtual int32_t pick(int row) const = 0;
    /// Copy row `row` of the last step's logits to `dst` (n floats; the vocabulary's size when n >= vocab()).
    virtual bool logits(int row, float* dst, int64_t n) const = 0;
    /// This session's state to a fresh sequence; the weights stay.
    virtual void reset() = 0;

    // ---- MR-3c: what the serve loop needs beyond the above.  All defaulted, so a backend that has none compiles and
    // serves exactly the requests it can answer; nothing here is a concrete model's name.
    /// The tokens whose state the session holds: cell i is the token at position i, so a request extending a
    /// conversation reuses the prefix instead of re-reading it.  Empty: no token-level prefix.  The serve loop keeps
    /// this list up to date the way the engine's own bookkeeping was kept (a decode appends the cells it fed, a prompt
    /// read appends what it read, reset clears it), so the state and the list move together.
    virtual std::vector<int32_t>& held() { static std::vector<int32_t> none; return none; }
    /// The pictures among the held tokens, in prompt order (empty for a text-only backend), maintained the same way.
    virtual std::vector<PictureRef>& held_pictures() { static std::vector<PictureRef> none; return none; }
    /// What one more token would cost: the cells of the state (the context, or a cache window).  The serve loop refuses
    /// a request that does not fit before it reads a single token.
    virtual int64_t capacity() const { return 0; }
    /// A request is in this session's state (a batch slot that is decoding): the loop never takes it over.
    virtual bool busy() const { return false; }
    /// When the session was last used, for the LRU pick (any monotone stamp; the runtime only compares).
    virtual uint64_t stamp() const { return 0; }
    /// The sampler's fast path: row `row`'s `k` highest logits with their token ids (highest first) and the logits of
    /// the `n_ids` ids in `ids`.  false: the caller reads the whole row and does exactly the same arithmetic on the
    /// host, so the draw is identical either way.
    virtual bool topk(int, int, std::vector<std::pair<int, float>>&, const int32_t*, int, std::vector<float>&) const {
        return false;
    }
    /// The seed hidden state the MTP block reads for its next proposal; nullptr when the backend has no MTP block.
    virtual const float* seed() const { return nullptr; }
    /// The pictures of a `caps().vision` backend; nullptr otherwise.
    virtual PictureHooks* pictures() { return nullptr; }
};

class ModelBackend {
public:
    virtual ~ModelBackend() = default;
    virtual const BackendInfo& info() const = 0;
    /// What the scheduler may assume (a small value: five fields, read once per request, never per step).
    virtual BackendCaps caps() const = 0;
    virtual int64_t vocab() const = 0;
    virtual int slots() const = 0;
    /// A session handle for `slot` (0 <= slot < slots()); owned by the backend, stable for its life.
    virtual Session* session(int slot) = 0;
    /// Every session to a fresh sequence (a new request on any slot).
    virtual void reset_all() = 0;
    /// Waits until the backend's queued work is done (the plain modes' timings; a host-only backend does nothing).
    virtual void sync() {}
    /// The backend's own counters, for the gates (`report(stderr)` before exit).
    virtual void report(std::FILE*) {}
    /// M2: a backend's decode step ledger, when it was asked for one by its own switch.  Defaulted to nothing, so no
    /// other family compiles or behaves differently; the plain modes call it once, after the last step.
    virtual void print_profile() {}
    /// Model-aware default end-of-turn / EOS token ids (e.g. GGUF eos_token_id + eot_token_id + family turn end).
    /// Empty when a backend does not supply its own; runtime drivers fall back to GGUF metadata or legacy defaults.
    virtual std::vector<int32_t> default_eos_ids() const { return {}; }

    // ---- MR-3c: the optional capabilities the serve loop drives.  Defaulted to nullptr, so a backend without one
    // compiles unchanged and the loop answers the requests that need it with ERR (see serve.hpp).  No model's name
    // appears in the runtime, and the loop never casts: `caps()` says whether a pointer is worth asking for.
    /// Session `src`'s state into `dst` (a conversation read alone that continues in a batch slot); false: none.
    virtual bool copy_session(int, int) { return false; }
    /// The MTP block's drafts and verify windows; nullptr when `caps().speculative` is false.
    virtual ProposalHooks* proposals() { return nullptr; }
    /// The prompt checkpoints; nullptr when `caps().checkpoints` is false.
    virtual CheckpointHooks* checkpoints() { return nullptr; }
};

/// What a factory gets: the process's command line (a backend reads the flags it knows; the q36 path already parses
/// its own).  A factory that cannot open the model returns nullptr and fills `err`.
struct OpenRequest {
    int argc = 0;
    char** argv = nullptr;
};

using BackendFactory = std::unique_ptr<ModelBackend> (*)(const OpenRequest&, std::string& err);

}  // namespace slender::runtime
