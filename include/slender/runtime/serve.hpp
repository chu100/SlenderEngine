// include/slender/runtime/serve.hpp - the engine protocol (serve/server.py) over the model-backend contract (MR-3c).
//
// `Serve` was 737 lines inside q36_engine.cu and reached into 48 `Engine` members: the sessions and their held tokens,
// one window over several sessions, MTP proposals and their verification, prompt checkpoints, pictures, the device
// picks and the GPU top-k.  The loop itself - the control lines, the line reader, the PP/T/DONE protocol, the sampling
// of a row, the bookkeeping of one request - is not model mathematics, so it lives here and drives any backend.
//
// The contract stays architecture-independent and small: the session extras the loop needs are defaulted virtuals on
// `Session` (held tokens and pictures, capacity, busy / LRU stamp, the seed hidden state, the device top-k), and the
// three optional capabilities below are reached through `Session::pictures()`, `ModelBackend::proposals()` and
// `ModelBackend::checkpoints()`.  Nothing here names a model family, and the loop never casts a backend to a concrete
// type: `caps()` says whether a capability exists and the loop refuses only the requests that need a missing one, with
// the same ERR a request for an unknown flag always got.
//
//   ProposalHooks        MTP drafts and verify windows (the model whose GGUF carries an MTP block).
//   PictureHooks         GENI's image rows (Session::pictures()).
//   CheckpointHooks      SLENDER_Q36_CKPT: the recurrent state at a prompt's last <|im_start|>.
//
// Cost rule (MR amendment 3): these are called once per request, once per prompt chunk, or once per decode window -
// never per layer, per expert or per kernel.
#pragma once

#include <istream>
#include <string>
#include <vector>

#include <atomic>
#include <functional>

#include "slender/runtime/backend.hpp"

namespace slender::runtime {

/// The MTP block (`--mtp N`): a set of sessions decode together and each may verify one proposal.  The drafts, the
/// verify windows, the lookup drafting and the block's own bookkeeping stay inside the backend, next to the block;
/// the loop only asks for a window (or a step) and reads the picks.
class ProposalHooks {
public:
    virtual ~ProposalHooks() = default;
    /// Rows one window may carry: a request needs drafts() + 1.
    virtual int max_rows() const = 0;
    /// The drafts one speculative window offers (--mtp N); 0 when the block is not loaded.
    virtual int drafts() const = 0;
    /// One speculative step for session `session` after `x`, whose earlier accepted drafts are `fix`: offers
    /// `drafts()` proposals, verifies them in one window, returns the accepted count, cuts `drafts` to what was
    /// offered and writes the picks of rows 0 .. accepted.  `sample_row(r)` draws row r when the request samples (a
    /// null pointer: greedy); `cancel` keeps only x when the request was stopped mid-answer.
    virtual int speculate(int session, int32_t x, const std::vector<int32_t>& fix, std::vector<int32_t>& drafts,
                           int32_t* picks, const std::atomic<bool>* cancel,
                           const std::function<int(int)>* sample_row) = 0;
    /// Q16 lookup drafting: drafts copied from the request's context, verified in one window; the same answer
    /// contract as speculate().  0 when the mode is off or nothing matched.
    virtual int verify_drafts(int session, int32_t x, std::vector<int32_t>& drafts, int32_t* picks,
                              const std::atomic<bool>* cancel,
                              const std::function<int(int)>* sample_row) = 0;
    /// A window over rows of the sessions decoding together, 1 token each or 2 for a session whose proposal it
    /// verifies: the picks land in `picks` (one per row, in row order).  The sessions' positions stay until commit().
    virtual bool window(const Row* rows, int n_rows, int32_t* picks) = 0;
    /// After a verify window: session `rows[i].session` takes its first `keep[i]` rows and advances by them.
    virtual void commit(const Row* rows, const int* keep, int n_rows) = 0;
    /// A `drafts_for` input: the token a proposal follows, the cell it sits at, and the seed the block reads.
    struct Seed {
        int session = 0;
        int32_t tok = 0;
        int64_t cell = 0;
        const float* seed = nullptr;
    };
    /// Proposals for several sessions at once, read back through draft_pick().
    virtual void drafts_for(const Seed* seeds, int n_seeds) = 0;
    virtual int32_t draft_pick(int r) const = 0;
    /// Session `session`'s hidden state after row `row` of the last window, and the seed keep_seed() leaves behind.
    virtual const float* seed_at(int session, int row) const = 0;
    virtual void keep_seed(int session, int row) = 0;
    /// The drafts the last speculative step did not run (M6's draft-length rule stopped it early).
    virtual int skipped() const { return 0; }
    /// M6 (SLENDER_Q36_DRAFT_PMIN), for the request's own report; 0 when off.
    virtual float draft_pmin() const { return 0.f; }
    virtual void draft_stats(long long& skipped, long long& total) const { skipped = total = 0; }
    virtual void reset_draft_stats() {}
    /// Diagnostics (SLENDER_Q36_W0 / W0C), never defaults: the request's timing report.
    virtual void report_timing(double, double) {}
};

/// GENI's pictures.  The protocol owns the request and the keys; the backend owns the file format and the cells it
/// lays the rows over.
class PictureHooks {
public:
    virtual ~PictureHooks() = default;
    /// Lays the pictures of `path` over the prompt `ids` (with the server's `keys`, when it sent them): "" or the
    /// error to report.
    virtual std::string load(const std::string& path, const std::vector<int32_t>& ids,
                             const std::vector<uint64_t>& keys) = 0;
    /// Optional variant that may expand single image-placeholder tokens in `ids` to match the encoded image token counts.
    virtual std::string load_expand(const std::string& path, std::vector<int32_t>& ids,
                                    const std::vector<uint64_t>& keys) {
        return load(path, ids, keys);
    }
    /// The next prompt has no pictures.
    virtual void clear() = 0;
};

/// SLENDER_Q36_CKPT: the recurrent state at a prompt's last <|im_start|>, so a follow-up continues from the end of the
/// previous user turn instead of reading the conversation again.  A backend whose state is not a recurrent one does
/// not implement this.  Each call is once per request.
class CheckpointHooks {
public:
    virtual ~CheckpointHooks() = default;
    /// Where session `session`'s read of the `n` ids from `from` splits for its checkpoint (an absolute cell), or -1.
    virtual int64_t cut(int session, const int32_t* ids, int64_t n, int64_t from) const = 0;
    /// The checkpoint of the state now at cell `cut`, which holds `ids[0, cut)` (the two-read split).
    virtual void save(int session, const int32_t* ids, int64_t cut) = 0;
    /// Session `session` back to its checkpoint; its held tokens are `ids[0, n)` again.
    virtual void restore(int session, const int32_t* ids, int64_t n) = 0;
    /// The tokens session `session`'s checkpoint holds; nullptr when it holds none.
    virtual const std::vector<int32_t>* live(int session) const = 0;
    virtual void drop(int session) = 0;
    /// Take the checkpoint at `cut` inside one read (the engine's LM_TAIL) instead of splitting the read.
    virtual bool inline_cut() const = 0;
    virtual void arm(int session, int64_t cut, const int32_t* ids) = 0;
    virtual bool taken() const = 0;
    /// The read did not reach the cut (a cancel): drop the checkpoint it would have taken.
    virtual void disarm(int session) = 0;
};

/// The protocol's own switches, read once from the command line and the environment (the backend has already read
/// the ones it knows; these are the ones the protocol acts on).
struct ServeOpts {
    int slots = 1;           ///< --batch / --slots: the sessions that decode together (1: the solo path)
    bool batch_mtp = false;  ///< --batch-mtp: the batch windows verify MTP proposals
    /// Decode windows of the other slots between two chunks of a prompt read (SLENDER_Q36_READ_WINDOWS, default 1).
    int read_windows = 1;
    /// Explicit `--eos-ids` stop tokens (empty: use backend default_eos_ids() / GGUF metadata).
    std::vector<int32_t> eos_ids;
    /// `--ignore-eos`: disable EOS stopping in serve mode.
    bool ignore_eos = false;
    /// `--model` / `--native`: fallback GGUF path for EOS/EOT metadata when a backend supplies no default_eos_ids().
    std::string model;
};

/// Reads the flags above off the command line and SLENDER_Q36_READ_WINDOWS off the environment.
ServeOpts parse_serve_opts(int argc, char** argv);

/// The serve loop: one request at a time on the control lines, the sessions decoding between a prompt's chunks, the
/// replies on stdout.  Returns the process's exit code.
int run_serve(ModelBackend& be, const ServeOpts& o);

}  // namespace slender::runtime
