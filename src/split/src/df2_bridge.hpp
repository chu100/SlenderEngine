// The DFlash2 drafter for the all-cards split engine. slender::core::Dflash2Drafter (src/core/dflash2.cpp) is compiled in the slender world
// (src/split/CMakeLists.txt, library slender_split_df2) and this header is all the fnx world sees of it: raw pointers, plain C++, no slender header.
//
// One drafter per lane, all on ONE card (the pack and the draft head live there once; a lane owns a K/V ring of about 100 MiB). The taps it
// reads are made inside the engine's window graphs: either post-FFN stream-mean outputs (Flash-Next, `output` style via tap()) or the next
// layer's post-HC attention input `mixed` (causal Qwen4-35B-A3B, `block-input` style via tap_rows()).
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace fnx {
namespace df2 {

constexpr int kRows = 8;      // block rows: the anchor + 7 masks; also the most context rows a draft() takes
constexpr int kDrafts = 7;
constexpr int kTaps = 5;      // tapped layers
constexpr int kNEmbd = 2560;
constexpr int kRing = 2048;   // positions of taps the drafter looks back over

class Bridge {
public:
    Bridge();
    ~Bridge();
    Bridge(const Bridge&) = delete;
    Bridge& operator=(const Bridge&) = delete;

    // pack: tools/dflash2_pack.py's file (Q8_0 or Q4_0 matrices); device: the card; lanes: drafters (one per engine lane);
    // vocab: the draft vocabulary's token ids (empty: full output.weight with head_n_rows rows);
    // head_rows: those tokens' rows of output.weight (row_bytes each, host);
    // embed(tok, out): the token's embedding row (N floats), host side. Everything is allocated here, before the engine sizes its K/V pool
    bool load(const std::string& pack, int device, int lanes, const std::vector<int32_t>& vocab, const void* head_rows, size_t row_bytes,
              int head_type, std::function<void(int, float*)> embed, std::string& err, int64_t head_n_rows = 0);
    // Bind an external multi-card sharded head callback (when load() was called with head_rows == nullptr).
    using ExternalHeadFn = std::function<void(const void* x_q8_1, int ncols, int topk, float* out_val, int32_t* out_tok, void* stream)>;
    void set_external_head(ExternalHeadFn head_fn, std::function<void()> pre_launch = nullptr,
                           std::function<void()> post_finish = nullptr);
    // Fallback if runtime P2P probe fails after load() deferred the head: upload full head on card 0 and bind_raw().
    bool fallback_load_head(const void* head_rows, size_t row_bytes, int head_type, int64_t head_n_rows, std::string& err);
    bool sharded_head() const;
    int max_drafts() const;
    int device() const;
    int lanes() const;
    int n_embd() const;
    int n_taps() const;
    int64_t n_draft_vocab() const;
    bool head_screened() const;
    bool is_causal() const;
    bool block_input_tap() const;                 // true: tap next layer's post-HC mixed input (Qwen4); false: tap layer output (Flash-Next)
    const std::vector<int>& tap_layers() const;   // {5, 15, 25, 35, 45} (Flash-Next) or {1, 10, 19, 28, 37} (Qwen4)
    uint64_t vram_bytes() const;                  // everything it holds on its card

    // window taps (`output` style): R (stride D = 4 * n_embd), bo (stride n_embd) and inj (stride 4) of the card the drafter sits on, `rows` rows -> out rows (stride out_stride)
    // for tap slot `slot`. Enqueued on `stream`, so it can be captured into a graph
    static void tap(const float* R, const float* bo, const float* inj, int rows, int slot, float* out, int64_t out_stride, int n_embd, void* stream);
    // window taps (`block-input` style): post-HC attention input `mixed` ([rows][n_embd]) -> out rows (stride out_stride) for tap slot `slot`. Enqueued on `stream`
    static void tap_rows(const float* mixed, int rows, int slot, float* out, int64_t out_stride, int n_embd, void* stream);

    float* landing(int lane) const;   // [kRows][kTaps][n_embd] on the drafter's card: the drafter's own staging buffer
    // Optional direct tap buffer for a lane (e.g. lane 0 pointing at Engine::df2_tapw_ in single-lane decode so the
    // redundant D2D copy into landing(0) is skipped and commit_after() reads the window taps directly). Set before prepare().
    void set_tap_buf(int lane, float* taps_dev);
    float* tap_buf(int lane) const;   // registered direct tap buffer if set, else landing(lane)
    void* stream(int lane) const;
    bool overlap_on() const;          // true when Dflash2Drafter::overlap_on() is active and taps_event() is available
    void* taps_event() const;         // cudaEvent_t (cudaEventDisableTiming) on card 0 for overlapped commit_after()
    // Launch overlapped context ingest on lane's early stream waiting on `taps_ev` (external event recorded inside the verify graph).
    // Returns true if launched; returns false with empty `err` if unavailable (caller falls back to normal draft()).
    bool commit_after(int lane, void* taps_ev, const float* taps_dev, int n, int64_t pos0, std::string& err);
    // Synchronize/discard any pending async or overlapped context update on lane before overwriting its tap buffer.
    bool sync_pending(int lane, std::string& err);
    // the committed rows' taps (device, [n][kTaps * n_embd]) for positions pos0 ... into lane's ring; waits
    bool context(int lane, const float* taps_dev, int64_t n, int64_t pos0, std::string& err);
    // one round: rows 0..n_new-1 of tap_buf(lane) are the committed rows at pos0 ..., anchor the last committed token (at pos0 + n_new)
    bool launch(int lane, int n_new, int64_t pos0, int anchor, std::string& err);
    bool finish(int lane, int32_t* drafts, float* probs, std::string& err);   // kDrafts of each
    void reset(int lane);                      // the lane's ring is empty (a new sequence)
    int64_t ring_hi(int lane) const;           // one past the highest position its ring holds in this epoch
    void set_max_drafts(int n);
    bool prepare(std::string& err);            // every lane's round graphs captured now
    double ms_gpu(int lane) const;
    long rounds(int lane) const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace df2
}  // namespace fnx

#include "fnx_ns.hpp"
#if FNX_IS_NAMESPACED
namespace FNX_NS {
namespace df2 = ::fnx::df2;
}
#endif
