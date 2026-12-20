// See df2_bridge.hpp. Compiled with the slender tree's headers (not the fnx ones).
#include "df2_bridge.hpp"
#include "win_compat.hpp"

#include "slender/core/dflash2.hpp"
#include "slender/kernels/dflash2.hpp"

#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>

namespace fnx {
namespace df2 {

using slender::core::Dflash2Drafter;

struct Bridge::Impl {
    int device = -1;
    int N = 0;
    bool block_input = false;
    std::vector<std::unique_ptr<Dflash2Drafter>> d;
    std::vector<float*> tap_buf;            // per lane: optional direct tap buffer (null -> use d[i]->landing())
    cudaEvent_t taps_ev = nullptr;          // card 0 external event recorded after NL-1 ring_sum for commit_after() overlap
    std::vector<float*> stage;              // per lane: the block's embeddings [kRows][N] on the card (row 0 the anchor, the rest the mask token)
    float* anchor_pinned = nullptr;         // pinned host [lanes][N] for true async H2D anchor upload (fallback: anchor vectors)
    std::vector<std::vector<float>> anchor; // per lane, host fallback: the anchor's embedding row
    std::vector<float> mask;                // the mask token's embedding row
    std::function<void(int, float*)> embed;
    uint8_t* head = nullptr;
    uint64_t extra = 0;
    bool sharded = false;
    int max_drafts = kDrafts;
    std::vector<int> taps;
    int lane_of(cudaStream_t cs) const {
        for (size_t i = 0; i < d.size(); ++i)
            if (d[i]->stream() == cs) return (int) i;
        return -1;
    }
};

Bridge::Bridge() : p_(new Impl) {}

Bridge::~Bridge() {
    if (!p_) return;
    if (p_->device >= 0) cudaSetDevice(p_->device);
    for (auto& dr : p_->d) dr.reset();   // (their streams and buffers first)
    if (p_->taps_ev) cudaEventDestroy(p_->taps_ev);
    for (float* s : p_->stage) if (s) cudaFree(s);
    if (p_->anchor_pinned) cudaFreeHost(p_->anchor_pinned);
    if (p_->head) cudaFree(p_->head);
}

bool Bridge::load(const std::string& pack, int device, int lanes, const std::vector<int32_t>& vocab, const void* head_rows, size_t row_bytes, int head_type,
                  std::function<void(int, float*)> embed, std::string& err, int64_t head_n_rows) {
    Impl& I = *p_;
    I.device = device;
    I.embed = std::move(embed);
    // the ring log (host copies of the activation rows for a rebuild) is the main engine's way of resuming a conversation; the split starts a lane's ring over instead
    fnx_setenv("SLENDER_DF2_RING_LOG", "0", 0);
    // Multi-GPU split: default DF2_OVERLAP=0 unless explicitly set, so Dflash2Drafter::prepare() captures the fused
    // single-graph exec_[1..cap_n] without card-0 LM head / commit stream contention (+3.2..3.4 tok/s on TP4).
    if (!std::getenv("SLENDER_DF2_OVERLAP") && !std::getenv("SLENDER_DF2_OVERLAP"))
        fnx_setenv("SLENDER_DF2_OVERLAP", "0", 0);
    if (cudaSetDevice(device) != cudaSuccess) { err = "dflash2: cannot select the card"; return false; }
    I.d.emplace_back(new Dflash2Drafter);
    Dflash2Drafter& parent = *I.d[0];
    if (!parent.load(pack, device, err)) return false;
    for (int i = 1; i < lanes; ++i) {
        I.d.emplace_back(new Dflash2Drafter);
        if (!I.d.back()->clone_alloc(parent, err)) return false;
    }
    const int64_t n_rows = vocab.empty() ? head_n_rows : (int64_t) vocab.size();
    if (n_rows <= 0) { err = "dflash2: empty draft head"; return false; }
    I.sharded = (head_rows == nullptr && vocab.empty());
    if (!I.sharded) {
        const size_t bytes = (size_t) n_rows * row_bytes;
        if (cudaMalloc((void**) &I.head, bytes) != cudaSuccess) { err = "dflash2: the draft head's rows do not fit"; return false; }
        if (cudaMemcpy(I.head, head_rows, bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: the draft head's upload"; return false; }
        I.extra += bytes;
    }
    const int N = parent.n_embd();
    I.N = N;
    {
        const char* tap_env = std::getenv("SLENDER_DF2_TAP");
        if (!tap_env || !tap_env[0]) tap_env = std::getenv("FNX_DF2_TAP");
        if (!tap_env || !tap_env[0] || std::strcmp(tap_env, "auto") == 0) {
            I.block_input = parent.is_causal();
        } else if (std::strcmp(tap_env, "block-input") == 0 || std::strcmp(tap_env, "block_input") == 0 || std::strcmp(tap_env, "block") == 0) {
            I.block_input = true;
        } else if (std::strcmp(tap_env, "output") == 0) {
            I.block_input = false;
        } else {
            err = std::string("dflash2: FNX_DF2_TAP must be auto, output, or block-input, got '") + tap_env + "'";
            return false;
        }
    }
    I.mask.assign((size_t) N, 0.f);
    I.embed(parent.mask_token(), I.mask.data());
    Impl* ip = &I;
    auto fn = [ip](const int32_t*, int n, float* out, cudaStream_t cs) {
        const int lane = ip->lane_of(cs);
        const int L = lane < 0 ? 0 : lane;
        cudaMemcpyAsync(out, ip->stage[(size_t) L], (size_t) n * (size_t) (ip->mask.size()) * 4, cudaMemcpyDeviceToDevice, cs);
    };
    if (cudaHostAlloc((void**) &I.anchor_pinned, (size_t) lanes * (size_t) N * sizeof(float), cudaHostAllocDefault) == cudaSuccess) {
        std::memset(I.anchor_pinned, 0, (size_t) lanes * (size_t) N * sizeof(float));
    } else {
        cudaGetLastError();
        I.anchor_pinned = nullptr;
    }
    for (int i = 0; i < lanes; ++i) {
        float* s = nullptr;
        if (cudaMalloc((void**) &s, (size_t) kRows * (size_t) N * 4) != cudaSuccess) { err = "dflash2: the embedding staging does not fit"; return false; }
        I.extra += (size_t) kRows * (size_t) N * 4;
        std::vector<float> rows((size_t) kRows * (size_t) N);
        for (int r = 0; r < kRows; ++r) std::memcpy(rows.data() + (size_t) r * N, I.mask.data(), (size_t) N * 4);
        cudaMemcpy(s, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice);
        I.stage.push_back(s);
        if (!I.anchor_pinned) I.anchor.emplace_back((size_t) N, 0.f);
    }
    if (I.sharded) {
        if (!parent.bind_external_head(fn, n_rows, nullptr, err)) return false;
    } else {
        if (!parent.bind_raw(fn, I.head, head_type, n_rows, vocab, err)) return false;
    }
    for (int i = 1; i < lanes; ++i)
        if (!I.d[(size_t) i]->clone_bind(parent, err)) return false;
    for (auto& dr : I.d) dr->set_max_drafts(kDrafts);
    I.max_drafts = kDrafts;
    I.tap_buf.assign(I.d.size(), nullptr);
    if (cudaEventCreateWithFlags(&I.taps_ev, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        I.taps_ev = nullptr;
    }
    I.taps = parent.tap_layers();
    return true;
}

int Bridge::device() const { return p_->device; }
int Bridge::lanes() const { return (int) p_->d.size(); }
int Bridge::n_embd() const { return p_->d.empty() ? 0 : p_->d[0]->n_embd(); }
int Bridge::n_taps() const { return (int) p_->taps.size(); }
int64_t Bridge::n_draft_vocab() const { return p_->d.empty() ? 0 : p_->d[0]->n_draft_vocab(); }
bool Bridge::head_screened() const { return !p_->d.empty() && p_->d[0]->head_screened(); }
bool Bridge::sharded_head() const { return p_->sharded; }
int Bridge::max_drafts() const { return p_->max_drafts; }

void Bridge::set_external_head(ExternalHeadFn head_fn, std::function<void()> pre_launch,
                               std::function<void()> post_finish) {
    Impl& I = *p_;
    I.sharded = true;
    Dflash2Drafter::ExternalHeadFn wrapped;
    if (head_fn) {
        wrapped = [fn = std::move(head_fn)](const void* x_q8_1, int ncols, int topk, float* out_val, int32_t* out_tok, cudaStream_t cs) {
            fn(x_q8_1, ncols, topk, out_val, out_tok, (void*) cs);
        };
    }
    for (auto& dr : I.d) dr->set_external_head(wrapped, pre_launch, post_finish);
}

bool Bridge::fallback_load_head(const void* head_rows, size_t row_bytes, int head_type, int64_t head_n_rows, std::string& err) {
    Impl& I = *p_;
    if (cudaSetDevice(I.device) != cudaSuccess) { err = "dflash2: cannot select the card"; return false; }
    if (head_n_rows <= 0 || head_rows == nullptr) { err = "dflash2: empty fallback draft head"; return false; }
    const size_t bytes = (size_t) head_n_rows * row_bytes;
    if (cudaMalloc((void**) &I.head, bytes) != cudaSuccess) { err = "dflash2: fallback draft head does not fit"; return false; }
    if (cudaMemcpy(I.head, head_rows, bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: fallback draft head upload"; return false; }
    I.extra += bytes;
    I.sharded = false;
    Impl* ip = &I;
    auto fn = [ip](const int32_t*, int n, float* out, cudaStream_t cs) {
        const int lane = ip->lane_of(cs);
        const int L = lane < 0 ? 0 : lane;
        cudaMemcpyAsync(out, ip->stage[(size_t) L], (size_t) n * (size_t) (ip->mask.size()) * 4, cudaMemcpyDeviceToDevice, cs);
    };
    std::vector<int32_t> empty_vocab;
    if (!I.d[0]->bind_raw(fn, I.head, head_type, head_n_rows, empty_vocab, err)) return false;
    for (size_t i = 1; i < I.d.size(); ++i)
        if (!I.d[i]->clone_bind(*I.d[0], err)) return false;
    for (auto& dr : I.d) dr->set_max_drafts(I.max_drafts);
    return true;
}
bool Bridge::is_causal() const { return !p_->d.empty() && p_->d[0]->is_causal(); }
bool Bridge::block_input_tap() const { return p_->block_input; }
const std::vector<int>& Bridge::tap_layers() const { return p_->taps; }

uint64_t Bridge::vram_bytes() const {
    uint64_t v = p_->extra;
    for (const auto& d : p_->d) v += d->vram_bytes();
    return v;
}

void Bridge::tap(const float* R, const float* bo, const float* inj, int rows, int slot, float* out, int64_t out_stride, int n_embd, void* stream) {
    slender::kernels::df2_tap_gr(R, (int64_t) 4 * n_embd, bo, n_embd, inj, 4, out + (size_t) slot * n_embd, out_stride, rows, n_embd, 4, stream);
}

void Bridge::tap_rows(const float* mixed, int rows, int slot, float* out, int64_t out_stride, int n_embd, void* stream) {
    slender::kernels::df2_tap_rows(mixed, out + (size_t) slot * n_embd, out_stride, n_embd, 1, rows, stream);
}

float* Bridge::landing(int lane) const { return p_->d[(size_t) lane]->landing(); }
void Bridge::set_tap_buf(int lane, float* taps_dev) {
    if (lane >= 0 && lane < (int) p_->tap_buf.size()) p_->tap_buf[(size_t) lane] = taps_dev;
}
float* Bridge::tap_buf(int lane) const {
    if (lane >= 0 && lane < (int) p_->tap_buf.size() && p_->tap_buf[(size_t) lane] != nullptr) return p_->tap_buf[(size_t) lane];
    return p_->d[(size_t) lane]->landing();
}
void* Bridge::stream(int lane) const { return p_->d[(size_t) lane]->stream(); }
bool Bridge::overlap_on() const { return !p_->d.empty() && p_->taps_ev != nullptr && Dflash2Drafter::overlap_on(); }
void* Bridge::taps_event() const { return (void*) p_->taps_ev; }

bool Bridge::commit_after(int lane, void* taps_ev, const float* taps_dev, int n, int64_t pos0, std::string& err) {
    err.clear();
    if (!p_ || lane < 0 || lane >= (int) p_->d.size()) return false;
    if (!overlap_on() || taps_ev == nullptr) return false;
    Dflash2Drafter& d = *p_->d[(size_t) lane];
    const float* src = taps_dev != nullptr ? taps_dev : tap_buf(lane);
    return d.commit_after(static_cast<cudaEvent_t>(taps_ev), src, n, pos0, err);
}

bool Bridge::sync_pending(int lane, std::string& err) {
    if (!p_ || lane < 0 || lane >= (int) p_->d.size()) return true;
    return p_->d[(size_t) lane]->context_wait(err);
}

bool Bridge::context(int lane, const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
    return p_->d[(size_t) lane]->context(taps_dev, n, pos0, err);
}

bool Bridge::launch(int lane, int n_new, int64_t pos0, int anchor, std::string& err) {
    Impl& I = *p_;
    cudaSetDevice(I.device);
    float* a = I.anchor_pinned ? (I.anchor_pinned + (size_t) lane * (size_t) I.N) : I.anchor[(size_t) lane].data();
    I.embed(anchor, a);
    // row 0 of the lane's block staging (the rest stays the mask row); ordered before the graph on the drafter's own stream
    if (cudaMemcpyAsync(I.stage[(size_t) lane], a, (size_t) I.N * sizeof(float), cudaMemcpyHostToDevice, I.d[(size_t) lane]->stream()) != cudaSuccess) {
        err = "dflash2: the anchor's embedding upload";
        return false;
    }
    Dflash2Drafter& d = *I.d[(size_t) lane];
    return d.draft_launch(tap_buf(lane), n_new, pos0, anchor, err);
}

bool Bridge::finish(int lane, int32_t* drafts, float* probs, std::string& err) { return p_->d[(size_t) lane]->draft_finish(drafts, probs, err); }
void Bridge::reset(int lane) { p_->d[(size_t) lane]->reset(); }
int64_t Bridge::ring_hi(int lane) const { return p_->d[(size_t) lane]->ring_hi(); }
void Bridge::set_max_drafts(int n) {
    p_->max_drafts = n;
    for (auto& d : p_->d) d->set_max_drafts(n);
}
double Bridge::ms_gpu(int lane) const { return p_->d[(size_t) lane]->ms_gpu; }
long Bridge::rounds(int lane) const { return (long) p_->d[(size_t) lane]->rounds; }

bool Bridge::prepare(std::string& err) {
    for (size_t i = 0; i < p_->d.size(); ++i)
        if (!p_->d[i]->prepare(tap_buf((int) i), err)) return false;
    return true;
}

}  // namespace df2
}  // namespace fnx
