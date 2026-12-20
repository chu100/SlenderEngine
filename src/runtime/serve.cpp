// src/runtime/serve.cpp - the engine protocol over the model-backend contract (MR-3c).
//
// `Serve` moved out of q36_engine.cu.  The protocol, its messages, the order of the engine calls, the sampling and the
// bookkeeping are the engine's, line for line.  What changed is only where the state comes from:
//
//   `E.sess[i]` / `E.n_sess`        -> `Session` / `ModelBackend::slots()`      (Session extras)
//   `E.process` (prompt)             -> `Session::prefill`
//   `E.process` (one token)          -> `Session::step` with one row
//   `E.step_rows` / `E.run_rows`      -> `Session::step` with the window's rows
//   `E.rows_pick[r]` / `E.greedy`     -> `Session::pick(r)` / `pick(0)`          (the device argmax)
//   `E.host_logits_row`               -> `Session::logits`
//   `E.host_topk`                     -> `Session::topk`                    (the same candidates, the same draw)
//   `E.ctx`                           -> `Session::capacity()`
//   `E.mtp_rows` / `E.spec_step`      -> `ProposalHooks`                         (the MTP block stays in the backend)
//   `E.verify_drafts`                 -> `ProposalHooks::verify_drafts`
//   `E.ck_*`                          -> `CheckpointHooks`
//   `E.set_images` / `E.clear_images` -> `PictureHooks::load` / `clear`
//   `E.copy_session`                  -> `ModelBackend::copy_session`
//
// The contract itself is unchanged: the extras are optional interfaces the backend implements next to its Session,
// found once per request (see serve.hpp).  A request that needs one the backend does not have is answered with ERR.
#include "slender/runtime/serve.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <map>
#include <mutex>
#include <random>
#include <thread>

#include "slender/runtime/cli.hpp"
#include "slender/runtime/gguf_eos.hpp"
#include "slender/runtime/sampling.hpp"

namespace slender::runtime {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(const Clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

/// The largest candidate set the device top-k carries (the engine's kTkMax).  A row whose penalties need more
/// candidates than this is read whole, exactly as before.
constexpr int kTkMax = 512;

/// A batch slot: a session decoding (its next token is `x`, not yet in the state).
struct Slot {
    bool active = false, stop = false;
    int32_t x = 0;
    int64_t produced = 0, max_new = 0;
    Sampling smp;
    std::mt19937_64 rng;
    std::vector<int32_t> hist;
    Clock::time_point t0;
    int32_t draft = 0;            // --batch-mtp: the MTP block's proposal for the token after `x`
    bool draft_ready = false;
    long long offered = 0, accepted = 0;
};

/// B-TOPK (SLENDER_Q36_BATCH_TOPK=1): the window's rows draw from the device's candidates.
bool batch_topk() {
    static const bool on = [] { const char* v = std::getenv("SLENDER_Q36_BATCH_TOPK"); return v && v[0] == '1'; }();
    return on;
}

/// The engine protocol (serve/server.py).  One request at a time on the control lines: GEN / GENI (alone: speculative
/// steps with the MTP block), or with --batch N BGEN / BGENI <slot> (the request's prompt is read into that slot's
/// session - the decode windows of the other slots go on between its chunks - then its tokens come as BT lines, one
/// window for every slot decoding, until BDONE).  BSTOP <slot> ends a slot at its next window; STOP the request on the
/// control lines.
class Serve {
public:
    Serve(ModelBackend& be, const ServeOpts& o) : be_(be), o_(o), proposals_(be.proposals()),
                                                                  checkpoints_(be.checkpoints()) {
        lg_.resize((size_t) be.vocab());
        const int n = std::max(1, be.slots());
        slots_.resize((size_t) n);
        sess_.reserve((size_t) n);
        for (int i = 0; i < n; ++i) {
            Session* s = be_.session(i);
            sess_.push_back(s);
        }
        batch_mtp_ = o_.batch_mtp && proposals_ != nullptr && proposals_->drafts() > 0 && n > 1;
        if (!o_.ignore_eos) {
            if (!o_.eos_ids.empty()) {
                eos_ids_ = o_.eos_ids;
            } else {
                eos_ids_ = be_.default_eos_ids();
                if (eos_ids_.empty() && !o_.model.empty()) eos_ids_ = read_gguf_eos_ids(o_.model, {}, be_.vocab());
            }
        }
    }

    int run() {
        // The slot count is always reported, even for one slot: the server reads `batch_slots` from this line and
        // otherwise falls back to its own `--batch` (which a single-slot backend cannot honour - it answers BGEN with
        // "no such free slot"); saying "1" here is the truth the server needs.  slot_cache is the multi-slot path's
        // session cache; vision is in-process pictures.
        std::printf("INFO batch_slots=%d", (int) sess_.size());
        if (sess_.size() > 1) std::printf(" slot_cache=1");
        if (be_.caps().vision) std::printf(" vision=inproc");
        std::printf("\n");
        std::printf("READY %lld stop\n", (long long) capacity());
        std::fflush(stdout);
        std::thread reader([&] {
            std::string l;
            while (std::getline(std::cin, l)) {
                if (!l.empty() && l.back() == '\r') l.pop_back();
                if (l == "STOP") { stop_.store(true); continue; }
                const bool quit = (l == "QUIT");
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    lines_.push_back(std::move(l));
                    cv_.notify_one();
                }
                if (quit) return;
            }
            std::lock_guard<std::mutex> lk(mu_);
            eof_ = true;
            cv_.notify_one();
        });
        reader.detach();
        for (;;) {
            std::string line;
            bool have = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                if (n_active_ == 0) cv_.wait(lk, [&] { return eof_ || !lines_.empty(); });
                if (!lines_.empty()) {
                    line = lines_.front();
                    lines_.pop_front();
                    have = true;
                } else if (n_active_ == 0) {
                    return 0;
                }
            }
            if (!have) { window(); continue; }
            if (line.empty()) continue;
            if (line == "QUIT") return 0;
            if (line.rfind("BSTOP ", 0) == 0) {
                const int b = std::atoi(line.c_str() + 6);
                if (b >= 0 && b < (int) slots_.size()) slots_[(size_t) b].stop = true;
            } else if (line.rfind("BYIELD", 0) == 0) {
                // (a read that has ended)
            } else if (line.rfind("GEN", 0) == 0 || line.rfind("BGEN", 0) == 0) {
                request(line);
            } else {
                std::printf("ERR expected: GEN <max_new> [key=value ...] <id,id,...>\n");
                std::fflush(stdout);
            }
            if (n_active_ > 0) window();
        }
    }

private:
    /// The state's cells (the context, or a cache window): what one more token costs.
    int64_t capacity() const { return sess_.empty() ? 0 : sess_[0]->capacity(); }
    /// Whether `t` is one of this run's end-of-turn / EOS token ids.
    bool is_eos(int t) const {
        return std::find(eos_ids_.begin(), eos_ids_.end(), (int32_t) t) != eos_ids_.end();
    }

    /// BSTOP / BYIELD lines among the queued ones: applied now (a window is a moment away at most).
    void poll_control() {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = lines_.begin(); it != lines_.end();) {
            if (it->rfind("BSTOP ", 0) == 0) {
                const int b = std::atoi(it->c_str() + 6);
                if (b >= 0 && b < (int) slots_.size()) slots_[(size_t) b].stop = true;
                it = lines_.erase(it);
            } else if (it->rfind("BYIELD", 0) == 0) {   // (a read here does not give way: the server then goes on)
                it = lines_.erase(it);
            } else {
                ++it;
            }
        }
    }

    /// One decode window: the MTP proposals when the slots can verify them, else one token a slot.
    void window() {
        poll_control();
        if (batch_mtp_) {   // proposals need a row to spare and a slot that decodes greedily
            int act = 0, greedy = 0;
            for (const Slot& sl : slots_)
                if (sl.active) { ++act; greedy += !sl.smp.needs_logits(); }
            if (greedy > 0 && proposals_->max_rows() - act > 0) { window_mtp(); return; }
        }
        window_plain();
    }

    /// One decode window with MTP proposals (--batch-mtp): every active slot's next token, and for up to max_rows - S
    /// of the slots (the greedy ones, in turn) also the proposal its MTP block made: the window verifies both at once.
    /// A slot whose proposal the main model confirms moves two tokens in the window.  The proposals for the next window
    /// come right after it, from the hidden states the window just produced (the first one of a slot from the state its
    /// prompt left).
    void window_mtp() {
        std::vector<int> act;
        for (int b = 0; b < (int) slots_.size(); ++b)
            if (slots_[(size_t) b].active) act.push_back(b);
        const int S = (int) act.size();
        if (S == 0) return;
        // who verifies a proposal this window: the greedy slots in turn, as many as fit beside one row per slot
        const int room = proposals_->max_rows() - S;
        std::vector<char> cand((size_t) S, 0);
        int nc = 0;
        for (int k = 0; k < S && nc < room; ++k) {
            const int i = (mtp_turn_ + k) % S;
            if (!slots_[(size_t) act[(size_t) i]].smp.needs_logits()) { cand[(size_t) i] = 1; ++nc; }
        }
        ++mtp_turn_;
        // a candidate without a proposal gets its first one from the state its last row left
        std::vector<ProposalHooks::Seed> first;
        std::vector<int> first_of;
        for (int i = 0; i < S; ++i) {
            Slot& sl = slots_[(size_t) act[(size_t) i]];
            if (cand[(size_t) i] && !sl.draft_ready) {
                Session& ss = *sess_[(size_t) act[(size_t) i]];
                first.push_back({act[(size_t) i], sl.x, (int64_t) ss.held().size(),
                                 ss.seed()});
                first_of.push_back(i);
            }
        }
        if (!first.empty()) {
            proposals_->drafts_for(first.data(), (int) first.size());
            for (size_t k = 0; k < first.size(); ++k) {
                Slot& sl = slots_[(size_t) act[(size_t) first_of[k]]];
                sl.draft = proposals_->draft_pick((int) k);
                sl.draft_ready = true;
            }
        }
        std::vector<Row> gr((size_t) S);
        std::vector<int> row0((size_t) S);
        int T = 0;
        for (int i = 0; i < S; ++i) {
            const Slot& sl = slots_[(size_t) act[(size_t) i]];
            gr[(size_t) i] = {act[(size_t) i], {sl.x, sl.draft}, cand[(size_t) i] ? 2 : 1};
            row0[(size_t) i] = T;
            T += gr[(size_t) i].n;
        }
        std::vector<int32_t> picks((size_t) T, 0);
        proposals_->window(gr.data(), S, picks.data());
        // the picks: emit, decide how many rows each slot keeps
        std::vector<int> keep((size_t) S, 1);
        std::vector<int32_t> last((size_t) S, 0);
        std::vector<char> alive((size_t) S, 0);
        for (int i = 0; i < S; ++i) {
            const int b = act[(size_t) i];
            Slot& sl = slots_[(size_t) b];
            Session& ss = *sess_[(size_t) b];
            const int n = gr[(size_t) i].n, r0 = row0[(size_t) i];
            int y0 = picks[(size_t) r0];
            if (sl.smp.needs_logits()) {
                int pk = -1;   // B-TOPK (SLENDER_Q36_BATCH_TOPK=1): the row's draw from the device's candidates
                if (batch_topk() && sample_gpu(ss, sl.smp, sl.hist, sl.rng, pk, r0)) y0 = pk;
                else {
                    ss.logits(r0, lg_.data(), (int64_t) lg_.size());
                    y0 = sample(lg_, sl.smp, sl.hist, sl.rng);
                }
            }
            bool two = n == 2 && y0 == sl.draft && !is_eos(y0) && !sl.stop && sl.produced + 2 <= sl.max_new &&
                       ss.held().size() + 3 <= (size_t) capacity();   // (the cell of the slot's next token)
            if (n == 2) { ++sl.offered; if (two) ++sl.accepted; }
            keep[(size_t) i] = two ? 2 : 1;
            bool done = false;
            int y = y0;
            for (int j = 0; j < keep[(size_t) i]; ++j) {
                if (j == 1) y = picks[(size_t) (r0 + 1)];
                std::printf("BT %d %d\n", b, y);
                ++sl.produced;
                sl.hist.push_back(y);
                ss.held().push_back((int32_t) y);   // (the cell the row fed: the slot's own conversation)
                const char* fin = is_eos(y) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                                  : ss.held().size() + j + 2 > (size_t) capacity() ? "length" : nullptr;
                if (fin) {
                    std::printf("BDONE %d %lld %s %.1f\n", b, (long long) sl.produced, fin, ms_since(sl.t0));
                    if (sl.offered > 0)
                        std::fprintf(stderr, "slenderengine batch: slot %d: %lld of %lld MTP proposals accepted\n", b, sl.accepted,
                                     sl.offered);
                    sl.active = false;
                    --n_active_;
                    done = true;
                    break;
                }
            }
            last[(size_t) i] = y;
            alive[(size_t) i] = !done;
            if (!done) sl.x = y;
        }
        proposals_->commit(gr.data(), keep.data(), S);
        // the hidden state after each slot's last kept row (the seed of a later first proposal), and the next proposals
        std::vector<ProposalHooks::Seed> nx;
        std::vector<int> nx_of, nx_last;
        for (int i = 0; i < S; ++i) {
            const int b = act[(size_t) i];
            Session& ss = *sess_[(size_t) b];
            const int r0 = row0[(size_t) i];
            proposals_->keep_seed(b, r0 + keep[(size_t) i] - 1);
            Slot& sl = slots_[(size_t) b];
            sl.draft_ready = false;
            if (!alive[(size_t) i] || !cand[(size_t) i]) continue;
            const size_t p_new = ss.held().size();   // commit moved it: the cell of the token the next window feeds
            if (keep[(size_t) i] == 2) {
                nx.push_back({b, sl.draft, (int64_t) p_new - 1, proposals_->seed_at(b, r0)});
                nx.push_back({b, last[(size_t) i], (int64_t) p_new, proposals_->seed_at(b, r0 + 1)});
                nx_last.push_back((int) nx.size() - 1);
            } else {
                nx.push_back({b, last[(size_t) i], (int64_t) p_new, proposals_->seed_at(b, r0)});
                nx_last.push_back((int) nx.size() - 1);
            }
            nx_of.push_back(i);
        }
        std::fflush(stdout);
        if (!nx.empty()) {
            // (more rows than the window holds: the proposals come in two calls)
            for (size_t at = 0, k = 0; at < nx.size();) {
                size_t take = std::min<size_t>(nx.size() - at, (size_t) proposals_->max_rows());
                while (take > 0 && at + take < nx.size() && nx[at + take].session == nx[at + take - 1].session) --take;   // a slot's rows together
                proposals_->drafts_for(nx.data() + at, (int) take);
                for (; k < nx_last.size() && (size_t) nx_last[k] < at + take; ++k) {
                    Slot& sl = slots_[(size_t) act[(size_t) nx_of[k]]];
                    sl.draft = proposals_->draft_pick((int) (nx_last[k] - (int) at));
                    sl.draft_ready = true;
                }
                at += take;
            }
        }
    }

    /// One token of every active slot, no proposals.
    void window_plain() {
        std::vector<Row> rows;
        for (int b = 0; b < (int) slots_.size(); ++b)
            if (slots_[(size_t) b].active) rows.push_back({b, {slots_[(size_t) b].x, 0}, 1});
        if (rows.empty()) return;
        // One window: every session's own row, in slot order (the engine's step_rows).  The picks are per row and
        // belong to the window, so they are read from the session that ran it - not from each row's own session.
        Session& win = *sess_[rows[0].session];
        win.step(rows.data(), (int) rows.size());
        for (size_t r = 0; r < rows.size(); ++r) {
            const int b = rows[r].session;
            Slot& sl = slots_[(size_t) b];
            Session& ss = *sess_[(size_t) b];
            if (batch_mtp_) proposals_->keep_seed(b, (int) r);   // (the hidden state a later first proposal starts from)
            sl.draft_ready = false;
            int y;
            if (sl.smp.needs_logits()) {
                int pk = -1;
                if (batch_topk() && sample_gpu(ss, sl.smp, sl.hist, sl.rng, pk, (int) r)) y = pk;
                else {
                    win.logits((int) r, lg_.data(), (int64_t) lg_.size());
                    y = sample(lg_, sl.smp, sl.hist, sl.rng);
                }
            } else {
                y = win.pick((int) r);
            }
            std::printf("BT %d %d\n", b, y);
            ++sl.produced;
            sl.hist.push_back(y);
            ss.held().push_back((int32_t) y);   // (the cell the window fed: the conversation this slot holds)
            const char* fin = is_eos(y) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                              : ss.held().size() + 1 > (size_t) capacity() ? "length" : nullptr;
            if (fin) {
                std::printf("BDONE %d %lld %s %.1f\n", b, (long long) sl.produced, fin, ms_since(sl.t0));
                sl.active = false;
                --n_active_;
            } else {
                sl.x = y;
            }
        }
        std::fflush(stdout);
    }

    /// The length of session `ss`'s held tokens when they are a proper start of `ids` with the same pictures, else 0.
    size_t match_len(Session& ss, const std::vector<int32_t>& ids, const std::vector<PictureRef>& imgs) const {
        const std::vector<int32_t>& live = ss.held();
        const size_t L = live.size();
        if (L == 0 || L >= ids.size() || !std::equal(live.begin(), live.end(), ids.begin())) return 0;
        std::vector<PictureRef> in_live;
        for (const PictureRef& k : ss.held_pictures()) {
            if (k.cell + k.n <= (int64_t) L) in_live.push_back(k);
            else if (k.cell < (int64_t) L) return 0;   // the held tokens end inside a picture
        }
        return in_live == imgs ? L : 0;
    }

    /// The session a request alone takes: the one holding the longest start of its prompt, else an empty one, else the
    /// least recently used (never a decoding slot).
    int pick_session(const std::vector<int32_t>& ids, const std::vector<PictureRef>& imgs) {
        int best = -1, free_empty = -1, lru = -1;
        size_t bl = 0;
        for (int i = 0; i < (int) sess_.size(); ++i) {
            Session& ss = *sess_[(size_t) i];
            if (ss.busy()) continue;
            const size_t l = match_len(ss, ids, imgs);
            if (l > bl) { bl = l; best = i; }
            if (ss.held().empty() && free_empty < 0) free_empty = i;
            if (lru < 0 || ss.stamp() < sess_[(size_t) lru]->stamp()) lru = i;
        }
        return best >= 0 ? best : free_empty >= 0 ? free_empty : lru;
    }

    /// The device's candidates for a row's draw (TD1, SLENDER_Q36_GPU_TOPK / SLENDER_Q36_BATCH_TOPK): the same
    /// candidates, order and draw as sample() on the whole row.  false: the caller reads the row.
    bool sample_gpu(Session& ss, const Sampling& s, const std::vector<int32_t>& hist, std::mt19937_64& rng, int& pick,
                    int row) {
        if (s.repeat < 1.f || s.freq < 0.f || s.present < 0.f) return false;
        const int n = (int) be_.vocab();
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
        std::vector<std::pair<int, float>> cands;   // (token id, logit), highest first
        std::vector<float> pv;
        if (!ss.topk(row, K, cands, pid.data(), P, pv) || (int) cands.size() < kk) return false;
        std::vector<std::pair<float, int>> c;
        c.reserve((size_t) K + P);
        auto penalized = [&](int id) { return std::binary_search(pid.begin(), pid.end(), id); };   // (pid ascending: a map's order)
        for (const auto& [id, v] : cands) {
            if (penalized(id)) continue;   // its penalized logit below
            c.push_back({v, id});
        }
        for (int j = 0; j < P && j < (int) pv.size(); ++j) {   // apply_penalties' arithmetic on the raw logit
            float v = pv[(size_t) j];
            if (s.repeat != 1.f) v = v > 0 ? v / s.repeat : v * s.repeat;
            v -= (float) pc[(size_t) j] * s.freq + s.present;
            c.push_back({v, pid[(size_t) j]});
        }
        std::sort(c.begin(), c.end(), [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        if (c.empty()) return false;
        if (s.temperature <= 0.f) { pick = c[0].second; return true; }
        const int m = std::min<int>(kk, (int) c.size());
        std::vector<int> idx((size_t) m);
        std::vector<float> v((size_t) m);
        for (int i = 0; i < m; ++i) { idx[(size_t) i] = c[(size_t) i].second; v[(size_t) i] = c[(size_t) i].first; }
        pick = draw_cands(idx, v, s, rng);
        return true;
    }

    /// Q16 (SLENDER_Q36_LOOKUP=D): the drafts copied from the request's own context - the tokens that followed the
    /// latest earlier occurrence of its last n tokens, n = SLENDER_Q36_LOOKUP_N (4) down to 2.
    std::vector<int32_t> lookup_drafts(const std::vector<int32_t>& ctx, int d) const {
        std::vector<int32_t> out;
        if (d <= 0 || ctx.size() < 3) return out;
        static const int max_n = [] { const char* v = std::getenv("SLENDER_Q36_LOOKUP_N"); return v ? std::max(2, std::atoi(v)) : 4; }();
        for (int n = std::min<int>(max_n, (int) ctx.size() - 1); n >= 2 && out.empty(); --n) {
            const size_t last = ctx.size() - (size_t) n;
            for (size_t at = last; at-- > 0;) {   // the latest earlier occurrence of the last n tokens
                if (!std::equal(ctx.begin() + (long) at, ctx.begin() + (long) (at + (size_t) n), ctx.begin() + (long) last)) continue;
                for (int i = 0; i < d && at + (size_t) n + (size_t) i < last; ++i) out.push_back(ctx[at + (size_t) n + (size_t) i]);
                break;
            }
        }
        return out;
    }

    /// The prompt read: `n` tokens from the session's position; the sink's answer decides whether to go on.
    int64_t prefill(Session& ss, const int32_t* ids, int64_t n, ChunkSink& sink) {
        return ss.prefill(ids, n, sink) ? n : 0;
    }

    /// One request off a control line: the prompt of its ids is read into a session's state, then its tokens are
    /// written as the answer.  GEN / GENI alone (with the MTP block's speculative steps, the lookup drafts and the
    /// request's checkpoint); BGEN / BGENI <slot> into a batch slot, whose tokens then come as BT lines.
    void request(const std::string& line) {
        const bool adm = line[0] == 'B';
        const bool geni = line.rfind(adm ? "BGENI " : "GENI ", 0) == 0;
        if (!adm && !geni && line.rfind("GEN ", 0) != 0) {
            std::printf("ERR expected: GEN <max_new> [key=value ...] <id,id,...> or GENI <max_new> [keys] <file> <id,id,...>\n");
            std::fflush(stdout);
            return;
        }
        char* p = const_cast<char*>(line.c_str()) + (adm ? (geni ? 6 : 5) : (geni ? 5 : 4));
        int slot = -1;
        if (adm) {
            char* e1 = nullptr;
            const long b = std::strtol(p, &e1, 10);
            p = e1;
            slot = (int) b;
            if (e1 == line.c_str() || b < 0 || b >= (long) slots_.size() || slots_[(size_t) b].active || slots_.size() < 2) {
                std::printf("ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", slots_.size() < 2 ? 0 : (int) slots_.size());
                std::fflush(stdout);
                return;
            }
        }
        long long max_new = std::strtoll(p, &p, 10);
        Sampling smp;
        std::vector<uint64_t> img_keys;
        for (;;) {
            while (*p == ' ') ++p;
            const char* st0 = p;
            while (*p && *p != ' ') ++p;
            const std::string tk(st0, (size_t) (p - st0));
            const size_t eq = tk.find('=');
            if (tk.empty() || eq == std::string::npos) { p = const_cast<char*>(st0); break; }
            const std::string key = tk.substr(0, eq);
            const char* v = tk.c_str() + eq + 1;
            if (key == "temperature") smp.temperature = std::strtof(v, nullptr);
            else if (key == "top_p") smp.top_p = std::strtof(v, nullptr);
            else if (key == "top_k") smp.top_k = std::atoi(v);
            else if (key == "min_p") smp.min_p = std::strtof(v, nullptr);
            else if (key == "penalty_last_n") smp.last_n = std::atoi(v);
            else if (key == "penalty_repeat") smp.repeat = std::strtof(v, nullptr);
            else if (key == "penalty_freq") smp.freq = std::strtof(v, nullptr);
            else if (key == "penalty_present") smp.present = std::strtof(v, nullptr);
            else if (key == "seed") smp.seed = std::strtoull(v, nullptr, 10);
            else if (key == "img_keys") {
                const char* q = v;
                img_keys.clear();
                while (*q) {
                    char* qe = nullptr;
                    const unsigned long long x = std::strtoull(q, &qe, 16);
                    if (qe == q) { img_keys.clear(); break; }
                    img_keys.push_back((uint64_t) x);
                    q = *qe == ',' ? qe + 1 : qe;
                    if (*qe != ',' && *qe != '\0') { img_keys.clear(); break; }
                }
            }
        }
        std::string emb;
        if (geni) {
            while (*p == ' ') ++p;
            const char* e = p;
            while (*e && *e != ' ') ++e;
            emb.assign(p, (size_t) (e - p));
            p = const_cast<char*>(e);
        }
        std::vector<int32_t> ids = slender::runtime::parse_ids(p);
        if (max_new < 1 || ids.empty() || (geni && emb.empty())) {
            std::printf("ERR bad request: max_new or the ids\n");
            std::fflush(stdout);
            return;
        }
        if (geni && (sess_.empty() || sess_[0]->pictures() == nullptr)) {
            std::printf("ERR this engine was started without --vision\n");
            std::fflush(stdout);
            return;
        }
        if ((int64_t) ids.size() + max_new > capacity()) {
            std::printf("ERR prompt (%zu tokens) + max_new (%lld) exceeds the context (%lld)\n", ids.size(), max_new,
                        (long long) capacity());
            std::fflush(stdout);
            return;
        }
        bool bad = false;
        for (int32_t t : ids) bad |= t < 0 || t >= (int32_t) be_.vocab();
        if (bad) { std::printf("ERR a token id is outside the vocabulary\n"); std::fflush(stdout); return; }
        // A STOP that arrived between two requests is stale, and it belongs to the request that is over: the server
        // sends one whenever a consumer stops early (a stop token ends a reply, so gen.close() STOPs the engine as a
        // matter of course), and the reader thread stores it with no request to end.  Left set, the next request's
        // first token ended the answer as "cancel" - one token, finish_reason "length": Inkling 2's Turn 2 after Turn
        // 1 ended on <|content_model_end_sampling|>.  This is the reset src/program/generate.cpp does before it reads
        // a request (`stop_req.store(false); // a STOP that arrived between requests is stale`).
        stop_.store(false);
        // ---- the session: the held state continues when the request extends it (the recurrent state cannot step back)
        const int s = adm ? slot : pick_session(ids, {});
        Session& ss = *sess_[(size_t) s];
        if (geni) {
            if (PictureHooks* ph = ss.pictures()) {
                const std::string ve = ph->load_expand(emb, ids, img_keys);
                if (!ve.empty()) { std::printf("ERR %s\n", ve.c_str()); std::fflush(stdout); return; }
                if ((int64_t) ids.size() >= capacity()) {
                    ph->clear();
                    std::printf("ERR prompt (%zu tokens) + max_new (%lld) exceeds the context (%lld)\n", ids.size(), max_new,
                                (long long) capacity());
                    std::fflush(stdout);
                    return;
                }
                if ((int64_t) ids.size() + max_new > capacity()) {
                    max_new = (long long) (capacity() - (int64_t) ids.size());
                }
            }
        } else if (PictureHooks* ph = ss.pictures()) {
            ph->clear();
        }
        size_t reuse = match_len(ss, ids, ss.held_pictures());
        if (adm) {   // another session holding more of this prompt (the conversation was read alone): copy its state
            int src = -1;
            size_t best = reuse;
            for (int i = 0; i < (int) sess_.size(); ++i) {
                if (i == s || sess_[(size_t) i]->busy()) continue;
                const size_t l = match_len(*sess_[(size_t) i], ids, sess_[(size_t) i]->held_pictures());
                if (l > best) { best = l; src = i; }
            }
            if (src >= 0 && be_.copy_session(src, s)) {
                ss.held() = sess_[(size_t) src]->held();
                ss.held_pictures() = sess_[(size_t) src]->held_pictures();
                reuse = best;
            }
        }
        // SLENDER_Q36_CKPT: the checkpoint holds a longer start of this prompt than the held tokens
        const bool ck = checkpoints_ != nullptr && !adm && !geni && slots_.size() == 1 && ss.held_pictures().empty();
        bool from_ck = false;
        if (ck) {
            if (const std::vector<int32_t>* cl = checkpoints_->live(s);
                cl && cl->size() > reuse && cl->size() < ids.size() && std::equal(cl->begin(), cl->end(), ids.begin())) {
                reuse = cl->size();
                from_ck = true;
            }
        }
        if (from_ck) {
            checkpoints_->restore(s, ids.data(), (int64_t) reuse);
            ss.held().assign(ids.begin(), ids.begin() + (long) reuse);
        } else if (ck) {
            if (const std::vector<int32_t>* cl = checkpoints_->live(s); cl && reuse < cl->size())
                checkpoints_->drop(s);   // this read rewrites cells the checkpoint stands on
        }
        if (reuse == 0) {
            ss.reset();
            ss.held().clear();
            ss.held_pictures().clear();
        }
        const auto t0 = Clock::now();
        const int64_t fresh = (int64_t) (ids.size() - reuse);
        bool cancelled = false;
        int64_t done_before = 0;   // a split read (the checkpoint): the first part's tokens
        auto on_chunk = [&](int64_t done_part) -> bool {
            const int64_t done = done_before + done_part;
            std::printf("PP %lld %lld %.0f %.1f\n", (long long) done, (long long) fresh, ms_since(t0),
                        (double) done / std::max(1e-9, ms_since(t0) / 1000.0));
            std::fflush(stdout);
            if (n_active_ > 0 && done < fresh) {
                poll_control();
                // the slots decoding go on between a read's chunks (the last chunk's
                for (int w = 0; w < o_.read_windows && n_active_ > 0; ++w) window();   // logits must stay for the first token)
            } else {
                poll_control();
            }
            if (stop_.load() && done < fresh) { cancelled = true; return false; }
            return true;
        };
        struct Sink final : ChunkSink {
            explicit Sink(std::function<bool(int64_t)> fn) : f(std::move(fn)) {}
            std::function<bool(int64_t)> f;
            bool on_chunk(int64_t done) override { return f(done); }
        } sink(on_chunk);
        const int64_t ck_at = ck ? checkpoints_->cut(s, ids.data(), (int64_t) ids.size(), (int64_t) reuse) : -1;
        int64_t got;
        if (ck_at > 0 && checkpoints_->inline_cut()) {   // one read; the checkpoint taken inside it
            checkpoints_->arm(s, ck_at, ids.data());
            got = prefill(ss, ids.data() + reuse, fresh, sink);
            if (!checkpoints_->taken()) checkpoints_->drop(s);
            checkpoints_->disarm(s);
        } else if (ck_at > 0) {
            got = prefill(ss, ids.data() + reuse, ck_at - (int64_t) reuse, sink);
            if (got == ck_at - (int64_t) reuse && !cancelled) {
                checkpoints_->save(s, ids.data(), ck_at);
                done_before = got;
                got += prefill(ss, ids.data() + ck_at, (int64_t) ids.size() - ck_at, sink);
            }
        } else {
            got = prefill(ss, ids.data() + reuse, fresh, sink);
        }
        if (from_ck)
            std::fprintf(stderr, "slenderengine serve: continued from the prompt checkpoint (%zu tokens)\n", reuse);
        ss.held().insert(ss.held().end(), ids.begin() + (long) reuse, ids.begin() + (long) reuse + (long) got);
        // (the pictures a cancelled read cut in two cannot be continued: the next read starts over)
        if (cancelled) {
            ss.held().clear();
            ss.held_pictures().clear();
        }
        const double prompt_ms = ms_since(t0);
        if (cancelled) {
            std::printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0 0 0 0.0 %lld 0\n", ids.size(), prompt_ms, reuse,
                        (long long) got);
            if (adm) std::printf("BADM %d 0\n", slot);
            std::fflush(stdout);
            return;
        }
        std::mt19937_64 rng(smp.seed);
        // #4590: the penalties count the reply's tokens (and the fed-back last prompt token), not the prompt
        static const bool pen_prompt = slender::kernels::penalty_counts_prompt(std::getenv("SLENDER_PENALTY_PROMPT"));
        std::vector<int32_t> hist = slender::runtime::penalty_history_start(ids, pen_prompt);
        const auto d0 = Clock::now();
        long long produced = 0, offered = 0, accepted = 0;
        const char* finish = "length";
        // greedy requests alone with the MTP block: speculative steps of drafts (verified, so the text is the greedy
        // text); sampled ones, and requests beside others, one token at a time
        static const bool spec_sampled = [] {
            const char* v = std::getenv("SLENDER_Q36_SPEC_SAMPLED");
            return !(v && v[0] == '0');
        }();
        const bool spec = proposals_ != nullptr && proposals_->drafts() > 0 && (!smp.needs_logits() || spec_sampled) && !adm;
        static const int lookup_d = [] { const char* v = std::getenv("SLENDER_Q36_LOOKUP"); return v ? std::max(0, std::atoi(v)) : 0; }();
        const bool lookup = lookup_d > 0 && !spec && !adm && (!smp.needs_logits() || spec_sampled) && proposals_ != nullptr;
        std::vector<int32_t> ctx_toks;   // Q16: the prompt and the answer so far (the drafts' source)
        if (lookup) ctx_toks = ids;
        bool have_nx = false;   // nx is a spec step's draw already (not the logits' next draw)
        std::vector<float> lg_row((size_t) be_.vocab());
        std::vector<int32_t> fix, drafts;
        int32_t picks[16];
        int nx = smp.needs_logits() ? -1 : ss.pick(0);
        if (adm) {
            if (smp.needs_logits()) {
                ss.logits(0, lg_.data(), (int64_t) lg_.size());
                nx = sample(lg_, smp, hist, rng);
            }
            std::printf("T %d\n", nx);
            ++produced;
            hist.push_back(nx);
            const char* fin = is_eos(nx) ? "stop" : stop_.load() ? "cancel" : max_new <= 1 ? "length"
                              : ss.position() + 1 > capacity() ? "length" : nullptr;
            const bool cont = fin == nullptr;
            std::printf("DONE %lld %zu %.1f %.1f %s 0 0 %zu 0 0 0 0 0.0 %lld 0\n", produced, ids.size(), prompt_ms,
                        ms_since(d0), cont ? "length" : fin, reuse, (long long) fresh);
            if (cont) {
                Slot& sl = slots_[(size_t) slot];
                sl = Slot{};
                sl.active = true;
                sl.x = nx;
                sl.produced = 1;
                sl.max_new = max_new;
                sl.smp = smp;
                sl.rng = rng;
                sl.hist = hist;
                sl.t0 = Clock::now();
                ss.held().push_back((int32_t) nx);
                ++n_active_;
            }
            std::printf("BADM %d %d\n", slot, cont ? 1 : 0);
            std::fflush(stdout);
            std::fprintf(stderr, "slenderengine batch: slot %d takes a prompt of %zu tokens = %zu reused + %lld read in %.0f ms (%.1f "
                         "tok/s)%s\n", slot, ids.size(), reuse, (long long) fresh, prompt_ms,
                         prompt_ms > 0 ? 1000.0 * (double) fresh / prompt_ms : 0.0, cont ? "" : ", done at once");
            return;
        }
        // TD0 (SLENDER_Q36_HOST_TIMING=1): the host part of a token, timed
        static const bool host_timing = std::getenv("SLENDER_Q36_HOST_TIMING") != nullptr;
        static const bool gpu_topk = [] { const char* v = std::getenv("SLENDER_Q36_GPU_TOPK"); return !(v && v[0] == '0'); }();
        double tm_wait = 0, tm_copy = 0, tm_samp = 0, tm_emit = 0, tm_proc = 0;
        double w0_copy = 0, w0_samp = 0;   // (W0: the speculative path's draws)
        long long tm_n = 0, tm_gpu = 0;
        for (;;) {
            if (smp.needs_logits() && !have_nx) {
                auto t0p = Clock::now();
                if (host_timing) {
                    be_.sync();
                    tm_wait += ms_since(t0p);
                    t0p = Clock::now();
                }
                int pk = -1;
                if (gpu_topk && sample_gpu(ss, smp, hist, rng, pk, 0)) {
                    nx = pk;
                    ++tm_gpu;
                    if (host_timing) tm_copy += ms_since(t0p);
                } else {
                    ss.logits(0, lg_.data(), (int64_t) lg_.size());
                    if (host_timing) { tm_copy += ms_since(t0p); t0p = Clock::now(); }
                    nx = sample(lg_, smp, hist, rng);
                    if (host_timing) tm_samp += ms_since(t0p);
                }
                ++tm_n;
            }
            have_nx = false;
            auto emit = [&](int t) {   // false: the answer ends here
                const auto te = Clock::now();
                std::printf("T %d\n", t);
                std::fflush(stdout);
                if (host_timing) tm_emit += ms_since(te);
                ++produced;
                hist.push_back(t);
                if (is_eos(t)) { finish = "stop"; return false; }
                if (produced >= max_new) return false;
                if (stop_.load()) { finish = "cancel"; return false; }
                return true;
            };
            if (!emit(nx)) break;
            if (n_active_ > 0) window();
            if (lookup) ctx_toks.push_back(nx);
            if (lookup && n_active_ == 0 && ss.position() + lookup_d + 1 <= capacity()) {
                drafts = lookup_drafts(ctx_toks, lookup_d);
                std::function<int(int)> draw;
                if (smp.needs_logits())
                    draw = [&](int r) {
                        std::vector<int32_t> h2 = hist;
                        for (int i = 0; i < r; ++i) h2.push_back(drafts[(size_t) i]);
                        ss.logits(r, lg_row.data(), (int64_t) lg_row.size());
                        return sample(lg_row, smp, h2, rng);
                    };
                const int a = proposals_->verify_drafts(s, nx, drafts, picks, &stop_, smp.needs_logits() ? &draw : nullptr);
                offered += (long long) drafts.size();
                accepted += a;
                ss.held().push_back(nx);
                for (int i = 0; i < a; ++i) ss.held().push_back(drafts[(size_t) i]);
                bool ended = false;
                for (int i = 0; i < a && !ended; ++i) {
                    if (!emit(drafts[(size_t) i])) ended = true;
                    ctx_toks.push_back(drafts[(size_t) i]);
                }
                if (ended) break;
                nx = picks[a];
                have_nx = smp.needs_logits();
                continue;
            }
            if (spec && n_active_ == 0 && ss.position() + proposals_->drafts() + 1 <= capacity()) {
                std::function<int(int)> draw;
                if (smp.needs_logits())
                    draw = [&](int r) {   // row r follows x and drafts 0 .. r - 1: they join the penalty history
                        std::vector<int32_t> h2 = hist;
                        for (int i = 0; i < r; ++i) h2.push_back(drafts[(size_t) i]);
                        const auto w0t0 = Clock::now();
                        int pk = -1;   // WS1 (SLENDER_Q36_SPEC_TOPK=1): the row's draw from the device's candidates
                        static const bool spec_topk = [] { const char* v = std::getenv("SLENDER_Q36_SPEC_TOPK"); return !(v && v[0] == '0'); }();
                        if (spec_topk && sample_gpu(ss, smp, h2, rng, pk, r)) {
                            w0_copy += ms_since(w0t0);
                            return pk;
                        }
                        ss.logits(r, lg_row.data(), (int64_t) lg_row.size());
                        w0_copy += ms_since(w0t0);
                        const auto w0t1 = Clock::now();
                        const int w0tk = sample(lg_row, smp, h2, rng);
                        w0_samp += ms_since(w0t1);
                        return w0tk;
                    };
                const int a = proposals_->speculate(s, nx, fix, drafts, picks, &stop_, smp.needs_logits() ? &draw : nullptr);
                offered += proposals_->drafts() - proposals_->skipped();   // (M6: drafts not run are not offered)
                accepted += a;
                // the state now holds x and every accepted draft, whether or not the answer ends inside them
                ss.held().push_back(nx);
                for (int i = 0; i < a; ++i) ss.held().push_back(drafts[(size_t) i]);
                fix.assign(drafts.begin(), drafts.begin() + a);
                bool ended = false;
                for (int i = 0; i < a && !ended; ++i)
                    if (!emit(drafts[(size_t) i])) ended = true;
                if (ended) break;
                nx = picks[a];
                have_nx = smp.needs_logits();
                continue;
            }
            if (ss.position() + 1 > capacity()) break;
            const Row one{s, {nx, 0}, 1};   // (the request's own session: a window row carries its session)
            const auto tp = Clock::now();
            ss.step(&one, 1);
            if (host_timing) tm_proc += ms_since(tp);
            ss.held().push_back(nx);
            fix.clear();
            if (!smp.needs_logits()) nx = ss.pick(0);
        }
        const double decode_ms = ms_since(d0);
        std::printf("DONE %lld %zu %.1f %.1f %s %lld %lld %zu 0 0 0 0 0.0 %lld 0\n", produced, ids.size(), prompt_ms,
                    decode_ms, finish, accepted, offered, reuse, (long long) fresh);
        std::fflush(stdout);
        std::fprintf(stderr, "slenderengine serve: session %d: prompt %zu tokens = %zu reused + %lld read in %.0f ms (%.1f tok/s), "
                     "%lld generated in %.0f ms (%.1f tok/s), drafts accepted %lld of %lld (%s)\n", s, ids.size(), reuse,
                     (long long) fresh, prompt_ms, prompt_ms > 0 ? 1000.0 * (double) fresh / prompt_ms : 0.0, produced,
                     decode_ms, decode_ms > 0 ? 1000.0 * (double) produced / decode_ms : 0.0, accepted, offered, finish);
        if (proposals_ && proposals_->draft_pmin() > 0) {   // M6
            long long skipped = 0, total = 0;
            proposals_->draft_stats(skipped, total);
            std::fprintf(stderr, "slenderengine: DRAFT_PMIN %.3f skipped %lld of %lld drafts\n",
                         (double) proposals_->draft_pmin(), skipped, total);
            proposals_->reset_draft_stats();
        }
        if (host_timing && produced > 0)
            std::fprintf(stderr, "slenderengine: host timing over %lld tokens (%lld sampled, %lld from device candidates), ms a token: "
                         "process %.3f, wait for the backend %.3f, logits copy %.3f, sample %.3f, emit %.3f; total decode %.3f\n",
                         produced, tm_n, tm_gpu, tm_proc / produced, tm_wait / produced, tm_copy / produced, tm_samp / produced,
                         tm_emit / produced, decode_ms / produced);
        (void) w0_copy;
        (void) w0_samp;
    }

    ModelBackend& be_;
    ServeOpts o_;
    std::vector<int32_t> eos_ids_;
    
    std::vector<Session*> sess_;
    std::vector<Slot> slots_;
    int n_active_ = 0;
    std::vector<float> lg_;
    int mtp_turn_ = 0;
    bool batch_mtp_ = false;
    ProposalHooks* proposals_ = nullptr;
    CheckpointHooks* checkpoints_ = nullptr;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::string> lines_;
    std::atomic<bool> stop_{false};
    bool eof_ = false;
};

}  // namespace

ServeOpts parse_serve_opts(int argc, char** argv) {
    ServeOpts o;
    o.model = model_path(argc, argv);
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "--batch" || a == "--slots") && i + 1 < argc) o.slots = std::max(1, std::atoi(argv[++i]));
        else if (a == "--batch-mtp") o.batch_mtp = true;
        else if (a == "--eos-ids" && i + 1 < argc) { o.eos_ids = parse_ids(argv[++i]); o.ignore_eos = false; }
        else if (a == "--stop-eos") { o.ignore_eos = false; }
        else if (a == "--ignore-eos") { o.ignore_eos = true; o.eos_ids.clear(); }
    }
    if (const char* v = std::getenv("SLENDER_Q36_READ_WINDOWS")) o.read_windows = std::max(0, std::min(64, std::atoi(v)));
    return o;
}

int run_serve(ModelBackend& be, const ServeOpts& o) {
    Serve sv(be, o);
    return sv.run();
}

}  // namespace slender::runtime
