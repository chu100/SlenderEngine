#include "session.hpp"
#include "env.hpp"
#include "exl3_pack.hpp"
#include "win_compat.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <filesystem>
#include <limits>
#include <random>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "fnx_ns.hpp"
namespace FNX_NS {

namespace {
constexpr int LOOKUP_N = 3;   // n-gram length of the lookup drafts
constexpr int LOOKUP_MIN = 3;   // the fewest lookup drafts a round offers (Session::lookup)
constexpr size_t PARK_MIN = 1024;   // a conversation shorter than this is read again rather than parked
constexpr size_t ROOT_MIN = 1024;   // a first message (system prompt and tools) this long is parked on its own
// ... when it is a system or developer message (the role token after <|im_start|>): what other conversations share. A
// first user message stays with its conversation (copying it on its own cost 2 s of a 114k read)
constexpr int ROLE_SYSTEM = 8678, ROLE_DEVELOPER = 33259;
// a parked first message carries checkpoints this far apart inside it: a prompt whose first message changes near its
// end (pi's system prompt ends with the AGENTS.md files) starts from the last one before the change
constexpr size_t ROOT_STEP = 4096;
// a live conversation cut back by at least this many tokens is parked first, however much the new prompt shares
constexpr size_t DROP_PARK_MIN = 2048;
constexpr size_t MAX_CKPTS = 6;     // checkpoints kept per conversation
double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
}  // namespace

double Dist::prob(int id) const {
    for (size_t i = 0; i < ids.size(); ++i)
        if (ids[i] == id) return p[i];
    return 0.0;
}

Dist make_dist(const std::vector<std::pair<float, int>>& cand, const Sampling& s) {
    const int k = (s.top_k <= 0 || s.top_k > (int) cand.size()) ? (int) cand.size() : s.top_k;
    int keep = k;
    const double mx = cand[0].first;
    if (s.top_p < 1.f) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += std::exp((double) cand[i].first - mx);
        double cum = 0.0;
        for (int i = 0; i < k; ++i) {
            cum += std::exp((double) cand[i].first - mx) / sum;
            if (cum >= (double) s.top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    if (s.min_p > 0.f) {
        const float thresh = cand[0].first + std::log(s.min_p);
        for (int i = 1; i < keep; ++i)
            if (cand[i].first < thresh) {
                keep = i;
                break;
            }
    }
    Dist d;
    const double inv_t = 1.0 / s.temperature, smx = cand[0].first * inv_t;
    double sum = 0.0;
    for (int i = 0; i < keep; ++i) {
        d.ids.push_back(cand[i].second);
        d.p.push_back(std::exp(cand[i].first * inv_t - smx));
        sum += d.p.back();
    }
    for (double& v : d.p) v /= sum;
    return d;
}

int draw(const Dist& d, double u) {
    double cum = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        cum += d.p[i];
        if (u < cum) return d.ids[i];
    }
    return d.ids.back();
}

namespace {
// each penalized token once with its count among the last n of seq
std::vector<std::pair<int, int>> window_counts(const std::vector<int>& seq, int n) {
    std::vector<std::pair<int, int>> out;
    const size_t start = seq.size() > (size_t) n ? seq.size() - n : 0;
    for (size_t i = start; i < seq.size(); ++i) {
        if (seq[i] >= Engine::IMAGE_TOK) continue;   // image cells are not vocabulary tokens
        auto it = std::find_if(out.begin(), out.end(), [&](const std::pair<int, int>& c) { return c.first == seq[i]; });
        if (it == out.end()) out.emplace_back(seq[i], 1);
        else ++it->second;
    }
    return out;
}
}  // namespace

Engine::Penalties::Row penalty_row(const std::vector<int>& seq, const Sampling& s) {
    Engine::Penalties::Row r;
    r.repeat = s.pen_repeat;
    r.freq = s.pen_freq;
    r.present = s.pen_present;
    r.counts = window_counts(seq, s.pen_last_n);
    return r;
}

bool penalizes(const Sampling& s) {
    return s.temperature > 0.f && s.pen_last_n > 0 && (s.pen_repeat != 1.f || s.pen_freq != 0.f || s.pen_present != 0.f);
}

void check_sampling(const Sampling& s) {
    auto bad = [](const std::string& what) { throw std::runtime_error("sampling: " + what); };
    if (!std::isfinite(s.temperature) || s.temperature < 0.f) bad("temperature must be a finite number >= 0");
    if (s.temperature == 0.f) return;   // greedy: the other values are not used
    if (!(s.top_p > 0.f && s.top_p <= 1.f)) bad("top_p must be in (0, 1]");
    if (!(s.min_p >= 0.f && s.min_p <= 1.f)) bad("min_p must be in [0, 1]");
    if (s.top_k < 0) bad("top_k must be >= 0");
    if (!(std::isfinite(s.pen_repeat) && s.pen_repeat > 0.f)) bad("penalty_repeat must be a finite number > 0");
    if (!std::isfinite(s.pen_freq) || !std::isfinite(s.pen_present)) bad("penalty_freq and penalty_present must be finite");
    if (s.pen_last_n < 0) bad("penalty_last_n must be >= 0");
    if (penalizes(s) && s.pen_last_n > Engine::PEN_CAP) bad("penalty_last_n above " + std::to_string(Engine::PEN_CAP));
}

int sample_token(const std::vector<std::pair<float, int>>& cand, const Sampling& s, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    return draw(make_dist(cand, s), unif(rng));
}

const char* finish_name(Finish f) {
    switch (f) {
        case Finish::stop: return "stop";
        case Finish::length: return "length";
        case Finish::cancel: return "cancel";
    }
    return "?";
}

Session::Session(Engine& e, int K, int lookup_k, std::vector<int> eos, int turn, std::shared_ptr<ConvCache> cache, int lane)
    : e_(e), K_(K), LK_(lookup_k), eos_(std::move(eos)), turn_(turn), lane_(lane), cache_(std::move(cache)) {
    speculate = env_int("FNX_SPECULATE", 1) != 0;   // 0: one row a window, no drafts (the reference a speculative run must equal; tests)
    // Opt-in BF16 GDN recurrent state storage (defaults to false for full backward compatibility).
    if (env_raw("FNX_GDN_BF16") != nullptr) {
        gdn_bf16 = env_int("FNX_GDN_BF16", 0) != 0;
    } else if (const char* gs = env_raw("SLENDER_GDN_STATE"); gs != nullptr && std::strcmp(gs, "bf16") == 0) {
        gdn_bf16 = true;
    } else {
        gdn_bf16 = false;
    }
    if (K_ < 1 || K_ + 1 > MAXT) throw std::runtime_error("session: K must be 1.." + std::to_string(MAXT - 1));
    if (LK_ < 0 || LK_ + 1 > MAXT) throw std::runtime_error("session: lookup drafts must be 0.." + std::to_string(MAXT - 1));
    if (!cache_) throw std::runtime_error("session: no cache");
    if (!e_.on_vram_park_short) {
        std::weak_ptr<ConvCache> wc = cache_;
        Engine* ep = &e_;
        e_.on_vram_park_short = [wc, ep](int need_pages) -> bool {
            auto c = wc.lock();
            if (!c) return false;
            bool spilled = false;
            while (ep->free_pages() < need_pages) {
                int oldest = -1;
                for (size_t i = 0; i < c->parked.size(); ++i) {
                    if (!c->parked[i].vram) continue;
                    if (oldest < 0 || c->parked[i].used < c->parked[(size_t) oldest].used) oldest = (int) i;
                }
                if (oldest < 0) break;
                Conv& victim = c->parked[(size_t) oldest];
                const auto t_sp = std::chrono::steady_clock::now();
                const size_t ntok = victim.vram->tokens.size();
                if (c->budget > 0) {
                    victim.kv = ep->spill_vram_to_host(*victim.vram);
                    victim.vram.reset();
                    std::fprintf(stderr, "conversation cache: spilled %zu tokens from Tier-1 VRAM to host RAM in %.1f ms (free_pages=%d)\n",
                                 ntok, ms_since(t_sp), ep->free_pages());
                } else {
                    c->parked.erase(c->parked.begin() + oldest);
                    ++c->evictions;
                    std::fprintf(stderr, "conversation cache: evicted %zu tokens from Tier-1 VRAM (free_pages=%d)\n",
                                 ntok, ep->free_pages());
                }
                spilled = true;
            }
            return spilled;
        };
    }
}

Session::Session(Engine& e, int K, int lookup_k, std::vector<int> eos, int turn, size_t cache_bytes, int lane)
    : Session(e, K, lookup_k, std::move(eos), turn, std::make_shared<ConvCache>(), lane) {
    cache_->budget = cache_bytes;
}

bool Session::is_eos(int t) const { return std::find(eos_.begin(), eos_.end(), t) != eos_.end(); }

void Session::read(const std::vector<int>& prompt, GenStats& st, const std::function<void(int, int)>& progress, const ReadHints& hints) {
    if (prompt.empty()) throw std::runtime_error("session: an empty prompt");
    e_.use_lane(lane_);
    if ((int) prompt.size() + 1 > e_.max_ctx()) throw Refused("session: the prompt does not fit the context");
    const auto t0 = std::chrono::steady_clock::now();
    const int n = (int) prompt.size();
    const size_t body = (size_t) n - 1;   // the tokens the engine is to hold before generate()
    const bool ram_caching = cache_->budget > 0 && hints.cache;
    const bool vram_caching = (cache_->budget > 0 || cache_->vram_park_only) && e_.vram_park_enabled() && hints.cache;
    const bool caching = ram_caching || vram_caching;
    const uint64_t cur_lora = e_.lora_digest();
    // how much of a conversation the prompt can start from: all of it when the prompt extends it, else its longest
    // checkpoint inside the shared prefix (ck: that checkpoint, -1 for all)
    auto usable = [&](const std::vector<int>& toks, const std::vector<State>& ckpts, uint64_t ld, int& ck) -> size_t {
        ck = -1;
        if (ld != cur_lora) return 0;
        size_t c = 0;
        while (c < toks.size() && c < body && toks[c] == prompt[c]) ++c;
        if (c == toks.size()) return c;
        size_t best = 0;
        for (size_t i = 0; i < ckpts.size(); ++i)
            if (ckpts[i]->lora_digest == cur_lora && ckpts[i]->tokens.size() <= c && ckpts[i]->tokens.size() >= best) {
                best = ckpts[i]->tokens.size();
                ck = (int) i;
            }
        return best;
    };
    const std::vector<int> hist = e_.history();
    if (hist.empty()) live_.lora_digest = cur_lora;
    int ck_live = -1;
    const size_t from_live = usable(hist, live_.ckpts, live_.lora_digest, ck_live);
    int best_parked = -1, ck_parked = -1;
    size_t from_parked = 0;
    for (size_t i = 0; i < cache_->parked.size(); ++i) {
        int ck = -1;
        const std::vector<int>& ptoks = cache_->parked[i].vram ? cache_->parked[i].vram->tokens : cache_->parked[i].kv->tokens;
        const size_t u = usable(ptoks, cache_->parked[i].ckpts, cache_->parked[i].lora_digest, ck);
        if (u > from_parked) {
            from_parked = u;
            best_parked = (int) i;
            ck_parked = ck;
        }
    }
    // the live sequence goes to Tier-1 VRAM (0-copy KV) or host memory when the prompt leaves most of it
    auto park_live = [&](bool allow_vram, int next_need_pages) {
        if (caching) park_live_(allow_vram, next_need_pages);
    };
    if (from_parked > from_live) {
        // Touch target conversation before park_live() so spill_lru_vram_ never picks it as LRU victim.
        cache_->parked[(size_t) best_parked].used = ++cache_->clock;
        const bool target_in_vram = (cache_->parked[(size_t) best_parked].vram != nullptr);
        const int need_for_target = target_in_vram
            ? (int) ((body > from_parked ? (body - from_parked) : 0) / KVP_POS + 2)
            : (int) (body / KVP_POS + 2);
        park_live(true, need_for_target);
        Conv c = std::move(cache_->parked[(size_t) best_parked]);
        cache_->parked.erase(cache_->parked.begin() + best_parked);
        const auto t_load = std::chrono::steady_clock::now();
        const bool from_vram = (c.vram != nullptr);
        try {
            if (from_vram) {
                e_.restore_vram(*c.vram);
            } else {
                e_.load_state(*c.kv);
            }
        } catch (const Refused&) {   // no pages for it: the lane holds what it held, and the conversation stays parked
            cache_->parked.push_back(std::move(c));
            throw;
        }
        if (ck_parked >= 0) e_.load_state(*c.ckpts[(size_t) ck_parked]);
        c.kv.reset();
        c.vram.reset();
        live_ = std::move(c);
        std::fprintf(stderr, "conversation cache: restored %zu tokens%s in %.2f ms, parked=%zu bytes=%zu\n",
                     from_parked, from_vram ? " from Tier-1 VRAM" : "", ms_since(t_load),
                     cache_->parked.size(), bytes_held());
    } else if (from_live < hist.size()) {
        if (from_live * 2 < hist.size() || hist.size() - from_live >= DROP_PARK_MIN) {
            // Only detach live KV pages into Tier-1 VRAM when ck_live < 0 (followed by reset());
            // when rewinding to a live checkpoint (ck_live >= 0), the live lane still needs its KV pages.
            park_live(ck_live < 0, (int) (body / KVP_POS + 2));
        }
        if (ck_live >= 0) {
            e_.load_state(*live_.ckpts[(size_t) ck_live]);
        } else {
            e_.reset();
            live_ = Conv{};
            live_.lora_digest = cur_lora;
        }
    }
    live_.lora_digest = cur_lora;
    // checkpoints past where the engine now is belong to the text it left
    e_.set_images(hints.images);
    const size_t at = (size_t) e_.pos();
    while (!live_.ckpts.empty() && live_.ckpts.back()->tokens.size() > at) live_.ckpts.pop_back();
    live_.used = ++cache_->clock;
    st.prompt_tokens = n;
    st.reused = (int) at;
    // the rest, with a checkpoint at the prompt's last message boundary and at keep=N; a prompt read from the start
    // also leaves its first message (the system prompt, with the tools) parked as a conversation of its own
    std::vector<size_t> cps;
    if (ram_caching) {
        for (size_t i = body; i-- > at + 1;)
            if (prompt[i] == turn_) {
                cps.push_back(i);
                break;
            }
        if (hints.keep > (int) at && (size_t) hints.keep < body) cps.push_back((size_t) hints.keep);
    }
    size_t root = 0;
    if (ram_caching && at == 0 && body > 1 && prompt[0] == turn_ && (prompt[1] == ROLE_SYSTEM || prompt[1] == ROLE_DEVELOPER))
        for (size_t i = 1; i < body; ++i)
            if (prompt[i] == turn_) {
                if (i >= ROOT_MIN) {
                    root = i;
                    cps.push_back(i);
                    for (size_t k = ROOT_STEP; k < root; k += ROOT_STEP) cps.push_back(k);
                }
                break;
            }
    std::sort(cps.begin(), cps.end());
    cps.erase(std::unique(cps.begin(), cps.end()), cps.end());
    cps.push_back(body);
    size_t pos = at;
    for (size_t end : cps) {
        if (end > pos) {
            std::vector<int> seg(prompt.begin() + pos, prompt.begin() + end);
            e_.on_prefill_chunk = [&, pos](int done) {
                if (progress) progress((int) pos + done, n);
            };
            try {   // progress may end the read at a chunk boundary (by throwing): the engine holds what was read
                e_.prefill(seg, prompt[end]);
            } catch (...) {
                e_.on_prefill_chunk = nullptr;
                throw;
            }
            e_.on_prefill_chunk = nullptr;
            pos = end;
        }
        if (end == body) break;
        if (end == root) {
            bool have = false;
            for (const Conv& p : cache_->parked) {
                const std::vector<int>& ptoks = p.vram ? p.vram->tokens : p.kv->tokens;
                have = have || (p.lora_digest == cur_lora && ptoks.size() == root &&
                                std::equal(ptoks.begin(), ptoks.end(), prompt.begin()));
            }
            if (!have) {
                const auto t_root = std::chrono::steady_clock::now();
                Conv c;
                c.kv = e_.save_state(true);
                for (const State& s : live_.ckpts)   // the checkpoints inside it (every ROOT_STEP)
                    if (s->tokens.size() < root) c.ckpts.push_back(s);
                c.len = root;
                c.used = ++cache_->clock;
                c.lora_digest = cur_lora;
                cache_->parked.push_back(std::move(c));
                std::fprintf(stderr, "conversation cache: the first message (%zu tokens) parked on its own with %zu checkpoints inside, in %.0f ms\n",
                             root, cache_->parked.back().ckpts.size(), ms_since(t_root));
            }
        }
        checkpoint(live_);
    }
    live_.len = body;
    evict(0);
    prompt_ = prompt;
    st.prompt_ms = ms_since(t0);
}

void Session::checkpoint(Conv& c) {
    c.ckpts.push_back(e_.save_state(false));
    while (c.ckpts.size() > MAX_CKPTS) c.ckpts.erase(c.ckpts.begin());
}

size_t Session::bytes_held() const {
    size_t t = 0;
    for (const State& s : live_.ckpts) t += s->total();
    for (const Conv& c : cache_->parked) {
        if (c.kv) t += c.kv->total();
        for (const State& s : c.ckpts) t += s->total();
    }
    return t;
}

bool Session::spill_lru_vram_(int need_pages) {
    bool spilled = false;
    while (e_.free_pages() < need_pages) {
        int oldest = -1;
        for (size_t i = 0; i < cache_->parked.size(); ++i) {
            if (!cache_->parked[i].vram) continue;
            if (oldest < 0 || cache_->parked[i].used < cache_->parked[(size_t) oldest].used) oldest = (int) i;
        }
        if (oldest < 0) break;
        Conv& victim = cache_->parked[(size_t) oldest];
        const auto t_sp = std::chrono::steady_clock::now();
        const size_t ntok = victim.vram->tokens.size();
        victim.kv = e_.spill_vram_to_host(*victim.vram);
        victim.vram.reset();
        std::fprintf(stderr, "conversation cache: spilled %zu tokens from Tier-1 VRAM to host RAM in %.1f ms (free_pages=%d)\n",
                     ntok, ms_since(t_sp), e_.free_pages());
        spilled = true;
    }
    return spilled;
}

// Park the live sequence to Tier-1 zero-copy VRAM (when spare pages exist and allow_vram is true) or Tier-2 host RAM.
void Session::park_live_(bool allow_vram, int next_need_pages) {
    const std::vector<int>& hist = e_.history();
    const uint64_t cur_lora = e_.lora_digest();
    const bool allow_any = cache_->budget > 0 || (cache_->vram_park_only && allow_vram && e_.vram_park_enabled());
    if (!allow_any || hist.size() < PARK_MIN) return;
    if (live_.lora_digest != cur_lora) return;
    for (const Conv& p : cache_->parked) {   // already parked as it is (a conversation brought back and left unchanged)
        const std::vector<int>& ptoks = p.vram ? p.vram->tokens : p.kv->tokens;
        if (p.lora_digest == cur_lora && ptoks == hist) return;
    }
    Conv c;
    const auto t_park = std::chrono::steady_clock::now();
    if (allow_vram && e_.vram_park_enabled()) {
        if (next_need_pages > 0 && e_.free_pages() < next_need_pages) {
            spill_lru_vram_(next_need_pages);
        }
        if (e_.free_pages() >= next_need_pages) {
            c.vram = e_.park_vram();
        }
    }
    if (c.vram) {
        const size_t ntok = c.vram->tokens.size();
        c.ckpts = live_.ckpts;
        c.len = ntok;
        c.used = live_.used;
        c.lora_digest = cur_lora;
        const size_t npages = c.vram->pages.size();
        const double rec_mib = c.vram->rec_bytes.empty() ? 0.0 : ((double) c.vram->rec_bytes[0] / 1048576.0);
        cache_->parked.push_back(std::move(c));
        std::fprintf(stderr, "conversation cache: parked %zu tokens in Tier-1 VRAM in %.2f ms (0-copy KV: %zu pages, %.1f MiB/card rec), parked=%zu bytes=%zu\n",
                     ntok, ms_since(t_park), npages, rec_mib, cache_->parked.size(), bytes_held());
        return;
    }
    if (cache_->budget == 0) return;   // vram_park_only: never allocate host RAM when RAM budget is 0
    c.kv = e_.save_state(true);
    c.ckpts = live_.ckpts;
    c.len = hist.size();
    c.used = live_.used;
    c.lora_digest = cur_lora;
    cache_->parked.push_back(std::move(c));
    std::fprintf(stderr, "conversation cache: parked %zu tokens in %.0f ms, parked=%zu bytes=%zu\n", hist.size(), ms_since(t_park),
                 cache_->parked.size(), bytes_held());
}

void Session::park() {
    e_.use_lane(lane_);
    park_live_(false, 0);   // explicit park() must release VRAM KV pages back to the pool
    e_.reset();
    live_ = Conv{};
    evict(0);
}

std::shared_ptr<Engine::SeqState> Session::unload() {
    e_.use_lane(lane_);
    std::shared_ptr<Engine::SeqState> s = e_.save_state(true);
    e_.reset();
    live_ = Conv{};
    return s;
}

void Session::reload(const Engine::SeqState& s) {
    e_.use_lane(lane_);
    if (e_.pos() != 0) throw std::runtime_error("session: reload onto a lane that holds a conversation");
    e_.load_state(s);
    live_ = Conv{};
    live_.len = s.tokens.size();
    live_.used = ++cache_->clock;
    live_.lora_digest = s.lora_digest;
}

void Session::restore_state(const Engine::SeqState& s) {
    e_.use_lane(lane_);
    e_.load_state(s);
    live_ = Conv{};
    live_.len = s.tokens.size();
    live_.used = ++cache_->clock;
    live_.lora_digest = s.lora_digest;
}

// least recently used parked conversations out until the held states and `need` more fit the budget
void Session::evict(size_t need) {
    while (bytes_held() + need > cache_->budget && !cache_->parked.empty()) {
        int old = -1;
        for (size_t i = 0; i < cache_->parked.size(); ++i) {
            const Conv& c = cache_->parked[i];
            if (!c.kv && c.ckpts.empty()) continue;   // pure Tier-1 VRAM entry uses 0 host RAM bytes
            if (old < 0 || c.used < cache_->parked[(size_t) old].used) old = (int) i;
        }
        if (old < 0) break;
        std::fprintf(stderr, "conversation cache: evicted %zu tokens\n", cache_->parked[(size_t) old].len);
        cache_->parked.erase(cache_->parked.begin() + old);
        ++cache_->evictions;
    }
    while (bytes_held() + need > cache_->budget && !live_.ckpts.empty()) live_.ckpts.erase(live_.ckpts.begin());
}

CacheStats Session::cache_stats() const {
    CacheStats s;
    s.checkpoints = (int) live_.ckpts.size();
    for (const Conv& c : cache_->parked) {
        s.checkpoints += (int) c.ckpts.size();
        if (c.vram) ++s.vram_parked;
    }
    s.parked = (int) cache_->parked.size();
    s.bytes = bytes_held();
    s.evictions = cache_->evictions;
    return s;
}

// lookup_drafts with this session's LK, after the draft layer's d1
std::vector<int> Session::lookup(const std::vector<int>& ctx, int d1) const { return lookup_drafts(ctx, LK_, d1); }

// A window's cost grows with its rows (Q4: 8 rows ~20 ms, 16 ~34): in a run being copied (a code edit) the match is long
// and the drafts are kept, a short match (new code) is mostly a coincidence
std::vector<int> lookup_drafts(const std::vector<int>& ctx, int lk, int d1) {
    std::vector<int> r;
    if (lk == 0 || (int) ctx.size() <= LOOKUP_N) return r;
    const size_t n0 = ctx.size() - LOOKUP_N;
    for (size_t s = n0; s-- > 0;)
        if (std::equal(ctx.begin() + s, ctx.begin() + s + LOOKUP_N, ctx.begin() + n0)) {
            if (s + LOOKUP_N < ctx.size() && (d1 < 0 || ctx[s + LOOKUP_N] == d1)) {
                int m = LOOKUP_N;
                while (m < lk && (size_t) (m - LOOKUP_N) < s && ctx[s - 1 - (m - LOOKUP_N)] == ctx[n0 - 1 - (m - LOOKUP_N)]) ++m;
                const int k = std::min(lk, std::max(LOOKUP_MIN, m));
                r.assign(ctx.begin() + s + LOOKUP_N, ctx.begin() + std::min(ctx.size(), s + LOOKUP_N + k));
            }
            break;
        }
    // an image cell is never a draft (nor anything after it)
    r.erase(std::find_if(r.begin(), r.end(), [](int t) { return t >= Engine::IMAGE_TOK; }), r.end());
    return r;
}

Finish Session::generate(int max_new, const Sampling& s, const std::function<void(int)>& emit, const std::atomic<bool>* stop,
                         GenStats& st) {
    if (prompt_.empty()) throw std::runtime_error("session: generate without a prompt read");
    e_.use_lane(lane_);
    if (max_new < 1) throw std::runtime_error("session: max_new must be at least 1");
    const bool sample = s.temperature > 0.f;
    int produced = 0;   // this call's tokens (st may carry an earlier call's)
    check_sampling(s);
    const bool penalize = penalizes(s);
    // When sampling, MTP drafts are drawn from the draft head's own distribution at s (FNX_DRAFT_SAMPLE=0: its argmax),
    // with s's penalties applied to its logits (FNX_DRAFT_PEN=0: without). Either way the output's distribution is the
    // model's: the verify accepts a draft with min(1, p / q) and otherwise draws from max(0, p - q)
    const bool pen_drafts = penalize && env_int("FNX_DRAFT_PEN", 1) != 0;
    const bool samp_drafts = sample && env_int("FNX_DRAFT_SAMPLE", 1) != 0;
    // The MTP chain's length follows acceptance: per chain position, how often a draft that got there stood (decayed,
    // so it follows the text), and each round the length 1..K with the most tokens expected per ms. A round costs about
    // ROUND_MS, a verify row DRAFT_ROW_MS more and a draft call after d1 DRAFT_CALL_MS (Q4, lab, 2026-10-25, prose with
    // K fixed at 1 / 2 / 3 / 4: 12.47 / 14.76 / 16.60 / 18.34 ms a round). FNX_DRAFT_ADAPT=0: always K
    const bool adapt = env_int("FNX_DRAFT_ADAPT", 1) != 0;
#if FNX_QWEN4
    double round_ms = (NCARD >= 4) ? 9.5 : ((NCARD >= 2) ? 11.2 : 8.5);
    constexpr double DRAFT_ROW_MS = (NCARD >= 4) ? 0.70 : ((NCARD >= 2) ? 1.00 : 0.45);
    constexpr double DRAFT_CALL_MS = 0.30, DECAY = 0.97;
#else
    double round_ms = 11.2;
    constexpr double DRAFT_ROW_MS = 1.3, DRAFT_CALL_MS = 0.65, DECAY = 0.97;
#endif
    std::vector<double> tried(MAXT, 1.0), stood(MAXT, 0.7);   // a prior of 70% at every position
    auto chain_len = [&](double call_ms) {
        int best = K_;
        double best_rate = -1.0, expect = 1.0, reach = 1.0;
        for (int k = 1; k <= K_; ++k) {   // at least d1: its acceptance stays measured (it pays above ~8% anyway)
            reach *= stood[(size_t) k - 1] / tried[(size_t) k - 1], expect += reach;
            const double rate = expect / (round_ms + k * DRAFT_ROW_MS + (std::max)(0, k - 1) * call_ms);
            if (rate > best_rate) best_rate = rate, best = k;
        }
        return best;
    };
    std::mt19937_64 rng(s.seed ? *s.seed : std::random_device{}());
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    const auto t0 = std::chrono::steady_clock::now();
    timing_ = &st;
    std::vector<int> ctx(prompt_);   // every token so far, the next window's first row last
    int x = prompt_.back();
    std::vector<int> drafts;
    std::vector<Dist> qs;   // per draft, the distribution it was drawn from; empty: a fixed draft (lookup, argmax)
    bool mtp_round = false;   // the drafts are an MTP chain (its acceptance feeds chain_len)
    int mtp_chains = 0;
    // one draft from the draft layer for the token after pen_seq (the penalty window before it)
    auto draft_one = [&](int T, bool from_main, int src_row, const std::vector<int>& toks, int pos0, const std::vector<int>& pen_seq,
                         Dist& q) {
        Engine::Penalties::Row pen;
        if (pen_drafts) pen = penalty_row(pen_seq, s);
        int d = e_.draft(T, from_main, src_row, toks, pos0, pen_drafts ? &pen : nullptr, samp_drafts);
        st.draft_ms += e_.last_draft_ms, st.draft_gpu_ms += e_.last_draft_gpu_ms, ++st.draft_calls;
        q = Dist{};
        if (samp_drafts) {
            q = make_dist(e_.last_draft_cands, s);
            d = draw(q, unif(rng));
        }
        return d;
    };
    // DFlash2 in place of the draft layer: one drafter round after each window gives up to 7 fixed drafts with the selector's probabilities; the window
    // keeps the drafts while the product of those probabilities stays at or over FNX_DF2_CONF (as the main engine's --draft-conf), at most K
    const bool df2 = e_.df2_on();
#if FNX_QWEN4
    const double df2_conf = env_num("FNX_DF2_CONF", 0.35);
#else
    const double df2_conf = env_num("FNX_DF2_CONF", 0.35);
#endif
    Finish fin = Finish::length;
    for (;;) {
        if (stop && stop->load()) {
            fin = Finish::cancel;
            break;
        }
        // drafts that would run past the context are cut; a window must fit at least its first row
        const int room = e_.max_ctx() - e_.pos() - 1;
        if (room < 0) break;
        if ((int) drafts.size() > room) drafts.resize(room), qs.resize(room);
        std::vector<int> rows{x};
        rows.insert(rows.end(), drafts.begin(), drafts.end());
        const int p = e_.pos();
        const auto tv = std::chrono::steady_clock::now();
        std::vector<int> o = e_.verify(rows);
        if (produced == 0) {   // FNX_DUMP_FIRST_LOGITS=PATH (diagnostics): the full-vocabulary logits of each request's first token to PATH.<n> (float32)
            static const char* dump = env_raw("FNX_DUMP_FIRST_LOGITS");
            static int dump_n = 0;
            if (dump) {
                const std::vector<float> row = e_.last_logits(1);
                const std::string path = std::string(dump) + "." + std::to_string(dump_n++);
                std::FILE* f = std::fopen(path.c_str(), "wb");
                if (!f || std::fwrite(row.data(), 4, row.size(), f) != row.size()) std::fprintf(stderr, "session: FNX_DUMP_FIRST_LOGITS: cannot write %s\n", path.c_str());
                if (f) std::fclose(f);
            }
        }
        const double verify_step_ms = ms_since(tv);
        st.verify_ms += verify_step_ms;
        st.verify_gpu_ms += e_.last_gpu_ms;
        st.launch_ms += e_.last_launch_ms;
        int n = 1;
        if (!sample) {
            while (n < (int) rows.size() && rows[n] == o[n - 1]) ++n;
        } else {
            // speculative sampling: draft rows[j + 1], drawn from q_j (a fixed draft: q_j is all on it), stands with
            // probability min(1, p_j / q_j); else row j's token is drawn from max(0, p_j - q_j) normalized, and the window
            // ends there. All standing: one more from the last row
            const int T = (int) rows.size();
            Engine::Penalties pen;
            if (penalize) {
                std::vector<int> seq(ctx.size() > (size_t) s.pen_last_n ? ctx.end() - s.pen_last_n : ctx.begin(), ctx.end());
                for (int j = 0; j < T; ++j) {
                    if (j > 0) seq.push_back(rows[j]);
                    pen.rows.push_back(penalty_row(seq, s));
                }
            }
            const auto cand = e_.top_tokens(T, pen);
            for (n = 0; n < T; ++n) {
                Dist d = make_dist(cand[n], s);
                if (n + 1 < T) {
                    const int dr = rows[n + 1];
                    const Dist& q = qs[(size_t) n];
                    const bool fixed = q.ids.empty();
                    if (unif(rng) * (fixed ? 1.0 : q.prob(dr)) < d.prob(dr)) {
                        o[n] = dr;
                        continue;
                    }
                    const Dist p0 = d;
                    double rest = 0.0;
                    for (size_t i = 0; i < d.ids.size(); ++i) {
                        const double qi = fixed ? (d.ids[i] == dr ? 1.0 : 0.0) : q.prob(d.ids[i]);
                        d.p[i] = std::max(0.0, d.p[i] - qi);
                        rest += d.p[i];
                    }
                    // p <= q everywhere means p == q, where a draft is never rejected but by rounding: draw from p
                    if (rest > 1e-12) for (double& v : d.p) v /= rest;
                    else d = p0;
                }
                o[n] = draw(d, unif(rng));
                ++n;
                break;
            }
        }
        if (mtp_round) {   // chain position j was reached if every draft before it stood
            const int acc = n - 1;
            for (int j = 0; j < (int) drafts.size() && j <= acc; ++j) {
                tried[(size_t) j] = tried[(size_t) j] * DECAY + 1.0;
                stood[(size_t) j] = stood[(size_t) j] * DECAY + (j < acc ? 1.0 : 0.0);
            }
        }
        // emit the accepted drafts' successors in order until a stop: the window keeps the rows before the last emitted
        int used = 0;
        bool done = false;
        for (int j = 0; j < n && !done; ++j) {
            emit(o[j]);
            ++used;
            ++st.generated;
            ++produced;
            if (is_eos(o[j])) {
                fin = Finish::stop;
                done = true;
            } else if (produced >= max_new) {
                fin = Finish::length;
                done = true;
            }
        }
        const auto tc = std::chrono::steady_clock::now();
        e_.commit(used);
        st.commit_ms += ms_since(tc);
        ++st.rounds;
        st.drafts_offered += (long) drafts.size();
        st.drafts_accepted += used - 1;
        ctx.insert(ctx.end(), o.begin(), o.begin() + used);
        x = o[used - 1];
        if (done) break;
        // the draft layer reads the kept rows either way (its cells stay current for later turns)
        std::vector<int> pen_seq;   // the penalty window before the next token: the context's last pen_last_n
        if (pen_drafts) pen_seq.assign(ctx.size() > (size_t) s.pen_last_n ? ctx.end() - s.pen_last_n : ctx.begin(), ctx.end());
        mtp_round = false;
        if (df2) {
            if (!speculate) {
                drafts.clear(), qs.clear();
                continue;
            }
            std::vector<Engine::Df2Req> rq(1);
            rq[0].lane = lane_, rq[0].row0 = 0, rq[0].used = used, rq[0].pos0 = p, rq[0].anchor = x;
            e_.df2_draft(rq);
            st.draft_ms += e_.last_df2_ms, ++st.draft_calls;
            // Live EMA calibration of base round latency (verify + draft minus marginal verify-row cost) so
            // chain_len() tracks real TP2/TP4 latency and does not prematurely truncate profitable drafts 5..7.
            const double base_ms = verify_step_ms + e_.last_df2_ms - (double) drafts.size() * DRAFT_ROW_MS;
            round_ms = 0.9 * round_ms + 0.1 * (std::max)(3.0, (std::min)(50.0, base_ms));
            const int d1 = rq[0].tokens[0];
            drafts = lookup(ctx, d1);   // a lookup that begins with the drafter's first draft goes on from there, as it does behind the draft layer's
            if (!drafts.empty()) {
                ++st.lookup_rounds;
                qs.assign(drafts.size(), Dist{});
                continue;
            }
            int kmax = 0;
            double cum = 1.0;
            for (; kmax < (std::min)(K_, df2::kDrafts); ++kmax) {
                cum *= (double) rq[0].probs[kmax];
                if (cum < df2_conf) break;
            }
            // as the draft layer's chain: the length follows how often each position stood (a draft after the first costs a verify row, no call),
            // every 4th round one draft longer so the position past the chosen length stays measured
            const int k = !adapt ? kmax : (std::min)(kmax, chain_len(0.0) + (++mtp_chains % 4 ? 0 : 1));
            mtp_round = k > 0;
            drafts.assign(rq[0].tokens, rq[0].tokens + k);
            qs.assign(drafts.size(), Dist{});
            continue;
        }
        Dist q1;
        const int d1 = draft_one(used, true, 0, std::vector<int>(o.begin(), o.begin() + used), p, pen_seq, q1);
        if (!speculate) {
            drafts.clear(), qs.clear();
            continue;
        }
        drafts = lookup(ctx, d1);
        qs.assign(drafts.size(), Dist{});
        if (!drafts.empty()) {   // the tokens after d1 follow from it and the context: fixed
            ++st.lookup_rounds;
            qs[0] = std::move(q1);
            continue;
        }
        // the MTP chain: each draft from the draft layer's own row for the one before
        // every 4th chain one draft longer, so the position past the chosen length stays measured (the full K every 4th
        // chain cost prose ~0.9 ms a round)
        const int k = !adapt ? K_ : std::min(K_, chain_len(DRAFT_CALL_MS) + (++mtp_chains % 4 ? 0 : 1));   // every 16th: code stuck at ~3
        mtp_round = true;
        drafts = {d1}, qs = {std::move(q1)};
        for (int j = 1; j < k; ++j) {
            if (pen_drafts) pen_seq.push_back(drafts.back());
            Dist q;
            drafts.push_back(draft_one(1, false, j == 1 ? used - 1 : 0, {drafts.back()}, p + used - 1 + j, pen_seq, q));
            qs.push_back(std::move(q));
        }
    }
    prompt_.clear();
    timing_ = nullptr;
    st.decode_ms = ms_since(t0);
    return fin;
}

long auto_conversation_cache_mib(int ncard, bool vram_park_on, long min_free_vram_mib, long avail_ram_mib) {
    (void) vram_park_on;
    (void) min_free_vram_mib;
    if (ncard < 2) return 0;
    if (avail_ram_mib <= 8192) return 0;
    const long spare_mib = avail_ram_mib - 8192;
    long budget_mib = spare_mib / 4;
    if (budget_mib > 8192) budget_mib = 8192;
    budget_mib = (budget_mib / 256) * 256;
    return budget_mib >= 256 ? budget_mib : 0;
}

namespace {

uint64_t ses_fnv1a(const void* data, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 0x100000001b3ull;
    }
    return h;
}

void put_u32_le(uint8_t* dst, uint32_t v) {
    dst[0] = (uint8_t) (v & 0xffu);
    dst[1] = (uint8_t) ((v >> 8) & 0xffu);
    dst[2] = (uint8_t) ((v >> 16) & 0xffu);
    dst[3] = (uint8_t) ((v >> 24) & 0xffu);
}

void put_u64_le(uint8_t* dst, uint64_t v) {
    put_u32_le(dst, (uint32_t) (v & 0xffffffffu));
    put_u32_le(dst + 4, (uint32_t) (v >> 32));
}

uint32_t get_u32_le(const uint8_t* src) {
    return (uint32_t) src[0] |
           ((uint32_t) src[1] << 8) |
           ((uint32_t) src[2] << 16) |
           ((uint32_t) src[3] << 24);
}

uint64_t get_u64_le(const uint8_t* src) {
    return (uint64_t) get_u32_le(src) | ((uint64_t) get_u32_le(src + 4) << 32);
}

const char* ses_kv_fmt_name(uint32_t f) {
    switch (f) {
        case 0: return "f16";
        case 1: return "int8";
        case 2: return "nvfp4";
        default: return "unknown";
    }
}

bool ses_write_all(std::FILE* f, const void* buf, size_t n) {
    if (n == 0) return true;
    return std::fwrite(buf, 1, n, f) == n;
}

bool ses_read_all(std::FILE* f, void* buf, size_t n) {
    if (n == 0) return true;
    return std::fread(buf, 1, n, f) == n;
}

bool ses_flush_and_sync(std::FILE* f) {
    if (std::fflush(f) != 0) return false;
#if defined(_WIN32)
    return _commit(_fileno(f)) == 0;
#else
    return ::fsync(::fileno(f)) == 0;
#endif
}

bool ses_atomic_replace(const std::string& tmp_path, const std::string& dst_path, std::string& err) {
#if defined(_WIN32)
    if (!MoveFileExA(tmp_path.c_str(), dst_path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        err = "cannot rename temp session file (win32 error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    return true;
#else
    if (std::rename(tmp_path.c_str(), dst_path.c_str()) != 0) {
        err = std::string("cannot rename temp session file: ") + std::strerror(errno);
        return false;
    }
    return true;
#endif
}

std::atomic<uint64_t> g_ses_tmp_seq{0};

}  // namespace

SessionFileIdentity compute_session_identity(const Model& m, const Engine& e, bool has_mtp, bool gdn_bf16) {
    SessionFileIdentity id;
    id.ncard = (uint32_t) NCARD;
#if FNX_27B
    id.kv_fmt = 0u;
#else
    id.kv_fmt = (uint32_t) kv_fmt();
#endif
    id.nl = (uint32_t) NL;
    id.n_embd = (uint32_t) N;
    id.vocab = (uint32_t) m.vocab;
    id.lora_digest = e.lora_digest();
    id.flags = (has_mtp ? SES_FLAG_MTP : 0u) |
#if !FNX_27B
               (qsa_hshard_eff() ? SES_FLAG_QSA_HSHARD : 0u) |
#endif
               (gdn_bf16 ? SES_FLAG_GDN_BF16 : 0u) |
               (m.exl3_pack != nullptr ? SES_FLAG_EXL3_PACK : 0u);

    uint64_t mh = 0xcbf29ce484222325ull;
    const uint32_t meta_u32[4] = {(uint32_t) NL, (uint32_t) N, (uint32_t) m.vocab, (uint32_t) m.ctx_train};
    mh = ses_fnv1a(meta_u32, sizeof(meta_u32), mh);
    const int nshards = m.g.shards();
    mh = ses_fnv1a(&nshards, sizeof(nshards), mh);
    for (int s = 0; s < nshards; ++s) {
        const uint64_t sz = (uint64_t) m.g.shard_size(s);
        mh = ses_fnv1a(&sz, sizeof(sz), mh);
        const uint8_t* base = m.g.shard_base(s);
        if (base && sz > 0) {
            mh = ses_fnv1a(base, (size_t) std::min<uint64_t>(sz, 4096u), mh);
        }
    }
    for (const auto& kv : m.g.tensors()) {
        mh = ses_fnv1a(kv.first.data(), kv.first.size(), mh);
        const uint32_t tt = kv.second.type;
        mh = ses_fnv1a(&tt, sizeof(tt), mh);
        mh = ses_fnv1a(kv.second.ne, sizeof(kv.second.ne), mh);
    }
    if (m.ple_g) {
        const int pshards = m.ple_g->shards();
        mh = ses_fnv1a(&pshards, sizeof(pshards), mh);
        for (int s = 0; s < pshards; ++s) {
            const uint64_t sz = (uint64_t) m.ple_g->shard_size(s);
            mh = ses_fnv1a(&sz, sizeof(sz), mh);
            const uint8_t* base = m.ple_g->shard_base(s);
            if (base && sz > 0) mh = ses_fnv1a(base, (size_t) std::min<uint64_t>(sz, 4096u), mh);
        }
    }
    if (m.exl3_pack) {
        const uint8_t ep = m.exl3_pack->ep_mode ? 1u : 0u;
        mh = ses_fnv1a(&ep, sizeof(ep), mh);
        mh = ses_fnv1a(m.exl3_pack->bpw_g_u, sizeof(m.exl3_pack->bpw_g_u), mh);
        mh = ses_fnv1a(m.exl3_pack->bpw_u_u, sizeof(m.exl3_pack->bpw_u_u), mh);
        mh = ses_fnv1a(m.exl3_pack->bpw_d_u, sizeof(m.exl3_pack->bpw_d_u), mh);
        for (int c = 0; c < NCARD; ++c) {
            const uint64_t ab = (uint64_t) m.exl3_pack->cards[c].arena_bytes;
            mh = ses_fnv1a(&ab, sizeof(ab), mh);
        }
    }
    id.model_hash = mh;

    uint64_t lh = 0xcbf29ce484222325ull;
    for (int c = 0; c < NCARD && c < (int) m.cards.size(); ++c) {
        const CardW& cw = m.cards[(size_t) c];
        const int32_t geom[11] = {cw.k0, cw.nk, cw.nv(), cw.q0, cw.nq, cw.kv0, cw.nkv, cw.ff0, cw.ff1, cw.v0, cw.v1};
        lh = ses_fnv1a(geom, sizeof(geom), lh);
    }
    id.layout_hash = lh;
    return id;
}

SessionIoResult write_session_file(
    const std::string& path,
    const Engine::SeqState& state,
    const SessionFileIdentity& id,
    const std::function<void(uint64_t, uint64_t)>& progress) {
    SessionIoResult res;
    if (path.empty()) {
        res.error_kind = "invalid";
        res.error = "missing path";
        return res;
    }
    if (!state.kv || state.tokens.empty()) {
        res.error_kind = "invalid";
        res.error = "no complete KV session state to save";
        return res;
    }
    if (state.host.size() != id.ncard || state.bytes.size() != id.ncard) {
        res.error_kind = "invalid";
        res.error = "card buffer count mismatch";
        return res;
    }
    if (state.tokens.size() > (size_t) INT32_MAX || state.images.size() > (size_t) INT32_MAX) {
        res.error_kind = "invalid";
        res.error = "session metadata exceeds 32-bit count limit";
        return res;
    }

    uint64_t payload_bytes = 0;
    for (size_t c = 0; c < id.ncard; ++c) {
        if (state.bytes[c] > 0 && state.host[c] == nullptr) {
            res.error_kind = "invalid";
            res.error = "null card state buffer";
            return res;
        }
        if (fnx_add_overflow_u64(payload_bytes, (uint64_t) state.bytes[c], &payload_bytes)) {
            res.error_kind = "invalid";
            res.error = "session payload size overflow";
            return res;
        }
    }

    const uint32_t n_tokens = (uint32_t) state.tokens.size();
    const uint32_t n_images = (uint32_t) state.images.size();

    // Serialize fixed-width little-endian metadata sections and compute full payload checksum.
    std::vector<uint8_t> tok_buf((size_t) n_tokens * 4u);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        put_u32_le(tok_buf.data() + (size_t) i * 4u, (uint32_t) state.tokens[i]);
    }
    std::vector<uint8_t> img_buf((size_t) n_images * 16u);
    for (uint32_t i = 0; i < n_images; ++i) {
        uint8_t* p = img_buf.data() + (size_t) i * 16u;
        put_u32_le(p + 0, (uint32_t) state.images[i].cell);
        put_u32_le(p + 4, (uint32_t) state.images[i].n);
        put_u32_le(p + 8, (uint32_t) state.images[i].nx);
        put_u32_le(p + 12, (uint32_t) state.images[i].ny);
    }
    std::vector<uint8_t> cb_buf((size_t) id.ncard * 8u);
    for (uint32_t c = 0; c < id.ncard; ++c) {
        put_u64_le(cb_buf.data() + (size_t) c * 8u, (uint64_t) state.bytes[c]);
    }

    uint64_t cksum = 0xcbf29ce484222325ull;
    cksum = ses_fnv1a(tok_buf.data(), tok_buf.size(), cksum);
    cksum = ses_fnv1a(img_buf.data(), img_buf.size(), cksum);
    cksum = ses_fnv1a(cb_buf.data(), cb_buf.size(), cksum);
    for (uint32_t c = 0; c < id.ncard; ++c) {
        if (state.bytes[c] > 0) cksum = ses_fnv1a(state.host[c], state.bytes[c], cksum);
    }

    uint8_t hdr[SES_HEADER_BYTES] = {};
    put_u32_le(hdr + 0, SES_MAGIC);
    put_u32_le(hdr + 4, SES_VERSION);
    put_u32_le(hdr + 8, SES_HEADER_BYTES);
    put_u32_le(hdr + 12, id.flags);
    put_u64_le(hdr + 16, id.model_hash);
    put_u64_le(hdr + 24, state.lora_digest);
    put_u64_le(hdr + 32, id.layout_hash);
    put_u32_le(hdr + 40, id.ncard);
    put_u32_le(hdr + 44, id.kv_fmt);
    put_u32_le(hdr + 48, id.nl);
    put_u32_le(hdr + 52, id.n_embd);
    put_u32_le(hdr + 56, id.vocab);
    put_u32_le(hdr + 60, n_tokens);
    put_u32_le(hdr + 64, n_images);
    put_u32_le(hdr + 68, 0u);
    put_u64_le(hdr + 72, payload_bytes);
    put_u64_le(hdr + 80, cksum);
    put_u64_le(hdr + 88, 0ull);

    const uint64_t total_bytes = (uint64_t) SES_HEADER_BYTES + tok_buf.size() + img_buf.size() + cb_buf.size() + payload_bytes;

    // Ensure parent directory exists when specified.
    try {
        const std::filesystem::path p(path);
        if (p.has_parent_path() && !p.parent_path().empty()) {
            std::error_code ec;
            std::filesystem::create_directories(p.parent_path(), ec);
        }
    } catch (...) {
    }

    const uint64_t seq = g_ses_tmp_seq.fetch_add(1u) + 1u;
    const std::string tmp_path = path + ".tmp." + std::to_string(seq);
    std::FILE* f = std::fopen(tmp_path.c_str(), "wb");
    if (!f) {
        res.error_kind = "io";
        res.error = "cannot open session temp file " + tmp_path + ": " + std::strerror(errno);
        return res;
    }

    auto abort_io = [&](const std::string& why) {
        if (f) {
            std::fclose(f);
            f = nullptr;
        }
        std::remove(tmp_path.c_str());
        res.error_kind = "io";
        res.error = why;
        return res;
    };

    if (!ses_write_all(f, hdr, sizeof(hdr)) ||
        !ses_write_all(f, tok_buf.data(), tok_buf.size()) ||
        !ses_write_all(f, img_buf.data(), img_buf.size()) ||
        !ses_write_all(f, cb_buf.data(), cb_buf.size())) {
        return abort_io(std::string("failed writing session header/metadata: ") + std::strerror(errno));
    }
    uint64_t written = (uint64_t) sizeof(hdr) + tok_buf.size() + img_buf.size() + cb_buf.size();
    constexpr size_t kChunk = 16u << 20;  // 16 MiB
    for (uint32_t c = 0; c < id.ncard; ++c) {
        const auto* src = static_cast<const uint8_t*>(state.host[c]);
        size_t off = 0;
        while (off < state.bytes[c]) {
            const size_t take = std::min(kChunk, state.bytes[c] - off);
            if (!ses_write_all(f, src + off, take)) {
                return abort_io(std::string("failed writing card state payload: ") + std::strerror(errno));
            }
            off += take;
            written += take;
            if (progress) progress(written, total_bytes);
        }
    }
    if (!ses_flush_and_sync(f)) {
        return abort_io(std::string("failed flushing session file: ") + std::strerror(errno));
    }
    if (std::fclose(f) != 0) {
        f = nullptr;
        std::remove(tmp_path.c_str());
        res.error_kind = "io";
        res.error = std::string("failed closing session file: ") + std::strerror(errno);
        return res;
    }
    f = nullptr;

    std::string rerr;
    if (!ses_atomic_replace(tmp_path, path, rerr)) {
        std::remove(tmp_path.c_str());
        res.error_kind = "io";
        res.error = rerr;
        return res;
    }

    res.ok = true;
    res.tokens = state.tokens.size();
    res.bytes = (size_t) total_bytes;
    return res;
}

SessionIoResult read_session_file(
    const std::string& path,
    const SessionFileIdentity& expect,
    int max_ctx,
    std::shared_ptr<Engine::SeqState>& out_state,
    const std::function<void(uint64_t, uint64_t)>& progress) {
    SessionIoResult res;
    out_state.reset();
    if (path.empty()) {
        res.error_kind = "invalid";
        res.error = "missing path";
        return res;
    }

    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        res.error_kind = "io";
        res.error = "cannot open session file " + path + ": " + std::strerror(errno);
        return res;
    }
    struct FileCloser {
        std::FILE* fp = nullptr;
        ~FileCloser() { if (fp) std::fclose(fp); }
    } closer{f};

    uint64_t file_size = 0;
    if (!fnx_file_size_from_fp(f, file_size)) {
        res.error_kind = "io";
        res.error = "cannot stat session file " + path;
        return res;
    }
    if (file_size < SES_HEADER_BYTES) {
        res.error_kind = "invalid";
        res.error = "session file is truncated (smaller than 96-byte SFXS header)";
        return res;
    }

    uint8_t hdr[SES_HEADER_BYTES] = {};
    if (!ses_read_all(f, hdr, sizeof(hdr))) {
        res.error_kind = "io";
        res.error = "failed reading session header";
        return res;
    }

    const uint32_t magic = get_u32_le(hdr + 0);
    const uint32_t version = get_u32_le(hdr + 4);
    const uint32_t header_bytes = get_u32_le(hdr + 8);
    const uint32_t flags = get_u32_le(hdr + 12);
    const uint64_t model_hash = get_u64_le(hdr + 16);
    const uint64_t lora_digest = get_u64_le(hdr + 24);
    const uint64_t layout_hash = get_u64_le(hdr + 32);
    const uint32_t ncard = get_u32_le(hdr + 40);
    const uint32_t kv_fmt_v = get_u32_le(hdr + 44);
    const uint32_t nl = get_u32_le(hdr + 48);
    const uint32_t n_embd = get_u32_le(hdr + 52);
    const uint32_t vocab = get_u32_le(hdr + 56);
    const uint32_t n_tokens = get_u32_le(hdr + 60);
    const uint32_t n_images = get_u32_le(hdr + 64);
    const uint64_t payload_bytes = get_u64_le(hdr + 72);
    const uint64_t expect_cksum = get_u64_le(hdr + 80);

    auto bad = [&](const std::string& why) {
        res.error_kind = "invalid";
        res.error = why;
        return res;
    };

    if (magic != SES_MAGIC) return bad("bad session file magic (expected SFXS)");
    if (version != SES_VERSION) return bad("unsupported session file version " + std::to_string(version));
    if (header_bytes != SES_HEADER_BYTES) return bad("unexpected session header size " + std::to_string(header_bytes));
    if (ncard != expect.ncard)
        return bad("GPU count mismatch: session has TP" + std::to_string(ncard) + ", engine runs TP" + std::to_string(expect.ncard));
    if (kv_fmt_v != expect.kv_fmt)
        return bad(std::string("KV format mismatch: session has ") + ses_kv_fmt_name(kv_fmt_v) + ", engine runs " + ses_kv_fmt_name(expect.kv_fmt));
    if (nl != expect.nl || n_embd != expect.n_embd || vocab != expect.vocab)
        return bad("model geometry mismatch (layers/n_embd/vocab differ)");
    if (model_hash != expect.model_hash)
        return bad("model mismatch: session was saved with a different model or pack");
    if (lora_digest != expect.lora_digest)
        return bad("LoRA adapter digest mismatch");
    if (flags != expect.flags)
        return bad("engine configuration mismatch (MTP/QSA/GDN/EXL3 flags differ)");
    if (layout_hash != expect.layout_hash)
        return bad("TP card split layout mismatch (e.g. different --tp-weights)");
    if (n_tokens == 0 || (int64_t) n_tokens + 1 > (int64_t) max_ctx)
        return bad("session length (" + std::to_string(n_tokens) + " tokens) does not fit context (" + std::to_string(max_ctx) + ")");
    if (n_images > n_tokens)
        return bad("invalid image count (" + std::to_string(n_images) + " > " + std::to_string(n_tokens) + ")");

    uint64_t tok_bytes = 0, img_bytes = 0, cb_bytes = 0, expect_total = SES_HEADER_BYTES;
    if (fnx_mul_overflow_u64((uint64_t) n_tokens, 4u, &tok_bytes) ||
        fnx_mul_overflow_u64((uint64_t) n_images, 16u, &img_bytes) ||
        fnx_mul_overflow_u64((uint64_t) ncard, 8u, &cb_bytes) ||
        fnx_add_overflow_u64(expect_total, tok_bytes, &expect_total) ||
        fnx_add_overflow_u64(expect_total, img_bytes, &expect_total) ||
        fnx_add_overflow_u64(expect_total, cb_bytes, &expect_total) ||
        fnx_add_overflow_u64(expect_total, payload_bytes, &expect_total)) {
        return bad("session file size overflow");
    }
    if (expect_total != file_size) {
        return bad("session file size mismatch (expected " + std::to_string(expect_total) + " bytes, got " + std::to_string(file_size) + ")");
    }

    std::vector<uint8_t> tok_buf((size_t) tok_bytes);
    std::vector<uint8_t> img_buf((size_t) img_bytes);
    std::vector<uint8_t> cb_buf((size_t) cb_bytes);
    if (!ses_read_all(f, tok_buf.data(), tok_buf.size()) ||
        !ses_read_all(f, img_buf.data(), img_buf.size()) ||
        !ses_read_all(f, cb_buf.data(), cb_buf.size())) {
        res.error_kind = "io";
        res.error = "failed reading session metadata";
        return res;
    }

    auto st = std::make_shared<Engine::SeqState>();
    st->kv = true;
    st->lora_digest = lora_digest;
    st->tokens.resize(n_tokens);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const int tok = (int) get_u32_le(tok_buf.data() + (size_t) i * 4u);
        if (tok < 0 || (tok >= (int) expect.vocab && tok < Engine::IMAGE_TOK)) {
            return bad("session file contains out-of-range token id");
        }
        st->tokens[i] = tok;
    }
    st->images.resize(n_images);
    for (uint32_t i = 0; i < n_images; ++i) {
        const uint8_t* p = img_buf.data() + (size_t) i * 16u;
        Engine::Image im;
        im.cell = (int) get_u32_le(p + 0);
        im.n = (int) get_u32_le(p + 4);
        im.nx = (int) get_u32_le(p + 8);
        im.ny = (int) get_u32_le(p + 12);
        im.rows = nullptr;
        if (im.cell < 0 || im.n <= 0 || im.nx <= 0 || im.ny <= 0 ||
            (int64_t) im.nx * (int64_t) im.ny != (int64_t) im.n ||
            (int64_t) im.cell + (int64_t) im.n > (int64_t) n_tokens) {
            return bad("session file contains invalid image span");
        }
        st->images[i] = im;
    }

    st->bytes.assign(ncard, 0);
    st->host.assign(ncard, nullptr);
    uint64_t sum_cb = 0;
    for (uint32_t c = 0; c < ncard; ++c) {
        const uint64_t b = get_u64_le(cb_buf.data() + (size_t) c * 8u);
        if (b > (uint64_t) (std::numeric_limits<size_t>::max)() - 4096u) {
            return bad("session card payload size out of range");
        }
        if (fnx_add_overflow_u64(sum_cb, b, &sum_cb)) {
            return bad("session card payload size overflow");
        }
        st->bytes[c] = (size_t) b;
    }
    if (sum_cb != payload_bytes) {
        return bad("session card byte table does not match payload_bytes");
    }

    uint64_t cksum = 0xcbf29ce484222325ull;
    cksum = ses_fnv1a(tok_buf.data(), tok_buf.size(), cksum);
    cksum = ses_fnv1a(img_buf.data(), img_buf.size(), cksum);
    cksum = ses_fnv1a(cb_buf.data(), cb_buf.size(), cksum);

    uint64_t done = (uint64_t) SES_HEADER_BYTES + tok_bytes + img_bytes + cb_bytes;
    constexpr size_t kChunk = 16u << 20;  // 16 MiB
    for (uint32_t c = 0; c < ncard; ++c) {
        const size_t n = st->bytes[c];
        if (n == 0) continue;
        const size_t alloc_n = (n + 4095u) / 4096u * 4096u;
        st->host[c] = fnx_aligned_alloc(4096, alloc_n);
        if (!st->host[c]) {
            res.error_kind = "memory";
            res.error = "not enough host RAM to read session card buffer (" + std::to_string(n >> 20) + " MiB)";
            return res;
        }
        auto* dst = static_cast<uint8_t*>(st->host[c]);
        size_t off = 0;
        while (off < n) {
            const size_t take = std::min(kChunk, n - off);
            if (!ses_read_all(f, dst + off, take)) {
                res.error_kind = "io";
                res.error = "truncated or unreadable session payload";
                return res;
            }
            cksum = ses_fnv1a(dst + off, take, cksum);
            off += take;
            done += take;
            if (progress) progress(done, file_size);
        }
    }

    if (cksum != expect_cksum) {
        return bad("session file checksum mismatch (corrupt data)");
    }

    out_state = std::move(st);
    res.ok = true;
    res.tokens = n_tokens;
    res.bytes = (size_t) file_size;
    return res;
}

}  // namespace fnx
