// src/spec/suffix_drafter.cpp - see include/strata/spec/suffix_drafter.hpp.
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

namespace strata::spec {

namespace {

uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}

const char* sfx_env(const char* slender_name, const char* strata_name) {
    if (const char* e = std::getenv(slender_name); e != nullptr && e[0] != '\0') return e;
    if (const char* e = std::getenv(strata_name); e != nullptr && e[0] != '\0') return e;
    return nullptr;
}

struct Seg {
    int s, e;
    bool num;
};

// A column of numbers that is a polynomial (degree 0..3) of the row: backward difference table at the last known sample.
struct ColFit {
    bool ok = false;
    int deg = 0;
    int at = -1;
    long long tab[4] = {0, 0, 0, 0};
    long long advance() {
        for (int k = deg - 1; k >= 0; --k) tab[k] += tab[k + 1];
        return tab[0];
    }
};

bool fit_column(const std::vector<long long>& v, ColFit& f) {
    const int t = static_cast<int>(v.size());
    if (t < 3) return false;
    long long lvl[4][8];
    int len[4];
    for (int i = 0; i < t; ++i) lvl[0][i] = v[(size_t) i];
    len[0] = t;
    for (int k = 1; k < 4; ++k) {
        len[k] = (std::max)(0, len[k - 1] - 1);
        for (int i = 0; i < len[k]; ++i) lvl[k][i] = lvl[k - 1][i + 1] - lvl[k - 1][i];
    }
    for (int deg = 0; deg < 4; ++deg) {
        const int need = deg == 0 ? 3 : deg + 2;
        if (t < need || len[deg] < 2) continue;
        bool constant = true;
        for (int i = 1; i < len[deg]; ++i) constant = constant && lvl[deg][i] == lvl[deg][0];
        if (!constant) continue;
        f.ok = true;
        f.deg = deg;
        for (int k = 0; k <= deg; ++k) f.tab[k] = lvl[k][len[k] - 1];
        return true;
    }
    return false;
}

}  // namespace

int numeric_progression_draft(const std::vector<int32_t>& h, int d0, int max_k, int32_t* out) {
    const int n = static_cast<int>(h.size());
    if (d0 < 0 || n < 8 || max_k <= 0) return 0;
    auto isd = [&](int t) { return t >= d0 && t < d0 + 10; };
    const int W = (std::min)(n, 400);
    std::vector<Seg> segs;
    segs.reserve(96);
    for (int i = n - W; i < n;) {
        const bool d = isd(h[(size_t) i]);
        int j = i + 1;
        while (j < n && isd(h[(size_t) j]) == d) ++j;
        segs.push_back({i, j, d});
        i = j;
    }
    if (segs.size() > 1) segs.erase(segs.begin());
    std::vector<int> ns;
    for (size_t k = 0; k < segs.size(); ++k)
        if (segs[k].num) ns.push_back(static_cast<int>(k));
    const int m = static_cast<int>(ns.size());
    if (m < 4) return 0;
    const bool ends_num = segs.back().num;
    const int kn = ends_num ? m - 1 : m;
    std::vector<long long> val((size_t) kn, -1);
    for (int i = 0; i < kn; ++i) {
        const Seg& g = segs[(size_t) ns[(size_t) i]];
        if (g.e - g.s > 12) continue;
        long long x = 0;
        for (int j = g.s; j < g.e; ++j) x = x * 10 + (h[(size_t) j] - d0);
        val[(size_t) i] = x;
    }
    auto sep_len = [&](int i) { const Seg& g = segs[(size_t) ns[(size_t) i] + 1]; return g.e - g.s; };
    auto sep_tok = [&](int i, int j) { return h[(size_t) (segs[(size_t) ns[(size_t) i] + 1].s + j)]; };
    auto sep_eq = [&](int a, int b) {
        if (sep_len(a) != sep_len(b)) return false;
        for (int j = 0; j < sep_len(a); ++j)
            if (sep_tok(a, j) != sep_tok(b, j)) return false;
        return true;
    };
    for (int p = 1; p <= 8; ++p) {
        if (m < 3 * p + 1) break;
        bool same = true;
        for (int i = m - 1 - 2 * p; i <= m - 2 && same; ++i) same = sep_eq(i, i - p);
        if (!same) continue;
        auto tsep = [&](int c) {
            int j = m - 2;
            while (j >= 0 && j % p != c) --j;
            return j;
        };
        ColFit fits[8];
        bool fitted[8] = {false, false, false, false, false, false, false, false};
        for (int c = 0; c < p; ++c) {
            std::vector<long long> v;
            int last = -1;
            for (int i = kn - 1; i >= 0 && static_cast<int>(v.size()) < 6; --i)
                if (i % p == c) {
                    if (val[(size_t) i] < 0) { v.clear(); break; }
                    if (last < 0) last = i;
                    v.push_back(val[(size_t) i]);
                }
            std::reverse(v.begin(), v.end());
            if (last >= 0 && fit_column(v, fits[c])) {
                fits[c].at = last;
                fitted[c] = true;
            }
        }
        auto number_at = [&](int idx, long long& x) {
            const int c = idx % p;
            if (!fitted[c]) return false;
            ColFit& f = fits[c];
            while (f.at < idx) { x = f.advance(); f.at += p; }
            return x >= 0;
        };
        std::vector<int32_t> toks;
        int idx = m - 1;
        if (ends_num) {
            long long x = 0;
            if (!number_at(idx, x)) continue;
            const std::string d = std::to_string(x);
            const Seg& g = segs.back();
            const int lp = g.e - g.s;
            if (static_cast<int>(d.size()) < lp) continue;
            bool pre = true;
            for (int j = 0; j < lp && pre; ++j) pre = (d[(size_t) j] - '0') == h[(size_t) (g.s + j)] - d0;
            if (!pre) continue;
            for (size_t j = (size_t) lp; j < d.size(); ++j) toks.push_back(d0 + (d[j] - '0'));
            const int t = tsep(idx % p);
            if (t < 0) continue;
            for (int j = 0; j < sep_len(t); ++j) toks.push_back(sep_tok(t, j));
        } else {
            const int t = tsep(idx % p);
            if (t < 0) continue;
            const Seg& g = segs.back();
            const int lp = g.e - g.s;
            if (lp > sep_len(t)) continue;
            bool pre = true;
            for (int j = 0; j < lp && pre; ++j) pre = h[(size_t) (g.s + j)] == sep_tok(t, j);
            if (!pre) continue;
            for (int j = lp; j < sep_len(t); ++j) toks.push_back(sep_tok(t, j));
        }
        while (static_cast<int>(toks.size()) < max_k) {
            ++idx;
            long long x = 0;
            if (!number_at(idx, x)) break;
            const std::string d = std::to_string(x);
            for (char ch : d) toks.push_back(d0 + (ch - '0'));
            const int t = tsep(idx % p);
            if (t < 0) break;
            for (int j = 0; j < sep_len(t); ++j) toks.push_back(sep_tok(t, j));
        }
        const int k = (std::min)(max_k, static_cast<int>(toks.size()));
        if (k <= 0) continue;
        for (int i = 0; i < k; ++i) out[i] = toks[(size_t) i];
        return k;
    }
    return 0;
}

namespace {

constexpr int32_t kShadowSentinel = (std::numeric_limits<int32_t>::max)();
constexpr size_t kShadowMaxPromptTokens = 32768;
constexpr size_t kShadowMaxTotalTokens = 65536;
constexpr size_t kShadowChunkTokens = 8192;
constexpr size_t kShadowChunkOverlap = 128;
constexpr int kRawSilenceBypassMatch = 8;

std::string prefix_lines(const std::string& raw, char prefix) {
    if (raw.empty()) return {};
    std::string out;
    out.reserve(raw.size() + raw.size() / 16 + 10);
    out.push_back('\n');
    out.push_back(prefix);
    for (size_t i = 0; i < raw.size(); ++i) {
        const char c = raw[i];
        out.push_back(c);
        if (c == '\n' && i + 1 < raw.size()) out.push_back(prefix);
    }
    return out;
}

// Single L2-cache-friendly linear-time Suffix Automaton chunk.
class ChunkSam {
public:
    struct Match {
        int len = 0;
        size_t cont_pos = 0;
    };

    void clear() {
        tokens_.clear();
        states_.clear();
        edges_.clear();
        edge_mask_ = 0;
    }

    bool empty() const { return tokens_.empty() || states_.empty(); }

    void build(const int32_t* data, size_t N) {
        clear();
        if (N < 2) return;
        tokens_.assign(data, data + N);

        states_.reserve(N * 2 + 2);
        states_.push_back(State{});
        size_t ecap = 16;
        while (ecap < N * 8 + 16) ecap <<= 1;
        edges_.assign(ecap, Edge{});
        edge_mask_ = ecap - 1;

        int32_t last = 0;
        for (size_t p = 0; p < N; ++p) {
            const int32_t tok = tokens_[p];
            // B2 fix: sentinel separates disjoint views (e.g. diff ' '/'-'/'+', prompt/stripped/<think>);
            // reset SAM frontier to root so no state ever spans across a sentinel boundary.
            if (tok == kShadowSentinel) {
                last = 0;
                continue;
            }
            const int32_t cur = (int32_t) states_.size();
            State st;
            st.len = states_[(size_t) last].len + 1;
            if (p + 1 < N && tokens_[p + 1] != kShadowSentinel) {
                st.last_valid_pos = (uint32_t) p;
                st.has_valid = true;
            }
            states_.push_back(st);

            int32_t v = last;
            while (v >= 0 && find_edge(v, tok) < 0) {
                set_edge(v, tok, cur);
                v = states_[(size_t) v].link;
            }
            if (v < 0) {
                states_[(size_t) cur].link = 0;
            } else {
                const int32_t q = find_edge(v, tok);
                if (states_[(size_t) v].len + 1 == states_[(size_t) q].len) {
                    states_[(size_t) cur].link = q;
                } else {
                    const int32_t clone = (int32_t) states_.size();
                    State cst;
                    cst.len = states_[(size_t) v].len + 1;
                    cst.link = states_[(size_t) q].link;
                    states_.push_back(cst);
                    for (int32_t e = states_[(size_t) q].head_edge; e >= 0; e = edges_[(size_t) e].next_from_state) {
                        set_edge(clone, edges_[(size_t) e].tok, edges_[(size_t) e].next);
                    }
                    while (v >= 0 && find_edge(v, tok) == q) {
                        set_edge(v, tok, clone);
                        v = states_[(size_t) v].link;
                    }
                    states_[(size_t) q].link = clone;
                    states_[(size_t) cur].link = clone;
                }
            }
            last = cur;
        }

        // O(N) counting sort by descending len to propagate rightmost valid continuation position up suffix links.
        std::vector<int32_t> cnt(N + 1, 0);
        for (const State& s : states_) ++cnt[(size_t) s.len];
        for (size_t i = 1; i <= N; ++i) cnt[i] += cnt[i - 1];
        std::vector<int32_t> order(states_.size());
        for (int32_t i = (int32_t) states_.size() - 1; i >= 0; --i) {
            order[(size_t) (--cnt[(size_t) states_[(size_t) i].len])] = i;
        }
        for (int32_t idx = (int32_t) order.size() - 1; idx >= 0; --idx) {
            const int32_t u = order[(size_t) idx];
            const State& su = states_[(size_t) u];
            if (su.has_valid && su.link >= 0) {
                State& sp = states_[(size_t) su.link];
                if (!sp.has_valid || su.last_valid_pos > sp.last_valid_pos) {
                    sp.last_valid_pos = su.last_valid_pos;
                    sp.has_valid = true;
                }
            }
        }
    }

    Match match(const std::vector<int32_t>& hist, int min_match, int max_match) const {
        if (empty() || hist.empty() || max_match <= 0) return {};
        const size_t total = hist.size();
        const size_t L = (std::min)(total, (size_t) max_match);
        int32_t v = 0;
        int cur_len = 0;
        for (size_t i = total - L; i < total; ++i) {
            const int32_t tok = hist[i];
            int32_t nx = find_edge(v, tok);
            while (v >= 0 && nx < 0) {
                v = states_[(size_t) v].link;
                cur_len = (v >= 0) ? states_[(size_t) v].len : 0;
                nx = (v >= 0) ? find_edge(v, tok) : -1;
            }
            if (v < 0) {
                v = 0;
                cur_len = 0;
            } else {
                v = nx;
                ++cur_len;
            }
        }
        while (v > 0 && !states_[(size_t) v].has_valid) {
            v = states_[(size_t) v].link;
            cur_len = (v >= 0) ? states_[(size_t) v].len : 0;
        }
        if (v > 0 && states_[(size_t) v].has_valid && cur_len >= min_match) {
            const size_t cont = (size_t) states_[(size_t) v].last_valid_pos + 1;
            if (cont < tokens_.size() && tokens_[cont] != kShadowSentinel) {
                return {cur_len, cont};
            }
        }
        return {};
    }

    int emit(size_t cont_pos, int max_k, int32_t* out) const {
        int k = 0;
        const size_t N = tokens_.size();
        for (size_t p = cont_pos; p < N && k < max_k; ++p) {
            if (tokens_[p] == kShadowSentinel) break;
            out[k++] = tokens_[p];
        }
        return k;
    }

private:
    struct State {
        int32_t link = -1;
        int32_t len = 0;
        int32_t head_edge = -1;
        uint32_t last_valid_pos = 0;
        bool has_valid = false;
    };
    struct Edge {
        int32_t state = -1;
        int32_t tok = 0;
        int32_t next = -1;
        int32_t next_from_state = -1;
    };

    static uint64_t edge_key(int32_t st, int32_t tok) {
        return ((uint64_t) (uint32_t) st << 32) | (uint32_t) tok;
    }

    int32_t find_edge(int32_t st, int32_t tok) const {
        const uint64_t k = edge_key(st, tok);
        size_t idx = (size_t) mix(k) & edge_mask_;
        for (size_t probes = 0; probes <= edge_mask_; ++probes) {
            if (edges_[idx].state < 0) return -1;
            if (edges_[idx].state == st && edges_[idx].tok == tok) return edges_[idx].next;
            idx = (idx + 1) & edge_mask_;
        }
        return -1;
    }

    void set_edge(int32_t st, int32_t tok, int32_t target) {
        const uint64_t k = edge_key(st, tok);
        size_t idx = (size_t) mix(k) & edge_mask_;
        for (size_t probes = 0; probes <= edge_mask_; ++probes) {
            if (edges_[idx].state < 0) {
                edges_[idx].state = st;
                edges_[idx].tok = tok;
                edges_[idx].next = target;
                edges_[idx].next_from_state = states_[(size_t) st].head_edge;
                states_[(size_t) st].head_edge = (int32_t) idx;
                return;
            }
            if (edges_[idx].state == st && edges_[idx].tok == tok) {
                edges_[idx].next = target;
                return;
            }
            idx = (idx + 1) & edge_mask_;
        }
    }

    std::vector<int32_t> tokens_;
    std::vector<State> states_;
    std::vector<Edge> edges_;
    size_t edge_mask_ = 0;
};

// Reverse-chunked Suffix Automaton: builds overlapping L2-cache-friendly chunks newest-first so recency
// tie-breaking is preserved, seam-spanning matches are never missed, and long prompts stay fast.
class ShadowSam {
public:
    struct Match {
        int len = 0;
        size_t chunk_idx = 0;
        size_t cont_pos = 0;
    };

    void clear() { chunks_.clear(); }
    bool empty() const { return chunks_.empty(); }

    void build(const std::vector<int32_t>& tokens) {
        clear();
        if (tokens.size() < 2) return;
        const size_t total = tokens.size();
        const size_t base = total > kShadowMaxTotalTokens ? (total - kShadowMaxTotalTokens) : 0;
        const size_t len = total - base;
        if (len <= kShadowChunkTokens) {
            chunks_.resize(1);
            chunks_[0].build(tokens.data() + base, len);
            if (chunks_[0].empty()) chunks_.clear();
            return;
        }
        // Build overlapping chunks in reverse order (newest chunk at index 0).
        size_t end = total;
        while (end > base) {
            const size_t start = (end - base > kShadowChunkTokens) ? (end - kShadowChunkTokens) : base;
            ChunkSam ch;
            ch.build(tokens.data() + start, end - start);
            if (!ch.empty()) chunks_.push_back(std::move(ch));
            if (start == base) break;
            end = start + kShadowChunkOverlap;
        }
    }

    Match match(const std::vector<int32_t>& hist, int min_match, int max_match) const {
        if (chunks_.empty() || hist.empty() || max_match <= 0) return {};
        Match best{};
        for (size_t ci = 0; ci < chunks_.size(); ++ci) {
            const ChunkSam::Match m = chunks_[ci].match(hist, min_match, max_match);
            if (m.len > best.len) {
                best.len = m.len;
                best.chunk_idx = ci;
                best.cont_pos = m.cont_pos;
                if (best.len >= max_match) break;
            }
        }
        return best;
    }

    int emit(const Match& m, int max_k, int32_t* out) const {
        if (m.len <= 0 || m.chunk_idx >= chunks_.size()) return 0;
        return chunks_[m.chunk_idx].emit(m.cont_pos, max_k, out);
    }

private:
    std::vector<ChunkSam> chunks_;
};

struct SilenceTracker {
    static constexpr int kWindow = 8;
    static constexpr int kSilentRounds = 16;
    static constexpr int kMaxSilentRounds = 64;
    std::array<uint8_t, kWindow> ring{};
    int count = 0;
    int pos = 0;
    int silent_for = 0;
    int streak_trips = 0;

    void reset() {
        ring.fill(0);
        count = 0;
        pos = 0;
        silent_for = 0;
        streak_trips = 0;
    }

    bool is_silenced() const { return silent_for > 0; }

    bool check_and_tick() {
        if (silent_for > 0) {
            --silent_for;
            return true;
        }
        return false;
    }

    void observe(int proposed, int accepted) {
        if (proposed <= 0) return;
        if (accepted > 0) streak_trips = 0;
        ring[(size_t) pos] = accepted > 0 ? 1u : 0u;
        pos = (pos + 1) % kWindow;
        if (count < kWindow) ++count;
        if (count == kWindow) {
            int hits = 0;
            for (uint8_t h : ring) hits += (int) h;
            if (hits == 0) {
                // First silence window is always exact kSilentRounds (16); consecutive 0-hit windows escalate up to 64.
                const int dur = (std::min)(kMaxSilentRounds, kSilentRounds << (std::min)(streak_trips, 2));
                silent_for = dur;
                ++streak_trips;
                ring.fill(0);
                count = 0;
                pos = 0;
            }
        }
    }
};

// Helper to iterate bytes of raw UTF-8 or GPT-2 byte-level BPE piece (Ġ -> ' ', Ċ -> '\n', ĉ -> '\t').
template <typename Fn>
void feed_bpe_piece_bytes(const char* data, size_t len, Fn&& fn) {
    if (data == nullptr || len == 0) return;
    for (size_t i = 0; i < len; ++i) {
        const uint8_t b0 = (uint8_t) data[i];
        if (b0 == 0xC4u && i + 1 < len) {
            const uint8_t b1 = (uint8_t) data[i + 1];
            if (b1 == 0xA0u) { if (!fn(' ')) return; ++i; continue; }
            if (b1 == 0x8Au) { if (!fn('\n')) return; ++i; continue; }
            if (b1 == 0x89u) { if (!fn('\t')) return; ++i; continue; }
        }
        if (!fn((char) b0)) return;
    }
}

struct JsonCueState {
    bool triggered = false;
    bool saw_json_struct = false;
    bool prev_backslash = false;
    bool pending_bs_n = false;
    int esc_quote_count = 0;
    char tail[4]{};
    int tail_len = 0;

    void reset() {
        triggered = false;
        saw_json_struct = false;
        prev_backslash = false;
        pending_bs_n = false;
        esc_quote_count = 0;
        tail_len = 0;
    }

    void push_byte(char c, bool struct_only) {
        if (triggered) return;
        if (tail_len == 4) {
            tail[0] = tail[1]; tail[1] = tail[2]; tail[2] = tail[3];
            tail[3] = c;
        } else {
            tail[tail_len++] = c;
        }
        if (!saw_json_struct) {
            if (tail_len >= 2) {
                const char a = tail[tail_len - 2], b = tail[tail_len - 1];
                if ((a == '{' || a == '[') && b == '"') saw_json_struct = true;
            }
            if (tail_len >= 3) {
                const char a = tail[tail_len - 3], b = tail[tail_len - 2], d = tail[tail_len - 1];
                if (a == '"' && b == ':' && d == '"') saw_json_struct = true;
            }
            if (tail_len == 4) {
                if (tail[0] == '"' && tail[1] == ':' && (tail[2] == ' ' || tail[2] == '\t') && tail[3] == '"') {
                    saw_json_struct = true;
                }
            }
        }
        if (struct_only) return;

        if (pending_bs_n) {
            pending_bs_n = false;
            if (!(c >= 'a' && c <= 'z')) {
                triggered = true;
                return;
            }
        }
        if (prev_backslash) {
            prev_backslash = false;
            if (c == 'n') {
                if (saw_json_struct) { triggered = true; return; }
                pending_bs_n = true;
                return;
            }
            if (c == '"') {
                if (saw_json_struct || ++esc_quote_count >= 2) { triggered = true; return; }
                return;
            }
        } else if (c == '\\') {
            prev_backslash = true;
        }
    }

    void feed_piece(const char* data, size_t len, bool struct_only = false) {
        if (triggered) return;
        feed_bpe_piece_bytes(data, len, [&](char c) {
            push_byte(c, struct_only);
            return !triggered;
        });
    }
};

struct DiffCueState {
    static constexpr uint32_t kPairWindowBytes = 256;
    bool triggered = false;
    bool saw_hdr_minus = false;
    bool saw_hdr_plus = false;
    uint32_t bytes_seen = 0;
    uint32_t last_minus_byte = 0;
    uint32_t last_plus_byte = 0;
    bool has_minus = false;
    bool has_plus = false;
    char tail[4]{};
    int tail_len = 0;

    void reset() {
        triggered = false;
        saw_hdr_minus = false;
        saw_hdr_plus = false;
        bytes_seen = 0;
        last_minus_byte = 0;
        last_plus_byte = 0;
        has_minus = false;
        has_plus = false;
        tail_len = 0;
    }

    void push_byte(char c) {
        if (triggered) return;
        ++bytes_seen;
        if (tail_len == 4) {
            tail[0] = tail[1]; tail[1] = tail[2]; tail[2] = tail[3];
            tail[3] = c;
        } else {
            tail[tail_len++] = c;
        }
        if (tail_len >= 2) {
            const char a = tail[tail_len - 2], b = tail[tail_len - 1];
            if (a == '\n' && b == '-') { last_minus_byte = bytes_seen; has_minus = true; }
            if (a == '\n' && b == '+') { last_plus_byte = bytes_seen; has_plus = true; }
        }
        if (tail_len == 4) {
            if (tail[0] == '@' && tail[1] == '@' && tail[2] == ' ' && tail[3] == '-') { triggered = true; return; }
            if (tail[0] == '-' && tail[1] == '-' && tail[2] == '-' && tail[3] == ' ') saw_hdr_minus = true;
            if (tail[0] == '+' && tail[1] == '+' && tail[2] == '+' && tail[3] == ' ') saw_hdr_plus = true;
        }
        if (saw_hdr_minus && saw_hdr_plus) {
            triggered = true;
            return;
        }
        if (has_minus && has_plus) {
            const uint32_t dist = (last_minus_byte > last_plus_byte)
                ? (last_minus_byte - last_plus_byte) : (last_plus_byte - last_minus_byte);
            if (dist <= kPairWindowBytes) triggered = true;
        }
    }

    void feed_piece(const char* data, size_t len) {
        if (triggered) return;
        feed_bpe_piece_bytes(data, len, [&](char c) {
            push_byte(c);
            return !triggered;
        });
    }
};

// Zero-alloc monotonic line-number cue detector over token pieces (triggers iff >= 3 consecutive
// lines share a delimiter among ':', '|', '\t', or UTF-8 '→' with strictly increasing line numbers).
struct LineNumCueState {
    bool triggered = false;
    enum Phase { kLeadWs, kDigits, kArrow1, kArrow2, kRest } phase = kLeadWs;
    int ws_count = 0;
    int dig_count = 0;
    int64_t cur_num = 0;
    int cur_delim = 0;      // 1=':', 2='|', 3='\t', 4='→'
    bool line_ok = false;

    int prev_delim = 0;
    int64_t prev_num = -1;
    int run_len = 0;
    int step1_cnt = 0;

    void reset() {
        triggered = false;
        phase = kLeadWs;
        ws_count = 0;
        dig_count = 0;
        cur_num = 0;
        cur_delim = 0;
        line_ok = false;
        prev_delim = 0;
        prev_num = -1;
        run_len = 0;
        step1_cnt = 0;
    }

    void finish_line() {
        if (line_ok) {
            if (run_len > 0 && cur_delim == prev_delim && cur_num > prev_num && (cur_num - prev_num) <= 5) {
                if (cur_num == prev_num + 1) ++step1_cnt;
                ++run_len;
                prev_num = cur_num;
                if (run_len >= 3 && step1_cnt >= (run_len - 1) / 2) triggered = true;
            } else {
                prev_delim = cur_delim;
                prev_num = cur_num;
                run_len = 1;
                step1_cnt = 0;
            }
        } else {
            run_len = 0;
            prev_delim = 0;
            step1_cnt = 0;
        }
        phase = kLeadWs;
        ws_count = 0;
        dig_count = 0;
        cur_num = 0;
        cur_delim = 0;
        line_ok = false;
    }

    void push_byte(char c) {
        if (triggered) return;
        if (c == '\n') {
            finish_line();
            return;
        }
        const uint8_t b = (uint8_t) c;
        switch (phase) {
        case kLeadWs:
            if (c == ' ' && ws_count < 8) { ++ws_count; return; }
            if (c >= '0' && c <= '9') {
                cur_num = c - '0';
                dig_count = 1;
                phase = kDigits;
                return;
            }
            phase = kRest;
            return;
        case kDigits:
            if (c >= '0' && c <= '9' && dig_count < 7) {
                cur_num = cur_num * 10 + (c - '0');
                ++dig_count;
                return;
            }
            if (c == ':') { cur_delim = 1; line_ok = true; phase = kRest; return; }
            if (c == '|') { cur_delim = 2; line_ok = true; phase = kRest; return; }
            if (c == '\t') { cur_delim = 3; line_ok = true; phase = kRest; return; }
            if (b == 0xE2u) { phase = kArrow1; return; }
            phase = kRest;
            return;
        case kArrow1:
            if (b == 0x86u) { phase = kArrow2; return; }
            phase = kRest;
            return;
        case kArrow2:
            if (b == 0x92u) { cur_delim = 4; line_ok = true; }
            phase = kRest;
            return;
        case kRest:
            return;
        }
    }

    void feed_piece(const char* data, size_t len) {
        if (triggered) return;
        feed_bpe_piece_bytes(data, len, [&](char c) {
            push_byte(c);
            return !triggered;
        });
    }
};

// Zero-alloc <think> ... </think> token boundary tracker (handles both atomic special tokens and split pieces).
struct ThinkCueState {
    bool in_think = false;
    bool closed = false;
    size_t start_tok = 0;
    size_t end_tok = 0;
    char tail[8]{};
    int tail_len = 0;

    void reset() {
        in_think = false;
        closed = false;
        start_tok = 0;
        end_tok = 0;
        tail_len = 0;
    }

    bool tail_eq(const char* s, int n) const {
        if (tail_len < n) return false;
        return std::memcmp(tail + (tail_len - n), s, (size_t) n) == 0;
    }

    void push_byte(char c, size_t tok_idx) {
        if (tail_len == 8) {
            std::memmove(tail, tail + 1, 7);
            tail[7] = c;
        } else {
            tail[tail_len++] = c;
        }
        if (!in_think && tail_eq("<think>", 7)) {
            in_think = true;
            start_tok = tok_idx + 1;
        } else if (in_think && tail_eq("</think>", 8)) {
            in_think = false;
            if (tok_idx > start_tok) {
                end_tok = tok_idx;
                closed = true;
            }
        }
    }

    void feed_token_id(int32_t tok, size_t tok_idx, int32_t open_id, int32_t close_id) {
        if (open_id >= 0 && tok == open_id) {
            in_think = true;
            start_tok = tok_idx + 1;
            tail_len = 0;
        } else if (close_id >= 0 && tok == close_id && in_think) {
            in_think = false;
            if (tok_idx > start_tok) {
                end_tok = tok_idx;
                closed = true;
            }
            tail_len = 0;
        }
    }

    void feed_piece(const char* data, size_t len, size_t tok_idx) {
        feed_bpe_piece_bytes(data, len, [&](char c) {
            push_byte(c, tok_idx);
            return true;
        });
    }
};

struct ParsedLine {
    size_t start = 0;
    size_t end = 0;          // excludes '\n'
    bool has_nl = false;
    bool has_num = false;
    int delim = 0;           // 1=':', 2='|', 3='\t', 4='→'
    int64_t num = 0;
    size_t after_delim = 0;  // byte index immediately after delimiter
    bool has_space_after = false;
    bool empty_body = false; // no non-CR chars after delimiter
};

ParsedLine parse_numbered_line(const std::string& raw, size_t start, size_t end, bool has_nl) {
    ParsedLine pl;
    pl.start = start;
    pl.end = end;
    pl.has_nl = has_nl;
    const size_t eff_end = (end > start && raw[end - 1] == '\r') ? (end - 1) : end;
    size_t p = start;
    int ws = 0;
    while (p < eff_end && raw[p] == ' ' && ws < 8) { ++p; ++ws; }
    int64_t val = 0;
    int nd = 0;
    while (p < eff_end && raw[p] >= '0' && raw[p] <= '9' && nd < 7) {
        val = val * 10 + (raw[p] - '0');
        ++p;
        ++nd;
    }
    if (nd == 0 || p >= eff_end) return pl;
    int delim = 0;
    size_t ad = p;
    if (raw[p] == ':') { delim = 1; ad = p + 1; }
    else if (raw[p] == '|') { delim = 2; ad = p + 1; }
    else if (raw[p] == '\t') { delim = 3; ad = p + 1; }
    else if ((uint8_t) raw[p] == 0xE2u && p + 2 < eff_end &&
             (uint8_t) raw[p + 1] == 0x86u && (uint8_t) raw[p + 2] == 0x92u) {
        delim = 4;
        ad = p + 3;
    }
    if (delim == 0) return pl;
    pl.has_num = true;
    pl.delim = delim;
    pl.num = val;
    pl.after_delim = ad;
    pl.empty_body = (ad >= eff_end);
    pl.has_space_after = (!pl.empty_body && raw[ad] == ' ');
    return pl;
}

}  // namespace

std::string shadow_json_escape(const std::string& raw) {
    std::string out;
    out.reserve(raw.size() + raw.size() / 8 + 16);
    static const char kHex[] = "0123456789abcdef";
    for (unsigned char c : raw) {
        switch (c) {
        case '"': out.append("\\\""); break;
        case '\\': out.append("\\\\"); break;
        case '\n': out.append("\\n"); break;
        case '\r': out.append("\\r"); break;
        case '\t': out.append("\\t"); break;
        default:
            if (c < 0x20u) {
                out.append("\\u00");
                out.push_back(kHex[(c >> 4) & 0xFu]);
                out.push_back(kHex[c & 0xFu]);
            } else {
                out.push_back((char) c);
            }
            break;
        }
    }
    return out;
}

std::string shadow_strip_line_numbers(const std::string& raw, bool* stripped_any) {
    if (stripped_any != nullptr) *stripped_any = false;
    if (raw.empty()) return {};

    std::vector<ParsedLine> lines;
    lines.reserve(raw.size() / 32 + 8);
    size_t pos = 0;
    const size_t N = raw.size();
    while (pos < N) {
        const size_t nl = raw.find('\n', pos);
        if (nl == std::string::npos) {
            lines.push_back(parse_numbered_line(raw, pos, N, false));
            pos = N;
        } else {
            lines.push_back(parse_numbered_line(raw, pos, nl, true));
            pos = nl + 1;
        }
    }

    const size_t L = lines.size();
    std::vector<size_t> strip_to(L, 0);
    std::vector<uint8_t> do_strip(L, 0);
    bool any = false;

    size_t i = 0;
    while (i < L) {
        if (!lines[i].has_num) { ++i; continue; }
        size_t j = i + 1;
        int step1 = 0;
        while (j < L && lines[j].has_num && lines[j].delim == lines[i].delim &&
               lines[j].num > lines[j - 1].num && (lines[j].num - lines[j - 1].num) <= 5) {
            if (lines[j].num == lines[j - 1].num + 1) ++step1;
            ++j;
        }
        const size_t run = j - i;
        if (run >= 3 && step1 >= (int) ((run - 1) / 2)) {
            bool strip_one_sp = false;
            if (lines[i].delim == 1 || lines[i].delim == 2) {
                bool all_sp = true;
                bool saw_non_empty = false;
                for (size_t k = i; k < j; ++k) {
                    if (lines[k].empty_body) continue;
                    saw_non_empty = true;
                    if (!lines[k].has_space_after) { all_sp = false; break; }
                }
                strip_one_sp = saw_non_empty && all_sp;
            }
            for (size_t k = i; k < j; ++k) {
                do_strip[k] = 1;
                strip_to[k] = lines[k].after_delim + ((strip_one_sp && lines[k].has_space_after) ? 1u : 0u);
            }
            any = true;
        }
        i = j;
    }

    if (stripped_any != nullptr) *stripped_any = any;
    if (!any) return raw;

    std::string out;
    out.reserve(raw.size());
    for (size_t k = 0; k < L; ++k) {
        const size_t s = do_strip[k] ? strip_to[k] : lines[k].start;
        if (s < lines[k].end) out.append(raw.data() + s, lines[k].end - s);
        if (lines[k].has_nl) out.push_back('\n');
    }
    return out;
}

struct SuffixDrafter::ShadowState {
    ShadowCodec codec{};
    int32_t think_open_id = -1;
    int32_t think_close_id = -1;
    size_t prompt_len = 0;
    size_t cue_scanned = 0;
    bool prompt_tail_checked = false;
    bool prompt_linenum_checked = false;

    JsonCueState json_cue;
    DiffCueState diff_cue;
    LineNumCueState linenum_cue;
    ThinkCueState think_cue;

    bool json_built = false;
    bool diff_built = false;
    bool linenum_built = false;
    bool think_built = false;
    bool json_has_think = false;
    bool diff_has_think = false;

    ShadowSam json_sam;
    ShadowSam diff_sam;
    ShadowSam linenum_sam;
    ShadowSam think_sam;

    SilenceTracker raw_silence;
    SilenceTracker json_silence;
    SilenceTracker diff_silence;
    SilenceTracker linenum_silence;
    SilenceTracker think_silence;

    bool prompt_decoded = false;
    std::string prompt_raw;
    bool prompt_stripped_ready = false;
    bool prompt_had_linenum = false;
    std::string prompt_stripped;

    bool think_decoded = false;
    std::string think_raw;

    void reset_session() {
        prompt_len = 0;
        cue_scanned = 0;
        prompt_tail_checked = false;
        prompt_linenum_checked = false;
        json_cue.reset();
        diff_cue.reset();
        linenum_cue.reset();
        think_cue.reset();
        json_built = false;
        diff_built = false;
        linenum_built = false;
        think_built = false;
        json_has_think = false;
        diff_has_think = false;
        json_sam.clear();
        diff_sam.clear();
        linenum_sam.clear();
        think_sam.clear();
        raw_silence.reset();
        json_silence.reset();
        diff_silence.reset();
        linenum_silence.reset();
        think_silence.reset();
        prompt_decoded = false;
        prompt_raw.clear();
        prompt_stripped_ready = false;
        prompt_had_linenum = false;
        prompt_stripped.clear();
        think_decoded = false;
        think_raw.clear();
    }

    bool ensure_prompt_decoded(const std::vector<int32_t>& hist) {
        if (prompt_decoded) return !prompt_raw.empty();
        prompt_decoded = true;
        if (codec.decode == nullptr || prompt_len == 0) return false;
        const size_t n_avail = (std::min)(prompt_len, hist.size());
        const size_t start = n_avail > kShadowMaxPromptTokens ? (n_avail - kShadowMaxPromptTokens) : 0;
        if (!codec.decode(codec.ctx, hist.data() + start, n_avail - start, prompt_raw)) {
            prompt_raw.clear();
            return false;
        }
        return !prompt_raw.empty();
    }

    bool ensure_prompt_stripped(const std::vector<int32_t>& hist) {
        if (prompt_stripped_ready) return prompt_had_linenum;
        prompt_stripped_ready = true;
        if (!ensure_prompt_decoded(hist)) return false;
        prompt_stripped = shadow_strip_line_numbers(prompt_raw, &prompt_had_linenum);
        if (!prompt_had_linenum) prompt_stripped.clear();
        return prompt_had_linenum;
    }

    bool ensure_think_decoded(const std::vector<int32_t>& hist) {
        if (think_decoded) return !think_raw.empty();
        if (!think_cue.closed || think_cue.end_tok <= think_cue.start_tok || codec.decode == nullptr) return false;
        think_decoded = true;
        const size_t hi = (std::min)(think_cue.end_tok, hist.size());
        if (hi <= think_cue.start_tok) return false;
        const size_t lo = (hi - think_cue.start_tok > kShadowMaxPromptTokens) ? (hi - kShadowMaxPromptTokens) : think_cue.start_tok;
        if (!codec.decode(codec.ctx, hist.data() + lo, hi - lo, think_raw)) {
            think_raw.clear();
            return false;
        }
        return !think_raw.empty();
    }

    void check_prompt_linenum(const std::vector<int32_t>& hist) {
        if (prompt_linenum_checked) return;
        prompt_linenum_checked = true;
        if (codec.piece == nullptr || prompt_len == 0) return;
        const size_t n_avail = (std::min)(prompt_len, hist.size());
        const size_t start = n_avail > kShadowMaxPromptTokens ? (n_avail - kShadowMaxPromptTokens) : 0;
        for (size_t i = start; i < n_avail && !linenum_cue.triggered; ++i) {
            const char* data = nullptr;
            size_t len = 0;
            if (codec.piece(codec.ctx, hist[i], &data, &len)) {
                linenum_cue.feed_piece(data, len);
            }
        }
        if (!linenum_cue.triggered) linenum_cue.finish_line();
    }

    void ensure_linenum_built(const std::vector<int32_t>& hist) {
        if (linenum_built) return;
        linenum_built = true;
        if (codec.encode == nullptr || !ensure_prompt_stripped(hist)) return;
        std::vector<int32_t> toks;
        if (codec.encode(codec.ctx, prompt_stripped.data(), prompt_stripped.size(), toks) && toks.size() >= 2) {
            linenum_sam.build(toks);
        }
    }

    void ensure_think_built(const std::vector<int32_t>& hist, bool v3_on) {
        if (think_built || !think_cue.closed) return;
        const size_t hi = (std::min)(think_cue.end_tok, hist.size());
        if (hi <= think_cue.start_tok || (hi - think_cue.start_tok) < 8) return;
        think_built = true;
        const size_t lo = (hi - think_cue.start_tok > kShadowMaxPromptTokens) ? (hi - kShadowMaxPromptTokens) : think_cue.start_tok;
        std::vector<int32_t> toks(hist.begin() + (std::ptrdiff_t) lo, hist.begin() + (std::ptrdiff_t) hi);
        // Zero-decode fast path: only decode/re-encode <think> if v3 line-number cue fires inside <think> pieces.
        if (v3_on && codec.piece != nullptr && codec.encode != nullptr) {
            LineNumCueState tlc;
            for (size_t i = lo; i < hi && !tlc.triggered; ++i) {
                const char* data = nullptr;
                size_t len = 0;
                if (codec.piece(codec.ctx, hist[i], &data, &len)) tlc.feed_piece(data, len);
            }
            if (!tlc.triggered) tlc.finish_line();
            if (tlc.triggered && ensure_think_decoded(hist)) {
                bool stripped_any = false;
                const std::string tstrip = shadow_strip_line_numbers(think_raw, &stripped_any);
                if (stripped_any) {
                    std::vector<int32_t> stoks;
                    if (codec.encode(codec.ctx, tstrip.data(), tstrip.size(), stoks) && stoks.size() >= 2) {
                        toks.push_back(kShadowSentinel);
                        toks.insert(toks.end(), stoks.begin(), stoks.end());
                    }
                }
            }
        }
        if (toks.size() >= 2) think_sam.build(toks);
    }

    void ensure_json_built(const std::vector<int32_t>& hist, bool v3_on) {
        const bool want_think = v3_on && think_cue.closed && (think_cue.end_tok > think_cue.start_tok + 7);
        if (json_built && (!want_think || json_has_think)) return;
        json_built = true;
        if (want_think) json_has_think = true;
        if (codec.encode == nullptr) return;

        std::vector<int32_t> combined;
        std::vector<int32_t> part;
        auto add_escaped = [&](const std::string& raw_src) {
            if (raw_src.empty()) return;
            const std::string escaped = shadow_json_escape(raw_src);
            if (escaped.size() == raw_src.size()) return;   // nothing escaped -> raw suffix already matches
            part.clear();
            if (codec.encode(codec.ctx, escaped.data(), escaped.size(), part) && !part.empty()) {
                if (!combined.empty()) combined.push_back(kShadowSentinel);
                combined.insert(combined.end(), part.begin(), part.end());
            }
        };

        if (ensure_prompt_decoded(hist)) {
            add_escaped(prompt_raw);
            if (v3_on && linenum_cue.triggered && ensure_prompt_stripped(hist)) {
                add_escaped(prompt_stripped);
            }
        }
        if (want_think && ensure_think_decoded(hist)) {
            add_escaped(think_raw);
        }
        if (combined.size() >= 2) json_sam.build(combined);
    }

    void ensure_diff_built(const std::vector<int32_t>& hist, bool v3_on) {
        const bool want_think = v3_on && think_cue.closed && (think_cue.end_tok > think_cue.start_tok + 7);
        if (diff_built && (!want_think || diff_has_think)) return;
        diff_built = true;
        if (want_think) diff_has_think = true;
        if (codec.encode == nullptr) return;

        std::vector<int32_t> combined;
        std::vector<int32_t> part;
        auto add_diff_views = [&](const std::string& raw_src) {
            if (raw_src.empty()) return;
            for (const char pref : {' ', '-', '+'}) {
                const std::string view = prefix_lines(raw_src, pref);
                if (view.empty()) continue;
                part.clear();
                if (codec.encode(codec.ctx, view.data(), view.size(), part) && !part.empty()) {
                    if (!combined.empty()) combined.push_back(kShadowSentinel);
                    combined.insert(combined.end(), part.begin(), part.end());
                }
            }
        };

        if (ensure_prompt_decoded(hist)) {
            add_diff_views(prompt_raw);
            if (v3_on && linenum_cue.triggered && ensure_prompt_stripped(hist)) {
                add_diff_views(prompt_stripped);
            }
        }
        if (want_think && ensure_think_decoded(hist)) {
            add_diff_views(think_raw);
        }
        if (combined.size() >= 2) diff_sam.build(combined);
    }

    void scan_prompt_tail_token(int32_t tok, size_t tok_idx) {
        if (think_open_id >= 0 || think_close_id >= 0) {
            think_cue.feed_token_id(tok, tok_idx, think_open_id, think_close_id);
        }
        const char* data = nullptr;
        size_t len = 0;
        if (codec.piece != nullptr && codec.piece(codec.ctx, tok, &data, &len)) {
            if (!json_cue.saw_json_struct) json_cue.feed_piece(data, len, true);
            think_cue.feed_piece(data, len, tok_idx);
            return;
        }
        if (!json_cue.saw_json_struct && codec.decode != nullptr) {
            std::string tmp;
            if (codec.decode(codec.ctx, &tok, 1, tmp)) {
                json_cue.feed_piece(tmp.data(), tmp.size(), true);
                think_cue.feed_piece(tmp.data(), tmp.size(), tok_idx);
            }
        }
    }

    void scan_token(int32_t tok, size_t tok_idx, JsonCueState& jc, DiffCueState& dc, ThinkCueState* tc) const {
        if (tc != nullptr && (think_open_id >= 0 || think_close_id >= 0)) {
            tc->feed_token_id(tok, tok_idx, think_open_id, think_close_id);
        }
        if (jc.triggered && dc.triggered && (tc == nullptr || tc->closed)) return;
        const char* data = nullptr;
        size_t len = 0;
        if (codec.piece != nullptr && codec.piece(codec.ctx, tok, &data, &len)) {
            if (!jc.triggered) jc.feed_piece(data, len, false);
            if (!dc.triggered) dc.feed_piece(data, len);
            if (tc != nullptr) tc->feed_piece(data, len, tok_idx);
            return;
        }
        if (codec.decode != nullptr) {
            std::string tmp;
            if (codec.decode(codec.ctx, &tok, 1, tmp)) {
                if (!jc.triggered) jc.feed_piece(tmp.data(), tmp.size(), false);
                if (!dc.triggered) dc.feed_piece(tmp.data(), tmp.size());
                if (tc != nullptr) tc->feed_piece(tmp.data(), tmp.size(), tok_idx);
            }
        }
    }
};

namespace {
int g_sfx_v2_default = 1;
int g_sfx_v3_default = 1;
}  // namespace

void SuffixDrafter::set_v2_default(bool on) { g_sfx_v2_default = on ? 1 : 0; }

bool SuffixDrafter::v2_default() {
    if (const char* e = sfx_env("SLENDER_SUFFIX_V2", "STRATA_SUFFIX_V2"); e != nullptr) return e[0] != '0';
    return g_sfx_v2_default != 0;
}

void SuffixDrafter::set_v3_default(bool on) { g_sfx_v3_default = on ? 1 : 0; }

bool SuffixDrafter::v3_default() {
    if (const char* e = sfx_env("SLENDER_SUFFIX_V3", "STRATA_SUFFIX_V3"); e != nullptr) return e[0] != '0';
    return g_sfx_v3_default != 0;
}

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_((std::max)(3, min_match)), max_match_((std::max)(min_match_, max_match)) {
    v2_ = v2_default();
    v3_ = v2_ && v3_default();
    ways_ = v2_ ? WAYS : 4;
    size_t want_max = 1;
    const size_t min_cap = (std::max)(capacity_tokens, size_t(4)) * 2u;
    while (want_max < min_cap && want_max < (size_t(1) << 26)) want_max <<= 1;
    max_cap_ = want_max;
    const size_t cap = (std::min)(max_cap_, kFirstCap);
    table_.assign(cap, Slot{});
    if (v2_) table6_.assign(cap, Slot{});
    mask_ = cap - 1;
    hist_.reserve((std::min)(capacity_tokens, size_t(4096)));
}

void SuffixDrafter::configure_from_env() {
    if (const char* c = sfx_env("SLENDER_SUFFIX_CONS", "STRATA_SUFFIX_CONS"); c != nullptr)
        cons_single_ = (std::max)(0, std::atoi(c));
    if (const char* d = sfx_env("SLENDER_SUFFIX_DIGIT0", "STRATA_SUFFIX_DIGIT0"); d != nullptr)
        digit0_ = std::atoi(d);
}

SuffixDrafter::~SuffixDrafter() = default;
SuffixDrafter::SuffixDrafter(SuffixDrafter&&) noexcept = default;
SuffixDrafter& SuffixDrafter::operator=(SuffixDrafter&&) noexcept = default;

void SuffixDrafter::set_shadow_codec(ShadowCodec codec) {
    if (!shadow_) shadow_ = std::make_unique<ShadowState>();
    shadow_->codec = codec;
}

void SuffixDrafter::set_think_tokens(int32_t open_id, int32_t close_id) {
    if (!shadow_) shadow_ = std::make_unique<ShadowState>();
    shadow_->think_open_id = open_id;
    shadow_->think_close_id = close_id;
}

void SuffixDrafter::set_prompt_len(size_t prompt_len) {
    if (!shadow_) shadow_ = std::make_unique<ShadowState>();
    shadow_->prompt_len = prompt_len;
    if (shadow_->cue_scanned < prompt_len) shadow_->cue_scanned = prompt_len;
    shadow_->prompt_tail_checked = false;
    shadow_->prompt_linenum_checked = false;
}

void SuffixDrafter::observe(int proposed, int accepted) {
    if (proposed <= 0) return;
    if (last_source_ == 1) {
        if (v3_) {
            if (accepted == 0 && cursor_tentative_) {
                // B4 / V3: preserve anchor cursor on accidental 0-accept short match during multi-hunk edit.
                has_cursor_ = prev_has_cursor_;
                last_hit_end_ = prev_hit_end_;
                last_hit_cur_ = prev_hit_cur_;
            }
            cursor_tentative_ = false;
            if (!shadow_) shadow_ = std::make_unique<ShadowState>();
            shadow_->raw_silence.observe(proposed, accepted);
        }
        return;
    }
    if (!shadow_) return;
    if (last_source_ == 3) shadow_->json_silence.observe(proposed, accepted);
    else if (last_source_ == 4) shadow_->diff_silence.observe(proposed, accepted);
    else if (last_source_ == 5) shadow_->linenum_silence.observe(proposed, accepted);
    else if (last_source_ == 6) shadow_->think_silence.observe(proposed, accepted);
}

void SuffixDrafter::reset() {
    hist_.clear();
    // B3 fix: O(used) dirty-slot reset instead of O(capacity) 96 MiB memset at 262K context.
    for (const uint32_t d : dirty_) {
        if (d & kTable6Bit) table6_[d & ~kTable6Bit] = Slot{};
        else table_[d] = Slot{};
    }
    dirty_.clear();
    used_[0] = 0;
    used_[1] = 0;
    last_match_ = 0;
    last_source_ = 0;
    last_hit_end_ = 0;
    last_hit_cur_ = 0;
    has_cursor_ = false;
    prev_hit_end_ = 0;
    prev_hit_cur_ = 0;
    prev_has_cursor_ = false;
    cursor_tentative_ = false;
    if (shadow_) shadow_->reset_session();
}

void SuffixDrafter::sync(const int32_t* tokens, size_t n) {
    const size_t h = hist_.size();
    const bool is_prefix = (h <= n) && (h == 0 || std::memcmp(hist_.data(), tokens, h * sizeof(int32_t)) == 0);
    if (!is_prefix) reset();
    last_match_ = 0;
    last_source_ = 0;
    const size_t h2 = hist_.size();
    if (n > h2) append(tokens + h2, n - h2);
}

void SuffixDrafter::grow() {
    const size_t cap = (std::min)(max_cap_, (mask_ + 1) * 2);
    if (cap == mask_ + 1) return;
    std::vector<Slot> old3 = std::move(table_);
    std::vector<Slot> old6 = std::move(table6_);
    table_.assign(cap, Slot{});
    if (v2_) table6_.assign(cap, Slot{});
    mask_ = cap - 1;
    std::vector<uint32_t> was = std::move(dirty_);
    dirty_.clear();
    used_[0] = 0;
    used_[1] = 0;
    for (const uint32_t d : was) {
        const bool is6 = (d & kTable6Bit) != 0;
        const Slot& s = is6 ? old6[d & ~kTable6Bit] : old3[d];
        Slot* dst = find_slot(is6 ? table6_ : table_, s.key, true);
        if (dst != nullptr) *dst = s;
    }
}

uint64_t SuffixDrafter::key3_at(size_t end) const {
    const uint64_t a = (uint32_t) hist_[end - 2], b = (uint32_t) hist_[end - 1], c = (uint32_t) hist_[end];
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;
}

uint64_t SuffixDrafter::key6_at(size_t end) const {
    uint64_t h = 0x517cc1b727220a95ull;
    for (int i = 5; i >= 0; --i) {
        h = mix(h ^ ((uint64_t) (uint32_t) hist_[end - (size_t) i] + 0x9E3779B97F4A7C15ull));
    }
    return h | 1ull;
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(std::vector<Slot>& tab, uint64_t key, bool insert) {
    const bool is6 = (&tab == &table6_);
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = tab[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            dirty_.push_back((uint32_t) i | (is6 ? kTable6Bit : 0u));
            ++used_[is6 ? 1 : 0];
            return &s;
        }
    }
    return nullptr;
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        hist_.push_back(tokens[i]);
        const size_t end = hist_.size() - 1;
        if (end < 2) continue;
        if ((std::max)(used_[0], used_[1]) * 2 >= mask_ + 1 && (mask_ + 1) < max_cap_) grow();
        if (Slot* s = find_slot(table_, key3_at(end), true)) {
            for (int w = ways_ - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
            s->pos[0] = (uint32_t) end;
            if (s->n < ways_) ++s->n;
        }
        if (v2_ && end >= 5) {
            if (Slot* s6 = find_slot(table6_, key6_at(end), true)) {
                for (int w = WAYS - 1; w > 0; --w) s6->pos[w] = s6->pos[w - 1];
                s6->pos[0] = (uint32_t) end;
                if (s6->n < WAYS) ++s6->n;
            }
        }
    }
}

int SuffixDrafter::propose_plain(int max_k, int32_t* out, bool speculative) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    size_t best_end = 0;
    int best_len = 0;

    auto eval_cand = [&](size_t p) {
        if (p >= cur) return;
        int len = 0;
        while (len < max_match_ && len <= (int) p && hist_[p - (size_t) len] == hist_[cur - (size_t) len]) ++len;
        if (len > best_len) { best_len = len; best_end = p; }
    };

    // 1) O(1) sequential cursor hint: if the previous match continued sequentially, evaluate it first.
    if (v2_ && has_cursor_ && cur > last_hit_cur_) {
        const size_t adv = cur - last_hit_cur_;
        const size_t max_adv = v3_ ? 512u : 256u;
        if (adv <= max_adv && last_hit_end_ + adv < cur) {
            eval_cand(last_hit_end_ + adv);
        }
    }

    // 2) V3 forward-cursor proximity re-lock [cursor, cursor + 512]:
    //    Recovers immediately on multi-hunk code edits even when common trigrams are evicted from table_
    //    or duplicated later in the file (nearest forward match wins ties; strictly longer global match still wins).
    if (v3_ && has_cursor_ && best_len < max_match_ && cur > last_hit_cur_ && (cur - last_hit_cur_) <= 1024u) {
        const size_t lo = (std::max)(size_t(2), last_hit_end_);
        const size_t hi = (std::min)(cur - 1, last_hit_end_ + 512u);
        const int32_t t0 = hist_[cur], t1 = hist_[cur - 1], t2 = hist_[cur - 2];
        for (size_t p = lo; p <= hi; ++p) {
            if (hist_[p] == t0 && hist_[p - 1] == t1 && hist_[p - 2] == t2) {
                eval_cand(p);
                if (best_len >= max_match_) break;
            }
        }
    }

    // 3) 6-gram index: immune to common 3-token code trigram collisions (indentation, braces, semicolons).
    if (v2_ && cur >= 5 && best_len < max_match_) {
        if (const Slot* s6 = find_slot(table6_, key6_at(cur), false)) {
            for (int w = 0; w < s6->n; ++w) eval_cand(s6->pos[w]);
        }
    }

    // 4) 3-gram index fallback (for shorter 3..5-token matches).
    if (best_len < max_match_) {
        if (const Slot* s = find_slot(table_, key3_at(cur), false)) {
            for (int w = 0; w < s->n; ++w) eval_cand(s->pos[w]);
        }
    }

    if (best_len < min_match_) return 0;
    last_match_ = best_len;
    if (!speculative) {
        prev_has_cursor_ = has_cursor_;
        prev_hit_end_ = last_hit_end_;
        prev_hit_cur_ = last_hit_cur_;
        cursor_tentative_ = true;
        last_hit_end_ = best_end;
        last_hit_cur_ = cur;
        has_cursor_ = true;
    }
    int k = 0;
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    return k;
}

int SuffixDrafter::propose_consensus(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    const Slot* s = find_slot(table_, key3_at(cur), false);
    if (s == nullptr) return 0;
    size_t ends[WAYS];
    int lens[WAYS], m = 0;
    for (int w = 0; w < s->n; ++w) {
        const size_t p = s->pos[w];
        if (p >= cur) continue;
        int len = 0;
        while (len < max_match_ && len <= (int) p && hist_[p - (size_t) len] == hist_[cur - (size_t) len]) ++len;
        if (len >= min_match_) { ends[m] = p; lens[m] = len; ++m; }
    }
    if (m == 0) return 0;
    int k = 0;
    if (m >= 2) {
        for (; k < max_k; ++k) {
            const size_t a = ends[0] + 1 + (size_t) k, b = ends[1] + 1 + (size_t) k;
            if (a > cur || b > cur || hist_[a] != hist_[b]) break;
            bool ok = true;
            for (int j = 2; j < m && ok; ++j) {
                const size_t c2 = ends[j] + 1 + (size_t) k;
                ok = c2 <= cur && hist_[c2] == hist_[a];
            }
            if (!ok) break;
            out[k] = hist_[a];
        }
        if (k > 0) { last_match_ = (std::min)(lens[0], lens[1]); return k; }
    }
    int best = 0;
    for (int j = 1; j < m; ++j) if (lens[j] > lens[best]) best = j;
    if (lens[best] < cons_single_) return 0;
    for (size_t q = ends[best] + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    last_match_ = lens[best];
    return k;
}

int SuffixDrafter::propose_impl(size_t committed_len, int max_k, int32_t* out, bool speculative) {
    last_source_ = 0;
    int nn = 0;
    int32_t nb[16];
    if (digit0_ >= 0) nn = numeric_progression_draft(hist_, digit0_, (std::min)(max_k, 16), nb);
    int nl = cons_single_ > 0 ? propose_consensus(max_k, out) : propose_plain(max_k, out, speculative);
    if (nn > 0 && nn >= nl) {
        std::copy(nb, nb + nn, out);
        last_match_ = max_match_;
        last_source_ = 2;
        return nn;
    }

    // V3 raw prose SilenceTracker yield: suppress accidental short (<8 token) raw proposals during prose backoff,
    // while waking immediately on any genuine >= 8-token copy match.
    if (v3_ && shadow_ && shadow_->raw_silence.is_silenced()) {
        if (nl > 0 && last_match_ >= kRawSilenceBypassMatch) {
            if (!speculative) shadow_->raw_silence.reset();
        } else {
            if (!speculative) (void) shadow_->raw_silence.check_and_tick();
            if (nl > 0) {
                if (!speculative && cursor_tentative_) {
                    has_cursor_ = prev_has_cursor_;
                    last_hit_end_ = prev_hit_end_;
                    last_hit_cur_ = prev_hit_cur_;
                    cursor_tentative_ = false;
                }
                nl = 0;
                last_match_ = 0;
            }
        }
    }
    if (nl > 0) last_source_ = 1;

    // Fast path: confident full-length raw hit, or no shadow state / still inside prompt.
    if (max_k <= 0 || (nl >= max_k && last_match_ >= 12)) return nl;
    if (!shadow_ || shadow_->prompt_len == 0 || hist_.size() <= shadow_->prompt_len) {
        return nl;
    }
    const bool has_codec = (shadow_->codec.encode != nullptr);
    const bool has_think_detector = (shadow_->codec.piece != nullptr || shadow_->codec.decode != nullptr ||
                                     shadow_->think_open_id >= 0 || shadow_->think_close_id >= 0);
    if (!has_codec && !has_think_detector) return nl;

    // Peek at most the last 16 prompt tokens once for JSON completion framing and prompt-tail <think>.
    if (!shadow_->prompt_tail_checked && shadow_->prompt_len > 0) {
        shadow_->prompt_tail_checked = true;
        const size_t pend = (std::min)(shadow_->prompt_len, hist_.size());
        const size_t pstart = pend > 16 ? (pend - 16) : 0;
        for (size_t i = pstart; i < pend; ++i) shadow_->scan_prompt_tail_token(hist_[i], i);
    }
    // V3 lazy zero-alloc prompt scan for monotonic line numbers (piece() only: 0 decode/encode on plain prompts).
    if (v3_ && has_codec && !shadow_->prompt_linenum_checked) {
        shadow_->check_prompt_linenum(hist_);
    }

    // Incrementally advance committed cue scanners over [max(cue_scanned, prompt_len) .. committed_len).
    if (shadow_->cue_scanned < shadow_->prompt_len) shadow_->cue_scanned = shadow_->prompt_len;
    const size_t scan_lim = (std::min)(committed_len, hist_.size());
    while (shadow_->cue_scanned < scan_lim) {
        shadow_->scan_token(hist_[shadow_->cue_scanned], shadow_->cue_scanned,
                            shadow_->json_cue, shadow_->diff_cue, v3_ ? &shadow_->think_cue : nullptr);
        ++shadow_->cue_scanned;
    }

    // Speculative tail [committed_len .. hist_.size()) uses local copies so rejected drafts never mutate cue state.
    bool want_json = has_codec && shadow_->json_cue.triggered;
    bool want_diff = has_codec && shadow_->diff_cue.triggered;
    if (has_codec && hist_.size() > committed_len && (!want_json || !want_diff)) {
        JsonCueState j_probe = shadow_->json_cue;
        DiffCueState d_probe = shadow_->diff_cue;
        for (size_t i = (std::max)(committed_len, shadow_->prompt_len); i < hist_.size(); ++i) {
            shadow_->scan_token(hist_[i], i, j_probe, d_probe, nullptr);
            if (j_probe.triggered && d_probe.triggered) break;
        }
        want_json = j_probe.triggered;
        want_diff = d_probe.triggered;
    }
    const bool want_linenum = v3_ && has_codec && shadow_->linenum_cue.triggered;
    const bool want_think = v3_ && shadow_->think_cue.closed &&
                            (shadow_->think_cue.end_tok > shadow_->think_cue.start_tok + 7);
    if (!want_json && !want_diff && !want_linenum && !want_think) return nl;

    // B1 fix: speculative probes (propose_after / propose_peek) check silence read-only without decrementing counters.
    auto silenced = [&](SilenceTracker& st) -> bool {
        return speculative ? st.is_silenced() : st.check_and_tick();
    };

    int best_src = 0;
    ShadowSam::Match best_m{};
    if (want_json && !silenced(shadow_->json_silence)) {
        shadow_->ensure_json_built(hist_, v3_);
        const ShadowSam::Match m = shadow_->json_sam.match(hist_, min_match_, max_match_);
        if (m.len > best_m.len) { best_m = m; best_src = 3; }
    }
    if (want_diff && !silenced(shadow_->diff_silence)) {
        shadow_->ensure_diff_built(hist_, v3_);
        const ShadowSam::Match m = shadow_->diff_sam.match(hist_, min_match_, max_match_);
        if (m.len > best_m.len) { best_m = m; best_src = 4; }
    }
    if (want_linenum && !silenced(shadow_->linenum_silence)) {
        shadow_->ensure_linenum_built(hist_);
        const ShadowSam::Match m = shadow_->linenum_sam.match(hist_, min_match_, max_match_);
        if (m.len > best_m.len) { best_m = m; best_src = 5; }
    }
    if (want_think && !silenced(shadow_->think_silence)) {
        shadow_->ensure_think_built(hist_, v3_);
        const ShadowSam::Match m = shadow_->think_sam.match(hist_, min_match_, max_match_);
        if (m.len > best_m.len) { best_m = m; best_src = 6; }
    }

    // Shadow beats raw ONLY when raw missed or shadow strictly exceeds raw_match (raw wins ties).
    if (best_src != 0 && (nl == 0 || best_m.len > last_match_)) {
        const ShadowSam* sam = nullptr;
        if (best_src == 3) sam = &shadow_->json_sam;
        else if (best_src == 4) sam = &shadow_->diff_sam;
        else if (best_src == 5) sam = &shadow_->linenum_sam;
        else if (best_src == 6) sam = &shadow_->think_sam;
        const int sk = sam != nullptr ? sam->emit(best_m, max_k, out) : 0;
        if (sk > 0) {
            if (!speculative && cursor_tentative_) {
                has_cursor_ = prev_has_cursor_;
                last_hit_end_ = prev_hit_end_;
                last_hit_cur_ = prev_hit_cur_;
                cursor_tentative_ = false;
            }
            last_match_ = best_m.len;
            last_source_ = best_src;
            return sk;
        }
    }
    return nl;
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    return propose_impl(hist_.size(), max_k, out, /*speculative=*/false);
}

int SuffixDrafter::propose_peek(int max_k, int32_t* out) {
    return propose_impl(hist_.size(), max_k, out, /*speculative=*/true);
}

int SuffixDrafter::propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out) {
    if (n_extra <= 0) return propose(max_k, out);
    const size_t n0 = hist_.size();
    hist_.insert(hist_.end(), extra, extra + n_extra);
    const int k = propose_impl(n0, max_k, out, /*speculative=*/true);
    hist_.resize(n0);
    return k;
}

}  // namespace strata::spec
