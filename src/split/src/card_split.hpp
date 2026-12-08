// How one layer divides over n cards (included by model.hpp, after the model's shapes): the recurrent key and value
// heads, the experts' FF width, and which counts the shapes allow. Functions of the count, so the static_asserts below
// check every supported count in every build, not only the one compiled.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "card_cap.hpp"

#include "fnx_ns.hpp"
namespace FNX_NS {

// the counts the shapes allow: the query heads (NQH) split evenly, so do the value heads (NVH), every card gets at
// least one 32-value FF block, and every card is a CUDA peer of every other (the prompt path's attention exchange
// writes into every card; CUDA allows eight peer connections a card on PCIe, so nine cards at most, and nine fails the
// head split: NCARD_MAX is the largest count that passes both). 2, 3, 4, 6, 8
constexpr int NCARD_MAX = 8;
constexpr bool ncard_ok(int n) { return n >= 2 && n <= NCARD_MAX && NQH % n == 0 && NVH % n == 0 && FF / 32 >= n; }

// Value heads in key-head order (index i = k * (NVH / NKH) + s for value head s * NKH + k: a key head's value heads
// side by side), dealt in n equal runs: card c takes i in [c NVH / n, (c + 1) NVH / n). Its key heads are the ones
// those value heads belong to, so a run that starts or ends inside a key head's value heads puts that key head (its
// q and k) on both cards. Three cards: 16 value heads each, key heads 0-5, 5-10, 10-15
constexpr int VPK = NVH / NKH;   // value heads per key head
constexpr int vhead_card(int n, int v) { return ((v % NKH) * VPK + v / NKH) / (NVH / n); }
constexpr int khead_first(int n, int c) { return c * (NVH / n) / VPK; }
constexpr int khead_count(int n, int c) { return ((c + 1) * (NVH / n) - 1) / VPK - khead_first(n, c) + 1; }
// The FF width in whole 32-value blocks, the first cards one block more when they do not divide evenly: card c's
// slice [ff_lo, ff_hi). Three cards: 224, 224, 192
constexpr int ff_lo(int n, int c) { return 32 * (c * (FF / 32 / n) + (c < FF / 32 % n ? c : FF / 32 % n)); }
constexpr int ff_hi(int n, int c) { return ff_lo(n, c + 1); }

namespace split_check {
#if !FNX_QWEN4
// the two- and three-card splits the lab's bases (and prod's logits) are made with, written out: the rule above must
// give exactly these, value heads in this order
constexpr int K3[3][2] = {{0, 6}, {5, 6}, {10, 6}};
constexpr int V3[3][16] = {{0, 1, 2, 3, 4, 5, 16, 17, 18, 19, 20, 32, 33, 34, 35, 36},
                           {6, 7, 8, 9, 10, 21, 22, 23, 24, 25, 26, 37, 38, 39, 40, 41},
                           {11, 12, 13, 14, 15, 27, 28, 29, 30, 31, 42, 43, 44, 45, 46, 47}};
constexpr int F3[3][2] = {{0, 224}, {224, 448}, {448, 640}};
constexpr int K2[2][2] = {{0, 8}, {8, 8}};
constexpr int V2[2][24] = {{0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 32, 33, 34, 35, 36, 37, 38, 39},
                           {8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31, 40, 41, 42, 43, 44, 45, 46, 47}};
constexpr int F2[2][2] = {{0, 320}, {320, 640}};
#else
// Qwen4-35B-A3B (NKH=16, NVH=32, VPK=2, NQH=16, FF=512): two- and four-card splits
constexpr int K2[2][2] = {{0, 8}, {8, 8}};
constexpr int V2[2][16] = {{0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23},
                           {8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31}};
constexpr int F2[2][2] = {{0, 256}, {256, 512}};
constexpr int K4[4][2] = {{0, 4}, {4, 4}, {8, 4}, {12, 4}};
constexpr int V4[4][8] = {{0, 1, 2, 3, 16, 17, 18, 19},
                          {4, 5, 6, 7, 20, 21, 22, 23},
                          {8, 9, 10, 11, 24, 25, 26, 27},
                          {12, 13, 14, 15, 28, 29, 30, 31}};
constexpr int F4[4][2] = {{0, 128}, {128, 256}, {256, 384}, {384, 512}};
#endif

// card c's value heads as the loader lists them (ascending) against a written-out list
template <int M>
constexpr bool vheads_are(int n, int c, const int (&want)[M]) {
    int j = 0;
    for (int v = 0; v < NVH; ++v)
        if (vhead_card(n, v) == c) {
            if (j >= M || want[j] != v) return false;
            ++j;
        }
    return j == M;
}
template <int NC, int M>
constexpr bool matches(const int (&k)[NC][2], const int (&vh)[NC][M], const int (&f)[NC][2]) {
    for (int c = 0; c < NC; ++c)
        if (khead_first(NC, c) != k[c][0] || khead_count(NC, c) != k[c][1] || !vheads_are(NC, c, vh[c]) ||
            ff_lo(NC, c) != f[c][0] || ff_hi(NC, c) != f[c][1])
            return false;
    return true;
}
// any count: every value head on one card beside its key head, the cards' value heads equal in number, key heads
// contiguous and covering all, FF slices whole blocks, none empty, covering the width in order
constexpr bool sound(int n) {
    for (int v = 0; v < NVH; ++v) {
        const int c = vhead_card(n, v), k = v % NKH;
        if (c < 0 || c >= n || k < khead_first(n, c) || k >= khead_first(n, c) + khead_count(n, c)) return false;
    }
    for (int c = 0; c < n; ++c) {
        int nv = 0;
        for (int v = 0; v < NVH; ++v) nv += vhead_card(n, v) == c;
        if (nv != NVH / n || khead_count(n, c) < 1) return false;
        const int prev_end = c ? khead_first(n, c - 1) + khead_count(n, c - 1) : 0;   // past the last card's key heads
        if (c && (khead_first(n, c) < prev_end - 1 || khead_first(n, c) > prev_end)) return false;
        if (ff_lo(n, c) % 32 || ff_hi(n, c) <= ff_lo(n, c)) return false;
    }
    return khead_first(n, 0) == 0 && khead_first(n, n - 1) + khead_count(n, n - 1) == NKH && ff_lo(n, 0) == 0 && ff_hi(n, n - 1) == FF;
}
constexpr bool all_sound() {
    for (int n = 2; n <= NCARD_MAX; ++n)
        if (ncard_ok(n) && !sound(n)) return false;
    return true;
}
}  // namespace split_check
#if !FNX_QWEN4
static_assert(split_check::matches(split_check::K3, split_check::V3, split_check::F3), "the split rule moves three cards' split");
static_assert(split_check::matches(split_check::K2, split_check::V2, split_check::F2), "the split rule moves two cards' split");
static_assert(split_check::all_sound(), "the split rule breaks for a supported count");
static_assert(ncard_ok(2) && ncard_ok(3) && ncard_ok(4) && ncard_ok(6) && ncard_ok(8) && !ncard_ok(5) && !ncard_ok(7) && !ncard_ok(9),
              "the supported counts are 2, 3, 4, 6 and 8 (the Makefile's list)");
#else
static_assert(split_check::matches(split_check::K2, split_check::V2, split_check::F2), "Qwen4 two-card split mismatch");
static_assert(split_check::matches(split_check::K4, split_check::V4, split_check::F4), "Qwen4 four-card split mismatch");
static_assert(split_check::all_sound(), "the split rule breaks for a supported count");
static_assert(ncard_ok(2) && !ncard_ok(3) && ncard_ok(4) && !ncard_ok(5) && !ncard_ok(6) && !ncard_ok(7) && ncard_ok(8) && !ncard_ok(9),
              "Qwen4 supported counts are 2, 4 and 8");
#endif

// ---- Bandwidth- and VRAM-weighted asymmetric TP partitioning (pure C++, CPU unit-testable) ----

namespace detail {

inline std::vector<double> project_simplex_bounds(const std::vector<double>& target,
                                                  const std::vector<double>& lo,
                                                  const std::vector<double>& hi) {
    const int n = (int) target.size();
    std::vector<double> out((size_t) n, 0.0);
    if (n <= 0) return out;
    double sum_t = 0.0;
    for (int i = 0; i < n; ++i) sum_t += (target[(size_t) i] > 0.0 ? target[(size_t) i] : 0.0);
    for (int i = 0; i < n; ++i) {
        out[(size_t) i] = (sum_t > 0.0) ? ((target[(size_t) i] > 0.0 ? target[(size_t) i] : 0.0) / sum_t)
                                        : (1.0 / (double) n);
    }
    std::vector<char> fixed((size_t) n, 0);
    for (int iter = 0; iter <= n + 1; ++iter) {
        bool changed = false;
        for (int i = 0; i < n; ++i) {
            if (!fixed[(size_t) i]) {
                if (out[(size_t) i] < lo[(size_t) i] - 1e-12) {
                    out[(size_t) i] = lo[(size_t) i];
                    fixed[(size_t) i] = 1;
                    changed = true;
                } else if (out[(size_t) i] > hi[(size_t) i] + 1e-12) {
                    out[(size_t) i] = hi[(size_t) i];
                    fixed[(size_t) i] = 1;
                    changed = true;
                }
            }
        }
        double rem_mass = 1.0;
        double rem_w = 0.0;
        for (int i = 0; i < n; ++i) {
            if (fixed[(size_t) i]) rem_mass -= out[(size_t) i];
            else rem_w += (target[(size_t) i] > 0.0 ? target[(size_t) i] : 1.0);
        }
        if (rem_mass < 0.0) rem_mass = 0.0;
        if (rem_w > 0.0) {
            for (int i = 0; i < n; ++i) {
                if (!fixed[(size_t) i]) {
                    out[(size_t) i] = rem_mass * ((target[(size_t) i] > 0.0 ? target[(size_t) i] : 1.0) / rem_w);
                }
            }
        }
        if (!changed) break;
    }
    double final_sum = 0.0;
    for (double v : out) final_sum += v;
    if (final_sum > 0.0) {
        for (double& v : out) v /= final_sum;
    }
    return out;
}

inline std::vector<int> largest_remainder_bounded(const std::vector<double>& weights,
                                                  int total, int min_each, int max_each) {
    const int n = (int) weights.size();
    std::vector<int> cnt((size_t) n, 0);
    if (n <= 0 || total <= 0) return cnt;
    const int lo = (min_each * n <= total) ? min_each : (total / n);
    const int hi = (max_each * n >= total) ? max_each : total;
    std::vector<double> rem((size_t) n, 0.0);
    int sum = 0;
    for (int c = 0; c < n; ++c) {
        const double exact = weights[(size_t) c] * (double) total;
        const int fl = (int) std::floor(exact + 1e-12);
        int v = fl;
        if (v < lo) {
            v = lo;
            rem[(size_t) c] = -1.0;
        } else if (v > hi) {
            v = hi;
            rem[(size_t) c] = -1.0;
        } else {
            rem[(size_t) c] = exact - (double) fl;
        }
        cnt[(size_t) c] = v;
        sum += v;
    }
    while (sum < total) {
        int best = -1;
        for (int c = 0; c < n; ++c) {
            if (cnt[(size_t) c] >= hi) continue;
            if (best < 0 || rem[(size_t) c] > rem[(size_t) best] + 1e-12) best = c;
        }
        if (best < 0) break;
        ++cnt[(size_t) best];
        rem[(size_t) best] -= 1.0;
        ++sum;
    }
    while (sum > total) {
        int worst = -1;
        for (int c = n - 1; c >= 0; --c) {
            if (cnt[(size_t) c] <= lo) continue;
            if (worst < 0 || rem[(size_t) c] < rem[(size_t) worst] - 1e-12) worst = c;
        }
        if (worst < 0) break;
        --cnt[(size_t) worst];
        rem[(size_t) worst] += 1.0;
        --sum;
    }
    return cnt;
}

}  // namespace detail

inline bool tp_weights_are_uniform(const std::vector<double>& weights) {
    if (weights.empty()) return true;
    const double u = 1.0 / (double) weights.size();
    for (double w : weights) {
        if (std::fabs(w - u) > 1e-6) return false;
    }
    return true;
}

// Compute normalized per-card TP weights in [min_w, max_w] summing to 1.0.
// - Explicit "w0,w1,..." parses and normalizes positive floats (clamped to [32/ff, ff_card_max/ff]).
// - "auto" or empty: starts from bw_gbps[c] / sum(bw), water-fills against max(0, free_vram[c] - fixed_per_card),
//   clamps to [max(32.0/ff, 0.5/n), ff_card_max/ff], and snaps to exact uniform 1/n if max/min <= 1.05.
inline std::vector<double> compute_tp_weights(const std::vector<CardCap>& caps,
                                              double sharded_bytes,
                                              double fixed_per_card,
                                              const std::string& explicit_str,
                                              int ff = FF,
                                              int ff_card_max = ((FF * 3 / 4 + 31) / 32) * 32) {
    const int n = (int) caps.size();
    if (n <= 0) return {};
    if (n == 1) return {1.0};
    const double min_blk_w = (ff > 0) ? (32.0 / (double) ff) : (1.0 / (double) (n * 4));
    const double max_w = (ff > 0 && ff_card_max > 0) ? (std::min)(1.0, (double) ff_card_max / (double) ff) : 0.75;
    const double min_w_auto = (std::max)(min_blk_w, 0.5 / (double) n);

    // Trim whitespace from explicit_str
    size_t s0 = 0, s1 = explicit_str.size();
    while (s0 < s1 && (explicit_str[s0] == ' ' || explicit_str[s0] == '\t' || explicit_str[s0] == '\r' || explicit_str[s0] == '\n')) ++s0;
    while (s1 > s0 && (explicit_str[s1 - 1] == ' ' || explicit_str[s1 - 1] == '\t' || explicit_str[s1 - 1] == '\r' || explicit_str[s1 - 1] == '\n')) --s1;
    const std::string spec = explicit_str.substr(s0, s1 - s0);
    std::string spec_lo = spec;
    for (char& ch : spec_lo) {
        if (ch >= 'A' && ch <= 'Z') ch = (char) (ch - 'A' + 'a');
    }

    if (!spec.empty() && spec_lo != "auto") {
        std::vector<double> raw;
        size_t pos = 0;
        while (pos <= spec.size()) {
            size_t comma = spec.find(',', pos);
            if (comma == std::string::npos) comma = spec.size();
            const std::string tok = spec.substr(pos, comma - pos);
            if (tok.empty()) throw std::runtime_error("tp-weights: empty entry in '" + spec + "'");
            char* end = nullptr;
            const double v = std::strtod(tok.c_str(), &end);
            if (end == tok.c_str() || *end != '\0' || !std::isfinite(v) || v <= 0.0) {
                throw std::runtime_error("tp-weights: '" + tok + "' is not a positive number");
            }
            raw.push_back(v);
            if (comma == spec.size()) break;
            pos = comma + 1;
        }
        if ((int) raw.size() != n) {
            throw std::runtime_error("tp-weights: expected " + std::to_string(n) + " weights for " +
                                     std::to_string(n) + " cards, got " + std::to_string(raw.size()));
        }
        const std::vector<double> lo((size_t) n, min_blk_w);
        const std::vector<double> hi((size_t) n, max_w);
        return detail::project_simplex_bounds(raw, lo, hi);
    }

    // Auto mode: start with bandwidth proportions
    std::vector<double> bw((size_t) n, 0.0);
    bool all_bw = true;
    for (int c = 0; c < n; ++c) {
        if (caps[(size_t) c].bw_gbps > 0.0) bw[(size_t) c] = caps[(size_t) c].bw_gbps;
        else all_bw = false;
    }
    if (!all_bw) {
        bw.assign((size_t) n, 1.0);
    }

    // Water-fill against free VRAM capacity when sharded_bytes and free_vram are known
    std::vector<double> lo((size_t) n, min_w_auto);
    std::vector<double> hi((size_t) n, max_w);
    bool all_vram = (sharded_bytes > 0.0);
    std::vector<double> avail((size_t) n, 0.0);
    double sum_avail = 0.0;
    for (int c = 0; c < n; ++c) {
        if (caps[(size_t) c].free_vram == 0) {
            all_vram = false;
            break;
        }
        const double av = (std::max)(0.0, (double) caps[(size_t) c].free_vram - fixed_per_card);
        avail[(size_t) c] = av;
        sum_avail += av;
    }

    std::vector<double> target = bw;
    if (all_vram && sum_avail > 0.0) {
        if (sum_avail < sharded_bytes) {
            // Total VRAM is tight: match available VRAM proportions directly
            target = avail;
        } else {
            double sum_hi = 0.0;
            std::vector<double> vcap((size_t) n, max_w);
            for (int c = 0; c < n; ++c) {
                vcap[(size_t) c] = (std::min)(max_w, avail[(size_t) c] / sharded_bytes);
                sum_hi += vcap[(size_t) c];
            }
            if (sum_hi >= 1.0 - 1e-9) {
                hi = vcap;
                for (int c = 0; c < n; ++c) {
                    if (lo[(size_t) c] > hi[(size_t) c]) lo[(size_t) c] = hi[(size_t) c];
                }
                // Ensure lo remains feasible wrt 1.0
                double sum_lo = 0.0;
                for (double v : lo) sum_lo += v;
                if (sum_lo > 1.0) {
                    for (double& v : lo) v = (std::min)(v, min_blk_w);
                }
            }
        }
    }

    std::vector<double> w = detail::project_simplex_bounds(target, lo, hi);

    // Symmetry deadband: snap to exact uniform 1/n if max/min <= 1.05 (keeps 256-superblock alignment & 0 repacking)
    double w_min = w[0], w_max = w[0];
    for (int c = 1; c < n; ++c) {
        w_min = (std::min)(w_min, w[(size_t) c]);
        w_max = (std::max)(w_max, w[(size_t) c]);
    }
    if (w_min > 0.0 && (w_max / w_min) <= 1.05) {
        w.assign((size_t) n, 1.0 / (double) n);
    }
    return w;
}

// Partition FF width into 32-element aligned [ff0, ff1) ranges per card summing to ff, each <= ff_card_max.
inline std::vector<std::pair<int, int>> partition_ff(const std::vector<double>& weights, int ff, int ff_card_max) {
    const int n = (int) weights.size();
    std::vector<std::pair<int, int>> out;
    if (n <= 0) return out;
    const int total_blocks = ff / 32;
    const int max_blocks = (std::max)(1, ff_card_max / 32);
    const std::vector<int> blocks = detail::largest_remainder_bounded(weights, total_blocks, 1, max_blocks);
    out.reserve((size_t) n);
    int cur = 0;
    for (int c = 0; c < n; ++c) {
        const int next = cur + blocks[(size_t) c] * 32;
        out.emplace_back(cur, next);
        cur = next;
    }
    return out;
}

struct GdnPartition {
    std::vector<std::pair<int, int>> kparts;  // per card: (k0, nk)
    std::vector<std::vector<int>> vparts;     // per card: sorted global value heads (s * nkh + k)
};

// Partition GDN recurrent heads by intact key heads [k0, k0 + nk) with sorted value heads per card.
inline GdnPartition partition_gdn_heads(const std::vector<double>& weights, int nkh, int vpk) {
    const int n = (int) weights.size();
    GdnPartition gp;
    if (n <= 0) return gp;
    const std::vector<int> nks = detail::largest_remainder_bounded(weights, nkh, 1, nkh);
    gp.kparts.reserve((size_t) n);
    gp.vparts.resize((size_t) n);
    int k0 = 0;
    for (int c = 0; c < n; ++c) {
        const int nk = nks[(size_t) c];
        gp.kparts.emplace_back(k0, nk);
        std::vector<int>& vh = gp.vparts[(size_t) c];
        vh.reserve((size_t) (nk * vpk));
        for (int s = 0; s < vpk; ++s) {
            for (int k = k0; k < k0 + nk; ++k) {
                vh.push_back(s * nkh + k);
            }
        }
        std::sort(vh.begin(), vh.end());
        k0 += nk;
    }
    return gp;
}

// Partition vocabulary rows [v0, v1) aligned to 32-row boundaries (last card takes any remainder < 32), summing to vocab.
inline std::vector<std::pair<int, int>> partition_vocab(const std::vector<double>& weights, int vocab, int min_rows = 32) {
    const int n = (int) weights.size();
    std::vector<std::pair<int, int>> out;
    if (n <= 0) return out;
    if (vocab <= 0) {
        out.assign((size_t) n, {0, 0});
        return out;
    }
    constexpr int kAlign = 32;
    if (vocab < n * kAlign) {
        const int min_r = (min_rows * n <= vocab) ? min_rows : 1;
        const std::vector<int> rows = detail::largest_remainder_bounded(weights, vocab, min_r, vocab);
        int cur = 0;
        for (int c = 0; c < n; ++c) {
            out.emplace_back(cur, cur + rows[(size_t) c]);
            cur += rows[(size_t) c];
        }
        return out;
    }
    const int total_u = vocab / kAlign;
    const int min_u = (std::max)(1, (min_rows + kAlign - 1) / kAlign);
    const std::vector<int> units = detail::largest_remainder_bounded(weights, total_u, min_u, total_u);
    out.reserve((size_t) n);
    int cur = 0;
    for (int c = 0; c < n; ++c) {
        const int next = (c + 1 == n) ? vocab : (cur + units[(size_t) c] * kAlign);
        out.emplace_back(cur, next);
        cur = next;
    }
    return out;
}

}  // namespace fnx
