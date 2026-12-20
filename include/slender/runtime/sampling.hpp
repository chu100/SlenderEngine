// include/slender/runtime/sampling.hpp - the runtime's host sampler (MR-2): the request's sampling settings, the
// repeat / frequency / presence penalties, and the draw among the top-k candidates.
//
// One implementation for every model backend: sampling is a function of a logit row, the request's settings and the
// request's history, and nothing in it is architecture-specific.  Header + one small TU, no GPU, so the unit test
// (tests/runtime/sampling_test.cpp) runs without a card.
//
// Moved verbatim from include/slender/qwen35/sampling.hpp + q36_engine.cu's anonymous namespace (MR-2, a pure move:
// same arithmetic, same RNG use, same tie order).  The old qwen35 header shim is gone; every caller includes this.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <random>
#include <vector>

#include "slender/kernels/sampler.hpp"   // penalty_counts_prompt (declarations only; no GPU needed)

namespace slender::runtime {

struct Sampling {
    float temperature = 0.f, top_p = 1.f, min_p = 0.f, repeat = 1.f, freq = 0.f, present = 0.f;
    int top_k = 20, last_n = 0;
    unsigned long long seed = 0;
    bool needs_logits() const { return temperature > 0.f || repeat != 1.f || freq != 0.f || present != 0.f; }
};

/// The penalties on the logit row `lg` for the tokens of the last `s.last_n` (all when < 0) history tokens.  A row can
/// be shorter than the vocabulary (the MTP draft head picks among the first N token ids only, --draft-vocab N): a history
/// token that is not in the row (id < 0 or >= lg.size()) is not in it and takes no penalty - it used to index past the
/// row (#3911).
inline void apply_penalties(std::vector<float>& lg, const Sampling& s, const std::vector<int32_t>& hist) {
    if (s.last_n != 0 && (s.repeat != 1.f || s.freq != 0.f || s.present != 0.f)) {
        std::map<int, int> cnt;
        const size_t from = s.last_n < 0 || (size_t) s.last_n >= hist.size() ? 0 : hist.size() - (size_t) s.last_n;
        for (size_t i = from; i < hist.size(); ++i) ++cnt[hist[i]];
        for (const auto& [id, c] : cnt) {
            if (id < 0 || (size_t) id >= lg.size()) continue;
            float& v = lg[(size_t) id];
            if (s.repeat != 1.f) v = v > 0 ? v / s.repeat : v * s.repeat;
            v -= (float) c * s.freq + s.present;
        }
    }
}

/// #4590: the history the penalties start from for one request.  By default only the current reply counts: the history
/// starts at the last prompt token (the one the first decode step feeds in) and grows with the tokens written, so the
/// prompt's own numbers and a quoted earlier answer are not penalised.  `counts_prompt` (SLENDER_PENALTY_PROMPT=1) is
/// the old window, the whole prompt.  Same window as src/program/generate.cpp.
inline std::vector<int32_t> penalty_history_start(const std::vector<int32_t>& prompt, bool counts_prompt) {
    if (counts_prompt || prompt.empty()) return prompt;
    return std::vector<int32_t>(1, prompt.back());
}

/// The draw among the top-k candidates idx (in order: value high first, ties by the lowest id) with their logits v.
int draw_cands(const std::vector<int>& idx, const std::vector<float>& v, const Sampling& s, std::mt19937_64& rng);

/// One token from a logit row: penalties, then greedy when temperature is 0, else top-k then draw_cands.
int sample(std::vector<float>& lg, const Sampling& s, const std::vector<int32_t>& hist, std::mt19937_64& rng);

}  // namespace slender::runtime
