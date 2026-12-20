// src/runtime/sampling.cpp - the runtime's host sampler.  Moved verbatim out of q36_engine.cu's anonymous namespace
// (MR-2): the arithmetic, the RNG use and the tie order are unchanged, so a fixed seed and a fixed logit row give the
// same token as before the move.
#include "slender/runtime/sampling.hpp"

#include <algorithm>
#include <cmath>

namespace slender::runtime {

int draw_cands(const std::vector<int>& idx, const std::vector<float>& v, const Sampling& s, std::mt19937_64& rng) {
    std::vector<double> p(idx.size());
    const double mx = v[0];
    double sum = 0;
    for (size_t i = 0; i < idx.size(); ++i) sum += (p[i] = std::exp((v[i] - mx) / s.temperature));
    size_t keep = idx.size();
    double cum = 0;
    for (size_t i = 0; i < idx.size(); ++i) {
        if (p[i] / sum < s.min_p * (p[0] / sum)) { keep = i; break; }
        cum += p[i] / sum;
        if (cum >= s.top_p) { keep = i + 1; break; }
    }
    keep = std::max<size_t>(1, keep);
    double tot = 0;
    for (size_t i = 0; i < keep; ++i) tot += p[i];
    std::uniform_real_distribution<double> u(0.0, tot);
    double r = u(rng);
    for (size_t i = 0; i < keep; ++i) {
        if ((r -= p[i]) <= 0) return idx[i];
    }
    return idx[keep - 1];
}

int sample(std::vector<float>& lg, const Sampling& s, const std::vector<int32_t>& hist, std::mt19937_64& rng) {
    apply_penalties(lg, s, hist);
    if (s.temperature <= 0.f) return (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
    const int kk = std::max(1, std::min(s.top_k > 0 ? s.top_k : 64, (int) lg.size()));
    std::vector<int> idx(lg.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int) i;
    // (TD1: ties by the lowest id, so the order is one order whatever the sort: the GPU candidates' order)
    std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                      [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    idx.resize((size_t) kk);
    std::vector<float> v(idx.size());
    for (size_t i = 0; i < idx.size(); ++i) v[i] = lg[(size_t) idx[i]];
    return draw_cands(idx, v, s, rng);
}

}  // namespace slender::runtime
