// tests/runtime/sampling_test.cpp - MR-2: the runtime sampler's contract, CPU only, no model, no GPU.
//
// The sampler moved verbatim out of q36_engine.cu's anonymous namespace (src/runtime/sampling.cpp).  These checks are
// implementation-independent, so they hold before and after the move and would catch a move that changes the
// arithmetic, the RNG use or the tie order:
//   1. temperature 0 is the argmax;
//   2. the penalties apply before the argmax and can flip it;
//   3. top_k = 1 and min_p = 1 keep exactly one candidate, the highest (ties: the lowest id);
//   4. the same seed reproduces the same draw;
//   5. the empirical distribution of many draws matches the softmax of the candidate logits;
//   6. penalty_history_start's two windows, and apply_penalties ignoring out-of-range history ids (#3911).
#include "slender/runtime/sampling.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace slender::runtime;   // NOLINT(google-build-using-namespace) - a test of these names

namespace {

int checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

}  // namespace

int main() {
    const std::vector<int32_t> no_hist;

    {   // 1. greedy
        Sampling s;
        std::vector<float> lg{0.1f, 2.0f, -1.0f, 1.9f};
        std::mt19937_64 rng(1);
        check(sample(lg, s, no_hist, rng) == 1, "temperature 0 picks the argmax");
    }
    {   // 2. the presence penalty flips the argmax
        Sampling s;
        s.present = 6.0f;
        s.last_n = -1;
        std::vector<float> lg{0.0f, 5.0f, 0.0f};
        std::mt19937_64 rng(2);
        check(sample(lg, s, std::vector<int32_t>{1}, rng) == 0, "penalties apply before the greedy pick");
    }
    {   // 3a. top_k = 1 with a tie between ids 2 and 3: the lowest id wins
        Sampling s;
        s.temperature = 1.0f;
        s.top_k = 1;
        std::vector<float> lg{0.0f, 0.0f, 5.0f, 5.0f};
        std::mt19937_64 rng(3);
        check(sample(lg, s, no_hist, rng) == 2, "top_k 1 tie goes to the lowest id");
    }
    {   // 3b. min_p = 1 keeps only the maximum
        Sampling s;
        s.temperature = 1.0f;
        s.top_k = 4;
        s.min_p = 1.0f;
        std::vector<float> lg{1.0f, 2.0f, 3.0f, 4.0f};
        std::mt19937_64 rng(4);
        check(sample(lg, s, no_hist, rng) == 3, "min_p 1 keeps only the maximum");
    }
    {   // 4. same seed, same draws
        Sampling s;
        s.temperature = 1.0f;
        s.top_k = 4;
        std::vector<float> lg{0.5f, 0.25f, 0.75f, 0.0f};
        std::mt19937_64 a(12345), b(12345);
        bool same = true;
        for (int i = 0; i < 100; ++i) same = same && sample(lg, s, no_hist, a) == sample(lg, s, no_hist, b);
        check(same, "the same seed reproduces every draw");
    }
    {   // 5. the empirical distribution matches the softmax (ln 2 and ln 3 give 1/6, 2/6, 3/6)
        Sampling s;
        s.temperature = 1.0f;
        s.top_k = 3;
        std::vector<float> lg{0.0f, 0.6931472f, 1.0986123f};
        std::mt19937_64 rng(2026);
        int n[3] = {0, 0, 0};
        const int draws = 60000;
        for (int i = 0; i < draws; ++i) ++n[sample(lg, s, no_hist, rng)];
        const double want[3] = {1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0};
        for (int i = 0; i < 3; ++i) {
            const double got = (double) n[i] / draws;
            if (std::fabs(got - want[i]) > 0.01) {
                std::fprintf(stderr, "FAIL: empirical p[%d] %.4f, softmax %.4f\n", i, got, want[i]);
                return 1;
            }
            ++checks;
        }
    }
    {   // 6a. the penalty history's two windows
        const std::vector<int32_t> prompt{7, 8, 9};
        check(penalty_history_start(prompt, false) == std::vector<int32_t>{9}, "penalties start at the last prompt token");
        check(penalty_history_start(prompt, true) == prompt, "counts_prompt keeps the whole prompt");
        check(penalty_history_start({}, false).empty(), "an empty prompt stays empty");
    }
    {   // 6b. a history id outside the row takes no penalty and writes nothing (#3911)
        Sampling s;
        s.freq = 1.0f;
        s.last_n = -1;
        std::vector<float> lg{1.0f, 1.0f, 1.0f, 1.0f};
        apply_penalties(lg, s, std::vector<int32_t>{10, -1, 2});
        check(lg[0] == 1.0f && lg[1] == 1.0f && lg[3] == 1.0f, "out-of-row history ids are ignored");
        check(lg[2] == 0.0f, "in-row history ids are penalised once per occurrence");
    }

    std::printf("runtime sampling: %d checks passed\n", checks);
    return 0;
}
