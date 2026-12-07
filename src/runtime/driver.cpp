// src/runtime/driver.cpp - the plain modes over the contract.  The loops and their prints are the q36 engine's,
// moved verbatim (MR-4): same random bench prompt (seed 1234), same three reps, same "gen:"/"bench" lines, same
// "prompt N tokens in ..." summary, so a run's output is comparable across the move.
#include "strata/runtime/driver.hpp"
#include "strata/runtime/gguf_eos.hpp"
#include "strata/runtime/serve.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

namespace strata::runtime {
namespace {

double ms_since(const std::chrono::steady_clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct NoopSink final : ChunkSink {
    bool on_chunk(int64_t) override { return true; }
};

std::string arg(int argc, char** argv, const char* name) {
    std::string found;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], name) == 0) found = argv[i + 1];
    return found;
}

std::string model_arg(int argc, char** argv) {
    std::string found;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], "--model") == 0 || std::strcmp(argv[i], "--native") == 0) found = argv[i + 1];
    return found;
}


std::vector<int32_t> parse_ids(const std::string& s) {
    std::vector<int32_t> out;
    for (const char* p = s.c_str(); *p;) {
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) break;
        out.push_back((int32_t) v);
        p = (*end == ',') ? end + 1 : end;
    }
    return out;
}

int run_bench(ModelBackend& be, int bench_pp, int bench_tg) {
    NoopSink sink;
    Session* s = be.session(0);
    if (!s) { std::fprintf(stderr, "slenderengine: the backend has no session\n"); return 1; }
    ProposalHooks* prop = be.proposals();
    const bool use_spec = prop != nullptr && prop->drafts() > 0;
    const int spec_drafts = use_spec ? prop->drafts() : 0;
    std::vector<int32_t> toks((size_t) std::max(bench_pp, 1));
    std::mt19937 rng(1234);
    for (auto& t : toks) t = (int32_t) (rng() % 200000u);
    std::vector<int32_t> fix, drafts;
    std::vector<int32_t> picks((size_t) std::max(16, spec_drafts + 2), 0);
    for (int rep = 0; rep < 3; ++rep) {
        be.reset_all();
        fix.clear();
        drafts.clear();
        const auto t0 = std::chrono::steady_clock::now();
        s->prefill(toks.data(), (int64_t) toks.size(), sink);
        be.sync();
        const double pp_ms = ms_since(t0);
        const auto t1 = std::chrono::steady_clock::now();
        int32_t nx = s->pick(0);
        const int64_t cap = s->capacity();
        int i = 0;
        while (i < bench_tg) {
            if (use_spec && (bench_tg - i) >= spec_drafts + 1 &&
                (cap <= 0 || s->position() + spec_drafts + 1 <= cap)) {
                const int a = prop->speculate(0, nx, fix, drafts, picks.data(), nullptr, nullptr);
                const int adv = std::max(0, a) + 1;
                i += adv;
                if (a > 0 && (size_t) a <= drafts.size()) {
                    fix.assign(drafts.begin(), drafts.begin() + a);
                } else {
                    fix.clear();
                }
                nx = picks[(size_t) std::max(0, a)];
            } else {
                const Row r{0, {nx, 0}, 1};
                s->step(&r, 1);
                nx = s->pick(0);
                fix.clear();
                ++i;
            }
        }
        be.sync();
        const double tg_ms = ms_since(t1);
        std::printf("bench %d: pp%d %.1f tok/s, tg%d %.1f tok/s\n", rep, (int) toks.size(),
                    (double) toks.size() / (pp_ms / 1000.0), bench_tg,
                    bench_tg > 0 ? (double) bench_tg / (tg_ms / 1000.0) : 0.0);
        std::fflush(stdout);
    }
    return 0;
}

int run_tokens(ModelBackend& be, std::string tokens, std::string force, std::string dump, int n_gen,
               const std::vector<int32_t>& eos_ids, bool stop_on_eos) {
    const std::vector<int32_t> prompt = parse_ids(tokens), forced = parse_ids(force);
    if (prompt.empty()) {
        std::fprintf(stderr, "slenderengine: --tokens, --serve or --bench-pp is required\n");
        return 2;
    }
    if (!forced.empty()) {
        n_gen = (int) forced.size() + 1;
        stop_on_eos = false;
    }
    auto is_eos = [&](int32_t tok) {
        return stop_on_eos && std::find(eos_ids.begin(), eos_ids.end(), tok) != eos_ids.end();
    };
    FILE* ff = dump.empty() ? nullptr : std::fopen(dump.c_str(), "wb");
    Session* s = be.session(0);
    if (!s) { std::fprintf(stderr, "slenderengine: the backend has no session\n"); if (ff) std::fclose(ff); return 1; }
    NoopSink sink;
    std::vector<float> lg((size_t) be.vocab());
    std::vector<int32_t> gen;
    const auto t0 = std::chrono::steady_clock::now();
    if (!s->prefill(prompt.data(), (int64_t) prompt.size(), sink)) {
        std::fprintf(stderr, "slenderengine: the prompt read failed\n");
        if (ff) std::fclose(ff);
        return 1;
    }
    const double pp_ms = ms_since(t0);
    const auto t1 = std::chrono::steady_clock::now();
    ProposalHooks* prop = be.proposals();
    const bool use_spec = prop != nullptr && prop->drafts() > 0 && forced.empty() && ff == nullptr;
    if (use_spec) {
        const int spec_drafts = prop->drafts();
        const int64_t cap = s->capacity();
        std::vector<int32_t> fix, drafts;
        std::vector<int32_t> picks((size_t) std::max(16, spec_drafts + 2), 0);
        int32_t nx = s->pick(0);
        while ((int) gen.size() < n_gen) {
            gen.push_back(nx);
            if (is_eos(nx) || (int) gen.size() >= n_gen) break;
            const int rem = n_gen - (int) gen.size();
            if (rem >= 2 && (cap <= 0 || s->position() + spec_drafts + 1 <= cap)) {
                const int a = prop->speculate(0, nx, fix, drafts, picks.data(), nullptr, nullptr);
                bool done = false;
                for (int k = 0; k < a && k < (int) drafts.size(); ++k) {
                    gen.push_back(drafts[(size_t) k]);
                    if (is_eos(drafts[(size_t) k]) || (int) gen.size() >= n_gen) {
                        done = true;
                        break;
                    }
                }
                if (done) break;
                if (a > 0 && (size_t) a <= drafts.size()) {
                    fix.assign(drafts.begin(), drafts.begin() + a);
                } else {
                    fix.clear();
                }
                nx = picks[(size_t) std::max(0, a)];
            } else {
                const Row r{0, {nx, 0}, 1};
                if (!s->step(&r, 1)) {
                    std::fprintf(stderr, "slenderengine: the decode step failed\n");
                    if (ff) std::fclose(ff);
                    return 1;
                }
                fix.clear();
                nx = s->pick(0);
            }
        }
    } else {
        for (int i = 0; i < n_gen; ++i) {
            const int a = (int) s->pick(0);
            gen.push_back(a);
            if (ff) {
                s->logits(0, lg.data(), (int64_t) lg.size());
                std::fwrite(lg.data(), 4, lg.size(), ff);
            }
            if (is_eos((int32_t) a)) break;
            if (i + 1 == n_gen) break;
            const int32_t nx = i < (int) forced.size() ? forced[(size_t) i] : (int32_t) a;
            const Row r{0, {nx, 0}, 1};
            if (!s->step(&r, 1)) {
                std::fprintf(stderr, "slenderengine: the decode step failed\n");
                if (ff) std::fclose(ff);
                return 1;
            }
        }
    }
    if (ff) std::fclose(ff);
    std::printf("gen:");
    for (int t : gen) std::printf(" %d", t);
    std::printf("\n");
    std::fprintf(stderr, "slenderengine: prompt %zu tokens in %.1f ms (%.1f tok/s), %zu generated in %.1f ms (%.1f tok/s)\n",
                 prompt.size(), pp_ms, prompt.size() / (pp_ms / 1000.0), gen.size(), ms_since(t1),
                 gen.size() / (ms_since(t1) / 1000.0));
    be.print_profile();   // M2: nothing unless the backend was asked for its ledger
    return 0;
}

}  // namespace

bool has_flag(int argc, char** argv, const char* name) {
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], name) == 0) return true;
    return false;
}

int run_plain(ModelBackend& be, int argc, char** argv) {
    const int bench_pp = std::atoi(arg(argc, argv, "--bench-pp").c_str());
    const int bench_tg = std::atoi(arg(argc, argv, "--bench-tg").c_str());
    if (bench_pp > 0 || bench_tg > 0) return run_bench(be, bench_pp, bench_tg);
    if (!has_flag(argc, argv, "--tokens")) return kNoPlainMode;
    std::string tokens = arg(argc, argv, "--tokens");
    if (!tokens.empty() && tokens[0] == '@') {
        std::ifstream tf(tokens.substr(1));
        tokens.assign(std::istreambuf_iterator<char>(tf), std::istreambuf_iterator<char>());
    }
    const std::string max_new_s = arg(argc, argv, "--max-new");
    const std::string n_s = arg(argc, argv, "--n");
    const int n = !max_new_s.empty() ? std::atoi(max_new_s.c_str())
                : !n_s.empty()       ? std::atoi(n_s.c_str())
                                     : 64;
    const std::string force = arg(argc, argv, "--force");
    const std::string dump = arg(argc, argv, "--dump-full-logits");
    const bool ignore_eos = has_flag(argc, argv, "--ignore-eos");
    const bool explicit_stop_eos = has_flag(argc, argv, "--stop-eos");
    const std::string eos_arg = arg(argc, argv, "--eos-ids");
    const bool explicit_eos_ids = !eos_arg.empty();
    std::vector<int32_t> eos_ids;
    if (!ignore_eos) {
        if (explicit_eos_ids) {
            eos_ids = parse_ids(eos_arg);
        } else {
            eos_ids = be.default_eos_ids();
            if (eos_ids.empty()) {
                const std::string mp = model_arg(argc, argv);
                if (!mp.empty()) eos_ids = read_gguf_eos_ids(mp, {}, be.vocab());
                if (be.info().arch && std::strcmp(be.info().arch, "qwen35moe") == 0) {
                    append_unique_eos(eos_ids, 248044, be.vocab());
                    append_unique_eos(eos_ids, 248046, be.vocab());
                }
            }
        }
    }
    const bool stop_on_eos = !ignore_eos && !eos_ids.empty() && force.empty() &&
                             (dump.empty() || explicit_eos_ids || explicit_stop_eos);
    return run_tokens(be, tokens, force, dump, n, eos_ids, stop_on_eos);
}

}  // namespace strata::runtime
