// src/models/gemma4/g4_run.cpp - the standalone driver of the Gemma 4 26B-A4B engine path (MM2b-3, G1a).
//
// It exists so the gates can drive the forward without the serve loop, and so a run's numbers (prefill tok/s, decode
// tok/s, cudaMemGetInfo, pinned host RAM) come from the same code path the engine serves.  The interface is g4ref's on
// purpose - `--tokens`, `--force`, `--dump-full-logits` - so a parity script can hand both tools the same ids and
// compare the two dumps value for value.
//
// Usage:
//   g4_run --model <gemma4.gguf> --tokens ID,ID,... [--n 32] [--ctx 4096] [--force IDS] [--dump-full-logits F]
//          [--kv f32|f16|fp8] [--attn exact|split|mma] [--gpu-exp-layers N] [--host-cap GIB] [--reserve-mib M]
//          [--bench-pp N] [--bench-tg N] [--repeat K]
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <filesystem>
#include <string>
#include <vector>

#include "g4_api.hpp"

namespace {

using slender::models::gemma4::G4Engine;
using slender::models::gemma4::G4Opts;
using slender::models::gemma4::KvType;

double ms_since(const std::chrono::steady_clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::vector<int32_t> parse_ids(const std::string& s) {
    std::vector<int32_t> v;
    for (const char* p = s.c_str(); *p;) {
        char* end = nullptr;
        const long x = std::strtol(p, &end, 10);
        if (end == p) break;
        v.push_back((int32_t) x);
        p = end;
        while (*p == ',' || *p == ' ') ++p;
    }
    return v;
}

std::string find_sibling_mmproj(const std::string& model_path) {
    if (model_path.empty()) return {};
    std::error_code ec;
    const std::filesystem::path mp(model_path);
    const std::filesystem::path dir = std::filesystem::is_directory(mp, ec) ? mp : mp.parent_path();
    if (dir.empty()) return {};
    static const char* const kNames[] = {
        "mmproj-F16.gguf",
        "mmproj-BF16.gguf",
        "mmproj-f16.gguf",
        "mmproj-bf16.gguf",
        "mmproj-model-f16.gguf",
        "mmproj.gguf",
    };
    for (const char* name : kNames) {
        const std::filesystem::path cand = dir / name;
        if (std::filesystem::is_regular_file(cand, ec)) return cand.string();
    }
    return {};
}

}  // namespace

int main(int argc, char** argv) {
    std::string model, tokens, force, dump_full, dump_layers, dump_picks, profile, mtp_path, mmproj_path, emb_path;
    std::vector<std::string> image_paths;
    int tier_h = -1, draft_n = 4, vision_budget = 280;
    float draft_pmin = 0.25f;
    bool tier = true, slru = true, fast = false, fast_exp = true, fast_dense = true, graph = true, batch_prefill = true,
         dev_router = false, vision = false, stop_eos = false;
    int n_gen = 32, ctx = 4096, gpu_layers = -1, reserve_mib = 1024, bench_pp = 0, bench_tg = 0, repeat = 1;
    double host_cap = 0.0;
    std::string kv = "f32", attn = "flash";
    bool kv_derive = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "g4_run: %s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") model = next();
        else if (a == "--tokens") tokens = next();
        else if (a == "--tokens-file") {
            FILE* f = std::fopen(next().c_str(), "rb");
            if (!f) {
                std::fprintf(stderr, "g4_run: cannot read the tokens file\n");
                return 2;
            }
            char buf[4096];
            size_t n;
            while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) tokens.append(buf, n);
            std::fclose(f);
        } else if (a == "--n") n_gen = std::atoi(next().c_str());
        else if (a == "--ctx") ctx = std::atoi(next().c_str());
        else if (a == "--force") force = next();
        else if (a == "--dump-full-logits") dump_full = next();
        else if (a == "--dump-layers") dump_layers = next();
        else if (a == "--kv") kv = next();
        else if (a == "--attn") attn = next();
        else if (a == "--kv-keys") kv_derive = false;   // keep a derived key cache instead of deriving per read
        else if (a == "--gpu-exp-layers") gpu_layers = std::atoi(next().c_str());
        else if (a == "--host-cap") host_cap = std::atof(next().c_str());
        else if (a == "--reserve-mib") reserve_mib = std::atoi(next().c_str());
        else if (a == "--bench-pp") bench_pp = std::atoi(next().c_str());
        else if (a == "--bench-tg") bench_tg = std::atoi(next().c_str());
        else if (a == "--repeat") repeat = std::atoi(next().c_str());
        // ---- G1b-2 / M1: the tier, the fast lanes and the router
        else if (a == "--fast") {
            const char* legacy = std::getenv("SLENDER_G4_LEGACY_DP4A_DENSE");
            if (legacy != nullptr && legacy[0] != '\0' && std::strcmp(legacy, "0") != 0) {
                std::fprintf(stderr,
                             "g4_run: warning: --fast with SLENDER_G4_LEGACY_DP4A_DENSE=1 enables legacy dp4a dense path "
                             "(disables CUDA Graphs, TC prefill, bp_head, and MTP).\n");
                fast = true;
                fast_dense = false;
            } else {
                std::fprintf(stderr,
                             "g4_run: warning: --fast is deprecated and ignored (full speed — CUDA Graphs, TC prefill, "
                             "bit-plane head, and MTP — is already ON by default). Set SLENDER_G4_LEGACY_DP4A_DENSE=1 "
                             "only for legacy debugging.\n");
            }
        }
        else if (a == "--exact" || a == "--exact-dense") { fast = false; fast_exp = false; fast_dense = false; graph = false; batch_prefill = false; slru = false; attn = "exact"; mtp_path.clear(); }   // the oracle lane
        else if (a == "--fast-experts") { fast_exp = true; fast = false; fast_dense = false; }   // G1b-2 baseline: dp4a experts, exact dense GEMV
        else if (a == "--fast-dense") { fast = false; fast_dense = true; }   // M1: coalesced FP32-activation GEMV for dense, router, head
        else if (a == "--graph") graph = true;
        else if (a == "--no-graph") graph = false;
        else if (a == "--batch-prefill") batch_prefill = true;
        else if (a == "--no-batch-prefill") batch_prefill = false;
        else if (a == "--slru") slru = true;
        else if (a == "--no-slru") slru = false;
        else if (a == "--no-tier") tier = false;
        else if (a == "--tier") tier = true;
        else if (a == "--tier-h") tier_h = std::atoi(next().c_str());
        else if (a == "--profile") profile = next();
        else if (a == "--dev-router") dev_router = true;   // opt-in: a 1-ulp exp gap against the host libm
        else if (a == "--dump-picks") dump_picks = next();
        else if (a == "--mtp") mtp_path = next();
        else if (a == "--draft-n") draft_n = std::atoi(next().c_str());
        else if (a == "--draft-pmin") draft_pmin = (float) std::atof(next().c_str());
        else if (a == "--mmproj") { mmproj_path = next(); vision = true; }
        else if (a == "--vision") {
            vision = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                const std::string cand = argv[i + 1];
                std::error_code ec;
                const bool looks_gguf = cand.size() >= 5 && cand.compare(cand.size() - 5, 5, ".gguf") == 0;
                if (looks_gguf || std::filesystem::is_regular_file(cand, ec)) {
                    mmproj_path = cand;
                    ++i;
                }
            }
        }
        else if (a == "--vision-budget") vision_budget = std::atoi(next().c_str());
        else if (a == "--image") { image_paths.push_back(next()); vision = true; }
        else if (a == "--emb") { emb_path = next(); vision = true; }
        else if (a == "--stop-eos") stop_eos = true;
        else {
            std::fprintf(stderr,
                         "usage: g4_run --model GGUF --tokens ID,ID,... | --bench-pp N [--n 32] [--ctx 4096] [--force IDS]\n"
                         "              [--dump-full-logits F] [--kv f32|f16|fp8|q8_0] [--attn exact|split|mma|flash] [--repeat K]\n"
                         "              [--gpu-exp-layers N] [--host-cap GIB] [--reserve-mib M]\n"
                         "              [--fast] [--exact] [--fast-experts] [--fast-dense] [--graph] [--no-graph] [--batch-prefill] [--no-batch-prefill] [--slru] [--no-slru]\n"
                         "              [--no-tier] [--tier-h H] [--profile F|none] [--dev-router] [--dump-picks F]\n"
                         "              [--mtp PATH] [--draft-n K] [--draft-pmin P]\n"
                         "              [--mmproj PATH] [--vision [PATH]] [--vision-budget N] [--image PATH] [--emb SVE] [--stop-eos]\n");
            return 2;
        }
    }
    if (model.empty()) {
        std::fprintf(stderr, "g4_run: --model is required\n");
        return 2;
    }
    if (mmproj_path.empty() && (vision || !image_paths.empty())) {
        mmproj_path = find_sibling_mmproj(model);
        if (!mmproj_path.empty()) {
            std::fprintf(stderr, "g4_run: auto-discovered mmproj: %s\n", mmproj_path.c_str());
        }
    }
    G4Opts o;
    o.ctx = ctx;
    o.kv = slender::models::gemma4::kv_from_name(kv);
    o.attn = attn == "flash" ? 3 : (attn == "split" ? 1 : (attn == "mma" ? 2 : 0));
    o.kv_derive = kv_derive;
    o.host_cap_gib = host_cap;
    o.gpu_exp_layers = gpu_layers;
    o.reserve_bytes = (size_t) reserve_mib << 20;
    o.tier = tier;
    o.slru = slru;
    o.tier_h = tier_h;
    o.profile = profile;
    o.fast = fast;
    o.fast_experts_only = fast_exp;
    o.fast_dense_fp32 = fast_dense;
    o.graph = graph;
    o.batch_prefill = batch_prefill;
    o.capture_layers = !dump_layers.empty();
    o.dev_router = dev_router;
    o.mtp_path = mtp_path;
    o.draft_n = draft_n;
    o.draft_pmin = draft_pmin;
    o.mmproj_path = mmproj_path;
    o.vision_enabled = vision;
    o.vision_budget = vision_budget;

    std::string err;
    G4Engine* e = slender::models::gemma4::g4_open(model, o, err);
    if (!e) {
        std::fprintf(stderr, "g4_run: %s\n", err.c_str());
        return 1;
    }
    size_t free_b = 0, total_b = 0;
    double pinned = 0;
    slender::models::gemma4::g4_set_picks_file(e, dump_picks.c_str());
    slender::models::gemma4::g4_memory(e, &free_b, &total_b, &pinned);
    std::fprintf(stderr, "g4_run: cudaMemGetInfo: %.1f MiB free of %.1f MiB; pinned host experts %.2f GiB; vocab %d\n",
                 (double) free_b / (1 << 20), (double) total_b / (1 << 20), pinned, slender::models::gemma4::g4_vocab(e));

    std::vector<int32_t> prompt = parse_ids(tokens);
    const std::vector<int32_t> forced = parse_ids(force);
    // If raw --image files were supplied and the prompt has single <|image|> placeholders, auto-expand each to its planned cell count.
    if (!image_paths.empty() && !prompt.empty() && slender::models::gemma4::g4_has_vision_encoder(e)) {
        const int32_t img_tok = slender::models::gemma4::g4_image_token_id(e);
        size_t n_runs = 0;
        bool all_single = true;
        for (size_t i = 0; i < prompt.size();) {
            if (prompt[i] != img_tok) { ++i; continue; }
            size_t j = i + 1;
            while (j < prompt.size() && prompt[j] == img_tok) ++j;
            ++n_runs;
            if (j - i != 1) all_single = false;
            i = j;
        }
        if (all_single && n_runs == image_paths.size()) {
            std::vector<int32_t> expanded;
            expanded.reserve(prompt.size() + image_paths.size() * (size_t) vision_budget);
            size_t img_idx = 0;
            for (int32_t tok : prompt) {
                if (tok == img_tok) {
                    int cells = 0, pw = 0, ph = 0;
                    if (!slender::models::gemma4::g4_plan_image_file(e, image_paths[img_idx], cells, pw, ph, err)) {
                        std::fprintf(stderr, "g4_run: %s\n", err.c_str());
                        slender::models::gemma4::g4_close(e);
                        return 1;
                    }
                    expanded.insert(expanded.end(), (size_t) cells, img_tok);
                    ++img_idx;
                } else {
                    expanded.push_back(tok);
                }
            }
            prompt = std::move(expanded);
        }
    }
    const std::vector<std::string> media_paths = !image_paths.empty()
                                                     ? image_paths
                                                     : (!emb_path.empty() ? std::vector<std::string>{emb_path}
                                                                          : std::vector<std::string>{});
    const int V = slender::models::gemma4::g4_vocab(e);
    std::vector<float> lg((size_t) V);

    if (bench_pp > 0 || bench_tg > 0) {
        // the same bench the runtime driver runs: a seeded random prompt, then greedy decode
        std::vector<int32_t> ids((size_t) (bench_pp > 0 ? bench_pp : 1));
        unsigned s = 1234;
        for (auto& t : ids) {
            s = s * 1664525u + 1013904223u;
            t = (int32_t) ((s >> 8) % 200000u);
        }
        for (int rep = 0; rep < 3; ++rep) {
            slender::models::gemma4::g4_reset(e);
            const auto t0 = std::chrono::steady_clock::now();
            slender::models::gemma4::g4_prefill(e, ids.data(), (int) ids.size());
            int nx = slender::models::gemma4::g4_argmax(e);
            const double pp = ms_since(t0);
            const auto t1 = std::chrono::steady_clock::now();
            if (slender::models::gemma4::g4_has_mtp(e)) {
                int32_t out_toks[16];
                int gen_cnt = 0;
                while (gen_cnt < bench_tg) {
                    const int want = std::min(bench_tg - gen_cnt, 16);
                    const int n_emit = slender::models::gemma4::g4_spec_step(e, nx, out_toks, want);
                    gen_cnt += n_emit;
                    nx = (int) out_toks[n_emit - 1];
                }
            } else {
                for (int i = 0; i < bench_tg; ++i) {
                    slender::models::gemma4::g4_step(e, nx);
                    nx = slender::models::gemma4::g4_argmax(e);
                }
            }
            const double tg = ms_since(t1);
            std::printf("bench %d: pp%d %.1f tok/s, tg%d %.1f tok/s\n", rep, (int) ids.size(),
                        (double) ids.size() / (pp / 1000.0), bench_tg, bench_tg > 0 ? bench_tg / (tg / 1000.0) : 0.0);
            std::fflush(stdout);
        }
        slender::models::gemma4::g4_memory(e, &free_b, &total_b, &pinned);
        std::fprintf(stderr, "g4_run: after bench: %.1f MiB free, pinned host %.2f GiB\n", (double) free_b / (1 << 20),
                     pinned);
        const char* tline = slender::models::gemma4::g4_tier_line(e);
        if (tline && *tline) std::fprintf(stderr, "g4_run: %s\n", tline);
        double rho = 0, wire_gib = 0;
        long long picks = 0, cold = 0;
        if (slender::models::gemma4::g4_tier_stats(e, &rho, &picks, &cold, &wire_gib)) {
            std::fprintf(stderr, "g4_run: tier stats: rho=%.4f (%lld picks, %lld cold, wire=%.2f GiB)\n",
                         rho, picks, cold, wire_gib);
        }
        long long s_rounds = 0, s_drafted = 0, s_accepted = 0;
        double s_accept_rate = 0.0, s_avg_len = 0.0;
        if (slender::models::gemma4::g4_spec_stats(e, &s_rounds, &s_drafted, &s_accepted, &s_accept_rate, &s_avg_len)) {
            std::fprintf(stderr, "g4_run: spec stats: rounds=%lld, drafted=%lld, accepted=%lld, accept_rate=%.4f, avg_len=%.2f\n",
                         s_rounds, s_drafted, s_accepted, s_accept_rate, s_avg_len);
        }
        slender::models::gemma4::g4_close(e);
        return 0;
    }
    if (prompt.empty()) {
        std::fprintf(stderr, "g4_run: --tokens or --bench-pp is required\n");
        slender::models::gemma4::g4_close(e);
        return 2;
    }
    FILE* ff = dump_full.empty() ? nullptr : std::fopen(dump_full.c_str(), "wb");
    FILE* fl = dump_layers.empty() ? nullptr : std::fopen(dump_layers.c_str(), "wb");
    std::vector<float> lstate((size_t) slender::models::gemma4::g4_n_layers(e) *
                              (size_t) slender::models::gemma4::g4_n_embd(e));
    for (int pass = 0; pass < (std::max)(1, repeat); ++pass) {
        slender::models::gemma4::g4_reset(e);
        std::vector<int> gen;
        int next = -1;
        const int total = (int) prompt.size() + n_gen - 1;
        if (total > ctx) {
            std::fprintf(stderr, "g4_run: %d positions do not fit --ctx %d\n", total, ctx);
            slender::models::gemma4::g4_close(e);
            return 2;
        }
        if (!media_paths.empty()) {
            std::vector<slender::models::gemma4::G4ImageRef> refs;
            if (!slender::models::gemma4::g4_load_images(e, media_paths, prompt, {}, refs, err)) {
                std::fprintf(stderr, "g4_run: %s\n", err.c_str());
                slender::models::gemma4::g4_close(e);
                return 1;
            }
        }
        auto is_eos = [&](int t) { return stop_eos && (t == 1 || t == 106); };
        const auto t0 = std::chrono::steady_clock::now();
        double pp_ms = 0;
        if (!fl && n_gen >= 1) {
            slender::models::gemma4::g4_prefill(e, prompt.data(), (int) prompt.size());
            const int a0 = slender::models::gemma4::g4_argmax(e);
            pp_ms = ms_since(t0);
            if (ff) {
                slender::models::gemma4::g4_copy_logits(e, lg.data(), (int64_t) V);
                std::fwrite(lg.data(), 4, lg.size(), ff);
            }
            next = gen.size() < forced.size() ? (int) forced[gen.size()] : a0;
            gen.push_back(a0);
            if (is_eos(a0)) {
                // done
            } else if (slender::models::gemma4::g4_has_mtp(e) && !ff && forced.empty()) {
                int32_t out_toks[16];
                while ((int) gen.size() < n_gen) {
                    const int want = (std::min)(n_gen - (int) gen.size(), 16);
                    const int n_emit = slender::models::gemma4::g4_spec_step(e, next, out_toks, want);
                    bool hit_eos = false;
                    for (int j = 0; j < n_emit; ++j) {
                        gen.push_back((int) out_toks[j]);
                        if (is_eos((int) out_toks[j])) { hit_eos = true; break; }
                    }
                    if (hit_eos) break;
                    next = (int) out_toks[n_emit - 1];
                }
            } else {
                for (int g = 1; g < n_gen; ++g) {
                    slender::models::gemma4::g4_step(e, next);
                    const int a = slender::models::gemma4::g4_argmax(e);
                    if (ff) {
                        slender::models::gemma4::g4_copy_logits(e, lg.data(), (int64_t) V);
                        std::fwrite(lg.data(), 4, lg.size(), ff);
                    }
                    next = gen.size() < forced.size() ? (int) forced[gen.size()] : a;
                    gen.push_back(a);
                    if (is_eos(a)) break;
                }
            }
        } else {
            for (int i = 0; i < total; ++i) {
                const int tok = i < (int) prompt.size() ? (int) prompt[(size_t) i] : next;
                const auto ts = std::chrono::steady_clock::now();
                slender::models::gemma4::g4_step(e, tok);
                if (fl) {
                    slender::models::gemma4::g4_copy_layer_states(e, lstate.data());
                    std::fwrite(lstate.data(), 4, lstate.size(), fl);
                }
                if (i + 1 >= (int) prompt.size()) {
                    const int a = slender::models::gemma4::g4_argmax(e);
                    if (i + 1 == (int) prompt.size()) pp_ms = ms_since(t0);
                    if (ff) {
                        slender::models::gemma4::g4_copy_logits(e, lg.data(), (int64_t) V);
                        std::fwrite(lg.data(), 4, lg.size(), ff);
                    }
                    next = gen.size() < forced.size() ? (int) forced[gen.size()] : a;
                    gen.push_back(a);
                    (void) ts;
                }
            }
        }
        const double sec = ms_since(t0) / 1000.0;
        if (ff) std::fflush(ff);
        std::printf("gen:");
        for (int t : gen) std::printf(" %d", t);
        std::printf("\n");
        std::fprintf(stderr,
                     "g4_run: pass %d: %zu prompt + %zu generated positions in %.2f s (prefill %.1f tok/s, decode %.2f "
                     "tok/s, %s)\n",
                     pass, prompt.size(), gen.size(), sec, prompt.size() / (pp_ms / 1000.0),
                     gen.size() > 1 ? (gen.size() - 1) / ((sec - pp_ms / 1000.0)) : 0.0,
                     (!fl && batch_prefill) ? "batched prefill" : "one row at a time");
    }
    if (ff) std::fclose(ff);
    if (fl) std::fclose(fl);
    slender::models::gemma4::g4_memory(e, &free_b, &total_b, &pinned);
    std::fprintf(stderr, "g4_run: after the run: %.1f MiB of %u MiB free (reserve kept: %d MiB), pinned host %.2f GiB\n",
                 (double) free_b / (1 << 20), (unsigned) (total_b >> 20), reserve_mib, pinned);
    {
        double rho = 0, wire_gib = 0;
        long long picks = 0, cold = 0;
        if (slender::models::gemma4::g4_tier_stats(e, &rho, &picks, &cold, &wire_gib)) {
            std::fprintf(stderr, "g4_run: tier stats: rho=%.4f (%lld picks, %lld cold, wire=%.2f GiB)\n",
                         rho, picks, cold, wire_gib);
        }
        long long s_rounds = 0, s_drafted = 0, s_accepted = 0;
        double s_accept_rate = 0.0, s_avg_len = 0.0;
        if (slender::models::gemma4::g4_spec_stats(e, &s_rounds, &s_drafted, &s_accepted, &s_accept_rate, &s_avg_len)) {
            std::fprintf(stderr, "g4_run: spec stats: rounds=%lld, drafted=%lld, accepted=%lld, accept_rate=%.4f, avg_len=%.2f\n",
                         s_rounds, s_drafted, s_accepted, s_accept_rate, s_avg_len);
        }
        long long v_imgs = 0;
        double v_tot_ms = 0.0, v_last_ms = 0.0, v_peak_mib = 0.0;
        std::string v_mode;
        if (slender::models::gemma4::g4_vision_stats(e, &v_imgs, &v_tot_ms, &v_last_ms, &v_peak_mib, &v_mode)) {
            std::fprintf(stderr, "g4_run: vision stats: images=%lld, total_encode_ms=%.1f, last_ms=%.1f, peak_transient=%.1f MiB (%s)\n",
                         v_imgs, v_tot_ms, v_last_ms, v_peak_mib, v_mode.c_str());
        }
    }
    slender::models::gemma4::g4_close(e);
    return 0;
}
