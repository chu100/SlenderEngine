// src/models/gemma4/g4_backend.cpp - the runtime contract over the Gemma 4 26B-A4B engine (MM2b-3, G1a).
//
// A Session IS the state: the KV cache, the residual buffers and the derived-key scratch belong to it, so `reset()` is a
// position back to 0 and the weights stay.  The forward is one row at a time (g4ref's lane), so `step()` of a window
// walks its rows in order and `pick`/`logits` read the last row's logits - the same shapes the q36 backend offers.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "slender/artifact/gguf_reader.hpp"
#include "slender/models/backends.hpp"
#include "slender/models/gemma4.hpp"
#include "slender/runtime/backend.hpp"
#include "slender/runtime/cli.hpp"
#include "slender/runtime/driver.hpp"
#include "slender/runtime/gguf_eos.hpp"
#include "slender/runtime/serve.hpp"
#if defined(SLENDER_G4_HAVE_VISION)
#include "slender/vision/mmproj.hpp"
#endif

#include "g4_api.hpp"
#include "g4_common.hpp"
#include "g4_kv.hpp"

namespace slender::models {
namespace {

using slender::models::gemma4::G4Engine;
using slender::models::gemma4::G4Opts;
using slender::models::gemma4::KvType;

/// The option names this backend reads.  `--ctx` and `--kv` are the run's own; `--attn` names which attention lane the
/// engine uses (exact is the reference's kernel), and the placement flags are the reference's too.
///
/// THE DEFAULTS ARE G1b-2's Q-STD-CLEAN LANE, not g4ref's exact lane: `q8_0` KV, the per-expert hot/cold tier, and
/// `fast_experts_only` (dp4a for the routed experts, the exact GEMV for the dense set and the head).  That lane is
/// measured bit-identical to the exact f32 lane (g1b2_report.md §3.2: KL 0.000, top-1 1.000, 24/24 greedy) and is the
/// one that fits 26B on a 12 GB card; `--exact` returns the oracle lane (f32 KV, whole-layer placement, every product
/// in the exact tree) for a gate or an A/B.
struct Cli {
    std::string model;
    int ctx = 4096;
    std::string kv = "q8_0";
    std::string attn = "flash";
    int gpu_exp_layers = -1;
    double host_cap = 0.0;     // <= 0: auto (avail-aware up to 12 GiB, relaxable up to 14 GiB on <=36 GiB RAM; up to 24 GiB on >36 GiB)
    int reserve_mib = 1024;
    bool reserve_explicit = false;
    bool kv_derive = true;
    bool tier = true;          // G1b-2: per-expert hot/cold placement instead of whole layers
    bool slru = true;          // M4: dynamic SLRU recency tail cache (~10% of arena)
    int tier_h = -1;           // -1: size h from both budgets
    std::string profile;       // a G4P1 / basalt profile; empty = auto-probe default; "none" = layer order
    bool fast = false;               // dp4a dense + head too: FAILS Q-STD, opt-in only
    bool fast_experts_only = true;   // dp4a experts, exact dense GEMV when fast_dense_fp32=false
    bool fast_dense_fp32 = true;     // coalesced FP32-activation GEMV for dense, router, head (M1 default)
    bool graph = true;               // M2: capture full decode step into bucketed CUDA Graphs
    bool batch_prefill = true;       // M5: chunked batched prefill
    std::string mtp_path;            // M6: --mtp <path> Gemma 4 Assistant drafter GGUF
    std::string mtp_q4;              // --mtp-q4 <all|proj|head|off>: empty = auto-ON on <=16 GiB GPUs
    int draft_n = 4;                 // M6: --draft-n <K> (clamped 1..7)
    float draft_pmin = 0.25f;        // M6: --draft-pmin <p> confidence threshold
    bool deterministic = false;      // --deterministic: disables async overlapped SLRU fetches (ADAPT_FETCH)
    // ---- V1: Adaptive On-Demand 0-MiB-at-rest Vision
    std::string mmproj_path;         // --mmproj <path> or --vision <path> (auto-discovered beside model if --vision/--image)
    bool vision = false;             // --vision / --mmproj / --image / --emb
    bool no_vision = false;          // --no-vision
    int vision_budget = 280;         // --vision-budget <cells> (default 280)
    std::vector<std::string> cli_images;   // --image <path> (plain --tokens mode)
    std::string cli_emb;             // --emb <path> (.sve file in plain --tokens mode)
};

std::string resolve_g4_mmproj(const std::string& explicit_path, const std::string& model_path, std::string* diag_err) {
#if defined(SLENDER_G4_HAVE_VISION)
    std::vector<std::string> search_dirs;
    if (!model_path.empty()) {
        std::error_code ec;
        const std::filesystem::path mp(model_path);
        const std::filesystem::path dir = std::filesystem::is_directory(mp, ec) ? mp : mp.parent_path();
        if (!dir.empty()) {
            search_dirs.push_back(dir.string());
            const std::filesystem::path parent = dir.parent_path();
            if (!parent.empty() && parent != dir) search_dirs.push_back(parent.string());
        }
    }
    return slender::vision::resolve_mmproj_path(explicit_path, search_dirs, slender::vision::ProjectorKind::Gemma4V, 0,
                                               diag_err);
#else
    (void) explicit_path;
    (void) model_path;
    if (diag_err) diag_err->clear();
    return {};
#endif
}

std::string arg(int argc, char** argv, const char* name) {
    // Last-wins so CLI overrides --config (merged before CLI flags by merge_config_argv).
    return slender::runtime::flag_value(argc, argv, name);
}

Cli parse(int argc, char** argv) {
    Cli c;
    c.model = slender::runtime::model_path(argc, argv);
    const std::string ctx = slender::runtime::flag_value(argc, argv, "--ctx", "--max-context");
    if (!ctx.empty()) c.ctx = std::atoi(ctx.c_str());
    const std::string kv = slender::runtime::flag_value(argc, argv, "--kv");
    if (!kv.empty()) c.kv = kv;
    const std::string attn = arg(argc, argv, "--attn");
    if (!attn.empty()) c.attn = attn;
    const std::string gel = arg(argc, argv, "--gpu-exp-layers");
    if (!gel.empty()) c.gpu_exp_layers = std::atoi(gel.c_str());
    const std::string hc = arg(argc, argv, "--host-cap");
    if (!hc.empty()) c.host_cap = std::atof(hc.c_str());
    const std::string rm = arg(argc, argv, "--reserve-mib");
    if (!rm.empty()) {
        c.reserve_mib = std::atoi(rm.c_str());
        c.reserve_explicit = true;
    }
    c.kv_derive = !slender::runtime::has_flag(argc, argv, "--kv-keys");
    // ---- G1b-2: the tier, the profile and the two fast lanes.  Same names g4_run and g4_test_parity take, so a run
    // that was measured on the tool is reproduced through `slender` without a translation table.  These are switches
    // (no value), read with has_flag: `arg()` would need a following argument and would miss one at the end of a line.
    // The lane switches are scanned in order, so the last one written wins - the way a command line reads.
    c.tier = true;
    const std::string th = arg(argc, argv, "--tier-h");
    if (!th.empty()) c.tier_h = std::atoi(th.c_str());
    c.profile = arg(argc, argv, "--profile");
    c.mtp_path = arg(argc, argv, "--mtp");
    const std::string dn = arg(argc, argv, "--draft-n");
    if (!dn.empty()) c.draft_n = std::atoi(dn.c_str());
    const std::string dp = arg(argc, argv, "--draft-pmin");
    if (!dp.empty()) c.draft_pmin = (float) std::atof(dp.c_str());
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-tier") {
            c.tier = false;
        } else if (a == "--tier") {
            c.tier = true;
        } else if (a == "--slru") {
            c.slru = true;
        } else if (a == "--no-slru") {
            c.slru = false;
        } else if (a == "--exact" || a == "--exact-dense") {
            // the oracle lane: f32 KV, exact attention, no tier, every product in the exact tree
            c.kv = "f32";
            c.attn = "exact";
            c.tier = false;
            c.slru = false;
            c.fast = false;
            c.fast_experts_only = false;
            c.fast_dense_fp32 = false;
            c.graph = false;
            c.batch_prefill = false;
            c.mtp_path.clear();
        } else if (a == "--attn" && i + 1 < argc) {
            c.attn = argv[++i];
        } else if (a == "--fast") {
            const char* legacy = std::getenv("SLENDER_G4_LEGACY_DP4A_DENSE");
            if (legacy != nullptr && legacy[0] != '\0' && std::strcmp(legacy, "0") != 0) {
                std::fprintf(stderr,
                             "slenderengine: warning: --fast with SLENDER_G4_LEGACY_DP4A_DENSE=1 enables legacy dp4a dense path "
                             "(disables CUDA Graphs, TC prefill, bp_head, and MTP).\n");
                c.fast = true;
                c.fast_experts_only = false;
                c.fast_dense_fp32 = false;
            } else {
                std::fprintf(stderr,
                             "slenderengine: warning: --fast is deprecated and ignored (full speed — CUDA Graphs, TC prefill, "
                             "bit-plane head, and MTP — is already ON by default; legacy --fast disabled those paths "
                             "and degraded quality). Set SLENDER_G4_LEGACY_DP4A_DENSE=1 only for legacy debugging.\n");
            }
        } else if (a == "--fast-experts") {
            c.fast = false;
            c.fast_experts_only = true;
            c.fast_dense_fp32 = false;
        } else if (a == "--fast-dense") {
            c.fast = false;
            c.fast_dense_fp32 = true;
        } else if (a == "--graph") {
            c.graph = true;
        } else if (a == "--no-graph") {
            c.graph = false;
        } else if (a == "--batch-prefill") {
            c.batch_prefill = true;
        } else if (a == "--no-batch-prefill") {
            c.batch_prefill = false;
        } else if (a == "--mtp-q4") {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                c.mtp_q4 = argv[++i];
            } else {
                c.mtp_q4 = "all";
            }
        } else if (a == "--no-mtp-q4") {
            c.mtp_q4 = "off";
        } else if (a == "--deterministic") {
            c.deterministic = true;
        } else if (a == "--mmproj" && i + 1 < argc) {
            c.mmproj_path = argv[++i];
            c.vision = true;
            c.no_vision = false;
        } else if (a == "--vision") {
            c.vision = true;
            c.no_vision = false;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                const std::string cand = argv[i + 1];
                std::error_code ec;
                const bool looks_gguf = cand.size() >= 5 && cand.compare(cand.size() - 5, 5, ".gguf") == 0;
                if (looks_gguf || std::filesystem::is_regular_file(cand, ec) ||
                    std::filesystem::is_directory(cand, ec)) {
                    c.mmproj_path = cand;
                    ++i;
                }
            }
        } else if (a == "--no-vision" || a == "--no-mmproj") {
            c.no_vision = true;
            c.vision = false;
            c.mmproj_path.clear();
        } else if ((a == "--vision-budget" || a == "--vision-max-tokens") && i + 1 < argc) {
            c.vision_budget = std::atoi(argv[++i]);
        } else if (a == "--image" && i + 1 < argc) {
            c.cli_images.push_back(argv[++i]);
            c.vision = true;
        } else if (a == "--emb" && i + 1 < argc) {
            c.cli_emb = argv[++i];
            c.vision = true;
        }
    }
    if (!c.no_vision) {
        const bool had_explicit = !c.mmproj_path.empty();
        std::string diag;
        const std::string resolved = resolve_g4_mmproj(c.mmproj_path, c.model, &diag);
        if (!resolved.empty()) {
            if (!had_explicit || resolved != c.mmproj_path) {
                std::fprintf(stderr, "slenderengine: auto-discovered mmproj: %s\n", resolved.c_str());
            }
            c.mmproj_path = resolved;
            c.vision = true;
        } else if (!diag.empty() && (had_explicit || c.vision || !c.cli_images.empty())) {
            std::fprintf(stderr, "slenderengine: mmproj discovery note: %s\n", diag.c_str());
        }
    }
    c.kv = slender::runtime::kv_name_for(c.kv);
    return c;
}

std::vector<std::string> split_media_paths(const std::string& path) {
    std::vector<std::string> out;
    if (path.empty()) return out;
    std::error_code ec;
    if (std::filesystem::is_regular_file(path, ec)) {
        out.push_back(path);
        return out;
    }
    const char delim = (path.find('|') != std::string::npos) ? '|' : ';';
    if (path.find(delim) == std::string::npos) {
        out.push_back(path);
        return out;
    }
    size_t start = 0;
    while (start <= path.size()) {
        const size_t sep = path.find(delim, start);
        const std::string part = (sep == std::string::npos) ? path.substr(start) : path.substr(start, sep - start);
        if (!part.empty()) out.push_back(part);
        if (sep == std::string::npos) break;
        start = sep + 1;
    }
    if (out.empty()) out.push_back(path);
    return out;
}

class G4Pictures final : public slender::runtime::PictureHooks {
public:
    G4Pictures(G4Engine* e, std::vector<int32_t>& held, std::vector<slender::runtime::PictureRef>& held_pics,
               std::vector<slender::runtime::PictureRef>& staged_pics)
        : e_(e), held_(held), held_pics_(held_pics), staged_pics_(staged_pics) {}

    std::string load(const std::string& path, const std::vector<int32_t>& ids,
                     const std::vector<uint64_t>& keys) override {
        const std::vector<std::string> paths = split_media_paths(path);
        std::vector<slender::models::gemma4::G4ImageRef> refs;
        std::string err;
        if (!slender::models::gemma4::g4_load_images(e_, paths, ids, keys, refs, err)) {
            return err;
        }
        std::vector<slender::runtime::PictureRef> next_pics;
        next_pics.reserve(refs.size());
        for (const auto& r : refs) next_pics.push_back({r.cell, r.n, r.hash});

        // If any picture inside the already-held prefix changed, invalidate prefix reuse so serve.cpp resets cleanly.
        const int64_t live_len = (int64_t) held_.size();
        if (live_len > 0) {
            std::vector<slender::runtime::PictureRef> new_in_live;
            bool cuts_pic = false;
            for (const auto& p : next_pics) {
                if (p.cell + p.n <= live_len) new_in_live.push_back(p);
                else if (p.cell < live_len) { cuts_pic = true; break; }
            }
            if (cuts_pic || new_in_live != held_pics_) {
                held_.clear();
                held_pics_.clear();
            }
        }
        held_pics_ = next_pics;
        staged_pics_ = std::move(next_pics);
        return {};
    }

    void clear() override {
        slender::models::gemma4::g4_clear_images(e_);
        held_pics_.clear();
        staged_pics_.clear();
    }

private:
    G4Engine* e_ = nullptr;
    std::vector<int32_t>& held_;
    std::vector<slender::runtime::PictureRef>& held_pics_;
    std::vector<slender::runtime::PictureRef>& staged_pics_;
};

class G4Session final : public slender::runtime::Session {
public:
    explicit G4Session(G4Engine* e, std::vector<std::string> cli_media_paths = {})
        : e_(e),
          cli_media_paths_(std::move(cli_media_paths)),
          pics_(e, held_, held_pics_, staged_pics_) {}

    int slot() const override { return 0; }
    int64_t position() const override { return slender::models::gemma4::g4_position(e_); }
    std::vector<int32_t>& held() override { return held_; }
    std::vector<slender::runtime::PictureRef>& held_pictures() override { return held_pics_; }
    slender::runtime::PictureHooks* pictures() override {
        return slender::models::gemma4::g4_has_vision(e_) ? &pics_ : nullptr;
    }
    int64_t capacity() const override { return ctx_; }
    void set_ctx(int64_t c) { ctx_ = c; }

    bool prefill(const int32_t* ids, int64_t n, slender::runtime::ChunkSink& sink) override {
        if (n < 0 || position() + n > ctx_) return false;
        if (n > 0) {
            if (!cli_media_paths_.empty() && !cli_media_loaded_) {
                std::vector<int32_t> id_vec(ids, ids + n);
                std::vector<slender::models::gemma4::G4ImageRef> refs;
                std::string verr;
                if (!slender::models::gemma4::g4_load_images(e_, cli_media_paths_, id_vec, {}, refs, verr)) {
                    std::fprintf(stderr, "slenderengine: image load failed: %s\n", verr.c_str());
                    return false;
                }
                cli_media_loaded_ = true;
            }
            slender::models::gemma4::g4_prefill(e_, ids, (int) n);
            held_.insert(held_.end(), ids, ids + n);
            if (held_pics_.empty() && !staged_pics_.empty()) {
                const int64_t cur_pos = position();
                for (const auto& p : staged_pics_) {
                    if (p.cell + p.n <= cur_pos) held_pics_.push_back(p);
                }
            }
        }
        // the first pick after a read is the logits of its last token, exactly as a step's would be: the plain modes
        // (and the serve loop) pick before the first step, so a stale value here would be the whole answer's first token
        V_ = slender::models::gemma4::g4_vocab(e_);
        last_ = slender::models::gemma4::g4_argmax(e_);
        return sink.on_chunk(n);
    }
    bool step(const slender::runtime::Row* rows, int n_rows) override {
        for (int r = 0; r < n_rows; ++r) {
            for (int k = 0; k < rows[r].n; ++k) {
                if (position() >= ctx_) return false;
                slender::models::gemma4::g4_step(e_, (int) rows[r].tok[k]);
                held_.push_back(rows[r].tok[k]);
            }
        }
        V_ = slender::models::gemma4::g4_vocab(e_);
        last_ = slender::models::gemma4::g4_argmax(e_);
        return true;
    }
    int32_t pick(int) const override { return last_; }
    bool logits(int row, float* dst, int64_t n) const override {
        return row == 0 ? slender::models::gemma4::g4_copy_logits(e_, dst, n)
                        : slender::models::gemma4::g4_copy_logits_row(e_, row, dst, n);
    }
    bool topk(int row, int k, std::vector<std::pair<int, float>>& cands, const int32_t* ids, int n_ids,
              std::vector<float>& vals) const override {
        return slender::models::gemma4::g4_topk(e_, row, k, cands, ids, n_ids, vals);
    }
    void reset() override {
        slender::models::gemma4::g4_reset(e_);
        held_.clear();
        held_pics_.clear();
        cli_media_loaded_ = false;
        last_ = 0;
    }

private:
    G4Engine* e_ = nullptr;
    int64_t ctx_ = 4096;
    int V_ = 0, last_ = 0;
    std::vector<int32_t> held_;
    std::vector<slender::runtime::PictureRef> held_pics_;
    std::vector<slender::runtime::PictureRef> staged_pics_;
    std::vector<std::string> cli_media_paths_;
    bool cli_media_loaded_ = false;
    G4Pictures pics_;
};

class G4Proposals final : public slender::runtime::ProposalHooks {
public:
    G4Proposals(G4Engine* e, int draft_n, float draft_pmin)
        : e_(e), draft_n_(std::clamp(draft_n, 1, 7)), draft_pmin_(draft_pmin) {}

    int max_rows() const override { return draft_n_ + 1; }
    int drafts() const override { return draft_n_; }

    int speculate(int, int32_t x, const std::vector<int32_t>&, std::vector<int32_t>& drafts,
                  int32_t* picks, const std::atomic<bool>* cancel,
                  const std::function<int(int)>* sample_row) override {
        if (cancel && cancel->load()) {
            slender::models::gemma4::g4_step(e_, (int) x);
            picks[0] = sample_row ? (int32_t) (*sample_row)(0) : (int32_t) slender::models::gemma4::g4_argmax(e_);
            drafts.clear();
            skipped_ = draft_n_;
            return 0;
        }
        int32_t out_toks[16];
        int n_drafted = 0;
        auto on_drafts = [&](const int32_t* dt, int nd) {
            drafts.assign(dt, dt + nd);
        };
        const int n_emit = slender::models::gemma4::g4_spec_step_sampled(
            e_, (int) x, out_toks, draft_n_ + 1, &n_drafted, on_drafts, sample_row, cancel);
        const int n_acc = std::max(0, n_emit - 1);
        drafts.resize((size_t) n_acc);
        for (int i = 0; i < n_acc; ++i) {
            drafts[(size_t) i] = out_toks[i];
            picks[i] = out_toks[i];
        }
        picks[n_acc] = out_toks[n_acc];
        skipped_ = draft_n_ - n_drafted;
        return n_acc;
    }

    int verify_drafts(int, int32_t x, std::vector<int32_t>& drafts, int32_t* picks,
                      const std::atomic<bool>*, const std::function<int(int)>* sample_row) override {
        slender::models::gemma4::g4_step(e_, (int) x);
        picks[0] = sample_row ? (int32_t) (*sample_row)(0) : (int32_t) slender::models::gemma4::g4_argmax(e_);
        drafts.clear();
        skipped_ = 0;
        return 0;
    }

    bool window(const slender::runtime::Row*, int, int32_t*) override { return false; }
    void commit(const slender::runtime::Row*, const int*, int) override {}
    void drafts_for(const Seed*, int) override {}
    int32_t draft_pick(int) const override { return 0; }
    const float* seed_at(int, int) const override { return nullptr; }
    void keep_seed(int, int) override {}
    int skipped() const override { return skipped_; }
    float draft_pmin() const override { return draft_pmin_; }

private:
    G4Engine* e_ = nullptr;
    int draft_n_ = 4;
    float draft_pmin_ = 0.25f;
    int skipped_ = 0;
};

class G4Backend final : public slender::runtime::ModelBackend {
public:
    G4Backend(G4Engine* e, int64_t ctx, int draft_n, float draft_pmin, std::vector<int32_t> eos_ids,
              std::vector<std::string> cli_media_paths = {})
        : e_(e),
          ctx_(ctx),
          eos_ids_(std::move(eos_ids)),
          s_(e, std::move(cli_media_paths)),
          proposals_(e, draft_n, draft_pmin) {
        s_.set_ctx(ctx);
    }
    ~G4Backend() override {
        const char* st = std::getenv("SLENDER_G4_STATS");
        if (st && st[0] != '\0' && std::atoi(st) != 0) report(stderr);
        slender::models::gemma4::g4_close(e_);
    }

    const slender::runtime::BackendInfo& info() const override {
        static const slender::runtime::BackendInfo i{"gemma4", "Gemma 4 26B-A4B"};
        return i;
    }
    slender::runtime::BackendCaps caps() const override {
        slender::runtime::BackendCaps c;
        c.max_slots = 1;
        c.speculative = slender::models::gemma4::g4_has_mtp(e_);
        c.vision = slender::models::gemma4::g4_has_vision(e_);
        return c;
    }
    int64_t vocab() const override { return slender::models::gemma4::g4_vocab(e_); }
    std::vector<int32_t> default_eos_ids() const override { return eos_ids_; }
    int slots() const override { return 1; }
    slender::runtime::Session* session(int slot) override { return slot == 0 ? &s_ : nullptr; }
    slender::runtime::ProposalHooks* proposals() override {
        return slender::models::gemma4::g4_has_mtp(e_) ? &proposals_ : nullptr;
    }
    void reset_all() override { s_.reset(); }
    void sync() override {}
    void report(std::FILE* f) override {
        if (!f) return;
        double rho = 0, wire_gib = 0;
        long long picks = 0, cold = 0;
        if (slender::models::gemma4::g4_tier_stats(e_, &rho, &picks, &cold, &wire_gib)) {
            std::fprintf(f, "gemma4: tier stats: rho=%.4f (%lld picks, %lld cold, wire=%.2f GiB)\n",
                         rho, picks, cold, wire_gib);
        }
        long long c_rings = 0, c_uniq = 0, c_picks = 0;
        double c_ms = 0.0;
        int c_workers = 0;
        if (slender::models::gemma4::g4_cpu_stats(e_, &c_rings, &c_uniq, &c_picks, &c_ms, &c_workers)) {
            std::fprintf(f, "gemma4: cpu moe stats: workers=%d, rings=%lld, unique_exp=%lld, picks=%lld, cpu_ms=%.1f\n",
                         c_workers, c_rings, c_uniq, c_picks, c_ms);
        }
        unsigned long long bp_scored = 0, bp_surv = 0;
        if (slender::models::gemma4::g4_bp_head_stats(e_, &bp_scored, &bp_surv) && bp_scored > 0) {
            std::fprintf(f, "gemma4: bp62 head stats: scored=%llu, survivors=%llu (%.3f%%)\n",
                         bp_scored, bp_surv, 100.0 * (double) bp_surv / (double) bp_scored);
        }
        long long s_rounds = 0, s_drafted = 0, s_accepted = 0;
        double s_accept_rate = 0.0, s_avg_len = 0.0;
        if (slender::models::gemma4::g4_spec_stats(e_, &s_rounds, &s_drafted, &s_accepted, &s_accept_rate, &s_avg_len)) {
            std::fprintf(f, "gemma4: spec stats: rounds=%lld, drafted=%lld, accepted=%lld, accept_rate=%.4f, avg_len=%.2f\n",
                         s_rounds, s_drafted, s_accepted, s_accept_rate, s_avg_len);
        }
        long long v_imgs = 0;
        double v_tot_ms = 0.0, v_last_ms = 0.0, v_peak_mib = 0.0;
        std::string v_mode;
        if (slender::models::gemma4::g4_vision_stats(e_, &v_imgs, &v_tot_ms, &v_last_ms, &v_peak_mib, &v_mode)) {
            std::fprintf(f, "gemma4: vision stats: images=%lld, total_encode_ms=%.1f, last_ms=%.1f, peak_transient=%.1f MiB (%s)\n",
                         v_imgs, v_tot_ms, v_last_ms, v_peak_mib, v_mode.c_str());
        }
    }

private:
    G4Engine* e_ = nullptr;
    int64_t ctx_ = 4096;
    std::vector<int32_t> eos_ids_;
    G4Session s_;
    G4Proposals proposals_;
};

}  // namespace

std::unique_ptr<slender::runtime::ModelBackend> gemma4_open(const slender::runtime::OpenRequest& req, std::string& err) {
    const Cli c = parse(req.argc, req.argv);
    if (c.model.empty()) {
        err = "bad arguments";
        return nullptr;
    }
    G4Opts o;
    o.ctx = c.ctx;
    o.kv = slender::models::gemma4::kv_from_name(c.kv);
    o.attn = c.attn == "flash" ? 3 : (c.attn == "split" ? 1 : (c.attn == "mma" ? 2 : 0));
    o.kv_derive = c.kv_derive;
    o.gpu_exp_layers = c.gpu_exp_layers;
    o.host_cap_gib = c.host_cap;
    o.reserve_bytes = (size_t) c.reserve_mib << 20;
    o.reserve_explicit = c.reserve_explicit;
    o.tier = c.tier;
    o.slru = c.slru;
    o.tier_h = c.tier_h;
    o.profile = c.profile;
    o.fast = c.fast;
    o.fast_experts_only = c.fast_experts_only;
    o.fast_dense_fp32 = c.fast_dense_fp32;
    o.graph = c.graph;
    o.batch_prefill = c.batch_prefill;
    o.mtp_path = c.mtp_path;
    o.mtp_q4 = c.mtp_q4;
    o.draft_n = c.draft_n;
    o.draft_pmin = c.draft_pmin;
    o.deterministic = c.deterministic;
    o.mmproj_path = c.mmproj_path;
    o.vision_enabled = c.vision;
    o.vision_budget = c.vision_budget;
    G4Engine* e = slender::models::gemma4::g4_open(c.model, o, err);
    if (!e) return nullptr;
    const int64_t vocab = slender::models::gemma4::g4_vocab(e);
    std::string first_shard = c.model;
    try {
        const auto shards = slender::gguf_split_paths(c.model);
        if (!shards.empty()) first_shard = shards.front();
    } catch (const std::exception&) {}
    bool scanned_tokens = false;
    std::vector<int32_t> eos_ids =
        slender::runtime::read_gguf_eos_ids(first_shard, {"<eos>", "<turn|>"}, vocab, &scanned_tokens);
    if (!scanned_tokens || eos_ids.empty()) {
        // Fallback for Gemma 4 variants / stripped GGUFs without tokenizer.ggml.tokens: <eos>=1, <turn|>=106
        slender::runtime::append_unique_eos(eos_ids, 1, vocab);
        slender::runtime::append_unique_eos(eos_ids, 106, vocab);
    }
    std::vector<std::string> cli_media = c.cli_images;
    if (cli_media.empty() && !c.cli_emb.empty()) cli_media.push_back(c.cli_emb);
    if (slender::runtime::has_flag(req.argc, req.argv, "--serve") &&
        slender::models::gemma4::g4_has_vision_encoder(e)) {
        std::printf("INFO vision=inproc\n");
        std::fflush(stdout);
        slender::models::gemma4::g4_start_vision_stage_async(e);
    }
    return std::make_unique<G4Backend>(e, c.ctx, c.draft_n, c.draft_pmin, std::move(eos_ids), std::move(cli_media));
}

}  // namespace slender::models
