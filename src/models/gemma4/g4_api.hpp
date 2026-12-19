// src/models/gemma4/g4_api.hpp - the Gemma 4 26B-A4B engine handle, for the runtime backend, the tool wrappers and the
// parity harness (MM2b-3, G1a).  Everything is a plain C++ function on an opaque handle so a test binary can drive the
// forward without the serve loop, and so the arithmetic stays in one place.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "g4_common.hpp"
#include "g4_kv.hpp"

namespace slender::models::gemma4 {

/// What a run may choose.  The defaults are the exact lane: fp32 activations and cache, the reference's attention kernel,
/// g4ref's placement rule.  Each deviation is a named switch a gate can compare, never a silent change.
struct G4Opts {
    int ctx = 4096;                   // positions the cache is sized for
    KvType kv = KvType::F32;          // cache element type: F32 (exact lane), F16, Fp8 (unit scale, normed k/v)
    int attn = 3;                     // 0 exact (g4ref's kernel), 1 split, 2 mma, 3 Split-K FlashDecoding (M3 default)
    bool kv_derive = true;            // the k_eq_v layers: K derived per read from the one stored cell (no key cache)
    double host_cap_gib = 0.0;        // <= 0: auto (avail-aware up to 12 GiB, relaxable up to 14 GiB on <=36 GiB RAM; up to 24 GiB on >36 GiB)
    int gpu_exp_layers = -1;          // < 0: place by free VRAM; >= 0: the first N layers' experts on the card
    size_t reserve_bytes = (size_t) 1024 << 20;   // VRAM that must stay free (auto-tuned after DXGI clamp unless explicit)
    bool reserve_explicit = false;                // true when caller explicitly passed --reserve-mib
    // ---- G1b-2: the fast lane, the per-expert tier and the router
    bool tier = true;                 // per-expert hot/cold placement (h from both budgets) instead of whole layers
    bool slru = true;                 // M4: dynamic SLRU recency tail cache (~10% of arena)
    int tier_h = -1;                  // -1: size h from the budgets; > 0: the plan's h (the budgets still gate it)
    std::string profile;              // a G4P1 / basalt profile; empty = auto-probe default; "none" = built-in layer order
    // `fast` / `fast_experts_only` are TWO LANES and the difference is measured, not stylistic:
    //
    //   fast_experts_only  dp4a for the routed experts, the exact GEMV for the dense set and the head.  On the p1 gate this
    //                      is BIT-IDENTICAL to the exact lane (KL 0.000, max 0, top-1 1.000 over 24 rows): the experts are
    //                      the one place where dp4a's 1e-4 block rounding does not move the answer, because their output is
    //                      a weighted sum of 8 and the weights renormalise.
    //   fast               dp4a for the dense set and the 262,144-row head too.  Measured KL 2.37, max 15.98, top-1 0.750
    //                      against the exact lane - the head's single-row GEMV has no 8-term sum to average the error out.
    //                      It is 1.6x faster than the experts-only lane and it FAILS Q-STD, so it stays opt-in.
    bool fast = false;                // the whole lane (dense + head dp4a too): FAILS Q-STD, opt-in only
    bool fast_experts_only = true;    // dp4a experts, exact dense GEMV and head (G1b-2 baseline when fast_dense_fp32=false)
    bool fast_dense_fp32 = true;      // coalesced warp-per-row FP32-activation GEMV for dense, router, head (M1 default)
    bool graph = true;                // M2: capture full decode step into bucketed CUDA Graphs
    bool batch_prefill = true;        // M5: chunked batched prefill (Tensor-Core FA2 + cuBLAS/q8tc + MMQ)
    bool capture_layers = false;      // allocate per-layer residual capture buffer (only needed for g4_copy_layer_states)
    bool dev_router = false;          // the router's top-k on the device (opt-in: a 1-ulp exp gap vs the host's libm)
    bool fast_attn = false;           // lane 1's split attention (row-invariant; a different summation tree)
    int threads = 256;                // the paged attention's block width
    size_t bench_staging_bytes = (size_t) 32 << 20;   // the scratch a chunked prefill stages into (never the arena's tail)
    // ---- M6: Gemma 4 Assistant MTP drafter + lossless multi-token speculative decode
    std::string mtp_path;             // --mtp <path>: gemma4-assistant GGUF drafter (empty = disabled)
    std::string mtp_q4;               // --mtp-q4 <all|proj|head|off>: empty = auto-ON on <=16 GiB GPUs (SLENDER_G4_MTP_Q4=0 opts out)
    int draft_n = 4;                  // --draft-n <K>: draft length per round, clamped to 1..7
    float draft_pmin = 0.25f;         // --draft-pmin <p>: confidence early-exit threshold
    bool deterministic = false;       // --deterministic: disables async overlapped SLRU fetches (ADAPT_FETCH) for bit-exact repeatability
    // ---- V1: Adaptive On-Demand 0-MiB-at-rest Vision Encoder (mmproj-F16.gguf)
    std::string mmproj_path;          // --mmproj <path> (or auto-discovered mmproj-F16.gguf when --vision)
    bool vision_enabled = false;      // --vision / --mmproj / --image / --emb: enables PictureHooks & vision prefill
    int vision_budget = 280;          // --vision-budget <cells>: Gemma 4 soft-token budget per image (default 280)
};

struct G4Engine;

/// Opens and places the model.  nullptr on failure, with `err` filled.
G4Engine* g4_open(const std::string& path, const G4Opts& o, std::string& err);
void g4_close(G4Engine* e);
int g4_vocab(const G4Engine* e);
int g4_n_layers(const G4Engine* e);
int64_t g4_position(const G4Engine* e);
void g4_reset(G4Engine* e);

/// One position: the token's embedding through all layers; the logits are ready when this returns.
void g4_step(G4Engine* e, int tok);
/// Batched chunked prefill of `n` prompt tokens; leaves logits & argmax ready for the final token `toks[n - 1]`.
/// Falls back transparently to single-token `g4_step` when `n <= 4` or `!batch_prefill` or `--exact` or `--dump-layers`/`--dump-picks`.
void g4_prefill(G4Engine* e, const int32_t* toks, int n);
/// True when a Gemma 4 Assistant MTP drafter is loaded and active.
bool g4_has_mtp(const G4Engine* e);
/// M6: Lossless speculative decode step starting from `cur_tok` at current `pos`.
/// Drafts up to `draft_n` tokens with the MTP drafter, verifies in one batched multi-token forward pass,
/// writes `n_emit` (`1 <= n_emit <= max_out`) lossless greedy tokens into `out_toks[0..n_emit-1]`,
/// advances `pos` by `n_emit`, and returns `n_emit`.  Falls back transparently to single-token `g4_step`
/// when no MTP drafter is loaded or speculative decode is not eligible.
int g4_spec_step(G4Engine* e, int cur_tok, int32_t* out_toks, int max_out);
/// M6: Sampled (or greedy when `sample_row == nullptr`) speculative decode step.
/// Calls `on_drafts(draft_toks, n_draft)` BEFORE invoking `sample_row(row)` so callers with history penalties can
/// include accepted prefix drafts for row `r`.  Writes `out_toks[0..n_emit-1]` (`n_emit = n_acc + 1`), sets
/// `*out_n_drafted = K_use` when non-null, commits `n_emit` positions, and returns `n_emit`.
int g4_spec_step_sampled(G4Engine* e, int cur_tok, int32_t* out_toks, int max_out, int* out_n_drafted,
                         const std::function<void(const int32_t*, int)>& on_drafts,
                         const std::function<int(int)>* sample_row,
                         const std::atomic<bool>* cancel);
/// Fast GPU top-K logits extraction for `Session::topk`: returns `k` highest `(token_id, logit)` pairs (highest
/// logit first, lowest id on ties) for `row`, plus raw logits of `ids[0..n_ids-1]` into `vals`.
bool g4_topk(const G4Engine* e, int row, int k, std::vector<std::pair<int, float>>& cands,
             const int32_t* ids, int n_ids, std::vector<float>& vals);
/// M6: Speculative decode counters (false when no MTP drafter is loaded or 0 rounds have run).
bool g4_spec_stats(const G4Engine* e, long long* rounds, long long* drafted, long long* accepted,
                   double* accept_rate, double* avg_len);

/// V1: Vision image reference returned by `g4_load_images` (matches `slender::runtime::PictureRef`).
struct G4ImageRef {
    int64_t cell = 0;
    int64_t n = 0;
    uint64_t hash = 0;
};

/// True when vision input (`PictureHooks` / `.sve` / raw images) is enabled on this engine.
bool g4_has_vision(const G4Engine* e);
/// True when an in-process `mmproj` CUDA vision encoder is staged or prepared for lazy staging (0 MiB VRAM at rest).
bool g4_has_vision_encoder(const G4Engine* e);
/// Starts background staging of a lazily prepared mmproj vision encoder (no-op if already staged or absent).
void g4_start_vision_stage_async(G4Engine* e);
/// Token ID of `<|image|>` placeholder runs (default 258880 for Gemma 4).
int32_t g4_image_token_id(const G4Engine* e);
/// Plan a raw image file's Gemma 4 soft-token cell count & target canvas without touching the GPU.
bool g4_plan_image_file(const G4Engine* e, const std::string& path, int& out_cells, int& out_w, int& out_h,
                        std::string& err);
/// Load & stage images (`.sve` SVE1 embeddings file or raw PNG/JPG/BMP/GIF file(s)) over `<|image|>` runs in `ids`.
/// For raw images, transiently borrows VRAM strictly inside `free_b - safety_floor` (0 expert evictions), encodes
/// directly to a small GPU embedding buffer, and immediately releases 100% of encoder VRAM before returning.
bool g4_load_images(G4Engine* e, const std::vector<std::string>& paths, const std::vector<int32_t>& ids,
                    const std::vector<uint64_t>& keys, std::vector<G4ImageRef>& out_refs, std::string& err);
/// Release any staged transient GPU image embeddings.
void g4_clear_images(G4Engine* e);
/// V1: Vision encoder telemetry (false when 0 images have been encoded).
bool g4_vision_stats(const G4Engine* e, long long* images_encoded, double* total_encode_ms,
                     double* last_encode_ms, double* last_peak_mib, std::string* last_mode);
/// Debug/gate only: append one (layer, expert) two-byte record an expert pick to `path`, so a routing profile can be
/// fitted from a real run.  Called before the first step; an empty path is a no-op.
void g4_set_picks_file(G4Engine* e, const char* path);
int g4_argmax(const G4Engine* e);
bool g4_copy_logits(const G4Engine* e, float* dst, int64_t n);
bool g4_copy_logits_row(const G4Engine* e, int row, float* dst, int64_t n);
const float* g4_logits(const G4Engine* e);

/// cudaMemGetInfo and the pinned host bytes the experts hold (the 12 GB card's two safety numbers).
void g4_memory(const G4Engine* e, size_t* free_bytes, size_t* total_bytes, double* pinned_gib);

/// The tier's measured numbers: the share of the step's expert picks that hit a VRAM slot (`rho`), the pick and cold
/// counts, and the bytes the cold lane DMAd.  false when no tier is open.
bool g4_tier_stats(const G4Engine* e, double* rho, long long* picks, long long* cold, double* wire_gib);
/// Tier 2: CPU cold-expert doorbell stats (false when CPU MoE pool is not active).
bool g4_cpu_stats(const G4Engine* e, long long* rings, long long* unique_exp, long long* picks,
                  double* cpu_ms, int* workers);
/// Tier 2: 4+2+2 FP32 bit-plane LM head Stage-2 survival diagnostics (false when BP head is not active).
bool g4_bp_head_stats(const G4Engine* e, unsigned long long* scored, unsigned long long* survivors);
/// The open's tier line (`h`, resident/cold, both footprints); "" without a tier.
const char* g4_tier_line(const G4Engine* e);

/// Debug/gate only: copy the last step's residual stream (`n_layers * n_embd` floats, one layer after another) to the
/// host.  This is g4ref's `--dump-layers` shape, so a divergence can be located layer by layer instead of at the logits.
bool g4_copy_layer_states(const G4Engine* e, float* dst);
int g4_n_embd(const G4Engine* e);

}  // namespace slender::models::gemma4
