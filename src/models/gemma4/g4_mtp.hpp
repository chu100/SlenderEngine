// src/models/gemma4/g4_mtp.hpp - Standalone Gemma 4 Assistant MTP Drafter (`gemma4-assistant` GGUF).
//
// Mathematical contract verified against BOTH llama.cpp (`src/models/gemma4-assistant.cpp`, `common/speculative.cpp`)
// and basalt (`src/models/gemma4/session.cpp:1014-1067`, `src/models/gemma4/model.cpp:352-390`):
//   1. Input concatenation: `[embed_target(tok_j) * sqrt(E) | h_state]` (`2*E -> DE`, `5632 -> 1024`), where
//      `tok_0 = first_tok`, `h_state_0 = target_tap` (target's post-output_norm hidden at `pos - 1`), and for
//      `j >= 1`, `tok_j = drafted[j - 1]` and `h_state_j = post_projection(xn_{j - 1})`.
//   2. Every draft step `j = 0..n_steps-1` rotates Q at the SAME anchor position `pos` and cross-attends over the
//      target's shared KV caches for keys `[0 .. pos - 1]` (last SWA layer for SWA blocks 0..2, last global `k_eq_v`
//      layer for global block 3), scale = 1.0, writing NO new KV entries.
//   3. Output head uses the drafter's tied `token_embd.weight` (`[DE, V]`) on post-`output_norm` state `xn`, with NO
//      final logit softcap (matching both llama.cpp `gemma4-assistant.cpp` and basalt `draft_chain`), returning greedy
//      tokens and exact softmax confidence `conf[j] = P(tok[j])`.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "g4_common.hpp"
#include "g4_kernels.hpp"
#include "g4_kv.hpp"

namespace slender::models::gemma4 {

struct G4MtpDraftOut {
    int32_t tok[16];
    float   conf[16];
    int     n_draft = 0;
};

enum class G4MtpQ4Mode : int {
    Auto = -1,
    Off = 0,
    All = 1,
    Proj = 2,
    Head = 3,
};

class G4MtpDrafter {
public:
    G4MtpDrafter();
    ~G4MtpDrafter();
    G4MtpDrafter(const G4MtpDrafter&) = delete;
    G4MtpDrafter& operator=(const G4MtpDrafter&) = delete;

    /// Load a `gemma4-assistant` GGUF into VRAM and validate compatibility with target `(target_N, target_vocab)`.
    bool load(const std::string& path, int target_N, int target_vocab, std::string& err,
              G4MtpQ4Mode q4_mode = G4MtpQ4Mode::Auto);

    /// Run `n_steps` (1..8, up to 16) draft steps starting from `first_tok` at `pos` (where target KV holds `[0..pos-1]`),
    /// reading target's `target_embd` (for `E`-wide embedding lookup), `target_tap` (target's post-output_norm hidden
    /// `[E]` at `pos - 1`), target's last SWA layer KV (`kv_swa`), target's last global `k_eq_v` layer KV (`kv_full`)
    /// + its `k_norm_full`, and optional 2-table RoPE tables (`rope_*_lo`/`hi`, falls back to trig if null).
    /// Returns greedy drafted tokens and exact softmax probabilities `conf[j]` synchronously in `out`.
    void draft(int first_tok, int pos, int n_steps,
               const gpu::W& target_embd, const float* target_tap,
               const G4KvLayer& kv_swa, const G4KvLayer& kv_full, const float* k_norm_full,
               const float2* rope_swa_lo, const float2* rope_swa_hi, int rope_swa_pairs,
               const float2* rope_full_lo, const float2* rope_full_hi, int rope_full_pairs,
               float softcap, G4MtpDraftOut& out, void* stream);

    size_t vram_bytes() const;
    size_t q4_saved_bytes() const;
    bool q4_active() const;
    int max_draft() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

/// Host Q4_0 quantizer/dequantizer (GGML block_q4_0: 18 B per 32 weights) and GPU Q4_0 MTP GEMV entry points.
void g4_mtp_quantize_q4_0(const float* src, uint8_t* dst, int n_in, int n_out);
void g4_mtp_dequantize_q4_0(const uint8_t* src, float* dst, int n_in, int n_out);
void g4_mtp_gemv_q4_0(const uint8_t* w0, const uint8_t* w1, size_t row_bytes, const float* x,
                      float* y0, float* y1, int n_in, int n_out, bool pair, bool fuse_geglu, void* stream);

}  // namespace slender::models::gemma4
