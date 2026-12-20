#pragma once
// Queue 2 Wave 2A-3: DSpark speculative drafter (`MiniCPM5-15B-A2.5B-DSpark.gguf`) for MiniCPM5-15B-A2.5B.
//
// Exact match to `openbmb/MiniCPM5-15B-A2.5B-DSpark` and `llama.cpp/src/models/{dflash,dspark}.cpp`:
//   * 5 target taps (`dflash.target_layers = [2, 8, 14, 20, 26]` -> 0-based target layer outputs `[1, 7, 13, 19, 25]`)
//     concatenated `[n_toks, 10240]` -> NVFP4 `fc` (`10240 -> 2048`) -> `enc.output_norm`.
//   * 5 DFlash full-attention layers (`NE=2048, NH=32, NKVH=2, HD=128, NFF=8192, eps=1e-6`, per-head `q_norm`/`k_norm`,
//     NeoX RoPE `theta=5e6`, non-causal split-K full attention over context `[lo, pos0)` + block rows, SwiGLU MLP).
//     Projections quantized on load to NVFP4 (~212 MiB VRAM), executed with portable `dp4a` (`sm_89` + `sm_120`).
//   * `block_size = 7`, `sample_from_anchor = true`, `mask_token_id = 5` (`<|fim_prefix|>`):
//     draft block has `n_block = n_drafts` (`1..7`) rows `[anchor, mask, ..., mask]` (`M = 8` verify = anchor + 7 drafts),
//     predicting draft `i` (`0..n_drafts-1`) from row `i` (or `i + 1` if `sample_from_anchor == false`).
//   * Vocab-space Markov & Confidence head (`rank = 256`, `vocab = 130560`):
//     - `markov_w1` BF16 in pinned mapped host RAM (`0 MiB` VRAM, `63.75 MiB` host)
//     - `markov_w2` NVFP4 in VRAM (`17.9 MiB`)
//     - `conf_proj` (`2304 -> 1`) + `conf_proj.bias`: `conf_i = sigmoid(conf_proj @ [h_i; markov_w1[prev]] + b)`
//     - Batched 2-bit `head_proxy` (`67.7 MiB` VRAM, scanned ONCE for all `n_drafts` rows) + fused NVFP4 `markov_w2`
//       top-128 screen + exact `Q8_0` target `output.weight` + exact `markov_w2` rescore.
//   * Per-`n_drafts` (`1..7`) CUDA Graph capture with device-resident `d_pos0` & `d_anchor_tok` and a single 64-byte D2H readback.

#include <cstddef>
#include <cstdint>
#include <string>

namespace slender::mcpm5gpu {

class Mcpm5Dspark {
public:
    static constexpr int kNumTaps = 5;
    static constexpr int kMaxDrafts = 7;

    Mcpm5Dspark();
    ~Mcpm5Dspark();
    Mcpm5Dspark(const Mcpm5Dspark&) = delete;
    Mcpm5Dspark& operator=(const Mcpm5Dspark&) = delete;

    /// Load `MiniCPM5-15B-A2.5B-DSpark.gguf` and build the 2-bit `head_proxy` from the target's `output.weight`
    /// (supports Q8_0 fast path and all other 25 GGML quant types).
    bool open(const std::string& gguf_path, const void* target_output, int vocab, int max_ctx, std::string& err,
              uint32_t target_output_type = 8, size_t target_output_row_bytes = 0);
    void close();

    bool ready() const { return ready_; }
    const int* tap_layers() const { return tap_layers_; }  // 5 0-based target layer indices [1, 7, 13, 19, 25]
    int mask_token_id() const { return mask_token_id_; }   // 5
    int block_size() const { return block_size_; }         // 7
    bool sample_from_anchor() const { return sample_from_anchor_; }
    size_t vram_bytes() const { return vram_bytes_; }
    size_t host_bytes() const { return host_bytes_; }

    void reset();

    /// Commit `n_toks` target positions `[pos0 .. pos0 + n_toks - 1]` from target taps `taps[0..4]`
    /// (each `taps[k]` is device F32 `[n_toks][2048]`). Overwrite-only ring: safe across rollbacks.
    void commit_context(const float* const taps[5], int n_toks, int pos0, void* stream);

    /// Draft `n_drafts` (`1..7`) tokens starting at `pos0` given `anchor_tok`.
    /// `target_tok_embd`: `[vocab, 2048]` in `target_embd_type` (device or mapped pinned host UVA pointer).
    /// `target_output`: `[vocab, 2048]` in `target_output_type` (device pointer).
    /// Writes `h_drafts_out[0..n_drafts-1]` and optional `h_confs_out[0..n_drafts-1]` to host.
    void draft_block(int32_t anchor_tok, int pos0, int n_drafts,
                     const void* target_tok_embd, const void* target_output,
                     int32_t* h_drafts_out, float* h_confs_out, void* stream,
                     uint32_t target_embd_type = 8, size_t target_embd_row_bytes = 0,
                     uint32_t target_output_type = 8, size_t target_output_row_bytes = 0);

private:
    struct Impl;
    Impl* impl_ = nullptr;
    bool ready_ = false;
    int tap_layers_[kNumTaps] = {1, 7, 13, 19, 25};
    int mask_token_id_ = 5;
    int block_size_ = kMaxDrafts;
    bool sample_from_anchor_ = true;
    size_t vram_bytes_ = 0;
    size_t host_bytes_ = 0;
};

}  // namespace slender::mcpm5gpu
