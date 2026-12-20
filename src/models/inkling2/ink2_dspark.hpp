#pragma once
// MR-7c P7b: DSpark speculative drafter (`mtp.safetensors`) for Inkling-2-Mini.
//
// Architecture (exact match to `config.json` `mtp_config` and `basalt_inkling2_notes.md` §3.1):
//   * Target taps (4): visits 5, 23, 41 inputs and final normed state 48.
//   * `fuse_weight [4, 4]`: FP64 row-wise softmax -> 3 DFlare layer mixes + 1 Markov head context `f`.
//   * 3 DFlare cross-context layers (`local_layer_ids = [0, 2]` window 1024, layer `1` full), NeoX RoPE theta=1e6,
//     non-causal attention over context `[lo, pos0)` + all 8 block rows (`anchor + 7 masks`), SwiGLU MLP (`9216`).
//     Projections quantized to NVFP4 on load (~147 MiB total VRAM), executed with portable `dp4a` (`sm_89` + `sm_120`).
//   * Markov RNN head (`rank = 256`, `markov_w1` in pinned mapped host RAM = 0 MiB VRAM):
//     `v_i = h_{i+1} + hidden_out @ latent_i + hidden_out.bias` -> batched 2-bit `head_proxy` (~116.7 MiB VRAM,
//     scanned ONCE across all `n_drafts` rows) + precomputed 2-bit `fold_proxy = output @ hidden_out.weight` (~13.0 MiB)
//     + FP16 `fold_b = output @ hidden_out.bias` (0.38 MiB) -> top-128 exact Q8_0 target `output.weight` rescore ->
//     zero host syncs across drafts `0..n_drafts-1`. (`SLENDER_INK2_DSPARK_UNBATCHED_HEAD=1` or tight 8 GB VRAM falls
//     back cleanly to the unbatched path with 0 extra MiB; `SLENDER_INK2_DSPARK_KV_CAP` overrides layer-1 KV capacity.)

#include <cstddef>
#include <cstdint>
#include <string>

namespace slender::ink2gpu {

constexpr int kDsLayers = 3;
constexpr int kDsTargets = 4;
constexpr int kDsMixes = 4;
constexpr int kDsBlock = 8;
constexpr int kDsMaxDrafts = 7;
constexpr int kDsRank = 256;
constexpr int kDsRnn = 768;
constexpr int kDsMlp = 9216;
constexpr int kDsWindow = 1024;
constexpr int kDsFrRing = 32;

class DsparkDrafter {
public:
    DsparkDrafter();
    ~DsparkDrafter();
    DsparkDrafter(const DsparkDrafter&) = delete;
    DsparkDrafter& operator=(const DsparkDrafter&) = delete;

    /// Load `mtp.safetensors` and build the 2-bit `head_proxy` from the target's Q8_0 `output.weight`.
    /// `head_q8_dev`: target `output.weight` (Q8_0, `[N_VOCAB_UNPADDED, NE]`).
    /// `emb_dev`, `emb_type`, `emb_row_bytes`: target `token_embd.weight` (device/UVA pointer).
    /// `tok_norm_dev`: target `token_embd_norm.weight` (F32, `[NE]`).
    bool open(const std::string& mtp_path,
              const void* head_q8_dev, int head_type,
              const void* emb_dev, int emb_type, size_t emb_row_bytes,
              const float* tok_norm_dev,
              int max_ctx, void* stream, std::string& err);

    void close();
    void reset(void* stream);

    bool ready() const { return ready_; }
    size_t vram_bytes() const { return vram_bytes_; }
    size_t host_bytes() const { return host_bytes_; }

    /// Commit `n_tokens` target positions `[pos0 .. pos0 + n_tokens - 1]` from target taps `taps[0..3]`
    /// (each `taps[k]` is device F32 `[n_tokens][NE]`, read-only).
    /// Side-stream safe: launches exclusively on `stream` with zero internal syncs, touches zero buffers shared with
    /// target `lm_head`, and writes only to DSpark's own `ck/cv/f_ring` (overwrite-only & rollback-safe up to `kDsBlock`).
    void commit_context(const float* const taps[kDsTargets], int pos0, int n_tokens, void* stream);

    /// Draft `n_drafts` tokens (`1 .. 7`) starting at `pos0` given `anchor_tok` (the target's last accepted token).
    /// Writes `out_ids[0..n_drafts-1]` and `out_conf[0..n_drafts-1]` to host.
    void draft_block(int32_t anchor_tok, int pos0, int n_drafts,
                     int32_t* out_ids_host, float* out_conf_host, void* stream);

private:
    struct Impl;
    Impl* impl_ = nullptr;
    bool ready_ = false;
    size_t vram_bytes_ = 0;
    size_t host_bytes_ = 0;
};

}  // namespace slender::ink2gpu
