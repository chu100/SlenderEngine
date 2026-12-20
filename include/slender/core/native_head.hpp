#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace slender::kernels { struct BitplaneHeadHandle; }

namespace slender::core {

/// Opt-in native output projection. Uploads unchanged GGUF blocks once at startup and owns its
/// activation scratch. The normal canonical head remains available for numerical A/B comparisons.
/// Plan v0.3 P6: any type the native MMVQ takes (Q5_K in the Q2_0 / IQ3_XXS files, IQ4_XS in IQ2_XS).
/// `load` takes the model's shards (slender::gguf_split_paths): the architecture is checked on the first, the
/// tensor is read from the shard that holds it.
class NativeHead {
public:
    NativeHead() = default;
    ~NativeHead();
    NativeHead(const NativeHead&) = delete;
    NativeHead& operator=(const NativeHead&) = delete;

    bool load(const std::vector<std::string>& shards, int64_t n_in, int64_t n_out, std::string& err);
    void unload();
    /// Moves the loaded weights from VRAM to mapped pinned host memory (a card too short for it: every logits row then reads them over PCIe).  False: not loaded, already
    /// on the host, or a repacked layout that stays in VRAM.
    bool to_host(std::string& err);
    bool on_host() const { return host_ != nullptr; }
    bool run(const float* mixed, float* logits, void* stream, std::string& err) const;
    /// Item D2 + Wave E2: 2-stage mathematically 0-ULP exact bit-plane LM head:
    ///   - Q8_0 (type_ == 8): 4+2+2 progressive bit-plane (q80_bitplane_head, N=2048 or N=2560, sm_75+).
    ///   - Q4_K (12), Q5_K (13), Q6_K (14): 4-bit nibble-packed bit-plane (vhead_bitplane, N%256==0, sm_80+).
    /// By default keeps `weights_` intact as standard GGUF blocks so verify.cpp / mtp.cpp / dflash2.cpp continue
    /// working unmodified, allocating the compact bit-plane sidecar only when sufficient VRAM headroom is free.
    bool bitplane_ready() const { return bp_hi_ != nullptr || bp_inplace_ || vhead_bp_ != nullptr; }
    bool bitplane_inplace() const { return bp_inplace_; }
    slender::kernels::BitplaneHeadHandle* vhead_bitplane() const { return vhead_bp_; }
    uint64_t bitplane_vram_bytes() const { return bp_vram_bytes_; }
    /// Zero-extra-VRAM mode: frees any separate hi_plane and repacks `weights_` IN PLACE (34 B/block, 0 extra VRAM).
    /// Call only after raw-Q8_0 gather callers (MtpDrafter::bind / Dflash2Drafter::bind) have finished and when
    /// callers use run_argmax_bitplane*() / run() rather than raw native_mmvq(weights()).
    bool enable_bitplane_inplace(std::string& err);
    /// Pillar S01: pre-configure maximum bit-plane column count (`1..kQ80BpMaxCols`) and pre-planned Stage-0 WHT
    /// bit depth (`-1` auto, `0` off / 0-MiB BP4, `2` compact 2b-only, `3` full 2b+1b) BEFORE expert-cache sizing
    /// and `enable_bitplane_inplace()` so post-cache VRAM matches the ledger exactly.
    void configure_bitplane_plan(int max_cols, int planned_wht_bits) noexcept;
    int bitplane_max_cols() const noexcept { return bp_max_cols_; }
    int planned_wht_bits() const noexcept { return bp_planned_wht_bits_; }
    /// Exact byte estimate for `enable_bitplane_inplace()` scratch + metadata (`out_scratch`) and Stage-0 WHT
    /// (`out_wht`) before allocating ExpertCache. Returns 0 if not eligible for in-place Q8_0 bit-plane.
    uint64_t estimate_inplace_bitplane_bytes(int max_cols, int wht_bits,
                                             uint64_t* out_scratch_meta = nullptr,
                                             uint64_t* out_wht = nullptr) const noexcept;
    /// Fast 2-stage 0-ULP exact greedy argmax over `ncols` (1..8) FP32 hidden rows `mixed` ([ncols, n_in]).
    /// Writes device `out_ids` ([ncols]) and optional exact winning logits `out_logits` ([ncols], may be nullptr).
    bool run_argmax_bitplane(const float* mixed, int ncols, int32_t* out_ids, float* out_logits,
                             void* stream, std::string& err) const;
    /// Same as run_argmax_bitplane, accepting pre-quantized Q8_1 activations `x_q8_1` ([ncols, n_in/32] blocks).
    /// Optional `out_nonfinite` / `nonfinite_stride` forward per-column nonfinite flags cleanly to BOTH Q8_0 WHT
    /// and Q4_K/Q5_K/Q6_K vhead_bitplane paths.
    bool run_argmax_bitplane_q8_1(const void* x_q8_1, int ncols, int32_t* out_ids, float* out_logits,
                                  void* stream, std::string& err,
                                  uint32_t* out_nonfinite = nullptr, int nonfinite_stride = 0) const;
    uint64_t weight_bytes() const { return bytes_; }
    bool loaded() const { return weights_ != nullptr; }
    /// Plan v0.3 P6: the GGUF blocks, for the verify window's multi-column head.
    const void* weights() const { return weights_; }
    int type() const { return type_; }
    /// The device whose memory holds the weights (the one current when `load` ran; -1 before).
    int device() const { return device_; }
    /// Bytes of one vocabulary row.
    size_t row_bytes() const { return n_out_ > 0 ? (size_t) (bytes_ / (uint64_t) n_out_) : 0; }

    /// SLENDER_DF2_ROOM_HEAD / SLENDER_MTP_ROOM_HEAD: the weights lent IN PLACE to a long prompt's buffers.  A prompt's chunk passes never read the
    /// output head (decode, the verify windows and the drafters do, after the prompt), so room_lend() marks the bytes as the prompt's (taking a
    /// one-shot pinned host snapshot when `bp_inplace_` is active; run() refuses meanwhile) and room_reclaim() restores the exact bytes at the same
    /// address (pinned H2D when `bp_inplace_`, else re-reading output.weight from the model file) so all captured graphs stay valid.
    uint8_t* room_base() const;
    bool room_lend(std::string& err);
    bool room_reclaim(std::string& err);
    bool room_lent() const { return room_lent_; }
    double ms_room_reclaim = 0;

private:
    void* weights_ = nullptr;
    void* host_ = nullptr;   // the pinned host buffer weights_ aliases when the head did not fit in VRAM
    void* scratch_ = nullptr;
    void* bp_hi_ = nullptr;        // Item D2: 26 B/block hi_plane (weights_ stays intact GGUF Q8_0)
    void* bp_scratch_ = nullptr;   // Item D2: Stage-1/2 argmax scratch
    void* bp_xq_ = nullptr;        // Item D2 / Wave E2: Q8_1 activation scratch for ncols up to max bit-plane cols
    slender::kernels::BitplaneHeadHandle* vhead_bp_ = nullptr; // Wave E2: 4-bit nibble-packed Q4_K/Q5_K/Q6_K bit-plane head
    uint64_t bp_vram_bytes_ = 0;
    bool bp_inplace_ = false;      // true when weights_ itself is repacked in-place as bit-planes
    int bp_max_cols_ = 0;          // 0 = default kQ80BpMaxCols, else pre-planned max ncols for bp_scratch_ / bp_xq_
    int bp_planned_wht_bits_ = -1; // -1 = auto, 0 = off, 2 = compact 2b-only, 3 = full 2b+1b
    uint64_t bytes_ = 0;
    int n_in_ = 0, n_out_ = 0;
    int type_ = -1;
    int device_ = -1;
    std::vector<std::string> shards_;   ///< load's shards (room_reclaim reads the tensor again)
    bool room_lent_ = false;
    uint64_t room_sum_ = 0;             ///< SLENDER_DF2_ROOM_VERIFY=1: the weights' checksum before the first lend
    uint8_t* room_bp_host_ = nullptr;   ///< one-shot host snapshot of in-place bit-plane weights for room_lend/room_reclaim
    bool room_bp_pinned_ = false;
};

/// Plan v0.3 P6: `token_embd.weight` in its GGUF form (the IQ model files), in mapped pinned host memory: a row
/// is read over PCIe per token, so the table costs no VRAM.  `embed_row`, the verify window and the MTP drafter
/// use it instead of the canonical table when it is set (`set_native_embed`).  `SLENDER_EMBED_VRAM=1` places the
/// same bytes in VRAM instead (slow PCIe links); the gathers read `dev_` either way.
class NativeEmbed {
public:
    NativeEmbed() = default;
    ~NativeEmbed();
    NativeEmbed(const NativeEmbed&) = delete;
    NativeEmbed& operator=(const NativeEmbed&) = delete;
    bool load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, std::string& err);
    /// Rows for device token ids.
    void gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const;
    /// One row for a host token id.
    void gather_one(int64_t token, float* out, void* stream) const;
    uint64_t bytes() const { return bytes_; }
    int type() const { return type_; }
    /// The table was placed in VRAM (SLENDER_EMBED_VRAM=1, or the pinned / alias fallbacks) rather than mapped.
    bool in_vram() const { return dev_ != nullptr && host_ == nullptr; }

private:
    void* host_ = nullptr;
    const void* dev_ = nullptr;
    uint64_t bytes_ = 0;
    size_t row_ = 0;
    int64_t n_embd_ = 0, n_vocab_ = 0;
    int type_ = -1;
};
void set_native_embed(const NativeEmbed* e);
const NativeEmbed* native_embed();

}  // namespace slender::core
