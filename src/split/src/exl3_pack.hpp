// src/split/src/exl3_pack.hpp - Native v8 EXL3 pack loader, 0-ULP H_128-aligned TP2/TP4/EP2/EP4
// slicer, and slender_kernels decode/prefill adapter for slender-split.
//
// Mathematical basis (0-ULP exact EXL3 TP sharding):
//   EXL3 encodes W = diag(suh) @ H_128 @ W_hat @ H_128 @ diag(svh) with block-diagonal H_128.
//   When FF is a multiple of 128 (Qwen4-35B-A3B: FF = 512 = 4 * 128), any 128-aligned FF slice
//   [ff0, ff1) (TP2: 2 x 256, TP4: 4 x 128) slices gate/up output tiles + svh[ff0..ff1) and down
//   input tiles + suh[ff0..ff1) verbatim into a standard 64B-header Exl3ExpertHeader blob of width
//   n_ff = ff1 - ff0, with ZERO re-quantization and ZERO cross-shard Hadamard coupling.
//   In EP mode (SLENDER_SPLIT_EXL3_EP=1), each card c holds whole unsplit experts (e % NCARD == c)
//   verbatim from experts.bin.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "kernels.hpp"
#include "model.hpp"

#include "fnx_ns.hpp"
namespace FNX_NS {

/// Returns true if `pack_dir/native_experts.txt` exists and declares EXL3 expert types.
bool exl3_pack_dir_is_exl3(const std::string& pack_dir);

/// Total byte size of `pack_dir/experts.bin` (0 if missing or unreadable).
uint64_t exl3_pack_experts_file_bytes(const std::string& pack_dir);

/// 0-ULP Hadamard-128 aligned EXL3 expert blob slicer.
/// Slices an unsplit EXL3 expert blob (n_embd, n_ff) into a valid self-contained 64B-header
/// EXL3 blob for intermediate slice [ff0, ff1) (requires ff0 % 128 == 0, (ff1 - ff0) % 128 == 0).
/// When ff0 == 0 && ff1 == n_ff, performs a verbatim copy.
bool slice_exl3_blob(const uint8_t* src, size_t src_len,
                     int ff0, int ff1,
                     uint8_t* dst, size_t dst_cap,
                     std::string* err = nullptr);

struct Exl3SplitPack {
    struct CardData {
        int dev = 0;
        int ff0 = 0;
        int ff1 = 0;
        int n_ff = 0;

        // Resident VRAM arena holding all owned expert blobs for all NL layers on this card.
        void* d_arena = nullptr;
        size_t arena_bytes = 0;

        // Device pointer table [NL * NEXP]: device blob pointer (0 if not owned in EP mode).
        uint64_t* d_ptrs = nullptr;
        // Host mirror of device blob pointers [NL * NEXP] for zero-sync Exl3PrefillBatch creation.
        std::vector<const uint8_t*> h_ptrs;

        // Per-card decode adapter scratch (~1-2 MiB/card, 100% CUDA Graph capture safe).
        unsigned long long* d_grp_ptr = nullptr;
        int32_t* d_grp_start = nullptr;
        int32_t* d_n_groups = nullptr;
        int32_t* d_ent_dst = nullptr;
        int32_t* d_ent_tok = nullptr;
        void* d_dec_scratch = nullptr;
        size_t dec_scratch_bytes = 0;

        // Per-card prefill adapter scratch (allocated via alloc_prefill before KV pool sizing).
        int pf_sub_c = 0;
        void* d_pf_grp = nullptr;
        int32_t* d_pf_slot = nullptr;
        int32_t* d_pf_src = nullptr;
        float* d_pf_dm = nullptr;
        uint16_t* d_pf_h16_ep = nullptr;
        size_t pf_bytes = 0;
    };

    std::string pack_dir;
    bool ep_mode = false;
    int bpw_g_u[NL] = {};
    int bpw_u_u[NL] = {};
    int bpw_d_u[NL] = {};
    CardData cards[NCARD];

    Exl3SplitPack() = default;
    ~Exl3SplitPack();
    Exl3SplitPack(const Exl3SplitPack&) = delete;
    Exl3SplitPack& operator=(const Exl3SplitPack&) = delete;

    /// Load v8 (or v1/v6/v7) EXL3 pack from `pack_dir`, slice onto `model_cards` devices, and upload
    /// 100% of routed experts into VRAM. Throws std::runtime_error on any format/IO/CUDA error.
    static std::unique_ptr<Exl3SplitPack> load(const std::string& pack_dir,
                                               const std::vector<CardW>& model_cards,
                                               bool ep_mode);

    /// Allocate per-card prefill scratch buffers sized for chunk width `pf_c`.
    void alloc_prefill(int c, int pf_c);

    /// Decode/verify routed MoE forward pass for layer `layer` on card `c` (T in 1..MAXT).
    /// Reads FP32 `x_f32` [T, N] and `jobs_gu`/`njobs` from router_route, writes FP32 `part_f32` [T*TOPK, N].
    /// Zero host sync; 100% CUDA Graph capture safe.
    void run_decode(int c, int layer, int T,
                    const Job* jobs_gu, const int* njobs,
                    const float* x_f32, float* part_f32,
                    void* stream) const;

    /// Prefill routed MoE forward pass for layer `layer` on card `c` (C tokens, P = C * TOPK pairs).
    /// Reads FP16 `x_f16` [C, N] and router picks `topi` [C * TOPK], writes FP32 `part_f32` [C * TOPK, N].
    void run_prefill(int c, int layer, int C,
                     const uint16_t* x_f16, const int32_t* topi,
                     uint16_t* h16_buf, size_t h16_bytes,
                     float* gu_buf, size_t gu_bytes,
                     float* part_f32, void* stream) const;

    /// Total VRAM bytes currently allocated on card `c` for weights + decode scratch.
    size_t card_bytes(int c) const;

    /// Human-readable one-line summary for startup logging.
    std::string summary() const;
};

}  // namespace FNX_NS
