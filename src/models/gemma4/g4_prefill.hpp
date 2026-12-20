// src/models/gemma4/g4_prefill.hpp - Queue 10 Milestone 5 (M5):
// Standalone Chunked Batched Prefill Engine for Gemma 4 26B-A4B.
//
// Combines:
//   - Dynamic VRAM-aware chunk sizing (chunk_T <= 512, <= window, respecting reserve_bytes)
//   - Dense projections via slender::prefill::Gemm (zero-dequant Q8_0 INT8 Tensor Cores via q8tc + cuBLAS FP16 TC
//     + exact FP32 cublasSgemm for F32 router gate_inp)
//   - Tensor-Core FlashAttention-2 prefill via g4_prefill_attn.hpp (SWA hd=256 + Global k_eq_v hd=512)
//   - Batched MoE via slender::prefill::mmq (grouped Q4_K / Q5_1 / Q8_0 INT8 TC) with automatic FP16 TC fallback,
//     resident-first expert ordering, and double-buffered ping-pong cold-expert PCIe DMA over G4Tier::stage_
//   - Single transient VRAM arena released at end of run() so decode keeps 100% of reserve_bytes free.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include <cuda_runtime_api.h>

#include "g4_common.hpp"
#include "g4_kernels.hpp"
#include "g4_kv.hpp"
#include "g4_tier.hpp"

namespace slender::prefill {
class Gemm;
namespace mmq {
class Context;
}  // namespace mmq
}  // namespace slender::prefill

namespace slender::models::gemma4 {

/// Read-only view of Gemma 4 model weights and geometry needed by the batched prefill engine.
struct G4PrefillModelView {
    int n_layers = 0;
    int N = 0;
    int n_head = 0;
    int n_expert = 0;
    int top_k = 0;
    int n_ff = 0;
    int n_ff_exp = 0;
    int n_vocab = 0;
    int window = 0;
    int hd_full = 0;
    int hd_swa = 0;
    float eps = kRmsEps;
    float softcap = 0.0f;
    const int* n_kv = nullptr;
    const uint8_t* swa = nullptr;
    const gpu::W* wq = nullptr;
    const gpu::W* wk = nullptr;
    const gpu::W* wv = nullptr;
    const gpu::W* wo = nullptr;
    const gpu::W* ffn_gate = nullptr;
    const gpu::W* ffn_up = nullptr;
    const gpu::W* ffn_down = nullptr;
    const gpu::W* gate_inp = nullptr;
    const float* const* attn_norm = nullptr;
    const float* const* post_attn_norm = nullptr;
    const float* const* q_norm = nullptr;
    const float* const* k_norm = nullptr;
    const float* const* ffn_norm = nullptr;
    const float* const* post_ffw_norm = nullptr;
    const float* const* post_ffw_norm_1 = nullptr;
    const float* const* post_ffw_norm_2 = nullptr;
    const float* const* pre_ffw_norm_2 = nullptr;
    const float* const* gate_inp_scale = nullptr;
    const float* const* down_scale = nullptr;
    const float* const* out_scale = nullptr;
    const float* out_norm = nullptr;
    gpu::W embd{};
    gpu::W head{};
    const int* gu_type = nullptr;
    const int* d_type = nullptr;
    const size_t* exp_bytes = nullptr;
    const G4Tier* tier = nullptr;          // resident dev ptrs + cold pinned host ptrs + 16-slab staging
    const gpu::W* gate_up = nullptr;       // fallback when tier == nullptr
    const gpu::W* down = nullptr;          // fallback when tier == nullptr
};

/// One contiguous `<|image|>` embedding span to overlay unscaled onto `d_x` during prefill and attend bidirectionally
/// on Gemma 4's 25 SWA window layers.
struct G4PrefillImageSpan {
    int pos = 0;                 ///< absolute prompt position of first `<|image|>` token
    int n_rows = 0;              ///< number of image cells/rows
    const float* d_embd = nullptr;   ///< device pointer `[n_rows][N]` FP32 unscaled vision embeddings
};

/// Transient chunked prefill engine and scratch manager.
///
/// Allocates a single bounded transient VRAM arena sized dynamically against free VRAM and `reserve_bytes`,
/// processes `toks[0..n_tok-1]` starting at KV position `pos0` in chunks of `chunk_T <= 512`, writes the final
/// token's post-layer-29 residual (`[N]` FP32) to `out_x_last`, and releases transient VRAM on exit so decode
/// keeps its full VRAM reserve.
class G4PrefillWorkspace {
public:
    G4PrefillWorkspace() = default;
    ~G4PrefillWorkspace();
    G4PrefillWorkspace(const G4PrefillWorkspace&) = delete;
    G4PrefillWorkspace& operator=(const G4PrefillWorkspace&) = delete;

    /// Pre-initialize persistent cuBLAS handles before G4Tier sizes its VRAM arena, so cuBLAS's ~130 MiB
    /// library context is already accounted for in the VRAM reserve and the first prefill has zero cold-start penalty.
    bool warm_handles(void* compute_stream, void* copy_stream, std::string& err);

    /// Underlying cuBLAS handle (opaque `cublasHandle_t`) owned by `gemm_` after `warm_handles()`, or nullptr.
    void* cublas_handle() const;

    bool run(const G4PrefillModelView& mv, const G4KvLayer* kv,
             const float2* rope_swa_lo, const float2* rope_swa_hi, int rope_swa_pairs,
             const float2* rope_full_lo, const float2* rope_full_hi, int rope_full_pairs,
             const int32_t* toks, int n_tok, int pos0,
             float* out_x_last, size_t reserve_bytes,
             void* compute_stream, void* copy_stream, std::string& err,
             const G4PrefillImageSpan* image_spans = nullptr, int n_image_spans = 0,
             void* borrowed_arena = nullptr, size_t borrowed_bytes = 0);

    /// Synchronizes any active prefill streams and frees all transient VRAM buffers.
    void release();

private:
    // Lightweight reusable handles (detached from transient workspace on release()).
    slender::prefill::Gemm* gemm_ = nullptr;
    void* gemm_stream_ = nullptr;
    slender::prefill::mmq::Context* mmq_ctx_ = nullptr;

    // Optional owned copy stream (created lazily only if caller passes copy_stream == nullptr).
    void* own_copy_stream_ = nullptr;

    // Synchronization events for double-buffered cold-expert ping-pong staging + counts D2H.
    void* ev_dma_done_[2] = {nullptr, nullptr};
    void* ev_stage_free_[2] = {nullptr, nullptr};
    void* ev_counts_ready_ = nullptr;

    // Small pinned host staging buffers (<= 16 KiB total) for async token/bounds upload and counts readback.
    int32_t* h_toks_ = nullptr;
    int32_t* h_counts_ = nullptr;
    int32_t* h_bounds_ = nullptr;
    size_t h_toks_cap_ = 0;
    size_t h_bounds_cap_ = 0;

    // Single transient VRAM arena freed in release() (or detached without freeing when borrowed from G4Tier::slru_arena_).
    uint8_t* arena_ = nullptr;
    size_t arena_bytes_ = 0;
    bool arena_borrowed_ = false;
    void* last_compute_stream_ = nullptr;
    void* last_copy_stream_ = nullptr;

    bool ensure_handles(void* compute_stream, void* copy_stream,
                        uint16_t* dequant_scratch, int64_t dequant_elems,
                        void* cublas_ws, size_t ws_bytes,
                        bool need_mmq, std::string& err);
    bool ensure_host_buffers(size_t tok_cap, size_t bounds_cap, std::string& err);
};

}  // namespace slender::models::gemma4
