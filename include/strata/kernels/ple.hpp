// include/strata/kernels/ple.hpp - P2.S4: the PLE block's GPU half (`build_ple`, qwen4exp.cpp L1206-1293).
//
// One token, sixteen gathered rows of 160 -> a residual-stack update:
//
//     key       = grouped_norm(ple_key   @ emb)          hc_dim, per-stream RMS then a [n_embd,hc] gamma
//     query     = grouped_norm(hidden,   ple_norm_query)
//     value     = ple_value @ emb                        n_embd
//     s[c]      = sum_d(key[c]*query[c]) / sqrt(n_embd)
//     gate[c]   = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))     signed square root, then sigmoid
//     gated[c]  = value * gate[c]                        value broadcast over the hc streams
//     normalized= grouped_norm(gated, ple_norm_conv)     <-- THE CONV INPUT
//     conv      = sum_k kW[k][c] * padded[hist + t - (kern-1-k)*dil][c]
//     out       = hidden + gated + silu(conv)
//
// **`normalized` IS THE CONV INPUT, AND `ref/ngram.py` SAYS OTHERWISE.**  Its `ple_block` docstring calls
// `terms` "the padded gated values", but the source pads `normalized` - the grouped_norm of the gated values,
// not the gated values themselves - and `ple_layer_xcheck.cpp` L107-112 builds it that way from ggml.  The
// reference computes `normalized` and then ignores it, passing `terms` in from the caller, so its own code
// does not contradict its docstring and nothing catches it.  This header takes the HISTORY OF NORMALIZED
// ROWS, which is what the state actually is.
//
// WHERE THE WEIGHTS LIVE, and the two different layouts in play.  `ple_conv1d.weight` has manifest shape
// [4, 10240] with ne0 = 4 fast, so ggml's flat index is `k + 4*c`; `ref/ngram.py`'s `kernel` is a (4, 10240)
// numpy array whose flat index is `k*10240 + c`.  They are transposes, and the source's own view
// (`ggml_view_2d(tWc, 1, hc_dim, nb[1], k*nb[0])`) confirms which is meant.  `ple_key` and `ple_value` are
// [2560, n] with ne0 = 2560 fast, which IS the reference's row-major orientation.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// Opt in to pinned CUDA BF16/F32 MMVF for the PLE value projection only (default false).
/// Configure before session capture; captured graphs retain their selected projection kernels.
void ple_set_native_bf16(bool enabled);
bool ple_native_bf16_enabled();

/// Opt in to pinned CUDA postprojection norms, gate, convolution and residual
/// arithmetic (default false). Set before capture; existing graphs keep their
/// selected kernels. Independent of the key/value projection options.
void ple_set_native_postops(bool enabled);
bool ple_native_postops_enabled();

/// Weights of the single PLE layer (`ple.layers = [1]`).  `blk.1.*` in the pack.
///
///   key_codes / key_scales   `ple_key.weight`   S2, [n_embd, hc_dim], code_bias -1, group 64.
///                            The pack stores `scales_fp16: true`, and every S-form kernel in this project
///                            (including `s2_gemv_q8`) takes scales as F32 - so the LOADER widens them once,
///                            as it already must for the experts.  Recorded because "the manifest says fp16"
///                            and "the kernel wants float" is a silent 2x-read if nobody says which wins.
///   value_bf16               `ple_value.weight` BF16 as raw bits, [n_embd, n_embd]
///   norm_key/query/conv      F32 [hc_dim], NO (1+w) folding - `ref/gdn.py` records the same for `ssm_norm`
///   conv1d_f16               `ple_conv1d.weight` F16, GGML-NATIVE `kW[k + kern*c]`
struct PleWeights {
    const uint8_t* key_codes = nullptr;    // hc_dim * (n_embd/4) bytes
    const float* key_scales = nullptr;     // hc_dim * (n_embd/64) floats
    const uint16_t* value_bf16 = nullptr;  // n_embd * n_embd
    const float* norm_key = nullptr;       // hc_dim
    const float* norm_query = nullptr;     // hc_dim
    const float* norm_conv = nullptr;      // hc_dim
    const uint16_t* conv1d_f16 = nullptr;  // PLE_CONV_KERNEL * hc_dim, flat index k + 4*c

    /// Optional unchanged GGUF Q2_0 [2560,10240] key projection. Nonnull data
    /// requires type 42 and caller-owned native_q8_1_bytes(2560) device scratch,
    /// disjoint from the PLE workspace, inputs, weights and exported outputs.
    /// Use an explicit ordered stream and retain both buffers through graph
    /// execution. Null data preserves the canonical key projection.
    const void* key_native_data = nullptr;
    int key_native_type = -1;
    void* key_native_q8_1 = nullptr;
    /// Plan v0.3 P6: the IQ model files keep `ple_key` in BF16 ([n_embd, hc_dim], `w[o*n_embd+i]`); when set it
    /// replaces both key paths above.
    const uint16_t* key_bf16 = nullptr;
    /// S25 (STRATA_PLE_BATCH=1): the key (hc_dim) and value (n_embd) projections of `emb`, already computed by the
    /// caller for a window's rows at once (the same kernels' multi-row forms); ple_block then copies them instead of
    /// running its own GEMVs
    const float* pre_key = nullptr;
    const float* pre_value = nullptr;
    /// Runtime embedding width (2560 for Flash-Next, 2048 for Qwen4-35B-A3B). Defaults to 2560 for existing callers.
    int n_embd = 2560;
};

/// Everything the block produces, in the order `ple_layer_xcheck`'s oracle writes it.  Any pointer may be
/// null; the caller that only wants the result passes nothing else.  Having the intermediates is what makes
/// the parity test able to say WHICH stage diverged instead of only that the sum did.
/// Every nonnull output region, including result, must be disjoint from the block's entire scratch region.
/// result may alias hidden. The block rejects scratch/output overlap before launching any work.
struct PleOut {
    float* key = nullptr;         // hc_dim
    float* value = nullptr;       // n_embd
    float* gate = nullptr;        // hc
    float* gated = nullptr;       // hc_dim
    float* normalized = nullptr;  // hc_dim
    float* conv = nullptr;        // hc_dim
    float* result = nullptr;      // hc_dim
};

/// One token.  `emb` is the 2560-wide gathered n-gram embedding, `hidden` the hc_dim residual stack, and
/// `hist_rows` the NG_HIST previous NORMALIZED rows, oldest first (the caller owns that cache).
///
/// `hist_rows` IS ROW-FASTEST: `hist_rows[row + NG_HIST*channel]`.  That is not a choice - it is
/// `ggml_reshape_3d(state, d_conv-1, conv_channels, n_seqs)`, so ne0 = the history row varies fastest, and
/// `ple_layer_xcheck.cpp` L79-83 records the transposed reading failing ggml's own assert.
///
/// The block does NOT write back to the history: the caller keeps ownership of its state and this stays a
/// pure function of its inputs, which is what makes the chunked-versus-single-shot property testable.
/// Bytes the caller must hand `ple_block` as its workspace: five `hc_dim` buffers (key, query, norm,
/// gated, conv), one `n_embd` (value) and one `hc` (gate), plus the Q8 activation image and the BF16
/// embedding copy.  **THE WORKSPACE IS THE CALLER'S BECAUSE THIS FUNCTION IS CAPTURED**: it used to
/// `cudaMalloc` three times and `cudaStreamSynchronize` once per call, and inside a graph both are errors -
/// `ple_block: scratch: operation not permitted when stream is capturing`.  Same defect, same fix as
/// `shared_expert`.
uint64_t ple_block_scratch_bytes(int n_embd = 2560);

/// `n_embd`: if > 0 overrides `w.n_embd`; if 0 uses `w.n_embd` (which defaults to 2560).
/// Supports both Flash-Next (n_embd=2560, hc_dim=10240) and Qwen4-35B-A3B (n_embd=2048, hc_dim=8192).
void ple_block(const float* emb, const float* hidden, const float* hist_rows, const PleWeights& w,
               PleOut& out, void* scratch, void* stream, int n_embd = 0);

void ple_block_projected(const float* projected_key, const float* projected_value, const float* hidden,
                         const float* hist_rows, const PleWeights& w, PleOut& out, void* scratch, void* stream,
                         int n_embd = 0);

/// Advance the row-fastest normalized history by one token: hist[r,c] = old_hist[r+1,c], then append
/// normalized[c] at row NG_HIST-1. One thread owns each channel, making the in-place shift well-defined.
/// hist and normalized must be nonnull, disjoint device regions of NG_HIST*(4*n_embd) and (4*n_embd) floats.
/// Async on stream, allocation-free and capture-safe. Throws on null or overlapping regions.
void ple_history_advance(float* hist, const float* normalized, void* stream, int n_embd = 2560);

/// Whether the CUDA path is available.  The host hash and the table read work without it; the block does not.
bool ple_block_available();

/// STRATA_PLE_COMPACT: `rows` raw IQ4_NL PLE rows (PleTable::gather_raw_iq4nl, `(head_dim/32)*18` bytes each) to
/// `head_dim` floats each (160 for Flash-Next, 128 for Qwen4-35B-A3B), on `stream`.
void ple_iq4nl_dequant(const uint8_t* raw, int64_t rows, float* out, void* stream, int head_dim = 160);

// ================================ Async Side-Stream Quantized PLE Prefetch & GPU Dequant (6.16) ================

/// Compact on-wire / device-staging format for PLE (Engram) rows.
enum class PleQuantFormat : uint8_t {
    IQ4_NL = 0,  ///< 18 B per 32-elem block: 72 B/row (head_dim=128) or 90 B/row (head_dim=160)
    Q8_0 = 1,    ///< 34 B per 32-elem block: 136 B/row (head_dim=128) or 170 B/row (head_dim=160)
    BF16 = 2,    ///< 2 B per elem: 256 B/row (head_dim=128) or 320 B/row (head_dim=160)
};

/// Env gate for async compact quantized PLE upload + GPU dequant (default ON; `STRATA_PLE_ASYNC_QUANT=0` opts out).
bool ple_async_quant_enabled();

/// Compact byte width of one `head_dim`-wide PLE row for `fmt` (0 if `head_dim` is invalid for `fmt`).
uint32_t ple_quant_row_bytes(PleQuantFormat fmt, int head_dim);

/// GPU dequantizer for `rows` raw Q8_0 PLE rows (`(head_dim/32)*34` bytes each: 136 B @ 128, 170 B @ 160) -> F32.
void ple_q8_0_dequant(const uint8_t* raw, int64_t rows, float* out, void* stream, int head_dim = 160);

/// GPU dequantizer for `rows` raw Q5_0 PLE rows (`(head_dim/32)*22` bytes each: 88 B @ 128, 110 B @ 160) -> F32.
void ple_q5_0_dequant(const uint8_t* raw, int64_t rows, float* out, void* stream, int head_dim = 128);

/// GPU dequantizer for `rows` raw BF16 PLE rows (`head_dim*2` bytes each) -> F32.
void ple_bf16_dequant(const uint8_t* raw, int64_t rows, float* out, void* stream, int head_dim = 160);

/// Dispatch GPU dequantizer for `fmt` (`IQ4_NL`, `Q8_0`, or `BF16`).
void ple_quant_dequant(PleQuantFormat fmt, const uint8_t* raw, int64_t rows, float* out, void* stream,
                       int head_dim = 160);

/// Fixed-address staging buffers + `cudaEventDisableTiming` event for CUDA-graph-safe async compact PLE upload.
/// Allocated once at setup (never inside graph capture or the token decode loop) so graph replay reads fresh
/// compact quantized bytes from the fixed pinned host / device staging addresses without re-capture.
struct PleQuantStaging {
    uint8_t* host_raw = nullptr;   ///< pinned host staging buffer (`max_rows * row_bytes`)
    uint8_t* dev_raw = nullptr;    ///< fixed-address device staging buffer (`max_rows * row_bytes`)
    void* ready_event = nullptr;   ///< `cudaEvent_t` (`cudaEventDisableTiming`) recorded on aux_stream
    int64_t max_rows = 0;          ///< capacity in head rows (e.g. `max_tokens * PLE_N_HEADS`)
    int head_dim = 0;              ///< 160 (Flash-Next) or 128 (Qwen4-35B-A3B)
    uint32_t row_bytes = 0;        ///< compact bytes per head row (72..320)
    PleQuantFormat format = PleQuantFormat::IQ4_NL;
    bool owns_host = false;
    bool owns_dev = false;
    bool owns_event = false;

    PleQuantStaging() = default;
    ~PleQuantStaging() { reset(); }
    PleQuantStaging(const PleQuantStaging&) = delete;
    PleQuantStaging& operator=(const PleQuantStaging&) = delete;
    PleQuantStaging(PleQuantStaging&& o) noexcept;
    PleQuantStaging& operator=(PleQuantStaging&& o) noexcept;

    /// Allocate fixed-address device staging (+ optional pinned host staging) and ready event outside capture.
    bool init(int64_t max_rows_cap, int head_dim_val, PleQuantFormat fmt, bool alloc_pinned_host = true);
    void reset();
    bool valid() const { return dev_raw != nullptr && max_rows > 0 && row_bytes > 0; }
    size_t capacity_bytes() const { return (size_t) max_rows * (size_t) row_bytes; }
};

/// Async compact quantized PLE upload + GPU-side dequant directly into `dev_emb_out` (PLE post-op input buffer).
///
/// Transfers compact quantized rows (`72 B/row` IQ4_NL@128, `136 B/row` Q8_0@128, `90 B/row` IQ4_NL@160,
/// `170 B/row` Q8_0@160) from `host_raw` -> fixed-address `dev_raw_staging` on `aux_stream` (falling back to
/// `compute_stream` if `aux_stream == nullptr`) and dequantizes on GPU directly into `dev_emb_out` (`rows * head_dim`
/// floats). Zero allocations, zero host sync, CUDA-graph capture & replay safe.
///
/// - If `fork_event != nullptr` and `aux_stream != nullptr && compute_stream != nullptr && aux_stream != compute_stream`:
///   forks `aux_stream` from `compute_stream` before the H2D copy (for in-graph capture).
/// - If `ready_event != nullptr`: records `ready_event` on the upload stream after GPU dequant.
/// - If `join_compute_stream` is true (and `compute_stream != upload_stream` with `ready_event != nullptr`):
///   immediately enqueues `cudaStreamWaitEvent(compute_stream, ready_event, 0)`; leave false to overlap with
///   layer 0 and call `ple_wait_async_ready(compute_stream, ready_event)` right before layer 1's `ple_block`.
/// - Returns false (launches nothing) if `respect_env && !ple_async_quant_enabled()` or arguments are invalid.
bool ple_upload_and_dequant_async(PleQuantFormat fmt, const uint8_t* host_raw, uint8_t* dev_raw_staging,
                                  float* dev_emb_out, int64_t rows, int head_dim, void* aux_stream,
                                  void* compute_stream = nullptr, void* ready_event = nullptr,
                                  void* fork_event = nullptr, bool join_compute_stream = false,
                                  bool respect_env = true);

/// Convenience overload backed by `PleQuantStaging` (uses `staging.host_raw`, `staging.dev_raw`, `staging.ready_event`).
bool ple_upload_and_dequant_async(const PleQuantStaging& staging, int64_t rows, float* dev_emb_out,
                                  void* aux_stream, void* compute_stream = nullptr,
                                  void* fork_event = nullptr, bool join_compute_stream = false,
                                  bool respect_env = true);

/// Enqueue `cudaStreamWaitEvent(compute_stream, ready_event, 0)` before layer 1's `ple_block` consumes `dev_emb_out`.
void ple_wait_async_ready(void* compute_stream, void* ready_event);

}  // namespace strata::kernels
