// include/slender/prefill/gemm.hpp - plan v0.3 P5: the batched projections of prompt processing.
//
// Every projection of a chunk of T tokens is Y[T, N] = X[T, K] . W[N, K]^T with W row-major (the GGUF / pack layout)
// and FP32 outputs.  Weights are BF16 on the device - either already (the pack's BF16 tensors) or dequantized from
// their native GGUF blocks into a reusable scratch (`dequant_bf16`) right before the product - and activations are
// rounded to BF16, which is also what llama.cpp's batched CUDA path does.  Tensor-core GEMM through cuBLAS.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace slender::prefill {

/// SLENDER_F16_RANGE: count what the gfx103x FP16 route converts on this device - the BF16 weights to FP16 (slot 0)
/// and the FP16 GEMM outputs widened to FP32 (slot 1): the largest |value| and how many were beyond 65504 or not
/// finite.  gemm_f16_range_read returns them (and resets when asked); false where the route does not exist (CUDA).
void gemm_set_f16_range(bool on);
bool gemm_f16_range_read(float max_abs[2], unsigned long long over[2], bool reset);


/// One segment for `Gemm::native_multi`: `(ggml_type, W_blocks, Y, N, ldy)` sharing the same `X[T, K]`.
struct NativeMultiSeg {
    int ggml_type = 0;
    const void* W_blocks = nullptr;
    float* Y = nullptr;
    int64_t N = 0;
    int64_t ldy = 0;
};

/// One segment for `Gemm::bf16_multi`: `(W, Y, N, ldy)` sharing the same BF16 `X[T, K]`.
struct BF16MultiSeg {
    const uint16_t* W = nullptr;
    float* Y = nullptr;
    int64_t N = 0;
    int64_t ldy = 0;
};


class Gemm {
public:
    Gemm() = default;
    ~Gemm();
    Gemm(const Gemm&) = delete;
    Gemm& operator=(const Gemm&) = delete;

    /// `scratch_elems`: BF16 elements of the dequantization scratch (the largest weight dequantized at once).
    bool init(void* stream, int64_t scratch_elems, std::string& err);
    /// The same with caller-owned device buffers (the prompt path borrowing expert-cache slots).
    bool init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                       std::string& err);

    /// Pre-warm cuBLAS library / context initialization on `device` without allocating workspace VRAM.
    static bool warm_cublas(int device);

    /// Y[T, N] (fp32, row stride ldy) = X[T, K] (bf16, row-major) . W[N, K]^T (bf16, row-major).  `beta` = 1 adds.
    /// Below sm_80 (no BF16 tensor cores): Volta converts both to FP16 and runs the FP16 tensor-core GEMM (Turing with
    /// SLENDER_BF16_TC=1), Pascal widens both to fp32 (cublasSgemm); see gemm.cu.
    /// `x_f16`: X holds, instead of BF16, the FP16 values the Turing tensor-core path would convert it to
    /// (prefill's xn16 with its f16img writers): that path skips the conversion; any other converts back.
    void bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy = 0,
              float beta = 0.0f, int64_t ldx = 0, bool x_f16 = false);
    /// Compute 1..3 small BF16 projections sharing the SAME BF16 activation `X[T, K]` in one Tensor-Core launch
    /// (e.g. GDN `ssm_alpha` + `ssm_beta`, reading `X` once). Falls back to sequential `bf16()` on HIP / pre-sm_80 /
    /// ineligible shapes (`SLENDER_PF_BF16_MULTI=0` disables the fused launch).
    void bf16_multi(const uint16_t* X, const BF16MultiSeg* segs, int num_segs, int64_t T, int64_t K,
                    float beta = 0.0f);
    /// true when bf16() runs its products through FP16 tensor cores here (Turing, SLENDER_BF16_TC): where X may be FP16
    bool bf16_converts_x() const;

    /// S (SLENDER_HCD_EXACT): the HC down projection (N 320, K 10240) by the WMMA kernel that reproduces hipBLASLt's
    /// solution 1176 / 1177 bit for bit; false (nothing launched) unless hipBLASLt would take one of those for this
    /// shape (so the caller falls back to bf16(), with the same ldx).
    bool bf16_hcd_exact(const uint16_t* X, int64_t ldx, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K);

    /// Y = X . W^T with both in FP16 (bits).
    void f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy = 0,
             float beta = 0.0f);

    /// Y = X . W^T with BF16 activations and GGML Q8_0 weights directly on INT8 Tensor Cores (CUDA sm_80+, q8tc).
    /// Returns true if dispatched; false if ineligible (HIP, K % 256 != 0, alignment, scratch too small) so the caller
    /// falls back cleanly to BF16 dequant + cuBLAS.
    bool bf16_q8_0(const uint16_t* X_bf16, const void* W_q8_0, float* Y, int64_t T, int64_t N, int64_t K,
                   int64_t ldy = 0, int64_t ldx = 0);

    /// Fused `bf16_q8_0` + skinny BF16 projection `Y_inj[T, N_inj] = X_bf16[T, K] . W_inj_bf16[N_inj, K]^T` (`N_inj <= 4`):
    /// computes both the block-32 Q8 activation quantization and the `W_inj_bf16` dot products in a single HBM pass over
    /// `X_bf16`, then runs `q8tc::gemm_q8_0` for `Y` (both single-shot and chunked when `act_bytes > scratch`).
    /// Returns true if both `Y` and `Y_inj` were computed; false if ineligible or disabled (`SLENDER_PF_FUSED_INJECT=0`),
    /// having launched nothing.
    bool bf16_q8_0_with_inject(const uint16_t* X_bf16, const void* W_q8_0, float* Y, const uint16_t* W_inj_bf16,
                               float* Y_inj, int64_t T, int64_t N, int64_t N_inj, int64_t K, int64_t ldy = 0,
                               int64_t ldy_inj = 0, int64_t ldx = 0);

    /// Shared-input quantized activation cache for consecutive `native()` q8tc / kq_tc calls using the same X buffer
    /// (e.g. QSA q/k/v, GDN qkv/gate, shared-expert gate/up). Default OFF on a new Gemm instance so callers that mutate
    /// X in place without calling `invalidate_act_cache()` can never hit stale quantized activations; Prefill enables it
    /// and invalidates on every activation write. `SLENDER_PF_ACT_CACHE=0` disables globally.
    void set_act_cache_enabled(bool on) {
        act_cache_enabled_ = on;
        if (!on) invalidate_act_cache();
    }
    void invalidate_act_cache() { act_cache_valid_ = false; }

    /// W given as native GGUF blocks of `ggml_type`, dequantized to FP16 in the scratch, X in FP16.  `ldx` (> K) is
    /// X's padded row stride, taken only by SLENDER_PF_PAD's path (0 = K).
    /// On an MMQ build a beta = 0 product whose type is covered, whose K is a multiple of 256 values and whose matrix fits
    /// the card's shared memory runs through llama.cpp's int8 MMQ instead (opt-in: SLENDER_DENSE_MMQ=1).
    void native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                int64_t ldy = 0, float beta = 0.0f, int64_t ldx = 0);

    /// Compute 1..3 native-quantized projections sharing the SAME FP16 activation `X[T, K]` (`beta == 0`).
    /// When all segments share a q8tc-eligible `ggml_type` (`Q8_0`, `Q4_K`, `Q5_K`, or `Q6_K`), runs one activation
    /// quantize + one fused multi-segment kernel launch (lifting smaller segments like QSA K/V to 128x128 tiles).
    /// Cleanly falls back to cached sequential `native()` calls when types differ or on ineligible paths/HIP
    /// (`SLENDER_Q8TC_MULTI=0` disables the fused launch).
    void native_multi(const uint16_t* X, const NativeMultiSeg* segs, int num_segs, int64_t T, int64_t K,
                      int64_t ldx = 0);

    /// HIP gfx103x (prompt_f16()): bf16() takes X as the FP16 image the prompt path's kernels write (set_act_f16),
    /// and bf16() / f16() / native() run the GEMM with FP16 out (rocBLAS's tuned kernels there), widened in place in
    /// Y's own rows.  Off (default): every call is what it was.  Set by Prefill::init, together with set_act_f16.
    void set_f16_io(bool on) { f16_io_ = on; }

    /// Caller-owned buffers only: the scratch and workspace moved (the prompt path laid its buffers out again).
    void rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes);

    /// SLENDER_DEQUANT_SIDE=1 (gemm_dequant_side): a second dequant scratch of scratch_elems() elements, caller-owned
    /// like the first.  native() then dequantizes on a side stream into the two in turn, so a weight's dequant runs
    /// while the kernels queued ahead of its GEMM do; events order every write and read of each scratch, so the
    /// products are the serial form's, bit for bit.  nullptr: the serial form.  Called after init_external and
    /// after every rebind (the "scratch free" events are re-armed on the compute stream).  CUDA only.
    bool set_dequant_side(uint16_t* scratch2, std::string& err);

    uint16_t* scratch() const { return scratch_; }
    int64_t scratch_elems() const { return scratch_elems_; }
    void* stream() const { return stream_; }
    /// Underlying cuBLAS handle (opaque `cublasHandle_t`) on CUDA builds; nullptr on HIP / non-CUDA builds.
    void* cublas_handle() const;

private:
    void* handle_ = nullptr;
    void* stream_ = nullptr;
    uint16_t* scratch_ = nullptr;
    int64_t scratch_elems_ = 0;
    void* workspace_ = nullptr;
    bool external_ = false;
    // SLENDER_DEQUANT_SIDE (set_dequant_side): the second scratch, the side stream and, per scratch, "the dequant
    // landed" (recorded on the side stream) and "the GEMM read it" (recorded on the compute stream); side_cur_ is
    // the scratch the next native() dequantizes into (0: scratch_, 1: side_scratch_)
    uint16_t* side_scratch_ = nullptr;
    void* side_stream_ = nullptr;
    void* side_ready_[2] = {};
    void* side_free_[2] = {};
    int side_cur_ = 0;
    // SLENDER_PF_W16_CACHE_MIB=N (CUDA, opt-in): native() keeps the FP16 dequantization of up to N MiB of weights, so a
    // repeat product skips the dequant kernel; the FP16 values and the product are the uncached form's, bit for bit.
    // A weight is keyed by its device pointer and shape (the engine's dense weights never move).
    struct W16Entry { const void* p; int type; int64_t n, k; uint16_t* d; };
    std::vector<W16Entry> w16_;
    int64_t w16_budget_ = -1;   // bytes; -1: env not read yet, 0: off
    int64_t w16_used_ = 0;
    int64_t w16_reserve_ = 2ll << 30;   // VRAM kept free after a cached weight
    bool w16_logged_ = false;
    static constexpr int64_t kW16AutoReserve = 3ll << 30;
    // SLENDER_PF_W16_LAYER_MIB=N (HIP, opt-in): an N MiB arena of FP16 dequantized weights, filled in order and started
    // over when full - sized for one layer's dense weights, so the sub-chunks of a layer-major walk dequantize each weight
    // once per layer instead of once per sub-chunk.  Everything runs on stream_, so a reused region is written after the
    // GEMMs that read it.  Freed by layer_cache_release() (the end of a prompt).
    uint16_t* lc_arena_ = nullptr;
    int64_t lc_bytes_ = -1, lc_cur_ = 0;
    std::vector<W16Entry> lc_;
    bool lc_logged_ = false;
public:
    /// SLENDER_PF_W16_LAYER_MIB: frees the layer arena (the prompt is done: decode gets the VRAM back).
    void layer_cache_release();
    /// The engine's own default for the FP16 weight cache when SLENDER_PF_W16_CACHE_MIB is not set: true -> sized by the card (weights are cached while
    /// kW16AutoReserve stays free).  generate.cpp sets it on Linux CUDA when the engine runs batch slots (round0212 item 7).  =0 in the environment wins.
    static void set_w16_auto_default(bool on) { w16_auto_default_().store(on); }
private:
    static std::atomic<bool>& w16_auto_default_() { static std::atomic<bool> v{false}; return v; }
    void* hipblaslt_state_ = nullptr;
    void* rocblas_state_ = nullptr;   // HIP: the rocBLAS solution table of f16_inplace (SLENDER_ROCBLAS_TUNING)
    bool f16_io_ = false;
    /// cuBLAS 12 answers the default FP16 algorithm of a few (N, K) shapes with CUBLAS_STATUS_INTERNAL_ERROR once
    /// another CUDA device in the process has initialized its context (issue #1650, Turing + Pascal).  A fixed
    /// algorithm (ALGO2) survives that state, but is markedly slower for the wide shapes, so only the shapes that
    /// fail move, and they are remembered here ((K << 32) | N, up to kF16AlgoSlots).  CUDA only.
    static constexpr int kF16AlgoSlots = 32;
    int64_t f16_algo_shape_[kF16AlgoSlots] = {};
    int f16_algo_n_ = 0;
    // RDNA2 (gfx103x, HIP): the product as an SGEMM on FP32 copies (tc_w_, tc_x_); false: the native call runs (gemm.cu)
    bool rdna2_sgemm(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                     float beta, bool bf16);
    // below sm_80: FP16 (Pascal: fp32) copies of a BF16 product's weight and activation slice (Gemm::bf16);
    // RDNA2: FP32 copies of the weight and an activation slice (Gemm::rdna2_sgemm)
    uint16_t* tc_w_ = nullptr;
    int64_t tc_w_elems_ = 0;
    uint16_t* tc_x_ = nullptr;
    int64_t tc_x_elems_ = 0;
    bool native_mmq(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                    int64_t ldy);
    /// A padded X (ldx > K) that no kernel above took: its T rows copied to a contiguous FP16 buffer of stride K, grown
    /// as needed; nullptr when the allocation or the copy failed (then the caller reports it).  The padded product is
    /// the gfx11 matrix cores' (SLENDER_PF_PAD), so this is the path of another card whose activations arrived padded.
    const uint16_t* unpad_x(const uint16_t* X, int64_t T, int64_t K, int64_t ldx);
    uint16_t* unpadded_x_ = nullptr;
    int64_t unpadded_x_elems_ = 0;
    void* mmq_ctx_ = nullptr;
    void* mmq_buf_ = nullptr;
    bool mmq_failed_ = false;
    /// Y = X . W^T with FP16 out, written into Y's own rows and widened there (no buffer): prompt_f16() only.
    void f16_inplace(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy);
    // Shared-input quantized activation cache (stored in scratch_ when need_all <= scratch_bytes).
    bool act_cache_enabled_ = false;
    bool act_cache_valid_ = false;
    bool act_cache_has_sum_ = false;
    bool act_cache_is_2pass_ = false;
    const uint16_t* act_cache_x_ = nullptr;
    int64_t act_cache_t_ = 0;
    int64_t act_cache_k_ = 0;
    void* act_cache_stream_ = nullptr;
};

/// Pascal, opt-in: Gemm::f16's large dense shapes as cublasSgemm on FP32 copies (gemm.cu; bitwise the FP16 call's
/// result at the sizes it takes with the cuBLAS it was measured on).  0 off, 1 on (any card), -1 the default
/// (SLENDER_DENSE_F32=1 on compute capability 6.x, else off).  For gemm_f32_parity; a no-op outside the experimental
/// CUDA 12 build.
void gemm_set_dense_f32(int mode);

/// HIP on gfx103x (RDNA2), for the current device: rocBLAS's tuned GEMMs there are FP16 in -> FP16 out only (FP16 or
/// BF16 in -> FP32 out runs ~6x slower), so the prompt path's 16-bit GEMMs run in FP16 (Gemm::set_f16_io,
/// set_act_f16).  Cached per device (a layer split can mix cards).  SLENDER_HIP_PROMPT_F16=0/1 overrides.
bool prompt_f16();

/// SLENDER_DEQUANT_SIDE=1: the prompt path's dense-weight dequant on a side stream with a second GEMM scratch
/// (Gemm::set_dequant_side; the prompt path takes the scratch from its borrowed region when this is on).  Off by
/// default; always off on HIP (its padded / MMQ paths use the scratch on the compute stream without the events).
bool gemm_dequant_side();

/// F04: Universal sm_80+ 16-bit-exact 2-pass INT8 IMMA dense + All-UD MoE engine.
/// `SLENDER_PF_IMMA_2PASS`:
///   - `auto` / unset (default on CUDA sm_80+): hybrid mode (`1`) — keeps fast 1-pass IMMA on Q8S/Q4_K/Q5_K/Q6_K/IQ4_XS
///     while auto-engaging 16b-exact 2-pass IMMA for all remaining 14 UD quant types, Full Gate+Up+Down LoRA MoE,
///     non-256-aligned K (e.g. hc_up K=320), IQ4_XS dense, and automatically whenever `SLENDER_PF_Q8_TC=0` or `SLENDER_MMQ_KQ=0`.
///   - `1`: full lossless mode (`2`) — 16-bit-exact 2-pass IMMA everywhere (`max_rel <= 2e-5` vs FP64, 0-KL).
///   - `0`: disabled (`0`).
/// Environment-only 2-pass IMMA mode (`0` off, `1` hybrid auto, `2` full lossless).
/// Pure header-only helper so `slender_mmq` (`moe_fused_iq.cu`) never depends on `slender_prefill` (`gemm.cu`).
inline int pf_imma_2pass_env_mode() {
#if defined(__HIPCC__) || defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906)
    return 0;
#else
    static const int env_mode = [] {
        const char* v = std::getenv("SLENDER_PF_IMMA_2PASS");
        if (v != nullptr && v[0] != '\0') {
            if (std::strcmp(v, "0") == 0) return 0;
            if (std::strcmp(v, "auto") != 0 && std::atoi(v) != 0) return 2;
        }
        // Auto-promote to full 100%-lossless 2-pass IMMA whenever user disables silent-lossy 1-pass Q8_1!
        const char* q8_off = std::getenv("SLENDER_PF_Q8_TC");
        const char* kq_off = std::getenv("SLENDER_MMQ_KQ");
        if ((q8_off != nullptr && q8_off[0] == '0') || (kq_off != nullptr && kq_off[0] == '0')) return 2;
        return 1;   // Hybrid auto default
    }();
    return env_mode;
#endif
}

int pf_imma_2pass_mode();
bool pf_imma_2pass_enabled();
bool pf_imma_2pass_force_all();

namespace fused {
struct Batch;
struct WideBatch;
struct NativeGeom;
}  // namespace fused

namespace imma2 {
/// True when 2-pass IMMA MoE is available on the current CUDA sm_80+ device (`SLENDER_PF_IMMA_2PASS != 0`).
bool moe_enabled();
/// True when 2-pass IMMA MoE is forced for ALL layers (`SLENDER_PF_IMMA_2PASS=1` or `SLENDER_MMQ_KQ=0`).
bool moe_force_all();
/// Row-contiguous 2-pass activation bytes for `rows` x `cols` (`cols % 64 == 0`):
/// per row: `a_hi[cols]` + `a_lo[cols]` + `a_d[cols/32]` (float; per-256 for X, per-32 for H) + `a_s[cols/32]` (int32).
inline size_t act_row_bytes(int64_t cols) {
    return (cols > 0) ? static_cast<size_t>((cols / 64) * 144) : 0u;
}
inline size_t act_bytes(int64_t rows, int64_t cols) {
    return (rows > 0 && cols > 0) ? static_cast<size_t>(rows) * act_row_bytes(cols) : 0u;
}
/// True when the 2-pass IMMA All-UD MoE kernels cover `(gu_type, d_type, n_embd, n_ff)` on the current device.
bool moe_supported(int gu_type, int d_type, int n_embd = 2560, int n_ff = 640);
/// Quantize FP32 `x[rows, cols]` into self-contained row-contiguous 2-pass IMMA rows (per-256 `a_d` + per-32 `a_s`).
void quantize_act_f32(const float* x, int64_t rows, int64_t cols, void* xa, void* stream);
/// Run 16-bit-exact 2-pass IMMA MoE (Gate+Up + optional folded Gate/Up LoRA + SwiGLU -> 2-pass `ha`, then Down -> `dm`).
/// `lora` is `const slender::core::MoePrefillLora*` (opaque `const void*` to keep `gemm.hpp` header-independent).
void experts_native(const fused::Batch& b, const fused::NativeGeom& g, int n_expert, int64_t n, const void* scratch,
                    const void* xa, const int32_t* src, void* ha, float* dm, void* stream,
                    const void* lora = nullptr);
void experts_native(const fused::WideBatch& b, const fused::NativeGeom& g, int n_expert, int64_t n, const void* scratch,
                    const void* xa, const int32_t* src, void* ha, float* dm, void* stream,
                    const void* lora = nullptr);
}  // namespace imma2

}  // namespace slender::prefill

namespace slender::core {
struct LoraMoeTensor;
}  // namespace slender::core

namespace slender::kernels {
#if defined(SLENDER_HAVE_LORA)
/// F04: Grouped 3D MoE prefill LoRA reading 16-bit-exact 2-pass IMMA row-contiguous activations (`144 B / 64 elems`).
/// `per32_scale == true` for SwiGLU `ha` (per-32 `a_d`), `false` for `xa` (per-256 `a_d`).
void lora_moe_prefill_add_imma2(const void* x_imma2, bool per32_scale, const int32_t* expert_ids,
                                const int32_t* row_bounds, int n_groups, const slender::core::LoraMoeTensor& lt,
                                float* y, int ldx, int ldy, void* stream, const int32_t* src_idx = nullptr,
                                int out_col_stride = 1, int x_row_base = 0, int y_row_base = 0);
#else
inline void lora_moe_prefill_add_imma2(const void*, bool, const int32_t*, const int32_t*, int,
                                       const slender::core::LoraMoeTensor&, float*, int, int, void*,
                                       const int32_t* = nullptr, int = 1, int = 0, int = 0) {}
#endif
}  // namespace slender::kernels
