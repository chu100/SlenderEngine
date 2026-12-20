// include/slender/kernels/fused_gr.hpp - plan v0.3 P3: the hyper-connection read in TWO kernels, with the
// previous half's write folded in.
//
// The native path spends six kernels per `gr_read` (norm, down MMVF, silu, up MMVF, gate+mean, inject MMVF) and
// one per `gr_write`, 96 + 96 times per token, and its up projection (10240 rows of 320) runs one 160-thread
// block per row: 20.6 us for 6.5 MB.  Here:
//
//   fused_gr_down : R' = R + bo_prev * 2 sigmoid(inj_prev / hc)  (only when `apply`, computed on the fly)
//                   rs[c] = rsqrt(mean(R'[c]^2) + eps),  xn = R' * w_norm * rs
//                   lo[k] = silu((w_down[k] . xn) / hc)          k < hc_lr
//                   inject[c] = w_inject[c] . xn                 when w_inject is given
//   fused_gr_up   : R <- R' in place for this block's columns (when `apply`)
//                   mixed[d] = mean_c  xn[c,d] * sigmoid(w_up[c*n_embd + d] . lo)
//
// FP32 activations and BF16 weights, like the native MMVF contract; the summation order differs from it (G-C
// judges the result).  Geometry is the artifact's: n_embd 2560, hc 4, hc_lr 320.  `inj_prev` and `inject_out`
// must be different buffers (every block reads the former while one block writes the latter).
#pragma once

#include "slender/kernels/window_limits.hpp"

#include <cstdint>

namespace slender::kernels {

struct FusedGrArgs {
    const float* R = nullptr;          ///< (hc, n_embd), read by `down`; `up` updates it in place when apply
    float* R_out = nullptr;            ///< == R for the in-place update
    bool apply = false;                ///< fold the previous half's gr_write
    const float* bo_prev = nullptr;    ///< that half's block output, n_embd
    const float* inj_prev = nullptr;   ///< that half's injection, hc
    const float* w_norm = nullptr;     ///< (hc * n_embd) f32
    const uint16_t* w_down = nullptr;  ///< bf16 [hc_lr][hc*n_embd]
    const uint16_t* w_up = nullptr;    ///< bf16 [hc*n_embd][hc_lr]
    const uint16_t* w_inject = nullptr;///< bf16 [hc][hc*n_embd], or null (the final mixer)
    float eps = 1e-6f;
    float* lo = nullptr;               ///< workspace, hc_lr floats
    float* rs = nullptr;               ///< workspace, hc floats
    float* inject_out = nullptr;       ///< hc floats (when w_inject)
    float* mixed = nullptr;            ///< n_embd
    /// S23 experiment (SLENDER_HC_Q8=1): the GGUF's Q8_0 projections (null: the BF16 ones above); fused_gr_read_multi
    /// only
    const uint8_t* q8_down = nullptr;  ///< Q8_0 [hc_lr][hc*n_embd]
    const uint8_t* q8_up = nullptr;    ///< Q8_0 [hc*n_embd][hc_lr]
    const uint8_t* q8_inject = nullptr;///< Q8_0 [hc][hc*n_embd]
    /// S26 SLENDER_QFUSE=1 (fused_gr_read_multi, the default and Q8_0 reads): also write `mixed`'s q8_1 image here (the
    /// bytes native_quantize_q8_1 would write); q8_cnt = n_embd / 32 zeroed counters owned by the caller (token 0's)
    uint8_t* q8_mixed = nullptr;
    unsigned* q8_cnt = nullptr;
    /// SLENDER_HC_Q8: non-null when w_down / w_up hold int8 codes (same [row][col] layout) with one fp32 scale per
    /// 32 contiguous values here ([row][col / 32]).  w_inject stays bf16.
    const float* s_down = nullptr;
    const float* s_up = nullptr;
    /// Runtime geometry (0 = default Flash-Next 2560 / 320; Qwen4-35B-A3B uses 2048 / 256).
    int n_embd = 0;
    int hc_lr = 0;
};

bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr);
/// SLENDER_HC_Q8: n int8 codes with one fp32 scale per 32 -> bf16 (the prompt path's GEMMs take bf16).
void hc_q8_to_bf16(const void* codes, const float* scales, uint16_t* out, long long n, void* stream);
void fused_gr_read(const FusedGrArgs& a, void* stream);
/// SLENDER_HC_Q8 on a bf16 pack: `out` (n_blocks * 34 bytes) = the Q8_0 blocks (fp16 d = amax / 127, round(x / d), ggml's
/// reference rounding) of `n_blocks * 32` bf16 values on the device.
/// The inverse for a path with no Q8 kernel: bf16 (round to nearest even) of d * q for `n_blocks` Q8_0 blocks.
void fused_gr_dequant_q8_0(const uint8_t* q8, uint16_t* bf16, int64_t n_blocks, void* stream);
void fused_gr_quantize_q8_0(const uint16_t* bf16, uint8_t* out, int64_t n_blocks, void* stream);
/// S05: True when hc_v4 persistent SoA Q8S Hyper-Connection read is enabled on the current CUDA device.
bool fused_gr_hc_v4_enabled();

/// Plan v0.3 P6: the same read for up to 8 tokens that share the weights (a verify window): the weights are read
/// once for all of them.  `a[t]` is token t's arguments (its own R, pending write, lo, rs, inject, mixed; the four
/// weight pointers and eps must be the same for every t); `xn_scratch` is n_tok * hc * n_embd floats.  Every
/// token's outputs are bitwise `fused_gr_read(a[t])`.
constexpr int kFusedGrMaxT = 8;
/// A window of more than kFusedGrMaxT tokens is read in slices of at most kFusedGrMaxT (every token's outputs are
/// strictly its own, so the slices are bitwise the one read); `a` and `xn_scratch` hold up to kFusedGrWideT tokens.
constexpr int kFusedGrWideT = kWindowMaxT;
/// Returns true when it also wrote the q8_1 images (every token's q8_mixed set and this read supports it).
bool fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                         unsigned long long* stamp_buf = nullptr, int stamp_i0 = 0);

/// The bench only: the AMD latency-hidden kernels on (1) or off (0); -1 = SLENDER_GR_FAST.
void fused_gr_set_fast(int on);
/// The bench only: the v3 read's weight-prefetch kernels (SLENDER_GR_V3_PF, bit 0 down / bit 1 up) for every read; -1 = the environment.
void fused_gr_v3_pf(int mask);
/// The bench only: registers / spills / shared memory / resident blocks a multiprocessor of the v3 kernels (T = 4), one line each.
void fused_gr_v3_print_resources();
/// The multi read's variants (#315; not main's opt-in SLENDER_GR_V3 read, which sums in another order), all computing
/// every output with the plain read's operations in its order, so bitwise the plain read's and the single-token
/// read's: plain (0.1.31's default: the norm one block per token, the down projection on 41 blocks), split (the norm
/// one block per token and stream, then the plain down projection) and staged (split's norm, and the down
/// projection's activations staged ahead by cp.async, two half-stream tiles in flight, bank-conflict-free).
/// `fused_gr_check` runs all of them and the single-token read on the current card with random weights and inputs
/// (1..8 tokens, with and without the pending write) and from then on uses there the newest one that agrees with the
/// plain read bit for bit; SLENDER_HC_SPLIT=0 keeps the plain read, =1 stops at split.  It runs once per card
/// (Verifier::init calls it) and prints which one runs.  On a card it has not checked, `fused_gr_variant` is the
/// plain read unless SLENDER_HC_SPLIT=1 or 2 names a variant.
void fused_gr_check();
int fused_gr_variant();

/// Opt-in SLENDER_HC_PERSIST=1 (HIP): the multi read as one persistent kernel (80 resident blocks, the down projection
/// split by column slices, two grid barriers).  Another summation order (not bitwise).
/// `fused_gr_persist_init` checks residency and the result against the default read once per card (Verifier::init);
/// `fused_gr_read_persist` returns false when it did not run (off, too many tokens, a Q8 / QFUSE read) - then the caller
/// runs `fused_gr_read_multi`.  Only for reads on a stream no other persistent read runs on concurrently (the verifier's).
void fused_gr_persist_init();
bool fused_gr_read_persist(const FusedGrArgs* a, int n_tok, void* stream);

/// Delayed HC combine + optional gated shared-expert residual add (Queue 6 Item 6.16).
///
/// Computes `y[t, d] = routed[t, d] + g[t] * shared_out[t, d]` in registers directly inside the HC write-back
/// kernel (`R_out[t, c, d] = fmaf(y[t, d], 2 * sigmoid(inject[t, c] / hc), R[t, c, d])`), eliminating an
/// extra `[T, n_embd]` HBM write+read pass per MoE layer while remaining 0-ULP bitwise-equivalent to
/// `sigmoid_scale_rows` + `routed + shared` followed by HC combine.
///
/// - `shared_out == nullptr`: pure HC combine of `routed` into `R_out`.
/// - `shared_out != nullptr && shared_gate == nullptr`: adds pre-scaled `shared_out` (`y = routed + shared_out`).
/// - `shared_out != nullptr && shared_gate != nullptr`: computes `g = sigmoid(shared_gate[t])` (or uses
///   `shared_gate[t]` directly when `shared_gate_is_logit == false`) and `y = routed + g * shared_out` with
///   non-contracted mul/add rounding.
/// - `combined_out != nullptr`: optionally writes `y[t, d]` out (e.g. for taps or control vectors).
/// - `R_out` may alias `R` (in-place update). Zero allocations, zero host sync, CUDA-graph capture safe.
struct FusedGrWriteArgs {
    const float* R = nullptr;            ///< [T, hc, n_embd] residual streams (strided by r_stride)
    float* R_out = nullptr;              ///< [T, hc, n_embd] output streams (may alias R)
    const float* routed = nullptr;       ///< [T, n_embd] routed MoE / block output (strided by b_stride)
    const float* inject = nullptr;       ///< [T, hc] per-stream injection logits (strided by i_stride)
    const float* shared_out = nullptr;   ///< optional [T, n_embd] shared expert output (strided by s_stride)
    const float* shared_gate = nullptr;  ///< optional [T] per-token scalar gate (raw logit if shared_gate_is_logit)
    float* combined_out = nullptr;       ///< optional [T, n_embd] materialised combined y (null = register-only)
    int n_embd = 0;                      ///< embedding width (0 -> default 2560)
    int hc = 4;                          ///< residual stream count (default 4)
    int n_tok = 1;                       ///< number of tokens T >= 1
    int64_t r_stride = 0;                ///< floats between tokens in R / R_out (0 -> hc * n_embd)
    int64_t b_stride = 0;                ///< floats between tokens in routed / combined_out (0 -> n_embd)
    int64_t s_stride = 0;                ///< floats between tokens in shared_out (0 -> n_embd)
    int64_t i_stride = 0;                ///< floats between tokens in inject (0 -> hc)
    bool shared_gate_is_logit = true;    ///< true: apply sigmoid(shared_gate[t]); false: already-activated scalar
    bool native_inject_sigmoid = false;  ///< true: match native_gr_post (expf + scale_zero_bias); false: fused_gr (__expf)
};

/// Env toggle for delayed HC combine (default ON; `SLENDER_DELAYED_HC_COMBINE=0` opts out).
bool fused_gr_delayed_combine_enabled();

/// Launch the delayed HC combine (+ optional register-fused gated shared-expert add).
void fused_gr_write_combine(const FusedGrWriteArgs& a, void* stream);

/// Convenience overload for tightly packed `[T, ...]` buffers with optional `shared_out` / `shared_gate`.
void fused_gr_write_combine(const float* R, const float* routed, const float* inject, float* R_out,
                            int n_embd, int hc, int n_tok, void* stream,
                            const float* shared_out = nullptr, const float* shared_gate = nullptr,
                            float* combined_out = nullptr);

}  // namespace slender::kernels
