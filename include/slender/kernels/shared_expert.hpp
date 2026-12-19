// include/slender/kernels/shared_expert.hpp - the shared expert, host-callable (P2.S2).
//
//     h = silu(x @ gate_shexp.T) * (x @ up_shexp.T)      <- SILU ON GATE
//     h = h @ down_shexp.T
//     g = sigmoid(x @ gate_inp_shexp)                     one SCALAR per token
//     return h * g[:, None]
//
// The result is ADDED to the routed output, not weighted against it.  Shape note: `n_ff` for the shared expert
// matches the routed experts' width (640) in this artifact.
//
// The SForm arguments describe canonical planes for the three expert projections and their historical
// CPU-derived activation images (Q8_0 or Q8_K). The default scalar gate separately consumes BF16 activations.
// The opt-in native BF16 gate instead consumes the original F32 activation and uses the pinned CUDA MMVF
// contract. Optional native projection weights select the pinned CUDA Q8_1 MMVQ contract independently.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <utility>

#include "slender/kernels/s_gemv.hpp"

namespace slender::core {
struct SharedExpertLora;
}

namespace slender::kernels {

/// Opt in to pinned CUDA BF16/F32 MMVF and FP32 sigmoid for the shared scalar gate (default false).
/// Configure before session capture; captured graphs retain their selected kernels.
/// In this mode shared_expert requires its optional unrounded x_f32 input.
void shared_expert_set_native_bf16(bool enabled);
bool shared_expert_native_bf16_enabled();

/// Optional native GGUF projections. Each supported type with nonnull data
/// replaces only that canonical projection; absent or unsupported entries fall
/// back independently. Any active entry selects pinned FP32 SwiGLU arithmetic.
/// Caller owns device weights and Q8_1 scratch for the largest active input
/// (n_embd for gate/up, n_ff for down), sized by native_q8_1_bytes. All storage
/// must survive graph execution; use one ordered nonnull stream with no overlap.
struct NativeSharedWeights {
    int gate_type = -1, up_type = -1, down_type = -1;
    const void* gate_data = nullptr;
    const void* up_data = nullptr;
    const void* down_data = nullptr;
    void* q8_1 = nullptr;
    const void* x_q8_1 = nullptr;   // optional pre-quantized Q8_1 input for gate/up in shared_expert_multi
};

/// Bytes of caller-owned scratch `shared_expert` needs.  **THE KERNEL USED TO `cudaMalloc` FOUR BUFFERS ON
/// EVERY CALL**, which is two separate violations in one line: `cudaMalloc` is ILLEGAL INSIDE A CAPTURE
/// (`cudaErrorStreamCaptureUnsupported`), so the MoE - and therefore the whole per-layer graph - could not be
/// captured at all; and P2.T10 requires ZERO token-path allocations, which this was.  Neither is visible in a
/// test that only checks the output, and the capture test found it in one run.
uint64_t shared_expert_scratch_bytes(int64_t n_ff);

/// `x_q8_0` and `x_q8k` are the TWO QUANTIZED IMAGES of the same activation, and which one a projection uses is
/// decided per weight by its `SForm::act_kind`.  There is no fp16 activation here any more.
///
/// **THE fp16 PATH WAS A REAL ERROR AND IT WAS DESCRIBED WRONG FOR SEVERAL ROUNDS.**  This header used to say
/// the weights "are Q3_K / IQ4_XS / Q5_0 whose `vec_dot_type` is Q8_K, which is not implemented".  In fact
/// `ffn_down_shexp` is IQ4_NL/Q4_0/Q5_0/Q8_0/Q2_0 in every layer - **no K-quant at all** - so its contract is
/// Q8_0; and its `n_in` is 640, which is not a multiple of 256, so **Q8_K is structurally impossible for it**.
/// The gate/up weights are Q2_0 on 21 and 13 layers (Q8_0 again) and K-quants on the rest.
///
/// x_f32 is required for the native BF16 gate or native gate/up projections.
/// Native down reads the unrounded F32 SwiGLU intermediate directly. No allocation occurs.
///
/// Measured cost of the wrong choice: 0.66-1.41% per GEMV.  `s_gemv_q8_0_split` was written for the Q8_0 half
/// (LEDGER L55) and `s2_gemv_q8` already served the Q2_0 half.
void shared_expert(const uint8_t* x_q8_0, const uint8_t* x_q8k, const uint16_t* x_bf16, const SForm& gate_form,
                   const uint8_t* gate_codes, const float* gate_scales, const float* gate_off,
                   const SForm& up_form, const uint8_t* up_codes, const float* up_scales, const float* up_off,
                   const SForm& down_form, const uint8_t* down_codes, const float* down_scales,
                   const float* down_off, const uint16_t* gate_inp_bf16, float* scratch, float* out,
                   int64_t n_embd, int64_t n_ff, int tpr, void* stream, const float* x_f32 = nullptr,
                   const NativeSharedWeights* native = nullptr, float* raw_gate_out = nullptr
#if defined(SLENDER_HAVE_LORA)
                   , const slender::core::SharedExpertLora* lora = nullptr, float* lora_h = nullptr
#endif
);

/// Plan v0.3 P6: the shared expert for `n_tok` <= 8 tokens (a verify window) with all three projections native:
/// multi-column MMVQ, so the weights are read once; every token is bitwise `shared_expert` on that token.
/// `x` (n_tok, n_embd) f32, `x_bf16` the same rounded (only read when the native BF16 gate is off), `gate`/`up`
/// (n_tok, n_ff) scratch, `g` n_tok floats, `out` (n_tok, n_embd).  `nw.q8_1` must hold n_tok columns of n_embd.
/// x_q8_1_ready: the q8_1 image of x (n_tok rows), already quantized by the caller with the same quantizer (the
/// same bytes native_quantize_q8_1 writes): its gate/up read it and x is not quantized again, and the SwiGLU and
/// its q8_1 run as one launch (same values). Null: the separate launches.
void shared_expert_multi(int n_tok, const float* x, const uint16_t* x_bf16, const NativeSharedWeights& nw,
                         const uint16_t* gate_inp_bf16, float* gate, float* up, float* g, float* out, int64_t n_embd,
                         int64_t n_ff, void* stream, const void* x_q8_1_ready = nullptr,
                         int lfuse = 0   // S26 SLENDER_LFUSE: bit 0 gate computed + applied by the caller, bit 1 gate/up pair
#if defined(SLENDER_HAVE_LORA)
                         , const slender::core::SharedExpertLora* lora = nullptr, float* lora_h = nullptr
#endif
);

/// The MoE block's final combination, `ref/moe.py::moe` L156:
///
///     y = sum over the k routed experts of  w[k] * parts[k]  +  shared
///
/// `parts` is (k, n_embd) contiguous - one row per SELECTED expert, in the router's own order - and `shared`
/// may be null for a layer with no shared expert.
///
/// TWO THINGS A READER GETS WRONG HERE, and they are why this is not inlined at the call site:
///
///   * The ROUTED outputs are router-WEIGHTED; the SHARED output is ADDED PLAIN.  `ref/moe.py` L116 says so
///     outright - "router-weighted, not renormalised against it" - and weighting the shared term too is a
///     one-line change that produces a plausible number.
///   * The weights come from `router_top10` ALREADY renormalised (they sum to 1 over the selected experts).
///     Normalising again here would be a second, different normalisation, and it is invisible whenever the
///     router's weights happen to sum near 1 anyway.
///
/// One thread per output element, k accumulations each; k is 10 at the real geometry.  This is where the CPU
/// expert pool's outputs are summed: `ExpertPool` carries a `weight` per job and deliberately does NOT apply
/// it, because the sum has to happen once over all k and not once per worker.
void moe_combine(const float* parts, const float* weights, const float* shared, float* y, int64_t n_embd,
                 int64_t k, void* stream);

// ================================ Aux-Stream Overlap for Shared Expert & in_proj_ba (6.16) ================================

/// Env gate for aux-stream overlap (default ON; `SLENDER_AUX_STREAM_OVERLAP=0` disables and falls back to main_stream).
bool aux_stream_overlap_enabled();

/// Stateless CUDA-graph-capture-safe fork/done/join primitives.
/// Events MUST be created with `cudaEventDisableTiming` outside stream capture, and every forked event MUST
/// join back to `main_stream` via `aux_stream_join` before `cudaStreamEndCapture`.
/// Returns true if the fork was recorded (so the caller should launch aux work on `aux_stream`, call
/// `aux_stream_record_done(aux_stream, join_event)`, and join via `aux_stream_join(main_stream, join_event)`).
bool aux_stream_fork(void* main_stream, void* aux_stream, void* fork_event);
void aux_stream_record_done(void* aux_stream, void* join_event);
void aux_stream_join(void* main_stream, void* join_event);

/// CUDA-graph-safe aux-stream overlap controller for concurrent shared-expert and GDN `in_proj_ba` execution.
///
/// Follows NVIDIA CUDA Graph stream-capture rules strictly:
///   1. Stream (`cudaStreamNonBlocking`) and events (`cudaEventDisableTiming`) are created once outside capture.
///   2. `begin_fork(main_stream)` records `fork_event` on `main_stream` and waits on `aux_stream`.
///   3. Aux work is launched **aux-first** on `aux_stream()`, followed by `mark_aux_done()`.
///   4. Main-stream work runs concurrently on `main_stream`.
///   5. `join(main_stream)` waits on `join_event` on `main_stream` BEFORE HC combine / graph capture end.
///
/// Can either own its CUDA stream/events (`init()`) or borrow externally managed handles (`wrap(...)`, e.g. from
/// `slender::core::GraphRegistry::exec_context()`). Move-only.
class AuxStreamOverlap {
public:
    AuxStreamOverlap() = default;
    ~AuxStreamOverlap() { reset(); }
    AuxStreamOverlap(const AuxStreamOverlap&) = delete;
    AuxStreamOverlap& operator=(const AuxStreamOverlap&) = delete;
    AuxStreamOverlap(AuxStreamOverlap&& o) noexcept { *this = std::move(o); }
    AuxStreamOverlap& operator=(AuxStreamOverlap&& o) noexcept;

    /// Allocate an owned non-blocking aux stream + `cudaEventDisableTiming` fork/join events (call outside capture).
    /// `priority`: 0 for default stream flags, negative for higher priority, positive for lower priority (clamped).
    bool init(int priority = 0, std::string* err = nullptr);

    /// Construct a non-owning view around externally managed stream/events (e.g. `GraphExecContext`).
    static AuxStreamOverlap wrap(void* aux_stream, void* fork_event, void* join_event);

    void reset();

    bool available() const;
    bool pending() const { return pending_; }
    void* aux_stream() const { return aux_stream_; }
    void* fork_event() const { return fork_event_; }
    void* join_event() const { return join_event_; }

    /// Fork `aux_stream_` from `main_stream`. Returns true if forked; false falls back to `main_stream`.
    bool begin_fork(void* main_stream);

    /// Record `join_event_` on `aux_stream_` after launching aux-stream work.
    void mark_aux_done();

    /// Join `aux_stream_` back to `main_stream` (automatically records `join_event_` if not yet recorded).
    void join(void* main_stream);

    /// RAII guard guaranteeing a forked aux stream joins `main_stream` even on early return / exception.
    struct JoinGuard {
        AuxStreamOverlap* owner = nullptr;
        void* main_stream = nullptr;
        JoinGuard(AuxStreamOverlap* o, void* ms) : owner(o), main_stream(ms) {}
        ~JoinGuard() {
            if (owner && owner->pending()) owner->join(main_stream);
        }
        JoinGuard(const JoinGuard&) = delete;
        JoinGuard& operator=(const JoinGuard&) = delete;
    };

    /// Run `aux_fn` **aux-first** on `aux_stream_` overlapped with `main_fn` on `main_stream`, then join.
    /// Falls back cleanly to running `aux_fn(main_stream)` then `main_fn(main_stream)` when disabled/unavailable.
    template <typename AuxFn, typename MainFn>
    void overlap(void* main_stream, AuxFn&& aux_fn, MainFn&& main_fn) {
        const bool forked = begin_fork(main_stream);
        JoinGuard guard(this, main_stream);
        void* target = forked ? aux_stream_ : main_stream;
        aux_fn(target);
        if (forked) mark_aux_done();
        main_fn(main_stream);
        if (forked) join(main_stream);
    }

private:
    void* aux_stream_ = nullptr;
    void* fork_event_ = nullptr;
    void* join_event_ = nullptr;
    bool owns_ = false;
    bool pending_ = false;
    bool done_recorded_ = false;
};

/// Launch single-token `shared_expert` **aux-first** on `aux` (fork from `main_stream` -> launch on `aux.aux_stream()`
/// -> record done event). Caller launches routed MoE on `main_stream`, then calls `aux.join(main_stream)` before
/// `fused_gr_write_combine` / `moe_combine` (and before `cudaStreamEndCapture`).
/// Returns true if launched on `aux_stream`, false if executed inline on `main_stream`.
bool shared_expert_launch_aux(const uint8_t* x_q8_0, const uint8_t* x_q8k, const uint16_t* x_bf16,
                              const SForm& gate_form, const uint8_t* gate_codes, const float* gate_scales,
                              const float* gate_off, const SForm& up_form, const uint8_t* up_codes,
                              const float* up_scales, const float* up_off, const SForm& down_form,
                              const uint8_t* down_codes, const float* down_scales, const float* down_off,
                              const uint16_t* gate_inp_bf16, float* scratch, float* out, int64_t n_embd,
                              int64_t n_ff, int tpr, void* main_stream, AuxStreamOverlap& aux,
                              const float* x_f32 = nullptr, const NativeSharedWeights* native = nullptr,
                              float* raw_gate_out = nullptr
#if defined(SLENDER_HAVE_LORA)
                              , const slender::core::SharedExpertLora* lora = nullptr, float* lora_h = nullptr
#endif
);

/// Launch multi-token `shared_expert_multi` **aux-first** on `aux` (fork from `main_stream` -> launch on
/// `aux.aux_stream()` -> record done event). Caller launches routed MoE on `main_stream`, then calls
/// `aux.join(main_stream)` before `fused_gr_write_combine` / `moe_combine`.
/// Returns true if launched on `aux_stream`, false if executed inline on `main_stream`.
bool shared_expert_multi_launch_aux(int n_tok, const float* x, const uint16_t* x_bf16,
                                    const NativeSharedWeights& nw, const uint16_t* gate_inp_bf16,
                                    float* gate, float* up, float* g, float* out, int64_t n_embd,
                                    int64_t n_ff, void* main_stream, AuxStreamOverlap& aux,
                                    const void* x_q8_1_ready = nullptr, int lfuse = 0
#if defined(SLENDER_HAVE_LORA)
                                    , const slender::core::SharedExpertLora* lora = nullptr, float* lora_h = nullptr
#endif
);

/// Launch GDN `in_proj_ba` (`ssm_alpha` and `ssm_beta` BF16/F32 MMVF projections) **aux-first** on `aux` so it
/// overlaps with `attn_qkv` + causal conv on `main_stream`. Caller calls `aux.join(main_stream)` before GDN
/// recurrence. Returns true if launched on `aux_stream`, false if executed inline on `main_stream`.
bool in_proj_ba_launch_aux(const float* x, const uint16_t* w_alpha_bf16, const uint16_t* w_beta_bf16,
                           float* alpha_out, float* beta_out, int64_t n_embd, int64_t n_heads, int n_tok,
                           void* main_stream, AuxStreamOverlap& aux);

/// Generic **aux-first** launcher for custom `in_proj_ba` kernels (e.g. `fused_gdn_ab`).
/// Forks from `main_stream`, invokes `launch_fn(target_stream)`, records `join_event` when forked.
bool in_proj_ba_launch_aux(void* main_stream, AuxStreamOverlap& aux,
                           const std::function<void(void* stream)>& launch_fn);

}  // namespace slender::kernels
