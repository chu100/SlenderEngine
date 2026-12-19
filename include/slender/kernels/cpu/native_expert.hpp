// include/slender/kernels/cpu/native_expert.hpp - plan v0.3 P6: one routed expert in its GGUF form on the CPU.
//
// The IQ2_XS / IQ3_XXS model files keep their experts in i-quant formats (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
// IQ3_S gate/up; Q2_0 or IQ4_NL down) whose values cannot be re-expressed in the Q2_0 pack form.  A native expert
// blob is the three GGUF slices back to back, [gate rows | up rows | down rows]. Activations use the weight type's
// ggml `vec_dot_type`; dispatch selects a format-specific kernel or ggml's per-token dot. The arithmetic mode
// controls whether grouping tokens may change the selected row arithmetic.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace slender::kernels::cpu {

/// Bytes of the largest quantized or raw FP32 activation any native layer uses (up to 4096 FP32 values for
/// EXL3: 16384 B; up to 2816 values as Q8_K + Q8_0 dual buffers: ~6272 B, 64B aligned).
inline constexpr size_t kNativeActBytes = 16384;
/// Bytes of the largest quantized or raw FP32 down activation (up to kNativeFFMax = 1024 FP32 values for
/// EXL3: 4096 B; 704 values as Q8_1: 792 B; 640 as Q8_K: 876 B, 64B aligned).
inline constexpr size_t kNativeHBytes = 4096;
/// Largest expert intermediate width supported by `ExpertPool::run_split_multi_native` (Qwen4: 640, Gemma 4: 704).
inline constexpr int kNativeFFMax = 1024;

/// Arithmetic fixed for one pool batch. WindowInvariant preserves the legacy singleton result at every width.
enum class NativeArithmetic { Default, WindowInvariant };

/// One layer's native expert geometry.
struct NativeFmt {
    int gu_type = -1, up_type = -1, d_type = -1;  ///< ggml types of gate, up (defaults to gu_type), and down
    int gu_act = -1, up_act = -1, d_act = -1;     ///< their vec_dot_type (the activation formats)
    int64_t n_embd = 0, n_ff = 0;
    size_t gu_row = 0, up_row = 0, d_row = 0;     ///< bytes per weight row (gate, up, down)
    size_t up_off = 0, down_off = 0;              ///< inside the blob
    size_t bytes = 0;                             ///< the whole blob
    size_t act_bytes = 0, h_bytes = 0;            ///< quantized activation sizes (n_embd of gu_act, n_ff of d_act)
    size_t up_act_off = 0, up_act_bytes = 0;      ///< byte offset & size of up's activation in kNativeActBytes (0 = shared)
    bool mixed_gu() const noexcept { return up_type >= 0 && up_type != gu_type; }
    int eff_up_type() const noexcept { return up_type >= 0 ? up_type : gu_type; }
    int eff_up_act() const noexcept { return up_act >= 0 ? up_act : gu_act; }
    size_t eff_up_row() const noexcept { return up_row ? up_row : gu_row; }
    /// NVFP4 (ggml type 40) only: the blob ends with {s_gate, s_up, s_down, 0} at this offset, the per-expert
    /// weight_scale_2 the block format has no room for (tools/iq_pack.py). 0 = no tail. Each scale goes on its own
    /// projection's FP32 output: gate * s_gate, up * s_up, down * s_down. Do not fold s_down into up: the hidden
    /// drops to ~1e-5 and its q8 block scale becomes an FP16 subnormal (expert error 2-12% instead of 1.1%).
    size_t tail_off = 0;
    /// prism.hadamard (hadamard.hpp): the experts of this layer are stored in a rotated basis, and
    /// native_quant_act / native_quant_h apply y = H_block (signs * x) before quantizing.  had_block 0 = none.
    int had_block = 0;
    bool had_gu = false, had_d = false;
    int layer = -1;                     ///< the layer this format belongs to (set by expert_layout_load; SLENDER_ACT_DUMP only)
    const float* gu_signs = nullptr;    ///< n_embd signs for x (nullptr: identity)
    const float* d_signs = nullptr;     ///< n_ff signs for h (nullptr: identity)
    /// MM2b: the hidden activation, 0 = SwiGLU silu(g) * u, 1 = GeGLU gelu(g) * u (ggml's tanh GELU; Gemma 4).
    /// act 1 takes ggml-cpu's per-token dot in native_gu_rows (the multi-token kernels apply SwiGLU themselves).
    int act = 0;
};
constexpr int kNvfp4Type = 40;
constexpr size_t kNvfp4Tail = 16;

/// Whether this build has the ggml-cpu path.
bool native_experts_available() noexcept;
/// Fills `f` for a layer; false (with a reason) when ggml-cpu has no dot product for a type.
bool native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err);
bool native_fmt(int gate_type, int up_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err);

/// x (n_embd floats) -> the gate/up activation (act_bytes), rotated first when the layer is Hadamard-folded.
void native_quant_act(const NativeFmt& f, const float* x, void* dst);
/// h (n_ff floats) -> the down activation (h_bytes), rotated first when the layer is Hadamard-folded.
void native_quant_h(const NativeFmt& f, const float* h, void* dst);

/// From how many tokens native_gu_rows gives this gate/up type to a multi-token kernel (#152; ggml-cpu's per-token dot
/// below that).  1: a token's rows are the same alone and in any group.
int native_gu_mt_min(int gu_type);
/// ff[t][r] = silu(gate_r . a[t]) * (up_r . a[t]) for rows r in [r0, r1), `nt` tokens.
void native_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                    int r0, int r1);
/// out[t][r] = down_r . hq[t] for rows r in [r0, r1).
void native_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out,
                      int r0, int r1);

/// Same per-token result as the corresponding legacy nt=1 call on this build and CPU.
/// Kernels that already satisfy this contract retain their grouped execution.
void native_gu_rows_invariant(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt,
                              float* const* ff, int r0, int r1);
void native_down_rows_invariant(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt,
                                float* const* out, int r0, int r1);

}  // namespace slender::kernels::cpu
