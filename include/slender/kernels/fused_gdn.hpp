// include/slender/kernels/fused_gdn.hpp - plan v0.3 P3: the gated delta-net step and its output norm in ONE kernel.
//
// The native step (after llama.cpp's gated_delta_net.cu) gives each warp one (head, column) and strides its 32
// lanes over the 128 ROWS of the state, which is stored `[row][head][col]`: every lane's load is 24.5 KB from its
// neighbour's, so each 32 B sector delivers 4 useful bytes - 47.6 us per layer for 6.3 MB of state traffic.  Here a
// block owns one whole head, its 512 threads are (row group of 32, column), and a row's 128 columns are one
// contiguous 512 B load.  With the head in one block, the per-head RMS norm, the norm weight and the sigmoid(z)
// gate of `gdn_out_norm` run in the same kernel.
//
//   S <- g S + k (beta (v - g S^T k))^T      (g = exp(gate[head]), per value head; q/k shared by h_v / h_k heads)
//   o  = (S^T q) / sqrt(128)
//   y  = rmsnorm(o) * gamma * sigmoid(z)
#pragma once

#include <cstdint>

namespace slender::kernels {

/// The 4-tap causal conv + SiLU over all `channels` (history is `[channel][3]`, updated), then the L2 norm of
/// each of the first `qk_heads` 128-channel heads (q then k), eps as the native `l2_norm` (x / sqrt(sum + eps)).
/// One block per 128-channel head; replaces conv_silu + two l2_norm launches.
void fused_gdn_conv_l2(float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, void* stream);

/// alpha and beta, both `(h_v, n_embd)` BF16 against the FP32 activation, with their epilogues:
/// gate = softplus(alpha + dt) * ssm_a,  beta = sigmoid(beta).  One warp per row; replaces two MMVF launches and
/// two elementwise kernels.
void fused_gdn_ab(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, void* stream);

void fused_gdn_step_norm(float* state, const float* q, const float* k, const float* v, const float* gate,
                         const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k, int h_v,
                         void* stream, bool state_bf16 = false);

/// The same step with the SiLU output gate, y = rmsnorm(o) * gamma * silu(z): Qwen3.6-35B-A3B's (qwen35moe) GDN
/// (CUDA / HIP; the SYCL port has no qwen35moe path).
void fused_gdn_step_norm_silu(float* state, const float* q, const float* k, const float* v, const float* gate,
                              const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k,
                              int h_v, void* stream, bool state_bf16 = false);

/// cake_gdn register-direct decode: uint4 16B vectorized BF16 (or float4 FP32) loads/stores with L2 prefetching
/// and warp-shuffle RMS norm (no 4th block barrier). All recurrence math and accumulators stay strictly FP32.
void fused_gdn_step_norm_regdirect(void* state, const float* q, const float* k, const float* v, const float* gate,
                                   const float* beta, const float* z, const float* gamma, float eps, float* y,
                                   int h_k, int h_v, void* stream, bool state_bf16 = false, bool silu = false);

// ---- ReplaySSM: 16-step lazy state flush for solo non-MTP decode ----

inline constexpr int kReplaySsmMaxSteps = 16;

/// Per-layer tiny device scratch buffer for ReplaySSM lazy state flush.
/// Accumulates per-step (k_norm, corr, gate) vectors for up to `max_steps` (default 16) decode steps so the
/// recurrent matrix S stays read-only in HBM until `fused_gdn_replay_flush`, cutting GDN HBM traffic by ~44%.
struct ReplaySsmBuf {
    float* k_buf = nullptr;      ///< [max_steps, h_k, 128] FP32 L2-normalized k vectors
    float* corr_buf = nullptr;   ///< [max_steps, h_v, 128] FP32 delta/correction vectors
    float* gate_buf = nullptr;   ///< [max_steps, h_v]      FP32 raw pre-exp log-decay gates
    int h_k = 0;
    int h_v = 0;
    int max_steps = kReplaySsmMaxSteps;
};

/// Total device bytes needed for ONE layer's ReplaySsmBuf (256-byte aligned).
uint64_t replay_ssm_buf_bytes(int h_k, int h_v, int max_steps = kReplaySsmMaxSteps);
/// Carves `base` (DEVICE memory) into `buf`. Returns bytes used.
uint64_t replay_ssm_buf_init(int h_k, int h_v, void* base, ReplaySsmBuf& buf,
                             int max_steps = kReplaySsmMaxSteps);

/// ReplaySSM decode step (`0 <= step_idx < buf.max_steps`): reads `state` (S_0) read-only, applies exact
/// rank-`step_idx` correction from `buf`, appends `(k, corr, gate)` to slot `step_idx`, and writes normed `y`.
void fused_gdn_replay_step(const void* state, ReplaySsmBuf buf, int step_idx, const float* q, const float* k,
                           const float* v, const float* gate, const float* beta, const float* z, const float* gamma,
                           float eps, float* y, int h_k, int h_v, void* stream, bool state_bf16 = false,
                           bool silu = false);

/// ReplaySSM batched rank-R flush (`0 <= n_steps <= buf.max_steps`): folds all `n_steps` accumulated outer
/// products into `state` (S_0 -> S_{n_steps}) in ONE read+write pass with zero intra-loop barriers.
/// If `n_steps_dev != nullptr`, reads the step count from device memory (CUDA-Graph capturable).
void fused_gdn_replay_flush(void* state, ReplaySsmBuf buf, int n_steps, void* stream, bool state_bf16 = false,
                            const int32_t* n_steps_dev = nullptr);

/// Item D6-b: True when fused_gdn_qkv_z_q8_0 supports (n_in, ncols): n_in in {2048, 2560}, 1 <= ncols <= 8.
bool fused_gdn_qkv_z_q8_0_supported(int n_in, int ncols) noexcept;

/// Item D6-b: Fused GDN attn_qkv + attn_gate (z) Q8_0 x Q8_1 multi-output GEMV in ONE persistent kernel launch.
/// Loads shared Q8_1 activations `x_q8_1` ([ncols, n_in/32] blocks) once per CTA into bank-conflict-free shared memory
/// (no native_q8_1_interleave launch) and computes both `qkv_out` ([ncols, n_qkv]) and `z_out` ([ncols, n_z]) with the
/// exact 0-ULP bitwise virtual-warp accumulation and warp-XOR reduction order of native_q8_0_mmvq / native_mmvq_il.
/// 100% CUDA-Graph capture safe, 0 B register spills on sm_86/sm_89/sm_120.
void fused_gdn_qkv_z_q8_0(const void* w_qkv, const void* w_z, const void* x_q8_1,
                          float* qkv_out, float* z_out,
                          int n_in, int n_qkv, int n_z, int ncols, void* stream);

}  // namespace slender::kernels
