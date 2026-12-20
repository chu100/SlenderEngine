#pragma once
// MiniCPM5 CUDA kernels: 100% pure Q8_0 primary, sm_80+ portable (Ada sm_89 & Blackwell sm_120),
// 0-ULP bit-exact M=1 vs M=2..8 decode/verify, CUDA-graph-capturable (zero host syncs),
// plus grouped Q8_0 INT8 Tensor-Core MoE & dense prefill.

#include <cstddef>
#include <cstdint>

#if !defined(SLENDER_USE_HIP)   // HIP: cudaStream_t is hipStream_t (hip_compat/cuda_runtime.h)
struct CUstream_st;
typedef struct CUstream_st* cudaStream_t;
#endif

namespace slender::mcpm5gpu {

// ---------------------------------------------------------------------------------------------------------------
// Exact MiniCPM5 dimensions & GGML Q8_0 / Q8_1 block geometry
// ---------------------------------------------------------------------------------------------------------------
constexpr int kNE = 2048;
constexpr int kNH = 32;
constexpr int kNKVH = 2;
constexpr int kHD = 128;
constexpr int kNQ = kNH * kHD;                // 4096
constexpr int kNKV = kNKVH * kHD;             // 256
constexpr int kQPerKV = kNH / kNKVH;          // 16
constexpr int kNFFDense = 8192;
constexpr int kNFFExp = 512;
constexpr int kNExp = 160;
constexpr int kTopK = 16;
constexpr float kRopeTheta = 5000000.0f;
constexpr float kRmsEps = 1e-6f;
constexpr float kRouteScale = 3.66f;
constexpr int kVocab = 130560;

constexpr int kQ8BlockElems = 32;
constexpr int kQ8BlockBytes = 34;             // __half d + int8_t qs[32]
constexpr int kQ81BlockBytes = 36;            // __half d + __half s + int8_t qs[32]
constexpr int kKvHeadBytes = (kHD / 32) * 34; // 136 B per KV head
constexpr int kKvRowBytes = (kNKV / 32) * 34; // 272 B per KV row (17 x 16B, 16B-aligned)

constexpr int kFlashSplitKeys = 512;
constexpr int kFlashMaxSplits = 64;
constexpr int kFlashTile = 256;

constexpr int kMaxSegs = 6;

struct OutSeg {
    float* dst = nullptr; // [ncols][rows] row-major FP32 output buffer
    int row0 = 0;         // starting row inside the weight matrix
    int rows = 0;         // number of rows in this segment
};

// ---------------------------------------------------------------------------------------------------------------
// Geometry & scratch sizing helpers
// ---------------------------------------------------------------------------------------------------------------
constexpr size_t q8_0_row_bytes(int K) noexcept {
    return static_cast<size_t>(K / kQ8BlockElems) * kQ8BlockBytes;
}

constexpr size_t q8_1_bytes(int K, int ncols) noexcept {
    return static_cast<size_t>(K / kQ8BlockElems) * kQ81BlockBytes * static_cast<size_t>(ncols);
}

int flash_decode_splits(int64_t n_k) noexcept;
size_t flash_decode_partial_bytes(int n_splits, int ncols) noexcept;
size_t moe_q8_decode_scratch_bytes(int max_ncols) noexcept;
size_t moe_any_decode_scratch_bytes(int max_ncols) noexcept;
size_t moe_q8_prefill_scratch_bytes(int max_ncols) noexcept;
size_t q8_act_bytes(int ncols, int K) noexcept;

/// Pre-load CUDA module & configure dynamic SMEM attributes at model open (outside CUDA graphs).
void mcpm5_kernels_warmup();

/// Returns true if the current CUDA device supports sm_80+ Tensor-Core PTX kernels (Ampere/Ada/Blackwell)
/// and Tensor-Core execution is not disabled (returns false on sm_75 Turing / GTX 16xx / T-series / SLENDER_MCPM5_NO_TC=1).
bool mcpm5_device_has_sm80_tc() noexcept;

/// Returns true if the current CUDA device is a known non-TC Turing GPU (GTX 16xx, Quadro T400..T2000) or cc < 75.
bool mcpm5_device_no_tensor_cores() noexcept;

// ---------------------------------------------------------------------------------------------------------------
// 1. Embedding gather (Q8_0 fast path + general multi-quant support for all 25 GGML types)
// ---------------------------------------------------------------------------------------------------------------
void embed_rows_q8_0(const void* tok_embd_q8, const int32_t* d_toks, float* out,
                     int ncols, int K, cudaStream_t s);

void embed_rows_any(uint32_t type, size_t row_bytes, const void* tok_embd, const int32_t* d_toks,
                    float* out, int ncols, int K, cudaStream_t s);

/// Dequantize `n_elems` contiguous values of any supported GGML type to FP16 or FP32 on device.
void dequant_to_f16_any(uint32_t type, const void* src, int64_t n_elems, uint16_t* dst_f16, cudaStream_t s);
void dequant_to_f32_any(uint32_t type, const void* src, int64_t n_elems, float* dst_f32, cudaStream_t s);

/// Vectorized FP32 -> FP16 conversion (`n_elems` elements).
void f32_to_f16(const float* src, uint16_t* dst, int64_t n_elems, cudaStream_t s);

// ---------------------------------------------------------------------------------------------------------------
// 2. RMSNorm (row-invariant M=1..N; optional fused Q8_1 output for decode/verify)
// ---------------------------------------------------------------------------------------------------------------
void rmsnorm_f32(const float* x, const float* w, float* out,
                 int ncols, int K, float eps, cudaStream_t s);

void rmsnorm_f32_q8_1(const float* x, const float* w, float* out_f32, void* out_q8_1,
                      int ncols, int K, float eps, cudaStream_t s);

// ---------------------------------------------------------------------------------------------------------------
// 3. Activation quantization to standard GGML block_q8_1 (36 B: half d, half s, int8_t qs[32])
// ---------------------------------------------------------------------------------------------------------------
void quantize_q8_1(const float* x, void* xq, int ncols, int K, cudaStream_t s);

// ---------------------------------------------------------------------------------------------------------------
// 4. Row-invariant Q8_0 x Q8_1 dp4a GEMV (0-ULP bit-exact M=1 vs M=2..8) + fused multi-segment & deinterleave
// ---------------------------------------------------------------------------------------------------------------
void gemv_q8_multi(const void* W_q8, const void* xq, float* y,
                   int nrows, int K, int ncols, cudaStream_t s);

void gemv_q8_multi_segs(const void* W_q8, const void* xq, const OutSeg* segs, int n_segs,
                        int nrows, int K, int ncols, cudaStream_t s);

/// Multi-quant row-invariant decode/verify GEMV for any of the 25 GGML quant types (0-ULP bit-exact M=1 vs M=2..8).
/// Routes `Q8_0` to `gemv_q8_multi`, K/I/legacy/NVFP4 quants to `native_mmvq`/`iq_mmvq`, MXFP4 to native dp4a,
/// and F32/F16/BF16 to exact FP32 (when `x_f32 != nullptr`) or Q8_1 dot.
void gemv_any_multi(uint32_t type, const void* W, size_t row_bytes,
                    const void* xq, const float* x_f32, float* y,
                    int nrows, int K, int ncols, cudaStream_t s);

/// Deinterleave fused Q|K|V|gate `[ncols][8704]` (`Q[4096] | K[256] | V[256] | gate[4096]`).
void deinterleave_qkvg(const float* qkvg, float* q, float* k, float* v, float* gate,
                       int ncols, cudaStream_t s);

// ---------------------------------------------------------------------------------------------------------------
// 5. Fused NeoX RoPE (pairs (d, d+64), theta=5e6) on Q & K + direct Q8_0 store of K & V into KV cache
//    CUDA-graph-capturable: reads `*d_pos0` on device when `d_pos0 != nullptr`, else host `pos0`.
// ---------------------------------------------------------------------------------------------------------------
void neox_rope_kv_store_q8(float* q, const float* k_in, const float* v_in,
                           void* k_cache, void* v_cache,
                           int ncols, int64_t pos0, const int32_t* d_pos0,
                           float rope_theta, cudaStream_t s);

// ---------------------------------------------------------------------------------------------------------------
// 6. Row-invariant GQA 16:1 Split-K FlashDecoding over Q8_0 KV (0-ULP bit-exact M=1 vs M=2..8)
//    Fuses `out * sigmoid(gate)` in epilogue (when `gate != nullptr`) and optional direct `out_q8_1` quantize.
//    `out_f32` and/or `out_q8_1` may be non-null; `partial_buf` is required when `n_splits > 1`.
// ---------------------------------------------------------------------------------------------------------------
void gqa_flash_decode_q8(const float* q, const void* k_cache, const void* v_cache,
                         const float* gate, float* out_f32, void* out_q8_1,
                         void* partial_buf, int ncols, int64_t pos0,
                         const int32_t* d_pos0, int n_splits, cudaStream_t s);

// ---------------------------------------------------------------------------------------------------------------
// 7. Sigmoid Top-K Router (FP32 logits = w_router @ x, probs = sigmoid(logits), sel = probs + exp_probs_b,
//    deterministic tie-break lower id, gather unbiased probs, optional norm / max(sum, 2^-14), * route_scale).
//    Outputs `ids_out` & `wts_out` are token-major `[ncols][top_k]`. Works for both decode (1..8) & prefill.
// ---------------------------------------------------------------------------------------------------------------
void router_sigmoid_topk16(const float* x, const float* w_router, const float* exp_probs_b,
                           int32_t* ids_out, float* wts_out,
                           int ncols, int n_exp, int top_k,
                           float route_scale, bool norm_w, cudaStream_t s);

// ---------------------------------------------------------------------------------------------------------------
// 8. Elementwise SwiGLU, residual add, and deterministic argmax
// ---------------------------------------------------------------------------------------------------------------
void swiglu_mul(const float* gate, const float* up, float* out, int n_elem, cudaStream_t s);
void swiglu_mul_q8_1(const float* gate, const float* up, void* out_q8_1,
                     int ncols, int n_ff, cudaStream_t s);
void add_inplace(float* dst, const float* src, int n_elem, cudaStream_t s);
void argmax_rows(const float* logits, int32_t* out_ids, int ncols, int vocab, cudaStream_t s);

// ---------------------------------------------------------------------------------------------------------------
// 9. Grouped Q8_0 MoE Decode & Verify (M=1..8, 0-ULP bit-exact M=1 vs M=2..8, CUDA-graph-capturable, 0 host syncs)
//    Accepts per-expert device pointer arrays `*_ptrs[160]` (e.g. ExpertCache VRAM/UVA pointers) OR contiguous
//    `*_base` + `*_stride` when `*_ptrs == nullptr`.
//    `ids` / `wts` are token-major `[ncols][16]`. `shared_out`, `resid`, and `d_hits` are optional (may be nullptr).
//    `out` may alias `resid`. `scratch` must have >= `moe_q8_decode_scratch_bytes(ncols)` bytes.
// ---------------------------------------------------------------------------------------------------------------
void moe_q8_decode_verify(const uint8_t* const* gate_ptrs, const void* gate_base, size_t gate_stride,
                          const uint8_t* const* up_ptrs, const void* up_base, size_t up_stride,
                          const uint8_t* const* dn_ptrs, const void* dn_base, size_t dn_stride,
                          const int32_t* ids, const float* wts, const void* x_q8_1,
                          const float* shared_out, const float* resid, float* out,
                          uint32_t* d_hits, void* scratch, size_t scratch_sz,
                          int ncols, cudaStream_t s);

/// Multi-quant grouped MoE Decode & Verify supporting arbitrary mixed `(gate_type, up_type, dn_type)` across all
/// 25 GGML quant types (0-ULP bit-exact M=1 vs M=2..8, CUDA-graph-capturable, 0 host syncs, sm_75..sm_120).
/// Delegates directly to `moe_q8_decode_verify` when all three types are `Q8_0 (8)`.
void moe_any_decode_verify(uint32_t gate_type, size_t gate_row_bytes,
                           const uint8_t* const* gate_ptrs, const void* gate_base, size_t gate_stride,
                           uint32_t up_type, size_t up_row_bytes,
                           const uint8_t* const* up_ptrs, const void* up_base, size_t up_stride,
                           uint32_t dn_type, size_t dn_row_bytes,
                           const uint8_t* const* dn_ptrs, const void* dn_base, size_t dn_stride,
                           const int32_t* ids, const float* wts, const void* x_q8_1,
                           const float* shared_out, const float* resid, float* out,
                           uint32_t* d_hits, void* scratch, size_t scratch_sz,
                           int ncols, cudaStream_t s);

/// Prefill MoE planner + FP16 gather/SwiGLU/scatter/combine helpers (used by multi-quant & sm_75 cuBLAS MoE prefill).
void moe_plan_160(const int32_t* ids, int ncols,
                  int32_t* bounds, int32_t* tile_off, int32_t* tok_idx, int32_t* dst_ids, cudaStream_t s);
void moe_gather_f16_rows(const uint16_t* x_f16, const int32_t* tok_idx, int b0, int cnt, int K,
                         uint16_t* dst_f16, cudaStream_t s);
void moe_swiglu_split_to_f16(const float* gu_f32, uint16_t* h_f16, int cnt, int n_ff, cudaStream_t s);
void moe_scatter_f32_to_f16_parts(const float* src_f32, const int32_t* dst_ids, int b0, int cnt, int K,
                                  uint16_t* parts_f16, cudaStream_t s);
void moe_combine_f16_rank16(const uint16_t* parts_f16, const float* wts,
                            const float* shared_out, const float* resid, float* out,
                            int ncols, cudaStream_t s);

/// Commit expert hit counts strictly for `n_accepted` verified tokens across `n_managed` cached MoE layers.
/// `ids_all` holds `[n_managed][layer_ids_stride]` token-major router IDs; if `layer_ids_stride <= 0`, defaults to
/// `n_accepted * top_k`. `hits_ptrs[m]` may be nullptr (skipped).
void verify_commit_hits(const int32_t* ids_all, uint32_t* const* hits_ptrs,
                        int n_managed, int n_accepted, int top_k, cudaStream_t s,
                        int layer_ids_stride = 0);

// ---------------------------------------------------------------------------------------------------------------
// 10. Grouped Q8_0 INT8 Tensor-Core MoE Prefill (sm_80+ portable, 0 host syncs, <= 48 KiB SMEM, STACK: 0)
//     `ids` / `wts` are token-major `[ncols][16]`. `shared_out` and `resid` are optional; `out` may alias `resid`.
//     `scratch` must have >= `moe_q8_prefill_scratch_bytes(ncols)` bytes.
// ---------------------------------------------------------------------------------------------------------------
void moe_q8_prefill_grouped(const uint8_t* const* gate_ptrs, const void* gate_base, size_t gate_stride,
                            const uint8_t* const* up_ptrs, const void* up_base, size_t up_stride,
                            const uint8_t* const* dn_ptrs, const void* dn_base, size_t dn_stride,
                            const int32_t* ids, const float* wts, const float* x,
                            const float* shared_out, const float* resid, float* out,
                            void* scratch, size_t scratch_sz,
                            int ncols, cudaStream_t s);

// ---------------------------------------------------------------------------------------------------------------
// Dense Prefill Direct Q8_0 INT8 Tensor-Core GEMM helpers (sm_80+ portable, zero BF16 dequant, zero extra VRAM)
// ---------------------------------------------------------------------------------------------------------------
void quantize_q8_act(const float* x, void* act_buf, int ncols, int K, cudaStream_t s);
void rmsnorm_quantize_q8_act(const float* x, const float* w, float eps, void* act_buf,
                             int ncols, int K, cudaStream_t s);
void swiglu_mul_q8_act(const float* gate, const float* up, void* act_buf,
                       int ncols, int n_ff, cudaStream_t s);
void gemm_q8_0_multi(const void* w_q8, const void* act_buf, int ncols, int nrows, int K,
                     const OutSeg* segs, int n_segs, cudaStream_t s);

inline void gemm_q8_0(const void* w_q8, const void* act_buf, float* y,
                      int ncols, int nrows, int K, cudaStream_t s) {
    OutSeg seg{y, 0, nrows};
    gemm_q8_0_multi(w_q8, act_buf, ncols, nrows, K, &seg, 1, s);
}

}  // namespace slender::mcpm5gpu
