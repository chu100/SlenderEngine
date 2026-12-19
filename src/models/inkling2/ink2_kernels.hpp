// src/models/inkling2/ink2_kernels.hpp - the Inkling 2 CUDA kernel surface (MR-7a, extended by MR-7b).
//
// Every entry point here is one launch on the caller's stream; none allocates, and none waits.  Pointers are device
// pointers unless a parameter's name says otherwise.  The arithmetic is the host forward's (`namespace ink2` in
// inkling2.cu), because that forward is the verified reference - so each kernel carries the conventions the host code
// documents:
//
//   * **Weights** are the GGUF bytes, untouched: a row of `n_in` values in `W[out][in]` order, `n_in` contiguous.
//     NVFP4 (type 40) is 64 values per 36-byte block: four UE4M3 sub-block scales, then 32 bytes of E2M1 codes (8 low
//     nibbles, then 8 high).  The decoder is the host's `dequant_nvfp4`, value for value.
//   * **Activations** are FP32 columns, `X[in][token]` (column-per-token, like the host `M`).
//   * **The routed experts' per-expert scale** (`*_exps.scale`, FP32, one value per expert) is applied *after* the
//     GEMV and before the activation, exactly where the host applies it.  Layers 20..23 carry no scale tensor.
//   * **Situ** is `beta * tanh(g / beta) * sigmoid(g) * (lb * tanh(u / lb))` with beta 4, lb 25 (`act=2` in the native
//     expert kernels' vocabulary).  It is NOT SwiGLU.
//
// MR-7b changes no arithmetic and adds:
//   * **KV modes** (`KvMode`): f32, Q8_0, Q4_0.  The score and the weighted sum dequantize on read, so one attention
//     kernel runs for every mode; only the storage rounding differs.
//   * **Accumulator width** (`set_acc_double`): the host's `double` (the oracle) or FP32 (the default; AD104 runs FP64
//     at 1/64 of FP32, which is what made MR-7a's step 4.7 s).
//   * **Tiled attention**: above `kAttnSinglePass` keys the single-pass shared-memory softmax does not fit, so
//     `attention_n` switches to a tiled online softmax with the same sink convention.  At or below it the MR-7a kernel
//     runs, so every existing gate stays bit-identical.
//   * **Grouped expert jobs**: `moe_experts_jobs` takes any number of (token, expert) jobs in one launch, and
//     `moe_build_jobs` builds them from the router on the device (no host round trip in a step).
//   * **Prefill widths**: the GEMV, the MoE and the elementwise kernels take `ncols` up to 4,096.
//
// MR-7b.2 P3a (`StepArgs`, `tau_scale`'s / `attention_n`'s device position):
//
// **A CUDA graph re-reads its input BUFFERS at replay but never its kernel ARGUMENTS** (`core/graph.hpp` NOTE 2, which
// measured it).  So every value that changes between two steps of one captured decode is data in a device buffer:
// `StepArgs` holds the position, and the kernels that used to take `base` as a host argument read it from there when
// (and only when) the caller passes the pointer.  The eager path passes `nullptr` and its host value exactly as before,
// so prefill, the MR-6/MR-7b gates and `SLENDER_INK2_NO_GRAPH=1` are untouched - the two paths compute the same `pos`.
//
// The position is not the only thing a captured body cannot ask the host: `attention_n` used to size the single-pass
// kernel's shared memory from a host read-back of the position, which is illegal inside a capture (a
// `cudaMemcpyAsync` + synchronize cannot be recorded).  Its capture-path arguments therefore state the kernel and the
// shared-memory size the body was captured with, and the graph's position bucket guarantees a replay never lands
// outside them.
#pragma once

#include <cstddef>
#include <cstdint>

#if !defined(SLENDER_USE_HIP)   // HIP: cudaStream_t is hipStream_t (hip_compat/cuda_runtime.h)
struct CUstream_st;
typedef struct CUstream_st* cudaStream_t;
#endif

namespace slender::ink2gpu {

// ---------------------------------------------------------------------------------------------------------------
// Shapes and constants, mirroring namespace ink2's.
// ---------------------------------------------------------------------------------------------------------------
constexpr int NE = 2304;          ///< embedding width
constexpr int NHEADS = 24;
constexpr int NKVH = 8;
constexpr int HD = 128;
constexpr int NCONV = 4;
constexpr int NPHYS = 24;
constexpr int CORE0 = 6, CORE1 = 18;
constexpr int NPASS = 3;
constexpr int NEXP = 128, TOPK = 8;
constexpr int NFF = 1152;
constexpr int RELLEN = 16, RELEXT = 1024;
constexpr int N_VOCAB_UNPADDED = 200058;
constexpr int NLOG = NPHYS + (NPASS - 1) * (CORE1 - CORE0);   ///< 48 logical applications
constexpr int KVROW = NKVH * HD;
constexpr int WINDOW = RELEXT;
/// MR-7c P7b: SWA ring holds WINDOW + 8 cells (1032) so batched M=1..8 verify never overwrites any cell in
/// [pos0 - RELEXT + 1 .. pos0] before col 0 attends, and rejected drafts never alias committed history!
constexpr int kSwaRing = WINDOW + 8;

constexpr float QKCLIP = 22.627416997969522f;
constexpr float RELCLIP = 8.0f;
constexpr float WSCALE = 8.0f;
constexpr float SITU_BETA = 4.0f;
constexpr float SITU_LB = 25.0f;
constexpr float SOFTCAP = 30.0f;
constexpr float EPS = 1e-6f;
/// the full-attention layers' log-scaled positions (the GGUF's log_scale_floor / log_scale_alpha)
constexpr int TAU_FLOOR = 8192;
constexpr float TAU_ALPHA = 0.1f;

// ---------------------------------------------------------------------------------------------------------------
// MR-7b.2 P3a: the per-step arguments a captured decode reads from DEVICE memory.
//
// A CUDA graph bakes its kernel arguments at capture (core/graph.hpp NOTE 2).  A decode step is the same 48
// applications at a different position every token, so the one number that has to move is the position - and it moves
// as data.  This struct is one small device allocation, written once a step with a `cudaMemcpyAsync` on the same stream
// the graph replays on (so the write is ordered before the replay without a host round trip); the kernels below read
// `pos` from it instead of from their argument list when the caller passes one.
//
// The layout is deliberately open-coded (`int32_t` and `float` only) so it can be `cudaMemcpy`'d from a host mirror and
// so a P3b/P7 batch width only has to extend it: `ncols` and `slot0` are already here for that.
// ---------------------------------------------------------------------------------------------------------------
struct StepArgs {
    int32_t pos;     ///< the first column's absolute position (what `base` used to be)
    int32_t ncols;   ///< the columns this replay covers (1 for decode; the batch width in P3b/P7)
    int32_t slot0;   ///< the first slot the replay writes (the 36-slot core uses 0; P3b's batching may stride it)
    int32_t pad;     ///< keeps the struct 16 bytes: one aligned store a step
};

/// ggml type ids
bool type_supported(int ggml_type) noexcept;
size_t row_bytes(int ggml_type, int64_t n) noexcept;
int block_elems(int ggml_type) noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Process-wide switches, set once at open before any launch.
// ---------------------------------------------------------------------------------------------------------------
/// false (default): FP32 accumulators.  true: the host forward's `double` ones (the oracle).
void set_acc_double(bool on);
bool acc_double();

/// MR-7b.2 P2: `SLENDER_INK2_SCALAR_GEMV=1` keeps the exact per-element `row_at` loop in the single-token GEMV and the
/// routed-expert kernels, i.e. the path before P2 vectorized the decoders.  Default off (the vectorized decoders run).
/// It exists so a parity gate can compare the two on the same binary, and so a type whose vectorized body is ever
/// doubted has a reference one env switch away.  The scalar loop remains the fallback for any type without a vector
/// body either way, so no type is ever left uncovered.
void set_scalar_gemv(bool on);
bool scalar_gemv();
/// MR-7c P8: `SLENDER_INK2_NVFP4_REF=1` forces the unfused FP32 reference decode path (Q-STD oracle).
void set_nvfp4_ref(bool on);
bool nvfp4_ref();

constexpr int KV_MODE_F32 = 0, KV_MODE_Q8 = 1, KV_MODE_Q4 = 2, KV_MODE_NVFP4 = 4;
/// "f32" / "q8_0" / "q4_0" -> the mode, or -1
int kv_mode_from_name(const char* name);
/// bytes of one cache row (one position) of `rows` values in `mode`
size_t kv_row_bytes(int mode, int rows) noexcept;
/// bytes of a whole cache of `cap` rows
size_t kv_bytes(int mode, int rows, int cap) noexcept;

// ---------------------------------------------------------------------------------------------------------------
// M2: the launch counter behind SLENDER_INK2_PROFILE=1.
//
// The ledger needs the *exact* number of kernel launches a decode step issues, and a hand-kept tally at the call sites
// would drift the first time someone adds a kernel.  Instead every launcher in ink2_kernels.cu bumps this counter at
// the top of its own body (one place each), and the profile prints the delta a step.  `ink2_launch()` is a branch on a
// process-wide bool: when profiling is off it is one predictable test and a not-taken branch, no clock, no allocation,
// no change to any launch or to any argument - so a default-off run is bit-identical to the build before it.
// `ink2_launch_count()` is read once a step by the profile only.
// ---------------------------------------------------------------------------------------------------------------
void ink2_launch() noexcept;
uint64_t ink2_launch_count() noexcept;
/// MR-7b.2 P3a: the same counter, ALWAYS incremented (no profile switch).  A capture-path step issues its kernels once
/// at capture and then only `cudaGraphLaunch`, so the per-step launch count a gate reports has to come from the graph's
/// node count - and the eager launches outside the graphs (the pinned layers, the prelude) from this counter's delta.
/// One add per launch, no clock, no allocation.
uint64_t ink2_launch_total() noexcept;
/// called once at open from the env (SLENDER_INK2_PROFILE); the launchers read the same flag
void set_ink2_profile(bool on);
bool ink2_profile() noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Elementwise
// ---------------------------------------------------------------------------------------------------------------
void rmsnorm(const float* x, const float* w, float* y, int ne0, int ncols, void* stream);
void rmsplain(const float* x, float* y, int ne0, int ncols, void* stream);
/// MR-7b.2 P2: `rmsnorm` (weighted when `w` is non-null) with the copy that follows it in the step, in ONE launch:
/// `y[i] = x[i] * inv * w[i]` straight into `y`.  Same arithmetic element for element, one store instead of two.
void rmsnorm_copy_into(float* y, const float* w, int ne0, int ncols, const float* x, void* stream);
/// the same into a strided destination: column `c` goes to `y + row0 + c * ystride` (the control's `cat`)
void rmsplain_into(float* y, int row0, int ystride, const float* x, int ne0, int ncols, void* stream);
void sigmoid_mul(float* y, const float* z, int n, void* stream);
void sigmoid(const float* x, float* y, int n, void* stream);
void softcap(float* y, int n, float cap, void* stream);
void l2clip(float* x, int rows, int ncols, int group, const float* scale, float threshold, void* stream);
void axpy(float* y, const float* x, float a, float b, int n, void* stream);
void add_inplace(float* y, const float* x, int n, void* stream);
void dequant_f32(int ggml_type, const void* src, float* dst, int64_t n, void* stream);
/// copy `rows` values of `src` (a column) into `dst` (a column) - the prelude's residual copies
void copy_cols(float* dst, const float* src, int rows, int ncols, void* stream);

/// MR-7b: `tau = 1 + alpha * log(max(1, (pos+1)/floor))` on Q and R of the full-attention layers (`full` gates it).
/// P3a: `pos_d` (optional) is the captured step's position; when it is non-null `base` is ignored and `pos` is read on
/// the device, so a graph replay needs no recapture a token.
void tau_scale(float* q, float* r, int base, float alpha, int floor, int full, int ncols, void* stream,
               const StepArgs* pos_d = nullptr);
/// the same arithmetic on the host (the unit test and the host forward)
float tau_value(int64_t pos, float alpha, int floor);

// ---------------------------------------------------------------------------------------------------------------
// Convolutions over a chunk of `ncols` columns, and the conv history
// ---------------------------------------------------------------------------------------------------------------
void conv_static_n(const float* x, const float* w, const float* hist, int filled, int rows, int ncols, float* y,
                   void* stream);
void conv_dynamic_n(const float* x, const float* w, const float* dyn, const float* hist, int filled, int rows,
                    int ncols, float* y, void* stream);
/// the same two with the tap count read from a DEVICE int (a captured step's history depth)
void conv_static_nd(const float* x, const float* w, const float* hist, const int* filled_d, int rows, int ncols,
                    float* y, void* stream);
void conv_dynamic_nd(const float* x, const float* w, const float* dyn, const float* hist, const int* filled_d,
                     int rows, int ncols, float* y, void* stream);
/// `hist[0] = col`, the older columns shift down, `filled` grows to NCONV-1 (device int)
void hist_push(float* hist, int* filled, const float* col, int rows, void* stream);
/// the same for the last NCONV-1 of `ncols` columns (`keep_from` is the first column to push)
void hist_push_n(float* hist, int* filled, const float* cols, int rows, int ncols, int keep_from, void* stream);
void vnorm(float* v, int ncols, void* stream);
void embed_row(int ggml_type, const void* table, size_t row_bytes, int row, int n, float* out, void* stream);
/// `ids[0..n_tok)` rows into out[n_tok][n]
void embed_rows(int ggml_type, const void* table, size_t row_bytes, const int32_t* ids, int n_tok, int n, float* out,
                void* stream);

// ---------------------------------------------------------------------------------------------------------------
// Activation quantization and the dense GEMV
// ---------------------------------------------------------------------------------------------------------------
size_t q8_1_bytes(int n_in, int ncols);
void quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream);
void gemv_f32(int ggml_type, const void* w, const float* x, float* y, int n_in, int n_out, int ncols, void* stream);
/// MR-7c P7a: the dp4a decode.  `quantize_q8_1` writes llama.cpp's q8_1 block (fp16 d, fp16 sum, 32 int8), which is the
/// activation contract of BOTH `slender::kernels::iq_mmvq` (NVFP4, type 40) and `slender::kernels::native_mmvq` (Q8_0 /
/// Q5_0 / K-quants / IQ4_XS).  `gemv_q8` is the launcher over those two existing public kernels: it decodes each
/// weight value once per 4-value dp4a instead of once per FP32 multiply-add, so the decode products stop being
/// arithmetic-bound.  Its summation order is the dp4a chain's, not `gemv_f32`'s, so a gate that compares the two is
/// Q-STD PASS-NUMERICAL; `gemv_q8_supported` is false for every type or width the two kernels cannot take, and the
/// caller then keeps the exact `gemv_f32` (F16 / BF16 / F32, a 64-wide control projection of a K-quant, ncols > 8).
bool gemv_q8_supported(int ggml_type, int n_in) noexcept;
void gemv_q8(int ggml_type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);

// ---------------------------------------------------------------------------------------------------------------
// The routed experts (MoE)
// ---------------------------------------------------------------------------------------------------------------
struct ExpertJob {
    int expert = 0;              ///< the expert (selects the weight slice and the scale entry)
    int dst = 0;                 ///< the row in `parts` this job writes
    int tok = 0;                 ///< the activation column (which token)
    float weight = 0.0f;         ///< the router weight (already clamped-renormalized x WSCALE)
};

/// `gu_w` / `dn_w` are the whole tensor's raw blocks, expert-major.  `x` is `[n_embd][ncols]`, `parts` is
/// `[n_jobs][n_embd]`, each job writes its own row.  Jobs may repeat an expert and be in any order.
/// `gu_stride`/`dn_stride` are the bytes between two experts in `gu_w`/`dn_w` (a whole layer's tensor holds NEXP,
/// a compact staging copy holds n_jobs).
void moe_experts_jobs(int gu_type, int dn_type, const void* gu_w, const void* dn_w, size_t gu_stride, size_t dn_stride,
                      const float* s_gu, const float* s_dn, const ExpertJob* jobs, int n_jobs, const float* x,
                      int ncols, float* parts, void* stream);
/// Pre-allocate `moe_experts_jobs` scratch for up to `max_jobs` jobs outside CUDA graph capture.
void moe_scratch_reserve(int max_jobs);
/// MR-7c P7a: the CUDA-graph-safe dp4a MoE decode.  The same jobs, the same Situ and the same per-expert scales, but
/// each product runs the q8_1 dp4a dot (`gemv_q8`'s kernels) instead of the FP32 unpack: the hidden is quantized to q8_1
/// once in `x_q8_1` and every job reads it, so nothing here reads router ids on the host - a captured decode can call
/// it.  `gu_type` / `dn_type` must both be NVFP4 and `ncols` must be 1; the caller keeps the per-job kernel otherwise.
/// `x_q8_1` is `q8_1_bytes(NE, 1)` and `h_q8_1` is `q8_1_bytes(NFF, n_jobs)`, both caller-owned device buffers.
void moe_experts_jobs_q8(int gu_type, int dn_type, const void* gu_w, const void* dn_w, size_t gu_stride,
                         size_t dn_stride, const float* s_gu, const float* s_dn, const ExpertJob* jobs, int n_jobs,
                         const float* x, int ncols, float* parts, void* x_q8_1, void* h_q8_1, void* stream);
/// y[o] = sum_r weights[r] * parts[first + r][o] (double, as the host's `acc += (double) v * w`)
void moe_combine_at(const float* parts, const float* weights, float* y, int n_out, int first, int topk, int wstride,
                    void* stream);
/// the router's ids/weights -> each token's ExpertJob array, on the device
void moe_build_jobs(const int32_t* ids, const float* weights, int ncols, int topk, ExpertJob* jobs, void* stream);
/// out = (1 - tanh(forget)) * cur + tanh(gain) * msg, n values
void control_apply(float* dst, const float* cur, const float* msg, const float* gain, const float* forget, int n,
                   void* stream);

/// this chunk's K/V columns into the slot's cache in `mode`.  `k`/`v` are FP32 [KVROW][ncols]; `ck`/`cv` are
/// `cap * kv_row_bytes(mode)` bytes.  A ring of WINDOW when `swa`, append-only capped by `cap` otherwise.
void kv_store(int mode, void* ck, void* cv, const float* k, const float* v, int base, const int32_t* pos_d,
              int ncols, int swa, int cap, void* stream);

void router_topk(const float* logits, const float* bias, int32_t* ids, float* weights, int ncols, int nexp, int topk,
                 void* stream);

// ---------------------------------------------------------------------------------------------------------------
// Attention
// ---------------------------------------------------------------------------------------------------------------
void attention_n(int mode, const float* q, const void* ck, const void* cv, const float* r, const float* sink,
                 const float* relbias, int base, const int32_t* pos_d, int ncols, int swa, int cap,
                 float* attn, void* stream);
/// MR-7b.2 P3a: the captured form.  `args` (device) supplies the position, `key_pos` and `smem` are the bucket the
/// capture was made for (the single-pass kernel's shared-memory size is a launch parameter, so it cannot be decided
/// from a device position), and `tiled` says which of the two kernels the body recorded.  A replay under the same
/// bucket produces the same `pos`, `lo`, `n_k` and kernel as the eager call would have.
void attention_captured(int mode, const float* q, const void* ck, const void* cv, const float* r, const float* sink,
                        const float* relbias, const StepArgs* args, int key_pos, size_t smem, int tiled, int ncols,
                        int swa, float* attn, void* stream);
size_t attention_smem(int n_k);
/// the largest key count the single-pass kernel takes (above it the tiled path runs)
constexpr int kAttnSinglePass = 4096;
/// the tiled kernel's key tile; its shared memory is `kAttnTile * 2 * sizeof(float)`, whatever the position
constexpr int kAttnTile = 1024;

// ---------------------------------------------------------------------------------------------------------------
// MR-7c P5: Split-K FlashDecoding over the full-attention layers, and the paged-sparse form of it.
//
// The MR-7a/7b kernels compute every key's score with every thread doing the whole 128-value dot, i.e. 128x the
// arithmetic a key needs (measured: `attn_full8` 39.58 ms of a 127.60 ms 32K step on the 4070 Ti).  This is the same
// arithmetic with the dot split across the warp's lanes (4 values a lane, an XOR reduction so every lane ends with the
// sum), the keys walked in tiles of `kFlashTile`, and the key range split over `splits` blocks whose (m, l, acc)
// triples a second kernel merges in ascending split order.  `attn_rel_bias`, the virtual zero sink and the GGUF `tau`
// are the SAME expressions the tiled kernel uses - this file owns them, as it owns every other Inkling-specific one.
//
// The sink is where the single-pass kernel puts it: the combine starts at (m = 0, l = 1), i.e. `exp(0 - 0)` is the
// sink's denominator term, and a split's own accumulator starts empty (m = -inf, l = 0).
//
// Summation order changes (a split's keys are summed by lane and the splits are merged by log-sum-exp), so the result
// is the tiled kernel's to rounding, not bit for bit: `SLENDER_INK2_NO_FLASH_ATTN=1` keeps the legacy kernel on the
// same binary as the oracle a parity gate compares against.
// ---------------------------------------------------------------------------------------------------------------
/// the keys one split covers (a decode's 32K is 32 splits; 1.5K is 2 splits)
constexpr int kFlashSplitKeys = 1024;
/// the most splits a launch uses (keeps fixed 1024-key split stride up to 128K context -> 0-ULP invariant)
constexpr int kFlashMaxSplits = 128;
/// the keys one block scores at a time: the block's thread count (a score slot a thread, no strided overflow)
constexpr int kFlashTile = 256;

/// the splits a key count is served by (1 below kFlashSplitKeys)
int attention_splits(int64_t n_k);
/// floats of the partial buffer for `splits` x `ncols`: (HD + 2) each (m, l, acc[HD]), `ncols`-major
size_t attention_partial_floats(int splits, int ncols);

/// (a) the dense form: `ck`/`cv` are the existing VRAM full-attention cache, `pos_d` (optional) is the captured step's
/// position.  One launch for every column and split, plus the combine.  `partial` is `attention_partial_floats` floats.
void attention_flash(int mode, const float* q, const void* ck, const void* cv, const float* r, const float* sink,
                     const float* relbias, int base, const int32_t* pos_d, int ncols, int swa, int splits,
                     float* partial, float* attn, void* stream);

/// the captured form of (a): the position and the key bound are `args` (device), the split count is the bucket's
void attention_flash_captured(int mode, const float* q, const void* ck, const void* cv, const float* r,
                              const float* sink, const float* relbias, const StepArgs* args, int ncols, int splits,
                              float* partial, float* attn, void* stream);

/// Queue 3 Task 3.1: Coalesced GQA-3 Split-K Q8_0 SWA attention (M=1..8, 0-ULP row-invariant, STACK: 0).
/// Uses fixed `kSwaSplits = 8` (128 keys/split, 1 tile/split) so every token position executes identical FP ops
/// regardless of `ncols` (M=1 == M=2..8) or CUDA-graph bucket boundary.
constexpr int kSwaSplits = 8;
void attention_swa_gqa3_q8(const float* q, const void* ck, const void* cv, const float* r,
                           const float* sink, const float* relbias, int base, int ncols,
                           float* partial, float* attn, void* stream);
void attention_swa_gqa3_q8_captured(const float* q, const void* ck, const void* cv, const float* r,
                                    const float* sink, const float* relbias, const StepArgs* args,
                                    int ncols, float* partial, float* attn, void* stream);

/// (b) the paged form: the keys come from the store's gathered pages.  `ids`/`ptrs`/`n` are the union the store wrote
/// (`d_selected`, `d_ptrs`, `d_n`), `page_k_bytes` is the K region's size in a page, `channels` is n_kv_heads*head_dim
/// and `mk`/`mv` are the STORE's KV formats (KV_MODE_*).  `live_k`/`live_v` (optional) are the newest row, whose keys
/// are not in the store yet: a captured decode appends after the replay, so the step's own row is passed here.
///
/// `qbase`/`store_keys` are host values; `args` (non-null) makes both the captured step's position, so nothing on this
/// path reads the host at replay.  A key is visible when its absolute position is below `store_keys` (or it is the live
/// row) and at or below the column's own position.
void attention_paged(int mk, int mv, const float* q, const float* live_k, const float* live_v, const float* r,
                     const float* sink, const float* relbias, const int32_t* ids, const uint64_t* ptrs,
                     const int32_t* n, int page_size, int page_k_bytes, int channels, int qbase, int store_keys,
                     int ncols, int splits, float* partial, float* attn, void* stream);
void attention_paged_captured(int mk, int mv, const float* q, const float* live_k, const float* live_v,
                              const float* r, const float* sink, const float* relbias, const int32_t* ids,
                              const uint64_t* ptrs, const int32_t* n, int page_size, int page_k_bytes, int channels,
                              const StepArgs* args, int ncols, int splits, float* partial, float* attn,
                              void* stream);

/// (c) the block-sparse long prefill: one column's queries over the pages the caller gathered, causally, in one launch.
/// The caller sizes the store's union for the largest list a prefill can need, so there is no window walk and no merge:
/// the page list IS the column's key set and `mode` 3 is the normalised form the model calls.  `qbase` is the column's
/// absolute position and `store_keys` how many keys the store holds; keys are visited in ascending position order, so a
/// full page list reproduces the dense prefill's numbers.
void attention_paged_window(int mk, int mv, const float* q, const float* r, const float* sink, const float* relbias,
                            const int32_t* ids, const uint64_t* ptrs, const int32_t* n, int page_size,
                            int page_k_bytes, int channels, int qbase, int store_keys, void* partial, int splits,
                            int slot, int mode, float* attn, void* stream);


// ---------------------------------------------------------------------------------------------------------------
// Output head and the depth mix
// ---------------------------------------------------------------------------------------------------------------
void head_f32(int ggml_type, const void* w, const float* x, float* y, int n_in, int n_out, float cap, void* stream);
void mix_states(const float* const* bank, int depth_bank, const float* cur, const float* query, float* res, int nq,
                int e, int ncols, void* stream);

// ---------------------------------------------------------------------------------------------------------------
// MR-7b.2 P1a: the exact oracle's BF16 conversions for the prompt path's tensor-core GEMMs.
//
// Both decode with THIS file's `row_at`, so the value a GEMM multiplies is the value `gemv_f32` multiplies; the layout
// written is `[n_out][n_in]` row-major, the order `slender::prefill::Gemm::bf16` takes.  Neither allocates nor waits.
// `SLENDER_INK2_GEMV_PREFILL=1` keeps the GEMV path for every width, so these run only for a chunk of 8+ columns.
// ---------------------------------------------------------------------------------------------------------------
/// `n_out` rows of `n_in` values of `ggml_type` (raw GGUF blocks, `W[out][in]`) -> `n_out * n_in` BF16.
/// `scale` (optional, device): `n_out` per-row factors applied after the decode (an expert's s_gu / s_dn).
void dequant_bf16_mat(int ggml_type, const void* w, int n_out, int n_in, const float* scale, uint16_t* dst,
                      void* stream);
/// `n` contiguous fp32 -> BF16.
void cast_f32_to_bf16(const float* src, uint16_t* dst, int64_t n, void* stream);

// ---------------------------------------------------------------------------------------------------------------
// MR-7b.2 P1b: the grouped Top-8 Situ MoE's three per-expert helpers.
//
// One routed expert of a prompt chunk is a small dense FFN: `m` tokens (every token that picked this expert) go in,
// and the result is scattered back into the layer's MoE output.  The three steps the GEMV path does per (token,
// expert) job are these, over the expert's own token bucket:
//
//   1. `gather_rows_f32_to_bf16`: the bucket's activation columns -> one row-major BF16 [m][K] tile (the GEMM's X).
//   2. `situ_f32_to_bf16` (after the gate/up GEMM): the exact Situ over the 2*NFF product, with the expert's scale
//      folded into g and u, -> BF16 [m][NFF] (the down GEMM's X).
//   3. `scatter_add_weighted_f32` (after the down GEMM): `dst[tok][j] += y[k][j] * s * w[k]`.  A token's eight experts
//      are distinct, so two buckets never write the same row and a plain `+=` needs no atomics.
//
// The per-expert scale (`*_exps.scale` is ONE float an expert) arrives as a DEVICE pointer to that one float, or null
// for the layers without one; the kernels read it on the device, so no caller ever dereferences it on the host and it
// is never passed to `dequant_bf16_mat` (whose `scale` is a per-ROW array of up to 3,072 entries).
// ---------------------------------------------------------------------------------------------------------------
/// `dst[k][i] = src[tok_idx[k]][i]`, `src` column-per-token, `dst` row-major BF16 [m][K].
void gather_rows_f32_to_bf16(const float* src, const int32_t* tok_idx, uint16_t* dst_bf16, int m, int K, void* stream);
/// the exact Situ of ink2_kernels.cu's `situ_kernel` (beta 4, lb 25) over `y_gu_f32` [m][2*n_ff], both halves times
/// `*s_gu_dev_scalar` (1.0 when null), -> BF16 [m][n_ff].
void situ_f32_to_bf16(const float* y_gu_f32, const float* s_gu_dev_scalar, uint16_t* h_bf16, int m, int n_ff,
                      void* stream);
/// `dst_moe[tok_idx[k]*n_embd + j] += y_dn_f32[k*n_embd + j] * *s_dn_dev_scalar * tok_w[k]`, scale 1.0 when null.
void scatter_add_weighted_f32(const float* y_dn_f32, const float* s_dn_dev_scalar, const int32_t* tok_idx,
                              const float* tok_w, float* dst_moe_f32, int m, int n_embd, void* stream);

// ---------------------------------------------------------------------------------------------------------------
// MR-7b.2 P3b: the pinned layers' CPU doorbell (see ink2_cpu_moe.hpp for the other half).
//
// ONE launch replaces a pinned layer's routed experts: it packs the layer's FFN input, the router's picks and their
// weights into host-mapped memory, publishes a request number, waits for the CPU pool's answer and unpacks it into
// `dst_moe`.  No host read-back, no H2D staging, and no host state: the request number is incremented in the mapped
// block, so a captured decode graph replays it without a recapture.  The caller must only pass a layer whose
// `CpuMoeLayer` the pool reported `ok`, and a width `m <= kCpuMoeCols`.
//
// `x` / `dst_moe` are column-per-token FP32 [NE][ncols]; `ids` / `weights` are rank-major [TOPK][ncols] (the layout
// `router_topk` writes).  `io` is the mapped block (its HOST pointer; the kernel gets the device alias from CUDA's UVA,
// so both sides name the same memory).
// ---------------------------------------------------------------------------------------------------------------
void cpu_moe_apply(void* io, const float* x, const int32_t* ids, const float* weights, float* dst_moe, int layer,
                   int m, int ncols, void* stream);

// ---------------------------------------------------------------------------------------------------------------
// MR-7c P8 Step 2: Fast NVFP4 decode + fused glue chain (100% sm_89 & sm_120 portable, row-invariant for ncols=1..8).
// ---------------------------------------------------------------------------------------------------------------

/// Fused FP32 `mix_states` + optional `rmsnorm` + optional `q8_1` quantize.
/// When `depth_bank == 0`, reads `cur` directly (no softmax). Computes `nq` output queries (`1` or `3`);
/// if `norm_w0 != nullptr`, applies `rmsnorm` per query (`norm_w0`, `norm_w1`, `norm_w2` when `nq == 3`, else `norm_w0`).
/// If `out_q8 != nullptr`, writes `q8_1` blocks directly (stride `q8_stride` bytes per query) so the caller needs no
/// separate `quantize_q8_1` launch.  Writes FP32 to `out_f32` when non-null.
void mix_norm_fused(const float* const* bank, int depth_bank, const float* cur, const float* query,
                    const float* norm_w0, const float* norm_w1, const float* norm_w2,
                    float* out_f32, void* out_q8, size_t q8_stride, int nq, int e, int ncols, void* stream);

/// Fused loop message mix for pass > 0: reads rows `{2k, 2k, 2k+1, 2k+1}` directly from `res_q` / `res_kv` without
/// 4 D2D row copies, computing all 4 message vectors in one FP32 kernel launch.
void mix_messages_fused(const float* const* bank, int depth_bank, const float* cur,
                        const float* res_q, const float* res_kv, int core_idx,
                        float* msg_out, int e, int ncols, void* stream);

/// Fused BF16 loop controller: `[rmsplain(cur); rmsplain(msg)] -> down(64) -> gain/forget -> blend` in 2 tiny launches
/// instead of 6 F32 launches, with optional trailing `rmsnorm` + `q8_1` quantize.
void control_bf16_fused(float* dst, const float* cur, const float* msg,
                        const uint16_t* ctrl_down_bf16, const uint16_t* ctrl_gain_bf16,
                        const uint16_t* ctrl_forget_bf16, float* g64_scratch,
                        const float* norm_w, void* out_q8, int e, int ncols, void* stream);

/// Fused decode attention prep (1 launch replaces l2clip(Q) + l2clip(R) + tau + sconv(K,V) + l2clip(K) + vnorm(V) +
/// kv_store(K,V) + hist_push(hk,hv) for ncols==1; row-invariant for ncols=1..8).
/// When `hadamard_qk != 0`, applies the 5-shuffle warp-level 128-pt Walsh-Hadamard transform in-register to Q and K
/// (for P8 Step 5 Hadamard-rotated NVFP4 KV, zero extra launches!).
void decode_prepare_fused(float* q, float* r, const float* xk, const float* xv,
                          const float* qclip, const float* relclip,
                          const float* kconv, const float* vconv, const float* dyn_k, const float* dyn_v,
                          float* hk, int* filled_k, float* hv, int* filled_v,
                          float* k_out, float* v_out,
                          int kv_mode, void* ck, void* cv, int swa, int cap,
                          int base, const StepArgs* pos_d, float tau_alpha, int tau_floor,
                          int push_hist, int ncols, void* stream, int hadamard_qk = 0);

/// MR-7c P8 Step 5: in-place 5-shuffle warp-level 128-pt normalized Walsh-Hadamard transform over `n_heads_total`
/// contiguous 128-dim heads (`x[n_heads_total][128]`). Zero smem, 100% sm_80+ portable.
void hadamard128_heads(float* x, int n_heads_total, void* stream);

/// Fused `sigmoid_mul(attn, gate)` + `quantize_q8_1(attn -> out_q8)` in 1 launch.
void sigmoid_mul_q8(float* attn, const float* gate, void* out_q8, int rows, int ncols, void* stream);

/// Fused attention post-conv + depth bank push OR residual add + `ffn_inp` write + `hist_push(hp)` in 1 launch.
void attn_postconv_resid(const float* wo, const float* postconv, float* hp, int* filled_p,
                         const float* inp_sa, float* ffn_inp, float* bank_dst,
                         int push_bank, int push_hist, int e, int ncols, void* stream);

/// Vectorized F32 router GEMV (float4, 1 warp per expert) + fused sigmoid top-k + ExpertJob builder (2 launches, or
/// 1 launch when fused). Also optionally updates per-expert hit counters for Step 4 hot/cold cache!
void router_select_plan(const float* router_w_f32, const float* bias, const float* x,
                        float* router_logits, int32_t* ids, float* weights, ExpertJob* jobs,
                        uint32_t* expert_hits, int n_in, int nexp, int topk, int ncols, void* stream);

/// Fused NVFP4 MoE gate/up + per-expert scale + Situ + q8_1 quantize (1 launch; `dp4a` sm_61+ portable).
/// Supports BOTH contiguous layer buffers (`gu_ptrs == nullptr`, using `gu_w + e * gu_stride`) AND per-expert
/// pointer tables (`gu_ptrs != nullptr`, Step 4 hot/cold VRAM + Prompt Loan + UVA spill!).
void moe_gu_situ_q8_fused(const void* gu_w, size_t gu_stride, const uint8_t* const* gu_ptrs,
                          const float* s_gu, const ExpertJob* jobs, int n_jobs,
                          const void* x_q8_1, void* h_q8_1, int ncols, void* stream);

/// Fused NVFP4 MoE down + per-expert scale + weighted top-8 combine + `ffn_post_conv` + residual add + `hist_push(hm)`
/// in 1 single deterministic launch (router-rank order 0..7, row-invariant for ncols=1..8, zero atomics!).
/// Supports both contiguous layer buffers (`dn_ptrs == nullptr`) and per-expert pointer tables (`dn_ptrs != nullptr`).
void moe_down_finish_q8_fused(const void* dn_w, size_t dn_stride, const uint8_t* const* dn_ptrs,
                              const float* s_dn, const ExpertJob* jobs, const void* h_q8_1,
                              const float* ffn_postconv, float* hm, int* filled_m,
                              const float* ffn_inp, float* out_cur,
                              int push_hist, int ncols, void* stream);

// ---------------------------------------------------------------------------------------------------------------
// MR-7c P7b: Batched M=1..8 verify helpers (trunk deinterleave, device argmax, conv-history commit, SWA KV backup).
// ---------------------------------------------------------------------------------------------------------------
void trunk_deinterleave(const float* src, float* q, float* r, float* gate, float* sink,
                        float* xk, float* xv, int swa_fused_kv, int ncols, void* stream);
void trunk_kv_deinterleave(const float* src, float* xkv, float* dyn, int ncols, void* stream);
void argmax_rows(const float* logits, int32_t* out_ids, int vocab, int ncols, void* stream);

struct VerifyHistSlot {
    float* hk;
    int* filled_k;
    float* hv;
    int* filled_v;
    float* hp;
    int* filled_p;
    float* hm;
    int* filled_m;
};
void verify_hist_commit(const VerifyHistSlot* slots_d, int n_slots,
                        const float* v_xk, const float* v_xv, const float* v_wo, const float* v_moe,
                        int max_cols, int accepted, void* stream);
void swa_kv_backup(int kv_mode, unsigned char* const* ck_ptrs, unsigned char* const* cv_ptrs,
                   int n_swa, int pos0, int ncols, unsigned char* bak_k, unsigned char* bak_v, void* stream);
void swa_kv_restore(int kv_mode, unsigned char* const* ck_ptrs, unsigned char* const* cv_ptrs,
                    int n_swa, int pos0, int accepted, int ncols,
                    const unsigned char* bak_k, const unsigned char* bak_v, void* stream);

/// Queue 3 Task 3.6: Tally ONLY the `accepted` tokens' routed experts from `vhist_jobs[n_slots][max_cols][topk]`
/// into `hits_ptrs[slot_managed_idx[il]][expert]` in 1 tiny launch (fixes blind DSpark ExpertCache).
void verify_commit_expert_hits(const ExpertJob* vhist_jobs, const int32_t* slot_managed_idx,
                               uint32_t* const* hits_ptrs, int n_slots, int max_cols, int topk,
                               int accepted, void* stream);

/// Queue 3 Task 3.6: Tally `n_ids` expert IDs (e.g. prefill chunk router `ids`) into `hits_dev[NEXP]`
/// so `ExpertCache::begin_decode()` pre-warms hot prompt experts before token 0.
void tally_expert_hits(const int32_t* ids, int n_ids, uint32_t* hits_dev, void* stream);

// MR-7c P7b: Expert-deduplicated grouped NVFP4 MoE for batched M=2..8 verify (reads each unique expert ONCE!).
struct VerifyExpertGroup {
    int32_t expert;
    int32_t cnt;
    int32_t jobs[8];
    int32_t toks[8];
    float   wts[8];
};
void moe_group_verify_jobs(const ExpertJob* jobs, int n_jobs,
                           VerifyExpertGroup* groups, int32_t* n_unique_d, void* stream);
void moe_gu_situ_q8_grouped(const void* gu_w, size_t gu_stride, const uint8_t* const* gu_ptrs,
                            const float* s_gu, const VerifyExpertGroup* groups, const int32_t* n_unique_d,
                            int max_groups, const void* x_q8_1, void* h_q8_1, void* stream);
void moe_down_q8_grouped_finish(const void* dn_w, size_t dn_stride, const uint8_t* const* dn_ptrs,
                                const float* s_dn, const VerifyExpertGroup* groups, const int32_t* n_unique_d,
                                int max_groups, const ExpertJob* jobs, const void* h_q8_1, float* parts,
                                const float* ffn_postconv, const float* hm, const int* filled_m,
                                const float* ffn_inp, float* out_cur, float* vhist_moe,
                                int ncols, void* stream);

// ---------------------------------------------------------------------------------------------------------------
// Stage 2 Prefill Glue Kernels (sm_80+ portable, 0-ULP bit-exact with unfused equivalents, STACK: 0).
// ---------------------------------------------------------------------------------------------------------------

/// Fused static causal conv + optional residual add + conv-history update in 1 launch.
/// Equivalent to `conv_static_nd` + optional `out += resid` + `hist_push_n`.
/// Safe for `resid == nullptr` or non-null, `in != out`, `out != hist`, and any `n_cols >= 1` (including `n_cols < n_conv`).
void conv_static_resid_hist_n(const float* in, const float* w, const float* resid,
                              float* out, float* hist, int n_cols, int dim, int n_conv,
                              cudaStream_t s);
/// Overload that also respects & advances the device `filled_d` counter (for callers whose decode reads `filled_d`).
void conv_static_resid_hist_n(const float* in, const float* w, const float* resid,
                              float* out, float* hist, int* filled_d, int n_cols, int dim, int n_conv,
                              cudaStream_t s);

/// Fused `sigmoid_mul(attn, gate)` + `q8pf::quantize_act` directly into block-32 Q8 activation buffer `q8_out`.
/// Matches `ink2_q8_gemm.cu`'s exact `codes` + `align256`-offset `scales` layout and quantization formula bit-for-bit.
void sigmoid_mul_quantize_q8_act(const float* attn, const float* gate,
                                 void* q8_out, int ncols, int dim, cudaStream_t s);

/// Fused L2-clip on Q and R + optional full-attention `tau_scale` (`tau_alpha != 0.0f`) in 1 launch.
void l2clip_qr_tau_n(float* q, float* r, float q_clip, float r_clip,
                     int ncols, int n_heads, int hd, int rel_len,
                     int64_t pos0, float tau_alpha, float tau_floor, cudaStream_t s);
/// Overload accepting optional per-channel learned pre-clip scale weights (`b.qclip.f()`, `b.relclip.f()`).
void l2clip_qr_tau_n(float* q, float* r, const float* q_scale, const float* r_scale,
                     float q_clip, float r_clip,
                     int ncols, int n_heads, int hd, int rel_len,
                     int64_t pos0, float tau_alpha, float tau_floor, cudaStream_t s);

/// Vectorized Q8_0 KV store for BOTH K and V in 1 launch (`grid=(ncols, 2)`, 256 threads, 100% active).
/// Writes exact 34-byte GGML `block_q8_0` rows (bit-for-bit identical to `kv_store_kernel<KV_MODE_Q8>`).
void kv_store_q8_vec(const float* k_in, const float* v_in,
                     void* k_dst, void* v_dst, int ncols, int kv_dim,
                     int64_t pos0, int64_t cap, bool ring, cudaStream_t s);

}  // namespace slender::ink2gpu
