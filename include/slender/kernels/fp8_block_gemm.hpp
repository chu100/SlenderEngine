#pragma once
// Portable sm_89/sm_120 (Ada / Blackwell, and sm_75+ fallback) Block-wise FP8 (F8_E4M3 + FP32 weight_scale_inv)
// dequantization and direct 0-spill decode GEMV kernels.
//
// Zero DeepGEMM dependency, zero SM100-only tcgen05 instructions.
// Layout matches HuggingFace / Qwen4-35B-A3B-FP8 block-wise FP8:
//   - W_fp8:     uint8_t[N, K] row-major IEEE FP8 E4M3FN codes (1 byte/weight)
//   - scale_inv: float[ceil(N / block_n), ceil(K / block_k)] row-major FP32 dequant multipliers
//                (typically block_n = 128, block_k = 128; dequant value = e4m3_to_f32(w) * scale_inv[n/bn, k/bk]).

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#if defined(__CUDACC__) && !defined(__HIPCC__)
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#endif

namespace slender {
class NativeCheckpoint;
}  // namespace slender

namespace slender::prefill {
class Gemm;
}  // namespace slender::prefill

namespace slender::kernels::fp8blk {

/// Synthetic GGML type ID for Block-FP8 (`BlockFp8Weight` descriptor passed via `Gemm::native()`).
/// Chosen outside GGML's standard types and Slender's Q2_0 (42) / APR trellis (143..149).
inline constexpr int kGgmlTypeFp8Block = 43;

/// Default HuggingFace / Qwen4-35B-A3B-FP8 block granularity (`weight_block_size: [128, 128]`).
inline constexpr int kDefaultBlockN = 128;
inline constexpr int kDefaultBlockK = 128;

/// Descriptor passed via `W_blocks` to `Gemm::native()` when `ggml_type == kGgmlTypeFp8Block`.
struct BlockFp8Weight {
    const uint8_t* w_fp8 = nullptr;       ///< Device pointer: F8_E4M3 weights [N, K], row-major
    const float* scale_inv = nullptr;     ///< Device pointer: FP32 scales [ceil(N/block_n), ceil(K/block_k)]
    int block_n = kDefaultBlockN;         ///< Row block size (typically 128)
    int block_k = kDefaultBlockK;         ///< Col block size (typically 128)
};

#if defined(__CUDACC__) || defined(__HIPCC__)
#define SLENDER_FP8BLK_HD __host__ __device__ __forceinline__
#else
#define SLENDER_FP8BLK_HD inline
#endif

/// Portable IEEE FP8 E4M3FN (OCP FP8 E4M3: 1s/4e bias=7/3m, no Inf, 0x7F/0xFF=NaN, max=448) -> FP32.
/// Uses native hardware `cvt.rn.f16x2.e4m3x2` via `__nv_cvt_fp8_to_halfraw` on sm_89+ (Ada / Blackwell),
/// and bit-exact IEEE software decode on host, HIP, and pre-sm_89 devices.
SLENDER_FP8BLK_HD float e4m3_to_f32(uint8_t bits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890) && !defined(__HIPCC__)
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(bits), __NV_E4M3);
    return __half2float(__half(hr));
#else
    const uint32_t sign = static_cast<uint32_t>(bits & 0x80u) << 24;
    const uint32_t exp  = static_cast<uint32_t>((bits >> 3) & 0x0Fu);
    const uint32_t mant = static_cast<uint32_t>(bits & 0x07u);
    uint32_t f32_bits;
    if (exp == 0u) {
        if (mant == 0u) {
            f32_bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 121u;  // 127 - 6
            while ((m & 0x08u) == 0u) {
                m <<= 1;
                --e;
            }
            f32_bits = sign | (e << 23) | ((m & 0x07u) << 20);
        }
    } else if (exp == 15u && mant == 7u) {
        f32_bits = sign | 0x7FC00000u;  // E4M3FN NaN (no Inf)
    } else {
        f32_bits = sign | ((exp + 120u) << 23) | (mant << 20);
    }
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(f32_bits);
#else
    float out;
    std::memcpy(&out, &f32_bits, sizeof(out));
    return out;
#endif
#endif
}

#undef SLENDER_FP8BLK_HD

/// True when `dev` (default `-1` = current CUDA device) can run the CUDA Block-FP8 kernels (false on HIP).
bool available(int dev = -1);

/// Dequantize Block-FP8 `W_fp8[N, K]` + `scale_inv[ceil(N/block_n), ceil(K/block_k)]` into FP16 bits `W_f16[N, K]`.
/// Uses vectorized `uint4` 16-weight coalesced loads and hardware `sm_89+` FP8->FP16 conversion when aligned.
void dequant_fp8_block_to_f16(const uint8_t* W_fp8, const float* scale_inv, uint16_t* W_f16,
                              int N, int K, int block_n, int block_k, void* stream);

/// Row-sliced variant: dequantize rows `[row0, row0 + rows)` of `W_fp8[N, K]` into `W_f16[rows, K]`
/// so large matrices can stream through a fixed-size GEMM scratch with zero extra persistent VRAM.
void dequant_fp8_block_rows_to_f16(const uint8_t* W_fp8, const float* scale_inv, uint16_t* W_f16,
                                   int row0, int rows, int N, int K, int block_n, int block_k, void* stream);

/// Direct 0-spill decode GEMV (`Y[T, N] = X[T, K] * W_fp8[N, K]^T`, FP32 X and Y, `ldy = N`, `beta = 0`).
/// Optimized for `T = 1..16` (handles any `T >= 1` via 16-token tiles): reads 1 B/weight via `uint4` 16-byte
/// coalesced loads with warp reduction and FP32 accumulation (2x decode memory bandwidth vs FP16 weights).
void gemv_fp8_block(const uint8_t* W_fp8, const float* scale_inv, const float* X, float* Y,
                    int T, int N, int K, int block_n, int block_k, void* stream);

/// Direct 0-spill decode GEMV with FP16 activations `X_f16[T, K]` and FP32 output `Y[T, ldy]` (`beta` supported).
/// Used by `Gemm::native()` / `gemm_fp8_block()` for small `T <= 8` without touching scratch VRAM.
void gemv_fp8_block_f16(const uint8_t* W_fp8, const float* scale_inv, const uint16_t* X_f16, float* Y,
                        int T, int N, int K, int ldy, float beta, int block_n, int block_k, void* stream);

}  // namespace slender::kernels::fp8blk

namespace slender::prefill {

/// Additive Block-FP8 GEMM helper over `Gemm`: dispatches `gemv_fp8_block_f16` for small `T <= 8` and
/// `dequant_fp8_block_to_f16` into `Gemm::scratch_` + cuBLAS FP16 Tensor-Core GEMM for prefill (zero persistent VRAM).
void gemm_fp8_block(Gemm& g, const uint16_t* X, const uint8_t* W_fp8, const float* scale_inv, float* Y,
                    int64_t T, int64_t N, int64_t K,
                    int block_n = slender::kernels::fp8blk::kDefaultBlockN,
                    int block_k = slender::kernels::fp8blk::kDefaultBlockK,
                    int64_t ldy = 0, float beta = 0.0f);

}  // namespace slender::prefill

namespace slender {

/// Parsed HuggingFace block-wise FP8 `quantization_config` from `config.json` (e.g. Qwen4-35B-A3B-FP8).
struct NativeFp8BlockConfig {
    bool enabled = false;             ///< True when `quantization_config` describes block-wise FP8
    int block_n = 128;                ///< `weight_block_size[0]` (default 128)
    int block_k = 128;                ///< `weight_block_size[1]` (default 128)
    bool embed_tokens_fp8 = false;    ///< True when `embed_tokens` carries `F8_E4M3` + `weight_scale_inv`
    std::vector<std::string> ignored_modules;  ///< `modules_to_not_convert` / `ignore` list (if present)
};

/// Paired `F8_E4M3` weight tensor + FP32 `weight_scale_inv` tensor resolved from a `NativeCheckpoint`.
struct NativeFp8TensorPair {
    const uint8_t* weight_data = nullptr;      ///< mmapped `F8_E4M3` weight bytes `[rows, ne0]`
    const float* scale_inv_data = nullptr;     ///< mmapped FP32 `weight_scale_inv` `[scale_rows, scale_ne0]`
    int64_t rows = 0;                          ///< N (outer dim)
    int64_t ne0 = 0;                           ///< K (contiguous dim)
    int64_t scale_rows = 0;                    ///< ceil(rows / block_n)
    int64_t scale_ne0 = 0;                     ///< ceil(ne0 / block_k)
    int block_n = 128;
    int block_k = 128;
};

/// Inspect `ck` for HuggingFace block-wise FP8 `quantization_config` (`weight_block_size: [128, 128]`),
/// propagating `quant_config` to `embed_tokens` / `model.embed_tokens.weight` (per vLLM commit 33dce9b7).
NativeFp8BlockConfig native_ckpt_fp8_block_config(const NativeCheckpoint& ck);

/// Resolve an `F8_E4M3` tensor (by engine name OR checkpoint name) together with its paired `<name>_scale_inv`
/// FP32 tensor, validating block-scale shape compatibility.
bool native_ckpt_find_fp8_block(const NativeCheckpoint& ck, const std::string& name,
                                NativeFp8TensorPair& out, std::string* err = nullptr);

}  // namespace slender
