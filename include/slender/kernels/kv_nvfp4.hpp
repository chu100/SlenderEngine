// include/slender/kernels/kv_nvfp4.hpp - Native NVFP4 (E2M1 + UE4M3 micro-scales) KV storage (`--kv nvfp4`).
//
// Each 256-dim KV head-row is stored as `Nvfp4KvRow`: 128 bytes of E2M1 nibble pairs (adjacent elements: low nibble
// = elem 2k, high nibble = elem 2k + 1) followed by 16 UE4M3 per-16-element micro-scales = 144 B (16-byte aligned).
// Self-contained per-16 dynamic range requires NO Walsh-Hadamard rotation (`kv_rot == false`), preserving exact
// outlier fidelity and unlocking fused sigmoid-gated prefill (`qsa_prompt_attn_batch_gated`).
#pragma once

#include "slender/kernels/kv_stream.hpp"
#include "slender/kernels/qsa.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define SLENDER_NVFP4_HD __host__ __device__ __forceinline__
#else
#define SLENDER_NVFP4_HD inline
#endif

namespace slender::kernels {

inline constexpr int QK_NVFP4 = 16;  // 16 elements per UE4M3 micro-scale

struct alignas(16) Nvfp4KvRow {
    uint8_t qs[128];  // 256 E2M1 nibbles: byte k = lo: elem 2k, hi: elem 2k+1 (adjacent pairs)
    uint8_t d[16];    // 16 UE4M3 scales (0x00..0x7E; max 448.0f; 0x7F NaN never emitted)
};
static_assert(sizeof(Nvfp4KvRow) == 144 && (sizeof(Nvfp4KvRow) % 16) == 0,
              "Nvfp4KvRow must be 144 bytes and 16-byte aligned");

/// Bytes per cell and KV head: `(head_dim / 16) * 9` (144 B for head_dim == 256, matching Nvfp4KvRow).
/// General layout for head_dim divisible by 32: `qs[head_dim / 2]` followed by `d[head_dim / 16]`.
inline uint64_t kv_nvfp4_bytes_per_head(int head_dim) {
    return (uint64_t) (head_dim / QK_NVFP4) * 9ull;
}

/// Bytes per cell (one token, one layer): K and V of every KV head.
inline uint64_t kv_nvfp4_bytes_per_cell(const QsaShapes& s) {
    return (uint64_t) s.n_head_kv * kv_nvfp4_bytes_per_head((int) s.head_dim) * 2ull;
}

/// Doubled E2M1 value in exact int8_t (`2 * e2m1(nibble)`): multiply by `0.5f * ue4m3_to_f32(d)` for the true float.
/// Register-only packed nibble lookup (`0xC8643210u` = {0,1,2,3,4,6,8,12}): 0 stack, 0 local memory, 0 branches.
SLENDER_NVFP4_HD int8_t nvfp4_e2m1_x2_i8(uint32_t nibble) {
    const int mag = (int) ((0xC8643210u >> ((nibble & 7u) << 2)) & 0xFu);
    return (int8_t) ((nibble & 8u) ? -mag : mag);
}

/// Exact unsigned E4M3FN byte (`0x00..0x7E`, `0x7F` treated as 0) -> float32.
SLENDER_NVFP4_HD float nvfp4_ue4m3_to_f32(uint8_t x) {
    if (x == 0 || x == 0x7Fu) return 0.0f;
    const uint32_t e = (x >> 3) & 0xFu;
    const uint32_t m = x & 0x7u;
    if (e == 0) return (float) m * 0.001953125f;  // m * 2^-9
    const uint32_t bits = ((e + 120u) << 23) | (m << 20);
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#elif defined(__HIP_DEVICE_COMPILE__)
    float f;
    __builtin_memcpy(&f, &bits, 4);
    return f;
#else
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
#endif
}

/// Portable bit-exact round-to-nearest-even float32 -> unsigned E4M3FN (`0x00..0x7E`, never emits `0x7F` NaN).
SLENDER_NVFP4_HD uint8_t nvfp4_f32_to_ue4m3_sw(float x) {
    if (!(x > 0.0f)) return 0;
    if (x >= 448.0f) return 0x7Eu;
    uint32_t bits;
#if defined(__CUDA_ARCH__)
    bits = __float_as_uint(x);
#elif defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&bits, &x, 4);
#else
    std::memcpy(&bits, &x, 4);
#endif
    const int exp_unbiased = (int) ((bits >> 23) & 0xFFu) - 127;
    if (exp_unbiased < -10) return 0;
    if (exp_unbiased < -6) {
        const uint32_t mant_full = (bits & 0x7FFFFFu) | 0x800000u;
        const uint32_t sh = (uint32_t) (14 - exp_unbiased);  // 21..24
        uint32_t q = mant_full >> sh;
        const uint32_t rem = mant_full & ((1u << sh) - 1u);
        const uint32_t half = 1u << (sh - 1u);
        if (rem > half || (rem == half && (q & 1u))) ++q;
        if (q == 0u) return 0;
        if (q >= 8u) return 0x08u;
        return (uint8_t) q;
    }
    const uint32_t mant = bits & 0x7FFFFFu;
    uint32_t e = (uint32_t) (exp_unbiased + 7);
    const uint32_t rem = mant & 0xFFFFFu;
    uint32_t m3 = mant >> 20;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
        ++m3;
        if (m3 == 8u) {
            m3 = 0u;
            ++e;
        }
    }
    if (e > 15u || (e == 15u && m3 >= 7u)) return 0x7Eu;
    return (uint8_t) ((e << 3) | m3);
}

/// Round-to-nearest-even float32 -> signed E2M1 4-bit code (`0..15`, bit 3 = sign).
SLENDER_NVFP4_HD uint32_t nvfp4_f32_to_e2m1_scalar(float v) {
    const uint32_t sgn = (v < 0.0f) ? 8u : 0u;
    const float a = v < 0.0f ? -v : v;
    uint32_t c;
    if (a <= 0.25f)      c = 0u;
    else if (a < 0.75f)  c = 1u;
    else if (a <= 1.25f) c = 2u;
    else if (a < 1.75f)  c = 3u;
    else if (a <= 2.5f)  c = 4u;
    else if (a < 3.5f)   c = 5u;
    else if (a <= 5.0f)  c = 6u;
    else                 c = 7u;
    return sgn | c;
}

/// Append the cell at step[kStepPos]. With a host copy (KV streaming) it is written there too,
/// and to VRAM only if its block is resident.
void kv_append_nvfp4_step(uint8_t* k_nvfp4, uint8_t* v_nvfp4, const int32_t* page_table, const int32_t* step,
                          const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                          const KvHostPools* host = nullptr);

void kv_append_nvfp4_steps(uint8_t* k_nvfp4, uint8_t* v_nvfp4, const int32_t* page_table, const int32_t* step,
                           int step_stride, int n_steps, const float* kcur, const float* vcur, const QsaShapes& s,
                           void* stream, const KvHostPools* host = nullptr);

/// The prompt path: T consecutive cells from pos0, K/V [T, n_head_kv, head_dim]; also into `stage` (identity
/// layout, the one-layer staging pool of a streamed session) when given.
void kv_append_nvfp4(uint8_t* k_nvfp4, uint8_t* v_nvfp4, const int32_t* page_table, int64_t pos0, int64_t T,
                     const float* K, const float* V, const QsaShapes& s, void* stream,
                     const KvHostPools* host = nullptr, const KvHostPools* stage = nullptr);

/// Gather step[kStepWidth] cells named by `ids` into FP16 scratch [id][kv_head][head_dim].
void kv_gather_nvfp4_step(const uint8_t* k_nvfp4, const uint8_t* v_nvfp4, const int32_t* page_table, const int32_t* ids,
                          const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                          uint16_t* v_scratch, void* stream);

}  // namespace slender::kernels
