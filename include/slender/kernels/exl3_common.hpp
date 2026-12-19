// include/slender/kernels/exl3_common.hpp - Native ExLlamaV3 (EXL3) format definitions,
// 64-byte self-contained expert blob header, Tensor-Core tile permutation, bit-window
// extraction, and bit-exact FP16 codebooks (3inst / mcg / mul1).
//
// Verified 0-ULP bit-exact against upstream `turboderp-org/exllamav3` (`codebook.cuh`,
// `exl3_dq.cuh`, `pack.cu`, `reconstruct.cu`, `quantize.py`) and >0.997 cosine similarity
// on real `turboderp/Qwen4-35B-A3B-exl3` (4.17bpw_h5_ng8) weights vs BF16 GGUF.
//
// Usable from plain C++20 (Linux GCC / Clang / MSVC), CUDA (`__CUDACC__`), and HIP (`__HIPCC__`).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#define SLENDER_EXL3_HD __host__ __device__ __forceinline__
#else
#define SLENDER_EXL3_HD inline
#endif

namespace slender::kernels {

// ---------------------------------------------------------------------------
// Internal format IDs (distinct from GGML types 0..149 and TQK 224..227)
// ---------------------------------------------------------------------------
inline constexpr int kExl3_1_0 = 238;  ///< 1.0 bpw (bpw_x2 = 2)
inline constexpr int kExl3_1_5 = 239;  ///< 1.5 bpw (bpw_x2 = 3, mul1 half-integer)
inline constexpr int kExl3_2_0 = 240;  ///< 2.0 bpw (bpw_x2 = 4)
inline constexpr int kExl3_2_5 = 241;  ///< 2.5 bpw (bpw_x2 = 5, mul1 half-integer)
inline constexpr int kExl3_3_0 = 242;  ///< 3.0 bpw (bpw_x2 = 6)
inline constexpr int kExl3_3_5 = 243;  ///< 3.5 bpw (bpw_x2 = 7, mul1 half-integer)
inline constexpr int kExl3_4_0 = 244;  ///< 4.0 bpw (bpw_x2 = 8)
inline constexpr int kExl3_5_0 = 245;  ///< 5.0 bpw (bpw_x2 = 10)
inline constexpr int kExl3_6_0 = 246;  ///< 6.0 bpw (bpw_x2 = 12)
inline constexpr int kExl3_7_0 = 247;  ///< 7.0 bpw (bpw_x2 = 14)
inline constexpr int kExl3_8_0 = 248;  ///< 8.0 bpw (bpw_x2 = 16)

// Codebook IDs (match upstream exllamav3 cb template parameter)
inline constexpr uint8_t kExl3Cb3Inst = 0;  ///< default 3INST: s * 89226354 + 64248484
inline constexpr uint8_t kExl3CbMcg   = 1;  ///< MCG:           s * 0xCBAC1FED
inline constexpr uint8_t kExl3CbMul1  = 2;  ///< MUL1:          s * 0x83DCD12D + byte-sum FMA

// Header constants and flags
inline constexpr uint16_t kExl3HeaderVersion   = 1;
inline constexpr uint8_t  kExl3FlagSharedGuSuh = 1u << 0;  ///< gate.suh and up.suh are bitwise identical
inline constexpr uint8_t  kExl3FlagLaneAligned = 1u << 1;  ///< trellises packed in 0-extra-byte EXL3-LA super-tile layout

// Codebook constants (exact upstream values from codebook.cuh)
inline constexpr uint32_t kExl3Inst3Mult      = 89226354u;
inline constexpr uint32_t kExl3Inst3Add       = 64248484u;
inline constexpr uint32_t kExl3McgMult        = 0xCBAC1FEDu;
inline constexpr uint32_t kExl3Mul1Mult       = 0x83DCD12Du;
inline constexpr uint16_t kExl3Mul1KInvF16    = 0x1EEEu;  ///< 0.00676727294921875 (exact binary16)
inline constexpr uint16_t kExl3Mul1KBiasF16   = 0xC931u;  ///< -10.3828125         (exact binary16)
inline constexpr int      kExl3HadBlock       = 128;
inline constexpr float    kExl3HadScale       = 0.08838834764831845f;  ///< 1 / sqrt(128)

// ---------------------------------------------------------------------------
// Type ID <-> bpw_x2 / Name Conversion Helpers
// ---------------------------------------------------------------------------
constexpr bool is_exl3_type(int t) noexcept {
    return t >= kExl3_1_0 && t <= kExl3_8_0;
}

constexpr int exl3_bpw_x2(int t) noexcept {
    switch (t) {
        case kExl3_1_0: return 2;
        case kExl3_1_5: return 3;
        case kExl3_2_0: return 4;
        case kExl3_2_5: return 5;
        case kExl3_3_0: return 6;
        case kExl3_3_5: return 7;
        case kExl3_4_0: return 8;
        case kExl3_5_0: return 10;
        case kExl3_6_0: return 12;
        case kExl3_7_0: return 14;
        case kExl3_8_0: return 16;
        default: return 0;
    }
}

constexpr int exl3_type_from_bpw_x2(int bpw_x2) noexcept {
    switch (bpw_x2) {
        case 2:  return kExl3_1_0;
        case 3:  return kExl3_1_5;
        case 4:  return kExl3_2_0;
        case 5:  return kExl3_2_5;
        case 6:  return kExl3_3_0;
        case 7:  return kExl3_3_5;
        case 8:  return kExl3_4_0;
        case 10: return kExl3_5_0;
        case 12: return kExl3_6_0;
        case 14: return kExl3_7_0;
        case 16: return kExl3_8_0;
        default: return -1;
    }
}

constexpr const char* exl3_type_name(int t) noexcept {
    switch (t) {
        case kExl3_1_0: return "EXL3_1_0";
        case kExl3_1_5: return "EXL3_1_5";
        case kExl3_2_0: return "EXL3_2_0";
        case kExl3_2_5: return "EXL3_2_5";
        case kExl3_3_0: return "EXL3_3_0";
        case kExl3_3_5: return "EXL3_3_5";
        case kExl3_4_0: return "EXL3_4_0";
        case kExl3_5_0: return "EXL3_5_0";
        case kExl3_6_0: return "EXL3_6_0";
        case kExl3_7_0: return "EXL3_7_0";
        case kExl3_8_0: return "EXL3_8_0";
        default: return "UNKNOWN";
    }
}

constexpr int exl3_parse_type_name(std::string_view s) noexcept {
    if (s == "EXL3_1_0" || s == "EXL3_1.0" || s == "EXL3_1") return kExl3_1_0;
    if (s == "EXL3_1_5" || s == "EXL3_1.5")                 return kExl3_1_5;
    if (s == "EXL3_2_0" || s == "EXL3_2.0" || s == "EXL3_2") return kExl3_2_0;
    if (s == "EXL3_2_5" || s == "EXL3_2.5")                 return kExl3_2_5;
    if (s == "EXL3_3_0" || s == "EXL3_3.0" || s == "EXL3_3") return kExl3_3_0;
    if (s == "EXL3_3_5" || s == "EXL3_3.5")                 return kExl3_3_5;
    if (s == "EXL3_4_0" || s == "EXL3_4.0" || s == "EXL3_4") return kExl3_4_0;
    if (s == "EXL3_5_0" || s == "EXL3_5.0" || s == "EXL3_5") return kExl3_5_0;
    if (s == "EXL3_6_0" || s == "EXL3_6.0" || s == "EXL3_6") return kExl3_6_0;
    if (s == "EXL3_7_0" || s == "EXL3_7.0" || s == "EXL3_7") return kExl3_7_0;
    if (s == "EXL3_8_0" || s == "EXL3_8.0" || s == "EXL3_8") return kExl3_8_0;
    return -1;
}

// ---------------------------------------------------------------------------
// Self-Contained 64-Byte Expert Blob Header
// ---------------------------------------------------------------------------
/// Stored at byte 0 of every packed EXL3 expert blob in `experts.bin` and VRAM slots.
/// All offsets are relative to the start of the expert blob.
/// Projection indices: 0 = gate_proj, 1 = up_proj, 2 = down_proj.
struct alignas(64) Exl3ExpertHeader {
    char     magic[4];      ///< 'E', 'X', 'L', '3'
    uint16_t version;       ///< kExl3HeaderVersion (1)
    uint8_t  cb_id;         ///< 0 = 3inst, 1 = mcg, 2 = mul1
    uint8_t  flags;         ///< bit0 = kExl3FlagSharedGuSuh
    uint8_t  bpw_x2[3];     ///< half-bit rate per projection: [gate, up, down]
    uint8_t  pad0;          ///< 0
    uint32_t n_embd;        ///< hidden dim K for gate/up, N for down (divisible by 128)
    uint32_t n_ff;          ///< intermediate dim N for gate/up, K for down (divisible by 128)
    uint32_t gate_off;      ///< byte offset of gate_proj trellis (256-byte aligned)
    uint32_t up_off;        ///< byte offset of up_proj trellis (256-byte aligned)
    uint32_t down_off;      ///< byte offset of down_proj trellis (256-byte aligned)
    uint32_t suh_off[3];    ///< byte offsets of FP16 suh vectors [gate, up, down] (64-byte aligned)
    uint32_t svh_off[3];    ///< byte offsets of FP16 svh vectors [gate, up, down] (64-byte aligned)
    uint32_t total_bytes;   ///< total blob byte size (256-byte aligned)
    uint32_t reserved0;     ///< 0
};
static_assert(sizeof(Exl3ExpertHeader) == 64, "Exl3ExpertHeader must be exactly 64 bytes");

// ---------------------------------------------------------------------------
// Deterministic Trellis & Expert Blob Sizing
// ---------------------------------------------------------------------------
constexpr size_t exl3_align_up(size_t x, size_t align) noexcept {
    return (x + align - 1u) & ~(align - 1u);
}

/// Exact byte size of one EXL3 trellis tensor of logical shape (K, N) at half-bit rate `bpw_x2`.
/// Tile layout is [K/16, N/16, 8 * bpw_x2] of uint16 (= 16 * bpw_x2 bytes per 16x16 tile).
constexpr size_t exl3_trellis_bytes(int64_t K, int64_t N, int bpw_x2) noexcept {
    if (K <= 0 || N <= 0 || (K % 16) != 0 || (N % 16) != 0 || bpw_x2 <= 0) return 0;
    const size_t kt = static_cast<size_t>(K / 16);
    const size_t nt = static_cast<size_t>(N / 16);
    return kt * nt * static_cast<size_t>(16 * bpw_x2);
}

struct Exl3BlobOffsets {
    uint32_t suh_off[3] = {0, 0, 0};
    uint32_t svh_off[3] = {0, 0, 0};
    uint32_t gate_off = 0;
    uint32_t up_off = 0;
    uint32_t down_off = 0;
    uint32_t total_bytes = 0;
};

/// Deterministic offset layout of a packed EXL3 expert blob.
/// Matches `tools/exl3_pack.py` byte for byte.
constexpr Exl3BlobOffsets exl3_expert_blob_offsets(int64_t n_embd, int64_t n_ff,
                                                   int bpw_g_x2, int bpw_u_x2, int bpw_d_x2) noexcept {
    Exl3BlobOffsets o{};
    const size_t embd_f16 = static_cast<size_t>(n_embd) * 2u;
    const size_t ff_f16   = static_cast<size_t>(n_ff) * 2u;
    size_t cur = sizeof(Exl3ExpertHeader);  // 64

    o.suh_off[0] = static_cast<uint32_t>(cur);
    cur = exl3_align_up(cur + embd_f16, 64u);
    o.suh_off[1] = static_cast<uint32_t>(cur);
    cur = exl3_align_up(cur + embd_f16, 64u);
    o.suh_off[2] = static_cast<uint32_t>(cur);
    cur = exl3_align_up(cur + ff_f16, 64u);

    o.svh_off[0] = static_cast<uint32_t>(cur);
    cur = exl3_align_up(cur + ff_f16, 64u);
    o.svh_off[1] = static_cast<uint32_t>(cur);
    cur = exl3_align_up(cur + ff_f16, 64u);
    o.svh_off[2] = static_cast<uint32_t>(cur);
    cur = exl3_align_up(cur + embd_f16, 256u);

    o.gate_off = static_cast<uint32_t>(cur);
    cur = exl3_align_up(cur + exl3_trellis_bytes(n_embd, n_ff, bpw_g_x2), 256u);
    o.up_off = static_cast<uint32_t>(cur);
    cur = exl3_align_up(cur + exl3_trellis_bytes(n_embd, n_ff, bpw_u_x2), 256u);
    o.down_off = static_cast<uint32_t>(cur);
    cur = exl3_align_up(cur + exl3_trellis_bytes(n_ff, n_embd, bpw_d_x2), 256u);

    o.total_bytes = static_cast<uint32_t>(cur);
    return o;
}

constexpr size_t exl3_expert_blob_bytes(int64_t n_embd, int64_t n_ff,
                                        int bpw_g_x2, int bpw_u_x2, int bpw_d_x2) noexcept {
    if (n_embd <= 0 || n_ff <= 0 || (n_embd % 128) != 0 || (n_ff % 128) != 0) return 0;
    if (exl3_type_from_bpw_x2(bpw_g_x2) < 0 || exl3_type_from_bpw_x2(bpw_u_x2) < 0 ||
        exl3_type_from_bpw_x2(bpw_d_x2) < 0) {
        return 0;
    }
    return static_cast<size_t>(exl3_expert_blob_offsets(n_embd, n_ff, bpw_g_x2, bpw_u_x2, bpw_d_x2).total_bytes);
}

// ---------------------------------------------------------------------------
// Exact 16x16 Tensor-Core Tile Permutation
// ---------------------------------------------------------------------------
/// Maps trellis index `idx` in [0, 256) to row-major `(row_k * 16 + col_n)` in a 16x16 tile.
/// For lane `t = idx >> 3` (0..31) and local element `j = idx & 7`:
///   r0 = (t & 3) * 2,  c0 = t >> 2,  c1 = c0 + 8
///   j = 0..3 -> (r0, r0+1, r0+8, r0+9) x c0;  j = 4..7 -> (r0, r0+1, r0+8, r0+9) x c1.
inline constexpr uint8_t kExl3TensorCorePerm[256] = {
      0,  16, 128, 144,   8,  24, 136, 152,   32,  48, 160, 176,  40,  56, 168, 184,
     64,  80, 192, 208,  72,  88, 200, 216,   96, 112, 224, 240, 104, 120, 232, 248,
      1,  17, 129, 145,   9,  25, 137, 153,   33,  49, 161, 177,  41,  57, 169, 185,
     65,  81, 193, 209,  73,  89, 201, 217,   97, 113, 225, 241, 105, 121, 233, 249,
      2,  18, 130, 146,  10,  26, 138, 154,   34,  50, 162, 178,  42,  58, 170, 186,
     66,  82, 194, 210,  74,  90, 202, 218,   98, 114, 226, 242, 106, 122, 234, 250,
      3,  19, 131, 147,  11,  27, 139, 155,   35,  51, 163, 179,  43,  59, 171, 187,
     67,  83, 195, 211,  75,  91, 203, 219,   99, 115, 227, 243, 107, 123, 235, 251,
      4,  20, 132, 148,  12,  28, 140, 156,   36,  52, 164, 180,  44,  60, 172, 188,
     68,  84, 196, 212,  76,  92, 204, 220,  100, 116, 228, 244, 108, 124, 236, 252,
      5,  21, 133, 149,  13,  29, 141, 157,   37,  53, 165, 181,  45,  61, 173, 189,
     69,  85, 197, 213,  77,  93, 205, 221,  101, 117, 229, 245, 109, 125, 237, 253,
      6,  22, 134, 150,  14,  30, 142, 158,   38,  54, 166, 182,  46,  62, 174, 190,
     70,  86, 198, 214,  78,  94, 206, 222,  102, 118, 230, 246, 110, 126, 238, 254,
      7,  23, 135, 151,  15,  31, 143, 159,   39,  55, 167, 183,  47,  63, 175, 191,
     71,  87, 199, 215,  79,  95, 207, 223,  103, 119, 231, 247, 111, 127, 239, 255
};

/// Host + device algebraic equivalent of `kExl3TensorCorePerm[idx]` (zero memory load in CUDA/HIP device code).
SLENDER_EXL3_HD uint8_t exl3_perm(int idx) noexcept {
    const int t = idx >> 3;
    const int j = idx & 7;
    const int r = ((t & 3) << 1) + ((j & 2) << 2) + (j & 1);
    const int c = (t >> 2) + ((j & 4) << 1);
    return static_cast<uint8_t>((r << 4) | c);
}

/// Inverse permutation: maps row-major `(row_k * 16 + col_n)` to trellis index `idx` in [0, 256).
SLENDER_EXL3_HD uint8_t exl3_perm_inv(int row_k, int col_n) noexcept {
    const int t = ((col_n & 7) << 2) | ((row_k & 7) >> 1);
    const int j = ((col_n >> 3) << 2) | ((row_k >> 3) << 1) | (row_k & 1);
    return static_cast<uint8_t>((t << 3) | j);
}

// ---------------------------------------------------------------------------
// Exact Bit-Window Extraction (Unified for Integer & Half-Integer Bitrates)
// ---------------------------------------------------------------------------
/// Extract 16-bit trellis state at step `idx` in [0, 256) from one packed 16x16 tile
/// (`tile_u32` has `4 * bpw_x2` uint32_t words in native little-endian safetensors order).
SLENDER_EXL3_HD uint16_t exl3_extract_state(const uint32_t* tile_u32, int idx, int bpw_x2) noexcept {
    const int words = 4 * bpw_x2;
    const int total_bits = 128 * bpw_x2;
    const int b1 = (idx >> 1) * bpw_x2 + ((idx & 1) ? bpw_x2 : (bpw_x2 >> 1)) + total_bits;
    const int b0 = b1 - 16;
    const int i0 = (b0 >> 5) % words;
    const int i1 = ((b1 - 1) >> 5) % words;
    const int s0 = (-b1) & 31;
    const uint64_t merged = (static_cast<uint64_t>(tile_u32[i0]) << 32) | static_cast<uint64_t>(tile_u32[i1]);
    return static_cast<uint16_t>((merged >> s0) & 0xFFFFu);
}

// ---------------------------------------------------------------------------
// Portable Exact IEEE-754 Binary16 Helpers & Bit-Exact Codebooks (0 ULP)
// ---------------------------------------------------------------------------
SLENDER_EXL3_HD float exl3_f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = static_cast<uint32_t>((h >> 10) & 0x1Fu);
    const uint32_t mant = static_cast<uint32_t>(h & 0x03FFu);
    uint32_t f32_bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            f32_bits = sign;
        } else {
            // Subnormal binary16 -> normal binary32
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            f32_bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        f32_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f32_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f32_bits, sizeof(out));
    return out;
}

/// Convert an exact float64 value to IEEE-754 binary16 uint16 using round-to-nearest-even.
/// Guarantees 0-ULP parity with hardware CUDA `__hadd` / `__hfma` (no float32 double-rounding).
SLENDER_EXL3_HD uint16_t exl3_f64_to_f16_rne_bits(double v) noexcept {
    uint64_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    const uint16_t sign = static_cast<uint16_t>((u >> 48) & 0x8000u);
    const int exp64 = static_cast<int>((u >> 52) & 0x7FFu);
    const uint64_t mant64 = u & 0x000FFFFFFFFFFFFFull;

    if (exp64 == 0x7FF) {
        // Inf or NaN
        return static_cast<uint16_t>(sign | 0x7C00u | (mant64 != 0u ? 0x0200u : 0u));
    }
    const int exp16 = exp64 - 1023 + 15;
    if (exp16 >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);  // overflow -> +/- Inf
    }
    if (exp16 <= 0) {
        if (exp16 < -10) return sign;  // underflow -> +/- 0
        // Subnormal binary16: full 53-bit significand shifted right by (42 + 1 - exp16)
        const uint64_t sig = (exp64 == 0 ? 0ull : (1ull << 52)) | mant64;
        const int shift = 43 - exp16;  // in [43, 53]
        const uint64_t q = sig >> shift;
        const uint64_t rem = sig & ((1ull << shift) - 1ull);
        const uint64_t half = 1ull << (shift - 1);
        const uint64_t round_up = (rem > half || (rem == half && (q & 1ull) != 0ull)) ? 1ull : 0ull;
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(q + round_up));
    }
    // Normal binary16: 52-bit mantissa -> 10-bit mantissa (shift = 42)
    const uint64_t q = mant64 >> 42;
    const uint64_t rem = mant64 & ((1ull << 42) - 1ull);
    const uint64_t half = 1ull << 41;
    uint64_t m10 = q + ((rem > half || (rem == half && (q & 1ull) != 0ull)) ? 1ull : 0ull);
    int e16 = exp16;
    if (m10 == 0x0400u) {
        m10 = 0u;
        ++e16;
        if (e16 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint16_t>(e16) << 10) | static_cast<uint16_t>(m10));
}

/// Bit-exact EXL3 codebook lookup returning IEEE-754 binary16 bit pattern (uint16_t).
/// Matches upstream `codebook.cuh` `decode_3inst<cb>` to 0 ULP across all 65536 states x 3 codebooks.
SLENDER_EXL3_HD uint16_t exl3_codebook_f16_bits(uint16_t state, uint8_t cb_id) noexcept {
    if (cb_id == kExl3CbMul1) {
        const uint32_t x = static_cast<uint32_t>(state) * kExl3Mul1Mult;
        const uint32_t bsum = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
        const double h_val  = static_cast<double>(1024u + bsum);
        const double k_inv  = static_cast<double>(exl3_f16_bits_to_f32(kExl3Mul1KInvF16));
        const double k_bias = static_cast<double>(exl3_f16_bits_to_f32(kExl3Mul1KBiasF16));
        return exl3_f64_to_f16_rne_bits(h_val * k_inv + k_bias);
    }
    uint32_t x = (cb_id == kExl3CbMcg)
                     ? (static_cast<uint32_t>(state) * kExl3McgMult)
                     : (static_cast<uint32_t>(state) * kExl3Inst3Mult + kExl3Inst3Add);
    x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const double lo = static_cast<double>(exl3_f16_bits_to_f32(static_cast<uint16_t>(x & 0xFFFFu)));
    const double hi = static_cast<double>(exl3_f16_bits_to_f32(static_cast<uint16_t>(x >> 16)));
    return exl3_f64_to_f16_rne_bits(lo + hi);
}

/// Bit-exact EXL3 codebook value widened to float32 (exact representation of the binary16 codebook value).
SLENDER_EXL3_HD float exl3_codebook_f32(uint16_t state, uint8_t cb_id) noexcept {
    return exl3_f16_bits_to_f32(exl3_codebook_f16_bits(state, cb_id));
}

}  // namespace slender::kernels
