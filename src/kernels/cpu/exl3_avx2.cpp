// src/kernels/cpu/exl3_avx2.cpp - Native ExLlamaV3 (EXL3) CPU reference & AVX2/FMA/F16C
// decode kernels (matvec, multi-token nt=1..8, and expert gate/up+SwiGLU & down projections).
//
// Design:
//   * One-time lazy thread-safe 128 KiB uint16_t[65536] FP16 LUT per codebook (3inst / mcg / mul1),
//     built from `exl3_codebook_f16_bits()` so every codebook weight is 0-ULP identical to GPU.
//   * In-register AVX2 128-point Sylvester Walsh-Hadamard transform fused with FP16 `suh`/`svh`.
//   * K-tile outer, N-tile inner traversal of `[K/16][N/16]` trellis tiles:
//       - 100% linear sequential memory reads across DDR4/DDR5
//       - Output accumulators stay L1D/L2 resident
//       - AVX2/FMA/F16C fast path decodes all 3 codebooks (3inst / mcg / mul1) directly in
//         YMM registers (0-ULP bit-exact to `exl3_codebook_f16_bits()` across all 65,536 states,
//         zero L1/L2 LUT misses, zero store-to-load forwarding stalls), with a dedicated 4x4
//         in-register transpose path for 4.0 bpw and compile-time-constant bit extraction for
//         all other bitrates (1.0 .. 8.0 bpw).
//       - FMA accumulates up to 4 tokens per pass (2 passes for 5..8 tokens), keeping all
//         accumulators 100% in YMM registers with zero spills and 0-ULP window invariance.
//   * Clean portable scalar fallback whenever AVX2+FMA+F16C is not enabled at compile time.
#include "strata/kernels/cpu/exl3_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#if (defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)) || (defined(_MSC_VER) && defined(__AVX2__))
#define STRATA_EXL3_AVX2 1
#include <immintrin.h>
#else
#define STRATA_EXL3_AVX2 0
#endif

namespace strata::kernels::cpu {
namespace {

using strata::kernels::Exl3ExpertHeader;
using strata::kernels::exl3_codebook_f16_bits;
using strata::kernels::exl3_f16_bits_to_f32;
using strata::kernels::exl3_perm_inv;
using strata::kernels::kExl3Cb3Inst;
using strata::kernels::kExl3CbMcg;
using strata::kernels::kExl3CbMul1;
using strata::kernels::kExl3FlagSharedGuSuh;
using strata::kernels::kExl3HadBlock;
using strata::kernels::kExl3HadScale;
using strata::kernels::kExl3Inst3Add;
using strata::kernels::kExl3Inst3Mult;
using strata::kernels::kExl3McgMult;
using strata::kernels::kExl3Mul1Mult;

// ---------------------------------------------------------------------------
// Lazy Thread-Safe 128 KiB FP16 LUTs (one per codebook: 0=3inst, 1=mcg, 2=mul1)
// ---------------------------------------------------------------------------
alignas(64) uint16_t g_cb_lut[3][65536];
std::once_flag g_cb_lut_once[3];

// Unaligned-safe little-endian uint32 load (compiles to a single mov on x86/ARM64).
inline uint32_t load_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// Inline stack scratch with heap fallback for very wide dimensions (keeps Windows 1 MiB stack safe).
template <size_t InlineFloats>
struct ScratchBuf {
    alignas(32) float stack_buf[InlineFloats];
    std::vector<float> heap_buf;
    float* ptr = stack_buf;

    explicit ScratchBuf(size_t count) {
        if (count > InlineFloats) {
            heap_buf.resize(count);
            ptr = heap_buf.data();
        }
    }
    float* data() noexcept { return ptr; }
};

// ---------------------------------------------------------------------------
// Fast 128-point Sylvester Walsh-Hadamard Transform (Scalar + AVX2)
// ---------------------------------------------------------------------------
inline void hadamard128_block_scalar(float* v) noexcept {
    for (int len = 1; len < kExl3HadBlock; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < kExl3HadBlock; i += step) {
            for (int j = i; j < i + len; ++j) {
                const float a = v[j];
                const float b = v[j + len];
                v[j] = a + b;
                v[j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < kExl3HadBlock; ++i) {
        v[i] *= kExl3HadScale;
    }
}

#if STRATA_EXL3_AVX2
inline __m256 fwht8_in_reg(__m256 v, __m256 sign_odd, __m256 sign_23) noexcept {
    // Stage 1 (len = 1)
    const __m256 a = _mm256_moveldup_ps(v);
    const __m256 b = _mm256_movehdup_ps(v);
    v = _mm256_add_ps(a, _mm256_xor_ps(b, sign_odd));
    // Stage 2 (len = 2)
    const __m256 lo = _mm256_shuffle_ps(v, v, 0x44);
    const __m256 hi = _mm256_shuffle_ps(v, v, 0xEE);
    v = _mm256_add_ps(lo, _mm256_xor_ps(hi, sign_23));
    // Stage 3 (len = 4)
    const __m128 l4 = _mm256_castps256_ps128(v);
    const __m128 h4 = _mm256_extractf128_ps(v, 1);
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_add_ps(l4, h4)), _mm_sub_ps(l4, h4), 1);
}

inline void fwht64_8regs(__m256 r[8]) noexcept {
    // Stage 4 (len = 8)
    for (int i = 0; i < 8; i += 2) {
        const __m256 s = _mm256_add_ps(r[i], r[i + 1]);
        const __m256 d = _mm256_sub_ps(r[i], r[i + 1]);
        r[i] = s;
        r[i + 1] = d;
    }
    // Stage 5 (len = 16)
    for (int i = 0; i < 8; i += 4) {
        for (int j = 0; j < 2; ++j) {
            const __m256 s = _mm256_add_ps(r[i + j], r[i + j + 2]);
            const __m256 d = _mm256_sub_ps(r[i + j], r[i + j + 2]);
            r[i + j] = s;
            r[i + j + 2] = d;
        }
    }
    // Stage 6 (len = 32)
    for (int j = 0; j < 4; ++j) {
        const __m256 s = _mm256_add_ps(r[j], r[j + 4]);
        const __m256 d = _mm256_sub_ps(r[j], r[j + 4]);
        r[j] = s;
        r[j + 4] = d;
    }
}

inline void hadamard128_block_avx2(const float* src, const uint16_t* pre_f16, const uint16_t* post_f16,
                                   float* dst) noexcept {
    const __m256 sign_odd = _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
    const __m256 sign_23  = _mm256_setr_ps(0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f);
    const __m256 vscale   = _mm256_set1_ps(kExl3HadScale);

    alignas(32) float half0[64];
    __m256 r[8];

    // First 64 elements
    if (pre_f16 != nullptr) {
        for (int k = 0; k < 8; ++k) {
            const __m256 x = _mm256_loadu_ps(src + 8 * k);
            const __m256 s = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pre_f16 + 8 * k)));
            r[k] = fwht8_in_reg(_mm256_mul_ps(x, s), sign_odd, sign_23);
        }
    } else {
        for (int k = 0; k < 8; ++k) {
            r[k] = fwht8_in_reg(_mm256_loadu_ps(src + 8 * k), sign_odd, sign_23);
        }
    }
    fwht64_8regs(r);
    for (int k = 0; k < 8; ++k) {
        _mm256_store_ps(half0 + 8 * k, r[k]);
    }

    // Second 64 elements
    if (pre_f16 != nullptr) {
        for (int k = 0; k < 8; ++k) {
            const __m256 x = _mm256_loadu_ps(src + 64 + 8 * k);
            const __m256 s = _mm256_cvtph_ps(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(pre_f16 + 64 + 8 * k)));
            r[k] = fwht8_in_reg(_mm256_mul_ps(x, s), sign_odd, sign_23);
        }
    } else {
        for (int k = 0; k < 8; ++k) {
            r[k] = fwht8_in_reg(_mm256_loadu_ps(src + 64 + 8 * k), sign_odd, sign_23);
        }
    }
    fwht64_8regs(r);

    // Stage 7 (len = 64) + scale (+ optional post FP16 multiply)
    if (post_f16 != nullptr) {
        for (int k = 0; k < 8; ++k) {
            const __m256 a = _mm256_load_ps(half0 + 8 * k);
            const __m256 b = r[k];
            const __m256 sv0 = _mm256_cvtph_ps(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(post_f16 + 8 * k)));
            const __m256 sv1 = _mm256_cvtph_ps(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(post_f16 + 64 + 8 * k)));
            _mm256_storeu_ps(dst + 8 * k, _mm256_mul_ps(_mm256_mul_ps(_mm256_add_ps(a, b), vscale), sv0));
            _mm256_storeu_ps(dst + 64 + 8 * k, _mm256_mul_ps(_mm256_mul_ps(_mm256_sub_ps(a, b), vscale), sv1));
        }
    } else {
        for (int k = 0; k < 8; ++k) {
            const __m256 a = _mm256_load_ps(half0 + 8 * k);
            const __m256 b = r[k];
            _mm256_storeu_ps(dst + 8 * k, _mm256_mul_ps(_mm256_add_ps(a, b), vscale));
            _mm256_storeu_ps(dst + 64 + 8 * k, _mm256_mul_ps(_mm256_sub_ps(a, b), vscale));
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// Sliding 64-bit Bit-Window Tile Decoder (Scalar / Reconstruct, 0-ULP Exact)
// ---------------------------------------------------------------------------
template <int BPW_X2>
inline void decode_tile_f16_lut(const uint8_t* tile_bytes, const uint16_t* lut,
                                uint16_t W_tile[16][16]) noexcept {
    constexpr int kWords = 4 * BPW_X2;
    constexpr int kStep0 = BPW_X2 >> 1;
    constexpr int kStep1 = BPW_X2 - kStep0;

    uint64_t win = (static_cast<uint64_t>(load_u32_le(tile_bytes + (kWords - 1) * 4)) << 32) |
                   static_cast<uint64_t>(load_u32_le(tile_bytes));
    int w_next = 1;
    int rem = 32;

    auto next_state = [&](int step) noexcept -> uint16_t {
        rem -= step;
        if (rem < 0) {
            rem += 32;
            win = (win << 32) | static_cast<uint64_t>(load_u32_le(tile_bytes + w_next * 4));
            ++w_next;
        }
        return static_cast<uint16_t>((win >> rem) & 0xFFFFu);
    };

    for (int t = 0; t < 32; ++t) {
        const int r0 = (t & 3) << 1;
        const int c0 = t >> 2;
        const int c1 = c0 + 8;
        const uint16_t s0 = next_state(kStep0);
        const uint16_t s1 = next_state(kStep1);
        const uint16_t s2 = next_state(kStep0);
        const uint16_t s3 = next_state(kStep1);
        const uint16_t s4 = next_state(kStep0);
        const uint16_t s5 = next_state(kStep1);
        const uint16_t s6 = next_state(kStep0);
        const uint16_t s7 = next_state(kStep1);
        W_tile[r0 + 0][c0] = lut[s0];
        W_tile[r0 + 1][c0] = lut[s1];
        W_tile[r0 + 8][c0] = lut[s2];
        W_tile[r0 + 9][c0] = lut[s3];
        W_tile[r0 + 0][c1] = lut[s4];
        W_tile[r0 + 1][c1] = lut[s5];
        W_tile[r0 + 8][c1] = lut[s6];
        W_tile[r0 + 9][c1] = lut[s7];
    }
}

// ---------------------------------------------------------------------------
// AVX2/FMA/F16C In-Register Codebook Decode & Tile MatVec (0-ULP Exact, Zero LUT Misses)
// ---------------------------------------------------------------------------
#if STRATA_EXL3_AVX2

// Bit-exact (0-ULP across all 65,536 states) 8-wide EXL3 codebook decode into __m256 (FP32).
// Input `st`: 8 x uint16 states zero-extended into 32-bit lanes of __m256i.
template <uint8_t CB_ID>
inline __m256 decode8_cb_avx2(__m256i st) noexcept {
    if constexpr (CB_ID == kExl3CbMul1) {
        const __m256i v_mult  = _mm256_set1_epi32(static_cast<int>(kExl3Mul1Mult));
        const __m256i v_mask  = _mm256_set1_epi32(0x00FF00FF);
        const __m256i v_ones  = _mm256_set1_epi16(1);
        const __m256i v_1024  = _mm256_set1_epi32(1024);
        const __m256  v_kinv  = _mm256_set1_ps(0.00676727294921875f);  // exact 0x1EEE
        const __m256  v_kbias = _mm256_set1_ps(-10.3828125f);          // exact 0xC931
        const __m256i x    = _mm256_mullo_epi32(st, v_mult);
        const __m256i b02  = _mm256_and_si256(x, v_mask);
        const __m256i b13  = _mm256_srli_epi16(x, 8);
        const __m256i s16  = _mm256_add_epi16(b02, b13);
        const __m256i bsum = _mm256_madd_epi16(s16, v_ones);
        const __m256  hf   = _mm256_cvtepi32_ps(_mm256_add_epi32(bsum, v_1024));
        const __m256  wf   = _mm256_fmadd_ps(hf, v_kinv, v_kbias);
        return _mm256_cvtph_ps(_mm256_cvtps_ph(wf, _MM_FROUND_TO_NEAREST_INT));
    } else {
        __m256i x;
        if constexpr (CB_ID == kExl3CbMcg) {
            x = _mm256_mullo_epi32(st, _mm256_set1_epi32(static_cast<int>(kExl3McgMult)));
        } else {
            x = _mm256_add_epi32(
                _mm256_mullo_epi32(st, _mm256_set1_epi32(static_cast<int>(kExl3Inst3Mult))),
                _mm256_set1_epi32(static_cast<int>(kExl3Inst3Add)));
        }
        x = _mm256_xor_si256(_mm256_and_si256(x, _mm256_set1_epi32(static_cast<int>(0x8FFF8FFFu))),
                             _mm256_set1_epi32(0x3B603B60));
        const __m256i lo32 = _mm256_and_si256(x, _mm256_set1_epi32(0xFFFF));
        const __m256i hi32 = _mm256_srli_epi32(x, 16);
        const __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(lo32, hi32), 0xD8);
        const __m256 flo = _mm256_cvtph_ps(_mm256_castsi256_si128(packed));
        const __m256 fhi = _mm256_cvtph_ps(_mm256_extracti128_si256(packed, 1));
        const __m256 sum = _mm256_add_ps(flo, fhi);
        return _mm256_cvtph_ps(_mm256_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT));
    }
}

// Compile-time-constant inverse Tensor-Core permutation (matches `exl3_perm_inv`).
constexpr int perm_inv_ct(int row_k, int col_n) noexcept {
    const int t = ((col_n & 7) << 2) | ((row_k & 7) >> 1);
    const int j = ((col_n >> 3) << 2) | ((row_k >> 3) << 1) | (row_k & 1);
    return (t << 3) | j;
}

// Compile-time-constant extraction of one 16-bit trellis state at (ROW_K, COL_N).
template <int BPW_X2, int ROW_K, int COL_N>
inline uint32_t extract_state_ct(const uint32_t* u) noexcept {
    constexpr int kWords = 4 * BPW_X2;
    constexpr int kIdx = perm_inv_ct(ROW_K, COL_N);
    constexpr int kB1 = (kIdx >> 1) * BPW_X2 + ((kIdx & 1) ? BPW_X2 : (BPW_X2 >> 1)) + 128 * BPW_X2;
    constexpr int kB0 = kB1 - 16;
    constexpr int kI0 = (kB0 >> 5) % kWords;
    constexpr int kI1 = ((kB1 - 1) >> 5) % kWords;
    constexpr int kS0 = (-kB1) & 31;
    if constexpr (kI0 == kI1) {
        if constexpr (kS0 == 0) {
            return u[kI1] & 0xFFFFu;
        } else {
            return (u[kI1] >> kS0) & 0xFFFFu;
        }
    } else {
        return ((u[kI1] >> kS0) | (u[kI0] << (32 - kS0))) & 0xFFFFu;
    }
}

template <int BPW_X2, int ROW_K, int COL_OFF>
inline __m256i extract8_states_ct(const uint32_t* u) noexcept {
    return _mm256_setr_epi32(
        static_cast<int>(extract_state_ct<BPW_X2, ROW_K, COL_OFF + 0>(u)),
        static_cast<int>(extract_state_ct<BPW_X2, ROW_K, COL_OFF + 1>(u)),
        static_cast<int>(extract_state_ct<BPW_X2, ROW_K, COL_OFF + 2>(u)),
        static_cast<int>(extract_state_ct<BPW_X2, ROW_K, COL_OFF + 3>(u)),
        static_cast<int>(extract_state_ct<BPW_X2, ROW_K, COL_OFF + 4>(u)),
        static_cast<int>(extract_state_ct<BPW_X2, ROW_K, COL_OFF + 5>(u)),
        static_cast<int>(extract_state_ct<BPW_X2, ROW_K, COL_OFF + 6>(u)),
        static_cast<int>(extract_state_ct<BPW_X2, ROW_K, COL_OFF + 7>(u)));
}

template <int NT>
inline void fma_row_avx2(__m256 w_lo, __m256 w_hi, const float* const* x_rot, int k_idx,
                         __m256 acc_lo[NT], __m256 acc_hi[NT]) noexcept {
    for (int t = 0; t < NT; ++t) {
        const __m256 xk = _mm256_broadcast_ss(x_rot[t] + k_idx);
        acc_lo[t] = _mm256_fmadd_ps(xk, w_lo, acc_lo[t]);
        acc_hi[t] = _mm256_fmadd_ps(xk, w_hi, acc_hi[t]);
    }
}

// Fast 4.0 bpw (BPW_X2 = 8) fused in-register 4x4 transpose + codebook decode + FMA (zero scratch).
template <uint8_t CB_ID, int NT>
inline void tile_fma_4bpw_avx2(const uint8_t* tile_bytes, const float* const* x_rot, int k_base,
                               float* const* acc, int col_base) noexcept {
    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile_bytes + 0));
    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile_bytes + 32));
    const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile_bytes + 64));
    const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile_bytes + 96));

    // Transpose 32 uint32s into C[r] = [w[r], w[4+r], w[8+r], w[12+r], w[16+r], w[20+r], w[24+r], w[28+r]]
    const __m256i a0 = _mm256_permute2x128_si256(v0, v2, 0x20);
    const __m256i a1 = _mm256_permute2x128_si256(v0, v2, 0x31);
    const __m256i a2 = _mm256_permute2x128_si256(v1, v3, 0x20);
    const __m256i a3 = _mm256_permute2x128_si256(v1, v3, 0x31);
    const __m256i u0 = _mm256_unpacklo_epi32(a0, a1);
    const __m256i u1 = _mm256_unpackhi_epi32(a0, a1);
    const __m256i u2 = _mm256_unpacklo_epi32(a2, a3);
    const __m256i u3 = _mm256_unpackhi_epi32(a2, a3);

    const __m256i C[4] = {
        _mm256_unpacklo_epi64(u0, u2),
        _mm256_unpackhi_epi64(u0, u2),
        _mm256_unpacklo_epi64(u1, u3),
        _mm256_unpackhi_epi64(u1, u3),
    };
    const __m256i rot_idx = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
    const __m256i P[4] = {
        _mm256_permutevar8x32_epi32(C[3], rot_idx),
        C[0],
        C[1],
        C[2],
    };
    const __m256i v_ffff = _mm256_set1_epi32(0xFFFF);

    __m256 acc_lo[NT];
    __m256 acc_hi[NT];
    for (int t = 0; t < NT; ++t) {
        acc_lo[t] = _mm256_loadu_ps(acc[t] + col_base);
        acc_hi[t] = _mm256_loadu_ps(acc[t] + col_base + 8);
    }

    for (int rp = 0; rp < 4; ++rp) {
        const __m256i prev = P[rp];
        const __m256i cur = C[rp];
        const int r0 = rp * 2;

        // Row r0 + 0
        {
            const __m256i st_lo = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(prev, 4), _mm256_srli_epi32(cur, 28)), v_ffff);
            const __m256i st_hi = _mm256_and_si256(_mm256_srli_epi32(cur, 12), v_ffff);
            fma_row_avx2<NT>(decode8_cb_avx2<CB_ID>(st_lo), decode8_cb_avx2<CB_ID>(st_hi),
                             x_rot, k_base + r0 + 0, acc_lo, acc_hi);
        }
        // Row r0 + 1
        {
            const __m256i st_lo = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(prev, 8), _mm256_srli_epi32(cur, 24)), v_ffff);
            const __m256i st_hi = _mm256_and_si256(_mm256_srli_epi32(cur, 8), v_ffff);
            fma_row_avx2<NT>(decode8_cb_avx2<CB_ID>(st_lo), decode8_cb_avx2<CB_ID>(st_hi),
                             x_rot, k_base + r0 + 1, acc_lo, acc_hi);
        }
        // Row r0 + 8
        {
            const __m256i st_lo = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(prev, 12), _mm256_srli_epi32(cur, 20)), v_ffff);
            const __m256i st_hi = _mm256_and_si256(_mm256_srli_epi32(cur, 4), v_ffff);
            fma_row_avx2<NT>(decode8_cb_avx2<CB_ID>(st_lo), decode8_cb_avx2<CB_ID>(st_hi),
                             x_rot, k_base + r0 + 8, acc_lo, acc_hi);
        }
        // Row r0 + 9
        {
            const __m256i st_lo = _mm256_srli_epi32(cur, 16);
            const __m256i st_hi = _mm256_and_si256(cur, v_ffff);
            fma_row_avx2<NT>(decode8_cb_avx2<CB_ID>(st_lo), decode8_cb_avx2<CB_ID>(st_hi),
                             x_rot, k_base + r0 + 9, acc_lo, acc_hi);
        }
    }

    for (int t = 0; t < NT; ++t) {
        _mm256_storeu_ps(acc[t] + col_base, acc_lo[t]);
        _mm256_storeu_ps(acc[t] + col_base + 8, acc_hi[t]);
    }
}

// Fast 2.5 bpw (BPW_X2 = 5) vectorized halfword-pair extraction + codebook decode + FMA.
// Each column c in [0..7] spans exactly 80 bits = 5 big-endian uint16 halfwords, so all 8
// columns share the exact same shift s16 in [0..15] for every row_k and col_half!
inline void load_2p5bpw_pairs_avx2(const uint8_t* tile_bytes, __m256i P[5]) noexcept {
    uint32_t u[20];
    std::memcpy(u, tile_bytes, sizeof(u));
    auto hw = [&](int idx) noexcept -> int {
        const uint32_t w = u[idx >> 1];
        return static_cast<int>((idx & 1) ? (w & 0xFFFFu) : (w >> 16));
    };
    const __m256i H0 = _mm256_setr_epi32(hw(0), hw(5), hw(10), hw(15), hw(20), hw(25), hw(30), hw(35));
    const __m256i H1 = _mm256_setr_epi32(hw(1), hw(6), hw(11), hw(16), hw(21), hw(26), hw(31), hw(36));
    const __m256i H2 = _mm256_setr_epi32(hw(2), hw(7), hw(12), hw(17), hw(22), hw(27), hw(32), hw(37));
    const __m256i H3 = _mm256_setr_epi32(hw(3), hw(8), hw(13), hw(18), hw(23), hw(28), hw(33), hw(38));
    const __m256i H4 = _mm256_setr_epi32(hw(4), hw(9), hw(14), hw(19), hw(24), hw(29), hw(34), hw(39));
    const __m256i rot_idx = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
    const __m256i Hprev = _mm256_permutevar8x32_epi32(H4, rot_idx);
    P[0] = _mm256_or_si256(_mm256_slli_epi32(Hprev, 16), H0);
    P[1] = _mm256_or_si256(_mm256_slli_epi32(H0, 16), H1);
    P[2] = _mm256_or_si256(_mm256_slli_epi32(H1, 16), H2);
    P[3] = _mm256_or_si256(_mm256_slli_epi32(H2, 16), H3);
    P[4] = _mm256_or_si256(_mm256_slli_epi32(H3, 16), H4);
}

template <int ROW_K, int COL_OFF>
inline __m256i extract8_2p5bpw_ct(const __m256i P[5], __m256i v_ffff) noexcept {
    constexpr int kIdx = perm_inv_ct(ROW_K, COL_OFF);
    constexpr int kD = (kIdx >> 1) * 5 + ((kIdx & 1) ? 5 : 2);
    constexpr int kM = (kD - 1) >> 4;
    constexpr int kS16 = (-kD) & 15;
    if constexpr (kS16 == 0) {
        return _mm256_and_si256(P[kM], v_ffff);
    } else {
        return _mm256_and_si256(_mm256_srli_epi32(P[kM], kS16), v_ffff);
    }
}

template <uint8_t CB_ID, int NT, int ROW_K>
inline void tile_row_2p5bpw_avx2(const __m256i P[5], __m256i v_ffff, const float* const* x_rot, int k_base,
                                 __m256 acc_lo[NT], __m256 acc_hi[NT]) noexcept {
    const __m256 w_lo = decode8_cb_avx2<CB_ID>(extract8_2p5bpw_ct<ROW_K, 0>(P, v_ffff));
    const __m256 w_hi = decode8_cb_avx2<CB_ID>(extract8_2p5bpw_ct<ROW_K, 8>(P, v_ffff));
    fma_row_avx2<NT>(w_lo, w_hi, x_rot, k_base + ROW_K, acc_lo, acc_hi);
}

template <uint8_t CB_ID, int NT>
inline void tile_fma_2p5bpw_avx2(const uint8_t* tile_bytes, const float* const* x_rot, int k_base,
                                 float* const* acc, int col_base) noexcept {
    __m256i P[5];
    load_2p5bpw_pairs_avx2(tile_bytes, P);
    const __m256i v_ffff = _mm256_set1_epi32(0xFFFF);

    __m256 acc_lo[NT];
    __m256 acc_hi[NT];
    for (int t = 0; t < NT; ++t) {
        acc_lo[t] = _mm256_loadu_ps(acc[t] + col_base);
        acc_hi[t] = _mm256_loadu_ps(acc[t] + col_base + 8);
    }

    tile_row_2p5bpw_avx2<CB_ID, NT, 0>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_2p5bpw_avx2<CB_ID, NT, 1>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_2p5bpw_avx2<CB_ID, NT, 8>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_2p5bpw_avx2<CB_ID, NT, 9>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_2p5bpw_avx2<CB_ID, NT, 2>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_2p5bpw_avx2<CB_ID, NT, 3>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_2p5bpw_avx2<CB_ID, NT, 10>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_2p5bpw_avx2<CB_ID, NT, 11>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_2p5bpw_avx2<CB_ID, NT, 4>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_2p5bpw_avx2<CB_ID, NT, 5>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_2p5bpw_avx2<CB_ID, NT, 12>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_2p5bpw_avx2<CB_ID, NT, 13>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_2p5bpw_avx2<CB_ID, NT, 6>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_2p5bpw_avx2<CB_ID, NT, 7>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_2p5bpw_avx2<CB_ID, NT, 14>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_2p5bpw_avx2<CB_ID, NT, 15>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);

    for (int t = 0; t < NT; ++t) {
        _mm256_storeu_ps(acc[t] + col_base, acc_lo[t]);
        _mm256_storeu_ps(acc[t] + col_base + 8, acc_hi[t]);
    }
}

// Fast 3.0 bpw (BPW_X2 = 6) vectorized halfword-pair extraction + codebook decode + FMA.
// Each column c in [0..7] spans exactly 96 bits = 3 uint32 words = 6 big-endian uint16 halfwords,
// so all 8 columns share the exact same shift s16 in [0..15] for every row_k and col_half!
inline void load_3bpw_pairs_avx2(const uint8_t* tile_bytes, __m256i P[6]) noexcept {
    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile_bytes + 0));
    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile_bytes + 32));
    const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile_bytes + 64));

    // Gather C[k][c] = u[3*c + k] for c in [0..7] purely in YMM registers (zero scalar crossings).
    const __m256i c0 = _mm256_blend_epi32(
        _mm256_blend_epi32(
            _mm256_permutevar8x32_epi32(v0, _mm256_setr_epi32(0, 3, 6, 0, 0, 0, 0, 0)),
            _mm256_permutevar8x32_epi32(v1, _mm256_setr_epi32(0, 0, 0, 1, 4, 7, 0, 0)),
            0x38),
        _mm256_permutevar8x32_epi32(v2, _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 2, 5)),
        0xC0);
    const __m256i c1 = _mm256_blend_epi32(
        _mm256_blend_epi32(
            _mm256_permutevar8x32_epi32(v0, _mm256_setr_epi32(1, 4, 7, 0, 0, 0, 0, 0)),
            _mm256_permutevar8x32_epi32(v1, _mm256_setr_epi32(0, 0, 0, 2, 5, 0, 0, 0)),
            0x18),
        _mm256_permutevar8x32_epi32(v2, _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 3, 6)),
        0xE0);
    const __m256i c2 = _mm256_blend_epi32(
        _mm256_blend_epi32(
            _mm256_permutevar8x32_epi32(v0, _mm256_setr_epi32(2, 5, 0, 0, 0, 0, 0, 0)),
            _mm256_permutevar8x32_epi32(v1, _mm256_setr_epi32(0, 0, 0, 3, 6, 0, 0, 0)),
            0x1C),
        _mm256_permutevar8x32_epi32(v2, _mm256_setr_epi32(0, 0, 0, 0, 0, 1, 4, 7)),
        0xE0);

    const __m256i rot_idx = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
    const __m256i cprev = _mm256_permutevar8x32_epi32(c2, rot_idx);
    P[0] = _mm256_or_si256(_mm256_slli_epi32(cprev, 16), _mm256_srli_epi32(c0, 16));
    P[1] = c0;
    P[2] = _mm256_or_si256(_mm256_slli_epi32(c0, 16), _mm256_srli_epi32(c1, 16));
    P[3] = c1;
    P[4] = _mm256_or_si256(_mm256_slli_epi32(c1, 16), _mm256_srli_epi32(c2, 16));
    P[5] = c2;
}

template <int ROW_K, int COL_OFF>
inline __m256i extract8_3bpw_ct(const __m256i P[6], __m256i v_ffff) noexcept {
    constexpr int kIdx = perm_inv_ct(ROW_K, COL_OFF);
    constexpr int kD = (kIdx >> 1) * 6 + ((kIdx & 1) ? 6 : 3);
    constexpr int kM = (kD - 1) >> 4;
    constexpr int kS16 = (-kD) & 15;
    if constexpr (kS16 == 0) {
        return _mm256_and_si256(P[kM], v_ffff);
    } else {
        return _mm256_and_si256(_mm256_srli_epi32(P[kM], kS16), v_ffff);
    }
}

template <uint8_t CB_ID, int NT, int ROW_K>
inline void tile_row_3bpw_avx2(const __m256i P[6], __m256i v_ffff, const float* const* x_rot, int k_base,
                               __m256 acc_lo[NT], __m256 acc_hi[NT]) noexcept {
    const __m256 w_lo = decode8_cb_avx2<CB_ID>(extract8_3bpw_ct<ROW_K, 0>(P, v_ffff));
    const __m256 w_hi = decode8_cb_avx2<CB_ID>(extract8_3bpw_ct<ROW_K, 8>(P, v_ffff));
    fma_row_avx2<NT>(w_lo, w_hi, x_rot, k_base + ROW_K, acc_lo, acc_hi);
}

template <uint8_t CB_ID, int NT>
inline void tile_fma_3bpw_avx2(const uint8_t* tile_bytes, const float* const* x_rot, int k_base,
                               float* const* acc, int col_base) noexcept {
    __m256i P[6];
    load_3bpw_pairs_avx2(tile_bytes, P);
    const __m256i v_ffff = _mm256_set1_epi32(0xFFFF);

    __m256 acc_lo[NT];
    __m256 acc_hi[NT];
    for (int t = 0; t < NT; ++t) {
        acc_lo[t] = _mm256_loadu_ps(acc[t] + col_base);
        acc_hi[t] = _mm256_loadu_ps(acc[t] + col_base + 8);
    }

    tile_row_3bpw_avx2<CB_ID, NT, 0>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3bpw_avx2<CB_ID, NT, 1>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3bpw_avx2<CB_ID, NT, 8>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3bpw_avx2<CB_ID, NT, 9>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3bpw_avx2<CB_ID, NT, 2>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3bpw_avx2<CB_ID, NT, 3>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3bpw_avx2<CB_ID, NT, 10>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3bpw_avx2<CB_ID, NT, 11>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3bpw_avx2<CB_ID, NT, 4>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3bpw_avx2<CB_ID, NT, 5>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3bpw_avx2<CB_ID, NT, 12>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3bpw_avx2<CB_ID, NT, 13>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3bpw_avx2<CB_ID, NT, 6>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3bpw_avx2<CB_ID, NT, 7>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3bpw_avx2<CB_ID, NT, 14>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3bpw_avx2<CB_ID, NT, 15>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);

    for (int t = 0; t < NT; ++t) {
        _mm256_storeu_ps(acc[t] + col_base, acc_lo[t]);
        _mm256_storeu_ps(acc[t] + col_base + 8, acc_hi[t]);
    }
}

// Fast 3.5 bpw (BPW_X2 = 7) vectorized halfword-pair extraction + codebook decode + FMA.
// Each column c in [0..7] spans exactly 112 bits = 7 big-endian uint16 halfwords, so all 8
// columns share the exact same shift s16 in [0..15] for every row_k and col_half!
inline void load_3p5bpw_pairs_avx2(const uint8_t* tile_bytes, __m256i P[7]) noexcept {
    uint32_t u[28];
    std::memcpy(u, tile_bytes, sizeof(u));
    auto hw = [&](int idx) noexcept -> int {
        const uint32_t w = u[idx >> 1];
        return static_cast<int>((idx & 1) ? (w & 0xFFFFu) : (w >> 16));
    };
    const __m256i H0 = _mm256_setr_epi32(hw(0), hw(7),  hw(14), hw(21), hw(28), hw(35), hw(42), hw(49));
    const __m256i H1 = _mm256_setr_epi32(hw(1), hw(8),  hw(15), hw(22), hw(29), hw(36), hw(43), hw(50));
    const __m256i H2 = _mm256_setr_epi32(hw(2), hw(9),  hw(16), hw(23), hw(30), hw(37), hw(44), hw(51));
    const __m256i H3 = _mm256_setr_epi32(hw(3), hw(10), hw(17), hw(24), hw(31), hw(38), hw(45), hw(52));
    const __m256i H4 = _mm256_setr_epi32(hw(4), hw(11), hw(18), hw(25), hw(32), hw(39), hw(46), hw(53));
    const __m256i H5 = _mm256_setr_epi32(hw(5), hw(12), hw(19), hw(26), hw(33), hw(40), hw(47), hw(54));
    const __m256i H6 = _mm256_setr_epi32(hw(6), hw(13), hw(20), hw(27), hw(34), hw(41), hw(48), hw(55));
    const __m256i rot_idx = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
    const __m256i Hprev = _mm256_permutevar8x32_epi32(H6, rot_idx);
    P[0] = _mm256_or_si256(_mm256_slli_epi32(Hprev, 16), H0);
    P[1] = _mm256_or_si256(_mm256_slli_epi32(H0, 16), H1);
    P[2] = _mm256_or_si256(_mm256_slli_epi32(H1, 16), H2);
    P[3] = _mm256_or_si256(_mm256_slli_epi32(H2, 16), H3);
    P[4] = _mm256_or_si256(_mm256_slli_epi32(H3, 16), H4);
    P[5] = _mm256_or_si256(_mm256_slli_epi32(H4, 16), H5);
    P[6] = _mm256_or_si256(_mm256_slli_epi32(H5, 16), H6);
}

template <int ROW_K, int COL_OFF>
inline __m256i extract8_3p5bpw_ct(const __m256i P[7], __m256i v_ffff) noexcept {
    constexpr int kIdx = perm_inv_ct(ROW_K, COL_OFF);
    constexpr int kD = (kIdx >> 1) * 7 + ((kIdx & 1) ? 7 : 3);
    constexpr int kM = (kD - 1) >> 4;
    constexpr int kS16 = (-kD) & 15;
    if constexpr (kS16 == 0) {
        return _mm256_and_si256(P[kM], v_ffff);
    } else {
        return _mm256_and_si256(_mm256_srli_epi32(P[kM], kS16), v_ffff);
    }
}

template <uint8_t CB_ID, int NT, int ROW_K>
inline void tile_row_3p5bpw_avx2(const __m256i P[7], __m256i v_ffff, const float* const* x_rot, int k_base,
                                 __m256 acc_lo[NT], __m256 acc_hi[NT]) noexcept {
    const __m256 w_lo = decode8_cb_avx2<CB_ID>(extract8_3p5bpw_ct<ROW_K, 0>(P, v_ffff));
    const __m256 w_hi = decode8_cb_avx2<CB_ID>(extract8_3p5bpw_ct<ROW_K, 8>(P, v_ffff));
    fma_row_avx2<NT>(w_lo, w_hi, x_rot, k_base + ROW_K, acc_lo, acc_hi);
}

template <uint8_t CB_ID, int NT>
inline void tile_fma_3p5bpw_avx2(const uint8_t* tile_bytes, const float* const* x_rot, int k_base,
                                 float* const* acc, int col_base) noexcept {
    __m256i P[7];
    load_3p5bpw_pairs_avx2(tile_bytes, P);
    const __m256i v_ffff = _mm256_set1_epi32(0xFFFF);

    __m256 acc_lo[NT];
    __m256 acc_hi[NT];
    for (int t = 0; t < NT; ++t) {
        acc_lo[t] = _mm256_loadu_ps(acc[t] + col_base);
        acc_hi[t] = _mm256_loadu_ps(acc[t] + col_base + 8);
    }

    tile_row_3p5bpw_avx2<CB_ID, NT, 0>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3p5bpw_avx2<CB_ID, NT, 1>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3p5bpw_avx2<CB_ID, NT, 8>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3p5bpw_avx2<CB_ID, NT, 9>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3p5bpw_avx2<CB_ID, NT, 2>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3p5bpw_avx2<CB_ID, NT, 3>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3p5bpw_avx2<CB_ID, NT, 10>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3p5bpw_avx2<CB_ID, NT, 11>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3p5bpw_avx2<CB_ID, NT, 4>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3p5bpw_avx2<CB_ID, NT, 5>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3p5bpw_avx2<CB_ID, NT, 12>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3p5bpw_avx2<CB_ID, NT, 13>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3p5bpw_avx2<CB_ID, NT, 6>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3p5bpw_avx2<CB_ID, NT, 7>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3p5bpw_avx2<CB_ID, NT, 14>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);
    tile_row_3p5bpw_avx2<CB_ID, NT, 15>(P, v_ffff, x_rot, k_base, acc_lo, acc_hi);

    for (int t = 0; t < NT; ++t) {
        _mm256_storeu_ps(acc[t] + col_base, acc_lo[t]);
        _mm256_storeu_ps(acc[t] + col_base + 8, acc_hi[t]);
    }
}

// Compile-time unrolled row helper for general BPW_X2.
template <int BPW_X2, uint8_t CB_ID, int NT, int ROW_K>
inline void tile_row_general_avx2(const uint32_t* u, const float* const* x_rot, int k_base,
                                  __m256 acc_lo[NT], __m256 acc_hi[NT]) noexcept {
    const __m256 w_lo = decode8_cb_avx2<CB_ID>(extract8_states_ct<BPW_X2, ROW_K, 0>(u));
    const __m256 w_hi = decode8_cb_avx2<CB_ID>(extract8_states_ct<BPW_X2, ROW_K, 8>(u));
    fma_row_avx2<NT>(w_lo, w_hi, x_rot, k_base + ROW_K, acc_lo, acc_hi);
}

template <int BPW_X2, uint8_t CB_ID, int NT>
inline void tile_fma_general_avx2(const uint8_t* tile_bytes, const float* const* x_rot, int k_base,
                                  float* const* acc, int col_base) noexcept {
    constexpr int kWords = 4 * BPW_X2;
    alignas(32) uint32_t u[kWords];
    std::memcpy(u, tile_bytes, sizeof(u));

    __m256 acc_lo[NT];
    __m256 acc_hi[NT];
    for (int t = 0; t < NT; ++t) {
        acc_lo[t] = _mm256_loadu_ps(acc[t] + col_base);
        acc_hi[t] = _mm256_loadu_ps(acc[t] + col_base + 8);
    }

    // Order matches Tensor-Core per-column accumulation order for 0-ULP parity with scalar reference.
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 0>(u, x_rot, k_base, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 1>(u, x_rot, k_base, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 8>(u, x_rot, k_base, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 9>(u, x_rot, k_base, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 2>(u, x_rot, k_base, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 3>(u, x_rot, k_base, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 10>(u, x_rot, k_base, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 11>(u, x_rot, k_base, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 4>(u, x_rot, k_base, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 5>(u, x_rot, k_base, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 12>(u, x_rot, k_base, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 13>(u, x_rot, k_base, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 6>(u, x_rot, k_base, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 7>(u, x_rot, k_base, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 14>(u, x_rot, k_base, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 15>(u, x_rot, k_base, acc_lo, acc_hi);

    for (int t = 0; t < NT; ++t) {
        _mm256_storeu_ps(acc[t] + col_base, acc_lo[t]);
        _mm256_storeu_ps(acc[t] + col_base + 8, acc_hi[t]);
    }
}

// For nt in [5..8], decode once into 1 KiB float32 tile buffer (stays 100% in L1D, aligned 32B loads,
// zero store-to-load width mismatch!) and run two register-resident 4-token FMA passes.
template <int BPW_X2, uint8_t CB_ID>
inline void decode_tile_f32_avx2(const uint8_t* tile_bytes, float W_f32[16][16]) noexcept {
    if constexpr (BPW_X2 == 8) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile_bytes + 0));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile_bytes + 32));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile_bytes + 64));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile_bytes + 96));
        const __m256i a0 = _mm256_permute2x128_si256(v0, v2, 0x20);
        const __m256i a1 = _mm256_permute2x128_si256(v0, v2, 0x31);
        const __m256i a2 = _mm256_permute2x128_si256(v1, v3, 0x20);
        const __m256i a3 = _mm256_permute2x128_si256(v1, v3, 0x31);
        const __m256i u0 = _mm256_unpacklo_epi32(a0, a1);
        const __m256i u1 = _mm256_unpackhi_epi32(a0, a1);
        const __m256i u2 = _mm256_unpacklo_epi32(a2, a3);
        const __m256i u3 = _mm256_unpackhi_epi32(a2, a3);
        const __m256i C[4] = {
            _mm256_unpacklo_epi64(u0, u2), _mm256_unpackhi_epi64(u0, u2),
            _mm256_unpacklo_epi64(u1, u3), _mm256_unpackhi_epi64(u1, u3),
        };
        const __m256i rot_idx = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
        const __m256i P[4] = {_mm256_permutevar8x32_epi32(C[3], rot_idx), C[0], C[1], C[2]};
        const __m256i v_ffff = _mm256_set1_epi32(0xFFFF);
        for (int rp = 0; rp < 4; ++rp) {
            const __m256i prev = P[rp];
            const __m256i cur = C[rp];
            const int r0 = rp * 2;
            _mm256_store_ps(&W_f32[r0 + 0][0], decode8_cb_avx2<CB_ID>(_mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(prev, 4), _mm256_srli_epi32(cur, 28)), v_ffff)));
            _mm256_store_ps(&W_f32[r0 + 0][8], decode8_cb_avx2<CB_ID>(_mm256_and_si256(_mm256_srli_epi32(cur, 12), v_ffff)));
            _mm256_store_ps(&W_f32[r0 + 1][0], decode8_cb_avx2<CB_ID>(_mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(prev, 8), _mm256_srli_epi32(cur, 24)), v_ffff)));
            _mm256_store_ps(&W_f32[r0 + 1][8], decode8_cb_avx2<CB_ID>(_mm256_and_si256(_mm256_srli_epi32(cur, 8), v_ffff)));
            _mm256_store_ps(&W_f32[r0 + 8][0], decode8_cb_avx2<CB_ID>(_mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(prev, 12), _mm256_srli_epi32(cur, 20)), v_ffff)));
            _mm256_store_ps(&W_f32[r0 + 8][8], decode8_cb_avx2<CB_ID>(_mm256_and_si256(_mm256_srli_epi32(cur, 4), v_ffff)));
            _mm256_store_ps(&W_f32[r0 + 9][0], decode8_cb_avx2<CB_ID>(_mm256_srli_epi32(cur, 16)));
            _mm256_store_ps(&W_f32[r0 + 9][8], decode8_cb_avx2<CB_ID>(_mm256_and_si256(cur, v_ffff)));
        }
    } else if constexpr (BPW_X2 == 7) {
        __m256i P[7];
        load_3p5bpw_pairs_avx2(tile_bytes, P);
        const __m256i v_ffff = _mm256_set1_epi32(0xFFFF);
        auto store_row = [&]<int ROW_K>() {
            _mm256_store_ps(&W_f32[ROW_K][0], decode8_cb_avx2<CB_ID>(extract8_3p5bpw_ct<ROW_K, 0>(P, v_ffff)));
            _mm256_store_ps(&W_f32[ROW_K][8], decode8_cb_avx2<CB_ID>(extract8_3p5bpw_ct<ROW_K, 8>(P, v_ffff)));
        };
        store_row.template operator()<0>();  store_row.template operator()<1>();
        store_row.template operator()<2>();  store_row.template operator()<3>();
        store_row.template operator()<4>();  store_row.template operator()<5>();
        store_row.template operator()<6>();  store_row.template operator()<7>();
        store_row.template operator()<8>();  store_row.template operator()<9>();
        store_row.template operator()<10>(); store_row.template operator()<11>();
        store_row.template operator()<12>(); store_row.template operator()<13>();
        store_row.template operator()<14>(); store_row.template operator()<15>();
    } else if constexpr (BPW_X2 == 6) {
        __m256i P[6];
        load_3bpw_pairs_avx2(tile_bytes, P);
        const __m256i v_ffff = _mm256_set1_epi32(0xFFFF);
        auto store_row = [&]<int ROW_K>() {
            _mm256_store_ps(&W_f32[ROW_K][0], decode8_cb_avx2<CB_ID>(extract8_3bpw_ct<ROW_K, 0>(P, v_ffff)));
            _mm256_store_ps(&W_f32[ROW_K][8], decode8_cb_avx2<CB_ID>(extract8_3bpw_ct<ROW_K, 8>(P, v_ffff)));
        };
        store_row.template operator()<0>();  store_row.template operator()<1>();
        store_row.template operator()<2>();  store_row.template operator()<3>();
        store_row.template operator()<4>();  store_row.template operator()<5>();
        store_row.template operator()<6>();  store_row.template operator()<7>();
        store_row.template operator()<8>();  store_row.template operator()<9>();
        store_row.template operator()<10>(); store_row.template operator()<11>();
        store_row.template operator()<12>(); store_row.template operator()<13>();
        store_row.template operator()<14>(); store_row.template operator()<15>();
    } else if constexpr (BPW_X2 == 5) {
        __m256i P[5];
        load_2p5bpw_pairs_avx2(tile_bytes, P);
        const __m256i v_ffff = _mm256_set1_epi32(0xFFFF);
        auto store_row = [&]<int ROW_K>() {
            _mm256_store_ps(&W_f32[ROW_K][0], decode8_cb_avx2<CB_ID>(extract8_2p5bpw_ct<ROW_K, 0>(P, v_ffff)));
            _mm256_store_ps(&W_f32[ROW_K][8], decode8_cb_avx2<CB_ID>(extract8_2p5bpw_ct<ROW_K, 8>(P, v_ffff)));
        };
        store_row.template operator()<0>();  store_row.template operator()<1>();
        store_row.template operator()<2>();  store_row.template operator()<3>();
        store_row.template operator()<4>();  store_row.template operator()<5>();
        store_row.template operator()<6>();  store_row.template operator()<7>();
        store_row.template operator()<8>();  store_row.template operator()<9>();
        store_row.template operator()<10>(); store_row.template operator()<11>();
        store_row.template operator()<12>(); store_row.template operator()<13>();
        store_row.template operator()<14>(); store_row.template operator()<15>();
    } else {
        constexpr int kWords = 4 * BPW_X2;
        alignas(32) uint32_t u[kWords];
        std::memcpy(u, tile_bytes, sizeof(u));
        auto store_row = [&]<int ROW_K>() {
            _mm256_store_ps(&W_f32[ROW_K][0], decode8_cb_avx2<CB_ID>(extract8_states_ct<BPW_X2, ROW_K, 0>(u)));
            _mm256_store_ps(&W_f32[ROW_K][8], decode8_cb_avx2<CB_ID>(extract8_states_ct<BPW_X2, ROW_K, 8>(u)));
        };
        store_row.template operator()<0>();  store_row.template operator()<1>();
        store_row.template operator()<2>();  store_row.template operator()<3>();
        store_row.template operator()<4>();  store_row.template operator()<5>();
        store_row.template operator()<6>();  store_row.template operator()<7>();
        store_row.template operator()<8>();  store_row.template operator()<9>();
        store_row.template operator()<10>(); store_row.template operator()<11>();
        store_row.template operator()<12>(); store_row.template operator()<13>();
        store_row.template operator()<14>(); store_row.template operator()<15>();
    }
}

template <int NT>
inline void fma_decoded_tile_avx2(const float W_f32[16][16], const float* const* x_rot, int k_base,
                                  float* const* acc, int col_base) noexcept {
    __m256 acc_lo[NT];
    __m256 acc_hi[NT];
    for (int t = 0; t < NT; ++t) {
        acc_lo[t] = _mm256_loadu_ps(acc[t] + col_base);
        acc_hi[t] = _mm256_loadu_ps(acc[t] + col_base + 8);
    }
    static constexpr int kRowOrder[16] = {0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15};
    for (int ri = 0; ri < 16; ++ri) {
        const int k = kRowOrder[ri];
        const __m256 w_lo = _mm256_load_ps(&W_f32[k][0]);
        const __m256 w_hi = _mm256_load_ps(&W_f32[k][8]);
        fma_row_avx2<NT>(w_lo, w_hi, x_rot, k_base + k, acc_lo, acc_hi);
    }
    for (int t = 0; t < NT; ++t) {
        _mm256_storeu_ps(acc[t] + col_base, acc_lo[t]);
        _mm256_storeu_ps(acc[t] + col_base + 8, acc_hi[t]);
    }
}

template <int BPW_X2, uint8_t CB_ID>
void matvec_inner_avx2_nt58(const float* const* x_rot, int nt, const uint16_t* trellis, int K, int N,
                            int cb_start, int cb_end, float* const* acc) noexcept {
    const int kt_count = K >> 4;
    const int nt_total = N >> 4;
    const int nt_tile_start = cb_start >> 4;
    const int nt_tile_end = cb_end >> 4;
    const int Nc = cb_end - cb_start;
    constexpr size_t kTileBytes = static_cast<size_t>(16 * BPW_X2);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(trellis);

    for (int t = 0; t < nt; ++t) {
        std::memset(acc[t], 0, static_cast<size_t>(Nc) * sizeof(float));
    }

    alignas(32) float W_f32[16][16];
    for (int kt = 0; kt < kt_count; ++kt) {
        const int k_base = kt << 4;
        const size_t row_tile_off = static_cast<size_t>(kt) * static_cast<size_t>(nt_total);
        for (int nti = nt_tile_start; nti < nt_tile_end; ++nti) {
            const uint8_t* tile_bytes = base + (row_tile_off + static_cast<size_t>(nti)) * kTileBytes;
            if (nti + 4 < nt_tile_end) {
                _mm_prefetch(reinterpret_cast<const char*>(tile_bytes + 4 * kTileBytes), _MM_HINT_T0);
            } else if (kt + 1 < kt_count) {
                const int pf_nti = nt_tile_start + (nti + 4 - nt_tile_end);
                if (pf_nti < nt_tile_end) {
                    const size_t next_row_off = static_cast<size_t>(kt + 1) * static_cast<size_t>(nt_total);
                    _mm_prefetch(reinterpret_cast<const char*>(
                                     base + (next_row_off + static_cast<size_t>(pf_nti)) * kTileBytes),
                                 _MM_HINT_T0);
                }
            }
            const int col_base = (nti - nt_tile_start) << 4;
            decode_tile_f32_avx2<BPW_X2, CB_ID>(tile_bytes, W_f32);
            fma_decoded_tile_avx2<4>(W_f32, x_rot, k_base, acc, col_base);
            switch (nt - 4) {
                case 1: fma_decoded_tile_avx2<1>(W_f32, x_rot + 4, k_base, acc + 4, col_base); break;
                case 2: fma_decoded_tile_avx2<2>(W_f32, x_rot + 4, k_base, acc + 4, col_base); break;
                case 3: fma_decoded_tile_avx2<3>(W_f32, x_rot + 4, k_base, acc + 4, col_base); break;
                case 4: fma_decoded_tile_avx2<4>(W_f32, x_rot + 4, k_base, acc + 4, col_base); break;
                default: break;
            }
        }
    }
}

template <int BPW_X2, uint8_t CB_ID, int NT>
void matvec_inner_avx2_nt(const float* const* x_rot, const uint16_t* trellis, int K, int N,
                          int cb_start, int cb_end, float* const* acc) noexcept {
    const int kt_count = K >> 4;
    const int nt_total = N >> 4;
    const int nt_tile_start = cb_start >> 4;
    const int nt_tile_end = cb_end >> 4;
    const int Nc = cb_end - cb_start;
    constexpr size_t kTileBytes = static_cast<size_t>(16 * BPW_X2);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(trellis);

    for (int t = 0; t < NT; ++t) {
        std::memset(acc[t], 0, static_cast<size_t>(Nc) * sizeof(float));
    }

    for (int kt = 0; kt < kt_count; ++kt) {
        const int k_base = kt << 4;
        const size_t row_tile_off = static_cast<size_t>(kt) * static_cast<size_t>(nt_total);
        for (int nti = nt_tile_start; nti < nt_tile_end; ++nti) {
            const uint8_t* tile_bytes = base + (row_tile_off + static_cast<size_t>(nti)) * kTileBytes;
            if (nti + 4 < nt_tile_end) {
                _mm_prefetch(reinterpret_cast<const char*>(tile_bytes + 4 * kTileBytes), _MM_HINT_T0);
            } else if (kt + 1 < kt_count) {
                const int pf_nti = nt_tile_start + (nti + 4 - nt_tile_end);
                if (pf_nti < nt_tile_end) {
                    const size_t next_row_off = static_cast<size_t>(kt + 1) * static_cast<size_t>(nt_total);
                    _mm_prefetch(reinterpret_cast<const char*>(
                                     base + (next_row_off + static_cast<size_t>(pf_nti)) * kTileBytes),
                                 _MM_HINT_T0);
                }
            }
            const int col_base = (nti - nt_tile_start) << 4;
            if constexpr (BPW_X2 == 8) {
                tile_fma_4bpw_avx2<CB_ID, NT>(tile_bytes, x_rot, k_base, acc, col_base);
            } else if constexpr (BPW_X2 == 7) {
                tile_fma_3p5bpw_avx2<CB_ID, NT>(tile_bytes, x_rot, k_base, acc, col_base);
            } else if constexpr (BPW_X2 == 6) {
                tile_fma_3bpw_avx2<CB_ID, NT>(tile_bytes, x_rot, k_base, acc, col_base);
            } else if constexpr (BPW_X2 == 5) {
                tile_fma_2p5bpw_avx2<CB_ID, NT>(tile_bytes, x_rot, k_base, acc, col_base);
            } else {
                tile_fma_general_avx2<BPW_X2, CB_ID, NT>(tile_bytes, x_rot, k_base, acc, col_base);
            }
        }
    }
}

template <int BPW_X2, uint8_t CB_ID>
void matvec_inner_avx2_cb(const float* const* x_rot, int nt, const uint16_t* trellis, int K, int N,
                          int cb_start, int cb_end, float* const* acc) noexcept {
    switch (nt) {
        case 1: matvec_inner_avx2_nt<BPW_X2, CB_ID, 1>(x_rot, trellis, K, N, cb_start, cb_end, acc); break;
        case 2: matvec_inner_avx2_nt<BPW_X2, CB_ID, 2>(x_rot, trellis, K, N, cb_start, cb_end, acc); break;
        case 3: matvec_inner_avx2_nt<BPW_X2, CB_ID, 3>(x_rot, trellis, K, N, cb_start, cb_end, acc); break;
        case 4: matvec_inner_avx2_nt<BPW_X2, CB_ID, 4>(x_rot, trellis, K, N, cb_start, cb_end, acc); break;
        case 5:
        case 6:
        case 7:
        case 8: matvec_inner_avx2_nt58<BPW_X2, CB_ID>(x_rot, nt, trellis, K, N, cb_start, cb_end, acc); break;
        default: break;
    }
}

template <int BPW_X2>
void matvec_inner_bpw(const float* const* x_rot, int nt, const uint16_t* trellis, int K, int N,
                      uint8_t cb_id, int cb_start, int cb_end, float* const* acc) noexcept {
    switch (cb_id) {
        case kExl3CbMul1: matvec_inner_avx2_cb<BPW_X2, kExl3CbMul1>(x_rot, nt, trellis, K, N, cb_start, cb_end, acc); break;
        case kExl3CbMcg:  matvec_inner_avx2_cb<BPW_X2, kExl3CbMcg>(x_rot, nt, trellis, K, N, cb_start, cb_end, acc);  break;
        default:          matvec_inner_avx2_cb<BPW_X2, kExl3Cb3Inst>(x_rot, nt, trellis, K, N, cb_start, cb_end, acc); break;
    }
}

#else

template <int BPW_X2>
void matvec_inner_bpw(const float* const* x_rot, int nt, const uint16_t* trellis, int K, int N,
                      uint8_t cb_id, int cb_start, int cb_end, float* const* acc) noexcept {
    const uint16_t* lut = exl3_codebook_lut_f16(cb_id);
    const int kt_count = K >> 4;
    const int nt_total = N >> 4;
    const int nt_tile_start = cb_start >> 4;
    const int nt_tile_end = cb_end >> 4;
    const int Nc = cb_end - cb_start;
    constexpr size_t kTileBytes = static_cast<size_t>(16 * BPW_X2);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(trellis);

    for (int t = 0; t < nt; ++t) {
        std::memset(acc[t], 0, static_cast<size_t>(Nc) * sizeof(float));
    }

    static constexpr int kRowOrder[16] = {0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15};
    uint16_t W_tile[16][16];
    float wf[16][16];
    for (int kt = 0; kt < kt_count; ++kt) {
        const int k_base = kt << 4;
        const size_t row_tile_off = static_cast<size_t>(kt) * static_cast<size_t>(nt_total);
        for (int nti = nt_tile_start; nti < nt_tile_end; ++nti) {
            const uint8_t* tile_bytes = base + (row_tile_off + static_cast<size_t>(nti)) * kTileBytes;
            decode_tile_f16_lut<BPW_X2>(tile_bytes, lut, W_tile);
            for (int k = 0; k < 16; ++k) {
                for (int n = 0; n < 16; ++n) {
                    wf[k][n] = exl3_f16_bits_to_f32(W_tile[k][n]);
                }
            }
            const int col_base = (nti - nt_tile_start) << 4;
            for (int t = 0; t < nt; ++t) {
                float* out = acc[t] + col_base;
                const float* xk_ptr = x_rot[t] + k_base;
                for (int ri = 0; ri < 16; ++ri) {
                    const int k = kRowOrder[ri];
                    const float xk = xk_ptr[k];
                    const float* wrow = wf[k];
                    for (int n = 0; n < 16; ++n) {
                        out[n] += xk * wrow[n];
                    }
                }
            }
        }
    }
}

#endif

void matvec_inner_dispatch(const float* const* x_rot, int nt, const uint16_t* trellis, int K, int N,
                           int bpw_x2, uint8_t cb_id, int cb_start, int cb_end, float* const* acc) noexcept {
    switch (bpw_x2) {
        case 2:  matvec_inner_bpw<2>(x_rot, nt, trellis, K, N, cb_id, cb_start, cb_end, acc);  break;
        case 3:  matvec_inner_bpw<3>(x_rot, nt, trellis, K, N, cb_id, cb_start, cb_end, acc);  break;
        case 4:  matvec_inner_bpw<4>(x_rot, nt, trellis, K, N, cb_id, cb_start, cb_end, acc);  break;
        case 5:  matvec_inner_bpw<5>(x_rot, nt, trellis, K, N, cb_id, cb_start, cb_end, acc);  break;
        case 6:  matvec_inner_bpw<6>(x_rot, nt, trellis, K, N, cb_id, cb_start, cb_end, acc);  break;
        case 7:  matvec_inner_bpw<7>(x_rot, nt, trellis, K, N, cb_id, cb_start, cb_end, acc);  break;
        case 8:  matvec_inner_bpw<8>(x_rot, nt, trellis, K, N, cb_id, cb_start, cb_end, acc);  break;
        case 10: matvec_inner_bpw<10>(x_rot, nt, trellis, K, N, cb_id, cb_start, cb_end, acc); break;
        case 12: matvec_inner_bpw<12>(x_rot, nt, trellis, K, N, cb_id, cb_start, cb_end, acc); break;
        case 14: matvec_inner_bpw<14>(x_rot, nt, trellis, K, N, cb_id, cb_start, cb_end, acc); break;
        case 16: matvec_inner_bpw<16>(x_rot, nt, trellis, K, N, cb_id, cb_start, cb_end, acc); break;
        default: break;
    }
}

template <int BPW_X2>
void reconstruct_inner_bpw(const uint16_t* trellis, int K, int N, const uint16_t* lut,
                           uint16_t* out_f16) noexcept {
    const int kt_count = K >> 4;
    const int nt_count = N >> 4;
    constexpr size_t kTileBytes = static_cast<size_t>(16 * BPW_X2);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(trellis);
    alignas(32) uint16_t W_tile[16][16];
    for (int kt = 0; kt < kt_count; ++kt) {
        for (int nti = 0; nti < nt_count; ++nti) {
            const uint8_t* tile_bytes =
                base + (static_cast<size_t>(kt) * static_cast<size_t>(nt_count) + static_cast<size_t>(nti)) * kTileBytes;
            decode_tile_f16_lut<BPW_X2>(tile_bytes, lut, W_tile);
            for (int r = 0; r < 16; ++r) {
                uint16_t* dst = out_f16 + static_cast<size_t>(kt * 16 + r) * static_cast<size_t>(N) +
                                static_cast<size_t>(nti * 16);
                std::memcpy(dst, W_tile[r], 16 * sizeof(uint16_t));
            }
        }
    }
}

inline float apply_act_pair(float g, float u, int act_fn) noexcept {
    if (act_fn == 1) {
        return 0.5f * g * (1.0f + std::tanh(0.7978845608028654f * g * (1.0f + 0.044715f * g * g))) * u;
    }
    return (g / (1.0f + std::exp(-g))) * u;
}

}  // namespace

bool exl3_cpu_has_avx2_kernel() noexcept {
#if STRATA_EXL3_AVX2
    return true;
#else
    return false;
#endif
}

const uint16_t* exl3_codebook_lut_f16(uint8_t cb_id) {
    const uint8_t id = (cb_id <= kExl3CbMul1) ? cb_id : kExl3Cb3Inst;
    std::call_once(g_cb_lut_once[id], [id]() {
        for (uint32_t s = 0; s < 65536u; ++s) {
            g_cb_lut[id][s] = exl3_codebook_f16_bits(static_cast<uint16_t>(s), id);
        }
    });
    return g_cb_lut[id];
}

void hadamard128_f32_scalar(float* x, int n) {
    for (int off = 0; off < n; off += kExl3HadBlock) {
        hadamard128_block_scalar(x + off);
    }
}

void hadamard128_f32(float* x, int n) {
#if STRATA_EXL3_AVX2
    for (int off = 0; off < n; off += kExl3HadBlock) {
        hadamard128_block_avx2(x + off, nullptr, nullptr, x + off);
    }
#else
    hadamard128_f32_scalar(x, n);
#endif
}

void exl3_apply_suh_had128(const float* x, const uint16_t* suh_f16, float* out, int n) {
#if STRATA_EXL3_AVX2
    for (int off = 0; off < n; off += kExl3HadBlock) {
        hadamard128_block_avx2(x + off, suh_f16 + off, nullptr, out + off);
    }
#else
    for (int i = 0; i < n; ++i) {
        out[i] = x[i] * exl3_f16_bits_to_f32(suh_f16[i]);
    }
    hadamard128_f32_scalar(out, n);
#endif
}

void exl3_apply_had128_svh(const float* in, const uint16_t* svh_f16, float* out, int n) {
#if STRATA_EXL3_AVX2
    for (int off = 0; off < n; off += kExl3HadBlock) {
        hadamard128_block_avx2(in + off, nullptr, svh_f16 + off, out + off);
    }
#else
    if (out != in) {
        std::memcpy(out, in, static_cast<size_t>(n) * sizeof(float));
    }
    hadamard128_f32_scalar(out, n);
    for (int i = 0; i < n; ++i) {
        out[i] *= exl3_f16_bits_to_f32(svh_f16[i]);
    }
#endif
}

void exl3_reconstruct_inner_f16(const uint16_t* trellis, int K, int N, int bpw_x2, uint8_t cb_id,
                                uint16_t* out_f16) {
    const uint16_t* lut = exl3_codebook_lut_f16(cb_id);
    switch (bpw_x2) {
        case 2:  reconstruct_inner_bpw<2>(trellis, K, N, lut, out_f16);  break;
        case 3:  reconstruct_inner_bpw<3>(trellis, K, N, lut, out_f16);  break;
        case 4:  reconstruct_inner_bpw<4>(trellis, K, N, lut, out_f16);  break;
        case 5:  reconstruct_inner_bpw<5>(trellis, K, N, lut, out_f16);  break;
        case 6:  reconstruct_inner_bpw<6>(trellis, K, N, lut, out_f16);  break;
        case 7:  reconstruct_inner_bpw<7>(trellis, K, N, lut, out_f16);  break;
        case 8:  reconstruct_inner_bpw<8>(trellis, K, N, lut, out_f16);  break;
        case 10: reconstruct_inner_bpw<10>(trellis, K, N, lut, out_f16); break;
        case 12: reconstruct_inner_bpw<12>(trellis, K, N, lut, out_f16); break;
        case 14: reconstruct_inner_bpw<14>(trellis, K, N, lut, out_f16); break;
        case 16: reconstruct_inner_bpw<16>(trellis, K, N, lut, out_f16); break;
        default: break;
    }
}

void exl3_reconstruct_f32(const uint16_t* trellis, const uint16_t* suh_f16, const uint16_t* svh_f16,
                          int K, int N, int bpw_x2, uint8_t cb_id, float* out_f32) {
    std::vector<uint16_t> inner_f16(static_cast<size_t>(K) * static_cast<size_t>(N));
    exl3_reconstruct_inner_f16(trellis, K, N, bpw_x2, cb_id, inner_f16.data());

    for (size_t i = 0; i < inner_f16.size(); ++i) {
        out_f32[i] = exl3_f16_bits_to_f32(inner_f16[i]);
    }

    // Left H_128 along K (columns) + diag(suh)
    std::vector<float> col(static_cast<size_t>(K));
    std::vector<float> suh_f32(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) {
        suh_f32[static_cast<size_t>(k)] = exl3_f16_bits_to_f32(suh_f16[k]);
    }
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            col[static_cast<size_t>(k)] = out_f32[static_cast<size_t>(k) * static_cast<size_t>(N) + static_cast<size_t>(n)];
        }
        hadamard128_f32(col.data(), K);
        for (int k = 0; k < K; ++k) {
            out_f32[static_cast<size_t>(k) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
                col[static_cast<size_t>(k)] * suh_f32[static_cast<size_t>(k)];
        }
    }

    // Right H_128 along N (rows) + diag(svh)
    for (int k = 0; k < K; ++k) {
        float* row = out_f32 + static_cast<size_t>(k) * static_cast<size_t>(N);
        exl3_apply_had128_svh(row, svh_f16, row, N);
    }
}

void exl3_matvec_scalar(const float* x_f32, const uint16_t* trellis, const uint16_t* suh_f16,
                        const uint16_t* svh_f16, int K, int N, int bpw_x2, uint8_t cb_id,
                        float* y_out) {
    const uint16_t* lut = exl3_codebook_lut_f16(cb_id);
    std::vector<float> x_rot(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) {
        x_rot[static_cast<size_t>(k)] = x_f32[k] * exl3_f16_bits_to_f32(suh_f16[k]);
    }
    hadamard128_f32_scalar(x_rot.data(), K);

    std::vector<float> acc(static_cast<size_t>(N), 0.0f);
    const int kt_count = K >> 4;
    const int nt_count = N >> 4;
    const size_t tile_words = static_cast<size_t>(4 * bpw_x2);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(trellis);
    std::vector<uint32_t> tile_u32(tile_words);

    for (int kt = 0; kt < kt_count; ++kt) {
        const int k_base = kt << 4;
        for (int nti = 0; nti < nt_count; ++nti) {
            const int n_base = nti << 4;
            const uint8_t* tb =
                base + (static_cast<size_t>(kt) * static_cast<size_t>(nt_count) + static_cast<size_t>(nti)) *
                           (tile_words * sizeof(uint32_t));
            std::memcpy(tile_u32.data(), tb, tile_words * sizeof(uint32_t));
            for (int idx = 0; idx < 256; ++idx) {
                const uint16_t state = strata::kernels::exl3_extract_state(tile_u32.data(), idx, bpw_x2);
                const float w = exl3_f16_bits_to_f32(lut[state]);
                const uint8_t perm = strata::kernels::kExl3TensorCorePerm[idx];
                const int r = perm >> 4;
                const int c = perm & 15;
                acc[static_cast<size_t>(n_base + c)] += x_rot[static_cast<size_t>(k_base + r)] * w;
            }
        }
    }

    hadamard128_f32_scalar(acc.data(), N);
    for (int n = 0; n < N; ++n) {
        y_out[n] = acc[static_cast<size_t>(n)] * exl3_f16_bits_to_f32(svh_f16[n]);
    }
}

void exl3_matvec_nt(const float* x_f32, int nt, const uint16_t* trellis, const uint16_t* suh_f16,
                    const uint16_t* svh_f16, int K, int N, int bpw_x2, uint8_t cb_id,
                    float* y_out, int col_start, int col_end) {
    if (nt <= 0 || K <= 0 || N <= 0) return;
    if (col_end < 0 || col_end > N) col_end = N;
    if (col_start < 0) col_start = 0;
    if (col_start >= col_end) return;

    const int cb_start = col_start & ~127;
    const int cb_end = (std::min)(N, (col_end + 127) & ~127);
    const int Nc = cb_end - cb_start;
    const bool aligned_full = (col_start == cb_start && col_end == cb_end);

    ScratchBuf<16384> x_rot_buf(static_cast<size_t>((std::min)(nt, kExl3MaxBatchTokens)) * static_cast<size_t>(K));
    ScratchBuf<16384> acc_buf(static_cast<size_t>((std::min)(nt, kExl3MaxBatchTokens)) * static_cast<size_t>(Nc));

    for (int t0 = 0; t0 < nt; t0 += kExl3MaxBatchTokens) {
        const int tc = (std::min)(nt - t0, kExl3MaxBatchTokens);
        const float* x_ptrs[kExl3MaxBatchTokens];
        float* acc_ptrs[kExl3MaxBatchTokens];
        for (int t = 0; t < tc; ++t) {
            float* xr = x_rot_buf.data() + static_cast<size_t>(t) * static_cast<size_t>(K);
            exl3_apply_suh_had128(x_f32 + static_cast<size_t>(t0 + t) * static_cast<size_t>(K), suh_f16, xr, K);
            x_ptrs[t] = xr;
            acc_ptrs[t] = acc_buf.data() + static_cast<size_t>(t) * static_cast<size_t>(Nc);
        }

        matvec_inner_dispatch(x_ptrs, tc, trellis, K, N, bpw_x2, cb_id, cb_start, cb_end, acc_ptrs);

        for (int t = 0; t < tc; ++t) {
            float* dst = y_out + static_cast<size_t>(t0 + t) * static_cast<size_t>(N);
            if (aligned_full) {
                exl3_apply_had128_svh(acc_ptrs[t], svh_f16 + cb_start, dst + cb_start, Nc);
            } else {
                exl3_apply_had128_svh(acc_ptrs[t], svh_f16 + cb_start, acc_ptrs[t], Nc);
                std::memcpy(dst + col_start, acc_ptrs[t] + (col_start - cb_start),
                            static_cast<size_t>(col_end - col_start) * sizeof(float));
            }
        }
    }
}

void exl3_expert_gu_rows(const uint8_t* blob, const void* const* act, int nt, int n_embd, int n_ff,
                         float* const* ff, int row_start, int row_end, int act_fn) {
    if (nt <= 0 || row_start >= row_end) return;
    Exl3ExpertHeader hdr{};
    std::memcpy(&hdr, blob, sizeof(hdr));

    const int K = n_embd > 0 ? n_embd : static_cast<int>(hdr.n_embd);
    const int N = n_ff > 0 ? n_ff : static_cast<int>(hdr.n_ff);
    if (row_start < 0) row_start = 0;
    if (row_end > N) row_end = N;
    if (row_start >= row_end) return;

    const int cb_start = row_start & ~127;
    const int cb_end = (std::min)(N, (row_end + 127) & ~127);
    const int Nc = cb_end - cb_start;
    const bool shared_suh = (hdr.flags & kExl3FlagSharedGuSuh) != 0u;

    const uint16_t* gate_trellis = reinterpret_cast<const uint16_t*>(blob + hdr.gate_off);
    const uint16_t* up_trellis   = reinterpret_cast<const uint16_t*>(blob + hdr.up_off);
    const uint16_t* suh_gate = reinterpret_cast<const uint16_t*>(blob + hdr.suh_off[0]);
    const uint16_t* suh_up   = reinterpret_cast<const uint16_t*>(blob + hdr.suh_off[1]);
    const uint16_t* svh_gate = reinterpret_cast<const uint16_t*>(blob + hdr.svh_off[0]);
    const uint16_t* svh_up   = reinterpret_cast<const uint16_t*>(blob + hdr.svh_off[1]);

    const int max_tc = (std::min)(nt, kExl3MaxBatchTokens);
    ScratchBuf<16384> x_rot_buf(static_cast<size_t>(max_tc) * static_cast<size_t>(K));
    ScratchBuf<8192> g_buf(static_cast<size_t>(max_tc) * static_cast<size_t>(Nc));
    ScratchBuf<8192> u_buf(static_cast<size_t>(max_tc) * static_cast<size_t>(Nc));

    for (int t0 = 0; t0 < nt; t0 += kExl3MaxBatchTokens) {
        const int tc = (std::min)(nt - t0, kExl3MaxBatchTokens);
        const float* x_ptrs[kExl3MaxBatchTokens];
        float* g_ptrs[kExl3MaxBatchTokens];
        float* u_ptrs[kExl3MaxBatchTokens];

        for (int t = 0; t < tc; ++t) {
            const float* x_in = static_cast<const float*>(act[t0 + t]);
            float* xr = x_rot_buf.data() + static_cast<size_t>(t) * static_cast<size_t>(K);
            exl3_apply_suh_had128(x_in, suh_gate, xr, K);
            x_ptrs[t] = xr;
            g_ptrs[t] = g_buf.data() + static_cast<size_t>(t) * static_cast<size_t>(Nc);
            u_ptrs[t] = u_buf.data() + static_cast<size_t>(t) * static_cast<size_t>(Nc);
        }

        matvec_inner_dispatch(x_ptrs, tc, gate_trellis, K, N, static_cast<int>(hdr.bpw_x2[0]), hdr.cb_id,
                              cb_start, cb_end, g_ptrs);

        if (!shared_suh) {
            for (int t = 0; t < tc; ++t) {
                const float* x_in = static_cast<const float*>(act[t0 + t]);
                float* xr = x_rot_buf.data() + static_cast<size_t>(t) * static_cast<size_t>(K);
                exl3_apply_suh_had128(x_in, suh_up, xr, K);
            }
        }

        matvec_inner_dispatch(x_ptrs, tc, up_trellis, K, N, static_cast<int>(hdr.bpw_x2[1]), hdr.cb_id,
                              cb_start, cb_end, u_ptrs);

        const int local_start = row_start - cb_start;
        const int local_end = row_end - cb_start;
        for (int t = 0; t < tc; ++t) {
            exl3_apply_had128_svh(g_ptrs[t], svh_gate + cb_start, g_ptrs[t], Nc);
            exl3_apply_had128_svh(u_ptrs[t], svh_up + cb_start, u_ptrs[t], Nc);
            float* dst = ff[t0 + t];
            const float* g = g_ptrs[t];
            const float* u = u_ptrs[t];
            for (int i = local_start; i < local_end; ++i) {
                dst[cb_start + i] = apply_act_pair(g[i], u[i], act_fn);
            }
        }
    }
}

void exl3_expert_down_rows(const uint8_t* blob, const void* const* hq, int nt, int n_embd, int n_ff,
                           float* const* out, int row_start, int row_end) {
    if (nt <= 0 || row_start >= row_end) return;
    Exl3ExpertHeader hdr{};
    std::memcpy(&hdr, blob, sizeof(hdr));

    const int K = n_ff > 0 ? n_ff : static_cast<int>(hdr.n_ff);
    const int N = n_embd > 0 ? n_embd : static_cast<int>(hdr.n_embd);
    if (row_start < 0) row_start = 0;
    if (row_end > N) row_end = N;
    if (row_start >= row_end) return;

    const int cb_start = row_start & ~127;
    const int cb_end = (std::min)(N, (row_end + 127) & ~127);
    const int Nc = cb_end - cb_start;
    const bool aligned_full = (row_start == cb_start && row_end == cb_end);

    const uint16_t* down_trellis = reinterpret_cast<const uint16_t*>(blob + hdr.down_off);
    const uint16_t* suh_down = reinterpret_cast<const uint16_t*>(blob + hdr.suh_off[2]);
    const uint16_t* svh_down = reinterpret_cast<const uint16_t*>(blob + hdr.svh_off[2]);

    const int max_tc = (std::min)(nt, kExl3MaxBatchTokens);
    ScratchBuf<8192> h_rot_buf(static_cast<size_t>(max_tc) * static_cast<size_t>(K));
    ScratchBuf<16384> y_buf(static_cast<size_t>(max_tc) * static_cast<size_t>(Nc));

    for (int t0 = 0; t0 < nt; t0 += kExl3MaxBatchTokens) {
        const int tc = (std::min)(nt - t0, kExl3MaxBatchTokens);
        const float* h_ptrs[kExl3MaxBatchTokens];
        float* y_ptrs[kExl3MaxBatchTokens];

        for (int t = 0; t < tc; ++t) {
            const float* h_in = static_cast<const float*>(hq[t0 + t]);
            float* hr = h_rot_buf.data() + static_cast<size_t>(t) * static_cast<size_t>(K);
            exl3_apply_suh_had128(h_in, suh_down, hr, K);
            h_ptrs[t] = hr;
            y_ptrs[t] = y_buf.data() + static_cast<size_t>(t) * static_cast<size_t>(Nc);
        }

        matvec_inner_dispatch(h_ptrs, tc, down_trellis, K, N, static_cast<int>(hdr.bpw_x2[2]), hdr.cb_id,
                              cb_start, cb_end, y_ptrs);

        for (int t = 0; t < tc; ++t) {
            float* dst = out[t0 + t];
            if (aligned_full) {
                exl3_apply_had128_svh(y_ptrs[t], svh_down + cb_start, dst + cb_start, Nc);
            } else {
                exl3_apply_had128_svh(y_ptrs[t], svh_down + cb_start, y_ptrs[t], Nc);
                std::memcpy(dst + row_start, y_ptrs[t] + (row_start - cb_start),
                            static_cast<size_t>(row_end - row_start) * sizeof(float));
            }
        }
    }
}

void exl3_expert_gu_swiglu_nt(const uint8_t* blob, const float* x_f32, int nt, int n_embd, int n_ff,
                              float* h_out, int row_start, int row_end) {
    if (nt <= 0 || row_start >= row_end) return;
    for (int t0 = 0; t0 < nt; t0 += kExl3MaxBatchTokens) {
        const int tc = (std::min)(nt - t0, kExl3MaxBatchTokens);
        const void* act_ptrs[kExl3MaxBatchTokens];
        float* ff_ptrs[kExl3MaxBatchTokens];
        for (int t = 0; t < tc; ++t) {
            act_ptrs[t] = x_f32 + static_cast<size_t>(t0 + t) * static_cast<size_t>(n_embd);
            ff_ptrs[t] = h_out + static_cast<size_t>(t0 + t) * static_cast<size_t>(n_ff);
        }
        exl3_expert_gu_rows(blob, act_ptrs, tc, n_embd, n_ff, ff_ptrs, row_start, row_end, 0);
    }
}

void exl3_expert_down_nt(const uint8_t* blob, const float* h_f32, int nt, int n_embd, int n_ff,
                         float* y_out, int row_start, int row_end) {
    if (nt <= 0 || row_start >= row_end) return;
    for (int t0 = 0; t0 < nt; t0 += kExl3MaxBatchTokens) {
        const int tc = (std::min)(nt - t0, kExl3MaxBatchTokens);
        const void* hq_ptrs[kExl3MaxBatchTokens];
        float* out_ptrs[kExl3MaxBatchTokens];
        for (int t = 0; t < tc; ++t) {
            hq_ptrs[t] = h_f32 + static_cast<size_t>(t0 + t) * static_cast<size_t>(n_ff);
            out_ptrs[t] = y_out + static_cast<size_t>(t0 + t) * static_cast<size_t>(n_embd);
        }
        exl3_expert_down_rows(blob, hq_ptrs, tc, n_embd, n_ff, out_ptrs, row_start, row_end);
    }
}

}  // namespace strata::kernels::cpu
