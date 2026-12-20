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
#include "slender/kernels/cpu/exl3_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#if (defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)) || (defined(_MSC_VER) && defined(__AVX2__))
#define SLENDER_EXL3_AVX2 1
#include <immintrin.h>
#else
#define SLENDER_EXL3_AVX2 0
#endif

namespace slender::kernels::cpu {
namespace {

using slender::kernels::Exl3ExpertHeader;
using slender::kernels::exl3_codebook_f16_bits;
using slender::kernels::exl3_f16_bits_to_f32;
using slender::kernels::exl3_perm_inv;
using slender::kernels::kExl3Cb3Inst;
using slender::kernels::kExl3CbMcg;
using slender::kernels::kExl3CbMul1;
using slender::kernels::kExl3FlagSharedGuSuh;
using slender::kernels::kExl3HadBlock;
using slender::kernels::kExl3HadScale;
using slender::kernels::kExl3Inst3Add;
using slender::kernels::kExl3Inst3Mult;
using slender::kernels::kExl3McgMult;
using slender::kernels::kExl3Mul1Mult;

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

#if SLENDER_EXL3_AVX2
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

// Fused `dst = svh_f16 * H_128(src_lo + src_hi)` for deterministic K-split reduction.
inline void hadamard128_block_add_avx2(const float* src_lo, const float* src_hi,
                                       const uint16_t* post_f16, float* dst) noexcept {
    const __m256 sign_odd = _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
    const __m256 sign_23  = _mm256_setr_ps(0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f);
    const __m256 vscale   = _mm256_set1_ps(kExl3HadScale);

    alignas(32) float half0[64];
    __m256 r[8];

    for (int k = 0; k < 8; ++k) {
        const __m256 x = _mm256_add_ps(_mm256_loadu_ps(src_lo + 8 * k), _mm256_loadu_ps(src_hi + 8 * k));
        r[k] = fwht8_in_reg(x, sign_odd, sign_23);
    }
    fwht64_8regs(r);
    for (int k = 0; k < 8; ++k) {
        _mm256_store_ps(half0 + 8 * k, r[k]);
    }

    for (int k = 0; k < 8; ++k) {
        const __m256 x = _mm256_add_ps(_mm256_loadu_ps(src_lo + 64 + 8 * k), _mm256_loadu_ps(src_hi + 64 + 8 * k));
        r[k] = fwht8_in_reg(x, sign_odd, sign_23);
    }
    fwht64_8regs(r);

    for (int k = 0; k < 8; ++k) {
        const __m256 a = _mm256_load_ps(half0 + 8 * k);
        const __m256 b = r[k];
        const __m256 sv0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(post_f16 + 8 * k)));
        const __m256 sv1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(post_f16 + 64 + 8 * k)));
        _mm256_storeu_ps(dst + 8 * k, _mm256_mul_ps(_mm256_mul_ps(_mm256_add_ps(a, b), vscale), sv0));
        _mm256_storeu_ps(dst + 64 + 8 * k, _mm256_mul_ps(_mm256_mul_ps(_mm256_sub_ps(a, b), vscale), sv1));
    }
}

// <=1-ULP AVX2+FMA expf(z) using Cody-Waite range reduction + degree-7 polynomial on [-ln2/2, ln2/2].
inline __m256 fast_exp_f32_avx2(__m256 z) noexcept {
    const __m256 v_lo_lim = _mm256_set1_ps(-87.33654475f);
    const __m256 v_hi_lim = _mm256_set1_ps(88.37626266f);
    const __m256 v_log2e  = _mm256_set1_ps(1.44269504088896341f);
    const __m256 v_ln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 v_ln2_lo = _mm256_set1_ps(1.4286068203094172e-6f);
    const __m256 v_one    = _mm256_set1_ps(1.0f);
    const __m256 v_c2     = _mm256_set1_ps(0.5f);
    const __m256 v_c3     = _mm256_set1_ps(0.1666666716337204f);
    const __m256 v_c4     = _mm256_set1_ps(0.0416666679084301f);
    const __m256 v_c5     = _mm256_set1_ps(0.008333333767950535f);
    const __m256 v_c6     = _mm256_set1_ps(0.0013888889225199819f);
    const __m256 v_c7     = _mm256_set1_ps(0.00019841270113829523f);

    const __m256 zc = _mm256_min_ps(_mm256_max_ps(z, v_lo_lim), v_hi_lim);
    const __m256 n  = _mm256_round_ps(_mm256_mul_ps(zc, v_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r  = _mm256_fnmadd_ps(n, v_ln2_lo, _mm256_fnmadd_ps(n, v_ln2_hi, zc));

    __m256 p = v_c7;
    p = _mm256_fmadd_ps(p, r, v_c6);
    p = _mm256_fmadd_ps(p, r, v_c5);
    p = _mm256_fmadd_ps(p, r, v_c4);
    p = _mm256_fmadd_ps(p, r, v_c3);
    p = _mm256_fmadd_ps(p, r, v_c2);
    p = _mm256_fmadd_ps(p, r, v_one);
    p = _mm256_fmadd_ps(p, r, v_one);

    const __m256i ni = _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127));
    const __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(ni, 23));
    __m256 e = _mm256_mul_ps(p, pow2n);

    const __m256 m_under = _mm256_cmp_ps(z, v_lo_lim, _CMP_LT_OQ);
    const __m256 m_over  = _mm256_cmp_ps(z, v_hi_lim, _CMP_GT_OQ);
    e = _mm256_andnot_ps(m_under, e);
    e = _mm256_blendv_ps(e, _mm256_castsi256_ps(_mm256_set1_epi32(0x7F800000)), m_over);
    return e;
}

inline void apply_swiglu_row_avx2(const float* g, const float* u, float* out, int n) noexcept {
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_neg = _mm256_set1_ps(-0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 gv = _mm256_loadu_ps(g + i);
        const __m256 uv = _mm256_loadu_ps(u + i);
        const __m256 e  = fast_exp_f32_avx2(_mm256_xor_ps(gv, v_neg));
        const __m256 s  = _mm256_div_ps(gv, _mm256_add_ps(v_one, e));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(s, uv));
    }
    if (i < n) {
        const int rem = n - i;
        alignas(32) float gt[8] = {0.0f};
        alignas(32) float ut[8] = {0.0f};
        alignas(32) float ot[8];
        std::memcpy(gt, g + i, static_cast<size_t>(rem) * sizeof(float));
        std::memcpy(ut, u + i, static_cast<size_t>(rem) * sizeof(float));
        const __m256 gv = _mm256_load_ps(gt);
        const __m256 uv = _mm256_load_ps(ut);
        const __m256 e  = fast_exp_f32_avx2(_mm256_xor_ps(gv, v_neg));
        const __m256 s  = _mm256_div_ps(gv, _mm256_add_ps(v_one, e));
        _mm256_store_ps(ot, _mm256_mul_ps(s, uv));
        std::memcpy(out + i, ot, static_cast<size_t>(rem) * sizeof(float));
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
#if SLENDER_EXL3_AVX2

// Bit-exact (0-ULP across all 65,536 states) 8-wide EXL3 codebook decode into __m256 (FP32).
// Input `st`: 8 x uint16 states zero-extended into 32-bit lanes of __m256i.
template <uint8_t CB_ID>
inline __m256 decode8_cb_avx2(__m256i st) noexcept {
    if constexpr (CB_ID == kExl3CbMul1) {
        const __m256i v_mult  = _mm256_set1_epi32(static_cast<int>(kExl3Mul1Mult));
        const __m256i v_mask  = _mm256_set1_epi32(0x00FF00FF);
        const __m256i v_ones  = _mm256_set1_epi16(1);
        const __m256  v_kinv  = _mm256_set1_ps(0.00676727294921875f);  // exact 0x1EEE
        // Exact binary float: 1024 * 0.00676727294921875 - 10.3828125 = -3.453125f (0-ULP across all 65536 states)
        const __m256  v_kbias = _mm256_set1_ps(-3.453125f);
        const __m256i x    = _mm256_mullo_epi32(st, v_mult);
        const __m256i b02  = _mm256_and_si256(x, v_mask);
        const __m256i b13  = _mm256_srli_epi16(x, 8);
        const __m256i s16  = _mm256_add_epi16(b02, b13);
        const __m256i bsum = _mm256_madd_epi16(s16, v_ones);
        const __m256  wf   = _mm256_fmadd_ps(_mm256_cvtepi32_ps(bsum), v_kinv, v_kbias);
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
inline void fma_row_avx2(__m256 w_lo, __m256 w_hi, const float* const* x_k, int row_k,
                         __m256 acc_lo[NT], __m256 acc_hi[NT]) noexcept {
    for (int t = 0; t < NT; ++t) {
        const __m256 xk = _mm256_broadcast_ss(x_k[t] + row_k);
        acc_lo[t] = _mm256_fmadd_ps(xk, w_lo, acc_lo[t]);
        acc_hi[t] = _mm256_fmadd_ps(xk, w_hi, acc_hi[t]);
    }
}

// Fast 4.0 bpw (BPW_X2 = 8) fused in-register 4x4 transpose + codebook decode + FMA (zero scratch).
template <uint8_t CB_ID, int NT>
inline void tile_fma_4bpw_avx2(const uint8_t* tile_bytes, const float* const* x_k,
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
                             x_k, r0 + 0, acc_lo, acc_hi);
        }
        // Row r0 + 1
        {
            const __m256i st_lo = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(prev, 8), _mm256_srli_epi32(cur, 24)), v_ffff);
            const __m256i st_hi = _mm256_and_si256(_mm256_srli_epi32(cur, 8), v_ffff);
            fma_row_avx2<NT>(decode8_cb_avx2<CB_ID>(st_lo), decode8_cb_avx2<CB_ID>(st_hi),
                             x_k, r0 + 1, acc_lo, acc_hi);
        }
        // Row r0 + 8
        {
            const __m256i st_lo = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(prev, 12), _mm256_srli_epi32(cur, 20)), v_ffff);
            const __m256i st_hi = _mm256_and_si256(_mm256_srli_epi32(cur, 4), v_ffff);
            fma_row_avx2<NT>(decode8_cb_avx2<CB_ID>(st_lo), decode8_cb_avx2<CB_ID>(st_hi),
                             x_k, r0 + 8, acc_lo, acc_hi);
        }
        // Row r0 + 9
        {
            const __m256i st_lo = _mm256_srli_epi32(cur, 16);
            const __m256i st_hi = _mm256_and_si256(cur, v_ffff);
            fma_row_avx2<NT>(decode8_cb_avx2<CB_ID>(st_lo), decode8_cb_avx2<CB_ID>(st_hi),
                             x_k, r0 + 9, acc_lo, acc_hi);
        }
    }

    for (int t = 0; t < NT; ++t) {
        _mm256_storeu_ps(acc[t] + col_base, acc_lo[t]);
        _mm256_storeu_ps(acc[t] + col_base + 8, acc_hi[t]);
    }
}

// ---------------------------------------------------------------------------
// Unified Pure-AVX2 Halfword-Pair Tile Unpackers for ALL Bitrates (bpw_x2 = 2..14)
// ---------------------------------------------------------------------------
// For any BPW_X2, column c in [0..7] spans `16 * BPW_X2` bits = `BPW_X2` big-endian uint16
// halfwords, so all 8 columns share the exact same halfword-pair index `kM` and bit shift `kS16`!

// 1.0 bpw (BPW_X2 = 2): 1 uint32 word per column (32 bytes = 1 YMM load).
inline void load_1bpw_pairs_avx2(const uint8_t* tile_bytes, __m256i P[2]) noexcept {
    const __m256i c0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile_bytes));
    const __m256i rot_idx = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
    const __m256i cprev = _mm256_permutevar8x32_epi32(c0, rot_idx);
    P[0] = _mm256_or_si256(_mm256_slli_epi32(cprev, 16), _mm256_srli_epi32(c0, 16));
    P[1] = c0;
}

// 2.0 bpw (BPW_X2 = 4): 2 uint32 words per column (64 bytes = 2 YMM loads, 4-insn transpose).
inline void load_2bpw_pairs_avx2(const uint8_t* tile_bytes, __m256i P[4]) noexcept {
    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile_bytes + 0));
    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile_bytes + 32));
    const __m256i a0 = _mm256_permute2x128_si256(v0, v1, 0x20);
    const __m256i a1 = _mm256_permute2x128_si256(v0, v1, 0x31);
    const __m256i c0 = _mm256_castps_si256(
        _mm256_shuffle_ps(_mm256_castsi256_ps(a0), _mm256_castsi256_ps(a1), 0x88));
    const __m256i c1 = _mm256_castps_si256(
        _mm256_shuffle_ps(_mm256_castsi256_ps(a0), _mm256_castsi256_ps(a1), 0xDD));
    const __m256i rot_idx = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
    const __m256i cprev = _mm256_permutevar8x32_epi32(c1, rot_idx);
    P[0] = _mm256_or_si256(_mm256_slli_epi32(cprev, 16), _mm256_srli_epi32(c0, 16));
    P[1] = c0;
    P[2] = _mm256_or_si256(_mm256_slli_epi32(c0, 16), _mm256_srli_epi32(c1, 16));
    P[3] = c1;
}

// Even BPW_X2 with odd words/col W = BPW_X2/2 in {3, 5, 7} (3.0, 5.0, 7.0 bpw):
// Since gcd(W, 8) == 1, all 8 columns c in [0..7] land in 8 DISTINCT 32-bit lanes across v[0..W-1],
// so each C[K] needs ONLY direct vpblendd + 1 single vpermd (zero scalar crossings)!
template <int W, int K, int VEC_IDX>
constexpr int even_oddw_blend_mask() noexcept {
    int mask = 0;
    for (int c = 0; c < 8; ++c) {
        const int w = W * c + K;
        if ((w >> 3) == VEC_IDX) {
            mask |= (1 << (w & 7));
        }
    }
    return mask;
}

template <int W, int K, int VEC_IDX>
inline __m256i even_oddw_blend_step(__m256i acc, const __m256i* v) noexcept {
    if constexpr (VEC_IDX < W) {
        constexpr int kMask = even_oddw_blend_mask<W, K, VEC_IDX>();
        if constexpr (kMask != 0) {
            acc = _mm256_blend_epi32(acc, v[VEC_IDX], kMask);
        }
        return even_oddw_blend_step<W, K, VEC_IDX + 1>(acc, v);
    } else {
        return acc;
    }
}

template <int W, int K>
inline __m256i gather8_even_oddw(const __m256i* v) noexcept {
    const __m256i acc = even_oddw_blend_step<W, K, 1>(v[0], v);
    const __m256i perm = _mm256_setr_epi32(
        (W * 0 + K) & 7, (W * 1 + K) & 7, (W * 2 + K) & 7, (W * 3 + K) & 7,
        (W * 4 + K) & 7, (W * 5 + K) & 7, (W * 6 + K) & 7, (W * 7 + K) & 7);
    return _mm256_permutevar8x32_epi32(acc, perm);
}

template <int W, int K>
inline void fill_even_oddw_cols(const __m256i* v, __m256i* C) noexcept {
    if constexpr (K < W) {
        C[K] = gather8_even_oddw<W, K>(v);
        fill_even_oddw_cols<W, K + 1>(v, C);
    }
}

template <int BPW_X2>
inline void load_even_oddw_pairs_avx2(const uint8_t* tile_bytes, __m256i* P) noexcept {
    constexpr int W = BPW_X2 / 2;
    __m256i v[W];
    for (int i = 0; i < W; ++i) {
        v[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile_bytes + static_cast<size_t>(i) * 32u));
    }
    __m256i C[W];
    fill_even_oddw_cols<W, 0>(v, C);

    const __m256i rot_idx = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
    const __m256i cprev = _mm256_permutevar8x32_epi32(C[W - 1], rot_idx);
    P[0] = _mm256_or_si256(_mm256_slli_epi32(cprev, 16), _mm256_srli_epi32(C[0], 16));
    P[1] = C[0];
    for (int w = 1; w < W; ++w) {
        P[2 * w] = _mm256_or_si256(_mm256_slli_epi32(C[w - 1], 16), _mm256_srli_epi32(C[w], 16));
        P[2 * w + 1] = C[w];
    }
}

// 6.0 bpw (BPW_X2 = 12): W = 6 uint32 words/col (192 bytes = 6 YMM loads).
// Columns c=0..3 live in v[0..2] at 4 distinct lanes of parity (K&1); c=4..7 live in v[3..5] at
// the exact same 4 lanes. One vpshufd(0xB1) flips parity on hi -> 1 vpblendd + 1 vpermd per C[K]!
template <int K, int VEC_IDX>
constexpr int bpw12_half_blend_mask() noexcept {
    int mask = 0;
    for (int c = 0; c < 4; ++c) {
        const int w = 6 * c + K;
        if ((w >> 3) == VEC_IDX) {
            mask |= (1 << (w & 7));
        }
    }
    return mask;
}

template <int K>
inline __m256i gather8_6bpw(const __m256i v[6]) noexcept {
    constexpr int m1 = bpw12_half_blend_mask<K, 1>();
    constexpr int m2 = bpw12_half_blend_mask<K, 2>();
    __m256i lo = v[0];
    __m256i hi = v[3];
    if constexpr (m1 != 0) {
        lo = _mm256_blend_epi32(lo, v[1], m1);
        hi = _mm256_blend_epi32(hi, v[4], m1);
    }
    if constexpr (m2 != 0) {
        lo = _mm256_blend_epi32(lo, v[2], m2);
        hi = _mm256_blend_epi32(hi, v[5], m2);
    }
    const __m256i hi_swap = _mm256_shuffle_epi32(hi, 0xB1);
    constexpr int kMergeMask = (K & 1) ? 0x55 : 0xAA;
    const __m256i merged = _mm256_blend_epi32(lo, hi_swap, kMergeMask);
    constexpr int l0 = (6 * 0 + K) & 7;
    constexpr int l1 = (6 * 1 + K) & 7;
    constexpr int l2 = (6 * 2 + K) & 7;
    constexpr int l3 = (6 * 3 + K) & 7;
    const __m256i perm = _mm256_setr_epi32(l0, l1, l2, l3, l0 ^ 1, l1 ^ 1, l2 ^ 1, l3 ^ 1);
    return _mm256_permutevar8x32_epi32(merged, perm);
}

template <int K>
inline void fill_6bpw_cols(const __m256i v[6], __m256i C[6]) noexcept {
    if constexpr (K < 6) {
        C[K] = gather8_6bpw<K>(v);
        fill_6bpw_cols<K + 1>(v, C);
    }
}

inline void load_6bpw_pairs_avx2(const uint8_t* tile_bytes, __m256i P[12]) noexcept {
    __m256i v[6];
    for (int i = 0; i < 6; ++i) {
        v[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile_bytes + static_cast<size_t>(i) * 32u));
    }
    __m256i C[6];
    fill_6bpw_cols<0>(v, C);

    const __m256i rot_idx = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
    const __m256i cprev = _mm256_permutevar8x32_epi32(C[5], rot_idx);
    P[0] = _mm256_or_si256(_mm256_slli_epi32(cprev, 16), _mm256_srli_epi32(C[0], 16));
    P[1] = C[0];
    for (int w = 1; w < 6; ++w) {
        P[2 * w] = _mm256_or_si256(_mm256_slli_epi32(C[w - 1], 16), _mm256_srli_epi32(C[w], 16));
        P[2 * w + 1] = C[w];
    }
}

// Odd BPW_X2 in {3, 5, 7, 9} (1.5, 2.5, 3.5, 4.5 bpw):
// 100% pure YMM unpack (zero scalar hw() loads or GPR-to-XMM crossings!).
// Even columns c={0,2,4,6} share halfword parity and have 4 distinct 32-bit word lanes mod 8;
// odd columns c={1,3,5,7} share opposite parity and have 4 distinct 32-bit word lanes mod 8.
// Tail 16 bytes are loaded safely with _mm_loadu_si128 (zero page-boundary overread).
template <int BPW_X2, int K, int PARITY_C, int VEC_IDX>
constexpr int odd_bpw_blend_mask() noexcept {
    int mask = 0;
    for (int m = 0; m < 4; ++m) {
        const int c = PARITY_C + 2 * m;
        const int w = (BPW_X2 * c + K) >> 1;
        if ((w >> 3) == VEC_IDX) {
            mask |= (1 << (w & 7));
        }
    }
    return mask;
}

template <int BPW_X2, int K, int PARITY_C, int VEC_IDX, int NV>
inline __m256i odd_bpw_blend_step(__m256i acc, const __m256i* v) noexcept {
    if constexpr (VEC_IDX < NV) {
        constexpr int kMask = odd_bpw_blend_mask<BPW_X2, K, PARITY_C, VEC_IDX>();
        if constexpr (kMask != 0) {
            acc = _mm256_blend_epi32(acc, v[VEC_IDX], kMask);
        }
        return odd_bpw_blend_step<BPW_X2, K, PARITY_C, VEC_IDX + 1, NV>(acc, v);
    } else {
        return acc;
    }
}

template <int BPW_X2, int K, int PARITY_C, int NV>
inline __m256i gather4_halfwords_odd(const __m256i* v, __m256i v_ffff) noexcept {
    constexpr int l0 = ((BPW_X2 * (PARITY_C + 0) + K) >> 1) & 7;
    constexpr int l1 = ((BPW_X2 * (PARITY_C + 2) + K) >> 1) & 7;
    constexpr int l2 = ((BPW_X2 * (PARITY_C + 4) + K) >> 1) & 7;
    constexpr int l3 = ((BPW_X2 * (PARITY_C + 6) + K) >> 1) & 7;
    constexpr int kFirstVec = ((BPW_X2 * PARITY_C + K) >> 1) >> 3;
    const __m256i acc = odd_bpw_blend_step<BPW_X2, K, PARITY_C, kFirstVec + 1, NV>(v[kFirstVec], v);
    const __m256i perm = (PARITY_C == 0)
                             ? _mm256_setr_epi32(l0, 0, l1, 0, l2, 0, l3, 0)
                             : _mm256_setr_epi32(0, l0, 0, l1, 0, l2, 0, l3);
    const __m256i raw = _mm256_permutevar8x32_epi32(acc, perm);
    constexpr bool kLow16 = ((BPW_X2 * PARITY_C + K) & 1) != 0;
    if constexpr (kLow16) {
        return _mm256_and_si256(raw, v_ffff);
    } else {
        return _mm256_srli_epi32(raw, 16);
    }
}

template <int BPW_X2, int K, int NV>
inline void fill_odd_halfwords(const __m256i* v, __m256i v_ffff, __m256i* H) noexcept {
    if constexpr (K < BPW_X2) {
        const __m256i g0 = gather4_halfwords_odd<BPW_X2, K, 0, NV>(v, v_ffff);
        const __m256i g1 = gather4_halfwords_odd<BPW_X2, K, 1, NV>(v, v_ffff);
        H[K] = _mm256_blend_epi32(g0, g1, 0xAA);
        fill_odd_halfwords<BPW_X2, K + 1, NV>(v, v_ffff, H);
    }
}

template <int BPW_X2>
inline void load_odd_bpw_pairs_avx2(const uint8_t* tile_bytes, __m256i* P, __m256i v_ffff) noexcept {
    constexpr int kFullVecs = BPW_X2 / 2;
    constexpr int kNV = kFullVecs + 1;
    __m256i v[kNV];
    for (int i = 0; i < kFullVecs; ++i) {
        v[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile_bytes + static_cast<size_t>(i) * 32u));
    }
    v[kFullVecs] = _mm256_castsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile_bytes + static_cast<size_t>(kFullVecs) * 32u)));

    __m256i H[BPW_X2];
    fill_odd_halfwords<BPW_X2, 0, kNV>(v, v_ffff, H);

    const __m256i rot_idx = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
    const __m256i Hprev = _mm256_permutevar8x32_epi32(H[BPW_X2 - 1], rot_idx);
    P[0] = _mm256_or_si256(_mm256_slli_epi32(Hprev, 16), H[0]);
    for (int k = 1; k < BPW_X2; ++k) {
        P[k] = _mm256_or_si256(_mm256_slli_epi32(H[k - 1], 16), H[k]);
    }
}

template <int BPW_X2>
inline void load_bpw_pairs_avx2(const uint8_t* tile_bytes, __m256i* P, __m256i v_ffff) noexcept {
    if constexpr (BPW_X2 == 2) {
        load_1bpw_pairs_avx2(tile_bytes, P);
    } else if constexpr (BPW_X2 == 4) {
        load_2bpw_pairs_avx2(tile_bytes, P);
    } else if constexpr (BPW_X2 == 12) {
        load_6bpw_pairs_avx2(tile_bytes, P);
    } else if constexpr ((BPW_X2 & 1) == 0) {
        load_even_oddw_pairs_avx2<BPW_X2>(tile_bytes, P);
    } else {
        load_odd_bpw_pairs_avx2<BPW_X2>(tile_bytes, P, v_ffff);
    }
}

template <int BPW_X2, int ROW_K, int COL_OFF>
inline __m256i extract8_bpw_ct(const __m256i* P, __m256i v_ffff) noexcept {
    constexpr int kIdx = perm_inv_ct(ROW_K, COL_OFF);
    constexpr int kD = (kIdx >> 1) * BPW_X2 + ((kIdx & 1) ? BPW_X2 : (BPW_X2 >> 1));
    constexpr int kM = (kD - 1) >> 4;
    constexpr int kS16 = (-kD) & 15;
    if constexpr (kS16 == 0) {
        return _mm256_and_si256(P[kM], v_ffff);
    } else {
        return _mm256_and_si256(_mm256_srli_epi32(P[kM], kS16), v_ffff);
    }
}

template <int BPW_X2, uint8_t CB_ID, int NT, int ROW_K>
inline void tile_row_pairs_avx2(const __m256i* P, __m256i v_ffff, const float* const* x_k,
                                __m256 acc_lo[NT], __m256 acc_hi[NT]) noexcept {
    const __m256 w_lo = decode8_cb_avx2<CB_ID>(extract8_bpw_ct<BPW_X2, ROW_K, 0>(P, v_ffff));
    const __m256 w_hi = decode8_cb_avx2<CB_ID>(extract8_bpw_ct<BPW_X2, ROW_K, 8>(P, v_ffff));
    fma_row_avx2<NT>(w_lo, w_hi, x_k, ROW_K, acc_lo, acc_hi);
}

template <int BPW_X2, uint8_t CB_ID, int NT>
inline void tile_fma_pairs_avx2(const uint8_t* tile_bytes, const float* const* x_k,
                                float* const* acc, int col_base) noexcept {
    const __m256i v_ffff = _mm256_set1_epi32(0xFFFF);
    alignas(32) __m256i P[BPW_X2];
    load_bpw_pairs_avx2<BPW_X2>(tile_bytes, P, v_ffff);

    __m256 acc_lo[NT];
    __m256 acc_hi[NT];
    for (int t = 0; t < NT; ++t) {
        acc_lo[t] = _mm256_loadu_ps(acc[t] + col_base);
        acc_hi[t] = _mm256_loadu_ps(acc[t] + col_base + 8);
    }

    tile_row_pairs_avx2<BPW_X2, CB_ID, NT, 0>(P, v_ffff, x_k, acc_lo, acc_hi);
    tile_row_pairs_avx2<BPW_X2, CB_ID, NT, 1>(P, v_ffff, x_k, acc_lo, acc_hi);
    tile_row_pairs_avx2<BPW_X2, CB_ID, NT, 8>(P, v_ffff, x_k, acc_lo, acc_hi);
    tile_row_pairs_avx2<BPW_X2, CB_ID, NT, 9>(P, v_ffff, x_k, acc_lo, acc_hi);
    tile_row_pairs_avx2<BPW_X2, CB_ID, NT, 2>(P, v_ffff, x_k, acc_lo, acc_hi);
    tile_row_pairs_avx2<BPW_X2, CB_ID, NT, 3>(P, v_ffff, x_k, acc_lo, acc_hi);
    tile_row_pairs_avx2<BPW_X2, CB_ID, NT, 10>(P, v_ffff, x_k, acc_lo, acc_hi);
    tile_row_pairs_avx2<BPW_X2, CB_ID, NT, 11>(P, v_ffff, x_k, acc_lo, acc_hi);
    tile_row_pairs_avx2<BPW_X2, CB_ID, NT, 4>(P, v_ffff, x_k, acc_lo, acc_hi);
    tile_row_pairs_avx2<BPW_X2, CB_ID, NT, 5>(P, v_ffff, x_k, acc_lo, acc_hi);
    tile_row_pairs_avx2<BPW_X2, CB_ID, NT, 12>(P, v_ffff, x_k, acc_lo, acc_hi);
    tile_row_pairs_avx2<BPW_X2, CB_ID, NT, 13>(P, v_ffff, x_k, acc_lo, acc_hi);
    tile_row_pairs_avx2<BPW_X2, CB_ID, NT, 6>(P, v_ffff, x_k, acc_lo, acc_hi);
    tile_row_pairs_avx2<BPW_X2, CB_ID, NT, 7>(P, v_ffff, x_k, acc_lo, acc_hi);
    tile_row_pairs_avx2<BPW_X2, CB_ID, NT, 14>(P, v_ffff, x_k, acc_lo, acc_hi);
    tile_row_pairs_avx2<BPW_X2, CB_ID, NT, 15>(P, v_ffff, x_k, acc_lo, acc_hi);

    for (int t = 0; t < NT; ++t) {
        _mm256_storeu_ps(acc[t] + col_base, acc_lo[t]);
        _mm256_storeu_ps(acc[t] + col_base + 8, acc_hi[t]);
    }
}

template <int BPW_X2>
constexpr bool has_fast_pairs_unpacker() noexcept {
    return BPW_X2 == 2 || BPW_X2 == 3 || BPW_X2 == 4 || BPW_X2 == 5 || BPW_X2 == 6 ||
           BPW_X2 == 7 || BPW_X2 == 9 || BPW_X2 == 10 || BPW_X2 == 12 || BPW_X2 == 14;
}

// Compile-time unrolled row helper for general BPW_X2.
template <int BPW_X2, uint8_t CB_ID, int NT, int ROW_K>
inline void tile_row_general_avx2(const uint32_t* u, const float* const* x_k,
                                  __m256 acc_lo[NT], __m256 acc_hi[NT]) noexcept {
    const __m256 w_lo = decode8_cb_avx2<CB_ID>(extract8_states_ct<BPW_X2, ROW_K, 0>(u));
    const __m256 w_hi = decode8_cb_avx2<CB_ID>(extract8_states_ct<BPW_X2, ROW_K, 8>(u));
    fma_row_avx2<NT>(w_lo, w_hi, x_k, ROW_K, acc_lo, acc_hi);
}

template <int BPW_X2, uint8_t CB_ID, int NT>
inline void tile_fma_general_avx2(const uint8_t* tile_bytes, const float* const* x_k,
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
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 0>(u, x_k, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 1>(u, x_k, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 8>(u, x_k, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 9>(u, x_k, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 2>(u, x_k, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 3>(u, x_k, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 10>(u, x_k, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 11>(u, x_k, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 4>(u, x_k, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 5>(u, x_k, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 12>(u, x_k, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 13>(u, x_k, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 6>(u, x_k, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 7>(u, x_k, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 14>(u, x_k, acc_lo, acc_hi);
    tile_row_general_avx2<BPW_X2, CB_ID, NT, 15>(u, x_k, acc_lo, acc_hi);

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
    } else if constexpr (has_fast_pairs_unpacker<BPW_X2>()) {
        const __m256i v_ffff = _mm256_set1_epi32(0xFFFF);
        alignas(32) __m256i P[BPW_X2];
        load_bpw_pairs_avx2<BPW_X2>(tile_bytes, P, v_ffff);
        auto store_row = [&]<int ROW_K>() {
            _mm256_store_ps(&W_f32[ROW_K][0], decode8_cb_avx2<CB_ID>(extract8_bpw_ct<BPW_X2, ROW_K, 0>(P, v_ffff)));
            _mm256_store_ps(&W_f32[ROW_K][8], decode8_cb_avx2<CB_ID>(extract8_bpw_ct<BPW_X2, ROW_K, 8>(P, v_ffff)));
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
inline void fma_decoded_tile_avx2(const float W_f32[16][16], const float* const* x_k,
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
        fma_row_avx2<NT>(w_lo, w_hi, x_k, k, acc_lo, acc_hi);
    }
    for (int t = 0; t < NT; ++t) {
        _mm256_storeu_ps(acc[t] + col_base, acc_lo[t]);
        _mm256_storeu_ps(acc[t] + col_base + 8, acc_hi[t]);
    }
}

template <size_t TileBytes>
inline void prefetch_tile_all_lines(const uint8_t* p) noexcept {
    _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
    if constexpr (TileBytes > 64u) {
        _mm_prefetch(reinterpret_cast<const char*>(p + 64u), _MM_HINT_T0);
    }
    if constexpr (TileBytes > 128u) {
        _mm_prefetch(reinterpret_cast<const char*>(p + 128u), _MM_HINT_T0);
    }
    if constexpr (TileBytes > 192u) {
        _mm_prefetch(reinterpret_cast<const char*>(p + 192u), _MM_HINT_T0);
    }
}

template <int BPW_X2, uint8_t CB_ID>
void matvec_inner_avx2_nt58(const float* const* x_rot, int nt, const uint16_t* trellis, int K, int N,
                            int kt_start, int kt_end, int cb_start, int cb_end, float* const* acc) noexcept {
    (void) K;
    const int nt_total = N >> 4;
    const int nt_tile_start = cb_start >> 4;
    const int nt_tile_end = cb_end >> 4;
    const int Nc = cb_end - cb_start;
    constexpr size_t kTileBytes = static_cast<size_t>(16 * BPW_X2);
    const size_t row_stride_bytes = static_cast<size_t>(nt_total) * kTileBytes;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(trellis);
    const int strip_tiles = nt_tile_end - nt_tile_start;

    for (int t = 0; t < nt; ++t) {
        std::memset(acc[t], 0, static_cast<size_t>(Nc) * sizeof(float));
    }

    alignas(32) float W_f32[16][16];
    const float* x_k[kExl3MaxBatchTokens];
    for (int kt = kt_start; kt < kt_end; ++kt) {
        const int k_base = kt << 4;
        for (int t = 0; t < nt; ++t) x_k[t] = x_rot[t] + k_base;
        const uint8_t* row_base = base + static_cast<size_t>(kt) * row_stride_bytes;
        const bool has_next_row = (kt + 1 < kt_end);
        for (int nti = nt_tile_start; nti < nt_tile_end; ++nti) {
            const uint8_t* tile_bytes = row_base + static_cast<size_t>(nti) * kTileBytes;
            if (strip_tiles == 8) {
                if (has_next_row) {
                    prefetch_tile_all_lines<kTileBytes>(tile_bytes + row_stride_bytes);
                }
            } else if (nti + 4 < nt_tile_end) {
                prefetch_tile_all_lines<kTileBytes>(tile_bytes + 4u * kTileBytes);
            } else if (has_next_row) {
                const int pf_nti = nt_tile_start + (nti + 4 - nt_tile_end);
                if (pf_nti < nt_tile_end) {
                    prefetch_tile_all_lines<kTileBytes>(
                        row_base + row_stride_bytes + static_cast<size_t>(pf_nti) * kTileBytes);
                }
            }
            const int col_base = (nti - nt_tile_start) << 4;
            decode_tile_f32_avx2<BPW_X2, CB_ID>(tile_bytes, W_f32);
            fma_decoded_tile_avx2<4>(W_f32, x_k, acc, col_base);
            switch (nt - 4) {
                case 1: fma_decoded_tile_avx2<1>(W_f32, x_k + 4, acc + 4, col_base); break;
                case 2: fma_decoded_tile_avx2<2>(W_f32, x_k + 4, acc + 4, col_base); break;
                case 3: fma_decoded_tile_avx2<3>(W_f32, x_k + 4, acc + 4, col_base); break;
                case 4: fma_decoded_tile_avx2<4>(W_f32, x_k + 4, acc + 4, col_base); break;
                default: break;
            }
        }
    }
}

template <int BPW_X2, uint8_t CB_ID, int NT>
void matvec_inner_avx2_nt(const float* const* x_rot, const uint16_t* trellis, int K, int N,
                          int kt_start, int kt_end, int cb_start, int cb_end, float* const* acc) noexcept {
    (void) K;
    const int nt_total = N >> 4;
    const int nt_tile_start = cb_start >> 4;
    const int nt_tile_end = cb_end >> 4;
    const int Nc = cb_end - cb_start;
    constexpr size_t kTileBytes = static_cast<size_t>(16 * BPW_X2);
    const size_t row_stride_bytes = static_cast<size_t>(nt_total) * kTileBytes;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(trellis);
    const int strip_tiles = nt_tile_end - nt_tile_start;

    float* acc_local[NT];
    for (int t = 0; t < NT; ++t) {
        acc_local[t] = acc[t];
        std::memset(acc_local[t], 0, static_cast<size_t>(Nc) * sizeof(float));
    }

    const float* x_k[NT];
    for (int kt = kt_start; kt < kt_end; ++kt) {
        const int k_base = kt << 4;
        for (int t = 0; t < NT; ++t) x_k[t] = x_rot[t] + k_base;
        const uint8_t* row_base = base + static_cast<size_t>(kt) * row_stride_bytes;
        const bool has_next_row = (kt + 1 < kt_end);
        for (int nti = nt_tile_start; nti < nt_tile_end; ++nti) {
            const uint8_t* tile_bytes = row_base + static_cast<size_t>(nti) * kTileBytes;
            if (strip_tiles == 8) {
                if (has_next_row) {
                    prefetch_tile_all_lines<kTileBytes>(tile_bytes + row_stride_bytes);
                }
            } else if (nti + 4 < nt_tile_end) {
                prefetch_tile_all_lines<kTileBytes>(tile_bytes + 4u * kTileBytes);
            } else if (has_next_row) {
                const int pf_nti = nt_tile_start + (nti + 4 - nt_tile_end);
                if (pf_nti < nt_tile_end) {
                    prefetch_tile_all_lines<kTileBytes>(
                        row_base + row_stride_bytes + static_cast<size_t>(pf_nti) * kTileBytes);
                }
            }
            const int col_base = (nti - nt_tile_start) << 4;
            if constexpr (BPW_X2 == 8) {
                tile_fma_4bpw_avx2<CB_ID, NT>(tile_bytes, x_k, acc_local, col_base);
            } else if constexpr (has_fast_pairs_unpacker<BPW_X2>()) {
                tile_fma_pairs_avx2<BPW_X2, CB_ID, NT>(tile_bytes, x_k, acc_local, col_base);
            } else {
                tile_fma_general_avx2<BPW_X2, CB_ID, NT>(tile_bytes, x_k, acc_local, col_base);
            }
        }
    }
}

template <int BPW_X2, uint8_t CB_ID>
void matvec_inner_avx2_cb(const float* const* x_rot, int nt, const uint16_t* trellis, int K, int N,
                          int kt_start, int kt_end, int cb_start, int cb_end, float* const* acc) noexcept {
    switch (nt) {
        case 1: matvec_inner_avx2_nt<BPW_X2, CB_ID, 1>(x_rot, trellis, K, N, kt_start, kt_end, cb_start, cb_end, acc); break;
        case 2: matvec_inner_avx2_nt<BPW_X2, CB_ID, 2>(x_rot, trellis, K, N, kt_start, kt_end, cb_start, cb_end, acc); break;
        case 3: matvec_inner_avx2_nt<BPW_X2, CB_ID, 3>(x_rot, trellis, K, N, kt_start, kt_end, cb_start, cb_end, acc); break;
        case 4: matvec_inner_avx2_nt<BPW_X2, CB_ID, 4>(x_rot, trellis, K, N, kt_start, kt_end, cb_start, cb_end, acc); break;
        case 5:
        case 6:
        case 7:
        case 8: matvec_inner_avx2_nt58<BPW_X2, CB_ID>(x_rot, nt, trellis, K, N, kt_start, kt_end, cb_start, cb_end, acc); break;
        default: break;
    }
}

template <int BPW_X2>
void matvec_inner_bpw(const float* const* x_rot, int nt, const uint16_t* trellis, int K, int N,
                      uint8_t cb_id, int kt_start, int kt_end, int cb_start, int cb_end, float* const* acc) noexcept {
    switch (cb_id) {
        case kExl3CbMul1: matvec_inner_avx2_cb<BPW_X2, kExl3CbMul1>(x_rot, nt, trellis, K, N, kt_start, kt_end, cb_start, cb_end, acc); break;
        case kExl3CbMcg:  matvec_inner_avx2_cb<BPW_X2, kExl3CbMcg>(x_rot, nt, trellis, K, N, kt_start, kt_end, cb_start, cb_end, acc);  break;
        default:          matvec_inner_avx2_cb<BPW_X2, kExl3Cb3Inst>(x_rot, nt, trellis, K, N, kt_start, kt_end, cb_start, cb_end, acc); break;
    }
}

#else

template <int BPW_X2>
void matvec_inner_bpw(const float* const* x_rot, int nt, const uint16_t* trellis, int K, int N,
                      uint8_t cb_id, int kt_start, int kt_end, int cb_start, int cb_end, float* const* acc) noexcept {
    (void) K;
    const uint16_t* lut = exl3_codebook_lut_f16(cb_id);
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
    for (int kt = kt_start; kt < kt_end; ++kt) {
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
                           int bpw_x2, uint8_t cb_id, int kt_start, int kt_end, int cb_start, int cb_end,
                           float* const* acc) noexcept {
    switch (bpw_x2) {
        case 2:  matvec_inner_bpw<2>(x_rot, nt, trellis, K, N, cb_id, kt_start, kt_end, cb_start, cb_end, acc);  break;
        case 3:  matvec_inner_bpw<3>(x_rot, nt, trellis, K, N, cb_id, kt_start, kt_end, cb_start, cb_end, acc);  break;
        case 4:  matvec_inner_bpw<4>(x_rot, nt, trellis, K, N, cb_id, kt_start, kt_end, cb_start, cb_end, acc);  break;
        case 5:  matvec_inner_bpw<5>(x_rot, nt, trellis, K, N, cb_id, kt_start, kt_end, cb_start, cb_end, acc);  break;
        case 6:  matvec_inner_bpw<6>(x_rot, nt, trellis, K, N, cb_id, kt_start, kt_end, cb_start, cb_end, acc);  break;
        case 7:  matvec_inner_bpw<7>(x_rot, nt, trellis, K, N, cb_id, kt_start, kt_end, cb_start, cb_end, acc);  break;
        case 8:  matvec_inner_bpw<8>(x_rot, nt, trellis, K, N, cb_id, kt_start, kt_end, cb_start, cb_end, acc);  break;
        case 9:  matvec_inner_bpw<9>(x_rot, nt, trellis, K, N, cb_id, kt_start, kt_end, cb_start, cb_end, acc);  break;
        case 10: matvec_inner_bpw<10>(x_rot, nt, trellis, K, N, cb_id, kt_start, kt_end, cb_start, cb_end, acc); break;
        case 12: matvec_inner_bpw<12>(x_rot, nt, trellis, K, N, cb_id, kt_start, kt_end, cb_start, cb_end, acc); break;
        case 14: matvec_inner_bpw<14>(x_rot, nt, trellis, K, N, cb_id, kt_start, kt_end, cb_start, cb_end, acc); break;
        case 16: matvec_inner_bpw<16>(x_rot, nt, trellis, K, N, cb_id, kt_start, kt_end, cb_start, cb_end, acc); break;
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
#if SLENDER_EXL3_AVX2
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
#if SLENDER_EXL3_AVX2
    for (int off = 0; off < n; off += kExl3HadBlock) {
        hadamard128_block_avx2(x + off, nullptr, nullptr, x + off);
    }
#else
    hadamard128_f32_scalar(x, n);
#endif
}

void exl3_apply_suh_had128(const float* x, const uint16_t* suh_f16, float* out, int n) {
#if SLENDER_EXL3_AVX2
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
#if SLENDER_EXL3_AVX2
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

void exl3_reduce_add_had128_svh(const float* acc_lo, const float* acc_hi,
                                const uint16_t* svh_f16, float* dst, int n) {
#if SLENDER_EXL3_AVX2
    for (int off = 0; off < n; off += kExl3HadBlock) {
        hadamard128_block_add_avx2(acc_lo + off, acc_hi + off, svh_f16 + off, dst + off);
    }
#else
    for (int i = 0; i < n; ++i) {
        dst[i] = acc_lo[i] + acc_hi[i];
    }
    hadamard128_f32_scalar(dst, n);
    for (int i = 0; i < n; ++i) {
        dst[i] *= exl3_f16_bits_to_f32(svh_f16[i]);
    }
#endif
}

void exl3_apply_act_pair_row(const float* g, const float* u, float* out, int n, int act_fn) {
    if (act_fn == 1) {
        for (int i = 0; i < n; ++i) {
            out[i] = apply_act_pair(g[i], u[i], 1);
        }
        return;
    }
#if SLENDER_EXL3_AVX2
    apply_swiglu_row_avx2(g, u, out, n);
#else
    for (int i = 0; i < n; ++i) {
        out[i] = apply_act_pair(g[i], u[i], 0);
    }
#endif
}

void exl3_matvec_inner_prerot(const float* const* x_rot, int nt, const uint16_t* trellis,
                              int K, int N, int bpw_x2, uint8_t cb_id,
                              int k_start, int k_end, int col_start, int col_end,
                              float* const* acc_out) {
    if (nt <= 0 || K <= 0 || N <= 0 || k_start >= k_end || col_start >= col_end) return;
    const int kt_start = k_start >> 4;
    const int kt_end = k_end >> 4;
    for (int t0 = 0; t0 < nt; t0 += kExl3MaxBatchTokens) {
        const int tc = (std::min)(nt - t0, kExl3MaxBatchTokens);
        matvec_inner_dispatch(x_rot + t0, tc, trellis, K, N, bpw_x2, cb_id,
                              kt_start, kt_end, col_start, col_end, acc_out + t0);
    }
}

void exl3_matvec_prerot_strip(const float* const* x_rot, int nt, const uint16_t* trellis,
                              const uint16_t* svh_f16, int K, int N, int bpw_x2, uint8_t cb_id,
                              int col_start, int col_end, float* const* y_out) {
    if (nt <= 0 || K <= 0 || N <= 0 || col_start >= col_end) return;
    const int kt_end = K >> 4;
    const int cb_start = col_start & ~127;
    const int cb_end = (std::min)(N, (col_end + 127) & ~127);
    const int Nc = cb_end - cb_start;
    const bool aligned_full = (col_start == cb_start && col_end == cb_end);

    if (aligned_full) {
        for (int t0 = 0; t0 < nt; t0 += kExl3MaxBatchTokens) {
            const int tc = (std::min)(nt - t0, kExl3MaxBatchTokens);
            float* acc_ptrs[kExl3MaxBatchTokens];
            for (int t = 0; t < tc; ++t) {
                acc_ptrs[t] = y_out[t0 + t] + cb_start;
            }
            matvec_inner_dispatch(x_rot + t0, tc, trellis, K, N, bpw_x2, cb_id,
                                  0, kt_end, cb_start, cb_end, acc_ptrs);
            for (int t = 0; t < tc; ++t) {
                exl3_apply_had128_svh(acc_ptrs[t], svh_f16 + cb_start, acc_ptrs[t], Nc);
            }
        }
    } else {
        ScratchBuf<16384> acc_buf(static_cast<size_t>((std::min)(nt, kExl3MaxBatchTokens)) * static_cast<size_t>(Nc));
        for (int t0 = 0; t0 < nt; t0 += kExl3MaxBatchTokens) {
            const int tc = (std::min)(nt - t0, kExl3MaxBatchTokens);
            float* acc_ptrs[kExl3MaxBatchTokens];
            for (int t = 0; t < tc; ++t) {
                acc_ptrs[t] = acc_buf.data() + static_cast<size_t>(t) * static_cast<size_t>(Nc);
            }
            matvec_inner_dispatch(x_rot + t0, tc, trellis, K, N, bpw_x2, cb_id,
                                  0, kt_end, cb_start, cb_end, acc_ptrs);
            for (int t = 0; t < tc; ++t) {
                exl3_apply_had128_svh(acc_ptrs[t], svh_f16 + cb_start, acc_ptrs[t], Nc);
                std::memcpy(y_out[t0 + t] + col_start, acc_ptrs[t] + (col_start - cb_start),
                            static_cast<size_t>(col_end - col_start) * sizeof(float));
            }
        }
    }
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
        case 9:  reconstruct_inner_bpw<9>(trellis, K, N, lut, out_f16);  break;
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
                const uint16_t state = slender::kernels::exl3_extract_state(tile_u32.data(), idx, bpw_x2);
                const float w = exl3_f16_bits_to_f32(lut[state]);
                const uint8_t perm = slender::kernels::kExl3TensorCorePerm[idx];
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

        matvec_inner_dispatch(x_ptrs, tc, trellis, K, N, bpw_x2, cb_id, 0, K >> 4, cb_start, cb_end, acc_ptrs);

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
                              0, K >> 4, cb_start, cb_end, g_ptrs);

        if (!shared_suh) {
            for (int t = 0; t < tc; ++t) {
                const float* x_in = static_cast<const float*>(act[t0 + t]);
                float* xr = x_rot_buf.data() + static_cast<size_t>(t) * static_cast<size_t>(K);
                exl3_apply_suh_had128(x_in, suh_up, xr, K);
            }
        }

        matvec_inner_dispatch(x_ptrs, tc, up_trellis, K, N, static_cast<int>(hdr.bpw_x2[1]), hdr.cb_id,
                              0, K >> 4, cb_start, cb_end, u_ptrs);

        const int local_start = row_start - cb_start;
        const int local_end = row_end - cb_start;
        const int local_n = local_end - local_start;
        for (int t = 0; t < tc; ++t) {
            exl3_apply_had128_svh(g_ptrs[t], svh_gate + cb_start, g_ptrs[t], Nc);
            exl3_apply_had128_svh(u_ptrs[t], svh_up + cb_start, u_ptrs[t], Nc);
            exl3_apply_act_pair_row(g_ptrs[t] + local_start, u_ptrs[t] + local_start,
                                    ff[t0 + t] + row_start, local_n, act_fn);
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
                              0, K >> 4, cb_start, cb_end, y_ptrs);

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

}  // namespace slender::kernels::cpu
