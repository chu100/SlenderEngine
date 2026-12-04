// src/kernels/cpu/kq_avx2.cpp - K-quant & legacy expert rows (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K,
// Q5_K, Q6_K) for several tokens at once, 0-ULP BIT-EXACT against ggml-cpu's own AVX2 dot products.
//
// ggml-cpu's AVX2 vec_dot for these formats is the __AVX2__ branch of ggml-cpu/arch/x86/quants.c.
// The functions below are those branches with the loop over tokens moved inside the loop over weight blocks,
// templated on small register-resident token tiles (NT <= 4 for K-quants so accumulators + decoded weights fit
// cleanly in 16 YMM registers with zero spills; NT <= 8 for 32-weight legacy quants) and tiled rows-outer,
// token-chunks-inner so expert weights stay L1-resident and are never re-read from DRAM when nt > tile.
//
// ISA guard (#795, #2324):
//   - No kq256_supported() here (lives in native_expert.cpp, baseline ISA).
//   - Constexpr tables only -> zero runtime static initializers (_GLOBAL__sub_I_*).
//   - No STL template containers -> zero weak/COMDAT symbols.
#include "strata/kernels/cpu/kq_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>

#include <cmath>
#include <cstring>

namespace strata::kernels::cpu {
namespace {

inline float h2f(ggml_half h) {
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) u)));
}
// the fp16 pair {d, dmin} / {d, m} / {d, s} a block starts with (a union in ggml-common.h's C++ declarations)
inline float half_at(const void* block, int i) {
    ggml_half h;
    std::memcpy(&h, (const uint8_t*) block + 2 * i, 2);
    return h2f(h);
}

// ---- ggml's helpers (ggml-cpu/arch/x86/quants.c, the AVX2 / non-VNNI forms), verbatim
inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}
inline __m256i bytes_from_bits_32(const uint8_t* x) {
    uint32_t x32;
    std::memcpy(&x32, x, sizeof(uint32_t));
    const __m256i shuf_mask = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101,
                                                0x0000000000000000);
    __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32((int) x32), shuf_mask);
    const __m256i bit_mask = _mm256_set1_epi64x(0x7fbfdfeff7fbfdfe);
    bytes = _mm256_or_si256(bytes, bit_mask);
    return _mm256_cmpeq_epi8(bytes, _mm256_set1_epi64x(-1));
}
inline __m256i bytes_from_nibbles_32(const uint8_t* rsi) {
    const __m128i tmp = _mm_loadu_si128((const __m128i*) rsi);
    const __m256i bytes = _mm256_insertf128_si256(_mm256_castsi128_si256(tmp), _mm_srli_epi16(tmp, 4), 1);
    const __m256i lowMask = _mm256_set1_epi8(0xF);
    return _mm256_and_si256(lowMask, bytes);
}
inline __m256 sum_i16_pairs_float(const __m256i x) {
    const __m256i ones = _mm256_set1_epi16(1);
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, x));
}
inline __m256 mul_sum_us8_pairs_float(const __m256i ax, const __m256i sy) {
#if defined(__AVXVNNI__)
    // Exact for ax in [0, 128] (Q8_0/Q5_0/Q4_0 abs; Q5_1/Q4_1 unsigned) and sy in [-128, 127]:
    // pair sums stay in [-32768, 32512], so maddubs_epi16 never saturates and dpbusd is bit-identical.
    return _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(_mm256_setzero_si256(), ax, sy));
#else
    return sum_i16_pairs_float(_mm256_maddubs_epi16(ax, sy));
#endif
}
inline void prefetch_t0(const void* p) {
#if defined(__AVX2__)
    _mm_prefetch((const char*) p, _MM_HINT_T0);
#else
    (void) p;
#endif
}
// Prefetch full row bytes for short rows (e.g. Qwen4 FF=512: Q4_K=288B, Q5_K=352B, Q6_K=420B, Q8_0=544B, where
// nb==2 makes intra-row `i + 2 < nb` dead) and up to 640B of the head for longer rows.
inline void prefetch_row_lines(const uint8_t* p, size_t bytes) {
#if defined(__AVX2__)
    if (bytes == 0) return;
    const size_t n = bytes < 640 ? bytes : 640;
    const uintptr_t first = (uintptr_t) p & ~(uintptr_t) 63;
    const uintptr_t last = ((uintptr_t) p + n - 1) & ~(uintptr_t) 63;
    for (uintptr_t a = first; a <= last; a += 64) _mm_prefetch((const char*) a, _MM_HINT_T0);
#else
    (void) p;
    (void) bytes;
#endif
}

alignas(32) constexpr uint8_t k_shuffle[256] = {
     0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
     2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
     4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
     6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
     8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
    10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
    12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
    14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15};
inline __m256i get_scale_shuffle_k4(int i) { return _mm256_load_si256((const __m256i*) k_shuffle + i); }

alignas(32) constexpr uint8_t k_shuffle_q3k[128] = {
     0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,   2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
     4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,   6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
     8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,  10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
    12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,  14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15};
inline __m256i get_scale_shuffle_q3k(int i) { return _mm256_load_si256((const __m256i*) k_shuffle_q3k + i); }

alignas(16) constexpr uint8_t k_shuffle_q6[128] = {
     0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,
     2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3,
     4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5,
     6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7,
     8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9,
    10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
    12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,
    14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15};
inline __m128i get_scale_shuffle_q6(int i) { return _mm_load_si128((const __m128i*) k_shuffle_q6 + i); }

// ---- Q2_K (10) x Q8_K (ggml_vec_dot_q2_K_q8_K, __AVX2__), register-resident NT <= 4
template <int NT>
void q2k_dot(const block_q2_K* x, int nb, const void* const* act, float* res) {
    static_assert(sizeof(block_q2_K) == 84, "block_q2_K layout");
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const block_q8_K* ybase[NT];
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) {
        ybase[t] = (const block_q8_K*) act[t];
        acc[t] = _mm256_setzero_ps();
    }
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            const char* pf = (const char*) &x[i + 2];
            prefetch_t0(pf);
            prefetch_t0(pf + 64);
        }
        const float xd = half_at((const uint8_t*) &x[i] + 80, 0);
        const float xdmin = half_at((const uint8_t*) &x[i] + 80, 1);
        const __m128i mins_and_scales = _mm_loadu_si128((const __m128i*) x[i].scales);
        const __m128i scales8 = _mm_and_si128(mins_and_scales, m4);
        const __m128i mins8 = _mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), m4);
        const __m256i mins = _mm256_cvtepi8_epi16(mins8);
        // Exact ggml AVX2 float order: accumulate -dmin * prod into acc BEFORE d * sumi.
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = &ybase[t][i];
            const float dmin = -y->d * xdmin;
            const __m256i prod = _mm256_madd_epi16(mins, _mm256_loadu_si256((const __m256i*) y->bsums));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dmin), _mm256_cvtepi32_ps(prod), acc[t]);
        }
        const __m256i all_scales = _mm256_cvtepi8_epi16(scales8);
        const __m128i l_scales = _mm256_castsi256_si128(all_scales);
        const __m128i h_scales = _mm256_extracti128_si256(all_scales, 1);
        const __m256i scales[2] = {
            _mm256_insertf128_si256(_mm256_castsi128_si256(l_scales), l_scales, 1),
            _mm256_insertf128_si256(_mm256_castsi128_si256(h_scales), h_scales, 1),
        };
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
        for (int j = 0; j < QK_K / 128; ++j) {
            const __m256i q2bits = _mm256_loadu_si256((const __m256i*) (x[i].qs + 32 * j));
            for (int s = 0; s < 4; ++s) {
                const __m256i q2_s = _mm256_and_si256(s == 0 ? q2bits : _mm256_srli_epi16(q2bits, 2 * s), m3);
                const __m256i sc_s = _mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(s));
                const int off = 128 * j + 32 * s;
                for (int t = 0; t < NT; ++t) {
                    const __m256i q8 = _mm256_loadu_si256((const __m256i*) (ybase[t][i].qs + off));
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(sc_s, _mm256_maddubs_epi16(q2_s, q8)));
                }
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float d = ybase[t][i].d * xd;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

// ---- Q3_K (11) x Q8_K (ggml_vec_dot_q3_K_q8_K, __AVX2__), register-resident NT <= 4
template <int NT>
void q3k_dot(const block_q3_K* x, int nb, const void* const* act, float* res) {
    static constexpr uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i mone = _mm256_set1_epi8(1);
    const __m128i m32 = _mm_set1_epi8(32);
    const block_q8_K* ybase[NT];
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) {
        ybase[t] = (const block_q8_K*) act[t];
        acc[t] = _mm256_setzero_ps();
    }
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            const char* pf = (const char*) &x[i + 2];
            prefetch_t0(pf);
            prefetch_t0(pf + 64);
        }
        const float xd = h2f(x[i].d);
        uint32_t aux[3];
        std::memcpy(aux, x[i].scales, 12);
        __m128i scales128 = _mm_set_epi32(
            (int) (((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4)),
            (int) (((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4)),
            (int) ((aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4)),
            (int) ((aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4)));
        scales128 = _mm_sub_epi8(scales128, m32);
        const __m256i all_scales = _mm256_cvtepi8_epi16(scales128);
        const __m128i l_scales = _mm256_castsi256_si128(all_scales);
        const __m128i h_scales = _mm256_extracti128_si256(all_scales, 1);
        const __m256i scales[2] = {
            _mm256_insertf128_si256(_mm256_castsi128_si256(l_scales), l_scales, 1),
            _mm256_insertf128_si256(_mm256_castsi128_si256(h_scales), h_scales, 1),
        };
        const __m256i hbits = _mm256_loadu_si256((const __m256i*) x[i].hmask);
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
        int bit = 0;
        for (int j = 0; j < QK_K / 128; ++j) {
            const __m256i q3bits = _mm256_loadu_si256((const __m256i*) (x[i].qs + 32 * j));
            for (int s = 0; s < 4; ++s, ++bit) {
                const __m256i q3l = _mm256_and_si256(s == 0 ? q3bits : _mm256_srli_epi16(q3bits, 2 * s), m3);
                const __m256i q3h =
                    _mm256_slli_epi16(_mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, bit)), bit), 2);
                const __m256i sc = _mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(s));
                const int off = 128 * j + 32 * s;
                for (int t = 0; t < NT; ++t) {
                    const __m256i q8 = _mm256_loadu_si256((const __m256i*) (ybase[t][i].qs + off));
                    const __m256i p16 = _mm256_sub_epi16(_mm256_maddubs_epi16(q3l, q8), _mm256_maddubs_epi16(q3h, q8));
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(sc, p16));
                }
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float d = ybase[t][i].d * xd;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

// ---- Q4_K (12) x Q8_K (ggml_vec_dot_q4_K_q8_K, __AVX2__), register-resident NT <= 4 (zero spills)
template <int NT>
void q4k_dot(const block_q4_K* x, int nb, const void* const* act, float* res) {
    static constexpr uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const block_q8_K* ybase[NT];
    __m256 acc[NT];
    __m128 acc_m[NT];
    for (int t = 0; t < NT; ++t) {
        ybase[t] = (const block_q8_K*) act[t];
        acc[t] = _mm256_setzero_ps();
        acc_m[t] = _mm_setzero_ps();
    }
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            const char* pf = (const char*) &x[i + 2];
            prefetch_t0(pf);
            prefetch_t0(pf + 64);
            prefetch_t0(pf + 128);
        }
        const float xd = half_at(&x[i], 0), xdmin = half_at(&x[i], 1);
        uint32_t utmp[4];
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2],
                                                                           (int) utmp[1], (int) utmp[0]));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_castsi256_si128(mins_and_scales);
        const __m256i scales = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
        const uint8_t* q4 = x[i].qs;
        for (int j = 0; j < QK_K / 64; ++j) {
            const __m256i q4bits = _mm256_loadu_si256((const __m256i*) (q4 + 32 * j));
            const __m256i q4l = _mm256_and_si256(q4bits, m4);
            const __m256i scl = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 0));
            const int off_l = 64 * j;
            for (int t = 0; t < NT; ++t) {
                const __m256i q8l = _mm256_loadu_si256((const __m256i*) (ybase[t][i].qs + off_l));
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(scl, _mm256_maddubs_epi16(q4l, q8l)));
            }
            const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
            const __m256i sch = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1));
            const int off_h = 64 * j + 32;
            for (int t = 0; t < NT; ++t) {
                const __m256i q8h = _mm256_loadu_si256((const __m256i*) (ybase[t][i].qs + off_h));
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(sch, _mm256_maddubs_epi16(q4h, q8h)));
            }
        }
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = &ybase[t][i];
            const float d = y->d * xd;
            const float dmin = -y->d * xdmin;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins, q8s);
            acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m[t]);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        __m128 m = acc_m[t];
        m = _mm_add_ps(m, _mm_movehl_ps(m, m));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        res[t] = hsum_float_8(acc[t]) + _mm_cvtss_f32(m);
    }
}

// ---- Q5_K (13) x Q8_K (ggml_vec_dot_q5_K_q8_K, __AVX2__), register-resident NT <= 4 (zero spills)
template <int NT>
void q5k_dot(const block_q5_K* x, int nb, const void* const* act, float* res) {
    static constexpr uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m128i mzero = _mm_setzero_si128();
    const block_q8_K* ybase[NT];
    __m256 acc[NT];
    float summs[NT];
    for (int t = 0; t < NT; ++t) {
        ybase[t] = (const block_q8_K*) act[t];
        acc[t] = _mm256_setzero_ps();
        summs[t] = 0.0f;
    }
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            const char* pf = (const char*) &x[i + 2];
            prefetch_t0(pf);
            prefetch_t0(pf + 64);
            prefetch_t0(pf + 128);
        }
        const float xd = half_at(&x[i], 0), xdmin = half_at(&x[i], 1);
        uint32_t utmp[4];
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2],
                                                                           (int) utmp[1], (int) utmp[0]));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_castsi256_si128(mins_and_scales);
        const __m256i scales = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
        const __m256i hbits = _mm256_loadu_si256((const __m256i*) x[i].qh);
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
        const uint8_t* q5 = x[i].qs;
        auto hi_plane = [&](int bit) -> __m256i {
            const __m256i masked = _mm256_and_si256(hbits, _mm256_set1_epi8((char) (1u << bit)));
            if (bit < 4) return _mm256_slli_epi16(masked, 4 - bit);
            if (bit > 4) return _mm256_srli_epi16(masked, bit - 4);
            return masked;
        };
        for (int j = 0; j < QK_K / 64; ++j) {
            const __m256i q5bits = _mm256_loadu_si256((const __m256i*) (q5 + 32 * j));
            const __m256i q5l = _mm256_add_epi8(_mm256_and_si256(q5bits, m4), hi_plane(2 * j + 0));
            const __m256i scl = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 0));
            const int off_l = 64 * j;
            for (int t = 0; t < NT; ++t) {
                const __m256i q8l = _mm256_loadu_si256((const __m256i*) (ybase[t][i].qs + off_l));
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(scl, _mm256_maddubs_epi16(q5l, q8l)));
            }
            const __m256i q5h = _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4), hi_plane(2 * j + 1));
            const __m256i sch = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1));
            const int off_h = 64 * j + 32;
            for (int t = 0; t < NT; ++t) {
                const __m256i q8h = _mm256_loadu_si256((const __m256i*) (ybase[t][i].qs + off_h));
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(sch, _mm256_maddubs_epi16(q5h, q8h)));
            }
        }
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = &ybase[t][i];
            const float d = y->d * xd;
            const float dmin = -y->d * xdmin;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs[t] += dmin * _mm_extract_epi32(hsum, 0);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]) + summs[t];
}

// ---- Q6_K (14) x Q8_K (ggml_vec_dot_q6_K_q8_K, __AVX2__), register-resident NT <= 4 (zero spills)
template <int NT>
void q6k_dot(const block_q6_K* x, int nb, const void* const* act, float* res) {
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i m12 = _mm256_set1_epi8(12);
    const __m256i m15 = _mm256_set1_epi8(15);
    const __m256i m48 = _mm256_set1_epi8(48);
    const __m256i mc0 = _mm256_set1_epi8((char) -64);
    const block_q8_K* ybase[NT];
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) {
        ybase[t] = (const block_q8_K*) act[t];
        acc[t] = _mm256_setzero_ps();
    }
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            const char* pf = (const char*) &x[i + 2];
            prefetch_t0(pf);
            prefetch_t0(pf + 64);
            prefetch_t0(pf + 128);
            prefetch_t0(pf + 192);
        }
        const float xd = h2f(x[i].d);
        const __m128i scales = _mm_loadu_si128((const __m128i*) x[i].scales);
        const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
        for (int j = 0; j < QK_K / 128; ++j) {
            const int k = 4 * j;
            const __m256i q4bits1 = _mm256_loadu_si256((const __m256i*) (x[i].ql + 64 * j));
            const __m256i q4bits2 = _mm256_loadu_si256((const __m256i*) (x[i].ql + 64 * j + 32));
            const __m256i q4bitsH = _mm256_loadu_si256((const __m256i*) (x[i].qh + 32 * j));
            auto accum_sub = [&](const __m256i q6, int idx, int off) {
                const __m256i sc = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6(idx)));
                for (int t = 0; t < NT; ++t) {
                    const __m256i q8 = _mm256_loadu_si256((const __m256i*) (ybase[t][i].qs + off));
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(sc, _mm256_maddubs_epi16(q6, q8)));
                }
            };
            accum_sub(_mm256_or_si256(_mm256_and_si256(q4bits1, m15),
                                      _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4)),
                      k + 0, 128 * j + 0);
            accum_sub(_mm256_or_si256(_mm256_and_si256(q4bits2, m15),
                                      _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m12), 2)),
                      k + 1, 128 * j + 32);
            accum_sub(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15),
                                      _mm256_and_si256(q4bitsH, m48)),
                      k + 2, 128 * j + 64);
            accum_sub(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15),
                                      _mm256_srli_epi16(_mm256_and_si256(q4bitsH, mc0), 2)),
                      k + 3, 128 * j + 96);
        }
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = &ybase[t][i];
            const float d = y->d * xd;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);
            const __m256i s = _mm256_sub_epi32(sumi[t], q8sclsub);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(s), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

// ---- Q4_0 (2) x Q8_0 (ggml_vec_dot_q4_0_q8_0, __AVX2__), register-resident NT <= 8
template <int NT>
void q4_0_dot(const block_q4_0* x, int nb, const void* const* act, float* res) {
    const __m256i off8 = _mm256_set1_epi8(8);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        if (ib + 8 < nb) prefetch_t0(&x[ib + 8]);
        const float xd = h2f(x[ib].d);
        const __m256i qx = _mm256_sub_epi8(bytes_from_nibbles_32(x[ib].qs), off8);
        const __m256i ax = _mm256_sign_epi8(qx, qx);
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* y = (const block_q8_0*) act[t] + ib;
            const __m256 d = _mm256_set1_ps(xd * h2f(y->d));
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256i sy = _mm256_sign_epi8(qy, qx);
            const __m256 q = mul_sum_us8_pairs_float(ax, sy);
            acc[t] = _mm256_fmadd_ps(d, q, acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

// ---- Q4_1 (3) x Q8_1 (ggml_vec_dot_q4_1_q8_1, __AVX2__), register-resident NT <= 8
template <int NT>
void q4_1_dot(const block_q4_1* x, int nb, const void* const* act, float* res) {
    __m256 acc[NT];
    float summs[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); summs[t] = 0.0f; }
    for (int ib = 0; ib < nb; ++ib) {
        if (ib + 8 < nb) prefetch_t0(&x[ib + 8]);
        const __m256 dx = _mm256_set1_ps(half_at(&x[ib], 0));
        const float xm = half_at(&x[ib], 1);
        const __m256i qx = bytes_from_nibbles_32(x[ib].qs);
        for (int t = 0; t < NT; ++t) {
            const block_q8_1* y = (const block_q8_1*) act[t] + ib;
            summs[t] += xm * half_at(y, 1);
            const __m256 dy = _mm256_set1_ps(half_at(y, 0));
            const __m256 d0d1 = _mm256_mul_ps(dx, dy);
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256 xy = mul_sum_us8_pairs_float(qx, qy);
            acc[t] = _mm256_fmadd_ps(d0d1, xy, acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]) + summs[t];
}

// ---- Q5_0 (6) x Q8_0 (ggml_vec_dot_q5_0_q8_0, __AVX2__), register-resident NT <= 8
template <int NT>
void q5_0_dot(const block_q5_0* x, int nb, const void* const* act, float* res) {
    const __m256i m_f0 = _mm256_set1_epi8((char) 0xF0);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        if (ib + 6 < nb) prefetch_t0(&x[ib + 6]);
        const float xd = h2f(x[ib].d);
        __m256i qx = bytes_from_nibbles_32(x[ib].qs);
        __m256i bxhi = _mm256_andnot_si256(bytes_from_bits_32(x[ib].qh), m_f0);
        qx = _mm256_or_si256(qx, bxhi);
        const __m256i ax = _mm256_sign_epi8(qx, qx);
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* y = (const block_q8_0*) act[t] + ib;
            const __m256 d = _mm256_set1_ps(xd * h2f(y->d));
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256i sy = _mm256_sign_epi8(qy, qx);
            const __m256 q = mul_sum_us8_pairs_float(ax, sy);
            acc[t] = _mm256_fmadd_ps(d, q, acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

// ---- Q5_1 (7) x Q8_1 (ggml_vec_dot_q5_1_q8_1, __AVX2__), register-resident NT <= 8
template <int NT>
void q5_1_dot(const block_q5_1* x, int nb, const void* const* act, float* res) {
    const __m256i m_10 = _mm256_set1_epi8(0x10);
    __m256 acc[NT];
    float summs[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); summs[t] = 0.0f; }
    for (int ib = 0; ib < nb; ++ib) {
        if (ib + 6 < nb) prefetch_t0(&x[ib + 6]);
        const __m256 dx = _mm256_set1_ps(half_at(&x[ib], 0));
        const float xm = half_at(&x[ib], 1);
        __m256i qx = bytes_from_nibbles_32(x[ib].qs);
        __m256i bxhi = _mm256_and_si256(bytes_from_bits_32(x[ib].qh), m_10);
        qx = _mm256_or_si256(qx, bxhi);
        for (int t = 0; t < NT; ++t) {
            const block_q8_1* y = (const block_q8_1*) act[t] + ib;
            summs[t] += xm * half_at(y, 1);
            const __m256 dy = _mm256_set1_ps(half_at(y, 0));
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256 q = mul_sum_us8_pairs_float(qx, qy);
            acc[t] = _mm256_fmadd_ps(q, _mm256_mul_ps(dx, dy), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]) + summs[t];
}

// ---- Q8_0 (8) x Q8_0 (ggml_vec_dot_q8_0_q8_0, __AVX2__), register-resident NT <= 8
template <int NT>
void q8_0_dot(const block_q8_0* x, int nb, const void* const* act, float* res) {
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        if (ib + 4 < nb) prefetch_t0(&x[ib + 4]);
        const float xd = h2f(x[ib].d);
        const __m256i qx = _mm256_loadu_si256((const __m256i*) x[ib].qs);
        const __m256i ax = _mm256_sign_epi8(qx, qx);
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* y = (const block_q8_0*) act[t] + ib;
            const __m256 d = _mm256_set1_ps(xd * h2f(y->d));
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256i sy = _mm256_sign_epi8(qy, qx);
            const __m256 q = mul_sum_us8_pairs_float(ax, sy);
            acc[t] = _mm256_fmadd_ps(d, q, acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

template <int NT>
void dot_kquant_nt(int type, const uint8_t* row, int n, const void* const* act, float* res) {
    switch (type) {
        case 10: q2k_dot<NT>((const block_q2_K*) row, n / QK_K, act, res); break;
        case 11: q3k_dot<NT>((const block_q3_K*) row, n / QK_K, act, res); break;
        case 12: q4k_dot<NT>((const block_q4_K*) row, n / QK_K, act, res); break;
        case 13: q5k_dot<NT>((const block_q5_K*) row, n / QK_K, act, res); break;
        case 14: q6k_dot<NT>((const block_q6_K*) row, n / QK_K, act, res); break;
        default: break;
    }
}

template <int NT>
void dot_legacy_nt(int type, const uint8_t* row, int n, const void* const* act, float* res) {
    switch (type) {
        case 2: q4_0_dot<NT>((const block_q4_0*) row, n / QK4_0, act, res); break;
        case 3: q4_1_dot<NT>((const block_q4_1*) row, n / QK4_1, act, res); break;
        case 6: q5_0_dot<NT>((const block_q5_0*) row, n / QK5_0, act, res); break;
        case 7: q5_1_dot<NT>((const block_q5_1*) row, n / QK5_1, act, res); break;
        case 8: q8_0_dot<NT>((const block_q8_0*) row, n / QK8_0, act, res); break;
        default: break;
    }
}

inline int tile_size_for(int type) {
    // K-quants keep NT <= 4 so accumulators + decoded sub-chunks fit cleanly in 16 YMM registers with zero spills;
    // 32-weight legacy quants have smaller working sets and stay register-resident up to NT = 8.
    return (type >= 10 && type <= 14) ? 4 : 8;
}

void dot_row_tile(int type, const uint8_t* row, int n, const void* const* act, int k, float* res) {
    if (type >= 10 && type <= 14) {
        switch (k) {
            case 1: dot_kquant_nt<1>(type, row, n, act, res); break;
            case 2: dot_kquant_nt<2>(type, row, n, act, res); break;
            case 3: dot_kquant_nt<3>(type, row, n, act, res); break;
            default: dot_kquant_nt<4>(type, row, n, act, res); break;
        }
        return;
    }
    switch (k) {
        case 1: dot_legacy_nt<1>(type, row, n, act, res); break;
        case 2: dot_legacy_nt<2>(type, row, n, act, res); break;
        case 3: dot_legacy_nt<3>(type, row, n, act, res); break;
        case 4: dot_legacy_nt<4>(type, row, n, act, res); break;
        case 5: dot_legacy_nt<5>(type, row, n, act, res); break;
        case 6: dot_legacy_nt<6>(type, row, n, act, res); break;
        case 7: dot_legacy_nt<7>(type, row, n, act, res); break;
        default: dot_legacy_nt<8>(type, row, n, act, res); break;
    }
}

}  // namespace

void bf16_rows_dot_multi(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out) {
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int m = nt - t0 < 4 ? nt - t0 : 4;
        const float* x0 = x + (size_t) t0 * cols;
        const float* x1 = x0 + cols;
        const float* x2 = x1 + cols;
        const float* x3 = x2 + cols;
        for (int r = 0; r < rows; ++r) {
            const uint16_t* wr = w + (size_t) r * (size_t) cols;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(),
                   a3 = _mm256_setzero_ps();
            for (int c = 0; c + 8 <= cols; c += 8) {
                const __m256 wf = _mm256_castsi256_ps(
                    _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (wr + c))), 16));
                a0 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x0 + c), a0);
                if (m > 1) a1 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x1 + c), a1);
                if (m > 2) a2 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x2 + c), a2);
                if (m > 3) a3 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x3 + c), a3);
            }
            out[(size_t) t0 * rows + r] = hsum_float_8(a0);
            if (m > 1) out[(size_t) (t0 + 1) * rows + r] = hsum_float_8(a1);
            if (m > 2) out[(size_t) (t0 + 2) * rows + r] = hsum_float_8(a2);
            if (m > 3) out[(size_t) (t0 + 3) * rows + r] = hsum_float_8(a3);
        }
    }
}

void bf16_rows_dot(const uint16_t* w, int rows, int cols, const float* x, float* out) {
    for (int r = 0; r < rows; ++r) {
        const uint16_t* wr = w + (size_t) r * (size_t) cols;
        __m256 acc = _mm256_setzero_ps();
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            const __m256i h = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (wr + c)));
            acc = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(h, 16)), _mm256_loadu_ps(x + c), acc);
        }
        float s = hsum_float_8(acc);
        for (; c < cols; ++c) {
            const uint32_t b = (uint32_t) wr[c] << 16;
            float f;
            std::memcpy(&f, &b, 4);
            s += f * x[c];
        }
        out[r] = s;
    }
}

void kq256_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    const int tile = tile_size_for(type);
    // Rows outer, token-chunks inner: each expert row stays hot in L1D across all token tiles (never re-read from DRAM).
    if (r0 + 1 < r1) {
        prefetch_row_lines(blob + (size_t) (r0 + 1) * gu_row, gu_row);
        prefetch_row_lines(blob + up_off + (size_t) (r0 + 1) * gu_row, gu_row);
    }
    for (int r = r0; r < r1; ++r) {
        if (r + 2 < r1) {
            prefetch_row_lines(blob + (size_t) (r + 2) * gu_row, gu_row);
            prefetch_row_lines(blob + up_off + (size_t) (r + 2) * gu_row, gu_row);
        }
        if (r + 3 < r1) {
            prefetch_row_lines(blob + (size_t) (r + 3) * gu_row, gu_row);
            prefetch_row_lines(blob + up_off + (size_t) (r + 3) * gu_row, gu_row);
        }
        for (int t0 = 0; t0 < nt; t0 += tile) {
            const int k = nt - t0 < tile ? nt - t0 : tile;
            float g[8], u[8];
            dot_row_tile(type, blob + (size_t) r * gu_row, n, act + t0, k, g);
            dot_row_tile(type, blob + up_off + (size_t) r * gu_row, n, act + t0, k, u);
            // native_gu_rows' own SwiGLU expression: the same bits as the per-token ggml path
            for (int t = 0; t < k; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
        }
    }
}

void kq256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    const int tile = tile_size_for(type);
    if (r0 + 1 < r1) prefetch_row_lines(w + (size_t) (r0 + 1) * row_bytes, row_bytes);
    for (int r = r0; r < r1; ++r) {
        if (r + 2 < r1) prefetch_row_lines(w + (size_t) (r + 2) * row_bytes, row_bytes);
        if (r + 3 < r1) prefetch_row_lines(w + (size_t) (r + 3) * row_bytes, row_bytes);
        for (int t0 = 0; t0 < nt; t0 += tile) {
            const int k = nt - t0 < tile ? nt - t0 : tile;
            float s[8];
            dot_row_tile(type, w + (size_t) r * row_bytes, n, act + t0, k, s);
            for (int t = 0; t < k; ++t) out[t0 + t][r] = s[t];
        }
    }
}

}  // namespace strata::kernels::cpu
