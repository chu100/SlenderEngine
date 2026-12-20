// src/kernels/cpu/kq_avx2.cpp - K-quant & legacy expert rows (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K,
// Q5_K, Q6_K) for one or more tokens at once, 0-ULP BIT-EXACT against ggml-cpu's own AVX2 dot products.
//
// ggml-cpu's AVX2 vec_dot for these formats is the __AVX2__ branch of ggml-cpu/arch/x86/quants.c.
// The functions below are those branches with the loop over tokens moved inside the loop over weight blocks,
// templated on small register-resident token tiles (NT <= 4 for K-quants so accumulators + decoded weights fit
// cleanly in 16 YMM registers with zero spills; NT <= 8 for 32-weight legacy quants) and tiled rows-outer,
// token-chunks-inner so expert weights stay L1-resident and are never re-read from DRAM when nt > tile.
//
// Runtime-dispatched AVX-VNNI (Alder Lake / Raptor Lake / Sapphire Rapids and later):
//   - Compiled twice inside this TU: `plain` (strictly AVX2 + FMA + F16C) and `vnni` (VEX vpdpwssd / vpdpbusd
//     under target("avx2,fma,f16c,avxvnni") on GCC/Clang, or /arch:AVX2 on MSVC 19.30+), dispatched at runtime
//     behind cpu_avxvnni_ok(). Integer accumulation is bit-identical to the AVX2 form.
//
// ISA guard (#795, #2324):
//   - No kq256_supported() here (lives in native_expert.cpp, baseline ISA).
//   - Constexpr tables only -> zero runtime static initializers (_GLOBAL__sub_I_*).
//   - No STL template containers -> zero weak/COMDAT symbols.
#include "slender/kernels/cpu/kq_avx2.hpp"
#include "slender/kernels/cpu/expert_layout.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>

#include <cmath>
#include <cstring>

// Detect compiler support for VEX AVX-VNNI intrinsics (_mm256_dpwssd_avx_epi32 / _mm256_dpbusd_avx_epi32)
// when SLENDER_AVXVNNI is not explicitly passed by the build system.
#if !defined(SLENDER_AVXVNNI)
#if defined(_MSC_VER) && !defined(__clang__)
#if _MSC_VER >= 1930
#define SLENDER_AVXVNNI 1
#else
#define SLENDER_AVXVNNI 0
#endif
#elif defined(__clang__)
#if (!defined(__apple_build_version__) && __clang_major__ >= 12) || \
    (defined(__apple_build_version__) && __clang_major__ >= 13)
#define SLENDER_AVXVNNI 1
#else
#define SLENDER_AVXVNNI 0
#endif
#elif defined(__GNUC__)
#if __GNUC__ >= 11
#define SLENDER_AVXVNNI 1
#else
#define SLENDER_AVXVNNI 0
#endif
#else
#define SLENDER_AVXVNNI 0
#endif
#endif

#define SLENDER_KQ_PLAIN_FN
#if SLENDER_AVXVNNI && (defined(__GNUC__) || defined(__clang__))
#define SLENDER_KQ_VNNI_FN __attribute__((target("avx2,fma,f16c,avxvnni")))
#else
#define SLENDER_KQ_VNNI_FN
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SLENDER_KQ_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define SLENDER_KQ_NOINLINE __declspec(noinline)
#else
#define SLENDER_KQ_NOINLINE
#endif

namespace slender::kernels::cpu {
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
inline void prefetch_t0(const void* p) {
#if defined(__AVX2__)
    _mm_prefetch((const char*) p, _MM_HINT_T0);
#else
    (void) p;
#endif
}
// Prefetch up to `max_lines` cache lines of a row head so we prime the initial blocks (and full short rows like
// Qwen4 FF=512 where nb==2 makes intra-row `i + 2 < nb` dead) without overflowing L1 fill buffers (10-12 LFBs on
// Zen 3, 16 on Raptor Cove).
inline void prefetch_row_lines(const uint8_t* p, size_t bytes, size_t max_lines = 8) {
#if defined(__AVX2__)
    if (bytes == 0 || max_lines == 0) return;
    const uintptr_t first = (uintptr_t) p & ~(uintptr_t) 63;
    const uintptr_t last = ((uintptr_t) p + bytes - 1) & ~(uintptr_t) 63;
    size_t lines = 0;
    for (uintptr_t a = first; a <= last && lines < max_lines; a += 64, ++lines)
        _mm_prefetch((const char*) a, _MM_HINT_T0);
#else
    (void) p;
    (void) bytes;
    (void) max_lines;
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

inline void unpack_q45k_scales_mins(const uint8_t* raw_scales, __m128i& mins, __m256i& scales) {
    static constexpr uint32_t kmask1 = 0x3f3f3f3fu, kmask2 = 0x0f0f0f0fu, kmask3 = 0x03030303u;
    uint32_t utmp[4];
    std::memcpy(utmp, raw_scales, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;
    const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2],
                                                                       (int) utmp[1], (int) utmp[0]));
    mins = _mm256_extracti128_si256(mins_and_scales, 1);
    const __m128i sc128 = _mm256_castsi256_si128(mins_and_scales);
    scales = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
}

inline __m128i q45k_min_prod(const __m128i mins, const int16_t* bsums) {
    const __m256i q8sums = _mm256_loadu_si256((const __m256i*) bsums);
    const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
    return _mm_madd_epi16(mins, q8s);
}

inline float hsum_float_4(const __m128 x) {
    __m128 m = _mm_add_ps(x, _mm_movehl_ps(x, x));
    m = _mm_add_ss(m, _mm_movehdup_ps(m));
    return _mm_cvtss_f32(m);
}

template <int Bit>
inline __m256i q5k_hi_plane_c(const __m256i hbits) {
    const __m256i masked = _mm256_and_si256(hbits, _mm256_set1_epi8((char) (1u << Bit)));
    if constexpr (Bit < 4) return _mm256_slli_epi16(masked, 4 - Bit);
    else if constexpr (Bit > 4) return _mm256_srli_epi16(masked, Bit - 4);
    else return masked;
}

inline int tile_size_for(int type) {
    // K-quants keep NT <= 4 so accumulators + decoded sub-chunks fit cleanly in 16 YMM registers with zero spills;
    // 32-weight legacy quants have smaller working sets and stay register-resident up to NT = 8.
    return (type >= 10 && type <= 14) ? 4 : 8;
}

// Instantiate the full K-quant & legacy dot + row kernel suite for a tier namespace (either `plain` AVX2 or `vnni`
// AVX-VNNI).  Each tier provides its own `madd_add` and `mul_sum_us8_pairs_float` immediately before invoking this
// macro.  For NT == 1, K-quants use two independent int32 accumulators per block (halving the 5-cycle vpdpwssd /
// madd+add latency chain; integer addition is strictly associative so the result is 0-ULP bit-identical) and hoist
// the format switch outside the row loop.
#define SLENDER_KQ_DEFINE_KERNELS(FN_ATTR)                                                                                \
    /* ---- Q2_K (10) x Q8_K (ggml_vec_dot_q2_K_q8_K, __AVX2__), register-resident NT <= 4 */                            \
    template <int NT> FN_ATTR inline void q2k_dot(const block_q2_K* x, int nb, const void* const* act, float* res) {     \
        static_assert(sizeof(block_q2_K) == 84, "block_q2_K layout");                                                    \
        const __m256i m3 = _mm256_set1_epi8(3);                                                                          \
        const __m128i m4 = _mm_set1_epi8(0x0F);                                                                          \
        const block_q8_K* ybase[NT];                                                                                     \
        __m256 acc[NT];                                                                                                  \
        for (int t = 0; t < NT; ++t) {                                                                                   \
            ybase[t] = (const block_q8_K*) act[t];                                                                       \
            acc[t] = _mm256_setzero_ps();                                                                                \
        }                                                                                                                \
        for (int i = 0; i < nb; ++i) {                                                                                   \
            if (i + 2 < nb) {                                                                                            \
                const char* pf = (const char*) &x[i + 2];                                                                \
                prefetch_t0(pf);                                                                                         \
                prefetch_t0(pf + 64);                                                                                    \
            }                                                                                                            \
            const float xd = half_at((const uint8_t*) &x[i] + 80, 0);                                                    \
            const float xdmin = half_at((const uint8_t*) &x[i] + 80, 1);                                                 \
            const __m128i mins_and_scales = _mm_loadu_si128((const __m128i*) x[i].scales);                               \
            const __m128i scales8 = _mm_and_si128(mins_and_scales, m4);                                                  \
            const __m128i mins8 = _mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), m4);                                 \
            const __m256i mins = _mm256_cvtepi8_epi16(mins8);                                                            \
            /* Exact ggml AVX2 float order: accumulate -dmin * prod into acc BEFORE d * sumi. */                         \
            for (int t = 0; t < NT; ++t) {                                                                               \
                const block_q8_K* y = &ybase[t][i];                                                                      \
                const float dmin = -y->d * xdmin;                                                                        \
                const __m256i prod = _mm256_madd_epi16(mins, _mm256_loadu_si256((const __m256i*) y->bsums));             \
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dmin), _mm256_cvtepi32_ps(prod), acc[t]);                        \
            }                                                                                                            \
            const __m256i all_scales = _mm256_cvtepi8_epi16(scales8);                                                    \
            const __m128i l_scales = _mm256_castsi256_si128(all_scales);                                                 \
            const __m128i h_scales = _mm256_extracti128_si256(all_scales, 1);                                            \
            const __m256i scales[2] = {                                                                                  \
                _mm256_insertf128_si256(_mm256_castsi128_si256(l_scales), l_scales, 1),                                  \
                _mm256_insertf128_si256(_mm256_castsi128_si256(h_scales), h_scales, 1),                                  \
            };                                                                                                           \
            constexpr int A = (NT == 1) ? 2 : 1;                                                                         \
            __m256i sumi[NT][A];                                                                                         \
            for (int t = 0; t < NT; ++t)                                                                                 \
                for (int a = 0; a < A; ++a) sumi[t][a] = _mm256_setzero_si256();                                         \
            for (int j = 0; j < QK_K / 128; ++j) {                                                                       \
                const __m256i q2bits = _mm256_loadu_si256((const __m256i*) (x[i].qs + 32 * j));                          \
                for (int s = 0; s < 4; ++s) {                                                                            \
                    const __m256i q2_s = _mm256_and_si256(s == 0 ? q2bits : _mm256_srli_epi16(q2bits, 2 * s), m3);       \
                    const __m256i sc_s = _mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(s));                       \
                    const int off = 128 * j + 32 * s;                                                                    \
                    const int ai = (A == 2) ? (s & 1) : 0;                                                               \
                    for (int t = 0; t < NT; ++t) {                                                                       \
                        const __m256i q8 = _mm256_loadu_si256((const __m256i*) (ybase[t][i].qs + off));                  \
                        sumi[t][ai] = madd_add(sumi[t][ai], sc_s, _mm256_maddubs_epi16(q2_s, q8));                       \
                    }                                                                                                    \
                }                                                                                                        \
            }                                                                                                            \
            for (int t = 0; t < NT; ++t) {                                                                               \
                const __m256i st = (A == 2) ? _mm256_add_epi32(sumi[t][0], sumi[t][A - 1]) : sumi[t][0];                 \
                const float d = ybase[t][i].d * xd;                                                                      \
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(st), acc[t]);                             \
            }                                                                                                            \
        }                                                                                                                \
        for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);                                                      \
    }                                                                                                                    \
                                                                                                                         \
    /* ---- Q3_K (11) x Q8_K (ggml_vec_dot_q3_K_q8_K, __AVX2__), register-resident NT <= 4 */                            \
    template <int NT> FN_ATTR inline void q3k_dot(const block_q3_K* x, int nb, const void* const* act, float* res) {     \
        static constexpr uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;                                            \
        const __m256i m3 = _mm256_set1_epi8(3);                                                                          \
        const __m256i mone = _mm256_set1_epi8(1);                                                                        \
        const __m128i m32 = _mm_set1_epi8(32);                                                                           \
        const block_q8_K* ybase[NT];                                                                                     \
        __m256 acc[NT];                                                                                                  \
        for (int t = 0; t < NT; ++t) {                                                                                   \
            ybase[t] = (const block_q8_K*) act[t];                                                                       \
            acc[t] = _mm256_setzero_ps();                                                                                \
        }                                                                                                                \
        for (int i = 0; i < nb; ++i) {                                                                                   \
            if (i + 2 < nb) {                                                                                            \
                const char* pf = (const char*) &x[i + 2];                                                                \
                prefetch_t0(pf);                                                                                         \
                prefetch_t0(pf + 64);                                                                                    \
            }                                                                                                            \
            const float xd = h2f(x[i].d);                                                                                \
            uint32_t aux[3];                                                                                             \
            std::memcpy(aux, x[i].scales, 12);                                                                           \
            __m128i scales128 = _mm_set_epi32(                                                                           \
                (int) (((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4)),                                      \
                (int) (((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4)),                                      \
                (int) ((aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4)),                                             \
                (int) ((aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4)));                                            \
            scales128 = _mm_sub_epi8(scales128, m32);                                                                    \
            const __m256i all_scales = _mm256_cvtepi8_epi16(scales128);                                                  \
            const __m128i l_scales = _mm256_castsi256_si128(all_scales);                                                 \
            const __m128i h_scales = _mm256_extracti128_si256(all_scales, 1);                                            \
            const __m256i scales[2] = {                                                                                  \
                _mm256_insertf128_si256(_mm256_castsi128_si256(l_scales), l_scales, 1),                                  \
                _mm256_insertf128_si256(_mm256_castsi128_si256(h_scales), h_scales, 1),                                  \
            };                                                                                                           \
            const __m256i hbits = _mm256_loadu_si256((const __m256i*) x[i].hmask);                                       \
            constexpr int A = (NT == 1) ? 2 : 1;                                                                         \
            __m256i sumi[NT][A];                                                                                         \
            for (int t = 0; t < NT; ++t)                                                                                 \
                for (int a = 0; a < A; ++a) sumi[t][a] = _mm256_setzero_si256();                                         \
            int bit = 0;                                                                                                 \
            for (int j = 0; j < QK_K / 128; ++j) {                                                                       \
                const __m256i q3bits = _mm256_loadu_si256((const __m256i*) (x[i].qs + 32 * j));                          \
                for (int s = 0; s < 4; ++s, ++bit) {                                                                     \
                    const __m256i q3l = _mm256_and_si256(s == 0 ? q3bits : _mm256_srli_epi16(q3bits, 2 * s), m3);        \
                    const __m256i q3h = _mm256_slli_epi16(                                                               \
                        _mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, bit)), bit), 2);            \
                    const __m256i sc = _mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(s));                         \
                    const int off = 128 * j + 32 * s;                                                                    \
                    const int ai = (A == 2) ? (s & 1) : 0;                                                               \
                    for (int t = 0; t < NT; ++t) {                                                                       \
                        const __m256i q8 = _mm256_loadu_si256((const __m256i*) (ybase[t][i].qs + off));                  \
                        const __m256i p16 =                                                                              \
                            _mm256_sub_epi16(_mm256_maddubs_epi16(q3l, q8), _mm256_maddubs_epi16(q3h, q8));              \
                        sumi[t][ai] = madd_add(sumi[t][ai], sc, p16);                                                    \
                    }                                                                                                    \
                }                                                                                                        \
            }                                                                                                            \
            for (int t = 0; t < NT; ++t) {                                                                               \
                const __m256i st = (A == 2) ? _mm256_add_epi32(sumi[t][0], sumi[t][A - 1]) : sumi[t][0];                 \
                const float d = ybase[t][i].d * xd;                                                                      \
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(st), acc[t]);                             \
            }                                                                                                            \
        }                                                                                                                \
        for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);                                                      \
    }                                                                                                                    \
                                                                                                                         \
    /* ---- Q4_K (12) x Q8_K (ggml_vec_dot_q4_K_q8_K, __AVX2__), register-resident NT <= 4 (<=15 YMMs, zero spills) */    \
    template <int NT> FN_ATTR inline void q4k_dot(const block_q4_K* x, int nb, const void* const* act, float* res) {     \
        static_assert(NT >= 1 && NT <= 4, "q4k_dot NT must be in 1..4");                                                 \
        const __m256i m4 = _mm256_set1_epi8(0xF);                                                                        \
        const block_q8_K* ybase[NT];                                                                                     \
        __m256 acc[NT];                                                                                                  \
        /* Pack pairs of 4-lane acc_m into __m256 (2 YMMs for NT=4 instead of 4 XMMs); lane-wise bit-identical. */       \
        [[maybe_unused]] __m256 acc_m01 = _mm256_setzero_ps();                                                           \
        [[maybe_unused]] __m256 acc_m23 = _mm256_setzero_ps();                                                           \
        [[maybe_unused]] __m128 acc_m_lo = _mm_setzero_ps();                                                             \
        for (int t = 0; t < NT; ++t) {                                                                                   \
            ybase[t] = (const block_q8_K*) act[t];                                                                       \
            acc[t] = _mm256_setzero_ps();                                                                                \
        }                                                                                                                \
        for (int i = 0; i < nb; ++i) {                                                                                   \
            if (i + 2 < nb) {                                                                                            \
                const char* pf = (const char*) &x[i + 2];                                                                \
                prefetch_t0(pf);                                                                                         \
                prefetch_t0(pf + 64);                                                                                    \
                prefetch_t0(pf + 128);                                                                                   \
            }                                                                                                            \
            const float xdmin = half_at(&x[i], 1);                                                                       \
            __m128i mins;                                                                                                \
            __m256i scales;                                                                                              \
            unpack_q45k_scales_mins(x[i].scales, mins, scales);                                                          \
            /* Accumulate acc_m BEFORE the j loop so `mins` and `xdmin` are dead during the inner loop. */               \
            if constexpr (NT == 1) {                                                                                     \
                const __m128i prod = q45k_min_prod(mins, ybase[0][i].bsums);                                             \
                acc_m_lo = _mm_fmadd_ps(_mm_set1_ps(-ybase[0][i].d * xdmin), _mm_cvtepi32_ps(prod), acc_m_lo);           \
            } else {                                                                                                     \
                const __m128i p0 = q45k_min_prod(mins, ybase[0][i].bsums);                                               \
                const __m128i p1 = q45k_min_prod(mins, ybase[1][i].bsums);                                               \
                const __m256i p01 = _mm256_inserti128_si256(_mm256_castsi128_si256(p0), p1, 1);                          \
                const __m256 dm01 = _mm256_insertf128_ps(                                                                \
                    _mm256_castps128_ps256(_mm_set1_ps(-ybase[0][i].d * xdmin)),                                         \
                    _mm_set1_ps(-ybase[1][i].d * xdmin), 1);                                                             \
                acc_m01 = _mm256_fmadd_ps(dm01, _mm256_cvtepi32_ps(p01), acc_m01);                                       \
                if constexpr (NT == 3) {                                                                                 \
                    const __m128i p2 = q45k_min_prod(mins, ybase[2][i].bsums);                                           \
                    acc_m_lo = _mm_fmadd_ps(_mm_set1_ps(-ybase[2][i].d * xdmin), _mm_cvtepi32_ps(p2), acc_m_lo);         \
                } else if constexpr (NT == 4) {                                                                          \
                    const __m128i p2 = q45k_min_prod(mins, ybase[2][i].bsums);                                           \
                    const __m128i p3 = q45k_min_prod(mins, ybase[3][i].bsums);                                           \
                    const __m256i p23 = _mm256_inserti128_si256(_mm256_castsi128_si256(p2), p3, 1);                      \
                    const __m256 dm23 = _mm256_insertf128_ps(                                                            \
                        _mm256_castps128_ps256(_mm_set1_ps(-ybase[2][i].d * xdmin)),                                     \
                        _mm_set1_ps(-ybase[3][i].d * xdmin), 1);                                                         \
                    acc_m23 = _mm256_fmadd_ps(dm23, _mm256_cvtepi32_ps(p23), acc_m23);                                   \
                }                                                                                                        \
            }                                                                                                            \
            constexpr int A = (NT == 1) ? 2 : 1;                                                                         \
            __m256i sumi[NT][A];                                                                                         \
            for (int t = 0; t < NT; ++t)                                                                                 \
                for (int a = 0; a < A; ++a) sumi[t][a] = _mm256_setzero_si256();                                         \
            const uint8_t* q4 = x[i].qs;                                                                                 \
            /* Inner j loop at NT=4: acc(4) + acc_m(2) + sumi(4) + scales(1) + m4(1) + q4h/l(1) + sc(1) + p16(1) = 15. */\
            for (int j = 0; j < QK_K / 64; ++j) {                                                                        \
                {                                                                                                        \
                    const __m256i q4l = _mm256_and_si256(_mm256_loadu_si256((const __m256i*) (q4 + 32 * j)), m4);        \
                    const __m256i scl = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 0));                    \
                    const int off_l = 64 * j;                                                                            \
                    for (int t = 0; t < NT; ++t) {                                                                       \
                        const __m256i q8l = _mm256_loadu_si256((const __m256i*) (ybase[t][i].qs + off_l));               \
                        sumi[t][0] = madd_add(sumi[t][0], scl, _mm256_maddubs_epi16(q4l, q8l));                          \
                    }                                                                                                    \
                }                                                                                                        \
                {                                                                                                        \
                    const __m256i q4h = _mm256_and_si256(                                                                \
                        _mm256_srli_epi16(_mm256_loadu_si256((const __m256i*) (q4 + 32 * j)), 4), m4);                   \
                    const __m256i sch = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1));                    \
                    const int off_h = 64 * j + 32;                                                                       \
                    for (int t = 0; t < NT; ++t) {                                                                       \
                        const __m256i q8h = _mm256_loadu_si256((const __m256i*) (ybase[t][i].qs + off_h));               \
                        sumi[t][A - 1] = madd_add(sumi[t][A - 1], sch, _mm256_maddubs_epi16(q4h, q8h));                  \
                    }                                                                                                    \
                }                                                                                                        \
            }                                                                                                            \
            const float xd = half_at(&x[i], 0);                                                                          \
            for (int t = 0; t < NT; ++t) {                                                                               \
                const __m256i st = (A == 2) ? _mm256_add_epi32(sumi[t][0], sumi[t][A - 1]) : sumi[t][0];                 \
                const float d = ybase[t][i].d * xd;                                                                      \
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(st), acc[t]);                             \
            }                                                                                                            \
        }                                                                                                                \
        if constexpr (NT == 1) {                                                                                         \
            res[0] = hsum_float_8(acc[0]) + hsum_float_4(acc_m_lo);                                                      \
        } else {                                                                                                         \
            res[0] = hsum_float_8(acc[0]) + hsum_float_4(_mm256_castps256_ps128(acc_m01));                               \
            res[1] = hsum_float_8(acc[1]) + hsum_float_4(_mm256_extractf128_ps(acc_m01, 1));                             \
            if constexpr (NT == 3) {                                                                                     \
                res[2] = hsum_float_8(acc[2]) + hsum_float_4(acc_m_lo);                                                  \
            } else if constexpr (NT == 4) {                                                                              \
                res[2] = hsum_float_8(acc[2]) + hsum_float_4(_mm256_castps256_ps128(acc_m23));                           \
                res[3] = hsum_float_8(acc[3]) + hsum_float_4(_mm256_extractf128_ps(acc_m23, 1));                         \
            }                                                                                                            \
        }                                                                                                                \
    }                                                                                                                    \
                                                                                                                         \
    /* ---- Q5_K (13) x Q8_K (ggml_vec_dot_q5_K_q8_K, __AVX2__), register-resident NT <= 4 (<=15 YMMs, zero spills) */   \
    template <int NT, int A, int J>                                                                                      \
    FN_ATTR inline void q5k_accum_pair(const uint8_t* q5, const __m256i hbits, const __m256i scales, const __m256i m4,   \
                                       int i, const block_q8_K* const* ybase, __m256i sumi[NT][A]) {                     \
        {                                                                                                                \
            const __m256i q5l = _mm256_add_epi8(                                                                         \
                _mm256_and_si256(_mm256_loadu_si256((const __m256i*) (q5 + 32 * J)), m4),                                \
                q5k_hi_plane_c<2 * J + 0>(hbits));                                                                       \
            const __m256i scl = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * J + 0));                            \
            for (int t = 0; t < NT; ++t) {                                                                               \
                const __m256i q8l = _mm256_loadu_si256((const __m256i*) (ybase[t][i].qs + 64 * J));                       \
                sumi[t][0] = madd_add(sumi[t][0], scl, _mm256_maddubs_epi16(q5l, q8l));                                  \
            }                                                                                                            \
        }                                                                                                                \
        {                                                                                                                \
            const __m256i q5h = _mm256_add_epi8(                                                                         \
                _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256((const __m256i*) (q5 + 32 * J)), 4), m4),          \
                q5k_hi_plane_c<2 * J + 1>(hbits));                                                                       \
            const __m256i sch = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * J + 1));                            \
            for (int t = 0; t < NT; ++t) {                                                                               \
                const __m256i q8h = _mm256_loadu_si256((const __m256i*) (ybase[t][i].qs + 64 * J + 32));                  \
                sumi[t][A - 1] = madd_add(sumi[t][A - 1], sch, _mm256_maddubs_epi16(q5h, q8h));                          \
            }                                                                                                            \
        }                                                                                                                \
    }                                                                                                                    \
    template <int NT> FN_ATTR inline void q5k_dot(const block_q5_K* x, int nb, const void* const* act, float* res) {     \
        static_assert(NT >= 1 && NT <= 4, "q5k_dot NT must be in 1..4");                                                 \
        static_assert(QK_K == 256, "q5k_dot expects QK_K == 256");                                                       \
        const __m256i m4 = _mm256_set1_epi8(0xF);                                                                        \
        const block_q8_K* ybase[NT];                                                                                     \
        __m256 acc[NT];                                                                                                  \
        /* All NT scalar summs packed into 1 XMM register (saves 3 regs at NT=4; exact int32 hsum, no phaddd/pextrd). */ \
        __m128 summs_v = _mm_setzero_ps();                                                                               \
        for (int t = 0; t < NT; ++t) {                                                                                   \
            ybase[t] = (const block_q8_K*) act[t];                                                                       \
            acc[t] = _mm256_setzero_ps();                                                                                \
        }                                                                                                                \
        for (int i = 0; i < nb; ++i) {                                                                                   \
            if (i + 2 < nb) {                                                                                            \
                const char* pf = (const char*) &x[i + 2];                                                                \
                prefetch_t0(pf);                                                                                         \
                prefetch_t0(pf + 64);                                                                                    \
                prefetch_t0(pf + 128);                                                                                   \
            }                                                                                                            \
            const float xdmin = half_at(&x[i], 1);                                                                       \
            __m128i mins;                                                                                                \
            __m256i scales;                                                                                              \
            unpack_q45k_scales_mins(x[i].scales, mins, scales);                                                          \
            /* Accumulate summs_v BEFORE the j loop so `mins` and `xdmin` are dead during the inner loop. */             \
            if constexpr (NT == 1) {                                                                                     \
                const __m128i prod = q45k_min_prod(mins, ybase[0][i].bsums);                                             \
                const __m128i s2 = _mm_add_epi32(prod, _mm_unpackhi_epi64(prod, prod));                                  \
                const __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(1, 1, 1, 1)));                    \
                summs_v = _mm_fmadd_ss(_mm_set_ss(-ybase[0][i].d * xdmin), _mm_cvtepi32_ps(s1), summs_v);                \
            } else {                                                                                                     \
                const __m128i p0 = q45k_min_prod(mins, ybase[0][i].bsums);                                               \
                const __m128i p1 = q45k_min_prod(mins, ybase[1][i].bsums);                                               \
                __m128i p2 = _mm_setzero_si128(), p3 = _mm_setzero_si128();                                              \
                float d2 = 0.0f, d3 = 0.0f;                                                                              \
                if constexpr (NT > 2) {                                                                                  \
                    p2 = q45k_min_prod(mins, ybase[2][i].bsums);                                                         \
                    d2 = -ybase[2][i].d * xdmin;                                                                         \
                }                                                                                                        \
                if constexpr (NT > 3) {                                                                                  \
                    p3 = q45k_min_prod(mins, ybase[3][i].bsums);                                                         \
                    d3 = -ybase[3][i].d * xdmin;                                                                         \
                }                                                                                                        \
                const __m128i s01 = _mm_add_epi32(_mm_unpacklo_epi32(p0, p1), _mm_unpackhi_epi32(p0, p1));               \
                const __m128i s23 = _mm_add_epi32(_mm_unpacklo_epi32(p2, p3), _mm_unpackhi_epi32(p2, p3));               \
                const __m128i hsum4 = _mm_add_epi32(_mm_unpacklo_epi64(s01, s23), _mm_unpackhi_epi64(s01, s23));         \
                const __m128 dm4 = _mm_set_ps(d3, d2, -ybase[1][i].d * xdmin, -ybase[0][i].d * xdmin);                   \
                summs_v = _mm_fmadd_ps(dm4, _mm_cvtepi32_ps(hsum4), summs_v);                                            \
            }                                                                                                            \
            const __m256i hbits = _mm256_loadu_si256((const __m256i*) x[i].qh);                                          \
            constexpr int A = (NT == 1) ? 2 : 1;                                                                         \
            __m256i sumi[NT][A];                                                                                         \
            for (int t = 0; t < NT; ++t)                                                                                 \
                for (int a = 0; a < A; ++a) sumi[t][a] = _mm256_setzero_si256();                                         \
            const uint8_t* q5 = x[i].qs;                                                                                 \
            /* Inner unrolled pairs at NT=4: acc(4)+summs_v(1)+sumi(4)+scales(1)+m4(1)+hbits(1)+q5(1)+sc(1)+p16(1)=15. */\
            q5k_accum_pair<NT, A, 0>(q5, hbits, scales, m4, i, ybase, sumi);                                             \
            q5k_accum_pair<NT, A, 1>(q5, hbits, scales, m4, i, ybase, sumi);                                             \
            q5k_accum_pair<NT, A, 2>(q5, hbits, scales, m4, i, ybase, sumi);                                             \
            q5k_accum_pair<NT, A, 3>(q5, hbits, scales, m4, i, ybase, sumi);                                             \
            const float xd = half_at(&x[i], 0);                                                                          \
            for (int t = 0; t < NT; ++t) {                                                                               \
                const __m256i st = (A == 2) ? _mm256_add_epi32(sumi[t][0], sumi[t][A - 1]) : sumi[t][0];                 \
                const float d = ybase[t][i].d * xd;                                                                      \
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(st), acc[t]);                             \
            }                                                                                                            \
        }                                                                                                                \
        if constexpr (NT == 1) {                                                                                         \
            res[0] = hsum_float_8(acc[0]) + _mm_cvtss_f32(summs_v);                                                      \
        } else {                                                                                                         \
            alignas(16) float summs_out[4];                                                                              \
            _mm_store_ps(summs_out, summs_v);                                                                            \
            for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]) + summs_out[t];                                   \
        }                                                                                                                \
    }                                                                                                                    \
                                                                                                                         \
    /* ---- Q6_K (14) x Q8_K (ggml_vec_dot_q6_K_q8_K, __AVX2__), register-resident NT <= 4 (<=15 YMMs, zero spills) */   \
    template <int NT, int A>                                                                                             \
    FN_ATTR inline void q6k_accum_sub(const __m256i q6, const __m128i scales, int idx, int off, int i,                   \
                                      const block_q8_K* const* ybase, __m256i sumi[NT][A]) {                             \
        const __m256i sc = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6(idx)));                    \
        const int ai = (A == 2) ? (idx & 1) : 0;                                                                         \
        for (int t = 0; t < NT; ++t) {                                                                                   \
            const __m256i q8 = _mm256_loadu_si256((const __m256i*) (ybase[t][i].qs + off));                              \
            sumi[t][ai] = madd_add(sumi[t][ai], sc, _mm256_maddubs_epi16(q6, q8));                                       \
        }                                                                                                                \
    }                                                                                                                    \
    template <int NT> FN_ATTR inline void q6k_dot(const block_q6_K* x, int nb, const void* const* act, float* res) {     \
        static_assert(NT >= 1 && NT <= 4, "q6k_dot NT must be in 1..4");                                                 \
        /* Two masks (m15, m48) replace five (m3, m12, m15, m48, mc0): shift-then-mask with 0x30 is bit-identical. */    \
        const __m256i m15 = _mm256_set1_epi8(15);                                                                        \
        const __m256i m48 = _mm256_set1_epi8(48);                                                                        \
        const block_q8_K* ybase[NT];                                                                                     \
        __m256 acc[NT];                                                                                                  \
        for (int t = 0; t < NT; ++t) {                                                                                   \
            ybase[t] = (const block_q8_K*) act[t];                                                                       \
            acc[t] = _mm256_setzero_ps();                                                                                \
        }                                                                                                                \
        for (int i = 0; i < nb; ++i) {                                                                                   \
            if (i + 2 < nb) {                                                                                            \
                const char* pf = (const char*) &x[i + 2];                                                                \
                prefetch_t0(pf);                                                                                         \
                prefetch_t0(pf + 64);                                                                                    \
                prefetch_t0(pf + 128);                                                                                   \
                prefetch_t0(pf + 192);                                                                                   \
            }                                                                                                            \
            const __m128i scales = _mm_loadu_si128((const __m128i*) x[i].scales);                                        \
            constexpr int A = (NT == 1) ? 2 : 1;                                                                         \
            __m256i sumi[NT][A];                                                                                         \
            for (int t = 0; t < NT; ++t)                                                                                 \
                for (int a = 0; a < A; ++a) sumi[t][a] = _mm256_setzero_si256();                                         \
            /* Inner j loop at NT=4: acc(4)+sumi(4)+scales(1)+m15(1)+m48(1)+q4bitsH(1)+q6(1)+sc(1)+p16(1) = 15 YMMs. */  \
            for (int j = 0; j < QK_K / 128; ++j) {                                                                       \
                const int k = 4 * j;                                                                                     \
                const uint8_t* ql = x[i].ql + 64 * j;                                                                    \
                const __m256i q4bitsH = _mm256_loadu_si256((const __m256i*) (x[i].qh + 32 * j));                         \
                q6k_accum_sub<NT, A>(                                                                                    \
                    _mm256_or_si256(_mm256_and_si256(_mm256_loadu_si256((const __m256i*) ql), m15),                      \
                                    _mm256_and_si256(_mm256_slli_epi16(q4bitsH, 4), m48)),                               \
                    scales, k + 0, 128 * j + 0, i, ybase, sumi);                                                         \
                q6k_accum_sub<NT, A>(                                                                                    \
                    _mm256_or_si256(_mm256_and_si256(_mm256_loadu_si256((const __m256i*) (ql + 32)), m15),               \
                                    _mm256_and_si256(_mm256_slli_epi16(q4bitsH, 2), m48)),                               \
                    scales, k + 1, 128 * j + 32, i, ybase, sumi);                                                        \
                q6k_accum_sub<NT, A>(                                                                                    \
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256((const __m256i*) ql), 4), m15),\
                                    _mm256_and_si256(q4bitsH, m48)),                                                     \
                    scales, k + 2, 128 * j + 64, i, ybase, sumi);                                                        \
                q6k_accum_sub<NT, A>(                                                                                    \
                    _mm256_or_si256(                                                                                     \
                        _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256((const __m256i*) (ql + 32)), 4), m15),     \
                        _mm256_and_si256(_mm256_srli_epi16(q4bitsH, 2), m48)),                                           \
                    scales, k + 3, 128 * j + 96, i, ybase, sumi);                                                        \
            }                                                                                                            \
            const float xd = h2f(x[i].d);                                                                                \
            const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);                                                      \
            for (int t = 0; t < NT; ++t) {                                                                               \
                const __m256i st = (A == 2) ? _mm256_add_epi32(sumi[t][0], sumi[t][A - 1]) : sumi[t][0];                 \
                const block_q8_K* y = &ybase[t][i];                                                                      \
                const float d = y->d * xd;                                                                               \
                const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);                                    \
                const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);                     \
                const __m256i s = _mm256_sub_epi32(st, q8sclsub);                                                        \
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(s), acc[t]);                              \
            }                                                                                                            \
        }                                                                                                                \
        for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);                                                      \
    }                                                                                                                    \
                                                                                                                         \
    /* ---- Q4_0 (2) x Q8_0 (ggml_vec_dot_q4_0_q8_0, __AVX2__), register-resident NT <= 8 */                             \
    template <int NT> FN_ATTR inline void q4_0_dot(const block_q4_0* x, int nb, const void* const* act, float* res) {    \
        const __m256i off8 = _mm256_set1_epi8(8);                                                                        \
        __m256 acc[NT];                                                                                                  \
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();                                                       \
        for (int ib = 0; ib < nb; ++ib) {                                                                                \
            if (ib + 8 < nb) prefetch_t0(&x[ib + 8]);                                                                    \
            const float xd = h2f(x[ib].d);                                                                               \
            const __m256i qx = _mm256_sub_epi8(bytes_from_nibbles_32(x[ib].qs), off8);                                   \
            const __m256i ax = _mm256_sign_epi8(qx, qx);                                                                 \
            for (int t = 0; t < NT; ++t) {                                                                               \
                const block_q8_0* y = (const block_q8_0*) act[t] + ib;                                                   \
                const __m256 d = _mm256_set1_ps(xd * h2f(y->d));                                                         \
                const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);                                           \
                const __m256i sy = _mm256_sign_epi8(qy, qx);                                                             \
                const __m256 q = mul_sum_us8_pairs_float(ax, sy);                                                        \
                acc[t] = _mm256_fmadd_ps(d, q, acc[t]);                                                                  \
            }                                                                                                            \
        }                                                                                                                \
        for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);                                                      \
    }                                                                                                                    \
                                                                                                                         \
    /* ---- Q4_1 (3) x Q8_1 (ggml_vec_dot_q4_1_q8_1, __AVX2__), register-resident NT <= 8 */                             \
    template <int NT> FN_ATTR inline void q4_1_dot(const block_q4_1* x, int nb, const void* const* act, float* res) {    \
        __m256 acc[NT];                                                                                                  \
        float summs[NT];                                                                                                 \
        for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); summs[t] = 0.0f; }                                  \
        for (int ib = 0; ib < nb; ++ib) {                                                                                \
            if (ib + 8 < nb) prefetch_t0(&x[ib + 8]);                                                                    \
            const __m256 dx = _mm256_set1_ps(half_at(&x[ib], 0));                                                        \
            const float xm = half_at(&x[ib], 1);                                                                         \
            const __m256i qx = bytes_from_nibbles_32(x[ib].qs);                                                          \
            for (int t = 0; t < NT; ++t) {                                                                               \
                const block_q8_1* y = (const block_q8_1*) act[t] + ib;                                                   \
                summs[t] += xm * half_at(y, 1);                                                                          \
                const __m256 dy = _mm256_set1_ps(half_at(y, 0));                                                         \
                const __m256 d0d1 = _mm256_mul_ps(dx, dy);                                                               \
                const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);                                           \
                const __m256 xy = mul_sum_us8_pairs_float(qx, qy);                                                       \
                acc[t] = _mm256_fmadd_ps(d0d1, xy, acc[t]);                                                              \
            }                                                                                                            \
        }                                                                                                                \
        for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]) + summs[t];                                           \
    }                                                                                                                    \
                                                                                                                         \
    /* ---- Q5_0 (6) x Q8_0 (ggml_vec_dot_q5_0_q8_0, __AVX2__), register-resident NT <= 8 */                             \
    template <int NT> FN_ATTR inline void q5_0_dot(const block_q5_0* x, int nb, const void* const* act, float* res) {    \
        const __m256i m_f0 = _mm256_set1_epi8((char) 0xF0);                                                              \
        __m256 acc[NT];                                                                                                  \
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();                                                       \
        for (int ib = 0; ib < nb; ++ib) {                                                                                \
            if (ib + 6 < nb) prefetch_t0(&x[ib + 6]);                                                                    \
            const float xd = h2f(x[ib].d);                                                                               \
            __m256i qx = bytes_from_nibbles_32(x[ib].qs);                                                                \
            __m256i bxhi = _mm256_andnot_si256(bytes_from_bits_32(x[ib].qh), m_f0);                                      \
            qx = _mm256_or_si256(qx, bxhi);                                                                              \
            const __m256i ax = _mm256_sign_epi8(qx, qx);                                                                 \
            for (int t = 0; t < NT; ++t) {                                                                               \
                const block_q8_0* y = (const block_q8_0*) act[t] + ib;                                                   \
                const __m256 d = _mm256_set1_ps(xd * h2f(y->d));                                                         \
                const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);                                           \
                const __m256i sy = _mm256_sign_epi8(qy, qx);                                                             \
                const __m256 q = mul_sum_us8_pairs_float(ax, sy);                                                        \
                acc[t] = _mm256_fmadd_ps(d, q, acc[t]);                                                                  \
            }                                                                                                            \
        }                                                                                                                \
        for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);                                                      \
    }                                                                                                                    \
                                                                                                                         \
    /* ---- Q5_1 (7) x Q8_1 (ggml_vec_dot_q5_1_q8_1, __AVX2__), register-resident NT <= 8 */                             \
    template <int NT> FN_ATTR inline void q5_1_dot(const block_q5_1* x, int nb, const void* const* act, float* res) {    \
        const __m256i m_10 = _mm256_set1_epi8(0x10);                                                                     \
        __m256 acc[NT];                                                                                                  \
        float summs[NT];                                                                                                 \
        for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); summs[t] = 0.0f; }                                  \
        for (int ib = 0; ib < nb; ++ib) {                                                                                \
            if (ib + 6 < nb) prefetch_t0(&x[ib + 6]);                                                                    \
            const __m256 dx = _mm256_set1_ps(half_at(&x[ib], 0));                                                        \
            const float xm = half_at(&x[ib], 1);                                                                         \
            __m256i qx = bytes_from_nibbles_32(x[ib].qs);                                                                \
            __m256i bxhi = _mm256_and_si256(bytes_from_bits_32(x[ib].qh), m_10);                                         \
            qx = _mm256_or_si256(qx, bxhi);                                                                              \
            for (int t = 0; t < NT; ++t) {                                                                               \
                const block_q8_1* y = (const block_q8_1*) act[t] + ib;                                                   \
                summs[t] += xm * half_at(y, 1);                                                                          \
                const __m256 dy = _mm256_set1_ps(half_at(y, 0));                                                         \
                const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);                                           \
                const __m256 q = mul_sum_us8_pairs_float(qx, qy);                                                        \
                acc[t] = _mm256_fmadd_ps(q, _mm256_mul_ps(dx, dy), acc[t]);                                              \
            }                                                                                                            \
        }                                                                                                                \
        for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]) + summs[t];                                           \
    }                                                                                                                    \
                                                                                                                         \
    /* ---- Q8_0 (8) x Q8_0 (ggml_vec_dot_q8_0_q8_0, __AVX2__), register-resident NT <= 8 */                             \
    template <int NT> FN_ATTR inline void q8_0_dot(const block_q8_0* x, int nb, const void* const* act, float* res) {    \
        __m256 acc[NT];                                                                                                  \
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();                                                       \
        for (int ib = 0; ib < nb; ++ib) {                                                                                \
            if (ib + 4 < nb) prefetch_t0(&x[ib + 4]);                                                                    \
            const float xd = h2f(x[ib].d);                                                                               \
            const __m256i qx = _mm256_loadu_si256((const __m256i*) x[ib].qs);                                            \
            const __m256i ax = _mm256_sign_epi8(qx, qx);                                                                 \
            for (int t = 0; t < NT; ++t) {                                                                               \
                const block_q8_0* y = (const block_q8_0*) act[t] + ib;                                                   \
                const __m256 d = _mm256_set1_ps(xd * h2f(y->d));                                                         \
                const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);                                           \
                const __m256i sy = _mm256_sign_epi8(qy, qx);                                                             \
                const __m256 q = mul_sum_us8_pairs_float(ax, sy);                                                        \
                acc[t] = _mm256_fmadd_ps(d, q, acc[t]);                                                                  \
            }                                                                                                            \
        }                                                                                                                \
        for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);                                                      \
    }                                                                                                                    \
                                                                                                                         \
    template <int NT>                                                                                                    \
    FN_ATTR void dot_kquant_nt(int type, const uint8_t* row, int n, const void* const* act, float* res) {                \
        switch (type) {                                                                                                  \
            case 10: q2k_dot<NT>((const block_q2_K*) row, n / QK_K, act, res); break;                                    \
            case 11: q3k_dot<NT>((const block_q3_K*) row, n / QK_K, act, res); break;                                    \
            case 12: q4k_dot<NT>((const block_q4_K*) row, n / QK_K, act, res); break;                                    \
            case 13: q5k_dot<NT>((const block_q5_K*) row, n / QK_K, act, res); break;                                    \
            case 14: q6k_dot<NT>((const block_q6_K*) row, n / QK_K, act, res); break;                                    \
            default: break;                                                                                              \
        }                                                                                                                \
    }                                                                                                                    \
                                                                                                                         \
    template <int NT>                                                                                                    \
    FN_ATTR void dot_legacy_nt(int type, const uint8_t* row, int n, const void* const* act, float* res) {                \
        switch (type) {                                                                                                  \
            case 2: q4_0_dot<NT>((const block_q4_0*) row, n / QK4_0, act, res); break;                                   \
            case 3: q4_1_dot<NT>((const block_q4_1*) row, n / QK4_1, act, res); break;                                   \
            case 6: q5_0_dot<NT>((const block_q5_0*) row, n / QK5_0, act, res); break;                                   \
            case 7: q5_1_dot<NT>((const block_q5_1*) row, n / QK5_1, act, res); break;                                   \
            case 8: q8_0_dot<NT>((const block_q8_0*) row, n / QK8_0, act, res); break;                                   \
            default: break;                                                                                              \
        }                                                                                                                \
    }                                                                                                                    \
                                                                                                                         \
    FN_ATTR void dot_row_tile(int type, const uint8_t* row, int n, const void* const* act, int k, float* res) {          \
        if (type >= 10 && type <= 14) {                                                                                  \
            switch (k) {                                                                                                 \
                case 1: dot_kquant_nt<1>(type, row, n, act, res); break;                                                 \
                case 2: dot_kquant_nt<2>(type, row, n, act, res); break;                                                 \
                case 3: dot_kquant_nt<3>(type, row, n, act, res); break;                                                 \
                default: dot_kquant_nt<4>(type, row, n, act, res); break;                                                \
            }                                                                                                            \
            return;                                                                                                      \
        }                                                                                                                \
        switch (k) {                                                                                                     \
            case 1: dot_legacy_nt<1>(type, row, n, act, res); break;                                                     \
            case 2: dot_legacy_nt<2>(type, row, n, act, res); break;                                                     \
            case 3: dot_legacy_nt<3>(type, row, n, act, res); break;                                                     \
            case 4: dot_legacy_nt<4>(type, row, n, act, res); break;                                                     \
            case 5: dot_legacy_nt<5>(type, row, n, act, res); break;                                                     \
            case 6: dot_legacy_nt<6>(type, row, n, act, res); break;                                                     \
            case 7: dot_legacy_nt<7>(type, row, n, act, res); break;                                                     \
            default: dot_legacy_nt<8>(type, row, n, act, res); break;                                                    \
        }                                                                                                                \
    }                                                                                                                    \
                                                                                                                         \
    /* Dedicated hoisted row loops for NT = 1..4: switch (nt) + switch (type) ONCE per expert call instead of on         \
       every row, keep per-row constants and output/act pointers in registers, and prefetch only r + 2. */               \
    template <typename Block, int QK, int NT, void (*DotN)(const Block*, int, const void* const*, float*), int Act = 0>  \
    SLENDER_KQ_NOINLINE FN_ATTR void gu_rows_nt(const uint8_t* blob, size_t gu_row, size_t up_off, int n,                 \
                                               const void* const* act, float* const* ff, int r0, int r1) {               \
        const int nb = n / QK;                                                                                           \
        const void* act_local[NT];                                                                                       \
        float* ff_local[NT];                                                                                             \
        for (int t = 0; t < NT; ++t) {                                                                                   \
            act_local[t] = act[t];                                                                                       \
            ff_local[t] = ff[t];                                                                                         \
        }                                                                                                                \
        if (r0 + 1 < r1) {                                                                                               \
            prefetch_row_lines(blob + (size_t) (r0 + 1) * gu_row, gu_row, 4);                                            \
            prefetch_row_lines(blob + up_off + (size_t) (r0 + 1) * gu_row, gu_row, 4);                                   \
        }                                                                                                                \
        for (int r = r0; r < r1; ++r) {                                                                                  \
            if (r + 2 < r1) prefetch_row_lines(blob + (size_t) (r + 2) * gu_row, gu_row, 6);                             \
            float g[NT] = {}, u[NT] = {};                                                                                \
            DotN((const Block*) (blob + (size_t) r * gu_row), nb, act_local, g);                                         \
            if (r + 2 < r1) prefetch_row_lines(blob + up_off + (size_t) (r + 2) * gu_row, gu_row, 6);                    \
            DotN((const Block*) (blob + up_off + (size_t) r * gu_row), nb, act_local, u);                                \
            if constexpr (Act == 1) {                                                                                    \
                for (int t = 0; t < NT; ++t)                                                                             \
                    ff_local[t][r] = 0.5f * g[t] *                                                                       \
                        (1.0f + std::tanh(0.7978845608028654f * g[t] * (1.0f + 0.044715f * g[t] * g[t]))) * u[t];        \
            } else {                                                                                                     \
                /* native_gu_rows' own SwiGLU expression: 0-ULP bit-exact against the per-token ggml path */             \
                for (int t = 0; t < NT; ++t) ff_local[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];                   \
            }                                                                                                            \
        }                                                                                                                \
    }                                                                                                                    \
                                                                                                                         \
    template <typename Block, int QK, int NT, void (*DotN)(const Block*, int, const void* const*, float*)>               \
    SLENDER_KQ_NOINLINE FN_ATTR void rows_nt(const uint8_t* w, size_t row_bytes, int n, const void* const* act,           \
                                            float* const* out, int r0, int r1) {                                         \
        const int nb = n / QK;                                                                                           \
        const void* act_local[NT];                                                                                       \
        float* out_local[NT];                                                                                            \
        for (int t = 0; t < NT; ++t) {                                                                                   \
            act_local[t] = act[t];                                                                                       \
            out_local[t] = out[t];                                                                                       \
        }                                                                                                                \
        if (r0 + 1 < r1) prefetch_row_lines(w + (size_t) (r0 + 1) * row_bytes, row_bytes, 8);                            \
        for (int r = r0; r < r1; ++r) {                                                                                  \
            if (r + 2 < r1) prefetch_row_lines(w + (size_t) (r + 2) * row_bytes, row_bytes, 8);                          \
            float s[NT] = {};                                                                                            \
            DotN((const Block*) (w + (size_t) r * row_bytes), nb, act_local, s);                                         \
            for (int t = 0; t < NT; ++t) out_local[t][r] = s[t];                                                         \
        }                                                                                                                \
    }                                                                                                                    \
                                                                                                                         \
    template <int NT, int Act = 0>                                                                                       \
    FN_ATTR inline void dispatch_gu_rows_nt(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,          \
                                            const void* const* act, float* const* ff, int r0, int r1) {                  \
        switch (type) {                                                                                                  \
            case 12: gu_rows_nt<block_q4_K, QK_K, NT, q4k_dot<NT>, Act>(blob, gu_row, up_off, n, act, ff, r0, r1); return; \
            case 13: gu_rows_nt<block_q5_K, QK_K, NT, q5k_dot<NT>, Act>(blob, gu_row, up_off, n, act, ff, r0, r1); return; \
            case 14: gu_rows_nt<block_q6_K, QK_K, NT, q6k_dot<NT>, Act>(blob, gu_row, up_off, n, act, ff, r0, r1); return; \
            case 10: gu_rows_nt<block_q2_K, QK_K, NT, q2k_dot<NT>, Act>(blob, gu_row, up_off, n, act, ff, r0, r1); return; \
            case 11: gu_rows_nt<block_q3_K, QK_K, NT, q3k_dot<NT>, Act>(blob, gu_row, up_off, n, act, ff, r0, r1); return; \
            case 2: gu_rows_nt<block_q4_0, QK4_0, NT, q4_0_dot<NT>, Act>(blob, gu_row, up_off, n, act, ff, r0, r1); return; \
            case 3: gu_rows_nt<block_q4_1, QK4_1, NT, q4_1_dot<NT>, Act>(blob, gu_row, up_off, n, act, ff, r0, r1); return; \
            case 6: gu_rows_nt<block_q5_0, QK5_0, NT, q5_0_dot<NT>, Act>(blob, gu_row, up_off, n, act, ff, r0, r1); return; \
            case 7: gu_rows_nt<block_q5_1, QK5_1, NT, q5_1_dot<NT>, Act>(blob, gu_row, up_off, n, act, ff, r0, r1); return; \
            case 8: gu_rows_nt<block_q8_0, QK8_0, NT, q8_0_dot<NT>, Act>(blob, gu_row, up_off, n, act, ff, r0, r1); return; \
            default: return;                                                                                             \
        }                                                                                                                \
    }                                                                                                                    \
                                                                                                                         \
    template <int NT>                                                                                                    \
    FN_ATTR inline void dispatch_rows_nt(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act,    \
                                         float* const* out, int r0, int r1) {                                            \
        switch (type) {                                                                                                  \
            case 12: rows_nt<block_q4_K, QK_K, NT, q4k_dot<NT>>(w, row_bytes, n, act, out, r0, r1); return;              \
            case 13: rows_nt<block_q5_K, QK_K, NT, q5k_dot<NT>>(w, row_bytes, n, act, out, r0, r1); return;              \
            case 14: rows_nt<block_q6_K, QK_K, NT, q6k_dot<NT>>(w, row_bytes, n, act, out, r0, r1); return;              \
            case 10: rows_nt<block_q2_K, QK_K, NT, q2k_dot<NT>>(w, row_bytes, n, act, out, r0, r1); return;              \
            case 11: rows_nt<block_q3_K, QK_K, NT, q3k_dot<NT>>(w, row_bytes, n, act, out, r0, r1); return;              \
            case 2: rows_nt<block_q4_0, QK4_0, NT, q4_0_dot<NT>>(w, row_bytes, n, act, out, r0, r1); return;             \
            case 3: rows_nt<block_q4_1, QK4_1, NT, q4_1_dot<NT>>(w, row_bytes, n, act, out, r0, r1); return;             \
            case 6: rows_nt<block_q5_0, QK5_0, NT, q5_0_dot<NT>>(w, row_bytes, n, act, out, r0, r1); return;             \
            case 7: rows_nt<block_q5_1, QK5_1, NT, q5_1_dot<NT>>(w, row_bytes, n, act, out, r0, r1); return;             \
            case 8: rows_nt<block_q8_0, QK8_0, NT, q8_0_dot<NT>>(w, row_bytes, n, act, out, r0, r1); return;             \
            default: return;                                                                                             \
        }                                                                                                                \
    }                                                                                                                    \
                                                                                                                         \
    template <int Act>                                                                                                   \
    SLENDER_KQ_NOINLINE FN_ATTR void gu_rows_act(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,      \
                                                const void* const* act, int nt, float* const* ff, int r0, int r1) {      \
        if (nt <= 0 || r0 >= r1) return;                                                                                 \
        switch (nt) {                                                                                                    \
            case 1: dispatch_gu_rows_nt<1, Act>(type, blob, gu_row, up_off, n, act, ff, r0, r1); return;                 \
            case 2: dispatch_gu_rows_nt<2, Act>(type, blob, gu_row, up_off, n, act, ff, r0, r1); return;                 \
            case 3: dispatch_gu_rows_nt<3, Act>(type, blob, gu_row, up_off, n, act, ff, r0, r1); return;                 \
            case 4: dispatch_gu_rows_nt<4, Act>(type, blob, gu_row, up_off, n, act, ff, r0, r1); return;                 \
            default: break;                                                                                              \
        }                                                                                                                \
        const int tile = tile_size_for(type);                                                                            \
        /* Rows outer, token-chunks inner: each expert row stays hot in L1D across all token tiles. */                   \
        if (r0 + 1 < r1) {                                                                                               \
            prefetch_row_lines(blob + (size_t) (r0 + 1) * gu_row, gu_row, 4);                                            \
            prefetch_row_lines(blob + up_off + (size_t) (r0 + 1) * gu_row, gu_row, 4);                                   \
        }                                                                                                                \
        for (int r = r0; r < r1; ++r) {                                                                                  \
            for (int t0 = 0; t0 < nt; t0 += tile) {                                                                      \
                const int k = nt - t0 < tile ? nt - t0 : tile;                                                           \
                float g[8], u[8];                                                                                        \
                if (t0 == 0 && r + 2 < r1) prefetch_row_lines(blob + (size_t) (r + 2) * gu_row, gu_row, 6);              \
                dot_row_tile(type, blob + (size_t) r * gu_row, n, act + t0, k, g);                                       \
                if (t0 == 0 && r + 2 < r1) prefetch_row_lines(blob + up_off + (size_t) (r + 2) * gu_row, gu_row, 6);     \
                dot_row_tile(type, blob + up_off + (size_t) r * gu_row, n, act + t0, k, u);                              \
                if constexpr (Act == 1) {                                                                                \
                    for (int t = 0; t < k; ++t)                                                                          \
                        ff[t0 + t][r] = 0.5f * g[t] *                                                                    \
                            (1.0f + std::tanh(0.7978845608028654f * g[t] * (1.0f + 0.044715f * g[t] * g[t]))) * u[t];    \
                } else {                                                                                                 \
                    /* native_gu_rows' own SwiGLU expression: the same bits as the per-token ggml path */                \
                    for (int t = 0; t < k; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];                 \
                }                                                                                                        \
            }                                                                                                            \
        }                                                                                                                \
    }                                                                                                                    \
                                                                                                                         \
    SLENDER_KQ_NOINLINE FN_ATTR void gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,          \
                                            const void* const* act, int nt, float* const* ff, int r0, int r1) {          \
        gu_rows_act<0>(type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);                                              \
    }                                                                                                                    \
                                                                                                                         \
    SLENDER_KQ_NOINLINE FN_ATTR void gu_rows_geglu(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,    \
                                                  const void* const* act, int nt, float* const* ff, int r0, int r1) {    \
        gu_rows_act<1>(type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);                                              \
    }                                                                                                                    \
                                                                                                                         \
    SLENDER_KQ_NOINLINE FN_ATTR void rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act,    \
                                         int nt, float* const* out, int r0, int r1) {                                    \
        if (nt <= 0 || r0 >= r1) return;                                                                                 \
        switch (nt) {                                                                                                    \
            case 1: dispatch_rows_nt<1>(type, w, row_bytes, n, act, out, r0, r1); return;                                \
            case 2: dispatch_rows_nt<2>(type, w, row_bytes, n, act, out, r0, r1); return;                                \
            case 3: dispatch_rows_nt<3>(type, w, row_bytes, n, act, out, r0, r1); return;                                \
            case 4: dispatch_rows_nt<4>(type, w, row_bytes, n, act, out, r0, r1); return;                                \
            default: break;                                                                                              \
        }                                                                                                                \
        const int tile = tile_size_for(type);                                                                            \
        if (r0 + 1 < r1) prefetch_row_lines(w + (size_t) (r0 + 1) * row_bytes, row_bytes, 8);                            \
        for (int r = r0; r < r1; ++r) {                                                                                  \
            if (r + 2 < r1) prefetch_row_lines(w + (size_t) (r + 2) * row_bytes, row_bytes, 8);                          \
            for (int t0 = 0; t0 < nt; t0 += tile) {                                                                      \
                const int k = nt - t0 < tile ? nt - t0 : tile;                                                           \
                float s[8];                                                                                              \
                dot_row_tile(type, w + (size_t) r * row_bytes, n, act + t0, k, s);                                       \
                for (int t = 0; t < k; ++t) out[t0 + t][r] = s[t];                                                       \
            }                                                                                                            \
        }                                                                                                                \
    }

namespace plain {
inline __m256i madd_add(const __m256i acc, const __m256i sc, const __m256i p16) {
    return _mm256_add_epi32(acc, _mm256_madd_epi16(sc, p16));
}
inline __m256 mul_sum_us8_pairs_float(const __m256i ax, const __m256i sy) {
    return sum_i16_pairs_float(_mm256_maddubs_epi16(ax, sy));
}
SLENDER_KQ_DEFINE_KERNELS(SLENDER_KQ_PLAIN_FN)
}  // namespace plain

#if SLENDER_AVXVNNI
namespace vnni {
// acc + madd(sc, p16): VEX vpdpwssd is bit-identical to vpmaddwd + vpaddd.
SLENDER_KQ_VNNI_FN inline __m256i madd_add(const __m256i acc, const __m256i sc, const __m256i p16) {
    return _mm256_dpwssd_avx_epi32(acc, sc, p16);
}
// Exact for ax in [0, 128] (Q8_0/Q5_0/Q4_0 abs; Q5_1/Q4_1 unsigned) and sy in [-128, 127]:
// pair sums stay in [-32768, 32512], so maddubs_epi16 never saturates and VEX vpdpbusd is bit-identical.
SLENDER_KQ_VNNI_FN inline __m256 mul_sum_us8_pairs_float(const __m256i ax, const __m256i sy) {
    return _mm256_cvtepi32_ps(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ax, sy));
}
SLENDER_KQ_DEFINE_KERNELS(SLENDER_KQ_VNNI_FN)
}  // namespace vnni
#endif

#undef SLENDER_KQ_DEFINE_KERNELS

inline bool vnni_on() { return SLENDER_AVXVNNI && cpu_avxvnni_ok(); }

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
#if SLENDER_AVXVNNI
    if (vnni_on()) {
        vnni::gu_rows(type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
        return;
    }
#endif
    plain::gu_rows(type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
}

void kq256_gu_rows_geglu(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                         int nt, float* const* ff, int r0, int r1) {
#if SLENDER_AVXVNNI
    if (vnni_on()) {
        vnni::gu_rows_geglu(type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
        return;
    }
#endif
    plain::gu_rows_geglu(type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
}

void kq256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
#if SLENDER_AVXVNNI
    if (vnni_on()) {
        vnni::rows(type, w, row_bytes, n, act, nt, out, r0, r1);
        return;
    }
#endif
    plain::rows(type, w, row_bytes, n, act, nt, out, r0, r1);
}

}  // namespace slender::kernels::cpu
