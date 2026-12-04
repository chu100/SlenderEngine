// src/kernels/cpu/kq_avx512.cpp - 512-bit AVX-512F/BW/VL/VNNI multi-token K-quant & Q8_0 expert rows
// (Q4_K=12, Q5_K=13, Q6_K=14 against Q8_K activations; Q8_0=8 against Q8_0 activations),
// 0-ULP BIT-EXACT against kq_avx2.cpp and ggml-cpu's AVX2 vec_dot for every token and group size.
//
// Each 64-weight step is unpacked once into a 512-bit ZMM register and accumulated across up to 8 tokens at a time
// (tiling cleanly across nt = 1..MAXT+ with rows outer and 8-token tiles inner so every row stays hot in L1 and
// register pressure stays within 32 ZMM registers with zero spills).
// Before cvtepi32_ps, each 16-lane int32 accumulator folds 512->256 (low 8 + high 8 lanes), reproducing ggml AVX2's
// exact 8 int32 lanes, exact float FMA sequence, and exact hsum_float_8 reduction -> 0-ULP bit-exact.
//
// ISA guard (#795, #2324):
//   - No kq512_supported() here (lives in native_expert.cpp, baseline ISA).
//   - No runtime static initializers (constexpr tables only -> zero _GLOBAL__sub_I_*).
//   - No STL template containers -> zero weak/COMDAT symbols.
#include "strata/kernels/cpu/kq_avx512.hpp"
#include "strata/kernels/cpu/kq_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <cmath>
#include <cstring>

#if (defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)) || \
    (defined(_MSC_VER) && defined(__AVX512F__))
#define STRATA_KQ512_IMPL 1
#include <immintrin.h>
#else
#define STRATA_KQ512_IMPL 0
#endif

namespace strata::kernels::cpu {

#if STRATA_KQ512_IMPL
namespace {

inline float h2f(ggml_half h) {
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) u)));
}

inline float half_at(const void* block, int i) {
    ggml_half h;
    std::memcpy(&h, (const uint8_t*) block + 2 * i, 2);
    return h2f(h);
}

inline void prefetch_t0(const void* p) { _mm_prefetch((const char*) p, _MM_HINT_T0); }

inline void prefetch_row_head(const uint8_t* p, size_t bytes) {
    const size_t n = bytes < 256 ? bytes : 256;
    for (size_t off = 0; off < n; off += 64) _mm_prefetch((const char*) (p + off), _MM_HINT_T0);
}

// Fold 16 int32 lanes (low 8 = even 32-weight half, high 8 = odd 32-weight half) into ggml AVX2's 8 int32 lanes.
inline __m256i fold256(__m512i a) {
    return _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1));
}

// Verbatim ggml AVX2 horizontal sum of 8 floats.
inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

// Constexpr vpermw index tables (zero static constructors, #2324).
struct Kq512Tables {
    // Q4_K / Q5_K: chunk j in 0..3 -> int16 lanes 0..15 = scale[2*j], lanes 16..31 = scale[2*j + 1].
    alignas(64) int16_t q4_sc_idx[4][32];
    // Q5_K: chunk j in 0..3 -> byte mask (1 << (2*j)) in low 32 bytes, (1 << (2*j + 1)) in high 32 bytes.
    alignas(64) uint8_t q5_hb_mask[4][64];
    // Q6_K: step s in 0..3 -> 8 copies each of scales[4*s + 0..3] across the 32 int16 lanes.
    alignas(64) int16_t q6_sc_idx[4][32];
    // Q6_K high-bit masks and 16-bit lane shift counts for step A ([k+0, k+1]) and step B ([k+2, k+3]).
    alignas(64) uint8_t q6_hm_a[64];
    alignas(64) uint8_t q6_hm_b[64];
    alignas(64) uint16_t q6_sh_a[32];
    alignas(64) uint16_t q6_sh_b[32];

    constexpr Kq512Tables()
        : q4_sc_idx{}, q5_hb_mask{}, q6_sc_idx{}, q6_hm_a{}, q6_hm_b{}, q6_sh_a{}, q6_sh_b{} {
        for (int j = 0; j < 4; ++j) {
            for (int l = 0; l < 16; ++l) {
                q4_sc_idx[j][l] = (int16_t) (2 * j);
                q4_sc_idx[j][16 + l] = (int16_t) (2 * j + 1);
            }
            for (int l = 0; l < 32; ++l) {
                q5_hb_mask[j][l] = (uint8_t) (1u << (2 * j));
                q5_hb_mask[j][32 + l] = (uint8_t) (1u << (2 * j + 1));
            }
            for (int q = 0; q < 4; ++q) {
                for (int l = 0; l < 8; ++l) {
                    q6_sc_idx[j][8 * q + l] = (int16_t) (4 * j + q);
                }
            }
        }
        for (int l = 0; l < 32; ++l) {
            q6_hm_a[l] = 0x03u;
            q6_hm_a[32 + l] = 0x0Cu;
            q6_hm_b[l] = 0x30u;
            q6_hm_b[32 + l] = 0xC0u;
        }
        for (int l = 0; l < 16; ++l) {
            q6_sh_a[l] = 4u;
            q6_sh_a[16 + l] = 2u;
            q6_sh_b[l] = 0u;
            q6_sh_b[16 + l] = 2u;
        }
    }
};

constexpr Kq512Tables kTab{};

// ---- Q4_K (12) x Q8_K: 64 nibbles/step in ZMM, fold 512->256 before cvtepi32_ps (0-ULP bit-exact)
template <int NT>
void q4k_dot(const block_q4_K* x, int nb, const void* const* act, float* res) {
    static constexpr uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m512i zero512 = _mm512_setzero_si512();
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
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(
            _mm_set_epi32((int) utmp[3], (int) utmp[2], (int) utmp[1], (int) utmp[0]));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m512i sc_base = _mm512_castsi128_si512(_mm256_castsi256_si128(mins_and_scales));

        __m512i sumi512[NT];
        for (int t = 0; t < NT; ++t) sumi512[t] = zero512;

        const uint8_t* q4 = x[i].qs;
        for (int j = 0; j < QK_K / 64; ++j) {
            const __m256i q4bits = _mm256_loadu_si256((const __m256i*) (q4 + 32 * j));
            const __m256i q4l = _mm256_and_si256(q4bits, m4);
            const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
            const __m512i q4_512 = _mm512_inserti64x4(_mm512_castsi256_si512(q4l), q4h, 1);
            const __m512i sc_512 = _mm512_permutexvar_epi16(
                _mm512_load_si512((const void*) kTab.q4_sc_idx[j]), sc_base);
            for (int t = 0; t < NT; ++t) {
                const __m512i q8 = _mm512_loadu_si512((const void*) (ybase[t][i].qs + 64 * j));
                const __m512i p16 = _mm512_maddubs_epi16(q4_512, q8);
                sumi512[t] = _mm512_dpwssd_epi32(sumi512[t], p16, sc_512);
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
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(fold256(sumi512[t])), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        __m128 m = acc_m[t];
        m = _mm_add_ps(m, _mm_movehl_ps(m, m));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        res[t] = hsum_float_8(acc[t]) + _mm_cvtss_f32(m);
    }
}

// ---- Q5_K (13) x Q8_K: 64 weights/step in ZMM with 5th bit via vptestmb + mask_add(+16), fold 512->256 (0-ULP)
template <int NT>
void q5k_dot(const block_q5_K* x, int nb, const void* const* act, float* res) {
    static constexpr uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m512i c16 = _mm512_set1_epi8(16);
    const __m512i zero512 = _mm512_setzero_si512();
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
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(
            _mm_set_epi32((int) utmp[3], (int) utmp[2], (int) utmp[1], (int) utmp[0]));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m512i sc_base = _mm512_castsi128_si512(_mm256_castsi256_si128(mins_and_scales));
        const __m512i hbits512 = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*) x[i].qh));

        __m512i sumi512[NT];
        for (int t = 0; t < NT; ++t) sumi512[t] = zero512;

        const uint8_t* q5 = x[i].qs;
        for (int j = 0; j < QK_K / 64; ++j) {
            const __m256i q5bits = _mm256_loadu_si256((const __m256i*) (q5 + 32 * j));
            const __m256i q5l = _mm256_and_si256(q5bits, m4);
            const __m256i q5h = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
            const __m512i q4_512 = _mm512_inserti64x4(_mm512_castsi256_si512(q5l), q5h, 1);
            const __mmask64 m5 = _mm512_test_epi8_mask(
                hbits512, _mm512_load_si512((const void*) kTab.q5_hb_mask[j]));
            const __m512i q5_512 = _mm512_mask_add_epi8(q4_512, m5, q4_512, c16);
            const __m512i sc_512 = _mm512_permutexvar_epi16(
                _mm512_load_si512((const void*) kTab.q4_sc_idx[j]), sc_base);
            for (int t = 0; t < NT; ++t) {
                const __m512i q8 = _mm512_loadu_si512((const void*) (ybase[t][i].qs + 64 * j));
                const __m512i p16 = _mm512_maddubs_epi16(q5_512, q8);
                sumi512[t] = _mm512_dpwssd_epi32(sumi512[t], p16, sc_512);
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
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(fold256(sumi512[t])), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]) + summs[t];
}

// ---- Q6_K (14) x Q8_K: 64 weights/step in ZMM, fold 512->256 + bsums subtraction (0-ULP bit-exact)
template <int NT>
void q6k_dot(const block_q6_K* x, int nb, const void* const* act, float* res) {
    const __m512i m15 = _mm512_set1_epi8(0x0F);
    const __m512i hm_a = _mm512_load_si512((const void*) kTab.q6_hm_a);
    const __m512i hm_b = _mm512_load_si512((const void*) kTab.q6_hm_b);
    const __m512i sh_a = _mm512_load_si512((const void*) kTab.q6_sh_a);
    const __m512i sh_b = _mm512_load_si512((const void*) kTab.q6_sh_b);
    const __m512i zero512 = _mm512_setzero_si512();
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
        const __m512i sc_base = _mm512_castsi256_si512(scales_16);

        __m512i sumi512[NT];
        for (int t = 0; t < NT; ++t) sumi512[t] = zero512;

        for (int j = 0; j < QK_K / 128; ++j) {
            const __m512i ql512 = _mm512_loadu_si512((const void*) (x[i].ql + 64 * j));
            const __m512i qh512 = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*) (x[i].qh + 32 * j)));

            // Step A: values 128*j + 0..63 (low nibbles of ql + low 4 bits of qh)
            const __m512i q6_a = _mm512_or_si512(
                _mm512_and_si512(ql512, m15),
                _mm512_sllv_epi16(_mm512_and_si512(qh512, hm_a), sh_a));
            const __m512i sc_a = _mm512_permutexvar_epi16(
                _mm512_load_si512((const void*) kTab.q6_sc_idx[2 * j + 0]), sc_base);
            for (int t = 0; t < NT; ++t) {
                const __m512i q8 = _mm512_loadu_si512((const void*) (ybase[t][i].qs + 128 * j));
                sumi512[t] = _mm512_dpwssd_epi32(sumi512[t], _mm512_maddubs_epi16(q6_a, q8), sc_a);
            }

            // Step B: values 128*j + 64..127 (high nibbles of ql + high 4 bits of qh)
            const __m512i q6_b = _mm512_or_si512(
                _mm512_and_si512(_mm512_srli_epi16(ql512, 4), m15),
                _mm512_srlv_epi16(_mm512_and_si512(qh512, hm_b), sh_b));
            const __m512i sc_b = _mm512_permutexvar_epi16(
                _mm512_load_si512((const void*) kTab.q6_sc_idx[2 * j + 1]), sc_base);
            for (int t = 0; t < NT; ++t) {
                const __m512i q8 = _mm512_loadu_si512((const void*) (ybase[t][i].qs + 128 * j + 64));
                sumi512[t] = _mm512_dpwssd_epi32(sumi512[t], _mm512_maddubs_epi16(q6_b, q8), sc_b);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = &ybase[t][i];
            const float d = y->d * xd;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);
            const __m256i sumi = _mm256_sub_epi32(fold256(sumi512[t]), q8sclsub);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

// ---- Q8_0 (8) x Q8_0: 2 blocks (64 weights) per ZMM step with vpdpbusd, accumulated in block order (0-ULP bit-exact)
template <int NT>
void q8_0_dot(const block_q8_0* x, int nb, const void* const* act, float* res) {
    const __m512i zero512 = _mm512_setzero_si512();
    const __m256i zero256 = _mm256_setzero_si256();
    const block_q8_0* ybase[NT];
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) {
        ybase[t] = (const block_q8_0*) act[t];
        acc[t] = _mm256_setzero_ps();
    }
    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        if (ib + 8 < nb) {
            prefetch_t0(&x[ib + 8]);
            prefetch_t0(&x[ib + 9]);
        }
        const float xd0 = h2f(x[ib].d);
        const float xd1 = h2f(x[ib + 1].d);
        const __m256i qx0 = _mm256_loadu_si256((const __m256i*) x[ib].qs);
        const __m256i qx1 = _mm256_loadu_si256((const __m256i*) x[ib + 1].qs);
        const __m512i qx = _mm512_inserti64x4(_mm512_castsi256_si512(qx0), qx1, 1);
        const __m512i ax = _mm512_abs_epi8(qx);
        const __mmask64 neg = _mm512_movepi8_mask(qx);
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* y0 = &ybase[t][ib];
            const block_q8_0* y1 = &ybase[t][ib + 1];
            const __m256i qy0 = _mm256_loadu_si256((const __m256i*) y0->qs);
            const __m256i qy1 = _mm256_loadu_si256((const __m256i*) y1->qs);
            const __m512i qy = _mm512_inserti64x4(_mm512_castsi256_si512(qy0), qy1, 1);
            const __m512i sy = _mm512_mask_sub_epi8(qy, neg, zero512, qy);
            const __m512i p32 = _mm512_dpbusd_epi32(zero512, ax, sy);
            // Convert and accumulate block ib then block ib+1 in exact ggml AVX2 order -> 0-ULP bit-exact.
            const __m256 q0 = _mm256_cvtepi32_ps(_mm512_castsi512_si256(p32));
            const __m256 q1 = _mm256_cvtepi32_ps(_mm512_extracti64x4_epi64(p32, 1));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(xd0 * h2f(y0->d)), q0, acc[t]);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(xd1 * h2f(y1->d)), q1, acc[t]);
        }
    }
    if (ib < nb) {
        const float xd = h2f(x[ib].d);
        const __m256i qx = _mm256_loadu_si256((const __m256i*) x[ib].qs);
        const __m256i ax = _mm256_abs_epi8(qx);
        const __mmask32 neg = _mm256_movepi8_mask(qx);
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* y = &ybase[t][ib];
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256i sy = _mm256_mask_sub_epi8(qy, neg, zero256, qy);
            const __m256i p32 = _mm256_dpbusd_epi32(zero256, ax, sy);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(xd * h2f(y->d)), _mm256_cvtepi32_ps(p32), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

template <int NT>
void dot_row_nt(int type, const uint8_t* row, int n, const void* const* act, float* res) {
    switch (type) {
        case 12: q4k_dot<NT>((const block_q4_K*) row, n / QK_K, act, res); break;
        case 13: q5k_dot<NT>((const block_q5_K*) row, n / QK_K, act, res); break;
        case 14: q6k_dot<NT>((const block_q6_K*) row, n / QK_K, act, res); break;
        case 8: q8_0_dot<NT>((const block_q8_0*) row, n / QK8_0, act, res); break;
        default: break;
    }
}

void dot_row_tile(int type, const uint8_t* row, int n, const void* const* act, int k, float* res) {
    switch (k) {
        case 1: dot_row_nt<1>(type, row, n, act, res); break;
        case 2: dot_row_nt<2>(type, row, n, act, res); break;
        case 3: dot_row_nt<3>(type, row, n, act, res); break;
        case 4: dot_row_nt<4>(type, row, n, act, res); break;
        case 5: dot_row_nt<5>(type, row, n, act, res); break;
        case 6: dot_row_nt<6>(type, row, n, act, res); break;
        case 7: dot_row_nt<7>(type, row, n, act, res); break;
        default: dot_row_nt<8>(type, row, n, act, res); break;
    }
}

}  // namespace
#endif  // STRATA_KQ512_IMPL

void kq512_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
#if STRATA_KQ512_IMPL
    for (int r = r0; r < r1; ++r) {
        if (r + 1 < r1) {
            prefetch_row_head(blob + (size_t) (r + 1) * gu_row, gu_row);
            prefetch_row_head(blob + up_off + (size_t) (r + 1) * gu_row, gu_row);
        }
        for (int t0 = 0; t0 < nt; t0 += 8) {
            const int k = nt - t0 < 8 ? nt - t0 : 8;
            float g[8], u[8];
            dot_row_tile(type, blob + (size_t) r * gu_row, n, act + t0, k, g);
            dot_row_tile(type, blob + up_off + (size_t) r * gu_row, n, act + t0, k, u);
            for (int t = 0; t < k; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
        }
    }
#else
    kq256_gu_rows(type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
#endif
}

void kq512_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
#if STRATA_KQ512_IMPL
    for (int r = r0; r < r1; ++r) {
        if (r + 1 < r1) prefetch_row_head(w + (size_t) (r + 1) * row_bytes, row_bytes);
        for (int t0 = 0; t0 < nt; t0 += 8) {
            const int k = nt - t0 < 8 ? nt - t0 : 8;
            float s[8];
            dot_row_tile(type, w + (size_t) r * row_bytes, n, act + t0, k, s);
            for (int t = 0; t < k; ++t) out[t0 + t][r] = s[t];
        }
    }
#else
    kq256_rows(type, w, row_bytes, n, act, nt, out, r0, r1);
#endif
}

}  // namespace strata::kernels::cpu
