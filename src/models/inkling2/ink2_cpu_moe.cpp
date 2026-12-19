// src/models/inkling2/ink2_cpu_moe.cpp - MR-7b.2 P3b's pinned-layer MoE on the CPU (AVX2/FMA).
//
// See ink2_cpu_moe.hpp for the protocol and why the arithmetic has to be the GPU's.  This file is compiled with
// /arch:AVX2 (CMakeLists.txt), so nothing here may run on a CPU without AVX2 + FMA: `cpu_moe_have_avx2()` gates the
// pool and is the one function here kept out of the optimizer's reach.
//
// The row dots take 32 consecutive values a step: element 32*g + j belongs to lane j (`i % 32`, exactly the CUDA
// kernels' warp lanes), so four 8-lane accumulators hold lanes 0-7, 8-15, 16-23 and 24-31, and the final reduction is
// the GPU's `warp_sum` tree (`reduce32`).  That is what makes a pinned layer's numbers the GPU's, not merely close.
#include "ink2_cpu_moe.hpp"

#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#include <slender/kernels/cpu/pool.hpp>
#include <slender/kernels/f16_bits.hpp>

namespace slender::ink2gpu {
namespace {

inline void cpu_pause() {
#if defined(_M_X64) || defined(__x86_64__)
    _mm_pause();
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// CPU capability.  Compiled into an AVX2 translation unit, so it is kept out of the optimizer's reach: it runs before
// anything else here is allowed to.
// ---------------------------------------------------------------------------------------------------------------
#if defined(_MSC_VER)
#pragma optimize("", off)
bool cpu_avx2_fma_ok_impl() {
    int r[4] = {0, 0, 0, 0};
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    const bool osxsave = (r[2] & (1 << 27)) != 0;
    const bool avx = (r[2] & (1 << 28)) != 0;
    const bool f16c = (r[2] & (1 << 29)) != 0;
    const bool fma = (r[2] & (1 << 12)) != 0;
    if (!osxsave || !avx || !fma || !f16c) return false;
    if ((_xgetbv(0) & 0x6) != 0x6) return false;   // the OS saves XMM and YMM
    __cpuidex(r, 7, 0);
    return (r[1] & (1 << 5)) != 0;                 // AVX2
}
#pragma optimize("", on)
#else
bool cpu_avx2_fma_ok_impl() {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
}
#endif

bool cpu_avx2_fma_ok() {
    static const bool ok = cpu_avx2_fma_ok_impl();
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------
// The value tables, exactly as the CUDA decoders define them.
// ---------------------------------------------------------------------------------------------------------------
constexpr float pow2i(int e) {
    float r = 1.0f;
    for (; e > 0; --e) r *= 2.0f;
    for (; e < 0; ++e) r *= 0.5f;
    return r;
}

/// ue4m3 (ggml_ue4m3_to_fp32, halved for the doubled E2M1 table, 0x7F read as 0) - the GPU's `ue4m3f`
struct Ue4m3 {
    float v[256];
    constexpr Ue4m3() : v() {
        for (int x = 0; x < 256; ++x) {
            if (x == 0 || x == 0x7F) { v[x] = 0.0f; continue; }
            const int e = (x >> 3) & 0xF, m = x & 0x7;
            v[x] = (e == 0 ? (float) m * pow2i(-9) : (1.0f + (float) m / 8.0f) * pow2i(e - 7)) * 0.5f;
        }
    }
};
constexpr Ue4m3 kUe4m3{};

/// the doubled MXFP4 table, 8..15 the negatives (the GPU's `e2m1f`)
constexpr signed char kE2m1[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
/// ggml's IQ4_NL codebook (dequant.hpp's kvalues_iq4nl)
constexpr signed char kIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

/// a 16-entry codebook doubled to 32 lanes (`vpshufb` works per 128-bit half, so both halves hold the table)
inline __m256i table16(const signed char* t) {
    const __m128i h = _mm_loadu_si128((const __m128i*) t);
    return _mm256_set_m128i(h, h);
}

/// 32 nibble indices of one 16-byte group in ELEMENT order: the low nibbles of bytes 0..15 are elements 0..15 and the
/// high nibbles are 16..31 - the layout Q5_0, IQ4_NL and IQ4_XS all use.
inline __m256i nib32(const uint8_t* q) {
    const __m128i v = _mm_loadu_si128((const __m128i*) q);
    const __m128i m = _mm_set1_epi8(0x0F);
    return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), m), _mm_and_si128(v, m));
}

/// one NVFP4 sub-block's 16 codes (8 low nibbles, then their 8 high nibbles) as signed E2M1, in element order
inline __m128i e2m1_16(const uint8_t* q8) {
    const __m128i v = _mm_loadl_epi64((const __m128i*) q8);
    const __m128i m = _mm_set1_epi8(0x0F);
    const __m128i t = _mm_loadu_si128((const __m128i*) kE2m1);
    return _mm_unpacklo_epi64(_mm_shuffle_epi8(t, _mm_and_si128(v, m)),
                              _mm_shuffle_epi8(t, _mm_and_si128(_mm_srli_epi16(v, 4), m)));
}

/// the GPU's `warp_sum` over 32 lanes: stride 16, 8, 4, 2, 1, each a separate float add.  The four 8-lane registers hold
/// lanes 0-7 / 8-15 / 16-23 / 24-31, so `off = 16` pairs a0 with a2 and a1 with a3, `off = 8` adds those, and the last
/// three levels are inside the eight remaining values - the same association the GPU's shuffle tree has, so the result
/// is the GPU's to the bit.
///
/// The tail (strides 4, 2, 1) is done in a register with `vpermilps`/`vshufps` rather than through a store and three
/// scalar loads: the values and their order are identical, but a store-to-load chain leaves the core waiting on the
/// store buffer at the end of EVERY row (2,304 of them a request), which is the difference between 3.9 and 1.0 ms here.
inline float reduce32(const __m256 a0, const __m256 a1, const __m256 a2, const __m256 a3) {
    // off = 16 then off = 8: a0 + a2 and a1 + a3, then their sum -> eight lanes hold the 32-lane partials
    __m256 s = _mm256_add_ps(_mm256_add_ps(a0, a2), _mm256_add_ps(a1, a3));
    __m128 t = _mm256_castps256_ps128(s);
    // off = 4: lane i += lane i + 4 (lanes 4..7 are only needed as sources)
    t = _mm_add_ps(t, _mm_movehl_ps(t, t));
    // off = 2: lane i += lane i + 2
    t = _mm_add_ps(t, _mm_shuffle_ps(t, t, _MM_SHUFFLE(3, 2, 3, 2)));
    // off = 1: lane 0 += lane 1
    return _mm_cvtss_f32(_mm_add_ss(t, _mm_shuffle_ps(t, t, _MM_SHUFFLE(1, 0, 1, 0))));
}

/// four 8-lane accumulators and the one step every type performs: `acc += w * x` per lane
struct Acc4 {
    __m256 a0, a1, a2, a3;
    inline void zero() { a0 = a1 = a2 = a3 = _mm256_setzero_ps(); }
    inline void fma32(const __m256 w0, const __m256 w1, const __m256 w2, const __m256 w3, const float* x) {
        a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x), a0);
        a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + 8), a1);
        a2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x + 16), a2);
        a3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x + 24), a3);
    }
    inline float reduce() const { return reduce32(a0, a1, a2, a3); }
};

/// the four 8-lane groups of a 32-value byte vector, sign-extended to float
inline void f32x4(const __m256i v, __m256& o0, __m256& o1, __m256& o2, __m256& o3) {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    o0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
    o1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
    o2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
    o3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
}

/// an f16 scale's value (the same bits `__half2float` produces; `f32_from_f16` is exact)
inline float h2f(const uint8_t* p) {
    uint16_t h = 0;
    std::memcpy(&h, p, 2);
    return slender::kernels::f32_from_f16(h);
}

// ---------------------------------------------------------------------------------------------------------------
// One row of one expert dotted with an activation column: `dot_<type>` in ink2_kernels.cu, for the same element order
// and the same per-element expression.
// ---------------------------------------------------------------------------------------------------------------

/// NVFP4 (40): 36 bytes a 64-value block, `[4 UE4M3 scales][32 bytes]`.  Two 32-value groups a block, each two
/// sub-blocks: group g is `m = g & 1`, so sub-blocks 2m and 2m+1.
float dot_nvfp4(const uint8_t* row, const float* x, int n_in) {
    const int ng = n_in >> 5;
    Acc4 acc;
    acc.zero();
    for (int g = 0; g < ng; ++g) {
        const uint8_t* blk = row + (size_t) (g >> 1) * 36;
        const int h = (g & 1) * 2;
        const __m128i s0 = e2m1_16(blk + 4 + h * 8), s1 = e2m1_16(blk + 4 + (h + 1) * 8);
        const __m256 d0 = _mm256_set1_ps(kUe4m3.v[blk[h]]), d1 = _mm256_set1_ps(kUe4m3.v[blk[h + 1]]);
        __m256 w0, w1, w2, w3;
        f32x4(_mm256_set_m128i(s1, s0), w0, w1, w2, w3);
        w0 = _mm256_mul_ps(w0, d0);
        w1 = _mm256_mul_ps(w1, d0);
        w2 = _mm256_mul_ps(w2, d1);
        w3 = _mm256_mul_ps(w3, d1);
        acc.fma32(w0, w1, w2, w3, x + (size_t) g * 32);
    }
    return acc.reduce();
}

/// Dual-token NVFP4 row dot: decodes each 32-value weight group once in AVX2 registers and FMAs against two
/// activation vectors (`x0`, `x1`), cutting DDR5 reads and dequant work in half for grouped `m > 1` DSpark verify
/// windows while staying 0-ULP bit-exact to `dot_nvfp4`.
inline void dot_nvfp4_2(const uint8_t* row, const float* x0, const float* x1, int n_in, float& o0, float& o1) {
    const int ng = n_in >> 5;
    Acc4 a0, a1;
    a0.zero();
    a1.zero();
    for (int g = 0; g < ng; ++g) {
        const uint8_t* blk = row + (size_t) (g >> 1) * 36;
        const int h = (g & 1) * 2;
        const __m128i s0 = e2m1_16(blk + 4 + h * 8), s1 = e2m1_16(blk + 4 + (h + 1) * 8);
        const __m256 d0 = _mm256_set1_ps(kUe4m3.v[blk[h]]), d1 = _mm256_set1_ps(kUe4m3.v[blk[h + 1]]);
        __m256 w0, w1, w2, w3;
        f32x4(_mm256_set_m128i(s1, s0), w0, w1, w2, w3);
        w0 = _mm256_mul_ps(w0, d0);
        w1 = _mm256_mul_ps(w1, d0);
        w2 = _mm256_mul_ps(w2, d1);
        w3 = _mm256_mul_ps(w3, d1);
        a0.fma32(w0, w1, w2, w3, x0 + (size_t) g * 32);
        a1.fma32(w0, w1, w2, w3, x1 + (size_t) g * 32);
    }
    o0 = a0.reduce();
    o1 = a1.reduce();
}

/// Q5_0 (6): 22 bytes a 32-value block, `[f16 d][4 bytes qh][16 bytes qs]`.  Element i's 5th bit is bit i of the
/// 32-bit `qh`; its nibble is `qs[i] & 15` for i < 16 and `qs[i-16] >> 4` above.
float dot_q5_0(const uint8_t* row, const float* x, int n_in) {
    static const __m256i shifts[4] = {
        _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15),
        _mm256_setr_epi32(16, 17, 18, 19, 20, 21, 22, 23), _mm256_setr_epi32(24, 25, 26, 27, 28, 29, 30, 31)};
    const __m256i one = _mm256_set1_epi32(1);
    const int ng = n_in >> 5;
    Acc4 acc;
    acc.zero();
    for (int g = 0; g < ng; ++g) {
        const uint8_t* blk = row + (size_t) g * 22;
        const float d = h2f(blk);
        const unsigned h = (unsigned) blk[2] | ((unsigned) blk[3] << 8) | ((unsigned) blk[4] << 16) |
                           ((unsigned) blk[5] << 24);
        const __m256i hv = _mm256_set1_epi32((int) h);
        const __m256 sd = _mm256_set1_ps(d), s16 = _mm256_set1_ps(16.0f * d);
        __m256 w[4];
        f32x4(nib32(blk + 6), w[0], w[1], w[2], w[3]);
        for (int k = 0; k < 4; ++k) {
            const __m256i bit = _mm256_and_si256(_mm256_srlv_epi32(hv, shifts[k]), one);
            const __m256 q = _mm256_add_ps(w[k], _mm256_mul_ps(_mm256_cvtepi32_ps(bit), _mm256_set1_ps(16.0f)));
            w[k] = _mm256_sub_ps(_mm256_mul_ps(q, sd), s16);   // `(float) q * d - 16.0f * d`
        }
        acc.fma32(w[0], w[1], w[2], w[3], x + (size_t) g * 32);
    }
    return acc.reduce();
}

/// get_scale_min_k4 (ggml-quants.c): the 6-bit scale/min pair of sub-block `j`
inline void scale_min_k4(int j, const uint8_t* q, unsigned& d, unsigned& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((unsigned) (q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((unsigned) (q[j] >> 6) << 4);
    }
}

/// Q4_K (12): 144 bytes a 256-value block.  Its eight 32-value groups are its eight sub-blocks, so each group's scale
/// and min are one scalar each: `d*sc*v - mn*mm`.
float dot_q4_K(const uint8_t* row, const float* x, int n_in) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const int ng = n_in >> 5;
    Acc4 acc;
    acc.zero();
    for (int g = 0; g < ng; ++g) {
        const uint8_t* blk = row + (size_t) (g >> 3) * 144;
        const int m8 = g & 7;
        const float d = h2f(blk), mn = h2f(blk + 2);
        unsigned sc, mm;
        scale_min_k4(m8, blk + 4, sc, mm);
        const __m256i qv = _mm256_loadu_si256((const __m256i*) (blk + 16 + (m8 >> 1) * 32));
        const __m256i nb = (m8 & 1) ? _mm256_and_si256(_mm256_srli_epi16(qv, 4), m4) : _mm256_and_si256(qv, m4);
        const __m256 a = _mm256_set1_ps(d * (float) sc), b = _mm256_set1_ps(mn * (float) mm);
        __m256 w[4];
        f32x4(nb, w[0], w[1], w[2], w[3]);
        for (int k = 0; k < 4; ++k) w[k] = _mm256_fmsub_ps(w[k], a, b);
        acc.fma32(w[0], w[1], w[2], w[3], x + (size_t) g * 32);
    }
    return acc.reduce();
}

/// Q5_K (13): 176 bytes a 256-value block, Q4_K plus the 5th bit plane: bit `m8` of `qh[lane]`.
float dot_q5_K(const uint8_t* row, const float* x, int n_in) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i one8 = _mm256_set1_epi8(1);
    const int ng = n_in >> 5;
    Acc4 acc;
    acc.zero();
    for (int g = 0; g < ng; ++g) {
        const uint8_t* blk = row + (size_t) (g >> 3) * 176;
        const int m8 = g & 7;
        const float d = h2f(blk), mn = h2f(blk + 2);
        unsigned sc, mm;
        scale_min_k4(m8, blk + 4, sc, mm);
        const __m256i qv = _mm256_loadu_si256((const __m256i*) (blk + 48 + (m8 >> 1) * 32));
        const __m256i hb = _mm256_loadu_si256((const __m256i*) (blk + 16));
        const __m256i nb = (m8 & 1) ? _mm256_and_si256(_mm256_srli_epi16(qv, 4), m4) : _mm256_and_si256(qv, m4);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(hb, m8), one8);
        const __m256i v = _mm256_add_epi8(nb, _mm256_slli_epi16(hi, 4));
        const __m256 a = _mm256_set1_ps(d * (float) sc), b = _mm256_set1_ps(mn * (float) mm);
        __m256 w[4];
        f32x4(v, w[0], w[1], w[2], w[3]);
        for (int k = 0; k < 4; ++k) w[k] = _mm256_fmsub_ps(w[k], a, b);
        acc.fma32(w[0], w[1], w[2], w[3], x + (size_t) g * 32);
    }
    return acc.reduce();
}

/// IQ4_NL (20): 18 bytes a 32-value block, `[f16 d][16 bytes]`.
float dot_iq4_nl(const uint8_t* row, const float* x, int n_in) {
    const __m256i tab = table16(kIq4nl);
    const int ng = n_in >> 5;
    Acc4 acc;
    acc.zero();
    for (int g = 0; g < ng; ++g) {
        const uint8_t* blk = row + (size_t) g * 18;
        const __m256 d = _mm256_set1_ps(h2f(blk));
        __m256 w[4];
        f32x4(_mm256_shuffle_epi8(tab, nib32(blk + 2)), w[0], w[1], w[2], w[3]);
        for (int k = 0; k < 4; ++k) w[k] = _mm256_mul_ps(w[k], d);
        acc.fma32(w[0], w[1], w[2], w[3], x + (size_t) g * 32);
    }
    return acc.reduce();
}

/// IQ4_XS (23): 136 bytes a 256-value block.  Each of the eight 32-value groups has a 6-bit scale `d*(ls-32)` and its
/// own 16 code bytes at `blk + 8 + m8 * 16`.
float dot_iq4_xs(const uint8_t* row, const float* x, int n_in) {
    const __m256i tab = table16(kIq4nl);
    const int ng = n_in >> 5;
    Acc4 acc;
    acc.zero();
    for (int g = 0; g < ng; ++g) {
        const uint8_t* blk = row + (size_t) (g >> 3) * 136;
        const int m8 = g & 7;
        const float d = h2f(blk);
        const unsigned h = (unsigned) blk[2] | ((unsigned) blk[3] << 8);
        const int ls = (int) (((blk[4 + (m8 >> 1)] >> (4 * (m8 & 1))) & 0x0Fu) | (((h >> (2 * m8)) & 3u) << 4));
        const __m256 dl = _mm256_set1_ps(d * (float) (ls - 32));
        __m256 w[4];
        f32x4(_mm256_shuffle_epi8(tab, nib32(blk + 8 + m8 * 16)), w[0], w[1], w[2], w[3]);
        for (int k = 0; k < 4; ++k) w[k] = _mm256_mul_ps(w[k], dl);
        acc.fma32(w[0], w[1], w[2], w[3], x + (size_t) g * 32);
    }
    return acc.reduce();
}

using RowDot = float (*)(const uint8_t*, const float*, int);

RowDot row_dot_for(int type) {
    switch (type) {
    case 40: return dot_nvfp4;
    case 6: return dot_q5_0;
    case 12: return dot_q4_K;
    case 13: return dot_q5_K;
    case 20: return dot_iq4_nl;
    case 23: return dot_iq4_xs;
    default: return nullptr;
    }
}

}  // namespace

bool cpu_moe_type_ok(int type, int n_in) {
    if (row_dot_for(type) == nullptr) return false;
    return row_bytes(type, n_in) != 0;
}
bool cpu_moe_have_avx2() { return cpu_avx2_fma_ok(); }

// ---------------------------------------------------------------------------------------------------------------
// The pool.  Thread 0 owns the doorbell and is also a compute thread; the rest park on a condition variable between
// requests.  The request's three phases are delimited by barriers, and the last of them is what publishes `done_seq`.
// ---------------------------------------------------------------------------------------------------------------
void CpuMoe::Barrier::wait() {
    const uint32_t s = sense_.load(std::memory_order_relaxed);
    if (count_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_) {
        count_.store(0, std::memory_order_relaxed);
        sense_.store(s ^ 1u, std::memory_order_release);
        return;
    }
    while (sense_.load(std::memory_order_acquire) == s) cpu_pause();
}

CpuMoe::CpuMoe() = default;
CpuMoe::~CpuMoe() { close(); }

int CpuMoe::supported_layers() const {
    int n = 0;
    for (const CpuMoeLayer& l : layers_) n += l.ok ? 1 : 0;
    return n;
}

double CpuMoe::mean_request_us() const {
    const uint64_t r = requests_.load(std::memory_order_relaxed);
    return r == 0 ? 0.0 : (double) micros_.load(std::memory_order_relaxed) / (double) r;
}

bool CpuMoe::open(CpuMoeIo* io, std::vector<CpuMoeLayer> layers, int nthreads, std::string& err) {
    close();
    if (io == nullptr) {
        err = "no mapped doorbell block";
        return false;
    }
    if (!cpu_avx2_fma_ok()) {
        err = "this CPU has no AVX2 + FMA + F16C (or the OS does not save YMM)";
        return false;
    }
    int usable = 0;
    for (const CpuMoeLayer& l : layers) usable += l.ok ? 1 : 0;
    if (usable == 0) {
        err = "no pinned layer's quant types have a CPU row kernel";
        return false;
    }
    io_ = io;
    layers_ = std::move(layers);

    // Plan thread count + P-core affinity using shared topology detection (PoolAffinity::Auto pins hybrid Intel
    // CPUs like i7-14700KF strictly to physical P-cores, eliminating E-core barrier stragglers).
    namespace cpu = slender::kernels::cpu;
    const cpu::CpuTopology topo = cpu::detect_cpu_topology(/*skip_first=*/true, cpu::PoolAffinity::Auto);
    const cpu::PoolPlan plan = cpu::plan_pool_workers(cpu::pool_plan_input(topo));
    if (nthreads <= 0) {
        const int planned = plan.workers + 1;   // thread 0 = doorbell + compute on host_core, rest on worker_cores
        nthreads_ = (std::max)(2, (std::min)(planned, 32));
    } else {
        nthreads_ = (std::max)(2, (std::min)(nthreads, 32));
    }

    core_for_.assign((size_t) nthreads_, -1);
    int pinned_count = 0;
    if (topo.host_core >= 0) {
        core_for_[0] = topo.host_core;
        ++pinned_count;
    }
    for (int t = 1; t < nthreads_; ++t) {
        const size_t wi = (size_t) (t - 1);
        if (wi < topo.worker_cores.size() && topo.worker_cores[wi] >= 0) {
            core_for_[(size_t) t] = topo.worker_cores[wi];
            ++pinned_count;
        }
    }
    if (topo.is_hybrid && topo.p_cores > 0 && pinned_count > 0) {
        affinity_note_ = std::to_string(pinned_count) + " P-core(s) (" + std::to_string(topo.p_cores) + "P+" +
                         std::to_string(topo.e_cores) + "E hybrid)";
    } else if (pinned_count > 0) {
        affinity_note_ = std::to_string(pinned_count) + " pinned physical core(s)";
    } else {
        affinity_note_ = "OS-scheduled";
    }

    const size_t nj = (size_t) kCpuMoeCols * TOPK;
    parts_.assign(nj * NE, 0.0f);
    g_.assign(nj * 2 * NFF, 0.0f);
    act_.assign(nj * NFF, 0.0f);
    // the block's own sequence numbers start at zero, so the pool can never answer a request the GPU did not make
    std::atomic_ref<uint32_t>(io_->done_seq).store(0, std::memory_order_relaxed);
    stop_.store(false);
    current_.store(0);
    napping_workers_.store(0);
    requests_.store(0);
    micros_.store(0);
    phase_ = std::make_unique<Barrier>(nthreads_);
    done_ = std::make_unique<Barrier>(nthreads_);
    running_.store(true, std::memory_order_release);
    threads_.clear();
    threads_.reserve((size_t) nthreads_);
    for (int t = 0; t < nthreads_; ++t) threads_.emplace_back([this, t] { request_thread(t); });
    return true;
}

void CpuMoe::close() {
    if (!running_.load(std::memory_order_acquire)) return;
    running_.store(false, std::memory_order_release);
    stop_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mu_);
        cv_.notify_all();
    }
    for (std::thread& t : threads_)
        if (t.joinable()) t.join();
    threads_.clear();
    core_for_.clear();
    affinity_note_.clear();
    phase_.reset();
    done_.reset();
    io_ = nullptr;
}

// The pool's protocol, one rule: a request is identified by the number the leader reads from the block, EVERY
// thread takes its turn on that same number, and done_seq is published only after the last barrier.
//
// Adaptive spin-then-nap (matching g4_cpu_experts.cpp): both leader and workers spin for 20 ms after the last
// request so consecutive pinned layers inside a decode/verify step dispatch with 0 us OS wakeup latency and zero
// mutex traffic; after 20 ms idle they nap on 1 ms `cv_.wait_for` so idle CPU burn drops to 0%.
void CpuMoe::request_thread(int tid) {
    namespace cpu = slender::kernels::cpu;
    cpu::ThreadAffinity prev{};
    if (tid >= 0 && (size_t) tid < core_for_.size() && core_for_[(size_t) tid] >= 0) {
        prev = cpu::pin_current_thread(core_for_[(size_t) tid]);
    }

    constexpr std::chrono::milliseconds kSpin{20};
    constexpr std::chrono::milliseconds kNap{1};
    auto busy = std::chrono::steady_clock::now();
    uint32_t spins = 0;
    uint32_t handled = 0;

    while (!stop_.load(std::memory_order_acquire)) {
        if (tid == 0) {
            const uint32_t req = std::atomic_ref<uint32_t>(io_->req_seq).load(std::memory_order_acquire);
            if (req == 0 || req == handled) {
                cpu_pause();
                if ((++spins & 63u) != 0u) continue;
                if (std::chrono::steady_clock::now() - busy < kSpin) continue;
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait_for(lk, kNap, [&] {
                    return stop_.load(std::memory_order_acquire) ||
                           std::atomic_ref<uint32_t>(io_->req_seq).load(std::memory_order_acquire) != handled;
                });
                continue;
            }
            handled = req;
            current_.store(req, std::memory_order_seq_cst);
            if (napping_workers_.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> lk(mu_);
                cv_.notify_all();
            }
            run_request(0, req);
            busy = std::chrono::steady_clock::now();
            spins = 0;
            continue;
        }
        const uint32_t cur = current_.load(std::memory_order_acquire);
        if (cur == handled) {
            cpu_pause();
            if ((++spins & 63u) != 0u) continue;
            if (std::chrono::steady_clock::now() - busy < kSpin) continue;
            std::unique_lock<std::mutex> lk(mu_);
            napping_workers_.fetch_add(1, std::memory_order_seq_cst);
            cv_.wait_for(lk, kNap, [&] {
                return stop_.load(std::memory_order_acquire) ||
                       current_.load(std::memory_order_seq_cst) != handled;
            });
            napping_workers_.fetch_sub(1, std::memory_order_relaxed);
            continue;
        }
        handled = cur;
        run_request(tid, cur);
        busy = std::chrono::steady_clock::now();
        spins = 0;
    }

    if (prev.valid) cpu::restore_thread_affinity(prev);
}

void CpuMoe::run_request(int tid, uint32_t seq) {
    const auto t0 = std::chrono::steady_clock::now();
    compute(tid);
    done_->wait();
    if (tid == 0) {
        // the request is over: publish it, then charge the wall time (the release store is what makes every thread's
        // out writes visible to the GPU's poll, so nothing may sit between the last write and it)
        std::atomic_ref<uint32_t>(io_->done_seq).store(seq, std::memory_order_release);
        micros_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0)
                              .count());
        requests_.fetch_add(1);
        // SLENDER_INK2_CPU_LOG=1: the request's three phases, for tuning (not a gate; one line a request)
        static const bool log = [] {
            const char* v = std::getenv("SLENDER_INK2_CPU_LOG");
            return v != nullptr && v[0] == '1';
        }();
        if (log)
            std::fprintf(stderr, "ink2 CPU-MOE phase: gu %.3f ms, situ+dn %.3f ms, combine %.3f ms\n",
                         (double) ph_us_[0] / 1000.0, (double) ph_us_[1] / 1000.0, (double) ph_us_[2] / 1000.0);
    }
}

void CpuMoe::compute(int tid) {
    CpuMoeIo* io = io_;
    int m = io->m;
    if (m < 1) m = 1;
    if (m > kCpuMoeCols) m = kCpuMoeCols;
    const int layer = io->layer;
    const int nj = m * TOPK;

    const CpuMoeLayer* L = (layer >= 0 && (size_t) layer < layers_.size()) ? &layers_[(size_t) layer] : nullptr;
    if (L == nullptr || !L->ok) return;
    const RowDot gu_dot = row_dot_for(L->gu_type);
    const RowDot dn_dot = row_dot_for(L->dn_type);
    if (gu_dot == nullptr || dn_dot == nullptr) return;

    // Group unique experts across the `m` tokens so when `m > 1` (DSpark verify!) multiple tokens select the same
    // expert, its 4.27 MiB weight blob is streamed ONCE from DDR5 instead of `m` times!
    struct ExpertGroup {
        int expert = 0;
        int count = 0;
        int jobs[kCpuMoeCols];
        int toks[kCpuMoeCols];
        float sg = 1.0f;
        float sd = 1.0f;
    };
    ExpertGroup groups[kCpuMoeCols * TOPK];
    int group_of[NEXP];
    for (int i = 0; i < NEXP; ++i) group_of[i] = -1;
    int n_groups = 0;
    for (int j = 0; j < nj; ++j) {
        const int t = j / TOPK, r = j % TOPK;
        const int e_raw = io->ids[t][r];
        const int e = (e_raw >= 0 && e_raw < NEXP) ? e_raw : 0;
        int gi = group_of[e];
        if (gi < 0 || groups[gi].count >= kCpuMoeCols) {
            gi = n_groups++;
            groups[gi].expert = e;
            groups[gi].count = 0;
            groups[gi].sg = L->s_gu.empty() ? 1.0f : L->s_gu[(size_t) e];
            groups[gi].sd = L->s_dn.empty() ? 1.0f : L->s_dn[(size_t) e];
            group_of[e] = gi;
        }
        const int k = groups[gi].count++;
        groups[gi].jobs[k] = j;
        groups[gi].toks[k] = t;
    }

    // Every phase below hands each thread ONE CONTIGUOUS RANGE of tasks rather than a strided interleave.  The rows of
    // one expert's tensor are contiguous in the arena, so a contiguous range is a forward stream the hardware prefetcher
    // can follow.  For grouped matrix-vector phases, work is weighted by `grp.count` so threads stay balanced even when
    // different experts have different token multiplicities (1..8), with exact gapless/overlap-free row boundaries.
    auto span = [&](int64_t total, int64_t& lo, int64_t& hi) {
        const int64_t per = total / nthreads_, rem = total % nthreads_;
        lo = (int64_t) tid * per + (std::min)((int64_t) tid, rem);
        hi = lo + per + (tid < rem ? 1 : 0);
    };

    if (tid == 0) ph_t0_ = ph_t_ = std::chrono::steady_clock::now();

    // ---- 1. gate/up rows: grouped by unique expert, weighted-balanced forward stream per thread ----
    const int gu_rows = L->gu_rows;
    const bool has_sgu = !L->s_gu.empty();
    const bool gu_nvfp4 = (L->gu_type == 40);
    {
        int64_t lo = 0, hi = 0;
        span((int64_t) nj * gu_rows, lo, hi);
        int64_t base_w = 0;
        for (int gi = 0; gi < n_groups; ++gi) {
            const ExpertGroup& grp = groups[gi];
            const int64_t grp_w = (int64_t) grp.count * gu_rows;
            const int64_t end_w = base_w + grp_w;
            if (hi > base_w && lo < end_w) {
                const int r0 = (lo <= base_w) ? 0 : (int) ((lo - base_w) / grp.count);
                const int r1 = (hi >= end_w) ? gu_rows : (int) ((hi - base_w) / grp.count);
                const uint8_t* wbase = L->gu + (size_t) grp.expert * L->gu_expert_bytes;
                const int cnt = grp.count;
                const float scale = grp.sg;
                if (cnt == 1) {
                    const int job0 = grp.jobs[0];
                    const float* x0 = io->x[grp.toks[0]];
                    float* dst0 = g_.data() + (size_t) job0 * 2 * NFF;
                    for (int row = r0; row < r1; ++row) {
                        float v = gu_dot(wbase + (size_t) row * L->gu_row, x0, NE);
                        if (has_sgu) v *= scale;
                        dst0[(size_t) row] = v;
                    }
                } else if (gu_nvfp4) {
                    for (int row = r0; row < r1; ++row) {
                        const uint8_t* w = wbase + (size_t) row * L->gu_row;
                        int k = 0;
                        for (; k + 1 < cnt; k += 2) {
                            float v0 = 0.0f, v1 = 0.0f;
                            dot_nvfp4_2(w, io->x[grp.toks[k]], io->x[grp.toks[k + 1]], NE, v0, v1);
                            if (has_sgu) {
                                v0 *= scale;
                                v1 *= scale;
                            }
                            g_[(size_t) grp.jobs[k] * 2 * NFF + (size_t) row] = v0;
                            g_[(size_t) grp.jobs[k + 1] * 2 * NFF + (size_t) row] = v1;
                        }
                        if (k < cnt) {
                            float v = dot_nvfp4(w, io->x[grp.toks[k]], NE);
                            if (has_sgu) v *= scale;
                            g_[(size_t) grp.jobs[k] * 2 * NFF + (size_t) row] = v;
                        }
                    }
                } else {
                    for (int row = r0; row < r1; ++row) {
                        const uint8_t* w = wbase + (size_t) row * L->gu_row;
                        for (int k = 0; k < cnt; ++k) {
                            float v = gu_dot(w, io->x[grp.toks[k]], NE);
                            if (has_sgu) v *= scale;
                            g_[(size_t) grp.jobs[k] * 2 * NFF + (size_t) row] = v;
                        }
                    }
                }
            }
            base_w = end_w;
        }
    }
    phase_->wait();
    if (tid == 0) ph_t_ = std::chrono::steady_clock::now();

    // ---- 2. the exact Situ, all jobs, before the down product reads any of it ----
    {
        int64_t lo = 0, hi = 0;
        span((int64_t) nj * NFF, lo, hi);
        int j = (int) (lo / NFF), o = (int) (lo % NFF);
        for (int64_t task = lo; task < hi; ++task) {
            const float* g = g_.data() + (size_t) j * 2 * NFF;
            const float gv = g[o], uv = g[(size_t) NFF + o];
            act_[(size_t) j * NFF + (size_t) o] = SITU_BETA * tanhf(gv / SITU_BETA) * (1.0f / (1.0f + expf(-gv))) *
                                                  (SITU_LB * tanhf(uv / SITU_LB));
            if (++o == NFF) {
                o = 0;
                ++j;
            }
        }
    }
    phase_->wait();
    if (tid == 0) {
        ph_us_[0] = (uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ph_t0_)
                        .count();
        ph_t_ = std::chrono::steady_clock::now();
    }

    // ---- 3. the down rows: grouped by unique expert, weighted-balanced forward stream per thread ----
    const int dn_rows = L->dn_rows;
    const bool has_sdn = !L->s_dn.empty();
    const bool dn_nvfp4 = (L->dn_type == 40);
    {
        int64_t lo = 0, hi = 0;
        span((int64_t) nj * dn_rows, lo, hi);
        int64_t base_w = 0;
        for (int gi = 0; gi < n_groups; ++gi) {
            const ExpertGroup& grp = groups[gi];
            const int64_t grp_w = (int64_t) grp.count * dn_rows;
            const int64_t end_w = base_w + grp_w;
            if (hi > base_w && lo < end_w) {
                const int r0 = (lo <= base_w) ? 0 : (int) ((lo - base_w) / grp.count);
                const int r1 = (hi >= end_w) ? dn_rows : (int) ((hi - base_w) / grp.count);
                const uint8_t* wbase = L->dn + (size_t) grp.expert * L->dn_expert_bytes;
                const int cnt = grp.count;
                const float scale = grp.sd;
                if (cnt == 1) {
                    const int job0 = grp.jobs[0];
                    const float* a0 = act_.data() + (size_t) job0 * NFF;
                    float* dst0 = parts_.data() + (size_t) job0 * NE;
                    for (int row = r0; row < r1; ++row) {
                        float v = dn_dot(wbase + (size_t) row * L->dn_row, a0, NFF);
                        if (has_sdn) v *= scale;
                        dst0[(size_t) row] = v;
                    }
                } else if (dn_nvfp4) {
                    for (int row = r0; row < r1; ++row) {
                        const uint8_t* w = wbase + (size_t) row * L->dn_row;
                        int k = 0;
                        for (; k + 1 < cnt; k += 2) {
                            float v0 = 0.0f, v1 = 0.0f;
                            dot_nvfp4_2(w, act_.data() + (size_t) grp.jobs[k] * NFF,
                                        act_.data() + (size_t) grp.jobs[k + 1] * NFF, NFF, v0, v1);
                            if (has_sdn) {
                                v0 *= scale;
                                v1 *= scale;
                            }
                            parts_[(size_t) grp.jobs[k] * NE + (size_t) row] = v0;
                            parts_[(size_t) grp.jobs[k + 1] * NE + (size_t) row] = v1;
                        }
                        if (k < cnt) {
                            float v = dot_nvfp4(w, act_.data() + (size_t) grp.jobs[k] * NFF, NFF);
                            if (has_sdn) v *= scale;
                            parts_[(size_t) grp.jobs[k] * NE + (size_t) row] = v;
                        }
                    }
                } else {
                    for (int row = r0; row < r1; ++row) {
                        const uint8_t* w = wbase + (size_t) row * L->dn_row;
                        for (int k = 0; k < cnt; ++k) {
                            float v = dn_dot(w, act_.data() + (size_t) grp.jobs[k] * NFF, NFF);
                            if (has_sdn) v *= scale;
                            parts_[(size_t) grp.jobs[k] * NE + (size_t) row] = v;
                        }
                    }
                }
            }
            base_w = end_w;
        }
    }
    phase_->wait();
    if (tid == 0) {
        ph_us_[1] = (uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ph_t_)
                        .count();
        ph_t_ = std::chrono::steady_clock::now();
    }

    // ---- 4. the combine, `double` over the eight ranks (`moe_combine_kernel`) ----
    {
        int64_t lo = 0, hi = 0;
        span((int64_t) m * NE, lo, hi);
        int t = (int) (lo / NE), o = (int) (lo % NE);
        for (int64_t task = lo; task < hi; ++task) {
            double acc = 0.0;
            for (int r = 0; r < TOPK; ++r)
                acc += (double) parts_[(size_t) (t * TOPK + r) * NE + o] * (double) io->w[t][r];
            io->out[t][o] = (float) acc;
            if (++o == NE) {
                o = 0;
                ++t;
            }
        }
    }
}

}  // namespace slender::ink2gpu

