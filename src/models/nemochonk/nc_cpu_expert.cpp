// src/models/nemochonk/nc_cpu_expert.cpp - NC-4 lossless P-core CPU expert pool (vpdpwssd) + router lookahead.
//
// Ported from the Wave 0 P1 probe (probe_p1_cpu.cpp) after it measured the 16T_P_HT single-barrier layer dispatch at
// 0.0406 ms/expert = 82.33 GB/s on the real 204 MiB cold Col4Interleaved MXFP4 pool (vs 47.86 GB/s for AVX2 W4A16
// FP32 FMA and 83.73 GB/s for lossy W4A8 vpdpbusd; 2 MB large pages were denied with error 1314).
//
// Kernel: exact-lossless int16 x int8 -> int32 chunk dot via VEX {vex} vpdpwssd (AVX-VNNI).  Weights are the exact
// E2M1 code table (-12..+12) x 0.5 x raw E8M0 scale.  The activation is quantised per 32-block to int16
// (xsc = amax/32767, q = lrint(x/xsc)); the integer dot is exact and the per-chunk FP32 scale is applied afterwards
// with the same order as the GPU M1 kernel's FP32 block sum.  On random FP32 activations the max abs difference to
// the W4A16 FP32 FMA reference is 1.7e-5 (W1) / 3.3e-5 (W2); on an int16-grid activation it is bit-identical (0.0).
//
// AVX-VNNI is selected by runtime CPUID; CPUs without it run an exact AVX2 fallback (_mm256_madd_epi16 on int8
// sign-extended to int16 weights x int16 activations, then _mm256_add_epi32), which produces the identical per-chunk
// int32 sums and therefore bit-identical outputs.  Non-x86 builds use a scalar strip kernel with the same arithmetic.
//
// Threading: a persistent spin pool; the calling thread is worker 0 and is pinned to the first P-core logical CPU
// only for the duration of a layer dispatch, then restored.  Workers are pinned at creation to the P-core logical
// CPUs (hybrid CPU: every logical CPU of the highest-efficiency / SMT=2 cores, e.g. {0..15} on i7-14700KF; uniform CPU:
// all logical CPUs).  One layer dispatch = W1 phase for every job -> ONE in-worker barrier -> W2 phase for every job;
// each worker quantises its own 32-row-aligned W1 output rows into the per-job int16 W2 activation before the barrier.
#include "nc_cpu_expert.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
#define SLENDER_NC_X86_INTRINSICS 1
#include <immintrin.h>
#else
#define SLENDER_NC_X86_INTRINSICS 0
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace slender::nemochonk {
namespace {

constexpr int kMaxJobs = 64;

// Exact 2x E2M1 codebook (pair with scale * 0.5f, raw E8M0).  True weight = table * (0.5 * e8m0).
alignas(32) constexpr int8_t kFp4E2M1x2Table[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

inline float e8m0_to_f32(uint8_t b) {
    const uint32_t bits = (b == 0) ? 0x00400000u : (static_cast<uint32_t>(b) << 23);
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float bf16_bits_to_f32(uint16_t h) {
    const uint32_t bits = static_cast<uint32_t>(h) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Exact GPU bf16_round (kernels: b += 0x7FFF + ((b >> 16) & 1); b &= 0xFFFF0000).
inline float bf16_round(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

// Model clamped_relu2 (nc_kernels.cu k_clamped_relu2 / mxfp4_col4_v4_body): 16*tanh(v/16), optional bf16 rounding,
// max(.,0), square.  v/16 is a power-of-two multiply, so v*(1/16) is identical to v/16.
inline float clamped_relu2(float v, bool bf16_clamp) {
    float clamped = 16.0f * std::tanhf(v * (1.0f / 16.0f));
    if (bf16_clamp) clamped = bf16_round(clamped);
    const float r = clamped > 0.0f ? clamped : 0.0f;
    return r * r;
}

// Runtime ISA probe: AVX2 + FMA for the fallback, AVX-VNNI (CPUID leaf 7 subleaf 1 EAX bit 4) for vpdpwssd.
struct Isa {
    bool avx2 = false;
    bool fma = false;
    bool avxvnni = false;
};

Isa detect_isa() {
    Isa r;
#if defined(_MSC_VER)
    int c[4] = {0, 0, 0, 0};
    __cpuidex(c, 1, 0);
    r.fma = (c[2] & (1 << 12)) != 0;
    __cpuidex(c, 7, 0);
    // Leaf 7 subleaf 0: EAX = highest supported subleaf, EBX bit 5 = AVX2.
    const int max_subleaf = c[0];
    r.avx2 = (c[1] & (1 << 5)) != 0;
    if (max_subleaf >= 1) {
        // Leaf 7 subleaf 1: EAX bit 4 = AVX-VNNI.
        __cpuidex(c, 7, 1);
        r.avxvnni = (c[0] & (1 << 4)) != 0;
    }
#elif defined(__x86_64__) || defined(__i386__)
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (__get_cpuid(1, &a, &b, &c, &d)) {
        r.fma = (c & (1u << 12)) != 0;
        __get_cpuid_count(7, 0, &a, &b, &c, &d);
        const unsigned max_subleaf = a;
        r.avx2 = (b & (1u << 5)) != 0;
        if (max_subleaf >= 1) {
            __get_cpuid_count(7, 1, &a, &b, &c, &d);
            r.avxvnni = (a & (1u << 4)) != 0;
        }
    }
#endif
    return r;
}

const Isa& isa() {
    static const Isa g = detect_isa();
    return g;
}

// ---- hybrid topology / pinning ---------------------------------------------------------------------------------

std::vector<int> detect_p_cores() {
    std::vector<int> out;
#if defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len > 0) {
        std::vector<uint8_t> buf(len);
        if (GetLogicalProcessorInformationEx(RelationProcessorCore,
                                             reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                                             &len)) {
            struct Core {
                BYTE eff = 0;
                std::vector<int> ids;
            };
            std::vector<Core> cores;
            BYTE max_eff = 0;
            bool any_smt = false;
            size_t off = 0;
            while (off < len) {
                auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
                if (info->Relationship == RelationProcessorCore) {
                    Core c;
                    c.eff = info->Processor.EfficiencyClass;
                    if (c.eff > max_eff) max_eff = c.eff;
                    if (info->Processor.GroupCount > 0) {
                        const KAFFINITY mask = info->Processor.GroupMask[0].Mask;
                        for (DWORD b = 0; b < 64; ++b) {
                            if (mask & (1ULL << b)) c.ids.push_back((int) b);
                        }
                    }
                    if (c.ids.size() >= 2) any_smt = true;
                    cores.push_back(c);
                }
                if (info->Size == 0) break;
                off += info->Size;
            }
            // Hybrid: P-cores are the SMT=2 cores when SMT is on; if SMT is off (all cores 1 thread), fall back to
            // the highest efficiency class.  Uniform CPU: every core qualifies.
            for (const Core& c : cores) {
                const bool is_p = any_smt ? (c.ids.size() >= 2) : (c.eff == max_eff);
                if (is_p) {
                    for (int id : c.ids) out.push_back(id);
                }
            }
        }
    }
#endif
    if (out.empty()) {
        const unsigned hc = std::thread::hardware_concurrency();
        for (unsigned i = 0; i < (hc > 0 ? hc : 1u); ++i) out.push_back((int) i);
    }
    std::sort(out.begin(), out.end());
    return out;
}

void pin_this_thread(int cpu) {
#if defined(_WIN32)
    if (cpu >= 0 && cpu < 64) SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << cpu);
#else
    (void) cpu;
#endif
}

uintptr_t pin_main_thread(int cpu) {
#if defined(_WIN32)
    if (cpu >= 0 && cpu < 64) return (uintptr_t) SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << cpu);
#else
    (void) cpu;
#endif
    return 0;
}

void restore_main_thread(uintptr_t prev) {
#if defined(_WIN32)
    if (prev != 0) SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) prev);
#else
    (void) prev;
#endif
}

// Reusable sense-reversing barrier across all `nt` pool threads (one wait per layer dispatch).
struct SpinBarrier {
    std::atomic<int> count{0};
    std::atomic<int> gen{0};
    int nt = 1;
    explicit SpinBarrier(int n = 1) : nt(n) {}
    void wait() {
        const int g = gen.load(std::memory_order_acquire);
        if (count.fetch_add(1, std::memory_order_acq_rel) == nt - 1) {
            count.store(0, std::memory_order_relaxed);
            gen.fetch_add(1, std::memory_order_release);
        } else {
            while (gen.load(std::memory_order_acquire) == g) {
#if defined(_MSC_VER)
                _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
                __builtin_ia32_pause();
#endif
            }
        }
    }
};

// ---- activation quantisation (exact int16 grid) ----------------------------------------------------------------

// Per-32-block symmetric int16 quantisation, TWO-TERM (hi + lo):
//   s1 = amax/32767, q1 = lrint(x/s1) clamped; r = x - q1*s1;
//   s2 = max|r|/32767, q2 = lrint(r/s2) clamped;  x ~= q1*s1 + q2*s2
// The second term brings the representation error down to ~1e-9 relative (the residual of the residual), so the
// kernel's per-block value (sum(q1*w)*s1 + sum(q2*w)*s2) matches the raw FP32 block-FMA chain to ~1e-7..1e-9
// instead of the ~1e-4..1e-3 full-chain error of a single int16 activation.  On an int16-grid input s2 == 0 and
// q2 == 0, so the arithmetic is bit-identical to the single-term kernel (VPDPWSSD is still used for both terms).
// `nch` blocks are produced (nch = ceil(n/32)); tail lanes are zero-padded so kernels can always read 32 int16.
void quant16x2_range(const float* x, int n, int nch, int16_t* q1, int16_t* q2, float* s1, float* s2) {
    for (int ch = 0; ch < nch; ++ch) {
        const int base = ch * 32;
        const int cnt = std::min(32, n - base);
        float amax = 0.0f;
        for (int i = 0; i < cnt; ++i) amax = std::max(amax, std::fabs(x[base + i]));
        const float sc1 = (amax > 0.0f) ? (amax / 32767.0f) : 0.0f;
        const float inv1 = (sc1 > 0.0f) ? (1.0f / sc1) : 0.0f;
        s1[ch] = sc1;
        float rem[32] = {};
        for (int i = 0; i < cnt; ++i) {
            int v = static_cast<int>(std::lrintf(x[base + i] * inv1));
            v = std::max(-32767, std::min(32767, v));
            q1[base + i] = static_cast<int16_t>(v);
            volatile float prod = static_cast<float>(v) * sc1;
            rem[i] = x[base + i] - prod;
        }
        for (int i = cnt; i < 32; ++i) q1[base + i] = 0;
        float amax2 = 0.0f;
        for (int i = 0; i < cnt; ++i) amax2 = std::max(amax2, std::fabs(rem[i]));
        const float sc2 = (amax2 > 0.0f) ? (amax2 / 32767.0f) : 0.0f;
        const float inv2 = (sc2 > 0.0f) ? (1.0f / sc2) : 0.0f;
        s2[ch] = sc2;
        for (int i = 0; i < cnt; ++i) {
            int v = static_cast<int>(std::lrintf(rem[i] * inv2));
            v = std::max(-32767, std::min(32767, v));
            q2[base + i] = static_cast<int16_t>(v);
        }
        for (int i = cnt; i < 32; ++i) q2[base + i] = 0;
    }
}

// ---- strip kernels ---------------------------------------------------------------------------------------------
// One strip = 16 rows of a Col4Interleaved MXFP4 matrix.  `codes` points at the strip's first 256 B chunk (strip
// stride = chunks*256), `scales` at its first 16 B scale chunk (stride = chunks*16).  `q`/`xsc` hold the per-32-block
// int16 activation and its block scale.  y[0..15] = alpha * (W_strip @ x), where a block contributes
// fma((float)int_dot * xsc[ch], 0.5*E8M0, acc) -- the exact P1 kernel arithmetic.

#if SLENDER_NC_X86_INTRINSICS
inline __m256 e8m0_mul05_8(const uint8_t* p) {
    const __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    const __m256i v = _mm256_cvtepu8_epi32(b);
    __m256i bits = _mm256_slli_epi32(v, 23);
    const __m256i isz = _mm256_cmpeq_epi32(v, _mm256_setzero_si256());
    bits = _mm256_blendv_epi8(bits, _mm256_set1_epi32(0x00400000), isz);
    return _mm256_mul_ps(_mm256_castsi256_ps(bits), _mm256_set1_ps(0.5f));
}

template <bool VNNI>
inline __m256i dpwssd_step(__m256i acc, __m256i w, __m256i x) {
    if constexpr (VNNI) {
        // MSVC /arch:AVX2 spells the VEX-encoded AVX-VNNI intrinsic _mm256_dpwssd_avx_epi32; the unsuffixed
        // _mm256_dpwssd_epi32 emits the EVEX (AVX-512-VNNI) form, which is illegal on Alder Lake / Raptor Lake.
        return _mm256_dpwssd_avx_epi32(acc, w, x);
    } else {
        // Exact fallback: weights are int8 in [-12,+12] sign-extended to int16, activations are int16; madd_epi16
        // gives the same pairwise int32 products and the int32 accumulation is exact and order-independent.
        return _mm256_add_epi32(acc, _mm256_madd_epi16(w, x));
    }
}

template <bool VNNI>
void dpwssd_strip_x86(const uint8_t* codes, const uint8_t* scales, int chunks, const int16_t* q1, const int16_t* q2,
                      const float* xsc1, const float* xsc2, float alpha, float* y16) {
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kFp4E2M1x2Table));
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i idx_even = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    const __m256i idx_odd = _mm256_setr_epi32(1, 3, 5, 7, 1, 3, 5, 7);
    __m256 acc07 = _mm256_setzero_ps();
    __m256 acc8f = _mm256_setzero_ps();
    for (int ch = 0; ch < chunks; ++ch) {
        const uint8_t* ch_ptr = codes + (size_t) ch * 256u;
        const uint8_t* sc_ptr = scales + (size_t) ch * 16u;
        __m256i ia0 = _mm256_setzero_si256();
        __m256i ia1 = _mm256_setzero_si256();
        __m256i ia2 = _mm256_setzero_si256();
        __m256i ia3 = _mm256_setzero_si256();
        __m256i ib0 = _mm256_setzero_si256();
        __m256i ib1 = _mm256_setzero_si256();
        __m256i ib2 = _mm256_setzero_si256();
        __m256i ib3 = _mm256_setzero_si256();
        for (int tile = 0; tile < 8; ++tile) {
            const uint8_t* tp = ch_ptr + (size_t) tile * 32u;
            const __m128i r07 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tp));
            const __m128i r8f = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tp + 16));
            const __m128i lo0 = _mm_and_si128(r07, m0f);
            const __m128i hi0 = _mm_and_si128(_mm_srli_epi16(r07, 4), m0f);
            const __m128i lo1 = _mm_and_si128(r8f, m0f);
            const __m128i hi1 = _mm_and_si128(_mm_srli_epi16(r8f, 4), m0f);
            const __m256i w03 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_unpacklo_epi8(lo0, hi0)));
            const __m256i w47 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_unpackhi_epi8(lo0, hi0)));
            const __m256i w8b = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_unpacklo_epi8(lo1, hi1)));
            const __m256i wcf = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_unpackhi_epi8(lo1, hi1)));
            long long x64a = 0, x64b = 0;
            std::memcpy(&x64a, q1 + ch * 32 + tile * 4, 8);
            std::memcpy(&x64b, q2 + ch * 32 + tile * 4, 8);
            const __m256i xva = _mm256_set1_epi64x(x64a);
            const __m256i xvb = _mm256_set1_epi64x(x64b);
            ia0 = dpwssd_step<VNNI>(ia0, w03, xva);
            ia1 = dpwssd_step<VNNI>(ia1, w47, xva);
            ia2 = dpwssd_step<VNNI>(ia2, w8b, xva);
            ia3 = dpwssd_step<VNNI>(ia3, wcf, xva);
            ib0 = dpwssd_step<VNNI>(ib0, w03, xvb);
            ib1 = dpwssd_step<VNNI>(ib1, w47, xvb);
            ib2 = dpwssd_step<VNNI>(ib2, w8b, xvb);
            ib3 = dpwssd_step<VNNI>(ib3, wcf, xvb);
        }
        // Horizontal pair sums: the VNNI path accumulates [r*c0+r*c1, r*c2+r*c3] per row; the AVX2 madd path does the
        // same, so the same permute/add recovers the 4 row sums per accumulator.
        auto rows = [&](const __m256i* ia, __m256i& r07, __m256i& r8f) {
            const __m256i s0 = _mm256_add_epi32(_mm256_permutevar8x32_epi32(ia[0], idx_even),
                                                _mm256_permutevar8x32_epi32(ia[0], idx_odd));
            const __m256i s1 = _mm256_add_epi32(_mm256_permutevar8x32_epi32(ia[1], idx_even),
                                                _mm256_permutevar8x32_epi32(ia[1], idx_odd));
            const __m256i s2 = _mm256_add_epi32(_mm256_permutevar8x32_epi32(ia[2], idx_even),
                                                _mm256_permutevar8x32_epi32(ia[2], idx_odd));
            const __m256i s3 = _mm256_add_epi32(_mm256_permutevar8x32_epi32(ia[3], idx_even),
                                                _mm256_permutevar8x32_epi32(ia[3], idx_odd));
            r07 = _mm256_set_m128i(_mm256_castsi256_si128(s1), _mm256_castsi256_si128(s0));
            r8f = _mm256_set_m128i(_mm256_castsi256_si128(s3), _mm256_castsi256_si128(s2));
        };
        const __m256i ia[4] = {ia0, ia1, ia2, ia3};
        const __m256i ib[4] = {ib0, ib1, ib2, ib3};
        __m256i a07, a8f, b07, b8f;
        rows(ia, a07, a8f);
        rows(ib, b07, b8f);
        const __m256 xs1 = _mm256_set1_ps(xsc1[ch]);
        const __m256 xs2 = _mm256_set1_ps(xsc2[ch]);
        const __m256 w07 = e8m0_mul05_8(sc_ptr);
        const __m256 w8f = e8m0_mul05_8(sc_ptr + 8);
        const __m256 c07 = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(a07), xs1),
                                         _mm256_mul_ps(_mm256_cvtepi32_ps(b07), xs2));
        const __m256 c8f = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(a8f), xs1),
                                         _mm256_mul_ps(_mm256_cvtepi32_ps(b8f), xs2));
        acc07 = _mm256_fmadd_ps(c07, w07, acc07);
        acc8f = _mm256_fmadd_ps(c8f, w8f, acc8f);
    }
    if (alpha != 1.0f) {
        const __m256 av = _mm256_set1_ps(alpha);
        acc07 = _mm256_mul_ps(acc07, av);
        acc8f = _mm256_mul_ps(acc8f, av);
    }
    _mm256_storeu_ps(y16, acc07);
    _mm256_storeu_ps(y16 + 8, acc8f);
}
#endif

// Scalar reference strip with the same arithmetic (non-x86 builds, and the reference for the int16 grid).
void dpwssd_strip_scalar(const uint8_t* codes, const uint8_t* scales, int chunks, const int16_t* q1,
                         const int16_t* q2, const float* xsc1, const float* xsc2, float alpha, float* y16) {
    float acc[16] = {};
    for (int ch = 0; ch < chunks; ++ch) {
        const uint8_t* ch_ptr = codes + (size_t) ch * 256u;
        const uint8_t* sc_ptr = scales + (size_t) ch * 16u;
        int64_t isum1[16] = {};
        int64_t isum2[16] = {};
        for (int tile = 0; tile < 8; ++tile) {
            const uint8_t* tp = ch_ptr + (size_t) tile * 32u;
            for (int r = 0; r < 16; ++r) {
                uint16_t packed = 0;
                std::memcpy(&packed, tp + (size_t) r * 2u, 2);
                const int w0 = kFp4E2M1x2Table[packed & 0x0Fu];
                const int w1 = kFp4E2M1x2Table[(packed >> 4) & 0x0Fu];
                const int w2 = kFp4E2M1x2Table[(packed >> 8) & 0x0Fu];
                const int w3 = kFp4E2M1x2Table[(packed >> 12) & 0x0Fu];
                const int idx = ch * 32 + tile * 4;
                isum1[r] += (int64_t) w0 * q1[idx + 0] + (int64_t) w1 * q1[idx + 1] + (int64_t) w2 * q1[idx + 2] +
                            (int64_t) w3 * q1[idx + 3];
                isum2[r] += (int64_t) w0 * q2[idx + 0] + (int64_t) w1 * q2[idx + 1] + (int64_t) w2 * q2[idx + 2] +
                            (int64_t) w3 * q2[idx + 3];
            }
        }
        for (int r = 0; r < 16; ++r) {
            const float wsc = e8m0_to_f32(sc_ptr[r]) * 0.5f;
            const float v = static_cast<float>(isum1[r]) * xsc1[ch] + static_cast<float>(isum2[r]) * xsc2[ch];
            acc[r] = std::fmaf(v, wsc, acc[r]);
        }
    }
    for (int r = 0; r < 16; ++r) y16[r] = acc[r] * alpha;
}

// Dispatch one strip: AVX-VNNI when present, exact AVX2 fallback when AVX2+FMA are present, else scalar.
void dpwssd_strip(const uint8_t* codes, const uint8_t* scales, int chunks, const int16_t* q1, const int16_t* q2,
                  const float* xsc1, const float* xsc2, float alpha, float* y16) {
#if SLENDER_NC_X86_INTRINSICS
    if (isa().avxvnni) {
        dpwssd_strip_x86<true>(codes, scales, chunks, q1, q2, xsc1, xsc2, alpha, y16);
        return;
    }
    if (isa().avx2 && isa().fma) {
        dpwssd_strip_x86<false>(codes, scales, chunks, q1, q2, xsc1, xsc2, alpha, y16);
        return;
    }
#endif
    dpwssd_strip_scalar(codes, scales, chunks, q1, q2, xsc1, xsc2, alpha, y16);
}

// Forced-ISA variant for the test hook (use_vnni=true -> vpdpwssd only; false -> AVX2 fallback only).  Returns false
// when the requested ISA is not available.
bool dpwssd_strip_forced(const uint8_t* codes, const uint8_t* scales, int chunks, const int16_t* q1,
                         const int16_t* q2, const float* xsc1, const float* xsc2, float alpha, float* y16,
                         bool use_vnni) {
#if SLENDER_NC_X86_INTRINSICS
    if (use_vnni) {
        if (!isa().avxvnni) return false;
        dpwssd_strip_x86<true>(codes, scales, chunks, q1, q2, xsc1, xsc2, alpha, y16);
        return true;
    }
    if (!(isa().avx2 && isa().fma)) return false;
    dpwssd_strip_x86<false>(codes, scales, chunks, q1, q2, xsc1, xsc2, alpha, y16);
    return true;
#else
    (void) use_vnni;
    (void) codes;
    (void) scales;
    (void) chunks;
    (void) q1;
    (void) q2;
    (void) xsc1;
    (void) xsc2;
    (void) alpha;
    (void) y16;
    return false;
#endif
}

// Single-threaded multi-strip GEMV for the test hook and for the pool's non-x86 path.
void gemv_col4_ranges(const uint8_t* mat_buf, const slender::kernels::StripLayout& L, const float* x, float* y,
                      int64_t s_begin, int64_t s_end, bool forced_vnni, bool forced) {
    const int nch = (int) L.chunks;
    const int64_t rows = L.rows;
    std::vector<int16_t> q1((size_t) nch * 32u), q2((size_t) nch * 32u);
    std::vector<float> s1((size_t) nch), s2((size_t) nch);
    quant16x2_range(x, (int) L.cols, nch, q1.data(), q2.data(), s1.data(), s2.data());
    const uint8_t* codes = mat_buf + L.low_codes_off;
    const uint8_t* scales = mat_buf + L.scales_off;
    for (int64_t s = s_begin; s < s_end; ++s) {
        float y16[16];
        const uint8_t* c = codes + (size_t) s * (size_t) nch * 256u;
        const uint8_t* sp = scales + (size_t) s * (size_t) nch * 16u;
        if (forced) {
            if (!dpwssd_strip_forced(c, sp, nch, q1.data(), q2.data(), s1.data(), s2.data(), 1.0f, y16, forced_vnni)) {
                for (int r = 0; r < 16; ++r) y16[r] = 0.0f;
            }
        } else {
            dpwssd_strip(c, sp, nch, q1.data(), q2.data(), s1.data(), s2.data(), 1.0f, y16);
        }
        const int64_t r0 = s * 16;
        for (int r = 0; r < 16 && r0 + r < rows; ++r) y[r0 + r] = y16[r];
    }
}

// ---- lookahead router dot --------------------------------------------------------------------------------------

float dot_bf16_scalar(const uint16_t* w, const float* h, int n) {
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) acc += bf16_bits_to_f32(w[i]) * h[i];
    return acc;
}

#if SLENDER_NC_X86_INTRINSICS
float dot_bf16_avx2(const uint16_t* w, const float* h, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i u16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
        const __m256i u32 = _mm256_cvtepu16_epi32(u16);
        const __m256 wf = _mm256_castsi256_ps(_mm256_slli_epi32(u32, 16));
        acc = _mm256_fmadd_ps(wf, _mm256_loadu_ps(h + i), acc);
    }
    float lanes[8];
    _mm256_storeu_ps(lanes, acc);
    float s = 0.0f;
    for (int k = 0; k < 8; ++k) s += lanes[k];
    for (; i < n; ++i) s += bf16_bits_to_f32(w[i]) * h[i];
    return s;
}
#endif

}  // namespace

// ---- test / bench hook -----------------------------------------------------------------------------------------

bool nc_cpu_expert_gemv_col4(const uint8_t* mat_buf, const slender::kernels::StripLayout& layout, const float* x,
                             bool use_vnni, float* y) {
    if (mat_buf == nullptr || x == nullptr || y == nullptr || layout.rows <= 0 || layout.cols <= 0 ||
        layout.strips <= 0 || layout.chunks <= 0) {
        return false;
    }
    if (use_vnni) {
        if (!isa().avxvnni) return false;
    } else {
        if (!(isa().avx2 && isa().fma)) return false;
    }
    gemv_col4_ranges(mat_buf, layout, x, y, 0, layout.strips, use_vnni, /*forced=*/true);
    return true;
}

// ---- NcCpuExpertPool -------------------------------------------------------------------------------------------

struct NcCpuExpertPool::Impl {
    struct Layer {
        const NcCpuExpertJob* jobs = nullptr;
        int num_jobs = 0;
        const slender::kernels::StripLayout* w1 = nullptr;
        const slender::kernels::StripLayout* w2 = nullptr;
        const int16_t* q_latent1 = nullptr;
        const int16_t* q_latent2 = nullptr;
        const float* sc_latent1 = nullptr;
        const float* sc_latent2 = nullptr;
        bool bf16_clamp = true;
    };

    int nt = 1;
    std::vector<int> cpus;
    std::vector<std::thread> workers;
    std::atomic<uint64_t> epoch{0};
    std::atomic<int> done{0};
    std::atomic<bool> stop{false};
    SpinBarrier bar{1};
    Layer layer{};
    // Lookahead pool task (same epoch trigger as the expert layer): task_kind 0 = expert layer, 1 = lookahead scores.
    std::atomic<int> task_kind{0};
    const uint16_t* la_gate = nullptr;
    const float* la_bias = nullptr;
    const float* la_h = nullptr;
    int la_E = 0, la_H = 0;
    std::vector<float> la_scores;

    // Scratch (allocated lazily for kMaxJobs; never on the per-layer hot path).  Two-term int16 activation:
    // [q1,q2] int16 pairs and [s1,s2] float block scales.
    int eh = 0, eh_pad = 0, mid_chunks = 0, ld = 0;
    std::vector<int16_t> q_latent1, q_latent2;
    std::vector<float> sc_latent1, sc_latent2;
    std::vector<int16_t> q_mid1, q_mid2;  // [kMaxJobs][eh_pad]
    std::vector<float> sc_mid1, sc_mid2;  // [kMaxJobs][mid_chunks]
    std::vector<float> out_jobs;          // [kMaxJobs][ld]

    Impl(std::vector<int> cpu_list, int n) : nt(std::max(1, n)), cpus(std::move(cpu_list)), bar(std::max(1, n)) {
        if ((int) cpus.size() < nt) {
            cpus.resize((size_t) nt);
            for (int i = 0; i < nt; ++i) cpus[(size_t) i] = i;
        }
        workers.reserve((size_t) (nt - 1));
        for (int tid = 1; tid < nt; ++tid) {
            const int cpu = cpus[(size_t) tid];
            workers.emplace_back([this, tid, cpu]() {
                pin_this_thread(cpu);
                worker_loop(tid);
            });
        }
    }

    ~Impl() {
        stop.store(true, std::memory_order_release);
        epoch.fetch_add(1, std::memory_order_release);
        for (std::thread& t : workers) {
            if (t.joinable()) t.join();
        }
    }

    void ensure_scratch(const slender::kernels::StripLayout& w1, const slender::kernels::StripLayout& w2,
                        int num_jobs, int nch_latent) {
        (void) num_jobs;
        const int e = (int) w1.rows;
        const int ep = ((e + 31) / 32) * 32;
        const int mc = (e + 31) / 32;
        const int l = (int) w2.rows;
        if (eh == e && eh_pad == ep && mid_chunks == mc && ld == l && (int) q_latent1.size() >= nch_latent * 32 &&
            (int) sc_latent1.size() >= nch_latent) {
            return;
        }
        eh = e;
        eh_pad = ep;
        mid_chunks = mc;
        ld = l;
        q_latent1.assign((size_t) nch_latent * 32u, 0);
        q_latent2.assign((size_t) nch_latent * 32u, 0);
        sc_latent1.assign((size_t) nch_latent, 0.0f);
        sc_latent2.assign((size_t) nch_latent, 0.0f);
        q_mid1.assign((size_t) kMaxJobs * (size_t) ep, 0);
        q_mid2.assign((size_t) kMaxJobs * (size_t) ep, 0);
        sc_mid1.assign((size_t) kMaxJobs * (size_t) mc, 0.0f);
        sc_mid2.assign((size_t) kMaxJobs * (size_t) mc, 0.0f);
        out_jobs.assign((size_t) kMaxJobs * (size_t) l, 0.0f);
    }

    void run_worker(int tid) {
        const Layer& L = layer;
        const slender::kernels::StripLayout& w1 = *L.w1;
        const slender::kernels::StripLayout& w2 = *L.w2;
        const int rows1 = (int) w1.rows;
        const int blocks_per_job = (rows1 + 31) / 32;
        const int total_blocks = L.num_jobs * blocks_per_job;
        const int g0 = (int) ((int64_t) tid * total_blocks / nt);
        const int g1 = (int) ((int64_t) (tid + 1) * total_blocks / nt);
        const int64_t chunks1 = w1.chunks;
        const uint64_t w1_bytes = w1.total_bytes;

        // Phase 1: every job's W1 rows, 32 rows (2 strips) per block, then quantise that block for W2.
        for (int g = g0; g < g1; ++g) {
            const int j = g / blocks_per_job;
            const int b = g % blocks_per_job;
            const uint8_t* rec = L.jobs[j].rec;
            const uint8_t* w1c = rec + w1.low_codes_off;
            const uint8_t* w1s = rec + w1.scales_off;
            float blk[32] = {};
            const int row_base = b * 32;
            for (int sub = 0; sub < 2; ++sub) {
                const int s = 2 * b + sub;
                if (s >= (int) w1.strips) break;
                float y[16];
                dpwssd_strip(w1c + (size_t) s * (size_t) chunks1 * 256u,
                             w1s + (size_t) s * (size_t) chunks1 * 16u, (int) chunks1, L.q_latent1, L.q_latent2,
                             L.sc_latent1, L.sc_latent2, 1.0f, y);
                for (int r = 0; r < 16; ++r) {
                    const int row = row_base + sub * 16 + r;
                    if (row < rows1) blk[sub * 16 + r] = clamped_relu2(y[r], L.bf16_clamp);
                }
            }
            quant16x2_range(blk, std::min(32, rows1 - row_base), 1,
                            q_mid1.data() + (size_t) j * (size_t) eh_pad + (size_t) b * 32u,
                            q_mid2.data() + (size_t) j * (size_t) eh_pad + (size_t) b * 32u,
                            sc_mid1.data() + (size_t) j * (size_t) mid_chunks + (size_t) b,
                            sc_mid2.data() + (size_t) j * (size_t) mid_chunks + (size_t) b);
        }
        if (nt > 1) bar.wait();

        // Phase 2: every job's W2 strips; each job writes its own weighted output buffer.
        const int64_t rows2 = w2.rows;
        const int64_t chunks2 = w2.chunks;
        const int strips2 = (int) w2.strips;
        const int total_strips = L.num_jobs * strips2;
        const int s0 = (int) ((int64_t) tid * total_strips / nt);
        const int s1 = (int) ((int64_t) (tid + 1) * total_strips / nt);
        for (int g = s0; g < s1; ++g) {
            const int j = g / strips2;
            const int s = g % strips2;
            const uint8_t* w2buf = L.jobs[j].rec + w1_bytes;
            float y[16];
            dpwssd_strip(w2buf + w2.low_codes_off + (size_t) s * (size_t) chunks2 * 256u,
                         w2buf + w2.scales_off + (size_t) s * (size_t) chunks2 * 16u, (int) chunks2,
                         q_mid1.data() + (size_t) j * (size_t) eh_pad,
                         q_mid2.data() + (size_t) j * (size_t) eh_pad,
                         sc_mid1.data() + (size_t) j * (size_t) mid_chunks,
                         sc_mid2.data() + (size_t) j * (size_t) mid_chunks, L.jobs[j].route_weight, y);
            const int64_t r0 = (int64_t) s * 16;
            const int nr = (int) std::min<int64_t>(16, rows2 - r0);
            float* out = out_jobs.data() + (size_t) j * (size_t) ld + (size_t) r0;
            for (int r = 0; r < nr; ++r) out[r] = y[r];
        }
    }

    void run_la_worker(int tid) {
        const int E = la_E;
        const int H = la_H;
        const int e0 = (int) ((int64_t) tid * E / nt);
        const int e1 = (int) ((int64_t) (tid + 1) * E / nt);
        const bool vec = isa().avx2 && isa().fma;
        for (int e = e0; e < e1; ++e) {
            const uint16_t* w = la_gate + (size_t) e * (size_t) H;
#if SLENDER_NC_X86_INTRINSICS
            const float dot = vec ? dot_bf16_avx2(w, la_h, H) : dot_bf16_scalar(w, la_h, H);
#else
            const float dot = dot_bf16_scalar(w, la_h, H);
#endif
            la_scores[(size_t) e] = 1.0f / (1.0f + std::exp(-dot)) + la_bias[e];
        }
    }

    void worker_loop(int tid) {
        uint64_t seen = 0;
        for (;;) {
            uint64_t cur = epoch.load(std::memory_order_acquire);
            while (cur == seen) {
#if defined(_MSC_VER)
                _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
                __builtin_ia32_pause();
#endif
                cur = epoch.load(std::memory_order_acquire);
            }
            if (stop.load(std::memory_order_acquire)) break;
            seen = cur;
            if (task_kind.load(std::memory_order_relaxed) == 1) {
                run_la_worker(tid);
            } else {
                run_worker(tid);
            }
            done.fetch_add(1, std::memory_order_release);
        }
    }

    void run_lookahead(const uint16_t* gate, const float* bias, const float* h_sc, int num_experts, int hidden,
                       int K, int32_t* out_ids) {
        if (gate == nullptr || bias == nullptr || h_sc == nullptr || out_ids == nullptr || num_experts <= 0 ||
            hidden <= 0 || K <= 0) {
            return;
        }
        K = std::min(std::min(K, 64), num_experts);
        la_gate = gate;
        la_bias = bias;
        la_h = h_sc;
        la_E = num_experts;
        la_H = hidden;
        if ((int) la_scores.size() < num_experts) la_scores.resize((size_t) num_experts);
        task_kind.store(1, std::memory_order_relaxed);
        done.store(0, std::memory_order_relaxed);
        epoch.fetch_add(1, std::memory_order_release);
        run_la_worker(0);
        while (done.load(std::memory_order_acquire) < nt - 1) {
#if defined(_MSC_VER)
            _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
        }
        // Same top-K selection (visit ascending expert id, strict '>' -> lower id wins ties) as nc_lookahead_topk_bf16.
        float best[64];
        int bid[64];
        int n = 0;
        for (int e = 0; e < num_experts; ++e) {
            const float s = la_scores[(size_t) e];
            if (n == K && !(s > best[K - 1])) continue;
            int pos = (n < K) ? n : K - 1;
            if (n < K) ++n;
            while (pos > 0 && s > best[pos - 1]) {
                best[pos] = best[pos - 1];
                bid[pos] = bid[pos - 1];
                --pos;
            }
            best[pos] = s;
            bid[pos] = e;
        }
        for (int i = 0; i < K; ++i) out_ids[i] = (i < n) ? bid[i] : 0;
    }

    void run_layer(const NcCpuExpertJob* jobs, int num_jobs, const slender::kernels::StripLayout& w1,
                   const slender::kernels::StripLayout& w2, const float* x_latent, bool bf16_clamp, float* out_sum) {
        if (jobs == nullptr || num_jobs <= 0 || x_latent == nullptr || out_sum == nullptr) return;
        num_jobs = std::min(num_jobs, kMaxJobs);
        if (w1.rows <= 0 || w1.cols <= 0 || w1.chunks <= 0 || w2.rows <= 0 || w2.rows % 16 != 0 || w2.chunks <= 0 ||
            w2.cols != w1.rows) {
            return;
        }
        const int nch_latent = (int) w1.chunks;
        ensure_scratch(w1, w2, num_jobs, nch_latent);
        quant16x2_range(x_latent, (int) w1.cols, nch_latent, q_latent1.data(), q_latent2.data(), sc_latent1.data(),
                        sc_latent2.data());
        layer.jobs = jobs;
        layer.num_jobs = num_jobs;
        layer.w1 = &w1;
        layer.w2 = &w2;
        layer.q_latent1 = q_latent1.data();
        layer.q_latent2 = q_latent2.data();
        layer.sc_latent1 = sc_latent1.data();
        layer.sc_latent2 = sc_latent2.data();
        layer.bf16_clamp = bf16_clamp;
        task_kind.store(0, std::memory_order_relaxed);
        done.store(0, std::memory_order_relaxed);
        const uintptr_t prev = pin_main_thread(cpus[0]);
        epoch.fetch_add(1, std::memory_order_release);
        run_worker(0);
        while (done.load(std::memory_order_acquire) < nt - 1) {
#if defined(_MSC_VER)
            _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
        }
        restore_main_thread(prev);
        // Sum per-job weighted outputs in job (rising k) order; out_sum may be mapped pinned host memory.
        for (int r = 0; r < ld; ++r) {
            float s = 0.0f;
            for (int j = 0; j < num_jobs; ++j) s += out_jobs[(size_t) j * (size_t) ld + (size_t) r];
            out_sum[r] = s;
        }
    }
};

NcCpuExpertPool::NcCpuExpertPool(int num_threads) {
    std::vector<int> cpus = detect_p_cores();
    int nt = num_threads;
    if (nt <= 0) nt = (int) cpus.size();
    nt = std::max(1, std::min(nt, (int) cpus.size()));
    if ((int) cpus.size() < nt) {
        cpus.resize((size_t) nt);
        for (int i = 0; i < nt; ++i) cpus[(size_t) i] = i;
    }
    cpus.resize((size_t) nt);
    impl_ = std::make_unique<Impl>(std::move(cpus), nt);
}

NcCpuExpertPool::~NcCpuExpertPool() = default;

int NcCpuExpertPool::num_threads() const { return impl_ ? impl_->nt : 0; }

bool NcCpuExpertPool::avx_vnni() const { return isa().avxvnni; }

void NcCpuExpertPool::run_layer_col4_vpdpwssd(const NcCpuExpertJob* jobs, int num_jobs,
                                              const slender::kernels::StripLayout& w1_layout,
                                              const slender::kernels::StripLayout& w2_layout, const float* x_latent,
                                              bool bf16_clamp, float* out_sum) {
    if (!impl_) return;
    impl_->run_layer(jobs, num_jobs, w1_layout, w2_layout, x_latent, bf16_clamp, out_sum);
}

void NcCpuExpertPool::run_expert_col4_vpdpwssd(const uint8_t* rec, const slender::kernels::StripLayout& w1_layout,
                                               const slender::kernels::StripLayout& w2_layout, const float* x_latent,
                                               bool bf16_clamp, float* out_latent) {
    if (!impl_ || rec == nullptr) return;
    NcCpuExpertJob job;
    job.rec = rec;
    job.route_weight = 1.0f;
    impl_->run_layer(&job, 1, w1_layout, w2_layout, x_latent, bf16_clamp, out_latent);
}

void NcCpuExpertPool::lookahead_topk_bf16(const uint16_t* gate_bf16, const float* bias, const float* h_sc,
                                          int num_experts, int hidden, int K, int32_t* out_ids) {
    if (!impl_) {
        nc_lookahead_topk_bf16(gate_bf16, bias, h_sc, num_experts, hidden, K, out_ids);
        return;
    }
    impl_->run_lookahead(gate_bf16, bias, h_sc, num_experts, hidden, K, out_ids);
}

// ---- lookahead: zero-shot next-router top-K -------------------------------------------------------------------

void nc_lookahead_topk_bf16(const uint16_t* gate_bf16, const float* bias, const float* h_sc, int num_experts,
                            int hidden, int K, int32_t* out_ids) {
    if (gate_bf16 == nullptr || bias == nullptr || h_sc == nullptr || out_ids == nullptr || num_experts <= 0 ||
        hidden <= 0 || K <= 0) {
        return;
    }
    K = std::min(std::min(K, 64), num_experts);
    float best[64];
    int bid[64];
    int n = 0;
    const bool vec = isa().avx2 && isa().fma;
    for (int e = 0; e < num_experts; ++e) {
        const uint16_t* w = gate_bf16 + (size_t) e * (size_t) hidden;
#if SLENDER_NC_X86_INTRINSICS
        const float dot = vec ? dot_bf16_avx2(w, h_sc, hidden) : dot_bf16_scalar(w, h_sc, hidden);
#else
        const float dot = dot_bf16_scalar(w, h_sc, hidden);
#endif
        // sigmoid + bias, same scoring as the model router (routed_scale is a monotone factor and does not change
        // ranking); ties keep the lower expert id because experts are visited in ascending order with strict '>'.
        const float s = 1.0f / (1.0f + std::exp(-dot)) + bias[e];
        if (n == K && !(s > best[K - 1])) continue;
        int pos = (n < K) ? n : K - 1;
        if (n < K) ++n;
        while (pos > 0 && s > best[pos - 1]) {
            best[pos] = best[pos - 1];
            bid[pos] = bid[pos - 1];
            --pos;
        }
        best[pos] = s;
        bid[pos] = e;
    }
    for (int i = 0; i < K; ++i) out_ids[i] = (i < n) ? bid[i] : 0;
}

}  // namespace slender::nemochonk
