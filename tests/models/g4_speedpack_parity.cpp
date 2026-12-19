// tests/models/g4_speedpack_parity.cpp - Unit parity & microbenchmark suite for the Gemma 4 26B-A4B Speed Pack:
//   1. Multi-token shared-KV global k_eq_v attention (NQ=4 vs NQ=1 / NQ=2 / FP64 oracle across F16, Fp8, Q8_0, F32)
//      + 32K / 64K standalone microbenchmark (NQ=4 vs 2x NQ=2).
//   2. Q4_0 Gemma 4 MTP GEMV (single + fused Pair+GeGLU + 65K draft head) vs CPU Q4_0 FP64 oracle + VRAM reduction check.
//   3. G4Tier ADAPT_FETCH=2 async copy_stream SLRU state machine (high-nt priority, zero-race inflight/commit/evict,
//      and borrow_slru_arena interaction).
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "models/gemma4/g4_common.hpp"
#include "models/gemma4/g4_fast.hpp"
#include "models/gemma4/g4_kv.hpp"
#include "models/gemma4/g4_mtp.hpp"
#include "models/gemma4/g4_tier.hpp"

namespace {

using namespace slender::models::gemma4;

#define TCK(call)                                                                                                      \
    do {                                                                                                               \
        const cudaError_t _e = (call);                                                                                 \
        if (_e != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "FAIL: %s failed: %s (%s:%d)\n", #call, cudaGetErrorString(_e), __FILE__, __LINE__);  \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

uint16_t host_f32_to_f16(float f) {
    uint32_t x = 0u;
    std::memcpy(&x, &f, sizeof(float));
    const uint16_t sign = (uint16_t) ((x >> 16) & 0x8000u);
    const uint32_t exp = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) return (uint16_t) (sign | (mant ? 0x7E00u : 0x7C00u));
    const int e = (int) exp - 127 + 15;
    if (e >= 31) return (uint16_t) (sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return sign;
        const uint32_t m = mant | 0x800000u;
        const int shift = 14 - e;
        const uint32_t rb = 1u << (shift - 1);
        const uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t h = m >> shift;
        if (rem > rb || (rem == rb && (h & 1u) != 0u)) ++h;
        return (uint16_t) (sign | (uint16_t) h);
    }
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t h = ((uint32_t) e << 10) | (mant >> 13);
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u)) ++h;
    return (uint16_t) (sign | (uint16_t) h);
}

float host_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31;
    uint32_t exp = (uint32_t) ((h >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t) (h & 0x3FFu);
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 127u - 14u;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

// Host FP8 E4M3 (finite, bias 7, max 448) encode/decode for exact synthetic KV oracle
uint8_t host_f32_to_fp8_e4m3(float f) {
    const uint8_t sign = (f < 0.0f) ? 0x80u : 0x00u;
    float a = std::fabs(f);
    if (a >= 448.0f) return (uint8_t) (sign | 0x7Eu);
    if (a < 0.0009765625f) return sign;  // < 2^-10
    int exp = 0;
    float mant = std::frexp(a, &exp);  // a = mant * 2^exp, mant in [0.5, 1)
    int e = exp - 1 + 7;               // biased exponent
    if (e <= 0) {
        int m = (int) std::lrint(a * 512.0f);  // 2^9 = 512 (subnormal step = 2^-9)
        if (m <= 0) return sign;
        if (m >= 8) return (uint8_t) (sign | (1u << 3));
        return (uint8_t) (sign | (uint8_t) m);
    }
    int m = (int) std::lrint((mant * 2.0f - 1.0f) * 8.0f);
    if (m == 8) {
        m = 0;
        ++e;
    }
    if (e > 15 || (e == 15 && m >= 7)) return (uint8_t) (sign | 0x7Eu);
    return (uint8_t) (sign | (uint8_t) ((e << 3) | m));
}

float host_fp8_e4m3_to_f32(uint8_t b) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const int e = (int) ((b >> 3) & 0x0Fu);
    const int m = (int) (b & 0x07u);
    if (e == 0) return sign * ((float) m / 512.0f);
    if (e == 15 && m == 7) return 0.0f;
    return sign * std::ldexp(1.0f + (float) m / 8.0f, e - 7);
}

// Fill host KV buffer for `KvType` and also write back the exact dequantized FP32 values into `deq_v`
void pack_kv_host(KvType t, const std::vector<float>& src_v, int n_kv, int cap, int D,
                  std::vector<uint8_t>& raw, std::vector<float>& deq_v) {
    const size_t rb = kv_row_bytes(t, D);
    raw.assign((size_t) n_kv * (size_t) cap * rb, 0u);
    deq_v.assign(src_v.size(), 0.0f);
    for (int h = 0; h < n_kv; ++h) {
        for (int p = 0; p < cap; ++p) {
            const size_t row = (size_t) h * (size_t) cap + (size_t) p;
            const float* s = src_v.data() + row * (size_t) D;
            float* d_out = deq_v.data() + row * (size_t) D;
            uint8_t* dst = raw.data() + row * rb;
            if (t == KvType::F32) {
                std::memcpy(dst, s, (size_t) D * sizeof(float));
                std::memcpy(d_out, s, (size_t) D * sizeof(float));
            } else if (t == KvType::F16) {
                uint16_t* hp = reinterpret_cast<uint16_t*>(dst);
                for (int i = 0; i < D; ++i) {
                    hp[i] = host_f32_to_f16(s[i]);
                    d_out[i] = host_f16_to_f32(hp[i]);
                }
            } else if (t == KvType::Fp8) {
                for (int i = 0; i < D; ++i) {
                    dst[i] = host_f32_to_fp8_e4m3(s[i]);
                    d_out[i] = host_fp8_e4m3_to_f32(dst[i]);
                }
            } else {
                const int nb = D / kQ8Block;
                for (int b = 0; b < nb; ++b) {
                    float amax = 0.0f;
                    for (int i = 0; i < kQ8Block; ++i) amax = (std::max)(amax, std::fabs(s[b * 32 + i]));
                    const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
                    const uint16_t sch = host_f32_to_f16(sc);
                    const float sc_f = host_f16_to_f32(sch);
                    const float isc = sc_f > 0.0f ? (1.0f / sc_f) : 0.0f;
                    uint8_t* bp = dst + (size_t) b * kQ8BlockBytes;
                    bp[0] = (uint8_t) (sch & 0xFFu);
                    bp[1] = (uint8_t) (sch >> 8);
                    for (int i = 0; i < kQ8Block; ++i) {
                        const int q = (std::min)(127, (std::max)(-127, (int) std::lrint(s[b * 32 + i] * isc)));
                        bp[2 + i] = (uint8_t) (int8_t) q;
                        d_out[b * 32 + i] = sc_f * (float) q;
                    }
                }
            }
        }
    }
}

// Exact FP64 CPU reference for global k_eq_v attention over causal range [0 .. pos0 + t]
void ref_global_keqv_fp64(const std::vector<float>& deq_v, const std::vector<float>& q,
                          const std::vector<float>& k_norm, const std::vector<float>& rope_factors,
                          int n_head, int n_kv, int D, int cap, int pos0, int T, std::vector<float>& out) {
    const int gqa = n_head / n_kv;
    const int n_pairs = 64;
    std::vector<double> freqs((size_t) n_pairs);
    for (int p = 0; p < n_pairs; ++p) {
        freqs[(size_t) p] = std::pow(1e6, -2.0 * (double) p / (double) D) / (double) rope_factors[(size_t) p];
    }
    out.assign((size_t) T * (size_t) n_head * (size_t) D, 0.0f);
    for (int t = 0; t < T; ++t) {
        const int n_keys = pos0 + t + 1;
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / gqa;
            const float* qt = q.data() + ((size_t) t * (size_t) n_head + (size_t) h) * (size_t) D;
            std::vector<double> scores((size_t) n_keys, 0.0);
            double mx = -1e300;
            for (int j = 0; j < n_keys; ++j) {
                const float* vj = deq_v.data() + ((size_t) kvh * (size_t) cap + (size_t) j) * (size_t) D;
                double dot = 0.0;
                for (int p = 0; p < n_pairs; ++p) {
                    const double th = (double) j * freqs[(size_t) p];
                    const double cs = std::cos(th), sn = std::sin(th);
                    const double a0 = (double) vj[p] * (double) k_norm[(size_t) p];
                    const double b0 = (double) vj[p + 256] * (double) k_norm[(size_t) (p + 256)];
                    const double ka = a0 * cs - b0 * sn;
                    const double kb = a0 * sn + b0 * cs;
                    dot += (double) qt[p] * ka + (double) qt[p + 256] * kb;
                }
                for (int d = n_pairs; d < 256; ++d) {
                    dot += (double) qt[d] * ((double) vj[d] * (double) k_norm[(size_t) d]);
                    dot += (double) qt[d + 256] * ((double) vj[d + 256] * (double) k_norm[(size_t) (d + 256)]);
                }
                scores[(size_t) j] = dot;
                if (dot > mx) mx = dot;
            }
            double sum = 0.0;
            std::vector<double> acc((size_t) D, 0.0);
            for (int j = 0; j < n_keys; ++j) {
                const double w = std::exp(scores[(size_t) j] - mx);
                sum += w;
                const float* vj = deq_v.data() + ((size_t) kvh * (size_t) cap + (size_t) j) * (size_t) D;
                for (int d = 0; d < D; ++d) acc[(size_t) d] += w * (double) vj[d];
            }
            float* oh = out.data() + ((size_t) t * (size_t) n_head + (size_t) h) * (size_t) D;
            for (int d = 0; d < D; ++d) oh[d] = (float) (acc[(size_t) d] / sum);
        }
    }
}

bool test_global_attn_nq4_parity() {
    std::printf("[Test 1] Multi-Token Shared-KV Global Attention (NQ=3,4,5,7 vs NQ=1 / NQ=2 / FP64 oracle)\n");
    constexpr int n_head = 16;
    constexpr int n_kv = 2;
    constexpr int D = 512;
    constexpr int pos0 = 517;   // non-tile-aligned context to test boundary & causal masking thoroughly
    constexpr int max_T = 7;
    constexpr int cap = pos0 + max_T + 8;

    std::mt19937 rng(20260401);
    std::normal_distribution<float> nd(0.0f, 0.15f);
    std::uniform_real_distribution<float> ud(0.6f, 1.4f);

    std::vector<float> h_v((size_t) n_kv * (size_t) cap * (size_t) D);
    for (float& x : h_v) x = nd(rng);
    std::vector<float> h_q((size_t) max_T * (size_t) n_head * (size_t) D);
    for (float& x : h_q) x = nd(rng);
    std::vector<float> h_kn((size_t) D);
    for (float& x : h_kn) x = ud(rng);
    std::vector<float> h_rf(256, 1e30f);
    for (int i = 0; i < 64; ++i) h_rf[(size_t) i] = 1.0f;

    G4Rope rope;
    rope.n_rot = D;
    rope.base = 1e6f;
    rope.factor = h_rf.data();
    rope.n_factor = 256;
    rope.pairs_from_n_rot = false;
    gpu::G4RopeTab rtab = gpu::rope_tab_build(rope, cap);

    float *d_q = nullptr, *d_kn = nullptr, *d_out_nq4 = nullptr, *d_out_nq2 = nullptr, *d_out_nq1 = nullptr;
    float* d_part = nullptr;
    TCK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    TCK(cudaMalloc(&d_kn, h_kn.size() * sizeof(float)));
    TCK(cudaMalloc(&d_out_nq4, h_q.size() * sizeof(float)));
    TCK(cudaMalloc(&d_out_nq2, h_q.size() * sizeof(float)));
    TCK(cudaMalloc(&d_out_nq1, h_q.size() * sizeof(float)));
    TCK(cudaMalloc(&d_part, (size_t) max_T * (size_t) n_head * (size_t) gpu::kMaxFlashSplits * (size_t) (D + 2) * sizeof(float)));
    TCK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    TCK(cudaMemcpy(d_kn, h_kn.data(), h_kn.size() * sizeof(float), cudaMemcpyHostToDevice));

    cudaStream_t st = nullptr;
    TCK(cudaStreamCreate(&st));

    const KvType types[] = {KvType::F16, KvType::Fp8, KvType::Q8_0, KvType::F32};
    const int Ts[] = {3, 4, 5, 7};
    bool ok = true;

    for (KvType kt : types) {
        std::vector<uint8_t> raw_kv;
        std::vector<float> deq_v;
        pack_kv_host(kt, h_v, n_kv, cap, D, raw_kv, deq_v);

        void* d_kv = nullptr;
        TCK(cudaMalloc(&d_kv, raw_kv.size()));
        TCK(cudaMemcpy(d_kv, raw_kv.data(), raw_kv.size(), cudaMemcpyHostToDevice));

        G4KvLayer kv;
        kv.n_kv = n_kv;
        kv.hd = D;
        kv.cap = cap;
        kv.ring = false;
        kv.k = nullptr;
        kv.v = d_kv;
        kv.type = kt;

        std::vector<float> ref_fp64;
        ref_global_keqv_fp64(deq_v, h_q, h_kn, h_rf, n_head, n_kv, D, cap, pos0, max_T, ref_fp64);

        // Compute NQ=1 reference on GPU for all max_T tokens
        for (int t = 0; t < max_T; ++t) {
            gpu::attn_flash_global_keqv_dev(
                kv, d_q + (size_t) t * (size_t) n_head * (size_t) D, d_kn, rtab,
                d_out_nq1 + (size_t) t * (size_t) n_head * (size_t) D, d_part,
                n_head, D, nullptr, pos0 + t, pos0 + t + 1, st);
        }
        TCK(cudaStreamSynchronize(st));
        std::vector<float> h_out_nq1(h_q.size());
        TCK(cudaMemcpy(h_out_nq1.data(), d_out_nq1, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost));

        for (int T : Ts) {
            const size_t elems = (size_t) T * (size_t) n_head * (size_t) D;
            // NQ=4 (default ON)
            set_env_var("SLENDER_G4_GLOBAL_NQ4", "1");
            TCK(cudaMemsetAsync(d_out_nq4, 0, elems * sizeof(float), st));
            gpu::attn_flash_global_keqv_batch(kv, d_q, d_kn, rtab, d_out_nq4, d_part, n_head, D, pos0, T, st);

            // NQ=2 (opt-out)
            set_env_var("SLENDER_G4_GLOBAL_NQ4", "0");
            TCK(cudaMemsetAsync(d_out_nq2, 0, elems * sizeof(float), st));
            gpu::attn_flash_global_keqv_batch(kv, d_q, d_kn, rtab, d_out_nq2, d_part, n_head, D, pos0, T, st);
            TCK(cudaStreamSynchronize(st));

            std::vector<float> h_nq4(elems), h_nq2(elems);
            TCK(cudaMemcpy(h_nq4.data(), d_out_nq4, elems * sizeof(float), cudaMemcpyDeviceToHost));
            TCK(cudaMemcpy(h_nq2.data(), d_out_nq2, elems * sizeof(float), cudaMemcpyDeviceToHost));

            float max_vs_fp64 = 0.0f, max_vs_nq1 = 0.0f, max_vs_nq2 = 0.0f;
            for (size_t i = 0; i < elems; ++i) {
                if (!std::isfinite(h_nq4[i])) {
                    std::fprintf(stderr, "  FAIL: non-finite output for kv=%s T=%d at %zu\n", kv_name(kt), T, i);
                    ok = false;
                    break;
                }
                max_vs_fp64 = (std::max)(max_vs_fp64, std::fabs(h_nq4[i] - ref_fp64[i]));
                max_vs_nq1 = (std::max)(max_vs_nq1, std::fabs(h_nq4[i] - h_out_nq1[i]));
                max_vs_nq2 = (std::max)(max_vs_nq2, std::fabs(h_nq4[i] - h_nq2[i]));
            }
            const bool pass = (max_vs_fp64 < 1e-3f) && (max_vs_nq1 < 1e-3f) && (max_vs_nq2 < 1e-3f);
            std::printf("  kv=%-4s T=%d : max_abs(vs_fp64)=%.3e  max_abs(vs_nq1)=%.3e  max_abs(vs_nq2)=%.3e  [%s]\n",
                        kv_name(kt), T, max_vs_fp64, max_vs_nq1, max_vs_nq2, pass ? "PASS" : "FAIL");
            if (!pass) ok = false;
        }
        TCK(cudaFree(d_kv));
    }

    set_env_var("SLENDER_G4_GLOBAL_NQ4", "1");
    TCK(cudaStreamDestroy(st));
    TCK(cudaFree(d_part));
    TCK(cudaFree(d_out_nq1));
    TCK(cudaFree(d_out_nq2));
    TCK(cudaFree(d_out_nq4));
    TCK(cudaFree(d_kn));
    TCK(cudaFree(d_q));
    gpu::rope_tab_free(rtab);
    return ok;
}

void bench_global_attn_nq4() {
    std::printf("[Bench 1] Global k_eq_v Shared-KV Microbenchmark (NQ=4 vs NQ=2 at 32K & 64K ctx)\n");
    constexpr int n_head = 16;
    constexpr int n_kv = 2;
    constexpr int D = 512;
    constexpr int cap = 131072;
    constexpr int max_T = 5;

    std::vector<float> h_rf(256, 1e30f);
    for (int i = 0; i < 64; ++i) h_rf[(size_t) i] = 1.0f;
    G4Rope rope{D, 1e6f, h_rf.data(), 256, false};
    gpu::G4RopeTab rtab = gpu::rope_tab_build(rope, cap);

    float *d_q = nullptr, *d_kn = nullptr, *d_out = nullptr, *d_part = nullptr;
    TCK(cudaMalloc(&d_q, (size_t) max_T * (size_t) n_head * (size_t) D * sizeof(float)));
    TCK(cudaMalloc(&d_kn, (size_t) D * sizeof(float)));
    TCK(cudaMalloc(&d_out, (size_t) max_T * (size_t) n_head * (size_t) D * sizeof(float)));
    TCK(cudaMalloc(&d_part, (size_t) max_T * (size_t) n_head * (size_t) gpu::kMaxFlashSplits * (size_t) (D + 2) * sizeof(float)));
    TCK(cudaMemset(d_q, 0, (size_t) max_T * (size_t) n_head * (size_t) D * sizeof(float)));
    std::vector<float> h_kn((size_t) D, 1.0f);
    TCK(cudaMemcpy(d_kn, h_kn.data(), (size_t) D * sizeof(float), cudaMemcpyHostToDevice));

    cudaStream_t st = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    TCK(cudaStreamCreate(&st));
    TCK(cudaEventCreate(&ev0));
    TCK(cudaEventCreate(&ev1));

    const KvType types[] = {KvType::Q8_0, KvType::Fp8, KvType::F16};
    const int ctxs[] = {32768, 65500, 131000};
    const int Ts[] = {4, 5};
    constexpr int kWarm = 5, kIters = 40;

    for (KvType kt : types) {
        const size_t nb = (size_t) n_kv * (size_t) cap * kv_row_bytes(kt, D);
        void* d_kv = nullptr;
        TCK(cudaMalloc(&d_kv, nb));
        TCK(cudaMemset(d_kv, 0, nb));
        G4KvLayer kv{n_kv, D, cap, false, nullptr, d_kv, kt};

        for (int pos0 : ctxs) {
            for (int T : Ts) {
                auto time_ms = [&](const char* env_val) -> float {
                    set_env_var("SLENDER_G4_GLOBAL_NQ4", env_val);
                    for (int i = 0; i < kWarm; ++i) {
                        gpu::attn_flash_global_keqv_batch(kv, d_q, d_kn, rtab, d_out, d_part, n_head, D, pos0, T, st);
                    }
                    TCK(cudaEventRecord(ev0, st));
                    for (int i = 0; i < kIters; ++i) {
                        gpu::attn_flash_global_keqv_batch(kv, d_q, d_kn, rtab, d_out, d_part, n_head, D, pos0, T, st);
                    }
                    TCK(cudaEventRecord(ev1, st));
                    TCK(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    TCK(cudaEventElapsedTime(&ms, ev0, ev1));
                    return ms / (float) kIters;
                };
                const float ms_nq2 = time_ms("0");
                const float ms_nq4 = time_ms("1");
                std::printf("  kv=%-4s ctx=%5d T=%d : NQ=2 %.3f ms  ->  NQ=4 %.3f ms  (%.2fx speedup)\n",
                            kv_name(kt), pos0, T, ms_nq2, ms_nq4, ms_nq2 / (std::max)(1e-6f, ms_nq4));
            }
        }
        TCK(cudaFree(d_kv));
    }
    set_env_var("SLENDER_G4_GLOBAL_NQ4", "1");
    TCK(cudaEventDestroy(ev1));
    TCK(cudaEventDestroy(ev0));
    TCK(cudaStreamDestroy(st));
    TCK(cudaFree(d_part));
    TCK(cudaFree(d_out));
    TCK(cudaFree(d_kn));
    TCK(cudaFree(d_q));
    gpu::rope_tab_free(rtab);
}

bool test_mtp_q4_gemv_parity() {
    std::printf("[Test 2] Gemma 4 Q4_0 MTP GEMV Parity (Single + Fused Pair+GeGLU + 65K Head + VRAM Savings)\n");
    std::mt19937 rng(20260402);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    struct Shape {
        const char* name;
        int n_in;
        int n_out;
        bool pair_geglu;
    };
    const Shape shapes[] = {
        {"pre_projection", 5632, 1024, false},
        {"ffn_gate_up_geglu", 1024, 4096, true},
        {"post_projection", 1024, 2816, false},
        {"draft_lm_head_65k", 1024, 65536, false},
    };

    cudaStream_t st = nullptr;
    TCK(cudaStreamCreate(&st));
    bool ok = true;
    size_t total_q8_bytes = 0;
    size_t total_q4_bytes = 0;

    for (const Shape& sh : shapes) {
        const size_t q4_rb = (size_t) (sh.n_in / 32) * 18u;
        const size_t q8_rb = (size_t) (sh.n_in / 32) * 34u;
        const size_t w_bytes = (size_t) sh.n_out * q4_rb;
        total_q8_bytes += (size_t) sh.n_out * q8_rb * (sh.pair_geglu ? 2u : 1u);
        total_q4_bytes += w_bytes * (sh.pair_geglu ? 2u : 1u);

        std::vector<float> h_x((size_t) sh.n_in);
        for (float& v : h_x) v = nd(rng);

        std::vector<float> h_w0_f((size_t) sh.n_out * (size_t) sh.n_in);
        for (float& v : h_w0_f) v = nd(rng);
        std::vector<uint8_t> h_w0_q4(w_bytes);
        g4_mtp_quantize_q4_0(h_w0_f.data(), h_w0_q4.data(), sh.n_in, sh.n_out);
        std::vector<float> h_w0_deq(h_w0_f.size());
        g4_mtp_dequantize_q4_0(h_w0_q4.data(), h_w0_deq.data(), sh.n_in, sh.n_out);

        std::vector<uint8_t> h_w1_q4;
        std::vector<float> h_w1_deq;
        if (sh.pair_geglu) {
            std::vector<float> h_w1_f((size_t) sh.n_out * (size_t) sh.n_in);
            for (float& v : h_w1_f) v = nd(rng);
            h_w1_q4.resize(w_bytes);
            g4_mtp_quantize_q4_0(h_w1_f.data(), h_w1_q4.data(), sh.n_in, sh.n_out);
            h_w1_deq.resize(h_w1_f.size());
            g4_mtp_dequantize_q4_0(h_w1_q4.data(), h_w1_deq.data(), sh.n_in, sh.n_out);
        }

        // Exact CPU FP64 reference over the exact Q4_0 weights
        std::vector<float> ref((size_t) sh.n_out, 0.0f);
        for (int r = 0; r < sh.n_out; ++r) {
            const float* w0r = h_w0_deq.data() + (size_t) r * (size_t) sh.n_in;
            double a0 = 0.0;
            for (int c = 0; c < sh.n_in; ++c) a0 += (double) w0r[c] * (double) h_x[(size_t) c];
            if (sh.pair_geglu) {
                const float* w1r = h_w1_deq.data() + (size_t) r * (size_t) sh.n_in;
                double a1 = 0.0;
                for (int c = 0; c < sh.n_in; ++c) a1 += (double) w1r[c] * (double) h_x[(size_t) c];
                ref[(size_t) r] = gelu_tanh((float) a0) * (float) a1;
            } else {
                ref[(size_t) r] = (float) a0;
            }
        }

        uint8_t *d_w0 = nullptr, *d_w1 = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        TCK(cudaMalloc(&d_w0, w_bytes));
        TCK(cudaMemcpy(d_w0, h_w0_q4.data(), w_bytes, cudaMemcpyHostToDevice));
        if (sh.pair_geglu) {
            TCK(cudaMalloc(&d_w1, w_bytes));
            TCK(cudaMemcpy(d_w1, h_w1_q4.data(), w_bytes, cudaMemcpyHostToDevice));
        }
        TCK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        TCK(cudaMalloc(&d_y, (size_t) sh.n_out * sizeof(float)));
        TCK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

        g4_mtp_gemv_q4_0(d_w0, d_w1, q4_rb, d_x, d_y, nullptr, sh.n_in, sh.n_out, sh.pair_geglu, sh.pair_geglu, st);
        TCK(cudaStreamSynchronize(st));

        std::vector<float> h_y((size_t) sh.n_out);
        TCK(cudaMemcpy(h_y.data(), d_y, (size_t) sh.n_out * sizeof(float), cudaMemcpyDeviceToHost));

        float max_abs = 0.0f;
        double sum_sq_err = 0.0, sum_sq_ref = 0.0;
        for (int r = 0; r < sh.n_out; ++r) {
            const float diff = std::fabs(h_y[(size_t) r] - ref[(size_t) r]);
            max_abs = (std::max)(max_abs, diff);
            sum_sq_err += (double) diff * (double) diff;
            sum_sq_ref += (double) ref[(size_t) r] * (double) ref[(size_t) r];
        }
        const double rel_l2 = std::sqrt(sum_sq_err / (std::max)(1e-30, sum_sq_ref));
        const bool pass = (rel_l2 < 1e-5) && (max_abs < 1e-3f);
        std::printf("  %-18s [%4d x %5d] : max_abs=%.3e  rel_l2=%.3e  [%s]\n",
                    sh.name, sh.n_in, sh.n_out, max_abs, rel_l2, pass ? "PASS" : "FAIL");
        if (!pass) ok = false;

        TCK(cudaFree(d_y));
        TCK(cudaFree(d_x));
        if (d_w1) TCK(cudaFree(d_w1));
        TCK(cudaFree(d_w0));
    }

    const double ratio = (double) total_q4_bytes / (double) total_q8_bytes;
    const bool size_ok = (std::fabs(ratio - (18.0 / 34.0)) < 1e-6);
    std::printf("  VRAM reduction (Q8_0 -> Q4_0): %.2f MiB -> %.2f MiB (ratio=%.4f, saved %.1f%%) [%s]\n",
                (double) total_q8_bytes / 1048576.0, (double) total_q4_bytes / 1048576.0, ratio,
                (1.0 - ratio) * 100.0, size_ok ? "PASS" : "FAIL");
    if (!size_ok) ok = false;

    TCK(cudaStreamDestroy(st));
    return ok;
}

bool test_adapt_fetch_slru_state_machine() {
    std::printf("[Test 3] G4Tier ADAPT_FETCH=2 Async SLRU State Machine & Zero-Race Verification\n");
    constexpr int n_layers = 4;
    constexpr int n_expert = 32;                    // 128 total experts (>64 so SLRU tail activates)
    constexpr size_t exp_bytes = (size_t) 64 << 10; // 64 KiB per expert
    std::vector<int> gu_type(n_layers, 12), d_type(n_layers, 12);
    std::vector<size_t> per_layer(n_layers, exp_bytes);

    // Budget for 80 resident experts (~72 core + ~8 SLRU slots, ~48 cold experts) with generous overhead headroom
    const size_t staging = 16u * exp_bytes;
    const size_t fake_reserve = (size_t) 64 << 20;
    const size_t fake_free = (size_t) 512 << 20;

    G4Tier tier;
    std::string err;
    if (!tier.open(n_layers, n_expert, 256, gu_type, d_type, per_layer, fake_free, fake_reserve, staging,
                   /*host_cap_gib=*/1.0, /*want_h=*/80, "none", err, /*enable_slru=*/true)) {
        std::fprintf(stderr, "  FAIL: G4Tier::open failed: %s\n", err.c_str());
        return false;
    }
    if (tier.slru_slots() <= 0 || tier.plan().cold <= 0) {
        std::fprintf(stderr, "  FAIL: expected slru_slots > 0 and cold > 0 (got slru=%d cold=%d)\n",
                     tier.slru_slots(), tier.plan().cold);
        return false;
    }

    // Populate every cold expert's pinned host blob with a unique verifiable byte pattern
    std::vector<std::pair<int, int>> cold_list;
    for (int l = 0; l < n_layers; ++l) {
        for (int e = 0; e < n_expert; ++e) {
            const G4TierSlot& sl = tier.slot(l, e);
            if (!sl.dev && sl.host) {
                const uint8_t pat = (uint8_t) (0xA0u ^ ((l & 7) << 4) ^ (e & 15));
                std::memset(const_cast<uint8_t*>(sl.host), pat, exp_bytes);
                cold_list.emplace_back(l, e);
            }
        }
    }

    cudaStream_t cs = nullptr, cp = nullptr;
    TCK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
    TCK(cudaStreamCreateWithFlags(&cp, cudaStreamNonBlocking));

    bool ok = true;
    // 1. Submit candidates where cold_list[2] has high nt=4 (should beat cold_list[0] with hits=2, nt=1!)
    std::vector<G4ColdCand> cands;
    cands.push_back({cold_list[0].first, cold_list[0].second, 2u, 1u});
    cands.push_back({cold_list[1].first, cold_list[1].second, 1u, 1u});
    cands.push_back({cold_list[2].first, cold_list[2].second, 2u, 4u});  // score = 2 * 8 = 16 -> #1 priority!

    const int launched = tier.adapt_start_fetch(cs, cp, cands, 1);
    if (launched != 1 || !tier.adapt_inflight()) {
        std::fprintf(stderr, "  FAIL: expected launched=1 & inflight=true (got %d, %d)\n",
                     launched, (int) tier.adapt_inflight());
        ok = false;
    }

    // While inflight, cold_list[2] MUST still be marked cold on host mirror & device table (zero race!)
    {
        const int l2 = cold_list[2].first, e2 = cold_list[2].second;
        uint8_t dev_cold = 0;
        TCK(cudaMemcpy(&dev_cold, tier.d_is_cold(l2) + e2, 1, cudaMemcpyDeviceToHost));
        if (tier.h_is_cold_pin(l2)[e2] != 1u || dev_cold != 1u || tier.slot(l2, e2).dev != nullptr) {
            std::fprintf(stderr, "  FAIL: inflight expert exposed prematurely before commit!\n");
            ok = false;
        }
    }

    // Commit and verify exact data bytes in VRAM + device table consistency!
    const int committed = tier.adapt_poll_commit(cs, /*force_sync=*/true);
    TCK(cudaStreamSynchronize(cs));
    if (committed != 1 || tier.adapt_inflight()) {
        std::fprintf(stderr, "  FAIL: expected committed=1 & inflight=false (got %d, %d)\n",
                     committed, (int) tier.adapt_inflight());
        ok = false;
    }
    {
        const int l2 = cold_list[2].first, e2 = cold_list[2].second;
        const G4TierSlot& sl = tier.slot(l2, e2);
        uint8_t dev_cold = 99;
        uint64_t dev_ptr = 0;
        TCK(cudaMemcpy(&dev_cold, tier.d_is_cold(l2) + e2, 1, cudaMemcpyDeviceToHost));
        TCK(cudaMemcpy(&dev_ptr, tier.d_slot_ptrs(l2) + e2, sizeof(uint64_t), cudaMemcpyDeviceToHost));
        std::vector<uint8_t> readback(exp_bytes, 0u);
        if (sl.dev) TCK(cudaMemcpy(readback.data(), sl.dev, exp_bytes, cudaMemcpyDeviceToHost));
        const uint8_t expect_pat = (uint8_t) (0xA0u ^ ((l2 & 7) << 4) ^ (e2 & 15));
        bool bytes_ok = (sl.dev != nullptr) && (dev_cold == 0u) && (dev_ptr == (uint64_t) sl.dev) &&
                        (tier.h_is_cold_pin(l2)[e2] == 0u);
        for (size_t i = 0; i < exp_bytes && bytes_ok; ++i) {
            if (readback[i] != expect_pat) bytes_ok = false;
        }
        if (!bytes_ok) {
            std::fprintf(stderr, "  FAIL: high-nt promoted expert (%d,%d) failed data/table verification!\n", l2, e2);
            ok = false;
        }
    }

    // 2. Fill remaining SLRU slots + trigger LRU eviction, verifying clean eviction & borrow_slru_arena safety
    for (size_t idx = 3; idx < cold_list.size() && idx < (size_t) (tier.slru_slots() + 5); ++idx) {
        std::vector<G4ColdCand> one = {{cold_list[idx].first, cold_list[idx].second, 4u, 2u}};
        tier.adapt_start_fetch(cs, cp, one, 1);
        tier.adapt_poll_commit(cs, /*force_sync=*/true);
        TCK(cudaStreamSynchronize(cs));
    }
    // Verify borrow_slru_arena while a fetch is actively inflight cleans up without crash/race
    if (cold_list.size() > 1) {
        std::vector<G4ColdCand> one = {{cold_list[0].first, cold_list[0].second, 5u, 3u}};
        tier.adapt_start_fetch(cs, cp, one, 1);
        void* bp = nullptr;
        size_t bb = 0;
        if (!tier.borrow_slru_arena(bp, bb, cs, cp) || !bp || bb == 0 || tier.adapt_inflight() || tier.slru_used() != 0) {
            std::fprintf(stderr, "  FAIL: borrow_slru_arena did not cleanly drain inflight adapt_fetch!\n");
            ok = false;
        }
        tier.return_slru_arena();
    }

    std::printf("  SLRU slots=%d  adapt_fetches=%lld  adapt_commits=%lld  [%s]\n",
                tier.slru_slots(), tier.adapt_fetches(), tier.adapt_commits(), ok ? "PASS" : "FAIL");
    TCK(cudaStreamDestroy(cp));
    TCK(cudaStreamDestroy(cs));
    return ok;
}

}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "g4_speedpack_parity: no CUDA device available\n");
        return 1;
    }
    cudaDeviceProp prop{};
    TCK(cudaGetDeviceProperties(&prop, 0));
    std::printf("g4_speedpack_parity: running on GPU 0 (%s, sm_%d%d, %.1f GiB)\n",
                prop.name, prop.major, prop.minor, (double) prop.totalGlobalMem / (double) (1ull << 30));

    bool ok = true;
    ok = test_global_attn_nq4_parity() && ok;
    bench_global_attn_nq4();
    ok = test_mtp_q4_gemv_parity() && ok;
    ok = test_adapt_fetch_slru_state_machine() && ok;

    std::printf("g4_speedpack_parity: %s\n", ok ? "ALL PASSED" : "FAILED");
    return ok ? 0 : 1;
}
