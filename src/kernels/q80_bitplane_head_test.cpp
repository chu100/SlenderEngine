// src/kernels/q80_bitplane_head_test.cpp
//
// Verifies 100.00% bit-exact (0-ULP) argmax and winning-logit agreement of the 2-stage Q8_0 bit-plane
// LM head against full native_q8_0_mmvq across N=2048 (Qwen4-35B-A3B) and N=2560 (Qwen3.8 Flash-Next),
// T=1..4, split/in-place/sidecar modes, random & spiky LLM distributions, exact ties, negative scales,
// and lossless pack/unpack round-trip, plus Stage-1 survivor counts and speedup benchmarks.
#include "slender/kernels/native_mmvq.hpp"
#include "slender/kernels/q80_bitplane_head.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

uint16_t f32_to_f16(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp = (u >> 23) & 0xFFu;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp == 0xFFu) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    const int32_t e = static_cast<int32_t>(exp) - 127 + 15;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int shift = 14 - e;
        const uint32_t r = (mant >> shift) + (((mant >> (shift - 1)) & 1u) &&
                           (((mant & ((1u << (shift - 1)) - 1u)) != 0u) || ((mant >> shift) & 1u)));
        return static_cast<uint16_t>(sign | r);
    }
    const uint32_t rb = (mant >> 12) & 1u;
    const uint32_t st = (mant & 0xFFFu) != 0u;
    uint32_t h = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
    if (rb && (st || (h & 1u))) ++h;
    return static_cast<uint16_t>(sign | h);
}

void quantize_q8_0_row(const float* x, int n_in, uint8_t* dst, bool allow_neg_scale = false) {
    const int nb = n_in / 32;
    for (int b = 0; b < nb; ++b) {
        const float* blk = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(blk[i]));
        float d = amax / 127.0f;
        if (allow_neg_scale && (b & 1)) d = -d;
        const float inv = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t* out = dst + b * 34;
        const uint16_t dh = f32_to_f16(d);
        std::memcpy(out, &dh, 2);
        for (int i = 0; i < 32; ++i) {
            const float v = blk[i] * inv;
            const int q = static_cast<int>(v >= 0.0f ? std::floor(v + 0.5f) : -std::floor(-v + 0.5f));
            out[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(std::max(-128, std::min(127, q))));
        }
    }
}

void fill_q8_0_matrix(std::vector<uint8_t>& w, int n_in, int n_out, uint64_t seed, bool neg_scales) {
    const int nb = n_in / 32;
    const size_t row_bytes = static_cast<size_t>(nb) * 34u;
    w.resize(static_cast<size_t>(n_out) * row_bytes);
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> qdist(-128, 127);
    std::uniform_real_distribution<float> ddist(2.0e-4f, 6.0e-4f);
    for (int r = 0; r < n_out; ++r) {
        uint8_t* row = w.data() + static_cast<size_t>(r) * row_bytes;
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = row + b * 34;
            float d = ddist(rng);
            if (neg_scales && ((r + b) & 7) == 0) d = -d;
            const uint16_t dh = f32_to_f16(d);
            std::memcpy(blk, &dh, 2);
            for (int i = 0; i < 32; ++i) {
                blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(qdist(rng)));
            }
        }
    }
}

void plant_spiky_rows(std::vector<uint8_t>& w, const std::vector<float>& x, int n_in, int n_out, int ncols) {
    const size_t row_bytes = static_cast<size_t>(n_in / 32) * 34u;
    std::vector<float> tmp(static_cast<size_t>(n_in));
    for (int c = 0; c < ncols; ++c) {
        const int target_row = (1337 + c * 4099) % n_out;
        const float* xc = x.data() + static_cast<size_t>(c) * n_in;
        for (int i = 0; i < n_in; ++i) tmp[i] = 0.032f * xc[i];
        quantize_q8_0_row(tmp.data(), n_in, w.data() + static_cast<size_t>(target_row) * row_bytes);
        // Add a runner-up row ~1% weaker to verify tight separation.
        const int runner_row = (target_row + 71) % n_out;
        for (int i = 0; i < n_in; ++i) tmp[i] = 0.0315f * xc[i];
        quantize_q8_0_row(tmp.data(), n_in, w.data() + static_cast<size_t>(runner_row) * row_bytes);
    }
}

void ref_argmax(const float* y_host, int n_out, int ncols, std::vector<int32_t>& ids, std::vector<float>& vals) {
    ids.resize(static_cast<size_t>(ncols));
    vals.resize(static_cast<size_t>(ncols));
    for (int c = 0; c < ncols; ++c) {
        const float* col = y_host + static_cast<size_t>(c) * n_out;
        int32_t best_i = 0;
        float best_v = -std::numeric_limits<float>::infinity();
        bool have = false;
        for (int r = 0; r < n_out; ++r) {
            const float v = col[r];
            if (std::isnan(v)) continue;
            if (!have || v > best_v) {
                have = true;
                best_v = v;
                best_i = r;
            }
        }
        ids[c] = best_i;
        vals[c] = best_v;
    }
}

bool check_bits_eq(float a, float b) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

#define CHECK_CUDA(call)                                                                            \
    do {                                                                                            \
        cudaError_t _e = (call);                                                                    \
        if (_e != cudaSuccess) {                                                                    \
            std::fprintf(stderr, "CUDA error at line %d: %s\n", __LINE__, cudaGetErrorString(_e));  \
            return false;                                                                           \
        }                                                                                           \
    } while (0)

bool run_correctness_case(const char* label, int n_in, int n_out, int ncols,
                          const std::vector<uint8_t>& w_host, const std::vector<float>& x_host,
                          bool check_full_mmvq, cudaStream_t s) {
    using namespace slender::kernels;

    const size_t w_bytes = w_host.size();
    const size_t hi_bytes = q80_bp_hi_bytes(n_in, n_out);
    const size_t lo_bytes = q80_bp_lo_bytes(n_in, n_out);
    if (hi_bytes + lo_bytes != w_bytes) {
        std::fprintf(stderr, "[FAIL] %s: hi_bytes(%zu) + lo_bytes(%zu) != w_bytes(%zu)\n",
                     label, hi_bytes, lo_bytes, w_bytes);
        return false;
    }

    const size_t x_bytes = x_host.size() * sizeof(float);
    const size_t xq_bytes = native_q8_1_bytes(n_in, ncols);
    const size_t y_bytes = static_cast<size_t>(ncols) * static_cast<size_t>(n_out) * sizeof(float);
    const size_t sc_bytes = q80_bp_scratch_bytes(n_out, ncols);

    void *d_w = nullptr, *d_bp = nullptr, *d_hi = nullptr, *d_lo = nullptr;
    float *d_x = nullptr, *d_y_ref = nullptr, *d_y_bp = nullptr, *d_out_val = nullptr;
    void *d_xq = nullptr, *d_sc = nullptr;
    int32_t* d_out_id = nullptr;

    CHECK_CUDA(cudaMalloc(&d_w, w_bytes));
    CHECK_CUDA(cudaMalloc(&d_bp, w_bytes));
    CHECK_CUDA(cudaMalloc(&d_hi, hi_bytes));
    CHECK_CUDA(cudaMalloc(&d_lo, lo_bytes));
    CHECK_CUDA(cudaMalloc(&d_x, x_bytes));
    CHECK_CUDA(cudaMalloc(&d_xq, xq_bytes));
    CHECK_CUDA(cudaMalloc(&d_y_ref, y_bytes));
    CHECK_CUDA(cudaMalloc(&d_y_bp, y_bytes));
    CHECK_CUDA(cudaMalloc(&d_sc, sc_bytes));
    CHECK_CUDA(cudaMalloc(&d_out_id, static_cast<size_t>(ncols) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out_val, static_cast<size_t>(ncols) * sizeof(float)));

    auto cleanup = [&]() {
        q80_bp_release(d_hi);
        q80_bp_release(d_bp);
        cudaFree(d_w); cudaFree(d_bp); cudaFree(d_hi); cudaFree(d_lo);
        cudaFree(d_x); cudaFree(d_xq); cudaFree(d_y_ref); cudaFree(d_y_bp);
        cudaFree(d_sc); cudaFree(d_out_id); cudaFree(d_out_val);
    };

    CHECK_CUDA(cudaMemcpyAsync(d_w, w_host.data(), w_bytes, cudaMemcpyHostToDevice, s));
    CHECK_CUDA(cudaMemcpyAsync(d_bp, w_host.data(), w_bytes, cudaMemcpyHostToDevice, s));
    CHECK_CUDA(cudaMemcpyAsync(d_x, x_host.data(), x_bytes, cudaMemcpyHostToDevice, s));

    native_quantize_q8_1(d_x, d_xq, n_in, ncols, s);
    native_q8_0_mmvq(d_w, d_xq, d_y_ref, n_in, n_out, ncols, s);

    std::vector<float> y_ref(static_cast<size_t>(ncols) * static_cast<size_t>(n_out));
    CHECK_CUDA(cudaMemcpyAsync(y_ref.data(), d_y_ref, y_bytes, cudaMemcpyDeviceToHost, s));
    CHECK_CUDA(cudaStreamSynchronize(s));

    std::vector<int32_t> ref_id;
    std::vector<float> ref_val;
    ref_argmax(y_ref.data(), n_out, ncols, ref_id, ref_val);

    // Pack all 3 representations
    q80_bp_pack_split(d_w, d_hi, d_lo, n_in, n_out, s);
    q80_bp_pack_inplace(d_bp, n_in, n_out, s);

    // 1. Check full-logits 0-ULP bitwise identity when requested
    if (check_full_mmvq) {
        q80_bp_mmvq_inplace(d_bp, d_xq, d_y_bp, n_in, n_out, ncols, s);
        std::vector<float> y_bp(y_ref.size());
        CHECK_CUDA(cudaMemcpyAsync(y_bp.data(), d_y_bp, y_bytes, cudaMemcpyDeviceToHost, s));
        CHECK_CUDA(cudaStreamSynchronize(s));
        for (size_t i = 0; i < y_ref.size(); ++i) {
            if (!check_bits_eq(y_ref[i], y_bp[i])) {
                std::fprintf(stderr, "[FAIL] %s full_mmvq mismatch at %zu: ref=%.7g bp=%.7g\n",
                             label, i, y_ref[i], y_bp[i]);
                cleanup();
                return false;
            }
        }
    }

    // 2. Verify all 3 argmax modes: split (hi+lo), inplace (0-extra-VRAM), sidecar (hi+raw_q80)
    const char* mode_names[3] = {"split", "inplace", "with_q80"};
    std::vector<int32_t> got_id(static_cast<size_t>(ncols));
    std::vector<float> got_val(static_cast<size_t>(ncols));
    std::vector<uint32_t> surv(static_cast<size_t>(ncols), 0);

    for (int mode = 0; mode < 3; ++mode) {
        if (mode == 0) {
            q80_bp_argmax_split(d_hi, d_lo, d_xq, n_in, n_out, ncols, d_sc, d_out_id, d_out_val, s);
        } else if (mode == 1) {
            q80_bp_argmax_inplace(d_bp, d_xq, n_in, n_out, ncols, d_sc, d_out_id, d_out_val, s);
        } else {
            q80_bp_argmax_with_q80(d_hi, d_w, d_xq, n_in, n_out, ncols, d_sc, d_out_id, d_out_val, s);
        }
        CHECK_CUDA(cudaMemcpyAsync(got_id.data(), d_out_id, static_cast<size_t>(ncols) * 4, cudaMemcpyDeviceToHost, s));
        CHECK_CUDA(cudaMemcpyAsync(got_val.data(), d_out_val, static_cast<size_t>(ncols) * 4, cudaMemcpyDeviceToHost, s));
        q80_bp_get_survivors(d_sc, ncols, surv.data(), s);

        for (int c = 0; c < ncols; ++c) {
            if (got_id[c] != ref_id[c] || !check_bits_eq(got_val[c], ref_val[c])) {
                std::fprintf(stderr,
                             "[FAIL] %s (%s) col=%d: ref=(id=%d, val=%.8g) got=(id=%d, val=%.8g) surv=%u\n",
                             label, mode_names[mode], c, ref_id[c], ref_val[c], got_id[c], got_val[c], surv[c]);
                cleanup();
                return false;
            }
        }
    }

    // 3. Verify lossless unpack round-trip on in-place buffer
    q80_bp_unpack_inplace(d_bp, n_in, n_out, s);
    std::vector<uint8_t> w_rt(w_bytes);
    CHECK_CUDA(cudaMemcpyAsync(w_rt.data(), d_bp, w_bytes, cudaMemcpyDeviceToHost, s));
    CHECK_CUDA(cudaStreamSynchronize(s));
    if (std::memcmp(w_rt.data(), w_host.data(), w_bytes) != 0) {
        std::fprintf(stderr, "[FAIL] %s: unpack_inplace round-trip mismatch\n", label);
        cleanup();
        return false;
    }

    uint32_t max_surv = 0;
    for (uint32_t v : surv) max_surv = std::max(max_surv, v);
    std::printf("[PASS] %-30s N=%d V=%d T=%d  0-ULP exact (max Stage-1 survivors=%u / %d = %.4f%%)\n",
                label, n_in, n_out, ncols, max_surv, n_out, 100.0 * double(max_surv) / double(n_out));

    cleanup();
    return true;
}

bool run_benchmark(int n_in, int n_out, cudaStream_t s) {
    using namespace slender::kernels;

    std::printf("\n--- Benchmark N=%d V=%d (Q8_0=%.1f MiB, hi_plane=%.1f MiB) ---\n",
                n_in, n_out,
                double(static_cast<size_t>(n_out) * static_cast<size_t>(n_in / 32) * 34u) / 1048576.0,
                double(q80_bp_hi_bytes(n_in, n_out)) / 1048576.0);

    std::vector<uint8_t> w_host;
    fill_q8_0_matrix(w_host, n_in, n_out, 0xC0FFEEu + static_cast<uint64_t>(n_in), false);

    constexpr int kMaxT = 4;
    std::mt19937_64 rng(0x12345678u + static_cast<uint64_t>(n_in));
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> x_host(static_cast<size_t>(kMaxT) * static_cast<size_t>(n_in));
    for (float& v : x_host) v = nd(rng);
    plant_spiky_rows(w_host, x_host, n_in, n_out, kMaxT);

    const size_t w_bytes = w_host.size();
    const size_t hi_bytes = q80_bp_hi_bytes(n_in, n_out);
    const size_t lo_bytes = q80_bp_lo_bytes(n_in, n_out);
    const size_t xq_bytes = native_q8_1_bytes(n_in, kMaxT);
    const size_t xil_bytes = native_q8_1_il_bytes(n_in, kMaxT);
    const size_t y_bytes = static_cast<size_t>(kMaxT) * static_cast<size_t>(n_out) * sizeof(float);
    const size_t sc_bytes = q80_bp_scratch_bytes(n_out, kMaxT);

    void *d_w = nullptr, *d_hi = nullptr, *d_lo = nullptr, *d_xq = nullptr, *d_xil = nullptr, *d_sc = nullptr;
    float *d_x = nullptr, *d_y = nullptr, *d_val = nullptr;
    int32_t* d_id = nullptr;

    CHECK_CUDA(cudaMalloc(&d_w, w_bytes));
    CHECK_CUDA(cudaMalloc(&d_hi, hi_bytes));
    CHECK_CUDA(cudaMalloc(&d_lo, lo_bytes));
    CHECK_CUDA(cudaMalloc(&d_x, x_host.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_xq, xq_bytes));
    if (xil_bytes > 0) CHECK_CUDA(cudaMalloc(&d_xil, xil_bytes));
    CHECK_CUDA(cudaMalloc(&d_y, y_bytes));
    CHECK_CUDA(cudaMalloc(&d_sc, sc_bytes));
    CHECK_CUDA(cudaMalloc(&d_id, kMaxT * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_val, kMaxT * sizeof(float)));

    CHECK_CUDA(cudaMemcpyAsync(d_w, w_host.data(), w_bytes, cudaMemcpyHostToDevice, s));
    CHECK_CUDA(cudaMemcpyAsync(d_x, x_host.data(), x_host.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    q80_bp_pack_split(d_w, d_hi, d_lo, n_in, n_out, s);
    CHECK_CUDA(cudaStreamSynchronize(s));

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    const int kWarmup = 5;
    const int kIters = 25;

    for (int T = 1; T <= kMaxT; ++T) {
        const bool use_il = native_mmvq_il_supported(8, T, n_out);
        native_quantize_q8_1(d_x, d_xq, n_in, T, s);
        if (use_il && T >= 2) native_q8_1_interleave(d_xq, d_xil, n_in, T, s);

        // Verify 0-ULP exactness on the benchmark matrix first
        native_q8_0_mmvq(d_w, d_xq, d_y, n_in, n_out, T, s);
        std::vector<float> y_ref(static_cast<size_t>(T) * static_cast<size_t>(n_out));
        CHECK_CUDA(cudaMemcpyAsync(y_ref.data(), d_y, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
        q80_bp_argmax_split(d_hi, d_lo, d_xq, n_in, n_out, T, d_sc, d_id, d_val, s);
        std::vector<int32_t> got_id(static_cast<size_t>(T));
        std::vector<float> got_val(static_cast<size_t>(T));
        std::vector<uint32_t> surv(static_cast<size_t>(T), 0);
        CHECK_CUDA(cudaMemcpyAsync(got_id.data(), d_id, static_cast<size_t>(T) * 4, cudaMemcpyDeviceToHost, s));
        CHECK_CUDA(cudaMemcpyAsync(got_val.data(), d_val, static_cast<size_t>(T) * 4, cudaMemcpyDeviceToHost, s));
        q80_bp_get_survivors(d_sc, T, surv.data(), s);

        std::vector<int32_t> ref_id;
        std::vector<float> ref_val;
        ref_argmax(y_ref.data(), n_out, T, ref_id, ref_val);
        for (int c = 0; c < T; ++c) {
            if (got_id[c] != ref_id[c] || !check_bits_eq(got_val[c], ref_val[c])) {
                std::fprintf(stderr, "[FAIL] bench N=%d T=%d col=%d mismatch: ref=(%d,%.7g) got=(%d,%.7g)\n",
                             n_in, T, c, ref_id[c], ref_val[c], got_id[c], got_val[c]);
                return false;
            }
        }

        // Time baseline native_mmvq_il / native_q8_0_mmvq
        for (int i = 0; i < kWarmup; ++i) {
            if (use_il) native_mmvq_il(8, d_w, d_xq, T >= 2 ? d_xil : d_xq, d_y, n_in, n_out, T, s);
            else native_q8_0_mmvq(d_w, d_xq, d_y, n_in, n_out, T, s);
        }
        CHECK_CUDA(cudaEventRecord(ev0, s));
        for (int i = 0; i < kIters; ++i) {
            if (use_il) native_mmvq_il(8, d_w, d_xq, T >= 2 ? d_xil : d_xq, d_y, n_in, n_out, T, s);
            else native_q8_0_mmvq(d_w, d_xq, d_y, n_in, n_out, T, s);
        }
        CHECK_CUDA(cudaEventRecord(ev1, s));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float base_ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&base_ms, ev0, ev1));
        base_ms /= float(kIters);

        // Time 2-stage exact bit-plane argmax
        for (int i = 0; i < kWarmup; ++i) {
            q80_bp_argmax_split(d_hi, d_lo, d_xq, n_in, n_out, T, d_sc, d_id, d_val, s);
        }
        CHECK_CUDA(cudaEventRecord(ev0, s));
        for (int i = 0; i < kIters; ++i) {
            q80_bp_argmax_split(d_hi, d_lo, d_xq, n_in, n_out, T, d_sc, d_id, d_val, s);
        }
        CHECK_CUDA(cudaEventRecord(ev1, s));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float bp_ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&bp_ms, ev0, ev1));
        bp_ms /= float(kIters);

        double avg_surv = 0.0;
        for (uint32_t v : surv) avg_surv += double(v);
        avg_surv /= double(T);

        std::printf("  T=%d (SVD r=%d): Q8_0=%.3f ms | BitPlane=%.3f ms | speedup=%.2fx | avg exact survivors=%.1f / %d (%.4f%%)\n",
                    T, q80_bp_svd_rank(d_hi), base_ms, bp_ms, base_ms / std::max(bp_ms, 1e-6f),
                    avg_surv, n_out, 100.0 * avg_surv / double(n_out));
    }

    q80_bp_release(d_hi);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_w); cudaFree(d_hi); cudaFree(d_lo);
    cudaFree(d_x); cudaFree(d_xq);
    if (d_xil != nullptr) cudaFree(d_xil);
    cudaFree(d_y); cudaFree(d_sc); cudaFree(d_id); cudaFree(d_val);
    return true;
}

bool run_exhaustive_1024_parity(cudaStream_t s) {
    using namespace slender::kernels;
    constexpr int n_in = 2048;
    constexpr int n_out = 16384;
    constexpr int kTotalVecs = 1024;
    constexpr int kBatchT = 8;

    // Build an anisotropic LLM-like LM head matrix W = A * B^T + noise (rank-96 strong spectrum + full-rank tail),
    // plus adversarial near-tie rows and negative scales.
    std::mt19937_64 rng(0x50101010ull);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    constexpr int kLatent = 96;
    std::vector<float> basis(static_cast<size_t>(kLatent) * n_in);
    for (int j = 0; j < kLatent; ++j) {
        double n2 = 0.0;
        for (int k = 0; k < n_in; ++k) {
            const float v = nd(rng);
            basis[static_cast<size_t>(j) * n_in + k] = v;
            n2 += double(v) * double(v);
        }
        const float inv = float(1.0 / std::sqrt(std::max(n2, 1e-12)));
        for (int k = 0; k < n_in; ++k) basis[static_cast<size_t>(j) * n_in + k] *= inv;
    }

    const size_t row_bytes = static_cast<size_t>(n_in / 32) * 34u;
    std::vector<uint8_t> w_host(static_cast<size_t>(n_out) * row_bytes);
    std::vector<float> row_f(n_in);
    std::vector<float> coeff(kLatent);
    for (int r = 0; r < n_out; ++r) {
        std::fill(row_f.begin(), row_f.end(), 0.0f);
        for (int j = 0; j < kLatent; ++j) {
            const float decay = 1.0f / (1.0f + 0.06f * float(j));
            coeff[j] = nd(rng) * decay * 0.25f;
        }
        for (int j = 0; j < kLatent; ++j) {
            const float c = coeff[j];
            const float* bj = basis.data() + static_cast<size_t>(j) * n_in;
            for (int k = 0; k < n_in; ++k) row_f[k] += c * bj[k];
        }
        for (int k = 0; k < n_in; ++k) row_f[k] += 0.008f * nd(rng);
        quantize_q8_0_row(row_f.data(), n_in, w_host.data() + static_cast<size_t>(r) * row_bytes, (r & 15) == 0);
    }

    // Plant adversarial near-tie pairs (1e-5 difference) and exact ties
    {
        std::vector<float> base_dir(n_in);
        for (int k = 0; k < n_in; ++k) {
            base_dir[k] = 0.4f * basis[k] + 0.3f * basis[n_in + k] + 0.02f * nd(rng);
        }
        quantize_q8_0_row(base_dir.data(), n_in, w_host.data() + static_cast<size_t>(777) * row_bytes, false);
        for (int k = 0; k < n_in; ++k) base_dir[k] *= 0.99998f;
        quantize_q8_0_row(base_dir.data(), n_in, w_host.data() + static_cast<size_t>(778) * row_bytes, false);
        std::memcpy(w_host.data() + static_cast<size_t>(15000) * row_bytes,
                    w_host.data() + static_cast<size_t>(777) * row_bytes, row_bytes);
    }

    const size_t w_bytes = w_host.size();
    const size_t xq_bytes = native_q8_1_bytes(n_in, kBatchT);
    const size_t y_bytes = static_cast<size_t>(kBatchT) * n_out * sizeof(float);
    const size_t sc_bytes = q80_bp_scratch_bytes(n_out, kBatchT);

    void *d_w = nullptr, *d_bp = nullptr, *d_xq = nullptr, *d_sc = nullptr;
    float *d_x = nullptr, *d_y_ref = nullptr, *d_out_val = nullptr;
    int32_t* d_out_id = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w, w_bytes));
    CHECK_CUDA(cudaMalloc(&d_bp, w_bytes));
    CHECK_CUDA(cudaMalloc(&d_x, static_cast<size_t>(kBatchT) * n_in * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_xq, xq_bytes));
    CHECK_CUDA(cudaMalloc(&d_y_ref, y_bytes));
    CHECK_CUDA(cudaMalloc(&d_sc, sc_bytes));
    CHECK_CUDA(cudaMalloc(&d_out_id, kBatchT * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out_val, kBatchT * sizeof(float)));

    auto cleanup = [&]() {
        q80_bp_release(d_bp);
        cudaFree(d_w); cudaFree(d_bp); cudaFree(d_x); cudaFree(d_xq);
        cudaFree(d_y_ref); cudaFree(d_sc); cudaFree(d_out_id); cudaFree(d_out_val);
    };

    CHECK_CUDA(cudaMemcpyAsync(d_w, w_host.data(), w_bytes, cudaMemcpyHostToDevice, s));
    CHECK_CUDA(cudaMemcpyAsync(d_bp, w_host.data(), w_bytes, cudaMemcpyHostToDevice, s));
    q80_bp_pack_inplace(d_bp, n_in, n_out, s);
    const int svd_r = q80_bp_svd_rank(d_bp);

    std::vector<float> x_batch(static_cast<size_t>(kBatchT) * n_in);
    std::vector<float> y_ref(static_cast<size_t>(kBatchT) * n_out);
    std::vector<int32_t> ref_id, got_id(kBatchT);
    std::vector<float> ref_val, got_val(kBatchT);
    std::vector<uint32_t> surv(kBatchT, 0);

    uint64_t total_surv = 0;
    uint64_t t1_vecs = 0;
    for (int v0 = 0; v0 < kTotalVecs; ) {
        // Mix T=1 (first 256 vectors) and T=8 (remaining 768 vectors) so both T=1 and multi-col kernels get hammered!
        const int T = (v0 < 256) ? 1 : std::min(kBatchT, kTotalVecs - v0);
        for (int c = 0; c < T; ++c) {
            const int vi = v0 + c;
            float* xc = x_batch.data() + static_cast<size_t>(c) * n_in;
            if (vi < 512) {
                // Realistic LLM-like hidden state strongly aligned with principal subspace
                std::fill(xc, xc + n_in, 0.0f);
                for (int j = 0; j < 24; ++j) {
                    const float a = nd(rng) * (2.5f / (1.0f + 0.1f * float(j)));
                    const float* bj = basis.data() + static_cast<size_t>(j) * n_in;
                    for (int k = 0; k < n_in; ++k) xc[k] += a * bj[k];
                }
                for (int k = 0; k < n_in; ++k) xc[k] += 0.05f * nd(rng);
            } else if (vi < 768) {
                // Random isotropic Gaussian
                for (int k = 0; k < n_in; ++k) xc[k] = nd(rng) * 1.5f;
            } else if (vi < 896) {
                // Adversarial near-tie targeting planted rows 777 & 778
                for (int k = 0; k < n_in; ++k) {
                    xc[k] = 3.0f * (0.4f * basis[k] + 0.3f * basis[n_in + k]) + 1e-3f * nd(rng);
                }
            } else if (vi < 960) {
                // Adversarial cancellation: alternating huge + / - halves
                for (int k = 0; k < n_in; ++k) xc[k] = ((k & 1) ? 8.0f : -8.0f) + 0.01f * nd(rng);
            } else {
                // Adversarial tiny / all-negative-skewed scales
                for (int k = 0; k < n_in; ++k) xc[k] = -std::fabs(nd(rng)) * 1e-3f;
            }
        }

        CHECK_CUDA(cudaMemcpyAsync(d_x, x_batch.data(), static_cast<size_t>(T) * n_in * sizeof(float),
                                   cudaMemcpyHostToDevice, s));
        native_quantize_q8_1(d_x, d_xq, n_in, T, s);
        native_q8_0_mmvq(d_w, d_xq, d_y_ref, n_in, n_out, T, s);
        CHECK_CUDA(cudaMemcpyAsync(y_ref.data(), d_y_ref, static_cast<size_t>(T) * n_out * sizeof(float),
                                   cudaMemcpyDeviceToHost, s));
        q80_bp_argmax_inplace(d_bp, d_xq, n_in, n_out, T, d_sc, d_out_id, d_out_val, s);
        CHECK_CUDA(cudaMemcpyAsync(got_id.data(), d_out_id, static_cast<size_t>(T) * 4, cudaMemcpyDeviceToHost, s));
        CHECK_CUDA(cudaMemcpyAsync(got_val.data(), d_out_val, static_cast<size_t>(T) * 4, cudaMemcpyDeviceToHost, s));
        q80_bp_get_survivors(d_sc, T, surv.data(), s);

        ref_argmax(y_ref.data(), n_out, T, ref_id, ref_val);
        for (int c = 0; c < T; ++c) {
            total_surv += surv[c];
            if (T == 1) ++t1_vecs;
            if (got_id[c] != ref_id[c] || !check_bits_eq(got_val[c], ref_val[c])) {
                std::fprintf(stderr,
                             "[FAIL] exhaustive_1024 vec=%d (T=%d col=%d SVD r=%d): ref=(id=%d, val=%.8g) got=(id=%d, val=%.8g) surv=%u\n",
                             v0 + c, T, c, svd_r, ref_id[c], ref_val[c], got_id[c], got_val[c], surv[c]);
                cleanup();
                return false;
            }
        }
        v0 += T;
    }

    std::printf("[PASS] exhaustive_1024_parity         N=%d V=%d SVD_r=%d  1024/1024 0-ULP exact (avg exact surv=%.1f / %d = %.3f%%)\n",
                n_in, n_out, svd_r, double(total_surv) / double(kTotalVecs), n_out,
                100.0 * double(total_surv) / double(kTotalVecs) / double(n_out));
    cleanup();
    return true;
}

}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "q80_bitplane_head_test: no CUDA device found, skipping\n");
        return 77;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        std::fprintf(stderr, "q80_bitplane_head_test: failed to query CUDA device\n");
        return 1;
    }
    std::printf("q80_bitplane_head_test: GPU=%s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    cudaStream_t s = nullptr;
    if (cudaStreamCreate(&s) != cudaSuccess) {
        std::fprintf(stderr, "q80_bitplane_head_test: cudaStreamCreate failed\n");
        return 1;
    }

    bool ok = true;
    for (int n_in : {2048, 2560}) {
        // 1. Random Gaussian weights & activations across T=1..4 on non-multiple-of-32 V
        {
            const int n_out = 10007;
            std::vector<uint8_t> w;
            fill_q8_0_matrix(w, n_in, n_out, 42u + static_cast<uint64_t>(n_in), true);
            std::mt19937_64 rng(99u + static_cast<uint64_t>(n_in));
            std::normal_distribution<float> nd(0.0f, 1.5f);
            for (int T = 1; T <= 4 && ok; ++T) {
                std::vector<float> x(static_cast<size_t>(T) * static_cast<size_t>(n_in));
                for (float& v : x) v = nd(rng);
                ok = run_correctness_case("random+neg_scales", n_in, n_out, T, w, x, T == 1 || T == 4, s);
            }
        }

        // 2. Spiky LLM-like distribution across T=1..4
        if (ok) {
            const int n_out = 32768;
            std::vector<uint8_t> w;
            fill_q8_0_matrix(w, n_in, n_out, 777u + static_cast<uint64_t>(n_in), false);
            std::mt19937_64 rng(888u + static_cast<uint64_t>(n_in));
            std::normal_distribution<float> nd(0.0f, 1.5f);
            std::vector<float> x4(4u * static_cast<size_t>(n_in));
            for (float& v : x4) v = nd(rng);
            plant_spiky_rows(w, x4, n_in, n_out, 4);
            for (int T = 1; T <= 4 && ok; ++T) {
                std::vector<float> x(x4.begin(), x4.begin() + static_cast<ptrdiff_t>(T * n_in));
                ok = run_correctness_case("spiky_llm", n_in, n_out, T, w, x, false, s);
            }
        }

        // 3. Exact tie-breaking (identical winning rows -> strictly lower row index must win)
        if (ok) {
            const int n_out = 4096;
            const size_t row_bytes = static_cast<size_t>(n_in / 32) * 34u;
            std::vector<uint8_t> w;
            fill_q8_0_matrix(w, n_in, n_out, 12345u + static_cast<uint64_t>(n_in), false);
            std::mt19937_64 rng(54321u + static_cast<uint64_t>(n_in));
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<float> x(2u * static_cast<size_t>(n_in));
            for (float& v : x) v = nd(rng);
            plant_spiky_rows(w, x, n_in, n_out, 2);
            // Duplicate winning row of col 0 at a higher index and a lower index
            const int r_orig = 1337 % n_out;
            const int r_low = 17;
            const int r_high = 3991;
            std::memcpy(w.data() + static_cast<size_t>(r_low) * row_bytes,
                        w.data() + static_cast<size_t>(r_orig) * row_bytes, row_bytes);
            std::memcpy(w.data() + static_cast<size_t>(r_high) * row_bytes,
                        w.data() + static_cast<size_t>(r_orig) * row_bytes, row_bytes);
            ok = run_correctness_case("exact_tie_lowest_id", n_in, n_out, 2, w, x, false, s);
        }

        // 4. All-zero degenerate matrix (100% survival chunk-loop stress test)
        if (ok) {
            const int n_out = 2053;
            const size_t row_bytes = static_cast<size_t>(n_in / 32) * 34u;
            std::vector<uint8_t> w(static_cast<size_t>(n_out) * row_bytes, 0u);
            std::vector<float> x(2u * static_cast<size_t>(n_in), 1.0f);
            ok = run_correctness_case("all_zeros_100pct_surv", n_in, n_out, 2, w, x, false, s);
        }
    }

    // 4b. Exhaustive 1,024-vector exact-argmax & adversarial near-tie parity suite
    if (ok) {
        ok = run_exhaustive_1024_parity(s);
    }

    // 5. Full vocab V=248,320 benchmark & 0-ULP check for both N=2048 and N=2560
    if (ok) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > (1600ull << 20)) {
            ok = run_benchmark(2048, 248320, s) && run_benchmark(2560, 248320, s);
        } else {
            std::printf("\nSkipping V=248320 benchmark (free VRAM < 1.6 GiB); running V=65536 benchmark\n");
            ok = run_benchmark(2048, 65536, s) && run_benchmark(2560, 65536, s);
        }
    }

    cudaStreamDestroy(s);
    if (!ok) {
        std::fprintf(stderr, "q80_bitplane_head_test: FAILED\n");
        return 1;
    }
    std::printf("\nq80_bitplane_head_test: ALL TESTS PASSED (100.00%% 0-ULP bit-exact)\n");
    return 0;
}
