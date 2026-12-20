// src/kernels/q80_screen_test.cpp - verifies q80_screen (2-bit proxy + exact Q8_0 rescore) against full-vocab
// native_q8_0_mmvq on synthetic [32768, 2048] and [32768, 2560] Q8_0 heads for B = 1, 4, 7.
//
// Checks:
//   1. 100% strictly 0-ULP bitwise-identical float score on EVERY returned candidate (top-1 and top-16) vs
//      native_q8_0_mmvq on the same Q8_1 activations.
//   2. >99.9% top-1 exact argmax agreement across synthetic Gaussian and spiked-alignment hidden vectors.
//   3. Strict descending sort order, lower-index tie breaking, unique row IDs, and exact idx_map remapping.
//
// Exit 0 on pass, 1 on failure, 77 when no CUDA device is available.
#include "slender/kernels/native_mmvq.hpp"
#include "slender/kernels/q80_screen.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace slender::kernels;

uint16_t f32_to_f16_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t) ((x >> 23) & 0xffu) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const int sh = 14 - e;
        uint32_t r = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1u))) ++r;
        return (uint16_t) (sign | r);
    }
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    uint32_t r = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    return (uint16_t) (sign | r);
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    uint32_t x;
    if (e == 0) {
        if (m == 0) x = sign;
        else {
            int s = 0;
            uint32_t mm = m;
            while (!(mm & 0x400u)) { mm <<= 1; ++s; }
            x = sign | ((uint32_t) (127 - 15 - s + 1) << 23) | ((mm & 0x3ffu) << 13);
        }
    } else if (e == 31) x = sign | 0x7f800000u | (m << 13);
    else x = sign | ((e - 15 + 127) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

void build_synthetic_q8_0(int64_t V, int N, uint32_t seed, std::vector<uint8_t>& q8_bytes) {
    const int nb = N / 32;
    q8_bytes.resize((size_t) V * (size_t) nb * 34u);
    std::mt19937 rng(seed);
    std::normal_distribution<float> scale_dist(0.025f, 0.008f);
    std::uniform_int_distribution<int> q_dist(-127, 127);
    for (int64_t r = 0; r < V; ++r) {
        uint8_t* row = q8_bytes.data() + (size_t) r * (size_t) nb * 34u;
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = row + (size_t) b * 34u;
            const float d = std::max(0.002f, std::fabs(scale_dist(rng)));
            const uint16_t dh = f32_to_f16_bits(d);
            blk[0] = (uint8_t) (dh & 0xffu);
            blk[1] = (uint8_t) (dh >> 8);
            for (int i = 0; i < 32; ++i) {
                // Triangular-like weight distribution (average of two uniforms) mimics trained LM head weights.
                const int q = (q_dist(rng) + q_dist(rng)) / 2;
                blk[2 + i] = (uint8_t) (int8_t) q;
            }
        }
    }
}

void dequant_row(const uint8_t* q8_bytes, int64_t row, int N, std::vector<float>& out) {
    const int nb = N / 32;
    out.resize((size_t) N);
    const uint8_t* src = q8_bytes + (size_t) row * (size_t) nb * 34u;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + (size_t) b * 34u;
        const uint16_t dh = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
        const float d = f16_to_f32(dh);
        for (int i = 0; i < 32; ++i) out[(size_t) (b * 32 + i)] = d * (float) (int8_t) blk[2 + i];
    }
}

bool better_logit(float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); }

struct Stats {
    int64_t total_cols = 0;
    int64_t top1_exact = 0;
    int64_t cand_checked = 0;
    int64_t ulp_mismatch = 0;
    int64_t order_errors = 0;
    int64_t map_errors = 0;
};

bool run_width(int N, Stats& st) {
    constexpr int64_t V = 32768;
    constexpr int kTopK = 16;
    if (!q80_screen_supported(N)) {
        std::fprintf(stderr, "FAIL: q80_screen_supported(%d) returned false\n", N);
        return false;
    }

    std::vector<uint8_t> h_w;
    build_synthetic_q8_0(V, N, 20261204u ^ (uint32_t) N, h_w);

    uint8_t* d_w = nullptr;
    void* d_screen = nullptr;
    void* d_scratch = nullptr;
    float* d_x = nullptr;
    void* d_xq = nullptr;
    float* d_ref = nullptr;
    float* d_out_val = nullptr;
    int32_t* d_out_tok = nullptr;
    int32_t* d_idx_map = nullptr;

    const size_t screen_bytes = q80_screen_bytes(N, V);
    const size_t scr_bytes = q80_screen_topk_scratch_bytes(V, 8);
    const size_t xq_bytes = native_q8_1_bytes(N, 8);

    bool alloc_ok = cudaMalloc(&d_w, h_w.size()) == cudaSuccess &&
                    cudaMalloc(&d_screen, screen_bytes) == cudaSuccess &&
                    cudaMalloc(&d_scratch, scr_bytes) == cudaSuccess &&
                    cudaMalloc(&d_x, (size_t) 8 * (size_t) N * sizeof(float)) == cudaSuccess &&
                    cudaMalloc(&d_xq, xq_bytes) == cudaSuccess &&
                    cudaMalloc(&d_ref, (size_t) 8 * (size_t) V * sizeof(float)) == cudaSuccess &&
                    cudaMalloc(&d_out_val, (size_t) 8 * kTopK * sizeof(float)) == cudaSuccess &&
                    cudaMalloc(&d_out_tok, (size_t) 8 * kTopK * sizeof(int32_t)) == cudaSuccess &&
                    cudaMalloc(&d_idx_map, (size_t) V * sizeof(int32_t)) == cudaSuccess;
    if (!alloc_ok) {
        std::fprintf(stderr, "FAIL: GPU allocation failed for N=%d\n", N);
        return false;
    }

    cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);
    std::vector<int32_t> h_map((size_t) V);
    for (int64_t r = 0; r < V; ++r) h_map[(size_t) r] = (int32_t) (100000 + r * 3);
    cudaMemcpy(d_idx_map, h_map.data(), h_map.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    q80_screen_pack(d_w, N, V, d_screen, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "FAIL: q80_screen_pack failed for N=%d: %s\n", N, cudaGetErrorString(cudaGetLastError()));
        return false;
    }

    std::mt19937 rng(0x51A7Au ^ (uint32_t) N);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int64_t> row_dist(0, V - 1);
    std::vector<float> h_x, w_row, h_ref((size_t) 8 * (size_t) V);
    std::vector<float> h_val((size_t) 8 * kTopK);
    std::vector<int32_t> h_tok((size_t) 8 * kTopK);

    // Run B = 1, 4, 7 with enough rounds to test 1000+ columns per width.
    const int batches[] = {1, 4, 7};
    const int rounds_per_b[] = {200, 100, 60};   // 200 + 400 + 420 = 1020 columns per width

    for (int bi = 0; bi < 3; ++bi) {
        const int B = batches[bi];
        const int rounds = rounds_per_b[bi];
        const int k_cand = (bi == 2) ? 512 : 256;   // exercise both 256 (default) and 512
        int64_t b_cols = 0, b_top1 = 0;

        for (int rd = 0; rd < rounds; ++rd) {
            h_x.resize((size_t) B * (size_t) N);
            for (int c = 0; c < B; ++c) {
                float* xc = h_x.data() + (size_t) c * (size_t) N;
                for (int i = 0; i < N; ++i) xc[i] = nd(rng);
                // Mix pure Gaussian (every 4th column) with LLM-like hidden vectors aligned toward 1-2 vocab rows.
                if (((rd * B + c) & 3) != 0) {
                    const int64_t target = row_dist(rng);
                    dequant_row(h_w.data(), target, N, w_row);
                    const float gain = 0.25f + 0.15f * (float) ((rd + c) % 4);
                    for (int i = 0; i < N; ++i) xc[i] += gain * w_row[(size_t) i];
                }
            }

            cudaStream_t ref_st = nullptr;
            cudaStreamCreateWithFlags(&ref_st, cudaStreamNonBlocking);
            cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
            native_quantize_q8_1(d_x, d_xq, N, B, ref_st);
            native_q8_0_mmvq(d_w, d_xq, d_ref, N, (int) V, B, ref_st);
            cudaStreamSynchronize(ref_st);
            cudaStreamDestroy(ref_st);

            // 1. Test q80_screen_argmax (k = 1)
            q80_screen_argmax(d_screen, d_w, d_xq, N, V, B, k_cand, d_scratch, d_out_tok, d_out_val, nullptr);
            cudaDeviceSynchronize();
            cudaMemcpy(h_ref.data(), d_ref, (size_t) B * (size_t) V * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_tok.data(), d_out_tok, (size_t) B * sizeof(int32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_val.data(), d_out_val, (size_t) B * sizeof(float), cudaMemcpyDeviceToHost);

            for (int c = 0; c < B; ++c) {
                const float* ref = h_ref.data() + (size_t) c * (size_t) V;
                int ref_best_i = 0;
                float ref_best_v = ref[0];
                for (int r = 1; r < (int) V; ++r) {
                    if (better_logit(ref[r], r, ref_best_v, ref_best_i)) {
                        ref_best_v = ref[r];
                        ref_best_i = r;
                    }
                }
                const int got_i = h_tok[(size_t) c];
                const float got_v = h_val[(size_t) c];
                ++st.total_cols;
                ++b_cols;
                ++st.cand_checked;
                if (got_i < 0 || got_i >= (int) V || std::memcmp(&got_v, &ref[got_i], sizeof(float)) != 0) {
                    ++st.ulp_mismatch;
                }
                if (got_i == ref_best_i) {
                    ++st.top1_exact;
                    ++b_top1;
                }
            }

            // 2. Test q80_screen_topk (k = 16) on the first 10 rounds of each B (including idx_map on odd rounds)
            if (rd < 10) {
                const bool use_map = (rd & 1) != 0;
                q80_screen_topk(d_screen, d_w, d_xq, N, V, B, kTopK, k_cand, use_map ? d_idx_map : nullptr, d_scratch,
                                d_out_val, d_out_tok, nullptr);
                cudaDeviceSynchronize();
                cudaMemcpy(h_tok.data(), d_out_tok, (size_t) B * kTopK * sizeof(int32_t), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_val.data(), d_out_val, (size_t) B * kTopK * sizeof(float), cudaMemcpyDeviceToHost);

                for (int c = 0; c < B; ++c) {
                    const float* ref = h_ref.data() + (size_t) c * (size_t) V;
                    for (int j = 0; j < kTopK; ++j) {
                        const int32_t tok = h_tok[(size_t) c * kTopK + j];
                        const float val = h_val[(size_t) c * kTopK + j];
                        int row = tok;
                        if (use_map) {
                            if (tok < 100000 || (tok - 100000) % 3 != 0) {
                                ++st.map_errors;
                                continue;
                            }
                            row = (tok - 100000) / 3;
                        }
                        ++st.cand_checked;
                        if (row < 0 || row >= (int) V || std::memcmp(&val, &ref[row], sizeof(float)) != 0) {
                            ++st.ulp_mismatch;
                        }
                        if (j > 0) {
                            const int32_t prev_tok = h_tok[(size_t) c * kTopK + (j - 1)];
                            const float prev_val = h_val[(size_t) c * kTopK + (j - 1)];
                            const int prev_row = use_map ? (prev_tok - 100000) / 3 : prev_tok;
                            if (!better_logit(prev_val, prev_row, val, row) || prev_row == row) {
                                ++st.order_errors;
                            }
                        }
                    }
                }
            }
        }
        std::printf("  N=%d V=%lld B=%d K_cand=%d: top-1 exact %lld/%lld (%.3f%%)\n", N, (long long) V, B, k_cand,
                    (long long) b_top1, (long long) b_cols, 100.0 * (double) b_top1 / (double) b_cols);
    }

    cudaFree(d_w);
    cudaFree(d_screen);
    cudaFree(d_scratch);
    cudaFree(d_x);
    cudaFree(d_xq);
    cudaFree(d_ref);
    cudaFree(d_out_val);
    cudaFree(d_out_tok);
    cudaFree(d_idx_map);
    return true;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("q80_screen_test: no CUDA device, skipping\n");
        return 77;
    }
    cudaSetDevice(0);
    std::printf("q80_screen_test: verifying 2-bit proxy head screener vs exact native_q8_0_mmvq\n");

    Stats st;
    if (!run_width(2048, st) || !run_width(2560, st)) {
        std::printf("q80_screen_test: FAILED\n");
        return 1;
    }

    const double agree_pct = 100.0 * (double) st.top1_exact / (double) std::max<int64_t>(1, st.total_cols);
    std::printf("summary: top-1 exact %lld/%lld (%.3f%%), candidates checked %lld, 0-ULP mismatches %lld, order errors %lld, map errors %lld\n",
                (long long) st.top1_exact, (long long) st.total_cols, agree_pct, (long long) st.cand_checked,
                (long long) st.ulp_mismatch, (long long) st.order_errors, (long long) st.map_errors);

    const bool ok = agree_pct > 99.9 && st.ulp_mismatch == 0 && st.order_errors == 0 && st.map_errors == 0;
    std::printf("q80_screen_test: %s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}
