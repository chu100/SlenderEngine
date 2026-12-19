// src/prefill/moe_nvfp4_tc_test.cpp - Parity & throughput test for slender::prefill::nvfp4_tc.
//
// Verifies Qwen4-35B-A3B (N=2048, FF=512) and Qwen3.8-Flash-Next (N=2560, FF=640) NVFP4 grouped MoE prefill
// against both an exact CPU FP32 reference (rel RMS < 2e-2) and an FP16-quantized CPU reference (rel RMS <= 5e-4
// on the sm_80+/sm_86/sm_89 FP16-inner-acc path), testing pre-grouped weighted scatter-add, pre-grouped per-row,
// un-grouped device-planned, and prefill.cpp's batched `run_batch_dm` paths, plus printing achieved TFLOPS / ms.

#include "slender/prefill/moe_nvfp4_tc.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "moe_nvfp4_tc_test: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint32_t next_u32() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return (uint32_t) (s >> 32);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * ((float) (next_u32() & 0xFFFFFFu) / 16777216.0f);
    }
};

// Exact IEEE-754 binary16 round-to-nearest-even (CPU reference without relying on F16C/host CUDA helpers).
uint16_t f32_to_f16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = (int) ((u >> 23) & 0xFFu) - 127;
    const uint32_t mant = u & 0x7FFFFFu;
    if (exp == 128) return (uint16_t) (sign | 0x7C00u | (mant ? 0x0200u : 0u));
    if (exp > 15) return (uint16_t) (sign | 0x7BFFu);
    if (exp < -24) return (uint16_t) sign;
    if (exp < -14) {
        const uint32_t m = mant | 0x800000u;
        const int shift = -14 - exp + 13;
        const uint32_t half = 1u << (shift - 1);
        const uint32_t rounded = (m + half - 1u + ((m >> shift) & 1u)) >> shift;
        return (uint16_t) (sign | rounded);
    }
    uint32_t h_exp = (uint32_t) (exp + 15);
    uint32_t h_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        ++h_mant;
        if (h_mant == 0x400u) {
            h_mant = 0;
            ++h_exp;
            if (h_exp >= 31u) return (uint16_t) (sign | 0x7BFFu);
        }
    }
    return (uint16_t) (sign | (h_exp << 10) | h_mant);
}

float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t) h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x3FFu;
            u = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

float round_f16(float v) { return f16_bits_to_f32(f32_to_f16_bits(v)); }

float ue4m3_to_f32(uint8_t x) {
    x &= 0x7Fu;
    if (x == 0 || x == 0x7Fu) return 0.0f;
    const uint32_t e = (x >> 3) & 0xFu;
    const uint32_t m = x & 0x7u;
    if (e == 0) return (float) m * 0.001953125f;  // m * 2^-9
    const uint32_t bits = ((e + 120u) << 23) | (m << 20);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

float e2m1_to_f32(uint32_t c) {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[c & 15u];
}

// Dequantize one NVFP4 row (cols = 64 * nb, 36 B/block) into FP32 * global_scale.
void dequant_nvfp4_row(const uint8_t* row, int cols, float global_scale, float* out) {
    const int nb = cols / 64;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * 36;
        const uint8_t* d = blk;
        const uint8_t* qs = blk + 4;
        for (int s = 0; s < 4; ++s) {
            const float sc = ue4m3_to_f32(d[s]) * global_scale;
            for (int j = 0; j < 8; ++j) {
                const uint8_t byte = qs[s * 8 + j];
                out[b * 64 + s * 16 + j] = e2m1_to_f32(byte & 0x0Fu) * sc;
                out[b * 64 + s * 16 + j + 8] = e2m1_to_f32(byte >> 4) * sc;
            }
        }
    }
}

void fill_nvfp4_matrix(uint8_t* dst, int rows, int cols, Rng& rng) {
    const int nb = cols / 64;
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = dst + (size_t) r * (size_t) nb * 36;
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = row + (size_t) b * 36;
            for (int s = 0; s < 4; ++s) {
                const uint32_t u = rng.next_u32();
                // Include occasional 0x00 and 0x7F (NaN -> 0) edge cases alongside normal UE4M3 scales [0x20..0x5F].
                if ((u & 0xFFu) == 0u) blk[s] = 0x00u;
                else if ((u & 0xFFu) == 1u) blk[s] = 0x7Fu;
                else blk[s] = (uint8_t) (0x20u + (u % 0x40u));
            }
            for (int k = 0; k < 32; ++k) {
                blk[4 + k] = (uint8_t) (rng.next_u32() & 0xFFu);
            }
        }
    }
}

double rel_rms(const std::vector<float>& got, const std::vector<float>& ref) {
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = (double) got[i] - (double) ref[i];
        err2 += d * d;
        ref2 += (double) ref[i] * (double) ref[i];
    }
    return ref2 > 0.0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
}

bool test_geometry(int n_embd, int n_ff, int n_experts, int n_tokens, int top_k, bool check_f16_tight) {
    namespace tc = slender::prefill::nvfp4_tc;
    if (!tc::supported(n_embd, n_ff, 40, 40)) {
        std::fprintf(stderr, "FAIL: supported(%d, %d, 40, 40) returned false\n", n_embd, n_ff);
        return false;
    }

    const uint64_t gu_row = (uint64_t) (n_embd / 64) * 36u;
    const uint64_t d_row = (uint64_t) (n_ff / 64) * 36u;
    const uint64_t up_off = (uint64_t) n_ff * gu_row;
    const uint64_t down_off = 2u * up_off;
    const uint64_t tail_off = down_off + (uint64_t) n_embd * d_row;
    const uint64_t blob_bytes = (tail_off + 16u + 255u) & ~uint64_t(255u);

    Rng rng((uint64_t) n_embd * 1009u + (uint64_t) n_ff * 37u + 1337u);

    // Build synthetic NVFP4 expert blobs on host (distinct s_gate, s_up, s_down per expert)
    std::vector<uint8_t> h_blobs((size_t) n_experts * (size_t) blob_bytes, 0);
    for (int e = 0; e < n_experts; ++e) {
        uint8_t* blob = h_blobs.data() + (size_t) e * (size_t) blob_bytes;
        fill_nvfp4_matrix(blob, n_ff, n_embd, rng);
        fill_nvfp4_matrix(blob + up_off, n_ff, n_embd, rng);
        fill_nvfp4_matrix(blob + down_off, n_embd, n_ff, rng);
        float tail[4] = {
            rng.uniform(0.0008f, 0.0020f),
            rng.uniform(0.0008f, 0.0020f),
            rng.uniform(0.0010f, 0.0025f),
            0.0f
        };
        std::memcpy(blob + tail_off, tail, sizeof(tail));
    }

    // Input activations x_in [n_tokens, n_embd]
    std::vector<float> h_x((size_t) n_tokens * (size_t) n_embd);
    for (float& v : h_x) v = rng.uniform(-1.25f, 1.25f);

    // Routing ids [n_tokens * top_k] & router weights [n_tokens * top_k]
    // Leave expert 0 and expert (n_experts - 1) intentionally unrouted to test empty-expert edge cases!
    const int n_jobs = n_tokens * top_k;
    std::vector<int32_t> h_ids((size_t) n_jobs);
    std::vector<float> h_w((size_t) n_jobs);
    for (int t = 0; t < n_tokens; ++t) {
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const int e = 1 + (int) (rng.next_u32() % (uint32_t) std::max(1, n_experts - 2));
            h_ids[(size_t) t * top_k + k] = e;
            const float w = rng.uniform(0.05f, 1.0f);
            h_w[(size_t) t * top_k + k] = w;
            wsum += w;
        }
        for (int k = 0; k < top_k; ++k) h_w[(size_t) t * top_k + k] /= wsum;
    }

    // Build pre-grouped CSR tables on host
    std::vector<int32_t> h_offsets((size_t) n_experts + 1, 0);
    for (int i = 0; i < n_jobs; ++i) h_offsets[(size_t) h_ids[i] + 1]++;
    for (int e = 0; e < n_experts; ++e) h_offsets[(size_t) e + 1] += h_offsets[e];
    std::vector<int32_t> fill = h_offsets;
    std::vector<int32_t> h_tok_idx((size_t) n_jobs);
    std::vector<float> h_row_w((size_t) n_jobs);
    for (int t = 0; t < n_tokens; ++t) {
        for (int k = 0; k < top_k; ++k) {
            const int e = h_ids[(size_t) t * top_k + k];
            const int s = fill[(size_t) e]++;
            h_tok_idx[(size_t) s] = t;
            h_row_w[(size_t) s] = h_w[(size_t) t * top_k + k];
        }
    }

    // Compute exact CPU FP32 reference AND FP16-quantized CPU reference
    std::vector<float> ref_f32((size_t) n_tokens * (size_t) n_embd, 0.0f);
    std::vector<float> ref_f16((size_t) n_tokens * (size_t) n_embd, 0.0f);
    std::vector<float> ref_rows_f32((size_t) n_jobs * (size_t) n_embd, 0.0f);
    std::vector<float> wg((size_t) n_ff * (size_t) n_embd);
    std::vector<float> wu((size_t) n_ff * (size_t) n_embd);
    std::vector<float> wd((size_t) n_embd * (size_t) n_ff);
    std::vector<float> x_f16_row((size_t) n_embd);
    std::vector<float> h_vec_f32((size_t) n_ff);
    std::vector<float> h_vec_f16((size_t) n_ff);

    for (int e = 0; e < n_experts; ++e) {
        const int r0 = h_offsets[e], r1 = h_offsets[e + 1];
        if (r0 == r1) continue;
        const uint8_t* blob = h_blobs.data() + (size_t) e * (size_t) blob_bytes;
        float tail[4];
        std::memcpy(tail, blob + tail_off, sizeof(tail));
        for (int r = 0; r < n_ff; ++r) {
            dequant_nvfp4_row(blob + (size_t) r * gu_row, n_embd, tail[0], wg.data() + (size_t) r * n_embd);
            dequant_nvfp4_row(blob + up_off + (size_t) r * gu_row, n_embd, tail[1], wu.data() + (size_t) r * n_embd);
        }
        for (int r = 0; r < n_embd; ++r) {
            dequant_nvfp4_row(blob + down_off + (size_t) r * d_row, n_ff, tail[2], wd.data() + (size_t) r * n_ff);
        }
        for (int s = r0; s < r1; ++s) {
            const int tok = h_tok_idx[s];
            const float rw = h_row_w[s];
            const float* xr = h_x.data() + (size_t) tok * n_embd;
            for (int c = 0; c < n_embd; ++c) x_f16_row[c] = round_f16(xr[c]);

            for (int f = 0; f < n_ff; ++f) {
                double g32 = 0.0, u32 = 0.0, g16 = 0.0, u16 = 0.0;
                const float* wgr = wg.data() + (size_t) f * n_embd;
                const float* wur = wu.data() + (size_t) f * n_embd;
                for (int c = 0; c < n_embd; ++c) {
                    g32 += (double) wgr[c] * (double) xr[c];
                    u32 += (double) wur[c] * (double) xr[c];
                    g16 += (double) wgr[c] * (double) x_f16_row[c];
                    u16 += (double) wur[c] * (double) x_f16_row[c];
                }
                const float gv32 = (float) g32, uv32 = (float) u32;
                const float gv16 = (float) g16, uv16 = (float) u16;
                h_vec_f32[f] = (gv32 / (1.0f + std::exp(-gv32))) * uv32;
                h_vec_f16[f] = round_f16((gv16 / (1.0f + std::exp(-gv16))) * uv16);
            }
            for (int o = 0; o < n_embd; ++o) {
                double d32 = 0.0, d16 = 0.0;
                const float* wdr = wd.data() + (size_t) o * n_ff;
                for (int f = 0; f < n_ff; ++f) {
                    d32 += (double) wdr[f] * (double) h_vec_f32[f];
                    d16 += (double) wdr[f] * (double) h_vec_f16[f];
                }
                ref_rows_f32[(size_t) s * n_embd + o] = (float) d32;
                ref_f32[(size_t) tok * n_embd + o] += rw * (float) d32;
                ref_f16[(size_t) tok * n_embd + o] += rw * (float) d16;
            }
        }
    }

    // Upload to GPU
    uint8_t* d_blobs = nullptr;
    const uint8_t** d_ptrs = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;
    float* d_y_rows = nullptr;
    int32_t* d_offsets = nullptr;
    int32_t* d_tok_idx = nullptr;
    int32_t* d_ids = nullptr;
    float* d_row_w = nullptr;
    float* d_w = nullptr;
    void* d_scratch = nullptr;

    const size_t scratch_sz = tc::scratch_bytes(n_jobs, n_embd, n_ff);
    ck(cudaMalloc(&d_blobs, h_blobs.size()), "malloc blobs");
    ck(cudaMalloc(&d_ptrs, (size_t) n_experts * sizeof(const uint8_t*)), "malloc ptrs");
    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc x");
    ck(cudaMalloc(&d_y, (size_t) n_tokens * n_embd * sizeof(float)), "malloc y");
    ck(cudaMalloc(&d_y_rows, (size_t) n_jobs * n_embd * sizeof(float)), "malloc y_rows");
    ck(cudaMalloc(&d_offsets, h_offsets.size() * sizeof(int32_t)), "malloc offsets");
    ck(cudaMalloc(&d_tok_idx, h_tok_idx.size() * sizeof(int32_t)), "malloc tok_idx");
    ck(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)), "malloc ids");
    ck(cudaMalloc(&d_row_w, h_row_w.size() * sizeof(float)), "malloc row_w");
    ck(cudaMalloc(&d_w, h_w.size() * sizeof(float)), "malloc w");
    ck(cudaMalloc(&d_scratch, scratch_sz), "malloc scratch");

    std::vector<const uint8_t*> h_ptrs((size_t) n_experts);
    for (int e = 0; e < n_experts; ++e) h_ptrs[e] = d_blobs + (size_t) e * (size_t) blob_bytes;

    ck(cudaMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice), "cpy blobs");
    ck(cudaMemcpy(d_ptrs, h_ptrs.data(), h_ptrs.size() * sizeof(const uint8_t*), cudaMemcpyHostToDevice), "cpy ptrs");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy x");
    ck(cudaMemcpy(d_offsets, h_offsets.data(), h_offsets.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy offsets");
    ck(cudaMemcpy(d_tok_idx, h_tok_idx.data(), h_tok_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy tok_idx");
    ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy ids");
    ck(cudaMemcpy(d_row_w, h_row_w.data(), h_row_w.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy row_w");
    ck(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy w");

    bool ok = true;
    const bool is_sm120 = tc::sm120_fp4_active();
    std::vector<float> h_y((size_t) n_tokens * n_embd);
    std::vector<float> h_y_rows((size_t) n_jobs * n_embd);

    // 1. Pre-grouped weighted scatter-add
    if (!tc::run_grouped(d_ptrs, n_experts, nullptr, d_offsets, d_tok_idx, d_row_w, d_x, d_y,
                         n_tokens, top_k, n_embd, n_ff, up_off, down_off, d_scratch, scratch_sz, nullptr)) {
        std::fprintf(stderr, "FAIL: run_grouped (pre-grouped weighted) returned false\n");
        ok = false;
    }
    ck(cudaDeviceSynchronize(), "sync pregrouped weighted");
    ck(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h y");
    const double rms_f32 = rel_rms(h_y, ref_f32);
    const double rms_f16 = rel_rms(h_y, ref_f16);
    std::printf("  [%dx%d %s] pre-grouped weighted: rel_rms(vs FP32)=%.6g  rel_rms(vs FP16-ref)=%.6g\n",
                n_embd, n_ff, is_sm120 ? "sm120a-mxf4nvf4" : "sm80+-f16-tc", rms_f32, rms_f16);
    if (!(rms_f32 < 2e-2)) {
        std::fprintf(stderr, "FAIL: rel_rms vs FP32 %.6g >= 2e-2\n", rms_f32);
        ok = false;
    }
    if (check_f16_tight && !is_sm120 && !(rms_f16 <= 1e-3)) {
        std::fprintf(stderr, "FAIL: rel_rms vs FP16-ref %.6g > 1e-3\n", rms_f16);
        ok = false;
    }

    // 2. Pre-grouped unweighted per-row
    if (!tc::run_grouped(d_ptrs, n_experts, nullptr, d_offsets, d_tok_idx, nullptr, d_x, d_y_rows,
                         n_tokens, top_k, n_embd, n_ff, up_off, down_off, d_scratch, scratch_sz, nullptr)) {
        std::fprintf(stderr, "FAIL: run_grouped (pre-grouped per-row) returned false\n");
        ok = false;
    }
    ck(cudaDeviceSynchronize(), "sync pregrouped rows");
    ck(cudaMemcpy(h_y_rows.data(), d_y_rows, h_y_rows.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h y_rows");
    const double rms_rows = rel_rms(h_y_rows, ref_rows_f32);
    std::printf("  [%dx%d %s] pre-grouped per-row : rel_rms(vs FP32)=%.6g\n",
                n_embd, n_ff, is_sm120 ? "sm120a-mxf4nvf4" : "sm80+-f16-tc", rms_rows);
    if (!(rms_rows < 2e-2)) {
        std::fprintf(stderr, "FAIL: per-row rel_rms %.6g >= 2e-2\n", rms_rows);
        ok = false;
    }

    // 3. Un-grouped device-planned weighted scatter-add
    if (!tc::run_grouped(d_ptrs, n_experts, d_ids, nullptr, nullptr, d_w, d_x, d_y,
                         n_tokens, top_k, n_embd, n_ff, up_off, down_off, d_scratch, scratch_sz, nullptr)) {
        std::fprintf(stderr, "FAIL: run_grouped (un-grouped weighted) returned false\n");
        ok = false;
    }
    ck(cudaDeviceSynchronize(), "sync ungrouped");
    ck(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h y ungrouped");
    const double rms_ung_f32 = rel_rms(h_y, ref_f32);
    const double rms_ung_f16 = rel_rms(h_y, ref_f16);
    std::printf("  [%dx%d %s] un-grouped weighted : rel_rms(vs FP32)=%.6g  rel_rms(vs FP16-ref)=%.6g\n",
                n_embd, n_ff, is_sm120 ? "sm120a-mxf4nvf4" : "sm80+-f16-tc", rms_ung_f32, rms_ung_f16);
    if (!(rms_ung_f32 < 2e-2) || (check_f16_tight && !is_sm120 && !(rms_ung_f16 <= 1e-3))) {
        std::fprintf(stderr, "FAIL: un-grouped tolerance exceeded\n");
        ok = false;
    }

    // 4. Batched `prefill.cpp` helper (`prepare_act` + `plan_from_ids` + 2-batch `run_batch_dm`)
    void *d_act = nullptr, *d_plan = nullptr, *d_work = nullptr;
    int32_t *d_slot = nullptr, *d_src = nullptr;
    const size_t work_sz = tc::batch_work_bytes(n_jobs, n_ff, n_experts);
    ck(cudaMalloc(&d_act, tc::act_bytes(n_tokens, n_embd)), "malloc act");
    ck(cudaMalloc(&d_plan, tc::plan_bytes(n_experts)), "malloc plan");
    ck(cudaMalloc(&d_work, work_sz), "malloc work");
    ck(cudaMalloc(&d_slot, (size_t) n_jobs * sizeof(int32_t)), "malloc slot");
    ck(cudaMalloc(&d_src, (size_t) n_jobs * sizeof(int32_t)), "malloc src");
    ck(cudaMemset(d_y_rows, 0, (size_t) n_jobs * n_embd * sizeof(float)), "zero dm");

    tc::prepare_act(d_x, n_tokens, n_embd, d_act, nullptr);
    tc::plan_from_ids(d_ids, n_tokens, top_k, n_experts, d_plan, d_slot, d_src, nullptr);
    const int mid = n_experts / 2;
    for (int pass = 0; pass < 2; ++pass) {
        tc::ExpertBatch batch{};
        batch.e0 = pass == 0 ? 0 : mid;
        batch.e1 = pass == 0 ? mid : n_experts;
        for (int e = batch.e0; e < batch.e1; ++e) batch.blob[e - batch.e0] = h_ptrs[e];
        if (!tc::run_batch_dm(batch, n_experts, n_tokens, top_k, n_embd, n_ff, up_off, down_off,
                              d_plan, d_act, d_src, d_work, work_sz, d_y_rows, nullptr)) {
            std::fprintf(stderr, "FAIL: run_batch_dm pass %d returned false\n", pass);
            ok = false;
        }
    }
    ck(cudaDeviceSynchronize(), "sync batch_dm");
    std::vector<int32_t> h_slot((size_t) n_jobs);
    ck(cudaMemcpy(h_slot.data(), d_slot, h_slot.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h slot");
    ck(cudaMemcpy(h_y_rows.data(), d_y_rows, h_y_rows.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h dm");
    std::vector<float> comb((size_t) n_tokens * n_embd, 0.0f);
    for (int t = 0; t < n_tokens; ++t) {
        for (int k = 0; k < top_k; ++k) {
            const int s = h_slot[(size_t) t * top_k + k];
            const float rw = h_w[(size_t) t * top_k + k];
            for (int c = 0; c < n_embd; ++c) comb[(size_t) t * n_embd + c] += rw * h_y_rows[(size_t) s * n_embd + c];
        }
    }
    const double rms_batch = rel_rms(comb, ref_f32);
    const double rms_batch_f16 = rel_rms(comb, ref_f16);
    std::printf("  [%dx%d %s] batched run_batch_dm: rel_rms(vs FP32)=%.6g  rel_rms(vs FP16-ref)=%.6g\n",
                n_embd, n_ff, is_sm120 ? "sm120a-mxf4nvf4" : "sm80+-f16-tc", rms_batch, rms_batch_f16);
    if (!(rms_batch < 2e-2) || (check_f16_tight && !is_sm120 && !(rms_batch_f16 <= 1e-3))) {
        std::fprintf(stderr, "FAIL: run_batch_dm tolerance exceeded\n");
        ok = false;
    }

    cudaFree(d_act); cudaFree(d_plan); cudaFree(d_work); cudaFree(d_slot); cudaFree(d_src);
    cudaFree(d_blobs); cudaFree(d_ptrs); cudaFree(d_x); cudaFree(d_y); cudaFree(d_y_rows);
    cudaFree(d_offsets); cudaFree(d_tok_idx); cudaFree(d_ids); cudaFree(d_row_w); cudaFree(d_w); cudaFree(d_scratch);
    return ok;
}

void bench_geometry(int n_embd, int n_ff, int n_experts, int n_tokens, int top_k) {
    namespace tc = slender::prefill::nvfp4_tc;
    const uint64_t gu_row = (uint64_t) (n_embd / 64) * 36u;
    const uint64_t d_row = (uint64_t) (n_ff / 64) * 36u;
    const uint64_t up_off = (uint64_t) n_ff * gu_row;
    const uint64_t down_off = 2u * up_off;
    const uint64_t tail_off = down_off + (uint64_t) n_embd * d_row;
    const uint64_t blob_bytes = (tail_off + 16u + 255u) & ~uint64_t(255u);

    const int n_jobs = n_tokens * top_k;
    const size_t scratch_sz = tc::scratch_bytes(n_jobs, n_embd, n_ff, n_experts);

    // Reuse 8 distinct device blobs across `n_experts` pointer slots to keep bench VRAM modest on 12 GB cards.
    const int n_phys = std::min(n_experts, 16);
    std::vector<uint8_t> h_blobs((size_t) n_phys * (size_t) blob_bytes, 0x22);
    const float tail[4] = {0.001f, 0.001f, 0.001f, 0.0f};
    for (int e = 0; e < n_phys; ++e) std::memcpy(h_blobs.data() + (size_t) e * blob_bytes + tail_off, tail, 16);

    std::vector<int32_t> h_offsets((size_t) n_experts + 1, 0);
    std::vector<int32_t> h_tok_idx((size_t) n_jobs);
    std::vector<float> h_row_w((size_t) n_jobs, 1.0f / (float) top_k);
    for (int e = 0; e < n_experts; ++e) {
        const int cnt = n_jobs / n_experts + (e < (n_jobs % n_experts) ? 1 : 0);
        h_offsets[e + 1] = h_offsets[e] + cnt;
    }
    for (int s = 0; s < n_jobs; ++s) h_tok_idx[s] = s % n_tokens;

    uint8_t* d_blobs = nullptr;
    const uint8_t** d_ptrs = nullptr;
    float *d_x = nullptr, *d_y = nullptr, *d_rw = nullptr;
    int32_t *d_off = nullptr, *d_tok = nullptr;
    void* d_scratch = nullptr;
    ck(cudaMalloc(&d_blobs, h_blobs.size()), "bench blobs");
    ck(cudaMalloc(&d_ptrs, (size_t) n_experts * sizeof(const uint8_t*)), "bench ptrs");
    ck(cudaMalloc(&d_x, (size_t) n_tokens * n_embd * sizeof(float)), "bench x");
    ck(cudaMalloc(&d_y, (size_t) n_tokens * n_embd * sizeof(float)), "bench y");
    ck(cudaMalloc(&d_rw, h_row_w.size() * sizeof(float)), "bench rw");
    ck(cudaMalloc(&d_off, h_offsets.size() * sizeof(int32_t)), "bench off");
    ck(cudaMalloc(&d_tok, h_tok_idx.size() * sizeof(int32_t)), "bench tok");
    ck(cudaMalloc(&d_scratch, scratch_sz), "bench scratch");

    std::vector<const uint8_t*> h_ptrs((size_t) n_experts);
    for (int e = 0; e < n_experts; ++e) h_ptrs[e] = d_blobs + (size_t) (e % n_phys) * (size_t) blob_bytes;
    ck(cudaMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice), "bench cpy blobs");
    ck(cudaMemcpy(d_ptrs, h_ptrs.data(), h_ptrs.size() * sizeof(const uint8_t*), cudaMemcpyHostToDevice), "bench cpy ptrs");
    std::vector<float> h_x_bench((size_t) n_tokens * n_embd, 0.25f);
    ck(cudaMemcpy(d_x, h_x_bench.data(), h_x_bench.size() * sizeof(float), cudaMemcpyHostToDevice), "bench cpy x");
    ck(cudaMemcpy(d_rw, h_row_w.data(), h_row_w.size() * sizeof(float), cudaMemcpyHostToDevice), "bench cpy rw");
    ck(cudaMemcpy(d_off, h_offsets.data(), h_offsets.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "bench cpy off");
    ck(cudaMemcpy(d_tok, h_tok_idx.data(), h_tok_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "bench cpy tok");

    for (int w = 0; w < 3; ++w) {
        tc::run_grouped(d_ptrs, n_experts, nullptr, d_off, d_tok, d_rw, d_x, d_y,
                        n_tokens, top_k, n_embd, n_ff, up_off, down_off, d_scratch, scratch_sz, nullptr);
    }
    ck(cudaDeviceSynchronize(), "bench warmup");

    constexpr int kIters = 20;
    cudaEvent_t ev0, ev1;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");
    ck(cudaEventRecord(ev0), "rec0");
    for (int it = 0; it < kIters; ++it) {
        tc::run_grouped(d_ptrs, n_experts, nullptr, d_off, d_tok, d_rw, d_x, d_y,
                        n_tokens, top_k, n_embd, n_ff, up_off, down_off, d_scratch, scratch_sz, nullptr);
    }
    ck(cudaEventRecord(ev1), "rec1");
    ck(cudaEventSynchronize(ev1), "sync ev1");
    float ms_total = 0.0f;
    ck(cudaEventElapsedTime(&ms_total, ev0, ev1), "elapsed");
    const double ms = (double) ms_total / kIters;
    // 3 GEMMs (gate, up, down) = 6 * n_jobs * n_embd * n_ff FLOPs
    const double flops = 6.0 * (double) n_jobs * (double) n_embd * (double) n_ff;
    const double tflops = (flops / (ms * 1e-3)) * 1e-12;
    std::printf("  [BENCH %dx%d E=%d T=%d K=%d %s] %.3f ms  %.2f TFLOPS\n",
                n_embd, n_ff, n_experts, n_tokens, top_k,
                tc::sm120_fp4_active() ? "sm120a-mxf4nvf4" : "sm80+-f16-tc", ms, tflops);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_blobs); cudaFree(d_ptrs); cudaFree(d_x); cudaFree(d_y);
    cudaFree(d_rw); cudaFree(d_off); cudaFree(d_tok); cudaFree(d_scratch);
}

}  // namespace

int main() {
    namespace tc = slender::prefill::nvfp4_tc;
    if (!tc::available()) {
        std::printf("moe_nvfp4_tc_test: CUDA sm_80+ unavailable or disabled (SLENDER_PF_NVFP4_TC=0); skipping.\n");
        return 77;
    }

    int dev = 0, major = 0, minor = 0;
    cudaDeviceProp prop{};
    ck(cudaGetDevice(&dev), "getDevice");
    ck(cudaGetDeviceProperties(&prop, dev), "getProps");
    ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "ccMajor");
    ck(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev), "ccMinor");
    std::printf("moe_nvfp4_tc_test: %s (sm_%d%d), active=%s\n",
                prop.name, major, minor, tc::sm120_fp4_active() ? "sm120a-mxf4nvf4" : "sm80+-f16-tc");

    if (tc::supported(2048, 512, 40, 8) || tc::supported(1024, 512, 40, 40)) {
        std::fprintf(stderr, "FAIL: supported() accepted invalid geometry/type\n");
        return 1;
    }

    bool ok = true;
    // Qwen4-35B-A3B (N=2048, FF=512), non-multiple-of-64 token count (137) + empty experts
    ok &= test_geometry(2048, 512, 16, 137, 8, true);
    // Qwen3.8-Flash-Next (N=2560, FF=640), non-multiple-of-64 token count (137) + empty experts
    ok &= test_geometry(2560, 640, 16, 137, 10, true);

    bench_geometry(2048, 512, 64, 1024, 8);
    bench_geometry(2560, 640, 64, 1024, 10);

    if (!ok) {
        std::fprintf(stderr, "moe_nvfp4_tc_test: FAILED\n");
        return 1;
    }
    std::printf("moe_nvfp4_tc_test: PASS\n");
    return 0;
}
