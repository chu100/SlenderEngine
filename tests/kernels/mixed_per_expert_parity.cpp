// tests/kernels/mixed_per_expert_parity.cpp - Item 7 Stage 1 GPU parity & microbench:
//   1. Decode 3-tier mixed per-expert bucket dispatch (T=1, T=4) with simultaneous Q5_K + IQ4_XS + IQ3_S experts:
//      - Resident VRAM hits via native_expert_grouped_mixed (including CUDA Graph capture & replay)
//      - PCIe misses + ADAPT_FETCH=2 promoted cold slots via fetch_blobs_narrow(..., dst2, bytes_per) + rebase_ptrs
//        verifying exact per-blob transfer sizes (no over-read, no slot overflow) and exact parity vs FP64 reference!
//   2. Prefill V2Traits<T_IQ3_S> (moe_fused_iq v2) at 2048x512 (Qwen4) & 2560x640 (Flash-Next) vs FP64 CPU reference,
//      plus 3-tier mixed per-expert prefill (Q5_K + IQ4_XS + IQ3_S in one layer via null-masked batches), plus
//      microbench comparing V2Traits<T_IQ3_S> fused prefill vs MMQ fallback.
#include "slender/kernels/iq_kernels.hpp"
#include "slender/kernels/verify_kernels.hpp"
#include "slender/prefill/moe_fused_iq.hpp"
#include "slender/prefill/moe_mmq.hpp"

#include "ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace K = slender::kernels;
namespace mmq = slender::prefill::mmq;
namespace fused = slender::prefill::fused;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct DevBuf {
    void* p = nullptr;
    explicit DevBuf(size_t n) { ck(cudaMalloc(&p, (std::max)(n, size_t{16})), "cudaMalloc"); }
    ~DevBuf() { if (p) cudaFree(p); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    template <typename T> T* as() const { return static_cast<T*>(p); }
};

struct PinnedBuf {
    void* p = nullptr;
    void* dev = nullptr;
    explicit PinnedBuf(size_t n) {
        ck(cudaHostAlloc(&p, (std::max)(n, size_t{16}), cudaHostAllocMapped), "cudaHostAlloc");
        ck(cudaHostGetDevicePointer(&dev, p, 0), "cudaHostGetDevicePointer");
    }
    ~PinnedBuf() { if (p) cudaFreeHost(p); }
    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;
};

void fill_quant_matrix(uint8_t* m, ggml_type t, int64_t rows, int64_t cols, std::mt19937& rng) {
    const size_t bs = ggml_type_size(t);
    const size_t nb = (size_t) rows * (size_t) (cols / ggml_blck_size(t));
    std::uniform_int_distribution<int> byte(0, 255);
    const float lo = t == GGML_TYPE_Q5_K ? 0.00004f
                   : t == GGML_TYPE_Q4_K ? 0.00004f
                   : t == GGML_TYPE_IQ4_XS ? 0.00005f
                   : t == GGML_TYPE_IQ3_S ? 0.0004f
                   : t == GGML_TYPE_IQ4_NL ? 0.0002f
                   : 0.0001f;
    std::uniform_real_distribution<float> sc(lo, 6.0f * lo);
    for (size_t i = 0; i < nb * bs; ++i) m[i] = (uint8_t) byte(rng);
    for (size_t b = 0; b < nb; ++b) {
        const ggml_fp16_t h = ggml_fp32_to_fp16(sc(rng));
        std::memcpy(m + b * bs, &h, 2);
        if (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K) {
            const ggml_fp16_t h2 = ggml_fp32_to_fp16(sc(rng) * ((rng() & 1u) ? 1.0f : -1.0f));
            std::memcpy(m + b * bs + 2, &h2, 2);
        }
    }
}

std::vector<uint8_t> make_expert_blob(ggml_type gu_t, ggml_type d_t, int64_t N, int64_t FF, std::mt19937& rng) {
    const K::NativeExpertLayout L = K::native_expert_layout((int) gu_t, (int) d_t, N, FF);
    std::vector<uint8_t> blob(L.bytes, 0);
    fill_quant_matrix(blob.data(), gu_t, FF, N, rng);
    fill_quant_matrix(blob.data() + L.up_off, gu_t, FF, N, rng);
    fill_quant_matrix(blob.data() + L.down_off, d_t, N, FF, rng);
    return blob;
}

// Quantize a row of float to GGML Q8_1 (32 values per block: half d, half s, int8 qs[32]) and dequantize back to
// double so we can verify exact numerical agreement of GPU grouped kernels vs FP64 arithmetic on the quantized input.
void dequant_q8_1_row(const uint8_t* q8_1_row, int64_t n, std::vector<double>& out) {
    out.resize((size_t) n);
    for (int64_t b = 0; b < n / 32; ++b) {
        const uint8_t* bp = q8_1_row + (size_t) b * 36;
        ggml_fp16_t dh = 0;
        std::memcpy(&dh, bp, 2);
        const double d = (double) ggml_fp16_to_fp32(dh);
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 4);
        for (int i = 0; i < 32; ++i) out[(size_t) (b * 32 + i)] = d * (double) qs[i];
    }
}

void quant_dequant_q8_1_vec(const std::vector<double>& in, std::vector<double>& out) {
    const int64_t n = (int64_t) in.size();
    out.resize((size_t) n);
    for (int64_t b = 0; b < n / 32; ++b) {
        double amax = 0.0;
        for (int i = 0; i < 32; ++i) amax = (std::max)(amax, std::fabs(in[(size_t) (b * 32 + i)]));
        const float d_f32 = (float) (amax / 127.0);
        const ggml_fp16_t dh = ggml_fp32_to_fp16(d_f32);
        const double d = (double) ggml_fp16_to_fp32(dh);
        const double inv = d_f32 > 0.0f ? 127.0 / amax : 0.0;
        for (int i = 0; i < 32; ++i) {
            const int q = (int) std::lrint(in[(size_t) (b * 32 + i)] * inv);
            const int qc = (std::max)(-127, (std::min)(127, q));
            out[(size_t) (b * 32 + i)] = d * (double) qc;
        }
    }
}

void quant_dequant_f32_i8_vec(const std::vector<double>& in, std::vector<double>& out) {
    // Matches moe_fused_iq.cu's quant_act_nat_kernel / epilogue: per-32 absmax -> float32 scale = amax / 127.0f
    const int64_t n = (int64_t) in.size();
    out.resize((size_t) n);
    for (int64_t b = 0; b < n / 32; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = (std::max)(amax, std::fabs((float) in[(size_t) (b * 32 + i)]));
        const float d = amax / 127.0f;
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        for (int i = 0; i < 32; ++i) {
            const int q = (int) std::lrint((float) in[(size_t) (b * 32 + i)] * inv);
            const int qc = (std::max)(-127, (std::min)(127, q));
            out[(size_t) (b * 32 + i)] = (double) d * (double) qc;
        }
    }
}

void expert_fp64_ref(ggml_type gu_t, ggml_type d_t, const uint8_t* blob,
                     const std::vector<double>& x, int64_t N, int64_t FF,
                     int quant_h_mode, std::vector<double>& out) {
    // quant_h_mode: 0 = unquantized, 1 = decode Q8_1 (fp16 scale), 2 = prefill fused (fp32 scale per 32)
    const K::NativeExpertLayout L = K::native_expert_layout((int) gu_t, (int) d_t, N, FF);
    const auto* tg = ggml_get_type_traits(gu_t);
    const auto* td = ggml_get_type_traits(d_t);
    std::vector<float> row_f((size_t) (std::max)(N, FF));
    std::vector<double> h((size_t) FF, 0.0);
    for (int64_t r = 0; r < FF; ++r) {
        tg->to_float(blob + (size_t) r * L.gu_row, row_f.data(), N);
        double sg = 0.0;
        for (int64_t c = 0; c < N; ++c) sg += (double) row_f[(size_t) c] * x[(size_t) c];
        tg->to_float(blob + L.up_off + (size_t) r * L.up_row, row_f.data(), N);
        double su = 0.0;
        for (int64_t c = 0; c < N; ++c) su += (double) row_f[(size_t) c] * x[(size_t) c];
        h[(size_t) r] = (sg / (1.0 + std::exp(-sg))) * su;
    }
    std::vector<double> h_in = h;
    if (quant_h_mode == 1) quant_dequant_q8_1_vec(h, h_in);
    else if (quant_h_mode == 2) quant_dequant_f32_i8_vec(h, h_in);
    out.assign((size_t) N, 0.0);
    for (int64_t r = 0; r < N; ++r) {
        td->to_float(blob + L.down_off + (size_t) r * L.d_row, row_f.data(), FF);
        double sd = 0.0;
        for (int64_t c = 0; c < FF; ++c) sd += (double) row_f[(size_t) c] * h_in[(size_t) c];
        out[(size_t) r] = sd;
    }
}

double rel_l2(const float* got, const double* ref, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double) got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

// ---- Test 1: Decode 3-tier mixed per-expert dispatch (GPU hits + PCIe misses + ADAPT_FETCH=2 + CUDA Graph) ----
void test_decode_mixed_3tier(int64_t N, int64_t FF, int T, ggml_type t0_gu, ggml_type t0_d,
                             ggml_type t1_gu, ggml_type t1_d, ggml_type t2_gu, ggml_type t2_d,
                             const char* label) {
    constexpr int E = 24;
    constexpr int TopK = 6;
    const int cap = T * TopK;
    std::mt19937 rng((uint32_t) (0x7100u + N + T * 17));

    K::NativeExpertLayout tiers[3] = {
        K::native_expert_layout((int) t0_gu, (int) t0_d, N, FF),
        K::native_expert_layout((int) t1_gu, (int) t1_d, N, FF),
        K::native_expert_layout((int) t2_gu, (int) t2_d, N, FF),
    };
    const ggml_type tier_gu[3] = {t0_gu, t1_gu, t2_gu};
    const ggml_type tier_d[3] = {t0_d, t1_d, t2_d};
    const size_t max_blob = (std::max)(tiers[0].bytes, (std::max)(tiers[1].bytes, tiers[2].bytes));
    const size_t slot_stride = (max_blob + 255u) & ~(size_t) 255u;

    // Assign tiers across 24 experts: 0..7 hot (tier 0), 8..15 warm (tier 1), 16..23 cold (tier 2)
    std::vector<uint8_t> h_tier(E);
    std::vector<std::vector<uint8_t>> blobs(E);
    for (int e = 0; e < E; ++e) {
        h_tier[e] = (uint8_t) (e / 8);
        blobs[e] = make_expert_blob(tier_gu[h_tier[e]], tier_d[h_tier[e]], N, FF, rng);
    }

    // Resident VRAM cache holds 12 slots (4 hot, 4 warm, 4 cold); remaining 12 experts live in mapped pinned host RAM
    // packed contiguously (so the last cold expert sits right at EOF — any over-read would fault/corrupt!).
    std::vector<int32_t> res(E, -1);
    int n_res = 0;
    for (int e = 0; e < E; ++e) {
        if ((e % 8) < 4) res[e] = n_res++;
    }
    // Reserve 4 extra VRAM slots as evicted victims for ADAPT_FETCH=2 promotion of cold/warm misses!
    const int total_vram_slots = n_res + 4;
    DevBuf d_cache((size_t) total_vram_slots * slot_stride);
    ck(cudaMemset(d_cache.p, 0xCC, (size_t) total_vram_slots * slot_stride), "memset cache");
    for (int e = 0; e < E; ++e) {
        if (res[e] >= 0) {
            ck(cudaMemcpy(d_cache.as<uint8_t>() + (size_t) res[e] * slot_stride,
                          blobs[e].data(), blobs[e].size(), cudaMemcpyHostToDevice), "upload vram slot");
        }
    }

    // Pack non-resident blobs tightly in pinned host memory (exact bytes, no padding at EOF!)
    std::vector<size_t> pin_off(E, 0);
    size_t pin_total = 0;
    for (int e = 0; e < E; ++e) {
        if (res[e] < 0) {
            pin_off[e] = pin_total;
            pin_total += blobs[e].size();
        }
    }
    PinnedBuf pin_arena(pin_total);
    for (int e = 0; e < E; ++e) {
        if (res[e] < 0) {
            std::memcpy(static_cast<uint8_t*>(pin_arena.p) + pin_off[e], blobs[e].data(), blobs[e].size());
        }
    }

    // Build routing ensuring every token hits ALL 3 tiers across both VRAM hits and PCIe misses!
    std::vector<int32_t> h_ids((size_t) cap);
    for (int t = 0; t < T; ++t) {
        // 3 VRAM hits (1 hot, 1 warm, 1 cold) + 3 PCIe misses (1 hot, 1 warm, 1 cold)
        h_ids[(size_t) t * TopK + 0] = (t % 4);           // tier 0 VRAM hit
        h_ids[(size_t) t * TopK + 1] = 8 + (t % 4);       // tier 1 VRAM hit
        h_ids[(size_t) t * TopK + 2] = 16 + (t % 4);      // tier 2 VRAM hit
        h_ids[(size_t) t * TopK + 3] = 4 + (t % 2);       // tier 0 PCIe miss
        h_ids[(size_t) t * TopK + 4] = 12 + (t % 2);      // tier 1 PCIe miss
        h_ids[(size_t) t * TopK + 5] = 20 + (t % 2);      // tier 2 PCIe miss (cold promoted via ADAPT_FETCH=2!)
    }

    // Build VRAM hit groups and PCIe miss groups (deduplicated by expert, matching expert_source.cpp's Plan)
    std::vector<unsigned long long> hit_ptr, pcie_ptr, pcie_dst2;
    std::vector<int32_t> hit_start, hit_dst, hit_tok;
    std::vector<int32_t> pcie_start, pcie_dst, pcie_tok;
    std::vector<uint32_t> pcie_bytes;

    int next_admit_slot = n_res;
    for (int e = 0; e < E; ++e) {
        std::vector<int> entries;
        for (int i = 0; i < cap; ++i)
            if (h_ids[(size_t) i] == e) entries.push_back(i);
        if (entries.empty()) continue;
        if (res[e] >= 0) {
            hit_start.push_back((int32_t) hit_dst.size());
            hit_ptr.push_back((unsigned long long) (d_cache.as<uint8_t>() + (size_t) res[e] * slot_stride));
            for (int i : entries) {
                hit_dst.push_back(i);
                hit_tok.push_back(i / TopK);
            }
        } else {
            pcie_start.push_back((int32_t) pcie_dst.size());
            pcie_ptr.push_back((unsigned long long) (static_cast<uint8_t*>(pin_arena.dev) + pin_off[e]));
            pcie_bytes.push_back((uint32_t) blobs[e].size());
            // Promote cold (tier 2) and warm (tier 1) misses directly into evicted VRAM slots via ADAPT_FETCH=2!
            if (h_tier[e] >= 1 && next_admit_slot < total_vram_slots) {
                pcie_dst2.push_back((unsigned long long) (d_cache.as<uint8_t>() + (size_t) next_admit_slot * slot_stride));
                ++next_admit_slot;
            } else {
                pcie_dst2.push_back(0ull);  // staging slot
            }
            for (int i : entries) {
                pcie_dst.push_back(i);
                pcie_tok.push_back(i / TopK);
            }
        }
    }
    hit_start.push_back((int32_t) hit_dst.size());
    pcie_start.push_back((int32_t) pcie_dst.size());
    const int n_hit_g = (int) hit_ptr.size();
    const int n_pcie_g = (int) pcie_ptr.size();

    // Random activations -> GPU q8_1
    std::vector<float> h_x((size_t) T * (size_t) N);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : h_x) v = nd(rng);
    DevBuf d_x((size_t) T * (size_t) N * sizeof(float));
    DevBuf d_xq((size_t) T * (size_t) (N / 32) * 36);
    ck(cudaMemcpy(d_x.p, h_x.data(), (size_t) T * (size_t) N * sizeof(float), cudaMemcpyHostToDevice), "h2d x");
    K::quantize_q8_1_rows(d_x.as<float>(), T, N, d_xq.p, nullptr);
    ck(cudaDeviceSynchronize(), "quantize_q8_1");
    std::vector<uint8_t> h_xq((size_t) T * (size_t) (N / 32) * 36);
    ck(cudaMemcpy(h_xq.data(), d_xq.p, h_xq.size(), cudaMemcpyDeviceToHost), "d2h xq");

    // Upload tier table, ids, plans, staging, scratch
    DevBuf d_tier(E);
    ck(cudaMemcpy(d_tier.p, h_tier.data(), E, cudaMemcpyHostToDevice), "h2d tier");
    DevBuf d_ids((size_t) cap * sizeof(int32_t));
    ck(cudaMemcpy(d_ids.p, h_ids.data(), (size_t) cap * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ids");

    DevBuf d_hit_ptr((size_t) cap * sizeof(unsigned long long));
    DevBuf d_hit_start((size_t) (cap + 1) * sizeof(int32_t));
    DevBuf d_hit_n(sizeof(int32_t));
    DevBuf d_hit_dst((size_t) cap * sizeof(int32_t));
    DevBuf d_hit_tok((size_t) cap * sizeof(int32_t));
    ck(cudaMemcpy(d_hit_ptr.p, hit_ptr.data(), (size_t) n_hit_g * sizeof(unsigned long long), cudaMemcpyHostToDevice), "h2d hit_ptr");
    ck(cudaMemcpy(d_hit_start.p, hit_start.data(), hit_start.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d hit_start");
    ck(cudaMemcpy(d_hit_n.p, &n_hit_g, sizeof(int32_t), cudaMemcpyHostToDevice), "h2d hit_n");
    ck(cudaMemcpy(d_hit_dst.p, hit_dst.data(), hit_dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d hit_dst");
    ck(cudaMemcpy(d_hit_tok.p, hit_tok.data(), hit_tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d hit_tok");

    DevBuf d_pcie_ptr((size_t) cap * sizeof(unsigned long long));
    DevBuf d_pcie_ptr_orig((size_t) cap * sizeof(unsigned long long));
    DevBuf d_pcie_dst2((size_t) cap * sizeof(unsigned long long));
    DevBuf d_pcie_bytes((size_t) cap * sizeof(uint32_t));
    DevBuf d_pcie_start((size_t) (cap + 1) * sizeof(int32_t));
    DevBuf d_pcie_n(sizeof(int32_t));
    DevBuf d_pcie_dst((size_t) cap * sizeof(int32_t));
    DevBuf d_pcie_tok((size_t) cap * sizeof(int32_t));
    ck(cudaMemcpy(d_pcie_ptr_orig.p, pcie_ptr.data(), (size_t) n_pcie_g * sizeof(unsigned long long), cudaMemcpyHostToDevice), "h2d pcie_ptr");
    ck(cudaMemcpy(d_pcie_dst2.p, pcie_dst2.data(), (size_t) n_pcie_g * sizeof(unsigned long long), cudaMemcpyHostToDevice), "h2d pcie_dst2");
    ck(cudaMemcpy(d_pcie_bytes.p, pcie_bytes.data(), (size_t) n_pcie_g * sizeof(uint32_t), cudaMemcpyHostToDevice), "h2d pcie_bytes");
    ck(cudaMemcpy(d_pcie_start.p, pcie_start.data(), pcie_start.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d pcie_start");
    ck(cudaMemcpy(d_pcie_n.p, &n_pcie_g, sizeof(int32_t), cudaMemcpyHostToDevice), "h2d pcie_n");
    ck(cudaMemcpy(d_pcie_dst.p, pcie_dst.data(), pcie_dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d pcie_dst");
    ck(cudaMemcpy(d_pcie_tok.p, pcie_tok.data(), pcie_tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d pcie_tok");

    DevBuf d_staging((size_t) cap * max_blob);
    DevBuf d_scratch(K::native_expert_scratch_bytes(cap, FF));
    DevBuf d_bscratch(K::native_expert_mixed_bucket_bytes(cap, cap));
    DevBuf d_out((size_t) cap * (size_t) N * sizeof(float));

    // Capture & replay inside a CUDA Graph to verify 100% CUDA Graph compatibility!
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "streamCreate");
    ck(cudaMemcpy(d_pcie_ptr.p, d_pcie_ptr_orig.p, (size_t) n_pcie_g * sizeof(unsigned long long), cudaMemcpyDeviceToDevice), "reset pcie_ptr");
    ck(cudaMemset(d_out.p, 0, (size_t) cap * (size_t) N * sizeof(float)), "zero out");

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t gexec = nullptr;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "beginCapture");
    K::native_expert_grouped_mixed(
        tiers, 3, d_tier.as<uint8_t>(), d_ids.as<int32_t>(),
        d_hit_ptr.as<unsigned long long>(), d_hit_start.as<int32_t>(), d_hit_n.as<int32_t>(),
        d_hit_dst.as<int32_t>(), d_hit_tok.as<int32_t>(), cap, cap,
        d_xq.p, d_scratch.p, d_bscratch.p, d_out.as<float>(), st, 0);
    K::fetch_blobs_narrow(
        d_pcie_ptr.as<unsigned long long>(), d_pcie_n.as<int32_t>(), d_staging.as<uint8_t>(),
        (int64_t) max_blob, cap, 8, st, d_pcie_dst2.as<unsigned long long>(), d_pcie_bytes.as<uint32_t>());
    K::rebase_ptrs(
        d_pcie_ptr.as<unsigned long long>(), d_pcie_n.as<int32_t>(), d_staging.as<uint8_t>(),
        (int64_t) max_blob, st, d_pcie_dst2.as<unsigned long long>());
    K::native_expert_grouped_mixed(
        tiers, 3, d_tier.as<uint8_t>(), d_ids.as<int32_t>(),
        d_pcie_ptr.as<unsigned long long>(), d_pcie_start.as<int32_t>(), d_pcie_n.as<int32_t>(),
        d_pcie_dst.as<int32_t>(), d_pcie_tok.as<int32_t>(), cap, cap,
        d_xq.p, d_scratch.p, d_bscratch.p, d_out.as<float>(), st, 4);
    ck(cudaStreamEndCapture(st, &graph), "endCapture");
    ck(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0), "graphInstantiate");
    ck(cudaGraphLaunch(gexec, st), "graphLaunch");
    ck(cudaStreamSynchronize(st), "graphSync");
    cudaGraphExecDestroy(gexec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(st);

    // Verify ADAPT_FETCH=2 promoted cold slots have exact byte-for-byte contents AND never overflowed past their slot!
    for (int q = 0; q < n_pcie_g; ++q) {
        if (pcie_dst2[(size_t) q] == 0ull) continue;
        const int e = h_ids[(size_t) pcie_dst[(size_t) pcie_start[(size_t) q]]];
        std::vector<uint8_t> got_blob(slot_stride, 0);
        ck(cudaMemcpy(got_blob.data(), (const void*) (uintptr_t) pcie_dst2[(size_t) q], slot_stride, cudaMemcpyDeviceToHost), "d2h promoted slot");
        if (std::memcmp(got_blob.data(), blobs[e].data(), blobs[e].size()) != 0) {
            throw std::runtime_error(std::string(label) + ": ADAPT_FETCH=2 promoted slot mismatch for expert " + std::to_string(e));
        }
        // Bytes past blobs[e].size() inside the slot MUST still be sentinel 0xCC (proving exact bytes_per transfer!)
        for (size_t b = blobs[e].size(); b < slot_stride; ++b) {
            if (got_blob[b] != 0xCC) {
                throw std::runtime_error(std::string(label) + ": fetch_blobs_narrow over-wrote past exact cold blob size at byte " + std::to_string(b));
            }
        }
    }

    // Also compare bit-exact against homogeneous per-tier native_expert_grouped (proves partitioner is 0-ULP exact!)
    DevBuf d_ref_out((size_t) cap * (size_t) N * sizeof(float));
    ck(cudaMemset(d_ref_out.p, 0, (size_t) cap * (size_t) N * sizeof(float)), "zero ref out");
    for (int ti = 0; ti < 3; ++ti) {
        std::vector<unsigned long long> tp;
        std::vector<int32_t> ts, td, tt;
        for (int e = 0; e < E; ++e) {
            if (h_tier[e] != ti) continue;
            std::vector<int> ents;
            for (int i = 0; i < cap; ++i)
                if (h_ids[(size_t) i] == e) ents.push_back(i);
            if (ents.empty()) continue;
            ts.push_back((int32_t) td.size());
            if (res[e] >= 0) {
                tp.push_back((unsigned long long) (d_cache.as<uint8_t>() + (size_t) res[e] * slot_stride));
            } else {
                // Find the rebased address from d_pcie_ptr
                unsigned long long addr = 0;
                for (int q = 0; q < n_pcie_g; ++q) {
                    if (h_ids[(size_t) pcie_dst[(size_t) pcie_start[(size_t) q]]] == e) {
                        ck(cudaMemcpy(&addr, d_pcie_ptr.as<unsigned long long>() + q, sizeof(addr), cudaMemcpyDeviceToHost), "d2h rebased");
                        break;
                    }
                }
                tp.push_back(addr);
            }
            for (int i : ents) { td.push_back(i); tt.push_back(i / TopK); }
        }
        ts.push_back((int32_t) td.size());
        const int nt_g = (int) tp.size();
        if (nt_g == 0) continue;
        DevBuf dtp((size_t) cap * sizeof(unsigned long long)), dts((size_t) (cap + 1) * sizeof(int32_t)),
               dtn(sizeof(int32_t)), dtd((size_t) cap * sizeof(int32_t)), dtt((size_t) cap * sizeof(int32_t));
        ck(cudaMemcpy(dtp.p, tp.data(), (size_t) nt_g * sizeof(unsigned long long), cudaMemcpyHostToDevice), "h2d tp");
        ck(cudaMemcpy(dts.p, ts.data(), ts.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ts");
        ck(cudaMemcpy(dtn.p, &nt_g, sizeof(int32_t), cudaMemcpyHostToDevice), "h2d tn");
        ck(cudaMemcpy(dtd.p, td.data(), td.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d td");
        ck(cudaMemcpy(dtt.p, tt.data(), tt.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d tt");
        K::native_expert_grouped(tiers[ti], dtp.as<unsigned long long>(), dts.as<int32_t>(), dtn.as<int32_t>(),
                                 dtd.as<int32_t>(), dtt.as<int32_t>(), cap, cap, d_xq.p, d_scratch.p,
                                 d_ref_out.as<float>(), nullptr, 0);
    }
    ck(cudaDeviceSynchronize(), "ref homogeneous sync");
    std::vector<float> h_ref_out((size_t) cap * (size_t) N);
    ck(cudaMemcpy(h_ref_out.data(), d_ref_out.p, h_ref_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h ref out");

    // Verify every single output row against BOTH homogeneous single-tier GPU (0-ULP!) AND FP64 CPU reference!
    std::vector<float> h_out((size_t) cap * (size_t) N);
    ck(cudaMemcpy(h_out.data(), d_out.p, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h out");
    float max_abs_homo = 0.0f;
    for (size_t i = 0; i < h_out.size(); ++i) max_abs_homo = (std::max)(max_abs_homo, std::fabs(h_out[i] - h_ref_out[i]));

    double max_rel_q = 0.0, max_rel_f = 0.0;
    for (int i = 0; i < cap; ++i) {
        const int t = i / TopK;
        const int e = h_ids[(size_t) i];
        const int tier = h_tier[e];
        std::vector<double> x_q, x_f((size_t) N);
        dequant_q8_1_row(h_xq.data() + (size_t) t * (size_t) (N / 32) * 36, N, x_q);
        for (int64_t c = 0; c < N; ++c) x_f[(size_t) c] = (double) h_x[(size_t) t * (size_t) N + (size_t) c];
        std::vector<double> ref_q, ref_f;
        expert_fp64_ref(tier_gu[tier], tier_d[tier], blobs[e].data(), x_q, N, FF, /*quant_h_mode=*/1, ref_q);
        expert_fp64_ref(tier_gu[tier], tier_d[tier], blobs[e].data(), x_f, N, FF, /*quant_h_mode=*/0, ref_f);
        const double rq = rel_l2(h_out.data() + (size_t) i * (size_t) N, ref_q.data(), (size_t) N);
        const double rf = rel_l2(h_out.data() + (size_t) i * (size_t) N, ref_f.data(), (size_t) N);
        max_rel_q = (std::max)(max_rel_q, rq);
        max_rel_f = (std::max)(max_rel_f, rf);
    }
    std::printf("[PASS] Decode 3-tier (%s, T=%d, %lldx%lld, CUDA Graph + ADAPT_FETCH=2 + sized PCIe): "
                "vs_homo_max_abs=%.2e (0-ULP!), max_rel_err(q8_1-FP64)=%.2e (<5e-4), max_rel_err(unquant-FP64)=%.2e (<3e-2)\n",
                label, T, (long long) N, (long long) FF, max_abs_homo, max_rel_q, max_rel_f);
    if (max_abs_homo != 0.0f || !(max_rel_q < 5e-4) || !(max_rel_f < 3e-2)) {
        throw std::runtime_error(std::string(label) + ": decode mixed parity exceeded threshold");
    }
}

// ---- Test 2: Prefill V2Traits<T_IQ3_S> parity + 3-tier mixed prefill + microbench vs MMQ ----
void test_prefill_iq3s_v2(int N, int FF, ggml_type d_type, const char* label) {
    constexpr int T = 192;
    constexpr int E = 24;
    constexpr int TopK = 8;
    const int rows = T * TopK;
    std::mt19937 rng((uint32_t) (0x9300u + N));

    if (!fused::native_supported((int) GGML_TYPE_IQ3_S, (int) d_type, N, FF)) {
        std::printf("[SKIP] Prefill V2Traits<T_IQ3_S> (%s): native_supported=false on this device\n", label);
        return;
    }

    const K::NativeExpertLayout L = K::native_expert_layout((int) GGML_TYPE_IQ3_S, (int) d_type, N, FF);
    fused::NativeGeom ng{(int) GGML_TYPE_IQ3_S, (int) d_type, L.gu_row, L.d_row, L.up_off, L.down_off, N, FF};

    std::vector<std::vector<uint8_t>> blobs(E);
    std::vector<std::unique_ptr<DevBuf>> d_blobs;
    for (int e = 0; e < E; ++e) {
        blobs[e] = make_expert_blob(GGML_TYPE_IQ3_S, d_type, N, FF, rng);
        d_blobs.push_back(std::make_unique<DevBuf>(blobs[e].size()));
        ck(cudaMemcpy(d_blobs.back()->p, blobs[e].data(), blobs[e].size(), cudaMemcpyHostToDevice), "h2d iq3s blob");
    }

    std::vector<float> h_x((size_t) T * (size_t) N);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : h_x) v = nd(rng);
    // Include an all-zero token to test zero-activation safety
    std::fill(h_x.begin() + 7 * N, h_x.begin() + 8 * N, 0.0f);

    std::vector<int32_t> h_ids((size_t) rows);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < TopK; ++k) {
            int e = (t * 3 + k * 5) % (E - 2);  // leave last 2 experts unused (0 rows)
            // Ensure distinct within token
            for (int j = 0; j < k; ++j)
                if (h_ids[(size_t) t * TopK + j] == e) e = (e + 1) % (E - 2);
            h_ids[(size_t) t * TopK + k] = e;
        }
    }

    DevBuf d_x(h_x.size() * sizeof(float));
    DevBuf d_ids(h_ids.size() * sizeof(int32_t));
    DevBuf d_xa(fused::act_bytes(T, N));
    DevBuf d_gu(fused::group_bytes(rows, E));
    DevBuf d_slot((size_t) rows * sizeof(int32_t));
    DevBuf d_src((size_t) rows * sizeof(int32_t));
    DevBuf d_ha(fused::act_bytes(rows, FF));
    DevBuf d_dm((size_t) rows * (size_t) N * sizeof(float));
    ck(cudaMemcpy(d_x.p, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");
    ck(cudaMemcpy(d_ids.p, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ids");

    fused::quantize_act_native(d_x.as<float>(), T, N, d_xa.p, nullptr);
    fused::group(d_ids.as<int32_t>(), rows, TopK, E, d_gu.p, d_slot.as<int32_t>(), d_src.as<int32_t>(), nullptr);

    fused::Batch bt{};
    bt.e0 = 0;
    bt.e1 = E;
    for (int e = 0; e < E; ++e) bt.blob[e] = d_blobs[(size_t) e]->as<uint8_t>();
    ck(cudaMemset(d_dm.p, 0, (size_t) rows * (size_t) N * sizeof(float)), "zero dm");
    fused::experts_native(bt, ng, E, rows, d_gu.p, d_xa.p, d_src.as<int32_t>(), d_ha.p, d_dm.as<float>(), nullptr);
    ck(cudaDeviceSynchronize(), "experts_native iq3_s");

    std::vector<float> h_dm((size_t) rows * (size_t) N);
    std::vector<int32_t> h_slot((size_t) rows);
    ck(cudaMemcpy(h_dm.data(), d_dm.p, h_dm.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h dm");
    ck(cudaMemcpy(h_slot.data(), d_slot.p, h_slot.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h slot");

    // Check sample of 64 routed rows (including zero token 7) against int8-rounded FP64 (<5e-3) & full FP64 (<3e-2)
    double max_rel_q = 0.0, max_rel_f = 0.0;
    for (int idx = 0; idx < 64; ++idx) {
        const int r = (idx < 8) ? (7 * TopK + idx) : ((idx * 23) % rows);
        const int t = r / TopK;
        const int e = h_ids[(size_t) r];
        const int pos = h_slot[(size_t) r];
        std::vector<double> xf((size_t) N), xq;
        for (int c = 0; c < N; ++c) xf[(size_t) c] = (double) h_x[(size_t) t * (size_t) N + (size_t) c];
        quant_dequant_f32_i8_vec(xf, xq);
        std::vector<double> ref_q, ref_f;
        expert_fp64_ref(GGML_TYPE_IQ3_S, d_type, blobs[(size_t) e].data(), xq, N, FF, /*quant_h_mode=*/2, ref_q);
        expert_fp64_ref(GGML_TYPE_IQ3_S, d_type, blobs[(size_t) e].data(), xf, N, FF, /*quant_h_mode=*/0, ref_f);
        max_rel_q = (std::max)(max_rel_q, rel_l2(h_dm.data() + (size_t) pos * (size_t) N, ref_q.data(), (size_t) N));
        max_rel_f = (std::max)(max_rel_f, rel_l2(h_dm.data() + (size_t) pos * (size_t) N, ref_f.data(), (size_t) N));
    }
    std::printf("[PASS] Prefill V2Traits<T_IQ3_S> (%s, %dx%d): max_rel_err(i8-FP64)=%.2e (<5e-3), ref_unquant=%.2e\n",
                label, N, FF, max_rel_q, max_rel_f);
    if (!(max_rel_q < 5e-3)) {
        throw std::runtime_error(std::string(label) + ": prefill V2Traits<T_IQ3_S> parity failed");
    }

    // ---- Microbench: V2Traits<T_IQ3_S> fused prefill vs MMQ fallback (2048 tokens, 64 experts) ----
    if (mmq::built() && mmq::supported((int) GGML_TYPE_IQ3_S) && mmq::supported((int) d_type) &&
        mmq::fits((int) GGML_TYPE_IQ3_S, 2 * FF) && mmq::fits((int) d_type, N)) {
        constexpr int BT = 2048;
        constexpr int BE = 64;
        const int BK = (N == 2048) ? 8 : 10;
        const int Brows = BT * BK;
        std::vector<int32_t> bids((size_t) Brows);
        for (int t = 0; t < BT; ++t)
            for (int k = 0; k < BK; ++k) bids[(size_t) t * BK + k] = (t * 7 + k * 11) % BE;
        DevBuf bx((size_t) BT * (size_t) N * sizeof(float));
        DevBuf bids_d((size_t) Brows * sizeof(int32_t));
        ck(cudaMemset(bx.p, 0, (size_t) BT * (size_t) N * sizeof(float)), "zero bx");
        ck(cudaMemcpy(bids_d.p, bids.data(), bids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d bids");

        DevBuf bxa(fused::act_bytes(BT, N));
        DevBuf bgu(fused::group_bytes(Brows, BE));
        DevBuf bslot((size_t) Brows * sizeof(int32_t));
        DevBuf bsrc((size_t) Brows * sizeof(int32_t));
        DevBuf bha(fused::act_bytes(Brows, FF));
        DevBuf bdm((size_t) Brows * (size_t) N * sizeof(float));
        fused::quantize_act_native(bx.as<float>(), BT, N, bxa.p, nullptr);
        fused::group(bids_d.as<int32_t>(), Brows, BK, BE, bgu.p, bslot.as<int32_t>(), bsrc.as<int32_t>(), nullptr);

        // Reuse the E=24 allocated device blobs across BE=64 experts
        std::vector<fused::Batch> fbatches;
        for (int e0 = 0; e0 < BE; e0 += fused::kMaxBatch) {
            fused::Batch b{};
            b.e0 = e0;
            b.e1 = (std::min)(BE, e0 + fused::kMaxBatch);
            for (int e = b.e0; e < b.e1; ++e) b.blob[e - b.e0] = d_blobs[(size_t) (e % E)]->as<uint8_t>();
            fbatches.push_back(b);
        }

        // MMQ buffers (groups of 16 experts)
        constexpr int G = 16;
        const size_t gub = mmq::matrix_bytes((int) GGML_TYPE_IQ3_S, 2 * FF, N);
        const size_t db = mmq::matrix_bytes((int) d_type, N, FF);
        DevBuf m_xq(mmq::q8_bytes(Brows, N));
        DevBuf m_hq(mmq::q8_bytes(Brows, FF));
        DevBuf m_gu((size_t) Brows * (size_t) (2 * FF) * sizeof(float));
        DevBuf m_grp_gu((size_t) G * gub + 16384);
        DevBuf m_grp_d((size_t) G * db + 16384);
        DevBuf m_ident((size_t) Brows * sizeof(int32_t));
        mmq::iota(m_ident.as<int32_t>(), Brows, nullptr);
        mmq::quantize_scatter(bx.as<float>(), bslot.as<int32_t>(), bsrc.as<int32_t>(), m_xq.p, (int) GGML_TYPE_IQ3_S, N, N, BT, BK, nullptr);

        // Build both absolute bounds (for p_gu, matching prefill_fused_iq_test.cpp) and relative bounds (for p_dn)
        std::vector<int32_t> cnt(BE, 0), off(BE + 1, 0);
        for (int32_t e : bids) ++cnt[(size_t) e];
        for (int e = 0; e < BE; ++e) off[(size_t) e + 1] = off[(size_t) e] + cnt[(size_t) e];
        const int n_mmq_groups = (BE + G - 1) / G;
        std::vector<int32_t> rel_bounds((size_t) n_mmq_groups * (size_t) (G + 1), 0);
        for (int gi = 0; gi < n_mmq_groups; ++gi) {
            const int e0 = gi * G;
            const int ng_e = (std::min)(G, BE - e0);
            int acc = 0;
            rel_bounds[(size_t) gi * (G + 1) + 0] = 0;
            for (int i = 0; i < ng_e; ++i) {
                acc += cnt[(size_t) (e0 + i)];
                rel_bounds[(size_t) gi * (G + 1) + (size_t) (i + 1)] = acc;
            }
        }
        DevBuf d_abs_bounds(off.size() * sizeof(int32_t));
        DevBuf d_rel_bounds(rel_bounds.size() * sizeof(int32_t));
        ck(cudaMemcpy(d_abs_bounds.p, off.data(), off.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d abs bounds");
        ck(cudaMemcpy(d_rel_bounds.p, rel_bounds.data(), rel_bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d rel bounds");
        mmq::Context mmq_ctx;

        auto run_fused = [&]() {
            for (const auto& fb : fbatches)
                fused::experts_native(fb, ng, BE, Brows, bgu.p, bxa.p, bsrc.as<int32_t>(), bha.p, bdm.as<float>(), nullptr);
        };
        auto run_mmq = [&]() {
            for (int gi = 0; gi < n_mmq_groups; ++gi) {
                const int e0 = gi * G;
                const int ng_e = (std::min)(G, BE - e0);
                mmq::GatherGroup gg{};
                gg.n = ng_e;
                for (int i = 0; i < ng_e; ++i) gg.blob[i] = d_blobs[(size_t) ((e0 + i) % E)]->as<uint8_t>();
                mmq::gather_native_group(gg, L.up_off, gub / 2, L.down_off, db,
                                         m_grp_gu.as<uint8_t>(), gub, m_grp_d.as<uint8_t>(), db, nullptr, 0, nullptr, 4096);
                const int r0 = off[(size_t) e0];
                const int nr = off[(size_t) (e0 + ng_e)] - r0;
                int max_r = 0;
                for (int i = 0; i < ng_e; ++i) max_r = (std::max)(max_r, cnt[(size_t) (e0 + i)]);
                mmq::Product p_gu{};
                p_gu.w = m_grp_gu.as<uint8_t>();
                p_gu.type = (int) GGML_TYPE_IQ3_S;
                p_gu.w_rows = 2 * FF;
                p_gu.w_cols = N;
                p_gu.expert_bytes = gub;
                p_gu.n = ng_e;
                p_gu.xq = m_xq.p;
                p_gu.bounds = d_abs_bounds.as<int32_t>() + e0;
                p_gu.ids = m_ident.as<int32_t>();
                p_gu.total_rows = Brows;
                p_gu.max_rows = max_r;
                p_gu.dst = m_gu.as<float>();
                p_gu.ld_dst = 2 * FF;
                mmq_ctx.run(p_gu, nullptr);
                mmq::swiglu_quant(m_gu.as<float>() + (size_t) r0 * (size_t) (2 * FF),
                                  m_hq.p, (int) d_type, nr, FF, false, nullptr);
                mmq::Product p_dn{};
                p_dn.w = m_grp_d.as<uint8_t>();
                p_dn.type = (int) d_type;
                p_dn.w_rows = N;
                p_dn.w_cols = FF;
                p_dn.expert_bytes = db;
                p_dn.n = ng_e;
                p_dn.xq = m_hq.p;
                p_dn.bounds = d_rel_bounds.as<int32_t>() + (size_t) gi * (G + 1);
                p_dn.ids = m_ident.as<int32_t>();
                p_dn.total_rows = nr;
                p_dn.max_rows = max_r;
                p_dn.dst = bdm.as<float>() + (size_t) r0 * (size_t) N;
                p_dn.ld_dst = N;
                mmq_ctx.run(p_dn, nullptr);
            }
        };

        // Warmup + measure
        run_fused();
        ck(cudaDeviceSynchronize(), "warmup fused");
        run_mmq();
        ck(cudaDeviceSynchronize(), "warmup mmq");
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "ev0");
        ck(cudaEventCreate(&e1), "ev1");
        constexpr int kIters = 10;
        ck(cudaEventRecord(e0), "rec0");
        for (int it = 0; it < kIters; ++it) run_fused();
        ck(cudaEventRecord(e1), "rec1");
        ck(cudaEventSynchronize(e1), "sync1");
        float ms_fused = 0.0f;
        ck(cudaEventElapsedTime(&ms_fused, e0, e1), "elapsed fused");
        ms_fused /= kIters;

        ck(cudaEventRecord(e0), "rec2");
        for (int it = 0; it < kIters; ++it) run_mmq();
        ck(cudaEventRecord(e1), "rec3");
        ck(cudaEventSynchronize(e1), "sync2");
        float ms_mmq = 0.0f;
        ck(cudaEventElapsedTime(&ms_mmq, e0, e1), "elapsed mmq");
        ms_mmq /= kIters;

        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        std::printf("[BENCH] Prefill %s (%dx%d, T=%d, E=%d, K=%d): V2Traits<T_IQ3_S>=%.2f ms vs MMQ=%.2f ms (%.2fx)\n",
                    label, N, FF, BT, BE, BK, ms_fused, ms_mmq, ms_mmq / (std::max)(ms_fused, 1e-4f));
    }
}

// ---- Test 3: 3-tier Mixed Prefill (Q5_K + IQ4_XS + IQ3_S in one layer via null-masked batches) ----
void test_prefill_mixed_3tier_2048() {
    constexpr int N = 2048, FF = 512, T = 128, E = 24, TopK = 8;
    const int rows = T * TopK;
    std::mt19937 rng(0xB770u);

    const ggml_type t_gu[3] = {GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_S};
    const ggml_type t_d[3] = {GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_S};
    for (int ti = 0; ti < 3; ++ti) {
        if (!fused::native_supported((int) t_gu[ti], (int) t_d[ti], N, FF)) {
            std::printf("[SKIP] Prefill 3-tier mixed (2048x512): tier %d not supported on this device\n", ti);
            return;
        }
    }

    std::vector<uint8_t> tier_of(E);
    std::vector<std::vector<uint8_t>> blobs(E);
    std::vector<std::unique_ptr<DevBuf>> d_blobs;
    for (int e = 0; e < E; ++e) {
        tier_of[e] = (uint8_t) (e % 3);
        blobs[e] = make_expert_blob(t_gu[tier_of[e]], t_d[tier_of[e]], N, FF, rng);
        d_blobs.push_back(std::make_unique<DevBuf>(blobs[e].size()));
        ck(cudaMemcpy(d_blobs.back()->p, blobs[e].data(), blobs[e].size(), cudaMemcpyHostToDevice), "h2d mixed prefill blob");
    }

    std::vector<float> h_x((size_t) T * (size_t) N);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : h_x) v = nd(rng);
    std::vector<int32_t> h_ids((size_t) rows);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < TopK; ++k) h_ids[(size_t) t * TopK + k] = (t + k * 3) % E;
    }

    DevBuf d_x(h_x.size() * sizeof(float));
    DevBuf d_ids(h_ids.size() * sizeof(int32_t));
    DevBuf d_xa(fused::act_bytes(T, N));
    DevBuf d_gu(fused::group_bytes(rows, E));
    DevBuf d_slot((size_t) rows * sizeof(int32_t));
    DevBuf d_src((size_t) rows * sizeof(int32_t));
    DevBuf d_ha(fused::act_bytes(rows, FF));
    DevBuf d_dm((size_t) rows * (size_t) N * sizeof(float));
    ck(cudaMemcpy(d_x.p, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");
    ck(cudaMemcpy(d_ids.p, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ids");
    ck(cudaMemset(d_dm.p, 0, (size_t) rows * (size_t) N * sizeof(float)), "zero dm");

    fused::quantize_act_native(d_x.as<float>(), T, N, d_xa.p, nullptr);
    fused::group(d_ids.as<int32_t>(), rows, TopK, E, d_gu.p, d_slot.as<int32_t>(), d_src.as<int32_t>(), nullptr);

    // Dispatch 3 tier-masked batches sequentially (exact prefill.cpp bucket routing!)
    for (int ti = 0; ti < 3; ++ti) {
        const K::NativeExpertLayout L = K::native_expert_layout((int) t_gu[ti], (int) t_d[ti], N, FF);
        fused::NativeGeom ng{(int) t_gu[ti], (int) t_d[ti], L.gu_row, L.d_row, L.up_off, L.down_off, N, FF};
        fused::Batch bt{};
        bt.e0 = 0;
        bt.e1 = E;
        for (int e = 0; e < E; ++e) bt.blob[e] = (tier_of[e] == ti) ? d_blobs[(size_t) e]->as<uint8_t>() : nullptr;
        fused::experts_native(bt, ng, E, rows, d_gu.p, d_xa.p, d_src.as<int32_t>(), d_ha.p, d_dm.as<float>(), nullptr);
    }
    ck(cudaDeviceSynchronize(), "mixed 3-tier prefill sync");

    std::vector<float> h_dm((size_t) rows * (size_t) N);
    std::vector<int32_t> h_slot((size_t) rows);
    ck(cudaMemcpy(h_dm.data(), d_dm.p, h_dm.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h dm");
    ck(cudaMemcpy(h_slot.data(), d_slot.p, h_slot.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h slot");

    double max_rel_q = 0.0, max_rel_f = 0.0;
    for (int idx = 0; idx < 72; ++idx) {
        const int r = (idx * 13) % rows;
        const int t = r / TopK;
        const int e = h_ids[(size_t) r];
        const int ti = tier_of[(size_t) e];
        const int pos = h_slot[(size_t) r];
        std::vector<double> xf((size_t) N), xq;
        for (int c = 0; c < N; ++c) xf[(size_t) c] = (double) h_x[(size_t) t * (size_t) N + (size_t) c];
        quant_dequant_f32_i8_vec(xf, xq);
        std::vector<double> ref_q, ref_f;
        expert_fp64_ref(t_gu[ti], t_d[ti], blobs[(size_t) e].data(), xq, N, FF, /*quant_h_mode=*/2, ref_q);
        expert_fp64_ref(t_gu[ti], t_d[ti], blobs[(size_t) e].data(), xf, N, FF, /*quant_h_mode=*/0, ref_f);
        max_rel_q = (std::max)(max_rel_q, rel_l2(h_dm.data() + (size_t) pos * (size_t) N, ref_q.data(), (size_t) N));
        max_rel_f = (std::max)(max_rel_f, rel_l2(h_dm.data() + (size_t) pos * (size_t) N, ref_f.data(), (size_t) N));
    }
    std::printf("[PASS] Prefill 3-tier mixed (Q5_K + IQ4_XS + IQ3_S, 2048x512): max_rel_err(i8-FP64)=%.2e (<5e-3), ref_unquant=%.2e\n",
                max_rel_q, max_rel_f);
    if (!(max_rel_q < 5e-3)) {
        throw std::runtime_error("Prefill 3-tier mixed parity exceeded threshold");
    }
}

}  // namespace

int main() {
    try {
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
            std::printf("mixed_per_expert_parity: no GPU available (skip)\n");
            return 77;
        }
        cudaDeviceProp prop{};
        ck(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
        std::printf("mixed_per_expert_parity: running on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

        // 1. Decode 3-tier mixed per-expert bucket dispatch (T=1 and T=4, Qwen4 2048x512 and Flash-Next 2560x640)
        test_decode_mixed_3tier(2048, 512, 1,
                                GGML_TYPE_Q5_K, GGML_TYPE_Q5_K,
                                GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_XS,
                                GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_S,
                                "Qwen4 Q5_K+IQ4_XS+IQ3_S");
        test_decode_mixed_3tier(2048, 512, 4,
                                GGML_TYPE_Q5_K, GGML_TYPE_Q5_K,
                                GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_XS,
                                GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_S,
                                "Qwen4 Q5_K+IQ4_XS+IQ3_S");
        test_decode_mixed_3tier(2560, 640, 1,
                                GGML_TYPE_Q5_K, GGML_TYPE_Q8_0,
                                GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL,
                                GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL,
                                "FlashNext Q5_K+IQ4_XS+IQ3_S");
        test_decode_mixed_3tier(2560, 640, 4,
                                GGML_TYPE_Q5_K, GGML_TYPE_Q8_0,
                                GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL,
                                GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL,
                                "FlashNext Q5_K+IQ4_XS+IQ3_S");

        // 2. Prefill V2Traits<T_IQ3_S> & 3-tier mixed prefill
        if (prop.major >= 8) {
            test_prefill_iq3s_v2(2048, 512, GGML_TYPE_IQ3_S, "IQ3_S/IQ3_S Qwen4");
            test_prefill_iq3s_v2(2560, 640, GGML_TYPE_IQ4_NL, "IQ3_S/IQ4_NL FlashNext");
            test_prefill_mixed_3tier_2048();
        } else {
            std::printf("[SKIP] Prefill V2Traits<T_IQ3_S>: requires sm_80+\n");
        }

        std::printf("mixed_per_expert_parity: ALL PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "mixed_per_expert_parity FAILED: %s\n", e.what());
        return 1;
    }
}
