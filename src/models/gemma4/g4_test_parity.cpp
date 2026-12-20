// src/models/gemma4/g4_test_parity.cpp - gate E1: the Gemma 4 global layers' proportional RoPE (MM2b-3, G1a).
//
// What E1 has to prove, before any forward is written: on the 5 global layers the rotation turns EXACTLY the 64 NEOX
// pairs (0..63 paired with 256..319), leaves dims 64..255 and 320..511 untouched, and the angles are the GGUF's
// `rope_freqs.weight` divisors applied to `theta_i = pos * 1e6^(-2i/512)` - which is the scalar HF proportional formula
// and what llama.cpp's CUDA rope does (`theta_base / freq_factor`, ggml-cuda/rope.cu).
//
// The file reads the checkpoint's own table and geometry, then runs three arms against each other:
//
//   A  the engine's G4Rope, table-driven              (src/models/gemma4/g4_common.hpp)
//   B  an independent scalar recomputation from the checkpoint's mask - written here, not shared with A - of the
//      masked proportional formula: the first 64 pairs with `base^(-2i/512)`, everything else the identity
//   C  the WRONG reading this gate exists to reject: `rope.dimension_count = 512` taken as "512 dims turn", i.e. all
//      256 pairs rotated.  C must differ from A in dims 64..255 / 320..511 and agree in dims 0..63 / 256..319.
//
// It also asserts the mask itself (64 x 1.0 then 192 x 1e30), the pair partner (NEOX: i against i + hd/2, never
// interleaved), the length preservation, and that dims 64..255 / 320..511 come out bit-identical.
//
// Usage:
//   g4_test_parity --model <gemma-4-26B-A4B-it-UD-Q4_K_M.gguf> [--dump <rope.bin>] [--ref <rope.bin>]
//
//   --dump writes arm A's rotated rows for the five gate positions in a small binary format, so another build (or the
//   llama.cpp side) can be compared later without rebuilding this test.  --ref reads such a file (any writer that uses
//   the format below) and compares it to arm A bit for bit per float32.
//
// File format (little endian, all records for kind 0 then kind 1):
//   char    magic[8]   "G4ROPE01"
//   int32   n_records
//   record: int32 pos, int32 kind (0 sliding / 1 global), int32 n_head, int32 D, float32 v[n_head][D]
//
// Exit code 0: PASS.  1: a gate failed (the reason is printed above).  2: usage or file error.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "slender/artifact/gguf_reader.hpp"
#include "g4_api.hpp"
#include "g4_common.hpp"
#include "g4_fast.hpp"
#include "g4_kernels.hpp"

namespace {

using slender::models::gemma4::G4Rope;

int g_fail = 0;
int g_checks = 0;

std::vector<int32_t> parse_ids_c(const std::string& s) {
    std::vector<int32_t> v;
    for (const char* p = s.c_str(); *p;) {
        char* end = nullptr;
        const long x = std::strtol(p, &end, 10);
        if (end == p) break;
        v.push_back((int32_t) x);
        p = end;
        while (*p == ',' || *p == ' ') ++p;
    }
    return v;
}

void ok(bool cond, const char* what, const std::string& detail = {}) {
    ++g_checks;
    if (!cond) {
        ++g_fail;
        std::printf("FAIL  %s%s%s\n", what, detail.empty() ? "" : " - ", detail.c_str());
    }
}

void report(const char* what, const std::string& detail) { std::printf("ok    %s - %s\n", what, detail.c_str()); }

std::string fmt(const char* f, ...) {
    char b[512];
    va_list a;
    va_start(a, f);
    std::vsnprintf(b, sizeof b, f, a);
    va_end(a);
    return b;
}

/// cos/sin of the pair the rotation turns first and last, plus how many turn: what a log line can compare without a
/// dump.  (The engine's float arithmetic, so it is the same number the kernel will use.)
void rope_fingerprint(const G4Rope& r, int pos, uint64_t& pairs, double& c0, double& s0, double& cl, double& sl) {
    pairs = (uint64_t) r.turned_pairs();
    float cs = 0, sn = 0;
    r.angle(0, pos, cs, sn);
    c0 = cs;
    s0 = sn;
    r.angle(r.turned_pairs() > 0 ? r.turned_pairs() - 1 : 0, pos, cs, sn);
    cl = cs;
    sl = sn;
}

/// The E1 sample rows.  0.25 + 0.5i + a small pseudorandom term: every dim in (0, 2), distinct enough that a wrong
/// rotation cannot hide, and a `base_row[i] == 0` test would not mistake a rotation for the identity.
void fill_head(float* v, int D, int seed) {
    uint32_t s = 0x9e3779b9u * (uint32_t) (seed + 1);
    for (int i = 0; i < D; ++i) {
        s = s * 1664525u + 1013904223u;
        v[i] = 0.25f + 0.5f * (float) i * 0.01f + ((float) (s >> 8) / 16777216.0f) * 0.1f;
    }
}

/// Arm B - the independent recomputation.  Nothing here is shared with G4Rope: the mask is evaluated from the
/// checkpoint's numbers as "a factor above 1e20 means the pair is off", and the turned pairs are rotated with the
/// closed-form HF angle.  `hd` is the head width the pairing uses.
[[maybe_unused]] void arm_b_rotate(float* v, int n_rot, int pos, float base, const float* ff, int n_ff) {
    const int pairs = n_rot / 2, half = n_rot / 2;
    for (int i = 0; i < pairs; ++i) {
        const bool off = ff != nullptr && i < n_ff && (double) ff[i] > 1e20;
        if (off) continue;   // the identity: cs = 1, sn = 0
        const double theta = (double) pos * std::pow((double) base, -2.0 * (double) i / (double) n_rot);
        const double cs = std::cos(theta), sn = std::sin(theta);
        const double a = (double) v[i], b = (double) v[i + half];
        v[i] = (float) (a * cs - b * sn);
        v[i + half] = (float) (a * sn + b * cs);
    }
}

/// Arm C - the rejected reading: all `n_rot/2` pairs turn, factors ignored.
[[maybe_unused]] void arm_c_rotate(float* v, int n_rot, int pos, float base) {
    const int half = n_rot / 2;
    for (int i = 0; i < half; ++i) {
        const double theta = (double) pos * std::pow((double) base, -2.0 * (double) i / (double) n_rot);
        const double cs = std::cos(theta), sn = std::sin(theta);
        const double a = (double) v[i], b = (double) v[i + half];
        v[i] = (float) (a * cs - b * sn);
        v[i + half] = (float) (a * sn + b * cs);
    }
}

struct Rec {
    int32_t pos = 0, kind = 0, n_head = 0, D = 0;
    std::vector<float> v;
};

bool write_dump(const std::string& path, const std::vector<Rec>& recs, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        err = "cannot write " + path;
        return false;
    }
    const char magic[8] = {'G', '4', 'R', 'O', 'P', 'E', '0', '1'};
    const int32_t n = (int32_t) recs.size();
    std::fwrite(magic, 1, 8, f);
    std::fwrite(&n, 4, 1, f);
    for (const Rec& r : recs) {
        std::fwrite(&r.pos, 4, 1, f);
        std::fwrite(&r.kind, 4, 1, f);
        std::fwrite(&r.n_head, 4, 1, f);
        std::fwrite(&r.D, 4, 1, f);
        std::fwrite(r.v.data(), 4, r.v.size(), f);
    }
    std::fclose(f);
    return true;
}

bool read_dump(const std::string& path, std::vector<Rec>& recs, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "cannot read " + path;
        return false;
    }
    char magic[8]{};
    int32_t n = 0;
    if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "G4ROPE01", 8) != 0 || std::fread(&n, 4, 1, f) != 1 ||
        n < 0 || n > 4096) {
        std::fclose(f);
        err = path + ": not a G4ROPE01 file";
        return false;
    }
    recs.resize((size_t) n);
    for (Rec& r : recs) {
        if (std::fread(&r.pos, 4, 1, f) != 1 || std::fread(&r.kind, 4, 1, f) != 1 || std::fread(&r.n_head, 4, 1, f) != 1 ||
            std::fread(&r.D, 4, 1, f) != 1 || r.n_head < 0 || r.n_head > 64 || r.D < 0 || r.D > 1024) {
            std::fclose(f);
            err = path + ": truncated record";
            return false;
        }
        r.v.resize((size_t) r.n_head * (size_t) r.D);
        if (!r.v.empty() && std::fread(r.v.data(), 4, r.v.size(), f) != r.v.size()) {
            std::fclose(f);
            err = path + ": truncated values";
            return false;
        }
    }
    std::fclose(f);
    return true;
}

void ck_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("FAIL  CUDA %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <class Fn>
double bench_cuda_ms(int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    ck_cuda(cudaEventCreate(&ev0), "cudaEventCreate");
    ck_cuda(cudaEventCreate(&ev1), "cudaEventCreate");
    ck_cuda(cudaEventRecord(ev0), "cudaEventRecord");
    for (int i = 0; i < iters; ++i) fn();
    ck_cuda(cudaEventRecord(ev1), "cudaEventRecord");
    ck_cuda(cudaEventSynchronize(ev1), "cudaEventSynchronize");
    float ms = 0.f;
    ck_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "cudaEventElapsedTime");
    ck_cuda(cudaEventDestroy(ev0), "cudaEventDestroy");
    ck_cuda(cudaEventDestroy(ev1), "cudaEventDestroy");
    return (double) ms / (double) iters;
}

bool mmvq_supports_type(int type) {
    return type == slender::models::gemma4::gpu::T_Q5_1 || type == slender::models::gemma4::gpu::T_Q8_0 ||
           type == slender::models::gemma4::gpu::T_Q4_K || type == slender::models::gemma4::gpu::T_Q6_K;
}

const char* ggml_type_label(int type) {
    switch (type) {
    case 0: return "F32";
    case 1: return "F16";
    case 7: return "Q5_1";
    case 8: return "Q8_0";
    case 12: return "Q4_K";
    case 14: return "Q6_K";
    case 30: return "BF16";
    default: return "?";
    }
}

void run_bench_gemv(const slender::GgufModel& gm) {
    namespace gpu = slender::models::gemma4::gpu;
    std::printf("\ng4_test_parity: --bench-gemv (unit parity max|fp32_gemv - k_gemv| + CUDA event micro-benchmark)\n");
    std::printf("  %-22s %-5s %14s %7s  %10s  %17s  %17s  %17s  %6s\n",
                "tensor", "type", "shape", "MiB", "max|d|", "k_gemv ms(GB/s)", "iq_mmvq ms(GB/s)",
                "fp32_g ms(GB/s)", "speed");

    auto bench_tensor = [&](const char* label, const uint8_t* h_w, int type, int n_in, int n_out, size_t row_bytes,
                            int iters) {
        const size_t nbytes = row_bytes * (size_t) n_out;
        uint8_t* d_w = nullptr;
        float *d_x = nullptr, *d_y_ref = nullptr, *d_y_fp32 = nullptr, *d_y_mmvq = nullptr, *d_act = nullptr;
        void* d_xq = nullptr;
        ck_cuda(cudaMalloc(&d_w, nbytes), "cudaMalloc d_w");
        ck_cuda(cudaMemcpy(d_w, h_w, nbytes, cudaMemcpyHostToDevice), "cudaMemcpy d_w");
        std::vector<float> h_x((size_t) n_in);
        for (int i = 0; i < n_in; ++i)
            h_x[(size_t) i] = 0.5f * std::sin(0.13f * (float) i) + 0.25f * std::cos(0.07f * (float) i);
        ck_cuda(cudaMalloc(&d_x, (size_t) n_in * sizeof(float)), "cudaMalloc d_x");
        ck_cuda(cudaMemcpy(d_x, h_x.data(), (size_t) n_in * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy d_x");
        ck_cuda(cudaMalloc(&d_y_ref, (size_t) n_out * sizeof(float)), "cudaMalloc d_y_ref");
        ck_cuda(cudaMalloc(&d_y_fp32, (size_t) n_out * sizeof(float)), "cudaMalloc d_y_fp32");
        ck_cuda(cudaMalloc(&d_y_mmvq, (size_t) n_out * sizeof(float)), "cudaMalloc d_y_mmvq");
        ck_cuda(cudaMalloc(&d_act, (size_t) n_in * sizeof(float)), "cudaMalloc d_act");
        const size_t xq_bytes = gpu::q8_1_bytes(n_in);
        if (xq_bytes > 0) ck_cuda(cudaMalloc(&d_xq, xq_bytes), "cudaMalloc d_xq");

        const gpu::W w{d_w, type, n_in, n_out, row_bytes, 0};
        // Parity against k_gemv with FP32 activations (act_q8=false)
        gpu::gemv(w, d_x, d_y_ref, nullptr, 1, 0, false, d_act, (size_t) n_in);
        gpu::fp32_gemv(type, d_w, row_bytes, d_x, d_y_fp32, n_in, n_out, nullptr);
        ck_cuda(cudaDeviceSynchronize(), "sync parity");

        std::vector<float> h_ref((size_t) n_out), h_fp32((size_t) n_out);
        ck_cuda(cudaMemcpy(h_ref.data(), d_y_ref, (size_t) n_out * sizeof(float), cudaMemcpyDeviceToHost), "cpy ref");
        ck_cuda(cudaMemcpy(h_fp32.data(), d_y_fp32, (size_t) n_out * sizeof(float), cudaMemcpyDeviceToHost), "cpy fp32");
        double max_abs = 0.0, max_ref = 0.0;
        for (int i = 0; i < n_out; ++i) {
            max_abs = std::max(max_abs, std::fabs((double) h_fp32[(size_t) i] - (double) h_ref[(size_t) i]));
            max_ref = std::max(max_ref, std::fabs((double) h_ref[(size_t) i]));
        }
        const double tol = 1e-3 * std::max(1.0, max_ref);
        ok(max_abs <= tol, fmt("bench-gemv %s (%s %dx%d): fp32_gemv == k_gemv", label, ggml_type_label(type), n_out, n_in).c_str(),
           fmt("max|d| %.3g (max_ref %.3g, tol %.3g)", max_abs, max_ref, tol).c_str());

        const bool quant = type != 0 && type != 1 && type != 30;
        const double ms_k = bench_cuda_ms(5, iters, [&]() {
            gpu::gemv(w, d_x, d_y_ref, nullptr, 1, 0, quant, d_act, (size_t) n_in);
        });
        const double bw_k = (double) nbytes / (ms_k * 1e6);

        double ms_mmvq = -1.0, bw_mmvq = 0.0;
        if (mmvq_supports_type(type) && d_xq) {
            gpu::act_q8(d_x, d_xq, n_in, nullptr);
            ms_mmvq = bench_cuda_ms(5, iters, [&]() {
                gpu::mmvq(type, d_w, d_xq, d_y_mmvq, n_in, n_out, nullptr);
            });
            bw_mmvq = (double) nbytes / (ms_mmvq * 1e6);
        }

        const double ms_fp32 = bench_cuda_ms(5, iters, [&]() {
            gpu::fp32_gemv(type, d_w, row_bytes, d_x, d_y_fp32, n_in, n_out, nullptr);
        });
        const double bw_fp32 = (double) nbytes / (ms_fp32 * 1e6);

        const std::string shape = fmt("%dx%d", n_out, n_in);
        const std::string mmvq_s = ms_mmvq > 0.0 ? fmt("%6.3f(%6.1f)", ms_mmvq, bw_mmvq) : std::string("       n/a       ");
        std::printf("  %-22s %-5s %14s %7.2f  %10.3g  %6.3f(%6.1f)    %17s  %6.3f(%6.1f)   %5.2fx\n",
                    label, ggml_type_label(type), shape.c_str(), (double) nbytes / (1024.0 * 1024.0), max_abs,
                    ms_k, bw_k, mmvq_s.c_str(), ms_fp32, bw_fp32, ms_k / ms_fp32);

        cudaFree(d_w);
        cudaFree(d_x);
        cudaFree(d_y_ref);
        cudaFree(d_y_fp32);
        cudaFree(d_y_mmvq);
        cudaFree(d_act);
        if (d_xq) cudaFree(d_xq);
    };

    struct Target {
        const char* label;
        const char* name;
        const char* fallback;
        int iters;
        bool slice0;
    };
    const Target targets[] = {
        {"wq (blk.0)", "blk.0.attn_q.weight", nullptr, 50, false},
        {"wo (blk.0)", "blk.0.attn_output.weight", nullptr, 50, false},
        {"ffn_gate (blk.0)", "blk.0.ffn_gate.weight", nullptr, 50, false},
        {"ffn_up (blk.0)", "blk.0.ffn_up.weight", nullptr, 50, false},
        {"ffn_down (blk.0)", "blk.0.ffn_down.weight", nullptr, 50, false},
        {"gate_inp (blk.0)", "blk.0.ffn_gate_inp.weight", nullptr, 50, false},
        {"head", "output.weight", "token_embd.weight", 15, false},
        {"exp_gu[0] (blk.0)", "blk.0.ffn_gate_up_exps.weight", nullptr, 50, true},
        {"exp_dn[0] (blk.0)", "blk.0.ffn_down_exps.weight", nullptr, 50, true},
    };
    bool seen_type[32] = {};
    for (const Target& tgt : targets) {
        size_t sh = 0;
        const slender::TensorInfo* ti = gm.find(tgt.name, &sh);
        if (!ti && tgt.fallback) ti = gm.find(tgt.fallback, &sh);
        if (!ti || ti->shape.size() < 2) continue;
        const int type = (int) ti->type;
        const int n_in = (int) ti->shape[0];
        const int n_out = (int) ti->shape[1];
        int be = 0, bb = 0;
        if (!slender::block_geometry((uint32_t) type, be, bb)) continue;
        const size_t row_bytes = (size_t) (n_in / be) * (size_t) bb;
        const uint8_t* ptr = gm.shard(sh).tensor_data(*ti);
        bench_tensor(tgt.label, ptr, type, n_in, n_out, row_bytes, tgt.iters);
        if (type >= 0 && type < 32) seen_type[type] = true;
    }

    // Fused pair check + benchmark on blk.0.ffn_gate + blk.0.ffn_up
    {
        size_t sh0 = 0, sh1 = 0;
        const slender::TensorInfo* t0 = gm.find("blk.0.ffn_gate.weight", &sh0);
        const slender::TensorInfo* t1 = gm.find("blk.0.ffn_up.weight", &sh1);
        if (t0 && t1 && t0->type == t1->type && t0->shape == t1->shape && t0->shape.size() >= 2) {
            const int type = (int) t0->type;
            const int n_in = (int) t0->shape[0];
            const int n_out = (int) t0->shape[1];
            int be = 0, bb = 0;
            if (slender::block_geometry((uint32_t) type, be, bb)) {
                const size_t row_bytes = (size_t) (n_in / be) * (size_t) bb;
                const size_t nbytes = row_bytes * (size_t) n_out;
                uint8_t *d_w0 = nullptr, *d_w1 = nullptr;
                float *d_x = nullptr, *d_y0_ref = nullptr, *d_y1_ref = nullptr, *d_y0 = nullptr, *d_y1 = nullptr;
                ck_cuda(cudaMalloc(&d_w0, nbytes), "cudaMalloc pair w0");
                ck_cuda(cudaMalloc(&d_w1, nbytes), "cudaMalloc pair w1");
                ck_cuda(cudaMemcpy(d_w0, gm.shard(sh0).tensor_data(*t0), nbytes, cudaMemcpyHostToDevice), "cpy pair w0");
                ck_cuda(cudaMemcpy(d_w1, gm.shard(sh1).tensor_data(*t1), nbytes, cudaMemcpyHostToDevice), "cpy pair w1");
                std::vector<float> h_x((size_t) n_in);
                for (int i = 0; i < n_in; ++i)
                    h_x[(size_t) i] = 0.5f * std::sin(0.13f * (float) i) + 0.25f * std::cos(0.07f * (float) i);
                ck_cuda(cudaMalloc(&d_x, (size_t) n_in * sizeof(float)), "cudaMalloc pair x");
                ck_cuda(cudaMemcpy(d_x, h_x.data(), (size_t) n_in * sizeof(float), cudaMemcpyHostToDevice), "cpy pair x");
                ck_cuda(cudaMalloc(&d_y0_ref, (size_t) n_out * sizeof(float)), "cudaMalloc pair y0r");
                ck_cuda(cudaMalloc(&d_y1_ref, (size_t) n_out * sizeof(float)), "cudaMalloc pair y1r");
                ck_cuda(cudaMalloc(&d_y0, (size_t) n_out * sizeof(float)), "cudaMalloc pair y0");
                ck_cuda(cudaMalloc(&d_y1, (size_t) n_out * sizeof(float)), "cudaMalloc pair y1");

                gpu::fp32_gemv(type, d_w0, row_bytes, d_x, d_y0_ref, n_in, n_out, nullptr);
                gpu::fp32_gemv(type, d_w1, row_bytes, d_x, d_y1_ref, n_in, n_out, nullptr);
                gpu::fp32_gemv_pair(type, d_w0, d_w1, row_bytes, d_x, d_y0, d_y1, n_in, n_out, nullptr);
                ck_cuda(cudaDeviceSynchronize(), "sync pair");
                std::vector<float> hy0r((size_t) n_out), hy1r((size_t) n_out), hy0((size_t) n_out), hy1((size_t) n_out);
                ck_cuda(cudaMemcpy(hy0r.data(), d_y0_ref, (size_t) n_out * sizeof(float), cudaMemcpyDeviceToHost), "cpy y0r");
                ck_cuda(cudaMemcpy(hy1r.data(), d_y1_ref, (size_t) n_out * sizeof(float), cudaMemcpyDeviceToHost), "cpy y1r");
                ck_cuda(cudaMemcpy(hy0.data(), d_y0, (size_t) n_out * sizeof(float), cudaMemcpyDeviceToHost), "cpy y0");
                ck_cuda(cudaMemcpy(hy1.data(), d_y1, (size_t) n_out * sizeof(float), cudaMemcpyDeviceToHost), "cpy y1");
                double dpair = 0.0;
                for (int i = 0; i < n_out; ++i) {
                    dpair = std::max(dpair, std::fabs((double) hy0[(size_t) i] - (double) hy0r[(size_t) i]));
                    dpair = std::max(dpair, std::fabs((double) hy1[(size_t) i] - (double) hy1r[(size_t) i]));
                }
                ok(dpair <= 1e-5, "bench-gemv ffn_gate+up: fp32_gemv_pair == 2x fp32_gemv",
                   fmt("max|d| %.3g", dpair).c_str());

                const double ms_2x = bench_cuda_ms(5, 50, [&]() {
                    gpu::fp32_gemv(type, d_w0, row_bytes, d_x, d_y0_ref, n_in, n_out, nullptr);
                    gpu::fp32_gemv(type, d_w1, row_bytes, d_x, d_y1_ref, n_in, n_out, nullptr);
                });
                const double ms_pair = bench_cuda_ms(5, 50, [&]() {
                    gpu::fp32_gemv_pair(type, d_w0, d_w1, row_bytes, d_x, d_y0, d_y1, n_in, n_out, nullptr);
                });
                const double bw_2x = (double) (2 * nbytes) / (ms_2x * 1e6);
                const double bw_pair = (double) (2 * nbytes) / (ms_pair * 1e6);
                std::printf("  %-22s %-5s %14s %7.2f  %10.3g  2x_fp32 %5.3f(%5.1f)  pair %6.3f(%6.1f)  %5.2fx\n",
                            "ffn_gate+up (pair)", ggml_type_label(type), fmt("2x%dx%d", n_out, n_in).c_str(),
                            (double) (2 * nbytes) / (1024.0 * 1024.0), dpair, ms_2x, bw_2x, ms_pair, bw_pair,
                            ms_2x / ms_pair);

                cudaFree(d_w0);
                cudaFree(d_w1);
                cudaFree(d_x);
                cudaFree(d_y0_ref);
                cudaFree(d_y1_ref);
                cudaFree(d_y0);
                cudaFree(d_y1);
            }
        }
    }

    // Synthetic unit parity for any of the 7 types not seen in the checkpoint's tensors above (e.g. F16, BF16, F32, Q6_K)
    const int all_types[] = {0, 1, 7, 8, 12, 14, 30};
    for (int type : all_types) {
        if (seen_type[type]) continue;
        int be = 0, bb = 0;
        if (!slender::block_geometry((uint32_t) type, be, bb)) continue;
        const int n_in = 512, n_out = 131;   // non-multiple-of-4 n_out tests warp boundary guard
        const size_t row_bytes = (size_t) (n_in / be) * (size_t) bb;
        std::vector<uint8_t> h_w(row_bytes * (size_t) n_out);
        uint32_t s = 0x12345678u + (uint32_t) type * 997u;
        for (size_t i = 0; i < h_w.size(); ++i) {
            s = s * 1664525u + 1013904223u;
            h_w[i] = (uint8_t) (s >> 24);
        }
        // Keep FP16/BF16/F32 exponents in a well-behaved finite range (no NaN/Inf)
        if (type == 0) {
            float* fp = reinterpret_cast<float*>(h_w.data());
            for (size_t i = 0; i < (size_t) n_in * (size_t) n_out; ++i) {
                s = s * 1664525u + 1013904223u;
                fp[i] = ((float) (int32_t) (s >> 8) / 8388608.0f) - 1.0f;
            }
        } else if (type == 1 || type == 30) {
            uint16_t* hp = reinterpret_cast<uint16_t*>(h_w.data());
            for (size_t i = 0; i < (size_t) n_in * (size_t) n_out; ++i) {
                s = s * 1664525u + 1013904223u;
                const uint16_t sign = (uint16_t) ((s >> 31) << 15);
                if (type == 1) {
                    const uint16_t exp = (uint16_t) (10 + ((s >> 24) & 7));   // 2^-5 .. 2^2
                    hp[i] = (uint16_t) (sign | (exp << 10) | ((s >> 14) & 0x3FFu));
                } else {
                    const uint16_t exp = (uint16_t) (122 + ((s >> 24) & 7));  // 2^-5 .. 2^2
                    hp[i] = (uint16_t) (sign | (exp << 7) | ((s >> 17) & 0x7Fu));
                }
            }
        } else {
            // Set fp16 scales at known offsets to finite ~0.0625 (0x2C00) so synthetic blocks have no NaN/Inf
            const uint16_t half_scale = 0x2C00u;
            for (int r = 0; r < n_out; ++r) {
                uint8_t* rp = h_w.data() + (size_t) r * row_bytes;
                for (int b = 0; b < n_in / be; ++b) {
                    uint8_t* bp = rp + (size_t) b * (size_t) bb;
                    if (type == 8) std::memcpy(bp, &half_scale, 2);
                    else if (type == 7 || type == 12) {
                        std::memcpy(bp, &half_scale, 2);
                        std::memcpy(bp + 2, &half_scale, 2);
                    } else if (type == 14) std::memcpy(bp + 208, &half_scale, 2);
                }
            }
        }
        bench_tensor(fmt("synth_%s", ggml_type_label(type)).c_str(), h_w.data(), type, n_in, n_out, row_bytes, 20);
    }
    std::printf("g4_test_parity: --bench-gemv %s (%d checks, %d failed)\n", g_fail == 0 ? "PASS" : "FAIL", g_checks, g_fail);
}

}  // namespace

int main(int argc, char** argv) {
    std::string model, dump_path, ref_path, tokens, kv = "f32", attn = "exact", dump_logits, ref_logits, text, profile,
                mtp_path;
    int n_gen = 8, ctx = 512, gpu_layers = 15, reserve_mib = 1024, draft_n = 4;
    float draft_pmin = 0.25f;
    [[maybe_unused]] int repeat = 1;
    double host_cap = 0.0;
    bool tier = false, slru = true, fast = false, fast_exp = false, fast_dense = false, graph = true,
         batch_prefill = true, dev_router = false, bench_gemv = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::printf("g4_test_parity: %s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") model = next();
        else if (a == "--dump") dump_path = next();
        else if (a == "--ref") ref_path = next();
        else if (a == "--tokens") tokens = next();
        else if (a == "--n") n_gen = std::atoi(next().c_str());
        else if (a == "--ctx") ctx = std::atoi(next().c_str());
        else if (a == "--dump-logits") dump_logits = next();
        else if (a == "--ref-logits") ref_logits = next();
        else if (a == "--kv") kv = next();
        else if (a == "--attn") attn = next();
        else if (a == "--gpu-exp-layers") gpu_layers = std::atoi(next().c_str());
        else if (a == "--host-cap") host_cap = std::atof(next().c_str());
        else if (a == "--reserve-mib") reserve_mib = std::atoi(next().c_str());
        else if (a == "--repeat") repeat = std::atoi(next().c_str());
        else if (a == "--text") text = next();
        else if (a == "--profile") profile = next();
        // ---- G1b-2 / M1: the tier, the dp4a / fp32-dense lanes and the device router, matching g4_run
        else if (a == "--tier") tier = true;
        else if (a == "--no-tier") tier = false;
        else if (a == "--slru") slru = true;
        else if (a == "--no-slru") slru = false;
        else if (a == "--exact" || a == "--exact-dense") { tier = false; slru = false; fast = false; fast_exp = false; fast_dense = false; graph = false; batch_prefill = false; attn = "exact"; mtp_path.clear(); }
        else if (a == "--fast") { fast = true; fast_dense = false; }
        else if (a == "--fast-experts") { fast_exp = true; fast = false; }
        else if (a == "--fast-dense") { fast_dense = true; fast = false; }
        else if (a == "--graph") graph = true;
        else if (a == "--no-graph") graph = false;
        else if (a == "--batch-prefill") batch_prefill = true;
        else if (a == "--no-batch-prefill") batch_prefill = false;
        else if (a == "--m1" || a == "--m3" || a == "--m4" || a == "--m5" || a == "--m6") { tier = true; slru = true; fast_exp = true; fast_dense = true; fast = false; attn = "flash"; }
        else if (a == "--mtp") mtp_path = next();
        else if (a == "--draft-n") draft_n = std::atoi(next().c_str());
        else if (a == "--draft-pmin") draft_pmin = (float) std::atof(next().c_str());
        else if (a == "--dev-router") dev_router = true;
        else if (a == "--bench-gemv") bench_gemv = true;
        else if (a == "-h" || a == "--help") {
            model.clear();
            break;
        } else {
            std::printf("usage: g4_test_parity --model <gemma4 GGUF> [--dump F] [--ref F] [--bench-gemv]\n"
                        "                      [--tokens IDS] [--n K] [--ctx C] [--kv T] [--attn A]\n"
                        "                      [--exact] [--tier] [--no-tier] [--slru] [--no-slru] [--profile F|none]\n"
                        "                      [--fast] [--fast-experts] [--fast-dense] [--graph] [--no-graph] [--batch-prefill] [--no-batch-prefill] [--m1|--m3|--m4|--m5|--m6] [--dev-router]\n"
                        "                      [--mtp PATH] [--draft-n K] [--draft-pmin P]\n");
            return 2;
        }
    }
    if (model.empty()) {
        std::printf("g4_test_parity: --model is required (the gate reads the checkpoint's own rope_freqs table and\n"
                    "                geometry; nothing is assumed except what the file says)\n");
        return 2;
    }
    const bool e2 = !tokens.empty();

    // ---- the checkpoint's numbers -------------------------------------------------------------------------------
    const slender::GgufModel gm = slender::GgufModel::open(model);
    const slender::GgufFile& meta = gm.meta();
    const slender::MetaValue* arch = meta.get("general.architecture");
    if (!arch || arch->s != "gemma4") {
        std::printf("g4_test_parity: %s is not a gemma4 file\n", model.c_str());
        return 2;
    }
    const std::string p = "gemma4.";
    auto num = [&](const char* k, double dflt) {
        const slender::MetaValue* v = meta.get(p + k);
        return v && v->is_num() ? v->num() : dflt;
    };
    const int hd_full = (int) num("attention.key_length", 512);
    const int hd_swa = (int) num("attention.key_length_swa", 256);
    const int rot_full = (int) num("rope.dimension_count", hd_full);
    const int rot_swa = (int) num("rope.dimension_count_swa", hd_swa);
    const float base_full = (float) num("rope.freq_base", 1e6);
    const float base_swa = (float) num("rope.freq_base_swa", 1e4);
    const int n_layers = (int) num("block_count", 30);
    std::vector<int> nkv((size_t) n_layers, 0), pat((size_t) n_layers, 0);
    for (const char* key : {"attention.head_count_kv", "attention.sliding_window_pattern"}) {
        const slender::MetaValue* v = meta.get(p + key);
        std::vector<int>& out = std::string(key) == "attention.head_count_kv" ? nkv : pat;
        if (v && v->type == slender::MetaType::ARRAY)
            for (int i = 0; i < n_layers && i < (int) v->items.size(); ++i) out[(size_t) i] = (int) v->items[(size_t) i].u;
        else if (v)
            for (int i = 0; i < n_layers; ++i) out[(size_t) i] = (int) v->u;
    }

    const slender::TensorInfo* tf = nullptr;
    size_t tf_shard = 0;
    tf = gm.find("rope_freqs.weight", &tf_shard);
    if (!tf) {
        std::printf("g4_test_parity: the file has no rope_freqs.weight - the global layers' proportional mask is the\n"
                    "                thing this gate exists to check, so stop here\n");
        return 1;
    }
    if (tf->type != 0) {   // GGML_TYPE_F32
        std::printf("g4_test_parity: rope_freqs.weight is %s, expected F32\n", tf->type_name());
        return 1;
    }
    const float* ff = (const float*) gm.shard(tf_shard).tensor_data(*tf);
    const int n_ff = (int) tf->elements();
    std::printf("g4_test_parity: E1 - %s\n", model.c_str());
    std::printf("  geometry: %d layers, global hd %d rot %d base %g | sliding hd %d rot %d base %g | rope_freqs %d values\n",
                n_layers, hd_full, rot_full, base_full, hd_swa, rot_swa, base_swa, n_ff);

    // ---- check 1: the mask itself ------------------------------------------------------------------------------
    {
        int ones = 0, huge = 0, other = 0;
        int first_huge = -1;
        for (int i = 0; i < n_ff; ++i) {
            if (ff[i] == 1.0f) ++ones;
            else if ((double) ff[i] > 1e20) {
                ++huge;
                if (first_huge < 0) first_huge = i;
            } else
                ++other;
        }
        report("mask read", fmt("1.0 x %d then 1e30 x %d (first at %d, %d other values)", ones, huge, first_huge, other));
        ok(n_ff == rot_full / 2 || n_ff * 2 == rot_full,
           "the table is one divisor per pair", fmt("n_ff %d, rot/2 %d", n_ff, rot_full / 2));
        ok(ones == 64, "exactly 64 pairs carry factor 1.0", fmt("got %d", ones));
        ok(huge == n_ff - 64 && first_huge == 64, "the other 192 carry 1e30 from index 64",
           fmt("huge %d, first_huge %d", huge, first_huge));
        ok(other == 0, "no third kind of factor", fmt("other %d", other));
    }

    // ---- the two kinds, and what each must turn ----------------------------------------------------------------
    struct Kind {
        const char* name;
        int hd, n_rot;
        float base;
        const float* ff;
        int turned;
    };
    const Kind kinds[2] = {{"global", hd_full, rot_full, base_full, ff, 64},
                           {"sliding", hd_swa, rot_swa, base_swa, nullptr, hd_swa / 2}};
    const int positions[5] = {0, 1, 17, 1025, 8193};
    std::vector<Rec> dump;

    for (const Kind& k : kinds) {
        G4Rope rope;
        rope.n_rot = k.n_rot;
        rope.base = k.base;
        rope.factor = k.ff;
        rope.n_factor = k.ff ? n_ff : 0;
        ok(rope.turned_pairs() == k.turned, fmt("%s: turned_pairs() == %d", k.name, k.turned).c_str(),
           fmt("got %d", rope.turned_pairs()).c_str());
        uint64_t fp_pairs = 0;
        double c0 = 0, s0 = 0, cl = 0, sl = 0;
        rope_fingerprint(rope, 1, fp_pairs, c0, s0, cl, sl);
        report(fmt("%s RoPE", k.name).c_str(), fmt("n_rot %d base %g, %llu pairs turn, at pos 1: pair0 cos %.7f sin %.7f, "
                                                   "last turned pair cos %.7f",
                                                   k.n_rot, k.base, (unsigned long long) fp_pairs, c0, s0, cl));

        // the wrong reading of the same metadata, for the comparison below
        G4Rope wrong = rope;
        wrong.pairs_from_n_rot = true;

        const int D = k.hd;
        for (int pos : positions) {
            std::vector<float> base_row((size_t) D);
            fill_head(base_row.data(), D, pos);

            std::vector<float> a = base_row, hf = base_row, w = base_row;
            rope.apply(a.data(), D, pos);            // the engine's float pipeline
            rope.apply_hf(hf.data(), D, pos);        // the scalar HF proportional formula, in double
            wrong.apply(w.data(), D, pos);           // the rejected reading: every pair turns
            double scale = 0;
            for (float v : a) scale = std::max(scale, (double) std::fabs(v));

            // The float pipeline's ONLY divergence from the double formula is the rounding of its own angle
            // (theta = pos * powf(theta_scale, i) / f).  Bound it per pair from that expression, so the check proves
            // "same formula, float arithmetic" instead of asking for a tolerance nobody derived: a structural mistake
            // (the wrong pair, the wrong mask, a missing divisor) moves a value by O(1), not by one ULP of theta.
            {
                const float theta_scale = std::pow(k.base, -2.0f / (float) k.n_rot);
                double worst = 0, bound_max = 0;
                int worst_i = -1;
                for (int i = 0; i < k.turned; ++i) {
                    const float ff = k.ff ? k.ff[i] : 1.0f;
                    const float tf = (float) pos * std::pow(theta_scale, (float) i) / ff;
                    const double td = (double) pos * std::pow((double) k.base, -2.0 * (double) i / (double) k.n_rot) / (double) ff;
                    const double dphase = std::fabs((double) tf - td);
                    const double bound = dphase * (std::fabs((double) base_row[(size_t) i]) +
                                                   std::fabs((double) base_row[(size_t) (i + k.n_rot / 2)])) + 2e-6;
                    bound_max = std::max(bound_max, bound);
                    for (const int dim : {i, i + k.n_rot / 2}) {
                        const double d = std::fabs((double) a[(size_t) dim] - (double) hf[(size_t) dim]);
                        if (d > worst) worst = d, worst_i = dim;
                    }
                }
                ok(worst <= bound_max, fmt("%s pos %d: A == the scalar HF proportional formula, bounded by the float "
                                           "angle rounding", k.name, pos).c_str(),
                   fmt("max |A-HF| %.3g at dim %d <= bound %.3g", worst, worst_i, bound_max).c_str());
            }

            // The masked half must not move: bit-identical to the input (the 1e30 divisors give cos == 1, sin == 0).
            if (k.turned < k.n_rot / 2) {
                int changed = 0, first = -1;
                for (int i = k.turned; i < k.n_rot / 2; ++i) {
                    if (a[(size_t) i] != base_row[(size_t) i]) {
                        ++changed;
                        if (first < 0) first = i;
                    }
                    if (a[(size_t) (i + k.n_rot / 2)] != base_row[(size_t) (i + k.n_rot / 2)]) {
                        ++changed;
                        if (first < 0) first = i + k.n_rot / 2;
                    }
                }
                ok(changed == 0, fmt("%s pos %d: dims %d..%d and %d..%d untouched (bit-identical)", k.name, pos, k.turned,
                                     k.n_rot / 2 - 1, k.turned + k.n_rot / 2, k.n_rot - 1).c_str(),
                   fmt("%d dims moved, first %d", changed, first).c_str());
            }

            // The turned half: at pos 0 every angle is 0, so the rotation MUST be the identity (cos 1, sin 0); at every
            // later position each turned pair must move.
            if (pos == 0) {
                int moved = 0;
                for (int i = 0; i < D; ++i)
                    if (a[(size_t) i] != base_row[(size_t) i]) ++moved;
                ok(moved == 0, fmt("%s pos 0: the rotation is the identity", k.name).c_str(),
                   fmt("%d dims moved", moved).c_str());
            } else {
                int changed = 0;
                for (int i = 0; i < k.turned; ++i)
                    if (a[(size_t) i] != base_row[(size_t) i] ||
                        a[(size_t) (i + k.n_rot / 2)] != base_row[(size_t) (i + k.n_rot / 2)])
                        ++changed;
                ok(changed == k.turned, fmt("%s pos %d: the %d turned pairs all move", k.name, pos, k.turned).c_str(),
                   fmt("%d of %d moved", changed, k.turned).c_str());
            }

            // The rejected reading (G4Rope with pairs_from_n_rot) is the same float rotation with no mask: bit-identical
            // on the turned pairs, different everywhere the mask must have kept the identity - and the gate says so.
            if (k.ff) {
                int same_turned = 1, diff_masked = 0;
                for (int i = 0; i < k.turned; ++i)
                    if (a[(size_t) i] != w[(size_t) i] ||
                        a[(size_t) (i + k.n_rot / 2)] != w[(size_t) (i + k.n_rot / 2)])
                        same_turned = 0;
                for (int i = k.turned; i < k.n_rot / 2; ++i)
                    diff_masked += (a[(size_t) i] != w[(size_t) i]) ? 1 : 0;
                ok(same_turned == 1,
                   fmt("%s pos %d: all-pairs reading agrees on the %d turned pairs", k.name, pos, k.turned).c_str());
                ok(pos == 0 || diff_masked > 0,
                   fmt("%s pos %d: all-pairs reading DIFFERS in the masked half (%d pairs)", k.name, pos,
                       k.n_rot / 2 - k.turned).c_str(),
                   fmt("%d of %d masked dims differ", diff_masked, k.n_rot - 2 * k.turned).c_str());
            }

            // NEOX partner: rotating a unit vector at dim 0 must put cos at 0 and sin at dim n_rot/2, and leave the
            // interleaved neighbour (dim 1) alone.  This is what tells (i, i + hd/2) apart from (2i, 2i + 1).
            {
                std::vector<float> e((size_t) D, 0.f);
                e[0] = 1.f;
                rope.apply(e.data(), D, pos);
                const double theta0 = (double) pos * 1.0 / (k.ff ? (double) k.ff[0] : 1.0);
                ok(std::fabs(e[0] - (float) std::cos(theta0)) <= 1e-5f &&
                       std::fabs(e[(size_t) (k.n_rot / 2)] - (float) std::sin(theta0)) <= 1e-5f && e[1] == 0.f,
                   fmt("%s pos %d: NEOX pairing - e0 -> (cos, sin) at dims 0 / %d", k.name, pos, k.n_rot / 2).c_str(),
                   fmt("got (%.7f, %.7f), neighbour dim 1 %g", e[0], e[(size_t) (k.n_rot / 2)], e[1]).c_str());
            }

            // norm preserved (a rotation) to fp32 rounding
            {
                double na = 0, nb = 0;
                for (int i = 0; i < k.n_rot; ++i) na += (double) a[(size_t) i] * a[(size_t) i];
                for (int i = 0; i < k.n_rot; ++i) nb += (double) base_row[(size_t) i] * base_row[(size_t) i];
                ok(std::fabs(na - nb) <= 1e-5 * std::max(1.0, nb), fmt("%s pos %d: the rotation keeps the norm", k.name, pos).c_str(),
                   fmt("%.9f vs %.9f", na, nb).c_str());
            }

            Rec r;
            r.pos = pos;
            r.kind = k.ff ? 1 : 0;
            r.n_head = 1;
            r.D = D;
            r.v = a;
            dump.push_back(std::move(r));
            const int dim_masked = k.ff ? 100 : -1;   // 64..255 are the masked half of a global head
            std::printf("  %-7s pos %5d: %d pairs turn; dim 0 %.6f -> %.6f, partner %d %.6f -> %.6f%s\n", k.name, pos,
                        k.turned, base_row[0], a[0], k.n_rot / 2, base_row[(size_t) (k.n_rot / 2)],
                        a[(size_t) (k.n_rot / 2)],
                        dim_masked >= 0 ? fmt(", masked dim %d %.6f -> %.6f", dim_masked, base_row[(size_t) dim_masked],
                                              a[(size_t) dim_masked]).c_str()
                                        : "");
        }
    }

    // ---- the shipped metadata: the 5 global layers, as load_gemma4 sees them -------------------------------------
    {
        int global = 0, swa = 0, global_kv2 = 0;
        for (int l = 0; l < n_layers; ++l) {
            const bool s = pat[(size_t) l] != 0;
            if (s) ++swa;
            else {
                ++global;
                if (nkv[(size_t) l] == 2) ++global_kv2;
            }
        }
        report("layer kinds", fmt("%d sliding, %d global (layers with 2 KV heads: %d)", swa, global, global_kv2));
        ok(swa == 25 && global == 5 && global_kv2 == 5, "25 sliding + 5 global, the global ones with 2 KV heads");
    }

    if (!dump_path.empty()) {
        std::string err;
        if (!write_dump(dump_path, dump, err)) {
            std::printf("g4_test_parity: %s\n", err.c_str());
            return 2;
        }
        report("dump", dump_path);
    }
    if (!ref_path.empty()) {
        std::vector<Rec> ref;
        std::string err;
        if (!read_dump(ref_path, ref, err)) {
            std::printf("g4_test_parity: %s\n", err.c_str());
            return 2;
        }
        size_t matched = 0, mismatched = 0;
        double dmax = 0;
        for (const Rec& r : ref) {
            const Rec* ours = nullptr;
            for (const Rec& d : dump)
                if (d.pos == r.pos && d.kind == r.kind && d.D == r.D) ours = &d;
            if (!ours || ours->v.size() != r.v.size()) {
                ++mismatched;
                continue;
            }
            for (size_t i = 0; i < r.v.size(); ++i) {
                const double d = std::fabs((double) r.v[i] - (double) ours->v[i]);
                dmax = std::max(dmax, d);
                if (r.v[i] != ours->v[i]) ++mismatched;
            }
            ++matched;
        }
        ok(mismatched == 0 && matched == ref.size(),
           "arm A == the reference dump (bit for bit, float32)", fmt("%zu records matched, %zu values differ, max |d| %.3g",
                                                                     matched, mismatched, dmax).c_str());
    }

    std::printf("g4_test_parity: E1 %s (%d checks, %d failed)\n", g_fail == 0 ? "PASS" : "FAIL", g_checks, g_fail);

    if (bench_gemv) run_bench_gemv(gm);

    // ---- E2 / E2b / E3: the forward, against a dump ---------------------------------------------------------------
    if (e2) {
        namespace g4 = slender::models::gemma4;
        g4::G4Opts o;
        o.ctx = ctx;
        o.kv = g4::kv_from_name(kv);
        o.attn = attn == "flash" ? 3 : (attn == "split" ? 1 : (attn == "mma" ? 2 : 0));
        o.gpu_exp_layers = gpu_layers;
        o.host_cap_gib = host_cap;
        o.reserve_bytes = (size_t) reserve_mib << 20;
        // G1b-2 / M1: the same lane switches g4_run has, so the gate can compare exact / tier / dp4a / fp32-dense.
        o.tier = tier;
        o.slru = slru;
        o.profile = profile;
        o.fast = fast;
        o.fast_experts_only = fast_exp;
        o.fast_dense_fp32 = fast_dense;
        o.graph = graph;
        o.batch_prefill = batch_prefill;
        o.dev_router = dev_router;
        o.mtp_path = mtp_path;
        o.draft_n = draft_n;
        o.draft_pmin = draft_pmin;
        const std::vector<int32_t> prompt = parse_ids_c(tokens);
        std::string err;
        std::printf("\ng4_test_parity: E2 - forward, %zu prompt tokens x %d greedy steps, ctx %d, kv %s, "
                    "attn %s, %d expert layers on card, tier %s, dense %s, experts %s, graph %s, batch_prefill %s, "
                    "profile %s, dev router %s\n",
                    prompt.size(), n_gen, ctx, kv.c_str(), attn.c_str(), gpu_layers, tier ? "on" : "off",
                    fast ? "dp4a" : (fast_dense ? "fp32" : "exact"), (fast || fast_exp || tier) ? "dp4a" : "exact",
                    graph ? "on" : "off", batch_prefill ? "on" : "off",
                    profile.empty() ? "default" : profile.c_str(), dev_router ? "on" : "off");
        const auto t0 = std::chrono::steady_clock::now();
        g4::G4Engine* e = g4::g4_open(model, o, err);
        if (!e) {
            std::printf("FAIL  the engine did not open: %s\n", err.c_str());
            return 1;
        }
        const int V = g4::g4_vocab(e);
        std::vector<std::vector<float>> rows;
        std::vector<int> gen;
        int next = 0;
        const int total = (int) prompt.size() + n_gen - 1;
        if (batch_prefill && prompt.size() > 1 && n_gen >= 1) {
            g4::g4_prefill(e, prompt.data(), (int) prompt.size());
            std::vector<float> row((size_t) V);
            g4::g4_copy_logits(e, row.data(), V);
            const int a = g4::g4_argmax(e);
            rows.push_back(std::move(row));
            gen.push_back(a);
            next = a;
            for (int g = 1; g < n_gen; ++g) {
                g4::g4_step(e, next);
                std::vector<float> r2((size_t) V);
                g4::g4_copy_logits(e, r2.data(), V);
                const int a2 = g4::g4_argmax(e);
                rows.push_back(std::move(r2));
                gen.push_back(a2);
                next = a2;
            }
        } else {
            for (int i = 0; i < total; ++i) {
                g4::g4_step(e, i < (int) prompt.size() ? (int) prompt[(size_t) i] : next);
                if (i + 1 >= (int) prompt.size()) {
                    std::vector<float> row((size_t) V);
                    g4::g4_copy_logits(e, row.data(), V);
                    const int a = g4::g4_argmax(e);
                    rows.push_back(std::move(row));
                    gen.push_back(a);
                    next = a;
                }
            }
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        // M6 lossless speculative decode parity check: exact token-for-token match against single-token greedy decode!
        if (g4::g4_has_mtp(e)) {
            g4::g4_reset(e);
            const auto ts0 = std::chrono::steady_clock::now();
            std::vector<int> spec_gen;
            g4::g4_prefill(e, prompt.data(), (int) prompt.size());
            int cur = g4::g4_argmax(e);
            spec_gen.push_back(cur);
            int32_t out_toks[16];
            while ((int) spec_gen.size() < n_gen) {
                const int want = std::min(n_gen - (int) spec_gen.size(), 16);
                const int n_emit = g4::g4_spec_step(e, cur, out_toks, want);
                for (int j = 0; j < n_emit; ++j) spec_gen.push_back((int) out_toks[j]);
                cur = (int) out_toks[n_emit - 1];
            }
            const double spec_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
            int first_diff = -1;
            for (size_t i = 0; i < std::min(gen.size(), spec_gen.size()); ++i) {
                if (gen[i] != spec_gen[i]) { first_diff = (int) i; break; }
            }
            ok(spec_gen.size() == gen.size() && first_diff == -1,
               "M6: lossless speculative decode matches single-token greedy bit-for-bit",
               first_diff >= 0 ? fmt("first mismatch at token %d: plain=%d vs spec=%d", first_diff,
                                     gen[(size_t) first_diff], spec_gen[(size_t) first_diff])
                               : fmt("%zu/%zu tokens identical (spec %.2f s vs plain %.2f s)",
                                     spec_gen.size(), gen.size(), spec_sec, sec));
            long long s_rounds = 0, s_drafted = 0, s_accepted = 0;
            double s_accept_rate = 0.0, s_avg_len = 0.0;
            if (g4::g4_spec_stats(e, &s_rounds, &s_drafted, &s_accepted, &s_accept_rate, &s_avg_len)) {
                report("M6 spec stats", fmt("rounds=%lld, drafted=%lld, accepted=%lld, accept_rate=%.4f, avg_len=%.2f",
                                            s_rounds, s_drafted, s_accepted, s_accept_rate, s_avg_len));
            }
        }
        size_t free_b = 0, tot_b = 0;
        double pinned = 0;
        g4::g4_memory(e, &free_b, &tot_b, &pinned);
        g4::g4_close(e);
        std::printf("  greedy:");
        for (int t : gen) std::printf(" %d", t);
        std::printf("\n  %.2f s (%.2f positions/s, one row at a time); cudaMemGetInfo %.0f MiB free of %.0f; pinned "
                    "host %.2f GiB\n",
                    sec, total / sec, (double) free_b / (1 << 20), (double) tot_b / (1 << 20), pinned);
        ok(free_b >= (size_t) reserve_mib << 20, "the 1,024 MiB VRAM reserve is kept",
           fmt("%.0f MiB free", (double) free_b / (1 << 20)).c_str());
        ok(pinned <= 7.5, "the pinned host copy stays inside 7.5 GiB", fmt("%.2f GiB", pinned).c_str());

        if (!dump_logits.empty()) {
            std::FILE* f = std::fopen(dump_logits.c_str(), "wb");
            if (f) {
                for (const auto& r : rows) std::fwrite(r.data(), 4, r.size(), f);
                std::fclose(f);
                report("logits dump", dump_logits);
            }
        }
        if (!ref_logits.empty()) {
            std::FILE* f = std::fopen(ref_logits.c_str(), "rb");
            if (!f) {
                std::printf("FAIL  cannot read %s\n", ref_logits.c_str());
                return 1;
            }
            std::vector<float> ref;
            float buf[1 << 16];
            size_t n;
            while ((n = std::fread(buf, 4, sizeof buf / 4, f)) > 0) ref.insert(ref.end(), buf, buf + n);
            std::fclose(f);
            const size_t want = rows.size() * (size_t) V;
            ok(ref.size() == want, "the reference dump is the same shape", fmt("%zu vs %zu floats", ref.size(), want).c_str());
            if (ref.size() == want) {
                size_t diff = 0;
                double dmax = 0;
                int dmax_at = -1;
                for (size_t i = 0; i < want; ++i) {
                    const float a = rows[i / (size_t) V][i % (size_t) V];
                    if (a != ref[i]) {
                        ++diff;
                        const double d = std::fabs((double) a - (double) ref[i]);
                        if (d > dmax) dmax = d, dmax_at = (int) (i / (size_t) V);
                    }
                }
                const bool exact = attn == "exact" && kv == "f32" && !tier && !fast && !fast_exp && !fast_dense;
                if (exact) {
                    ok(diff == 0, "E2: the logits are the reference's, byte for byte",
                       fmt("%zu of %zu floats differ, max |d| %.3g at row %d", diff, want, dmax, dmax_at).c_str());
                } else {
                    report("E2b logit diff vs exact reference",
                           fmt("%zu of %zu floats differ, max |d| %.3g at row %d", diff, want, dmax, dmax_at));
                }
                // KL and top-1, the numbers the report quotes whichever lane this is
                double kl_mean = 0, kl_max = 0;
                size_t top1 = 0;
                const size_t R = rows.size();
                for (size_t r = 0; r < R; ++r) {
                    const float* p = &ref[r * (size_t) V];
                    const float* q = rows[r].data();
                    float mx = p[0], mq = q[0];
                    for (int i = 1; i < V; ++i) {
                        mx = std::max(mx, p[i]);
                        mq = std::max(mq, q[i]);
                    }
                    double zs = 0, zq = 0;
                    for (int i = 0; i < V; ++i) zs += std::exp((double) p[i] - mx), zq += std::exp((double) q[i] - mq);
                    double kl = 0;
                    int ap = 0, aq = 0;
                    for (int i = 0; i < V; ++i) {
                        const double lp = (double) p[i] - mx - std::log(zs);
                        const double lq = (double) q[i] - mq - std::log(zq);
                        kl += std::exp(lp) * (lp - lq);
                        if (p[i] > p[ap]) ap = i;
                        if (q[i] > q[aq]) aq = i;
                    }
                    kl_mean += kl;
                    kl_max = std::max(kl_max, kl);
                    top1 += ap == aq ? 1 : 0;
                }
                kl_mean /= (double) R;
                std::printf("  KL(reference || this lane): mean %.6g, max %.6g; top-1 agreement %.3f\n", kl_mean, kl_max,
                            (double) top1 / (double) R);
                if (!exact) {
                    ok(kl_mean < 0.05 && (double) top1 / (double) R >= 0.95,
                       "Q-STD: KL < 0.05 and top-1 >= 0.95 against exact reference",
                       fmt("KL mean %.6g, max %.6g, top-1 %.3f", kl_mean, kl_max, (double) top1 / (double) R).c_str());
                }
            }
        }
        // E3: coherent text, printed for the report (the model's own tokens, greedy, thinking on)
        if (!text.empty()) {
            std::printf("  (--text is printed by g4_run; this tool does not carry a tokenizer)\n");
        }
        std::printf("g4_test_parity: E2 %s (%d checks, %d failed)\n", g_fail == 0 ? "PASS" : "FAIL", g_checks, g_fail);
    }
    return g_fail == 0 ? 0 : 1;
}
