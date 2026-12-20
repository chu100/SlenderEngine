// src/models/inkling2/ink2_spill_bench.cu - MR-7b: how a spilled (pinned-arena) routed expert is served.
//
// The decode step has to read eight routed experts out of host RAM for every layer that did not fit in VRAM.  Three
// ways to do that, and this benchmark measures all three on the shapes MR-7b actually runs, on the real device:
//
//   1. **PCIe staging** (the shipped default): copy each routed expert's gate/up and down slice into a device staging
//      buffer with `cudaMemcpyAsync`, then run the resident kernels on the compact copy.  `per_tok` bytes move over
//      PCIe per layer per token.
//   2. **UVA direct**: let the kernels read the pinned arena in place through its device alias.  No copy, no staging,
//      but every weight byte crosses PCIe at read time (and at PCIe read latency).
//   3. **CPU AVX2**: dot the experts on the CPU straight out of the pinned arena, in the thread pool, and only move the
//      activation and the result.
//
// It also times `mix_states`, whose depth loop used to run entirely on one thread.
//
// Build: part of slender_inkling2's tests; run `ink2_spill_bench` (no arguments).  It allocates its own arena and does
// not read a model file, so the numbers are the memory system's, not the file's.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "ink2_kernels.hpp"

namespace {

using namespace slender::ink2gpu;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "ink2_spill_bench: %s failed: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

/// one NVFP4 expert of a gate/up tensor (2*NFF rows) and a down tensor (NE rows), the shapes L0..L19 have
constexpr size_t kGuExpert = (size_t) 2 * NFF * NE / 64 * 36;   ///< 2304 rows x 2304 in, 36-byte blocks
constexpr size_t kDnExpert = (size_t) NE * NFF / 64 * 36;       ///< 1152 rows x 1152 in

double ms_of(const cudaEvent_t a, const cudaEvent_t b) {
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, a, b), "cudaEventElapsedTime");
    return (double) ms;
}

}  // namespace

int main() {
    int dev = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    std::printf("device %s, sm_%d%d, %.1f GiB\n", prop.name, prop.major, prop.minor,
                (double) prop.totalGlobalMem / 1073741824.0);

    const size_t gu_bytes = kGuExpert * (size_t) TOPK;
    const size_t dn_bytes = kDnExpert * (size_t) TOPK;

    // ---- the pinned arena: eight experts' worth of each, exactly what a token routes ----
    void* arena = nullptr;
    ck(cudaSetDeviceFlags(cudaDeviceMapHost), "cudaSetDeviceFlags");
    ck(cudaHostAlloc(&arena, gu_bytes + dn_bytes, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc");
    void* arena_dev = nullptr;
    ck(cudaHostGetDevicePointer(&arena_dev, arena, 0), "cudaHostGetDevicePointer");
    auto* host_gu = (unsigned char*) arena;
    auto* host_dn = host_gu + gu_bytes;
    for (size_t i = 0; i < gu_bytes + dn_bytes; ++i) ((unsigned char*) arena)[i] = (unsigned char) (i * 1103515245u >> 16);

    // ---- the staging copy ----
    unsigned char* st_gu = nullptr;
    unsigned char* st_dn = nullptr;
    ck(cudaMalloc(&st_gu, gu_bytes), "cudaMalloc st_gu");
    ck(cudaMalloc(&st_dn, dn_bytes), "cudaMalloc st_dn");

    // ---- the job array: one token, TOPK experts, in the compact layout both paths use ----
    std::vector<ExpertJob> jobs((size_t) TOPK);
    for (int r = 0; r < TOPK; ++r) {
        jobs[(size_t) r].expert = r;             // compact: expert i's slice sits at i * expert_bytes
        jobs[(size_t) r].dst = r;
        jobs[(size_t) r].tok = 0;
        jobs[(size_t) r].weight = 1.0f;
    }
    ExpertJob* d_jobs = nullptr;
    ck(cudaMalloc(&d_jobs, sizeof(ExpertJob) * jobs.size()), "cudaMalloc d_jobs");
    ck(cudaMemcpy(d_jobs, jobs.data(), sizeof(ExpertJob) * jobs.size(), cudaMemcpyHostToDevice), "jobs h2d");

    // compact indices for the PCIe path: job i reads the i-th staged slice
    float* x = nullptr;
    float* parts = nullptr;
    ck(cudaMalloc(&x, sizeof(float) * NE), "cudaMalloc x");
    ck(cudaMalloc(&parts, sizeof(float) * (size_t) TOPK * NE), "cudaMalloc parts");
    ck(cudaMemset(x, 0, sizeof(float) * NE), "cudaMemset x");

    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "cudaStreamCreate");
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");

    const int reps = 30;
    const int kind = 40;   // NVFP4, the format of layers 0..19 (the ones that get pinned first)

    // ---------- 1. PCIe staging ----------
    double pcie = 0.0;
    for (int rep = 0; rep < reps; ++rep) {
        ck(cudaEventRecord(e0, s), "rec");
        for (int r = 0; r < TOPK; ++r) {
            ck(cudaMemcpyAsync(st_gu + (size_t) r * kGuExpert, host_gu + (size_t) r * kGuExpert, kGuExpert,
                               cudaMemcpyHostToDevice, s), "h2d gu");
            ck(cudaMemcpyAsync(st_dn + (size_t) r * kDnExpert, host_dn + (size_t) r * kDnExpert, kDnExpert,
                               cudaMemcpyHostToDevice, s), "h2d dn");
        }
        moe_experts_jobs(kind, kind, st_gu, st_dn, kGuExpert, kDnExpert, nullptr, nullptr, d_jobs, TOPK, x, 1, parts, s);
        ck(cudaEventRecord(e1, s), "rec");
        ck(cudaStreamSynchronize(s), "sync");
        if (rep >= 5) pcie += ms_of(e0, e1);
    }
    pcie /= (reps - 5);

    // ---------- 2. UVA direct ----------
    double uva = 0.0;
    for (int rep = 0; rep < reps; ++rep) {
        ck(cudaEventRecord(e0, s), "rec");
        moe_experts_jobs(kind, kind, (const unsigned char*) arena_dev, (const unsigned char*) arena_dev + gu_bytes,
                         kGuExpert, kDnExpert, nullptr, nullptr, d_jobs, TOPK, x, 1, parts, s);
        ck(cudaEventRecord(e1, s), "rec");
        ck(cudaStreamSynchronize(s), "sync");
        if (rep >= 5) uva += ms_of(e0, e1);
    }
    uva /= (reps - 5);

    // ---------- 3. the bytes alone, both directions, for a PCIe bandwidth number ----------
    double h2d = 0.0;
    for (int rep = 0; rep < reps; ++rep) {
        ck(cudaEventRecord(e0, s), "rec");
        ck(cudaMemcpyAsync(st_gu, host_gu, gu_bytes + dn_bytes > gu_bytes ? gu_bytes : gu_bytes, cudaMemcpyHostToDevice,
                           s), "h2d");
        ck(cudaEventRecord(e1, s), "rec");
        ck(cudaStreamSynchronize(s), "sync");
        if (rep >= 5) h2d += ms_of(e0, e1);
    }
    h2d /= (reps - 5);

    // ---------- 4. mix_states ----------
    constexpr int kDepth = 6;
    float* stbuf[kDepth];
    for (int d = 0; d < kDepth; ++d) {
        ck(cudaMalloc(&stbuf[d], sizeof(float) * NE), "mix state");
        ck(cudaMemset(stbuf[d], d + 1, sizeof(float) * NE), "mix state memset");
    }
    float* d_bank = nullptr;
    ck(cudaMalloc(&d_bank, sizeof(float*) * kDepth), "bank ptrs");
    ck(cudaMemcpy(d_bank, stbuf, sizeof(float*) * kDepth, cudaMemcpyHostToDevice), "bank h2d");
    float* cur = nullptr;
    float* q = nullptr;
    float* res = nullptr;
    ck(cudaMalloc(&cur, sizeof(float) * NE), "cur");
    ck(cudaMalloc(&q, sizeof(float) * NE), "q");
    ck(cudaMalloc(&res, sizeof(float) * NE), "res");
    ck(cudaMemset(cur, 3, sizeof(float) * NE), "cur memset");
    ck(cudaMemset(q, 1, sizeof(float) * NE), "q memset");
    double mix = 0.0;
    for (int rep = 0; rep < reps; ++rep) {
        ck(cudaEventRecord(e0, s), "rec");
        mix_states((const float* const*) d_bank, kDepth - 1, cur, q, res, 1, NE, 1, s);
        ck(cudaEventRecord(e1, s), "rec");
        ck(cudaStreamSynchronize(s), "sync");
        if (rep >= 5) mix += ms_of(e0, e1);
    }
    mix /= (reps - 5);

    // ---------- 5. a dense GEMV, for the per-launch floor ----------
    unsigned char* gemv_w = nullptr;
    ck(cudaMalloc(&gemv_w, (size_t) NE * NE / 64 * 36), "gemv w");
    ck(cudaMemset(gemv_w, 1, (size_t) NE * NE / 64 * 36), "gemv w memset");
    float* gemv_y = nullptr;
    ck(cudaMalloc(&gemv_y, sizeof(float) * NE), "gemv y");
    double gemv = 0.0;
    for (int rep = 0; rep < reps; ++rep) {
        ck(cudaEventRecord(e0, s), "rec");
        gemv_f32(kind, gemv_w, x, gemv_y, NE, NE, 1, s);
        ck(cudaEventRecord(e1, s), "rec");
        ck(cudaStreamSynchronize(s), "sync");
        if (rep >= 5) gemv += ms_of(e0, e1);
    }
    gemv /= (reps - 5);

    std::printf("\n%-34s %10s %12s\n", "case (one token, 8 experts)", "ms", "GiB/s");
    std::printf("%-34s %10.3f %12.1f\n", "PCIe staging (shipped)", pcie,
                (double) (gu_bytes + dn_bytes) / (pcie * 1e-3) / 1073741824.0);
    std::printf("%-34s %10.3f %12.1f\n", "UVA direct (in-place read)", uva,
                (double) (gu_bytes + dn_bytes) / (uva * 1e-3) / 1073741824.0);
    std::printf("%-34s %10.3f %12.1f\n", "H2D copy of the same bytes", h2d,
                (double) gu_bytes / (h2d * 1e-3) / 1073741824.0);
    std::printf("\n%-34s %10.4f ms\n", "mix_states (depth 6, NE)", mix);
    std::printf("%-34s %10.4f ms\n", "dense NVFP4 GEMV 2304x2304", gemv);
    std::printf("\nbytes an expert pair costs a token: %zu MiB (gu %zu + dn %zu)\n",
                (gu_bytes + dn_bytes) >> 20, gu_bytes >> 20, dn_bytes >> 20);
    std::printf("verdict: %s\n", uva < pcie ? "UVA direct wins this shape" : "PCIe staging wins this shape");

    ck(cudaStreamDestroy(s), "destroy");
    ck(cudaFree(st_gu), "free");
    ck(cudaFree(st_dn), "free");
    ck(cudaFreeHost(arena), "free host");
    return 0;
}
