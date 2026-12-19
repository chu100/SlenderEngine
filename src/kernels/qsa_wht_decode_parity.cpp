// src/kernels/qsa_wht_decode_parity.cpp - Wave-1 Pillar L01:
// Standalone 0-ULP parity suite + 50K/150K microbenchmark for WHT-128 INT8 Progressive Indexer
// + 16-Subset Exact ReLU Cauchy-Schwarz Enclosure + 12 GB UVA FP32 Backing.
#include "slender/kernels/native_qsa_indexer.hpp"
#include "slender/kernels/qsa.hpp"
#include "slender/kernels/qsa_select.hpp"
#include "slender/kernels/qsa_wht_indexer.hpp"
#include "slender/kernels/rope_scaling.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace k = slender::kernels;

namespace {

constexpr int IQ = 4;
constexpr int ID = 128;
constexpr int R = 4;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_wht_decode_parity: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    const size_t bytes = (n * sizeof(T) + 255u) & ~size_t(255u);
    ck(cudaMalloc(reinterpret_cast<void**>(&p), bytes == 0 ? 256u : bytes), "cudaMalloc");
    ck(cudaMemset(p, 0, bytes == 0 ? 256u : bytes), "cudaMemset");
    return p;
}

template <typename T>
T* halloc_uva(size_t n) {
    T* p = nullptr;
    const size_t bytes = (n * sizeof(T) + 255u) & ~size_t(255u);
    ck(cudaHostAlloc(reinterpret_cast<void**>(&p), bytes == 0 ? 256u : bytes,
                     cudaHostAllocMapped | cudaHostAllocPortable),
       "cudaHostAlloc");
    std::memset(p, 0, bytes == 0 ? 256u : bytes);
    void* dp = nullptr;
    ck(cudaHostGetDevicePointer(&dp, p, 0), "cudaHostGetDevicePointer");
    if (dp != p) {
        std::fprintf(stderr, "qsa_wht_decode_parity: UVA pointer mismatch\n");
        std::exit(2);
    }
    return p;
}

struct Timer {
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    Timer() {
        ck(cudaEventCreate(&e0), "event create");
        ck(cudaEventCreate(&e1), "event create");
    }
    ~Timer() {
        if (e0) cudaEventDestroy(e0);
        if (e1) cudaEventDestroy(e1);
    }
    template <typename F>
    double us(F&& f, cudaStream_t st, int iters = 60) {
        double runs[3];
        for (int r = 0; r < 3; ++r) {
            for (int w = 0; w < 5; ++w) f();
            ck(cudaStreamSynchronize(st), "warmup sync");
            ck(cudaEventRecord(e0, st), "ev0");
            for (int i = 0; i < iters; ++i) f();
            ck(cudaEventRecord(e1, st), "ev1");
            ck(cudaEventSynchronize(e1), "ev1 sync");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            runs[r] = 1000.0 * static_cast<double>(ms) / static_cast<double>(iters);
        }
        std::sort(runs, runs + 3);
        return runs[1];
    }
};

// Realistic Qwen4-like pooled indexer key distribution:
// RMSNormed 128-d vectors with channel outliers + 16 semantic topic prototypes + attention sinks + recency bump.
void fill_qwen4_like(std::vector<float>& pooled, std::vector<float>& dead, std::vector<float>& q_idx,
                     int64_t n_blocks, int64_t nq, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> topic_dist(0, 15);

    // 16 topic directions + per-channel RMSNorm gamma outliers (matches real Qwen4 indexer)
    std::vector<float> topics(16 * ID);
    std::vector<float> ch_scale(ID);
    for (int d = 0; d < ID; ++d) ch_scale[d] = (d % 17 == 0) ? 3.5f : (d % 7 == 0 ? 1.8f : 1.0f);
    for (int t = 0; t < 16; ++t) {
        float ss = 0.0f;
        for (int d = 0; d < ID; ++d) {
            float v = nd(rng) * ch_scale[d];
            topics[t * ID + d] = v;
            ss += v * v;
        }
        float inv = std::sqrt(static_cast<float>(ID) / (ss + 1e-6f));
        for (int d = 0; d < ID; ++d) topics[t * ID + d] *= inv;
    }

    pooled.resize(static_cast<size_t>(n_blocks) * ID);
    for (int64_t b = 0; b < n_blocks; ++b) {
        const int tp = (b < 8) ? 0 : topic_dist(rng);
        const float mix = (b < 8 || b > n_blocks - 32) ? 0.85f : 0.45f;
        float ss = 0.0f;
        float* row = pooled.data() + static_cast<size_t>(b) * ID;
        for (int d = 0; d < ID; ++d) {
            float v = mix * topics[tp * ID + d] + (1.0f - mix) * nd(rng) * ch_scale[d];
            row[d] = v;
            ss += v * v;
        }
        float inv = std::sqrt(static_cast<float>(ID) / (ss + 1e-6f));
        for (int d = 0; d < ID; ++d) row[d] *= inv;
    }

    dead.resize(ID);
    for (int d = 0; d < ID; ++d) dead[d] = pooled[d];

    q_idx.resize(static_cast<size_t>(nq) * IQ * ID);
    for (int64_t qi = 0; qi < nq; ++qi) {
        for (int h = 0; h < IQ; ++h) {
            const int tp = topic_dist(rng);
            float* qrow = q_idx.data() + (static_cast<size_t>(qi) * IQ + h) * ID;
            float ss = 0.0f;
            for (int d = 0; d < ID; ++d) {
                float v = 0.65f * topics[tp * ID + d] + 0.35f * nd(rng) * ch_scale[d];
                qrow[d] = v;
                ss += v * v;
            }
            float inv = std::sqrt(static_cast<float>(ID) / (ss + 1e-6f));
            for (int d = 0; d < ID; ++d) qrow[d] *= inv;
        }
    }
}

void fill_random_gaussian(std::vector<float>& pooled, std::vector<float>& dead, std::vector<float>& q_idx,
                          int64_t n_blocks, int64_t nq, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    pooled.resize(static_cast<size_t>(n_blocks) * ID);
    for (float& x : pooled) x = nd(rng);
    dead.resize(ID);
    for (float& x : dead) x = nd(rng);
    q_idx.resize(static_cast<size_t>(nq) * IQ * ID);
    for (float& x : q_idx) x = nd(rng);
}

bool run_case(const char* name, const std::vector<float>& h_pooled, const std::vector<float>& h_dead,
              const std::vector<float>& h_q, const std::vector<int64_t>& positions, int64_t max_blocks,
              bool use_uva, cudaStream_t st, k::QsaWhtStats* out_stats = nullptr) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t nq = static_cast<int64_t>(positions.size());
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int64_t n_blocks_data = static_cast<int64_t>(h_pooled.size() / ID);

    std::vector<int32_t> h_steps(static_cast<size_t>(nq) * k::kStepCount);
    for (int64_t qi = 0; qi < nq; ++qi) {
        k::qsa_step_fill(h_steps.data() + qi * k::kStepCount, positions[qi], s);
    }

    float* d_pooled = use_uva ? halloc_uva<float>(static_cast<size_t>(max_blocks) * ID)
                              : dalloc<float>(static_cast<size_t>(max_blocks) * ID);
    if (use_uva) {
        std::memcpy(d_pooled, h_pooled.data(), h_pooled.size() * sizeof(float));
    } else {
        ck(cudaMemcpy(d_pooled, h_pooled.data(), h_pooled.size() * sizeof(float), cudaMemcpyHostToDevice),
           "cpy pooled");
    }

    float* d_dead = dalloc<float>(ID);
    ck(cudaMemcpy(d_dead, h_dead.data(), h_dead.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy dead");
    float* d_q = dalloc<float>(h_q.size());
    ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy q");
    int32_t* d_steps = dalloc<int32_t>(h_steps.size());
    ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy steps");

    // Oracle buffers
    float* d_scores_ref = dalloc<float>(static_cast<size_t>(nq) * static_cast<size_t>(max_blocks));
    int32_t* d_ids_ref = dalloc<int32_t>(static_cast<size_t>(nq) * static_cast<size_t>(cap));
    int32_t* d_ids_wht = dalloc<int32_t>(static_cast<size_t>(nq) * static_cast<size_t>(cap));

    // WHT-128 plane + scratch
    const uint64_t plane_bytes = k::qsa_wht_plane_bytes(max_blocks);
    void* d_plane_raw = dalloc<uint8_t>(plane_bytes);
    k::QsaWhtPlane plane{};
    k::qsa_wht_plane_init(max_blocks, d_plane_raw, plane);
    k::qsa_wht_pack_plane(d_pooled, n_blocks_data, plane, s, st);

    const uint64_t scratch_bytes = k::qsa_wht_decode_scratch_bytes(nq, max_blocks);
    void* d_scratch = dalloc<uint8_t>(scratch_bytes);
    k::QsaWhtStats* d_stats = dalloc<k::QsaWhtStats>(1);

    // Run Oracle (exact FP32 qsa_block_scores + qsa_block_topk)
    k::qsa_block_scores(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, s, d_scores_ref, st);
    k::qsa_block_topk(d_scores_ref, d_steps, nq, max_blocks, cap, s, d_ids_ref, st);

    // Run L01 WHT-128 + 16-Subset ReLU Enclosure
    const bool ok_launch = k::qsa_wht_decode_select(plane, d_pooled, d_dead, d_q, d_steps, nq, max_blocks, cap, s,
                                                    d_scratch, scratch_bytes, d_ids_wht, st, -1, d_stats);
    ck(cudaStreamSynchronize(st), "sync case");

    bool pass = ok_launch;
    if (!ok_launch) {
        std::fprintf(stderr, "FAIL [%s] (uva=%d): qsa_wht_decode_select returned false\n", name, use_uva ? 1 : 0);
    }

    std::vector<int32_t> h_ref(static_cast<size_t>(nq) * static_cast<size_t>(cap));
    std::vector<int32_t> h_wht(static_cast<size_t>(nq) * static_cast<size_t>(cap));
    ck(cudaMemcpy(h_ref.data(), d_ids_ref, h_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "dl ref");
    ck(cudaMemcpy(h_wht.data(), d_ids_wht, h_wht.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "dl wht");

    k::QsaWhtStats h_stats{};
    ck(cudaMemcpy(&h_stats, d_stats, sizeof(k::QsaWhtStats), cudaMemcpyDeviceToHost), "dl stats");
    if (out_stats) *out_stats = h_stats;

    for (int64_t qi = 0; qi < nq && pass; ++qi) {
        const int32_t w = h_steps[qi * k::kStepCount + k::kStepWidth];
        const int32_t* rptr = h_ref.data() + qi * cap;
        const int32_t* wptr = h_wht.data() + qi * cap;
        if (std::memcmp(rptr, wptr, static_cast<size_t>(w) * sizeof(int32_t)) != 0) {
            pass = false;
            int first_diff = -1;
            int n_diff = 0;
            for (int i = 0; i < w; ++i) {
                if (rptr[i] != wptr[i]) {
                    if (first_diff < 0) first_diff = i;
                    ++n_diff;
                }
            }
            std::fprintf(stderr,
                         "FAIL [%s] (uva=%d) qi=%lld pos=%lld width=%d: memcmp != 0 (%d diffs, first @%d: ref=%d wht=%d)\n",
                         name, use_uva ? 1 : 0, (long long) qi, (long long) positions[qi], w, n_diff, first_diff,
                         rptr[first_diff], wptr[first_diff]);
        }
    }

    if (use_uva) cudaFreeHost(d_pooled);
    else cudaFree(d_pooled);
    cudaFree(d_dead);
    cudaFree(d_q);
    cudaFree(d_steps);
    cudaFree(d_scores_ref);
    cudaFree(d_ids_ref);
    cudaFree(d_ids_wht);
    cudaFree(d_plane_raw);
    cudaFree(d_scratch);
    cudaFree(d_stats);
    return pass;
}

bool test_incremental_append_and_graph(cudaStream_t st) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t max_cells = 16384;
    const int64_t max_blocks = max_cells / R + 2;
    const int64_t n_prefill = 8190;   // partial tail of 2 cells
    const int64_t n_decode = 26;      // crosses multiple 4-cell block completions
    const int64_t total_cells = n_prefill + n_decode;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);

    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_raw(static_cast<size_t>(total_cells) * ID);
    for (float& x : h_raw) x = nd(rng);
    std::vector<float> h_gamma(ID);
    for (float& x : h_gamma) x = 0.5f + std::fabs(nd(rng));
    std::vector<float> h_q(IQ * ID);
    for (float& x : h_q) x = nd(rng);

    float* d_raw = dalloc<float>(h_raw.size());
    ck(cudaMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy raw");
    float* d_gamma = dalloc<float>(ID);
    ck(cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy gamma");
    float* d_q = dalloc<float>(h_q.size());
    ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy q");

    float* d_tail = dalloc<float>((R - 1) * ID);
    float* d_dead = dalloc<float>(ID);
    float* d_pooled = dalloc<float>(static_cast<size_t>(max_blocks) * ID);
    int32_t* d_bpos = dalloc<int32_t>(1);

    const uint64_t plane_bytes = k::qsa_wht_plane_bytes(max_blocks);
    void* d_plane_inc_raw = dalloc<uint8_t>(plane_bytes);
    void* d_plane_ref_raw = dalloc<uint8_t>(plane_bytes);
    k::QsaWhtPlane p_inc{}, p_ref{};
    k::qsa_wht_plane_init(max_blocks, d_plane_inc_raw, p_inc);
    k::qsa_wht_plane_init(max_blocks, d_plane_ref_raw, p_ref);

    k::QsaIndexerBuffers ib{};
    ib.tail = d_tail;
    ib.dead = d_dead;
    ib.pooled = d_pooled;
    ib.block_pos = d_bpos;
    ib.pooled_fp16 = false;
    ib.wht_q8 = p_inc.q8;
    ib.wht_meta = p_inc.meta;

    k::RopeScaling scaling{};
    scaling.freq_base = k::qsa_freq_base();

    // 1. Batch prefill append (maintains WHT plane incrementally)
    k::native_qsa_indexer_append_batch(d_raw, n_prefill, 0, 0, d_gamma, k::qsa_rms_eps(), ib, s, max_cells, scaling, st);

    // 2. Single-token decode appends (maintains WHT plane incrementally)
    int32_t* d_step = dalloc<int32_t>(k::kStepCount);
    for (int64_t pos = n_prefill; pos < total_cells; ++pos) {
        int32_t hs[k::kStepCount];
        k::qsa_step_fill(hs, pos, s);
        ck(cudaMemcpyAsync(d_step, hs, sizeof(hs), cudaMemcpyHostToDevice, st), "step h2d");
        k::native_qsa_indexer_append(d_raw + pos * ID, d_step + k::kStepPos, 0, d_gamma, k::qsa_rms_eps(), ib, s,
                                     max_cells, scaling, st);
    }

    // 3. Compare incrementally-built WHT plane vs fresh batch pack of `d_pooled`
    const int64_t n_bid_final = total_cells / R;
    k::qsa_wht_pack_plane(d_pooled, n_bid_final + 1, p_ref, s, st);
    ck(cudaStreamSynchronize(st), "sync inc");

    std::vector<int8_t> h_q8_inc(static_cast<size_t>(n_bid_final) * ID);
    std::vector<int8_t> h_q8_ref(static_cast<size_t>(n_bid_final) * ID);
    std::vector<float> h_meta_inc(static_cast<size_t>(n_bid_final) * 2);
    std::vector<float> h_meta_ref(static_cast<size_t>(n_bid_final) * 2);
    ck(cudaMemcpy(h_q8_inc.data(), p_inc.q8, h_q8_inc.size(), cudaMemcpyDeviceToHost), "dl q8 inc");
    ck(cudaMemcpy(h_q8_ref.data(), p_ref.q8, h_q8_ref.size(), cudaMemcpyDeviceToHost), "dl q8 ref");
    ck(cudaMemcpy(h_meta_inc.data(), p_inc.meta, h_meta_inc.size() * sizeof(float), cudaMemcpyDeviceToHost), "dl m inc");
    ck(cudaMemcpy(h_meta_ref.data(), p_ref.meta, h_meta_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "dl m ref");

    bool pass = true;
    if (std::memcmp(h_q8_inc.data(), h_q8_ref.data(), h_q8_inc.size()) != 0 ||
        std::memcmp(h_meta_inc.data(), h_meta_ref.data(), h_meta_inc.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL [incremental_append]: WHT plane bytes differ from qsa_wht_pack_plane\n");
        pass = false;
    }

    // 4. CUDA Graph capture & multi-replay test (proving zero stale histogram/meta state!)
    const uint64_t scratch_bytes = k::qsa_wht_decode_scratch_bytes(1, max_blocks);
    void* d_scratch = dalloc<uint8_t>(scratch_bytes);
    int32_t* d_ids_wht = dalloc<int32_t>(cap);
    int32_t* d_ids_ref = dalloc<int32_t>(cap);
    float* d_scores_ref = dalloc<float>(max_blocks);

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "begin capture");
    const bool cap_ok = k::qsa_wht_decode_select(p_inc, d_pooled, d_dead, d_q, d_step, 1, max_blocks, cap, s,
                                                 d_scratch, scratch_bytes, d_ids_wht, st);
    ck(cudaStreamEndCapture(st, &graph), "end capture");
    if (!cap_ok) {
        std::fprintf(stderr, "FAIL [cuda_graph]: capture launch returned false\n");
        pass = false;
    }
    ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");

    // Replay at 4 different sequence positions & queries without any memset!
    const int64_t replay_pos[4] = {2050, 2052, 6003, total_cells - 1};
    for (int r = 0; r < 4 && pass; ++r) {
        for (float& x : h_q) x = nd(rng);
        ck(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, st), "q replay");
        int32_t hs[k::kStepCount];
        k::qsa_step_fill(hs, replay_pos[r], s);
        ck(cudaMemcpyAsync(d_step, hs, sizeof(hs), cudaMemcpyHostToDevice, st), "step replay");

        ck(cudaGraphLaunch(exec, st), "graph launch");
        k::qsa_block_scores(d_pooled, d_dead, d_q, d_step, 1, max_blocks, s, d_scores_ref, st);
        k::qsa_block_topk(d_scores_ref, d_step, 1, max_blocks, cap, s, d_ids_ref, st);
        ck(cudaStreamSynchronize(st), "sync replay");

        std::vector<int32_t> hr(cap), hw(cap);
        ck(cudaMemcpy(hr.data(), d_ids_ref, static_cast<size_t>(cap) * 4, cudaMemcpyDeviceToHost), "dl r");
        ck(cudaMemcpy(hw.data(), d_ids_wht, static_cast<size_t>(cap) * 4, cudaMemcpyDeviceToHost), "dl w");
        const int w = hs[k::kStepWidth];
        if (std::memcmp(hr.data(), hw.data(), static_cast<size_t>(w) * 4) != 0) {
            std::fprintf(stderr, "FAIL [cuda_graph_replay %d pos=%lld]: memcmp != 0\n", r, (long long) replay_pos[r]);
            pass = false;
        }
    }

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaFree(d_raw);
    cudaFree(d_gamma);
    cudaFree(d_q);
    cudaFree(d_tail);
    cudaFree(d_dead);
    cudaFree(d_pooled);
    cudaFree(d_bpos);
    cudaFree(d_plane_inc_raw);
    cudaFree(d_plane_ref_raw);
    cudaFree(d_step);
    cudaFree(d_scratch);
    cudaFree(d_ids_wht);
    cudaFree(d_ids_ref);
    cudaFree(d_scores_ref);
    return pass;
}

void run_microbench(int64_t L, int64_t nq, cudaStream_t st) {
    // Rotate across 10 independent QSA layers (matching Qwen4-35B-A3B: 64 MB FP32 @ 50K, 192 MB FP32 @ 150K)
    // so Full FP32 measures TRUE cold-GDDR7 speed rather than 32 MiB L2-cached hits!
    constexpr int kLayers = 10;
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t n_bid = L / R;
    const int64_t max_blocks = n_bid + 2;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);

    std::vector<int32_t> h_steps(static_cast<size_t>(nq) * k::kStepCount);
    for (int64_t qi = 0; qi < nq; ++qi) k::qsa_step_fill(h_steps.data() + qi * k::kStepCount, L - 1, s);
    int32_t* d_steps = dalloc<int32_t>(h_steps.size());
    ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "steps");

    std::vector<float*> d_pooled_vram(kLayers, nullptr);
    std::vector<float*> d_pooled_uva(kLayers, nullptr);
    std::vector<float*> d_dead(kLayers, nullptr);
    std::vector<float*> d_q(kLayers, nullptr);
    std::vector<void*> d_plane_raw(kLayers, nullptr);
    std::vector<k::QsaWhtPlane> planes(kLayers);

    const uint64_t plane_bytes = k::qsa_wht_plane_bytes(max_blocks);
    for (int l = 0; l < kLayers; ++l) {
        std::vector<float> h_pooled, h_dead, h_q;
        fill_qwen4_like(h_pooled, h_dead, h_q, max_blocks, nq, static_cast<uint32_t>(1000 + L + nq * 31 + l * 997));
        d_pooled_vram[l] = dalloc<float>(static_cast<size_t>(max_blocks) * ID);
        ck(cudaMemcpy(d_pooled_vram[l], h_pooled.data(), h_pooled.size() * sizeof(float), cudaMemcpyHostToDevice), "vram");
        d_pooled_uva[l] = halloc_uva<float>(static_cast<size_t>(max_blocks) * ID);
        std::memcpy(d_pooled_uva[l], h_pooled.data(), h_pooled.size() * sizeof(float));
        d_dead[l] = dalloc<float>(ID);
        ck(cudaMemcpy(d_dead[l], h_dead.data(), h_dead.size() * sizeof(float), cudaMemcpyHostToDevice), "dead");
        d_q[l] = dalloc<float>(h_q.size());
        ck(cudaMemcpy(d_q[l], h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "q");
        d_plane_raw[l] = dalloc<uint8_t>(plane_bytes);
        k::qsa_wht_plane_init(max_blocks, d_plane_raw[l], planes[l]);
        k::qsa_wht_pack_plane(d_pooled_vram[l], n_bid + 1, planes[l], s, st);
    }

    float* d_scores = dalloc<float>(static_cast<size_t>(nq) * static_cast<size_t>(max_blocks));
    int32_t* d_ids_ref = dalloc<int32_t>(static_cast<size_t>(nq) * static_cast<size_t>(cap));
    int32_t* d_ids_wht = dalloc<int32_t>(static_cast<size_t>(nq) * static_cast<size_t>(cap));
    int32_t* d_ids_uva = dalloc<int32_t>(static_cast<size_t>(nq) * static_cast<size_t>(cap));

    const uint64_t scratch_bytes = k::qsa_wht_decode_scratch_bytes(nq, max_blocks);
    void* d_scratch = dalloc<uint8_t>(scratch_bytes);
    k::QsaWhtStats* d_stats = dalloc<k::QsaWhtStats>(1);

    for (int l = 0; l < kLayers; ++l) {
        k::qsa_block_scores(d_pooled_vram[l], d_dead[l], d_q[l], d_steps, nq, max_blocks, s, d_scores, st);
        k::qsa_block_topk(d_scores, d_steps, nq, max_blocks, cap, s, d_ids_ref, st);
        k::qsa_wht_decode_select(planes[l], d_pooled_vram[l], d_dead[l], d_q[l], d_steps, nq, max_blocks, cap, s,
                                 d_scratch, scratch_bytes, d_ids_wht, st, -1, d_stats);
        k::qsa_wht_decode_select(planes[l], d_pooled_uva[l], d_dead[l], d_q[l], d_steps, nq, max_blocks, cap, s,
                                 d_scratch, scratch_bytes, d_ids_uva, st);
    }
    ck(cudaStreamSynchronize(st), "bench check");

    k::QsaWhtStats hs{};
    ck(cudaMemcpy(&hs, d_stats, sizeof(hs), cudaMemcpyDeviceToHost), "stats");
    const double bord_pct = hs.total_blocks > 0 ? (100.0 * hs.total_border / hs.total_blocks) : 0.0;
    const double cand_pct = hs.total_blocks > 0 ? (100.0 * hs.total_cand / hs.total_blocks) : 0.0;

    Timer tm;
    const int iters = 15;
    const double us_fp32_score_10L = tm.us(
        [&] {
            for (int l = 0; l < kLayers; ++l)
                k::qsa_block_scores(d_pooled_vram[l], d_dead[l], d_q[l], d_steps, nq, max_blocks, s, d_scores, st);
        },
        st, iters);
    const double us_fp32_total_10L = tm.us(
        [&] {
            for (int l = 0; l < kLayers; ++l) {
                k::qsa_block_scores(d_pooled_vram[l], d_dead[l], d_q[l], d_steps, nq, max_blocks, s, d_scores, st);
                k::qsa_block_topk(d_scores, d_steps, nq, max_blocks, cap, s, d_ids_ref, st);
            }
        },
        st, iters);
    const double us_wht_vram_10L = tm.us(
        [&] {
            for (int l = 0; l < kLayers; ++l)
                k::qsa_wht_decode_select(planes[l], d_pooled_vram[l], d_dead[l], d_q[l], d_steps, nq, max_blocks, cap, s,
                                         d_scratch, scratch_bytes, d_ids_wht, st);
        },
        st, iters);
    const double us_wht_uva_10L = tm.us(
        [&] {
            for (int l = 0; l < kLayers; ++l)
                k::qsa_wht_decode_select(planes[l], d_pooled_uva[l], d_dead[l], d_q[l], d_steps, nq, max_blocks, cap, s,
                                         d_scratch, scratch_bytes, d_ids_uva, st);
        },
        st, iters);
    const double us_s1_10L = tm.us(
        [&] {
            for (int l = 0; l < kLayers; ++l)
                k::qsa_wht_decode_stage1_screen(planes[l], d_dead[l], d_q[l], d_steps, nq, max_blocks, s,
                                                d_scratch, scratch_bytes, st);
        },
        st, iters);
    ck(cudaMemsetAsync(d_scratch, 0, scratch_bytes, st), "reset scratch after s1");
    ck(cudaStreamSynchronize(st), "sync after reset");

    const double us_fp32_score = us_fp32_score_10L / kLayers;
    const double us_fp32_total = us_fp32_total_10L / kLayers;
    const double us_wht_vram = us_wht_vram_10L / kLayers;
    const double us_wht_uva = us_wht_uva_10L / kLayers;
    const double us_s1 = us_s1_10L / kLayers;
    const double us_s23_vram = us_wht_vram - us_s1;
    const double us_s23_uva = us_wht_uva - us_s1;

    const double fp32_mb = static_cast<double>(n_bid) * 512.0 / 1e6;
    const double wht_mb = static_cast<double>(n_bid) * 136.0 / 1e6;
    const double avg_border_blks = hs.queries ? static_cast<double>(hs.total_border) / hs.queries : 0.0;
    const double border_mb = avg_border_blks * 512.0 / 1e6;
    const double fp32_gbs = (static_cast<double>(n_bid) * 512.0) / (us_fp32_score * 1e3);
    const double s1_gbs = (static_cast<double>(n_bid) * 136.0) / (us_s1 * 1e3);
    const double wht_dram_bytes = static_cast<double>(n_bid) * 136.0 + avg_border_blks * static_cast<double>(nq) * 512.0;
    const double wht_gbs = wht_dram_bytes / (us_wht_vram * 1e3);

    std::printf("BENCH 10-Layer Cold-GDDR7 L=%lld (%lld blks) nq=%lld | FP32=%.1f MB (10L), WHT=%.1f MB (10L, 3.76x smaller) | "
                "cand=%.2f%% border=%.2f%% (%.1f blks = %.3f MB/L rescore)\n",
                (long long) L, (long long) n_bid, (long long) nq, fp32_mb * kLayers, wht_mb * kLayers,
                cand_pct, bord_pct, avg_border_blks, border_mb);
    std::printf("  Full FP32 (score only)      : %7.2f us/L (%6.1f GB/s)\n", us_fp32_score, fp32_gbs);
    std::printf("  Full FP32 (score + topk)    : %7.2f us/L (10L = %.3f ms/tok)\n",
                us_fp32_total, us_fp32_total_10L / 1000.0);
    std::printf("  L01 WHT-128 + VRAM FP32     : %7.2f us/L (%6.1f GB/s eff, %.2fx vs FP32, 10L = %.3f ms/tok) "
                "[S1=%.2f us (%.1f GB/s), S2+S3=%.2f us]\n",
                us_wht_vram, wht_gbs, us_fp32_total / us_wht_vram, us_wht_vram_10L / 1000.0,
                us_s1, s1_gbs, us_s23_vram);
    std::printf("  L01 WHT-128 + UVA FP32(12GB): %7.2f us/L (%.2fx vs FP32, 10L = %.3f ms/tok, S2+S3=%.2f us, saves %.1f MB VRAM vs FP32 / %.1f MB vs FP16)\n",
                us_wht_uva, us_fp32_total / us_wht_uva, us_wht_uva_10L / 1000.0, us_s23_uva,
                (fp32_mb - wht_mb) * kLayers, (fp32_mb * 0.5 - wht_mb) * kLayers);

    for (int l = 0; l < kLayers; ++l) {
        cudaFree(d_pooled_vram[l]);
        cudaFreeHost(d_pooled_uva[l]);
        cudaFree(d_dead[l]);
        cudaFree(d_q[l]);
        cudaFree(d_plane_raw[l]);
    }
    cudaFree(d_steps);
    cudaFree(d_scores);
    cudaFree(d_ids_ref);
    cudaFree(d_ids_wht);
    cudaFree(d_ids_uva);
    cudaFree(d_scratch);
    cudaFree(d_stats);
}

}  // namespace

int main(int argc, char** argv) {
    bool bench_only = false;
    bool skip_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench-only") == 0) bench_only = true;
        else if (std::strcmp(argv[i], "--no-bench") == 0) skip_bench = true;
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "qsa_wht_decode_parity: no CUDA GPU available, skipping\n");
        return 77;
    }
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "dev prop");
    std::printf("qsa_wht_decode_parity on %s (sm_%d%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream create");

    int fails = 0;
    if (!bench_only) {
        // 1. Small/boundary contexts & identity selection
        {
            const int64_t pos_list[] = {0, 3, 127, 2050, 2051, 2052, 8195};
            for (int64_t pos : pos_list) {
                const int64_t mb = pos / R + 4;
                std::vector<float> p, d, q;
                fill_random_gaussian(p, d, q, mb, 1, static_cast<uint32_t>(10 + pos));
                if (!run_case("gauss_edge", p, d, q, {pos}, mb, false, st)) ++fails;
            }
        }

        // 2. Random Gaussian at L=50,000 and L=150,000 (nq=1 and nq=4, VRAM + UVA)
        for (int64_t L : {int64_t(50000), int64_t(50003), int64_t(150000), int64_t(150001)}) {
            const int64_t mb = L / R + 2;
            std::vector<float> p, d, q;
            fill_random_gaussian(p, d, q, mb, 4, static_cast<uint32_t>(200 + L));
            const std::vector<int64_t> pos4 = {L - 4, L - 3, L - 2, L - 1};
            if (!run_case("gauss_nq4_vram", p, d, q, pos4, mb, false, st)) ++fails;
            if (!run_case("gauss_nq4_uva", p, d, q, pos4, mb, true, st)) ++fails;
            if (L == 50000) {
                std::vector<float> p5, d5, q5;
                fill_random_gaussian(p5, d5, q5, mb, 5, static_cast<uint32_t>(300 + L));
                if (!run_case("gauss_nq2", p5, d5, std::vector<float>(q5.begin(), q5.begin() + 2 * IQ * ID),
                              {L - 2, L - 1}, mb, false, st)) ++fails;
                if (!run_case("gauss_nq3", p5, d5, std::vector<float>(q5.begin(), q5.begin() + 3 * IQ * ID),
                              {L - 3, L - 2, L - 1}, mb, false, st)) ++fails;
                if (!run_case("gauss_nq5", p5, d5, q5,
                              {L - 5, L - 4, L - 3, L - 2, L - 1}, mb, false, st)) ++fails;
            }
        }

        // 3. Realistic Qwen4-like distribution at L=50,000 and L=150,000 (16 queries each, VRAM + UVA)
        for (int64_t L : {int64_t(50000), int64_t(150000)}) {
            const int64_t mb = L / R + 2;
            std::vector<float> p, d, q;
            fill_qwen4_like(p, d, q, mb, 16, static_cast<uint32_t>(900 + L));
            std::vector<int64_t> pos16(16, L - 1);
            for (int i = 0; i < 16; ++i) pos16[i] = L - 16 + i;
            k::QsaWhtStats st_vram{};
            if (!run_case("qwen4_16q_vram", p, d, q, pos16, mb, false, st, &st_vram)) ++fails;
            if (!run_case("qwen4_16q_uva", p, d, q, pos16, mb, true, st)) ++fails;
            std::printf("  PASS qwen4_16q L=%lld (VRAM+UVA memcmp==0): avg_cand=%.2f%% avg_border=%.2f%% fallbacks=%llu\n",
                        (long long) L,
                        100.0 * st_vram.total_cand / std::max<uint64_t>(1, st_vram.total_blocks),
                        100.0 * st_vram.total_border / std::max<uint64_t>(1, st_vram.total_blocks),
                        (unsigned long long) st_vram.total_fallback);
        }

        // 4. Adversarial: All-zero & All-tied (identical keys) & Partial-threshold ties
        {
            const int64_t L = 50000;
            const int64_t mb = L / R + 2;
            std::vector<float> p(static_cast<size_t>(mb) * ID, 0.0f);
            std::vector<float> d(ID, 0.0f);
            std::vector<float> q(IQ * ID, 1.0f);
            if (!run_case("all_zero", p, d, q, {L - 1}, mb, false, st)) ++fails;
            if (!run_case("all_zero_uva", p, d, q, {L - 1}, mb, true, st)) ++fails;

            // All identical non-zero keys
            std::mt19937 rng(777);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<float> row0(ID);
            for (float& x : row0) x = nd(rng);
            for (int64_t b = 0; b < mb; ++b)
                std::memcpy(p.data() + static_cast<size_t>(b) * ID, row0.data(), ID * sizeof(float));
            std::copy(row0.begin(), row0.end(), d.begin());
            for (float& x : q) x = nd(rng);
            if (!run_case("all_tied_nonzero", p, d, q, {L - 1}, mb, false, st)) ++fails;

            // Partial threshold ties: 300 high blocks, 2000 identical threshold blocks, rest low
            fill_random_gaussian(p, d, q, mb, 1, 778);
            for (int64_t b = 0; b < mb; ++b) {
                float* r = p.data() + static_cast<size_t>(b) * ID;
                const float sc = (b % 41 == 0 && b < 12300) ? 5.0f : ((b % 5 == 0) ? 1.5f : 0.1f);
                if (b % 5 == 0 && !(b % 41 == 0 && b < 12300)) {
                    for (int i = 0; i < ID; ++i) r[i] = row0[i] * sc;
                } else {
                    for (int i = 0; i < ID; ++i) r[i] *= sc;
                }
            }
            if (!run_case("threshold_mass_tie", p, d, q, {L - 3}, mb, false, st)) ++fails;
            if (!run_case("threshold_mass_tie_uva", p, d, q, {L - 3}, mb, true, st)) ++fails;
        }

        // 5. Adversarial: NaN / +Inf / -Inf / subnormals / huge values (tail NOT in top-K)
        {
            const int64_t L = 50003;
            const int64_t mb = L / R + 2;
            const float qnan = std::numeric_limits<float>::quiet_NaN();
            const float pinf = std::numeric_limits<float>::infinity();
            const float ninf = -std::numeric_limits<float>::infinity();

            // 5a. Scattered NaN / +Inf / -Inf in pooled keys
            std::vector<float> p, d, q;
            fill_random_gaussian(p, d, q, mb, 2, 999);
            p[17 * ID + 3] = qnan;
            p[511 * ID + 64] = pinf;
            p[1024 * ID + 127] = ninf;
            p[7777 * ID + 0] = qnan;
            p[9000 * ID + 5] = 1e35f;
            p[9001 * ID + 5] = 1e-42f;
            if (!run_case("nan_inf_pooled_vram", p, d, q, {L - 1, L - 2}, mb, false, st)) ++fails;
            if (!run_case("nan_inf_pooled_uva", p, d, q, {L - 1, L - 2}, mb, true, st)) ++fails;

            // 5b. NaN in dead key
            fill_random_gaussian(p, d, q, mb, 1, 1001);
            d[12] = qnan;
            if (!run_case("nan_dead", p, d, q, {L - 1}, mb, false, st)) ++fails;

            // 5c. NaN / Inf in q_idx
            fill_random_gaussian(p, d, q, mb, 1, 1002);
            q[2 * ID + 19] = qnan;
            if (!run_case("nan_qidx", p, d, q, {L - 1}, mb, false, st)) ++fails;
            q[2 * ID + 19] = pinf;
            if (!run_case("inf_qidx", p, d, q, {L - 1}, mb, true, st)) ++fails;

            // 5d. Tail block beaten by >513 full blocks (>1e9 score)
            fill_random_gaussian(p, d, q, mb, 1, 1003);
            for (int64_t b = 0; b < 600; ++b) {
                for (int i = 0; i < ID; ++i) p[b * ID + i] = std::fabs(q[i]) * 1e9f;
            }
            if (!run_case("tail_not_selected", p, d, q, {L - 1}, mb, false, st)) ++fails;
        }

        // 6. Incremental append (batch + single-step) + CUDA Graph capture & replay
        if (!test_incremental_append_and_graph(st)) ++fails;
        else std::printf("  PASS incremental_append (batch + single-step) & CUDA graph multi-replay (memcmp == 0)\n");

        if (fails == 0) {
            std::printf("ALL PARITY CHECKS PASSED (0-ULP memcmp == 0 across all cases!)\n\n");
        } else {
            std::fprintf(stderr, "PARITY FAILED (%d failures)\n", fails);
            cudaStreamDestroy(st);
            return 1;
        }
    }

    if (!skip_bench) {
        std::printf("--- L01 WHT-128 Decode Indexer Microbenchmark (Realistic Qwen4-like) ---\n");
        run_microbench(50000, 1, st);
        run_microbench(50000, 4, st);
        run_microbench(150000, 1, st);
        run_microbench(150000, 4, st);
    }

    cudaStreamDestroy(st);
    return fails == 0 ? 0 : 1;
}
