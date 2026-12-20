// src/models/gemma4/g4_cpu_experts.cpp - GPU-doorbell CPU ExpertPool server for Gemma 4 cold MoE experts.
#include "g4_cpu_experts.hpp"
#include "g4_tier.hpp"

#include "slender/kernels/cpu/native_expert.hpp"
#include "slender/kernels/cpu/pool.hpp"
#include "slender/platform/cpu_relax.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace slender::models::gemma4 {
namespace cpu = slender::kernels::cpu;

namespace {

constexpr std::chrono::milliseconds kSpin{20};
constexpr std::chrono::milliseconds kNap{1};

void* alloc_aligned64(size_t bytes) {
#if defined(_WIN32)
    return _aligned_malloc(bytes, 64);
#else
    void* p = nullptr;
    if (posix_memalign(&p, 64, bytes) != 0) return nullptr;
    return p;
#endif
}

void free_aligned64(void* p) {
    if (!p) return;
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

}  // namespace

struct G4CpuExperts::Impl {
    const G4Tier* tier = nullptr;
    int n_layers = 0, n_expert = 0, top_k = 0, n_embd = 0, n_ff_exp = 0, max_t = 0;

    std::vector<cpu::NativeFmt> fmts;
    std::unique_ptr<cpu::ExpertPool> pool;
    int host_core = -1;

    // Mapped pinned buffers (shared between GPU stream and CPU server thread)
    G4MoeBell* bell = nullptr;
    G4MoeBell* bell_dev = nullptr;
    float* x_m = nullptr;
    float* x_dev = nullptr;
    int32_t* ids_m = nullptr;
    int32_t* ids_dev = nullptr;
    float* out_m = nullptr;
    float* out_dev = nullptr;

    // Device scalars for monotonic ticket tracking & zero-cold-pick fast skip
    uint32_t* d_seq = nullptr;
    uint32_t* d_layer_rang = nullptr;

    // Server thread scratch (pre-allocated once, zero allocation on hot path)
    uint8_t* acts = nullptr;   // [max_t][kNativeActBytes]
    std::vector<cpu::ExpertJobMulti> jobs;
    std::vector<int> job_exp;
    std::vector<int> job_of;

    // ADAPT_FETCH=2: lightweight host-observed cold miss & token-multiplicity tracker (zero D2H copy)
    std::vector<uint32_t> cold_hits;
    std::vector<uint8_t> cold_max_nt;
    std::vector<uint32_t> dirty_slots;
    long long window_cold_picks = 0;
    std::mutex cand_mu;

    // Server thread lifecycle
    std::thread server;
    std::atomic<bool> stop{false};
    std::atomic<bool> napping{false};
    std::atomic<uint32_t> wakes{0};
    std::mutex nap_mu;
    std::condition_variable nap_cv;

    // Diagnostic stats (updated only by server thread, read on report)
    std::atomic<long long> stat_rings{0};
    std::atomic<long long> stat_unique{0};
    std::atomic<long long> stat_picks{0};
    std::atomic<long long> stat_ns{0};

    ~Impl() {
        if (bell) {
            std::atomic_ref<uint32_t>(bell->abort).store(1u, std::memory_order_release);
        }
        if (server.joinable()) {
            stop.store(true, std::memory_order_seq_cst);
            {
                std::lock_guard<std::mutex> lk(nap_mu);
                nap_cv.notify_all();
            }
            server.join();
        }
        if (d_seq) cudaFree(d_seq);
        if (d_layer_rang) cudaFree(d_layer_rang);
        if (bell) cudaFreeHost(bell);
        if (x_m) cudaFreeHost(x_m);
        if (ids_m) cudaFreeHost(ids_m);
        if (out_m) cudaFreeHost(out_m);
        if (acts) free_aligned64(acts);
    }

    void run_layer(int layer, int T) {
        if (layer < 0 || layer >= n_layers || T <= 0 || T > max_t) return;
        const auto t0 = std::chrono::steady_clock::now();
        const int n_sel = T * top_k;
        const uint8_t* is_cold = tier->h_is_cold_pin(layer);
        if (!is_cold) return;

        std::fill(job_of.begin(), job_of.end(), -1);
        bool need_quant[16] = {};
        int nj = 0;
        int npicks = 0;

        for (int p = 0; p < n_sel; ++p) {
            const int e = ids_m[p];
            if (e < 0 || e >= n_expert || !is_cold[e]) continue;
            const int tok = p / top_k;
            const uint8_t* hb = tier->slot(layer, e).host;
            if (!hb) continue;
            int& j = job_of[(size_t) e];
            if (j < 0 || jobs[(size_t) j].nt == cpu::MAXT) {
                j = nj++;
                jobs[(size_t) j] = cpu::ExpertJobMulti{};
                jobs[(size_t) j].blob = hb;
                job_exp[(size_t) j] = e;
            }
            cpu::ExpertJobMulti& job = jobs[(size_t) j];
            job.nact[job.nt] = acts + (size_t) tok * cpu::kNativeActBytes;
            job.out[job.nt] = out_m + (size_t) p * (size_t) n_embd;
            ++job.nt;
            need_quant[tok] = true;
            ++npicks;
        }
        if (nj == 0) return;

        const cpu::NativeFmt& f = fmts[(size_t) layer];
        for (int t = 0; t < T; ++t) {
            if (need_quant[t]) {
                cpu::native_quant_act(f, x_m + (size_t) t * (size_t) n_embd, acts + (size_t) t * cpu::kNativeActBytes);
            }
        }
        pool->run_split_multi_native(f, jobs.data(), nj);

        {
            std::lock_guard<std::mutex> lk(cand_mu);
            const size_t base = (size_t) layer * (size_t) n_expert;
            for (int j = 0; j < nj; ++j) {
                const int e = job_exp[(size_t) j];
                const uint32_t nt = (uint32_t) jobs[(size_t) j].nt;
                const size_t idx = base + (size_t) e;
                if (cold_hits[idx] == 0u) dirty_slots.push_back((uint32_t) idx);
                cold_hits[idx] += nt;
                if (nt > (uint32_t) cold_max_nt[idx]) {
                    cold_max_nt[idx] = (uint8_t) (nt > 255u ? 255u : nt);
                }
            }
            window_cold_picks += (long long) npicks;
        }

        const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        stat_rings.fetch_add(1, std::memory_order_relaxed);
        stat_unique.fetch_add(nj, std::memory_order_relaxed);
        stat_picks.fetch_add(npicks, std::memory_order_relaxed);
        stat_ns.fetch_add(dt, std::memory_order_relaxed);
    }

    void serve() {
        cpu::ThreadAffinity prev{};
        if (host_core >= 0) prev = cpu::pin_current_thread(host_core);

        std::atomic_ref<uint32_t> ring(bell->ring);
        std::atomic_ref<uint32_t> ticket(bell->ticket);
        std::atomic_ref<uint32_t> done(bell->done);

        auto busy = std::chrono::steady_clock::now();
        uint32_t seen = wakes.load(std::memory_order_relaxed);
        uint32_t spins = 0;

        for (;;) {
            if (const uint32_t w = ring.load(std::memory_order_acquire)) {
                const uint32_t visit = ticket.load(std::memory_order_relaxed);
                ring.store(0u, std::memory_order_relaxed);
                const int layer = (int) ((w >> 8) & 0xffu);
                const int T = (int) (w >> 16);
                run_layer(layer, T);
                done.store(visit, std::memory_order_release);
                busy = std::chrono::steady_clock::now();
                continue;
            }
            if (stop.load(std::memory_order_relaxed)) break;
            slender_cpu_pause();
            if ((++spins & 63u) != 0u) continue;
            const auto now = std::chrono::steady_clock::now();
            if (const uint32_t wk = wakes.load(std::memory_order_acquire); wk != seen) {
                seen = wk;
                busy = now;
            }
            if (now - busy < kSpin) continue;
            std::unique_lock<std::mutex> lk(nap_mu);
            napping.store(true, std::memory_order_seq_cst);
            nap_cv.wait_for(lk, kNap, [&] {
                return wakes.load(std::memory_order_seq_cst) != seen || stop.load(std::memory_order_relaxed) ||
                       ring.load(std::memory_order_acquire) != 0u;
            });
            napping.store(false, std::memory_order_relaxed);
        }

        if (prev.valid) cpu::restore_thread_affinity(prev);
    }

    void wake() {
        wakes.fetch_add(1u, std::memory_order_seq_cst);
        if (napping.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(nap_mu);
            nap_cv.notify_one();
        }
    }
};

G4CpuExperts::G4CpuExperts() : impl_(std::make_unique<Impl>()) {}
G4CpuExperts::~G4CpuExperts() = default;

bool G4CpuExperts::init(const G4Tier& tier, int n_layers, int n_expert, int top_k, int n_embd, int n_ff_exp, int max_t,
                        const std::vector<int>& gu_type, const std::vector<int>& d_type,
                        const std::vector<size_t>& gu_pad, const std::vector<size_t>& exp_bytes, std::string& err) {
    Impl& p = *impl_;
    p.tier = &tier;
    p.n_layers = n_layers;
    p.n_expert = n_expert;
    p.top_k = top_k;
    p.n_embd = n_embd;
    p.n_ff_exp = n_ff_exp;
    p.max_t = max_t;

    if (n_layers <= 0 || n_layers > 255 || max_t <= 0 || max_t > 16) {
        err = "g4 cpu experts: geometry out of doorbell range";
        return false;
    }

    p.fmts.resize((size_t) n_layers);
    for (int l = 0; l < n_layers; ++l) {
        cpu::NativeFmt f{};
        if (!cpu::native_fmt(gu_type[(size_t) l], d_type[(size_t) l], n_embd, n_ff_exp, f, err)) {
            return false;
        }
        f.act = 1;   // Gemma 4 GeGLU: gelu_tanh(gate) * up
        f.down_off = gu_pad[(size_t) l];
        f.bytes = exp_bytes[(size_t) l];
        f.layer = l;
        p.fmts[(size_t) l] = f;
    }

    // Use PoolAffinity::Auto so hybrid CPUs (e.g. i7-14700KF) pin strictly to P-cores without E-core stragglers.
    p.host_core = cpu::planned_host_core(cpu::PoolAffinity::Auto);
    p.pool = std::make_unique<cpu::ExpertPool>(0, /*pin=*/true, /*host_works=*/true, cpu::PoolAffinity::Auto);

    const int max_pairs = max_t * top_k;
    p.jobs.resize((size_t) max_pairs);
    p.job_exp.assign((size_t) max_pairs, -1);
    p.job_of.assign((size_t) n_expert, -1);
    const size_t n_slots = (size_t) n_layers * (size_t) n_expert;
    p.cold_hits.assign(n_slots, 0u);
    p.cold_max_nt.assign(n_slots, 0u);
    p.dirty_slots.reserve(256);
    p.acts = static_cast<uint8_t*>(alloc_aligned64((size_t) max_t * cpu::kNativeActBytes));

    const unsigned mapped = cudaHostAllocMapped | cudaHostAllocPortable;
    if (!p.acts ||
        cudaHostAlloc((void**) &p.bell, sizeof(G4MoeBell), mapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.bell_dev, p.bell, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &p.x_m, (size_t) max_t * (size_t) n_embd * sizeof(float), mapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.x_dev, p.x_m, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &p.ids_m, (size_t) max_pairs * sizeof(int32_t), mapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.ids_dev, p.ids_m, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &p.out_m, (size_t) max_pairs * (size_t) n_embd * sizeof(float), mapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.out_dev, p.out_m, 0) != cudaSuccess ||
        cudaMalloc((void**) &p.d_seq, sizeof(uint32_t)) != cudaSuccess ||
        cudaMemset(p.d_seq, 0, sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc((void**) &p.d_layer_rang, sizeof(uint32_t)) != cudaSuccess ||
        cudaMemset(p.d_layer_rang, 0, sizeof(uint32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "g4 cpu experts: failed to allocate mapped doorbell and staging buffers";
        return false;
    }

    std::memset(p.bell, 0, sizeof(G4MoeBell));
    std::memset(p.x_m, 0, (size_t) max_t * (size_t) n_embd * sizeof(float));
    std::memset(p.ids_m, 0, (size_t) max_pairs * sizeof(int32_t));
    std::memset(p.out_m, 0, (size_t) max_pairs * (size_t) n_embd * sizeof(float));

    p.server = std::thread([&p] { p.serve(); });
    return true;
}

void G4CpuExperts::wake() { impl_->wake(); }

void G4CpuExperts::signal_abort() {
    if (impl_->bell) {
        std::atomic_ref<uint32_t>(impl_->bell->abort).store(1u, std::memory_order_release);
    }
}

G4MoeBell* G4CpuExperts::bell_dev() const { return impl_->bell_dev; }
float* G4CpuExperts::x_dev() const { return impl_->x_dev; }
int32_t* G4CpuExperts::ids_dev() const { return impl_->ids_dev; }
float* G4CpuExperts::out_dev() const { return impl_->out_dev; }
uint32_t* G4CpuExperts::d_seq() const { return impl_->d_seq; }
uint32_t* G4CpuExperts::d_layer_rang() const { return impl_->d_layer_rang; }
int G4CpuExperts::workers() const { return impl_->pool ? impl_->pool->workers() : 0; }
std::string G4CpuExperts::placement_line() const { return impl_->pool ? impl_->pool->placement_line() : std::string(); }

G4CpuExpertStats G4CpuExperts::stats() const {
    G4CpuExpertStats s;
    s.rings = impl_->stat_rings.load(std::memory_order_relaxed);
    s.unique_experts = impl_->stat_unique.load(std::memory_order_relaxed);
    s.total_picks = impl_->stat_picks.load(std::memory_order_relaxed);
    s.cpu_ms = (double) impl_->stat_ns.load(std::memory_order_relaxed) / 1e6;
    s.workers = workers();
    return s;
}

long long G4CpuExperts::drain_cold_cands(std::vector<G4ColdCand>& out) {
    out.clear();
    Impl& p = *impl_;
    std::lock_guard<std::mutex> lk(p.cand_mu);
    out.reserve(p.dirty_slots.size());
    for (uint32_t idx : p.dirty_slots) {
        const uint32_t h = p.cold_hits[idx];
        const uint32_t mnt = (uint32_t) p.cold_max_nt[idx];
        p.cold_hits[idx] = 0u;
        p.cold_max_nt[idx] = 0u;
        if (h == 0u) continue;
        G4ColdCand c;
        c.layer = (int32_t) (idx / (uint32_t) p.n_expert);
        c.expert = (int32_t) (idx % (uint32_t) p.n_expert);
        c.hits = h;
        c.max_nt = mnt > 0u ? mnt : 1u;
        out.push_back(c);
    }
    p.dirty_slots.clear();
    const long long picks = p.window_cold_picks;
    p.window_cold_picks = 0;
    return picks;
}

void G4CpuExperts::reset_cold_cands() {
    Impl& p = *impl_;
    std::lock_guard<std::mutex> lk(p.cand_mu);
    for (uint32_t idx : p.dirty_slots) {
        p.cold_hits[idx] = 0u;
        p.cold_max_nt[idx] = 0u;
    }
    p.dirty_slots.clear();
    p.window_cold_picks = 0;
}

}  // namespace slender::models::gemma4
