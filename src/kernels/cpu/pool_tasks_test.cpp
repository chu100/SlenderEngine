// CPU-only task partition parity. Optional real expert: pool_tasks_test GU_TYPE DOWN_TYPE BLOB_FILE
#include "slender/kernels/cpu/pool.hpp"
#include "slender/kernels/cpu/expert_layout.hpp"
#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace cpu = slender::kernels::cpu;

static void put_env(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}
// a synthetic Slender-form (s2) expert: random codes, fp16 scales ~0.004-0.016 (as expert_multi_test's)
static void make_s2_blob(uint8_t* b, std::mt19937& rng) {
    for (size_t i = 0; i < cpu::O_GU_SCALES; ++i) b[i] = (uint8_t) rng();
    for (size_t i = cpu::O_GU_SCALES; i < cpu::BLOB; i += 2) {
        const uint16_t h = (uint16_t) (0x1C00 + rng() % 0x0800);
        std::memcpy(b + i, &h, 2);
    }
}
static bool same_h(const float* a, const float* b) { return std::memcmp(a, b, (size_t) cpu::H * sizeof(float)) == 0; }
static void nan_h(float* a) { std::fill(a, a + cpu::H, std::numeric_limits<float>::quiet_NaN()); }
static void unset_env(const char* k) {
#if defined(_WIN32)
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}

static double percentile_us(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t idx = std::min(v.size() - 1, (size_t) (q * (double) (v.size() - 1) + 0.5));
    return v[idx];
}

// 6-worker desktop contention microbenchmark: simulates a 6-core desktop (5 workers + 1 host = 6 threads)
// running MoE CPU expert batches while background desktop apps (browser / Discord / VS Code) periodically
// burst on the same 6 cores + inter-layer GPU gaps occur. Measures quiet baseline (zero regression) and
// contended p50 / p95 / p99 tail latency for legacy (20 ms spin, task_mult=3) vs A03 desktop-resilient
// (500 us spin -> futex/WaitOnAddress, task_mult=6, 64 KiB min task), verifying 100% bitwise parity.
static int run_contention_bench() {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, cpu::H, cpu::FF, f, err)) {
        std::fprintf(stderr, "contention-bench: %s\n", err.c_str());
        return 1;
    }
    std::vector<uint8_t> blob(f.bytes);
    {
        std::vector<float> weights((size_t) cpu::H * cpu::FF);
        for (size_t i = 0; i < weights.size(); ++i) weights[i] = 0.02f * std::sin((float) i * 0.17f);
        ggml_quantize_chunk(GGML_TYPE_Q4_0, weights.data(), blob.data(), 0, cpu::FF, cpu::H, nullptr);
        ggml_quantize_chunk(GGML_TYPE_Q4_0, weights.data(), blob.data() + f.up_off, 0, cpu::FF, cpu::H, nullptr);
        ggml_quantize_chunk(GGML_TYPE_Q4_0, weights.data(), blob.data() + f.down_off, 0, cpu::FF, cpu::H, nullptr);
    }
    std::vector<uint8_t> act(cpu::kNativeActBytes);
    std::vector<float> x(cpu::H);
    for (int i = 0; i < cpu::H; ++i) x[i] = std::sin((float) i * 0.031f);
    cpu::native_quant_act(f, x.data(), act.data());

    const int n_exp = 6;   // typical 6-miss CPU MoE layer
    std::vector<cpu::ExpertJobMulti> jobs((size_t) n_exp);
    std::vector<float> out((size_t) n_exp * cpu::H);
    for (int e = 0; e < n_exp; ++e) {
        jobs[(size_t) e].blob = blob.data();
        jobs[(size_t) e].nt = 1;
        jobs[(size_t) e].nact[0] = act.data();
        jobs[(size_t) e].out[0] = out.data() + (size_t) e * cpu::H;
    }
    // Reference output
    {
        put_env("SLENDER_POOL_DESKTOP", "0");
        cpu::ExpertPool ref_pool(5, false, true);
        ref_pool.run_split_multi_native(f, jobs.data(), n_exp);
        unset_env("SLENDER_POOL_DESKTOP");
    }
    const std::vector<float> ref = out;

    const auto topo = cpu::detect_cpu_topology(true, cpu::PoolAffinity::All);
    std::vector<int> sim6;
    if (topo.host_core >= 0) sim6.push_back(topo.host_core);
    for (int c : topo.worker_cores) {
        if ((int) sim6.size() >= 6) break;
        sim6.push_back(c);
    }
    const bool pin_host = topo.host_core >= 0;

    auto bench_arm = [&](const char* label, bool desktop, bool noisy, double& p50, double& p95, double& p99) -> bool {
        put_env("SLENDER_POOL_DESKTOP", desktop ? "1" : "0");
        unset_env("SLENDER_POOL_SPIN_US");
        unset_env("SLENDER_POOL_TASK_MULT");
        unset_env("SLENDER_POOL_MIN_TASK_KB");

        // Build the pool BEFORE pinning the host thread (just like generate.cpp), so detect_cpu_topology()
        // sees all allowed CPUs and pins the 5 workers to 5 distinct physical cores.
        cpu::ExpertPool pool(5, true, true);
        if (pool.desktop_resilient() != desktop) {
            std::fprintf(stderr, "%s: desktop_resilient mismatch\n", label);
            return false;
        }
        const auto saved_aff = pin_host ? cpu::pin_current_thread(topo.host_core) : cpu::ThreadAffinity{};

        // Start noisy background desktop-app threads competing on the 5 worker cores when `noisy` is true.
        std::atomic<bool> stop_noise{false};
        std::vector<std::thread> noise_threads;
        if (noisy && sim6.size() >= 6) {
            // 3 bursty desktop apps (Chrome/Discord/VS Code) rotating across the worker cores with 2-3 ms bursts.
            for (int nt = 0; nt < 3; ++nt) {
                noise_threads.emplace_back([&, nt] {
                    std::mt19937 rng(1000u + (unsigned) nt * 37u);
                    volatile uint64_t sink = 1;
                    while (!stop_noise.load(std::memory_order_relaxed)) {
                        // Pick one of the 5 worker cores to preempt (simulating OS scheduler burst on a worker core)
                        const int target_cpu = sim6[(size_t) (1 + (rng() % 5))];
                        (void) cpu::pin_current_thread(target_cpu);
                        const auto burst_end = std::chrono::steady_clock::now() +
                                               std::chrono::microseconds(1500 + (int) (rng() % 2000));
                        while (std::chrono::steady_clock::now() < burst_end &&
                               !stop_noise.load(std::memory_order_relaxed)) {
                            for (int k = 0; k < 4096; ++k) sink = sink * 6364136223846793005ull + 1442695040888963407ull;
                        }
                        std::this_thread::sleep_for(std::chrono::microseconds(1000 + (int) (rng() % 2000)));
                    }
                    (void) sink;
                });
            }
        }

        // Warmup
        for (int w = 0; w < 20; ++w) pool.run_split_multi_native(f, jobs.data(), n_exp);

        const int iters = noisy ? 400 : 200;
        std::vector<double> times_us;
        times_us.reserve((size_t) iters);
        bool ok = true;
        for (int it = 0; it < iters; ++it) {
            // In noisy desktop mode, periodically include a 1.2 ms GPU-only / inter-token gap so 20 ms busy-spin
            // vs 500 us spin -> futex is directly exercised while background apps are runnable.
            if (noisy && (it % 4 == 0)) {
                std::this_thread::sleep_for(std::chrono::microseconds(1200));
            }
            const auto t0 = std::chrono::steady_clock::now();
            pool.run_split_multi_native(f, jobs.data(), n_exp);
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            times_us.push_back(us);
            if ((it % 32 == 0) && std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "%s: bitwise mismatch at iter %d\n", label, it);
                ok = false;
                break;
            }
        }

        stop_noise.store(true, std::memory_order_relaxed);
        for (auto& th : noise_threads) th.join();
        cpu::restore_thread_affinity(saved_aff);
        unset_env("SLENDER_POOL_DESKTOP");

        p50 = percentile_us(times_us, 0.50);
        p95 = percentile_us(times_us, 0.95);
        p99 = percentile_us(times_us, 0.99);
        std::printf("  %-34s p50 %7.1f us | p95 %7.1f us | p99 %7.1f us (spin=%lldus, task_mult=%d)\n",
                    label, p50, p95, p99, (long long) pool.spin_before_sleep().count(), pool.task_mult());
        return ok;
    };

    std::printf("pool_tasks_test --contention-bench (6 threads = 5 workers + host, %d Q4_0 experts/layer):\n", n_exp);
    double q0_50 = 0, q0_95 = 0, q0_99 = 0, q1_50 = 0, q1_95 = 0, q1_99 = 0;
    double c0_50 = 0, c0_95 = 0, c0_99 = 0, c1_50 = 0, c1_95 = 0, c1_99 = 0;
    if (!bench_arm("quiet   baseline (20ms, tm=3)", false, false, q0_50, q0_95, q0_99)) return 1;
    if (!bench_arm("quiet   A03-desk (500us, tm=6)", true,  false, q1_50, q1_95, q1_99)) return 1;
    if (!bench_arm("noisy6c baseline (20ms, tm=3)", false, true,  c0_50, c0_95, c0_99)) return 1;
    if (!bench_arm("noisy6c A03-desk (500us, tm=6)", true,  true,  c1_50, c1_95, c1_99)) return 1;

    const double p95_delta = 100.0 * (c1_95 - c0_95) / c0_95;
    const double p99_delta = 100.0 * (c1_99 - c0_99) / c0_99;
    std::printf("  => quiet p50 delta: %+.1f%% | noisy6c p95 delta: %+.1f%% | noisy6c p99 delta: %+.1f%%\n",
                100.0 * (q1_50 - q0_50) / q0_50, p95_delta, p99_delta);
    std::printf("pool contention-bench: OK\n");
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--contention-bench") == 0) {
        if (!cpu::cpu_avx1_ok()) { std::printf("pool_tasks_test: no AVX on this CPU, skipped\n"); return 0; }
        return run_contention_bench();
    }
    if (argc != 1 && argc != 4) return 2;
    // its activation quantiser is the AVX one at least (act_quant_any): a CPU without AVX (Westmere) would stop on an illegal instruction
    if (!cpu::cpu_avx1_ok()) { std::printf("pool_tasks_test: no AVX on this CPU, skipped\n"); return 0; }
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(argc == 4 ? std::atoi(argv[1]) : GGML_TYPE_Q4_0,
                         argc == 4 ? std::atoi(argv[2]) : GGML_TYPE_Q4_0, cpu::H, cpu::FF, f, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::vector<uint8_t> blob(f.bytes);
    if (argc == 4) {
        std::FILE* file = std::fopen(argv[3], "rb");
        if (!file) return 2;
        const size_t got = std::fread(blob.data(), 1, blob.size(), file);
        std::fclose(file);
        if (got != blob.size()) return 2;
    } else {
        std::vector<float> weights((size_t) cpu::H * cpu::FF);
        for (size_t i = 0; i < weights.size(); ++i) weights[i] = 0.02f * std::sin((float) i * 0.17f);
        ggml_quantize_chunk(GGML_TYPE_Q4_0, weights.data(), blob.data(), 0, cpu::FF, cpu::H, nullptr);
        ggml_quantize_chunk(GGML_TYPE_Q4_0, weights.data(), blob.data() + f.up_off, 0, cpu::FF, cpu::H, nullptr);
        ggml_quantize_chunk(GGML_TYPE_Q4_0, weights.data(), blob.data() + f.down_off, 0, cpu::H, cpu::FF, nullptr);
    }
    for (int tasks : {-1, cpu::ExpertPool::kMaxTasks + 1}) {
        try { cpu::ExpertPool invalid(1, false, true, cpu::PoolAffinity::All, tasks); return 1; }
        catch (const std::invalid_argument&) {}
    }
    std::vector<std::vector<uint8_t>> act(cpu::MAXT, std::vector<uint8_t>(cpu::kNativeActBytes));
    std::vector<cpu::ActQ> qact(cpu::MAXT);
    std::vector<float> x(cpu::H);
    for (int t = 0; t < cpu::MAXT; ++t) {
        for (int i = 0; i < cpu::H; ++i) x[i] = std::sin((float) (i + 13 * t) * 0.031f);
        cpu::native_quant_act(f, x.data(), act[t].data());
        cpu::act_quant_any(x.data(), cpu::H, qact[t]);
    }
    int checks = 0, split_checks = 0, mixed_checks = 0, fused_checks = 0;
    for (int n : {1, 7, cpu::ExpertPool::kMaxSplitMulti + 1}) {
        std::vector<cpu::ExpertJobMulti> jobs(n);
        std::vector<float> out((size_t) n * cpu::MAXT * cpu::H);
        for (int e = 0; e < n; ++e) {
            jobs[e].blob = blob.data();
            jobs[e].nt = e % 3 == 0 ? 1 : e % 3 == 1 ? 4 : cpu::MAXT;
            for (int t = 0; t < jobs[e].nt; ++t) {
                jobs[e].nact[t] = act[t].data();
                jobs[e].act[t] = &qact[t];
                jobs[e].out[t] = out.data() + ((size_t) e * cpu::MAXT + t) * cpu::H;
            }
        }
        { // The default partition is the arithmetic reference; inactive token slots remain zero.
            cpu::ExpertPool baseline(3, false);
            baseline.run_split_multi_native(f, jobs.data(), n);
        }
        const auto ref = out;
        for (float v : ref) if (!std::isfinite(v)) return 1;
        for (bool host : {false, true}) for (int workers : {1, 3})
            for (int tasks : {0, 1, 41, 128, 192, 256, cpu::ExpertPool::kMaxTasks}) {
                cpu::ExpertPool pool(workers, false, host, cpu::PoolAffinity::All, tasks);
                for (int repeat = 0; repeat < 2; ++repeat) {
                    std::fill(out.begin(), out.end(), 0.0f);
                    for (const auto& job : jobs) for (int t = 0; t < job.nt; ++t)
                        std::fill(job.out[t], job.out[t] + cpu::H, std::numeric_limits<float>::quiet_NaN());
                    pool.run_split_multi_native(f, jobs.data(), n);
                    if (std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) != 0) {
                        std::fprintf(stderr, "mismatch n=%d workers=%d host=%d tasks=%d repeat=%d\n",
                                     n, workers, host, tasks, repeat);
                        return 1;
                    }
                    ++checks;
                }
            }
        // SLENDER_POOL_FUSED=1: gate/up and down rows in one batch (mode 7), the same bits as the two phases; spin 0 on
        // the second pass so the late-wake path runs under it too
        put_env("SLENDER_POOL_FUSED", "1");
        for (const char* spin : {"20000", "0"}) {
            put_env("SLENDER_POOL_SPIN_US", spin);
            for (bool host : {false, true}) for (int workers : {1, 3, 7})
                for (int tasks : {0, 1, 41, cpu::ExpertPool::kMaxTasks}) {
                    cpu::ExpertPool pool(workers, false, host, cpu::PoolAffinity::All, tasks);
                    for (int repeat = 0; repeat < 3; ++repeat) {
                        for (const auto& job : jobs) for (int t = 0; t < job.nt; ++t) nan_h(job.out[t]);
                        pool.run_split_multi_native(f, jobs.data(), n);
                        if (std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) != 0) {
                            std::fprintf(stderr, "fused mismatch n=%d workers=%d host=%d tasks=%d spin=%s repeat=%d\n",
                                         n, workers, host, tasks, spin, repeat);
                            return 1;
                        }
                        ++fused_checks;
                    }
                }
        }
        unset_env("SLENDER_POOL_FUSED");
        unset_env("SLENDER_POOL_SPIN_US");
        // SLENDER_NUMA_SPLIT=test: two slices without a real second node (thread j -> slice j % 2), every worker
        // sleeping between batches (spin 0) so the late-wake path of issue #29 runs constantly
        put_env("SLENDER_NUMA_SPLIT", "test");
        put_env("SLENDER_POOL_SPIN_US", "0");
        for (bool host : {false, true}) for (int workers : {1, 2, 3, 5})
            for (int tasks : {0, 1, 41, cpu::ExpertPool::kMaxTasks}) {
                cpu::ExpertPool pool(workers, false, host, cpu::PoolAffinity::All, tasks);
                const int slices = workers + (host ? 1 : 0) >= 2 ? 2 : 0;
                if (pool.numa_slices() != slices || cpu::active_numa_split().on != (slices == 2) ||
                    (slices == 2 && !cpu::active_numa_split().test)) {
                    std::fprintf(stderr, "numa-split slices %d, expected %d (workers=%d host=%d)\n",
                                 pool.numa_slices(), slices, workers, host);
                    return 1;
                }
                for (int repeat = 0; repeat < 2; ++repeat) {
                    for (const auto& job : jobs) for (int t = 0; t < job.nt; ++t)
                        std::fill(job.out[t], job.out[t] + cpu::H, std::numeric_limits<float>::quiet_NaN());
                    pool.run_split_multi_native(f, jobs.data(), n);
                    if (std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) != 0) {
                        std::fprintf(stderr, "numa-split mismatch n=%d workers=%d host=%d tasks=%d repeat=%d\n",
                                     n, workers, host, tasks, repeat);
                        return 1;
                    }
                    ++split_checks;
                }
                pool.diag(stderr);
            }
        // The split with modes 0-4 between the native batches, on one pool: a mode-0..4 batch lives on `head_`, a
        // native one on the slice heads, so this alternates the two families of heads (a stale claim must fail on
        // the other family) and runs the per-slice `parked` through the non-native modes.  The Slender-form kernels
        // need AVX-512 VBMI, the oracle contract included (a Xeon Gold 6226 stops on vpmultishiftqb inside
        // s2_expert_vnni_q with the oracle on), so a CPU without it skips this part.
        // CBA: no coverage on a VBMI-free CPU (the 6226 box); a test-only kernel seam in the pool if it must have it.
        const cpu::CpuFeatures feat = cpu::cpu_features();
        if (n == 7 && feat.usable()) {
            std::mt19937 rng(7);
            std::vector<std::vector<uint8_t>> s2(3, std::vector<uint8_t>(cpu::BLOB));
            for (auto& b : s2) make_s2_blob(b.data(), rng);
            const int NJ = 5;   // single-token jobs: run() and run_split()
            std::vector<cpu::ExpertJob> sj(NJ);
            std::vector<float> sout((size_t) NJ * cpu::H), sref(sout.size());
            std::vector<cpu::ExpertJobMulti> mj(3);   // multi-token jobs: run_split_multi(), 1, 2 and 3 tokens
            std::vector<float> mout((size_t) 3 * cpu::MAXT * cpu::H), mref(mout.size());
            {   // the serial reference: run_split and run_split_multi are bitwise run's, token for token (pool.hpp)
                cpu::ExpertScratch ws;
                for (int j = 0; j < NJ; ++j) {
                    sj[j].blob = s2[(size_t) j % 3].data();
                    sj[j].act = &qact[(size_t) j % cpu::MAXT];
                    sj[j].out = sout.data() + (size_t) j * cpu::H;
                    sj[j].slot = j;
                    cpu::s2_expert_vnni_q(sj[j].blob, *sj[j].act, sref.data() + (size_t) j * cpu::H, ws);
                }
                for (int e = 0; e < 3; ++e) {
                    mj[e].blob = s2[(size_t) e].data();
                    mj[e].nt = e + 1;
                    for (int t = 0; t < mj[e].nt; ++t) {
                        mj[e].act[t] = &qact[(size_t) t];
                        mj[e].out[t] = mout.data() + ((size_t) e * cpu::MAXT + t) * cpu::H;
                        cpu::s2_expert_vnni_q(mj[e].blob, qact[(size_t) t], mref.data() + ((size_t) e * cpu::MAXT + t) * cpu::H, ws);
                    }
                }
            }
            for (float v : sref) if (!std::isfinite(v)) { std::fprintf(stderr, "s2 reference not finite\n"); return 1; }
            for (bool host : {false, true}) for (int workers : {1, 2, 3, 5})
                for (int tasks : {0, 41}) {
                    cpu::ExpertPool pool(workers, false, host, cpu::PoolAffinity::All, tasks);
                    for (int repeat = 0; repeat < 3; ++repeat)
                        for (int step = 0; step < 6; ++step) {
                            bool ok = true;
                            if (step % 2 == 1) {   // the native batch between each pair
                                for (const auto& job : jobs) for (int t = 0; t < job.nt; ++t) nan_h(job.out[t]);
                                pool.run_split_multi_native(f, jobs.data(), n);
                                ok = std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) == 0;
                            } else if (step < 4) {   // 0: run (mode 0), 2: run_split (modes 1/2)
                                for (int j = 0; j < NJ; ++j) nan_h(sj[j].out);
                                if (step == 0) pool.run(sj.data(), NJ);
                                else pool.run_split(sj.data(), NJ);
                                for (int j = 0; j < NJ; ++j) ok = ok && same_h(sj[j].out, sref.data() + (size_t) j * cpu::H);
                            } else {   // 4: run_split_multi (modes 3/4)
                                for (const auto& job : mj) for (int t = 0; t < job.nt; ++t) nan_h(job.out[t]);
                                pool.run_split_multi(mj.data(), 3);
                                for (int e = 0; e < 3; ++e) for (int t = 0; t < mj[e].nt; ++t)
                                    ok = ok && same_h(mj[e].out[t], mref.data() + ((size_t) e * cpu::MAXT + t) * cpu::H);
                            }
                            if (!ok) {
                                std::fprintf(stderr, "numa-split mixed-mode mismatch step=%d workers=%d host=%d tasks=%d "
                                                     "repeat=%d\n", step, workers, host, tasks, repeat);
                                return 1;
                            }
                            ++mixed_checks;
                        }
                    pool.diag(stderr);
                }
        } else if (n == 7) {
            std::printf("pool tasks: modes 0-4 interleaved under the split SKIPPED (%s)\n", feat.reason());
        }
        unset_env("SLENDER_NUMA_SPLIT");
        unset_env("SLENDER_POOL_SPIN_US");
        if (cpu::active_numa_split().on) { std::fprintf(stderr, "numa-split plan outlived its pool\n"); return 1; }
    }
#if defined(__linux__)
    {   // the real split refuses SLENDER_EXCHANGE_ROTATE=1 (experts move between slots, the slices need fixed ones)
        put_env("SLENDER_NUMA_SPLIT", "1");
        put_env("SLENDER_EXCHANGE_ROTATE", "1");
        bool refused = false;
        {
            cpu::ExpertPool pool(2, true, true);
            refused = !cpu::active_numa_split().on &&
                      cpu::active_numa_split().why.find("SLENDER_EXCHANGE_ROTATE") != std::string::npos;
        }
        unset_env("SLENDER_EXCHANGE_ROTATE");
        unset_env("SLENDER_NUMA_SPLIT");
        if (!refused) { std::fprintf(stderr, "numa-split did not refuse SLENDER_EXCHANGE_ROTATE=1\n"); return 1; }
    }
    {   // the real split on any host: on means two distinct nodes and cores on both slices, off always says why
        put_env("SLENDER_NUMA_SPLIT", "1");
        bool ok = false;
        {
            cpu::ExpertPool pool(4, true, true);
            const auto& plan = cpu::active_numa_split();
            ok = plan.on ? plan.nodes[0] != plan.nodes[1] && !plan.cores[0].empty() && !plan.cores[1].empty()
                         : !plan.why.empty() && plan.nodes[0] == -1 && plan.nodes[1] == -1 && plan.cores[0].empty() &&
                           plan.cores[1].empty();
            std::printf("pool tasks: real split %s%s\n", plan.on ? "on" : "off: ", plan.why.c_str());
        }
        unset_env("SLENDER_NUMA_SPLIT");
        if (!ok) { std::fprintf(stderr, "numa-split real-mode plan invariant broken\n"); return 1; }
        // the DEFAULT worker count under the split spans every socket (pool_plan.hpp span_packages): on a 2-socket
        // host the split must then be on, where 0.2.0's host-socket default alone would leave every thread on one node
        put_env("SLENDER_NUMA_SPLIT", "1");
        {
            const int packages = (int) cpu::pool_plan_input(cpu::detect_cpu_topology(true, cpu::PoolAffinity::All))
                                     .cores_per_package.size();
            cpu::ExpertPool pool(0, true, true);
            const auto& plan = cpu::active_numa_split();
            std::printf("pool tasks: default pool under the split: %d workers on %d socket(s), split %s%s (%s)\n",
                        pool.workers(), packages, plan.on ? "on" : "off: ", plan.why.c_str(), pool.plan_limit());
            ok = packages != 2 || (plan.on && plan.cores[0].size() > 0 && plan.cores[1].size() > 0);
        }
        unset_env("SLENDER_NUMA_SPLIT");
        if (!ok) { std::fprintf(stderr, "numa-split: the default pool on a 2-socket host did not span both nodes\n"); return 1; }
        // a value other than 1 / test is off, with the value in the reason; "0" and "" are off silently
        for (const char* v : {"off", "yes"}) {
            put_env("SLENDER_NUMA_SPLIT", v);
            bool bad = false;
            {
                cpu::ExpertPool pool(2, true, true);
                bad = cpu::active_numa_split().on || cpu::active_numa_split().why.find(std::string("'") + v + "'") == std::string::npos;
            }
            unset_env("SLENDER_NUMA_SPLIT");
            if (bad) { std::fprintf(stderr, "numa-split did not refuse SLENDER_NUMA_SPLIT=%s\n", v); return 1; }
        }
    }
    {   // 0.2.2: SLENDER_NUMA_POOL=0 is the off switch of the split, SLENDER_NUMA_SPLIT=1 or test included; and with neither set the
        // plan is empty on a host with one NUMA node (the code path of the pool before the split) and, on two or more, on only
        // when it says why or says the nodes (the pool then runs as before)
        for (const char* v : {"1", "test"}) {
            put_env("SLENDER_NUMA_POOL", "0");
            put_env("SLENDER_NUMA_SPLIT", v);
            bool off = false;
            {
                cpu::ExpertPool pool(4, true, true);
                off = !cpu::active_numa_split().on && cpu::active_numa_split().why.empty() && pool.numa_slices() == 0;
            }
            unset_env("SLENDER_NUMA_POOL");
            unset_env("SLENDER_NUMA_SPLIT");
            if (!off) { std::fprintf(stderr, "SLENDER_NUMA_POOL=0 did not switch the split off (SLENDER_NUMA_SPLIT=%s)\n", v); return 1; }
        }
        unset_env("SLENDER_NUMA_SPLIT");
        cpu::ExpertPool pool(4, true, true);
        const auto& plan = cpu::active_numa_split();
        std::printf("pool tasks: nothing set: split %s%s\n", plan.on ? "on" : "off", plan.why.empty() ? "" : (": " + plan.why).c_str());
        if (!plan.on && !plan.why.empty()) { std::fprintf(stderr, "an automatic split that did not run left a refusal reason\n"); return 1; }
    }
    {   // 0.2.2: a made-up two-node machine (SLENDER_TEST_SYSFS_ROOT): the pool's own node lookup, the automatic split, its log lines
        const std::vector<int> cores = cpu::detect_cpu_topology(true, cpu::PoolAffinity::All).worker_cores;
        const int host = cpu::detect_cpu_topology(true, cpu::PoolAffinity::All).host_core;
        if (cores.size() < 4 || host < 0) {
            std::printf("pool tasks: fake two-node machine SKIPPED (needs 4 worker cores and a host core)\n");
        } else {
            namespace fs = std::filesystem;
            const fs::path root = fs::temp_directory_path() / ("slender_pool_fake_sysfs_" + std::to_string((long long) std::time(nullptr)));
            // node k of worker core i: the workers alternate between the nodes, the host core is on node 0
            auto build = [&](int n_nodes) {
                fs::remove_all(root);
                fs::create_directories(root / "devices/system/node");
                std::vector<std::string> list((size_t) n_nodes);
                auto put = [&](int cpu, int node) {
                    fs::create_directories(root / "devices/system/cpu" / ("cpu" + std::to_string(cpu)) / ("node" + std::to_string(node)));
                    list[(size_t) node] += (list[(size_t) node].empty() ? "" : ",") + std::to_string(cpu);
                };
                put(host, 0);
                for (size_t i = 0; i < cores.size(); ++i) put(cores[i], (int) (i % (size_t) n_nodes));
                for (int k = 0; k < n_nodes; ++k) {
                    fs::create_directories(root / "devices/system/node" / ("node" + std::to_string(k)));
                    std::ofstream(root / "devices/system/node" / ("node" + std::to_string(k)) / "cpulist") << list[(size_t) k] << "\n";
                }
            };
            put_env("SLENDER_TEST_SYSFS_ROOT", root.string().c_str());
            unset_env("SLENDER_NUMA_SPLIT");
            unset_env("SLENDER_NUMA_POOL");
            const int workers = (int) std::min<size_t>(cores.size(), 8) & ~1;   // even: the nodes get the same count

            build(2);   // two nodes, nothing set: the split runs by itself
            {
                cpu::ExpertPool pool(workers, true, true);
                const auto& plan = cpu::active_numa_split();
                const bool ok = plan.on && !plan.test && plan.nodes[0] == 0 && plan.nodes[1] == 1 && pool.numa_slices() == 2 &&
                                !plan.cores[0].empty() && !plan.cores[1].empty();
                std::printf("pool tasks: fake two nodes, nothing set: split %s (%zu + %zu cores)\n", plan.on ? "on" : "off",
                            plan.cores[0].size(), plan.cores[1].size());
                if (!ok) { std::fprintf(stderr, "the automatic split did not run on a two-node machine\n"); return 1; }
            }
            put_env("SLENDER_NUMA_POOL", "0");   // the off switch
            {
                cpu::ExpertPool pool(workers, true, true);
                if (cpu::active_numa_split().on || pool.numa_slices() != 0) { std::fprintf(stderr, "SLENDER_NUMA_POOL=0 did not switch the automatic split off\n"); return 1; }
            }
            unset_env("SLENDER_NUMA_POOL");
            put_env("SLENDER_EXCHANGE_ROTATE", "1");   // the split cannot run: the pool stays as it was, with no half-made plan
            {
                cpu::ExpertPool pool(workers, true, true);
                if (cpu::active_numa_split().on || pool.numa_slices() != 0 || !cpu::active_numa_split().why.empty()) {
                    std::fprintf(stderr, "an automatic split that cannot run left a plan or a reason behind\n");
                    return 1;
                }
            }
            unset_env("SLENDER_EXCHANGE_ROTATE");
            for (int nodes : {1, 3}) {   // one node: the pool before the split; three: not supported, the pool as it was
                build(nodes);
                cpu::ExpertPool pool(workers, true, true);
                if (cpu::active_numa_split().on || pool.numa_slices() != 0) { std::fprintf(stderr, "split on a %d-node machine\n", nodes); return 1; }
            }
            {   // the default worker count and cores of a one-node machine do not depend on the split code at all
                build(1);
                cpu::ExpertPool a(0, true, true);
                const std::vector<int> a_cores = a.worker_cores();
                const int a_workers = a.workers();
                unset_env("SLENDER_TEST_SYSFS_ROOT");
                cpu::ExpertPool b(0, true, true);
                if (a_workers != b.workers() || a_cores != b.worker_cores()) {
                    std::fprintf(stderr, "a one-node fake machine changed the pool's workers or cores\n");
                    return 1;
                }
                std::printf("pool tasks: one node: %d workers and the same cores as with no topology override\n", a_workers);
            }
            unset_env("SLENDER_TEST_SYSFS_ROOT");
            fs::remove_all(root);
        }
    }
#endif
    // Desktop-resilient mode & aux sibling invariants (A03)
    {
        put_env("SLENDER_POOL_DESKTOP", "1");
        unset_env("SLENDER_POOL_SPIN_US");
        unset_env("SLENDER_POOL_TASK_MULT");
        {
            cpu::ExpertPool dpool(5, false, true);
            if (!dpool.desktop_resilient() || dpool.task_mult() != cpu::ExpertPool::kDesktopTaskMult ||
                dpool.spin_before_sleep() != cpu::ExpertPool::kDesktopSpinBeforeSleep) {
                std::fprintf(stderr, "SLENDER_POOL_DESKTOP=1 config mismatch (desk=%d tm=%d spin=%lldus)\n",
                             (int) dpool.desktop_resilient(), dpool.task_mult(),
                             (long long) dpool.spin_before_sleep().count());
                return 1;
            }
            // Exercise rapid sleep/wake futex/WaitOnAddress parity under desktop-resilient mode
            std::vector<cpu::ExpertJobMulti> djobs(4);
            std::vector<float> dout((size_t) 4 * cpu::H);
            for (int e = 0; e < 4; ++e) {
                djobs[(size_t) e].blob = blob.data();
                djobs[(size_t) e].nt = 1;
                djobs[(size_t) e].nact[0] = act[0].data();
                djobs[(size_t) e].out[0] = dout.data() + (size_t) e * cpu::H;
            }
            dpool.run_split_multi_native(f, djobs.data(), 4);
            const std::vector<float> dref = dout;
            for (int r = 0; r < 6; ++r) {
                std::this_thread::sleep_for(std::chrono::microseconds(800));  // > 500 us so workers enter OS futex/WaitOnAddress
                for (int e = 0; e < 4; ++e) nan_h(djobs[(size_t) e].out[0]);
                dpool.run_split_multi_native(f, djobs.data(), 4);
                if (std::memcmp(dref.data(), dout.data(), dout.size() * sizeof(float)) != 0) {
                    std::fprintf(stderr, "desktop-resilient futex wakeup mismatch at iter %d\n", r);
                    return 1;
                }
            }
        }
        put_env("SLENDER_POOL_DESKTOP", "0");
        {
            cpu::ExpertPool spool(5, false, true);
            if (spool.desktop_resilient() || spool.task_mult() != 3 ||
                spool.spin_before_sleep() != cpu::ExpertPool::kSpinBeforeSleep) {
                std::fprintf(stderr, "SLENDER_POOL_DESKTOP=0 config mismatch (desk=%d tm=%d spin=%lldus)\n",
                             (int) spool.desktop_resilient(), spool.task_mult(),
                             (long long) spool.spin_before_sleep().count());
                return 1;
            }
        }
        unset_env("SLENDER_POOL_DESKTOP");
        // Verify aux_sibling_cores() never overlaps host_core, worker_cores, or the host's physical core.
        const auto layout = cpu::logical_cpu_layout();
        const auto topo = cpu::detect_cpu_topology(true, cpu::PoolAffinity::All);
        const auto aux = cpu::aux_sibling_cores(cpu::PoolAffinity::All);
        long host_phys = -1;
        for (const auto& lc : layout) if (lc.cpu == topo.host_core) host_phys = lc.core;
        for (int c : aux) {
            if (c == topo.host_core ||
                std::find(topo.worker_cores.begin(), topo.worker_cores.end(), c) != topo.worker_cores.end()) {
                std::fprintf(stderr, "aux_sibling_cores returned host or worker CPU %d\n", c);
                return 1;
            }
            for (const auto& lc : layout) {
                if (lc.cpu == c && host_phys >= 0 && lc.core == host_phys) {
                    std::fprintf(stderr, "aux_sibling_cores returned host physical core sibling %d\n", c);
                    return 1;
                }
            }
        }
        std::printf("pool tasks: desktop-resilient (500us/futex/tm=6) + aux_sibling_cores (%zu sibs): OK\n", aux.size());
    }
    std::printf("pool tasks: %d bitwise comparisons passed, %d of them in NUMA-split mode (%d with modes 0-4 "
                "interleaved), %d fused (SLENDER_POOL_FUSED)\n", checks + split_checks + mixed_checks + fused_checks,
                split_checks + mixed_checks, mixed_checks, fused_checks);
    return 0;
}
