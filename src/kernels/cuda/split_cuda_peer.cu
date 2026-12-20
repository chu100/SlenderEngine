#include "slender/kernels/split_cuda_peer.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace slender::kernels {
namespace {

bool env_eq(const char* name, const char* val) {
    const char* s = std::getenv(name);
    return s != nullptr && std::strcmp(s, val) == 0;
}

__device__ __forceinline__ unsigned ld_sys_u32(const unsigned* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *(const volatile unsigned*) p;
#endif
}

__device__ __forceinline__ void st_sys_u32(unsigned* p, unsigned v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    *(volatile unsigned*) p = v;
#endif
}

// Remote kernel stores into a peer GPU's device memory, followed by a system-scope
// fence so every posted write is flushed to the peer's L2/DRAM before completion.
__global__ void k_cuda_peer_fill(unsigned* p, size_t n, unsigned seed) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x) {
        p[e] = seed ^ (unsigned) (e * 2654435761u);
    }
    __threadfence_system();
}

// Full-buffer compare bypassing L1 (__ldcv) so local or remote reads observe
// system-coherent L2/VRAM data.
__global__ void k_cuda_peer_cmp(const unsigned* p, size_t n, unsigned seed, unsigned* bad) {
    unsigned b = 0;
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x) {
        const unsigned got = __ldcv(p + e);
        b += got != (seed ^ (unsigned) (e * 2654435761u));
    }
    if (b) atomicAdd(bad, b);
}

// System-scoped flag ping-pong over peer device memory with a bounded clock64()
// timeout (~1 s based on the device SM clock rate). Sets *ok = 1 iff all `trips`
// round trips complete without timing out.
__global__ void k_cuda_peer_ping(unsigned* mine, unsigned* theirs, int trips, int first, long long limit_cycles, unsigned* ok) {
    if (threadIdx.x != 0) return;
    for (int i = 1; i <= trips; ++i) {
        if (first) {
            __threadfence_system();
            st_sys_u32(theirs, (unsigned) i);
            __threadfence_system();
        }
        const long long t0 = clock64();
        while (ld_sys_u32(mine) < (unsigned) i) {
            if (clock64() - t0 > limit_cycles) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(32);
#endif
        }
        if (!first) {
            __threadfence_system();
            st_sys_u32(theirs, (unsigned) i);
            __threadfence_system();
        }
    }
    *ok = 1u;
}

long long one_second_cycles(int dev) {
    int khz = 0;
    if (cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, dev) == cudaSuccess && khz > 0) {
        return (long long) khz * 1000LL;
    }
    cudaGetLastError();
    return 2000000000LL;
}

// Last 4-card probe matrix (populated by slender_cuda_peer_enable_and_probe for RTT/BW topology fallback).
struct ProbeMatrix4 {
    bool valid = false;
    int devs[4] = {-1, -1, -1, -1};
    double gbs[4][4] = {};
    double rt_us[4][4] = {};
};
ProbeMatrix4 g_probe4{};

struct ProbeCache {
    std::mutex mu;
    bool valid = false;
    std::vector<int> devs;
    std::string why;
};
ProbeCache g_probe_cache{};

// Build disjoint directed-pair rounds (1-factorization of K_N) so each GPU participates in at most
// one directed pair per round. For N=4: 6 rounds x 2 parallel pairs (PIX pairs first).
std::vector<std::vector<std::pair<size_t, size_t>>> build_disjoint_rounds(size_t n) {
    std::vector<std::vector<std::pair<size_t, size_t>>> rounds;
    if (n < 2) return rounds;
    if (n == 4) {
        // Run PIX pairs (0,1) || (2,3) first, then cross pairs.
        rounds = {
            {{0, 1}, {2, 3}},
            {{1, 0}, {3, 2}},
            {{0, 2}, {1, 3}},
            {{2, 0}, {3, 1}},
            {{0, 3}, {1, 2}},
            {{3, 0}, {2, 1}},
        };
        return rounds;
    }
    const size_t m = (n % 2 == 0) ? n : (n + 1);
    std::vector<size_t> ring(m);
    for (size_t i = 0; i < m; ++i) ring[i] = i;
    for (size_t r = 0; r < m - 1; ++r) {
        std::vector<std::pair<size_t, size_t>> fwd, rev;
        for (size_t k = 0; k < m / 2; ++k) {
            const size_t u = ring[k];
            const size_t v = ring[m - 1 - k];
            if (u < n && v < n) {
                fwd.emplace_back(u, v);
                rev.emplace_back(v, u);
            }
        }
        if (!fwd.empty()) rounds.push_back(std::move(fwd));
        if (!rev.empty()) rounds.push_back(std::move(rev));
        // Circle-method rotation keeping ring[0] fixed.
        const size_t last = ring[m - 1];
        for (size_t i = m - 1; i > 1; --i) ring[i] = ring[i - 1];
        ring[1] = last;
    }
    return rounds;
}

void assign_2x2_pairs(int p0, int p1, int q0, int q1, int pix_peer[4], int pxb_peer[4]) {
    if (p0 > p1) std::swap(p0, p1);
    if (q0 > q1) std::swap(q0, q1);
    if (p0 > q0) {
        std::swap(p0, q0);
        std::swap(p1, q1);
    }
    pix_peer[p0] = p1;
    pix_peer[p1] = p0;
    pix_peer[q0] = q1;
    pix_peer[q1] = q0;
    pxb_peer[p0] = q0;
    pxb_peer[q0] = p0;
    pxb_peer[p1] = q1;
    pxb_peer[q1] = p1;
}

}  // namespace

void* slender_cuda_peer_alloc(size_t bytes) {
    if (bytes == 0) bytes = 256;
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess || !p) {
        cudaGetLastError();
        return nullptr;
    }
    if (cudaMemset(p, 0, bytes) != cudaSuccess) {
        cudaGetLastError();
        cudaFree(p);
        return nullptr;
    }
    return p;
}

void slender_cuda_peer_free(void* p) {
    if (!p) return;
    if (cudaFree(p) != cudaSuccess) {
        cudaGetLastError();
    }
}

bool slender_cuda_peer_enable_and_probe(const std::vector<int>& devs, std::string& why) {
    if (env_eq("SLENDER_NO_P2P", "1")) {
        why = "disabled by SLENDER_NO_P2P=1";
        return false;
    }
    if (env_eq("SLENDER_PEER_NO_P2P", "1")) {
        why = "disabled by SLENDER_PEER_NO_P2P=1";
        return false;
    }
    if (env_eq("FNX_PEER", "0")) {
        why = "disabled by FNX_PEER=0";
        return false;
    }
    if (env_eq("FNX_PEER_PROBE_FAIL", "1")) {
        why = "forced failure (FNX_PEER_PROBE_FAIL=1)";
        return false;
    }
    if (devs.size() < 2) {
        why = "fewer than 2 devices";
        return false;
    }

    {
        std::lock_guard<std::mutex> lk(g_probe_cache.mu);
        if (g_probe_cache.valid && g_probe_cache.devs == devs) {
            why = g_probe_cache.why;
            return true;
        }
    }

    int prev_dev = 0;
    const bool has_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (!has_prev) cudaGetLastError();
    struct RestoreDev {
        bool ok;
        int dev;
        ~RestoreDev() {
            if (ok) {
                if (cudaSetDevice(dev) != cudaSuccess) cudaGetLastError();
            }
        }
    } restore{has_prev, prev_dev};

    for (int a : devs) {
        for (int b : devs) {
            if (a == b) continue;
            int can = 0;
            const cudaError_t e = cudaDeviceCanAccessPeer(&can, a, b);
            if (e != cudaSuccess || !can) {
                cudaGetLastError();
                why = "card " + std::to_string(a) + " cannot access card " + std::to_string(b);
                return false;
            }
        }
    }

    for (int a : devs) {
        const cudaError_t es = cudaSetDevice(a);
        if (es != cudaSuccess) {
            cudaGetLastError();
            why = std::string("set device ") + std::to_string(a) + ": " + cudaGetErrorString(es);
            return false;
        }
        for (int b : devs) {
            if (a == b) continue;
            const cudaError_t e = cudaDeviceEnablePeerAccess(b, 0);
            if (e == cudaErrorPeerAccessAlreadyEnabled) {
                cudaGetLastError();
            } else if (e != cudaSuccess) {
                cudaGetLastError();
                why = "enabling peer access from card " + std::to_string(a) + " to card " + std::to_string(b) + ": " + cudaGetErrorString(e);
                return false;
            }
        }
    }

    const size_t D = devs.size();
    const size_t n = (size_t) 1 << 20;  // 1M u32 words = 4 MiB
    const size_t bytes = n * sizeof(unsigned);
    double min_gbs = 1e300;
    double max_gbs = 0.0;
    double worst_rt = 0.0;
    ProbeMatrix4 pm4{};
    if (D == 4) {
        for (int i = 0; i < 4; ++i) pm4.devs[i] = devs[(size_t) i];
    }

    // Allocate per-device probe buffers and streams ONCE upfront (instead of per directed pair).
    struct DevScratch {
        unsigned* buf = nullptr;    // 4 MiB payload buffer
        unsigned* ctrl = nullptr;   // 4 KiB control slab: [0]=bad, [64]=flag, [128]=ok
        cudaStream_t st = nullptr;
        long long lim = 2000000000LL;
    };
    std::vector<DevScratch> scr(D);
    auto cleanup_all = [&] {
        for (size_t i = 0; i < D; ++i) {
            if (cudaSetDevice(devs[i]) == cudaSuccess) {
                if (scr[i].st) cudaStreamDestroy(scr[i].st);
                if (scr[i].buf) cudaFree(scr[i].buf);
                if (scr[i].ctrl) cudaFree(scr[i].ctrl);
            } else {
                cudaGetLastError();
            }
        }
    };
    for (size_t i = 0; i < D; ++i) {
        if (cudaSetDevice(devs[i]) != cudaSuccess) {
            cudaGetLastError();
            cleanup_all();
            why = "card " + std::to_string(devs[i]) + ": set device";
            return false;
        }
        scr[i].buf = (unsigned*) slender_cuda_peer_alloc(bytes);
        scr[i].ctrl = (unsigned*) slender_cuda_peer_alloc(4096);
        const cudaError_t se = cudaStreamCreateWithFlags(&scr[i].st, cudaStreamNonBlocking);
        scr[i].lim = one_second_cycles(devs[i]);
        if (!scr[i].buf || !scr[i].ctrl || se != cudaSuccess) {
            cudaGetLastError();
            cleanup_all();
            why = "card " + std::to_string(devs[i]) + ": probe buffer/stream allocation failed";
            return false;
        }
    }

    const auto rounds = build_disjoint_rounds(D);
    for (const auto& round : rounds) {
        struct PairResult {
            bool pass = true;
            std::string pwhy;
            double gbs = 0.0;
            double rt_us = 0.0;
        };
        std::vector<PairResult> res(round.size());
        auto run_pair = [&](size_t idx) {
            const size_t ia = round[idx].first;
            const size_t ib = round[idx].second;
            const int a = devs[ia], b = devs[ib];
            const std::string pair = "card " + std::to_string(a) + " -> card " + std::to_string(b);
            const unsigned seed = 0x5eed0000u + (unsigned) (a * 16 + b);
            PairResult& pr = res[idx];
            auto fail = [&](const std::string& s) {
                pr.pass = false;
                pr.pwhy = pair + ": " + s;
            };
            unsigned* buf = scr[ib].buf;
            unsigned* bad_b = scr[ib].ctrl + 0;
            unsigned* fb = scr[ib].ctrl + 64;
            unsigned* okb = scr[ib].ctrl + 128;
            unsigned* bad_a = scr[ia].ctrl + 0;
            unsigned* fa = scr[ia].ctrl + 64;
            unsigned* oka = scr[ia].ctrl + 128;
            cudaStream_t sa = scr[ia].st;
            cudaStream_t sb = scr[ib].st;

            // Reset control slabs on both cards.
            if (cudaSetDevice(b) != cudaSuccess || cudaMemsetAsync(scr[ib].ctrl, 0, 1024, sb) != cudaSuccess ||
                cudaStreamSynchronize(sb) != cudaSuccess) {
                cudaGetLastError();
                fail("reset control words on receiver");
                return;
            }
            if (cudaSetDevice(a) != cudaSuccess || cudaMemsetAsync(scr[ia].ctrl, 0, 1024, sa) != cudaSuccess ||
                cudaStreamSynchronize(sa) != cudaSuccess) {
                cudaGetLastError();
                fail("reset control words on sender");
                return;
            }

            // 1. Sender kernel stores 4 MiB into receiver's device memory (warmup + timed).
            k_cuda_peer_fill<<<64, 256, 0, sa>>>(buf, n, seed ^ 0x12345678u);
            if (cudaStreamSynchronize(sa) != cudaSuccess) {
                cudaGetLastError();
                fail("the warmup store kernel failed");
                return;
            }
            const auto ts0 = std::chrono::steady_clock::now();
            k_cuda_peer_fill<<<64, 256, 0, sa>>>(buf, n, seed);
            if (cudaStreamSynchronize(sa) != cudaSuccess) {
                cudaGetLastError();
                fail("the store kernel failed");
                return;
            }
            const double store_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count();
            pr.gbs = (store_us > 0.0) ? ((double) bytes / (store_us * 1e3)) : 0.0;

            // 2. Receiver compares all 4 MiB in full (local read bypassing L1).
            unsigned h = 0;
            if (cudaSetDevice(b) != cudaSuccess) {
                cudaGetLastError();
                fail("set device");
                return;
            }
            k_cuda_peer_cmp<<<64, 256, 0, sb>>>(buf, n, seed, bad_b);
            if (cudaStreamSynchronize(sb) != cudaSuccess ||
                cudaMemcpy(&h, bad_b, sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess) {
                cudaGetLastError();
                fail("the local compare kernel failed");
                return;
            }
            if (h != 0) {
                fail(std::to_string(h) + " of " + std::to_string(n) + " words arrived wrong on receiver");
                return;
            }

            // 3. Sender reads all 4 MiB back in full (remote read bypassing L1).
            if (cudaSetDevice(a) != cudaSuccess) {
                cudaGetLastError();
                fail("set device");
                return;
            }
            k_cuda_peer_cmp<<<64, 256, 0, sa>>>(buf, n, seed, bad_a);
            if (cudaStreamSynchronize(sa) != cudaSuccess ||
                cudaMemcpy(&h, bad_a, sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess) {
                cudaGetLastError();
                fail("the remote readback compare kernel failed");
                return;
            }
            if (h != 0) {
                fail(std::to_string(h) + " of " + std::to_string(n) + " words read back wrong on sender");
                return;
            }

            // 4. 200-trip system-scoped flag ping-pong over peer device memory.
            // Run a tiny 2-trip warmup first so first-touch CUDA module load / JIT lock contention across
            // parallel threads is excluded from the measured wire RTT.
            const int warmup_trips = 2;
            cudaSetDevice(b);
            k_cuda_peer_ping<<<1, 32, 0, sb>>>(fb, fa, warmup_trips, 0, scr[ib].lim, okb);
            cudaSetDevice(a);
            k_cuda_peer_ping<<<1, 32, 0, sa>>>(fa, fb, warmup_trips, 1, scr[ia].lim, oka);
            cudaSetDevice(a);
            const cudaError_t wa = cudaStreamSynchronize(sa);
            cudaSetDevice(b);
            const cudaError_t wb = cudaStreamSynchronize(sb);
            if (wa != cudaSuccess || wb != cudaSuccess ||
                cudaSetDevice(b) != cudaSuccess || cudaMemsetAsync(scr[ib].ctrl, 0, 1024, sb) != cudaSuccess ||
                cudaStreamSynchronize(sb) != cudaSuccess ||
                cudaSetDevice(a) != cudaSuccess || cudaMemsetAsync(scr[ia].ctrl, 0, 1024, sa) != cudaSuccess ||
                cudaStreamSynchronize(sa) != cudaSuccess) {
                cudaGetLastError();
                fail("warmup peer flag ping-pong failed");
                return;
            }
            const int trips = 200;
            const auto tp0 = std::chrono::steady_clock::now();
            cudaSetDevice(b);
            k_cuda_peer_ping<<<1, 32, 0, sb>>>(fb, fa, trips, 0, scr[ib].lim, okb);
            cudaSetDevice(a);
            k_cuda_peer_ping<<<1, 32, 0, sa>>>(fa, fb, trips, 1, scr[ia].lim, oka);
            cudaSetDevice(a);
            const cudaError_t ea = cudaStreamSynchronize(sa);
            cudaSetDevice(b);
            const cudaError_t eb = cudaStreamSynchronize(sb);
            pr.rt_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tp0).count() / trips;
            unsigned va = 0, vb = 0;
            cudaSetDevice(a);
            const cudaError_t ca = cudaMemcpy(&va, oka, sizeof(unsigned), cudaMemcpyDeviceToHost);
            cudaSetDevice(b);
            const cudaError_t cb = cudaMemcpy(&vb, okb, sizeof(unsigned), cudaMemcpyDeviceToHost);
            if (ea != cudaSuccess || eb != cudaSuccess || ca != cudaSuccess || cb != cudaSuccess || !va || !vb) {
                cudaGetLastError();
                fail("the 200-trip peer flag ping-pong did not complete");
                return;
            }
        };

        if (round.size() == 1) {
            run_pair(0);
        } else {
            std::vector<std::thread> th;
            th.reserve(round.size());
            for (size_t idx = 0; idx < round.size(); ++idx) {
                th.emplace_back([&, idx] { run_pair(idx); });
            }
            for (auto& t : th) t.join();
        }

        for (size_t idx = 0; idx < round.size(); ++idx) {
            if (!res[idx].pass) {
                cleanup_all();
                why = res[idx].pwhy;
                return false;
            }
            const size_t ia = round[idx].first;
            const size_t ib = round[idx].second;
            min_gbs = (std::min)(min_gbs, res[idx].gbs);
            max_gbs = (std::max)(max_gbs, res[idx].gbs);
            if (res[idx].rt_us > worst_rt) worst_rt = res[idx].rt_us;
            if (D == 4) {
                pm4.gbs[ia][ib] = res[idx].gbs;
                pm4.rt_us[ia][ib] = res[idx].rt_us;
            }
        }
    }

    cleanup_all();

    if (D == 4) {
        pm4.valid = true;
        g_probe4 = pm4;
    }

    char msg[256];
    std::snprintf(msg, sizeof msg,
                  "CUDA PLX P2P: all %zu directed pairs verified (4 MiB store %.1f-%.1f GB/s, 0 mismatches, flag RTT <= %.1f us)",
                  D * (D - 1), min_gbs, max_gbs, worst_rt);
    why = msg;
    {
        std::lock_guard<std::mutex> lk(g_probe_cache.mu);
        g_probe_cache.valid = true;
        g_probe_cache.devs = devs;
        g_probe_cache.why = why;
    }
    return true;
}

bool slender_cuda_peer_detect_2x2_pix(const std::vector<int>& devs, int pix_peer[4], int pxb_peer[4]) {
    if (devs.size() != 4) return false;
    static constexpr int kMatch[3][4] = {{0, 1, 2, 3}, {0, 2, 1, 3}, {0, 3, 1, 2}};

    // 1. Primary: CUDA P2P performance rank matrix (lower rank = closer link).
    {
        int rk[4][4] = {};
        bool ok = true;
        for (int a = 0; a < 4 && ok; ++a) {
            for (int b = 0; b < 4 && ok; ++b) {
                if (a == b) continue;
                int v = 0;
                if (cudaDeviceGetP2PAttribute(&v, cudaDevP2PAttrPerformanceRank, devs[(size_t) a], devs[(size_t) b]) != cudaSuccess) {
                    cudaGetLastError();
                    ok = false;
                } else {
                    rk[a][b] = v;
                }
            }
        }
        if (ok) {
            for (int m = 0; m < 3; ++m) {
                const int p0 = kMatch[m][0], p1 = kMatch[m][1], q0 = kMatch[m][2], q1 = kMatch[m][3];
                const int pix_max = (std::max)((std::max)(rk[p0][p1], rk[p1][p0]), (std::max)(rk[q0][q1], rk[q1][q0]));
                int pxb_min = INT_MAX;
                const int A[2] = {p0, p1}, B[2] = {q0, q1};
                for (int x : A) {
                    for (int y : B) {
                        pxb_min = (std::min)(pxb_min, (std::min)(rk[x][y], rk[y][x]));
                    }
                }
                if (pix_max < pxb_min) {
                    assign_2x2_pairs(p0, p1, q0, q1, pix_peer, pxb_peer);
                    return true;
                }
            }
        }
    }

#if !defined(_WIN32)
    // 2. Fallback: Linux sysfs PCIe upstream switch parent (realpath("/sys/bus/pci/devices/<bdf>/../.."), then 1/3 hops).
    {
        std::string bdf[4];
        bool ok = true;
        for (int i = 0; i < 4; ++i) {
            char bus[64] = {};
            if (cudaDeviceGetPCIBusId(bus, sizeof bus, devs[(size_t) i]) != cudaSuccess) {
                cudaGetLastError();
                ok = false;
                break;
            }
            std::string s(bus);
            for (char& ch : s) ch = (char) std::tolower((unsigned char) ch);
            bdf[i] = s;
        }
        if (ok) {
            static constexpr const char* kRel[3] = {"/../..", "/..", "/../../.."};
            for (const char* rel : kRel) {
                std::string par[4];
                bool rok = true;
                for (int i = 0; i < 4; ++i) {
                    const std::string p = std::string("/sys/bus/pci/devices/") + bdf[i] + rel;
                    char resolved[PATH_MAX];
                    if (::realpath(p.c_str(), resolved) == nullptr) {
                        rok = false;
                        break;
                    }
                    par[i] = resolved;
                }
                if (!rok) continue;
                for (int m = 0; m < 3; ++m) {
                    const int p0 = kMatch[m][0], p1 = kMatch[m][1], q0 = kMatch[m][2], q1 = kMatch[m][3];
                    if (par[p0] == par[p1] && par[q0] == par[q1] && par[p0] != par[q0]) {
                        assign_2x2_pairs(p0, p1, q0, q1, pix_peer, pxb_peer);
                        return true;
                    }
                }
            }
        }
    }
#endif

    // 3. Fallback: measured probe RTT / BW matrix from slender_cuda_peer_enable_and_probe.
    if (g_probe4.valid && g_probe4.devs[0] == devs[0] && g_probe4.devs[1] == devs[1] &&
        g_probe4.devs[2] == devs[2] && g_probe4.devs[3] == devs[3]) {
        int best_m = -1;
        double best_score = 0.0;
        for (int m = 0; m < 3; ++m) {
            const int p0 = kMatch[m][0], p1 = kMatch[m][1], q0 = kMatch[m][2], q1 = kMatch[m][3];
            const double pix_bw = 0.25 * (g_probe4.gbs[p0][p1] + g_probe4.gbs[p1][p0] + g_probe4.gbs[q0][q1] + g_probe4.gbs[q1][q0]);
            const double pix_rt = 0.25 * (g_probe4.rt_us[p0][p1] + g_probe4.rt_us[p1][p0] + g_probe4.rt_us[q0][q1] + g_probe4.rt_us[q1][q0]);
            double pxb_bw = 0.0, pxb_rt = 0.0;
            const int A[2] = {p0, p1}, B[2] = {q0, q1};
            for (int x : A) {
                for (int y : B) {
                    pxb_bw += g_probe4.gbs[x][y] + g_probe4.gbs[y][x];
                    pxb_rt += g_probe4.rt_us[x][y] + g_probe4.rt_us[y][x];
                }
            }
            pxb_bw *= 0.125;
            pxb_rt *= 0.125;
            const bool bw_win = (pxb_bw > 0.0 && pix_bw >= 1.15 * pxb_bw);
            const bool rt_win = (pix_rt > 0.0 && pxb_rt >= 1.15 * pix_rt);
            if (bw_win || rt_win) {
                const double score = (pxb_bw > 0.0 ? pix_bw / pxb_bw : 1.0) + (pix_rt > 0.0 ? pxb_rt / pix_rt : 1.0);
                if (score > best_score) {
                    best_score = score;
                    best_m = m;
                }
            }
        }
        if (best_m >= 0) {
            assign_2x2_pairs(kMatch[best_m][0], kMatch[best_m][1], kMatch[best_m][2], kMatch[best_m][3], pix_peer, pxb_peer);
            return true;
        }
    }
    return false;
}

}  // namespace slender::kernels
