#include "strata/kernels/split_cuda_peer.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace strata::kernels {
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

// Last 4-card probe matrix (populated by strata_cuda_peer_enable_and_probe for RTT/BW topology fallback).
struct ProbeMatrix4 {
    bool valid = false;
    int devs[4] = {-1, -1, -1, -1};
    double gbs[4][4] = {};
    double rt_us[4][4] = {};
};
ProbeMatrix4 g_probe4{};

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

void* strata_cuda_peer_alloc(size_t bytes) {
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

void strata_cuda_peer_free(void* p) {
    if (!p) return;
    if (cudaFree(p) != cudaSuccess) {
        cudaGetLastError();
    }
}

bool strata_cuda_peer_enable_and_probe(const std::vector<int>& devs, std::string& why) {
    if (env_eq("STRATA_NO_P2P", "1")) {
        why = "disabled by STRATA_NO_P2P=1";
        return false;
    }
    if (env_eq("STRATA_PEER_NO_P2P", "1")) {
        why = "disabled by STRATA_PEER_NO_P2P=1";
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

    const size_t n = (size_t) 1 << 20;  // 1M u32 words = 4 MiB
    const size_t bytes = n * sizeof(unsigned);
    double min_gbs = 1e300;
    double max_gbs = 0.0;
    double worst_rt = 0.0;
    ProbeMatrix4 pm4{};
    if (devs.size() == 4) {
        for (int i = 0; i < 4; ++i) pm4.devs[i] = devs[(size_t) i];
    }

    for (size_t ia = 0; ia < devs.size(); ++ia) {
        for (size_t ib = 0; ib < devs.size(); ++ib) {
            if (ia == ib) continue;
            const int a = devs[ia], b = devs[ib];
            const std::string pair = "card " + std::to_string(a) + " -> card " + std::to_string(b);
            unsigned *buf = nullptr, *bad_a = nullptr, *bad_b = nullptr;
            unsigned *fa = nullptr, *fb = nullptr, *oka = nullptr, *okb = nullptr;
            cudaStream_t sa = nullptr, sb = nullptr;
            const unsigned seed = 0x5eed0000u + (unsigned) (a * 16 + b);
            bool pass = true;
            std::string pwhy;

            auto cleanup = [&] {
                if (cudaSetDevice(a) == cudaSuccess) {
                    if (sa) cudaStreamDestroy(sa);
                    if (bad_a) cudaFree(bad_a);
                    if (fa) cudaFree(fa);
                    if (oka) cudaFree(oka);
                } else {
                    cudaGetLastError();
                }
                if (cudaSetDevice(b) == cudaSuccess) {
                    if (sb) cudaStreamDestroy(sb);
                    if (buf) cudaFree(buf);
                    if (bad_b) cudaFree(bad_b);
                    if (fb) cudaFree(fb);
                    if (okb) cudaFree(okb);
                } else {
                    cudaGetLastError();
                }
            };

            do {
                unsigned h = 0;
                auto fail = [&](const std::string& s) {
                    pass = false;
                    pwhy = pair + ": " + s;
                };

                if (cudaSetDevice(b) != cudaSuccess) {
                    cudaGetLastError();
                    fail("set device");
                    break;
                }
                buf = (unsigned*) strata_cuda_peer_alloc(bytes);
                bad_b = (unsigned*) strata_cuda_peer_alloc(sizeof(unsigned));
                fb = (unsigned*) strata_cuda_peer_alloc(256);
                okb = (unsigned*) strata_cuda_peer_alloc(sizeof(unsigned));
                if (!buf || !bad_b || !fb || !okb) {
                    fail("allocation on the receiving card");
                    break;
                }

                if (cudaSetDevice(a) != cudaSuccess) {
                    cudaGetLastError();
                    fail("set device");
                    break;
                }
                bad_a = (unsigned*) strata_cuda_peer_alloc(sizeof(unsigned));
                fa = (unsigned*) strata_cuda_peer_alloc(256);
                oka = (unsigned*) strata_cuda_peer_alloc(sizeof(unsigned));
                if (!bad_a || !fa || !oka) {
                    fail("allocation on the sending card");
                    break;
                }

                // 1. Sender kernel stores 4 MiB into receiver's device memory (warmup + timed).
                k_cuda_peer_fill<<<64, 256>>>(buf, n, seed ^ 0x12345678u);
                if (cudaDeviceSynchronize() != cudaSuccess) {
                    cudaGetLastError();
                    fail("the warmup store kernel failed");
                    break;
                }
                const auto ts0 = std::chrono::steady_clock::now();
                k_cuda_peer_fill<<<64, 256>>>(buf, n, seed);
                if (cudaDeviceSynchronize() != cudaSuccess) {
                    cudaGetLastError();
                    fail("the store kernel failed");
                    break;
                }
                const double store_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count();
                const double gbs = (store_us > 0.0) ? ((double) bytes / (store_us * 1e3)) : 0.0;
                min_gbs = (std::min)(min_gbs, gbs);
                max_gbs = (std::max)(max_gbs, gbs);
                if (devs.size() == 4) pm4.gbs[ia][ib] = gbs;

                // 2. Receiver compares all 4 MiB in full (local read bypassing L1).
                if (cudaSetDevice(b) != cudaSuccess) {
                    cudaGetLastError();
                    fail("set device");
                    break;
                }
                k_cuda_peer_cmp<<<64, 256>>>(buf, n, seed, bad_b);
                if (cudaDeviceSynchronize() != cudaSuccess ||
                    cudaMemcpy(&h, bad_b, sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess) {
                    cudaGetLastError();
                    fail("the local compare kernel failed");
                    break;
                }
                if (h != 0) {
                    fail(std::to_string(h) + " of " + std::to_string(n) + " words arrived wrong on receiver");
                    break;
                }

                // 3. Sender reads all 4 MiB back in full (remote read bypassing L1).
                if (cudaSetDevice(a) != cudaSuccess) {
                    cudaGetLastError();
                    fail("set device");
                    break;
                }
                k_cuda_peer_cmp<<<64, 256>>>(buf, n, seed, bad_a);
                if (cudaDeviceSynchronize() != cudaSuccess ||
                    cudaMemcpy(&h, bad_a, sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess) {
                    cudaGetLastError();
                    fail("the remote readback compare kernel failed");
                    break;
                }
                if (h != 0) {
                    fail(std::to_string(h) + " of " + std::to_string(n) + " words read back wrong on sender");
                    break;
                }

                // 4. 200-trip system-scoped flag ping-pong over peer device memory.
                const int trips = 200;
                if (cudaSetDevice(a) != cudaSuccess || cudaStreamCreateWithFlags(&sa, cudaStreamNonBlocking) != cudaSuccess) {
                    cudaGetLastError();
                    fail("stream create on sender");
                    break;
                }
                if (cudaSetDevice(b) != cudaSuccess || cudaStreamCreateWithFlags(&sb, cudaStreamNonBlocking) != cudaSuccess) {
                    cudaGetLastError();
                    fail("stream create on receiver");
                    break;
                }
                const long long lim_a = one_second_cycles(a);
                const long long lim_b = one_second_cycles(b);
                const auto tp0 = std::chrono::steady_clock::now();
                cudaSetDevice(b);
                k_cuda_peer_ping<<<1, 32, 0, sb>>>(fb, fa, trips, 0, lim_b, okb);
                cudaSetDevice(a);
                k_cuda_peer_ping<<<1, 32, 0, sa>>>(fa, fb, trips, 1, lim_a, oka);
                cudaSetDevice(a);
                const cudaError_t ea = cudaStreamSynchronize(sa);
                cudaSetDevice(b);
                const cudaError_t eb = cudaStreamSynchronize(sb);
                const double rt_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tp0).count() / trips;
                unsigned va = 0, vb = 0;
                cudaSetDevice(a);
                const cudaError_t ca = cudaMemcpy(&va, oka, sizeof(unsigned), cudaMemcpyDeviceToHost);
                cudaSetDevice(b);
                const cudaError_t cb = cudaMemcpy(&vb, okb, sizeof(unsigned), cudaMemcpyDeviceToHost);
                if (ea != cudaSuccess || eb != cudaSuccess || ca != cudaSuccess || cb != cudaSuccess || !va || !vb) {
                    cudaGetLastError();
                    fail("the 200-trip peer flag ping-pong did not complete");
                    break;
                }
                if (rt_us > worst_rt) worst_rt = rt_us;
                if (devs.size() == 4) pm4.rt_us[ia][ib] = rt_us;
            } while (false);

            cleanup();
            if (!pass) {
                why = pwhy;
                return false;
            }
        }
    }

    if (devs.size() == 4) {
        pm4.valid = true;
        g_probe4 = pm4;
    }

    char msg[256];
    std::snprintf(msg, sizeof msg,
                  "CUDA PLX P2P: all %zu directed pairs verified (4 MiB store %.1f-%.1f GB/s, 0 mismatches, flag RTT <= %.1f us)",
                  devs.size() * (devs.size() - 1), min_gbs, max_gbs, worst_rt);
    why = msg;
    return true;
}

bool strata_cuda_peer_detect_2x2_pix(const std::vector<int>& devs, int pix_peer[4], int pxb_peer[4]) {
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

    // 3. Fallback: measured probe RTT / BW matrix from strata_cuda_peer_enable_and_probe.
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

}  // namespace strata::kernels
