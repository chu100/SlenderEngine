#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#if defined(SLENDER_USE_CUDA) || (!defined(SLENDER_USE_HIP) && !defined(SLENDER_GPU_METAL))
#include <cuda_runtime.h>
#define SLENDER_HAS_CUDA_P2P 1
#else
#define SLENDER_HAS_CUDA_P2P 0
#endif

namespace slender::core {

struct P2PMatrix {
    std::vector<int> devs;
    std::vector<std::vector<bool>> ok;      // ok[i][j] = P2P enabled & loopback-verified between devs[i] and devs[j]
    std::vector<std::vector<double>> gbps;  // gbps[i][j] = measured P2P D2D BW (GB/s) devs[i] -> devs[j], 0 if !ok

    bool can(int i, int j) const {
        return i >= 0 && j >= 0 && (size_t) i < ok.size() && (size_t) j < ok[i].size() && ok[i][j];
    }

    bool p2p_can(int i, int j) const { return can(i, j); }

    int total_links() const {
        const size_t n = devs.size();
        return n < 2 ? 0 : static_cast<int>(n * (n - 1));
    }

    int non_p2p_links() const {
        const size_t n = devs.size();
        if (n < 2) return 0;
        int miss = 0;
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j)
                if (i != j && !can(static_cast<int>(i), static_cast<int>(j))) ++miss;
        return miss;
    }

    bool all_p2p() const {
        return devs.size() >= 2 && non_p2p_links() == 0;
    }

    double min_gbps() const {
        const size_t n = devs.size();
        if (n < 2) return 0.0;
        double mn = 1e300;
        bool any = false;
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < n; ++j) {
                if (i == j) continue;
                any = true;
                const double bw = (can(static_cast<int>(i), static_cast<int>(j)) &&
                                   i < gbps.size() && j < gbps[i].size())
                                      ? gbps[i][j]
                                      : 0.0;
                if (bw < mn) mn = bw;
            }
        }
        return any ? mn : 0.0;
    }

    std::string transport_summary() const {
        const int nd = static_cast<int>(devs.size());
        const int tot = total_links();
        const int non_p2p = non_p2p_links();
        const int p2p = tot - non_p2p;
        char buf[192];
        if (nd < 2) {
            std::snprintf(buf, sizeof(buf), "single-GPU (%d GPU, no inter-GPU links)", nd);
            return std::string(buf);
        }
        if (non_p2p == 0) {
            const double mn = min_gbps();
            if (mn > 0.0)
                std::snprintf(buf, sizeof(buf), "P2P direct (%d GPUs, %d/%d links, min %.1f GB/s)",
                              nd, p2p, tot, mn);
            else
                std::snprintf(buf, sizeof(buf), "P2P direct (%d GPUs, %d/%d links)", nd, p2p, tot);
            return std::string(buf);
        }
        if (p2p == 0) {
            std::snprintf(buf, sizeof(buf), "host-staged fallback (%d GPUs, 0/%d P2P links, %d host-staged)",
                          nd, tot, non_p2p);
            return std::string(buf);
        }
        std::snprintf(buf, sizeof(buf),
                      "mixed -> host-staged fallback (%d GPUs, %d/%d P2P direct, %d host-staged)",
                      nd, p2p, tot, non_p2p);
        return std::string(buf);
    }
};

namespace detail {

struct P2PRegistry {
    static constexpr int kMaxDev = 16;
    std::mutex mu;
    bool ok[kMaxDev][kMaxDev]{};
    double gbps[kMaxDev][kMaxDev]{};
};

inline P2PRegistry& p2p_reg() {
    static P2PRegistry reg;
    return reg;
}

#if SLENDER_HAS_CUDA_P2P
struct ScopedDev {
    int prev = 0;
    bool restore = false;
    explicit ScopedDev(int dev) {
        if (cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
            cudaSetDevice(dev);
            restore = true;
        }
    }
    ~ScopedDev() {
        if (restore) cudaSetDevice(prev);
    }
};

inline bool p2p_pair_verify_and_probe(int a, int b, bool probe_bw, double& gbps_ab, double& gbps_ba) {
    gbps_ab = 0.0;
    gbps_ba = 0.0;
    constexpr size_t kN = 1 << 14;  // 64 KiB integrity pattern
    std::vector<float> h(kN), back(kN);
    for (size_t i = 0; i < kN; ++i) h[i] = 1.0f + (float) ((i * 2654435761u) % 4093u);
    float* d[2] = {nullptr, nullptr};
    const int dev[2] = {a, b};
    bool ok = true, tested = true;
    for (int k = 0; k < 2 && tested; ++k) {
        ScopedDev on(dev[k]);
        if (cudaMalloc((void**) &d[k], kN * 4) != cudaSuccess) { cudaGetLastError(); tested = false; }
    }
    for (int dir = 0; dir < 2 && tested && ok; ++dir) {
        const int from = dir == 0 ? 0 : 1, to = 1 - from;
        { ScopedDev on(dev[from]); if (cudaMemcpy(d[from], h.data(), kN * 4, cudaMemcpyHostToDevice) != cudaSuccess) { tested = false; break; } }
        { ScopedDev on(dev[to]);   if (cudaMemset(d[to], 0, kN * 4) != cudaSuccess) { tested = false; break; } }
        if (cudaMemcpyPeer(d[to], dev[to], d[from], dev[from], kN * 4) != cudaSuccess) { tested = false; break; }
        { ScopedDev on(dev[to]);   if (cudaMemcpy(back.data(), d[to], kN * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { tested = false; break; } }
        ok = std::memcmp(back.data(), h.data(), kN * 4) == 0;
    }
    for (int k = 0; k < 2; ++k)
        if (d[k]) { ScopedDev on(dev[k]); cudaFree(d[k]); }
    if (!tested) { cudaGetLastError(); return false; }
    if (!ok) return false;

    if (probe_bw) {
        constexpr size_t kProbeBytes = 16ull << 20;  // 16 MiB (fast <2 ms on PLX/NVLink)
        void* pa = nullptr;
        void* pb = nullptr;
        { ScopedDev on(a); cudaMalloc(&pa, kProbeBytes); }
        { ScopedDev on(b); cudaMalloc(&pb, kProbeBytes); }
        if (pa && pb) {
            auto measure = [&](void* dst, int dst_d, void* src, int src_d) -> double {
                ScopedDev on(src_d);
                cudaStream_t st = nullptr;
                if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) { cudaGetLastError(); return 0.0; }
                cudaMemcpyPeerAsync(dst, dst_d, src, src_d, kProbeBytes, st);  // warmup
                cudaStreamSynchronize(st);
                auto t0 = std::chrono::steady_clock::now();
                constexpr int kIters = 4;
                for (int it = 0; it < kIters; ++it)
                    cudaMemcpyPeerAsync(dst, dst_d, src, src_d, kProbeBytes, st);
                cudaStreamSynchronize(st);
                double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                cudaStreamDestroy(st);
                return sec > 1e-6 ? ((double) (kProbeBytes * kIters) / 1e9) / sec : 0.0;
            };
            gbps_ab = measure(pb, b, pa, a);
            gbps_ba = measure(pa, a, pb, b);
        } else {
            cudaGetLastError();
        }
        if (pa) { ScopedDev on(a); cudaFree(pa); }
        if (pb) { ScopedDev on(b); cudaFree(pb); }
    }
    return true;
}
#endif

}  // namespace detail

inline bool p2p_verified(int src_dev, int dst_dev) {
    if (src_dev == dst_dev) return true;
    if (src_dev < 0 || dst_dev < 0 || src_dev >= detail::P2PRegistry::kMaxDev || dst_dev >= detail::P2PRegistry::kMaxDev)
        return false;
    auto& r = detail::p2p_reg();
    std::lock_guard<std::mutex> lk(r.mu);
    return r.ok[src_dev][dst_dev];
}

inline double p2p_bandwidth_gbps(int src_dev, int dst_dev) {
    if (src_dev < 0 || dst_dev < 0 || src_dev >= detail::P2PRegistry::kMaxDev || dst_dev >= detail::P2PRegistry::kMaxDev)
        return 0.0;
    auto& r = detail::p2p_reg();
    std::lock_guard<std::mutex> lk(r.mu);
    return r.gbps[src_dev][dst_dev];
}

inline P2PMatrix enable_p2p_matrix(const std::vector<int>& devs, bool probe_bw = true) {
    P2PMatrix m;
    m.devs = devs;
    const size_t n = devs.size();
    m.ok.assign(n, std::vector<bool>(n, false));
    m.gbps.assign(n, std::vector<double>(n, 0.0));
    for (size_t i = 0; i < n; ++i) m.ok[i][i] = true;

#if SLENDER_HAS_CUDA_P2P
    if (const char* np = std::getenv("SLENDER_NO_P2P"); np != nullptr && std::atoi(np) != 0) return m;
    if (const char* np = std::getenv("SLENDER_PEER_NO_P2P"); np != nullptr && std::atoi(np) != 0) return m;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            const int a = devs[i], b = devs[j];
            if (a == b || a < 0 || b < 0) continue;
            int cab = 0, cba = 0;
            cudaDeviceCanAccessPeer(&cab, a, b);
            cudaDeviceCanAccessPeer(&cba, b, a);
            if (!(cab && cba)) continue;
            cudaError_t ea, eb;
            { detail::ScopedDev on(a); ea = cudaDeviceEnablePeerAccess(b, 0); if (ea == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); ea = cudaSuccess; } }
            { detail::ScopedDev on(b); eb = cudaDeviceEnablePeerAccess(a, 0); if (eb == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); eb = cudaSuccess; } }
            if (ea != cudaSuccess || eb != cudaSuccess) {
                cudaGetLastError();
                continue;
            }
            double gab = 0.0, gba = 0.0;
            if (!detail::p2p_pair_verify_and_probe(a, b, probe_bw, gab, gba)) {
                { detail::ScopedDev on(a); cudaDeviceDisablePeerAccess(b); cudaGetLastError(); }
                { detail::ScopedDev on(b); cudaDeviceDisablePeerAccess(a); cudaGetLastError(); }
                std::fprintf(stderr, "slender p2p: GPU %d <-> GPU %d failed loopback integrity check; disabling P2P (host route)\n", a, b);
                continue;
            }
            m.ok[i][j] = m.ok[j][i] = true;
            m.gbps[i][j] = gab;
            m.gbps[j][i] = gba;
            if (a < detail::P2PRegistry::kMaxDev && b < detail::P2PRegistry::kMaxDev) {
                auto& r = detail::p2p_reg();
                std::lock_guard<std::mutex> lk(r.mu);
                r.ok[a][b] = r.ok[b][a] = true;
                r.gbps[a][b] = gab;
                r.gbps[b][a] = gba;
            }
        }
    }
#else
    (void) probe_bw;
#endif
    return m;
}

}  // namespace slender::core
