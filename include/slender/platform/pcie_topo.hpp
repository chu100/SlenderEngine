#pragma once
// include/slender/platform/pcie_topo.hpp - Zero-CUDA-init Linux sysfs PCIe topology resolver
// for multi-GPU --tp auto-selection (PIX pair for TP2) and canonical 2x2 PIX ordering (TP4).
// Strictly a no-op on Windows, macOS/Metal, and HIP builds.

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if defined(__linux__) && !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
#  include <dirent.h>
#  include <limits.h>
#  include <unistd.h>
#  define SLENDER_PCIE_TOPO_LINUX_CUDA 1
#else
#  define SLENDER_PCIE_TOPO_LINUX_CUDA 0
#endif

namespace slender::platform {

struct PcieGpuEntry {
    int ordinal = -1;               // CUDA PCI_BUS_ID ordinal (0..N-1)
    std::string bdf;                // Normalized lowercase dddd:bb:dd.f
    std::string real_path;          // Canonical /sys/devices/... path
    std::vector<std::string> chain; // Path components from /sys/devices/... up to BDF
    std::string host_bridge;        // e.g. "pci0000:00"
    int numa_node = -1;
    uint32_t domain = 0;
    uint32_t bus = 0;
    uint32_t dev = 0;
    uint32_t fn = 0;
};

#if SLENDER_PCIE_TOPO_LINUX_CUDA

namespace detail {

inline bool parse_bdf_tuple(const std::string& raw, uint32_t& dom, uint32_t& bus, uint32_t& dev, uint32_t& fn, std::string& norm) {
    std::string s = raw;
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    unsigned int d = 0, b = 0, dv = 0, f = 0;
    int n_consumed = 0;
    if (std::sscanf(s.c_str(), "%x:%x:%x.%x%n", &d, &b, &dv, &f, &n_consumed) != 4 ||
        static_cast<size_t>(n_consumed) != s.size()) {
        return false;
    }
    dom = d;
    bus = b;
    dev = dv;
    fn = f;
    char buf[32];
    std::snprintf(buf, sizeof buf, "%04x:%02x:%02x.%x", dom, bus, dev, fn);
    norm = buf;
    return true;
}

inline std::string read_small_file(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open()) return {};
    std::string s;
    std::getline(f, s);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    size_t i = 0;
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    return s.substr(i);
}

inline std::vector<std::string> split_path(const std::string& p) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos < p.size()) {
        while (pos < p.size() && p[pos] == '/') ++pos;
        if (pos >= p.size()) break;
        const size_t next = p.find('/', pos);
        if (next == std::string::npos) {
            out.push_back(p.substr(pos));
            break;
        }
        out.push_back(p.substr(pos, next - pos));
        pos = next + 1;
    }
    return out;
}

inline bool build_gpu_entry(const std::string& raw_bdf, PcieGpuEntry& out) {
    uint32_t dom = 0, bus = 0, dev = 0, fn = 0;
    std::string norm;
    if (!parse_bdf_tuple(raw_bdf, dom, bus, dev, fn, norm)) return false;

    const std::string sys_path = "/sys/bus/pci/devices/" + norm;
    char resolved[PATH_MAX] = {};
    if (::realpath(sys_path.c_str(), resolved) == nullptr) return false;

    out = PcieGpuEntry{};
    out.bdf = norm;
    out.real_path = resolved;
    out.chain = split_path(out.real_path);
    out.domain = dom;
    out.bus = bus;
    out.dev = dev;
    out.fn = fn;
    for (const std::string& seg : out.chain) {
        if (seg.rfind("pci", 0) == 0) {
            out.host_bridge = seg;
            break;
        }
    }
    const std::string ns = read_small_file(sys_path + "/numa_node");
    if (!ns.empty()) {
        char* end = nullptr;
        const long v = std::strtol(ns.c_str(), &end, 10);
        if (end != ns.c_str() && *end == '\0' && v >= 0) out.numa_node = static_cast<int>(v);
    }
    return true;
}

}  // namespace detail

/// Discover all active NVIDIA GPUs on Linux via procfs/sysfs WITHOUT initializing CUDA,
/// ordered identically to CUDA_DEVICE_ORDER=PCI_BUS_ID.
inline std::vector<PcieGpuEntry> discover_nvidia_gpus_sysfs() {
    std::vector<PcieGpuEntry> gpus;

    // 1. Primary: /proc/driver/nvidia/gpus/ lists every active GPU bound to the NVIDIA driver.
    if (DIR* d = ::opendir("/proc/driver/nvidia/gpus")) {
        while (const dirent* ent = ::readdir(d)) {
            if (ent->d_name[0] == '.') continue;
            PcieGpuEntry e;
            if (detail::build_gpu_entry(ent->d_name, e)) {
                gpus.push_back(std::move(e));
            }
        }
        ::closedir(d);
    }

    // 2. Fallback (e.g. restricted container without /proc/driver/nvidia): scan /sys/bus/pci/devices.
    if (gpus.empty()) {
        if (DIR* d = ::opendir("/sys/bus/pci/devices")) {
            while (const dirent* ent = ::readdir(d)) {
                if (ent->d_name[0] == '.') continue;
                const std::string dir = std::string("/sys/bus/pci/devices/") + ent->d_name;
                const std::string vendor = detail::read_small_file(dir + "/vendor");
                if (vendor != "0x10de" && vendor != "0x10DE") continue;
                const std::string cls = detail::read_small_file(dir + "/class");
                // VGA controller (0x0300xx) or 3D controller (0x0302xx)
                if (cls.size() < 6) continue;
                const bool is_gpu = (cls.compare(0, 6, "0x0300") == 0 || cls.compare(0, 6, "0x0302") == 0);
                if (!is_gpu) continue;
                // If driver link is readable, skip devices bound to non-nvidia drivers (e.g. vfio-pci).
                char drv_link[PATH_MAX] = {};
                const ssize_t n = ::readlink((dir + "/driver").c_str(), drv_link, sizeof(drv_link) - 1);
                if (n > 0) {
                    drv_link[n] = '\0';
                    const std::string ds(drv_link);
                    const size_t slash = ds.rfind('/');
                    const std::string drv_name = (slash == std::string::npos) ? ds : ds.substr(slash + 1);
                    if (drv_name != "nvidia") continue;
                }
                PcieGpuEntry e;
                if (detail::build_gpu_entry(ent->d_name, e)) {
                    gpus.push_back(std::move(e));
                }
            }
            ::closedir(d);
        }
    }

    std::sort(gpus.begin(), gpus.end(), [](const PcieGpuEntry& a, const PcieGpuEntry& b) {
        if (a.domain != b.domain) return a.domain < b.domain;
        if (a.bus != b.bus) return a.bus < b.bus;
        if (a.dev != b.dev) return a.dev < b.dev;
        return a.fn < b.fn;
    });
    for (size_t i = 0; i < gpus.size(); ++i) {
        gpus[i].ordinal = static_cast<int>(i);
    }
    return gpus;
}

/// PCIe tree hop distance between two GPUs (lower = closer).
/// Same switch (PIX): ~4; multi-switch under same root port (PXB): ~8;
/// different root port on same host bridge (PHB): +100; different host bridge / NUMA: +200..+1200.
inline int pcie_topo_distance(const PcieGpuEntry& a, const PcieGpuEntry& b) {
    if (a.bdf == b.bdf) return 0;
    size_t lca = 0;
    const size_t lim = (std::min)(a.chain.size(), b.chain.size());
    while (lca < lim && a.chain[lca] == b.chain[lca]) ++lca;

    const int hops = static_cast<int>((a.chain.size() - lca) + (b.chain.size() - lca));
    int penalty = 0;
    if (a.numa_node >= 0 && b.numa_node >= 0 && a.numa_node != b.numa_node) {
        penalty += 1000;
    }
    if (a.host_bridge != b.host_bridge) {
        penalty += 200;
    } else if (lca > 0 && a.chain[lca - 1] == a.host_bridge) {
        // LCA is the PCI host bridge itself -> different root ports (PHB).
        penalty += 100;
    }
    return hops + penalty;
}

/// True iff two GPUs share an upstream PCIe switch below the host bridge (PIX: single switch hop).
inline bool pcie_is_pix_pair(const PcieGpuEntry& a, const PcieGpuEntry& b) {
    if (a.bdf == b.bdf || a.host_bridge.empty() || a.host_bridge != b.host_bridge) return false;
    size_t lca = 0;
    const size_t lim = (std::min)(a.chain.size(), b.chain.size());
    while (lca < lim && a.chain[lca] == b.chain[lca]) ++lca;
    if (lca == 0 || a.chain[lca - 1] == a.host_bridge) return false;
    // Direct upstream switch port: each GPU is 2 steps below the switch upstream port (GPU -> downstream port -> switch).
    const size_t da = a.chain.size() - lca;
    const size_t db = b.chain.size() - lca;
    return (da <= 2 && db <= 2);
}

/// Pick the closest pair (preferring PIX, lowest ordinals on tie) from `candidates` for --tp 2.
/// Returns true and writes 2 ordinals to `out_pair` when a selection is made.
inline bool select_tp2_pix_pair(const std::vector<PcieGpuEntry>& all_gpus,
                                const std::vector<int>& candidates,
                                std::vector<int>& out_pair,
                                bool& out_is_pix) {
    out_pair.clear();
    out_is_pix = false;
    if (candidates.size() < 2) return false;
    for (int id : candidates) {
        if (id < 0 || static_cast<size_t>(id) >= all_gpus.size()) return false;
    }
    int best_dist = INT_MAX;
    int best_a = -1, best_b = -1;
    bool best_pix = false;
    for (size_t i = 0; i < candidates.size(); ++i) {
        for (size_t j = i + 1; j < candidates.size(); ++j) {
            const int ga = candidates[i];
            const int gb = candidates[j];
            const int d = pcie_topo_distance(all_gpus[static_cast<size_t>(ga)], all_gpus[static_cast<size_t>(gb)]);
            const bool pix = pcie_is_pix_pair(all_gpus[static_cast<size_t>(ga)], all_gpus[static_cast<size_t>(gb)]);
            if (d < best_dist || (d == best_dist && pix && !best_pix)) {
                best_dist = d;
                best_a = ga;
                best_b = gb;
                best_pix = pix;
            }
        }
    }
    if (best_a < 0 || best_b < 0) return false;
    if (best_a > best_b) std::swap(best_a, best_b);
    out_pair = {best_a, best_b};
    out_is_pix = best_pix;
    return true;
}

/// Canonically reorder 4 GPUs into [p0, p1, q0, q1] where (p0, p1) and (q0, q1) are the two
/// closest (PIX) pairs, with p0 < p1, q0 < q1, p0 < q0.
/// Returns true iff a genuine 2x2 PIX/clustered pairing is detected (strictly closer intra-pair than cross-pair).
inline bool canonicalize_tp4_pix_order(const std::vector<PcieGpuEntry>& all_gpus,
                                       const std::vector<int>& in4,
                                       std::vector<int>& out4) {
    out4.clear();
    if (in4.size() != 4) return false;
    for (int id : in4) {
        if (id < 0 || static_cast<size_t>(id) >= all_gpus.size()) return false;
    }
    static constexpr int kMatch[3][4] = {{0, 1, 2, 3}, {0, 2, 1, 3}, {0, 3, 1, 2}};
    int best_m = -1;
    int best_intra = INT_MAX;
    int best_cross = -1;
    for (int m = 0; m < 3; ++m) {
        const int i0 = in4[static_cast<size_t>(kMatch[m][0])];
        const int i1 = in4[static_cast<size_t>(kMatch[m][1])];
        const int j0 = in4[static_cast<size_t>(kMatch[m][2])];
        const int j1 = in4[static_cast<size_t>(kMatch[m][3])];
        const int d01 = pcie_topo_distance(all_gpus[static_cast<size_t>(i0)], all_gpus[static_cast<size_t>(i1)]);
        const int d23 = pcie_topo_distance(all_gpus[static_cast<size_t>(j0)], all_gpus[static_cast<size_t>(j1)]);
        const int intra_max = (std::max)(d01, d23);
        const int cross_min = (std::min)(
            (std::min)(pcie_topo_distance(all_gpus[static_cast<size_t>(i0)], all_gpus[static_cast<size_t>(j0)]),
                       pcie_topo_distance(all_gpus[static_cast<size_t>(i0)], all_gpus[static_cast<size_t>(j1)])),
            (std::min)(pcie_topo_distance(all_gpus[static_cast<size_t>(i1)], all_gpus[static_cast<size_t>(j0)]),
                       pcie_topo_distance(all_gpus[static_cast<size_t>(i1)], all_gpus[static_cast<size_t>(j1)])));
        if (intra_max < cross_min) {
            const int intra_sum = d01 + d23;
            if (intra_sum < best_intra || (intra_sum == best_intra && cross_min > best_cross)) {
                best_intra = intra_sum;
                best_cross = cross_min;
                best_m = m;
            }
        }
    }
    if (best_m < 0) return false;
    int p0 = in4[static_cast<size_t>(kMatch[best_m][0])];
    int p1 = in4[static_cast<size_t>(kMatch[best_m][1])];
    int q0 = in4[static_cast<size_t>(kMatch[best_m][2])];
    int q1 = in4[static_cast<size_t>(kMatch[best_m][3])];
    if (p0 > p1) std::swap(p0, p1);
    if (q0 > q1) std::swap(q0, q1);
    if (p0 > q0) {
        std::swap(p0, q0);
        std::swap(p1, q1);
    }
    out4 = {p0, p1, q0, q1};
    return true;
}

#else

inline std::vector<PcieGpuEntry> discover_nvidia_gpus_sysfs() { return {}; }
inline int pcie_topo_distance(const PcieGpuEntry&, const PcieGpuEntry&) { return INT_MAX; }
inline bool pcie_is_pix_pair(const PcieGpuEntry&, const PcieGpuEntry&) { return false; }
inline bool select_tp2_pix_pair(const std::vector<PcieGpuEntry>&, const std::vector<int>&, std::vector<int>&, bool& out_is_pix) {
    out_is_pix = false;
    return false;
}
inline bool canonicalize_tp4_pix_order(const std::vector<PcieGpuEntry>&, const std::vector<int>&, std::vector<int>&) {
    return false;
}

#endif  // SLENDER_PCIE_TOPO_LINUX_CUDA

}  // namespace slender::platform
