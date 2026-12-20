// tests/platform/gpu_numa_test.cpp - Pure unit tests for GPU PCI-to-NUMA sysfs helpers (no GPU required).
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

#define SLENDER_GPU_NUMA_CPU_ONLY 1
#include "slender/platform/gpu_numa.hpp"
#include "slender/platform/test_temp.hpp"

using namespace slender::platform;
namespace fs = std::filesystem;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

static void write_text(const fs::path& p, const std::string& s) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p);
    f << s;
}

int main() {
    // 1. sysfs_pci_bdf normalization
    CHECK(sysfs_pci_bdf("00000000:3B:00.0") == "0000:3b:00.0");
    CHECK(sysfs_pci_bdf("0000:AF:00.0") == "0000:af:00.0");
    CHECK(sysfs_pci_bdf("  00000000:86:00.1 \n") == "0000:86:00.1");
    CHECK(sysfs_pci_bdf("0:01:00.0") == "0000:01:00.0");
    CHECK(sysfs_pci_bdf("00010000:3b:00.0") == "10000:3b:00.0");
    CHECK(sysfs_pci_bdf(nullptr).empty());
    CHECK(sysfs_pci_bdf("").empty());
    CHECK(sysfs_pci_bdf("invalid-bdf").empty());
    CHECK(sysfs_pci_bdf("0000:zz:00.0").empty());

    // 2. Synthetic sysfs PCI + NUMA topology (V100 on Socket 0, 2x P100 on Socket 1)
    const fs::path root = slender::test_util::unique_temp_path("slender_gpu_numa_test");
    std::error_code ec;
    fs::remove_all(root, ec);

    const fs::path pci_dir = root / "pci";
    const fs::path node_dir = root / "node";
    write_text(pci_dir / "0000:3b:00.0" / "numa_node", "0\n");
    write_text(pci_dir / "0000:86:00.0" / "numa_node", "1\n");
    write_text(pci_dir / "0000:af:00.0" / "numa_node", "1\n");
    write_text(pci_dir / "0000:01:00.0" / "numa_node", "-1\n");

    CHECK(pci_numa_node_at("00000000:3B:00.0", pci_dir.string()) == 0);
    CHECK(pci_numa_node_at("00000000:86:00.0", pci_dir.string()) == 1);
    CHECK(pci_numa_node_at("0000:af:00.0", pci_dir.string()) == 1);
    CHECK(pci_numa_node_at("0000:01:00.0", pci_dir.string()) == -1);
    CHECK(pci_numa_node_at("0000:ff:00.0", pci_dir.string()) == -1);
    CHECK(pci_numa_node_at("malformed", pci_dir.string()) == -1);

    // 3. NUMA CPU list and node count parsing
    write_text(node_dir / "online", "0-1\n");
    write_text(node_dir / "node0" / "cpulist", "0-17,36-53\n");
    write_text(node_dir / "node1" / "cpulist", "18-35,54-71\n");
    CHECK(first_cpu_of_numa_node_at(0, node_dir.string()) == 0);
    CHECK(first_cpu_of_numa_node_at(1, node_dir.string()) == 18);
    CHECK(first_cpu_of_numa_node_at(2, node_dir.string()) == -1);
    CHECK(first_cpu_of_numa_node_at(-1, node_dir.string()) == -1);
    CHECK(numa_cpu_node_count_at(node_dir.string()) == 2);

    // Non-contiguous range list in online
    write_text(node_dir / "online", "0,2-3\n");
    CHECK(numa_cpu_node_count_at(node_dir.string()) == 3);

    // Fallback when `online` file is absent: probe nodeK/cpulist
    fs::remove(node_dir / "online", ec);
    CHECK(numa_cpu_node_count_at(node_dir.string()) == 2);

    fs::remove_all(root, ec);
    if (failed == 0) std::printf("gpu_numa_test: ok\n");
    return failed ? 1 : 0;
}
