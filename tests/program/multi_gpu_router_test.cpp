// tests/program/multi_gpu_router_test.cpp - CPU unit tests for `--tp auto` router (multi_gpu_router.hpp).
#include "slender/program/multi_gpu_router.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

using namespace slender::program::multi_gpu;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_fail;
}

constexpr uint64_t GiB = 1ull << 30;

GpuInfo gpu(int dev, int cc, double bw_gbps, double total_gib, double free_gib) {
    GpuInfo g;
    g.dev = dev;
    g.cc = cc;
    g.bw_gbps = bw_gbps;
    g.total_vram = (uint64_t) (total_gib * (double) GiB);
    g.free_vram = (uint64_t) (free_gib * (double) GiB);
    return g;
}

}  // namespace

int main() {
    // Pair 1: RTX 5060 Ti (16 GB, 448 GB/s, sm_120) + RTX 3060 (12 GB, 360 GB/s, sm_86) on Qwen4 Q4_K_M (~18 GB sharded)
    {
        RouteInput in;
        in.gpus = {gpu(0, 120, 448.0, 16.0, 15.2), gpu(1, 86, 360.0, 12.0, 11.4)};
        in.has_split_binary = true;
        in.routed_quant_supported = true;
        in.supported_ncards = {2, 4};
        in.sharded_bytes = (uint64_t) (18.0 * (double) GiB);
        in.fixed_per_card = (uint64_t) (2.0 * (double) GiB);
        const auto d = route_multi_gpu(in);
        check(d.mode == RouteMode::WeightedTP, "5060 Ti + 3060 selects WeightedTP: " + d.reason);
        check(d.tp_weights.size() == 2 && d.tp_weights[0] > 0.54 && d.tp_weights[0] < 0.57,
              "5060 Ti + 3060 weights ~55.4/44.6");
    }

    // Pair 2a: RTX 3060 Ti (8 GB, 448 GB/s, sm_86) + RTX 4060 (8 GB, 272 GB/s, sm_89) on fitting model (~9 GB sharded)
    {
        RouteInput in;
        in.gpus = {gpu(0, 86, 448.0, 8.0, 7.6), gpu(1, 89, 272.0, 8.0, 7.6)};
        in.has_split_binary = true;
        in.routed_quant_supported = true;
        in.supported_ncards = {2, 4};
        in.sharded_bytes = (uint64_t) (8.5 * (double) GiB);
        in.fixed_per_card = (uint64_t) (1.2 * (double) GiB);
        const auto d = route_multi_gpu(in);
        check(d.mode == RouteMode::WeightedTP, "3060 Ti + 4060 fitting model selects WeightedTP: " + d.reason);
        check(d.tp_weights.size() == 2 && d.tp_weights[0] > 0.58 && d.tp_weights[0] <= 0.63,
              "3060 Ti + 4060 weights ~61/39");
    }

    // Pair 2b: RTX 3060 Ti (8 GB) + RTX 4060 (8 GB) on Qwen4 35B Q4_K_M (18 GB sharded -> does not fit 16 GB total)
    {
        RouteInput in;
        in.gpus = {gpu(0, 86, 448.0, 8.0, 7.5), gpu(1, 89, 272.0, 8.0, 7.5)};
        in.has_split_binary = true;
        in.routed_quant_supported = true;
        in.supported_ncards = {2, 4};
        in.sharded_bytes = (uint64_t) (18.0 * (double) GiB);
        in.fixed_per_card = (uint64_t) (2.0 * (double) GiB);
        const auto d = route_multi_gpu(in);
        check(d.mode == RouteMode::LayerSplit, "3060 Ti + 4060 on 18 GB sharded falls back to LayerSplit: " + d.reason);
    }

    // Pair 3: RTX 5090 (32 GB, 1792 GB/s, sm_120) + RTX 3060 (12 GB, 360 GB/s, sm_86) -> BW ratio 4.98x > 2.2x
    {
        RouteInput in;
        in.gpus = {gpu(0, 120, 1792.0, 32.0, 30.0), gpu(1, 86, 360.0, 12.0, 11.4)};
        in.has_split_binary = true;
        in.routed_quant_supported = true;
        in.supported_ncards = {2, 4};
        in.sharded_bytes = (uint64_t) (18.0 * (double) GiB);
        in.fixed_per_card = (uint64_t) (2.0 * (double) GiB);
        const auto d = route_multi_gpu(in);
        check(d.mode == RouteMode::LayerSplit, "5090 + 3060 (4.98x BW ratio) selects LayerSplit: " + d.reason);
        check(d.reason.find("BW ratio") != std::string::npos, "5090 + 3060 reason mentions BW ratio: " + d.reason);
    }

    // Pair 4: RTX 5060 Ti (16 GB, 448 GB/s, sm_120) + GTX 1080 Ti (11 GB, 484 GB/s, sm_61) -> sm_61 < sm_75
    {
        RouteInput in;
        in.gpus = {gpu(0, 120, 448.0, 16.0, 15.0), gpu(1, 61, 484.0, 11.0, 10.5)};
        in.has_split_binary = true;
        in.routed_quant_supported = true;
        in.supported_ncards = {2, 4};
        in.sharded_bytes = (uint64_t) (18.0 * (double) GiB);
        in.fixed_per_card = (uint64_t) (2.0 * (double) GiB);
        const auto d = route_multi_gpu(in);
        check(d.mode == RouteMode::LayerSplit, "5060 Ti + 1080 Ti (sm_61) selects LayerSplit: " + d.reason);
        check(d.reason.find("sm_61") != std::string::npos, "sm_61 reason names compute capability: " + d.reason);
    }

    // Symmetric 2x 5060 Ti -> WeightedTP with exact [0.5, 0.5] deadband
    {
        RouteInput in;
        in.gpus = {gpu(0, 120, 448.0, 16.0, 15.0), gpu(1, 120, 450.0, 16.0, 15.0)};
        in.has_split_binary = true;
        in.routed_quant_supported = true;
        in.supported_ncards = {2, 4};
        in.sharded_bytes = (uint64_t) (18.0 * (double) GiB);
        in.fixed_per_card = (uint64_t) (2.0 * (double) GiB);
        const auto d = route_multi_gpu(in);
        check(d.mode == RouteMode::WeightedTP, "2x 5060 Ti selects WeightedTP");
        check(d.tp_weights.size() == 2 && std::fabs(d.tp_weights[0] - 0.5) < 1e-9 && std::fabs(d.tp_weights[1] - 0.5) < 1e-9,
              "2x 5060 Ti snaps to uniform 0.5/0.5");
    }

    // Missing split binary -> LayerSplit
    {
        RouteInput in;
        in.gpus = {gpu(0, 120, 448.0, 16.0, 15.0), gpu(1, 86, 360.0, 12.0, 11.4)};
        in.has_split_binary = false;
        in.routed_quant_supported = true;
        in.supported_ncards = {2, 4};
        const auto d = route_multi_gpu(in);
        check(d.mode == RouteMode::LayerSplit, "missing split binary selects LayerSplit");
    }

    // Unsupported quant -> LayerSplit
    {
        RouteInput in;
        in.gpus = {gpu(0, 120, 448.0, 16.0, 15.0), gpu(1, 86, 360.0, 12.0, 11.4)};
        in.has_split_binary = true;
        in.routed_quant_supported = false;
        in.supported_ncards = {2, 4};
        const auto d = route_multi_gpu(in);
        check(d.mode == RouteMode::LayerSplit, "unsupported quant selects LayerSplit");
    }

    // Unsupported card count (3 cards on Qwen4) -> LayerSplit
    {
        RouteInput in;
        in.gpus = {gpu(0, 120, 448.0, 16.0, 15.0), gpu(1, 120, 448.0, 16.0, 15.0), gpu(2, 120, 448.0, 16.0, 15.0)};
        in.has_split_binary = true;
        in.routed_quant_supported = true;
        in.supported_ncards = {2, 4};
        const auto d = route_multi_gpu(in);
        check(d.mode == RouteMode::LayerSplit, "3 GPUs on Qwen4 selects LayerSplit");
    }

    if (g_fail == 0) std::printf("multi_gpu_router_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
