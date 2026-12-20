// tools/nc_pack_bank.cpp - standalone packer for the NemoChonk 4K-aligned routed-expert bank.
//
// Usage: nc_pack_bank <model_dir> <out_bank_path> [--force]
//
// Packs the 28 main MoE blocks (512 routed experts each, w1/w1_scale/w2/w2_scale in MXFP4 codes/scales) from the
// safetensors index/shards into the exact 47,915,728,896-byte (44.625 GiB, 4K-aligned) bank the engine reads through
// `SLENDER_NC_BANK`. The shards are mmapped by `NemochonkCheckpoint`; each tensor is written straight from its mapped
// bytes, so host RAM stays low (no full-shard or full-bank buffer is allocated). If the output file already exists with
// the exact expected size, packing is skipped unless `--force` is given.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

#include "models/nemochonk/nc_config.hpp"
#include "models/nemochonk/nc_expert_bank.hpp"
#include "models/nemochonk/nc_weights.hpp"

using slender::nemochonk::BlockDesc;
using slender::nemochonk::NemochonkCheckpoint;
using slender::nemochonk::NemochonkConfig;
using slender::nemochonk::kExpertsPerBlock;
using slender::nemochonk::kMoEBlockBytes;
using slender::nemochonk::kNumMoEBlocks;
using slender::nemochonk::kPackedBankBytes;

namespace {

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

int usage() {
    std::fprintf(stderr, "usage: nc_pack_bank <model_dir> <out_bank_path> [--force] [--layout raw|col4]\n");
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) return usage();
    const std::string model_dir = argv[1];
    const std::string out_path = argv[2];
    bool force = false;
    slender::nemochonk::ExpertBankLayout layout = slender::nemochonk::ExpertBankLayout::Raw;
    for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--force") {
            force = true;
        } else if (arg == "--layout" && i + 1 < argc) {
            const std::string lv = argv[++i];
            if (lv == "raw") {
                layout = slender::nemochonk::ExpertBankLayout::Raw;
            } else if (lv == "col4") {
                layout = slender::nemochonk::ExpertBankLayout::Col4;
            } else {
                std::fprintf(stderr, "nc_pack_bank: invalid --layout '%s' (expected raw or col4)\n", lv.c_str());
                return usage();
            }
        } else {
            std::fprintf(stderr, "nc_pack_bank: unknown argument: %s\n", arg.c_str());
            return usage();
        }
    }

    std::error_code ec;
    if (!std::filesystem::is_directory(model_dir, ec)) {
        std::fprintf(stderr, "nc_pack_bank: model directory not found: %s\n", model_dir.c_str());
        return 1;
    }

    // Existing complete bank: verify and skip. A partial/foreign-size file is overwritten below.
    if (!force && std::filesystem::is_regular_file(out_path, ec) && !ec) {
        const uint64_t existing = (uint64_t) std::filesystem::file_size(out_path, ec);
        if (!ec && existing == kPackedBankBytes) {
            std::string err;
            if (!slender::nemochonk::validate_expert_bank_size(existing, kNumMoEBlocks, err)) {
                std::fprintf(stderr, "nc_pack_bank: FAIL: %s\n", err.c_str());
                return 1;
            }
            std::printf("nc_pack_bank: %s already exists with the exact expected size %llu B (%d MoE blocks); "
                        "skipping pack (use --force to repack)\n",
                        out_path.c_str(), (unsigned long long) existing, kNumMoEBlocks);
            std::printf("nc_pack_bank: OK: %s: %llu bytes, 4K-aligned (%llu %% 4096 == %llu)\n", out_path.c_str(),
                        (unsigned long long) existing, (unsigned long long) existing,
                        (unsigned long long) (existing % 4096));
            return 0;
        }
        if (!ec) {
            std::printf("nc_pack_bank: existing %s is %llu bytes (expected %llu); repacking\n", out_path.c_str(),
                        (unsigned long long) existing, (unsigned long long) kPackedBankBytes);
        }
    }

    NemochonkConfig cfg;
    std::string err;
    const std::string params_path = (std::filesystem::path(model_dir) / "params.json").string();
    if (!slender::nemochonk::load_nemochonk_params(params_path, cfg, err)) {
        std::fprintf(stderr, "nc_pack_bank: FAIL: %s\n", err.c_str());
        return 1;
    }
    if (cfg.n_moe_blocks != kNumMoEBlocks || cfg.num_experts != kExpertsPerBlock) {
        std::fprintf(stderr,
                     "nc_pack_bank: FAIL: %s is not the full 95B geometry (n_moe_blocks %d/%d, num_experts %d/%d)\n",
                     model_dir.c_str(), cfg.n_moe_blocks, kNumMoEBlocks, cfg.num_experts, kExpertsPerBlock);
        return 1;
    }

    // MoE block ordinal -> mixer sublayer, for progress lines (the packer reads layers.<mixer_sublayer>.experts.*).
    std::vector<int> moe_sublayers;
    for (const BlockDesc& bd : cfg.blocks) {
        if (bd.is_moe()) moe_sublayers.push_back(bd.mixer_sublayer);
    }

    std::printf("nc_pack_bank: model  %s\n", model_dir.c_str());
    std::printf("nc_pack_bank: output %s\n", out_path.c_str());
    std::printf("nc_pack_bank: geometry: %d MoE blocks x %d experts, expert record %llu B, expected bank %llu B (%.3f GiB)\n",
                kNumMoEBlocks, kExpertsPerBlock, (unsigned long long) slender::nemochonk::kExpertRecordBytes,
                (unsigned long long) kPackedBankBytes, (double) kPackedBankBytes / (1024.0 * 1024.0 * 1024.0));
    std::fflush(stdout);

    const auto t0 = std::chrono::steady_clock::now();
    NemochonkCheckpoint checkpoint;
    std::printf("nc_pack_bank: opening safetensors index + shards (mmap, no payload copy)...\n");
    std::fflush(stdout);
    if (!checkpoint.open_dir(model_dir, err)) {
        std::fprintf(stderr, "nc_pack_bank: FAIL: %s\n", err.c_str());
        return 1;
    }
    std::printf("nc_pack_bank: index: %zu tensors across %zu shard(s)\n", checkpoint.weight_map().size(),
                checkpoint.shards().size());
    for (const auto& kv : checkpoint.shards()) {
        const uintmax_t bytes = std::filesystem::file_size(std::filesystem::path(model_dir) / kv.first, ec);
        if (ec) {
            std::printf("nc_pack_bank: shard %s (size unavailable: %s)\n", kv.first.c_str(), ec.message().c_str());
        } else {
            std::printf("nc_pack_bank: shard %s (%llu bytes)\n", kv.first.c_str(), (unsigned long long) bytes);
        }
    }

    const std::filesystem::path out_parent = std::filesystem::path(out_path).parent_path();
    if (!out_parent.empty()) {
        std::filesystem::create_directories(out_parent, ec);
        if (ec) {
            std::fprintf(stderr, "nc_pack_bank: FAIL: cannot create output directory %s: %s\n",
                         out_parent.string().c_str(), ec.message().c_str());
            return 1;
        }
    }

    std::printf("nc_pack_bank: packing 28 MoE blocks (layout=%s, streaming shard-backed tensors -> %s)...\n",
                (layout == slender::nemochonk::ExpertBankLayout::Col4) ? "col4" : "raw", out_path.c_str());
    std::fflush(stdout);
    const auto on_block = [&](int ordinal, int completed) {
        const double sec = seconds_since(t0);
        const double gib = (double) ((uint64_t) completed * kMoEBlockBytes) / (1024.0 * 1024.0 * 1024.0);
        const int sublayer = (ordinal >= 0 && ordinal < (int) moe_sublayers.size()) ? moe_sublayers[ordinal] : -1;
        std::printf("[pack] MoE block %2d/%d (ordinal %2d, layers.%d.experts.*, %d experts, %llu B/block): "
                    "%.2f GiB written, %.1f s elapsed, %.2f GiB/s\n",
                    completed, kNumMoEBlocks, ordinal, sublayer, kExpertsPerBlock, (unsigned long long) kMoEBlockBytes,
                    gib, sec, (sec > 0.0) ? gib / sec : 0.0);
        std::fflush(stdout);
    };

    if (!slender::nemochonk::pack_expert_bank(checkpoint, cfg, out_path, 0, kNumMoEBlocks, layout, err, on_block)) {
        std::fprintf(stderr, "nc_pack_bank: FAIL: %s\n", err.c_str());
        std::error_code rm_ec;
        std::filesystem::remove(out_path, rm_ec);
        if (!rm_ec) std::fprintf(stderr, "nc_pack_bank: removed partial output %s\n", out_path.c_str());
        return 1;
    }
    if (layout == slender::nemochonk::ExpertBankLayout::Col4) {
        if (!slender::nemochonk::write_expert_bank_meta(out_path, layout, kNumMoEBlocks, kExpertsPerBlock, err)) {
            std::fprintf(stderr, "nc_pack_bank: FAIL: %s\n", err.c_str());
            return 1;
        }
        std::printf("nc_pack_bank: OK: wrote sidecar %s.meta (layout=col4)\n", out_path.c_str());
    }
    const double pack_sec = seconds_since(t0);

    // Final validation: exact 47,915,728,896-byte size (28 full blocks) and 4K alignment.
    const uint64_t actual = (uint64_t) std::filesystem::file_size(out_path, ec);
    if (ec) {
        std::fprintf(stderr, "nc_pack_bank: FAIL: cannot stat output %s: %s\n", out_path.c_str(), ec.message().c_str());
        return 1;
    }
    if (!slender::nemochonk::validate_expert_bank_size(actual, kNumMoEBlocks, err)) {
        std::fprintf(stderr, "nc_pack_bank: FAIL: %s\n", err.c_str());
        return 1;
    }
    if (actual != kPackedBankBytes || actual % 4096 != 0) {
        std::fprintf(stderr, "nc_pack_bank: FAIL: output is %llu bytes, expected %llu and 4K-aligned\n",
                     (unsigned long long) actual, (unsigned long long) kPackedBankBytes);
        return 1;
    }
    const double pack_gib = (double) actual / (1024.0 * 1024.0 * 1024.0);
    std::printf("nc_pack_bank: OK: packed %s in %.2f s (%.2f GiB, %.2f GiB/s)\n", out_path.c_str(), pack_sec,
                pack_gib, (pack_sec > 0.0) ? pack_gib / pack_sec : 0.0);
    std::printf("nc_pack_bank: OK: size %llu B == expected %llu B, 4K-aligned (%llu %% 4096 == %llu)\n",
                (unsigned long long) actual, (unsigned long long) kPackedBankBytes, (unsigned long long) actual,
                (unsigned long long) (actual % 4096));
    return 0;
}
