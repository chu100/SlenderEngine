// src/models/nemochonk/nc_expert_bank.hpp - 4K-aligned routed-expert bank for NemoChonk/MistralLarge5.
#pragma once

#include <cstdint>
#include <functional>
#include <string>

#include "nc_config.hpp"
#include "nc_weights.hpp"
#include "slender/platform/direct_file.hpp"

namespace slender::nemochonk {

inline constexpr uint64_t kExpertW1CodesBytes = 4096ull * 384ull;     // 1,572,864
inline constexpr uint64_t kExpertW1ScalesBytes = 4096ull * 24ull;     // 98,304
inline constexpr uint64_t kExpertW2CodesBytes = 768ull * 2048ull;     // 1,572,864
inline constexpr uint64_t kExpertW2ScalesBytes = 768ull * 128ull;     // 98,304
inline constexpr uint64_t kExpertRecordBytes =
    kExpertW1CodesBytes + kExpertW1ScalesBytes + kExpertW2CodesBytes + kExpertW2ScalesBytes;   // 3,342,336 = 816 * 4096
inline constexpr int kExpertsPerBlock = 512;
inline constexpr uint64_t kMoEBlockBytes = (uint64_t) kExpertsPerBlock * kExpertRecordBytes;   // 1,711,276,032
inline constexpr int kNumMoEBlocks = 28;
inline constexpr uint64_t kPackedBankBytes = (uint64_t) kNumMoEBlocks * kMoEBlockBytes;       // 47,915,728,896

static_assert(kExpertRecordBytes == 3342336ull, "expert record size");
static_assert(kExpertRecordBytes % 4096ull == 0, "expert record must be 4K-aligned");
static_assert(kMoEBlockBytes == 1711276032ull, "MoE block bank size");
static_assert(kPackedBankBytes == 47915728896ull, "28-block packed bank size");

struct ExpertRecordParts {
    uint64_t w1_codes = 0;
    uint64_t w1_scales = kExpertW1CodesBytes;
    uint64_t w2_codes = kExpertW1CodesBytes + kExpertW1ScalesBytes;
    uint64_t w2_scales = kExpertW1CodesBytes + kExpertW1ScalesBytes + kExpertW2CodesBytes;
    uint64_t total = kExpertRecordBytes;
};

constexpr ExpertRecordParts expert_record_parts() { return ExpertRecordParts{}; }

/// Byte offset of routed expert `expert` (0..511) in MoE block ordinal `moe_block_ordinal` (0..27). Throws
/// std::out_of_range for an out-of-range index.
uint64_t expert_record_offset(int moe_block_ordinal, int expert);

/// Validates a complete bank size for `num_moe_blocks` full 512-expert blocks.
bool validate_expert_bank_size(uint64_t bytes, int num_moe_blocks, std::string& err);

/// DirectFile-backed reader over a bank laid out as
/// `[w1 codes][w1 scales][w2 codes][w2 scales]` per expert, expert-major, MoE-block-major.
class ExpertBank {
public:
    ExpertBank() = default;
    ~ExpertBank() = default;
    ExpertBank(const ExpertBank&) = delete;
    ExpertBank& operator=(const ExpertBank&) = delete;

    /// Opens a bank expected to hold `num_moe_blocks` full blocks and checks its exact size.
    bool open(const std::string& path, int num_moe_blocks, std::string& err);
    /// Opens a bank with an explicit record count (synthetic fixtures or a prefix bank).
    bool open_records(const std::string& path, uint64_t expected_records, std::string& err);
    void close();
    bool is_open() const { return open_; }
    uint64_t size() const { return size_; }
    uint64_t records() const { return records_; }

    /// Reads one full 4K-aligned expert record into a 4K-aligned buffer.
    bool read_record(uint64_t record, uint8_t* dst, std::string& err);
    /// Reads an aligned byte range of the bank (offset, length and dst must be 4K multiples/aligned).
    bool read_at(uint64_t offset, uint64_t length, uint8_t* dst, std::string& err);

private:
    slender::platform::DirectFile file_;
    uint64_t size_ = 0;
    uint64_t records_ = 0;
    bool open_ = false;
};

/// Opt-in thin-pack helper: reads one routed expert's 4 MXFP4 tensors directly from the HF safetensors shards into
/// `dst` laid out as `[w1 codes][w1 scales][w2 codes][w2 scales]`.  Works for both the full 95B record (3,342,336 B)
/// and smaller synthetic configs.  Keeps `nc_experts.bank` as the fast NVMe / dual-SSD path.
bool read_expert_from_safetensors(const NemochonkCheckpoint& checkpoint, const NemochonkConfig& cfg,
                                  int moe_block_ordinal, int expert, uint8_t* dst, uint64_t dst_bytes,
                                  std::string& err);

enum class ExpertBankLayout {
    Raw,   ///< Legacy row-major interleaved MXFP4 `[w1 codes][w1 scales][w2 codes][w2 scales]`.
    Col4,  ///< CodeStrips Col4Interleaved `[w1 col4][w2 col4]` (same exact 3,342,336 B record size).
};

/// Writes `<bank_path>.meta` sidecar JSON identifying layout without adding a header inside 4K records.
bool write_expert_bank_meta(const std::string& bank_path, ExpertBankLayout layout, int num_moe_blocks,
                            int experts_per_block, std::string& err);

/// Reads `<bank_path>.meta` if present; returns true and sets `out_layout` if a valid sidecar was parsed,
/// otherwise leaves `out_layout = ExpertBankLayout::Raw` and returns false.
bool read_expert_bank_meta_layout(const std::string& bank_path, ExpertBankLayout& out_layout);

/// Packs MoE blocks [first_moe_block, first_moe_block + moe_block_count) from the safetensors index/shards into a
/// 4K-aligned bank file with the requested layout. The tensor shapes/dtypes are checked before each record is written.
/// If `on_block` is set, it is called after each MoE block has been written as `on_block(moe_block_ordinal, completed_blocks)`.
bool pack_expert_bank(const NemochonkCheckpoint& checkpoint, const NemochonkConfig& cfg, const std::string& out_path,
                      int first_moe_block, int moe_block_count, ExpertBankLayout layout, std::string& err,
                      const std::function<void(int, int)>& on_block = {});

/// Packs MoE blocks [first_moe_block, first_moe_block + moe_block_count) using the default Raw layout.
bool pack_expert_bank(const NemochonkCheckpoint& checkpoint, const NemochonkConfig& cfg, const std::string& out_path,
                      int first_moe_block, int moe_block_count, std::string& err,
                      const std::function<void(int, int)>& on_block = {});

/// Opens `<checkpoint_dir>`'s params.json + index/shards and packs all 28 main MoE blocks.
bool pack_expert_bank(const std::string& checkpoint_dir, const std::string& out_path, std::string& err);

}  // namespace slender::nemochonk
