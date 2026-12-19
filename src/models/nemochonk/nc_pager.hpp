// src/models/nemochonk/nc_pager.hpp - native NVMe -> bounded pinned RAM -> fixed VRAM expert pager (Day-0).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "nc_config.hpp"

namespace strata::nemochonk {

/// Byte layout of one routed-expert record in the 4K-aligned bank:
/// `[w1 codes][w1 E8M0 scales][w2 codes][w2 E8M0 scales]` (adjacent low-nibble-first MXFP4).
struct NcExpertLayout {
    int num_experts = 0;
    int hidden = 0;   ///< expert_hidden_dim (w1 rows, w2 cols)
    int latent = 0;   ///< expert_latent_dim (w1 cols, w2 rows)
    uint64_t w1_codes_bytes = 0;
    uint64_t w1_scales_bytes = 0;
    uint64_t w2_codes_bytes = 0;
    uint64_t w2_scales_bytes = 0;
    uint64_t record_bytes = 0;
};

NcExpertLayout make_expert_layout(const NemochonkConfig& cfg);

/// Synchronous, deterministic expert-record reader.  Records stream from the bank with unbuffered DirectFile reads
/// into a bounded pinned host cache (0 bytes = pure cold NVMe streaming through a single pinned staging record) and
/// are copied into a ring of fixed VRAM staging slots.  The bytes handed to the device are the same in both modes,
/// so a cold read and a RAM hit are bitwise identical.
class NcExpertPager {
public:
    NcExpertPager();
    ~NcExpertPager();
    NcExpertPager(const NcExpertPager&) = delete;
    NcExpertPager& operator=(const NcExpertPager&) = delete;

    /// `ram_cache_bytes` budgets the pinned cache (never exceeded); 0 disables it.  `vram_slots` >= 1.
    bool open(const std::string& bank_path, const NcExpertLayout& layout, int num_moe_blocks, size_t ram_cache_bytes,
              int vram_slots, std::string& err);
    /// Loads record (moe_block, expert) into the next VRAM staging slot and returns its device pointer.
    bool fetch(int moe_block, int expert, const uint8_t** device_record, std::string& err);
    void close();
    bool is_open() const;
    const NcExpertLayout& layout() const;
    int vram_slots() const;
    size_t ram_slots() const;
    uint64_t nvme_reads() const;
    uint64_t ram_hits() const;
    uint64_t records_fetched() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::nemochonk
