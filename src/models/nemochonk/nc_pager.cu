// src/models/nemochonk/nc_pager.cu - the 3-tier native expert pager: bank file(s) -> pinned RAM -> VRAM slots.
//
// Dual-drive mode: with a second bank path, even expert ids are read from the first bank (drive 0) and odd expert
// ids from the second bank (drive 1).  Both banks must be full copies of the same bank (same size, same bytes); the
// second bank is validated at open and a missing/wrong-size second bank fails loudly, never falling back silently.
#include "nc_pager.hpp"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <cuda_runtime.h>

#include "slender/platform/direct_file.hpp"

namespace slender::nemochonk {

NcExpertLayout make_expert_layout(const NemochonkConfig& cfg) {
    NcExpertLayout l;
    l.num_experts = cfg.num_experts;
    l.hidden = cfg.expert_hidden_dim;
    l.latent = cfg.expert_latent_dim;
    l.w1_codes_bytes = (uint64_t) l.hidden * (uint64_t) l.latent / 2;
    l.w1_scales_bytes = (uint64_t) l.hidden * (uint64_t) (l.latent / 32);
    l.w2_codes_bytes = (uint64_t) l.latent * (uint64_t) l.hidden / 2;
    l.w2_scales_bytes = (uint64_t) l.latent * (uint64_t) (l.hidden / 32);
    l.record_bytes = l.w1_codes_bytes + l.w1_scales_bytes + l.w2_codes_bytes + l.w2_scales_bytes;
    return l;
}

namespace {

/// Registers a 4K-aligned host buffer with CUDA for pinned I/O.  On failure returns false with an actionable error:
/// the RAM cache message names both budget controls and the 0 / pure-SSD escape hatch; the staging-record message
/// explains that the one-record buffer is always pinned and cannot be turned off.
bool pin_host_region(void* base, size_t bytes, bool ram_cache, std::string& err) {
    const cudaError_t reg = cudaHostRegister(base, bytes, cudaHostRegisterDefault);
    if (reg == cudaSuccess) return true;
    if (ram_cache) {
        err = "NEMOCHONK pager: cudaHostRegister failed for the " + std::to_string(bytes) + "-byte RAM cache (" +
              cudaGetErrorString(reg) + "); lower --ram-cache-gib / SLENDER_NC_RAM_CACHE_GIB (or set it to 0 for pure "
              "SSD streaming) and retry";
    } else {
        err = "NEMOCHONK pager: cudaHostRegister failed for the " + std::to_string(bytes) +
              "-byte pinned staging record (" + cudaGetErrorString(reg) +
              "); the 1-record staging buffer is always pinned, even with --ram-cache-gib 0 / "
              "SLENDER_NC_RAM_CACHE_GIB=0, so free host RAM (close other memory-heavy programs) and retry";
    }
    return false;
}

}  // namespace

struct NcExpertPager::Impl {
    slender::platform::DirectFile file;     // drive 0: even expert ids
    slender::platform::DirectFile file2;    // drive 1: odd expert ids; opened only when a second bank is configured
    bool dual = false;
    NcExpertLayout layout;
    int num_moe_blocks = 0;
    uint64_t total_records = 0;

    // pinned host cache / staging (page-aligned, registered with CUDA)
    void* ram_base = nullptr;
    size_t ram_bytes = 0;
    int ram_slots = 0;
    std::vector<int64_t> slot_key;
    std::unordered_map<int64_t, int> key_slot;
    int next_slot = 0;
    int evict_cursor = 0;
    void* staging_base = nullptr;

    // fixed VRAM staging slots
    uint8_t* vram_base = nullptr;
    int vram_slots = 0;
    uint64_t vram_counter = 0;

    uint64_t nvme_reads = 0;
    uint64_t ram_hits = 0;
    uint64_t records_fetched = 0;
    const uint8_t* last_host_src = nullptr;
    bool open = false;

    /// Reads `record` into `dst`, choosing the drive from `expert`: even expert ids -> first bank (drive 0), odd
    /// expert ids -> second bank (drive 1) when dual-drive is configured.  Both banks share the same layout and
    /// byte offsets, so the offset is identical on either drive.
    bool read_record(uint64_t record, int expert, uint8_t* dst, std::string& err) {
        slender::platform::DirectFile& src = (dual && (expert & 1) != 0) ? file2 : file;
        const uint64_t offset = record * layout.record_bytes;
        if (!src.submit(offset, dst, (uint32_t) layout.record_bytes, 0, err)) return false;
        slender::platform::Completion c;
        while (true) {
            const int got = src.wait(&c, 1, -1);
            if (got > 0) break;
            if (got < 0) {
                err = "NEMOCHONK pager: DirectFile wait failed";
                return false;
            }
        }
        if (!c.ok || c.bytes != (uint32_t) layout.record_bytes) {
            err = "NEMOCHONK pager: short or failed DirectFile read";
            return false;
        }
        ++nvme_reads;
        return true;
    }

    void release() {
        if (vram_base != nullptr) {
            cudaFree(vram_base);
            vram_base = nullptr;
        }
        if (staging_base != nullptr) {
            cudaHostUnregister(staging_base);
            slender::platform::DirectFile::free_aligned(staging_base);
            staging_base = nullptr;
        }
        if (ram_base != nullptr) {
            cudaHostUnregister(ram_base);
            slender::platform::DirectFile::free_aligned(ram_base);
            ram_base = nullptr;
        }
        ram_slots = 0;
        ram_bytes = 0;
        slot_key.clear();
        key_slot.clear();
        next_slot = 0;
        evict_cursor = 0;
        vram_slots = 0;
        vram_counter = 0;
        last_host_src = nullptr;
        open = false;
        dual = false;
        file.close();
        file2.close();
    }
};

NcExpertPager::NcExpertPager() = default;
NcExpertPager::~NcExpertPager() {
    if (impl_) impl_->release();
}

bool NcExpertPager::open(const std::string& bank_path, const std::string& bank_path2, const NcExpertLayout& layout,
                         int num_moe_blocks, size_t ram_cache_bytes, int vram_slots, std::string& err) {
    close();
    auto impl = std::make_unique<Impl>();
    if (layout.num_experts <= 0 || layout.record_bytes == 0 || layout.record_bytes % 4096 != 0 ||
        layout.record_bytes > 0xFFFFFFFFull) {
        err = "NEMOCHONK pager: invalid expert layout";
        return false;
    }
    if (num_moe_blocks <= 0 || vram_slots <= 0) {
        err = "NEMOCHONK pager: invalid block/slot count";
        return false;
    }
    impl->layout = layout;
    impl->num_moe_blocks = num_moe_blocks;
    impl->total_records = (uint64_t) num_moe_blocks * (uint64_t) layout.num_experts;
    const uint64_t expected = impl->total_records * layout.record_bytes;
    // Both banks are validated BEFORE any device/host allocation so a typo or a partial copy fails fast and cannot
    // be mistaken for an out-of-memory error.  Every failure below names the selected path, the expected size and the
    // flag that selects it; nothing falls back to another file or to a single drive.
    if (!impl->file.open(bank_path, err)) {
        err = "NEMOCHONK pager: primary bank open failed: " + err;
        return false;
    }
    if (impl->file.size() != expected) {
        // Keep the historical "bank size mismatch for <path> (expected N bytes, got M)" wording for the first bank
        // (docs/models/NEMOCHONK.md's troubleshooting section quotes it); NcEngine::open adds the nc_pack_bank hint.
        err = "NEMOCHONK pager: bank size mismatch for " + bank_path + " (expected " + std::to_string(expected) +
              " bytes, got " + std::to_string(impl->file.size()) + ")";
        impl->release();
        return false;
    }
    if (!bank_path2.empty()) {
        // Second drive: the full bank must also live there; odd expert ids are read from file2, even ids from file.
        impl->dual = true;
        if (!impl->file2.open(bank_path2, err)) {
            err = "NEMOCHONK pager: cannot open second bank (--ssd2 / SLENDER_NC_BANK2) at " + bank_path2 +
                  " (expected " + std::to_string(expected) + " bytes; it must be a full copy of the first bank " +
                  bank_path + "): " + err;
            impl->release();
            return false;
        }
        if (impl->file2.size() != expected) {
            err = "NEMOCHONK pager: second bank size mismatch for " + bank_path2 +
                  " (--ssd2 / SLENDER_NC_BANK2): expected " + std::to_string(expected) + " bytes, got " +
                  std::to_string(impl->file2.size()) + " bytes; the second bank must be a full copy of the first bank (" +
                  bank_path + "), not a partial split; copy the bank file to " + bank_path2 +
                  ", or drop --ssd2 / SLENDER_NC_BANK2 to use a single drive";
            impl->release();
            return false;
        }
    }
    // VRAM staging ring.
    impl->vram_slots = vram_slots;
    const size_t vram_bytes = (size_t) vram_slots * (size_t) layout.record_bytes;
    const cudaError_t alloc = cudaMalloc(&impl->vram_base, vram_bytes);
    if (alloc != cudaSuccess) {
        err = "NEMOCHONK pager: cudaMalloc failed for " + std::to_string(vram_slots) + " VRAM staging slots (" +
              std::to_string(vram_bytes) + " bytes): " + cudaGetErrorString(alloc) +
              "; lower --vram-slots / SLENDER_NC_VRAM_SLOTS or free VRAM and retry";
        impl->release();
        return false;
    }
    // Pinned RAM cache (bounded) or a single pinned staging record for pure cold streaming.
    const size_t max_slots = (size_t) impl->total_records;
    size_t want_slots = ram_cache_bytes / (size_t) layout.record_bytes;
    if (want_slots > max_slots) want_slots = max_slots;
    impl->ram_slots = (int) want_slots;
    if (impl->ram_slots > 0) {
        impl->ram_bytes = (size_t) impl->ram_slots * (size_t) layout.record_bytes;
        void* base = slender::platform::DirectFile::alloc_aligned(impl->ram_bytes);
        if (base == nullptr) {
            err = "NEMOCHONK pager: cannot allocate the " + std::to_string(impl->ram_bytes) +
                  "-byte pinned RAM cache; lower --ram-cache-gib / SLENDER_NC_RAM_CACHE_GIB (or set it to 0 for pure "
                  "SSD streaming) and retry";
            impl->release();
            return false;
        }
        if (!pin_host_region(base, impl->ram_bytes, true, err)) {
            slender::platform::DirectFile::free_aligned(base);
            impl->release();
            return false;
        }
        impl->ram_base = base;
        impl->slot_key.assign((size_t) impl->ram_slots, -1);
    } else {
        impl->ram_bytes = (size_t) layout.record_bytes;
        void* base = slender::platform::DirectFile::alloc_aligned(impl->ram_bytes);
        if (base == nullptr) {
            err = "NEMOCHONK pager: cannot allocate the " + std::to_string(impl->ram_bytes) +
                  "-byte pinned staging record";
            impl->release();
            return false;
        }
        if (!pin_host_region(base, impl->ram_bytes, false, err)) {
            slender::platform::DirectFile::free_aligned(base);
            impl->release();
            return false;
        }
        impl->staging_base = base;
    }
    impl->open = true;
    impl_ = std::move(impl);
    return true;
}

bool NcExpertPager::fetch(int moe_block, int expert, const uint8_t** device_record, std::string& err, void* stream) {
    if (!impl_ || !impl_->open) {
        err = "NEMOCHONK pager: not open";
        return false;
    }
    Impl& m = *impl_;
    if (moe_block < 0 || moe_block >= m.num_moe_blocks || expert < 0 || expert >= m.layout.num_experts) {
        err = "NEMOCHONK pager: expert index out of range";
        return false;
    }
    const int64_t key = (int64_t) moe_block * m.layout.num_experts + expert;
    const uint64_t record = (uint64_t) key;
    const size_t rec_bytes = (size_t) m.layout.record_bytes;
    uint8_t* dev = m.vram_base + (size_t) (m.vram_counter % (uint64_t) m.vram_slots) * rec_bytes;
    ++m.vram_counter;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const uint8_t* host_src = nullptr;
    bool sync_before_reuse = false;
    if (m.ram_slots > 0) {
        auto it = m.key_slot.find(key);
        if (it != m.key_slot.end()) {
            host_src = static_cast<const uint8_t*>(m.ram_base) + (size_t) it->second * rec_bytes;
            ++m.ram_hits;
        } else {
            int slot;
            if (m.next_slot < m.ram_slots) {
                slot = m.next_slot++;
            } else {
                slot = m.evict_cursor;
                m.evict_cursor = (m.evict_cursor + 1) % m.ram_slots;
                m.key_slot.erase(m.slot_key[(size_t) slot]);
                sync_before_reuse = true;
            }
            if (sync_before_reuse && s != nullptr) {
                const cudaError_t se = cudaStreamSynchronize(s);
                if (se != cudaSuccess) {
                    err = std::string("NEMOCHONK pager: cudaStreamSynchronize failed: ") + cudaGetErrorString(se);
                    return false;
                }
            }
            m.slot_key[(size_t) slot] = key;
            m.key_slot[key] = slot;
            uint8_t* dst = static_cast<uint8_t*>(m.ram_base) + (size_t) slot * rec_bytes;
            if (!m.read_record(record, expert, dst, err)) return false;
            host_src = dst;
        }
    } else {
        if (s != nullptr) {
            const cudaError_t se = cudaStreamSynchronize(s);
            if (se != cudaSuccess) {
                err = std::string("NEMOCHONK pager: cudaStreamSynchronize failed: ") + cudaGetErrorString(se);
                return false;
            }
        }
        if (!m.read_record(record, expert, static_cast<uint8_t*>(m.staging_base), err)) return false;
        host_src = static_cast<const uint8_t*>(m.staging_base);
    }
    const cudaError_t ce = cudaMemcpyAsync(dev, host_src, rec_bytes, cudaMemcpyHostToDevice, s);
    if (ce != cudaSuccess) {
        err = std::string("NEMOCHONK pager: cudaMemcpyAsync failed: ") + cudaGetErrorString(ce);
        return false;
    }
    m.last_host_src = host_src;
    ++m.records_fetched;
    *device_record = dev;
    return true;
}

const uint8_t* NcExpertPager::last_host_record() const { return impl_ ? impl_->last_host_src : nullptr; }

void NcExpertPager::close() {
    if (impl_) {
        impl_->release();
        impl_.reset();
    }
}

bool NcExpertPager::is_open() const { return impl_ && impl_->open; }
const NcExpertLayout& NcExpertPager::layout() const {
    static const NcExpertLayout kEmpty;
    return impl_ ? impl_->layout : kEmpty;
}
int NcExpertPager::vram_slots() const { return impl_ ? impl_->vram_slots : 0; }
size_t NcExpertPager::ram_slots() const { return impl_ ? (size_t) impl_->ram_slots : 0; }
uint64_t NcExpertPager::nvme_reads() const { return impl_ ? impl_->nvme_reads : 0; }
uint64_t NcExpertPager::ram_hits() const { return impl_ ? impl_->ram_hits : 0; }
uint64_t NcExpertPager::records_fetched() const { return impl_ ? impl_->records_fetched : 0; }

}  // namespace slender::nemochonk
