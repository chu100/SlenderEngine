// src/core/shared_kv_pool.cpp - Queue 6 Item 6.14: Unified Shared Paged INT8 KV Pool + KVLEDGER.
#include "slender/core/shared_kv_pool.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>

namespace slender::core {
namespace {

constexpr uint64_t kSlabAlign = 256;

inline uint64_t align_up(uint64_t n, uint64_t a) {
    return (n + a - 1) & ~(a - 1);
}

inline bool mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool add_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

struct DeviceGuard {
    int prev = -1;
    bool switched = false;
    explicit DeviceGuard(int target, bool enabled) {
        if (!enabled || target < 0) return;
        if (cudaGetDevice(&prev) == cudaSuccess && prev != target) {
            if (cudaSetDevice(target) == cudaSuccess) switched = true;
            else (void) cudaGetLastError();
        } else {
            (void) cudaGetLastError();
        }
    }
    ~DeviceGuard() {
        if (switched && prev >= 0) {
            (void) cudaSetDevice(prev);
            (void) cudaGetLastError();
        }
    }
};

inline double to_mib(uint64_t bytes) {
    return static_cast<double>(bytes) / 1048576.0;
}

}  // namespace

SharedKvPool::~SharedKvPool() {
    shutdown();
}

uint64_t SharedKvPool::block_bytes_for_geometry(const ModelGeometry& g, int64_t n_qsa_layers,
                                                bool include_indexer_keys) {
    const int64_t qsa_layers = n_qsa_layers > 0 ? n_qsa_layers : g.n_qsa_layers();
    if (qsa_layers <= 0 || g.n_head_kv <= 0 || g.head_dim <= 0 || (g.head_dim % kSharedKvQ8Group) != 0) {
        return 0;
    }
    if (include_indexer_keys && g.idx_key_dim <= 0) {
        return 0;
    }
    // Strictly INT8 KV floor:
    //   k_q, v_q       : 64 tokens * n_head_kv * head_dim * 1 byte each
    //   k_scale, v_scale: 64 tokens * n_head_kv * (head_dim / 64) * 2 bytes (FP16) each
    //   idx_k (optional): 16 subpages * idx_key_dim * 4 bytes (FP32)
    const uint64_t rows = static_cast<uint64_t>(kSharedKvBlockTokens) * static_cast<uint64_t>(g.n_head_kv);
    const uint64_t k_bytes = rows * static_cast<uint64_t>(g.head_dim);
    const uint64_t scale_bytes = rows * static_cast<uint64_t>(g.head_dim / kSharedKvQ8Group) * sizeof(uint16_t);
    const uint64_t idx_bytes = include_indexer_keys
                                   ? static_cast<uint64_t>(kSharedKvSubpagesPerBlock) *
                                         static_cast<uint64_t>(g.idx_key_dim) * sizeof(float)
                                   : 0;
    const uint64_t per_layer = 2 * k_bytes + 2 * scale_bytes + idx_bytes;
    uint64_t total = 0;
    if (!mul_u64(per_layer, static_cast<uint64_t>(qsa_layers), total)) return 0;
    return total;
}

uint64_t SharedKvPool::gdn_state_bytes_for_geometry(const ModelGeometry& g) {
    const int64_t n_gdn = g.n_gdn_layers();
    if (n_gdn <= 0 || g.ssm_state_size <= 0 || g.ssm_v_heads <= 0 || g.ssm_conv_channels <= 0 ||
        g.ssm_d_conv < 1) {
        return 0;
    }
    uint64_t rec = 0, conv = 0, per_layer_elems = 0, per_layer_bytes = 0, total = 0;
    if (!mul_u64(static_cast<uint64_t>(g.ssm_state_size), static_cast<uint64_t>(g.ssm_v_heads), rec) ||
        !mul_u64(rec, static_cast<uint64_t>(g.ssm_state_size), rec) ||
        !mul_u64(static_cast<uint64_t>(g.ssm_conv_channels), static_cast<uint64_t>(g.ssm_d_conv - 1), conv) ||
        !add_u64(rec, conv, per_layer_elems) ||
        !mul_u64(per_layer_elems, sizeof(float), per_layer_bytes) ||
        !mul_u64(per_layer_bytes, static_cast<uint64_t>(n_gdn), total)) {
        return 0;
    }
    return total;
}

bool SharedKvPool::init(const SharedKvPoolConfig& cfg, std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    auto fail = [&](const std::string& msg) {
        if (err != nullptr) *err = "SharedKvPool::init: " + msg;
        return false;
    };

    if (initialized_) {
        // Release previous allocation before re-initializing.
        DeviceGuard dg(device_, cfg_.allocate_device);
        if (slab_dev_ != nullptr) (void) cudaFree(slab_dev_);
        if (page_tables_dev_ != nullptr) (void) cudaFree(page_tables_dev_);
        (void) cudaGetLastError();
        slab_dev_ = nullptr;
        page_tables_dev_ = nullptr;
        initialized_ = false;
    }

    const ModelGeometry& g = cfg.geometry;
    const int64_t qsa_layers = cfg.n_qsa_layers > 0 ? cfg.n_qsa_layers : g.n_qsa_layers();
    if (qsa_layers <= 0) return fail("n_qsa_layers must be > 0");
    if (g.n_head_kv <= 0 || g.head_dim <= 0 || (g.head_dim % kSharedKvQ8Group) != 0) {
        return fail("invalid QSA geometry (head_dim must be a positive multiple of 64 for INT8 KV)");
    }
    if (cfg.include_indexer_keys && g.idx_key_dim <= 0) {
        return fail("include_indexer_keys requires idx_key_dim > 0");
    }
    if (cfg.max_slots <= 0) return fail("max_slots must be > 0");

    const uint64_t block_bytes = block_bytes_for_geometry(g, qsa_layers, cfg.include_indexer_keys);
    if (block_bytes == 0) return fail("KV block byte calculation overflowed");

    // Per-layer alignment overhead (at most 5 regions per layer * 256 B).
    const uint64_t align_overhead = static_cast<uint64_t>(qsa_layers) * 5 * kSlabAlign;
    int64_t n_blocks = cfg.total_blocks;
    if (n_blocks <= 0) {
        if (cfg.budget_bytes <= align_overhead) {
            return fail("budget_bytes too small to allocate even one 64-token INT8 KV block");
        }
        n_blocks = static_cast<int64_t>((cfg.budget_bytes - align_overhead) / block_bytes);
    }
    if (n_blocks <= 0) return fail("total_blocks must be > 0");
    if (n_blocks > std::numeric_limits<int32_t>::max() / kSharedKvSubpagesPerBlock) {
        return fail("total_blocks exceeds int32 subpage addressing range");
    }

    const int64_t total_subpages = n_blocks * kSharedKvSubpagesPerBlock;
    const int64_t max_tokens_slot =
        cfg.max_tokens_per_slot > 0 ? cfg.max_tokens_per_slot : (n_blocks * kSharedKvBlockTokens);
    const int64_t max_blocks_slot = (max_tokens_slot + kSharedKvBlockTokens - 1) / kSharedKvBlockTokens;
    const int64_t max_subpages_slot = max_blocks_slot * kSharedKvSubpagesPerBlock;

    const uint64_t rows_per_block = static_cast<uint64_t>(kSharedKvBlockTokens) * static_cast<uint64_t>(g.n_head_kv);
    const uint64_t k_blk = rows_per_block * static_cast<uint64_t>(g.head_dim);
    const uint64_t sc_blk = rows_per_block * static_cast<uint64_t>(g.head_dim / kSharedKvQ8Group) * sizeof(uint16_t);
    const uint64_t idx_blk = cfg.include_indexer_keys
                                 ? static_cast<uint64_t>(kSharedKvSubpagesPerBlock) *
                                       static_cast<uint64_t>(g.idx_key_dim) * sizeof(float)
                                 : 0;

    uint64_t layer_k_bytes = 0, layer_sc_bytes = 0, layer_idx_bytes = 0;
    if (!mul_u64(k_blk, static_cast<uint64_t>(n_blocks), layer_k_bytes) ||
        !mul_u64(sc_blk, static_cast<uint64_t>(n_blocks), layer_sc_bytes) ||
        !mul_u64(idx_blk, static_cast<uint64_t>(n_blocks), layer_idx_bytes)) {
        return fail("slab size overflow");
    }

    // Compute unified GPU slab layout across all QSA layers (256-byte aligned per array).
    struct LayerOffsets {
        uint64_t k_q = 0, v_q = 0, k_scale = 0, v_scale = 0, idx_k = 0;
    };
    std::vector<LayerOffsets> offs(static_cast<size_t>(qsa_layers));
    uint64_t cursor = 0;
    uint64_t idx_total = 0;
    auto reserve_region = [&](uint64_t bytes, uint64_t& off_out) -> bool {
        cursor = align_up(cursor, kSlabAlign);
        off_out = cursor;
        return add_u64(cursor, bytes, cursor);
    };
    for (int64_t l = 0; l < qsa_layers; ++l) {
        auto& o = offs[static_cast<size_t>(l)];
        if (!reserve_region(layer_k_bytes, o.k_q) ||
            !reserve_region(layer_k_bytes, o.v_q) ||
            !reserve_region(layer_sc_bytes, o.k_scale) ||
            !reserve_region(layer_sc_bytes, o.v_scale)) {
            return fail("unified slab byte offset overflow");
        }
        if (cfg.include_indexer_keys) {
            if (!reserve_region(layer_idx_bytes, o.idx_k) || !add_u64(idx_total, layer_idx_bytes, idx_total)) {
                return fail("indexer slab byte offset overflow");
            }
        }
    }
    const uint64_t total_slab_bytes = align_up(cursor, kSlabAlign);

    uint64_t pt_bytes = 0;
    if (!mul_u64(static_cast<uint64_t>(cfg.max_slots), static_cast<uint64_t>(max_subpages_slot), pt_bytes) ||
        !mul_u64(pt_bytes, sizeof(int32_t), pt_bytes)) {
        return fail("device subpage table size overflow");
    }

    int dev = cfg.device;
    void* slab_ptr = nullptr;
    int32_t* pt_ptr = nullptr;

    if (cfg.allocate_device) {
        if (dev < 0) {
            if (cudaGetDevice(&dev) != cudaSuccess) {
                (void) cudaGetLastError();
                dev = 0;
            }
        }
        DeviceGuard dg(dev, true);
        cudaError_t ce = cudaMalloc(&slab_ptr, static_cast<size_t>(total_slab_bytes));
        if (ce != cudaSuccess) {
            (void) cudaGetLastError();
            return fail(std::string("cudaMalloc unified INT8 KV slab failed: ") + cudaGetErrorString(ce));
        }
        ce = cudaMemset(slab_ptr, 0, static_cast<size_t>(total_slab_bytes));
        if (ce != cudaSuccess) {
            (void) cudaFree(slab_ptr);
            (void) cudaGetLastError();
            return fail(std::string("cudaMemset unified INT8 KV slab failed: ") + cudaGetErrorString(ce));
        }
        if (pt_bytes > 0) {
            ce = cudaMalloc(reinterpret_cast<void**>(&pt_ptr), static_cast<size_t>(pt_bytes));
            if (ce != cudaSuccess) {
                (void) cudaFree(slab_ptr);
                (void) cudaGetLastError();
                return fail(std::string("cudaMalloc slot subpage tables failed: ") + cudaGetErrorString(ce));
            }
            // Fill every int32 entry with -1 (0xFFFFFFFF) to mark all subpages initially unmapped.
            ce = cudaMemset(pt_ptr, 0xFF, static_cast<size_t>(pt_bytes));
            if (ce != cudaSuccess) {
                (void) cudaFree(pt_ptr);
                (void) cudaFree(slab_ptr);
                (void) cudaGetLastError();
                return fail(std::string("cudaMemset slot subpage tables failed: ") + cudaGetErrorString(ce));
            }
        }
    }

    // Commit state.
    cfg_ = cfg;
    device_ = dev >= 0 ? dev : 0;
    n_qsa_layers_ = qsa_layers;
    total_blocks_ = n_blocks;
    total_subpages_ = total_subpages;
    max_blocks_per_slot_ = max_blocks_slot;
    max_subpages_per_slot_ = max_subpages_slot;
    k_block_bytes_ = k_blk;
    scale_block_bytes_ = sc_blk;
    idx_block_bytes_ = idx_blk;
    block_bytes_total_ = block_bytes;
    slab_dev_ = slab_ptr;
    slab_bytes_ = total_slab_bytes;
    idx_pool_bytes_ = idx_total;
    page_tables_dev_ = pt_ptr;
    page_table_bytes_ = pt_bytes;
    host_overflow_bytes_ = 0;

    layers_.assign(static_cast<size_t>(qsa_layers), SharedKvLayerPointers{});
    if (slab_dev_ != nullptr) {
        auto* base = static_cast<uint8_t*>(slab_dev_);
        for (int64_t l = 0; l < qsa_layers; ++l) {
            const auto& o = offs[static_cast<size_t>(l)];
            auto& lp = layers_[static_cast<size_t>(l)];
            lp.k_q = reinterpret_cast<int8_t*>(base + o.k_q);
            lp.v_q = reinterpret_cast<int8_t*>(base + o.v_q);
            lp.k_scale = reinterpret_cast<uint16_t*>(base + o.k_scale);
            lp.v_scale = reinterpret_cast<uint16_t*>(base + o.v_scale);
            lp.idx_k = cfg.include_indexer_keys ? reinterpret_cast<float*>(base + o.idx_k) : nullptr;
        }
    }

    refcounts_.assign(static_cast<size_t>(n_blocks), 0);
    free_list_.clear();
    free_list_.reserve(static_cast<size_t>(n_blocks));
    for (int64_t b = n_blocks; b-- > 0;) {
        free_list_.push_back(static_cast<int32_t>(b));
    }

    slots_.clear();
    slots_.resize(static_cast<size_t>(cfg.max_slots));
    for (int64_t s = 0; s < cfg.max_slots; ++s) {
        auto& st = slots_[static_cast<size_t>(s)];
        st.slot_id = static_cast<int>(s);
        st.active = false;
        st.reserved_tokens = 0;
        st.dev_subpages = page_tables_dev_ != nullptr ? (page_tables_dev_ + s * max_subpages_slot) : nullptr;
        st.dev_subpage_capacity = max_subpages_slot;
        st.synced_subpages = 0;
        st.device_dirty = false;
    }
    active_slots_ = 0;
    initialized_ = true;
    return true;
}

void SharedKvPool::shutdown() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_ && slab_dev_ == nullptr && page_tables_dev_ == nullptr) return;
    if (cfg_.allocate_device) {
        DeviceGuard dg(device_, true);
        if (slab_dev_ != nullptr) (void) cudaFree(slab_dev_);
        if (page_tables_dev_ != nullptr) (void) cudaFree(page_tables_dev_);
        (void) cudaGetLastError();
    }
    slab_dev_ = nullptr;
    page_tables_dev_ = nullptr;
    slab_bytes_ = 0;
    idx_pool_bytes_ = 0;
    page_table_bytes_ = 0;
    host_overflow_bytes_ = 0;
    layers_.clear();
    refcounts_.clear();
    free_list_.clear();
    slots_.clear();
    active_slots_ = 0;
    total_blocks_ = 0;
    total_subpages_ = 0;
    initialized_ = false;
}

bool SharedKvPool::initialized() const {
    std::lock_guard<std::mutex> lk(mu_);
    return initialized_;
}

bool SharedKvPool::valid_slot_locked(int slot) const {
    return initialized_ && slot >= 0 && static_cast<size_t>(slot) < slots_.size() &&
           slots_[static_cast<size_t>(slot)].active;
}

int32_t SharedKvPool::alloc_block_locked() {
    if (free_list_.empty()) return -1;
    const int32_t b = free_list_.back();
    free_list_.pop_back();
    refcounts_[static_cast<size_t>(b)] = 1;
    return b;
}

void SharedKvPool::release_block_locked(int32_t block_id) {
    if (block_id < 0 || block_id >= total_blocks_) return;
    int32_t& rc = refcounts_[static_cast<size_t>(block_id)];
    if (rc <= 0) return;
    if (--rc == 0) {
        free_list_.push_back(block_id);
    }
}

void SharedKvPool::rebuild_slot_subpages_locked(SlotPageTable& st) {
    const size_t nb = st.block_table.size();
    st.host_subpages.resize(nb * static_cast<size_t>(kSharedKvSubpagesPerBlock));
    for (size_t b = 0; b < nb; ++b) {
        const int32_t phys = st.block_table[b];
        const size_t base_sp = b * static_cast<size_t>(kSharedKvSubpagesPerBlock);
        if (phys < 0) {
            for (int64_t sp = 0; sp < kSharedKvSubpagesPerBlock; ++sp) {
                st.host_subpages[base_sp + static_cast<size_t>(sp)] = -1;
            }
        } else {
            const int32_t phys_base = phys * static_cast<int32_t>(kSharedKvSubpagesPerBlock);
            for (int64_t sp = 0; sp < kSharedKvSubpagesPerBlock; ++sp) {
                st.host_subpages[base_sp + static_cast<size_t>(sp)] = phys_base + static_cast<int32_t>(sp);
            }
        }
    }
    st.device_dirty = true;
}

bool SharedKvPool::sync_slot_locked(SlotPageTable& st, void* stream) {
    if (!cfg_.allocate_device || st.dev_subpages == nullptr) {
        st.device_dirty = false;
        return true;
    }
    if (!st.device_dirty) return true;
    DeviceGuard dg(device_, true);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const size_t n = std::min<size_t>(st.host_subpages.size(), static_cast<size_t>(st.dev_subpage_capacity));
    if (n > 0) {
        const cudaError_t ce =
            cudaMemcpyAsync(st.dev_subpages, st.host_subpages.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice, cs);
        if (ce != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (static_cast<int64_t>(n) < st.synced_subpages) {
        const size_t clear_n = static_cast<size_t>(st.synced_subpages) - n;
        const cudaError_t ce = cudaMemsetAsync(st.dev_subpages + n, 0xFF, clear_n * sizeof(int32_t), cs);
        if (ce != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    st.synced_subpages = static_cast<int64_t>(n);
    st.device_dirty = false;
    return true;
}

bool SharedKvPool::copy_physical_block_locked(int32_t dst_block, int32_t src_block, void* stream) {
    if (!cfg_.allocate_device || slab_dev_ == nullptr) return true;
    if (dst_block < 0 || dst_block >= total_blocks_ || src_block < 0 || src_block >= total_blocks_) return false;
    if (dst_block == src_block) return true;

    DeviceGuard dg(device_, true);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const size_t dst_k_off = static_cast<size_t>(dst_block) * static_cast<size_t>(k_block_bytes_);
    const size_t src_k_off = static_cast<size_t>(src_block) * static_cast<size_t>(k_block_bytes_);
    const size_t dst_s_off = static_cast<size_t>(dst_block) * static_cast<size_t>(scale_block_bytes_);
    const size_t src_s_off = static_cast<size_t>(src_block) * static_cast<size_t>(scale_block_bytes_);
    const size_t dst_i_off = static_cast<size_t>(dst_block) * static_cast<size_t>(idx_block_bytes_);
    const size_t src_i_off = static_cast<size_t>(src_block) * static_cast<size_t>(idx_block_bytes_);

    for (const auto& lp : layers_) {
        if (cudaMemcpyAsync(reinterpret_cast<uint8_t*>(lp.k_q) + dst_k_off,
                            reinterpret_cast<const uint8_t*>(lp.k_q) + src_k_off,
                            static_cast<size_t>(k_block_bytes_), cudaMemcpyDeviceToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(reinterpret_cast<uint8_t*>(lp.v_q) + dst_k_off,
                            reinterpret_cast<const uint8_t*>(lp.v_q) + src_k_off,
                            static_cast<size_t>(k_block_bytes_), cudaMemcpyDeviceToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(reinterpret_cast<uint8_t*>(lp.k_scale) + dst_s_off,
                            reinterpret_cast<const uint8_t*>(lp.k_scale) + src_s_off,
                            static_cast<size_t>(scale_block_bytes_), cudaMemcpyDeviceToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(reinterpret_cast<uint8_t*>(lp.v_scale) + dst_s_off,
                            reinterpret_cast<const uint8_t*>(lp.v_scale) + src_s_off,
                            static_cast<size_t>(scale_block_bytes_), cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (lp.idx_k != nullptr && idx_block_bytes_ > 0) {
            if (cudaMemcpyAsync(reinterpret_cast<uint8_t*>(lp.idx_k) + dst_i_off,
                                reinterpret_cast<const uint8_t*>(lp.idx_k) + src_i_off,
                                static_cast<size_t>(idx_block_bytes_), cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
    }
    return true;
}

int SharedKvPool::alloc_slot() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_) return -1;
    for (auto& st : slots_) {
        if (!st.active) {
            st.active = true;
            st.reserved_tokens = 0;
            st.block_table.clear();
            st.host_subpages.clear();
            st.device_dirty = false;
            ++active_slots_;
            return st.slot_id;
        }
    }
    return -1;
}

void SharedKvPool::free_slot(int slot) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid_slot_locked(slot)) return;
    auto& st = slots_[static_cast<size_t>(slot)];
    for (int32_t phys : st.block_table) {
        if (phys >= 0) release_block_locked(phys);
    }
    st.block_table.clear();
    st.host_subpages.clear();
    st.reserved_tokens = 0;
    if (cfg_.allocate_device && st.dev_subpages != nullptr && st.synced_subpages > 0) {
        DeviceGuard dg(device_, true);
        (void) cudaMemsetAsync(st.dev_subpages, 0xFF, static_cast<size_t>(st.synced_subpages) * sizeof(int32_t), nullptr);
        (void) cudaGetLastError();
        st.synced_subpages = 0;
    }
    st.device_dirty = false;
    st.active = false;
    if (active_slots_ > 0) --active_slots_;
}

bool SharedKvPool::reserve_tokens(int slot, int64_t total_tokens, void* stream) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid_slot_locked(slot) || total_tokens < 0) return false;
    if (total_tokens == 0) return true;

    auto& st = slots_[static_cast<size_t>(slot)];
    const int64_t needed_blocks = (total_tokens + kSharedKvBlockTokens - 1) / kSharedKvBlockTokens;
    if (needed_blocks > max_blocks_per_slot_) return false;

    // Count unmapped blocks atomically before mutating state so OOM leaks nothing.
    size_t additional = 0;
    for (int64_t b = 0; b < needed_blocks; ++b) {
        if (static_cast<size_t>(b) >= st.block_table.size() || st.block_table[static_cast<size_t>(b)] < 0) {
            ++additional;
        }
    }
    if (additional > free_list_.size()) return false;

    if (additional > 0) {
        if (st.block_table.size() < static_cast<size_t>(needed_blocks)) {
            st.block_table.resize(static_cast<size_t>(needed_blocks), -1);
        }
        for (int64_t b = 0; b < needed_blocks; ++b) {
            if (st.block_table[static_cast<size_t>(b)] < 0) {
                st.block_table[static_cast<size_t>(b)] = alloc_block_locked();
            }
        }
        rebuild_slot_subpages_locked(st);
    }
    if (total_tokens > st.reserved_tokens) st.reserved_tokens = total_tokens;
    return sync_slot_locked(st, stream);
}

bool SharedKvPool::trim_slot(int slot, int64_t keep_tokens, void* stream) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid_slot_locked(slot) || keep_tokens < 0) return false;
    auto& st = slots_[static_cast<size_t>(slot)];
    const size_t keep_blocks =
        static_cast<size_t>((keep_tokens + kSharedKvBlockTokens - 1) / kSharedKvBlockTokens);
    if (keep_blocks < st.block_table.size()) {
        for (size_t b = keep_blocks; b < st.block_table.size(); ++b) {
            if (st.block_table[b] >= 0) release_block_locked(st.block_table[b]);
        }
        st.block_table.resize(keep_blocks);
        rebuild_slot_subpages_locked(st);
    }
    if (st.reserved_tokens > keep_tokens) st.reserved_tokens = keep_tokens;
    return sync_slot_locked(st, stream);
}

bool SharedKvPool::clone_prefix(int dst_slot, int src_slot, int64_t n_prefix_tokens, void* stream) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid_slot_locked(dst_slot) || !valid_slot_locked(src_slot) || n_prefix_tokens < 0) return false;
    if (dst_slot == src_slot) return true;

    const auto& src = slots_[static_cast<size_t>(src_slot)];
    auto& dst = slots_[static_cast<size_t>(dst_slot)];
    const int64_t n_blocks = (n_prefix_tokens + kSharedKvBlockTokens - 1) / kSharedKvBlockTokens;
    if (n_blocks > static_cast<int64_t>(src.block_table.size()) || n_blocks > max_blocks_per_slot_) return false;
    for (int64_t b = 0; b < n_blocks; ++b) {
        if (src.block_table[static_cast<size_t>(b)] < 0) return false;
    }

    // Release any prior blocks held by dst_slot.
    for (int32_t phys : dst.block_table) {
        if (phys >= 0) release_block_locked(phys);
    }
    dst.block_table.resize(static_cast<size_t>(n_blocks));
    for (int64_t b = 0; b < n_blocks; ++b) {
        const int32_t phys = src.block_table[static_cast<size_t>(b)];
        ++refcounts_[static_cast<size_t>(phys)];
        dst.block_table[static_cast<size_t>(b)] = phys;
    }
    dst.reserved_tokens = n_prefix_tokens;
    rebuild_slot_subpages_locked(dst);
    return sync_slot_locked(dst, stream);
}

bool SharedKvPool::clone_range(int dst_slot, int src_slot, int64_t start_block, int64_t num_blocks, void* stream) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid_slot_locked(dst_slot) || !valid_slot_locked(src_slot)) return false;
    if (start_block < 0 || num_blocks < 0) return false;
    if (num_blocks == 0) return true;
    const int64_t end_block = start_block + num_blocks;
    if (end_block > max_blocks_per_slot_) return false;

    const auto& src = slots_[static_cast<size_t>(src_slot)];
    auto& dst = slots_[static_cast<size_t>(dst_slot)];
    if (end_block > static_cast<int64_t>(src.block_table.size())) return false;
    for (int64_t b = start_block; b < end_block; ++b) {
        if (src.block_table[static_cast<size_t>(b)] < 0) return false;
    }

    if (dst.block_table.size() < static_cast<size_t>(end_block)) {
        dst.block_table.resize(static_cast<size_t>(end_block), -1);
    }
    for (int64_t b = start_block; b < end_block; ++b) {
        const int32_t phys = src.block_table[static_cast<size_t>(b)];
        const int32_t prev = dst.block_table[static_cast<size_t>(b)];
        if (prev == phys) continue;
        ++refcounts_[static_cast<size_t>(phys)];
        if (prev >= 0) release_block_locked(prev);
        dst.block_table[static_cast<size_t>(b)] = phys;
    }
    dst.reserved_tokens = std::max<int64_t>(dst.reserved_tokens, end_block * kSharedKvBlockTokens);
    rebuild_slot_subpages_locked(dst);
    return sync_slot_locked(dst, stream);
}

int32_t SharedKvPool::ensure_unique(int32_t block_id, void* stream) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_ || block_id < 0 || block_id >= total_blocks_) return -1;
    const int32_t rc = refcounts_[static_cast<size_t>(block_id)];
    if (rc <= 0) return -1;
    if (rc == 1) return block_id;

    const int32_t fresh = alloc_block_locked();
    if (fresh < 0) return -1;
    if (!copy_physical_block_locked(fresh, block_id, stream)) {
        release_block_locked(fresh);
        return -1;
    }
    release_block_locked(block_id);
    return fresh;
}

bool SharedKvPool::ensure_unique(int slot, int64_t logical_block, void* stream) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid_slot_locked(slot) || logical_block < 0) return false;
    auto& st = slots_[static_cast<size_t>(slot)];
    if (static_cast<size_t>(logical_block) >= st.block_table.size()) return false;
    const int32_t phys = st.block_table[static_cast<size_t>(logical_block)];
    if (phys < 0 || phys >= total_blocks_ || refcounts_[static_cast<size_t>(phys)] <= 0) return false;

    if (refcounts_[static_cast<size_t>(phys)] == 1) {
        return sync_slot_locked(st, stream);
    }

    const int32_t fresh = alloc_block_locked();
    if (fresh < 0) return false;
    if (!copy_physical_block_locked(fresh, phys, stream)) {
        release_block_locked(fresh);
        return false;
    }
    release_block_locked(phys);
    st.block_table[static_cast<size_t>(logical_block)] = fresh;
    const size_t base_sp = static_cast<size_t>(logical_block) * static_cast<size_t>(kSharedKvSubpagesPerBlock);
    const int32_t fresh_sp = fresh * static_cast<int32_t>(kSharedKvSubpagesPerBlock);
    for (int64_t sp = 0; sp < kSharedKvSubpagesPerBlock; ++sp) {
        st.host_subpages[base_sp + static_cast<size_t>(sp)] = fresh_sp + static_cast<int32_t>(sp);
    }
    st.device_dirty = true;
    return sync_slot_locked(st, stream);
}

bool SharedKvPool::ensure_unique_token(int slot, int64_t token_pos, void* stream) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid_slot_locked(slot) || token_pos < 0) return false;
    auto& st = slots_[static_cast<size_t>(slot)];
    const int64_t b = token_pos / kSharedKvBlockTokens;
    if (b >= max_blocks_per_slot_) return false;

    // Fast path: block already mapped, refcount == 1, and device subpage table already synced (zero CUDA calls).
    if (static_cast<size_t>(b) < st.block_table.size()) {
        const int32_t phys = st.block_table[static_cast<size_t>(b)];
        if (phys >= 0 && refcounts_[static_cast<size_t>(phys)] == 1 && !st.device_dirty) {
            if (token_pos + 1 > st.reserved_tokens) st.reserved_tokens = token_pos + 1;
            return true;
        }
    }

    // Reserve any missing blocks up through logical block `b`.
    const int64_t needed_blocks = b + 1;
    size_t additional = 0;
    for (int64_t i = 0; i < needed_blocks; ++i) {
        if (static_cast<size_t>(i) >= st.block_table.size() || st.block_table[static_cast<size_t>(i)] < 0) {
            ++additional;
        }
    }
    const bool need_cow =
        static_cast<size_t>(b) < st.block_table.size() && st.block_table[static_cast<size_t>(b)] >= 0 &&
        refcounts_[static_cast<size_t>(st.block_table[static_cast<size_t>(b)])] > 1;
    if (additional + (need_cow ? 1u : 0u) > free_list_.size()) return false;

    if (additional > 0) {
        if (st.block_table.size() < static_cast<size_t>(needed_blocks)) {
            st.block_table.resize(static_cast<size_t>(needed_blocks), -1);
        }
        for (int64_t i = 0; i < needed_blocks; ++i) {
            if (st.block_table[static_cast<size_t>(i)] < 0) {
                st.block_table[static_cast<size_t>(i)] = alloc_block_locked();
            }
        }
        rebuild_slot_subpages_locked(st);
    }

    if (need_cow) {
        const int32_t phys = st.block_table[static_cast<size_t>(b)];
        const int32_t fresh = alloc_block_locked();
        if (fresh < 0) return false;
        if (!copy_physical_block_locked(fresh, phys, stream)) {
            release_block_locked(fresh);
            return false;
        }
        release_block_locked(phys);
        st.block_table[static_cast<size_t>(b)] = fresh;
        const size_t base_sp = static_cast<size_t>(b) * static_cast<size_t>(kSharedKvSubpagesPerBlock);
        const int32_t fresh_sp = fresh * static_cast<int32_t>(kSharedKvSubpagesPerBlock);
        for (int64_t sp = 0; sp < kSharedKvSubpagesPerBlock; ++sp) {
            st.host_subpages[base_sp + static_cast<size_t>(sp)] = fresh_sp + static_cast<int32_t>(sp);
        }
        st.device_dirty = true;
    }

    if (token_pos + 1 > st.reserved_tokens) st.reserved_tokens = token_pos + 1;
    return sync_slot_locked(st, stream);
}

bool SharedKvPool::sync_slot_page_table(int slot, void* stream) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid_slot_locked(slot)) return false;
    return sync_slot_locked(slots_[static_cast<size_t>(slot)], stream);
}

bool SharedKvPool::sync_slot_to_device_table(int slot, int32_t* dst_dev_table, int64_t dst_n_subpages,
                                             void* stream) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid_slot_locked(slot) || dst_dev_table == nullptr || dst_n_subpages <= 0) return false;
    if (!cfg_.allocate_device) return true;
    const auto& st = slots_[static_cast<size_t>(slot)];
    DeviceGuard dg(device_, true);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const size_t n = std::min<size_t>(st.host_subpages.size(), static_cast<size_t>(dst_n_subpages));
    if (n > 0) {
        if (cudaMemcpyAsync(dst_dev_table, st.host_subpages.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice, cs) !=
            cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (n < static_cast<size_t>(dst_n_subpages)) {
        const size_t tail = static_cast<size_t>(dst_n_subpages) - n;
        if (cudaMemsetAsync(dst_dev_table + n, 0xFF, tail * sizeof(int32_t), cs) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    return true;
}

int32_t SharedKvPool::refcount(int32_t block_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_ || block_id < 0 || block_id >= total_blocks_) return 0;
    return refcounts_[static_cast<size_t>(block_id)];
}

int64_t SharedKvPool::free_blocks() const {
    std::lock_guard<std::mutex> lk(mu_);
    return static_cast<int64_t>(free_list_.size());
}

int64_t SharedKvPool::used_blocks() const {
    std::lock_guard<std::mutex> lk(mu_);
    return total_blocks_ - static_cast<int64_t>(free_list_.size());
}

int64_t SharedKvPool::total_blocks() const {
    std::lock_guard<std::mutex> lk(mu_);
    return total_blocks_;
}

int64_t SharedKvPool::total_subpages() const {
    std::lock_guard<std::mutex> lk(mu_);
    return total_subpages_;
}

int64_t SharedKvPool::max_concurrent_tokens() const {
    std::lock_guard<std::mutex> lk(mu_);
    return total_blocks_ * kSharedKvBlockTokens;
}

int64_t SharedKvPool::active_slots() const {
    std::lock_guard<std::mutex> lk(mu_);
    return active_slots_;
}

int64_t SharedKvPool::max_slots() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cfg_.max_slots;
}

int64_t SharedKvPool::n_qsa_layers() const {
    std::lock_guard<std::mutex> lk(mu_);
    return n_qsa_layers_;
}

int64_t SharedKvPool::max_tokens_per_slot() const {
    std::lock_guard<std::mutex> lk(mu_);
    return max_blocks_per_slot_ * kSharedKvBlockTokens;
}

uint64_t SharedKvPool::bytes_per_block() const {
    std::lock_guard<std::mutex> lk(mu_);
    return block_bytes_total_;
}

uint64_t SharedKvPool::k_block_bytes_per_layer() const {
    std::lock_guard<std::mutex> lk(mu_);
    return k_block_bytes_;
}

uint64_t SharedKvPool::scale_block_bytes_per_layer() const {
    std::lock_guard<std::mutex> lk(mu_);
    return scale_block_bytes_;
}

uint64_t SharedKvPool::idx_block_bytes_per_layer() const {
    std::lock_guard<std::mutex> lk(mu_);
    return idx_block_bytes_;
}

uint64_t SharedKvPool::slab_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return slab_bytes_;
}

uint64_t SharedKvPool::page_table_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return page_table_bytes_;
}

uint64_t SharedKvPool::host_overflow_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return host_overflow_bytes_;
}

void SharedKvPool::set_host_overflow_bytes(uint64_t bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    host_overflow_bytes_ = bytes;
}

SharedKvLayerPointers SharedKvPool::layer_pointers(int64_t qsa_layer_ordinal) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_ || qsa_layer_ordinal < 0 || static_cast<size_t>(qsa_layer_ordinal) >= layers_.size()) {
        return {};
    }
    return layers_[static_cast<size_t>(qsa_layer_ordinal)];
}

const SlotPageTable* SharedKvPool::slot_table(int slot) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid_slot_locked(slot)) return nullptr;
    return &slots_[static_cast<size_t>(slot)];
}

const int32_t* SharedKvPool::slot_device_subpage_table(int slot) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid_slot_locked(slot)) return nullptr;
    return slots_[static_cast<size_t>(slot)].dev_subpages;
}

int32_t* SharedKvPool::slot_device_subpage_table_mut(int slot) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid_slot_locked(slot)) return nullptr;
    return slots_[static_cast<size_t>(slot)].dev_subpages;
}

KvLedgerSnapshot SharedKvPool::kv_ledger_snapshot(const KvLedgerOverrides* overrides) const {
    std::lock_guard<std::mutex> lk(mu_);
    KvLedgerSnapshot snap;
    snap.n_qsa_layers = n_qsa_layers_;
    snap.n_gdn_layers = cfg_.geometry.n_gdn_layers();
    snap.total_blocks = total_blocks_;
    snap.free_blocks = static_cast<int64_t>(free_list_.size());
    snap.used_blocks = total_blocks_ - snap.free_blocks;
    snap.block_tokens = kSharedKvBlockTokens;
    snap.subpage_tokens = kSharedKvSubpageTokens;
    snap.max_concurrent_tokens = total_blocks_ * kSharedKvBlockTokens;
    snap.active_slots = active_slots_;
    snap.max_slots = cfg_.max_slots;
    snap.qsa_kv_pool_bytes = slab_bytes_;
    snap.qsa_idx_pool_bytes = idx_pool_bytes_;
    snap.page_table_bytes = page_table_bytes_;

    const int64_t gdn_slots =
        (overrides != nullptr && overrides->active_gdn_slots > 0)
            ? overrides->active_gdn_slots
            : std::max<int64_t>(cfg_.active_gdn_slots, std::max<int64_t>(active_slots_, 1));
    snap.active_gdn_slots = gdn_slots;
    snap.gdn_state_per_slot_bytes = gdn_state_bytes_for_geometry(cfg_.geometry);
    snap.gdn_state_bytes = snap.gdn_state_per_slot_bytes * static_cast<uint64_t>(gdn_slots);

    snap.dense_weights_bytes =
        (overrides != nullptr && overrides->dense_weights_bytes > 0) ? overrides->dense_weights_bytes
                                                                     : cfg_.dense_weights_bytes;
    snap.mtp_bytes = (overrides != nullptr && overrides->mtp_bytes > 0) ? overrides->mtp_bytes : cfg_.mtp_bytes;
    snap.expert_cache_bytes = (overrides != nullptr && overrides->expert_cache_bytes > 0)
                                  ? overrides->expert_cache_bytes
                                  : cfg_.expert_cache_bytes;
    snap.host_overflow_bytes = (overrides != nullptr && overrides->host_overflow_bytes > 0)
                                   ? overrides->host_overflow_bytes
                                   : host_overflow_bytes_;

    uint64_t total_vram = (overrides != nullptr && overrides->total_vram_bytes > 0) ? overrides->total_vram_bytes
                                                                                    : cfg_.total_vram_bytes;
    uint64_t live_free = 0;
    if (total_vram == 0 && cfg_.allocate_device) {
        DeviceGuard dg(device_, true);
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) {
            total_vram = static_cast<uint64_t>(tot);
            live_free = static_cast<uint64_t>(fr);
        } else {
            (void) cudaGetLastError();
        }
    }
    snap.total_vram_bytes = total_vram;

    const uint64_t accounted = snap.qsa_kv_pool_bytes + snap.page_table_bytes + snap.gdn_state_bytes +
                               snap.dense_weights_bytes + snap.mtp_bytes + snap.expert_cache_bytes;
    if (total_vram > 0) {
        snap.headroom_bytes = total_vram > accounted ? (total_vram - accounted) : 0;
        if (live_free > 0 && snap.dense_weights_bytes == 0 && snap.expert_cache_bytes == 0) {
            snap.headroom_bytes = live_free;
        }
    }
    snap.kv_int8_floor = true;
    return snap;
}

std::string SharedKvPool::format_kv_ledger(const KvLedgerOverrides* overrides) const {
    const KvLedgerSnapshot s = kv_ledger_snapshot(overrides);
    char buf[1024];
    std::ostringstream os;

    std::snprintf(buf, sizeof(buf),
                  "[KVLEDGER] Hybrid Groups: QSA=%lldL (KV=int8 floor, blk=%lld tok = %lldx%lld subpages) + GDN=%lldL\n",
                  static_cast<long long>(s.n_qsa_layers), static_cast<long long>(s.block_tokens),
                  static_cast<long long>(s.block_tokens / s.subpage_tokens), static_cast<long long>(s.subpage_tokens),
                  static_cast<long long>(s.n_gdn_layers));
    os << buf;

    std::snprintf(buf, sizeof(buf),
                  "[KVLEDGER]   QSA INT8 Pool : %.1f MiB (idx=%.1f MiB, pt=%.2f MiB) | blocks=%lld/%lld free=%lld | max_tokens=%lld | slots=%lld/%lld\n",
                  to_mib(s.qsa_kv_pool_bytes), to_mib(s.qsa_idx_pool_bytes), to_mib(s.page_table_bytes),
                  static_cast<long long>(s.used_blocks), static_cast<long long>(s.total_blocks),
                  static_cast<long long>(s.free_blocks), static_cast<long long>(s.max_concurrent_tokens),
                  static_cast<long long>(s.active_slots), static_cast<long long>(s.max_slots));
    os << buf;

    std::snprintf(buf, sizeof(buf),
                  "[KVLEDGER]   GDN State     : %.1f MiB (%lld slots x %.1f MiB/slot)\n",
                  to_mib(s.gdn_state_bytes), static_cast<long long>(s.active_gdn_slots),
                  to_mib(s.gdn_state_per_slot_bytes));
    os << buf;

    std::snprintf(buf, sizeof(buf),
                  "[KVLEDGER]   VRAM Budget   : total=%.1f MiB | dense=%.1f MiB | mtp=%.1f MiB | expert_cache=%.1f MiB | headroom=%.1f MiB",
                  to_mib(s.total_vram_bytes), to_mib(s.dense_weights_bytes), to_mib(s.mtp_bytes),
                  to_mib(s.expert_cache_bytes), to_mib(s.headroom_bytes));
    os << buf;
    if (s.host_overflow_bytes > 0) {
        std::snprintf(buf, sizeof(buf), " | host_overflow=%.1f MiB", to_mib(s.host_overflow_bytes));
        os << buf;
    }
    os << "\n";
    return os.str();
}

void SharedKvPool::log_kv_ledger(std::FILE* out, const KvLedgerOverrides* overrides) const {
    if (out == nullptr) out = stderr;
    const std::string text = format_kv_ledger(overrides);
    std::fwrite(text.data(), 1, text.size(), out);
    std::fflush(out);
}

}  // namespace slender::core
