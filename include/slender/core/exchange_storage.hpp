#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <memory>
#include <utility>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace slender::core::detail {

// Non-owning views: the complement and exchange allocations retain their original
// owners until FileExpertSource::close(). Ownership changes via slot IDs; the
// physical buffer addresses, bytes and CUDA aliases stay in place. Requires fully mapped/pinned expert slots.
//
// Block sizes: `initialize` is the uniform geometry (every expert block the same size). `initialize_sized` takes a
// size per expert (a pack whose layers differ, as the GGUF's mixed i-quants): the spares are kept per size, and
// since a swap exchanges two experts of one layer, the buffer a commit hands back has the size of the one it took,
// so every size keeps its number of spares for good.
class ExchangeStorage {
public:
    struct View {
        uint8_t* host = nullptr;
        const uint8_t* device = nullptr;
    };

    bool initialize(const std::vector<uint64_t>& offsets, uint8_t* resident_host,
                    const uint8_t* resident_device, uint64_t resident_bytes,
                    uint8_t* exchange_host, const uint8_t* exchange_device,
                    size_t count, size_t blob_bytes, std::string& error) {
        error.clear();
        if (active()) { error = "exchange storage already initialized"; return false; }
        if (!resident_host || !resident_device || !exchange_host || !exchange_device ||
            !blob_bytes || !count || !resident_bytes || resident_bytes % blob_bytes ||
            count > std::numeric_limits<size_t>::max() / blob_bytes) {
            error = "invalid uniform mapped exchange geometry"; return false;
        }
        const size_t resident_slots = (size_t)(resident_bytes / blob_bytes);
        if (resident_slots > std::numeric_limits<size_t>::max() - count) {
            error = "exchange slot count overflow"; return false;
        }
        std::vector<bool> used(resident_slots, false);
        for (size_t i = 0; i < offsets.size(); ++i) {
            const uint64_t at = offsets[i];
            if (at == ~uint64_t{0}) continue;
            if (at >= resident_bytes || at % blob_bytes || used[(size_t)(at / blob_bytes)]) {
                error = "invalid or duplicate resident slot"; return false;
            }
            used[(size_t)(at / blob_bytes)] = true;
        }
        for (bool present : used) if (!present) {
            error = "unassigned resident slot"; return false;
        }
        const std::vector<uint64_t> sizes(offsets.size(), (uint64_t) blob_bytes);
        return initialize_sized(offsets, sizes, resident_host, resident_device, resident_bytes, exchange_host,
                                exchange_device, (uint64_t) count * (uint64_t) blob_bytes, count, 0, error);
    }

    /// The exchange allocation `initialize_sized` lays out: `count - bounce` buffers of every distinct size in
    /// `sizes` (zeros skipped), then `bounce` buffers of the largest.  0 when the geometry is empty or overflows.
    static uint64_t exchange_bytes_needed(const std::vector<uint64_t>& sizes, size_t count, size_t bounce) {
        const std::vector<size_t> classes = classes_of(sizes);
        if (classes.empty() || count == 0 || bounce > count) return 0;
        uint64_t sum = 0;
        for (const size_t c : classes) sum += c;
        const uint64_t lim = std::numeric_limits<uint64_t>::max();
        if (sum > lim / count) return 0;
        return (uint64_t) (count - bounce) * sum + (uint64_t) bounce * classes.back();
    }

    /// Slab-pooled exchange allocation (`initialize_slab`): allocates a single shared pinned slab of
    /// `count * max(sizes)` bytes instead of `count * sum(distinct sizes)`.  Drops pinned exchange RAM by 3-5x on
    /// mixed-quant models (e.g. 0.54-0.84 GiB -> 0.16-0.21 GiB) while preserving zero-copy pointer rotation.
    static uint64_t exchange_slab_bytes_needed(const std::vector<uint64_t>& sizes, size_t count, size_t bounce) {
        const std::vector<size_t> classes = classes_of(sizes);
        if (classes.empty() || count == 0 || bounce > count) return 0;
        const uint64_t max_b = (uint64_t) classes.back();
        if (max_b > std::numeric_limits<uint64_t>::max() / count) return 0;
        return (uint64_t) count * max_b;
    }

    /// `sizes[i]`: expert i's block size (its layer's).  Spare ordinals `q < count - bounce` exist in every size;
    /// the last `bounce` ordinals only in the largest (buffers that are staged through and never committed).
    bool initialize_sized(const std::vector<uint64_t>& offsets, const std::vector<uint64_t>& sizes,
                          uint8_t* resident_host, const uint8_t* resident_device, uint64_t resident_bytes,
                          uint8_t* exchange_host, const uint8_t* exchange_device, uint64_t exchange_bytes,
                          size_t count, size_t bounce, std::string& error) {
        error.clear();
        if (active()) { error = "exchange storage already initialized"; return false; }
        if (!resident_host || !resident_device || !exchange_host || !exchange_device || !count || bounce > count ||
            !resident_bytes || sizes.size() != offsets.size()) {
            error = "invalid mapped exchange geometry"; return false;
        }
        const std::vector<size_t> classes = classes_of(sizes);
        const uint64_t need = exchange_bytes_needed(sizes, count, bounce);
        if (classes.empty() || need == 0 || need > exchange_bytes ||
            classes.size() > std::numeric_limits<size_t>::max() / count) {
            error = "the exchange allocation does not hold the spares of every block size"; return false;
        }
        auto experts = std::make_unique<std::atomic<size_t>[]>(offsets.size());
        std::vector<View> tmp_buffers;
        std::vector<size_t> tmp_buffer_bytes;
        std::vector<std::pair<uint64_t, uint64_t>> spans;   // (offset, size) of the resident blocks: none may overlap
        for (size_t i = 0; i < offsets.size(); ++i) {
            const uint64_t at = offsets[i];
            experts[i].store(kAbsent, std::memory_order_relaxed);
            if (at == ~uint64_t{0}) continue;
            if (sizes[i] == 0 || at >= resident_bytes || sizes[i] > resident_bytes - at) {
                error = "invalid resident slot"; return false;
            }
            experts[i].store(tmp_buffers.size(), std::memory_order_relaxed);
            tmp_buffers.push_back({resident_host + (size_t) at, resident_device + (size_t) at});
            tmp_buffer_bytes.push_back((size_t) sizes[i]);
            spans.emplace_back(at, sizes[i]);
        }
        std::sort(spans.begin(), spans.end());
        for (size_t i = 1; i < spans.size(); ++i)
            if (spans[i - 1].first + spans[i - 1].second > spans[i].first) {
                error = "invalid or duplicate resident slot"; return false;
            }
        std::vector<size_t> spares(classes.size() * count, kAbsent);
        uint64_t at = 0;
        for (size_t c = 0; c < classes.size(); ++c)
            for (size_t q = 0; q < count; ++q) {
                if (q >= count - bounce && c + 1 != classes.size()) continue;   // the bounce ordinals: the largest size only
                spares[c * count + q] = tmp_buffers.size();
                tmp_buffers.push_back({exchange_host + (size_t) at, exchange_device + (size_t) at});
                tmp_buffer_bytes.push_back(classes[c]);
                at += classes[c];
            }
        auto buf_arr = std::make_unique<View[]>(tmp_buffers.size());
        auto bytes_arr = std::make_unique<size_t[]>(tmp_buffer_bytes.size());
        std::copy(tmp_buffers.begin(), tmp_buffers.end(), buf_arr.get());
        std::copy(tmp_buffer_bytes.begin(), tmp_buffer_bytes.end(), bytes_arr.get());
        experts_ = std::move(experts);
        expert_count_ = offsets.size();
        expert_bytes_.assign(sizes.begin(), sizes.end());
        spares_.swap(spares);
        buffers_ = std::move(buf_arr);
        buffer_bytes_ = std::move(bytes_arr);
        buf_count_ = tmp_buffers.size();
        buf_cap_ = tmp_buffers.size();
        classes_ = classes;
        count_ = count;
        bounce_ = bounce;
        slab_mode_ = false;
        blob_bytes_ = classes.back();
        return true;
    }

    /// Slab-pooled initializer: shares one `exchange_slab_bytes_needed()` pinned allocation across all size classes
    /// via per-class free lists + lazy carving from a fixed-capacity buffer table (never reallocates, thread-safe
    /// for concurrent `resident()` readers).
    bool initialize_slab(const std::vector<uint64_t>& offsets, const std::vector<uint64_t>& sizes,
                         uint8_t* resident_host, const uint8_t* resident_device, uint64_t resident_bytes,
                         uint8_t* exchange_host, const uint8_t* exchange_device, uint64_t exchange_bytes,
                         size_t count, size_t bounce, std::string& error) {
        error.clear();
        if (active()) { error = "exchange storage already initialized"; return false; }
        if (!resident_host || !resident_device || !exchange_host || !exchange_device || !count || bounce > count ||
            !resident_bytes || sizes.size() != offsets.size()) {
            error = "invalid mapped exchange geometry"; return false;
        }
        const std::vector<size_t> classes = classes_of(sizes);
        const uint64_t need = exchange_slab_bytes_needed(sizes, count, bounce);
        if (classes.empty() || need == 0 || need > exchange_bytes) {
            error = "the exchange slab allocation is too small"; return false;
        }
        if (classes.size() == 1) {
            return initialize_sized(offsets, sizes, resident_host, resident_device, resident_bytes,
                                    exchange_host, exchange_device, exchange_bytes, count, bounce, error);
        }
        auto experts = std::make_unique<std::atomic<size_t>[]>(offsets.size());
        std::vector<View> res_buffers;
        std::vector<size_t> res_buffer_bytes;
        std::vector<std::pair<uint64_t, uint64_t>> spans;
        for (size_t i = 0; i < offsets.size(); ++i) {
            const uint64_t at = offsets[i];
            experts[i].store(kAbsent, std::memory_order_relaxed);
            if (at == ~uint64_t{0}) continue;
            if (sizes[i] == 0 || at >= resident_bytes || sizes[i] > resident_bytes - at) {
                error = "invalid resident slot"; return false;
            }
            experts[i].store(res_buffers.size(), std::memory_order_relaxed);
            res_buffers.push_back({resident_host + (size_t) at, resident_device + (size_t) at});
            res_buffer_bytes.push_back((size_t) sizes[i]);
            spans.emplace_back(at, sizes[i]);
        }
        std::sort(spans.begin(), spans.end());
        for (size_t i = 1; i < spans.size(); ++i)
            if (spans[i - 1].first + spans[i - 1].second > spans[i].first) {
                error = "invalid or duplicate resident slot"; return false;
            }
        const size_t n_exch = count - bounce;
        const uint64_t bounce_bytes = (uint64_t) bounce * (uint64_t) classes.back();
        const uint64_t slab_bytes = exchange_bytes - bounce_bytes;
        const size_t max_slab_bufs = (size_t) std::min<uint64_t>(slab_bytes / (uint64_t) classes.front(), 65536ull);
        const size_t cap = res_buffers.size() + bounce + max_slab_bufs;
        auto buf_arr = std::make_unique<View[]>(cap);
        auto bytes_arr = std::make_unique<size_t[]>(cap);
        std::copy(res_buffers.begin(), res_buffers.end(), buf_arr.get());
        std::copy(res_buffer_bytes.begin(), res_buffer_bytes.end(), bytes_arr.get());
        size_t bcnt = res_buffers.size();
        uint64_t at = 0;
        std::vector<size_t> bounce_ids(bounce, kAbsent);
        for (size_t b = 0; b < bounce; ++b) {
            bounce_ids[b] = bcnt;
            buf_arr[bcnt] = {exchange_host + (size_t) at, exchange_device + (size_t) at};
            bytes_arr[bcnt] = classes.back();
            ++bcnt;
            at += classes.back();
        }
        std::vector<std::vector<size_t>> class_free(classes.size());
        // Seed a small guaranteed floor per size class (<= half the slab) so no class can ever be starved,
        // leaving the rest of the slab for lazy on-demand carving matching actual routing demand.
        if (n_exch >= classes.size()) {
            const size_t seed = std::max<size_t>(1, n_exch / (2 * classes.size()));
            const uint64_t seed_limit = bounce_bytes + slab_bytes / 2;
            for (size_t c = 0; c < classes.size(); ++c) {
                for (size_t k = 0; k < seed; ++k) {
                    if (at + classes[c] > seed_limit && k >= 1) break;
                    if (at + classes[c] > exchange_bytes || bcnt >= cap) break;
                    class_free[c].push_back(bcnt);
                    buf_arr[bcnt] = {exchange_host + (size_t) at, exchange_device + (size_t) at};
                    bytes_arr[bcnt] = classes[c];
                    ++bcnt;
                    at += classes[c];
                }
            }
        }
        experts_ = std::move(experts);
        expert_count_ = offsets.size();
        expert_bytes_.assign(sizes.begin(), sizes.end());
        spares_.clear();
        buffers_ = std::move(buf_arr);
        buffer_bytes_ = std::move(bytes_arr);
        buf_count_ = bcnt;
        buf_cap_ = cap;
        classes_ = classes;
        count_ = count;
        bounce_ = bounce;
        slab_mode_ = true;
        slab_host_ = exchange_host;
        slab_device_ = exchange_device;
        slab_at_ = at;
        slab_end_ = exchange_bytes;
        bounce_ids_.swap(bounce_ids);
        class_free_.swap(class_free);
        bound_buf_.assign(n_exch, kAbsent);
        bound_class_.assign(n_exch, kAbsent);
        bound_active_.assign(n_exch, 0);
        blob_bytes_ = classes.back();
        return true;
    }

    bool active() const { return blob_bytes_ != 0; }
    bool slab_pooled() const { return slab_mode_; }
    View resident(size_t expert) const {
        if (expert >= expert_count_) return {};
        const size_t slot = experts_[expert].load(std::memory_order_acquire);
        return slot != kAbsent ? buffers_[slot] : View{};
    }
    /// Spare `q` of the largest block size (any block fits it).
    View spare(size_t q) const { return active() ? spare(q, blob_bytes_) : View{}; }
    /// Spare `q` of blocks of exactly `bytes`.
    View spare(size_t q, size_t bytes) const {
        const size_t c = class_of(bytes);
        if (c == kAbsent || q >= count_) return {};
        if (!slab_mode_) {
            const size_t id = spares_[c * count_ + q];
            return id != kAbsent ? buffers_[id] : View{};
        }
        const size_t n_exch = count_ - bounce_;
        if (q >= n_exch) {
            if (c + 1 != classes_.size()) return {};
            const size_t id = bounce_ids_[q - n_exch];
            return id != kAbsent ? buffers_[id] : View{};
        }
        if (bound_buf_[q] != kAbsent) {
            if (bound_class_[q] == c) {
                bound_active_[q] = 1;
                return buffers_[bound_buf_[q]];
            }
            class_free_[bound_class_[q]].push_back(bound_buf_[q]);
            bound_buf_[q] = kAbsent;
            bound_class_[q] = kAbsent;
            bound_active_[q] = 0;
        }
        size_t id = kAbsent;
        if (!class_free_[c].empty()) {
            id = class_free_[c].back();
            class_free_[c].pop_back();
        } else if (slab_at_ + (uint64_t) classes_[c] <= slab_end_ && buf_count_ < buf_cap_) {
            id = buf_count_++;
            buffers_[id] = {slab_host_ + (size_t) slab_at_, slab_device_ + (size_t) slab_at_};
            buffer_bytes_[id] = classes_[c];
            slab_at_ += (uint64_t) classes_[c];
        } else {
            for (size_t j = 0; j < n_exch; ++j) {
                if (j != q && !bound_active_[j] && bound_buf_[j] != kAbsent && bound_class_[j] == c) {
                    id = bound_buf_[j];
                    bound_buf_[j] = kAbsent;
                    bound_class_[j] = kAbsent;
                    break;
                }
            }
        }
        if (id == kAbsent) return {};
        bound_buf_[q] = id;
        bound_class_[q] = c;
        bound_active_[q] = 1;
        return buffers_[id];
    }

    // Only after every CPU reader and H2D copy of `in` has completed, and `out`
    // has landed in spare(q, bytes). No allocation, memcpy, or CUDA operation here.
    bool commit(size_t in, size_t out, size_t q, const uint8_t* staged, size_t bytes) {
        const size_t c = class_of(bytes);
        if (in >= expert_count_ || out >= expert_count_ || c == kAbsent || q >= count_ || !staged) return false;
        const size_t incoming_slot = experts_[in].load(std::memory_order_acquire);
        if (incoming_slot == kAbsent || experts_[out].load(std::memory_order_acquire) != kAbsent ||
            buffer_bytes_[incoming_slot] != bytes || expert_bytes_[out] != bytes)
            return false;
        if (!slab_mode_) {
            size_t& spare_id = spares_[c * count_ + q];
            if (spare_id == kAbsent || buffers_[spare_id].host != staged) return false;
            // A background router lookahead can query residency to skip redundant
            // file prefetches. Publish one atomic slot ID; the pointer/alias pair is
            // immutable. Actual compute readers still obey the completion contract.
            experts_[out].store(spare_id, std::memory_order_release);
            spare_id = incoming_slot;
            experts_[in].store(kAbsent, std::memory_order_release);
            ++exchanges_;
            avoided_bytes_ += bytes;
            return true;
        }
        const size_t n_exch = count_ - bounce_;
        if (q >= n_exch || bound_buf_[q] == kAbsent || bound_class_[q] != c || buffers_[bound_buf_[q]].host != staged)
            return false;
        experts_[out].store(bound_buf_[q], std::memory_order_release);
        bound_buf_[q] = incoming_slot;
        bound_active_[q] = 0;
        experts_[in].store(kAbsent, std::memory_order_release);
        ++exchanges_;
        avoided_bytes_ += bytes;
        return true;
    }

    void release_active_spares() {
        std::fill(bound_active_.begin(), bound_active_.end(), (uint8_t) 0);
    }

    uint64_t exchanges() const { return exchanges_; }
    uint64_t avoided_bytes() const { return avoided_bytes_; } // memcpy payload, not read+write total
    size_t block_sizes() const { return classes_.size(); }
    void clear() {
        experts_.reset(); expert_count_ = 0; expert_bytes_.clear();
        buffers_.reset(); buffer_bytes_.reset(); buf_count_ = 0; buf_cap_ = 0;
        spares_.clear(); classes_.clear();
        bounce_ids_.clear(); class_free_.clear(); bound_buf_.clear(); bound_class_.clear(); bound_active_.clear();
        slab_host_ = nullptr; slab_device_ = nullptr; slab_at_ = 0; slab_end_ = 0; slab_mode_ = false;
        count_ = 0; bounce_ = 0; blob_bytes_ = 0; exchanges_ = avoided_bytes_ = 0;
    }

private:
    static constexpr size_t kAbsent = std::numeric_limits<size_t>::max();
    static std::vector<size_t> classes_of(const std::vector<uint64_t>& sizes) {
        std::vector<size_t> c;
        for (const uint64_t b : sizes)
            if (b != 0 && b <= std::numeric_limits<size_t>::max()) c.push_back((size_t) b);
        std::sort(c.begin(), c.end());
        c.erase(std::unique(c.begin(), c.end()), c.end());
        return c;
    }
    size_t class_of(size_t bytes) const {
        const auto it = std::lower_bound(classes_.begin(), classes_.end(), bytes);
        return it != classes_.end() && *it == bytes ? (size_t) (it - classes_.begin()) : kAbsent;
    }
    std::unique_ptr<std::atomic<size_t>[]> experts_;
    size_t expert_count_ = 0;
    std::vector<uint64_t> expert_bytes_; // each expert's block size, immutable
    mutable std::unique_ptr<View[]> buffers_; // immutable fixed-capacity table; safe for lock-free concurrent resident()
    mutable std::unique_ptr<size_t[]> buffer_bytes_; // each buffer's block size, immutable once carved
    mutable size_t buf_count_ = 0;
    size_t buf_cap_ = 0;
    std::vector<size_t> spares_; // [size class * count_ + q]; legacy per-class mode
    std::vector<size_t> classes_; // the distinct block sizes, ascending
    // Slab-pooled state (touched only by the serialized cache manager):
    bool slab_mode_ = false;
    uint8_t* slab_host_ = nullptr;
    const uint8_t* slab_device_ = nullptr;
    mutable uint64_t slab_at_ = 0;
    uint64_t slab_end_ = 0;
    std::vector<size_t> bounce_ids_;
    mutable std::vector<std::vector<size_t>> class_free_;
    mutable std::vector<size_t> bound_buf_;
    mutable std::vector<size_t> bound_class_;
    mutable std::vector<uint8_t> bound_active_;
    size_t count_ = 0;
    size_t bounce_ = 0;
    size_t blob_bytes_ = 0; // the largest block size; 0 = not initialized
    uint64_t exchanges_ = 0, avoided_bytes_ = 0;
};

} // namespace slender::core::detail
