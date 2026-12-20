// src/ngram/ple_reader.cpp - see include/slender/ngram/ple_reader.hpp.
#include "slender/ngram/ple_reader.hpp"
#include "slender/platform/aux_cpus.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <mutex>
#include <thread>
#include <unordered_map>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace slender::ngram {

using platform::Completion;
using platform::DirectFile;
using platform::now_us;

double ReaderStats::percentile(double q) const {
    if (read_us.empty()) return 0.0;
    std::vector<float> v(read_us);
    const size_t k = std::min(v.size() - 1, (size_t) (q * (double) (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + (ptrdiff_t) k, v.end());
    return v[k];
}

namespace {

constexpr size_t LATENCY_RING = 65536;
constexpr uint32_t WAYS = 8;
constexpr uint32_t EMPTY = 0xFFFFFFFFu;
constexpr uint32_t kMaxCoalescePages = 4;                  // 16 KiB max contiguous direct-I/O read span
constexpr uint32_t kSlotBytes = kMaxCoalescePages * PAGE;  // 16 KiB per aligned bounce slot
constexpr int kHarvestBatch = 128;                         // completions harvested per DirectFile::wait()

#if defined(_WIN32)
// Pin the PleReader IOCP worker to a non-host SMT sibling on Windows (staying off CPU 0 and off the last
// physical core where --host-core last places the doorbell thread) unless SLENDER_AUX_CPUS=off.
void pin_ple_io_worker_win() {
    if (const char* ac = std::getenv("SLENDER_AUX_CPUS")) {
        if (std::strcmp(ac, "off") == 0 || std::strcmp(ac, "0") == 0) return;
    }
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) return;
    std::vector<char> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore,
                                          reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len))
        return;
    std::vector<int> siblings;
    for (const char* p = buf.data(); p < buf.data() + len;) {
        const auto* e = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(p);
        if (e->Relationship == RelationProcessorCore) {
            int seen = 0;
            for (WORD gi = 0; gi < e->Processor.GroupCount; ++gi) {
                const GROUP_AFFINITY& ga = e->Processor.GroupMask[gi];
                for (int bit = 0; bit < 64; ++bit) {
                    if (ga.Mask & (KAFFINITY(1) << bit)) {
                        if (++seen == 2) siblings.push_back((int) (ga.Group * 64 + bit));
                    }
                }
            }
        }
        p += e->Size;
    }
    if (siblings.empty()) return;
    // Prefer the second-to-last physical core's SMT sibling (avoids both CPU 0 and the last core / host core).
    const int target_cpu = siblings.size() >= 3 ? siblings[siblings.size() - 2] : siblings.back();
    ULONG bytes = 0;
    if (!GetSystemCpuSetInformation(nullptr, 0, &bytes, GetCurrentProcess(), 0) &&
        GetLastError() != ERROR_INSUFFICIENT_BUFFER)
        return;
    std::vector<unsigned char> csbuf(bytes);
    if (bytes == 0 ||
        !GetSystemCpuSetInformation(reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(csbuf.data()), bytes, &bytes,
                                    GetCurrentProcess(), 0))
        return;
    constexpr size_t hdr_sz = offsetof(SYSTEM_CPU_SET_INFORMATION, CpuSet);
    for (size_t off = 0; off + hdr_sz <= bytes;) {
        const auto* info = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(csbuf.data() + off);
        if (info->Size < hdr_sz || info->Size > bytes - off) break;
        if (info->Type == CpuSetInformation && info->Size >= sizeof(SYSTEM_CPU_SET_INFORMATION) &&
            info->CpuSet.Group == (WORD) (target_cpu / 64) &&
            info->CpuSet.LogicalProcessorIndex == (BYTE) (target_cpu & 63) &&
            (!info->CpuSet.Allocated || info->CpuSet.AllocatedToTargetProcess)) {
            ULONG id = info->CpuSet.Id;
            (void) SetThreadSelectedCpuSets(GetCurrentThread(), &id, 1);
            return;
        }
        off += info->Size;
    }
}
#endif

/// Cache-line-blocked 4-bit Count-Min Sketch (d=4 banks per 64 B block) + 2-hash 1-bit Doorkeeper for W-TinyLFU.
/// Prevents one-hit-wonder cold tokens from polluting frequency counts or evicting hot syntax/punctuation rows.
struct TinyLfuSketch {
    uint64_t block_mask = 0;
    uint64_t dk_mask = 0;
    std::vector<uint64_t> cms;   // num_blocks * 8 uint64_t (64 B per block = 4 x 16 B banks = 128 x 4-bit counters)
    std::vector<uint64_t> dk;    // 1-bit Doorkeeper Bloom filter
    uint64_t adds = 0;
    uint64_t reset_at = 0;

    static uint64_t mix64(uint64_t x) {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ull;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebull;
        x ^= x >> 31;
        return x;
    }

    static uint64_t next_pow2(uint64_t v) {
        uint64_t p = 1;
        while (p < v && p < (1ull << 30)) p <<= 1;
        return p;
    }

    void init(uint64_t cache_rows) {
        if (cache_rows == 0) {
            cms.clear();
            cms.shrink_to_fit();
            dk.clear();
            dk.shrink_to_fit();
            block_mask = dk_mask = adds = reset_at = 0;
            return;
        }
        const uint64_t per_bank = std::max<uint64_t>(512, next_pow2(cache_rows));
        const uint64_t num_blocks = per_bank / 32;
        block_mask = num_blocks - 1;
        cms.assign((size_t) (num_blocks * 8), 0ull);

        const uint64_t dk_bits = std::max<uint64_t>(1024, next_pow2(cache_rows * 2));
        dk_mask = dk_bits - 1;
        dk.assign((size_t) (dk_bits / 64), 0ull);

        adds = 0;
        reset_at = std::max<uint64_t>(256, cache_rows * 8);
    }

    bool dk_test_and_set(uint64_t h) {
        const uint64_t b0 = h & dk_mask;
        const uint64_t b1 = (h >> 23) & dk_mask;
        const uint64_t m0 = 1ull << (b0 & 63u);
        const uint64_t m1 = 1ull << (b1 & 63u);
        const bool seen = ((dk[(size_t) (b0 >> 6)] & m0) != 0) && ((dk[(size_t) (b1 >> 6)] & m1) != 0);
        dk[(size_t) (b0 >> 6)] |= m0;
        dk[(size_t) (b1 >> 6)] |= m1;
        return seen;
    }

    bool dk_test(uint64_t h) const {
        const uint64_t b0 = h & dk_mask;
        const uint64_t b1 = (h >> 23) & dk_mask;
        return (((dk[(size_t) (b0 >> 6)] >> (b0 & 63u)) & 1ull) != 0) &&
               (((dk[(size_t) (b1 >> 6)] >> (b1 & 63u)) & 1ull) != 0);
    }

    void reset() {
        for (uint64_t& w : cms) w = (w >> 1) & 0x7777777777777777ull;
        std::fill(dk.begin(), dk.end(), 0ull);
        adds >>= 1;
    }

    void increment(uint32_t row) {
        if (cms.empty()) return;
        const uint64_t h = mix64(row);
        if (!dk_test_and_set(h)) {
            if (++adds >= reset_at) reset();
            return;
        }
        const uint64_t blk = (h >> 16) & block_mask;
        uint64_t* base = &cms[(size_t) (blk * 8)];
        const uint32_t h2 = (uint32_t) (h ^ (h >> 32));
        bool inc_any = false;
        for (int i = 0; i < 4; ++i) {
            const uint32_t idx = (h2 >> (i * 5)) & 31u;
            uint64_t& w = base[(size_t) (i * 2 + (idx >> 4))];
            const unsigned shift = (idx & 15u) * 4u;
            if (((w >> shift) & 0xFull) < 15u) {
                w += (1ull << shift);
                inc_any = true;
            }
        }
        if (inc_any && ++adds >= reset_at) reset();
    }

    uint32_t estimate(uint32_t row) const {
        if (cms.empty()) return 0;
        const uint64_t h = mix64(row);
        const uint32_t dk_hit = dk_test(h) ? 1u : 0u;
        const uint64_t blk = (h >> 16) & block_mask;
        const uint64_t* base = &cms[(size_t) (blk * 8)];
        const uint32_t h2 = (uint32_t) (h ^ (h >> 32));
        uint32_t mn = 15u;
        for (int i = 0; i < 4; ++i) {
            const uint32_t idx = (h2 >> (i * 5)) & 31u;
            const uint64_t w = base[(size_t) (i * 2 + (idx >> 4))];
            const uint32_t c = (uint32_t) ((w >> ((idx & 15u) * 4u)) & 0xFull);
            if (c < mn) mn = c;
        }
        return mn + dk_hit;
    }
};

/// Set-associative 8-way row cache with W-TinyLFU admission (way 0 = recency window, ways 1..7 = 4-bit CMS
/// TinyLFU frequency-filtered main cache; SLENDER_PLE_TINYLFU=0 falls back to legacy round-robin for A/B).
/// Bounded by construction; 100% bit-exact row lookup.
struct RowCache {
    uint64_t sets = 0;
    uint32_t rb = ROW_BYTES;        // bytes per row
    bool use_tinylfu = true;        // SLENDER_PLE_TINYLFU (default 1)
    std::vector<uint32_t> keys;     // sets * WAYS
    std::vector<uint8_t> data;      // sets * WAYS * rb
    std::vector<uint8_t> next;      // per-set clock/RR pointer
    std::vector<uint8_t> ref;       // per-set 8-bit hit mask (bit w = way w hit since last sweep)
    TinyLfuSketch sketch;
    uint64_t used = 0;

    void init(uint64_t rows, uint32_t row_bytes = ROW_BYTES, bool tinylfu = true) {
        sets = rows / WAYS;
        rb = row_bytes;
        use_tinylfu = tinylfu && sets > 0;
        keys.assign((size_t) (sets * WAYS), EMPTY);
        data.assign((size_t) (sets * WAYS * rb), 0);
        next.assign((size_t) sets, use_tinylfu ? (uint8_t) 1 : (uint8_t) 0);
        if (use_tinylfu) {
            ref.assign((size_t) sets, 0);
            sketch.init(sets * WAYS);
        } else {
            ref.clear();
            ref.shrink_to_fit();
            sketch.init(0);
        }
        used = 0;
    }
    static uint64_t mix(uint32_t r) {
        uint64_t x = r * 0x9E3779B97F4A7C15ull;
        return x ^ (x >> 29);
    }
    const uint8_t* find(uint32_t row) {
        if (sets == 0) return nullptr;
        if (use_tinylfu) sketch.increment(row);
        const uint64_t s = mix(row) % sets;
        const uint64_t base = s * WAYS;
        for (uint32_t w = 0; w < WAYS; ++w) {
            if (keys[(size_t) (base + w)] == row) {
                if (use_tinylfu) ref[(size_t) s] |= (uint8_t) (1u << w);
                return &data[(size_t) ((base + w) * rb)];
            }
        }
        return nullptr;
    }
    /// Returns true if the row entered cache (or replaced a colder entry), false if a candidate was rejected by TinyLFU.
    bool insert(uint32_t row, const uint8_t* bytes) {
        if (sets == 0) return false;
        const uint64_t s = mix(row) % sets;
        const uint64_t base = s * WAYS;
        for (uint32_t w = 0; w < WAYS; ++w) {
            if (keys[(size_t) (base + w)] == row) return true;
        }
        if (!use_tinylfu) {
            uint32_t w = next[(size_t) s];
            next[(size_t) s] = (uint8_t) ((w + 1) % WAYS);
            if (keys[(size_t) (base + w)] == EMPTY) ++used;
            keys[(size_t) (base + w)] = row;
            std::memcpy(&data[(size_t) ((base + w) * rb)], bytes, rb);
            return true;
        }
        // Fill any EMPTY way first so warmup never drops entries.
        for (uint32_t w = 0; w < WAYS; ++w) {
            if (keys[(size_t) (base + w)] == EMPTY) {
                keys[(size_t) (base + w)] = row;
                std::memcpy(&data[(size_t) ((base + w) * rb)], bytes, rb);
                ref[(size_t) s] &= (uint8_t) ~(1u << w);
                ++used;
                return true;
            }
        }
        // W-TinyLFU: the newly fetched row enters Window (way 0); the displaced window occupant `cand`
        // competes against the minimum-frequency victim in Main (ways 1..7) via the 4-bit CMS.
        const uint32_t cand = keys[(size_t) base];
        const bool cand_hit_in_win = (ref[(size_t) s] & 1u) != 0;
        uint32_t hand = next[(size_t) s];
        if (hand < 1u || hand >= WAYS) hand = 1u;
        uint32_t best_w = hand;
        uint32_t best_f = 100u;
        bool best_r = true;
        for (uint32_t k = 0; k < WAYS - 1u; ++k) {
            const uint32_t w = 1u + ((hand - 1u + k) % (WAYS - 1u));
            const uint32_t f = sketch.estimate(keys[(size_t) (base + w)]);
            const bool r = (ref[(size_t) s] & (1u << w)) != 0;
            if (f < best_f || (f == best_f && !r && best_r)) {
                best_f = f;
                best_r = r;
                best_w = w;
                if (best_f == 0u && !best_r) break;
            }
        }
        if (best_r) ref[(size_t) s] &= 1u;  // clock second-chance sweep on main ways
        const uint32_t cand_f = sketch.estimate(cand);
        const bool admit_to_main = (cand_f > best_f) || (cand_f == best_f && (cand_hit_in_win || !best_r));
        if (admit_to_main) {
            keys[(size_t) (base + best_w)] = cand;
            std::memcpy(&data[(size_t) ((base + best_w) * rb)], &data[(size_t) (base * rb)], rb);
            if (cand_hit_in_win) ref[(size_t) s] |= (uint8_t) (1u << best_w);
            else ref[(size_t) s] &= (uint8_t) ~(1u << best_w);
            next[(size_t) s] = (uint8_t) (1u + (best_w % (WAYS - 1u)));
        }
        keys[(size_t) base] = row;
        std::memcpy(&data[(size_t) (base * rb)], bytes, rb);
        ref[(size_t) s] &= (uint8_t) ~1u;
        return admit_to_main;
    }
};

struct Use {
    uint32_t row;
    uint32_t in_page;      // byte offset of the row inside the read buffer
    uint8_t* dst;
};

struct Miss {
    uint64_t first;        // page-aligned file offset
    uint32_t length;       // PAGE or 2 * PAGE
    uint32_t row;
    uint32_t in_page;
    uint32_t order;        // original index in `rows` (keeps merge order deterministic)
    uint8_t* dst;
};

struct Job {
    uint64_t offset = 0;   // aligned file offset
    uint32_t length = 0;   // PAGE .. kSlotBytes (coalesced contiguous 4 KiB pages, up to 16 KiB)
    uint32_t ticket = 0;
    uint32_t use_begin = 0;// slice [use_begin, use_begin + use_count) in TicketState::uses
    uint32_t use_count = 0;
    double issued_us = 0;
    bool keepalive = false;// no rows and no ticket: it only keeps the SSD awake (`set_keepalive`)
};

struct TicketState {
    uint32_t pending = 0;  // jobs not yet completed
    std::vector<Use> uses; // flat per-ticket use array (1 allocation per ticket instead of 1 per page)
};

// Stable 3-pass 8-bit LSD radix sort by page index (first >> 12) for large batches (< 2^24 pages = 64 GiB).
// Preserves input `order` within equal pages with zero allocations (uses reusable `tmp` buffer).
void sort_misses_by_page(Miss* data, size_t n, uint64_t max_page, std::vector<Miss>& tmp) {
    if (n <= 1) return;
    if (n < 2048 || max_page >= (1ull << 24)) {
        std::sort(data, data + n, [](const Miss& a, const Miss& b) {
            return a.first != b.first ? a.first < b.first : a.order < b.order;
        });
        return;
    }
    tmp.resize(n);
    Miss* src = data;
    Miss* dst = tmp.data();
    const int passes = (max_page < (1ull << 16)) ? 2 : 3;
    for (int p = 0; p < passes; ++p) {
        const unsigned shift = 12u + (unsigned) p * 8u;
        uint32_t count[256] = {};
        for (size_t i = 0; i < n; ++i) ++count[(src[i].first >> shift) & 0xFFu];
        uint32_t sum = 0;
        for (int b = 0; b < 256; ++b) {
            const uint32_t c = count[b];
            count[b] = sum;
            sum += c;
        }
        for (size_t i = 0; i < n; ++i) {
            const uint32_t b = (uint32_t) ((src[i].first >> shift) & 0xFFu);
            dst[count[b]++] = src[i];
        }
        std::swap(src, dst);
    }
    if (src != data) std::memcpy(data, src, n * sizeof(Miss));
}

}  // namespace

// THREADING. With `io_thread` (the default) one worker thread owns every DirectFile call: it submits queued jobs
// and reaps completions, so `issue` on the caller's thread only builds jobs and wakes it (~11 us per ReadFile
// no longer lands on the host loop). `mu` guards everything below except `file`, which only the worker touches
// (plus `wake`, which is thread-safe). Without `io_thread` the caller does all of it, as before.
struct PleReader::Impl {
    DirectFile file;
    uint64_t table_offset = 0;
    uint64_t n_rows = 0;
    uint32_t row_bytes = ROW_BYTES;
    uint32_t max_inflight = 0;
    uint8_t* slab = nullptr;              // max_inflight slots of kSlotBytes (16 KiB, 4 KiB aligned)
    std::vector<uint32_t> free_slots;
    std::vector<Job> inflight;            // indexed by slot
    std::vector<Completion> delayed;      // completed but held back by fault injection
    std::deque<Job> queue;                // not yet submitted
    std::unordered_map<uint32_t, TicketState> tickets;
    std::vector<Miss> scratch_misses;     // reusable flat dedup scratch for large batches (0 per-page allocs)
    std::vector<Miss> scratch_misses_tmp; // reusable radix-sort staging buffer
    uint32_t next_ticket = 1;
    RowCache cache;
    ReaderStats stats;
    size_t ring_pos = 0;
    double delay_us = 0;
    std::string error;
    // the keep-alive (`set_keepalive`), steady-clock microseconds; `keep_us` 0 = off
    double keep_us = 0;
    double keep_window_us = 0;
    double last_issue_us = 0;             // the last `issue`
    double last_read_us = 0;              // the last read that went out, rows or keep-alive
    uint64_t rng = 0x9E3779B97F4A7C15ull;

    bool threaded = false;
    bool stop = false;
    std::mutex mu;
    std::condition_variable cv_work;      // worker: there is something to submit
    std::condition_variable cv_done;      // collectors: a ticket may have completed
    std::thread worker;

    uint8_t* slot_buf(uint32_t s) { return slab + (size_t) s * kSlotBytes; }
    bool busy() const { return free_slots.size() < max_inflight || !delayed.empty(); }

    void cancel_queued() {
        for (const Job& job : queue) {
            auto it = tickets.find(job.ticket);
            if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
        }
        queue.clear();
    }

    void record_latency(double us) {
        stats.read_us_sum += us;
        if (stats.read_us.size() < LATENCY_RING) stats.read_us.push_back((float) us);
        else stats.read_us[ring_pos++ % LATENCY_RING] = (float) us;
    }

    bool pump() {
        while (!queue.empty() && !free_slots.empty()) {
            const uint32_t s = free_slots.back();
            free_slots.pop_back();
            inflight[s] = std::move(queue.front());
            queue.pop_front();
            Job& j = inflight[s];
            j.issued_us = now_us();
            std::string kerr;             // a keep-alive read that cannot go out must not fail the reader
            if (!file.submit(j.offset, slot_buf(s), j.length, s, j.keepalive ? kerr : error)) {
                if (j.keepalive) {                 // no more of them: the SSD may sleep as before
                    keep_us = 0;
                    j.keepalive = false;
                    free_slots.push_back(s);
                    continue;
                }
                j.use_begin = j.use_count = 0;
                auto it = tickets.find(j.ticket);
                if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
                free_slots.push_back(s);
                cancel_queued();
                return false;
            }
            last_read_us = j.issued_us;
            if (!j.keepalive) {                    // a keep-alive read counts when it completes (`finish`)
                stats.submit_us += now_us() - j.issued_us;
                ++stats.reads;
            }
        }
        return true;
    }

    /// When the next keep-alive read is due, or < 0 when none is: it is off, the reader failed, or no rows
    /// were asked for within the window (then the SSD may sleep; the next `issue` re-arms it).
    double keepalive_due(double now) const {
        if (keep_us <= 0 || !error.empty() || last_issue_us <= 0 || now - last_issue_us > keep_window_us) return -1;
        return last_read_us + keep_us;
    }

    /// One page of the table, a different one each time, so the SSD really reads (not its controller's buffer).
    void queue_keepalive() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        const uint64_t first = table_offset / PAGE, end = (table_offset + n_rows * (uint64_t) row_bytes) / PAGE;
        Job j;
        j.offset = (first + (end > first ? rng % (end - first) : 0)) * PAGE;
        j.length = PAGE;
        j.keepalive = true;
        queue.push_back(std::move(j));
    }

    bool finish(const Completion& c, bool do_pump = true) {
        const uint32_t s = (uint32_t) c.tag;
        if (s >= inflight.size()) {
            error = "PleReader: invalid table-read completion";
            cancel_queued();
            return false;
        }
        Job& j = inflight[s];
        if (j.keepalive) {                         // no rows: it counts once it is done, with how long it took;
            if (c.ok) {                            // a failed one turns the keep-alive off, not the reader
                ++stats.keepalive_reads;
                stats.keepalive_us_max = std::max(stats.keepalive_us_max, now_us() - j.issued_us);
            } else {
                keep_us = 0;
            }
            j.keepalive = false;
            free_slots.push_back(s);
            return (do_pump && error.empty()) ? pump() : true;
        }
        if (!c.ok) {
            error = "PleReader: a table read failed";
            cancel_queued();
            j.use_begin = j.use_count = 0;
            auto it = tickets.find(j.ticket);
            if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
            free_slots.push_back(s);
            return false;
        }
        record_latency(now_us() - j.issued_us);
        stats.bytes += c.bytes;
        const uint8_t* buf = slot_buf(s);
        auto it = tickets.find(j.ticket);
        if (it != tickets.end() && j.use_count > 0) {
            const Use* uses = it->second.uses.data() + j.use_begin;
            for (uint32_t ui = 0; ui < j.use_count; ++ui) {
                if (uses[ui].in_page + row_bytes > c.bytes) {
                    error = "PleReader: short read inside the table";
                    cancel_queued();
                    j.use_begin = j.use_count = 0;
                    if (it->second.pending > 0) --it->second.pending;
                    free_slots.push_back(s);
                    return false;
                }
            }
            for (uint32_t ui = 0; ui < j.use_count; ++ui) {
                std::memcpy(uses[ui].dst, buf + uses[ui].in_page, row_bytes);
                if (!cache.insert(uses[ui].row, buf + uses[ui].in_page) && cache.use_tinylfu) {
                    ++stats.tinylfu_rejects;
                }
            }
        }
        if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
        j.use_begin = j.use_count = 0;
        free_slots.push_back(s);
        return (do_pump && error.empty()) ? pump() : true;
    }

    /// Completions (or wake packets) just returned by `file.wait`, applying fault injection.
    bool process(const Completion* got, int n) {
        bool ok = true;
        for (int i = 0; i < n; ++i) {
            if (got[i].tag == DirectFile::WAKE_TAG) continue;
            if (got[i].tag >= inflight.size()) {
                error = "PleReader: invalid table-read completion";
                cancel_queued();
                ok = false;
                continue;
            }
            if (delay_us > 0 && now_us() - inflight[(uint32_t) got[i].tag].issued_us < delay_us) {
                delayed.push_back(got[i]);
                ++stats.late_injected;
                continue;
            }
            if (!finish(got[i], /*do_pump=*/false)) ok = false;   // drain the rest of this batch so no completed slot is stranded
        }
        if (ok && error.empty() && !pump()) ok = false;
        return ok;
    }

    bool release_delayed() {
        const double now = now_us();
        bool released = false;
        for (size_t i = 0; i < delayed.size();) {
            if (now - inflight[(uint32_t) delayed[i].tag].issued_us >= delay_us) {
                const Completion c = delayed[i];
                delayed.erase(delayed.begin() + (ptrdiff_t) i);
                released = true;
                if (!finish(c, /*do_pump=*/false)) return false;
            } else {
                ++i;
            }
        }
        if (released && error.empty() && !pump()) return false;
        return true;
    }

    /// Caller-thread mode: process whatever has completed; blocks up to `timeout_ms` for the first completion.
    bool drain(int timeout_ms) {
        Completion got[kHarvestBatch];
        if (!delayed.empty()) {
            if (!release_delayed()) return false;
            timeout_ms = 0;                        // keep polling the held completions
        }
        const int n = file.wait(got, kHarvestBatch, timeout_ms);
        return process(got, n);
    }

    void worker_loop() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            // Idle: wait for work. While rows are being asked for, the wait ends in time for a keep-alive read.
            while (!(stop || !queue.empty() || busy())) {
                const double now = now_us();
                const double due = keepalive_due(now);
                if (due < 0) cv_work.wait(lk);
                else if (now >= due) queue_keepalive();
                else cv_work.wait_for(lk, std::chrono::microseconds(std::max<int64_t>(1000, (int64_t) (due - now))));
            }
            if (stop && !busy()) break;
            if (error.empty() && !pump() && error.empty()) error = "PleReader: submit failed";
            if (!delayed.empty() && !release_delayed() && error.empty()) error = "PleReader: read failed";
            if (!error.empty()) {
                cv_done.notify_all();
                if (!busy()) { cv_work.wait(lk, [&] { return stop; }); break; }
            }
            if (!busy()) { cv_done.notify_all(); continue; }
            // Block in the port WITHOUT the lock, so `issue` can queue work; `issue` wakes us with a packet.
            const int timeout = delayed.empty() ? -1 : 0;
            lk.unlock();
            Completion got[kHarvestBatch];
            const int n = file.wait(got, kHarvestBatch, timeout);
            lk.lock();
            if (!process(got, n) && error.empty()) error = "PleReader: read failed";
            cv_done.notify_all();
        }
    }
};

PleReader::PleReader() : impl_(new Impl) {}
PleReader::~PleReader() {
    close();
    delete impl_;
}

bool PleReader::open(const std::string& path, uint64_t table_offset, uint64_t n_rows, uint32_t max_inflight,
                     uint64_t cache_rows, std::string& err, bool io_thread, uint32_t row_bytes) {
    close();
    if (max_inflight == 0 || max_inflight > 1024) { err = "PleReader: max_inflight must be 1..1024"; return false; }
    if (row_bytes == 0 || row_bytes > PAGE) { err = "PleReader: row_bytes must be 1..4096"; return false; }
    if (!impl_->file.open(path, err)) return false;
    impl_->row_bytes = row_bytes;
    if (table_offset + n_rows * (uint64_t) row_bytes > impl_->file.size()) {
        err = "PleReader: the table extends past the end of " + path;
        close();
        return false;
    }
    impl_->table_offset = table_offset;
    impl_->n_rows = n_rows;
    impl_->max_inflight = max_inflight;
    impl_->slab = (uint8_t*) DirectFile::alloc_aligned((size_t) max_inflight * kSlotBytes);
    if (impl_->slab == nullptr) { err = "PleReader: cannot allocate read buffers"; close(); return false; }
    impl_->inflight.assign(max_inflight, Job{});
    impl_->free_slots.clear();
    for (uint32_t s = max_inflight; s-- > 0;) impl_->free_slots.push_back(s);
    bool use_tinylfu = true;
    if (const char* tf = std::getenv("SLENDER_PLE_TINYLFU")) {
        if (tf[0] != '\0') use_tinylfu = (std::atoi(tf) != 0);
    }
    impl_->cache.init(cache_rows, row_bytes, use_tinylfu);
    impl_->error.clear();
    impl_->keep_us = 0;
    impl_->last_issue_us = impl_->last_read_us = 0;
    impl_->rng = 0x9E3779B97F4A7C15ull ^ (uint64_t) now_us();
    if (impl_->rng == 0) impl_->rng = 1;
    reset_stats();
    impl_->stop = false;
    impl_->threaded = io_thread;
    if (io_thread) {
        try {
            impl_->worker = std::thread([this] {
                slender::platform::name_this_thread("slender-ple-io");
                slender::aux_cpus::pin_current_thread();
#if defined(_WIN32)
                pin_ple_io_worker_win();
#endif
                impl_->worker_loop();
            });
        } catch (const std::exception& e) {
            err = std::string("PleReader: cannot create I/O worker: ") + e.what();
            close();
            return false;
        } catch (...) {
            err = "PleReader: cannot create I/O worker";
            close();
            return false;
        }
    }
    return true;
}

void PleReader::close() {
    Impl& m = *impl_;
    if (m.worker.joinable()) {
        {
            std::lock_guard<std::mutex> lk(m.mu);
            m.stop = true;
            m.queue.clear();                       // unsubmitted work is dropped; in-flight reads still drain
        }
        m.cv_work.notify_all();
        m.file.wake();
        m.worker.join();
    }
    // Outstanding reads must finish before their buffers are released (caller-thread mode, or a worker that
    // stopped on an error).
    if (m.file.is_open()) {
        while (m.free_slots.size() < m.max_inflight) {
            Completion c[kHarvestBatch];
            const int n = m.file.wait(c, kHarvestBatch, -1);
            if (n == 0) break;
            for (int i = 0; i < n; ++i)
                if (c[i].tag != DirectFile::WAKE_TAG) m.free_slots.push_back((uint32_t) c[i].tag);
        }
    }
    m.file.close();
    DirectFile::free_aligned(m.slab);
    m.slab = nullptr;
    m.queue.clear();
    m.tickets.clear();
    m.scratch_misses.clear();
    m.scratch_misses_tmp.clear();
    m.delayed.clear();
    m.inflight.clear();
    m.free_slots.clear();
    m.cache.init(0);
    m.threaded = false;
    m.stop = false;
    m.keep_us = 0;
    m.last_issue_us = m.last_read_us = 0;
}

bool PleReader::is_open() const { return impl_->file.is_open(); }
uint32_t PleReader::row_bytes() const { return impl_->row_bytes; }

PleReader::Ticket PleReader::issue(const uint32_t* rows, size_t n, uint8_t* out_raw) {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.threaded) lk.lock();
    const uint32_t id = m.next_ticket++;
    if (m.next_ticket == 0) m.next_ticket = 1;
    const double now = now_us();
    const bool rearm = m.keep_us > 0 && (m.last_issue_us <= 0 || now - m.last_issue_us > m.keep_window_us);
    m.last_issue_us = now;
    TicketState& ts = m.tickets[id];
    // After a failed read the reader stays failed (`collect` reports `error` until the next `open`) and its worker has
    // parked (worker_loop). A ticket queued now would never be read and `collect` would wait for it for ever, so it
    // is not queued: it has no jobs, and `collect` returns the error at once.
    if (!m.error.empty()) {
        ts.pending = 0;
        return Ticket{id};
    }
    if (n > (size_t) std::numeric_limits<uint32_t>::max()) {
        m.error = "PleReader: more than 2^32 rows in one issue";
        ts.pending = 0;
        return Ticket{id};
    }
    // Zero per-page heap allocations: small batches (<= 64 rows, e.g. decode's 16 heads) fold on the stack;
    // large batches (prefill chunks) fold in reusable flat `scratch_misses` sorted by page (O(n) radix sort),
    // emitting POD Jobs that slice into a single flat `ts.uses` vector.
    constexpr size_t kStackMisses = 64;
    Miss stack_misses[kStackMisses];
    Miss* misses = stack_misses;
    size_t n_miss = 0;
    uint64_t max_page = 0;
    const uint32_t rb = m.row_bytes;
    if (n > kStackMisses) {
        m.scratch_misses.clear();
        m.scratch_misses.reserve(n);
    }
    for (size_t i = 0; i < n; ++i) {
        uint8_t* dst = out_raw + i * rb;
        ++m.stats.requests;
        if (rows[i] >= m.n_rows) {
            std::memset(dst, 0, rb);
            continue;
        }
        if (const uint8_t* hit = m.cache.find(rows[i])) {
            std::memcpy(dst, hit, rb);
            ++m.stats.cache_hits;
            continue;
        }
        const uint64_t at = m.table_offset + (uint64_t) rows[i] * rb;
        const uint64_t first = (at / PAGE) * PAGE;
        const uint32_t length = (uint32_t) (((at + rb - 1) / PAGE) * PAGE - first + PAGE);
        const uint64_t page_idx = first >> 12;
        if (page_idx > max_page) max_page = page_idx;
        const Miss ms{first, length, rows[i], (uint32_t) (at - first), (uint32_t) i, dst};
        if (n <= kStackMisses) stack_misses[n_miss++] = ms;
        else m.scratch_misses.push_back(ms);
    }
    if (n > kStackMisses) {
        misses = m.scratch_misses.data();
        n_miss = m.scratch_misses.size();
    }
    // Sorted by offset: prefill chunks read the SSD in near-sequential order, and equal pages sit adjacent.
    sort_misses_by_page(misses, n_miss, max_page, m.scratch_misses_tmp);
    ts.uses.clear();
    ts.uses.reserve(n_miss);
    uint32_t n_jobs = 0;
    for (size_t k = 0; k < n_miss;) {
        const uint64_t job_start = misses[k].first;
        uint64_t job_end = job_start + misses[k].length;
        size_t end = k + 1;
        while (end < n_miss) {
            const uint64_t next_start = misses[end].first;
            const uint64_t next_end = next_start + misses[end].length;
            const uint64_t merged_end = next_end > job_end ? next_end : job_end;
            // Coalesce identical, overlapping, or immediately adjacent 4 KiB pages up to kSlotBytes (16 KiB)
            // into one aligned direct read (zero gap pages read; 4 KiB sector alignment preserved).
            if (next_start <= job_end && (merged_end - job_start) <= kSlotBytes) {
                job_end = merged_end;
                ++m.stats.dedup_rows;
                ++end;
            } else {
                break;
            }
        }
        const uint32_t job_len = (uint32_t) (job_end - job_start);
        const uint32_t use_begin = (uint32_t) ts.uses.size();
        const uint32_t use_count = (uint32_t) (end - k);
        for (; k < end; ++k) {
            const uint32_t in_buf = (uint32_t) ((misses[k].first - job_start) + (uint64_t) misses[k].in_page);
            ts.uses.push_back(Use{misses[k].row, in_buf, misses[k].dst});
        }
        Job j;
        j.offset = job_start;
        j.length = job_len;
        j.ticket = id;
        j.use_begin = use_begin;
        j.use_count = use_count;
        m.queue.push_back(j);
        ++n_jobs;
    }
    ts.pending = n_jobs;
    const bool has_jobs = ts.pending > 0;
    if (m.threaded) {
        lk.unlock();
        if (has_jobs) {
            m.cv_work.notify_one();
            m.file.wake();                         // in case the worker is blocked in the port
        } else if (rearm) {
            m.cv_work.notify_one();                // the keep-alive had lapsed: start it again
        }
    } else if (!m.pump() && m.error.empty()) {
        m.error = "PleReader: submit failed";
    }
    return Ticket{id};
}

bool PleReader::collect(Ticket t, std::string& err) {
    Impl& m = *impl_;
    const double start = now_us();
    if (m.threaded) {
        std::unique_lock<std::mutex> lk(m.mu);
        auto it = m.tickets.find(t.id);
        if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
        m.cv_done.wait(lk, [&] {
            const auto current = m.tickets.find(t.id);
            return current == m.tickets.end() || current->second.pending == 0;
        });
        it = m.tickets.find(t.id);
        if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
        if (!m.error.empty()) { err = m.error; m.tickets.erase(it); return false; }
        m.stats.wait_us += now_us() - start;
        m.tickets.erase(it);
        return true;
    }
    auto it = m.tickets.find(t.id);
    if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
    while (it->second.pending > 0) {
        const bool drained = m.drain(-1);
        if (!drained && m.error.empty()) m.error = "PleReader: read failed";
        it = m.tickets.find(t.id);
        if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
    }
    if (!m.error.empty()) { err = m.error; m.tickets.erase(it); return false; }
    m.stats.wait_us += now_us() - start;
    m.tickets.erase(it);
    return true;
}

void PleReader::set_keepalive(double period_ms, double window_s) {
    Impl& m = *impl_;
    {
        std::lock_guard<std::mutex> lk(m.mu);
        m.keep_us = m.threaded && period_ms > 0 ? period_ms * 1000.0 : 0.0;
        m.keep_window_us = window_s > 0 ? window_s * 1e6 : 0.0;
    }
    m.cv_work.notify_all();
}

void PleReader::set_injected_delay_us(double delay_us) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->delay_us = delay_us < 0 ? 0 : delay_us;
}
const ReaderStats& PleReader::stats() const { return impl_->stats; }
ReaderStats PleReader::snapshot() const {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.threaded) lk.lock();
    return m.stats;
}
void PleReader::reset_stats() {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.threaded) lk.lock();                     // the worker may be counting a keep-alive read
    m.stats = ReaderStats{};
    m.ring_pos = 0;
}
uint64_t PleReader::cache_capacity() const { return impl_->cache.sets * WAYS; }
uint64_t PleReader::cache_size() const { return impl_->cache.used; }

}  // namespace slender::ngram
