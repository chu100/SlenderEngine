// src/core/expert_source.cpp - the adapter.  See the header for the three clauses of the contract.
#include "slender/core/expert_source.hpp"
#include "slender/core/dma_batch.hpp"
#include "slender/core/expert_nibble.hpp"
#include "slender/core/foresight_swap.hpp"
#include "slender/core/layer.hpp"
#include "slender/core/lora.hpp"
#include "slender/core/on_device.hpp"
#include "slender/core/ple_residency.hpp"
#include "slender/platform/aux_cpus.hpp"
#include "slender/platform/thread_name.hpp"
#include "slender/core/remote_experts.hpp"
#include "slender/core/coproc_client.hpp"
#include "slender/core/peer_experts.hpp"
#include "slender/kernels/cpu/expert_layout.hpp"
#include "slender/kernels/window_limits.hpp"
#include "slender/artifact/gguf_reader.hpp"

#include "slender/core/pinned.hpp"
#include "slender/core/pin_budget.hpp"
#include "slender/platform/memory.hpp"
#include "slender/platform/slender_env.hpp"
#include "slender/kernels/elementwise.hpp"
#include "slender/kernels/quantize_act.hpp"
#include "slender/kernels/s2_expert_grouped.hpp"
#include "slender/kernels/cpu/kq_avx1.hpp"
#include "slender/kernels/cpu/kq_avx2.hpp"
#include "slender/kernels/cpu/pool.hpp"

#include <cuda_runtime.h>
#ifndef _WIN32
#include <signal.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX   // std::numeric_limits<T>::max() below
#endif
#include <malloc.h>
#include <windows.h>

#include "slender/platform/commit.hpp"   // after windows.h: it keeps WIN32_LEAN_AND_MEAN
#else
#include <fcntl.h>
#if defined(__APPLE__)
#include <mach/mach.h>   // host_statistics64: the available memory
#endif
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#if defined(__linux__)
#include <cerrno>
#include <linux/aio_abi.h>   // the kernel's own asynchronous reads (io_submit): no library, allowed by Docker's seccomp
#include <sched.h>
#include <sys/syscall.h>
#endif

// a 64-bit seek (as in pinned.cu): the 32-bit `fseek` wraps past 4 GiB, and the spelling differs per platform
#ifndef SLENDER_FSEEK64
#ifdef _WIN32
#define SLENDER_FSEEK64(f, o) _fseeki64((f), (long long) (o), SEEK_SET)
#else
#define SLENDER_FSEEK64(f, o) fseeko((f), (off_t) (o), SEEK_SET)
#endif
#endif

// SLENDER_AHEAD_TRACE=<path> (measurement only, slender/core/ahead_trace.hpp): every g_atr test below is off when it's unset.  The hooks read
// engine state and copy it out; nothing the engine decides reads anything back.  SLENDER_AHEAD_TRACE_SHADOW=1: the predictor runs and
// its guesses are recorded, nothing is read ahead (generate.cpp starts the predictor for it).
#include "slender/core/ahead_trace.hpp"
namespace atrace = slender::core::ahead_trace;
namespace {
atrace::Trace* const g_atr = atrace::Trace::open_from_env();
const bool g_atr_shadow = g_atr != nullptr && [] { const char* v = std::getenv("SLENDER_AHEAD_TRACE_SHADOW"); return v != nullptr && v[0] == '1'; }();
thread_local uint64_t tl_atr_batch = 0;   // set around a tagged read_direct, so its records join its blobs'
thread_local uint8_t tl_atr_origin = atrace::kOriginOther;

template <class F>
uint64_t atr_read_begin(const F* fills, size_t n, atrace::Origin origin, const uint8_t* host, uint64_t host_bytes, const std::vector<uint64_t>& blob_bytes) {
    if (g_atr == nullptr) return 0;
    const uint64_t batch = g_atr->next_batch();
    tl_atr_batch = batch;
    tl_atr_origin = origin;
    const uint64_t t = g_atr->now_ns();
    for (size_t i = 0; i < n; ++i) {
        const F& f = fills[i];
        const bool in_tier = host != nullptr && f.dst >= host && f.dst < host + host_bytes;
        g_atr->emit_at(t, atrace::kReadStart, f.layer, f.e, batch, (uint32_t) blob_bytes[(size_t) f.layer], (uint16_t) (origin | (in_tier ? 16 : 0)));
    }
    return batch;
}
template <class F>
void atr_read_done(const F& f, uint64_t batch, atrace::Origin origin, bool ok) {
    if (g_atr != nullptr) g_atr->emit(atrace::kReadDone, f.layer, f.e, batch, 0, (uint16_t) (origin | (ok ? 16 : 0)));
}
inline void atr_read_clear() {
    if (g_atr == nullptr) return;
    tl_atr_batch = 0;
    tl_atr_origin = atrace::kOriginOther;
}
// one read_direct: every SSD read goes through it, so its records count all the bytes, tagged or not
struct AtrBatchScope {
    uint64_t batch = 0;
    bool sampled = false, ok = false;
    AtrBatchScope(size_t n, bool decode_thread) {
        if (g_atr == nullptr) return;
        batch = tl_atr_batch != 0 ? tl_atr_batch : g_atr->next_batch();
        const uint16_t origin = tl_atr_origin != atrace::kOriginOther ? tl_atr_origin : decode_thread ? atrace::kOriginDecodeSync : atrace::kOriginOther;
        sampled = origin != atrace::kOriginOther && g_atr->sample_batch();
        g_atr->emit(atrace::kBatchBegin, (int64_t) n, -1, batch, 0, (uint16_t) (origin | (sampled ? 16 : 0)));
    }
    ~AtrBatchScope() {
        if (batch != 0) g_atr->emit(atrace::kBatchEnd, -1, -1, batch, 0, ok ? 1 : 0);
    }
    AtrBatchScope(const AtrBatchScope&) = delete;
    AtrBatchScope& operator=(const AtrBatchScope&) = delete;
};
}  // namespace

// The pid of this process and whether a pid still exists (the shared arena's reader election, both OSes)
static uint64_t arena_this_pid() {
#ifdef _WIN32
    return (uint64_t) GetCurrentProcessId();
#else
    return (uint64_t) getpid();
#endif
}
static bool arena_pid_alive(uint64_t pid) {
#ifdef _WIN32
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD) pid);
    if (h == nullptr) return GetLastError() == ERROR_ACCESS_DENIED;     // (denied: it exists; invalid parameter: it does not)
    DWORD code = 0;
    const bool alive = GetExitCodeProcess(h, &code) && code == STILL_ACTIVE;
    CloseHandle(h);
    return alive;
#else
    return !(kill((pid_t) pid, 0) != 0 && errno == ESRCH);
#endif
}

namespace slender::core {

namespace detail {

bool cgroup_available_bytes(uint64_t limit, const CgroupMemoryStat& stat, uint64_t& bytes) {
    bytes = 0;
    if (!stat.valid) return false;

    // memory.stat's counters can race memory.current, so bound them to charged usage first.  The whole clean page
    // cache is reclaimable (149: MemAvailable counts active file pages too); the kernel keeps a low-watermark share.
    uint64_t reclaimable = std::min(std::max(stat.file, stat.inactive_file), stat.current);
    reclaimable = stat.file_dirty >= reclaimable ? 0 : reclaimable - stat.file_dirty;
    reclaimable = stat.file_writeback >= reclaimable ? 0 : reclaimable - stat.file_writeback;
    reclaimable -= std::min(reclaimable / 2, limit / 64);

    // Reclaiming clean file pages reduces usage; saturating subtraction also handles a transient over-limit read.
    const uint64_t usage_after_reclaim = stat.current - reclaimable;
    bytes = usage_after_reclaim < limit ? limit - usage_after_reclaim : 0;
    return true;
}

uint64_t clamp_resident_budget(uint64_t requested, uint64_t physical, uint64_t commit, uint64_t headroom) {
    const uint64_t available = (std::min)(physical, commit);
    const uint64_t room = available > headroom ? available - headroom : 0;
    if (requested <= room) return requested;
    const uint64_t margin = 256ull << 20;
    return room > margin ? room - margin : 0;
}

uint64_t cap_kv_lazy_reserve(uint64_t kv_lazy_uncommitted, uint64_t total_ram_bytes) {
    if (total_ram_bytes == 0 || kv_lazy_uncommitted == 0) return kv_lazy_uncommitted;
    constexpr uint64_t kConstrainedRamThreshold = 40ull << 30;
    constexpr uint64_t kConstrainedLazyCap = 2ull << 30;
    const uint64_t pct12 = (total_ram_bytes / 100ull) * 12ull + ((total_ram_bytes % 100ull) * 12ull) / 100ull;
    const uint64_t max_lazy =
        (total_ram_bytes <= kConstrainedRamThreshold) ? (std::min)(kConstrainedLazyCap, pct12) : pct12;
    return (std::min)(kv_lazy_uncommitted, max_lazy);
}

PartialResidentDefaults choose_partial_resident_defaults(
    bool partial_complement, const char* ram_adapt_env, const char* direct_ahead_env) {
    PartialResidentDefaults out;
    const bool ra_set = ram_adapt_env != nullptr && ram_adapt_env[0] != '\0';
    const bool da_set = direct_ahead_env != nullptr && direct_ahead_env[0] != '\0';
    if (ra_set) {
        out.ram_adapt = (std::max)(0, std::atoi(ram_adapt_env));
    } else if (partial_complement) {
        out.set_ram_adapt = true;
        out.ram_adapt = 4;
    }
    if (da_set) {
        out.direct_ahead = (std::max)(0, std::atoi(direct_ahead_env));
    } else if (partial_complement) {
        out.set_direct_ahead = true;
        out.direct_ahead = 2;
    }
    return out;
}

bool pin_depends_on_reclaim(uint64_t free_now, uint64_t bytes, uint64_t reserve) {
    return bytes > 0 && free_now < bytes + reserve;
}

bool wait_for_ram(uint64_t need, double max_wait_s, double step_s, double note_s,
                  const std::function<bool(uint64_t&)>& sample, const std::function<void(double)>& sleep,
                  const std::function<void(double, uint64_t)>& progress, double& waited, uint64_t& available) {
    waited = 0.0;
    if (!sample(available)) return false;
    double next_note = 0.0;
    while (available < need && waited < max_wait_s) {
        if (progress && waited >= next_note) {
            progress(waited, available);
            next_note = waited + note_s;
        }
        sleep(step_s);
        waited += step_s;
        if (!sample(available)) return false;
    }
    return available >= need;
}

bool pin_step_fits(uint64_t available, uint64_t step, uint64_t reserve) {
    return available >= step + reserve;
}

uint64_t meminfo_bytes(const std::string& meminfo_text, const std::string& key) {
    std::istringstream in(meminfo_text);
    std::string line;
    const std::string want = key + ":";
    while (std::getline(in, line)) {
        std::istringstream fields(line);
        std::string k, unit;
        uint64_t value = 0;
        if (fields >> k >> value && k == want) {
            fields >> unit;
            return unit == "kB" ? value * 1024 : value;
        }
    }
    return 0;
}

uint64_t numa_pin_free(uint64_t global_free, const std::vector<uint64_t>& node_free) {
    if (node_free.size() < 2) return global_free;
    const uint64_t smallest = *std::min_element(node_free.begin(), node_free.end());
    return std::min<uint64_t>(global_free, smallest * (uint64_t) node_free.size());
}

std::array<std::pair<uint64_t, uint64_t>, 3> numa_slice_ranges(uint64_t slot_off, const uint64_t role_bytes[3],
                                                               int slice, uint64_t page) {
    assert(slice == 0 || slice == 1);
    std::array<std::pair<uint64_t, uint64_t>, 3> out{};
    uint64_t start = slot_off;
    for (int r = 0; r < 3; ++r) {
        const uint64_t mid = start + role_bytes[r] / 2, end = start + role_bytes[r];
        if (slice == 0) {
            out[r] = {start / page * page, (mid + page - 1) / page * page};
        } else {
            const uint64_t lo = (mid + page - 1) / page * page, hi = end / page * page;
            out[r] = hi > lo ? std::make_pair(lo, hi) : std::make_pair(lo, lo);
        }
        start = end;
    }
    return out;
}

std::string page_cache_hint(const std::string& meminfo_text) {
    const uint64_t cache = meminfo_bytes(meminfo_text, "Cached") + meminfo_bytes(meminfo_text, "Buffers");
    if (cache < (1ull << 30)) return "";
    char msg[420];
    std::snprintf(msg, sizeof msg,
                  "; %.1f GiB of the RAM is file cache (earlier runs' model files, which Linux gives back on demand - "
                  "'free' showing little is normal). If the start still fails, free it with: "
                  "sync; echo 1 | sudo tee /proc/sys/vm/drop_caches   (or start slender serve with "
                  "SLENDER_DROP_CACHE_ON_EXIT=1 so it releases its model files when it stops)",
                  (double) cache / 1073741824.0);
    return msg;
}

bool make_cache_complement_plan(
    int64_t n_layers, int64_t n_expert, const std::vector<uint64_t>& layer_blob_bytes,
    const std::vector<std::pair<int32_t, int32_t>>& primary_gpu_pairs,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs,
    std::vector<uint64_t>& offsets, uint64_t& bytes, std::string& err) {
    offsets.clear();
    bytes = 0;
    err.clear();
    if (n_layers <= 0 || n_expert <= 0 || layer_blob_bytes.size() != (size_t) n_layers) {
        err = "FileExpertSource: invalid geometry for the cache complement plan";
        return false;
    }
    if ((uint64_t) n_layers > (uint64_t) std::numeric_limits<size_t>::max() / (uint64_t) n_expert) {
        err = "FileExpertSource: cache complement index table is too large";
        return false;
    }
    const size_t count = (size_t) n_layers * (size_t) n_expert;
    std::vector<uint8_t> omitted(count, 0);
    auto mark_pairs = [&](const std::vector<std::pair<int32_t, int32_t>>& pairs, uint8_t bit,
                          const char* label) -> bool {
        for (const auto& pair : pairs) {
            if (pair.first < 0 || pair.second < 0 || pair.first >= n_layers || pair.second >= n_expert) {
                err = std::string("FileExpertSource: ") + label + " pair is outside the expert geometry";
                return false;
            }
            const size_t index = (size_t) pair.first * (size_t) n_expert + (size_t) pair.second;
            if ((omitted[index] & bit) != 0) {
                err = std::string("FileExpertSource: duplicate ") + label + " pair in the cache complement plan";
                return false;
            }
            if (bit == 2 && (omitted[index] & 1) != 0) {
                err = "FileExpertSource: the primary and additional GPU expert tiers overlap";
                return false;
            }
            omitted[index] |= bit;
        }
        return true;
    };
    if (!mark_pairs(primary_gpu_pairs, 1, "primary GPU") ||
        !mark_pairs(additional_gpu_pairs, 2, "additional GPU")) return false;
    for (uint64_t blob_bytes : layer_blob_bytes) {
        if (blob_bytes == 0) {
            err = "FileExpertSource: cache complement layer has zero-sized expert blobs";
            return false;
        }
    }

    offsets.assign(count, kNoCacheComplement);
    for (int64_t layer = 0; layer < n_layers; ++layer) {
        const uint64_t blob_bytes = layer_blob_bytes[(size_t) layer];
        for (int64_t expert = 0; expert < n_expert; ++expert) {
            const size_t index = (size_t) layer * (size_t) n_expert + (size_t) expert;
            if (omitted[index] != 0) continue;
            if (bytes > std::numeric_limits<uint64_t>::max() - blob_bytes) {
                offsets.clear();
                bytes = 0;
                err = "FileExpertSource: cache complement size overflows";
                return false;
            }
            offsets[index] = bytes;
            bytes += blob_bytes;
        }
    }
    if (bytes > (uint64_t) std::numeric_limits<size_t>::max()) {
        offsets.clear();
        bytes = 0;
        err = "FileExpertSource: cache complement exceeds the host address space";
        return false;
    }
    return true;
}

const uint8_t* cache_complement_blob_or_fallback(
    size_t index, const std::vector<uint64_t>& offsets, const uint8_t* complement_host,
    const uint8_t* mapped_fallback) {
    if (complement_host != nullptr && index < offsets.size() && offsets[index] != kNoCacheComplement)
        return complement_host + (size_t) offsets[index];
    return mapped_fallback;
}

int64_t choose_resident_keep_from(const std::vector<uint64_t>& slot_bytes, uint64_t base_bytes, uint64_t budget,
                                  int64_t lend_from) {
    if (base_bytes > budget) return -1;
    const int64_t slots = (int64_t) slot_bytes.size();
    if (lend_from < 0 || lend_from > slots) lend_from = slots;   // no lend region: only the experts no slot holds
    int64_t keep = slots;
    uint64_t bytes = base_bytes;
    while (keep > lend_from) {
        const uint64_t b = slot_bytes[(size_t) keep - 1];
        if (b > budget - bytes) break;
        bytes += b;
        --keep;
    }
    return keep;
}

int64_t append_stage_lend_regions(int64_t n_layers, int64_t n_expert, const std::vector<uint64_t>& layer_blob_bytes,
                                  std::vector<uint64_t>& offsets, uint64_t& bytes, uint64_t cap_bytes,
                                  const std::vector<std::vector<std::pair<int32_t, int32_t>>>& regions,
                                  std::string& err) {
    if (n_layers <= 0 || n_expert <= 0 || layer_blob_bytes.size() != (size_t) n_layers) {
        err = "append_stage_lend_regions: the plan does not match the geometry";
        return -1;
    }
    return append_stage_lend_regions_sized(
        n_layers, n_expert,
        [&](int64_t l, int64_t /*e*/) -> uint64_t { return layer_blob_bytes[(size_t) l]; },
        offsets, bytes, cap_bytes, regions, err);
}

int64_t append_stage_lend_regions_sized(int64_t n_layers, int64_t n_expert,
                                        const std::function<uint64_t(int64_t, int64_t)>& expert_bytes_fn,
                                        std::vector<uint64_t>& offsets, uint64_t& bytes, uint64_t cap_bytes,
                                        const std::vector<std::vector<std::pair<int32_t, int32_t>>>& regions,
                                        std::string& err) {
    const size_t blobs = (size_t) (n_layers * n_expert);
    if (n_layers <= 0 || n_expert <= 0 || !expert_bytes_fn || offsets.size() != blobs) {
        err = "append_stage_lend_regions: the plan does not match the geometry";
        return -1;
    }
    std::vector<std::pair<int32_t, int32_t>> sorted;
    for (const auto& region : regions) {   // validate the whole request before touching the plan
        for (const auto& pair : region)
            if (pair.first < 0 || pair.first >= n_layers || pair.second < 0 || pair.second >= n_expert) {
                err = "append_stage_lend_regions: a lend-region expert is outside the model";
                return -1;
            }
        sorted = region;
        std::sort(sorted.begin(), sorted.end());
        for (size_t i = 1; i < sorted.size(); ++i)
            if (sorted[i] == sorted[i - 1]) {
                err = "append_stage_lend_regions: a stage's lend region repeats an expert";
                return -1;
            }
    }
    int64_t kept = 0;
    for (const auto& region : regions) {
        for (const auto& pair : region) {
            const size_t index = (size_t) pair.first * (size_t) n_expert + (size_t) pair.second;
            if (offsets[index] != kNoCacheComplement) continue;   // already in the copy: the complement, or a
                                                                  // CUDA0 lend slot the region is asked to skip
            const uint64_t b = expert_bytes_fn(pair.first, pair.second);
            if (b > cap_bytes - bytes) break;                     // this stage's rest keeps the file fallback
            offsets[index] = bytes;
            bytes += b;
            ++kept;
        }
    }
    return kept;
}

uint64_t compute_post_complement_reserve(uint64_t headroom_bytes, uint64_t total_ram_bytes,
                                         uint64_t extra_post_complement_bytes) {
    if (const char* v = slender::env_get("POST_COMPLEMENT_RESERVE_MIB"); v != nullptr && v[0] != '\0') {
        const long long mib = std::atoll(v);
        return mib > 0 ? ((uint64_t) mib << 20) : 0ull;
    }
    const bool tight_ram_host = (total_ram_bytes > 0 && total_ram_bytes <= (36ull << 30));
#if defined(_WIN32)
    const uint64_t base_pcr = tight_ram_host ? (1228ull << 20) : (1024ull << 20);
#else
    const uint64_t base_pcr = tight_ram_host ? (1228ull << 20) : 0ull;
#endif
    // Avoid double-counting headroom when the operator already reserves >= 2.5 GiB via --ram-keep-gib:
    // keep a 384 MiB floor for small runtime allocations and absorb known deferred post-complement
    // allocations (mmproj, conv cache, tight-host lm_run buffers) against operator slack above 2.5 GiB
    // so --ram-keep-gib 4 on a 32 GiB host does not steal ~1.5 GiB from the ranked expert complement.
    const uint64_t slack = headroom_bytes > (2560ull << 20) ? (headroom_bytes - (2560ull << 20)) : 0ull;
    uint64_t pcr = (headroom_bytes >= (2560ull << 20)) ? (std::min<uint64_t>)(base_pcr, 384ull << 20) : base_pcr;
    if (extra_post_complement_bytes > 0) {
        const uint64_t unabsorbed =
            extra_post_complement_bytes > slack ? (extra_post_complement_bytes - slack) : 0ull;
        if (tight_ram_host && pcr > (384ull << 20)) {
            pcr = (std::max<uint64_t>)(pcr, (384ull << 20) + unabsorbed);
        } else {
            pcr += unabsorbed;
        }
    }
    return pcr;
}

bool exchange_cache_complement(std::vector<uint64_t>& offsets, size_t in, size_t out) {
    if (in == out || in >= offsets.size() || out >= offsets.size() || offsets[in] == kNoCacheComplement ||
        offsets[out] != kNoCacheComplement) return false;
    offsets[out] = offsets[in];
    offsets[in] = kNoCacheComplement;
    return true;
}

}  // namespace detail

namespace {

#if defined(__linux__)
bool read_cgroup_memory_stat(const std::filesystem::path& path, uint64_t current,
                             detail::CgroupMemoryStat& stat) {
    std::ifstream input(path / "memory.stat");
    if (!input) return false;

    bool inactive_file = false, file_dirty = false, file_writeback = false, file = false;
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream fields(line);
        std::string key;
        uint64_t value = 0;
        if (!(fields >> key >> value)) return false;
        fields >> std::ws;
        if (!fields.eof()) return false;

        if (key == "inactive_file") {
            if (inactive_file) return false;
            inactive_file = true;
            stat.inactive_file = value;
        } else if (key == "file_dirty") {
            if (file_dirty) return false;
            file_dirty = true;
            stat.file_dirty = value;
        } else if (key == "file_writeback") {
            if (file_writeback) return false;
            file_writeback = true;
            stat.file_writeback = value;
        } else if (key == "file") {   // 149: optional (every v2 kernel has it); 0 = inactive_file alone
            if (file) return false;
            file = true;
            stat.file = value;
        }
    }
    if (!input.eof() || !inactive_file || !file_dirty || !file_writeback) return false;
    stat.current = current;
    stat.valid = true;
    return true;
}
#endif

}  // namespace

namespace detail {

bool host_available_memory(HostMemory& m, const std::string& meminfo, const std::string& self_cgroup,
                           const std::string& cgroup_root) {
    m = HostMemory{};
#if defined(_WIN32)
    (void) meminfo; (void) self_cgroup; (void) cgroup_root;
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) return false;
    m.available = (uint64_t) status.ullAvailPhys;
    // #5742: with the room the page files may still grow by (the DeepSeek engine's rule, ds4_os.hpp); the clamp of a RAM
    // budget and the arena read this
    m.commit = slender::platform::commit_available((uint64_t) status.ullAvailPageFile,
                                                  slender::platform::commit_growth((uint64_t) status.ullTotalPhys));
    return m.available > 0;
#elif defined(__linux__)
    // MemAvailable includes reclaimable page cache, unlike _SC_AVPHYS_PAGES.
    std::ifstream info(meminfo);
    std::string line;
    uint64_t bytes = 0;
    while (std::getline(info, line)) {
        std::istringstream fields(line);
        std::string key, unit;
        uint64_t value = 0;
        if (fields >> key >> value >> unit && key == "MemAvailable:" && unit == "kB" &&
            value <= std::numeric_limits<uint64_t>::max() / 1024) bytes = value * 1024;
    }
    if (bytes == 0) return false;
    // Account for the tightest cgroup ancestor limit when its normal mount is visible.
    // This is a point-in-time guard, not a reservation against concurrent allocations.
    std::ifstream groups(self_cgroup);
    if (!groups) return false;
    const std::filesystem::path root(cgroup_root);
    bool v2 = false;
    std::string v1_path;   // the memory controller's group (cgroup v1), when there is no v2 line
    while (std::getline(groups, line)) {
        if (line.rfind("0::/", 0) != 0) {
            // v1: "N:controller[,controller]:/path"
            const size_t c1 = line.find(':'), c2 = c1 == std::string::npos ? c1 : line.find(':', c1 + 1);
            if (c2 == std::string::npos) continue;
            std::istringstream ctl(line.substr(c1 + 1, c2 - c1 - 1));
            for (std::string c; std::getline(ctl, c, ',');)
                if (c == "memory") v1_path = line.substr(c2 + 1);
            continue;
        }
        auto path = (root / line.substr(4)).lexically_normal();
        if (path.string().rfind(root.string(), 0) != 0 || !std::filesystem::is_directory(path)) return false;
        v2 = true;
        while (path.string().rfind(root.string(), 0) == 0) {
            std::ifstream limit_file(path / "memory.max"), current_file(path / "memory.current");
            std::string limit;
            uint64_t current = 0;
            const bool readable = bool(limit_file >> limit) && bool(current_file >> current);
            // The host's root cgroup has no memory.max; ordinary child groups must expose their limits.
            if (!readable && !(path == root && !std::filesystem::exists(path / "memory.max") &&
                               std::filesystem::exists(path / "cgroup.controllers"))) return false;
            if (readable && limit != "max") {
                try {
                    size_t consumed = 0;
                    const uint64_t cap = std::stoull(limit, &consumed);
                    if (consumed != limit.size()) return false;
                    CgroupMemoryStat stat;
                    if (!read_cgroup_memory_stat(path, current, stat)) return false;
                    uint64_t cgroup_available = 0;
                    if (!cgroup_available_bytes(cap, stat, cgroup_available)) return false;
                    bytes = std::min(bytes, cgroup_available);
                    m.cgroup_limit = std::min(m.cgroup_limit, cap);
                } catch (...) { return false; }
            }
            if (path == root) break;
            path = path.parent_path();
        }
    }
    if (!v2 && !v1_path.empty()) {
        // #633: cgroup v1 (older Docker hosts, RHEL 7/8): the memory controller's group and its ancestors.  An
        // unlimited group says a number near 2^63 (rounded to its page size); a group whose files are not
        // visible (no mount in this namespace) is skipped - MemAvailable alone, as with no cgroup at all.
        const std::filesystem::path mroot = root / "memory";
        auto path = (mroot / v1_path.substr(v1_path.rfind('/', 0) == 0 ? 1 : 0)).lexically_normal();
        while (path.string().rfind(mroot.string(), 0) == 0) {
            std::ifstream limit_file(path / "memory.limit_in_bytes"), usage_file(path / "memory.usage_in_bytes");
            uint64_t cap = 0, usage = 0;
            if (limit_file >> cap && usage_file >> usage && cap < (1ull << 62)) {
                bytes = std::min(bytes, usage < cap ? cap - usage : 0);
                m.cgroup_limit = std::min(m.cgroup_limit, cap);
            }
            if (path == mroot) break;
            path = path.parent_path();
        }
    }
    m.available = bytes;
    return true;
#elif defined(__APPLE__)
    // macOS: free + inactive + purgeable pages (what the OS can hand out without swapping), as vm_stat reports them
    (void) meminfo; (void) self_cgroup; (void) cgroup_root;
    vm_statistics64_data_t vs{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    vm_size_t page_bytes = 0;
    if (host_page_size(mach_host_self(), &page_bytes) != KERN_SUCCESS ||
        host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vs, &count) != KERN_SUCCESS) return false;
    m.available = ((uint64_t) vs.free_count + vs.inactive_count + vs.purgeable_count) * (uint64_t) page_bytes;
    return m.available > 0;
#else
    (void) meminfo; (void) self_cgroup; (void) cgroup_root;
    const long pages = sysconf(_SC_AVPHYS_PAGES);
    const long page_bytes = sysconf(_SC_PAGESIZE);
    if (pages <= 0 || page_bytes <= 0 ||
        (uint64_t) pages > std::numeric_limits<uint64_t>::max() / (uint64_t) page_bytes) return false;
    m.available = (uint64_t) pages * (uint64_t) page_bytes;
    return m.available > 0;
#endif
}

}  // namespace detail

namespace {

bool available_memory_bytes(uint64_t& bytes, uint64_t* commit = nullptr) {
    detail::HostMemory m;
    if (!detail::host_available_memory(m)) return false;
    bytes = m.available;
    if (commit != nullptr) *commit = m.commit;
    return bytes > 0;
}

/// #1250: the pages that are really free (MemFree), not the reclaimable cache MemAvailable counts; false when unknown.
bool free_memory_bytes(uint64_t& bytes) {
#if defined(__linux__)
    std::ifstream info("/proc/meminfo");
    if (!info) return false;
    std::stringstream text;
    text << info.rdbuf();
    bytes = detail::meminfo_bytes(text.str(), "MemFree");
    if (bytes == 0) return false;
    // 0.1.42: a multi-socket host's nodes each have their own free pages; judge by the emptiest one too
    std::vector<uint64_t> nodes;
    for (int n = 0; n < 64; ++n) {
        std::ifstream node("/sys/devices/system/node/node" + std::to_string(n) + "/meminfo");
        if (!node) break;
        std::string line;
        while (std::getline(node, line)) {
            std::istringstream f(line);
            std::string a, id, key;
            uint64_t kb = 0;
            if (f >> a >> id >> key >> kb && key == "MemFree:") { nodes.push_back(kb * 1024); break; }
        }
    }
    bytes = detail::numa_pin_free(bytes, nodes);
    return bytes > 0;
#else
    bytes = 0;
    return false;
#endif
}

void log_complement_memory(const char* stage, uint64_t requested) {
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) {
        std::fprintf(stderr, "FileExpertSource: %s: GlobalMemoryStatusEx failed (error %lu)\n", stage, GetLastError());
        return;
    }
    std::fprintf(stderr, "FileExpertSource: %s: requested %.2f GiB, available RAM %.2f GiB, available commit %.2f GiB "
                         "(limit %.2f GiB; the page files may grow by %.2f GiB more), available virtual address space %.2f GiB\n",
                 stage, (double) requested / 1073741824.0, (double) status.ullAvailPhys / 1073741824.0,
                 (double) status.ullAvailPageFile / 1073741824.0, (double) status.ullTotalPageFile / 1073741824.0,
                 (double) slender::platform::commit_growth((uint64_t) status.ullTotalPhys) / 1073741824.0,
                 (double) status.ullAvailVirtual / 1073741824.0);
#else
    (void) stage;
    (void) requested;
#endif
}

#if defined(__linux__)
/// SLENDER_NUMA_SPLIT step B: each NUMA slice of every complement slot (numa_slice_ranges) is first-touched by a helper
/// thread pinned to one core of that slice's node, so the default local policy puts its pages there (no mbind: ~113k
/// ranges would split the arena into more VMAs than vm.max_map_count allows).  Inactive (`place` false) unless the
/// live pool split on real nodes; then the paced fault loop hands it each step to touch.
struct NumaComplementPlacement {
    bool place = false;
    int nodes[2] = {-1, -1};
    int core[2] = {-1, -1};
    std::vector<std::pair<uint64_t, uint64_t>> ranges[2];   ///< page-aligned, sorted, coalesced, arena offsets
    uint64_t slice_bytes[2] = {0, 0};
    std::vector<uint64_t> free_before;                      ///< MemFree per node before the allocation
    std::vector<uint64_t> free_after;                       ///< the same after the model files' pages are released
    std::atomic<bool> pin_failed{false};
    std::chrono::steady_clock::time_point t0;

    static std::vector<uint64_t> node_free() {
        // CBA: stops at the first missing node directory (as free_memory_bytes does), sparse node ids give a false
        // "at risk 0.00" line only; list the node directory if a sparse-id host ever shows it
        std::vector<uint64_t> out;
        for (int n = 0; n < 64; ++n) {
            std::ifstream node("/sys/devices/system/node/node" + std::to_string(n) + "/meminfo");
            if (!node) break;
            std::string line;
            uint64_t kb = 0;
            while (std::getline(node, line)) {
                std::istringstream f(line);
                std::string a, id, key;
                if (f >> a >> id >> key >> kb && key == "MemFree:") break;
                kb = 0;
            }
            out.push_back(kb * 1024);
        }
        return out;
    }
    static std::string free_text(const std::vector<uint64_t>& free) {
        std::string s;
        char buf[64];
        for (size_t n = 0; n < free.size(); ++n) {
            std::snprintf(buf, sizeof buf, "%snode %zu %.2f GiB", n ? ", " : "", n, (double) free[n] / 1073741824.0);
            s += buf;
        }
        return s;
    }

    /// Decides from the live pool's plan; false with a logged reason when the split is on but placement cannot run.
    void init(const std::vector<uint64_t>& offsets, int64_t n_expert, const std::vector<uint64_t>& blob_bytes,
              const std::vector<uint64_t>& role_bytes) {
        // relies on the pool being built first (generate.cpp: the ExpertPool at ~5632, the complement at ~7690)
        const auto& plan = slender::kernels::cpu::active_numa_split();
        if (!plan.on || plan.test) return;
        free_before = node_free();
        const char* why = nullptr;
        if (role_bytes.size() != 3 * blob_bytes.size()) why = "this pack has no per-role byte sizes (not a GGUF-mapped native pack)";
        for (size_t l = 0; why == nullptr && l < blob_bytes.size(); ++l)
            if (role_bytes[3 * l] + role_bytes[3 * l + 1] + role_bytes[3 * l + 2] != blob_bytes[l])
                why = "the role sizes do not add up to the expert blob";
        for (int k = 0; why == nullptr && k < 2; ++k)
            if (plan.cores[k].empty()) why = "a slice has no core";
            else if (plan.nodes[k] < 0 || plan.nodes[k] >= 64) why = "a node id is out of range";
        if (why != nullptr) {
            std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement FAILED: %s; the complement is placed by "
                                 "first touch as usual (the split runs with remote reads)\n", why);
            return;
        }
        for (int k = 0; k < 2; ++k) {
            nodes[k] = plan.nodes[k];
            core[k] = plan.cores[k].front();   // workers come before the host core in the plan
            std::vector<std::pair<uint64_t, uint64_t>> all;
            for (size_t i = 0; i < offsets.size(); ++i) {
                if (offsets[i] == detail::kNoCacheComplement) continue;
                const size_t l = i / (size_t) n_expert;
                for (const auto& r : detail::numa_slice_ranges(offsets[i], &role_bytes[3 * l], k))
                    if (r.second > r.first) all.push_back(r);
            }
            std::sort(all.begin(), all.end());
            for (const auto& r : all) {   // coalesce: ends become monotonic, so a step finds its first range by bisection
                if (!ranges[k].empty() && r.first <= ranges[k].back().second)
                    ranges[k].back().second = std::max(ranges[k].back().second, r.second);
                else ranges[k].push_back(r);
            }
            for (const auto& r : ranges[k]) slice_bytes[k] += r.second - r.first;
        }
        place = true;
        t0 = std::chrono::steady_clock::now();
        std::fprintf(stderr, "FileExpertSource: NUMA placement of the complement: slice 0 -> node %d (%.2f GiB, toucher "
                             "CPU %d), slice 1 -> node %d (%.2f GiB, toucher CPU %d), 4 KiB pages; free before: %s\n",
                     nodes[0], (double) slice_bytes[0] / 1073741824.0, core[0], nodes[1],
                     (double) slice_bytes[1] / 1073741824.0, core[1], free_text(free_before).c_str());
    }

    /// Touches one byte per page of each slice's ranges clipped to [lo, hi), one pinned thread per slice; then the
    /// calling thread touches the step's other pages (outside every slice: slot tails, the arena end).  The caller
    /// must not re-touch slice pages: with automatic NUMA balancing on, its access faults would migrate them to its node.
    void touch_step(uint8_t* arena, uint64_t lo, uint64_t hi) {
        // CBA: two threads spawned per 1 GiB step (~50 spawns per start); long-lived touchers if the spawn ever shows
        auto touch = [&](int k) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(core[k], &set);
            if (sched_setaffinity(0, sizeof set, &set) != 0) pin_failed = true;
            const auto& rs = ranges[k];
            auto it = std::partition_point(rs.begin(), rs.end(), [&](const auto& r) { return r.second <= lo; });
            for (; it != rs.end() && it->first < hi; ++it)
                for (uint64_t at = std::max(it->first, lo); at < std::min(it->second, hi); at += 4096)
                    ((volatile uint8_t*) arena)[at] = 0;
        };
        // CBA: a failed spawn terminates; fall back to an unpinned touch if it ever happens
        std::thread a(touch, 0), b(touch, 1);
        a.join();
        b.join();
        size_t c[2] = {0, 0};   // the pages no slice holds, as the default loop touches them
        for (uint64_t at = lo; at < hi; at += 4096) {
            bool covered = false;
            for (int k = 0; k < 2; ++k) {
                while (c[k] < ranges[k].size() && ranges[k][c[k]].second <= at) ++c[k];
                covered = covered || (c[k] < ranges[k].size() && ranges[k][c[k]].first <= at);
            }
            if (!covered) ((volatile uint8_t*) arena)[at] = 0;
        }
    }

    /// After the drop: a node whose free memory cannot take its slice plus `reserve_share` will spill to the other node
    /// (no local reclaim); named up front, the 95 % check stays the verdict.
    void check_room(uint64_t reserve_share) const {
        for (int k = 0; k < 2; ++k) {
            const uint64_t room = (size_t) nodes[k] < free_after.size() ? free_after[(size_t) nodes[k]] : 0;
            if (room < slice_bytes[k] + reserve_share)
                std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement at risk: node %d has %.2f GiB free for its "
                                     "%.2f GiB slice plus %.2f GiB of reserve\n",
                             nodes[k], (double) room / 1073741824.0, (double) slice_bytes[k] / 1073741824.0,
                             (double) reserve_share / 1073741824.0);
        }
    }

    /// Samples one page in 64 of each slice with move_pages (null node list: returns each page's node) and logs the
    /// share on the intended node, once the arena is registered (its final state); `got < bytes` means the paced loop
    /// stopped early, `registered < bytes` that the driver did not page-lock all of it: the placement then fails.
    void report(const uint8_t* arena, uint64_t got, uint64_t registered, uint64_t bytes, const char* stop) const {
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        uint64_t on_node[2] = {0, 0}, sampled[2] = {0, 0}, per_node[2][64] = {}, absent[2] = {0, 0};
        constexpr int kNotSampled = -100000;   // outside any per-page status (a node id, or -errno)
        int sys_errno[2] = {0, 0};              // first errno of a failed move_pages batch, per slice
        size_t batches[2] = {0, 0}, failed[2] = {0, 0};
        std::vector<void*> pages;
        std::vector<int> status;
        for (int k = 0; k < 2; ++k) {
            uint64_t n = 0;
            pages.clear();
            for (const auto& r : ranges[k])
                for (uint64_t at = r.first; at < r.second; at += 4096, ++n)
                    if (n % 64 == 0) pages.push_back((void*) (arena + at));
            status.assign(pages.size(), -1);
            for (size_t b = 0; b < pages.size(); b += 4096) {
                const size_t cnt = std::min<size_t>(4096, pages.size() - b);
                ++batches[k];
                if (syscall(SYS_move_pages, 0, (unsigned long) cnt, pages.data() + b, nullptr, status.data() + b, 0) != 0) {
                    if (sys_errno[k] == 0) sys_errno[k] = errno;
                    ++failed[k];
                    for (size_t i = b; i < b + cnt; ++i) status[i] = kNotSampled;   // the syscall failed: no sample, unlike a page's own -errno
                }
            }
            for (int s : status) {
                if (s == kNotSampled) continue;
                ++sampled[k];
                if (s >= 0 && s < 64) ++per_node[k][s];
                else ++absent[k];
            }
            on_node[k] = nodes[k] >= 0 && nodes[k] < 64 ? per_node[k][nodes[k]] : 0;
        }
        double share[2];
        for (int k = 0; k < 2; ++k) share[k] = sampled[k] > 0 ? 100.0 * (double) on_node[k] / (double) sampled[k] : 0.0;
        char what[2][96];   // a slice whose move_pages batches all failed has no share to print
        for (int k = 0; k < 2; ++k) {
            if (batches[k] > 0 && failed[k] == batches[k]) std::snprintf(what[k], sizeof what[k], "not verified");
            else std::snprintf(what[k], sizeof what[k], "%.2f GiB (%.1f %% of its slices)",
                               share[k] / 100.0 * (double) slice_bytes[k] / 1073741824.0, share[k]);
        }
        std::fprintf(stderr, "FileExpertSource: NUMA placement: node %d %s, node %d %s; free before: %s; after the drop: %s; "
                             "pages taken and page-locked in %.1f s since the placement started\n",
                     nodes[0], what[0], nodes[1], what[1], free_text(free_before).c_str(), free_text(free_after).c_str(), secs);
        if (got < bytes)
            std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement FAILED: the paced loop stopped at %.2f of %.2f "
                                 "GiB (%s); the rest is first-touched by unpinned copy threads (memory not placed on its node: the split runs with remote reads)\n",
                         (double) got / 1073741824.0, (double) bytes / 1073741824.0, stop != nullptr ? stop : "?");
        else if (registered < bytes)
            std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement FAILED: only %.2f of %.2f GiB page-locked (%s); "
                                 "the unregistered pages can be migrated by NUMA balancing (memory not placed on its node: the split runs with remote reads)\n",
                         (double) registered / 1073741824.0, (double) bytes / 1073741824.0, stop != nullptr ? stop : "?");
        if (pin_failed)
            std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement: a toucher could not be pinned to its core\n");
        for (int k = 0; k < 2; ++k) {
            if (batches[k] > 0 && failed[k] == batches[k]) {
                std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement could not be verified: move_pages failed "
                                     "(errno %d: %s) for slice %d (node %d)\n", sys_errno[k], std::strerror(sys_errno[k]), k, nodes[k]);
                continue;
            }
            if (failed[k] > 0)
                std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement: move_pages failed (errno %d: %s) for %zu of %zu "
                                     "batches of slice %d; judged on the other samples\n", sys_errno[k],
                             std::strerror(sys_errno[k]), failed[k], batches[k], k);
            if (share[k] < 95.0)
                std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement FAILED: slice %d has %.1f %% of its pages "
                                     "on node %d (< 95 %%; of %llu sampled: node %d %llu, node %d %llu, not present %llu)\n",
                             k, share[k], nodes[k], (unsigned long long) sampled[k], nodes[0],
                             (unsigned long long) per_node[k][nodes[0]], nodes[1], (unsigned long long) per_node[k][nodes[1]],
                             (unsigned long long) absent[k]);
        }
    }
};
#endif

/// #286: an unbuffered file handle - a HANDLE on Windows, an O_DIRECT descriptor (as a pointer-sized integer) on Linux.
void close_direct(void* h) {
#if defined(_WIN32)
    CloseHandle((HANDLE) h);
#else
    ::close((int) (intptr_t) h);
#endif
}

#if defined(__linux__)
/// #3237: how fast this drive serves the experts' reads the two ways the file tier can take them - O_DIRECT preads of
/// 1 MiB at random places on 8 threads (the unbuffered tier's I/O threads) against first touches of the pages of random
/// 1 MiB pieces of a mapping on 3 threads (the cached tier: the pool's threads faulting the page cache in).  Regions the
/// page cache already holds are skipped, and the probed ranges are dropped from the cache again.  The best of two
/// rounds each; a few hundred MiB read, under two seconds per pass.  Done once per process.  false: not measurable.
struct TierProbeResult { bool done = false, ok = false; double direct_bps = 0, cached_bps = 0; };

bool file_tier_probe(const std::vector<std::string>& paths, double& direct_bps, double& cached_bps) {
    static std::mutex mu;
    static TierProbeResult memo;
    std::lock_guard<std::mutex> lk(mu);
    if (memo.done) { direct_bps = memo.direct_bps; cached_bps = memo.cached_bps; return memo.ok; }
    memo.done = true;
    const std::string* best = nullptr;
    uint64_t size = 0;
    for (const std::string& p : paths) {
        struct stat st{};
        if (::stat(p.c_str(), &st) == 0 && (uint64_t) st.st_size > size) { size = (uint64_t) st.st_size; best = &p; }
    }
    constexpr uint64_t kRegion = 1ull << 20;
    constexpr int kPerPass = 96, kRounds = 2;
    constexpr int kDirectThreads = 8, kCachedThreads = 3;
    if (best == nullptr || size < 8ull * kPerPass * kRegion * 2) return false;
    const int fd_d = ::open(best->c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    const int fd_b = ::open(best->c_str(), O_RDONLY | O_CLOEXEC);
    void* map = fd_b >= 0 ? mmap(nullptr, (size_t) size, PROT_READ, MAP_SHARED, fd_b, 0) : MAP_FAILED;
    auto cleanup = [&] {
        if (map != MAP_FAILED) munmap(map, (size_t) size);
        if (fd_d >= 0) ::close(fd_d);
        if (fd_b >= 0) ::close(fd_b);
    };
    if (fd_d < 0 || map == MAP_FAILED) { cleanup(); return false; }
    const uint8_t* base = static_cast<const uint8_t*>(map);
    uint64_t seed = (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count() * 6364136223846793005ull + 1442695040888963407ull;
    std::vector<uint64_t> used;
    auto pick = [&](std::vector<uint64_t>& out) {   // kPerPass distinct 1 MiB pieces the page cache does not hold
        out.clear();
        std::vector<unsigned char> vec(kRegion / 4096);
        for (int tries = 0; (int) out.size() < kPerPass && tries < kPerPass * 40; ++tries) {
            seed = seed * 6364136223846793005ull + 1442695040888963407ull;
            const uint64_t off = ((seed >> 20) % (size / kRegion)) * kRegion;
            if (std::find(used.begin(), used.end(), off) != used.end()) continue;
            if (mincore((void*) (base + off), (size_t) kRegion, vec.data()) != 0) continue;
            int res = 0;
            for (unsigned char c : vec) res += c & 1;
            if (res * 4 > (int) vec.size()) continue;
            used.push_back(off);
            out.push_back(off);
        }
        return (int) out.size() >= kPerPass / 2;
    };
    auto preadn = [&](uint8_t* dst, uint64_t off) {
        uint64_t done = 0;
        while (done < kRegion) {
            const ssize_t r = ::pread(fd_d, dst + done, (size_t) (kRegion - done), (off_t) (off + done));
            if (r < 0) { if (errno == EINTR) continue; return false; }
            if (r == 0) return false;
            done += (uint64_t) r;
        }
        return true;
    };
    double best_d = 0, best_c = 0;
    bool ok = true;
    for (int round = 0; round < kRounds && ok; ++round) {
        for (int mode = 0; mode < 2 && ok; ++mode) {   // 0: direct, 1: cached
            std::vector<uint64_t> offs;
            if (!pick(offs)) { ok = false; break; }
            std::atomic<size_t> next{0};
            std::atomic<uint64_t> bytes{0};
            std::atomic<int> failed{0};
            const auto t0 = std::chrono::steady_clock::now();
            const auto deadline = t0 + std::chrono::milliseconds(1500);
            std::vector<std::thread> th;
            const int nthreads = mode == 0 ? kDirectThreads : kCachedThreads;
            for (int t = 0; t < nthreads; ++t) {
                th.emplace_back([&] {
                    void* buf = nullptr;
                    if (mode == 0 && posix_memalign(&buf, 4096, kRegion) != 0) { failed = 1; return; }
                    volatile uint8_t sink = 0;
                    for (;;) {
                        const size_t i = next.fetch_add(1);
                        if (i >= offs.size() || std::chrono::steady_clock::now() > deadline) break;
                        if (mode == 0) {
                            if (!preadn((uint8_t*) buf, offs[i])) { failed = 1; break; }
                        } else {
                            for (uint64_t pg = 0; pg < kRegion; pg += 4096) sink = (uint8_t) (sink + base[offs[i] + pg]);
                        }
                        bytes.fetch_add(kRegion);
                    }
                    std::free(buf);
                });
            }
            for (std::thread& x : th) x.join();
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (failed.load() != 0 || bytes.load() == 0 || secs <= 0) { ok = false; break; }
            const double bps = (double) bytes.load() / secs;
            (mode == 0 ? best_d : best_c) = std::max(mode == 0 ? best_d : best_c, bps);
            for (uint64_t off : offs) {   // leave the page cache as it was
                (void) madvise((void*) (base + off), (size_t) kRegion, MADV_DONTNEED);
                (void) posix_fadvise(fd_b, (off_t) off, (off_t) kRegion, POSIX_FADV_DONTNEED);
            }
        }
    }
    cleanup();
    memo.ok = ok && best_d > 0 && best_c > 0;
    memo.direct_bps = best_d;
    memo.cached_bps = best_c;
    direct_bps = best_d;
    cached_bps = best_c;
    return memo.ok;
}
#endif

/// #286/#577: whether the file tier reads its `read_bytes` unbuffered, beside `arena_bytes` of RAM copy still to be
/// taken.  Windows times probe reads too (experts_unbuffered); on Linux the same rule as its `cache_counts = false`
/// arm decides: whether the file cache could keep those bytes at all, from MemAvailable and the tightest cgroup
/// limit (host_available_memory).  SLENDER_UNBUFFERED_LOAD=1 / 0 forces it either way, as on Windows.
bool file_tier_unbuffered(const std::vector<std::string>& paths, uint64_t arena_bytes, uint64_t read_bytes,
                          std::string& why) {
#if defined(_WIN32)
    return experts_unbuffered(paths, arena_bytes, why, /*cache_counts=*/false, read_bytes);
#elif defined(__linux__)
    (void) paths;
    if (const char* env = std::getenv("SLENDER_UNBUFFERED_LOAD"); env != nullptr && env[0] != '\0') {
        why = std::string("SLENDER_UNBUFFERED_LOAD=") + env;
        return env[0] != '0';
    }
    uint64_t avail = 0;
    if (!available_memory_bytes(avail)) {
        why = "the available RAM is unknown";
        return false;
    }
    // #1194: the experts read from the files are a skewed set: a cache holding a twentieth of them (at least 1.5 GiB)
    // serves most of the repeats, and beat the unbuffered reads at every room measured (it reads 2 to 7 times less from
    // the drive).  `avail` already has what this process and the cgroup hold taken off, so 1 GiB is left for the rest.
    // #1752 (KevinX8): ROCm queues are suspended while the kernel reclaims around the process's HMM-tracked arena
    // (#1691) on an MI50 (gfx906): the cached reads churn the page cache and reclaim unmaps the arena, so the gfx906
    // backend keeps the old room >= read_bytes rule.  Other HIP cards (gfx1201 measured: not affected) keep the new
    // rule; SLENDER_FILE_CACHE_OLD_RULE=1 / 0 forces the old rule on / off on any Linux build.
    bool old_rule = false;
#if defined(SLENDER_HIP_GFX906)
    old_rule = true;
#endif
    if (const char* r = std::getenv("SLENDER_FILE_CACHE_OLD_RULE"); r != nullptr && r[0] != '\0') old_rule = r[0] != '0';
    const bool keepable = old_rule
        ? slender::platform::file_cache_keeps(avail, arena_bytes, read_bytes)
        : slender::platform::file_cache_keeps(avail, arena_bytes, read_bytes, 1ull << 30, 0.05, 3ull << 29);
    char msg[256];
    std::snprintf(msg, sizeof msg, "%.1f GiB available, %.1f GiB of it still to be taken by the RAM copy, %.1f GiB "
                  "of experts read from the files: the file cache %s keep the ones that come back",
                  (double) avail / (1ull << 30), (double) arena_bytes / (1ull << 30), (double) read_bytes / (1ull << 30),
                  keepable ? "can" : "cannot");
    why = msg;
    // #3237: the room rule says the cache can keep the experts that come back, but when it holds under half of the read
    // set, whether it pays depends on the drive: on a PCIe 5 NVMe (8 GB/s direct) the cached path read prompts at half
    // the speed and decoded 3-4x slower than unbuffered reads, on a 1.7-2.5 GB/s NVMe the cache decodes faster.  So time
    // both paths once at start and read unbuffered only when the drive is fast and serves direct reads clearly faster
    // (platform::file_tier_prefers_direct).  SLENDER_FILE_TIER_PROBE=0 keeps the room rule alone.
    if (keepable && !old_rule && read_bytes > 0) {
        const char* pe = std::getenv("SLENDER_FILE_TIER_PROBE");
        const uint64_t margin = 1ull << 30;
        const double room = avail > arena_bytes + margin ? (double) (avail - arena_bytes - margin) : 0.0;
        const double held = room / (double) read_bytes;
        if (!(pe != nullptr && pe[0] == '0') && held < 0.5) {
            double d = 0, c = 0;
            char pm[256];
            if (file_tier_probe(paths, d, c)) {
                const bool direct = slender::platform::file_tier_prefers_direct(held, d, c);
                std::snprintf(pm, sizeof pm, "; the cache holds %.0f%% of the read set, direct reads %.2f GB/s, cached-path reads "
                              "%.2f GB/s (%.2fx): %s", held * 100.0, d / 1e9, c / 1e9, d / c,
                              direct ? "the file tier reads unbuffered" : "the file cache stays");
                why += pm;
                return direct;
            }
            why += "; the drive probe could not run, the file cache stays";
        }
    }
    return !keepable;
#else
    (void) paths; (void) arena_bytes; (void) read_bytes;
    why = "through the file cache (no unbuffered reads on this platform)";
    return false;
#endif
}

}  // namespace

// ================================ THE FILE-BACKED SOURCE ================================

FileExpertSource::~FileExpertSource() { close(); }

#if defined(__linux__)
namespace {
/// Bytes of [p, p + n) whose pages are in the page cache (mincore, page-granular); 0 when the call fails.
uint64_t resident_in(const uint8_t* p, uint64_t n) {
    if (n == 0) return 0;
    static thread_local std::vector<unsigned char> vec;
    const uintptr_t a = (uintptr_t) p & ~(uintptr_t) 4095, e = ((uintptr_t) p + (uintptr_t) n + 4095) & ~(uintptr_t) 4095;
    vec.resize((size_t) ((e - a) / 4096));
    if (mincore((void*) a, (size_t) (e - a), vec.data()) != 0) return 0;
    uint64_t pages = 0;
    for (unsigned char c : vec) pages += c & 1;
    return std::min<uint64_t>(n, pages * 4096);
}
/// A cheap residency probe: the first, last and two inner pages; the bytes of the range when all four are cached, else 0.
uint64_t resident_sampled(const uint8_t* p, uint64_t n) {
    if (n == 0) return 0;
    const uintptr_t a = (uintptr_t) p & ~(uintptr_t) 4095, e = ((uintptr_t) p + (uintptr_t) n - 1) & ~(uintptr_t) 4095;
    const uintptr_t pages = (e - a) / 4096;
    const uintptr_t at[4] = {a, a + (pages / 3) * 4096, a + (pages * 2 / 3) * 4096, e};
    for (uintptr_t x : at) {
        unsigned char v = 0;
        if (mincore((void*) x, 4096, &v) != 0 || (v & 1) == 0) return 0;
    }
    return n;
}
bool resident_sampled_n(const uint8_t* p, uint64_t n) { return resident_sampled(p, n) >= n; }
/// The whole range with pread (a short read continues); false on an error or an end of file.
bool pread_full(int fd, uint8_t* dst, uint64_t n, uint64_t off) {
    uint64_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, dst + done, (size_t) (n - done), (off_t) (off + done));
        if (r < 0) { if (errno == EINTR) continue; return false; }
        if (r == 0) return false;
        done += (uint64_t) r;
    }
    return true;
}
}  // namespace
#endif

int FileExpertSource::spans(int64_t layer, int64_t expert, Span* out) const {
    if (layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return 0;
    if (!role_ptr_.empty()) {
        if (unmapped_) return 0;   // the GGUF views are closed (drop_mapping)
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            const uint64_t per = role_bytes_[i];
            const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) expert * per);
            const size_t f = (size_t) role_file_[i];
            out[r] = {p, per, f < io_fds_.size() ? io_fds_[f] : -1, (uint64_t) (p - maps_[f].base), at};
            at += per;
        }
        return 3;
    }
    const uint8_t* b = mapped_blob(layer, expert);
    if (b == nullptr) return 0;
    const size_t f = (!layer_file_.empty() && (size_t) layer < layer_file_.size())
                         ? (size_t) layer_file_[(size_t) layer]
                         : 0;
    out[0] = {b, expert_blob_bytes(layer, expert), f < io_fds_.size() ? io_fds_[f] : -1, (uint64_t) (b - base_), 0};
    return 1;
}

uint64_t FileExpertSource::cached_bytes(int64_t layer, int64_t expert, uint64_t& total, bool exact) const {
    total = 0;
#if defined(__linux__)
    Span sp[3];
    const int ns = spans(layer, expert, sp);
    uint64_t res = 0;
    for (int i = 0; i < ns; ++i) {
        total += sp[i].n;
        res += exact ? resident_in(sp[i].p, sp[i].n) : resident_sampled(sp[i].p, sp[i].n);
    }
    return res;
#else
    (void) layer; (void) expert;
    return 0;
#endif
}

FileExpertSource::IoCounters FileExpertSource::io_counters() const {
    IoCounters c;
    c.cached_bytes = io_cached_.load(std::memory_order_relaxed);
    c.uncached_bytes = io_uncached_.load(std::memory_order_relaxed);
    c.pread_bytes = io_pread_bytes_.load(std::memory_order_relaxed);
    c.pread_us = io_pread_us_.load(std::memory_order_relaxed);
    c.pread_n = io_pread_n_.load(std::memory_order_relaxed);
    c.pf_jobs = io_pf_jobs_.load(std::memory_order_relaxed);
    c.pf_demand = io_pf_demand_.load(std::memory_order_relaxed);
    c.pf_read_blobs = io_pf_blobs_.load(std::memory_order_relaxed);
    c.pf_resident_skips = io_pf_skips_.load(std::memory_order_relaxed);
    c.pf_dropped = io_pf_dropped_.load(std::memory_order_relaxed);
    c.pf_used = io_pf_used_.load(std::memory_order_relaxed);
    c.pf_unused = io_pf_unused_.load(std::memory_order_relaxed);
    c.crit_us = io_crit_us_.load(std::memory_order_relaxed);
    c.crit_n = io_crit_n_.load(std::memory_order_relaxed);
    c.pf_bytes = io_pf_bytes_.load(std::memory_order_relaxed);
    c.pf_used_bytes = io_pf_used_bytes_.load(std::memory_order_relaxed);
    c.pf_late = io_pf_late_.load(std::memory_order_relaxed);
    c.pf_rej_conf = io_pf_rej_conf_.load(std::memory_order_relaxed);
    c.pf_rej_budget = io_pf_rej_budget_.load(std::memory_order_relaxed);
    if (io_sched_) {
        std::lock_guard<std::mutex> lk(const_cast<std::mutex&>(io_mu_));
        c.pf_budget_bytes = io_budget_now();
    }
    return c;
}

// 149-prefetch: the speculative bytes a decode window may read ahead.  Fixed (SLENDER_IO_PF_BUDGET_MB), or what the workers
// measured they can read in one window (one worker's rate x the workers x the window's time) times SLENDER_IO_PF_BUDGET_FRAC;
// 256 MB until both rates are known.
uint64_t FileExpertSource::io_budget_now() const {
    if (io_budget_fixed_ > 0) return io_budget_fixed_;
    if (io_bw_ <= 0.0 || io_win_us_ <= 0.0) return 256ull << 20;
    const double b = io_bw_ * (double) std::max(1, io_threads_) * io_win_us_ * io_budget_frac_ * io_scale_;
    return (uint64_t) std::max(16.0 * 1048576.0, b);
}

void FileExpertSource::io_window_tick() {
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(io_mu_);
    if (io_win_t0_.time_since_epoch().count() != 0) {
        const double us = std::chrono::duration<double, std::micro>(now - io_win_t0_).count();
        io_win_us_ = io_win_us_ <= 0.0 ? us : 0.8 * io_win_us_ + 0.2 * us;
    }
    io_win_t0_ = now;
    io_win_bytes_ = 0;
    // feedback: the share of the read-ahead bytes that a layer then used (the used count lags the reads by a window or
    // so; an EWMA over windows evens that out).  Below SLENDER_IO_PF_TARGET the budget shrinks (x0.7 a window, to 1/20),
    // above it it grows back (x1.1, to 1): a box whose page cache cannot hold what is read ahead stops paying for it.
    const uint64_t pf = io_pf_bytes_.load(std::memory_order_relaxed), used = io_pf_used_bytes_.load(std::memory_order_relaxed);
    const uint64_t dpf = pf - io_prev_pf_, du = used - io_prev_used_;
    io_prev_pf_ = pf;
    io_prev_used_ = used;
    if (io_target_ > 0.0 && dpf > 0) {
        const double u = std::min(1.0, (double) du / (double) dpf);
        io_useful_ = io_useful_ < 0.0 ? u : 0.8 * io_useful_ + 0.2 * u;
        io_scale_ = io_useful_ < io_target_ ? std::max(0.05, io_scale_ * 0.7) : std::min(1.0, io_scale_ * 1.1);
    }
}

// 149-prefetch: admit the predicted experts that are not resident.  An expert's bar is the base confidence, raised with
// the queue's fill against the window budget (a busy drive takes only the surer guesses); the window's speculative bytes
// stay within the budget; each job carries the layer clock by which it must have started (else the worker drops it).
void FileExpertSource::warm_scored(int64_t layer, const int64_t* experts, const float* conf, int64_t n, int ahead) {
    if (!io_sched_ || !io_pf_ || !direct_.empty() || !io_ahead_ || !gate_open()) { warm(layer, experts, n); return; }
    if (n <= 0 || layer < 0 || layer >= n_layers_) return;
    const uint64_t bytes = layer_blob_bytes_[(size_t) layer];
    const uint64_t deadline = io_epoch_.load(std::memory_order_relaxed) + (uint64_t) std::max(1, ahead);
    bool any = false;
    {
        std::lock_guard<std::mutex> lk(io_mu_);
        const uint64_t budget = io_budget_now();
        for (int64_t j = 0; j < n; ++j) {
            const int64_t e = experts[j];
            if (e < 0 || e >= n_expert_) continue;
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
            if (complement_ready_ && resident_blob(index) != nullptr) continue;   // in the RAM copy
            warm_count_.fetch_add(1, std::memory_order_relaxed);
            const double pressure = std::min(1.0, (double) io_q_bytes_ / (double) std::max<uint64_t>(1, budget));
            const double bar = (double) io_minconf_ + (1.0 - (double) io_minconf_) * pressure;
            const float c = conf != nullptr ? conf[j] : 1.0f;
            if ((double) c < bar) { io_pf_rej_conf_.fetch_add(1, std::memory_order_relaxed); continue; }
            if (io_win_bytes_ + bytes > budget) { io_pf_rej_budget_.fetch_add(1, std::memory_order_relaxed); continue; }
            bool dup = false;
            for (const IoJob& q : io_jobs_)
                if (q.layer == (int32_t) layer && q.expert == (int32_t) e) { dup = true; break; }
            if (dup) continue;
            io_jobs_.push_back({(int32_t) layer, (int32_t) e, c, deadline, bytes});
            io_q_bytes_ += bytes;
            io_win_bytes_ += bytes;
            any = true;
        }
    }
    if (any) io_cv_.notify_all();
}

void FileExpertSource::set_io_prefetch(bool on, int threads) {
    io_stop();
#if defined(__linux__)
    if (!on) return;
    if (base_ == nullptr || paths_.empty() || !direct_.empty()) return;   // unbuffered readers batch their own reads
    std::vector<int> fds;
    for (const std::string& path : paths_) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            for (int f : fds) ::close(f);
            return;
        }
        (void) posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);   // read exactly the range asked for, no read-ahead beyond it
        fds.push_back(fd);
    }
    io_fds_ = std::move(fds);
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (uint64_t b : layer_blob_bytes_) stage_blob_ = std::max(stage_blob_, b);
    }
    if (!warm_stamp_) warm_stamp_.reset(new std::atomic<uint32_t>[(size_t) (n_layers_ * n_expert_)]());
    io_threads_ = threads > 0 ? threads : 8;
    if (const char* v = std::getenv("SLENDER_IO_PF_AHEAD")) io_ahead_ = std::atoi(v) != 0;
    {   // experts.bin: fill the page cache from the workers and let the kernels read the mapping (SLENDER_IO_PF_STAGE=1: stage)
        const char* v = std::getenv("SLENDER_IO_PF_STAGE");
        io_fill_ = role_ptr_.empty() && !(v != nullptr && std::atoi(v) != 0);
    }
    io_pf_ = true;
    io_stats_ = true;
    io_quit_ = false;
    {   // 149-prefetch: SLENDER_IO_PF_SCHED=1 - deadlines, confidence admission and a per-window byte budget (off: as before)
        const char* v = std::getenv("SLENDER_IO_PF_SCHED");
        io_sched_ = v != nullptr && std::atoi(v) != 0;
        if (const char* m = std::getenv("SLENDER_IO_PF_MINCONF")) io_minconf_ = (float) std::clamp(std::atof(m), 0.0, 1.0);
        if (const char* m = std::getenv("SLENDER_IO_PF_BUDGET_MB")) io_budget_fixed_ = (uint64_t) std::max(0.0, std::atof(m) * 1048576.0);
        if (const char* m = std::getenv("SLENDER_IO_PF_BUDGET_FRAC")) io_budget_frac_ = std::clamp(std::atof(m), 0.01, 4.0);
        if (const char* m = std::getenv("SLENDER_IO_PF_TARGET")) io_target_ = std::clamp(std::atof(m), 0.0, 1.0);
        gate_on_ = true;   // 0.2.0: the decode gate comes with io prefetch; SLENDER_IO_PF_GATE=0 turns it off
        if (const char* m = std::getenv("SLENDER_IO_PF_GATE"); m != nullptr && m[0] != '\0') gate_on_ = std::atoi(m) != 0;
        if (const char* m = std::getenv("SLENDER_IO_PF_GATE_LO")) gate_lo_ = std::clamp(std::atof(m), 0.0, 1.0);
        if (const char* m = std::getenv("SLENDER_IO_PF_GATE_HI")) gate_hi_ = std::clamp(std::atof(m), gate_lo_, 1.0);
        if (const char* m = std::getenv("SLENDER_IO_PF_GATE_USEFUL")) gate_min_useful_ = std::clamp(std::atof(m), 0.0, 1.0);
    }
    if (!pf_mark_) {
        pf_mark_.reset(new std::atomic<uint8_t>[(size_t) (n_layers_ * n_expert_)]);
        for (int64_t i = 0; i < n_layers_ * n_expert_; ++i) pf_mark_[(size_t) i].store(0, std::memory_order_relaxed);
    }
    for (int i = 0; i < io_threads_; ++i) io_workers_.emplace_back([this] { io_worker(); });
#else
    (void) on; (void) threads;
#endif
}

void FileExpertSource::io_stop() {
    {
        std::lock_guard<std::mutex> lk(io_mu_);
        io_quit_ = true;
        io_q_.clear();
        io_jobs_.clear();
        io_q_bytes_ = 0;
    }
    io_cv_.notify_all();
    for (std::thread& t : io_workers_)
        if (t.joinable()) t.join();
    io_workers_.clear();
#if defined(__linux__)
    for (int f : io_fds_) ::close(f);
#endif
    io_fds_.clear();
    io_pf_ = false;
    io_quit_ = false;
}

void FileExpertSource::io_enqueue(int64_t layer, int64_t expert, bool ahead) {
    {
        std::lock_guard<std::mutex> lk(io_mu_);
        if (io_q_.size() >= 512) {   // the predictions run ahead of the reads: the oldest are the stalest
            io_q_.pop_front();
            io_pf_dropped_.fetch_add(1, std::memory_order_relaxed);
        }
        io_q_.emplace_back((int32_t) layer, (int32_t) expert | (ahead ? kIoAhead : 0));
    }
    io_cv_.notify_one();
}

// A read-ahead worker: takes a predicted (layer, expert), skips it when its pages are cached or it is already
// staged, and otherwise reads the whole blob into a staging buffer (copy_from_files preads what is not cached).
void FileExpertSource::io_worker() {
    slender::platform::name_this_thread("slender-io");
    for (;;) {
        int32_t layer, expert;
        bool ahead = true;   // a prediction (marked for the used / unused count), not a layer's own demand read
        {
            std::unique_lock<std::mutex> lk(io_mu_);
            io_cv_.wait(lk, [&] { return io_quit_ || !io_q_.empty() || !io_jobs_.empty(); });
            if (io_quit_) return;
            if (io_sched_ && io_q_.empty() && !io_jobs_.empty()) {   // (the layers' own reads in io_q_ go first)
                // 149-prefetch: drop the jobs whose layer the decode has reached (its demand read covers them); then the
                // earliest deadline, the surest guess first among equals
                const uint64_t now = io_epoch_.load(std::memory_order_relaxed);
                size_t best = io_jobs_.size();
                for (size_t i = 0; i < io_jobs_.size();) {
                    if (io_jobs_[i].deadline <= now) {
                        io_q_bytes_ -= std::min(io_q_bytes_, io_jobs_[i].bytes);
                        io_jobs_[i] = io_jobs_.back();
                        io_jobs_.pop_back();
                        io_pf_late_.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    ++i;
                }
                best = io_jobs_.size();
                for (size_t i = 0; i < io_jobs_.size(); ++i)
                    if (best == io_jobs_.size() || io_jobs_[i].deadline < io_jobs_[best].deadline ||
                        (io_jobs_[i].deadline == io_jobs_[best].deadline && io_jobs_[i].conf > io_jobs_[best].conf))
                        best = i;
                if (best == io_jobs_.size()) continue;   // all were late
                layer = io_jobs_[best].layer;
                expert = io_jobs_[best].expert;
                io_q_bytes_ -= std::min(io_q_bytes_, io_jobs_[best].bytes);
                io_jobs_[best] = io_jobs_.back();
                io_jobs_.pop_back();
            } else {
                if (io_q_.empty()) continue;
                layer = io_q_.back().first;   // the newest prediction first: it is the layer that comes next
                expert = io_q_.back().second & ~kIoAhead;
                ahead = (io_q_.back().second & kIoAhead) != 0;
                io_q_.pop_back();
            }
        }
        io_pf_jobs_.fetch_add(1, std::memory_order_relaxed);
        const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
        if (complement_ready_ && resident_blob(index) != nullptr) continue;
        if (!override_.empty() && override_[index] != nullptr) continue;
        const auto tjob = std::chrono::steady_clock::now();
        // 149-prefetch: one worker's read rate (bytes per microsecond), for the scheduler's window budget
        auto note_rate = [&](uint64_t b) {
            if (b == 0) return;
            const double us = std::max(1.0, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tjob).count());
            io_pf_bytes_.fetch_add(b, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lk(io_mu_);
            const double r = (double) b / us;
            io_bw_ = io_bw_ <= 0.0 ? r : 0.9 * io_bw_ + 0.1 * r;
        };
        if (io_fill_) {   // read what is not cached into a scratch buffer: the pages stay in the page cache for the kernels
#if defined(__linux__)
            static thread_local std::vector<uint8_t> scratch;
            Span sp[3];
            const int ns = spans(layer, expert, sp);
            bool any = false;
            uint64_t got = 0;
            for (int i = 0; i < ns; ++i) {
                if (sp[i].fd < 0 || resident_sampled_n(sp[i].p, sp[i].n)) continue;
                if (scratch.size() < sp[i].n) scratch.resize((size_t) sp[i].n);
                const auto t0 = std::chrono::steady_clock::now();
                if (pread_full(sp[i].fd, scratch.data(), sp[i].n, sp[i].off)) {
                    io_pread_bytes_.fetch_add(sp[i].n, std::memory_order_relaxed);
                    io_pread_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                                           std::memory_order_relaxed);
                    io_pread_n_.fetch_add(1, std::memory_order_relaxed);
                    any = true;
                    got += sp[i].n;
                }
            }
            if (any) {
                io_pf_blobs_.fetch_add(1, std::memory_order_relaxed);
                if (pf_mark_ && ahead) pf_mark_[index].store(1, std::memory_order_relaxed);   // read ahead: scored at the demand
                note_rate(got);
            }
            else io_pf_skips_.fetch_add(1, std::memory_order_relaxed);
#endif
            continue;
        }
        uint64_t total = 0;
        if (cached_bytes(layer, expert, total, false) >= total) {
            io_pf_skips_.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        size_t v = 0;
        bool fill = false;
        uint8_t* dst = nullptr;
        {
            std::lock_guard<std::mutex> lk(stage_mu_);
            if (stage_blob_ == 0) continue;
            const bool have = claim_stage((int64_t) layer * n_expert_ + expert, v, fill, /*ahead=*/true);
            if (have || !fill) continue;   // already staged or being read, or no buffer
            stage_pf_[v] = 1;
            dst = stage_ptr(v);
        }
        const bool ok = copy_from_files(layer, expert, dst);
        io_pf_blobs_.fetch_add(1, std::memory_order_relaxed);
        if (ok) file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
        if (ok) note_rate(layer_blob_bytes_[(size_t) layer]);
        {
            std::lock_guard<std::mutex> lk(stage_mu_);
            stage_busy_[v] = 0;
            if (!ok) {
                stage_of_.erase(stage_key_[v]);
                stage_key_[v] = -1;
                stage_pf_[v] = 0;
            }
        }
        stage_cv_.notify_all();
    }
}

// The decode's hand-out of a blob in the experts.bin file tier with io prefetch on: what a layer's prediction read
// ahead is staged; a blob whose pages are all cached is the mapping itself (no copy); the rest is read with one
// pread into a staging buffer, not faulted in by the kernels one small request at a time.
const uint8_t* FileExpertSource::io_blob(int64_t layer, int64_t expert) {
    const int64_t key = layer * n_expert_ + expert;
    if (io_fill_) {
        const uint8_t* b = mapped_blob(layer, expert);
        if (b != nullptr) {
            const uint64_t total = layer_blob_bytes_[(size_t) layer];
            file_read_bytes_.fetch_add(total, std::memory_order_relaxed);
        }
        return b;
    }
    bool have;
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        have = stage_of_.find(key) != stage_of_.end();
    }
    if (!have) {
        // prefetch() (every decode layer calls it first) staged what was not cached: what is not staged is cached
        const uint8_t* b = mapped_blob(layer, expert);
        if (b != nullptr) {
            const uint64_t total = layer_blob_bytes_[(size_t) layer];
            io_cached_.fetch_add(total, std::memory_order_relaxed);
            file_read_bytes_.fetch_add(total, std::memory_order_relaxed);
            return b;
        }
    }
    return staged_blob(layer, expert);
}

void FileExpertSource::set_ssd_stripe_dirs(const std::vector<std::string>& dirs) {
    ssd_stripe_dirs_.clear();
    for (const std::string& d : dirs) {
        if (!d.empty()) ssd_stripe_dirs_.push_back(d);
    }
}

bool FileExpertSource::open(const std::string& pack_dir, int64_t n_layers, int64_t n_expert, std::string& err) {
    close();
    if (n_layers <= 0 || n_expert <= 0) { err = "FileExpertSource: the geometry is empty"; return false; }
    const auto& layout = slender::kernels::cpu::expert_layout();
    if (layout.n_layers != n_layers || layout.n_expert != n_expert) {
        err = "FileExpertSource: the requested geometry does not match the loaded expert layout";
        return false;
    }
    if ((uint64_t) n_layers > (uint64_t) std::numeric_limits<int64_t>::max() / (uint64_t) n_expert) {
        err = "FileExpertSource: the expert count overflows";
        return false;
    }
    const uint64_t blob_count = (uint64_t) n_layers * (uint64_t) n_expert;
    if (blob_count > (uint64_t) std::numeric_limits<int64_t>::max() ||
        (uint64_t) n_layers > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "FileExpertSource: the expert count overflows";
        return false;
    }

    std::vector<uint64_t> layer_offsets((size_t) n_layers), layer_blob_bytes((size_t) n_layers);
    const uint64_t want = layout.total;
    if (want == 0 || want > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "FileExpertSource: the loaded expert layout has an invalid size";
        return false;
    }
    if (!layout.native) {
        if (blob_count > std::numeric_limits<uint64_t>::max() / (uint64_t) slender::kernels::cpu::BLOB) {
            err = "FileExpertSource: the canonical expert size overflows";
            return false;
        }
        const uint64_t canonical_size = blob_count * (uint64_t) slender::kernels::cpu::BLOB;
        if (want != canonical_size) {
            err = "FileExpertSource: the canonical expert layout has an inconsistent size";
            return false;
        }
        const uint64_t bytes = (uint64_t) slender::kernels::cpu::BLOB;
        const uint64_t layer_bytes = (uint64_t) n_expert * bytes;
        for (int64_t layer = 0; layer < n_layers; ++layer) {
            layer_offsets[(size_t) layer] = (uint64_t) layer * layer_bytes;
            layer_blob_bytes[(size_t) layer] = bytes;
        }
    } else {
        if (layout.offset.size() != (size_t) n_layers || layout.bytes.size() != (size_t) n_layers ||
            layout.fmt.size() != (size_t) n_layers) {
            err = "FileExpertSource: the native expert layout is incomplete";
            return false;
        }
        uint64_t at = 0;
        for (int64_t layer = 0; layer < n_layers; ++layer) {
            const size_t i = (size_t) layer;
            const uint64_t bytes = layout.blob_bytes(layer);
            const uint64_t layer_bytes = layout.layer_total_bytes(layer);
            if (layout.offset[i] != at || bytes == 0 || layer_bytes == 0) {
                err = "FileExpertSource: the native expert layout is invalid at layer " + std::to_string(layer);
                return false;
            }
            if (at > want || layer_bytes > want - at) {
                err = "FileExpertSource: the native expert layout exceeds its declared size at layer " +
                      std::to_string(layer);
                return false;
            }
            layer_offsets[i] = layout.offset[i];
            layer_blob_bytes[i] = bytes;
            at += layer_bytes;
        }
        if (at != want) {
            err = "FileExpertSource: the native expert layout has an inconsistent size";
            return false;
        }
    }
    const std::string path = pack_dir + "/experts.bin";
    if (layout.native && !gguf_.empty() && !std::filesystem::exists(path)) {
        // CS-T: no experts.bin - the model's GGUF shards, read in place
        blobs_ = (int64_t) blob_count;
        n_layers_ = n_layers;
        n_expert_ = n_expert;
        layer_offsets_ = std::move(layer_offsets);
        layer_blob_bytes_ = std::move(layer_blob_bytes);
        if (!open_gguf(err)) { close(); return false; }
        record_inputs(path, gguf_, layout, true);
        return true;
    }

#if defined(_WIN32)
    // UTF-8 -> UTF-16: the pack may live under a path with non-ASCII characters, and `CreateFileA` would
    // silently mangle it into a file-not-found.
    const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::vector<wchar_t> wpath((size_t) (wide > 0 ? wide : 1));
    if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wide);
    // **`FILE_FLAG_RANDOM_ACCESS` WAS HERE AND IT COST 14x.**
    //
    // The design depends on the OS page cache holding the whole 34 GB expert set, because this machine has
    // 64 GB of DDR5 and `L9` measured the CPU path at 44.14 GB/s from DRAM.  `FILE_FLAG_RANDOM_ACCESS` tells
    // the cache manager the opposite: it disables read-ahead AND it lets the manager drop the pages again
    // quickly, on the assumption that a large randomly-accessed file will not be re-read.  Measured, on
    // `slender generate --max-new 24`: **1.93 GB/s** - disk speed, 344 ms/token, and it never warmed up over 25
    // tokens, because the pages were being evicted as fast as they were faulted in.
    //
    // The correct flag is NO flag.  The access pattern IS random (10 of 512 experts per layer, a different 10
    // each layer), but every byte read is read again on the next token, so retention is the whole game.
    HANDLE f = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) {
        err = "FileExpertSource: cannot open " + path;
        return false;
    }
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(f, &sz)) {
        CloseHandle(f);
        err = "FileExpertSource: cannot size " + path;
        return false;
    }
    if ((uint64_t) sz.QuadPart != want) {
        char buf[400];
        std::snprintf(buf, sizeof buf,
                      "FileExpertSource: %s is %llu B but the loaded expert layout requires %llu B - this is not "
                      "the pack this geometry came from",
                      path.c_str(), (unsigned long long) sz.QuadPart, (unsigned long long) want);
        CloseHandle(f);
        err = buf;
        return false;
    }
    HANDLE m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (m == nullptr) {
        CloseHandle(f);
        err = "FileExpertSource: CreateFileMapping failed on " + path;
        return false;
    }
    void* view = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (view == nullptr) {
        CloseHandle(m);
        CloseHandle(f);
        err = "FileExpertSource: MapViewOfFile failed on " + path;
        return false;
    }
    file_ = f;
    mapping_ = m;
    base_ = (const uint8_t*) view;
    paths_.assign(1, path);
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "FileExpertSource: cannot open " + path; return false; }
    struct stat st{};
    if (fstat(fd, &st) != 0) { ::close(fd); err = "FileExpertSource: cannot stat " + path; return false; }
    if (st.st_size < 0 || (uint64_t) st.st_size != want) {
        char buf[400];
        std::snprintf(buf, sizeof buf,
                      "FileExpertSource: %s is %llu B but the loaded expert layout requires %llu B - this is not "
                      "the pack this geometry came from",
                      path.c_str(), (unsigned long long) (st.st_size < 0 ? 0 : st.st_size),
                      (unsigned long long) want);
        ::close(fd);
        err = buf;
        return false;
    }
    void* view = mmap(nullptr, (size_t) want, PROT_READ, MAP_SHARED, fd, 0);
    if (view == MAP_FAILED) { ::close(fd); err = "FileExpertSource: mmap failed on " + path; return false; }
    fd_ = fd;
    base_ = (const uint8_t*) view;
    paths_.assign(1, path);   // #286: open_direct opens it again with O_DIRECT
#endif
    blobs_ = (int64_t) blob_count;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    mapped_bytes_ = want;
    layer_offsets_ = std::move(layer_offsets);
    layer_blob_bytes_ = std::move(layer_blob_bytes);
    if (ssd_stripe_dirs_.size() >= 2) {
        const size_t nd = ssd_stripe_dirs_.size();
        paths_.clear();
        paths_.reserve(nd);
        std::vector<bool> drive_hit(nd, false);
        std::set<std::string> warned_stripe_candidates;   // (one WARNING per candidate path, even if a dir repeats)
        for (size_t d = 0; d < nd; ++d) {
            std::error_code ec;
            const std::filesystem::path cand = std::filesystem::path(ssd_stripe_dirs_[d]) / "experts.bin";
            // The original selection, in the same order: a regular file whose byte size is the primary file's `want`.
            const bool regular = std::filesystem::is_regular_file(cand, ec) && !ec;
            uint64_t have = 0;
            bool sized = false;
            if (regular) {
                const auto cand_size = std::filesystem::file_size(cand, ec);
                sized = !ec;
                if (sized) have = (uint64_t) cand_size;
            }
            if (regular && sized && have == want) {
                paths_.push_back(cand.string());
                drive_hit[d] = true;
            } else {
                // A stripe directory the flag names but cannot serve from: say so loudly, with the exact path and
                // sizes, instead of only a fallback count in the summary below.  The layers still fall back to the
                // primary file exactly as before; SSD `d` is simply not used.
                paths_.push_back(path);
                const std::string cand_s = cand.string();
                std::string what;
                if (!regular)
                    what = ec ? "cannot be checked (" + ec.message() + ")" : "is missing or not a regular file";
                else if (!sized)
                    what = "cannot be sized (" + ec.message() + ")";
                else
                    what = "is " + std::to_string((unsigned long long) have) + " B";
                if (warned_stripe_candidates.insert(cand_s).second)
                    std::fprintf(stderr,
                                 "FileExpertSource: WARNING: --ssd-stripe: %s %s; expected %llu B (the size of the "
                                 "primary %s). Its layers fall back to the primary path, so SSD %s is not used\n",
                                 cand_s.c_str(), what.c_str(), (unsigned long long) want, path.c_str(),
                                 ssd_stripe_dirs_[d].c_str());
            }
        }
        layer_file_.resize((size_t) n_layers);
        std::vector<int64_t> drive_layers(nd, 0);
        int64_t fallback_layers = 0;
        for (int64_t l = 0; l < n_layers; ++l) {
            const size_t d = (size_t) (l % (int64_t) nd);
            layer_file_[(size_t) l] = (int) d;
            if (drive_hit[d]) ++drive_layers[d];
            else ++fallback_layers;
        }
        if (nd == 2) {
            std::fprintf(stderr, "FileExpertSource: dual-SSD stripe: %lld even layers -> %s, %lld odd layers -> %s",
                         (long long) drive_layers[0], drive_hit[0] ? ssd_stripe_dirs_[0].c_str() : path.c_str(),
                         (long long) drive_layers[1], drive_hit[1] ? ssd_stripe_dirs_[1].c_str() : path.c_str());
            if (fallback_layers > 0)
                std::fprintf(stderr, " (%lld fallback layers -> %s)", (long long) fallback_layers, path.c_str());
            std::fprintf(stderr, "\n");
        } else {
            std::fprintf(stderr, "FileExpertSource: %zu-way SSD stripe (experts.bin):", nd);
            for (size_t d = 0; d < nd; ++d)
                std::fprintf(stderr, "%s drive %zu (%lld layers) -> %s", d ? "," : "", d,
                             (long long) drive_layers[d], drive_hit[d] ? ssd_stripe_dirs_[d].c_str() : path.c_str());
            if (fallback_layers > 0)
                std::fprintf(stderr, " (%lld fallback layers)", (long long) fallback_layers);
            std::fprintf(stderr, "\n");
        }
    }
    record_inputs(path, gguf_, layout, false);
    return true;
}

void FileExpertSource::close() {
    cancel_cache_complement();
    free_bg_pending();
    prefetch_end();
    ram_stop();
    io_stop();
    direct_ahead_stop();
    inputs_.clear();
    if (complement_arena_ != nullptr) {
        if (complement_host_ != nullptr) slender::core::dma_unregister_host_range(complement_host_);
        if (complement_pinned_ && !complement_registered_) (void) cudaFreeHost(complement_arena_);
        else {
            if (complement_registered_) (void) slender::core::pin_unregister(complement_arena_);
            slender::core::win_hip_release_alias_claims(complement_alias_claims_);
            if (complement_locked_ > 0)
                slender::platform::unlock_resident((uint8_t*) complement_arena_ + complement_lock_off_, complement_locked_);
#if defined(_WIN32)
            _aligned_free(complement_arena_);
#else
            std::free(complement_arena_);
#endif
        }
    }
    slender::core::win_hip_release_alias_claims(complement_alias_claims_);
    if (xstage_ != nullptr) {
        slender::core::dma_unregister_host_range(xstage_);
        if (xstage_pinned_) (void) cudaFreeHost(xstage_);
        else std::free(xstage_);
    }
    xstage_ = nullptr;
    xstage_pinned_ = false;
    xstage_cap_ = 0;
    xstage_blob_ = 0;
    override_.clear();
    staged_.clear();
    exchange_storage_.clear();
    exchanges_ = 0;
    file_reads_.store(0);
    complement_arena_ = nullptr;
    complement_host_ = nullptr;
    complement_device_ = nullptr;
    complement_bytes_ = 0;
    complement_offsets_.clear();
    complement_pinned_ = false;
    complement_partial_ = false;
    complement_registered_ = false;
    complement_pin_limit_ = 0;
    complement_lock_off_ = 0;
    complement_ready_.store(false, std::memory_order_release);
    bg_complement_done_.store(false, std::memory_order_release);
    bg_complement_staged_.store(false, std::memory_order_release);
    bg_complement_running_.store(false, std::memory_order_release);
    stop_bg_complement_.store(false, std::memory_order_release);
    complement_full_ = false;
    complement_locked_ = 0;
    complement_lent_slots_ = 0;
    {
        std::lock_guard<std::mutex> lk(alias_mu_);
        alias_dirty_idx_.clear();
    }
    if (!maps_.empty()) {
        for (Map& m : maps_) {
#if defined(_WIN32)
            if (m.base != nullptr && !m.closed) UnmapViewOfFile((LPCVOID) m.base);
            if (m.mapping != nullptr) CloseHandle((HANDLE) m.mapping);
            if (m.file != nullptr) CloseHandle((HANDLE) m.file);
#else
            if (m.base != nullptr && !m.closed) munmap((void*) m.base, (size_t) m.bytes);
            if (m.fd >= 0) ::close(m.fd);
#endif
        }
        maps_.clear();
        base_ = nullptr;   // one of the views above
        unmapped_ = false;
    }
    role_ptr_.clear();
    role_bytes_.clear();
    role_file_.clear();
    layer_file_.clear();
    paths_.clear();
    for (void* h : direct_) close_direct(h);
    direct_.clear();
    if (direct_mirror_ != nullptr) close_direct(direct_mirror_);
    direct_mirror_ = nullptr;
    for (void* h : pdirect_) close_direct(h);
    pdirect_.clear();
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        // the buffers' last copies end before they are freed (#1237)
        if (!stage_ev_.empty()) (void) cudaDeviceSynchronize();
        stage_free_events();
        stage_buf_.clear();
        stage_skip_.clear();
        stage_alias_.clear();
        stage_land_i_.clear();
        stage_land_at_.clear();
        through_live_.clear();
        stage_in_place_.clear();
        stage_key_.clear();
        stage_epoch_.clear();
        stage_used_.clear();
        stage_busy_.clear();
        stage_pf_.clear();
        stage_of_.clear();
        stage_blob_ = 0;
        stage_seq_ = 0;
        epoch_ = 0;
        last_layer_ = -1;
        stage_grew_ = false;
    }
    ram_reads_.store(0);
    warm_stamp_.reset();
    warm_hits_.store(0);
    warm_count_.store(0);
    file_read_bytes_.store(0);
    file_blob_bytes_.store(0);
    file_us_.store(0);
    io_cached_.store(0); io_uncached_.store(0); io_pread_bytes_.store(0); io_pread_us_.store(0); io_pread_n_.store(0);
    io_pf_jobs_.store(0); io_pf_blobs_.store(0); io_pf_skips_.store(0); io_pf_dropped_.store(0);
    io_pf_used_.store(0); io_pf_unused_.store(0); io_crit_us_.store(0); io_crit_n_.store(0);
#if defined(_WIN32)
    if (base_ != nullptr && !unmapped_) UnmapViewOfFile((LPCVOID) base_);
    unmapped_ = false;
    if (mapping_ != nullptr) CloseHandle((HANDLE) mapping_);
    if (file_ != nullptr) CloseHandle((HANDLE) file_);
    mapping_ = nullptr;
    file_ = nullptr;
#else
    if (base_ != nullptr) munmap((void*) base_, (size_t) mapped_bytes_);
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
#endif
    base_ = nullptr;
    blobs_ = 0;
    n_layers_ = 0;
    n_expert_ = 0;
    mapped_bytes_ = 0;
    layer_offsets_.clear();
    layer_blob_bytes_.clear();
    reads_ = 0;
}


bool ExpertSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    const uint8_t* b = blob(layer, expert);
    if (b == nullptr || dst == nullptr) return false;
    std::memcpy(dst, b, (size_t) slender::kernels::cpu::expert_layout().blob_bytes(layer, expert));
    return true;
}

bool ExpertSource::copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (!copy_blob(layers[i], experts[i], dst[i])) return false;
    return true;
}

// ================================ CS-T: THE GGUF SHARDS IN PLACE ================================
//
// A native pack without experts.bin: every file native_experts.txt names is mapped (MapViewOfFile / mmap, no
// flag - the same retention argument as experts.bin above), and an expert's blob [gate rows | up rows | down rows]
// is three slices of three tensors, possibly in two shards (UD-Q4_K_XL's layer 11).  Nothing is read at open; a
// blob is assembled when it is asked for (`blob`, into a small pool of buffers) or copied where it is needed
// (`copy_blob`: the RAM copy, the prompt path's pinned stager buffers).
bool FileExpertSource::open_gguf(std::string& err) {
    const auto& lay = slender::kernels::cpu::expert_layout();
    if (!check_experts_gguf(gguf_, lay, err)) { err = "FileExpertSource: " + err; return false; }
    const size_t cut = gguf_.find_last_of("/\\");
    const std::string dir = cut == std::string::npos ? std::string() : gguf_.substr(0, cut + 1);
    const size_t n_stripes = ssd_stripe_dirs_.size() >= 2 ? ssd_stripe_dirs_.size() : 0;
    std::map<std::pair<size_t, std::string>, size_t> index;
    std::map<std::string, uint64_t> orig_sizes;
    std::vector<int64_t> stripe_layers(n_stripes, 0);
    int64_t fallback_layers = 0;
    std::set<std::string> warned_stripe_candidates;   // (one WARNING per candidate shard path, not per role/layer)
    role_ptr_.assign((size_t) (3 * n_layers_), nullptr);
    role_bytes_.assign((size_t) (3 * n_layers_), 0);
    role_file_.assign((size_t) (3 * n_layers_), 0);
    for (int64_t l = 0; l < n_layers_; ++l) {
        const auto& fm = lay.fmt[(size_t) l];
        const uint64_t per[3] = {fm.up_off, fm.down_off - fm.up_off, lay.bytes[(size_t) l] - fm.down_off};
        const size_t drive = n_stripes >= 2 ? (size_t) (l % (int64_t) n_stripes) : 0;
        bool layer_striped = (n_stripes >= 2);
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * l + r);
            const std::string orig_path = lay.gguf_file.size() > i && !lay.gguf_file[i].empty() ? dir + lay.gguf_file[i]
                                                                                                 : gguf_;
            std::string path = orig_path;
            if (n_stripes >= 2) {
                auto osz_it = orig_sizes.find(orig_path);
                if (osz_it == orig_sizes.end()) {
                    std::error_code ec;
                    const uint64_t sz = std::filesystem::file_size(orig_path, ec);
                    osz_it = orig_sizes.emplace(orig_path, ec ? 0ull : sz).first;
                }
                const std::filesystem::path base_name = std::filesystem::path(orig_path).filename();
                const std::filesystem::path cand = std::filesystem::path(ssd_stripe_dirs_[drive]) / base_name;
                std::error_code ec;
                const bool regular = std::filesystem::is_regular_file(cand, ec) && !ec;
                uint64_t cand_size = 0;
                bool cand_sized = false;
                if (regular) {
                    const auto sz = std::filesystem::file_size(cand, ec);
                    cand_sized = !ec;
                    if (cand_sized) cand_size = (uint64_t) sz;
                }
                // The original selection: a regular candidate, and - when the original shard's size is known - the
                // same byte size.  An unknown original size (0) accepts any regular candidate, as before.
                const bool cand_ok = regular && (osz_it->second == 0 || (cand_sized && cand_size == osz_it->second));
                if (cand_ok) {
                    path = cand.string();
                } else {
                    layer_striped = false;
                    // A stripe directory the flag names but cannot serve this shard from: say so loudly, once per
                    // candidate path (one shard can back several roles and layers), naming the exact files and sizes.
                    // The layers still fall back to the original shard exactly as before; SSD `drive` is not used for
                    // them.
                    const std::string cand_s = cand.string();
                    if (warned_stripe_candidates.insert(cand_s).second) {
                        std::string what;
                        if (!regular)
                            what = ec ? "cannot be checked (" + ec.message() + ")" : "is missing or not a regular file";
                        else if (!cand_sized)
                            what = "cannot be sized (" + ec.message() + ")";
                        else
                            what = "is " + std::to_string((unsigned long long) cand_size) + " B";
                        const bool known = osz_it->second != 0;
                        const std::string expect =
                            known ? "expected " + std::to_string((unsigned long long) osz_it->second) +
                                        " B (the size of the original shard " + orig_path + ")"
                                  : "expected the original shard's size (could not size " + orig_path + ")";
                        std::fprintf(stderr,
                                     "FileExpertSource: WARNING: --ssd-stripe: %s %s; %s. Those layers fall back to the "
                                     "original shard, so SSD %s is not used\n",
                                     cand_s.c_str(), what.c_str(), expect.c_str(),
                                     ssd_stripe_dirs_[drive].c_str());
                    }
                }
            }
            const std::pair<size_t, std::string> key{drive, path};
            auto it = index.find(key);
            if (it == index.end()) {
                Map m;
#if defined(_WIN32)
                const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
                std::vector<wchar_t> wpath((size_t) (wide > 0 ? wide : 1));
                if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wide);
                HANDLE f = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                       FILE_ATTRIBUTE_NORMAL, nullptr);
                LARGE_INTEGER sz{};
                if (f == INVALID_HANDLE_VALUE || !GetFileSizeEx(f, &sz)) {
                    if (f != INVALID_HANDLE_VALUE) CloseHandle(f);
                    err = "FileExpertSource: cannot open " + path;
                    return false;
                }
                HANDLE mh = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
                void* view = mh != nullptr ? MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0) : nullptr;
                if (view == nullptr) {
                    if (mh != nullptr) CloseHandle(mh);
                    CloseHandle(f);
                    err = "FileExpertSource: cannot map " + path;
                    return false;
                }
                m.file = f;
                m.mapping = mh;
                m.bytes = (uint64_t) sz.QuadPart;
                m.base = (const uint8_t*) view;
#else
                const int fd = ::open(path.c_str(), O_RDONLY);
                struct stat st{};
                if (fd < 0 || fstat(fd, &st) != 0 || st.st_size <= 0) {
                    if (fd >= 0) ::close(fd);
                    err = "FileExpertSource: cannot open " + path;
                    return false;
                }
                void* view = mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_SHARED, fd, 0);
                if (view == MAP_FAILED) { ::close(fd); err = "FileExpertSource: cannot map " + path; return false; }
                m.fd = fd;
                m.bytes = (uint64_t) st.st_size;
                m.base = (const uint8_t*) view;
#endif
                maps_.push_back(m);
                paths_.push_back(path);
                it = index.emplace(key, maps_.size() - 1).first;
            }
            const Map& m = maps_[it->second];
            role_file_[i] = (int) it->second;
            const uint64_t at = lay.gguf_off[i], bytes = per[r] * (uint64_t) n_expert_;
            if (at > m.bytes || bytes > m.bytes - at) {   // check_experts_gguf proved it; the mapping must agree
                err = "FileExpertSource: an expert span runs past the end of " + path;
                return false;
            }
            role_ptr_[i] = m.base + (size_t) at;
            role_bytes_[i] = per[r];
        }
        if (n_stripes >= 2) {
            if (layer_striped) ++stripe_layers[drive];
            else ++fallback_layers;
        }
    }
    if (n_stripes == 2) {
        std::fprintf(stderr, "FileExpertSource: dual-SSD stripe: %lld even layers -> %s, %lld odd layers -> %s (%zu shard handles",
                     (long long) stripe_layers[0], ssd_stripe_dirs_[0].c_str(),
                     (long long) stripe_layers[1], ssd_stripe_dirs_[1].c_str(), maps_.size());
        if (fallback_layers > 0)
            std::fprintf(stderr, ", %lld fallback layers -> original shards", (long long) fallback_layers);
        std::fprintf(stderr, ")\n");
    } else if (n_stripes > 2) {
        std::fprintf(stderr, "FileExpertSource: %zu-way SSD stripe:", n_stripes);
        for (size_t d = 0; d < n_stripes; ++d)
            std::fprintf(stderr, "%s drive %zu (%lld layers) -> %s", d ? "," : "", d,
                         (long long) stripe_layers[d], ssd_stripe_dirs_[d].c_str());
        std::fprintf(stderr, " (%zu shard handles", maps_.size());
        if (fallback_layers > 0)
            std::fprintf(stderr, ", %lld fallback layers", (long long) fallback_layers);
        std::fprintf(stderr, ")\n");
    }
    base_ = maps_.front().base;       // "opened"; mapped_blob answers nullptr in this mode
    warm_stamp_.reset(new std::atomic<uint32_t>[(size_t) (n_layers_ * n_expert_)]());
    for (uint64_t b : layer_blob_bytes_) stage_blob_ = std::max(stage_blob_, b);
    return true;
}

bool FileExpertSource::copy_from_files(int64_t layer, int64_t expert, uint8_t* dst) const {
    if (dst == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    if (!direct_.empty()) {   // #286: from the drive; a failed read falls back to the mapping below
        const Fill f{0, layer, expert, dst};
        if (read_direct(&f, 1)) return true;
        direct_fallbacks_.fetch_add(1, std::memory_order_relaxed);
    }
#if defined(__linux__)
    if (io_pf_ || io_stats_) {   // count what the page cache holds; with io prefetch, read what it does not with pread
        Span sp[3];
        const int ns = spans(layer, expert, sp);
        for (int i = 0; i < ns; ++i) {
            const uint64_t res = resident_in(sp[i].p, sp[i].n);
            io_cached_.fetch_add(res, std::memory_order_relaxed);
            io_uncached_.fetch_add(sp[i].n - res, std::memory_order_relaxed);
            const bool dec = in_decode();
            if (gate_on_ && dec) {
                gate_c_.fetch_add(res, std::memory_order_relaxed);
                gate_u_.fetch_add(sp[i].n - res, std::memory_order_relaxed);
            }
            if (io_pf_ && res < sp[i].n && sp[i].fd >= 0 && !(dec && !gate_open())) {
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = pread_full(sp[i].fd, dst + sp[i].at, sp[i].n, sp[i].off);
                io_pread_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                                       std::memory_order_relaxed);
                io_pread_n_.fetch_add(1, std::memory_order_relaxed);
                if (ok) {
                    io_pread_bytes_.fetch_add(sp[i].n, std::memory_order_relaxed);
                    continue;
                }
            }
            std::memcpy(dst + sp[i].at, sp[i].p, (size_t) sp[i].n);
        }
        if (ns > 0) return true;
    }
#endif
    if (!role_ptr_.empty()) {
        if (unmapped_) return false;   // drop_mapping closed the GGUF views: only the unbuffered reads remain
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            const uint64_t per = role_bytes_[i];
            std::memcpy(dst + at, role_ptr_[i] + (size_t) ((uint64_t) expert * per), (size_t) per);
            at += per;
        }
        return true;
    }
    const uint8_t* b = mapped_blob(layer, expert);
    if (b == nullptr) return false;
    std::memcpy(dst, b, (size_t) expert_blob_bytes(layer, expert));
    return true;
}

// Pinned stage buffers (PR 1237): opt-in (SLENDER_STAGE_PIN=1).  On by default they corrupted IQ3_S decode after a 4096-token
// prompt in the 0.1.41 release gate (48 tokens of id 0; off = identical to 0.1.40.4): with page-locked buffers the cache-fill
// copy is truly asynchronous, so a recycled stage buffer can be overwritten before its copy finishes.  Off until that is fixed.
#define STAGE_PIN_DEFAULT 0
constexpr uint64_t kStagePinFloor = 3ull << 30;   // RAM left available after a pinned stage buffer
void FileExpertSource::StageBufFree::operator()(uint8_t* p) const noexcept {
    if (pinned) (void) cudaFreeHost(p);
#if defined(_WIN32)
    else if (aligned) _aligned_free(p);
#endif
    else delete[] p;
}

// A blob assembled from the three role slices.  The buffer of a (layer, expert) is reused for another only once
// its blob has not been asked for during `kStageAge` layers (begin_layer) or 256 assemblies, whichever comes
// first, and never while it is being filled: the pool computes a layer's misses before it starts the next, and a
// fill (the GPU cache at startup, an adaptive swap, a helper GPU) copies the blob right away.
//
// `claim_stage` finds or reserves the buffer of `key` (stage_mu_ held): true when the blob is already there (or
// being filled by another thread - the caller then waits), false when the caller must fill buffer `v`.
// SLENDER_RAM_THROUGH=1 (opt-in): a missed expert's read lands straight in the RAM place of the layer's least used expert that isn't
// routed this layer, so admitting it costs no copy.  Replaces the SLENDER_RAM_ADAPT moves.  The tier's places are padded and 4 KiB
// aligned, as an unbuffered read needs, and a read never touches a neighbour.  SLENDER_RAM_THROUGH_VERIFY=N: every N admits, the
// whole tier against the file.
namespace { bool ram_through_env() { static const bool on = [] { const char* v = std::getenv("SLENDER_RAM_THROUGH"); return v != nullptr && v[0] == '1'; }(); return on; } }

bool FileExpertSource::claim_stage(int64_t key, size_t& v, bool& fill, bool ahead) {
    constexpr uint64_t kStageSeq = 256;
    const uint64_t seq = ++stage_seq_;
    auto it = stage_of_.find(key);
    fill = false;
    if (it != stage_of_.end()) {
        v = it->second;
        stage_epoch_[v] = epoch_;
        stage_used_[v] = seq;
        if (!ahead && stage_pf_[v]) {   // a layer asked for what was read ahead
            stage_pf_[v] = 0;
            io_pf_used_.fetch_add(1, std::memory_order_relaxed);
            io_pf_used_bytes_.fetch_add(layer_blob_bytes_[(size_t) (key / n_expert_)], std::memory_order_relaxed);
        }
        return true;
    }
    v = stage_buf_.size();
    uint64_t oldest = std::numeric_limits<uint64_t>::max();
    for (size_t i = 0; i < stage_buf_.size(); ++i)
        if (!stage_busy_[i] && (stage_epoch_[i] + kStageAge <= epoch_ || stage_used_[i] + kStageSeq <= seq) &&
            stage_used_[i] < oldest) {
            oldest = stage_used_[i];
            v = i;
        }
    if (v == stage_buf_.size()) {
        // Pinned, where the driver allows: a stage buffer is the source of the cache fill's cudaMemcpyAsync,
        // and a pageable source is staged through the driver's bounce buffer - an extra copy at a fraction of
        // the transfer rate, on the calling thread.  A failure falls back to pageable for this buffer.
        // SLENDER_STAGE_PIN: 0 keeps them pageable (as before 0.1.41), 1 always tries to pin, unset (the default) pins while
        // the host has kStagePinFloor of RAM to spare beside this buffer (the pool grows to ~257 buffers, 0.4-0.6 GiB):
        // a low-RAM box keeps pageable ones instead of paying for the pinning (recommend, never force).
        static const int pin_mode = [] { const char* v = std::getenv("SLENDER_STAGE_PIN"); return v == nullptr ? -1 : (std::atoi(v) != 0 ? 1 : 0); }();
        bool want_pin = pin_mode != 0;
        if (pin_mode < 0) {
            uint64_t avail = 0;
            want_pin = STAGE_PIN_DEFAULT && available_memory_bytes(avail) && avail >= (uint64_t) stage_blob_ + kStagePinFloor;
        }
        void* p = nullptr;
        cudaError_t pin_err = cudaSuccess;
        if (want_pin) pin_err = cudaHostAlloc(&p, (size_t) stage_blob_, cudaHostAllocDefault);
        const bool pinned = want_pin && pin_err == cudaSuccess && p != nullptr;
        if (!pinned) (void) cudaGetLastError();   // the failed alloc's sticky error is ours, not the caller's
        bool aligned = false;
#if defined(_WIN32)
        static const bool in_place_on = [] { const char* v = std::getenv("SLENDER_DIRECT_IN_PLACE"); return v == nullptr || std::atoi(v) != 0; }();
        aligned = !pinned && in_place_on && role_ptr_.empty() && !direct_.empty();
#endif
        uint8_t* raw = pinned ? (uint8_t*) p : nullptr;
#if defined(_WIN32)
        if (aligned) raw = (uint8_t*) _aligned_malloc((size_t) stage_blob_ + 2 * 4096, 4096);   // the sectors around the largest blob
#endif
        if (!pinned && !aligned) raw = new (std::nothrow) uint8_t[(size_t) stage_blob_];
        if (raw == nullptr) return false;
        stage_buf_.emplace_back(raw, StageBufFree{pinned, aligned});
        stage_skip_.push_back(0);
        stage_alias_.push_back(nullptr);
        stage_land_i_.push_back(SIZE_MAX);
        stage_land_at_.push_back(0);
        stage_in_place_.push_back(0);
        stage_idx_[raw] = stage_buf_.size() - 1;
        stage_ev_.push_back(nullptr);
        stage_ev_live_.push_back(0);
        if (pinned && !stage_pin_said_) {
            stage_pin_said_ = true;
            std::fprintf(stderr, "FileExpertSource: the stage buffers are pinned (cudaHostAlloc)\n");
        } else if (!pinned && want_pin && !stage_pin_failed_said_) {
            stage_pin_failed_said_ = true;
            std::fprintf(stderr, "FileExpertSource: cudaHostAlloc failed for a stage buffer (%s) - pageable it is\n",
                         cudaGetErrorString(pin_err));
        }
        stage_key_.push_back(-1);
        stage_epoch_.push_back(0);
        stage_used_.push_back(0);
        stage_busy_.push_back(0);
        stage_pf_.push_back(0);
        if (stage_buf_.size() == 512 && !stage_grew_) {
            stage_grew_ = true;
            std::fprintf(stderr, "FileExpertSource: %zu blobs assembled from the GGUF are in use at once (%.2f GiB)\n",
                         stage_buf_.size(), (double) stage_buf_.size() * (double) stage_blob_ / 1073741824.0);
        }
    } else {
        stage_of_.erase(stage_key_[v]);
        if (stage_pf_[v]) {   // read ahead, never asked for
            stage_pf_[v] = 0;
            io_pf_unused_.fetch_add(1, std::memory_order_relaxed);
            if (g_atr != nullptr && stage_key_[v] >= 0) g_atr->emit(atrace::kEvictUnused, stage_key_[v] / n_expert_, stage_key_[v] % n_expert_);
        }
        // #1237: a page-locked buffer is read by the DMA after the copy call returned: it is refilled only once the
        // last copy queued out of it (note_async_read) has finished.  Rare: the pool is sized so that a buffer asked
        // for has long been consumed; a wait here means the stream is more than a pool behind.
        if (v < stage_ev_live_.size() && stage_ev_live_[v]) {
            stage_ev_live_[v] = 0;
            if (stage_ev_[v] != nullptr) {
                if (cudaEventQuery((cudaEvent_t) stage_ev_[v]) == cudaErrorNotReady) {
                    stage_fence_waits_.fetch_add(1, std::memory_order_relaxed);
                    (void) cudaEventSynchronize((cudaEvent_t) stage_ev_[v]);
                }
                (void) cudaGetLastError();
            }
        }
    }
    stage_key_[v] = key;
    stage_epoch_[v] = epoch_;
    stage_used_[v] = seq;
    stage_busy_[v] = 1;
    stage_of_[key] = v;
    stage_skip_[v] = 0;
    stage_alias_[v] = nullptr;
    stage_land_i_[v] = SIZE_MAX;
    stage_in_place_[v] = 0;
    if (stage_buf_[v].get_deleter().aligned && role_ptr_.empty() && !direct_.empty()) {
        const int64_t l = key / n_expert_;
        const uint64_t off = expert_file_offset(l, key % n_expert_);
        stage_skip_[v] = (uint32_t) (off % 4096);
        stage_in_place_[v] = 1;
    }
    fill = true;
    return false;
}

// 149 SLENDER_IO_PF_GATE: whether this thread reads for the decode (the dispatch's thread, and the fetch threads it starts)
namespace { thread_local bool tl_decode = false; }
FileExpertSource::DecodeScope::DecodeScope() : prev(tl_decode) { tl_decode = true; }
FileExpertSource::DecodeScope::~DecodeScope() { tl_decode = prev; }
bool FileExpertSource::in_decode() { return tl_decode; }

// once a decode window: the share of the window's demand bytes the page cache held, an EWMA, and the gate's state
void FileExpertSource::gate_tick() {
    if (!gate_on_) return;
    const uint64_t c = gate_c_.load(std::memory_order_relaxed), u = gate_u_.load(std::memory_order_relaxed);
    const uint64_t dc = c - gate_prev_c_, du = u - gate_prev_u_;
    gate_prev_c_ = c;
    gate_prev_u_ = u;
    if (dc + du < (64ull << 20)) {   // too few bytes read this window to judge; the state stays
        if (!gate_open_.load(std::memory_order_relaxed)) ++gate_closed_w_;
        return;
    }
    const double h = (double) dc / (double) (dc + du);
    gate_ewma_ = gate_ewma_ < 0.0 ? h : 0.8 * gate_ewma_ + 0.2 * h;   // reported only
    if (!gate_open_.load(std::memory_order_relaxed)) ++gate_closed_w_;
}

namespace {
// The room the page cache has for the experts: in a memory-limited cgroup (v2; the tightest limit of the group and its
// ancestors) the limit less what is not page cache (the group's memory.current - its "file" pages); otherwise
// MemAvailable (free + reclaimable cache).  0 when unknown.
uint64_t gate_cache_room() {
#if defined(__linux__)
    auto read_u64 = [](const std::string& path, uint64_t& v) {
        std::ifstream f(path);
        std::string s;
        if (!(f >> s) || s == "max") return false;
        v = std::strtoull(s.c_str(), nullptr, 10);
        return v > 0;
    };
    std::string rel;
    {
        std::ifstream g("/proc/self/cgroup");
        std::string line;
        while (std::getline(g, line))
            if (line.rfind("0::", 0) == 0) { rel = line.substr(3); break; }
    }
    uint64_t best = 0;
    if (!rel.empty()) {
        const std::string base = "/sys/fs/cgroup";
        for (std::string at = rel;; ) {
            const std::string dir = base + (at == "/" ? std::string() : at);
            uint64_t mx = 0, cur = 0, file = 0;
            if (read_u64(dir + "/memory.max", mx) && read_u64(dir + "/memory.current", cur)) {
                std::ifstream st(dir + "/memory.stat");
                std::string k;
                uint64_t v = 0;
                while (st >> k >> v)
                    if (k == "file") { file = v; break; }
                const uint64_t used = cur > file ? cur - file : 0;
                const uint64_t room = mx > used ? mx - used : 0;
                if (best == 0 || room < best) best = room;
            }
            if (at.empty() || at == "/") break;
            const size_t cut = at.find_last_of('/');
            at = cut == 0 || cut == std::string::npos ? std::string("/") : at.substr(0, cut);
        }
    }
    if (best > 0) return best;
    std::ifstream info("/proc/meminfo");
    std::stringstream text;
    text << info.rdbuf();
    return detail::meminfo_bytes(text.str(), "MemAvailable");
#else
    return 0;
#endif
}
}

double FileExpertSource::cache_room_ratio() const {
    const uint64_t total = expert_bytes(), room = gate_cache_room();
    return total == 0 || room == 0 ? 0.0 : (double) room / (double) total;
}

void FileExpertSource::gate_capacity() {
    if (!gate_on_ || (gate_win_++ % 16) != 0) return;
    const uint64_t total = expert_bytes(), room = gate_cache_room();
    if (total == 0 || room == 0) return;   // unknown: the state stays
    gate_ratio_ = (double) room / (double) total;
    // and the read-ahead must pay: the share of its bytes a layer then used, over these 16 windows (64 MB at least read
    // ahead to judge).  Below SLENDER_IO_PF_GATE_USEFUL (0.10) it closes (a RAM tier holds what it would read: an 18 GiB
    // RAM tier, 0% used, -9..-15% decode); closed for that reason, it opens again for a probe every 256 windows.
    const uint64_t pf = io_pf_bytes_.load(std::memory_order_relaxed), used = io_pf_used_bytes_.load(std::memory_order_relaxed);
    const uint64_t dpf = pf - gate_prev_pf_, dused = used - gate_prev_used_;
    gate_prev_pf_ = pf;
    gate_prev_used_ = used;
    if (dpf >= (64ull << 20)) gate_useful_ = (double) dused / (double) dpf;
    const bool open = gate_open_.load(std::memory_order_relaxed);
    const bool room_ok = open ? gate_ratio_ >= gate_lo_ : gate_ratio_ > gate_hi_;
    bool want = room_ok;
    // too little to read ahead (< 128 MB in 16 windows: the RAM and VRAM tiers hold what is predicted) costs the look-ahead's
    // second layer and the I/O threads for nothing (an 18 GiB RAM tier: 2.5 GB read ahead in a run, -9..-16% decode)
    if (room_ok && open && gate_win_ > 16 && (dpf < (128ull << 20) || gate_useful_ < gate_min_useful_)) {
        want = false;
        gate_useless_ = true;
        gate_useless_since_ = gate_win_;
    } else if (room_ok && !open && gate_useless_) {
        want = gate_win_ - gate_useless_since_ >= 256;   // the probe
        if (want) gate_useless_ = false;
    }
    if (!room_ok) gate_useless_ = false;
    if (want != open) { gate_open_.store(want, std::memory_order_relaxed); ++gate_flips_; }
}

// Fills buffer `v` (reserved by claim_stage) outside the lock, then publishes it.
bool FileExpertSource::fill_stage(size_t v, int64_t layer, int64_t expert, uint8_t* dst) {
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = copy_from_files(layer, expert, dst);
    publish_stage(v, layer, ok, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    return ok;
}

void FileExpertSource::publish_stage(size_t v, int64_t layer, bool ok, double us) {
    file_us_.fetch_add((uint64_t) us, std::memory_order_relaxed);
    if (ok) {
        file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
        file_blob_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
    }
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        stage_busy_[v] = 0;
        if (!ok) {
            stage_of_.erase(stage_key_[v]);
            stage_key_[v] = -1;
        }
    }
    stage_cv_.notify_all();
}

void FileExpertSource::note_async_read(const uint8_t* blob, void* stream) {
    if (blob == nullptr) return;
    std::lock_guard<std::mutex> lk(stage_mu_);
    const auto it = stage_idx_.find(blob);
    if (it == stage_idx_.end()) return;                 // not a stage buffer: the mapping or the resident arena
    const size_t v = it->second;
    if (!stage_buf_[v].get_deleter().pinned) return;    // pageable: the driver copied it before the call returned
    if (stage_ev_[v] == nullptr) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            (void) cudaStreamSynchronize((cudaStream_t) stream);   // no event: wait for the copy itself
            return;
        }
        stage_ev_[v] = ev;
    }
    if (cudaEventRecord((cudaEvent_t) stage_ev_[v], (cudaStream_t) stream) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaStreamSynchronize((cudaStream_t) stream);
        return;
    }
    stage_ev_live_[v] = 1;
}

void FileExpertSource::stage_free_events() {
    for (void*& e : stage_ev_)
        if (e != nullptr) { (void) cudaEventDestroy((cudaEvent_t) e); e = nullptr; }
    stage_ev_.clear();
    stage_ev_live_.clear();
    stage_idx_.clear();
}

const uint8_t* FileExpertSource::staged_blob(int64_t layer, int64_t expert) {
    const int64_t key = layer * n_expert_ + expert;
    size_t v = 0;
    bool fill = false;
    uint8_t* dst = nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    auto crit = [&] {
        if (!io_pf_) return;
        io_crit_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                              std::memory_order_relaxed);
        io_crit_n_.fetch_add(1, std::memory_order_relaxed);
    };
    {
        std::unique_lock<std::mutex> lk(stage_mu_);
        const bool have = claim_stage(key, v, fill);
        if (!have && !fill) return nullptr;
        dst = stage_ptr(v);
        if (have) {
            // another thread (a prefetch, the adaptive tier) is filling it: wait for that
            stage_cv_.wait(lk, [&] { return !stage_busy_[v] || stage_key_[v] != key; });
            if (stage_key_[v] != key) return nullptr;   // its fill failed
            lk.unlock();
            crit();
            return dst;
        }
    }
    const bool ok = fill_stage(v, layer, expert, dst);
    crit();
    return ok ? dst : nullptr;
}

void FileExpertSource::prefetch(int64_t layer, const int64_t* experts, int64_t n) {
    if (!staged() || n <= 0 || layer < 0 || layer >= n_layers_) return;
    if (io_fill_ && io_pf_ && direct_.empty()) {   // hand the layer's uncached blobs to the workers and go on: the kernels
        for (int64_t i = 0; i < n; ++i) {          // that reach one before it lands wait on its pages, the rest compute
            const int64_t e = experts[i];
            if (e < 0 || e >= n_expert_) continue;
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
            if (pf_mark_ && pf_mark_[index].exchange(0, std::memory_order_relaxed)) {   // 149-prefetch: read ahead, now asked for
                io_pf_used_.fetch_add(1, std::memory_order_relaxed);
                io_pf_used_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
            }
            if (complement_ready_ && resident_blob(index) != nullptr) continue;
            if (!override_.empty() && override_[index] != nullptr) continue;
            uint64_t total = 0;
            if (cached_bytes(layer, e, total, false) >= total) continue;
            io_pf_demand_.fetch_add(1, std::memory_order_relaxed);
            io_enqueue(layer, e);
        }
        return;
    }
    std::vector<Fill> todo;
    const auto t0 = std::chrono::steady_clock::now();
    claim_todo(layer, experts, n, todo, nullptr);
    fill_many(todo);
    if (io_pf_ && !todo.empty()) {
        io_crit_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                              std::memory_order_relaxed);
        io_crit_n_.fetch_add(1, std::memory_order_relaxed);
    }
}

void FileExpertSource::claim_todo(int64_t layer, const int64_t* experts, int64_t n, std::vector<Fill>& todo, uint8_t* pending,
                                  bool zc) {
    // 149-cold mode 3: the GGUF in place, mapped and buffered: an expert the page cache holds whole is computed from
    // the mapping (its three tensors' rows), not assembled into a stage buffer first.  Decided here, before the lock.
    zc_keys_.clear();
    std::vector<char> zc_ok;
    if (zc && !role_ptr_.empty() && !unmapped_ && direct_.empty() && slender::kernels::cpu::expert_layout().native &&
        slender::kernels::cpu::expert_layout().fmt[(size_t) layer].tail_off == 0) {
        zc_ok.assign((size_t) n, 0);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t e = experts[i];
            if (e < 0 || e >= n_expert_) continue;
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
            if (complement_ready_ && resident_blob(index) != nullptr) continue;   // in the RAM copy: no residency query
            if (!override_.empty() && override_[index] != nullptr) continue;
            uint64_t total = 0;
            const uint64_t c = cached_bytes(layer, e, total, true);
            zc_ok[(size_t) i] = total > 0 && c >= total ? 1 : 0;   // no residency query (not Linux): never
        }
    }
    // experts.bin with io prefetch: a blob whose pages are cached is handed out as the mapping (io_blob); only the
    // uncached ones are read here, together, on the fetch threads
    const bool only_uncached = io_pf_ && role_ptr_.empty() && direct_.empty();
    std::vector<char> cold;
    if (only_uncached) {
        cold.assign((size_t) n, 0);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t e = experts[i];
            if (e < 0 || e >= n_expert_) continue;
            uint64_t total = 0;
            cold[(size_t) i] = cached_bytes(layer, e, total, false) < total ? 1 : 0;
        }
    }
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t e = experts[i];
            if (e < 0 || e >= n_expert_) continue;
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
            if (complement_ready_ && resident_blob(index) != nullptr)
                continue;                                     // in the RAM copy
            if (!override_.empty() && override_[index] != nullptr) continue;
            if (only_uncached && !cold[(size_t) i] && stage_of_.find(layer * n_expert_ + e) == stage_of_.end()) continue;
            if (!zc_ok.empty() && zc_ok[(size_t) i] && stage_of_.find(layer * n_expert_ + e) == stage_of_.end()) {
                zc_keys_.push_back(layer * n_expert_ + e);   // read from the mapping by the kernels themselves
                continue;
            }
            size_t v = 0;
            bool fill = false;
            if (g_atr != nullptr) {   // measurement only: what this layer finds for a file miss, before claim_stage marks it used
                const auto atr_it = stage_of_.find(layer * n_expert_ + e);
                const bool found = atr_it != stage_of_.end();
                const uint16_t st = !found ? atrace::kClaimNone : stage_busy_[atr_it->second] ? atrace::kClaimBusy : atrace::kClaimPublished;
                g_atr->emit(atrace::kClaim, layer, e, g_atr->window(), 0, (uint16_t) (st | (found && stage_pf_[atr_it->second] ? atrace::kClaimReadAhead : 0)));
            }
            if (!claim_stage(layer * n_expert_ + e, v, fill) && fill) {
                todo.push_back(stage_fill(v, layer, e));
                if (pending != nullptr) pending[i] = 1;
                if (warm_stamp_) {
                    const uint32_t s = warm_stamp_[index].load(std::memory_order_relaxed);
                    if (s != 0 && (uint64_t) s + 3 >= epoch_ + 1) warm_hits_.fetch_add(1, std::memory_order_relaxed);
                }
            } else if (pending != nullptr && fill == false) {
                // being filled by another thread (a read ahead, the adaptive tier): not ready yet either
                const auto it = stage_of_.find(layer * n_expert_ + e);
                if (it != stage_of_.end() && stage_busy_[it->second]) pending[i] = 1;
            }
        }
    }
}

namespace {
bool cold_kept_readers() {
    static const bool on = [] { const char* v = std::getenv("SLENDER_COLD_KEPT_READERS"); return v != nullptr && v[0] == '1'; }();
    return on;
}
}  // namespace

// 149-cold SLENDER_COLD_OVERLAP=1: the claimed blobs are read on background threads (the decode thread computes the
// ready experts meanwhile); the same reads as fill_many, on as many threads, each blob published as it lands.
int64_t FileExpertSource::prefetch_begin(int64_t layer, const int64_t* experts, int64_t n, uint8_t* pending) {
    for (int64_t i = 0; i < n; ++i) pending[i] = 0;
    if (!staged() || n <= 0 || layer < 0 || layer >= n_layers_) return 0;
    if (io_fill_ && io_pf_ && direct_.empty()) {   // the page-fill mode: nothing is staged here, the kernels wait on pages
        prefetch(layer, experts, n);
        return 0;
    }
    prefetch_end();
    through_purge();
    async_todo_.clear();
    async_fill_us_ = 0;
    static const int mode_env = [] {   // as the dispatch reads it (0.2.0: unset = 4 for the GGUF read in place on Linux)
        const char* v = std::getenv("SLENDER_COLD_OVERLAP");
        return v == nullptr || v[0] == '\0' ? -1 : std::atoi(v);
    }();
    const int mode = mode_env >= 0 ? mode_env : (linux_file_defaults() ? 4 : 0);
    claim_todo(layer, experts, n, async_todo_, pending, mode >= 3);
    if (mode == 4) {   // zero-copy only: the blobs that must be read are read here, as `prefetch` reads them
        through_on_ = false;   // fill_many never calls through_land: never retarget RAM complement places in mode 4
        const auto t0 = std::chrono::steady_clock::now();
        fill_many(async_todo_);
        if (io_pf_ && !async_todo_.empty()) {
            io_crit_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                                  std::memory_order_relaxed);
            io_crit_n_.fetch_add(1, std::memory_order_relaxed);
        }
        async_todo_.clear();
        for (int64_t i = 0; i < n; ++i) pending[i] = 0;   // one another thread still fills: `blob` waits for it
        return 0;
    }
    if (through_on_) through_retarget(layer);
    int64_t np = 0;
    for (int64_t i = 0; i < n; ++i) np += pending[i] ? 1 : 0;
    if (async_todo_.empty()) return np;
    async_t0_ = std::chrono::steady_clock::now();
    async_next_.store(0, std::memory_order_relaxed);
    async_end_ns_.store(0, std::memory_order_relaxed);
    const bool direct = !direct_.empty();
    const bool dec = tl_decode;
    // SLENDER_DIRECT_BATCH=N (opt-in, 1-64, default 16): how many blobs a reader reads and publishes together.
    static const size_t direct_batch = [] {
        const char* v = std::getenv("SLENDER_DIRECT_BATCH");
        const int b = v != nullptr ? std::atoi(v) : 16;
        return (size_t) (b >= 1 && b <= 64 ? b : 16);
    }();
    auto work = [this, direct, dec] {
        tl_decode = dec;
        const std::vector<Fill>& todo = async_todo_;
        if (direct) {
            for (size_t at; (at = async_next_.fetch_add(direct_batch)) < todo.size();) {
                const size_t k = std::min<size_t>(direct_batch, todo.size() - at);
                const uint64_t atr_b = atr_read_begin(todo.data() + at, k, atrace::kOriginDecode, complement_host_, complement_bytes_, layer_blob_bytes_);
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = read_direct(todo.data() + at, k);
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                for (size_t i = at; i < at + k; ++i) {
                    const Fill& f = todo[i];
                    if (ok) {
                        through_land(f.v);
                        publish_stage(f.v, f.layer, true, us / (double) k);
                    } else if (fill_stage(f.v, f.layer, f.e, f.dst)) {
                        through_land(f.v);
                    }
                    atr_read_done(f, atr_b, atrace::kOriginDecode, ok);
                }
                atr_read_clear();
            }
        } else {
            for (size_t i; (i = async_next_.fetch_add(1)) < todo.size();)
                (void) fill_stage(todo[i].v, todo[i].layer, todo[i].e, todo[i].dst);
        }
        const int64_t ns = (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now() - async_t0_).count();
        int64_t cur = async_end_ns_.load(std::memory_order_relaxed);
        while (ns > cur && !async_end_ns_.compare_exchange_weak(cur, ns, std::memory_order_relaxed)) {}
    };
    const size_t nt = direct ? std::min<size_t>(4, (async_todo_.size() + direct_batch - 1) / direct_batch)
                             : std::min<size_t>(async_todo_.size(), (size_t) std::max(1, fetch_threads_));
    if (cold_kept_readers() && nt <= 4) kept_readers_.run((int) nt, work);
    else for (size_t t = 0; t < nt; ++t) async_th_.emplace_back(work);
    return np;
}

void FileExpertSource::through_context(const int32_t* ids, int64_t n, const float* usage, int64_t n_tok) {
    through_on_ = false;
    if (!through_padded_ || usage == nullptr || n_tok > 16) return;   // decode windows only: a prompt's chunks would churn the tier
    through_routed_.assign((size_t) n_expert_, 0);
    for (int64_t i = 0; i < n; ++i)
        if (ids[i] >= 0 && ids[i] < n_expert_) through_routed_[(size_t) ids[i]] = 1;
    through_usage_ = usage;
    through_on_ = true;
}

void FileExpertSource::through_retarget(int64_t layer) {
    through_on_ = false;
    if (async_todo_.empty() || !complement_ready_ || complement_host_ == nullptr || direct_.empty() || !role_ptr_.empty() ||
        exchange_storage_.active() || fs_swap_.load(std::memory_order_acquire) != nullptr) return;
    // a round's incoming expert had a count of at least 2 when it was chosen, and the counts decay once a round (generate.cpp, a_pick):
    // under 2 x --adapt-decay an expert can't be one a round in flight is reading or filling.  generate.cpp sets the floor.
    const float victim_below = through_floor_;
    if (victim_below <= 0.0f) return;
    const size_t lo = (size_t) layer * (size_t) n_expert_;
    const uint64_t blob = layer_blob_bytes_[(size_t) layer];
    static thread_local std::vector<std::pair<float, int32_t>> cand;
    cand.clear();
    for (int32_t e = 0; e < (int32_t) n_expert_; ++e) {
        const size_t i = lo + (size_t) e;
        if (complement_offsets_[i] == kNoComplement || through_routed_[(size_t) e]) continue;
        if (!override_.empty() && override_[i] != nullptr) continue;
        if (through_usage_[e] < victim_below) cand.emplace_back(through_usage_[e], e);
    }
    const size_t want = std::min(cand.size(), async_todo_.size());
    // DEC-KV-TAIL: an empty lent place of this layer takes a read before any resident is evicted
    std::vector<uint64_t>* freel = (size_t) layer < lend_free_.size() ? &lend_free_[(size_t) layer] : nullptr;
    if (want == 0 && (freel == nullptr || freel->empty())) return;
    std::partial_sort(cand.begin(), cand.begin() + (std::ptrdiff_t) want, cand.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    size_t c = 0;
    std::lock_guard<std::mutex> lk(stage_mu_);
    for (Fill& f : async_todo_) {
        const bool free_place = freel != nullptr && !freel->empty();
        if (c >= want && !free_place) break;
        const size_t i_in = lo + (size_t) f.e;
        if (complement_offsets_[i_in] != kNoComplement || (!override_.empty() && override_[i_in] != nullptr)) continue;
        const uint64_t r = (layer_offsets_[(size_t) layer] + (uint64_t) f.e * blob) % 4096;
        uint64_t base;
        if (free_place) {
            base = freel->back();
            if (!place_fits(base + r, blob)) continue;
            freel->pop_back();
        } else {
            const size_t i_out = lo + (size_t) cand[c++].second;
            base = complement_offsets_[i_out] / 4096 * 4096;
            if (!place_fits(base + r, blob)) continue;
            if (const auto it = stage_of_.find((int64_t) i_out); it != stage_of_.end() && stage_alias_[it->second] != nullptr) {
                stage_alias_[it->second] = nullptr;   // an older alias of this place
                stage_key_[it->second] = -1;
                stage_of_.erase(it);
            }
            complement_offsets_[i_out] = kNoComplement;
            note_alias_dirty(i_out);
        }
        f.dst = place_host(base + r);
        f.in_place = true;
        stage_alias_[f.v] = f.dst;
        stage_land_i_[f.v] = i_in;
        stage_land_at_[f.v] = base + r;
        through_live_.push_back({f.v, (int64_t) i_in});
        ++through_admits_;
    }
    if (through_admits_ - through_said_ >= 32768) {
        through_said_ = through_admits_;
        std::fprintf(stderr, "slender ram through: %llu reads landed straight in the RAM tier\n", (unsigned long long) through_admits_);
    }
}

void FileExpertSource::through_land(size_t v) {
    const size_t i = stage_land_i_[v];
    if (i == SIZE_MAX) return;
    complement_offsets_[i] = stage_land_at_[v];
    note_alias_dirty(i);
    stage_land_i_[v] = SIZE_MAX;
}

void FileExpertSource::through_purge() {
    if (through_live_.empty()) return;
    {
        // the blob now lives in the tier: a stage entry must not outlast this layer, as a later exchange or read could reuse the place
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (const ThroughLive& x : through_live_) {
            if (stage_key_[x.v] != x.key || stage_alias_[x.v] == nullptr) continue;
            stage_of_.erase(x.key);
            stage_key_[x.v] = -1;
            stage_alias_[x.v] = nullptr;
        }
        through_live_.clear();
    }
    static const uint64_t every = [] { const char* v = std::getenv("SLENDER_RAM_THROUGH_VERIFY"); return v != nullptr ? (uint64_t) std::atoll(v) : (uint64_t) 0; }();
    if (every > 0 && through_admits_ - through_checked_at_ >= every && staged_.empty()) {
        through_checked_at_ = through_admits_;
        through_verify();
    }
}

void FileExpertSource::through_verify() {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> file;
    uint64_t checked = 0, differ = 0, lent = 0, lent_differ = 0;
    for (int64_t l = 0; l < n_layers_; ++l) {
        const uint64_t blob = layer_blob_bytes_[(size_t) l];
        file.resize((size_t) blob);
        for (int64_t e = 0; e < n_expert_; ++e) {
            const uint64_t at = complement_offsets_[(size_t) l * (size_t) n_expert_ + (size_t) e];
            if (at == kNoComplement) continue;
            const Fill f{0, l, e, file.data(), false};
            if (!read_direct(&f, 1)) { std::fprintf(stderr, "slender ram through verify: read of layer %lld expert %lld failed\n", (long long) l, (long long) e); continue; }
            ++checked;
            if (at >= kLendBase) ++lent;
            if (std::memcmp(place_host(at), file.data(), (size_t) blob) != 0) {
                if (differ < 8) std::fprintf(stderr, "slender ram through verify: layer %lld expert %lld differs from the file\n", (long long) l, (long long) e);
                ++differ;
                if (at >= kLendBase) ++lent_differ;
            }
        }
    }
    std::fprintf(stderr, "slender ram through verify: %llu admits so far, %llu blobs checked, %llu differ, %.1f s\n", (unsigned long long) through_admits_,
                 (unsigned long long) checked, (unsigned long long) differ, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    if (!lend_arrays_.empty())
        std::fprintf(stderr, "slender kv lend verify: %llu of them in lent K/V places, %llu of those differ\n", (unsigned long long) lent,
                     (unsigned long long) lent_differ);
}

FileExpertSource::KeptReaders::~KeptReaders() {
    {
        std::lock_guard<std::mutex> lk(m);
        stop = true;
        gen.fetch_add(1, std::memory_order_release);
    }
    cv.notify_all();
    for (std::thread& t : th) t.join();
}

void FileExpertSource::KeptReaders::run(int n, std::function<void()> f) {
    bool wake_all;
    {
        std::lock_guard<std::mutex> lk(m);
        if (th.empty()) {
            th.reserve(4);
            for (int i = 0; i < 4; ++i) th.emplace_back([this, i] { loop(i); });
        }
        work = std::move(f);
        want = n;
        left.store(n, std::memory_order_release);
        gen.fetch_add(1, std::memory_order_release);
        wake_all = n > 1 || sleeping0;
    }
    if (wake_all) cv.notify_all();
}

void FileExpertSource::KeptReaders::wait() {
    while (busy()) {
#if defined(_WIN32)
        YieldProcessor();
#else
        std::this_thread::yield();
#endif
    }
}

void FileExpertSource::KeptReaders::loop(int idx) {
    slender::platform::name_this_thread("slender-cold", idx);
    static const int base_cpu = [] { const char* v = std::getenv("SLENDER_COLD_READER_CPU"); return v != nullptr ? std::atoi(v) : -1; }();
    if (base_cpu >= 0) (void) slender::kernels::cpu::pin_current_thread(base_cpu + idx);
    // SLENDER_COLD_READER_CPUS=a,b,c,d: the readers' logical processors one by one, instead of base + idx
    static const std::vector<int> cpu_list = [] {
        std::vector<int> l;
        if (const char* v = std::getenv("SLENDER_COLD_READER_CPUS"))
            for (const char* p = v; *p != 0;) {
                l.push_back(std::atoi(p));
                while (*p != 0 && *p != ',') ++p;
                if (*p == ',') ++p;
            }
        return l;
    }();
    if (idx < (int) cpu_list.size()) (void) slender::kernels::cpu::pin_current_thread(cpu_list[(size_t) idx]);
    uint64_t seen = 0;
    for (;;) {
        // the first reader waits actively between the layers of a window, about 2 ms, then sleeps as the others do
        if (idx == 0) {
            const auto t0 = std::chrono::steady_clock::now();
            uint32_t spins = 0;
            while (gen.load(std::memory_order_acquire) == seen) {
#if defined(_WIN32)
                YieldProcessor();
#else
                std::this_thread::yield();
#endif
                if ((++spins & 1023u) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(2)) break;
            }
        }
        std::function<void()> f;
        {
            std::unique_lock<std::mutex> lk(m);
            if (idx == 0) sleeping0 = true;
            cv.wait(lk, [&] { return stop || gen.load(std::memory_order_relaxed) != seen; });
            if (idx == 0) sleeping0 = false;
            if (stop) return;
            seen = gen.load(std::memory_order_relaxed);
            if (idx < want) f = work;
        }
        if (f) {
            f();
            left.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
}

int64_t FileExpertSource::wait_landed(int64_t layer, const int64_t* experts, int64_t n, uint8_t* state) {
    int64_t got = 0;
    auto landed = [&] {
        bool left = false;
        for (int64_t i = 0; i < n; ++i) {
            if (state[i] != 1) continue;
            const auto it = stage_of_.find(layer * n_expert_ + experts[i]);
            // published (or failed: then `blob` reads it again on this thread, as before)
            if (it == stage_of_.end() || !stage_busy_[it->second]) { state[i] = 2; ++got; }
            else left = true;
        }
        return got > 0 || !left;
    };
    if (cold_kept_readers())   // a read takes a few hundred microseconds: look again rather than go through a thread wake-up
        for (int spin = 0; spin < 2000; ++spin) {
            {
                const std::lock_guard<std::mutex> lk(stage_mu_);
                if (landed()) return got;
            }
#if defined(_WIN32)
            for (int p = 0; p < 16; ++p) YieldProcessor();
#else
            std::this_thread::yield();
#endif
        }
    std::unique_lock<std::mutex> lk(stage_mu_);
    stage_cv_.wait(lk, landed);
    return got;
}

bool FileExpertSource::zc_roles(int64_t layer, int64_t expert, const uint8_t** p) {
    const int64_t key = layer * n_expert_ + expert;
    if (std::find(zc_keys_.begin(), zc_keys_.end(), key) == zc_keys_.end()) return false;
    for (int r = 0; r < 3; ++r) {
        const size_t i = (size_t) (3 * layer + r);
        p[r] = role_ptr_[i] + (size_t) ((uint64_t) expert * role_bytes_[i]);
    }
    file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
    if (complement_ready_) file_reads_.fetch_add(1, std::memory_order_relaxed);
    reads_.fetch_add(1, std::memory_order_relaxed);
    if (io_stats_) io_cached_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
    if (gate_on_ && tl_decode) gate_c_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
    return true;
}

void FileExpertSource::prefetch_end() {
    if (async_th_.empty() && !kept_readers_.busy() && async_todo_.empty()) return;
    for (std::thread& t : async_th_) t.join();
    async_th_.clear();
    kept_readers_.wait();
    async_fill_us_ = (double) async_end_ns_.load(std::memory_order_relaxed) / 1e3;
    if (io_pf_ && !async_todo_.empty()) {   // the reads' wall time, as the synchronous fill counts it
        io_crit_us_.fetch_add((uint64_t) async_fill_us_, std::memory_order_relaxed);
        io_crit_n_.fetch_add(1, std::memory_order_relaxed);
    }
    async_todo_.clear();
}

void FileExpertSource::prefetch_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) {
    if (direct_.empty() || pairs == nullptr || n <= 0) return;   // unbuffered only: the mapped fill stays as it was
    std::vector<Fill> todo;
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (int64_t i = 0; i < std::min<int64_t>(n, 64); ++i) {
            const int64_t l = pairs[i].first, e = pairs[i].second;
            if (l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) continue;
            size_t v = 0;
            bool fill = false;
            if (!claim_stage(l * n_expert_ + e, v, fill) && fill) todo.push_back(stage_fill(v, l, e));
        }
    }
    fill_many(todo);
}

bool FileExpertSource::advise_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) const {
    if (base_ == nullptr || unmapped_ || !direct_.empty() || !slender::platform::read_ahead_enabled()) return false;
    for (int64_t i = 0; pairs != nullptr && i < n; ++i) {
        const int64_t l = pairs[i].first, e = pairs[i].second;
        if (l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) continue;
        if (role_ptr_.empty()) {   // experts.bin: the blob is one contiguous range
            if (const uint8_t* b = mapped_blob(l, e)) slender::platform::advise_willneed(b, layer_blob_bytes_[(size_t) l]);
            continue;
        }
        for (int r = 0; r < 3; ++r) {
            const size_t k = (size_t) (3 * l + r);
            slender::platform::advise_willneed(role_ptr_[k] + (size_t) ((uint64_t) e * role_bytes_[k]), role_bytes_[k]);
        }
    }
    return true;
}

void FileExpertSource::fill_many(const std::vector<Fill>& todo) {
    if (todo.empty()) return;
    if (!direct_.empty()) {
        // #286: overlapped batches - every role window of 16 blobs in flight at once; a big batch (the profile
        // fill) on up to 4 threads, a decode layer's few misses on this one
        std::atomic<size_t> next{0};
        auto work = [&] {
            for (size_t at; (at = next.fetch_add(16)) < todo.size();) {
                const size_t k = std::min<size_t>(16, todo.size() - at);
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = read_direct(todo.data() + at, k);
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                for (size_t i = at; i < at + k; ++i) {
                    const Fill& f = todo[i];
                    // a failed batch: each blob again on its own (copy_from_files falls back to the mapping)
                    if (ok) publish_stage(f.v, f.layer, true, us / (double) k);
                    else (void) fill_stage(f.v, f.layer, f.e, f.dst);
                }
            }
        };
        const size_t nt = std::min<size_t>(4, (todo.size() + 15) / 16);
        std::vector<std::thread> th;
        for (size_t t = 1; t < nt; ++t) th.emplace_back(work);
        work();
        for (auto& t : th) t.join();
        return;
    }
#if defined(_WIN32)
    // One PrefetchVirtualMemory call for every slice about to be copied: the memory manager reads them in large
    // requests, all queued at once, where the copies' page faults would read a few clusters each.  The copies below
    // then find the pages resident (or in flight).  SLENDER_FETCH_PVM=0 is the A/B arm.
    {
        using Pvm = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
        static const Pvm pvm = [] {
            const char* v = std::getenv("SLENDER_FETCH_PVM");
            if (v != nullptr && std::atoi(v) == 0) return (Pvm) nullptr;
            return (Pvm) (void*) GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory");
        }();
        if (pvm != nullptr) {
            std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
            ranges.reserve(todo.size() * 3);
            for (const Fill& f : todo)
                for (int r = 0; r < 3; ++r) {
                    const size_t i = (size_t) (3 * f.layer + r);
                    ranges.push_back({(PVOID) (role_ptr_[i] + (size_t) ((uint64_t) f.e * role_bytes_[i])),
                                      (SIZE_T) role_bytes_[i]});
                }
            (void) pvm(GetCurrentProcess(), (ULONG_PTR) ranges.size(), ranges.data(), 0);
        }
    }
#endif
    // the page faults of a mapped read are one outstanding request each: several threads keep the SSD's queue full
    std::atomic<size_t> next{0};
    const bool dec = tl_decode;
    auto work = [&] {
        tl_decode = dec;
        for (size_t i; (i = next.fetch_add(1)) < todo.size();)
            (void) fill_stage(todo[i].v, todo[i].layer, todo[i].e, todo[i].dst);
    };
    const size_t nt = std::min<size_t>(todo.size(), (size_t) fetch_threads_);
    std::vector<std::thread> th;
    for (size_t t = 1; t < nt; ++t) th.emplace_back(work);
    work();
    for (auto& t : th) t.join();
}

uint64_t FileExpertSource::expert_bytes() const {
    uint64_t total = 0;
    for (uint64_t b : layer_blob_bytes_) total += b * (uint64_t) n_expert_;
    return total;
}

bool FileExpertSource::open_direct(std::string& why) {
#if defined(_WIN32)
    for (const std::string& path : paths_) {
        const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        std::vector<wchar_t> w((size_t) (wide > 0 ? wide : 1), L'\0');
        if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, w.data(), wide);
        HANDLE h = CreateFileW(w.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            why += "; cannot open " + path + " unbuffered (error " + std::to_string((unsigned long long) GetLastError()) +
                   "), read through the file cache";
            for (void* d : direct_) CloseHandle((HANDLE) d);
            direct_.clear();
            return false;
        }
        direct_.push_back(h);
    }
    // SLENDER_EXPERTS_MIRROR=<path>: the same experts.bin on a second drive.  A blob's read is mostly transfer time and a
    // layer rarely needs two, so each read is split in half, one half from each drive.  Only the size is checked here.
    if (const char* mp = std::getenv("SLENDER_EXPERTS_MIRROR");
        mp != nullptr && *mp != 0 && role_ptr_.empty() && direct_.size() == 1 && direct_mirror_ == nullptr) {
        const int wide = MultiByteToWideChar(CP_UTF8, 0, mp, -1, nullptr, 0);
        std::vector<wchar_t> w((size_t) (wide > 0 ? wide : 1), L'\0');
        if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, mp, -1, w.data(), wide);
        HANDLE h = CreateFileW(w.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        LARGE_INTEGER a{}, b{};
        if (h != INVALID_HANDLE_VALUE && GetFileSizeEx((HANDLE) direct_[0], &a) && GetFileSizeEx(h, &b) && a.QuadPart == b.QuadPart) {
            direct_mirror_ = h;
            std::fprintf(stderr, "FileExpertSource: reads split between %s and %s\n", paths_[0].c_str(), mp);
        } else {
            if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
            std::fprintf(stderr, "FileExpertSource: SLENDER_EXPERTS_MIRROR %s cannot be opened or differs in size: one drive only\n", mp);
        }
    }
    if (role_ptr_.empty()) {   // experts.bin: blob() now assembles into the stage buffers, sized for the largest blob
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (uint64_t b : layer_blob_bytes_) stage_blob_ = std::max(stage_blob_, b);
    }
    return true;
#elif defined(__linux__)
    // O_DIRECT: the reads bypass the page cache, as FILE_FLAG_NO_BUFFERING does (4 KiB-aligned windows, read_direct)
    for (const std::string& path : paths_) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd < 0) {
            why += "; cannot open " + path + " with O_DIRECT (" + std::strerror(errno) + "), read through the file cache";
            for (void* d : direct_) close_direct(d);
            direct_.clear();
            return false;
        }
        direct_.push_back((void*) (intptr_t) fd);
    }
    if (role_ptr_.empty()) {   // experts.bin: blob() now assembles into the stage buffers, sized for the largest blob
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (uint64_t b : layer_blob_bytes_) stage_blob_ = std::max(stage_blob_, b);
    }
    return true;
#else
    (void) why;
    return false;
#endif
}

bool FileExpertSource::open_prompt_direct(std::string& why) {
#if defined(__linux__)
    if (base_ == nullptr || paths_.empty()) { why = "no expert files open"; return false; }
    if (!direct_.empty()) { why = "the file tier reads unbuffered already"; return false; }
    if (!pdirect_.empty()) return true;
    for (const std::string& path : paths_) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd < 0) {
            why = "cannot open " + path + " with O_DIRECT (" + std::strerror(errno) + ")";
            for (void* d : pdirect_) close_direct(d);
            pdirect_.clear();
            return false;
        }
        pdirect_.push_back((void*) (intptr_t) fd);
    }
    return true;
#else
    why = "Linux only (NTFS serves unbuffered reads of a mapped file one at a time)";
    return false;
#endif
}

bool FileExpertSource::set_unbuffered(uint64_t ram_bytes, std::string& why) {
#if defined(_WIN32) || defined(__linux__)
    if (base_ == nullptr || paths_.empty() || !direct_.empty()) {
        why = !direct_.empty() ? "already unbuffered" : "no expert files open";
        return !direct_.empty();
    }
    // #577: the file tier reads the experts outside the RAM copy, not every byte of the shards (dense weights, the
    // PLE table), and the copy holds at most every expert - the budget asked for can be more than that
    const uint64_t experts = expert_bytes();
    const uint64_t arena = std::min(ram_bytes, experts);
    if (!file_tier_unbuffered(paths_, arena, experts - arena, why)) return false;
    return open_direct(why);
#else
    (void) ram_bytes;
    why = "through the file cache (no unbuffered reads on this platform)";
    return false;
#endif
}

bool FileExpertSource::recheck_unbuffered(std::string& why) {
#if defined(_WIN32) || defined(__linux__)
    if (const char* env = std::getenv("SLENDER_UNBUFFERED_LOAD"); env != nullptr && env[0] != '\0') {
        why = std::string("SLENDER_UNBUFFERED_LOAD=") + env;
        return !direct_.empty();
    }
    if (base_ == nullptr || paths_.empty()) {
        why = "no expert files open";
        return false;
    }
    // #577: the RAM copy is built (and already out of the available RAM), so what the file cache would have to keep
    // is exactly the experts outside it - the GPU cache's (refilled after a prompt borrowed their slots) and the
    // ones neither holds
    const uint64_t experts = expert_bytes();
    const uint64_t read = experts > complement_bytes_ ? experts - complement_bytes_ : 0;
    std::string w;
    const bool ub = file_tier_unbuffered(paths_, 0, read, w);
    char head[96];
    std::snprintf(head, sizeof head, "re-checked with the RAM copy built (%.2f GiB): ",
                  (double) complement_bytes_ / 1073741824.0);
    why = head + w;
    if (ub == !direct_.empty()) return ub;
    if (ub) return open_direct(why);
    // through the file cache after all: the mapped reads take over (staged() stays true for the GGUF in place)
    direct_ahead_stop();
    for (void* d : direct_) close_direct(d);
    direct_.clear();
    return false;
#else
    why = "through the file cache (no unbuffered reads on this platform)";
    return false;
#endif
}

bool FileExpertSource::drop_mapping(std::string& why) {
#if defined(_WIN32)
    if (direct_.empty()) { why = "the reads are not unbuffered"; return false; }
    if (!role_ptr_.empty() || !maps_.empty()) {
        // the GGUF in place: nothing in the engine reads the shards through these views any more (the token embedding is
        // copied into pinned host memory at load, the dense weights and the head into VRAM, the PLE table has its own
        // reader), so every shard goes: with one mapped, NTFS runs the unbuffered reads of that file one at a time
        if (unmapped_) { why = "already closed"; return true; }
        for (Map& m : maps_) {
            if (m.closed) continue;
            if (m.base != nullptr && !UnmapViewOfFile((LPCVOID) m.base)) { why = "UnmapViewOfFile failed"; return false; }
            m.closed = true;   // m.base stays: the read offsets are taken from it
            if (m.mapping != nullptr) CloseHandle((HANDLE) m.mapping);
            m.mapping = nullptr;
            if (m.file != nullptr) CloseHandle((HANDLE) m.file);
            m.file = nullptr;
        }
        unmapped_ = true;
        char note[160];
        std::snprintf(note, sizeof note, "%zu GGUF shard%s unmapped; every expert outside RAM and VRAM is read unbuffered",
                      maps_.size(), maps_.size() == 1 ? "" : "s");
        why = note;
        return true;
    }
    if (base_ == nullptr || unmapped_) { why = base_ == nullptr ? "not open" : "already closed"; return unmapped_; }
    if (!UnmapViewOfFile((LPCVOID) base_)) { why = "UnmapViewOfFile failed"; return false; }
    unmapped_ = true;
    if (mapping_ != nullptr) CloseHandle((HANDLE) mapping_);
    mapping_ = nullptr;
    // the cached handle too: only the unbuffered handles (direct_) read the file from here on
    if (file_ != nullptr) CloseHandle((HANDLE) file_);
    file_ = nullptr;
    why = "every expert outside RAM and VRAM is read unbuffered";
    return true;
#else
    // Linux's page cache has no such lock: only the tests close the GGUF views (SLENDER_TEST_UNMAP_GGUF=1), to run the
    // unmapped path the Windows file tier takes
    const char* t = std::getenv("SLENDER_TEST_UNMAP_GGUF");
    if (t == nullptr || t[0] == '\0' || std::atoi(t) == 0 || role_ptr_.empty()) { why = "not Windows"; return false; }
    if (direct_.empty()) { why = "the reads are not unbuffered"; return false; }
    if (unmapped_) { why = "already closed"; return true; }
    for (Map& m : maps_) {
        if (m.closed) continue;
        if (m.base != nullptr && munmap((void*) m.base, (size_t) m.bytes) != 0) { why = "munmap failed"; return false; }
        m.closed = true;
        if (m.fd >= 0) ::close(m.fd);
        m.fd = -1;
    }
    unmapped_ = true;
    why = std::to_string(maps_.size()) + " GGUF shard(s) unmapped (SLENDER_TEST_UNMAP_GGUF); every expert outside RAM and VRAM is read unbuffered";
    return true;
#endif
}

bool FileExpertSource::begin_startup_unbuffered(std::string& why) {
#if defined(_WIN32)
    if (const char* v = std::getenv("SLENDER_STARTUP_UNBUFFERED"); v != nullptr && v[0] != '\0' && std::atoi(v) == 0) {
        why = "SLENDER_STARTUP_UNBUFFERED=0";
        return false;
    }
    const bool gguf_shards = (!role_ptr_.empty() && !maps_.empty() && maps_.size() == paths_.size());
    const bool single_bin = (role_ptr_.empty() && maps_.empty() && paths_.size() == 1);
    if (base_ == nullptr || unmapped_ || startup_ub_ || (!gguf_shards && !single_bin) || layer_blob_bytes_.empty()) {
        why = "unsupported file layout";
        return false;
    }
    if (!direct_.empty()) { why = "the file tier reads unbuffered already"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> ref;
    if (gguf_shards) {
        if (role_ptr_.size() < 3 || role_bytes_.size() < 3) { why = "incomplete GGUF role table"; return false; }
        const size_t total_b = (size_t) (role_bytes_[0] + role_bytes_[1] + role_bytes_[2]);
        ref.resize(total_b);
        size_t at = 0;
        for (int r = 0; r < 3; ++r) {
            if (role_ptr_[r] == nullptr) { why = "missing GGUF role pointer"; return false; }
            std::memcpy(ref.data() + at, role_ptr_[r], (size_t) role_bytes_[r]);
            at += (size_t) role_bytes_[r];
        }
        // Unmap all GGUF shard views & close buffered handles so NTFS runs unbuffered reads at full queue depth
        // and purges cached pages instead of filling the standby list before pin_cache_complement() sizes RAM.
        for (Map& m : maps_) {
            if (m.closed) continue;
            if (m.base != nullptr) UnmapViewOfFile((LPCVOID) m.base);
            m.closed = true;   // m.base stays for (role_ptr_[i] - m.base) file offset arithmetic
            if (m.mapping != nullptr) CloseHandle((HANDLE) m.mapping);
            m.mapping = nullptr;
            if (m.file != nullptr) CloseHandle((HANDLE) m.file);
            m.file = nullptr;
        }
        unmapped_ = true;
    } else {
        const uint8_t* m = mapped_blob(0, 0);   // the first blob as the mapping reads it, for the check below
        if (m == nullptr) { why = "the first blob is not mapped"; return false; }
        ref.assign(m, m + (size_t) layer_blob_bytes_[0]);
        // NTFS runs the unbuffered reads of a file one at a time while it is mapped or open buffered (drop_mapping), so
        // the view, the section and the handle all go.  The first unbuffered open with no buffered handle left purges the
        // file's cached pages: 1.2-2.5 s after a mapped start had left IQ2_XS's 33 GiB experts.bin on the standby list,
        // 3 ms after an unbuffered start.  A buffered handle held open instead keeps the cache and serializes the reads
        UnmapViewOfFile((LPCVOID) base_);
        unmapped_ = true;
        if (mapping_ != nullptr) CloseHandle((HANDLE) mapping_);
        mapping_ = nullptr;
        if (file_ != nullptr) CloseHandle((HANDLE) file_);
        file_ = nullptr;
    }
    std::string fail;
    if (open_direct(fail)) {
        // the first blob both ways: a drive that does not read it unbuffered keeps the mapped copy
        std::vector<uint8_t> probe(ref.size());
        const Fill f{0, 0, 0, probe.data()};
        if (read_direct(&f, 1) && std::memcmp(probe.data(), ref.data(), ref.size()) == 0) {
            startup_ub_ = true;
            startup_blob_bytes_ = file_blob_bytes_.load();
            startup_us_ = file_us_.load();
            char note[128];
            std::snprintf(note, sizeof note,
                          gguf_shards ? "%zu GGUF shard view%s closed until the RAM copy is built; %.0f ms"
                                      : "the view closed until the RAM copy is built; %.0f ms",
                          gguf_shards ? maps_.size() : (size_t) 0,
                          gguf_shards ? (maps_.size() == 1 ? "" : "s") : "",
                          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            if (!gguf_shards) {
                std::snprintf(note, sizeof note, "the view closed until the RAM copy is built; %.0f ms",
                              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            why = note;
            return true;
        }
        fail = "an unbuffered read of the first blob failed or differed from the mapping";
        for (void* d : direct_) close_direct(d);
        direct_.clear();
        if (role_ptr_.empty()) {
            std::lock_guard<std::mutex> lk(stage_mu_);
            stage_blob_ = 0;
        }
    }
    std::string again;
    why = map_view(again) ? fail : fail + "; " + again;
    return false;
#else
    why = "Windows only";
    return false;
#endif
}

bool FileExpertSource::end_startup_unbuffered(std::string& why) {
    if (!startup_ub_) return true;
    startup_ub_ = false;
    // the view first: closing the unbuffered handles beside a buffered one purges nothing
    if (!map_view(why)) {
        why += ": the file tier reads it unbuffered";
        return false;   // as after drop_mapping: every read goes through read_direct
    }
    direct_ahead_stop();
    for (void* d : direct_) close_direct(d);
    direct_.clear();
    {   // the mapped tier hands out the mapping: the startup's stage buffers go (GGUF mode keeps stage_blob_)
        std::lock_guard<std::mutex> lk(stage_mu_);
        stage_buf_.clear();
        stage_skip_.clear();
        stage_alias_.clear();
        stage_land_i_.clear();
        stage_land_at_.clear();
        through_live_.clear();
        stage_in_place_.clear();
        stage_key_.clear();
        stage_epoch_.clear();
        stage_used_.clear();
        stage_busy_.clear();
        stage_pf_.clear();
        stage_of_.clear();
        if (role_ptr_.empty()) stage_blob_ = 0;
    }
    file_blob_bytes_.store(startup_blob_bytes_);
    file_us_.store(startup_us_);
    return true;
}

bool FileExpertSource::map_view(std::string& why) {
#if defined(_WIN32)
    if (!maps_.empty()) {
        struct Opened { HANDLE f = INVALID_HANDLE_VALUE; HANDLE m = nullptr; const uint8_t* base = nullptr; };
        std::vector<Opened> next(maps_.size());
        auto cleanup = [&]() {
            for (const Opened& o : next) {
                if (o.base != nullptr) UnmapViewOfFile((LPCVOID) o.base);
                if (o.m != nullptr) CloseHandle(o.m);
                if (o.f != INVALID_HANDLE_VALUE) CloseHandle(o.f);
            }
        };
        for (size_t fi = 0; fi < maps_.size(); ++fi) {
            const std::string& path = paths_[fi];
            const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
            std::vector<wchar_t> wpath((size_t) (wide > 0 ? wide : 1), L'\0');
            if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wide);
            HANDLE f = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                   FILE_ATTRIBUTE_NORMAL, nullptr);
            LARGE_INTEGER sz{};
            const bool same = f != INVALID_HANDLE_VALUE && GetFileSizeEx(f, &sz) && (uint64_t) sz.QuadPart == maps_[fi].bytes;
            HANDLE mh = same ? CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
            void* view = mh != nullptr ? MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0) : nullptr;
            if (view == nullptr) {
                why = f != INVALID_HANDLE_VALUE && !same
                          ? (path + " changed size since it was opened")
                          : (path + " could not be mapped again (error " + std::to_string((unsigned long long) GetLastError()) + ")");
                if (mh != nullptr) CloseHandle(mh);
                if (f != INVALID_HANDLE_VALUE) CloseHandle(f);
                cleanup();
                return false;
            }
            next[fi] = Opened{f, mh, (const uint8_t*) view};
        }
        for (size_t fi = 0; fi < maps_.size(); ++fi) {
            const uint8_t* old_base = maps_[fi].base;
            const uint8_t* new_base = next[fi].base;
            maps_[fi].file = next[fi].f;
            maps_[fi].mapping = next[fi].m;
            maps_[fi].base = new_base;
            maps_[fi].closed = false;
            for (size_t i = 0; i < role_ptr_.size(); ++i) {
                if (role_file_[i] == (int) fi && role_ptr_[i] != nullptr) {
                    const size_t off = (size_t) (role_ptr_[i] - old_base);
                    role_ptr_[i] = new_base + off;
                }
            }
        }
        base_ = maps_.front().base;
        unmapped_ = false;
        return true;
    }
    // open's mapping of experts.bin, again
    const std::string& path = paths_.front();
    const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::vector<wchar_t> wpath((size_t) (wide > 0 ? wide : 1), L'\0');
    if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wide);
    HANDLE f = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                           nullptr);
    LARGE_INTEGER sz{};
    const bool same = f != INVALID_HANDLE_VALUE && GetFileSizeEx(f, &sz) && (uint64_t) sz.QuadPart == mapped_bytes_;
    HANDLE m = same ? CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
    void* view = m != nullptr ? MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0) : nullptr;
    if (view == nullptr) {
        why = f != INVALID_HANDLE_VALUE && !same
                  ? std::string("experts.bin changed size since it was opened")
                  : "experts.bin could not be mapped again (error " + std::to_string((unsigned long long) GetLastError()) + ")";
        if (m != nullptr) CloseHandle(m);
        if (f != INVALID_HANDLE_VALUE) CloseHandle(f);
        return false;
    }
    file_ = f;
    mapping_ = m;
    base_ = (const uint8_t*) view;
    unmapped_ = false;
    return true;
#else
    why = "Windows only";
    return false;
#endif
}

bool FileExpertSource::read_direct(const Fill* fills, size_t n) const {
#if defined(_WIN32)
    // NTFS runs the unbuffered reads of a file one at a time while the file is mapped or cached anywhere (the engine
    // maps the GGUF shards for the token embedding and the PLE table): measured on a PCIe 5 drive, 512 KiB reads at
    // queue depth 48 make 10.4 GB/s on a file nobody maps and 3.4 GB/s on a mapped one, 8 MiB reads 8.6 GB/s.  So
    // windows less than kGap apart (the same role of nearby experts) are merged into requests of up to kMerge bytes.
    AtrBatchScope atr_scope(n, tl_decode);
    constexpr uint64_t kSector = 4096, kGap = 1ull << 20, kMerge = 32ull << 20;
    struct Window {
        int file;
        uint64_t a0, size, skip, n, at;
        uint8_t* dst;
        size_t req;
        uint64_t in_req;
        bool in_place;
        bool exact_in_place;
    };
    struct Req {
        HANDLE h;
        uint64_t a0, size, pos;
        uint8_t* out;             // out: the stage/target buffer it reads straight into (else scratch at pos)
        bool mergeable_in_place;  // exact 4 KiB-aligned unpadded direct read: safe to coalesce contiguous windows
    };
    struct Io { HANDLE h; uint64_t a0, size; uint8_t* to; size_t req; };   // what the drives are asked for: a request, or its two halves
    // this thread's aligned buffer and events, kept for its next batch
    struct Scratch {
        uint8_t* buf = nullptr;
        size_t cap = 0;
        std::vector<HANDLE> ev;
        std::vector<OVERLAPPED> ov;
        std::vector<Window> win;
        std::vector<size_t> order;
        std::vector<Req> req;
        std::vector<Io> io;
        std::vector<DWORD> got;
        ~Scratch() {
            if (buf != nullptr) VirtualFree(buf, 0, MEM_RELEASE);
            for (HANDLE e : ev) CloseHandle(e);
        }
    };
    thread_local Scratch sc;
    sc.win.clear();
    for (size_t k = 0; k < n; ++k) {
        const Fill& f = fills[k];
        if (f.dst == nullptr || f.layer < 0 || f.e < 0 || f.layer >= n_layers_ || f.e >= n_expert_) return false;
        if (role_ptr_.empty()) {   // experts.bin: the blob is one contiguous range
            const uint64_t per = expert_blob_bytes(f.layer, f.e);
            const uint64_t off = expert_file_offset(f.layer, f.e);
            const uint64_t a0 = off / kSector * kSector, a1 = (off + per + kSector - 1) / kSector * kSector;
            const bool allow_in_place = f.in_place || n == 1;
            const bool exact_in_place = allow_in_place &&
                (off % kSector == 0) && (((uintptr_t) f.dst) % kSector == 0) && (per % kSector == 0);
            const bool in_place =
                exact_in_place || (f.in_place && ((uintptr_t) f.dst - (uintptr_t) (off - a0)) % kSector == 0);
            const int file_idx = (!layer_file_.empty() && (size_t) f.layer < layer_file_.size())
                                     ? layer_file_[(size_t) f.layer]
                                     : 0;
            sc.win.push_back({file_idx, a0, a1 - a0, off - a0, per, 0, f.dst, 0, 0, in_place, exact_in_place});
            continue;
        }
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * f.layer + r);
            const uint64_t per = role_bytes_[i];
            const Map& m = maps_[(size_t) role_file_[i]];
            const uint64_t off = (uint64_t) (role_ptr_[i] - m.base) + (uint64_t) f.e * per;
            const uint64_t a0 = off / kSector * kSector, a1 = (off + per + kSector - 1) / kSector * kSector;
            const bool exact_in_place = (f.in_place || n == 1) &&
                (off % kSector == 0) && (((uintptr_t) (f.dst + at)) % kSector == 0) && (per % kSector == 0);
            sc.win.push_back({role_file_[i], a0, a1 - a0, off - a0, per, at, f.dst, 0, 0, exact_in_place, exact_in_place});
            at += per;
        }
    }
    sc.order.resize(sc.win.size());
    for (size_t w = 0; w < sc.win.size(); ++w) sc.order[w] = w;
    std::sort(sc.order.begin(), sc.order.end(), [&](size_t a, size_t b) {
        return sc.win[a].file != sc.win[b].file ? sc.win[a].file < sc.win[b].file : sc.win[a].a0 < sc.win[b].a0;
    });
    sc.req.clear();
    uint64_t total = 0;
    int last_file = -1;
    for (size_t w : sc.order) {
        Window& x = sc.win[w];
        if (x.in_place) {   // read straight into its target buffer: zero bounce memory, zero memcpy
            uint8_t* x_out = x.dst + x.at - x.skip;
            if (x.exact_in_place && !sc.req.empty() && x.file == last_file && sc.req.back().mergeable_in_place) {
                Req& q = sc.req.back();
                if (x.a0 == q.a0 + q.size && x_out == q.out + q.size && q.size + x.size <= kMerge) {
                    x.req = sc.req.size() - 1;
                    x.in_req = q.size;
                    q.size += x.size;
                    continue;
                }
            }
            sc.req.push_back({(HANDLE) direct_[(size_t) x.file], x.a0, x.size, 0, x_out, x.exact_in_place});
            last_file = x.file;
            x.req = sc.req.size() - 1;
            x.in_req = 0;
            continue;
        }
        if (!sc.req.empty() && x.file == last_file && sc.req.back().out == nullptr) {
            Req& q = sc.req.back();
            const uint64_t end = q.a0 + q.size, xend = x.a0 + x.size;
            if (x.a0 <= end + kGap && std::max(end, xend) - q.a0 <= kMerge) {
                if (xend > end) {
                    total += xend - end;
                    q.size = xend - q.a0;
                }
                x.req = sc.req.size() - 1;
                x.in_req = x.a0 - q.a0;
                continue;
            }
        }
        sc.req.push_back({(HANDLE) direct_[(size_t) x.file], x.a0, x.size, total, nullptr, false});
        total += x.size;
        last_file = x.file;
        x.req = sc.req.size() - 1;
        x.in_req = 0;
    }
    if (total > sc.cap) {
        if (sc.buf != nullptr) VirtualFree(sc.buf, 0, MEM_RELEASE);
        sc.cap = (size_t) ((total + (1u << 20) - 1) >> 20 << 20);
        sc.buf = (uint8_t*) VirtualAlloc(nullptr, sc.cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (sc.buf == nullptr) { sc.cap = 0; return false; }
    }
    sc.io.clear();
    for (size_t q = 0; q < sc.req.size(); ++q) {
        const Req& r = sc.req[q];
        uint8_t* to = r.out != nullptr ? r.out : sc.buf + r.pos;
        constexpr uint64_t kSplitMin = 256ull << 10;
        // SLENDER_EXPERTS_MIRROR_SHARE (default 0.5): the mirror's part of each read.  Two unequal drives finish together
        // when it matches the mirror's share of their combined speed (a 7.1 + 3.5 GB/s pair: 0.33); at 0.5 the slower one paces both.
        static const double mirror_share = [] {
            const char* e = std::getenv("SLENDER_EXPERTS_MIRROR_SHARE");
            return e != nullptr ? std::clamp(std::atof(e), 0.05, 0.95) : 0.5;
        }();
        if (direct_mirror_ != nullptr && r.size >= kSplitMin) {
            const uint64_t half = (uint64_t) ((double) r.size * (1.0 - mirror_share)) / kSector * kSector;
            sc.io.push_back({r.h, r.a0, half, to, q});
            sc.io.push_back({(HANDLE) direct_mirror_, r.a0 + half, r.size - half, to + half, q});
        } else {
            sc.io.push_back({r.h, r.a0, r.size, to, q});
        }
    }
    while (sc.ev.size() < sc.io.size()) {
        HANDLE e = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (e == nullptr) return false;
        sc.ev.push_back(e);
    }
    sc.ov.assign(sc.io.size(), OVERLAPPED{});
    // SLENDER_READ_TRACE=1 (measurement only): watches each request finish, so it spins on this reader while it does
    static const bool read_trace = [] { const char* v = std::getenv("SLENDER_READ_TRACE"); return v != nullptr && v[0] == '1'; }();
    const auto trace_t0 = read_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    // every request in flight before the first wait: the drive sees the whole batch as one queue
    size_t issued = 0;
    bool ok = true;
    for (size_t q = 0; q < sc.io.size(); ++q) {
        const Io& r = sc.io[q];
        OVERLAPPED& o = sc.ov[q];
        o.Offset = (DWORD) r.a0;
        o.OffsetHigh = (DWORD) (r.a0 >> 32);
        o.hEvent = sc.ev[q];
        if (!ReadFile(r.h, r.to, (DWORD) r.size, nullptr, &o) && GetLastError() != ERROR_IO_PENDING) {
            ok = false;
            break;
        }
        ++issued;
    }
    if (g_atr != nullptr) {   // measurement only: what the drives were asked for, sector rounding and merged gaps included
        uint64_t bytes = 0;
        for (size_t q = 0; q < issued; ++q) bytes += sc.io[q].size;
        g_atr->emit(atrace::kBatchIssued, (int64_t) sc.req.size(), (int64_t) issued, atr_scope.batch, (uint32_t) (bytes >> 10));
    }
    if (read_trace && ok && issued > 0) {
        // when each request ends, each blob could have been used, and the batch published it
        static std::atomic<uint64_t> tr_batches{0}, tr_blobs{0}, tr_issue_ns{0}, tr_first_ns{0}, tr_last_ns{0}, tr_gap_ns{0}, tr_gap_n{0};
        static std::atomic<uint64_t> tr_size[6]{};
        const double issue_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - trace_t0).count();
        std::vector<double> req_done(sc.req.size(), 0.0);
        std::vector<uint8_t> io_done(issued, 0);
        double first = -1.0, last = 0.0;
        for (size_t left = issued; left > 0;) {
            for (size_t q = 0; q < issued; ++q) {
                if (io_done[q] || !HasOverlappedIoCompleted(&sc.ov[q])) continue;
                const double t = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - trace_t0).count();
                io_done[q] = 1;
                --left;
                if (first < 0.0) first = t;
                last = std::max(last, t);
                req_done[sc.io[q].req] = std::max(req_done[sc.io[q].req], t);
            }
            YieldProcessor();
        }
        uint64_t gap = 0;
        for (const Window& x : sc.win) gap += (uint64_t) (last - req_done[x.req]);
        tr_gap_ns.fetch_add(gap, std::memory_order_relaxed);
        tr_gap_n.fetch_add(sc.win.size(), std::memory_order_relaxed);
        tr_issue_ns.fetch_add((uint64_t) issue_ns, std::memory_order_relaxed);
        tr_first_ns.fetch_add((uint64_t) first, std::memory_order_relaxed);
        tr_last_ns.fetch_add((uint64_t) last, std::memory_order_relaxed);
        tr_blobs.fetch_add(n, std::memory_order_relaxed);
        tr_size[n <= 1 ? 0 : n == 2 ? 1 : n == 3 ? 2 : n == 4 ? 3 : n <= 8 ? 4 : 5].fetch_add(1, std::memory_order_relaxed);
        const uint64_t b = tr_batches.fetch_add(1, std::memory_order_relaxed) + 1;
        if (b % 2048 == 0)
            std::fprintf(stderr, "slender read trace: %llu batches, %llu blobs; blobs per batch 1:%llu 2:%llu 3:%llu 4:%llu 5-8:%llu 9+:%llu; per batch issue %.0f us, first done %.0f us, last done %.0f us; "
                                 "a finished blob waits %.0f us for its batch\n",
                         (unsigned long long) b, (unsigned long long) tr_blobs.load(), (unsigned long long) tr_size[0].load(), (unsigned long long) tr_size[1].load(),
                         (unsigned long long) tr_size[2].load(), (unsigned long long) tr_size[3].load(), (unsigned long long) tr_size[4].load(), (unsigned long long) tr_size[5].load(),
                         (double) tr_issue_ns.load() / 1e3 / (double) b, (double) tr_first_ns.load() / 1e3 / (double) b, (double) tr_last_ns.load() / 1e3 / (double) b,
                         (double) tr_gap_ns.load() / 1e3 / (double) std::max<uint64_t>(tr_gap_n.load(), 1));
    }
    if (atr_scope.sampled && !read_trace && ok && issued == sc.io.size() && issued > 0 && issued <= MAXIMUM_WAIT_OBJECTS) {
        // measurement only: when each I/O finished, not when the wait below reaches it.  The events are manual-reset, so they stay
        // signalled and that wait and GetOverlappedResult run as ever.  This changes no read and no result, only how this thread sleeps.
        HANDLE atr_h[MAXIMUM_WAIT_OBJECTS];
        uint8_t atr_ix[MAXIMUM_WAIT_OBJECTS];
        uint64_t atr_done[MAXIMUM_WAIT_OBJECTS] = {};
        DWORD atr_left = (DWORD) issued;
        for (size_t q = 0; q < issued; ++q) {
            atr_h[q] = sc.ev[q];
            atr_ix[q] = (uint8_t) q;
        }
        while (atr_left > 0) {
            const DWORD r = WaitForMultipleObjects(atr_left, atr_h, FALSE, INFINITE);
            if (r >= WAIT_OBJECT_0 + atr_left) break;   // a failed wait: the loop below still waits properly
            atr_done[atr_ix[r - WAIT_OBJECT_0]] = g_atr->now_ns();
            atr_h[r - WAIT_OBJECT_0] = atr_h[atr_left - 1];
            atr_ix[r - WAIT_OBJECT_0] = atr_ix[atr_left - 1];
            --atr_left;
        }
        for (size_t q = 0; q < issued; ++q)
            if (atr_done[q] != 0)
                g_atr->emit_at(atr_done[q], atrace::kIoDone, -1, (int64_t) q, atr_scope.batch, (uint32_t) (sc.io[q].size >> 10),
                               sc.io[q].h == (HANDLE) direct_mirror_ ? 1 : 0);
        if (role_ptr_.empty() && sc.win.size() == n)   // experts.bin: one window per fill, in the fills' order
            for (size_t b = 0; b < n; ++b) {
                uint64_t last = 0;
                bool all = true;
                for (size_t q = 0; q < issued; ++q)
                    if (sc.io[q].req == sc.win[b].req) {
                        all = all && atr_done[q] != 0;
                        last = std::max(last, atr_done[q]);
                    }
                if (all && last != 0) g_atr->emit_at(last, atrace::kBlobIoDone, fills[b].layer, fills[b].e, atr_scope.batch);
            }
    }
    std::vector<DWORD>& got = sc.got;
    got.assign(sc.req.size(), 0);
    // SLENDER_DIRECT_POLL=1 (opt-in): watch for the completion rather than sleep on its event, as a read is a few hundred microseconds
    static const bool direct_poll = [] { const char* v = std::getenv("SLENDER_DIRECT_POLL"); return v != nullptr && v[0] == '1'; }();
    for (size_t q = 0; q < issued; ++q) {
        DWORD one = 0;
        if (direct_poll) {
            const auto poll0 = std::chrono::steady_clock::now();
            uint32_t spins = 0;
            while (!HasOverlappedIoCompleted(&sc.ov[q])) {
                YieldProcessor();
                if ((++spins & 4095u) == 0 && std::chrono::steady_clock::now() - poll0 > std::chrono::milliseconds(5)) break;
            }
        }
        if (!GetOverlappedResult(sc.io[q].h, &sc.ov[q], &one, TRUE)) ok = false;
        got[sc.io[q].req] += one;
    }
    if (!ok || issued < sc.io.size()) return false;
    for (const Window& x : sc.win) {
        // a request may run past the end of the file: only the role's own bytes have to arrive
        if ((uint64_t) got[x.req] < x.in_req + x.skip + x.n) return false;
        if (!x.in_place) std::memcpy(x.dst + x.at, sc.buf + sc.req[x.req].pos + x.in_req + x.skip, (size_t) x.n);
    }
    atr_scope.ok = true;
    return true;
#elif defined(__linux__)
    // Linux: O_DIRECT descriptors (open_direct) and the kernel's asynchronous reads - every window of the batch is
    // queued with one io_submit before the first wait, so the drive sees the batch as one queue, as the overlapped
    // ReadFiles above do.  No NTFS here: windows are merged only where they touch (the 4 KiB rounding of adjacent
    // slices, consecutive experts of a role), never across a gap that would be read for nothing.  Each thread has its
    // own context and aligned buffer, kept for its next batch, so concurrent batches never see each other's events.
    constexpr uint64_t kSector = 4096, kMerge = 32ull << 20;
    constexpr long kDepth = 256;   // requests in flight per thread; a larger batch is read in waves of this many
    struct Window {
        int file;
        uint64_t a0, size, skip, n, at;
        uint8_t* dst;
        size_t req;
        uint64_t in_req;
        bool in_place;
        bool exact_in_place;
    };
    struct Req {
        int fd;
        uint64_t a0, size, pos;
        uint8_t* out;             // non-null: zero-copy read directly into target buffer
        bool mergeable_in_place;  // exact 4 KiB-aligned unpadded direct read: safe to coalesce contiguous windows
    };
    struct Scratch {
        uint8_t* buf = nullptr;
        size_t cap = 0;
        aio_context_t ctx = 0;
        std::vector<Window> win;
        std::vector<size_t> order;
        std::vector<Req> req;
        std::vector<int64_t> got;
        std::vector<iocb> cb;
        std::vector<iocb*> cbp;
        std::vector<io_event> ev;
        ~Scratch() {
            std::free(buf);
            if (ctx != 0) (void) syscall(SYS_io_destroy, ctx);
        }
    };
    thread_local Scratch sc;
    if (sc.ctx == 0 && syscall(SYS_io_setup, kDepth, &sc.ctx) != 0) {
        sc.ctx = 0;
        return false;   // no AIO (a seccomp profile, aio-max-nr): the caller falls back to the mapped copy
    }
    sc.win.clear();
    for (size_t k = 0; k < n; ++k) {
        const Fill& f = fills[k];
        if (f.dst == nullptr || f.layer < 0 || f.e < 0 || f.layer >= n_layers_ || f.e >= n_expert_) return false;
        if (role_ptr_.empty()) {   // experts.bin: the blob is one contiguous range
            const uint64_t per = expert_blob_bytes(f.layer, f.e);
            const uint64_t off = expert_file_offset(f.layer, f.e);
            const uint64_t a0 = off / kSector * kSector, a1 = (off + per + kSector - 1) / kSector * kSector;
            const bool allow_in_place = f.in_place || n == 1;
            const bool exact_in_place = allow_in_place &&
                (off % kSector == 0) && (((uintptr_t) f.dst) % kSector == 0) && (per % kSector == 0);
            const bool in_place =
                exact_in_place || (f.in_place && ((uintptr_t) f.dst - (uintptr_t) (off - a0)) % kSector == 0);
            const int file_idx = (!layer_file_.empty() && (size_t) f.layer < layer_file_.size())
                                     ? layer_file_[(size_t) f.layer]
                                     : 0;
            sc.win.push_back({file_idx, a0, a1 - a0, off - a0, per, 0, f.dst, 0, 0, in_place, exact_in_place});
            continue;
        }
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * f.layer + r);
            const uint64_t per = role_bytes_[i];
            const Map& m = maps_[(size_t) role_file_[i]];
            const uint64_t off = (uint64_t) (role_ptr_[i] - m.base) + (uint64_t) f.e * per;
            const uint64_t a0 = off / kSector * kSector, a1 = (off + per + kSector - 1) / kSector * kSector;
            const bool exact_in_place = (f.in_place || n == 1) &&
                (off % kSector == 0) && (((uintptr_t) (f.dst + at)) % kSector == 0) && (per % kSector == 0);
            sc.win.push_back({role_file_[i], a0, a1 - a0, off - a0, per, at, f.dst, 0, 0, exact_in_place, exact_in_place});
            at += per;
        }
    }
    sc.order.resize(sc.win.size());
    for (size_t w = 0; w < sc.win.size(); ++w) sc.order[w] = w;
    std::sort(sc.order.begin(), sc.order.end(), [&](size_t a, size_t b) {
        return sc.win[a].file != sc.win[b].file ? sc.win[a].file < sc.win[b].file : sc.win[a].a0 < sc.win[b].a0;
    });
    sc.req.clear();
    uint64_t total = 0;
    int last_file = -1;
    const auto& dir_fds = direct_.empty() ? pdirect_ : direct_;
    for (size_t w : sc.order) {
        Window& x = sc.win[w];
        if (x.in_place) {
            uint8_t* x_out = x.dst + x.at - x.skip;
            if (x.exact_in_place && !sc.req.empty() && x.file == last_file && sc.req.back().mergeable_in_place) {
                Req& q = sc.req.back();
                if (x.a0 == q.a0 + q.size && x_out == q.out + q.size && q.size + x.size <= kMerge) {
                    x.req = sc.req.size() - 1;
                    x.in_req = q.size;
                    q.size += x.size;
                    continue;
                }
            }
            sc.req.push_back({(int) (intptr_t) dir_fds[(size_t) x.file], x.a0, x.size, 0, x_out, x.exact_in_place});
            last_file = x.file;
            x.req = sc.req.size() - 1;
            x.in_req = 0;
            continue;
        }
        if (!sc.req.empty() && x.file == last_file && sc.req.back().out == nullptr) {
            Req& q = sc.req.back();
            const uint64_t end = q.a0 + q.size, xend = x.a0 + x.size;
            if (x.a0 <= end && std::max(end, xend) - q.a0 <= kMerge) {
                if (xend > end) {
                    total += xend - end;
                    q.size = xend - q.a0;
                }
                x.req = sc.req.size() - 1;
                x.in_req = x.a0 - q.a0;
                continue;
            }
        }
        sc.req.push_back({(int) (intptr_t) dir_fds[(size_t) x.file], x.a0, x.size, total, nullptr, false});
        total += x.size;
        last_file = x.file;
        x.req = sc.req.size() - 1;
        x.in_req = 0;
    }
    if (total > sc.cap) {
        std::free(sc.buf);
        sc.cap = (size_t) ((total + (1u << 20) - 1) >> 20 << 20);
        void* p = nullptr;
        sc.buf = posix_memalign(&p, (size_t) kSector, sc.cap) == 0 ? (uint8_t*) p : nullptr;
        if (sc.buf == nullptr) { sc.cap = 0; return false; }
    }
    sc.got.assign(sc.req.size(), -1);
    sc.cb.resize(std::min<size_t>(sc.req.size(), (size_t) kDepth));
    sc.cbp.resize(sc.cb.size());
    sc.ev.resize(sc.cb.size());
    bool ok = true;
    for (size_t w0 = 0; ok && w0 < sc.req.size(); w0 += (size_t) kDepth) {
        const size_t wn = std::min<size_t>((size_t) kDepth, sc.req.size() - w0);
        for (size_t j = 0; j < wn; ++j) {
            const Req& r = sc.req[w0 + j];
            iocb& c = sc.cb[j];
            std::memset(&c, 0, sizeof c);
            c.aio_lio_opcode = IOCB_CMD_PREAD;
            c.aio_fildes = (uint32_t) r.fd;
            c.aio_buf = (uint64_t) (uintptr_t) (r.out != nullptr ? r.out : sc.buf + r.pos);
            c.aio_nbytes = r.size;
            c.aio_offset = (int64_t) r.a0;
            c.aio_data = (uint64_t) (w0 + j);
            sc.cbp[j] = &c;
        }
        // every request of the wave queued; a refused submit ends the batch once what was queued has completed
        // (the kernel still writes into the buffer until then)
        size_t queued = 0;
        while (queued < wn) {
            const long r = syscall(SYS_io_submit, sc.ctx, (long) (wn - queued), sc.cbp.data() + queued);
            if (r > 0) { queued += (size_t) r; continue; }
            if (r < 0 && errno == EINTR) continue;
            ok = false;
            break;
        }
        for (size_t done = 0; done < queued;) {
            const long r = syscall(SYS_io_getevents, sc.ctx, 1L, (long) (queued - done), sc.ev.data(), nullptr);
            if (r < 0) {
                if (errno == EINTR) continue;
                // the context is in an unknown state: drop it (io_destroy waits for what is still in flight)
                (void) syscall(SYS_io_destroy, sc.ctx);
                sc.ctx = 0;
                return false;
            }
            for (long j = 0; j < r; ++j) {
                const io_event& e = sc.ev[(size_t) j];
                sc.got[(size_t) e.data] = e.res;
                if (e.res < 0) ok = false;
            }
            done += (size_t) r;
        }
    }
    if (!ok) return false;
    for (const Window& x : sc.win) {
        // a request may run past the end of the file: only the role's own bytes have to arrive
        if (sc.got[x.req] < 0 || (uint64_t) sc.got[x.req] < x.in_req + x.skip + x.n) return false;
        if (!x.in_place) std::memcpy(x.dst + x.at, sc.buf + sc.req[x.req].pos + x.in_req + x.skip, (size_t) x.n);
    }
    return true;
#else
    (void) fills; (void) n;
    return false;
#endif
}

void FileExpertSource::set_direct_ahead(int threads) {
    direct_ahead_stop();
#if defined(_WIN32)
    if (threads <= 0 || direct_.empty() || !role_ptr_.empty()) return;
    direct_ahead_ = true;
    for (int t = 0; t < threads; ++t) da_workers_.emplace_back([this] { direct_ahead_run(); });
#else
    (void) threads;
#endif
}

void FileExpertSource::direct_ahead_stop() {
    {
        std::lock_guard<std::mutex> lk(da_mu_);
        da_quit_ = true;
    }
    da_cv_.notify_all();
    for (std::thread& t : da_workers_) t.join();
    da_workers_.clear();
    da_q_.clear();
    da_quit_ = false;
    direct_ahead_ = false;
}

void FileExpertSource::direct_ahead_run() {
    slender::platform::name_this_thread("slender-ra");
    constexpr size_t kBatch = 16;   // as fill_many's overlapped batches
    std::vector<AheadItem> items;
    std::vector<Fill> todo;
    for (;;) {
        items.clear();
        {
            std::unique_lock<std::mutex> lk(da_mu_);
            da_cv_.wait(lk, [&] { return da_quit_ || !da_q_.empty(); });
            if (da_quit_) return;
            while (!da_q_.empty() && items.size() < kBatch) {
                items.push_back(da_q_.front());
                da_q_.pop_front();
            }
        }
        const uint64_t now = io_epoch_.load(std::memory_order_relaxed);
        todo.clear();
        {
            std::lock_guard<std::mutex> lk(stage_mu_);
            for (const AheadItem& it : items) {
                auto atr_drop = [&](atrace::DropReason why) { if (g_atr != nullptr) g_atr->emit(atrace::kAheadDrop, it.layer, it.e, 0, 0, why); };
                if (it.epoch + 1 < now) {   // the layer it was predicted for has passed
                    da_late_.fetch_add(1, std::memory_order_relaxed);
                    atr_drop(atrace::kDropLayerPassed);
                    continue;
                }
                const size_t index = (size_t) it.layer * (size_t) n_expert_ + (size_t) it.e;
                if (complement_ready_ && resident_blob(index) != nullptr) { atr_drop(atrace::kDropRamTier); continue; }   // in the RAM copy
                if (!override_.empty() && override_[index] != nullptr) { atr_drop(atrace::kDropOverride); continue; }
                size_t v = 0;
                bool fill = false;
                const bool have = claim_stage(it.layer * n_expert_ + it.e, v, fill, /*ahead=*/true);
                if (have || !fill) {   // staged or being read
                    atr_drop(have ? atrace::kDropAlreadyStaged : atrace::kDropNoBuffer);
                    continue;
                }
                stage_pf_[v] = 1;
                todo.push_back(stage_fill(v, it.layer, it.e));
            }
        }
        if (todo.empty()) continue;
        const uint64_t atr_b = atr_read_begin(todo.data(), todo.size(), atrace::kOriginAhead, nullptr, 0, layer_blob_bytes_);
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = read_direct(todo.data(), todo.size());
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        da_read_.fetch_add((int64_t) todo.size(), std::memory_order_relaxed);
        for (const Fill& f : todo) {
            if (ok) publish_stage(f.v, f.layer, true, us / (double) todo.size());
            else (void) fill_stage(f.v, f.layer, f.e, f.dst);
            atr_read_done(f, atr_b, atrace::kOriginAhead, ok);
        }
        atr_read_clear();
    }
}

void FileExpertSource::warm_eligible_top4(int64_t layer, const int64_t* experts, const uint8_t* ranks, size_t count) {
    static thread_local std::vector<int64_t> chosen;
    chosen.clear();
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (size_t i = 0; i < count; ++i) {
            const size_t index = (size_t) layer * n_expert_ + (size_t) experts[i];
            if ((complement_ready_ && resident_blob(index) != nullptr) ||
                (!override_.empty() && override_[index] != nullptr) || stage_of_.find((int64_t) index) != stage_of_.end()) continue;
            if (ranks[i] < 4) chosen.push_back(experts[i]);
        }
    }
    if (!chosen.empty()) warm(layer, chosen.data(), (int64_t) chosen.size());
}

void FileExpertSource::warm(int64_t layer, const int64_t* experts, int64_t n) {
    if (g_atr_shadow && !direct_ahead_ && n > 0 && layer >= 0 && layer < n_layers_) {
        // measurement only: which guesses a read-ahead would skip, by direct_ahead_run's own tests.  Nothing is claimed or read
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (int64_t j = 0; j < n; ++j) {
            const int64_t e = experts[j];
            if (e < 0 || e >= n_expert_) continue;
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
            if (complement_ready_ && resident_blob(index) != nullptr) g_atr->emit(atrace::kAheadDrop, layer, e, 0, 0, atrace::kDropRamTier);
            else if (!override_.empty() && override_[index] != nullptr) g_atr->emit(atrace::kAheadDrop, layer, e, 0, 0, atrace::kDropOverride);
            else if (stage_of_.find(layer * n_expert_ + e) != stage_of_.end()) g_atr->emit(atrace::kAheadDrop, layer, e, 0, 0, atrace::kDropAlreadyStaged);
        }
    }
    if (direct_ahead_) {
        if (n <= 0 || layer < 0 || layer >= n_layers_) return;
        constexpr size_t kMaxQueued = 64;
        const uint64_t epoch = io_epoch_.load(std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(da_mu_);
            for (int64_t j = 0; j < n; ++j)
                if (experts[j] >= 0 && experts[j] < n_expert_) da_q_.push_back({layer, experts[j], epoch});
            while (da_q_.size() > kMaxQueued) {   // the oldest guesses are the likeliest to be late
                if (g_atr != nullptr) g_atr->emit(atrace::kAheadDrop, da_q_.front().layer, da_q_.front().e, 0, 0, atrace::kDropQueueFull);
                da_q_.pop_front();
                da_late_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        da_cv_.notify_all();
        return;
    }
    if ((role_ptr_.empty() && !io_pf_) || n <= 0 || layer < 0 || layer >= n_layers_) return;
    uint32_t stamp;
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        stamp = (uint32_t) epoch_ + 1;
    }
#if defined(_WIN32)
    using Pvm = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    static const Pvm pvm = (Pvm) (void*) GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory");
    std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
#endif
    for (int64_t j = 0; j < n; ++j) {
        const int64_t e = experts[j];
        if (e < 0 || e >= n_expert_) continue;
        const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
        if (complement_ready_ && resident_blob(index) != nullptr)
            continue;                                                    // in the RAM copy
        if (warm_stamp_) warm_stamp_[index].store(stamp, std::memory_order_relaxed);
        warm_count_.fetch_add(1, std::memory_order_relaxed);
        if (io_pf_ && direct_.empty() && gate_open()) {   // read it ahead with pread on the I/O threads (instead of an madvise hint)
            if (io_ahead_) io_enqueue(layer, e, true);
            continue;
        }
        if (role_ptr_.empty() || unmapped_) continue;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) e * role_bytes_[i]);
#if defined(_WIN32)
            ranges.push_back({(PVOID) p, (SIZE_T) role_bytes_[i]});
#else
            const uintptr_t pg = 4096, a = (uintptr_t) p & ~(pg - 1);
            (void) madvise((void*) a, (size_t) ((uintptr_t) p + role_bytes_[i] - a), MADV_WILLNEED);
#endif
        }
    }
#if defined(_WIN32)
    if (pvm != nullptr && !ranges.empty()) (void) pvm(GetCurrentProcess(), (ULONG_PTR) ranges.size(), ranges.data(), 0);
#endif
}

static inline int la_pc64(uint64_t x) {   // (portable: no compiler builtin)
    int n = 0;
    for (; x != 0; x &= x - 1) ++n;
    return n;
}

void RouterLookahead::stop() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        quit_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
    routers_.clear();
    routers_.shrink_to_fit();
}

RouterLookahead::~RouterLookahead() {
    stop();
}

void RouterLookahead::set_foresight(ForesightSwap* fs) {
    for (;;) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (fs != nullptr || !busy_) { fs_ = fs; return; }
        }
        // detaching: a prediction in progress finishes first (the swap space is about to go away)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

bool RouterLookahead::start(std::vector<std::vector<uint16_t>> routers, int64_t n_embd, int64_t n_expert, int k,
                            ExpertSource* src, std::string& err, bool allow_cold_source) {
    if (src == nullptr || (!allow_cold_source && !src->warms())) { err = "RouterLookahead: the expert source does not warm"; return false; }
    if (n_embd % 8 != 0) { err = "RouterLookahead: n_embd is not a multiple of 8"; return false; }
    for (const auto& r : routers)
        if (r.size() != (size_t) (n_embd * n_expert)) { err = "RouterLookahead: a router of another shape"; return false; }
    routers_ = std::move(routers);
    n_embd_ = n_embd;
    n_expert_ = n_expert;
    k_ = k < 1 ? 1 : k > (int) n_expert ? (int) n_expert : k;
    src_ = src;
    x_.assign((size_t) (8 * n_embd), 0.f);
    thread_ = std::thread([this] {
        slender::platform::name_this_thread("slender-la");
        slender::aux_cpus::pin_current_thread();
        run();
    });
    return true;
}

void RouterLookahead::submit(int64_t layer, const float* x, int64_t n_tok, const int32_t* host_res) {
    if (layer + 1 >= (int64_t) routers_.size() || n_tok <= 0 || x == nullptr) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (busy_ || pending_) {
            skipped_.fetch_add(1, std::memory_order_relaxed);
            if (g_atr != nullptr) g_atr->emit(atrace::kPredSkip, layer + 1, -1, g_atr->window());
            return;
        }
        n_tok_ = std::min<int64_t>(n_tok, 8);
        std::memcpy(x_.data(), x, (size_t) (n_tok_ * n_embd_) * sizeof(float));
        layer_ = layer + 1;
        host_res_ = host_res;
        sub_gen_ = gen_.load(std::memory_order_relaxed);
        pending_ = true;
    }
    if (g_atr != nullptr) g_atr->emit(atrace::kSubmit, layer + 1, n_tok, g_atr->window());
    cv_.notify_one();
}

void RouterLookahead::enable_stats(int64_t n_layers) {
    words_ = (n_expert_ + 63) / 64;
    pmask_.reset(new std::atomic<uint64_t>[(size_t) (n_layers * 3 * words_)]);
    pstamp_.reset(new std::atomic<uint64_t>[(size_t) n_layers]);
    for (int64_t i = 0; i < n_layers * 3 * words_; ++i) pmask_[(size_t) i].store(0, std::memory_order_relaxed);
    for (int64_t i = 0; i < n_layers; ++i) pstamp_[(size_t) i].store(0, std::memory_order_relaxed);
    pvote_.reset(new std::atomic<int32_t>[(size_t) (n_layers * kVoteN)]);
    for (int64_t i = 0; i < n_layers * kVoteN; ++i) pvote_[(size_t) i].store(0, std::memory_order_relaxed);
    stats_on_ = true;
}

// the dispatch thread: score the prediction made for `layer` against the experts it routes outside the GPU cache
void RouterLookahead::stats_score(int64_t layer, const int32_t* ids, int64_t n, const int32_t* host_res, int pcie_num) {
    if (!stats_on_ || layer < 1 || layer >= (int64_t) routers_.size()) return;
    ++st_layers_;
    if (pstamp_[(size_t) layer].load(std::memory_order_acquire) != gen_.load(std::memory_order_relaxed) + 1) {
        ++st_nopred_;
        return;
    }
    std::vector<uint64_t> act((size_t) words_, 0);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= n_expert_) continue;
        if (host_res != nullptr && host_res[(size_t) (layer * n_expert_ + e)] >= 0) continue;
        act[(size_t) (e >> 6)] |= 1ull << (e & 63);
    }
    uint64_t na = 0;
    for (int64_t w = 0; w < words_; ++w) na += (uint64_t) la_pc64(act[(size_t) w]);
    st_actual_ += na;
    {   // the vote-ranked top M (the experts most tokens predict) against the misses, and against the PCIe share
        static const int vm[3] = {4, 8, 12};
        int32_t vt[kVoteN];
        int nv = 0;
        for (int i = 0; i < kVoteN; ++i) {
            const int32_t v = pvote_[(size_t) (layer * kVoteN + i)].load(std::memory_order_relaxed);
            if (v == 0) break;
            vt[nv++] = v - 1;
        }
        // the misses in routing order (first appearance), the PCIe share = the last (n_miss * pcie_num / 256) of them
        std::vector<int32_t> order_miss;
        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            if (e < 0 || e >= n_expert_) continue;
            if (host_res != nullptr && host_res[(size_t) (layer * n_expert_ + e)] >= 0) continue;
            if (std::find(order_miss.begin(), order_miss.end(), e) == order_miss.end()) order_miss.push_back(e);
        }
        const int m = ((int) order_miss.size() * pcie_num) >> 8;
        st_pch_ += (uint64_t) m;
        for (int s = 0; s < 3; ++s) {
            const int top = std::min(vm[s], nv);
            st_vpred_[s] += (uint64_t) top;
            for (int j = 0; j < top; ++j) {
                if ((act[(size_t) (vt[j] >> 6)] >> (vt[j] & 63)) & 1ull) ++st_vhit_[s];
                const auto it = std::find(order_miss.begin(), order_miss.end(), vt[j]);
                if (it != order_miss.end() && (int) (it - order_miss.begin()) >= (int) order_miss.size() - m) ++st_pcov_[s];
            }
        }
    }
    for (int s = 0; s < 3; ++s) {
        uint64_t hit = 0, np = 0;
        for (int64_t w = 0; w < words_; ++w) {
            const uint64_t pm = pmask_[(size_t) ((layer * 3 + s) * words_ + w)].load(std::memory_order_relaxed);
            hit += (uint64_t) la_pc64(pm & act[(size_t) w]);
            np += (uint64_t) la_pc64(pm);
        }
        st_hit_[s] += hit;
        st_pred_[s] += np;
    }
    if (layer == (int64_t) routers_.size() - 1 && (++st_windows_ % 100) == 0) {
        const uint64_t scored = st_layers_ - st_nopred_;
        std::fprintf(stderr, "slender lookahead stats: %llu windows, %llu layers scored, %llu without a prediction (%.1f%%); "
                     "%.2f actual non-resident experts/layer;",
                     (unsigned long long) st_windows_, (unsigned long long) scored, (unsigned long long) st_nopred_,
                     st_layers_ ? 100.0 * (double) st_nopred_ / (double) st_layers_ : 0.0,
                     scored ? (double) st_actual_ / (double) scored : 0.0);
        std::fprintf(stderr, " predictor thread %.2f ms/window;",
                     (double) busy_us_.load(std::memory_order_relaxed) / 1000.0 / (double) st_windows_);
        static const int add[3] = {0, 4, 10};
        for (int s = 0; s < 3; ++s)
            std::fprintf(stderr, " k=%d: recall %.3f precision %.3f (%.2f predicted/layer);", k_ + add[s],
                         st_actual_ ? (double) st_hit_[s] / (double) st_actual_ : 0.0,
                         st_pred_[s] ? (double) st_hit_[s] / (double) st_pred_[s] : 0.0,
                         scored ? (double) st_pred_[s] / (double) scored : 0.0);
        static const int vm[3] = {4, 8, 12};
        for (int s = 0; s < 3; ++s)
            std::fprintf(stderr, " votes top%d: %.2f/layer, covers %.3f of the misses (precision %.3f), %.3f of the PCIe share (%.2f/layer);",
                         vm[s], scored ? (double) st_vpred_[s] / (double) scored : 0.0,
                         st_actual_ ? (double) st_vhit_[s] / (double) st_actual_ : 0.0,
                         st_vpred_[s] ? (double) st_vhit_[s] / (double) st_vpred_[s] : 0.0,
                         st_pch_ ? (double) st_pcov_[s] / (double) st_pch_ : 0.0,
                         scored ? (double) st_pch_ / (double) scored : 0.0);
        std::fprintf(stderr, "\n");
    }
}

bool RouterLookahead::configure_top4(FileExpertSource& source, const std::string& path, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    char magic[4] = {0, 0, 0, 0};
    int32_t h[5] = {0, 0, 0, 0, 0};
    if (!in.read(magic, 4) || std::memcmp(magic, "CBG1", 4) != 0 || !in.read(reinterpret_cast<char*>(h), sizeof h)) {
        err = "guesser: not a CBG1 file: " + path; return false;
    }
    const int32_t first = h[0], last = h[1], offset = h[2];
    if (offset != 2 || h[3] != n_embd_ || h[4] != n_expert_ || first < 2 || last >= (int32_t) routers_.size() || first > last) {
        err = "guesser: shape or layer range does not match this model"; return false;
    }
    std::vector<std::vector<uint16_t>> g(routers_.size());
    std::vector<std::vector<float>> b(routers_.size());
    for (int32_t n = first; n <= last; ++n) {
        g[(size_t) n].resize((size_t) (n_expert_ * n_embd_));
        b[(size_t) n].resize((size_t) n_expert_);
        if (!in.read(reinterpret_cast<char*>(g[(size_t) n].data()), (std::streamsize) (g[(size_t) n].size() * 2)) ||
            !in.read(reinterpret_cast<char*>(b[(size_t) n].data()), (std::streamsize) (b[(size_t) n].size() * 4))) {
            err = "guesser: file ends early"; return false;
        }
    }
    for (size_t n = 2; n < routers_.size(); ++n)
        if (g[n].empty()) { err = "guesser: no weights for target layer " + std::to_string(n); return false; }
    std::lock_guard<std::mutex> lk(mu_);
    guess_ = std::move(g);
    guess_bias_ = std::move(b);
    top4_source_ = &source;
    return true;
}

void RouterLookahead::run() {
    std::vector<float> logits((size_t) (8 * n_expert_));
    std::vector<int32_t> order((size_t) n_expert_);
    std::vector<int64_t> want;
    std::vector<float> wconf;   // 149-prefetch: per wanted expert, its best rank's confidence (warm_scored)
    std::vector<uint8_t> atr_rank;   // SLENDER_AHEAD_TRACE: per wanted expert, its best rank among the tokens
    for (;;) {
        int64_t layer, nt;
        const int32_t* host_res;
        ForesightSwap* fs;
        FileExpertSource* top4;
        uint64_t sgen;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return quit_ || pending_; });
            if (quit_) return;
            pending_ = false;
            busy_ = true;
            layer = layer_;
            nt = n_tok_;
            host_res = host_res_;
            fs = fs_;
            top4 = top4_source_;
            sgen = sub_gen_;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const int64_t layer0 = layer;
        const int depth = src_ != nullptr && !src_->read_ahead_open() ? 1 : depth_;   // 149: the gate closed
        const int first = top4 != nullptr ? 1 : 0;
        const int last = top4 != nullptr ? 2 : depth;
        for (int dj = first; dj < last && layer0 + dj < (int64_t) routers_.size(); ++dj) {
        layer = layer0 + dj;
        want.clear();
        wconf.clear();
        atr_rank.clear();
        const bool scored = src_->wants_scores();
        const uint16_t* weights = top4 != nullptr ? guess_[(size_t) layer].data() : routers_[(size_t) layer].data();
        // The router dot is AVX2 (kq_avx2.cpp); a CPU without AVX2 (the experimental older-CPU builds) takes the AVX1
        // one (kq_avx1.cpp) or, without AVX, the same sums in plain C++.  From the Slender_Dirigo fork (rwkeyes): an
        // AVX-only Xeon E5-2687W died here (vpmovzxwd) on its first request.  An estimate only (which experts to
        // prefetch); the order of the additions differs between the three, the output does not depend on it.
#if defined(__aarch64__) && !defined(SLENDER_GPU_METAL)   // Metal (Apple silicon) keeps the plain loop below: its bf16_rows_dot_multi is a stub
        slender::kernels::cpu::bf16_rows_dot_multi(weights, (int) n_expert_, (int) n_embd_,
                                                  x_.data(), (int) nt, logits.data());
#else
        if (slender::kernels::cpu::cpu_avx2_ok()) {
            slender::kernels::cpu::bf16_rows_dot_multi(weights, (int) n_expert_, (int) n_embd_,
                                                      x_.data(), (int) nt, logits.data());
        } else if (slender::kernels::cpu::cpu_avx1_ok()) {
            slender::kernels::cpu::bf16_rows_dot_multi_avx1(weights, (int) n_expert_,
                                                           (int) n_embd_, x_.data(), (int) nt, logits.data());
        } else {
            // a mul and an add, not std::fma: without an FMA instruction that is a libm call per element (74x
            // slower on a Xeon E5-2665, measured by the fork)
            const uint16_t* rw = weights;
            for (int64_t r = 0; r < n_expert_; ++r) {
                const uint16_t* wr = rw + (size_t) r * (size_t) n_embd_;
                for (int64_t t = 0; t < nt; ++t) {
                    const float* xr = x_.data() + (size_t) t * (size_t) n_embd_;
                    float acc = 0.0f;
                    for (int64_t c = 0; c < n_embd_; ++c) {
                        const uint32_t bits = (uint32_t) wr[c] << 16;
                        float wf;
                        std::memcpy(&wf, &bits, sizeof wf);
                        acc += wf * xr[c];
                    }
                    logits[(size_t) t * (size_t) n_expert_ + (size_t) r] = acc;
                }
            }
        }
#endif
        if (top4 != nullptr) {
            const float* bias = guess_bias_[(size_t) layer].data();
            for (int64_t t = 0; t < nt; ++t)
                for (int64_t e = 0; e < n_expert_; ++e) logits[(size_t) (t * n_expert_ + e)] += bias[e];
        }
        const int kmax = stats_on_ ? (int) std::min<int64_t>(k_ + 10, n_expert_) : k_;
        const int ks[3] = {k_, (int) std::min<int64_t>(k_ + 4, n_expert_), kmax};
        std::vector<uint64_t> sm;
        if (stats_on_) sm.assign((size_t) (3 * words_), 0);
        for (int64_t t = 0; t < nt; ++t) {
            const float* lt = logits.data() + (size_t) (t * n_expert_);
            for (int64_t e = 0; e < n_expert_; ++e) order[(size_t) e] = (int32_t) e;
            std::partial_sort(order.begin(), order.begin() + kmax, order.end(),
                              [&](int32_t a, int32_t b) { return lt[(size_t) a] > lt[(size_t) b]; });
            for (int j = 0; j < kmax; ++j) {
                const int64_t e = order[(size_t) j];
                if (host_res != nullptr && host_res[(size_t) (layer * n_expert_ + e)] >= 0) continue;   // on the GPU
                if (j < k_) {
                    const auto it = std::find(want.begin(), want.end(), e);
                    // confidence: 1 for a token's top pick down to 1/k_ for its k_-th, the best over the window's tokens,
                    // halved for every layer further ahead than the next (a deeper guess is less often right)
                    const float c = (float) (k_ - j) / (float) k_ * (dj == 0 ? 1.0f : std::pow(0.5f, (float) dj));
                    if (it == want.end()) { want.push_back(e); wconf.push_back(c); }
                    else if (scored && c > wconf[(size_t) (it - want.begin())]) wconf[(size_t) (it - want.begin())] = c;
                    if (g_atr != nullptr || top4 != nullptr) {
                        const size_t w = (size_t) (std::find(want.begin(), want.end(), e) - want.begin());
                        if (w == atr_rank.size()) atr_rank.push_back((uint8_t) j);
                        else if ((uint8_t) j < atr_rank[w]) atr_rank[w] = (uint8_t) j;
                    }
                }
                if (stats_on_ && dj == 0)
                    for (int s = 0; s < 3; ++s)
                        if (j < ks[s]) sm[(size_t) (s * words_ + (e >> 6))] |= 1ull << (e & 63);
            }
        }
        if (stats_on_ && dj == 0) {
            // votes: how many tokens put each non-resident expert in their top k_
            std::vector<std::pair<int, int32_t>> votes;   // (sum of 64 - rank, expert)
            for (int64_t t = 0; t < nt; ++t) {
                const float* lt = logits.data() + (size_t) (t * n_expert_);
                for (int64_t e = 0; e < n_expert_; ++e) order[(size_t) e] = (int32_t) e;
                std::partial_sort(order.begin(), order.begin() + k_, order.end(),
                                  [&](int32_t a, int32_t b) { return lt[(size_t) a] > lt[(size_t) b]; });
                for (int j = 0; j < k_; ++j) {
                    const int32_t e = order[(size_t) j];
                    if (host_res != nullptr && host_res[(size_t) (layer * n_expert_ + e)] >= 0) continue;
                    auto it = std::find_if(votes.begin(), votes.end(), [&](const auto& v) { return v.second == e; });
                    if (it == votes.end()) votes.emplace_back(64 - j, e);
                    else it->first += 64 - j;
                }
            }
            std::sort(votes.begin(), votes.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            for (int i = 0; i < kVoteN; ++i)
                pvote_[(size_t) (layer * kVoteN + i)].store(i < (int) votes.size() ? votes[(size_t) i].second + 1 : 0,
                                                            std::memory_order_relaxed);
            for (int64_t i = 0; i < 3 * words_; ++i)
                pmask_[(size_t) (layer * 3 * words_ + i)].store(sm[(size_t) i], std::memory_order_relaxed);
            pstamp_[(size_t) layer].store(sgen + 1, std::memory_order_release);
        }
        if (g_atr != nullptr) {
            const uint64_t atr_t = g_atr->now_ns(), atr_w = g_atr->window();
            for (size_t q = 0; q < want.size(); ++q) g_atr->emit_at(atr_t, atrace::kPredict, layer, want[q], atr_w, (uint32_t) dj, atr_rank[q]);
        }
        if (top4 != nullptr) top4->warm_eligible_top4(layer, want.data(), atr_rank.data(), want.size());
        else if (scored) src_->warm_scored(layer, want.data(), wconf.data(), (int64_t) want.size(), dj + 1);
        else src_->warm(layer, want.data(), (int64_t) want.size());
        if (fs != nullptr && dj == 0)   // the next layer only: a deeper guess is too often wrong to spend a copy on
            for (const int64_t e : want) fs->predict(src_, layer, (int32_t) e);
        predicted_.fetch_add((int64_t) want.size(), std::memory_order_relaxed);
        }
        busy_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                           std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            busy_ = false;
        }
    }
}

void FileExpertSource::begin_layer(int64_t layer, const int32_t* ids, int64_t k) {
    (void) ids;
    (void) k;
    if (!staged()) return;
    bool new_window = false;
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        if (layer != last_layer_) {
            ++epoch_;
            new_window = layer < last_layer_;
            last_layer_ = layer;
            io_epoch_.store(epoch_, std::memory_order_relaxed);   // 149-prefetch: the workers' deadline clock
        }
    }
    if (new_window && io_sched_) io_window_tick();
    if (new_window && gate_on_ && tl_decode) { gate_capacity(); gate_tick(); }
}

bool FileExpertSource::transient(int64_t layer, int64_t expert) const {
    // the io-prefetch staging of the experts.bin tier is the decode's: the prompt path keeps reading the mapping
    // (its own read-ahead hints), so this answers as it did without io prefetch
    if ((role_ptr_.empty() && direct_.empty()) || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (complement_ready_ && resident_blob(index) != nullptr)
        return false;
    return override_.empty() || override_[index] == nullptr;
}

double FileExpertSource::cached_share(int64_t samples) const {
#if defined(__linux__)
    if (role_ptr_.empty() || unmapped_ || samples <= 0 || n_layers_ <= 0 || n_expert_ <= 0) return -1.0;
    // an even spread over the (layer, expert) grid, every page of each of the expert's three slices through mincore
    const int64_t total = (int64_t) n_layers_ * (int64_t) n_expert_;
    const int64_t n = std::min<int64_t>(samples, total);
    uint64_t pages = 0, resident = 0;
    std::vector<unsigned char> vec;
    for (int64_t s = 0; s < n; ++s) {
        const int64_t idx = std::min<int64_t>(total - 1, (s * total) / n + (s * 7919) % std::max<int64_t>(1, total / n));
        const int64_t layer = idx / n_expert_, expert = idx % n_expert_;
        if (!transient(layer, expert)) continue;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            if (role_ptr_[i] == nullptr || role_bytes_[i] == 0) continue;
            const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) expert * role_bytes_[i]);
            const uintptr_t pg = 4096, a = (uintptr_t) p & ~(pg - 1);
            const size_t len = (size_t) ((uintptr_t) p + role_bytes_[i] - a), np = (len + pg - 1) / pg;
            vec.assign(np, 0);
            if (mincore((void*) a, len, vec.data()) != 0) return -1.0;
            pages += np;
            for (unsigned char v : vec) resident += v & 1;
        }
    }
    return pages ? (double) resident / (double) pages : -1.0;
#else
    (void) samples;
    return -1.0;   // no cheap residency query for a file mapping here: the caller keeps its SSD assumption
#endif
}

uint64_t FileExpertSource::expert_blob_bytes(int64_t layer, int64_t expert) const {
    const auto& lay = slender::kernels::cpu::expert_layout();
    return lay.mixed_experts ? lay.blob_bytes(layer, expert) : layer_blob_bytes_[(size_t) layer];
}

uint64_t FileExpertSource::expert_file_offset(int64_t layer, int64_t expert) const {
    const auto& lay = slender::kernels::cpu::expert_layout();
    return lay.mixed_experts ? lay.blob_offset(layer, expert)
                             : layer_offsets_[(size_t) layer] + (uint64_t) expert * layer_blob_bytes_[(size_t) layer];
}

std::pair<int32_t, uint64_t> FileExpertSource::blob_file_location(int64_t layer, int64_t expert) const {
    if (layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return {0, 0};
    if (!role_ptr_.empty()) {
        const size_t i = (size_t) (3 * layer);
        if (i < role_file_.size() && i < role_ptr_.size() && i < role_bytes_.size()) {
            const int32_t f = role_file_[i];
            uint64_t off = (uint64_t) expert * role_bytes_[i];
            if (f >= 0 && (size_t) f < maps_.size() && maps_[(size_t) f].base != nullptr && role_ptr_[i] != nullptr)
                off += (uint64_t) (role_ptr_[i] - maps_[(size_t) f].base);
            return {f, off};
        }
    }
    const int32_t f = (!layer_file_.empty() && (size_t) layer < layer_file_.size())
                          ? layer_file_[(size_t) layer]
                          : 0;
    return {f, expert_file_offset(layer, expert)};
}

bool FileExpertSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    if (base_ == nullptr || dst == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_)
        return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    const uint64_t bytes = expert_blob_bytes(layer, expert);
    if (complement_ready_) {
        const uint8_t* held =
            resident_blob(index);
        if (held == nullptr && !override_.empty()) held = override_[index];
        if (held != nullptr) {
            std::memcpy(dst, held, (size_t) bytes);
            return true;
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!copy_from_files(layer, expert, dst)) return false;
    file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                       std::memory_order_relaxed);
    file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    return true;
}

// pp-opt: the prompt path streams a chunk's experts in file order, so a stager thread's run of jobs is mostly
// neighbouring blobs of experts.bin.  One read_direct batch merges them into requests of up to 32 MiB (kMerge) where
// copy_blob made one ~2 MB request each - and NTFS serves the unbuffered reads of a mapped file one at a time, so the
// request size is what sets the rate (see read_direct).  The blobs the RAM copy holds are copied as before.
bool FileExpertSource::copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) {
    if ((direct_.empty() && pdirect_.empty()) || n <= 1) return ExpertSource::copy_blobs(layers, experts, dst, n);
    thread_local std::vector<Fill> fills;
    fills.clear();
    uint64_t bytes = 0;
    for (size_t i = 0; i < n; ++i) {
        const int64_t l = layers[i], e = experts[i];
        if (base_ == nullptr || dst[i] == nullptr || l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) return false;
        const size_t index = (size_t) l * (size_t) n_expert_ + (size_t) e;
        if (complement_ready_ &&
            (resident_blob(index) != nullptr || (!override_.empty() && override_[index] != nullptr))) {
            if (!copy_blob(l, e, dst[i])) return false;
            continue;
        }
        fills.push_back({0, l, e, dst[i]});
        bytes += layer_blob_bytes_[(size_t) l];
    }
    if (fills.empty()) return true;
    const auto t0 = std::chrono::steady_clock::now();
    if (!read_direct(fills.data(), fills.size()))
        for (const Fill& f : fills)   // a failed batch: each blob on its own (copy_from_files falls back to the mapping)
            if (!copy_from_files(f.layer, f.e, f.dst)) return false;
    file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                       std::memory_order_relaxed);
    file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    return true;
}

// PF-STAGE (SLENDER_STAGER_IN_PLACE=1): the prompt path's stager hands a 4 KiB-aligned pinned buffer; the blob is read
// unbuffered straight into it at its sector offset, so the stager thread copies nothing and goes back to its drive queue.
// A blob the RAM copy holds, a GGUF read in place, or no unbuffered handle: copy_blob at offset 0, as before.
int64_t FileExpertSource::copy_blob_aligned(int64_t layer, int64_t expert, uint8_t* buf) {
    if (buf == nullptr || base_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return -1;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    const bool held = complement_ready_ &&
                      (resident_blob(index) != nullptr || (!override_.empty() && override_[index] != nullptr));
    if (held || direct_.empty() || !role_ptr_.empty() || (uintptr_t) buf % 4096 != 0)
        return copy_blob(layer, expert, buf) ? 0 : -1;
    const uint64_t per = expert_blob_bytes(layer, expert);
    const uint64_t skip = expert_file_offset(layer, expert) % 4096;
    const Fill f{0, layer, expert, buf + skip, true};
    const auto t0 = std::chrono::steady_clock::now();
    if (!read_direct(&f, 1)) return copy_blob(layer, expert, buf) ? 0 : -1;
    file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                       std::memory_order_relaxed);
    file_read_bytes_.fetch_add(per, std::memory_order_relaxed);
    return (int64_t) skip;
}

const uint8_t* FileExpertSource::mapped_blob(int64_t layer, int64_t expert) const {
    if (!role_ptr_.empty()) return nullptr;   // the GGUF in place: no contiguous blob in any file
    if (unmapped_) return nullptr;            // pp-opt: drop_mapping closed the view; read_direct reads them
    if (base_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return nullptr;
    const size_t i = (size_t) layer;
    if (i >= layer_offsets_.size() || i >= layer_blob_bytes_.size()) return nullptr;
    const uint64_t blob_bytes = expert_blob_bytes(layer, expert);
    if (blob_bytes == 0) return nullptr;
    const uint64_t offset = expert_file_offset(layer, expert);
    if (offset > mapped_bytes_ || blob_bytes > mapped_bytes_ - offset) return nullptr;
    return base_ + (size_t) offset;
}

uint64_t FileExpertSource::release(int64_t layer, int64_t expert) {
#if defined(_WIN32)
    static const bool enabled = [] {
        const char* v = std::getenv("SLENDER_FILE_RELEASE");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    if (!enabled || base_ == nullptr || unmapped_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_)
        return 0;
    static const uint64_t page = [] {
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        return (uint64_t) info.dwPageSize;
    }();
    // These read-only file views are not CUDA-registered. blob() may instead return pinned RAM or an exchange
    // buffer, so resolve the file spans directly. A shared boundary page stays for the neighboring expert.
    auto trim = [&](const uint8_t* p, uint64_t bytes) -> uint64_t {
        const uint64_t misalignment = (uintptr_t) p % page;
        const uint64_t skip = misalignment == 0 ? 0 : page - misalignment;
        if (bytes <= skip) return 0;
        const uint64_t whole = (bytes - skip) / page * page;
        if (whole == 0) return 0;
        SetLastError(ERROR_SUCCESS);
        if (!VirtualUnlock((LPVOID) (p + (size_t) skip), (SIZE_T) whole)) {
            const DWORD error = GetLastError();
            // VirtualUnlock trims an unlocked range and reports FALSE / ERROR_NOT_LOCKED for that success.
            if (error != ERROR_NOT_LOCKED) {
                std::fprintf(stderr, "FileExpertSource: cannot trim mapped pages for layer %lld expert %lld "
                                     "(%llu bytes, Windows error %lu)\n",
                             (long long) layer, (long long) expert, (unsigned long long) whole,
                             (unsigned long) error);
                std::fflush(stderr);
                return 0;
            }
        }
        return whole;   // bytes advised, not a measurement of physical RAM reclaimed
    };
    if (role_ptr_.empty()) {
        const uint8_t* p = mapped_blob(layer, expert);
        return p == nullptr ? 0 : trim(p, layer_blob_bytes_[(size_t) layer]);
    }
    uint64_t bytes = 0;
    for (int r = 0; r < 3; ++r) {
        const size_t i = (size_t) (3 * layer + r);
        bytes += trim(role_ptr_[i] + (size_t) ((uint64_t) expert * role_bytes_[i]), role_bytes_[i]);
    }
    return bytes;
#else
    (void) layer; (void) expert;
    return 0;
#endif
}

bool FileExpertSource::snapshot_cache_for_complement(const ExpertCache& cache, ComplementSnapshot& snap, std::string& err) {
    err.clear();
    if (base_ == nullptr) { err = "FileExpertSource: open the mapped experts before pinning a complement"; return false; }
    if (complement_ready()) { err = "FileExpertSource: the cache complement is already pinned"; return false; }
    snap.cache_open = cache.valid();
    if (snap.cache_open && cache.fills() != cache.resident()) {
        err = "FileExpertSource: the GPU expert cache is not fully filled";
        return false;
    }
    const cudaError_t sync = cudaDeviceSynchronize();
    if (sync != cudaSuccess) {
        err = std::string("FileExpertSource: GPU expert cache is not ready: ") + cudaGetErrorString(sync);
        (void) cudaGetLastError();
        return false;
    }
    snap.n_slots = snap.cache_open ? cache.slots() : 0;
    snap.primary_gpu_pairs.clear();
    snap.pair_slot.clear();
    snap.slot_bytes.assign((size_t) (std::max)(snap.n_slots, (int64_t) 0), 0);
    if (snap.cache_open) {
        snap.primary_gpu_pairs.reserve((size_t) cache.resident());
        snap.pair_slot.reserve((size_t) cache.resident());
        for (int64_t layer = 0; layer < n_layers_; ++layer) {
            for (int64_t expert = 0; expert < n_expert_; ++expert) {
                const int32_t slot = cache.slot_of(layer, expert);
                if (slot == kNotResident) continue;
                snap.primary_gpu_pairs.emplace_back((int32_t) layer, (int32_t) expert);
                snap.pair_slot.push_back(slot);
                if (slot >= 0 && slot < snap.n_slots) snap.slot_bytes[(size_t) slot] = expert_blob_bytes(layer, expert);
            }
        }
    }
    return true;
}

void FileExpertSource::free_bg_pending() {
    std::lock_guard<std::mutex> lk(bg_mu_);
    if (bg_pending_.arena != nullptr) {
#if defined(_WIN32)
        _aligned_free(bg_pending_.arena);
#else
        std::free(bg_pending_.arena);
#endif
    }
    bg_pending_ = BgPendingComplement{};
    bg_complement_staged_.store(false, std::memory_order_release);
}

void FileExpertSource::wait_cache_complement_done() {
    if (bg_complement_thread_.joinable()) bg_complement_thread_.join();
}

void FileExpertSource::cancel_cache_complement() {
    stop_bg_complement_.store(true, std::memory_order_release);
    if (bg_complement_thread_.joinable()) bg_complement_thread_.join();
}

bool FileExpertSource::start_cache_complement_async(
    const ExpertCache& cache, std::string& err, bool pin,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs, int64_t lend_from_slot,
    uint64_t headroom_bytes, uint64_t budget_bytes, const std::vector<std::pair<int32_t, int32_t>>* rank,
    bool soft_fallback) {
    cancel_cache_complement();
    free_bg_pending();
    ComplementSnapshot snap;
    if (!snapshot_cache_for_complement(cache, snap, err)) return false;

    // Estimate target bytes quickly from snapshot for startup log line.
    uint64_t est_bytes = 0;
    {
        std::vector<uint64_t> tmp_off;
        std::string tmp_err;
        if (detail::make_cache_complement_plan(n_layers_, n_expert_, layer_blob_bytes_, snap.primary_gpu_pairs,
                                               additional_gpu_pairs, tmp_off, est_bytes, tmp_err)) {
            if (slender::kernels::cpu::expert_layout().mixed_experts) {
                uint64_t mb = 0;
                for (int64_t layer = 0; layer < n_layers_; ++layer) {
                    for (int64_t expert = 0; expert < n_expert_; ++expert) {
                        const size_t idx = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
                        if (tmp_off[idx] == kNoComplement) continue;
                        mb += expert_blob_bytes(layer, expert);
                    }
                }
                est_bytes = mb;
            }
            if (budget_bytes > 0 && budget_bytes != kResidentWhatFits && budget_bytes < est_bytes) est_bytes = budget_bytes;
        }
    }

    std::vector<std::pair<int32_t, int32_t>> rank_copy;
    const bool have_rank = (rank != nullptr);
    if (have_rank) rank_copy = *rank;

    stop_bg_complement_.store(false, std::memory_order_release);
    bg_complement_done_.store(false, std::memory_order_release);
    bg_complement_staged_.store(false, std::memory_order_release);
    bg_complement_running_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(bg_mu_);
        bg_complement_err_.clear();
    }

    std::fprintf(stderr, "slenderengine: resident complement staging in background (%.2f GiB target, zero-CUDA pageable copy)\n",
                 (double) est_bytes / 1073741824.0);
    std::fflush(stderr);

    // Phase 1 background thread: ZERO CUDA API calls (no cudaSetDevice, cudaHostAlloc, cudaHostRegister, etc.),
    // never flips complement_ready_, and never drops file page cache while foreground decode is running.
    bg_complement_thread_ = std::thread(
        [this, snap = std::move(snap), pin, add_pairs = additional_gpu_pairs, lend_from_slot, headroom_bytes,
         budget_bytes, rank_copy = std::move(rank_copy), have_rank, soft_fallback]() mutable {
            std::string berr;
            const auto* rptr = have_rank ? &rank_copy : nullptr;
            bool ok = pin_cache_complement_from_snapshot(snap, berr, pin, add_pairs, lend_from_slot, headroom_bytes,
                                                         budget_bytes, rptr, /*allow_cancel=*/true, /*bg_mode=*/true);
            if (!ok && soft_fallback && !stop_bg_complement_.load(std::memory_order_acquire)) {
                const std::string whole_err = berr;
                berr.clear();
                ok = pin_cache_complement_from_snapshot(snap, berr, pin, add_pairs, lend_from_slot, headroom_bytes,
                                                        kResidentWhatFits, rptr, /*allow_cancel=*/true, /*bg_mode=*/true);
                if (!ok && !whole_err.empty()) berr = whole_err + "; " + berr;
            }
            {
                std::lock_guard<std::mutex> lk(bg_mu_);
                bg_complement_err_ = ok ? std::string{} : berr;
            }
            bg_complement_running_.store(false, std::memory_order_release);
            bg_complement_done_.store(true, std::memory_order_release);
        });
    return true;
}

bool FileExpertSource::commit_bg_complement(std::string& err) {
    err.clear();
    wait_cache_complement_done();
    BgPendingComplement p;
    {
        std::lock_guard<std::mutex> lk(bg_mu_);
        p = std::move(bg_pending_);
        bg_pending_ = BgPendingComplement{};
        bg_complement_staged_.store(false, std::memory_order_release);
        if (!p.valid) {
            err = bg_complement_err_.empty() ? "no staged background complement" : bg_complement_err_;
            return false;
        }
    }
    const auto commit_t0 = std::chrono::steady_clock::now();
    constexpr uint64_t kPage = 4096;
    const uint8_t* device = nullptr;
    uint64_t partial_pin = 0;
    uint64_t locked = 0;
    uint64_t lock_off = 0;
    std::string note;
    std::vector<void*> alias_claims;

    if (p.bytes > 0 && p.want_pin && p.arena != nullptr) {
        constexpr uint64_t kPostComplementPinReserve = 2ull << 30;
        constexpr uint64_t kPinCapGranularity = 256ull << 20;
        const bool partial_on = [] {
            const char* v = std::getenv("SLENDER_PARTIAL_PIN");
            return v == nullptr || v[0] == '\0' ? true : std::atoi(v) != 0;
        }();
        bool explicit_pin_cap = false;
        uint64_t pin_cap = 24ull << 30;
        {
            const char* v = std::getenv("SLENDER_PARTIAL_PIN_GIB");
            const bool is_auto = v == nullptr || v[0] == '\0' ||
                                 std::strcmp(v, "auto") == 0 || std::strcmp(v, "AUTO") == 0;
            if (!is_auto) {
                char* end = nullptr;
                const double g = std::strtod(v, &end);
                if (end != v && g >= 0.0) {
                    explicit_pin_cap = true;
                    pin_cap = (uint64_t) (g * 1073741824.0);
                }
            }
        }
        const uint64_t kv_host_cur = slender::core::qsa_kv_host_bytes();
        const uint64_t kv_host_rsv = slender::core::qsa_kv_host_reserved_bytes();
        const uint64_t total_ram_bytes = slender::platform::total_physical_memory();
        const uint64_t kv_lazy_uncommitted = kv_host_rsv > kv_host_cur ? (kv_host_rsv - kv_host_cur) : 0ull;
        const uint64_t kv_lazy_reserve = detail::cap_kv_lazy_reserve(kv_lazy_uncommitted, total_ram_bytes);
        const uint64_t kv_host_capped_total = kv_host_cur + kv_lazy_reserve;
        if (!explicit_pin_cap) {
#if defined(_WIN32)
            uint64_t auto_pin_cap = pin_cap;
            int dev = 0;
            cudaDeviceProp prop{};
            uint64_t dxgi_budget = 0, dxgi_usage = 0;
            std::string dxgi_err = "no CUDA device properties";
            if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                slender::platform::gpu_shared_memory_budget(prop.luid, dxgi_budget, dxgi_usage, dxgi_err)) {
                const uint64_t avail_wddm = dxgi_budget > dxgi_usage ? dxgi_budget - dxgi_usage : 0;
                const uint64_t wddm_deduct = kPostComplementPinReserve + kv_lazy_reserve;
                uint64_t cap = avail_wddm > wddm_deduct ? avail_wddm - wddm_deduct : 0;
                cap = (cap / kPinCapGranularity) * kPinCapGranularity;
                auto_pin_cap = cap;
            } else {
                (void) cudaGetLastError();
                if (total_ram_bytes > 0) {
                    const uint64_t half_ram = total_ram_bytes / 2;
                    const uint64_t deduct = kv_host_capped_total + kPostComplementPinReserve + (2ull << 30);
                    uint64_t cap = half_ram > deduct ? half_ram - deduct : 0;
                    cap = (cap / kPinCapGranularity) * kPinCapGranularity;
                    auto_pin_cap = cap;
                }
            }
            pin_cap = auto_pin_cap;
#else
            uint64_t cap = std::numeric_limits<uint64_t>::max();
            if (total_ram_bytes > 0) {
                const uint64_t kv_deduct = kv_host_capped_total + kPostComplementPinReserve;
                const uint64_t total_cap = total_ram_bytes > kv_deduct ? total_ram_bytes - kv_deduct : 0;
                cap = (std::min)(cap, total_cap);
            }
            if (cap != std::numeric_limits<uint64_t>::max()) {
                pin_cap = (cap / kPinCapGranularity) * kPinCapGranularity;
            } else {
                pin_cap = p.bytes;
            }
#endif
        } else {
#if !defined(_WIN32)
            if (total_ram_bytes > 0) {
                const uint64_t kv_deduct = kv_host_capped_total + kPostComplementPinReserve;
                const uint64_t total_cap = total_ram_bytes > kv_deduct ? total_ram_bytes - kv_deduct : 0;
                if (total_cap < pin_cap) pin_cap = (total_cap / kPinCapGranularity) * kPinCapGranularity;
            }
#endif
        }
        const uint64_t step = 1ull << 30;
        const uint64_t start_want = (std::min)(p.bytes, pin_cap);
        const uint64_t min_want = partial_on ? (std::min<uint64_t>)(step, start_want) : start_want;
        for (uint64_t want = start_want; want >= min_want && want > 0;
             want = want > step ? want - step : 0) {
            uint64_t w = want;
            if (w < p.bytes) {
                for (size_t i = 0; i < p.offsets.size(); ++i) {
                    if (p.offsets[i] == kNoComplement) continue;
                    const uint64_t b = expert_blob_bytes((int64_t) (i / (size_t) n_expert_), (int64_t) (i % (size_t) n_expert_));
                    if (p.offsets[i] < want && p.offsets[i] + b > want) { w = p.offsets[i]; break; }
                }
            }
            if (w == 0) break;
            void* alias = nullptr;
            std::string alias_why;
            if (slender::core::win_hip_register_safe(
                    p.arena, w, cudaHostRegisterMapped | cudaHostRegisterPortable,
                    alias_claims, &alias_why, &alias) == cudaSuccess) {
                device = (const uint8_t*) alias;
                partial_pin = w;
                break;
            }
            (void) cudaGetLastError();
            if (!alias_why.empty()) {
                note = "left unregistered: " + alias_why + " (#3431)";
            }
            if (!partial_on || want <= step) break;
        }
        if (partial_pin > 0) {
            char msg[160];
            std::snprintf(msg, sizeof msg, "%.2f GiB registered for GPU", (double) partial_pin / 1073741824.0);
            note = msg;
        } else if (note.empty()) {
            note = "kept as fast pageable RAM complement";
        } else {
            note += "; kept as fast pageable RAM complement";
        }
        lock_off = partial_pin > 0 ? (std::min<uint64_t>)(p.bytes, (partial_pin + kPage - 1) & ~(kPage - 1)) : 0;
        if (lock_off < p.bytes) {
#if defined(_WIN32)
            const bool skip_win_lock = partial_on && [] {
                const char* v = std::getenv("SLENDER_WIN_LOCK_TAIL");
                return v != nullptr && v[0] == '0';
            }();
            if (skip_win_lock) {
                note += (note.empty() ? "" : "; ") + std::string("unregistered tail kept pageable (SLENDER_WIN_LOCK_TAIL=0)");
            } else
#endif
            {
                const slender::platform::LockResult lr =
                    slender::platform::lock_resident((uint8_t*) p.arena + lock_off, p.bytes - lock_off);
                locked = lr.locked_bytes;
#if defined(_WIN32)
                if (partial_on && !lr.ok && lr.note.find("error 1314") != std::string::npos) {
                    note += (note.empty() ? "" : "; ") + std::string("unregistered tail pageable (WDDM: no working-set privilege)");
                } else
#endif
                if (!lr.note.empty()) note += (note.empty() ? "" : "; ") + lr.note;
            }
        }
    }

    // Publish complement atomically at the idle safe-point.
    {
        std::lock_guard<std::mutex> lk(bg_mu_);
        complement_arena_ = p.arena;
        complement_host_ = (const uint8_t*) p.arena;
        complement_device_ = device;
        complement_bytes_ = p.bytes;
        complement_offsets_ = std::move(p.offsets);
        complement_pinned_ = (partial_pin > 0) && p.bytes > 0;
        complement_pin_limit_ = partial_pin;
        complement_registered_ = partial_pin > 0;
        complement_partial_ = complement_registered_ && (partial_pin < p.bytes);
        complement_locked_ = locked;
        complement_lock_off_ = lock_off;
        complement_alias_claims_ = std::move(alias_claims);
        complement_lent_slots_ = p.lent_slots;
        complement_full_ = p.full_complement;
        through_padded_ = p.through_padded;
        complement_ready_.store(true, std::memory_order_release);
        if (complement_pinned_ && complement_host_ != nullptr && complement_device_ != nullptr && complement_pin_limit_ > 0)
            slender::core::dma_register_host_range(complement_host_, complement_device_, (size_t) complement_pin_limit_);
    }

    // Defer page-cache release until AFTER complement_ready_ is true (GPU and foreground decode are idle).
#if !defined(_WIN32)
    if (role_ptr_.empty()) {
        if (base_ != nullptr && !unmapped_ && mapped_bytes_ > 0)
            (void) madvise((void*) base_, (size_t) mapped_bytes_, MADV_DONTNEED);
#if !defined(__APPLE__)
        if (fd_ >= 0) (void) posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
#endif
    }
#if defined(__linux__)
    else if (p.full_complement) {
        for (const Map& m : maps_) {
            if (!m.closed && m.base != nullptr && m.bytes > 0)
                (void) madvise((void*) m.base, (size_t) m.bytes, MADV_DONTNEED);
            if (m.fd >= 0) (void) posix_fadvise(m.fd, 0, 0, POSIX_FADV_DONTNEED);
        }
    }
#endif
#else
    if (maps_.empty() && !unmapped_ && base_ != nullptr && mapped_bytes_ > 0)
        (void) VirtualUnlock((LPVOID) base_, (SIZE_T) mapped_bytes_);
    for (const Map& m : maps_)
        if (!m.closed && m.base != nullptr && m.bytes > 0) (void) VirtualUnlock((LPVOID) m.base, (SIZE_T) m.bytes);
#endif

    const double commit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - commit_t0).count();
    std::fprintf(stderr,
                 "slenderengine: resident complement ready (%.2f GiB resident, %.2f GiB pinned, %.1f s copy + %.0f ms commit%s%s)\n",
                 (double) resident_bytes() / 1073741824.0, (double) pinned_bytes() / 1073741824.0,
                 p.copy_elapsed_s, commit_ms, note.empty() ? "" : "; ", note.c_str());
    if (p.lendable_all > 0) {
        std::fprintf(stderr, "FileExpertSource: %lld of the prompt path's %lld lendable slots keep their experts in RAM too%s\n",
                     (long long) p.lend_kept, (long long) p.lendable_all,
                     p.lend_kept < p.lendable_all ? " (the others are read from the file when lent: not enough RAM for them)" : "");
    }
    if (!stage_lend_regions_.empty()) {
        int64_t offered = 0;
        for (const auto& region : stage_lend_regions_) offered += (int64_t) region.size();
        std::fprintf(stderr, "FileExpertSource: the split stages lend %lld slots to the prompt path: %lld keep "
                             "their experts in RAM too (%.2f GiB)%s\n",
                     (long long) offered, (long long) p.stage_lent, (double) p.stage_lent_bytes / 1073741824.0,
                     p.stage_lent < offered ? " (the rest are read from the file when lent: not enough RAM for them)" : "");
    }
    if (p.additional_gpu_count > 0) {
        std::fprintf(stderr, "FileExpertSource: %zu verified additional-GPU experts remain on the mmap fallback\n",
                     p.additional_gpu_count);
    }
    std::fflush(stderr);
    return true;
}

bool FileExpertSource::pin_cache_complement(
    const ExpertCache& cache, std::string& err, bool pin,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs, int64_t lend_from_slot,
    uint64_t headroom_bytes, uint64_t budget_bytes, const std::vector<std::pair<int32_t, int32_t>>* rank) {
    ComplementSnapshot snap;
    if (!snapshot_cache_for_complement(cache, snap, err)) return false;
    return pin_cache_complement_from_snapshot(snap, err, pin, additional_gpu_pairs, lend_from_slot, headroom_bytes,
                                              budget_bytes, rank, /*allow_cancel=*/false, /*bg_mode=*/false);
}

bool FileExpertSource::pin_cache_complement_from_snapshot(
    const ComplementSnapshot& snap, std::string& err, bool pin,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs, int64_t lend_from_slot,
    uint64_t headroom_bytes, uint64_t budget_bytes, const std::vector<std::pair<int32_t, int32_t>>* rank,
    bool allow_cancel, bool bg_mode) {
    err.clear();
    const auto pin_t0 = std::chrono::steady_clock::now();
    auto is_cancelled = [&]() -> bool {
        return allow_cancel && stop_bg_complement_.load(std::memory_order_relaxed);
    };
    const int64_t n_slots = snap.n_slots;
    const std::vector<std::pair<int32_t, int32_t>>& primary_gpu_pairs = snap.primary_gpu_pairs;
    const std::vector<int32_t>& pair_slot = snap.pair_slot;
    const std::vector<uint64_t>& slot_bytes = snap.slot_bytes;
    std::vector<uint64_t> offsets;
    uint64_t bytes = 0;
    auto compact_mixed_plan = [&]() {
        if (!slender::kernels::cpu::expert_layout().mixed_experts) return;
        uint64_t mb = 0;
        for (int64_t layer = 0; layer < n_layers_; ++layer) {
            for (int64_t expert = 0; expert < n_expert_; ++expert) {
                const size_t idx = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
                if (offsets[idx] == kNoComplement) continue;
                offsets[idx] = mb;
                mb += expert_blob_bytes(layer, expert);
            }
        }
        bytes = mb;
    };
    if (!detail::make_cache_complement_plan(n_layers_, n_expert_, layer_blob_bytes_, primary_gpu_pairs,
                                            additional_gpu_pairs, offsets, bytes, err)) return false;
    compact_mixed_plan();
#if defined(_WIN32)
    // #467: the GPU cache's pre-fill touched its experts through the mapping (~19 GiB on a 24 GB card), and Windows
    // counts those file pages in this process's working set, not as available: a 32 GB PC read 0.44 GiB here
    // (20.7 GiB before the start).  Trimmed, they move to the standby list (still cached, counted as available).
    // Skip when startup_unbuffered() / unbuffered() was active: the mapped file was never read, so trimming the
    // process working set would only evict code/heap pages needlessly.
    if (!bg_mode && !startup_ub_ && direct_.empty()) {
        uint64_t before = 0, after = 0;
        const bool read_before = available_memory_bytes(before);
        (void) SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T) -1, (SIZE_T) -1);
        if (read_before && available_memory_bytes(after))
            std::fprintf(stderr, "FileExpertSource: available RAM %.2f GiB, %.2f GiB after the mapped experts left the "
                                 "process working set (#467)\n",
                         (double) before / 1073741824.0, (double) after / 1073741824.0);
    }
#endif
    const bool full_complement = (budget_bytes == 0);
    const bool what_fits = budget_bytes == kResidentWhatFits;   // #467: the soft mode's second try
    bool through_pad_chosen = false;
    int64_t budget_lent = 0, budget_lendable = 0;   // the lend region's slots kept by a budget (below), and its size
    uint64_t budget_physical = 0;   // #403: reuse the memory snapshot a budget was sized from
    uint64_t budget_commit = std::numeric_limits<uint64_t>::max();
    const uint64_t kv_host_cur = slender::core::qsa_kv_host_bytes();
    const uint64_t kv_host_rsv = slender::core::qsa_kv_host_reserved_bytes();
    const uint64_t kv_lazy_uncommitted = kv_host_rsv > kv_host_cur ? (kv_host_rsv - kv_host_cur) : 0ull;
    const uint64_t total_ram_bytes = slender::platform::total_physical_memory();
    const uint64_t kv_lazy_reserve = detail::cap_kv_lazy_reserve(kv_lazy_uncommitted, total_ram_bytes);
    const uint64_t kv_host_capped_total = kv_host_cur + kv_lazy_reserve;
    const uint64_t post_complement_reserve = detail::compute_post_complement_reserve(
        headroom_bytes, total_ram_bytes, extra_post_complement_bytes_);
    if (kv_lazy_reserve < kv_lazy_uncommitted) {
        std::fprintf(stderr, "FileExpertSource: capping upfront lazy KV reserve to %.2f GiB (of %.2f GiB "
                             "uncommitted max-context KV on %.0f GiB RAM host; grows on demand)\n",
                     (double) kv_lazy_reserve / 1073741824.0,
                     (double) kv_lazy_uncommitted / 1073741824.0,
                     (double) total_ram_bytes / 1073741824.0);
    }
    const uint64_t extra_host_reserve = kv_lazy_reserve + post_complement_reserve;
    const uint64_t eff_headroom = headroom_bytes + extra_host_reserve;
    if (extra_host_reserve > 0 && slender::env_verbose()) {
        std::fprintf(stderr, "FileExpertSource: reserving %.2f GiB host RAM before complement sizing "
                             "(%.2f GiB lazy KV reserve + %.2f GiB post-complement budget; "
                             "SLENDER_POST_COMPLEMENT_RESERVE_MIB=0 opts out)\n",
                     (double) extra_host_reserve / 1073741824.0,
                     (double) kv_lazy_reserve / 1073741824.0,
                     (double) post_complement_reserve / 1073741824.0);
    }
    if (budget_bytes > 0) {
        // CS-T: a RAM budget.  The complement's experts in `rank` order (the expert profile, hottest first) while
        // they fit, the rest left on the mapped files; Windows commit capacity also limits the allocation (#730).
        uint64_t physical = 0;
        if (!available_memory_bytes(physical, &budget_commit)) {
            err = "FileExpertSource: cannot determine available memory for --resident-budget-gib";
            return false;
        }
        budget_physical = physical;
        const uint64_t available = (std::min)(physical, budget_commit);
        const char* limit = budget_commit < physical ? "commit" : "RAM";
        const uint64_t clamped = detail::clamp_resident_budget(budget_bytes, physical, budget_commit, eff_headroom);
        if (budget_bytes > clamped) {
            // #403: 256 MiB under the room, so the engine's own allocations after this reading still leave the
            // headroom (a budget clamped to exactly the room failed the safety check below on a reading a few MB
            // lower).  An unclamped budget is unchanged.
            const uint64_t requested_budget = budget_bytes;
            if (what_fits)
                std::fprintf(stderr, "FileExpertSource: room for the complement: %.2f GiB (%.2f GiB available %s "
                                     "minus %.2f GiB headroom/reserves and a 0.25 GiB margin)\n",
                             (double) clamped / 1073741824.0, (double) available / 1073741824.0, limit,
                             (double) eff_headroom / 1073741824.0);
            else
                std::fprintf(stderr, "FileExpertSource: --resident-budget-gib %.2f exceeds available %s "
                                     "(%.2f GiB minus %.2f GiB headroom/reserves and a 0.25 GiB margin): %.2f GiB\n",
                             (double) requested_budget / 1073741824.0, limit, (double) available / 1073741824.0,
                             (double) eff_headroom / 1073741824.0, (double) clamped / 1073741824.0);
            const uint64_t target_budget = what_fits ? bytes : requested_budget;
            if (clamped < target_budget) {
#if defined(_WIN32)
                std::fprintf(stderr, "FileExpertSource: WARNING: available %s (%.2f GiB) is below the %.2f GiB target "
                                     "resident budget (clamped to %.2f GiB); run `powershell -ExecutionPolicy Bypass -File tools\\windows\\prep_ram.ps1` "
                                     "before starting to trim idle app working sets without closing apps\n",
                             limit, (double) available / 1073741824.0, (double) target_budget / 1073741824.0,
                             (double) clamped / 1073741824.0);
#else
                std::fprintf(stderr, "FileExpertSource: WARNING: available %s (%.2f GiB) is below the %.2f GiB target "
                                     "resident budget (clamped to %.2f GiB; free memory or lower --resident-budget-gib; "
                                     "ensure `ulimit -l unlimited` for locked RAM)\n",
                             limit, (double) available / 1073741824.0, (double) target_budget / 1073741824.0,
                             (double) clamped / 1073741824.0);
#endif
            }
            budget_bytes = clamped;
        }
        std::vector<uint64_t> ranked(offsets.size(), kNoComplement);
        uint64_t at = 0;
        int64_t held = 0;
        // SLENDER_RAM_THROUGH: each place 4 KiB aligned with the sectors around its blob, so a read can land in it; the blob sits at its file offset's remainder
        const bool through_pad = ram_through_env() && role_ptr_.empty();
        const auto place_bytes = [&](uint64_t b) { return through_pad ? (b + 8192 + 4095) / 4096 * 4096 : b; };
        const auto place_at = [&](int64_t layer, int64_t expert, uint64_t /*b*/, uint64_t a) {
            return through_pad ? a + expert_file_offset(layer, expert) % 4096 : a;
        };
        // Lend-region priority under a RAM budget: reserve the prompt path's lendable tail slots BEFORE the coldest
        // tail of the ranked complement so lent slots stay in RAM instead of hitting SSD twice on every prompt.
        // Under kResidentWhatFits when cold experts already exceed budget_bytes (or lend_reserve would push file_tier
        // past remaining OS page cache), cap lend_reserve so it never consumes more than min(30% of budget_bytes,
        // budget_bytes - min_cold_floor) and starves the decode cold complement.
        std::vector<size_t> lend_chosen;
        uint64_t lend_reserve = 0;
        if (lend_from_slot >= 0 && lend_from_slot < n_slots && additional_gpu_pairs.empty()) {
            budget_lendable = n_slots - lend_from_slot;
            std::vector<size_t> order;   // the pairs in the lend region, highest slot first
            for (size_t i = 0; i < primary_gpu_pairs.size(); ++i)
                if (pair_slot[i] >= lend_from_slot && pair_slot[i] < n_slots) order.push_back(i);
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return pair_slot[a] > pair_slot[b]; });
            uint64_t lend_cap = budget_bytes;
            if (what_fits) {
                uint64_t all_lend = 0;
                for (size_t i : order)
                    all_lend += place_bytes(expert_blob_bytes(primary_gpu_pairs[i].first, primary_gpu_pairs[i].second));
                if (bytes + all_lend > budget_bytes) {
                    const uint64_t pct30 = (budget_bytes * 3ull) / 10ull;
                    const uint64_t page_cache_est =
                        available > budget_bytes + (1200ull << 20) ? (available - budget_bytes - (1200ull << 20)) : 0ull;
                    const uint64_t min_cold_floor = bytes > page_cache_est ? (bytes - page_cache_est) : 0ull;
                    const uint64_t max_lend_by_pc = budget_bytes > min_cold_floor ? (budget_bytes - min_cold_floor) : 0ull;
                    lend_cap = (std::min)(pct30, max_lend_by_pc);
                }
            }
            for (size_t i : order) {
                const uint64_t b = expert_blob_bytes(primary_gpu_pairs[i].first, primary_gpu_pairs[i].second);
                const uint64_t pb = place_bytes(b);
                if (pb > lend_cap - lend_reserve) break;   // contiguous tail of the region
                lend_chosen.push_back(i);
                lend_reserve += pb;
            }
        }
        const uint64_t rank_budget = budget_bytes - lend_reserve;
        if (rank != nullptr)
            for (const auto& pr : *rank) {
                if (pr.first < 0 || pr.second < 0 || pr.first >= n_layers_ || pr.second >= n_expert_) continue;
                const size_t i = (size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second;
                if (offsets[i] == kNoComplement || ranked[i] != kNoComplement) continue;   // on a GPU, or twice
                const uint64_t b = expert_blob_bytes(pr.first, pr.second);
                if (place_bytes(b) > rank_budget - at) continue;
                ranked[i] = place_at(pr.first, pr.second, b, at);
                at += place_bytes(b);
                ++held;
            }
        if (what_fits && held == 0 && lend_chosen.empty()) {   // #467: nothing to keep - the caller's plain mmap fallback, not an empty copy
            err = "FileExpertSource: available memory cannot hold any expert of the complement";
            return false;
        }
        std::fprintf(stderr, "FileExpertSource: RAM budget %.2f GiB: %lld of the %.2f GiB of experts the GPU cache does "
                             "not hold, by profile rank; the rest are read from the files\n",
                     (double) budget_bytes / 1073741824.0, (long long) held, (double) bytes / 1073741824.0);
        if (budget_lendable > 0) {
            const uint64_t at0 = at;
            for (size_t i : lend_chosen) {
                const auto& pr = primary_gpu_pairs[i];
                const size_t idx = (size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second;
                const uint64_t b = expert_blob_bytes(pr.first, pr.second);
                if (place_bytes(b) > budget_bytes - at) break;
                if (ranked[idx] != kNoComplement) continue;
                ranked[idx] = place_at(pr.first, pr.second, b, at);
                at += place_bytes(b);
                ++budget_lent;
            }
            std::fprintf(stderr, "FileExpertSource: the prompt path's lend region: %lld of its %lld slots reserved "
                                 "in RAM (%.2f GiB of %.2f GiB budget; %.2f GiB for ranked complement)\n",
                         (long long) budget_lent, (long long) budget_lendable, (double) (at - at0) / 1073741824.0,
                         (double) budget_bytes / 1073741824.0, (double) at0 / 1073741824.0);
        }
        offsets.swap(ranked);
        bytes = at;
        lend_from_slot = -1;
        through_pad_chosen = through_pad;
        if (!bg_mode) through_padded_ = through_pad;
        if (through_pad) std::fprintf(stderr, "slender ram through: the tier's %lld places are padded and aligned, reads land in them\n", (long long) held);
    }

    const bool lend = lend_from_slot >= 0 && lend_from_slot < n_slots && additional_gpu_pairs.empty();
    uint64_t budget = std::numeric_limits<uint64_t>::max();
    if (bytes > 0 || lend) {
        // #403: with a budget, the reading it was sized from - a second reading a few MB lower (the engine's own
        // allocations, the file cache) failed a budget the first one had clamped.  (A budget turns `lend` off.)
        uint64_t physical = budget_physical;
        uint64_t commit = budget_commit;
        if (physical == 0 && !available_memory_bytes(physical, &commit)) {
            err = "FileExpertSource: cannot determine available memory for the resident-memory safety check";
            return false;
        }
        const uint64_t available = (std::min)(physical, commit);
        budget = available > eff_headroom ? available - eff_headroom : 0;
        if (bytes > budget) {
            char message[320];
            std::snprintf(message, sizeof message,
                          "FileExpertSource: resident complement %.2f GiB exceeds available %s (%.2f GiB) minus the "
                          "%.2f GiB safety headroom/reserves",
                          (double) bytes / 1073741824.0, commit < physical ? "commit" : "RAM",
                          (double) available / 1073741824.0, (double) eff_headroom / 1073741824.0);
            err = message;
#if defined(_WIN32)
            err += "; run `powershell -ExecutionPolicy Bypass -File tools\\windows\\prep_ram.ps1` to free standby RAM "
                   "without closing apps";
#elif defined(__linux__)
            if (std::ifstream mi("/proc/meminfo"); mi) {
                std::stringstream mt;
                mt << mi.rdbuf();
                err += detail::page_cache_hint(mt.str());
            }
#endif
            return false;
        }
    }
    // The prompt path's lend region: its slots' experts are streamed from here during a prompt and copied back into
    // their slots after it, so the ones that fit are kept here too (from the last slot down: a short prompt lends
    // only the last few).  The rest keep the mapped-file fallback.
    int64_t keep_from = n_slots;
    if (lend) {
        keep_from = detail::choose_resident_keep_from(slot_bytes, bytes, budget, lend_from_slot);
        if (keep_from < 0) keep_from = n_slots;
        if (keep_from < n_slots) {
            std::vector<std::pair<int32_t, int32_t>> core;
            core.reserve(primary_gpu_pairs.size());
            for (size_t i = 0; i < primary_gpu_pairs.size(); ++i)
                if (pair_slot[i] < keep_from) core.push_back(primary_gpu_pairs[i]);
            if (!detail::make_cache_complement_plan(n_layers_, n_expert_, layer_blob_bytes_, core,
                                                    additional_gpu_pairs, offsets, bytes, err)) return false;
            compact_mixed_plan();
        }
    }

    // A layer split: generate hands the copy every stage's lend region (`stage_lend_regions`, set before the
    // call).  The prompt path borrows the tail slots of EVERY part's cache, and with `additional_gpu_pairs`
    // non-empty the single lend region above is off - so without this the borrowed experts sat in neither
    // VRAM nor RAM during a prompt and came back through page faults from the mapped shards: measured
    // 2026-10-06 on an RTX 2000 Ada + 5060 Ti rig (17/48 split, IQ3_S mapped from the GGUF, --prefill auto,
    // one 73K-token prompt) 3.7 GiB read from the NVMe for the one prompt (arena mode reads 1.1 GiB), and one
    // 8192-token chunk spent 1.5 s of its 3.9 s on host staging (arena: 0.37 s).  The regions walk each
    // stage's highest slots first, as the borrowing does; the whole copy - complement and regions
    // together - stays within one budget, and experts past it keep the file fallback they had.
    int64_t stage_lent = 0;
    uint64_t stage_lent_bytes = 0;
    if (!stage_lend_regions_.empty()) {
        if (budget == std::numeric_limits<uint64_t>::max()) {   // #403: the one reading, taken now
            uint64_t physical = budget_physical, commit = budget_commit;
            if (physical == 0 && !available_memory_bytes(physical, &commit)) {
                err = "FileExpertSource: cannot determine available memory for the stage lend regions";
                return false;
            }
            const uint64_t available = (std::min)(physical, commit);
            budget = available > eff_headroom ? available - eff_headroom : 0;
        }
        uint64_t cap = budget;   // an explicit --resident-budget-gib caps the whole copy, regions included
        if (budget_bytes > 0 && budget_bytes != kResidentWhatFits && budget_bytes < cap) cap = budget_bytes;
        const uint64_t before = bytes;
        stage_lent = detail::append_stage_lend_regions_sized(
            n_layers_, n_expert_,
            [&](int64_t l, int64_t e) -> uint64_t { return expert_blob_bytes(l, e); },
            offsets, bytes, cap, stage_lend_regions_, err);
        if (stage_lent < 0) return false;
        stage_lent_bytes = bytes - before;
    }

    void* arena = nullptr;
    const uint8_t* host = nullptr;
    const uint8_t* device = nullptr;
    bool pinned_ok = false;
    bool paced = false;         ///< #1250: the pages are taken in steps and page-locked afterwards
    uint64_t locked = 0;
    uint64_t partial_pin = 0;   ///< CS-T: a registered prefix of a locked arena
    uint64_t lock_off = 0;      ///< where the working-set lock starts (after the registered prefix)
    std::string note;
    std::vector<void*> alias_claims;
#if defined(__linux__)
    NumaComplementPlacement numa;   ///< SLENDER_NUMA_SPLIT step B; inert unless the live pool split on real nodes
#endif
    auto release = [&]() {
        if (arena == nullptr) {
            slender::core::win_hip_release_alias_claims(alias_claims);
            return;
        }
        if (pinned_ok) (void) cudaFreeHost(arena);
        else {
            if (partial_pin > 0) (void) slender::core::pin_unregister(arena);
            slender::core::win_hip_release_alias_claims(alias_claims);
            if (locked > 0) slender::platform::unlock_resident((uint8_t*) arena + lock_off, locked);
#if defined(_WIN32)
            _aligned_free(arena);
#else
            std::free(arena);
#endif
        }
        arena = nullptr;
    };
#if defined(__linux__)
    // #1250: the cached pages of the model files this source maps (the engine read them itself), given back
    auto drop_file_cache = [&]() {
        auto drop = [](const uint8_t* at, uint64_t len, int fd) {
            if (at != nullptr && len > 0) (void) madvise((void*) at, (size_t) len, MADV_DONTNEED);
            if (fd >= 0) (void) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        };
        if (maps_.empty()) drop(base_, mapped_bytes_, fd_);
        else for (const Map& m : maps_) drop(m.closed ? nullptr : m.base, m.bytes, m.fd);
        // the files read at start outside this source (set_extra_drop_files): their pages are already copied to VRAM
        // or RAM, and they sat on whichever node read them (~2.2 GiB on node 0 measured on the 3090 box)
        // CBA: whole files by path; a file read at start but not listed stays cached (the per-node free line shows
        // it), a registry of the files the loaders open if that ever bites
        for (const std::string& p : extra_drop_files_) {
            const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
                (void) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
                ::close(fd);
            }
        }
    };
#endif
    const uint64_t pace_reserve = [&] {
        const char* v = std::getenv("SLENDER_PIN_RESERVE_GIB");
        return v != nullptr && std::atof(v) > 0 ? (uint64_t) (std::atof(v) * 1073741824.0)
                                                 : (std::max<uint64_t>)(headroom_bytes, 2ull << 30);
    }();
#if defined(__linux__)
    int pin_guard_val = 0;
    bool low_avail_guard = false;
#endif
    if (bytes > 0 && bg_mode) {
        // Phase 1 background mode: ZERO CUDA APIs, ZERO file-cache drops, pure 4 KiB-aligned pageable host RAM.
        if (is_cancelled()) { err = "cancelled"; return false; }
        std::fprintf(stderr, "FileExpertSource: staging %.2f GiB pageable cache complement in background\n",
                     (double) bytes / 1073741824.0);
        log_complement_memory("before background complement allocation", bytes);
        std::fflush(stderr);
        errno = 0;
        constexpr uint64_t kPage = 4096;
        const uint64_t alloc_bytes = (bytes + kPage - 1) / kPage * kPage;
#if defined(_WIN32)
        arena = _aligned_malloc((size_t) alloc_bytes, (size_t) kPage);
#else
        {
            void* aligned = nullptr;
            const int rc = posix_memalign(&aligned, (size_t) kPage, (size_t) alloc_bytes);
            if (rc == 0) arena = aligned;
            else errno = rc;
        }
#endif
        if (arena == nullptr) {
            const int allocation_errno = errno;
            err = "FileExpertSource: background pageable complement allocation failed (alloc errno " +
                  std::to_string(allocation_errno) + ": " + std::strerror(allocation_errno) + ")";
            log_complement_memory("after background pageable allocation failure", bytes);
            return false;
        }
        host = (const uint8_t*) arena;
    } else if (bytes > 0) {
        if (is_cancelled()) { err = "cancelled"; return false; }
#if !defined(_WIN32)
        // Release file-backed mmap PTEs faulted during GPU cache fill BEFORE allocating the RAM complement
        // so process Peak RSS never double-counts GGUF/experts.bin mappings on top of the complement.
        // On read-only MAP_SHARED file mappings, MADV_DONTNEED drops only this process's PTEs (OS page cache stays warm).
        if (maps_.empty()) {
            if (base_ != nullptr && !unmapped_ && mapped_bytes_ > 0)
                (void) madvise((void*) base_, (size_t) mapped_bytes_, MADV_DONTNEED);
        } else {
            for (const Map& m : maps_)
                if (!m.closed && m.base != nullptr && m.bytes > 0)
                    (void) madvise((void*) m.base, (size_t) m.bytes, MADV_DONTNEED);
        }
#endif
        std::fprintf(stderr, "FileExpertSource: allocating %.2f GiB %s cache complement\n",
                     (double) bytes / 1073741824.0, pin ? "page-locked" : "pageable resident");
        log_complement_memory("before complement allocation", bytes);
        std::fflush(stderr);
        // #1250: check MemAvailable (not MemFree!) and NEVER drop the GGUF shards' page cache BEFORE copying
        // from them — dropping cached pages before copying forced a full cold NVMe re-read on warm Linux starts!
        // When available RAM is genuinely low under SLENDER_PIN_GUARD=1, page-lock in steps and release each
        // copied layer's byte range via posix_fadvise(POSIX_FADV_DONTNEED) *after* copying it.
#if defined(__linux__)
        if (pin) {
            static const int guard = [] {
                const char* v = std::getenv("SLENDER_PIN_GUARD");
                return v == nullptr ? 1 : std::atoi(v);
            }();
            pin_guard_val = guard;
            uint64_t avail_now = 0;
            numa.init(offsets, n_expert_, layer_blob_bytes_, role_bytes_);   // SLENDER_NUMA_SPLIT: placed by the paced loop
            if (numa.place) {
                drop_file_cache();
                numa.free_after = NumaComplementPlacement::node_free();
                std::fprintf(stderr, "FileExpertSource: NUMA placement: the model files' cached pages were released; "
                                     "free after the drop: %s\n",
                             NumaComplementPlacement::free_text(numa.free_after).c_str());
                numa.check_room(pace_reserve / 2);
                if (guard == 0)
                    std::fprintf(stderr, "FileExpertSource: SLENDER_PIN_GUARD=0 overridden: NUMA placement needs the "
                                         "paced path\n");
            }
            if (guard == 2 || numa.place) {
                paced = true;
                low_avail_guard = (guard != 0);
                std::fprintf(stderr, "FileExpertSource: %s: page-locking the complement in steps\n",
                             guard == 2 ? "SLENDER_PIN_GUARD=2" : "SLENDER_NUMA_SPLIT");
            } else if (guard != 0 && available_memory_bytes(avail_now) &&
                       detail::pin_depends_on_reclaim(avail_now, bytes, pace_reserve)) {
                low_avail_guard = true;
                paced = true;
                std::fprintf(stderr, "FileExpertSource: %.2f GiB available RAM for a %.2f GiB page-locked complement "
                                     "(reserve %.2f GiB): page-locking in steps and releasing copied layers after copy (#1250)\n",
                             (double) avail_now / 1073741824.0, (double) bytes / 1073741824.0,
                             (double) pace_reserve / 1073741824.0);
            }
        } else if (slender::kernels::cpu::active_numa_split().on && !slender::kernels::cpu::active_numa_split().test) {
            std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement FAILED: the complement is not page-locked, "
                                 "nothing placed\n");
        }
#endif
        constexpr uint64_t kPostComplementPinReserve = 2ull << 30;
        constexpr uint64_t kPinCapGranularity = 256ull << 20;
        const bool partial_on = [] {
            const char* v = std::getenv("SLENDER_PARTIAL_PIN");
            return v == nullptr || v[0] == '\0' ? true : std::atoi(v) != 0;
        }();
        bool explicit_pin_cap = false;
        uint64_t pin_cap = 24ull << 30;
        {
            const char* v = std::getenv("SLENDER_PARTIAL_PIN_GIB");
            const bool is_auto = v == nullptr || v[0] == '\0' ||
                                 std::strcmp(v, "auto") == 0 || std::strcmp(v, "AUTO") == 0;
            if (!is_auto) {
                char* end = nullptr;
                const double g = std::strtod(v, &end);
                if (end != v && g >= 0.0) {
                    explicit_pin_cap = true;
                    pin_cap = (uint64_t) (g * 1073741824.0);
                }
            }
        }
        const uint64_t kv_host_bytes = kv_host_cur;
        const uint64_t kv_host_total_bytes = kv_host_capped_total;
#if defined(_WIN32)
        std::string auto_pin_why;
#endif
        if (pin && !explicit_pin_cap) {
#if defined(_WIN32)
            // WDDM-aware auto hybrid partial-pin: query DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL AFTER KV host copies
            // are already pinned, then subtract capped lazy KV growth + 2.0 GiB post-complement pinned reserve
            // (prefill stager ring + refill pinned lanes + exchanges + verify scratch), clamped to 256 MiB multiples.
            uint64_t auto_pin_cap = pin_cap;
            int dev = 0;
            cudaDeviceProp prop{};
            uint64_t dxgi_budget = 0, dxgi_usage = 0;
            std::string dxgi_err = "no CUDA device properties";
            if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                slender::platform::gpu_shared_memory_budget(prop.luid, dxgi_budget, dxgi_usage, dxgi_err)) {
                const uint64_t avail_wddm = dxgi_budget > dxgi_usage ? dxgi_budget - dxgi_usage : 0;
                const uint64_t wddm_deduct = kPostComplementPinReserve + kv_lazy_reserve;
                uint64_t cap = avail_wddm > wddm_deduct ? avail_wddm - wddm_deduct : 0;
                cap = (cap / kPinCapGranularity) * kPinCapGranularity;
                auto_pin_cap = cap;
                char why_buf[256];
                std::snprintf(why_buf, sizeof why_buf,
                              "WDDM non-local budget %.2f GiB - %.2f GiB in use (KV %.2f + %.2f GiB lazy%s) - 2.00 GiB reserve",
                              (double) dxgi_budget / 1073741824.0, (double) dxgi_usage / 1073741824.0,
                              (double) kv_host_bytes / 1073741824.0, (double) kv_lazy_reserve / 1073741824.0,
                              kv_lazy_reserve < kv_lazy_uncommitted ? " capped" : "");
                auto_pin_why = why_buf;
            } else {
                (void) cudaGetLastError();
                const uint64_t ram = total_ram_bytes;
                if (ram > 0) {
                    const uint64_t half_ram = ram / 2;
                    const uint64_t deduct = kv_host_total_bytes + kPostComplementPinReserve + (2ull << 30);
                    uint64_t cap = half_ram > deduct ? half_ram - deduct : 0;
                    cap = (cap / kPinCapGranularity) * kPinCapGranularity;
                    auto_pin_cap = cap;
                    char why_buf[256];
                    std::snprintf(why_buf, sizeof why_buf,
                                  "%s; fallback RAM/2 %.2f GiB - %.2f GiB KV host ceiling - 4.00 GiB reserve",
                                  dxgi_err.c_str(), (double) half_ram / 1073741824.0,
                                  (double) kv_host_total_bytes / 1073741824.0);
                    auto_pin_why = why_buf;
                }
            }
            pin_cap = auto_pin_cap;
#else
            // Linux / POSIX: keep existing paced pinning path; compute auto_pin_cap guarding against
            // available RAM (minus capped lazy KV) and capped KV host ceiling + 2.0 GiB reserve.
            uint64_t avail_ram = 0;
            const uint64_t total_ram = total_ram_bytes;
            uint64_t cap = std::numeric_limits<uint64_t>::max();
            if (available_memory_bytes(avail_ram)) {
                const uint64_t avail_deduct = kPostComplementPinReserve + kv_lazy_reserve;
                const uint64_t avail_cap = avail_ram > avail_deduct ? avail_ram - avail_deduct : 0;
                cap = (std::min)(cap, avail_cap);
            }
            if (total_ram > 0) {
                const uint64_t kv_deduct = kv_host_total_bytes + kPostComplementPinReserve;
                const uint64_t total_cap = total_ram > kv_deduct ? total_ram - kv_deduct : 0;
                cap = (std::min)(cap, total_cap);
            }
            if (cap != std::numeric_limits<uint64_t>::max()) {
                const uint64_t auto_pin_cap = (cap / kPinCapGranularity) * kPinCapGranularity;
                pin_cap = auto_pin_cap;
            }
#endif
        } else if (pin && explicit_pin_cap) {
#if !defined(_WIN32)
            const uint64_t total_ram = total_ram_bytes;
            uint64_t safe_cap = pin_cap;
            if (total_ram > 0) {
                const uint64_t kv_deduct = kv_host_total_bytes + kPostComplementPinReserve;
                const uint64_t total_cap = total_ram > kv_deduct ? total_ram - kv_deduct : 0;
                safe_cap = (std::min)(safe_cap, total_cap);
            }
            uint64_t avail_ram = 0;
            if (available_memory_bytes(avail_ram)) {
                const uint64_t avail_deduct = kPostComplementPinReserve + kv_lazy_reserve;
                const uint64_t avail_cap = avail_ram > avail_deduct ? avail_ram - avail_deduct : 0;
                safe_cap = (std::min)(safe_cap, avail_cap);
            }
            if (safe_cap < pin_cap) {
                safe_cap = (safe_cap / kPinCapGranularity) * kPinCapGranularity;
                std::fprintf(stderr, "FileExpertSource: clamping SLENDER_PARTIAL_PIN_GIB %.2f -> %.2f GiB to guard "
                                     "%.2f GiB KV host ceiling + 2.00 GiB reserve\n",
                             (double) pin_cap / 1073741824.0, (double) safe_cap / 1073741824.0,
                             (double) kv_host_total_bytes / 1073741824.0);
                pin_cap = safe_cap;
            }
#endif
        }
        bool skip_full_pin = false;
#if defined(_WIN32)
        if (pin && partial_on && bytes > pin_cap) {
            // Skip the doomed full cudaHostAlloc(bytes) call on Windows (which triggers a multi-second WDDM thrash
            // before failing) and go straight to the hybrid page-aligned allocation + prefix register + RAM tail lock.
            skip_full_pin = true;
            char skip_buf[320];
            std::snprintf(skip_buf, sizeof skip_buf,
                          "WDDM hybrid partial-pin: skipping full %.2f GiB cudaHostAlloc (%s %.2f GiB%s%s)",
                          (double) bytes / 1073741824.0,
                          explicit_pin_cap ? "SLENDER_PARTIAL_PIN_GIB" : "auto pin cap",
                          (double) pin_cap / 1073741824.0,
                          auto_pin_why.empty() ? "" : ": ", auto_pin_why.c_str());
            note = skip_buf;
            std::fprintf(stderr, "FileExpertSource: %s\n", skip_buf);
            std::fflush(stderr);
        }
#endif
        if (pin && !paced && !skip_full_pin) {
            if (is_cancelled()) { err = "cancelled"; return false; }
            const cudaError_t allocated = cudaHostAlloc(&arena, (size_t) bytes,
                                                         cudaHostAllocMapped | cudaHostAllocPortable);
            if (allocated == cudaSuccess) {
                void* alias = nullptr;
                const cudaError_t aliased = cudaHostGetDevicePointer(&alias, arena, 0);
                if (aliased == cudaSuccess && alias != nullptr) {
                    device = (const uint8_t*) alias;
                    pinned_ok = true;
                    note = "page-locked and mapped";
                } else {
                    note = std::string("no device alias (") + cudaGetErrorString(aliased) + ")";
                    (void) cudaGetLastError();
                    (void) cudaFreeHost(arena);
                    arena = nullptr;
                }
            } else {
                // Refused (the driver's page-locked limit): the same bytes in ordinary memory, locked in the working
                // set instead, as the arena does - resident either way, only copied by the CPU instead of by DMA.
                note = std::string("page-locking refused (") + cudaGetErrorString(allocated) + ")";
                (void) cudaGetLastError();
                arena = nullptr;
            }
            if (is_cancelled()) { err = "cancelled"; release(); return false; }
        }
        if (arena == nullptr) {
            if (!note.empty() && !skip_full_pin) {
                std::fprintf(stderr, "FileExpertSource: %s; trying pageable memory\n", note.c_str());
                log_complement_memory("before pageable allocation", bytes);
                std::fflush(stderr);
            }
            errno = 0;
            // Always page-align host complement arenas (4 KiB): required for clean cudaHostRegister prefix
            // boundaries and VirtualLock/mlock RAM tail locking. Freed with _aligned_free on Windows / std::free elsewhere.
            constexpr uint64_t kPage = 4096;
            const uint64_t alloc_bytes = (bytes + kPage - 1) / kPage * kPage;
#if defined(_WIN32)
            arena = _aligned_malloc((size_t) alloc_bytes, (size_t) kPage);
            if (arena != nullptr && pin && !paced && alloc_bytes >= (64ull << 20)) {
                // Pre-touch 4 KiB pages across 8 threads so Windows commits physical pages in parallel (~0.2 s)
                // instead of serial single-threaded faults inside cudaHostRegister + VirtualLock.
                const auto touch_t0 = std::chrono::steady_clock::now();
                constexpr unsigned kTouchThr = 8;
                const uint64_t total_pages = alloc_bytes / kPage;
                const uint64_t per_thr = (total_pages + kTouchThr - 1) / kTouchThr;
                std::vector<std::thread> tpool;
                tpool.reserve(kTouchThr - 1);
                auto touch_fn = [&](unsigned tid) {
                    const uint64_t p0 = tid * per_thr;
                    const uint64_t p1 = (std::min)(total_pages, p0 + per_thr);
                    volatile uint8_t* p = (volatile uint8_t*) arena;
                    for (uint64_t pg = p0; pg < p1; ++pg) p[pg * kPage] = 0;
                };
                for (unsigned t = 1; t < kTouchThr; ++t) tpool.emplace_back(touch_fn, t);
                touch_fn(0);
                for (auto& th : tpool) th.join();
                if (std::getenv("SLENDER_TRACE") != nullptr)
                    std::fprintf(stderr, "slender trace: parallel pre-touch of %.2f GiB in %.2f s\n",
                                 (double) alloc_bytes / 1073741824.0,
                                 std::chrono::duration<double>(std::chrono::steady_clock::now() - touch_t0).count());
            }
#else
            {
                void* aligned = nullptr;
                const int rc = posix_memalign(&aligned, (size_t) kPage, (size_t) alloc_bytes);
                if (rc == 0) arena = aligned;
                else errno = rc;
            }
#endif
#if defined(__linux__)
            // SLENDER_NUMA_SPLIT: a 2 MiB huge page would put several slices on its toucher's node, so the arena
            // takes 4 KiB pages (one call, no VMA split)
            if (paced && arena != nullptr && numa.place) {
                if (madvise(arena, (size_t) alloc_bytes, MADV_NOHUGEPAGE) != 0)
                    std::fprintf(stderr, "FileExpertSource: WARNING: madvise(MADV_NOHUGEPAGE) on the complement "
                                         "failed (errno %d)\n", errno);
            }
#endif
            if (arena == nullptr) {
                const int allocation_errno = errno;
                err = "FileExpertSource: pageable resident complement allocation failed (alloc errno " +
                      std::to_string(allocation_errno) + ": " + std::strerror(allocation_errno) + ")";
                if (!note.empty()) err += "; " + note;
                log_complement_memory("after pageable allocation failure", bytes);
                return false;
            }
            if (pin) {
                // CS-T, a RAM budget: its bytes are in profile order, hottest first, so the driver is asked to
                // register the largest prefix it takes (from pin_cap down in 1 GiB steps).  Those experts can be
                // read by the GPU over PCIe (--pcie-frac) and copied by DMA; only the rest is locked in the working
                // set (the registered prefix is page-locked by the driver already - locking it twice made the next
                // device allocation fail).
                if (paced) {
                    // #1250: the pages are taken in 1 GiB steps by ordinary page faults (which reclaim file cache as
                    // they need to), each only while the RAM available (the cgroup's room included) stays above the
                    // reserve; then the pages that are there are page-locked in ONE registration (nothing is
                    // allocated then, the driver only pins them), so a blob never straddles two registrations.  The
                    // hottest experts come first in the arena: they are the pinned ones; the rest is locked pageable
                    // memory, as when the driver refuses the page-locking.
                    constexpr uint64_t kStep = 1ull << 30;
                    uint64_t pace_limit = bytes;
                    if (explicit_pin_cap) pace_limit = std::min(pace_limit, pin_cap);
                    if (kv_host_bytes > 0) {
                        const uint64_t total_ram = slender::platform::total_physical_memory();
                        if (total_ram > 0) {
                            const uint64_t kv_deduct = kv_host_bytes + kPostComplementPinReserve;
                            const uint64_t total_cap = total_ram > kv_deduct ? total_ram - kv_deduct : 0;
                            pace_limit = std::min(pace_limit, total_cap);
                        }
                    }
                    uint64_t got = 0;
                    const char* stop = nullptr;
                    while (got < bytes) {
                        if (is_cancelled()) { err = "cancelled"; release(); return false; }
                        if (got >= pace_limit) {
                            stop = explicit_pin_cap ? "SLENDER_PARTIAL_PIN_GIB cap reached"
                                                    : "KV host + 2 GiB pinned reserve";
                            break;
                        }
                        const uint64_t step = (std::min<uint64_t>)(kStep, pace_limit - got);
                        uint64_t avail_now = 0;
                        if (!available_memory_bytes(avail_now) || !detail::pin_step_fits(avail_now, step, pace_reserve)) {
                            stop = "the RAM left would fall under the reserve";
                            break;
                        }
#if defined(__linux__)
                        if (numa.place) numa.touch_step((uint8_t*) arena, got, got + step);   // slices on their nodes
                        else
#endif
                        {
                            // Multi-threaded page touch across up to 8 threads for faster fault-in.
                            const unsigned hw = std::thread::hardware_concurrency();
                            const size_t nt = (std::min<size_t>)(8u, (std::max<size_t>)(1u, hw > 0 ? (size_t) hw / 2 : 4u));
                            const uint64_t pages = (step + kPage - 1) / kPage;
                            auto touch_range = [&](size_t tid) {
                                const uint64_t p0 = pages * (uint64_t) tid / (uint64_t) nt;
                                const uint64_t p1 = pages * (uint64_t) (tid + 1) / (uint64_t) nt;
                                volatile uint8_t* ptr = (volatile uint8_t*) arena;
                                for (uint64_t p = p0; p < p1; ++p) {
                                    const uint64_t at = got + p * kPage;
                                    if (at < got + step) ptr[at] = 0;
                                }
                            };
                            std::vector<std::thread> tpool;
                            for (size_t tid = 1; tid < nt; ++tid) tpool.emplace_back(touch_range, tid);
                            touch_range(0);
                            for (auto& th : tpool) th.join();
                        }
                        got += step;
                    }
                    if (is_cancelled()) { err = "cancelled"; release(); return false; }
                    // cut at an expert boundary: a blob that runs past the registered range would be refused by a
                    // cudaMemcpyAsync as not page-locked
                    uint64_t w = got;
                    for (size_t i = 0; i < offsets.size() && w < bytes; ++i) {
                        if (offsets[i] == kNoComplement) continue;
                        const uint64_t b = expert_blob_bytes((int64_t) (i / (size_t) n_expert_), (int64_t) (i % (size_t) n_expert_));
                        if (offsets[i] < got && offsets[i] + b > got) { w = offsets[i]; break; }
                    }
                    if (w > 0) {
                        void* alias = nullptr;
                        std::string alias_why;
                        if (slender::core::win_hip_register_safe(
                                arena, w, cudaHostRegisterMapped | cudaHostRegisterPortable,
                                alias_claims, &alias_why, &alias) == cudaSuccess) {
                            device = (const uint8_t*) alias;
                            partial_pin = w;
                        } else {
                            (void) cudaGetLastError();
                            if (!alias_why.empty()) {
                                note += (note.empty() ? "" : "; ") + ("left unregistered: " + alias_why + " (#3431)");
                                if (stop == nullptr) stop = "GPU alias collision (#3431)";
                            } else if (stop == nullptr) {
                                stop = "the driver refused to page-lock it";
                            }
                        }
                    }
                    lock_off = partial_pin > 0 ? std::min<uint64_t>(bytes, (partial_pin + kPage - 1) & ~(kPage - 1)) : 0;
                    char msg[240];
                    if (stop != nullptr)
                        std::snprintf(msg, sizeof msg, "WARNING: only %.2f of %.2f GiB could be page-locked (%s); the rest is "
                                      "resident but pageable, so its copies to the GPU go through the CPU (#1250)",
                                      (double) partial_pin / 1073741824.0, (double) bytes / 1073741824.0, stop);
                    else
                        std::snprintf(msg, sizeof msg, "%.2f GiB page-locked after taking the pages in steps",
                                      (double) partial_pin / 1073741824.0);
                    note += std::string(note.empty() ? "" : "; ") + msg;
                    if (stop != nullptr) std::fprintf(stderr, "FileExpertSource: %s\n", msg);
#if defined(__linux__)
                    // judged on the final state: registered pages no longer move; before the copy fills them
                    if (numa.place) numa.report((const uint8_t*) arena, got, partial_pin, bytes, stop);
#endif
                } else if (partial_on) {
                    const uint64_t step = 1ull << 30;   // 1 GiB step-down recovers up to +1 GiB on tight 32 GB machines
                    const uint64_t start_want = std::min(bytes, pin_cap);
                    const uint64_t min_want = std::min<uint64_t>(step, start_want);
                    for (uint64_t want = start_want; want >= min_want && want > 0;
                         want = want > step ? want - step : 0) {
                        // cut at an expert boundary: a blob that started inside the registered range and ran past it
                        // would be taken as page-locked by a cudaMemcpyAsync and refused ("adaptive refill failed")
                        uint64_t w = want;
                        for (size_t i = 0; i < offsets.size(); ++i) {
                            if (offsets[i] == kNoComplement) continue;
                            const uint64_t b = expert_blob_bytes((int64_t) (i / (size_t) n_expert_), (int64_t) (i % (size_t) n_expert_));
                            if (offsets[i] < want && offsets[i] + b > want) { w = offsets[i]; break; }
                        }
                        if (w == 0) break;
                        void* alias = nullptr;
                        std::string alias_why;
                        if (slender::core::win_hip_register_safe(
                                arena, w, cudaHostRegisterMapped | cudaHostRegisterPortable,
                                alias_claims, &alias_why, &alias) == cudaSuccess) {
                            device = (const uint8_t*) alias;
                            partial_pin = w;
                            break;
                        }
                        (void) cudaGetLastError();
                        if (!alias_why.empty())
                            note += (note.empty() ? "" : "; ") + ("left unregistered: " + alias_why + " (#3431)");
                        if (want <= step) break;
                    }
                    char msg[160];
                    std::snprintf(msg, sizeof msg, "%.2f GiB of it registered for the GPU%s",
                                  (double) partial_pin / 1073741824.0, budget_bytes > 0 ? " (the hottest)" : "");
                    note += (note.empty() ? "" : "; ") + std::string(msg);
                }
                if (!paced)
                    lock_off = partial_pin > 0 ? std::min<uint64_t>(bytes, (partial_pin + kPage - 1) & ~(kPage - 1)) : 0;
                // Lock the non-pinned RAM tail immediately after cudaHostRegister so Linux cannot page out
                // the cold RAM experts when the user switches apps. On Windows WDDM with bounded host
                // registration / hybrid partial-pin, leave the unregistered tail pageable (matching basalt) so
                // working-set locks do not compete with the shared adapter pool or emit error 1314 warnings.
#if defined(_WIN32)
                const bool skip_win_tail_lock = partial_on && [] {
                    const char* v = std::getenv("SLENDER_WIN_LOCK_TAIL");
                    return v != nullptr && v[0] == '0';
                }();
                if (lock_off < bytes && skip_win_tail_lock) {
                    locked = 0;
                    note += (note.empty() ? "" : "; ") + std::string("unregistered tail kept pageable (SLENDER_WIN_LOCK_TAIL=0)");
                } else
#endif
                {
                    const slender::platform::LockResult lr =
                        lock_off < bytes ? slender::platform::lock_resident((uint8_t*) arena + lock_off, bytes - lock_off)
                                         : slender::platform::LockResult{true, 0, ""};
                    locked = lr.locked_bytes;
#if defined(_WIN32)
                    const bool priv_1314 = partial_on && !lr.ok && lr.note.find("error 1314") != std::string::npos;
                    if (priv_1314) {
                        note += (note.empty() ? "" : "; ") + std::string("unregistered tail pageable (WDDM: no working-set privilege)");
                    } else
#endif
                    {
                        if (!lr.note.empty()) note += (note.empty() ? "" : "; ") + lr.note;
                        if (lock_off < bytes && (!lr.ok || lr.locked_bytes < bytes - lock_off)) {
#if defined(_WIN32)
                            std::fprintf(stderr, "FileExpertSource: WARNING: locked only %.2f of %.2f GiB RAM tail (%s); "
                                                 "run `powershell -ExecutionPolicy Bypass -File tools\\windows\\prep_ram.ps1` "
                                                 "to free standby RAM without closing apps\n",
                                         (double) lr.locked_bytes / 1073741824.0, (double) (bytes - lock_off) / 1073741824.0,
                                         lr.note.c_str());
#else
                            std::fprintf(stderr, "FileExpertSource: WARNING: could not lock %.2f GiB RAM tail (%s); "
                                                 "run `ulimit -l unlimited` so cold RAM experts stay resident\n",
                                         (double) (bytes - lock_off) / 1073741824.0, lr.note.c_str());
#endif
                        }
                    }
                }
            }
        }
        host = (const uint8_t*) arena;
    }

    // Copied layer by layer on a few threads: the page faults of the mapped file are the cost, and they overlap.
#if !defined(_WIN32)
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        err = "FileExpertSource: cannot determine page size for mapped-page release";
        release();
        return false;
    }
#endif
    std::atomic<int64_t> next_layer{0}, layers_done{0};
    std::atomic<uint64_t> copied{0};
    std::atomic<bool> failed{false};
    std::mutex fail_mu;
    const auto copy_t0 = std::chrono::steady_clock::now();
    std::string fail_msg;
    auto fail = [&](const std::string& m) {
        std::lock_guard<std::mutex> lock(fail_mu);
        if (fail_msg.empty()) fail_msg = m;
        failed.store(true);
    };
    auto worker = [&]() {
        for (;;) {
            if (is_cancelled() || failed.load()) return;
            const int64_t layer = next_layer.fetch_add(1);
            if (layer >= n_layers_ || failed.load() || is_cancelled()) return;
            std::vector<Fill> batch;   // #286, unbuffered: up to 256 aligned in-place blobs (or 32 MiB bounce) per batch
            uint64_t batch_bounce_bytes = 0;
            auto flush = [&]() {
                if (batch.empty()) return true;
                if (is_cancelled()) return false;
                bool ok = read_direct(batch.data(), batch.size());
                for (size_t i = 0; !ok && i < batch.size(); ++i)
                    if (!copy_from_files(batch[i].layer, batch[i].e, batch[i].dst)) return false;
                uint64_t bsum = 0;
                for (const Fill& bf : batch) bsum += expert_blob_bytes(bf.layer, bf.e);
                copied.fetch_add(bsum);
                batch.clear();
                batch_bounce_bytes = 0;
                return true;
            };
#if defined(__linux__)
            // GGUF shards in place: use pread() instead of faulting through the mmap view so copying the
            // 10-18 GiB complement adds ZERO file-backed PTEs to process Peak RSS (warm OS page cache is
            // still read at full memory bandwidth without double-residing the GGUF shard in RSS).
            const bool use_gguf_pread = direct_.empty() && !role_ptr_.empty() && !maps_.empty();
#else
            const bool use_gguf_pread = false;
#endif
            if (direct_.empty()) {
#if defined(__linux__)
                if (use_gguf_pread) {
                    for (int r = 0; r < 3; ++r) {
                        const size_t ri = (size_t) (3 * layer + r);
                        if (ri >= role_file_.size() || ri >= role_ptr_.size() || ri >= role_bytes_.size()) continue;
                        const size_t fi = (size_t) role_file_[ri];
                        if (fi >= maps_.size() || maps_[fi].closed || maps_[fi].fd < 0 ||
                            maps_[fi].base == nullptr || role_ptr_[ri] == nullptr) continue;
                        const uint64_t role_off = (uint64_t) (role_ptr_[ri] - maps_[fi].base);
                        const uint64_t role_len = (uint64_t) n_expert_ * role_bytes_[ri];
                        if (role_len > 0)
                            (void) posix_fadvise(maps_[fi].fd, (off_t) role_off, (off_t) role_len, POSIX_FADV_WILLNEED);
                    }
                } else
#endif
                {   // mapped reads: ask for the layer's blobs before copying them
                    std::vector<std::pair<int32_t, int32_t>> ahead;
                    for (int64_t expert = 0; expert < n_expert_; ++expert)
                        if (offsets[(size_t) layer * (size_t) n_expert_ + (size_t) expert] != kNoComplement)
                            ahead.emplace_back((int32_t) layer, (int32_t) expert);
                    (void) advise_pairs(ahead.data(), (int64_t) ahead.size());
                }
            }
            for (int64_t expert = 0; expert < n_expert_; ++expert) {
                if (is_cancelled()) return;
                const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
                const uint64_t offset = offsets[index];
                if (offset == kNoComplement) continue;
                const uint64_t blob_bytes = expert_blob_bytes(layer, expert);
                if (offset > bytes || blob_bytes > bytes - offset) {
                    fail("FileExpertSource: invalid blob bounds while building the cache complement");
                    return;
                }
                uint8_t* dst = (uint8_t*) host + (size_t) offset;
                if (!direct_.empty()) {
                    const bool aligned_in_place =
                        role_ptr_.empty() && (expert_file_offset(layer, expert) % 4096 == 0) &&
                        (((uintptr_t) dst) % 4096 == 0) && (blob_bytes % 4096 == 0);
                    if (!aligned_in_place) batch_bounce_bytes += blob_bytes;
                    batch.push_back({0, layer, expert, dst});
                    if ((batch.size() == 256 || batch_bounce_bytes >= (32ull << 20)) && !flush()) {
                        if (is_cancelled()) return;
                        fail("FileExpertSource: an expert could not be read while building the cache complement");
                        return;
                    }
                    continue;
                }
                bool copied_ok = false;
#if defined(__linux__)
                if (use_gguf_pread) {
                    uint64_t at = 0;
                    bool all_ok = true;
                    for (int r = 0; r < 3; ++r) {
                        const size_t ri = (size_t) (3 * layer + r);
                        if (ri >= role_file_.size() || ri >= role_ptr_.size() || ri >= role_bytes_.size()) {
                            all_ok = false;
                            break;
                        }
                        const uint64_t per = role_bytes_[ri];
                        if (per == 0) continue;
                        const size_t fi = (size_t) role_file_[ri];
                        if (fi >= maps_.size() || maps_[fi].closed || maps_[fi].fd < 0 ||
                            maps_[fi].base == nullptr || role_ptr_[ri] == nullptr || at + per > blob_bytes) {
                            all_ok = false;
                            break;
                        }
                        const uint64_t off_in_file =
                            (uint64_t) (role_ptr_[ri] - maps_[fi].base) + (uint64_t) expert * per;
                        if (!pread_full(maps_[fi].fd, dst + at, per, off_in_file)) {
                            all_ok = false;
                            break;
                        }
                        at += per;
                    }
                    copied_ok = all_ok && (at == blob_bytes);
                }
#endif
                if (!copied_ok && !copy_from_files(layer, expert, dst)) {
                    fail("FileExpertSource: invalid blob bounds while building the cache complement");
                    return;
                }
                copied.fetch_add(blob_bytes);
            }
            if (!flush()) {
                if (is_cancelled()) return;
                fail("FileExpertSource: an expert could not be read while building the cache complement");
                return;
            }
#if !defined(_WIN32)
            if (!bg_mode && role_ptr_.empty()) {   // experts.bin: release layer's cached pages AFTER copying it
                const uint64_t layer_offset = layer_offsets_[(size_t) layer];
                const uint64_t layer_bytes = slender::kernels::cpu::expert_layout().layer_total_bytes(layer);
                const uint64_t layer_end = layer_offset + layer_bytes;
                const uint64_t page = (uint64_t) page_size;
                const uint64_t advice_start = layer_offset - layer_offset % page;
                const uint64_t end_remainder = layer_end % page;
                const uint64_t extra = end_remainder == 0 ? 0 : page - end_remainder;
                const uint64_t advice_end = extra > mapped_bytes_ - layer_end ? mapped_bytes_ : layer_end + extra;
                if (advice_end > advice_start &&
                    madvise((void*) (base_ + (size_t) advice_start), (size_t) (advice_end - advice_start), MADV_DONTNEED) != 0) {
                    fail("FileExpertSource: madvise could not release mapped expert layer " + std::to_string(layer));
                    return;
                }
#if !defined(__APPLE__)   // macOS has no posix_fadvise; the madvise above already released the mapping
                if (posix_fadvise(fd_, (off_t) layer_offset, (off_t) layer_bytes, POSIX_FADV_DONTNEED) != 0) {
                    fail("FileExpertSource: posix_fadvise could not release expert layer " + std::to_string(layer));
                    return;
                }
#endif
            } else if (!bg_mode && !role_ptr_.empty()) {
                // GGUF shards in place: drop any faulted process PTEs for this layer's roles (preserves warm OS page
                // cache while keeping process RSS strictly bounded to the complement), and under low available RAM
                // also release the kernel page cache via posix_fadvise.
                const uint64_t page = (uint64_t) page_size;
#if defined(__linux__)
                uint64_t av_cur = 0;
                const bool need_trim = pin_guard_val != 0 &&
                                       (low_avail_guard || (available_memory_bytes(av_cur) && av_cur < pace_reserve));
#endif
                for (int r = 0; r < 3; ++r) {
                    const size_t ri = (size_t) (3 * layer + r);
                    if (ri >= role_file_.size() || ri >= role_ptr_.size() || ri >= role_bytes_.size()) continue;
                    const size_t fi = (size_t) role_file_[ri];
                    if (fi >= maps_.size() || maps_[fi].closed || maps_[fi].base == nullptr || role_ptr_[ri] == nullptr) continue;
                    const uint64_t role_off = (uint64_t) (role_ptr_[ri] - maps_[fi].base);
                    const uint64_t role_len = (uint64_t) n_expert_ * role_bytes_[ri];
                    if (role_len == 0) continue;
                    const uint64_t role_end = role_off + role_len;
                    const uint64_t adv_start = role_off - role_off % page;
                    const uint64_t end_rem = role_end % page;
                    const uint64_t extra = end_rem == 0 ? 0 : page - end_rem;
                    const uint64_t adv_end = extra > maps_[fi].bytes - role_end ? maps_[fi].bytes : role_end + extra;
                    if (adv_end > adv_start)
                        (void) madvise((void*) (maps_[fi].base + (size_t) adv_start), (size_t) (adv_end - adv_start), MADV_DONTNEED);
#if defined(__linux__)
                    if (need_trim && maps_[fi].fd >= 0)
                        (void) posix_fadvise(maps_[fi].fd, (off_t) role_off, (off_t) role_len, POSIX_FADV_DONTNEED);
#endif
                }
            }
#endif
            const int64_t done = layers_done.fetch_add(1) + 1;
#if defined(_WIN32)
            // R5070: the copy reads through the mapped view, and Windows counts those file pages in this process's working
            // set, not as available: on the owner's 64 GB PC (8 GiB headroom asked for) available RAM fell to 0.9 GiB for
            // ~10 s during the copy.  Every 4 layers the mapped pages go to the standby list (VirtualUnlock on pages that
            // are not locked does exactly that; the same call runs once after the copy below).  No data changes.
            if (done % 4 == 0 && direct_.empty() && maps_.empty() && !unmapped_) (void) VirtualUnlock((LPVOID) base_, (SIZE_T) mapped_bytes_);
            if (done % 4 == 0 && direct_.empty()) for (const Map& m : maps_) if (!m.closed) (void) VirtualUnlock((LPVOID) m.base, (SIZE_T) m.bytes);
#endif
            if (done % 8 == 0 || done == n_layers_)
                std::fprintf(stderr, "FileExpertSource: copied cache complement through layer %lld/%lld (%.2f GiB, %.0f s)\n",
                             (long long) done, (long long) n_layers_, (double) copied.load() / 1073741824.0,
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - copy_t0).count());
        }
    };
    {
        const int threads = (int) std::max<int64_t>(1, std::min<int64_t>(6, n_layers_));
        std::vector<std::thread> pool;
        for (int i = 1; i < threads; ++i) pool.emplace_back(worker);
        worker();
        for (auto& t : pool) t.join();
    }
    std::fflush(stderr);
    if (is_cancelled()) {
        err = "cancelled";
        release();
        return false;
    }
    if (failed.load()) {
        err = fail_msg;
        release();
        return false;
    }
#if defined(_WIN32)
    // The mapped pages this process touched (the GPU cache's fill and this copy) leave its working set for the
    // standby list: VirtualUnlock on pages that are not locked does exactly that (it then reports ERROR_NOT_LOCKED).
    // Not with the view closed (begin_startup_unbuffered): its range may hold other memory by now.
    if (!bg_mode) {
        if (maps_.empty() && !unmapped_) (void) VirtualUnlock((LPVOID) base_, (SIZE_T) mapped_bytes_);
        for (const Map& m : maps_) if (!m.closed) (void) VirtualUnlock((LPVOID) m.base, (SIZE_T) m.bytes);
    }
#endif
    if (std::getenv("SLENDER_VERIFY_COMPLEMENT") != nullptr && host != nullptr && bytes > 0) {
        // tests: the copy's checksum (FNV-1a of each 1 GiB piece on its own thread, then of those), any reader
        constexpr uint64_t kPiece = 1ull << 30;
        const size_t pieces = (size_t) ((bytes + kPiece - 1) / kPiece);
        std::vector<uint64_t> ph(pieces, 0);
        std::atomic<size_t> next_piece{0};
        auto hash_work = [&] {
            for (size_t i; (i = next_piece.fetch_add(1)) < pieces;)
                ph[i] = fnv1a64(host + (size_t) (i * kPiece), std::min<uint64_t>(kPiece, bytes - i * kPiece));
        };
        std::vector<std::thread> hth;
        for (int t = 1; t < 8; ++t) hth.emplace_back(hash_work);
        hash_work();
        for (auto& t : hth) t.join();
        uint64_t h = fnv1a64((const uint8_t*) offsets.data(), (uint64_t) (offsets.size() * sizeof(uint64_t)));
        h = fnv1a64((const uint8_t*) ph.data(), (uint64_t) (ph.size() * sizeof(uint64_t)), h);
        std::fprintf(stderr, "FileExpertSource: cache complement checksum %016llx (%.2f GiB, its offsets included)\n",
                     (unsigned long long) h, (double) bytes / 1073741824.0);
    }

    if (bg_mode) {
        // Phase 1 complete: stash staged pageable buffer in bg_pending_ for main-thread idle commit_bg_complement().
        // Do NOT touch complement_* or flip complement_ready_ from the background thread!
        const double copy_elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - pin_t0).count();
        {
            std::lock_guard<std::mutex> lk(bg_mu_);
            bg_pending_.arena = arena;
            bg_pending_.bytes = bytes;
            bg_pending_.offsets = std::move(offsets);
            bg_pending_.want_pin = pin;
            bg_pending_.full_complement = full_complement;
            bg_pending_.through_padded = through_pad_chosen;
            bg_pending_.lent_slots = (lend ? n_slots - keep_from : budget_lent) + stage_lent;
            bg_pending_.lendable_all = lend ? n_slots - lend_from_slot : budget_lendable;
            bg_pending_.lend_kept = lend ? n_slots - keep_from : budget_lent;
            bg_pending_.lend_mode = lend;
            bg_pending_.stage_lent = stage_lent;
            bg_pending_.stage_lent_bytes = stage_lent_bytes;
            bg_pending_.headroom_bytes = headroom_bytes;
            bg_pending_.budget_bytes = budget_bytes;
            bg_pending_.additional_gpu_count = additional_gpu_pairs.size();
            bg_pending_.copy_elapsed_s = copy_elapsed_s;
            bg_pending_.valid = true;
        }
        arena = nullptr;   // ownership transferred to bg_pending_
        bg_complement_staged_.store(true, std::memory_order_release);
        std::fprintf(stderr,
                     "slenderengine: resident complement staged in background (%.2f GiB pageable, %.1f s; awaiting idle commit)\n",
                     (double) bytes / 1073741824.0, copy_elapsed_s);
        std::fflush(stderr);
        return true;
    }

    {
        std::lock_guard<std::mutex> lk(bg_mu_);
        complement_arena_ = arena;
        complement_host_ = host;
        complement_device_ = device;
        complement_bytes_ = bytes;
        complement_offsets_ = std::move(offsets);
        complement_pinned_ = (pinned_ok || partial_pin > 0) && bytes > 0;
        complement_pin_limit_ = pinned_ok ? bytes : partial_pin;
        complement_registered_ = !pinned_ok && partial_pin > 0;
        // a paced registration that covers the whole arena is as good as a cudaHostAlloc'd one
        complement_partial_ = complement_registered_ && !(paced && partial_pin >= bytes);
        complement_locked_ = locked;
        complement_lock_off_ = lock_off;
        complement_alias_claims_ = std::move(alias_claims);
        complement_lent_slots_ = lend ? n_slots - keep_from : budget_lent;   // a budget keeps its own tail of the region
        complement_lent_slots_ += stage_lent;   // and the split stages' regions: pairs the copy kept of them
        complement_full_ = full_complement;
        complement_ready_.store(true, std::memory_order_release);
        if (complement_pinned_ && complement_host_ != nullptr && complement_device_ != nullptr && complement_pin_limit_ > 0)
            slender::core::dma_register_host_range(complement_host_, complement_device_, (size_t) complement_pin_limit_);
    }
    const double pin_elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - pin_t0).count();
    std::fprintf(stderr, "FileExpertSource: %s cache complement ready: resident %.2f GiB, pinned %.2f GiB in %.1f s%s%s\n",
                 complement_pinned_ ? "mapped pinned" : pin ? "locked resident" : "pageable resident",
                 (double) resident_bytes() / 1073741824.0, (double) pinned_bytes() / 1073741824.0,
                 pin_elapsed_s, note.empty() ? "" : "; ", note.c_str());
    if (bg_mode) {
        std::fprintf(stderr, "slenderengine: resident complement ready (%.2f GiB resident, %.2f GiB pinned, %.1f s)\n",
                     (double) resident_bytes() / 1073741824.0, (double) pinned_bytes() / 1073741824.0,
                     pin_elapsed_s);
    }
    const int64_t lendable_all = lend ? n_slots - lend_from_slot : budget_lendable;   // 0: no lend region at all
    if (lendable_all > 0)
        std::fprintf(stderr, "FileExpertSource: %lld of the prompt path's %lld lendable slots keep their experts in RAM "
                             "too%s\n", (long long) (lend ? n_slots - keep_from : budget_lent), (long long) lendable_all,
                     (lend ? n_slots - keep_from : budget_lent) < lendable_all
                         ? " (the others are read from the file when lent: not enough RAM for them)" : "");
    if (lendable_all > 0 && (lend ? n_slots - keep_from : budget_lent) < lendable_all) {
        // #1389: below full coverage the uncovered experts are read from the pack during a long prompt (a 74K prompt
        // routes through nearly all experts, so the misses repeat). The reporter measured 18% uncovered = -26% prompt
        // speed on a gfx1100; short prompts barely touch them. A warning, not a refusal.
        const long long lendable = (long long) lendable_all;
        const long long missing = lendable - (long long) (lend ? n_slots - keep_from : budget_lent);
        std::fprintf(stderr, "FileExpertSource: WARNING: %lld of %lld lendable slots (%.0f%%) will read their experts from the pack "
                             "during a long prompt; expect a slower prompt read on 50K+ token prompts (one measurement: 18%% uncovered "
                             "cost 26%%). %s and restart; the line above should read N of N.\n", missing, lendable,
                     100.0 * (double) missing / (double) std::max<long long>(1, lendable),
                     lend ? "Free RAM or lower SLENDER_RESIDENT_HEADROOM_GIB (now the RAM left free at start)"
                          : "Raise --resident-budget-gib (the lend region comes after the ranked experts)");
    }
    if (!stage_lend_regions_.empty()) {
        int64_t offered = 0;
        for (const auto& region : stage_lend_regions_) offered += (int64_t) region.size();
        std::fprintf(stderr, "FileExpertSource: the split stages lend %lld slots to the prompt path: %lld keep "
                             "their experts in RAM too (%.2f GiB)%s\n",
                     (long long) offered, (long long) stage_lent, (double) stage_lent_bytes / 1073741824.0,
                     stage_lent < offered ? " (the rest are read from the file when lent: not enough RAM for them)" : "");
    }
    if (!additional_gpu_pairs.empty()) {
        std::fprintf(stderr, "FileExpertSource: %zu verified additional-GPU experts remain on the mmap fallback\n",
                     additional_gpu_pairs.size());
    }
    std::fflush(stderr);
    return true;
}

const uint8_t* FileExpertSource::resident_blob(size_t index) const {
    if (exchange_storage_.active()) return exchange_storage_.resident(index).host;
    if (lend_arrays_.empty())
        return detail::cache_complement_blob_or_fallback(index, complement_offsets_, complement_host_, nullptr);
    if (complement_host_ == nullptr || index >= complement_offsets_.size() || complement_offsets_[index] == kNoComplement)
        return nullptr;
    return place_host(complement_offsets_[index]);
}

// ---- DEC-KV-TAIL (SLENDER_KV_LEND=1): lent places in the K/V host copy's tails
uint8_t* FileExpertSource::place_host(uint64_t at) const {
    if (at < kLendBase) return (uint8_t*) complement_host_ + (size_t) at;
    const uint64_t v = at - kLendBase;
    return lend_arrays_[(size_t) (v / kLendStride)].anchor + (size_t) (v % kLendStride);
}

const uint8_t* FileExpertSource::place_dev(uint64_t at) const {
    if (at < kLendBase) return complement_device_ == nullptr ? nullptr : complement_device_ + (size_t) at;
    const uint64_t v = at - kLendBase;
    const LendArr& A = lend_arrays_[(size_t) (v / kLendStride)];
    return A.anchor_dev == nullptr ? nullptr : A.anchor_dev + (size_t) (v % kLendStride);
}

bool FileExpertSource::place_fits(uint64_t at, uint64_t bytes) const {
    if (at == kNoComplement) return false;
    if (at < kLendBase) return at <= complement_bytes_ && bytes <= complement_bytes_ - at;
    const uint64_t v = at - kLendBase;
    const size_t a = (size_t) (v / kLendStride);
    if (a >= lend_arrays_.size()) return false;
    const uint64_t off = v % kLendStride;
    const LendArr& A = lend_arrays_[a];
    return off >= A.lo && off <= A.hi && bytes <= A.hi - off;
}

bool FileExpertSource::kv_lend_setup(const std::vector<KvLendArray>& arrays, std::string& err) {
    err.clear();
    if (!complement_ready_ || complement_host_ == nullptr) err = "the RAM tier (--resident-budget-gib) is not ready";
    else if (!through_padded_) err = "it needs read-through's padded places (SLENDER_RAM_THROUGH=1)";
    else if (!role_ptr_.empty()) err = "not with the experts read from the GGUF shards in place";
    else if (exchange_storage_.active() || [] { const char* v = std::getenv("SLENDER_EXCHANGE_ROTATE"); return v != nullptr && std::strcmp(v, "1") == 0; }())
        err = "not with SLENDER_EXCHANGE_ROTATE";
    else if (fs_swap_.load(std::memory_order_acquire) != nullptr) err = "not with Foresight swaps";
    else if (arrays.empty()) err = "no streamed K/V host copy to lend from (--kv-resident, --kv int8)";
    else if (arrays.size() > (size_t) ((~0ull - kLendBase) / kLendStride)) err = "too many K/V arrays";
    if (!err.empty()) return false;
    std::vector<LendArr> out;
    int64_t blocks = -1;
    for (const KvLendArray& x : arrays) {
        if (x.host == nullptr || x.block_bytes == 0 || x.blocks <= 0 || (blocks >= 0 && x.blocks != blocks)) {
            err = "a K/V array without blocks, or arrays of different lengths";
            return false;
        }
        blocks = x.blocks;
        LendArr A;
        A.anchor = (uint8_t*) ((uintptr_t) x.host / 4096 * 4096);
        A.skew = (uint64_t) (x.host - A.anchor);
        A.anchor_dev = x.dev == nullptr ? nullptr : x.dev - A.skew;
        A.block_bytes = x.block_bytes;
        A.blocks = x.blocks;
        A.hi = (A.skew + (uint64_t) x.blocks * x.block_bytes) / 4096 * 4096;
        A.lo = A.hi;
        if (A.hi >= kLendStride) { err = "a K/V array over 256 GiB"; return false; }
        out.push_back(A);
    }
    lend_arrays_ = std::move(out);
    lend_blocks_ = blocks;
    lend_first_block_ = blocks;
    lend_places_.clear();
    lend_free_.assign((size_t) n_layers_, {});
    lend_count_.assign((size_t) n_layers_, 0);
    lend_weight_.assign((size_t) n_layers_, 0);
    for (size_t i = 0; i < complement_offsets_.size(); ++i)
        if (complement_offsets_[i] != kNoComplement) ++lend_weight_[i / (size_t) n_expert_];
    std::fprintf(stderr, "FileExpertSource: SLENDER_KV_LEND: %zu K/V arrays of %lld blocks can lend their tails to the RAM tier "
                         "(nothing lent until a request reserves its cells)\n", lend_arrays_.size(), (long long) blocks);
    return true;
}

int64_t FileExpertSource::kv_lend_set(int64_t first_block) {
    if (lend_arrays_.empty()) return 0;
    first_block = std::clamp<int64_t>(first_block, 0, lend_blocks_);
    const size_t na = lend_arrays_.size();
    std::vector<uint64_t> cut(na);
    for (size_t a = 0; a < na; ++a) {
        const LendArr& A = lend_arrays_[a];
        cut[a] = std::min(A.hi, (A.skew + (uint64_t) first_block * A.block_bytes + 4095) / 4096 * 4096);
    }
    auto arr_of = [&](uint64_t at) { return (size_t) ((at - kLendBase) / kLendStride); };
    auto off_of = [&](uint64_t at) { return (at - kLendBase) % kLendStride; };
    // 1. take back every place that starts below its array's cut: its expert drops to the SSD tier
    std::vector<LendPlace> keep, gone;
    keep.reserve(lend_places_.size());
    for (const LendPlace& p : lend_places_) {
        if (off_of(p.at) < cut[arr_of(p.at)]) { gone.push_back(p); --lend_count_[(size_t) p.layer]; }
        else keep.push_back(p);
    }
    int64_t dropped = 0;
    std::lock_guard<std::mutex> lk(stage_mu_);   // through_retarget edits the offsets and the free lists under it
    if (!gone.empty()) {
        std::sort(gone.begin(), gone.end(), [](const LendPlace& x, const LendPlace& y) { return x.at < y.at; });
        auto in_gone = [&](uint64_t at) {
            auto it = std::upper_bound(gone.begin(), gone.end(), at, [](uint64_t v, const LendPlace& p) { return v < p.at; });
            if (it == gone.begin()) return false;
            --it;
            return at < it->at + it->bytes;
        };
        auto ptr_in_gone = [&](const uint8_t* q) {
            for (const LendPlace& p : gone) {
                const uint8_t* h = place_host(p.at);
                if (q >= h && q < h + p.bytes) return true;
            }
            return false;
        };
        // the caller has drained every read (adapt round, background jobs, device): a stage entry or a landing that
        // still points into a place taken back would be a bug - it is cut loose here and said, never served
        int64_t loose = 0;
        for (size_t v = 0; v < stage_alias_.size(); ++v) {
            if (stage_alias_[v] == nullptr || !ptr_in_gone(stage_alias_[v])) continue;
            if (v < stage_key_.size() && stage_key_[v] >= 0) stage_of_.erase(stage_key_[v]);
            if (v < stage_key_.size()) stage_key_[v] = -1;
            stage_alias_[v] = nullptr;
            ++loose;
        }
        for (size_t v = 0; v < stage_land_i_.size() && v < stage_land_at_.size(); ++v)
            if (stage_land_i_[v] != SIZE_MAX && stage_land_at_[v] >= kLendBase && in_gone(stage_land_at_[v])) {
                stage_land_i_[v] = SIZE_MAX;
                ++loose;
            }
        if (loose > 0)
            std::fprintf(stderr, "slender kv lend: WARNING: %lld stage entries still pointed into places taken back (cut loose)\n",
                         (long long) loose);
        for (size_t i = 0; i < complement_offsets_.size(); ++i) {
            const uint64_t at = complement_offsets_[i];
            if (at != kNoComplement && at >= kLendBase && in_gone(at)) {
                complement_offsets_[i] = kNoComplement;
                note_alias_dirty(i);
                ++dropped;
            }
        }
        for (auto& fl : lend_free_) fl.erase(std::remove_if(fl.begin(), fl.end(), in_gone), fl.end());
        lend_places_.swap(keep);
    }
    // the lowest lent byte of every array: its lowest remaining place, or its end
    for (size_t a = 0; a < na; ++a) lend_arrays_[a].lo = lend_arrays_[a].hi;
    for (const LendPlace& p : lend_places_) {
        LendArr& A = lend_arrays_[arr_of(p.at)];
        A.lo = std::min(A.lo, off_of(p.at));
    }
    // 2. carve places down from the lowest lent byte to the cut, each for the layer least covered against its share
    int64_t carved = 0;
    for (size_t a = 0; a < na; ++a) {
        LendArr& A = lend_arrays_[a];
        for (;;) {
            int64_t best = -1;
            double best_cov = 0.0;
            for (int64_t l = 0; l < n_layers_; ++l) {
                if (lend_weight_[(size_t) l] <= 0) continue;
                const uint64_t psz = lend_place_bytes(l);
                if (A.lo < cut[a] + psz) continue;   // does not fit what is left of this array
                const double cov = (double) lend_count_[(size_t) l] / (double) lend_weight_[(size_t) l];
                if (best < 0 || cov < best_cov) { best = l; best_cov = cov; }
            }
            if (best < 0) break;
            const uint64_t psz = lend_place_bytes(best);
            A.lo -= psz;
            const uint64_t at = kLendBase + (uint64_t) a * kLendStride + A.lo;
            lend_places_.push_back({at, psz, (int32_t) best});
            lend_free_[(size_t) best].push_back(at);
            ++lend_count_[(size_t) best];
            ++carved;
        }
    }
    lend_first_block_ = first_block;
    lend_dropped_ += (uint64_t) dropped;
    if (!gone.empty() || carved > 0)
        std::fprintf(stderr, "slender kv lend: the K/V keeps %lld of %lld blocks; %zu places lent (%.2f GiB, %lld empty), %zu taken back "
                             "(%lld experts back to the SSD tier), %lld new\n", (long long) first_block, (long long) lend_blocks_,
                     lend_places_.size(), (double) kv_lend_bytes() / 1073741824.0, (long long) kv_lend_free(), gone.size(),
                     (long long) dropped, (long long) carved);
    return dropped;
}

uint64_t FileExpertSource::kv_lend_bytes() const {
    uint64_t b = 0;
    for (const LendPlace& p : lend_places_) b += p.bytes;
    return b;
}

int64_t FileExpertSource::kv_lend_free() const {
    int64_t n = 0;
    for (const auto& fl : lend_free_) n += (int64_t) fl.size();
    return n;
}

bool FileExpertSource::has_resident(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    return resident_blob(index) != nullptr;
}

bool FileExpertSource::reserve_exchanges(int64_t n, std::string& err, int64_t bounce) {
    err.clear();
    if (n <= xstage_cap_) return true;
    if (!staged_.empty()) { err = "FileExpertSource: exchange buffers are in use"; return false; }
    if (exchange_storage_.active()) {
        err = "FileExpertSource: reserve maximum exchange capacity before enabling rotation";
        return false; // the original exchange allocation can now contain live resident experts
    }
    uint64_t blob = 0;
    for (const uint64_t b : layer_blob_bytes_) blob = std::max(blob, b);
    if (blob == 0 || n <= 0) { err = "FileExpertSource: no expert geometry for the exchange buffers"; return false; }
    if (xstage_ != nullptr) {
        slender::core::dma_unregister_host_range(xstage_);
        if (xstage_pinned_) (void) cudaFreeHost(xstage_);
        else std::free(xstage_);
        xstage_ = nullptr;
        xstage_cap_ = 0;
    }
    if ((uint64_t)n > std::numeric_limits<size_t>::max() / blob) {
        err = "FileExpertSource: exchange allocation size overflow"; return false;
    }
    const char* rotate_env = std::getenv("SLENDER_EXCHANGE_ROTATE");
    const bool rotate_explicit = rotate_env != nullptr && rotate_env[0] != '\0';
    // Default ON on fully pinned/mapped resident complements (opt-out SLENDER_EXCHANGE_ROTATE=0), guarded against
    // partial pin, NUMA split, RAM read-through, and explicitly enabled incompatible features.
    const bool requested = rotate_explicit ? (std::strcmp(rotate_env, "0") != 0) : true;
    const bool auto_blocked = !rotate_explicit && ([] {
        const char* ra = std::getenv("SLENDER_RAM_ADAPT");
        if (ra != nullptr && std::atoi(ra) > 0) return true;
        const char* kv = std::getenv("SLENDER_KV_LEND");
        if (kv != nullptr && kv[0] == '1') return true;
        const char* aor = std::getenv("SLENDER_ADAPT_OVERLAP_RESIDENT");
        if (aor != nullptr && aor[0] == '1') return true;
        return false;
    }());
    // layers of several block sizes (a GGUF's mixed i-quants or mixed v8 per-expert tiers): spares of every distinct
    // per-expert blob size, see ExchangeStorage
    bounce = std::max<int64_t>(0, std::min(bounce, n));
    const bool is_mixed_exp = slender::kernels::cpu::expert_layout().mixed_experts;
    std::vector<uint64_t> distinct_sizes;
    if (is_mixed_exp && n_layers_ > 0 && n_expert_ > 0) {
        distinct_sizes.reserve((size_t) n_layers_ * 4u);
        for (int64_t l = 0; l < n_layers_; ++l)
            for (int64_t e = 0; e < n_expert_; ++e)
                distinct_sizes.push_back(expert_blob_bytes(l, e));
    }
    const std::vector<uint64_t>& class_sizes = is_mixed_exp && !distinct_sizes.empty() ? distinct_sizes : layer_blob_bytes_;
    const uint64_t rotate_total = detail::ExchangeStorage::exchange_slab_bytes_needed(class_sizes, (size_t) n, (size_t) bounce);
    const bool eligible = requested && !auto_blocked &&
                          rotate_total != 0 && rotate_total <= std::numeric_limits<size_t>::max() &&
                          complement_pinned_ && !complement_partial_ && !through_padded_ &&
                          !slender::kernels::cpu::active_numa_split().on &&
                          complement_host_ && complement_device_ && complement_bytes_ > 0;
    const size_t plain_total = (size_t) n * (size_t) blob;
    size_t total = eligible ? (size_t) rotate_total : plain_total;
    void* p = nullptr;
    if (cudaHostAlloc(&p, total, eligible ? cudaHostAllocMapped : cudaHostAllocDefault) == cudaSuccess && p != nullptr) {
        xstage_pinned_ = true;
    } else if (eligible && total > plain_total &&
               cudaHostAlloc(&p, plain_total, cudaHostAllocDefault) == cudaSuccess && p != nullptr) {
        (void) cudaGetLastError();
        total = plain_total;
        xstage_pinned_ = true;
    } else {
        (void) cudaGetLastError();
        total = plain_total;
        p = std::malloc(total);
        xstage_pinned_ = false;
        if (p == nullptr) { err = "FileExpertSource: cannot allocate the exchange buffers"; return false; }
    }
    xstage_ = (uint8_t*) p;
    xstage_cap_ = n;
    xstage_blob_ = blob;
    if (xstage_pinned_) {
        void* xd = nullptr;
        if (cudaHostGetDevicePointer(&xd, p, 0) == cudaSuccess && xd != nullptr)
            slender::core::dma_register_host_range(p, xd, total);
        else (void) cudaGetLastError();
    }
    if (requested && (rotate_explicit || eligible)) {
        std::string reason = "requires a fully mapped/pinned RAM complement";
        void* device = nullptr;
        if (eligible && total == (size_t) rotate_total && xstage_pinned_ &&
            cudaHostGetDevicePointer(&device, p, 0) == cudaSuccess && device) {
            try {
                std::vector<uint64_t> sizes(complement_offsets_.size(), 0);
                for (size_t i = 0; i < sizes.size(); ++i) {
                    const int64_t layer = n_expert_ > 0 ? (int64_t) (i / (size_t) n_expert_) : 0;
                    const int64_t expert = n_expert_ > 0 ? (int64_t) (i % (size_t) n_expert_) : 0;
                    sizes[i] = layer < n_layers_ ? expert_blob_bytes(layer, expert) : 0;
                }
                if (exchange_storage_.initialize_slab(complement_offsets_, sizes, (uint8_t*)complement_host_, complement_device_,
                        complement_bytes_, xstage_, (const uint8_t*)device, (uint64_t)total, (size_t)n, (size_t)bounce, reason)) {
                    std::fprintf(stderr, "FileExpertSource: exchange buffer rotation enabled: %lld buffers in %zu block sizes "
                                         "(%slargest %llu bytes, %.2f GiB page-locked); no host commit memcpy\n",
                                 (long long)n, exchange_storage_.block_sizes(),
                                 exchange_storage_.slab_pooled() ? "slab-pooled, " : "",
                                 (unsigned long long)blob,
                                 (double)total / 1073741824.0);
                }
            } catch (const std::bad_alloc&) { reason = "buffer metadata allocation failed"; }
        } else if (eligible) {
            (void) cudaGetLastError();
            reason = "exchange buffers could not be pinned and mapped";
        }
        if (!exchange_storage_.active())
            std::fprintf(stderr, "FileExpertSource: exchange rotation unavailable; retaining copy path: %s\n", reason.c_str());
    }
    return true;
}

uint8_t* FileExpertSource::exchange_buffer(int64_t q, int64_t layer, int64_t expert) const {
    if (xstage_ == nullptr || q < 0 || q >= xstage_cap_) return nullptr;
    if (exchange_storage_.active()) {
        if (layer >= 0 && layer < n_layers_) {
            const uint64_t b = (expert >= 0 && expert < n_expert_)
                                   ? expert_blob_bytes(layer, expert)
                                   : layer_blob_bytes_[(size_t) layer];
            return exchange_storage_.spare((size_t) q, (size_t) b).host;
        }
        return exchange_storage_.spare((size_t) q).host;
    }
    return xstage_ + (size_t) q * (size_t) xstage_blob_;
}

bool FileExpertSource::stage_exchange(int64_t layer, int64_t in, int64_t out, int64_t q, int64_t out_layer) {
    if (out_layer < 0) out_layer = layer;
    if (layer < 0 || layer >= n_layers_ || out_layer < 0 || out_layer >= n_layers_ ||
        in < 0 || in >= n_expert_ || out < 0 || out >= n_expert_) return false;
    const uint64_t in_bytes = expert_blob_bytes(layer, in);
    const uint64_t out_bytes = expert_blob_bytes(out_layer, out);
    if (in_bytes == 0 || in_bytes != out_bytes ||
        !has_resident(layer, in) || has_resident(out_layer, out)) return false;
    uint8_t* buf = exchange_buffer(q, out_layer, out);
    if (buf == nullptr) return false;
    const size_t i_in = (size_t) layer * (size_t) n_expert_ + (size_t) in;
    const size_t i_out = (size_t) out_layer * (size_t) n_expert_ + (size_t) out;
    if (override_.empty()) override_.assign((size_t) blobs_, nullptr);
    if (override_[i_out] != nullptr) return false;
    for (const Exchange& x : staged_)
        if (x.in == i_in || x.out == i_out || x.q == q) return false;
    override_[i_out] = buf;
    staged_.push_back({i_in, i_out, q, out_bytes});
    note_alias_dirty(i_out);
    return true;
}

void FileExpertSource::note_alias_dirty(size_t idx) {
    if (!complement_ready_ || !complement_pinned_ || complement_device_ == nullptr) return;
    std::lock_guard<std::mutex> lk(alias_mu_);
    alias_dirty_idx_.push_back((int32_t) idx);
}

void FileExpertSource::take_alias_dirty(std::vector<int32_t>& out) {
    out.clear();
    std::lock_guard<std::mutex> lk(alias_mu_);
    out.swap(alias_dirty_idx_);
}

bool FileExpertSource::soft_commit_exchanges() {
    if (staged_.empty()) return true;
    if (exchange_storage_.active() || !xstage_pinned_ || xstage_ == nullptr || !complement_pinned_ || complement_device_ == nullptr)
        return false;
    if (xstage_dev_ == nullptr) {
        void* d = nullptr;
        if (cudaHostGetDevicePointer(&d, xstage_, 0) != cudaSuccess || d == nullptr) { (void) cudaGetLastError(); return false; }
        xstage_dev_ = (const uint8_t*) d;
    }
    if (soft_in_.empty()) soft_in_.assign((size_t) blobs_, SIZE_MAX);
    for (const Exchange& x : staged_) {
        soft_in_[x.out] = x.in;
        note_alias_dirty(x.out);
    }
    return true;
}

void FileExpertSource::fs_hold_staged(bool hold) {
    ForesightSwap* fs = fs_swap_.load(std::memory_order_acquire);
    if (fs == nullptr || n_expert_ <= 0) return;
    for (const Exchange& x : staged_)
        for (const size_t i : {x.in, x.out}) {
            const int64_t layer = (int64_t) (i / (size_t) n_expert_);
            const int32_t expert = (int32_t) (i % (size_t) n_expert_);
            if (hold) fs->hold(layer, expert);
            else fs->unhold(layer, expert);
        }
}

int64_t FileExpertSource::commit_exchanges() {
    int64_t n = 0;
    fs_hold_staged(true);   // #2134: both experts' bytes move (in's place takes out's bytes, out leaves its buffer)
    for (const Exchange& x : staged_)
        if (!soft_in_.empty()) soft_in_[x.out] = SIZE_MAX;
    for (const Exchange& x : staged_) {
        const uint8_t* src = override_[x.out];
        if (exchange_storage_.active()) {
            if (!exchange_storage_.commit(x.in, x.out, (size_t)x.q, src, (size_t)x.bytes)) {
                // Admitting the GPU swap after a failed RAM ownership update would lose an expert.
                std::fprintf(stderr, "FileExpertSource: invalid exchange rotation commit; refusing corrupt residency\n");
                std::abort();
            }
            ++n;
            override_[x.out] = nullptr;
            note_alias_dirty(x.in);
            note_alias_dirty(x.out);
            continue;
        }
        const uint64_t at = complement_offsets_[x.in];
        if (src != nullptr && complement_host_ != nullptr && place_fits(at, x.bytes)) {
            std::memcpy(place_host(at), src, (size_t) x.bytes);
            if (detail::exchange_cache_complement(complement_offsets_, x.in, x.out)) {
                ++n;
                note_alias_dirty(x.in);
                note_alias_dirty(x.out);
            }
        }
        override_[x.out] = nullptr;
        note_alias_dirty(x.out);
    }
    fs_hold_staged(false);
    staged_.clear();
    exchanges_ += n;
    return n;
}

bool FileExpertSource::replace_resident(int64_t layer, int64_t in, int64_t out) {
    if (!complement_ready_ || complement_host_ == nullptr || exchange_storage_.active() || !staged_.empty() ||
        layer < 0 || layer >= n_layers_ || in < 0 || out < 0 || in >= n_expert_ || out >= n_expert_ || in == out)
        return false;
    const size_t i_in = (size_t) layer * (size_t) n_expert_ + (size_t) in;
    const size_t i_out = (size_t) layer * (size_t) n_expert_ + (size_t) out;
    if (i_in >= complement_offsets_.size() || i_out >= complement_offsets_.size()) return false;
    if (!override_.empty() && (override_[i_in] != nullptr || override_[i_out] != nullptr)) return false;
    const uint64_t at = complement_offsets_[i_out], bytes = expert_blob_bytes(layer, in);
    if (bytes != expert_blob_bytes(layer, out) || complement_offsets_[i_in] != kNoComplement || !place_fits(at, bytes)) return false;
    // read beside the copy first: a failed read leaves `out` where it was
    if (ram_adapt_buf_.size() < (size_t) bytes) ram_adapt_buf_.resize((size_t) bytes);
    const auto t0 = std::chrono::steady_clock::now();
    if (!copy_from_files(layer, in, ram_adapt_buf_.data())) return false;
    file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                       std::memory_order_relaxed);
    file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    return install_resident(layer, in, out, ram_adapt_buf_.data());
}

void FileExpertSource::balance_resident(uint64_t low, uint64_t high, uint64_t step) {
#if defined(_WIN32)
    if (!complement_ready_ || complement_host_ == nullptr || exchange_storage_.active() || !staged_.empty() ||
        complement_locked_ == 0 || step == 0) return;
    if (tier_end_ == 0) tier_end_ = complement_bytes_;
    uint64_t avail = 0;
    if (!available_memory_bytes(avail)) return;
    const uint64_t floor = complement_lock_off_;
    constexpr uint64_t kPage = 4096;
    uint8_t* host = (uint8_t*) complement_host_;
    const uint64_t start_end = tier_end_;
    while (avail < low && tier_end_ > floor) {
        const uint64_t target = tier_end_ - std::min<uint64_t>(step, tier_end_ - floor);
        uint64_t start = tier_end_;
        for (size_t i = 0; i < complement_offsets_.size(); ++i) {
            const uint64_t at = complement_offsets_[i];
            const uint64_t eb = expert_blob_bytes((int64_t) (i / (size_t) n_expert_), (int64_t) (i % (size_t) n_expert_));
            if (at == kNoComplement || at < floor || at >= tier_end_ || at + eb <= target) continue;
            tier_released_.emplace_back(i, at);
            complement_offsets_[i] = kNoComplement;
            note_alias_dirty(i);
            start = std::min(start, at);
        }
        const uint64_t a = ((uint64_t) (uintptr_t) (host + start) + kPage - 1) / kPage * kPage;
        const uint64_t b = (uint64_t) (uintptr_t) (host + tier_end_) / kPage * kPage;
        if (b > a) {
            (void) VirtualUnlock((LPVOID) (uintptr_t) a, (SIZE_T) (b - a));   // FALSE / ERROR_NOT_LOCKED also trims
            using Discard = DWORD(WINAPI*)(PVOID, SIZE_T);
            static const Discard discard = (Discard) (void*) GetProcAddress(GetModuleHandleA("kernel32.dll"), "DiscardVirtualMemory");
            if (discard == nullptr || discard((PVOID) (uintptr_t) a, (SIZE_T) (b - a)) != ERROR_SUCCESS)
                (void) VirtualAlloc((LPVOID) (uintptr_t) a, (SIZE_T) (b - a), MEM_RESET, PAGE_READWRITE);
        }
        tier_end_ = start;
        tier_last_release_ = std::chrono::steady_clock::now();
        if (!available_memory_bytes(avail)) break;
    }
    if (tier_end_ != start_end) {
        std::fprintf(stderr, "slenderengine serve: RAM tier: released %.2f GiB, now %.2f GiB (%.2f GiB available, wanted %.2f)\n",
                     (double) (start_end - tier_end_) / 1073741824.0, (double) tier_end_ / 1073741824.0,
                     (double) avail / 1073741824.0, (double) low / 1073741824.0);
        return;
    }
    if (tier_released_.empty() || avail < high ||
        std::chrono::steady_clock::now() - tier_last_release_ < std::chrono::seconds(60)) return;
    std::sort(tier_released_.begin(), tier_released_.end(), [](const auto& x, const auto& y) { return x.second < y.second; });
    uint64_t back = 0;
    size_t done = 0;
    for (; done < tier_released_.size() && back < step; ++done) {
        const auto [i, at] = tier_released_[done];
        const uint64_t bytes = expert_blob_bytes((int64_t) (i / (size_t) n_expert_), (int64_t) (i % (size_t) n_expert_));
        // this expert may have come back another way (a RAM move): its old place then stays empty for now
        if (complement_offsets_[i] == kNoComplement) {
            if (!copy_from_files((int64_t) (i / (size_t) n_expert_), (int64_t) (i % (size_t) n_expert_), host + at)) break;
            complement_offsets_[i] = at;
            note_alias_dirty(i);
        }
        back += bytes;
        tier_end_ = std::max(tier_end_, at + bytes);
    }
    tier_released_.erase(tier_released_.begin(), tier_released_.begin() + (std::ptrdiff_t) done);
    if (done > 0)
        std::fprintf(stderr, "slenderengine serve: RAM tier: brought back %.2f GiB, now %.2f GiB (%.2f GiB available)\n",
                     (double) back / 1073741824.0, (double) tier_end_ / 1073741824.0, (double) avail / 1073741824.0);
#else
    (void) low; (void) high; (void) step;
#endif
}

bool FileExpertSource::replace_resident_staged(int64_t layer, int64_t in, int64_t out) {
    if (!complement_ready_ || complement_host_ == nullptr || exchange_storage_.active() || !staged_.empty() ||
        layer < 0 || layer >= n_layers_ || in < 0 || out < 0 || in >= n_expert_ || out >= n_expert_ || in == out)
        return false;
    const size_t i_in = (size_t) layer * (size_t) n_expert_ + (size_t) in;
    const size_t i_out = (size_t) layer * (size_t) n_expert_ + (size_t) out;
    if (i_in >= complement_offsets_.size() || i_out >= complement_offsets_.size()) return false;
    if (!override_.empty() && (override_[i_in] != nullptr || override_[i_out] != nullptr)) return false;
    const uint64_t at = complement_offsets_[i_out], bytes = expert_blob_bytes(layer, in);
    if (bytes != expert_blob_bytes(layer, out) || complement_offsets_[i_in] != kNoComplement || !place_fits(at, bytes) || bytes > stage_blob_) return false;
    ForesightSwap* fs = fs_swap_.load(std::memory_order_acquire);
    bool moved = false;
    {
        // held across the copy: claim_stage cannot hand the buffer to another blob meanwhile
        std::lock_guard<std::mutex> lk(stage_mu_);
        const auto it = stage_of_.find((int64_t) i_in);
        if (it == stage_of_.end() || stage_busy_[it->second] || stage_key_[it->second] != (int64_t) i_in) return false;
        if (fs != nullptr) fs->hold(layer, (int32_t) out);
        std::memcpy(place_host(at), stage_ptr(it->second), (size_t) bytes);
        moved = detail::exchange_cache_complement(complement_offsets_, i_out, i_in);
        if (fs != nullptr) fs->unhold(layer, (int32_t) out);
    }
    if (moved) {
        note_alias_dirty(i_in);
        note_alias_dirty(i_out);
        ++ram_adapts_;
        ++ram_staged_;
    }
    return moved;
}

void FileExpertSource::replace_resident_staged_many(const RamMove* m, int n, uint8_t* moved, bool during_round) {
    ForesightSwap* fs = fs_swap_.load(std::memory_order_acquire);
    if (fs != nullptr || !cold_kept_readers()) {
        for (int i = 0; i < n; ++i) moved[i] = replace_resident_staged(m[i].layer, m[i].in, m[i].out) ? 1 : 0;
        return;
    }
    std::fill(moved, moved + n, (uint8_t) 0);
    // during_round: the caller keeps the round's experts out of `m`, and the round's exchanges touch only their own places
    if (!complement_ready_ || complement_host_ == nullptr || exchange_storage_.active() || (!during_round && !staged_.empty())) return;
    struct Copy { uint8_t* dst; const uint8_t* src; size_t bytes, i_in, i_out; int i; };
    std::vector<Copy> c;
    c.reserve((size_t) n);
    // held across the copies: claim_stage cannot hand a buffer to another blob meanwhile
    std::lock_guard<std::mutex> lk(stage_mu_);
    for (int i = 0; i < n; ++i) {
        const int64_t layer = m[i].layer, in = m[i].in, out = m[i].out;
        if (layer < 0 || layer >= n_layers_ || in < 0 || out < 0 || in >= n_expert_ || out >= n_expert_ || in == out) continue;
        const size_t i_in = (size_t) layer * (size_t) n_expert_ + (size_t) in;
        const size_t i_out = (size_t) layer * (size_t) n_expert_ + (size_t) out;
        if (i_in >= complement_offsets_.size() || i_out >= complement_offsets_.size()) continue;
        if (!override_.empty() && (override_[i_in] != nullptr || override_[i_out] != nullptr)) continue;
        const uint64_t at = complement_offsets_[i_out], bytes = expert_blob_bytes(layer, in);
        if (bytes != expert_blob_bytes(layer, out) || complement_offsets_[i_in] != kNoComplement || !place_fits(at, bytes) || bytes > stage_blob_) continue;
        const auto it = stage_of_.find((int64_t) i_in);
        if (it == stage_of_.end() || stage_busy_[it->second] || stage_key_[it->second] != (int64_t) i_in) continue;
        c.push_back({place_host(at), stage_ptr(it->second), (size_t) bytes, i_in, i_out, i});
    }
    if (c.empty()) return;
    std::atomic<size_t> next{0};
    auto work = [&] {
        for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < c.size();)
            std::memcpy(c[i].dst, c[i].src, c[i].bytes);
    };
    const int helpers = (int) std::min<size_t>(4, c.size() - 1);
    if (helpers > 0) kept_readers_.run(helpers, work);
    work();
    if (helpers > 0) kept_readers_.wait();
    for (const Copy& x : c)
        if (detail::exchange_cache_complement(complement_offsets_, x.i_out, x.i_in)) {
            note_alias_dirty(x.i_in);
            note_alias_dirty(x.i_out);
            moved[x.i] = 1;
            ++ram_adapts_;
            ++ram_staged_;
        }
}

// `in`'s bytes (src) into `out`'s place of the compact copy, and the two offsets swapped - the checks again, as the caller
// may have read `src` a while ago (149-prefetch: ram_install)
bool FileExpertSource::install_resident(int64_t layer, int64_t in, int64_t out, const uint8_t* src) {
    if (!complement_ready_ || complement_host_ == nullptr || exchange_storage_.active() || !staged_.empty() ||
        layer < 0 || layer >= n_layers_ || in < 0 || out < 0 || in >= n_expert_ || out >= n_expert_ || in == out || src == nullptr)
        return false;
    const size_t i_in = (size_t) layer * (size_t) n_expert_ + (size_t) in;
    const size_t i_out = (size_t) layer * (size_t) n_expert_ + (size_t) out;
    if (i_in >= complement_offsets_.size() || i_out >= complement_offsets_.size()) return false;
    if (!override_.empty() && (override_[i_in] != nullptr || override_[i_out] != nullptr)) return false;
    const uint64_t at = complement_offsets_[i_out], bytes = expert_blob_bytes(layer, in);
    if (bytes != expert_blob_bytes(layer, out) || complement_offsets_[i_in] != kNoComplement || !place_fits(at, bytes)) return false;
    // #2134: a Foresight slot may be copying out of `out`'s place right now; it is dropped (never served) before the place is rewritten
    ForesightSwap* fs = fs_swap_.load(std::memory_order_acquire);
    if (fs != nullptr) fs->hold(layer, (int32_t) out);
    std::memcpy(place_host(at), src, (size_t) bytes);
    const bool moved = detail::exchange_cache_complement(complement_offsets_, i_out, i_in);
    if (fs != nullptr) fs->unhold(layer, (int32_t) out);
    if (!moved) return false;
    note_alias_dirty(i_in);
    note_alias_dirty(i_out);
    ++ram_adapts_;
    return true;
}

// ---- 149-prefetch: staged promotions.  The read of `in` runs on this source's own thread (one at a time: the drive's
// queue stays the decode's first); the install is the decode thread's (ram_install, at a window boundary).
bool FileExpertSource::ram_stage(int64_t layer, int64_t in, int64_t out) {
    if (!complement_ready_ || complement_host_ == nullptr || layer < 0 || layer >= n_layers_ || in < 0 || out < 0 ||
        in >= n_expert_ || out >= n_expert_ || in == out)
        return false;
    {
        std::lock_guard<std::mutex> lk(ram_mu_);
        static const size_t cap = [] {
            const char* v = std::getenv("SLENDER_RAM_ADAPT_QUEUE");
            return v != nullptr ? (size_t) std::max(1, std::atoi(v)) : (size_t) 64;
        }();
        if (ram_jobs_.size() >= cap) return false;
        for (const auto& j : ram_jobs_)
            if (j->layer == layer && (j->in == in || j->out == out || j->in == out || j->out == in)) return false;
        auto j = std::make_unique<RamJob>();
        j->layer = layer; j->in = in; j->out = out; j->state = 0;
        ram_jobs_.push_back(std::move(j));
        if (!ram_thread_.joinable()) {
            ram_quit_ = false;
            ram_thread_ = std::thread([this] { ram_worker(); });
        }
    }
    ram_cv_.notify_one();
    return true;
}

bool FileExpertSource::ram_queued(int64_t layer, int64_t expert) const {
    std::lock_guard<std::mutex> lk(ram_mu_);
    for (const auto& j : ram_jobs_)
        if (j->layer == layer && (j->in == expert || j->out == expert)) return true;
    return false;
}

void FileExpertSource::ram_worker() {
    slender::platform::name_this_thread("slender-ram");
    for (;;) {
        RamJob* job = nullptr;
        {
            std::unique_lock<std::mutex> lk(ram_mu_);
            ram_cv_.wait(lk, [&] {
                if (ram_quit_) return true;
                for (const auto& j : ram_jobs_)
                    if (j->state == 0) return true;
                return false;
            });
            if (ram_quit_) return;
            for (const auto& j : ram_jobs_)
                if (j->state == 0) { job = j.get(); break; }
            job->state = 1;
        }
        const uint64_t bytes = layer_blob_bytes_[(size_t) job->layer];
        job->buf.resize((size_t) bytes);
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = copy_from_files(job->layer, job->in, job->buf.data());
        file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                           std::memory_order_relaxed);
        if (ok) {
            file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
            ram_staged_reads_.fetch_add(1, std::memory_order_relaxed);
        }
        std::lock_guard<std::mutex> lk(ram_mu_);
        job->state = ok ? 2 : 3;
    }
}

int64_t FileExpertSource::ram_install(const int32_t* host_res, int64_t n_expert) {
    std::vector<std::unique_ptr<RamJob>> done;
    {
        std::lock_guard<std::mutex> lk(ram_mu_);
        for (auto it = ram_jobs_.begin(); it != ram_jobs_.end();) {
            if ((*it)->state >= 2) { done.push_back(std::move(*it)); it = ram_jobs_.erase(it); }
            else ++it;
        }
    }
    int64_t n = 0;
    for (const auto& j : done) {
        if (j->state != 2) { ram_install_skips_.fetch_add(1, std::memory_order_relaxed); continue; }
        if (host_res != nullptr && (host_res[(size_t) (j->layer * n_expert + j->in)] >= 0 ||
                                    host_res[(size_t) (j->layer * n_expert + j->out)] >= 0)) {
            ram_install_gpu_.fetch_add(1, std::memory_order_relaxed);   // the GPU tier took one of them meanwhile
            continue;
        }
        if (install_resident(j->layer, j->in, j->out, j->buf.data())) ++n;
        else ram_install_skips_.fetch_add(1, std::memory_order_relaxed);
    }
    return n;
}

void FileExpertSource::ram_stop() {
    {
        std::lock_guard<std::mutex> lk(ram_mu_);
        ram_quit_ = true;
    }
    ram_cv_.notify_all();
    if (ram_thread_.joinable()) ram_thread_.join();
    std::lock_guard<std::mutex> lk(ram_mu_);
    ram_jobs_.clear();
    ram_quit_ = false;
}

int FileExpertSource::tier_of(int64_t layer, int64_t expert) const {
    if (layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return 2;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (complement_ready_ && resident_blob(index) != nullptr) return 0;
#if defined(__linux__)
    uint64_t total = 0;
    const uint64_t c = cached_bytes(layer, expert, total, false);
    return total > 0 && c >= total ? 1 : 2;
#else
    return 2;
#endif
}

void FileExpertSource::commit_copies() {
    fs_hold_staged(true);   // #2134: held until commit_flip has pointed `out` at its new place
    if (exchange_storage_.active()) return;   // SLENDER_EXCHANGE_ROTATE: ownership moves in commit_flip, nothing to copy
    for (const Exchange& x : staged_) {
        const uint8_t* src = override_.empty() ? nullptr : override_[x.out];
        const uint64_t at = complement_offsets_[x.in];
        if (src != nullptr && complement_host_ != nullptr && place_fits(at, x.bytes))
            std::memcpy(place_host(at), src, (size_t) x.bytes);
    }
}

int64_t FileExpertSource::commit_flip() {
    int64_t n = 0;
    fs_hold_staged(true);   // (already held by commit_copies; idempotent)
    for (const Exchange& x : staged_) {
        const uint8_t* src = override_[x.out];
        if (exchange_storage_.active()) {   // SLENDER_EXCHANGE_ROTATE: the same ownership transfer as commit_exchanges
            if (!exchange_storage_.commit(x.in, x.out, (size_t) x.q, src, (size_t) x.bytes)) {
                std::fprintf(stderr, "FileExpertSource: invalid exchange rotation commit; refusing corrupt residency\n");
                std::abort();
            }
            ++n;
            override_[x.out] = nullptr;
            note_alias_dirty(x.in);
            note_alias_dirty(x.out);
            continue;
        }
        const uint64_t at = complement_offsets_[x.in];
        // the same test as commit_copies: an exchange whose bytes were copied is the one that flips
        if (src != nullptr && complement_host_ != nullptr && place_fits(at, x.bytes) &&
            detail::exchange_cache_complement(complement_offsets_, x.in, x.out)) {
            ++n;
            note_alias_dirty(x.in);
            note_alias_dirty(x.out);
        }
        override_[x.out] = nullptr;
        note_alias_dirty(x.out);
    }
    fs_hold_staged(false);
    staged_.clear();
    exchanges_ += n;
    return n;
}

const uint8_t* FileExpertSource::resident_blob(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || complement_host_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ ||
        expert >= n_expert_) return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (index >= complement_offsets_.size()) return nullptr;
    return resident_blob(index);   // through the rotation's ownership table when SLENDER_EXCHANGE_ROTATE is on
}

const uint8_t* FileExpertSource::blob_stable(int64_t layer, int64_t expert) {
    if (io_pf_ && role_ptr_.empty() && direct_.empty()) {
        if (complement_ready_ && layer >= 0 && expert >= 0 && layer < n_layers_ && expert < n_expert_) {
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
            if (resident_blob(index) != nullptr || (!override_.empty() && override_[index] != nullptr)) return blob(layer, expert);
        }
        const uint8_t* b = mapped_blob(layer, expert);
        if (b != nullptr) file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
        return b;
    }
    return blob(layer, expert);
}

int FileExpertSource::blob_parts(int64_t layer, int64_t expert, BlobPart* out) {
    // the GGUF mapped in place only (three tensors per expert); the RAM copy, an exchange override, the unbuffered
    // reads, a closed mapping and the I/O prefetch (SLENDER_IO_PREFETCH: it preads the ranges the page cache lacks, which a copy out
    // of the mapping would fault in one page at a time) keep going through blob(), which knows them
    if (role_ptr_.empty() || !direct_.empty() || io_pf_ || unmapped_ || base_ == nullptr || layer < 0 || expert < 0 ||
        layer >= n_layers_ || expert >= n_expert_)
        return 0;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (complement_ready_ && (resident_blob(index) != nullptr || (!override_.empty() && override_[index] != nullptr))) return 0;
    Span sp[3];
    const int ns = spans(layer, expert, sp);
    for (int i = 0; i < ns; ++i) out[i] = {sp[i].p, sp[i].n, sp[i].at};
    if (ns > 0) {
        file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
        ++reads_;
    }
    return ns;
}

const uint8_t* FileExpertSource::blob(int64_t layer, int64_t expert) {
    if (base_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    const uint8_t* result = nullptr;
    bool from_files = true;
    if (complement_ready_) {
        result = resident_blob(index);
        if (result != nullptr) {
            ram_reads_.fetch_add(1, std::memory_order_relaxed);
            from_files = false;
        } else if (!override_.empty() && override_[index] != nullptr) {
            result = override_[index];
            from_files = false;
        }
    }
    if (from_files) {
        if (io_pf_ && role_ptr_.empty() && direct_.empty()) {
            result = io_blob(layer, expert);              // staged when it had to be read, the mapping when cached
        } else if (staged()) {
            result = staged_blob(layer, expert);          // counts its bytes
        } else {
            result = mapped_blob(layer, expert);
            if (result != nullptr) {
                file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
#if defined(__linux__)
                if (io_stats_) {   // SLENDER_IO_STATS=1: what the page cache held when the kernels were handed the blob
                    uint64_t total = 0;
                    const uint64_t c = cached_bytes(layer, expert, total);
                    io_cached_.fetch_add(c, std::memory_order_relaxed);
                    io_uncached_.fetch_add(total - c, std::memory_order_relaxed);
                }
#endif
            }
        }
        if (complement_ready_ && result != nullptr) file_reads_.fetch_add(1, std::memory_order_relaxed);
    }
    if (result != nullptr) reads_.fetch_add(1, std::memory_order_relaxed);
    return result;
}

bool FileExpertSource::pinned(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || !complement_pinned_ || complement_host_ == nullptr || layer < 0 || expert < 0 ||
        layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (exchange_storage_.active()) return exchange_storage_.resident(index).host != nullptr;
    // soft_commit_exchanges: a staged `out` is judged by the place it will take (`in`'s), as after the commit
    const size_t at_index = !soft_in_.empty() && soft_in_[index] != SIZE_MAX ? soft_in_[index] : index;
    if (at_index >= complement_offsets_.size() || complement_offsets_[at_index] == kNoComplement) return false;
    // DEC-KV-TAIL: a lent place is pinned when its K/V array is device-mapped
    if (complement_offsets_[at_index] >= kLendBase) return place_dev(complement_offsets_[at_index]) != nullptr;
    // a partial pin (CS-T): only the registered prefix
    return !complement_partial_ ||
           complement_offsets_[at_index] + expert_blob_bytes(layer, expert) <= complement_pin_limit_;
}

const uint8_t* FileExpertSource::device_alias(int64_t layer, int64_t expert) const {
    if (!pinned(layer, expert) || complement_device_ == nullptr) return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (exchange_storage_.active()) return exchange_storage_.resident(index).device;
    if (!soft_in_.empty() && soft_in_[index] != SIZE_MAX)   // soft_commit_exchanges: out is read from its exchange buffer
        return override_.empty() || override_[index] == nullptr || xstage_dev_ == nullptr
                   ? nullptr : xstage_dev_ + (size_t) (override_[index] - xstage_);
    return place_dev(complement_offsets_[index]);
}

bool FileExpertSource::pcie_layer(int64_t layer) const {
    if (complement_ready_ && complement_pinned_ && complement_device_ != nullptr)
        return layer >= 0 && layer < n_layers_;
    return device_alias(layer, 0) != nullptr;
}

// ================================ THE ADAPTER ================================

bool ExpertDispatch::fetch_can(int64_t layer) const {
    return fetch_admit > 0 && res_mut != nullptr && !usage.empty() && plan != nullptr && plan->pcie_mode == 2 &&
           plan->dst2 != nullptr && peer == nullptr && remote_count == 0 && fs == nullptr && pcie_num > 0 &&
           cache_base != nullptr && (cache_slot_off != nullptr || cache_blob > 0) &&
           src != nullptr && src->pcie_layer(layer);
}

void expert_pool_dispatch(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_embd,
                          int64_t k, float* out) {
    (void) weights;   // clause 2: `moe_combine` applies it on the device.  Not an oversight.
    ExpertDispatch& d = *(ExpertDispatch*) user;
    if (d.failed) return;   // a previous layer already failed; do not make it worse

    using namespace slender::kernels::cpu;
    // Clause 3: the blob's internal offsets are compile-time constants, so a mismatched geometry does not
    // produce a wrong answer - it produces a walk off the end of the blob into the next expert's bytes, which
    // is finite and plausible.  Refuse, name the number, and let the driver report it.
    const ExpertLayout& lay = expert_layout();
    if (lay.native) {
        // plan v0.3 P6: a native pack runs its experts in verify windows only (the driver guarantees it)
        d.failed = true;
        d.fail = "the single-token expert path does not take a native (IQ) pack";
        d.fail_layer = d.layers;
        return;
    }
    if (n_embd != H) {
        d.failed = true;
        d.fail = "the expert kernel is compiled for a 2560-wide activation";
        d.fail_layer = d.layers;
        return;
    }
    if (k > (int64_t) d.jobs.size()) d.jobs.resize((size_t) k);

    d.src->begin_layer(d.layers, ids, k);

    // Clause 1: rebuilt from `x_f` on EVERY call.  `x_f` is mapped pinned memory whose address never changes,
    // so anything cached against it would be layer 0's activation reused 48 times.
    act_quant_q8_1(x_f, (int) n_embd, d.act);

    // ---- R4.2c: THE POOL'S HALF OF THE SPLIT.  **IT DOES NOT DECIDE ANYTHING - `Launch` ALREADY DID.**
    //
    // The decision has to be made on THIS layer's ids, and `Launch` is the only callback that runs before the
    // pool while the ids are known (the doorbell publishes them when the ring fires).  So `expert_hit_run`
    // decides, and this consumes `d.is_hit`.  The first version decided here instead, which meant `Launch`
    // computed the PREVIOUS layer's experts into this layer's rows: C1 went from mean KL 9.69e-02 to 1.03e+00.
    //
    // `njobs` indexes the JOB ARRAY and `i` indexes the OUTPUT - they are the same only when nothing is a hit.
    const bool graph_hits = d.host_res != nullptr;
    const bool use_hits = graph_hits || (d.hits_ready() && d.decided);
    int64_t njobs = 0;

    if (d.remote_count > 0) {
        int32_t kind[32];
        if (k > 32) {
            d.failed = true; d.fail = "remote experts: routing width exceeds 32"; return;
        }
        for (int64_t i = 0; i < k; ++i)
            kind[i] = use_hits && ids[i] >= 0 && ids[i] < d.n_expert && (graph_hits
                ? d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) ids[i]] >= 0
                : d.is_hit[(size_t) i] != 0) ? 0 : -1;
        static thread_local std::string remote_error;
        for (int r = 0; r < d.remote_count; ++r)
            if (!d.remote[r]->begin(d.layers, x_f, ids, 1, k, kind, d.host_res, remote_error)) {
                d.failed = true; d.fail = remote_error.c_str(); d.fail_layer = d.layers; return;
            }
    }

    for (int64_t i = 0; i < k; ++i) {
        const int64_t e = ids[i];
        if (e < 0 || e >= d.n_expert) {
            d.failed = true;
            static thread_local char oor_buf[160];
            std::snprintf(oor_buf, sizeof oor_buf,
                          "a routed expert id is out of range (layer %lld, entry %lld/%lld, id %lld, n_expert %d)",
                          (long long) d.layers, (long long) i, (long long) k, (long long) e, (int) d.n_expert);
            d.fail = oor_buf;
            d.fail_layer = d.layers;
            d.fail_expert = e;
            return;
        }
        const uint8_t* b = d.src->blob(d.layers, e);
        if (b == nullptr) {
            // The one failure the loop cannot see.  Leaving `out` at its previous contents would feed the NEXT
            // layer a stale expert vector, which `moe_combine` would weight and add - the token would still be
            // finite and would still be wrong, 48 layers deep.
            d.failed = true;
            d.fail = "the expert source could not produce a blob";
            d.fail_layer = d.layers;
            d.fail_expert = e;
            ++d.missing;
            return;
        }
        // A hit's row was zeroed by `Launch` and belongs to the GPU; the pool must not touch it.
        if (use_hits && (graph_hits ? d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0
                                    : d.is_hit[(size_t) i] != 0)) {
            if (graph_hits) ++d.cache_hits;
            // The GPU owns this row and `hit_out` is zeroed, so the CPU's contribution is zero - but
            // `y_miss` is a REUSED pinned buffer, so the row must be written, not merely skipped.
            std::memset(out + (size_t) i * (size_t) n_embd, 0, (size_t) n_embd * sizeof(float));
            continue;
        }
        if (graph_hits) ++d.cache_refused;   // token graph: a miss (nothing is admitted during a token)

        bool remote_owns = false;
        for (int r = 0; r < d.remote_count; ++r) remote_owns |= d.remote[r]->owns(i);
        if (remote_owns) {
            std::memset(out + (size_t) i * (size_t) n_embd, 0, (size_t) n_embd * sizeof(float));
            continue;
        }

        // `njobs` indexes the JOB ARRAY and `i` indexes the OUTPUT - they are the same only when nothing is a
        // hit, and using one for the other is how a hit's row would get two experts summed into it.
        ExpertJob& j = d.jobs[(size_t) njobs++];
        j.blob = b;
        j.act = &d.act;             // SHARED across the batch: one conversion serves all ten experts
        j.out = out + (size_t) i * (size_t) n_embd;
        j.weight = 1.0f;            // clause 2: a diagnostic field, NOT the router weight
        j.slot = (int) i;
    }

    // Plan v0.3 P4: rows of every expert across all threads (bitwise the same as `run`).
    if (d.split_rows) d.pool->run_split(d.jobs.data(), (int) njobs);
    else d.pool->run(d.jobs.data(), (int) njobs);
    if (d.remote_count > 0) {
        static thread_local std::string remote_error;
        for (int r = 0; r < d.remote_count; ++r)
            if (!d.remote[r]->finish(out, remote_error)) {
                d.failed = true; d.fail = remote_error.c_str(); d.fail_layer = d.layers; return;
            }
    }
    ++d.layers;
    d.experts += k;
}

namespace {
// the verify window's per-entry tables in `expert_pool_dispatch_multi` (`kind`, `distinct`, `first_of`)
// are fixed arrays of this many entries: a window's rows (kWindowMaxT) of the model's 10 routed experts must fit, and a
// larger k is refused at run time rather than written past them.  128 for the 8-row window (as it was), 256 for 16.
constexpr int64_t kMaxWindowEntries = slender::kernels::kWindowMaxT <= 8 ? 128 : (slender::kernels::kWindowMaxT <= 16 ? 256 : (slender::kernels::kWindowMaxT <= 32 ? 512 : 1024));
static_assert(slender::kernels::kWindowMaxT * 10 <= kMaxWindowEntries, "a verify window's entries overflow the tables");
// Formats whose CPU multi-token kernels handle up to cpu::MAXT (16) tokens per job without splitting:
// Q8_0 (8), Q4_K (12), Q5_1 (7), Q5_K (13), Q6_K (14) use kq256 (tiled by 4 / MAXT=16) or the scalar
// ggml_vec_dot loop. Other formats (S2, Q2_0, IQ*, NVFP4, trellis) stay capped at 8 tokens/job.
inline bool cpu_type_supports_wide_nt(int t) noexcept {
    return t == 8 || t == 12 || t == 7 || t == 13 || t == 14;
}
inline int cpu_job_max_t(bool native, const slender::kernels::cpu::NativeFmt* f) noexcept {
    if (native && f != nullptr && cpu_type_supports_wide_nt(f->gu_type) &&
        cpu_type_supports_wide_nt(f->eff_up_type()) && cpu_type_supports_wide_nt(f->d_type))
        return slender::kernels::cpu::MAXT;
    return 8;
}
}  // namespace

namespace {
// SLENDER_ROUTE_TAIL_SKIP: the rank from which a missed expert that every token of the window routes that low is skipped.  An
// explicit environment value is read once; the serve start-up (generate.cpp) sets the CUDA default where it applies.
std::atomic<int> g_tail_skip_rank{-1};   // -1: not resolved yet
}  // namespace
int tail_skip_rank() {
    int r = g_tail_skip_rank.load(std::memory_order_relaxed);
    if (r < 0) {
        const char* v = std::getenv("SLENDER_ROUTE_TAIL_SKIP");
        r = v != nullptr ? std::atoi(v) : 0;
        r = r > 0 && r < 10 ? r : 0;
        g_tail_skip_rank.store(r, std::memory_order_relaxed);
    }
    return r;
}
void set_tail_skip_rank(int r) { g_tail_skip_rank.store(r > 0 && r < 10 ? r : 0, std::memory_order_relaxed); }

namespace {
// Q6-TAILQ SLENDER_TAIL_ALT=R (opt-in, 1-9, changes the output): a missed expert that EVERY token of the window routes only at
// rank >= R, and that would be read from the file (not in VRAM, not in the RAM tier), is computed from a second, smaller
// pack's copy of the same expert instead of read at the main pack's precision.  The router's weight is kept.
// SLENDER_TAIL_ALT_PACK = that pack's folder (its native_experts.txt); SLENDER_TAIL_ALT_FILES = its experts.bin copies,
// ';'-separated (reads alternate between them by expert), default <pack>/experts.bin.  Native packs only; Windows only.
constexpr int kTailAltMax = 128;   // alternate experts per layer-window; more keep the main pack
struct TailAlt {
    int rank = 0;
    std::vector<slender::kernels::cpu::NativeFmt> fmt;
    std::vector<uint64_t> off, bytes;
    uint64_t max_blob = 0;
    std::atomic<long long> used{0};
#if defined(_WIN32)
    std::vector<HANDLE> files;
    struct Req { uint8_t* buf = nullptr; OVERLAPPED ov{}; HANDLE ev = nullptr; uint32_t skew = 0; int fi = 0; uint32_t len = 0; uint64_t want = 0; };
    Req req[kTailAltMax];
#endif
    bool issue(int64_t layer, int32_t e, int j) {
#if defined(_WIN32)
        Req& r = req[j];
        const uint64_t o = off[(size_t) layer] + (uint64_t) e * bytes[(size_t) layer];
        const uint64_t a = o & ~4095ull;
        r.skew = (uint32_t) (o - a);
        r.want = bytes[(size_t) layer];
        r.len = (uint32_t) ((r.skew + r.want + 4095) & ~4095ull);
        r.fi = (int) ((e + layer) % (int64_t) files.size());
        std::memset(&r.ov, 0, sizeof r.ov);
        r.ov.Offset = (DWORD) (a & 0xffffffffull);
        r.ov.OffsetHigh = (DWORD) (a >> 32);
        ResetEvent(r.ev);
        r.ov.hEvent = r.ev;
        if (!ReadFile(files[(size_t) r.fi], r.buf, r.len, nullptr, &r.ov) && GetLastError() != ERROR_IO_PENDING) return false;
        return true;
#else
        (void) layer; (void) e; (void) j;
        return false;
#endif
    }
    bool wait(int j) {
#if defined(_WIN32)
        Req& r = req[j];
        DWORD got = 0;
        if (!GetOverlappedResult(files[(size_t) r.fi], &r.ov, &got, TRUE)) return false;
        return (uint64_t) got >= r.skew + r.want;
#else
        (void) j;
        return false;
#endif
    }
    const uint8_t* blob(int j) const {
#if defined(_WIN32)
        return req[j].buf + req[j].skew;
#else
        (void) j;
        return nullptr;
#endif
    }
};
TailAlt* tail_alt() {
    static TailAlt* t = []() -> TailAlt* {
        using namespace slender::kernels::cpu;
        const char* rv = std::getenv("SLENDER_TAIL_ALT");
        int rank = rv != nullptr ? std::atoi(rv) : 0;
        // MIX-REAP: SLENDER_TAIL_ALT=all = every missed file read, rank 0 included (Q6 in VRAM / RAM, the alternate pack for misses)
        const bool all_ranks = rv != nullptr && std::strcmp(rv, "all") == 0;
        if (all_ranks) rank = 0;
        else if (rank < 1 || rank > 9) return nullptr;
        auto fail = [](const std::string& why) -> TailAlt* {
            std::fprintf(stderr, "slenderengine: SLENDER_TAIL_ALT is off: %s\n", why.c_str());
            return nullptr;
        };
#if !defined(_WIN32)
        return fail("Windows only");
#else
        const char* pv = std::getenv("SLENDER_TAIL_ALT_PACK");
        if (pv == nullptr || *pv == 0) return fail("SLENDER_TAIL_ALT_PACK is not set");
        const std::string pack = pv;
        const ExpertLayout& main = expert_layout();
        if (!main.native) return fail("the main pack is not a native pack");
        auto* a = new TailAlt;
        a->rank = rank;
        const size_t nl = (size_t) main.n_layers;
        a->fmt.resize(nl);
        a->off.assign(nl, ~0ull);
        a->bytes.assign(nl, 0);
        std::ifstream in(pack + "/native_experts.txt");
        if (!in) return fail(pack + "/native_experts.txt cannot be read");
        std::string line, err;
        uint64_t total = 0;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            long long l = -1, gt = -1, dt = -1;
            unsigned long long o = 0, b = 0;
            if (!(ss >> l >> gt >> dt >> o >> b) || l < 0 || (size_t) l >= nl) return fail("a malformed line: " + line);
            const int64_t alt_h = (!main.fmt.empty() && main.fmt[0].n_embd > 0) ? main.fmt[0].n_embd : H;
            const int64_t alt_ff = (!main.fmt.empty() && main.fmt[0].n_ff > 0) ? main.fmt[0].n_ff : FF;
            NativeFmt f;
            if (!native_fmt((int) gt, (int) dt, alt_h, alt_ff, f, err)) return fail(err);
            if (f.bytes != b) return fail("layer " + std::to_string(l) + ": blob size does not match its formats");
            if (q2_native_kernels((int) gt)) return fail("a Q2_0 gate/up layer is not supported");
            if (main.fmt[(size_t) l].had_gu || main.fmt[(size_t) l].had_d) return fail("Hadamard-folded main pack");
            f.layer = (int) l;
            a->fmt[(size_t) l] = f;
            a->off[(size_t) l] = o;
            a->bytes[(size_t) l] = b;
            a->max_blob = std::max<uint64_t>(a->max_blob, b);
            total = std::max<uint64_t>(total, o + b * (uint64_t) main.n_expert);
        }
        for (size_t l = 0; l < nl; ++l)
            if (a->bytes[l] == 0) return fail("layer " + std::to_string(l) + " is missing from the alternate pack");
        std::string list;
        if (const char* fv = std::getenv("SLENDER_TAIL_ALT_FILES"); fv != nullptr && *fv != 0) list = fv;
        else list = pack + "/experts.bin";
        for (size_t from = 0; from <= list.size();) {
            size_t semi = list.find(';', from);
            if (semi == std::string::npos) semi = list.size();
            const std::string path = list.substr(from, semi - from);
            from = semi + 1;
            if (path.empty()) continue;
            HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                   FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
            if (h == INVALID_HANDLE_VALUE) return fail("cannot open " + path);
            LARGE_INTEGER sz{};
            GetFileSizeEx(h, &sz);
            if ((uint64_t) sz.QuadPart < total) return fail(path + " is smaller than the alternate pack's layout");
            a->files.push_back(h);
        }
        if (a->files.empty()) return fail("no experts.bin to read");
        const size_t cap = (size_t) ((a->max_blob + 8191) & ~4095ull);
        for (int j = 0; j < kTailAltMax; ++j) {
            a->req[j].buf = (uint8_t*) VirtualAlloc(nullptr, cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            a->req[j].ev = CreateEventA(nullptr, TRUE, FALSE, nullptr);
            if (a->req[j].buf == nullptr || a->req[j].ev == nullptr) return fail("buffers");
        }
        std::fprintf(stderr, "slenderengine serve: SLENDER_TAIL_ALT=%d is ON (changes the output): a missed file read routed at rank %d or "
                             "lower by every token of a window is computed from %s (%zu file%s, blobs up to %llu B)\n",
                     rank, rank, pack.c_str(), a->files.size(), a->files.size() == 1 ? "" : "s", (unsigned long long) a->max_blob);
        return a;
#endif
    }();
    return t;
}

float adapt_usage_tail_weight() {
    static const float w = [] {
        const char* v = std::getenv("SLENDER_ADAPT_TAIL_WEIGHT");
        return v != nullptr ? (float) std::atof(v) : 1.0f;
    }();
    return w;
}
}  // namespace

void ExpertDispatch::clear_deferred_usage() {
    deferred_usage_layers.clear();
    deferred_usage_ids.clear();
}

void ExpertDispatch::tally_committed_usage(int64_t n_committed, int64_t k_per_tok, float weight) {
    if (usage.empty() || n_committed <= 0 || k_per_tok <= 0 || n_expert <= 0) {
        clear_deferred_usage();
        return;
    }
    const float usage_tail_w = adapt_usage_tail_weight();
    const int usage_tail = usage_tail_w != 1.0f ? tail_skip_rank() : 0;
    const size_t usage_n = usage.size();
    const size_t ids_n = deferred_usage_ids.size();
    for (const DeferredUsageLayer& rec : deferred_usage_layers) {
        if (rec.layer < 0 || rec.n_tok <= 0 || rec.k <= 0) continue;
        const size_t base = (size_t) rec.layer * (size_t) n_expert;
        if (base >= usage_n) continue;
        const int64_t rows = std::min<int64_t>(n_committed, (int64_t) rec.n_tok);
        const int64_t kk = std::min<int64_t>(k_per_tok, (int64_t) rec.k);
        const size_t rec_stride = (size_t) rec.k;
        if (rec.offset + (size_t) rows * rec_stride > ids_n) continue;
        const int32_t* rec_ids = deferred_usage_ids.data() + rec.offset;
        for (int64_t t = 0; t < rows; ++t) {
            const int32_t* row = rec_ids + (size_t) t * rec_stride;
            for (int64_t r = 0; r < kk; ++r) {
                const int32_t id = row[r];
                if (id >= 0 && id < n_expert && base + (size_t) id < usage_n) {
                    const float w = (usage_tail > 0 && r >= usage_tail) ? (weight * usage_tail_w) : weight;
                    usage[base + (size_t) id] += w;
                    if (slru_enabled()) slru_note_route(rec.layer, id, slru_tick);
                }
            }
        }
    }
    clear_deferred_usage();
}

void expert_pool_dispatch_multi(ExpertDispatch& d, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k,
                                float* out, slender::kernels::cpu::NativeArithmetic arithmetic) {
    using namespace slender::kernels::cpu;
    if (d.failed) return;
    if (n_tok < 1 || n_tok > slender::kernels::kWindowMaxT) {
        d.failed = true;
        d.fail = "a verify window has more tokens than the multi-token expert kernel takes";
        d.fail_layer = d.layers;
        return;
    }
    if (g_atr != nullptr) {   // the router has decided this layer
        if (d.layers == 0 && g_atr->next_window() == 1) {
            g_atr->emit(atrace::kMeta, -1, d.n_expert, 0, 0, atrace::kFormatVersion);
            g_atr->request_pin(+[] { slender::aux_cpus::pin_current_thread(); });
        }
        g_atr->emit(atrace::kLayerBegin, d.layers, n_tok, g_atr->window(), 0, (uint16_t) k);
    }
    if (d.lookahead != nullptr) {
        if (d.lookahead->stats_on()) {
            if (d.layers == 0) d.lookahead->stats_window_start();
            d.lookahead->stats_score(d.layers, ids, n_tok * k, d.host_res, d.pcie_num);
        }
        d.lookahead->submit(d.layers, x_f, n_tok, d.host_res);   // CS-T: warm layer + 1
    }
    if (k < 1 || n_tok * k > kMaxWindowEntries) {
        d.failed = true;
        d.fail = "a verify window routes more entries than the expert pool's window tables hold";
        d.fail_layer = d.layers;
        return;
    }
    if ((int64_t) d.act_multi.size() < n_tok) d.act_multi.resize((size_t) slender::kernels::kWindowMaxT);
    const ExpertLayout& lay = expert_layout();
    const bool native = lay.native;
    if (native && d.nact_multi.size() < (size_t) slender::kernels::kWindowMaxT * kNativeActBytes)
        d.nact_multi.resize((size_t) slender::kernels::kWindowMaxT * kNativeActBytes);
    if (d.job_of.size() != (size_t) d.n_expert) d.job_of.assign((size_t) d.n_expert, (int16_t) -1);
    if (d.jobs_multi.size() < (size_t) (n_tok * k)) d.jobs_multi.resize((size_t) (slender::kernels::kWindowMaxT * k));
    static const bool ptrace = std::getenv("SLENDER_POOL_TRACE") != nullptr;
    auto pt = [&](const char* what, long long a = -1) {
        if (ptrace) { std::fprintf(stderr, "pool trace: layer %lld %s %lld\n", (long long) d.layers, what, a); std::fflush(stderr); }
    };
    const auto c0 = std::chrono::steady_clock::now();
    const FileExpertSource::DecodeScope decode_scope;   // 149 SLENDER_IO_PF_GATE: this thread reads for the decode
    // 149-cold SLENDER_COLD_OVERLAP: 0 off, 1 overlap, 2 measure only, 3 overlap + zero-copy, 4 zero-copy only.
    // 0.2.0: unset, 4 for the GGUF read in place on Linux (zero-copy needs the page cache's residency query), else 0
    static const int cold_env = [] {
        const char* v = std::getenv("SLENDER_COLD_OVERLAP");
        return v == nullptr || v[0] == '\0' ? -1 : std::clamp(std::atoi(v), 0, 4);
    }();
    d.cold_mode = cold_env >= 0 ? cold_env : (d.src != nullptr && d.src->linux_file_defaults() ? 4 : 0);
    pt("begin");
    d.src->begin_layer(d.layers, ids, n_tok * k);
    pt("begun");
    // SLENDER_ROUTE_TRACE=<path> (measurement only): the routing as it happens, one record per layer-window:
    // int64 microseconds, int32 layer, int32 rows, int32 experts per row, then rows x experts int32 ids
    static std::FILE* route_trace = [] {
        const char* v = std::getenv("SLENDER_ROUTE_TRACE");
        return v != nullptr && *v != 0 ? std::fopen(v, "ab") : nullptr;
    }();
    if (route_trace != nullptr) {
        static std::mutex route_mu;
        const std::lock_guard<std::mutex> lk(route_mu);
        const int64_t us = std::chrono::duration_cast<std::chrono::microseconds>(c0.time_since_epoch()).count();
        const int32_t head[3] = {(int32_t) d.layers, (int32_t) n_tok, (int32_t) k};
        std::fwrite(&us, sizeof us, 1, route_trace);
        std::fwrite(head, sizeof head, 1, route_trace);
        std::fwrite(ids, sizeof(int32_t), (size_t) (n_tok * k), route_trace);
        if (d.layers == 0) std::fflush(route_trace);
    }
    // SLENDER_ADAPT_TAIL_WEIGHT=W (opt-in, default 1): what a route at the skip rank or lower counts for the caches.  Missed there it
    // costs nothing (SLENDER_ROUTE_TAIL_SKIP), so a slot it holds saves no CPU time.  Below 1 changes the output, as the skip does.
    const float usage_tail_w = adapt_usage_tail_weight();
    if (d.layers == 0 && d.slru_enabled()) {
        ++d.slru_tick;
        if (d.slru_tick == 0) d.slru_tick = 1;
    }
    if (!d.usage.empty()) {
        if (d.defer_usage) {
            if (d.layers >= 0) {
                const size_t off = d.deferred_usage_ids.size();
                d.deferred_usage_layers.push_back({(int32_t) d.layers, (int32_t) n_tok, (int32_t) k, off});
                d.deferred_usage_ids.insert(d.deferred_usage_ids.end(), ids, ids + (size_t) (n_tok * k));
            }
        } else {
            const int usage_tail = usage_tail_w != 1.0f ? tail_skip_rank() : 0;
            const bool slru_on = d.slru_enabled();
            for (int64_t i = 0; i < n_tok * k; ++i)
                if (ids[i] >= 0 && ids[i] < d.n_expert) {
                    d.usage[(size_t) d.layers * (size_t) d.n_expert + (size_t) ids[i]] += usage_tail > 0 && i % k >= usage_tail ? usage_tail_w : 1.0f;
                    if (slru_on) d.slru_note_route(d.layers, ids[i], d.slru_tick);
                }
        }
    }
    // ---- plan v0.3 P6: the GPU's share, decided and published FIRST so the GPU starts while the CPU works.
    // Distinct experts in routing order; resident ones and the last pcie_num/256 of the missed ones go to the GPU.
    const int64_t n = n_tok * k;
    int32_t kind[kMaxWindowEntries];       // per entry: -1 CPU, 0 VRAM, 1 PCIe, -2 skipped, -3 the alternate pack (SLENDER_TAIL_ALT)
    TailAlt* const ta = native ? tail_alt() : nullptr;
    const int64_t h_dim = (ta != nullptr && d.layers >= 0 && (size_t) d.layers < ta->fmt.size() && ta->fmt[(size_t) d.layers].n_embd > 0)
                              ? ta->fmt[(size_t) d.layers].n_embd
                              : ((native && d.layers >= 0 && (size_t) d.layers < lay.fmt.size() && lay.fmt[(size_t) d.layers].n_embd > 0)
                                     ? lay.fmt[(size_t) d.layers].n_embd
                                     : (int64_t) H);
    int n_alt = 0;
    int32_t alt_e[kTailAltMax];
    if (d.plan != nullptr && n <= kMaxWindowEntries && n <= d.plan->cap) {
        int64_t distinct[kMaxWindowEntries];
        int16_t next_of[kMaxWindowEntries], tail_of[kMaxWindowEntries], q_of[kMaxWindowEntries], nt_of[kMaxWindowEntries];
        int nd = 0, nmiss = 0;
        // a helper GPU (RemoteExperts) holding the expert computes it in its own VRAM once begin() claims the row: like
        // the peer tier's, such an expert is no miss of this plan and never part of the PCIe share, which would read it
        // over the primary's link instead (2x RX 6900 XT, IQ3_S, --remote-expert-opt with the probed share 0.39: ~4
        // helper experts per layer-window moved to PCIe, 59 ms per window against 34 ms)
        auto helper_holds = [&](int32_t e) {
            for (int r = 0; r < d.remote_count; ++r)
                if (d.remote[r]->holds(d.layers, e)) return true;
            return false;
        };
        // O(n) dedup with stack table for n_expert <= 512 (reusable heap table otherwise) and per-group linked lists.
        int16_t seen_stack[512];
        static thread_local std::vector<int16_t> seen_heap;
        const bool use_stack = d.n_expert <= 512;
        int16_t* seen = seen_stack;
        if (use_stack) {
            if (d.n_expert > 0) std::memset(seen_stack, -1, (size_t) d.n_expert * sizeof(int16_t));
        } else {
            if ((int64_t) seen_heap.size() < d.n_expert) seen_heap.assign((size_t) d.n_expert, -1);
            seen = seen_heap.data();
        }
        for (int64_t i = 0; i < n; ++i) {
            next_of[i] = -1;
            const int32_t e = ids[i];
            int q = -1;
            if (e >= 0 && e < d.n_expert) {
                q = seen[(size_t) e];
            } else {
                for (int qq = 0; qq < nd; ++qq)
                    if (ids[distinct[qq]] == e) { q = qq; break; }
            }
            if (q < 0) {
                q = nd++;
                distinct[q] = i;
                tail_of[q] = (int16_t) i;
                nt_of[q] = 1;
                if (e >= 0 && e < d.n_expert) {
                    seen[(size_t) e] = (int16_t) q;
                    if (d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] < 0 &&
                        !(d.peer != nullptr && d.peer->has(d.layers, e)) &&
                        !(d.coproc != nullptr && d.coproc->has(d.layers, e)) && !helper_holds(e)) ++nmiss;
                }
            } else {
                next_of[tail_of[q]] = (int16_t) i;
                tail_of[q] = (int16_t) i;
                ++nt_of[q];
            }
            q_of[i] = (int16_t) q;
        }
        if (!use_stack) {
            for (int q = 0; q < nd; ++q) {
                const int32_t e = ids[distinct[q]];
                if (e >= 0 && e < d.n_expert) seen[(size_t) e] = -1;
            }
        }
        // SLENDER_ROUTE_TAIL_SKIP=R (default 7 on CUDA serve, =0 off; changes the output): a missed expert that EVERY token of the window routes
        // only at rank >= R (the smallest weights of the top-10) is neither copied nor computed; its contribution is
        // zero, without renormalisation (the others keep the weight the router gave them).  Less PCIe and CPU work.
        const int tail_rank = tail_skip_rank();
        // SLENDER_ROUTE_TAIL_SKIP_FILE=R (opt-in, 1-9, changes the output): the same skip from rank R up, but only for an expert that
        // would be read from the file.  One in the RAM tier keeps the SLENDER_ROUTE_TAIL_SKIP rank.  Needs that skip on.
        static const int tail_file_rank = [] {
            const char* v = std::getenv("SLENDER_ROUTE_TAIL_SKIP_FILE");
            const int r = v != nullptr ? std::atoi(v) : 0;
            if (r > 0 && r < 10) std::fprintf(stderr, "slenderengine serve: SLENDER_ROUTE_TAIL_SKIP_FILE=%d is on: a file read routed at rank %d or lower by every token of a window is skipped\n", r, r);
            return r > 0 && r < 10 ? r : 0;
        }();
        const int tail_low = tail_file_rank > 0 && tail_file_rank < tail_rank ? tail_file_rank : tail_rank;
        bool skip_d[kMaxWindowEntries];
        for (int q = 0; q < nd; ++q) skip_d[q] = false;
        if (tail_rank > 0 && d.peer == nullptr && d.remote_count == 0) {
            int minr[kMaxWindowEntries];
            for (int q = 0; q < nd; ++q) minr[q] = 99;
            for (int64_t i = 0; i < n; ++i) {
                const int q = q_of[i];
                minr[q] = std::min(minr[q], (int) (i % k));
            }
            for (int q = 0; q < nd; ++q) {
                const int32_t e = ids[distinct[q]];
                if (e < 0 || e >= d.n_expert || minr[q] < tail_low) continue;
                if (d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) continue;   // resident
                if (d.coproc != nullptr && d.coproc->has(d.layers, e)) continue;   // resident on co-processor GPU
                if (minr[q] < tail_rank && d.src->in_ram_tier(d.layers, e)) continue;   // SLENDER_ROUTE_TAIL_SKIP_FILE: in RAM, so kept
                // BND-2 SLENDER_ROUTE_TAIL_SKIP_FILE_LAYERS=a-b[,c-d] (opt-in): the file skip's lower rank only in these layers;
                // the other layers keep the SLENDER_ROUTE_TAIL_SKIP rank (protected layers).  Unset: every layer.
                static const std::vector<uint8_t> file_layers = [] {
                    std::vector<uint8_t> m;
                    const char* v = std::getenv("SLENDER_ROUTE_TAIL_SKIP_FILE_LAYERS");
                    if (v == nullptr || *v == 0) return m;
                    m.assign(256, 0);
                    std::string s = v;
                    for (size_t from = 0; from < s.size();) {
                        size_t c = s.find(',', from);
                        if (c == std::string::npos) c = s.size();
                        const std::string part = s.substr(from, c - from);
                        from = c + 1;
                        const size_t dash = part.find('-');
                        const int a = std::atoi(part.c_str());
                        const int b = dash == std::string::npos ? a : std::atoi(part.c_str() + dash + 1);
                        for (int l = std::max(0, a); l <= std::min(255, b); ++l) m[(size_t) l] = 1;
                    }
                    std::fprintf(stderr, "slenderengine serve: SLENDER_ROUTE_TAIL_SKIP_FILE_LAYERS=%s: the file skip's rank applies only in these layers\n", v);
                    return m;
                }();
                if (minr[q] < tail_rank && !file_layers.empty() && (d.layers >= (int64_t) file_layers.size() || !file_layers[(size_t) d.layers])) continue;
                skip_d[q] = true;
                --nmiss;
                ++d.tail_experts;
            }
        }
        // Q6-TAILQ SLENDER_TAIL_ALT: tail experts that would be file reads come from the alternate pack instead
        bool alt_d[kMaxWindowEntries];
        for (int q = 0; q < nd; ++q) alt_d[q] = false;
        if (ta != nullptr && d.peer == nullptr && d.remote_count == 0) {
            int minr[kMaxWindowEntries];
            for (int q = 0; q < nd; ++q) minr[q] = 99;
            for (int64_t i = 0; i < n; ++i) {
                const int q = q_of[i];
                minr[q] = std::min(minr[q], (int) (i % k));
            }
            // IQ-UP SLENDER_TAIL_ALT_FORCE_LAYERS=a-b[,c-d] (opt-in, quality screen only): in these layers EVERY routed expert, resident
            // or not, is computed from the alternate pack (a hybrid pack's numbers for those layers, without building one; slow: the
            // VRAM and RAM copies are bypassed there); the other layers use no alternate at all.  Unset: the rank rule above.
            static const std::vector<uint8_t> force_layers = [] {
                std::vector<uint8_t> m;
                const char* v = std::getenv("SLENDER_TAIL_ALT_FORCE_LAYERS");
                if (v == nullptr || *v == 0) return m;
                m.assign(256, 0);
                const std::string s = v;
                for (size_t from = 0; from < s.size();) {
                    size_t c = s.find(',', from);
                    if (c == std::string::npos) c = s.size();
                    const std::string part = s.substr(from, c - from);
                    from = c + 1;
                    const size_t dash = part.find('-');
                    const int a = std::atoi(part.c_str());
                    const int b = dash == std::string::npos ? a : std::atoi(part.c_str() + dash + 1);
                    for (int l = std::max(0, a); l <= std::min(255, b); ++l) m[(size_t) l] = 1;
                }
                std::fprintf(stderr, "slenderengine serve: SLENDER_TAIL_ALT_FORCE_LAYERS=%s: every expert of these layers from the alternate pack\n", v);
                return m;
            }();
            const bool forced = !force_layers.empty() && d.layers < (int64_t) force_layers.size() && force_layers[(size_t) d.layers];
            for (int q = 0; q < nd && n_alt < kTailAltMax && (force_layers.empty() || forced); ++q) {
                const int32_t e = ids[distinct[q]];
                if (skip_d[q] || e < 0 || e >= d.n_expert) continue;
                const bool resident = d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0;
                // ROUTE70 SLENDER_TAIL_ALT_TOP=r (opt-in, quality screen only): instead of the tail rule, an expert that some token of the
                // window routes at rank <= r is computed on the CPU from the alternate pack, resident or not (Q6 for the top entries)
                static const int alt_top = [] {
                    const char* v = std::getenv("SLENDER_TAIL_ALT_TOP");
                    if (v == nullptr || *v == 0) return -1;
                    const int r = std::atoi(v);
                    std::fprintf(stderr, "slenderengine serve: SLENDER_TAIL_ALT_TOP=%d: experts routed at rank <= %d by any token of a window from the alternate pack\n", r, r);
                    return r;
                }();
                // SLENDER_TAIL_ALT_TOP_NONRES=1: only experts not resident in VRAM (those already on the CPU path)
                static const bool alt_top_nonres = [] { const char* v = std::getenv("SLENDER_TAIL_ALT_TOP_NONRES"); return v != nullptr && v[0] == '1'; }();
                if (alt_top >= 0 && !forced) {
                    if (minr[q] > alt_top) continue;
                    if (alt_top_nonres && resident) continue;
                } else if (!forced) {
                    if (minr[q] < ta->rank) continue;
                    if (resident) continue;                                                           // resident
                    if (d.src->in_ram_tier(d.layers, e)) continue;                                    // a RAM read: cheap
                }
                if (!ta->issue(d.layers, e, n_alt)) continue;                                         // read failed to start: main pack
                alt_d[q] = true;
                alt_e[n_alt++] = e;
                if (!resident) --nmiss;
            }
            if (n_alt > 0) {
                const long long u = ta->used.fetch_add(n_alt, std::memory_order_relaxed) + n_alt;
                if (u / 200000 != (u - n_alt) / 200000)
                    std::fprintf(stderr, "slenderengine: SLENDER_TAIL_ALT: %lld experts from the alternate pack so far\n", u);
            }
        }
        // SLENDER_PCIE_BALANCE (opt-in, #1548): the count comes from the measured CPU and GPU costs instead of the share.
        // Otherwise use a rounded/dithered cross-layer fractional accumulator (strictly 0 when d.pcie_num == 0) so small
        // miss counts do not floor-to-zero every layer.
        const bool pcie_ok = (d.pcie_num > 0 || d.pcie_model.on) && d.src->pcie_layer(d.layers);
        int fixed = 0;
        if (pcie_ok && d.pcie_num > 0 && nmiss > 0) {
            const int acc = d.pcie_err + nmiss * d.pcie_num;
            fixed = std::clamp((acc + 128) >> 8, 0, nmiss);
            d.pcie_err = std::clamp(acc - fixed * 256, -128, 127);
        }
        // SLENDER_PCIE_MIN1 (default ON, opt-out =0): when calibrated PcieModel is ready, use exact min-makespan
        // p* = argmin_p max(T_cpu(nmiss - p), T_pcie_exposed(p)) and drop forced min-1 whenever
        // T_cpu(nmiss) < T_pcie_exposed(1) (with a lightweight 1-in-64 probe so calibration stays fresh).
        static const bool pcie_min1 = [] {
            const char* v = std::getenv("SLENDER_PCIE_MIN1");
            return v == nullptr || v[0] == '\0' ? true : std::atoi(v) != 0;
        }();
        const bool fetch_can_l = d.fetch_can(d.layers);
        int m = 0;
        if (pcie_ok && nmiss > 0) {
            PcieModel& pm = d.pcie_model;
            if (pm.ready()) {
                auto t_cpu = [&](int p) -> double {
                    const int nc = nmiss - p;
                    const double p_exp = (std::max)(0.0, (double) p - pm.la_expected_free(p));
                    return nc > 0 ? (pm.a + pm.c * (double) nc + pm.d * p_exp) : pm.p0;
                };
                auto t_pcie = [&](int p) -> double {
                    if (p == 0) return pm.g0;
                    const double p_exp = (std::max)(0.0, (double) p - pm.la_expected_free(p));
                    if (p_exp <= 1e-6) return pm.g0;
                    return pm.gpu_fit_pos ? (std::max)(pm.g0, pm.g1 + pm.g * p_exp)
                                          : (pm.g0 + pm.g * p_exp);
                };
                const double t_cpu_all = t_cpu(0);
                const double t_pcie_1 = t_pcie(1);
                const double mk0 = (std::max)(t_cpu_all, t_pcie(0));
                const double mk1 = (std::max)(t_cpu(1), t_pcie_1);
                const bool serial_slow = !pm.pcie_overlap && pm.link_gbps > 0.0 && pm.link_gbps < 10.0;
                const bool cpu_beats_pcie1 = (t_cpu_all < t_pcie_1) || (!pm.pcie_overlap && mk1 > mk0 + 1e-3);
                const bool min1_ok = pcie_min1 && !serial_slow && !cpu_beats_pcie1 && (nmiss >= 2 && fetch_can_l);
                const int p_lo = min1_ok ? 1 : 0;
                double best = 1e300;
                int p_star = p_lo;
                for (int p = p_lo; p <= nmiss; ++p) {
                    const double mk = (std::max)(t_cpu(p), t_pcie(p));
                    const double margin = (!pm.pcie_overlap && p > p_lo) ? (std::max)(0.005, 0.02 * best) : 1e-6;
                    if (mk < best - margin) {
                        best = mk;
                        p_star = p;
                    }
                }
                if (nmiss == 1 && p_star == 0 && !cpu_beats_pcie1) {
                    const double mk0 = (std::max)(t_cpu(0), t_pcie(0));
                    const double mk1 = (std::max)(t_cpu(1), t_pcie(1));
                    if (mk1 <= mk0 + 1e-3) p_star = 1;
                }
                m = p_star;
                // Lightweight 1-in-64 probe so calibration stays fresh without stalling fast CPU pools
                // (faster 1-in-4 warmup while lookahead hit rate has < 16 observations).
                if (m == 0) {
                    const uint32_t mask = (pm.la_cap > 0 && pm.la_prev_checked < 16) ? 3u : 63u;
                    if ((++pm.explore_zero & mask) == 0) m = 1;
                } else if (m == nmiss) {
                    if ((++pm.explore & 63u) == 0) m = nmiss - 1;
                } else if (!pm.gpu_fit_pos && m == 1 && (++pm.explore & 63u) == 0) {
                    m = (std::min)(nmiss, 2);
                }
            } else if (pm.on) {
                if (pm.ngpu_p < 4) m = 1;
                else if (pm.ncpu < 8) m = 0;
                else m = (pcie_min1 && nmiss >= 2 && (fetch_can_l || d.pcie_num > 0)) ? (std::max)(fixed, 1) : fixed;
            } else {
                const bool want_min1 = pcie_min1 &&
                                       ((nmiss >= 2 && (fetch_can_l || d.pcie_num > 0)) ||
                                        (nmiss == 1 && fetch_can_l));
                m = want_min1 ? (std::max)(fixed, 1) : fixed;
            }
        }
        int groups = 0, entries = 0, fetches = 0;
        GpuPlanSink& P = *d.plan;
        const uint8_t* dma_src[64];
        int64_t pcie_i0[64];
        int miss_q[kMaxWindowEntries];
        int n_real_miss = 0;
        for (int q = 0; q < nd; ++q) {
            const int64_t i0 = distinct[q];
            const int32_t e = ids[i0];
            int kd = -1;
            unsigned long long ptr = 0;
            if (skip_d[q]) {                       // SLENDER_ROUTE_TAIL_SKIP: neither copied nor computed
                for (int64_t i = i0; i >= 0; i = next_of[i]) kind[i] = -2;
                continue;
            }
            if (alt_d[q]) {                        // SLENDER_TAIL_ALT: the CPU, from the alternate pack's blob
                for (int64_t i = i0; i >= 0; i = next_of[i]) kind[i] = -3;
                continue;
            }
            if (e >= 0 && e < d.n_expert) {
                const int32_t slot = d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e];
                if (slot >= 0) {
                    kd = 0;
                    ptr = (unsigned long long) (d.cache_base + (d.cache_slot_off ? (size_t) d.cache_slot_off[slot]
                                                                                 : (size_t) slot * (size_t) d.cache_blob));
                } else if (d.peer != nullptr && d.peer->has(d.layers, e)) {
                    kd = 2;                        // multi-GPU: the second GPU computes it
                } else if (d.coproc != nullptr && d.coproc->has(d.layers, e)) {
                    kd = kKindCoproc;              // heterogeneous co-processor GPU computes it over SHM
                } else if (helper_holds(e)) {
                    // left to the helper: kind -1 until RemoteExperts::begin() claims the row (see above)
                } else if (d.fs != nullptr && d.fs->take(d.layers, e, ptr)) {
                    kd = 0;                        // Foresight: a landed swap-space slot holds it - a GPU group like a hit
                } else {
                    if (d.fs != nullptr) d.fs->note_miss(d.src, d.layers, e);
                    miss_q[n_real_miss++] = q;
                }
            }
            for (int64_t i = i0; i >= 0; i = next_of[i]) kind[i] = kd;
            if (kd != 0) continue;                 // the VRAM groups first; the PCIe groups below
            P.ptr[groups] = ptr;
            P.start[groups] = entries;
            for (int64_t i = i0; i >= 0; i = next_of[i]) {
                P.dst[entries] = (int32_t) i;
                P.tok[entries] = (int32_t) (i / k);
                ++entries;
            }
            ++groups;
        }
        // Smart pinned-miss selection: under SLENDER_ADAPT_FETCH, prioritize the layer's most-routed pinned misses
        // (`usage` descending, tie-broken by current-window token count `nt` descending) so hot misses cross PCIe
        // and admit into evicted VRAM slots. Otherwise (Wave 6 W6-B), prioritize highest-`nt` (`nt=4,3,2`) pinned
        // misses FIRST: PCIe blob transfer cost is independent of `nt` while CPU compute scales with `nt`.
        const bool fetch_on = m > 0 && d.fetch_can(d.layers);
        const float* use = d.usage.empty() ? nullptr : d.usage.data() + (size_t) d.layers * (size_t) d.n_expert;
        if (m > 0 && pcie_ok && n_real_miss > 0) {
            const int max_fetch = (std::min)(m, (int) (std::min)((int64_t) P.staging_cap, int64_t{64}));
            if (fetch_on) {
                int cand_q[kMaxWindowEntries];
                int n_cand = 0;
                for (int mi = 0; mi < n_real_miss; ++mi) {
                    const int q = miss_q[mi];
                    const int64_t i0 = distinct[q];
                    const int32_t e = ids[i0];
                    if (!d.src->pinned(d.layers, e)) continue;
                    if (P.pcie_mode != 0 && d.src->device_alias(d.layers, e) == nullptr) continue;
                    cand_q[n_cand++] = q;
                }
                std::stable_sort(cand_q, cand_q + n_cand, [&](int a, int b) {
                    const float ua = use[ids[distinct[a]]], ub = use[ids[distinct[b]]];
                    if (ua != ub) return ua > ub;
                    return nt_of[a] > nt_of[b];
                });
                for (int j = 0; j < n_cand && fetches < max_fetch; ++j) {
                    const int64_t i0 = distinct[cand_q[j]];
                    const int32_t e = ids[i0];
                    const uint8_t* src = d.src->blob(d.layers, e);
                    if (src == nullptr) continue;
                    for (int64_t i = i0; i >= 0; i = next_of[i]) kind[i] = 1;
                    dma_src[fetches] = src;
                    pcie_i0[fetches] = i0;
                    ++fetches;
                }
            } else {
                struct PcieCand { int q; int16_t nt; int mi; };
                PcieCand cand[kMaxWindowEntries];
                int n_cand = 0;
                for (int mi = 0; mi < n_real_miss; ++mi) {
                    const int q = miss_q[mi];
                    const int64_t i0 = distinct[q];
                    const int32_t e = ids[i0];
                    if (!d.src->pinned(d.layers, e)) continue;
                    if (P.pcie_mode != 0 && d.src->device_alias(d.layers, e) == nullptr) continue;
                    cand[n_cand++] = {q, nt_of[q], mi};
                }
                std::stable_sort(cand, cand + n_cand, [](const PcieCand& a, const PcieCand& b) {
                    if (a.nt != b.nt) return a.nt > b.nt;
                    return a.mi > b.mi;
                });
                for (int j = 0; j < n_cand && fetches < max_fetch; ++j) {
                    const int64_t i0 = distinct[cand[j].q];
                    const int32_t e = ids[i0];
                    const uint8_t* src = d.src->blob(d.layers, e);
                    if (src == nullptr) continue;
                    for (int64_t i = i0; i >= 0; i = next_of[i]) kind[i] = 1;
                    dma_src[fetches] = src;
                    pcie_i0[fetches] = i0;
                    ++fetches;
                }
            }
        }
        P.start[groups] = entries;
        const int vram_entries = entries;
        const uint64_t bb = lay.blob_bytes(d.layers);
        for (int q = 0; q < fetches; ++q) {       // the PCIe groups: staging slot q, entries after the VRAM ones
            const int64_t i0 = pcie_i0[q];
            P.ptr2[q] = P.pcie_mode != 0 ? (unsigned long long) d.src->device_alias(d.layers, ids[i0])
                                 : P.staging + (unsigned long long) q * (unsigned long long) bb;
            P.start2[q] = entries;
            for (int64_t i = i0; i >= 0; i = next_of[i]) {
                P.dst[entries] = (int32_t) i;
                P.tok[entries] = (int32_t) (i / k);
                ++entries;
            }
            ++d.pcie_experts;
        }
        if (P.dst2 != nullptr)
            for (int q = 0; q < fetches; ++q) P.dst2[q] = 0;   // staging (always clear even when fetch_admit is paused)
        if (P.bytes2 != nullptr)
            for (int q = 0; q < fetches; ++q) P.bytes2[q] = (uint32_t) lay.blob_bytes(d.layers, ids[pcie_i0[q]]);
        if (fetch_on && fetches > 0) {
            // the fetched experts routed enough, most-routed first, each against the next least-routed resident expert
            // of the layer that the window does not route (its slot is read by nothing until the next window)
            const size_t lb = (size_t) d.layers * (size_t) d.n_expert;
            if (d.fetch_mark.size() != (size_t) d.n_expert) d.fetch_mark.assign((size_t) d.n_expert, 0);
            for (int64_t i = 0; i < n; ++i)
                if (ids[i] >= 0 && ids[i] < d.n_expert) d.fetch_mark[(size_t) ids[i]] = 1;
            int cq[64], nc = 0;
            for (int q = 0; q < fetches; ++q) {
                const int32_t e = ids[pcie_i0[q]];
                if (use[e] >= d.fetch_min && (d.in_flight.empty() || d.in_flight[lb + (size_t) e] == 0)) cq[nc++] = q;
            }
            std::stable_sort(cq, cq + nc, [&](int a, int b) { return use[ids[pcie_i0[a]]] > use[ids[pcie_i0[b]]]; });
            int layer_eligible_victims = 0;
            bool layer_any_ram_res = false;
            if (lay.mixed_experts && nc > 0) {
                // Item 7 Stage 4: hierarchical victim matching for multi-tier sized VRAM slots (zero VRAM overflow).
                float cand_u[64];
                uint64_t cand_req[64];
                int32_t matched_v[64];
                for (int j = 0; j < nc; ++j) {
                    const int32_t e = ids[pcie_i0[cq[j]]];
                    cand_u[j] = use[e];
                    cand_req[j] = (uint64_t) ExpertCache::slot_stride((int64_t) lay.blob_bytes(d.layers, e),
                                                                      d.cache_slot_guard);
                }
                int32_t ve_stack[512];
                float vu_stack[512];
                uint64_t vr_stack[512];
                std::vector<int32_t> ve_heap;
                std::vector<float> vu_heap;
                std::vector<uint64_t> vr_heap;
                int32_t* ve = ve_stack;
                float* vu = vu_stack;
                uint64_t* vr = vr_stack;
                if (d.n_expert > 512) {
                    ve_heap.resize((size_t) d.n_expert);
                    vu_heap.resize((size_t) d.n_expert);
                    vr_heap.resize((size_t) d.n_expert);
                    ve = ve_heap.data();
                    vu = vu_heap.data();
                    vr = vr_heap.data();
                }
                int nv = 0;
                for (int32_t e = 0; e < (int32_t) d.n_expert; ++e) {
                    const int32_t slot = d.res_mut[lb + (size_t) e];
                    if (slot < 0 || d.fetch_mark[(size_t) e] != 0 ||
                        (!d.in_flight.empty() && d.in_flight[lb + (size_t) e] != 0) ||
                        (d.fetch_pin != nullptr && d.fetch_pin[lb + (size_t) e] != 0) ||
                        (d.fetch_require_ram_victim && !d.src->in_ram_tier(d.layers, e))) continue;
                    const uint64_t room = d.cache_slot_off
                                              ? (d.cache_slot_off[(size_t) slot + 1] - d.cache_slot_off[(size_t) slot])
                                              : (uint64_t) d.cache_blob;
                    ve[nv] = e;
                    vu[nv] = use[e];
                    vr[nv] = room;
                    ++nv;
                }
                layer_eligible_victims = nv;
                match_fetch_victims_hierarchical(cand_u, cand_req, nc, ve, vu, vr, nv, d.fetch_margin, matched_v);
                for (int j = 0; j < nc; ++j) {
                    const int32_t v = matched_v[j];
                    if (v < 0) continue;
                    const int q = cq[j];
                    const int32_t e = ids[pcie_i0[q]];
                    const int32_t slot = d.res_mut[lb + (size_t) v];
                    P.dst2[q] = (unsigned long long) (d.cache_base + (d.cache_slot_off ? (size_t) d.cache_slot_off[slot]
                                                                                       : (size_t) slot * (size_t) d.cache_blob));
                    d.res_mut[lb + (size_t) v] = -1;   // kNotResident
                    d.res_mut[lb + (size_t) e] = slot;
                    d.slru_reset_tail_hits(d.layers, e);
                    d.slru_reset_tail_hits(d.layers, v);
                    ++d.fetch_admitted;
                    d.res_dirty = true;
                    d.res_dirty_idx.push_back((int32_t) (lb + (size_t) v));
                    d.res_dirty_idx.push_back((int32_t) (lb + (size_t) e));
                    if (d.fetch_log_on) d.fetch_log.emplace_back((int64_t) (lb + (size_t) e), slot);
                }
            } else {
                int32_t vic[64];
                int nv = 0;
                for (int32_t e = 0; e < (int32_t) d.n_expert && nc > 0; ++e) {
                    if (d.res_mut[lb + (size_t) e] < 0 || d.fetch_mark[(size_t) e] != 0 ||
                        (!d.in_flight.empty() && d.in_flight[lb + (size_t) e] != 0) ||
                        (d.fetch_pin != nullptr && d.fetch_pin[lb + (size_t) e] != 0) ||
                        (d.fetch_require_ram_victim && !d.src->in_ram_tier(d.layers, e))) continue;
                    if (nv < nc) vic[nv++] = e;
                    else if (use[e] < use[vic[nv - 1]]) vic[nv - 1] = e;
                    else continue;
                    for (int j = nv - 1; j > 0 && use[vic[j]] < use[vic[j - 1]]; --j) std::swap(vic[j], vic[j - 1]);
                }
                layer_eligible_victims = nv;
                for (int j = 0; j < nc && j < nv; ++j) {
                    const int q = cq[j];
                    const int32_t e = ids[pcie_i0[q]], v = vic[j];
                    if (use[e] < use[v] + d.fetch_margin) break;
                    const int32_t slot = d.res_mut[lb + (size_t) v];
                    P.dst2[q] = (unsigned long long) (d.cache_base + (d.cache_slot_off ? (size_t) d.cache_slot_off[slot]
                                                                                       : (size_t) slot * (size_t) d.cache_blob));
                    d.res_mut[lb + (size_t) v] = -1;   // kNotResident
                    d.res_mut[lb + (size_t) e] = slot;
                    d.slru_reset_tail_hits(d.layers, e);
                    d.slru_reset_tail_hits(d.layers, v);
                    ++d.fetch_admitted;
                    d.res_dirty = true;
                    d.res_dirty_idx.push_back((int32_t) (lb + (size_t) v));
                    d.res_dirty_idx.push_back((int32_t) (lb + (size_t) e));
                    if (d.fetch_log_on) d.fetch_log.emplace_back((int64_t) (lb + (size_t) e), slot);
                }
            }
            if (d.fetch_require_ram_victim && nc == 0) {
                for (int32_t e = 0; e < (int32_t) d.n_expert; ++e) {
                    if (d.res_mut[lb + (size_t) e] >= 0 && d.src->in_ram_tier(d.layers, e)) {
                        layer_any_ram_res = true;
                        break;
                    }
                }
            }
            if (should_mark_fetch_avail(d.fetch_require_ram_victim, layer_eligible_victims, layer_any_ram_res) &&
                (size_t) d.layers < d.fetch_avail.size())
                d.fetch_avail[(size_t) d.layers] = 1;
            for (int64_t i = 0; i < n; ++i)
                if (ids[i] >= 0 && ids[i] < d.n_expert) d.fetch_mark[(size_t) ids[i]] = 0;
        }
        if (d.slru_write_through) {
            for (int q = 0; q < fetches; ++q)
                if (P.dst2 == nullptr || P.dst2[q] == 0) d.slru_note_pcie_miss(d.layers, ids[pcie_i0[q]], d.slru_tick);
        }
        P.start2[fetches] = entries;
        P.counts[0] = groups;
        P.counts[1] = entries;
        P.counts[2] = fetches;
        // Wave 2C: entries == n iff every routed entry is VRAM (kind 0) or PCIe (kind 1) — zero CPU misses,
        // zero tail-skips, zero peer/remote, zero out-of-range ids — so publish_plan can raise h_flag_ early
        // alongside h_flagA_ and this layer can skip the post-publish CPU scan/setup loop.
        const bool all_gpu_pcie = (entries == n && d.peer == nullptr && d.remote_count == 0);
        P.counts[3] = all_gpu_pcie ? 1 : 0;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        pt("publish", fetches);
        if (P.publish) P.publish(P.ctx);
        pt("fetch", fetches);
        if (P.fetch) P.fetch(P.ctx, dma_src, P.pcie_mode != 0 ? 0 : fetches, (size_t) bb);   // the copy engine, beside the CPU's work
        if (all_gpu_pcie && g_atr == nullptr) {
            static const bool dec_batch_fp = [] { const char* v = std::getenv("SLENDER_DEC_BATCH"); return v == nullptr || std::atoi(v) != 0; }();
            static const bool device_plan_fp = [] { const char* v = std::getenv("SLENDER_VERIFY_DEVICE_PLAN"); return v != nullptr && std::atoi(v) != 0; }();
            static const bool has_layer_trace = [] { const char* v = std::getenv("SLENDER_LAYER_TRACE"); return v != nullptr && *v != 0; }();
            if (dec_batch_fp && !device_plan_fp && !has_layer_trace) {
                d.cache_hits += vram_entries;
                d.offload_entries += (entries - vram_entries);
                P.cpu_jobs = 0;
                const auto c4 = std::chrono::steady_clock::now();
                d.ms_plan += std::chrono::duration<double, std::milli>(c4 - c0).count();
                pt("ran");
                ++d.layers;
                d.experts += n;
                return;
            }
        }
    } else {
        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            kind[i] = (e >= 0 && e < d.n_expert && d.host_res != nullptr &&
                       d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) ? 0
                    : (e >= 0 && e < d.n_expert && d.peer != nullptr && d.peer->has(d.layers, e)) ? 2
                    : (e >= 0 && e < d.n_expert && d.coproc != nullptr && d.coproc->has(d.layers, e)) ? kKindCoproc : -1;
        }
    }
    if (d.peer != nullptr) {                 // multi-GPU: start the second GPU's share before the CPU's own work
        std::string perr;
        if (!d.peer->launch(d.layers, x_f, ids, n_tok, k, kind, perr, out)) {
            std::fprintf(stderr, "slenderengine: %s (layer %lld)\n", perr.c_str(), (long long) d.layers);
            d.failed = true;
            d.fail = "the peer GPU's experts could not be launched";
            d.fail_layer = d.layers;
            return;
        }
    }
    if (d.coproc != nullptr) {               // heterogeneous co-processor: launch before CPU work for 3-way overlap
        std::string cerr;
        if (!d.coproc->launch(d.layers, x_f, ids, n_tok, k, kind, h_dim, cerr)) {
            std::fprintf(stderr, "slenderengine: %s (layer %lld)\n", cerr.c_str(), (long long) d.layers);
            d.failed = true;
            d.fail = "the co-processor GPU's experts could not be launched";
            d.fail_layer = d.layers;
            return;
        }
    }
    if (d.remote_count > 0) {
        static thread_local std::string remote_error;
        for (int r = 0; r < d.remote_count; ++r) {
            if (!d.remote[r]->begin(d.layers, x_f, ids, n_tok, k, kind, d.host_res, remote_error)) {
                d.failed = true; d.fail = remote_error.c_str(); d.fail_layer = d.layers; return;
            }
            for (int64_t i = 0; i < n; ++i) if (d.remote[r]->owns(i)) kind[i] = 2;
        }
    }
    static const bool dec_batch = [] { const char* v = std::getenv("SLENDER_DEC_BATCH"); return v == nullptr || std::atoi(v) != 0; }();
    // the GPU's copy_rows_from_mapped zeroes the rows it computed itself (dec_batch); SLENDER_VERIFY_DEVICE_PLAN's
    // copy_or_zero_from_mapped copies every row, so there the host still zeroes them
    static const bool device_plan = [] { const char* v = std::getenv("SLENDER_VERIFY_DEVICE_PLAN"); return v != nullptr && std::atoi(v) != 0; }();
    const bool gpu_zeroes_hits = (d.plan != nullptr && n <= kMaxWindowEntries && n <= d.plan->cap && dec_batch && !device_plan);
    uint64_t tok_used = 0, tok_alt = 0;
    bool any_cpu = false;
    for (int64_t i = 0; i < n; ++i) {
        if (kind[i] == -1) {
            any_cpu = true;
            const int64_t t = i / k;
            if (t < 64) tok_used |= 1ull << t;
        } else if (kind[i] == -3) {
            any_cpu = true;
            const int64_t t = i / k;
            if (t < 64) { tok_used |= 1ull << t; tok_alt |= 1ull << t; }
        }
    }   // -2: skipped (SLENDER_ROUTE_TAIL_SKIP), no work
    if (d.dres_check != nullptr && any_cpu) {   // SLENDER_ADAPT_CHECKRES
        bool published = false;
        for (int64_t i = 0; i < n && !published; ++i)
            published = ids[i] < 0 || ids[i] >= d.n_expert ||
                        d.dres_check[(size_t) d.layers * (size_t) d.n_expert + (size_t) ids[i]] < 0;
        if (!published) ++d.stale_x;
    }
    const auto c1 = std::chrono::steady_clock::now();
    if (any_cpu) {
        // Single-GPU and multi-GPU: skip quantizing any token that has 0 CPU misses (all experts on GPU or skipped).
        for (int64_t t = 0; t < n_tok; ++t) {
            if (t < 64 && ((tok_used >> t) & 1ull) == 0) continue;
            if (native && !lay.fmt[(size_t) d.layers].mixed_gu() &&
                slender::kernels::cpu::q2_native_kernels(lay.fmt[(size_t) d.layers].gu_type))   // a native Q2_0 pack: the Q2_0 kernels' activations
                act_quant_any(x_f + (size_t) t * (size_t) h_dim, (int) h_dim, d.act_multi[(size_t) t]);
            else if (native)
                native_quant_act(lay.fmt[(size_t) d.layers], x_f + (size_t) t * (size_t) h_dim, d.nact_multi.data() + (size_t) t * kNativeActBytes);
            else
                act_quant_q8_1(x_f + (size_t) t * (size_t) h_dim, (int) h_dim, d.act_multi[(size_t) t]);
        }
    }
    static thread_local std::vector<uint8_t> tier_act[slender::kernels::cpu::kMaxExpertTiers];
    uint8_t tier_diff_act[slender::kernels::cpu::kMaxExpertTiers] = {};
    if (native && lay.mixed_experts) {
        const auto& f0 = lay.fmt[(size_t) d.layers];
        const int nt = lay.num_tiers(d.layers);
        for (int ti = 1; ti < nt; ++ti) {
            const auto& ft = lay.tier_format(d.layers, ti);
            if (ft.gu_act != f0.gu_act || ft.eff_up_act() != f0.eff_up_act()) {
                tier_diff_act[ti] = 1;
                if (any_cpu) {
                    if (tier_act[ti].size() < (size_t) slender::kernels::kWindowMaxT * kNativeActBytes)
                        tier_act[ti].resize((size_t) slender::kernels::kWindowMaxT * kNativeActBytes);
                    for (int64_t t = 0; t < n_tok; ++t) {
                        if (t < 64 && ((tok_used >> t) & 1ull) == 0) continue;
                        native_quant_act(ft, x_f + (size_t) t * (size_t) h_dim,
                                         tier_act[ti].data() + (size_t) t * kNativeActBytes);
                    }
                }
            }
        }
    }
    static thread_local std::vector<uint8_t> alt_act;   // SLENDER_TAIL_ALT: the activations in the alternate layer's format
    if (n_alt > 0) {
        if (alt_act.size() < (size_t) slender::kernels::kWindowMaxT * kNativeActBytes)
            alt_act.resize((size_t) slender::kernels::kWindowMaxT * kNativeActBytes);
        for (int64_t t = 0; t < n_tok; ++t) {
            if (t < 64 && ((tok_alt >> t) & 1ull) == 0) continue;
            native_quant_act(ta->fmt[(size_t) d.layers], x_f + (size_t) t * (size_t) h_dim, alt_act.data() + (size_t) t * kNativeActBytes);
        }
    }
    const auto c2 = std::chrono::steady_clock::now();
    // 149-cold SLENDER_COLD_OVERLAP (d.cold_mode): which of the CPU's experts still have a blob to read.  Mode 1 reads
    // them in the background and computes the ready ones first, then each read one as it lands; every expert keeps
    // its own token rows (the pool splits rows, never a row's sum), and the weighted sum over a token's experts is
    // the GPU's, after the dispatch - so the result is the same bits in any batch order.  The stage buffers stay
    // claimed (busy, then young) until the dispatch has joined its reads and run every batch.
    static thread_local std::vector<int64_t> miss;
    static thread_local std::vector<uint8_t> mstate;   // per miss: 0 ready, 1 being read, 2 landed, 3 computed
    if (g_atr != nullptr) {   // measurement only: what the router asked for outside VRAM, before read-through can move an expert's tier
        static thread_local std::vector<int16_t> atr_first;
        atr_first.assign((size_t) d.n_expert, -1);
        uint8_t atr_best[kMaxWindowEntries];
        uint16_t atr_entries[kMaxWindowEntries];
        for (int64_t i = 0; i < n_tok * k; ++i) {
            if (ids[i] < 0 || ids[i] >= d.n_expert) continue;
            int16_t& f = atr_first[(size_t) ids[i]];
            if (f < 0) {
                f = (int16_t) i;
                atr_best[i] = (uint8_t) (i % k);
                atr_entries[i] = 1;
            } else {
                atr_best[f] = std::min(atr_best[f], (uint8_t) (i % k));
                ++atr_entries[f];
            }
        }
        for (int64_t i = 0; i < n_tok * k; ++i) {
            if (ids[i] < 0 || ids[i] >= d.n_expert || atr_first[(size_t) ids[i]] != (int16_t) i) continue;
            uint16_t tier = 0;
            if (kind[i] == -1) tier = d.src->in_ram_tier(d.layers, ids[i]) ? atrace::kTierRam : atrace::kTierFile;
            else if (kind[i] == -2) tier = atrace::kTierSkipped;
            else if (kind[i] == 1) tier = atrace::kTierPcie;
            if (tier != 0) g_atr->emit(atrace::kNeed, d.layers, ids[i], atr_best[i], atr_entries[i], tier);
        }
    }
    miss.clear();
    int64_t npend = 0;
    double cold_r_ms = 0;
    if (any_cpu) {   // CS-T: the experts the CPU computes, fetched together (the GGUF in place reads them on several threads)
        uint64_t miss_bits[8] = {};
        const bool use_bits = d.n_expert <= 512;
        for (int64_t i = 0; i < n_tok * k; ++i) {
            if (kind[i] != -1) continue;
            const int32_t e = ids[i];
            if (e < 0 || e >= d.n_expert) continue;
            if (use_bits) {
                const uint64_t mask = 1ull << (e & 63);
                if (miss_bits[e >> 6] & mask) continue;
                miss_bits[e >> 6] |= mask;
            } else if (std::find(miss.begin(), miss.end(), (int64_t) e) != miss.end()) {
                continue;
            }
            miss.push_back(e);
        }
        if (d.cold_mode == 0) {
            d.src->prefetch(d.layers, miss.data(), (int64_t) miss.size());
        } else {
            mstate.assign(miss.size(), 0);
            const auto r0 = std::chrono::steady_clock::now();
            if (ram_through_env()) d.src->through_context(ids, n_tok * k, d.usage.empty() ? nullptr : d.usage.data() + (size_t) d.layers * (size_t) d.n_expert, n_tok);
            npend = d.src->prefetch_begin(d.layers, miss.data(), (int64_t) miss.size(), mstate.data());
            if (g_atr != nullptr)
                g_atr->emit(atrace::kIssue, d.layers, npend, (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - r0).count());
            if (npend > 0 && d.cold_mode == 2) {   // measure: every read first, as mode 0 does
                d.src->prefetch_end();
                for (uint8_t& s : mstate) if (s == 1) s = 2;
                cold_r_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - r0).count();
                d.ms_cold_wait += cold_r_ms;
            }
        }
    }
    // the CPU's experts this batch takes: all (mode 0, or no read), else by their state (want 0: the ready ones,
    // want 2: those that landed since the last batch)
    auto take = [&](int64_t e, uint8_t want) {
        if (npend == 0) return true;
        for (size_t q = 0; q < miss.size(); ++q)
            if (miss[q] == e) return mstate[q] == want;
        return want == 0;
    };
    int njobs = 0, njobs_all = 0;
    const LoraSet* const active_ls = active_lora();
    const LoraLayer* const lora_l = active_ls != nullptr ? active_ls->layer((int) d.layers) : nullptr;
    const MoeExpertLora* const layer_moe_lora = (lora_l != nullptr && lora_l->has_moe()) ? &lora_l->moe : nullptr;
    bool first_pass = true;
    uint8_t want = 0;
    double run_ms_extra = 0, cr_ms = 0;
    for (;;) {
    for (int64_t t = 0; t < n_tok; ++t)
        for (int64_t j = 0; j < k; ++j) {
            const int64_t i = t * k + j;
            const int64_t e = ids[i];
            float* row = out + (size_t) i * (size_t) h_dim;
            if (!first_pass && (e < 0 || e >= d.n_expert || kind[i] != -1 || !take(e, want)))
                continue;   // a later batch: only the CPU entries of the experts that just landed
            if (first_pass && kind[i] == -1 && e >= 0 && e < d.n_expert && !take(e, 0)) continue;   // being read: a later batch
            if (e < 0 || e >= d.n_expert) {
                d.failed = true;
                static thread_local char oor_buf[160];
                std::snprintf(oor_buf, sizeof oor_buf,
                              "a routed expert id is out of range (layer %lld, entry %lld/%lld, id %lld, n_expert %d)",
                              (long long) d.layers, (long long) i, (long long) (n_tok * k), (long long) e, (int) d.n_expert);
                d.fail = oor_buf;
                d.fail_layer = d.layers;
                d.fail_expert = e;
                return;
            }
            if (kind[i] == -2) {            // SLENDER_ROUTE_TAIL_SKIP: a skipped tail expert contributes zero
                std::memset(row, 0, (size_t) h_dim * sizeof(float));
                ++d.tail_skipped;
                continue;
            }
            if (kind[i] >= 0) {             // CUDA0, PCIe, or a remote/peer result staged into this row below
                if (kind[i] == 0) ++d.cache_hits;
                else ++d.offload_entries;                       // #588: PCIe or another GPU
                if (kind[i] == 2 && d.peer != nullptr) ++d.peer_entries;
                if (kind[i] == kKindCoproc && d.coproc != nullptr) ++d.coproc_entries;
                // multi-GPU: a direct peer launch is writing this row right now - zeroing it would race it;
                // coproc: finish() overwrites every kind == kKindCoproc row after the CPU loop;
                // dec_batch: copy_rows_from_mapped_kernel already zeroes kind 0/1 rows on the GPU
                if (!((kind[i] == 2 && d.peer != nullptr && d.peer->launched_direct()) ||
                      (kind[i] == kKindCoproc && d.coproc != nullptr) ||
                      (gpu_zeroes_hits && (kind[i] == 0 || kind[i] == 1))))
                    std::memset(row, 0, (size_t) h_dim * sizeof(float));
                continue;
            }
            if (kind[i] == -3) continue;    // SLENDER_TAIL_ALT: computed after the others (below), its reads overlapping them
            ++d.cache_refused;
            int16_t& jo = d.job_of[(size_t) e];
            if (jo < 0) {
                const uint8_t* zp[3] = {nullptr, nullptr, nullptr};
                const bool zc = d.cold_mode >= 3 && native && d.src->zc_roles(d.layers, e, zp);
                const uint8_t* b = zc ? zp[0] : d.src->blob(d.layers, e);
                if (b == nullptr) {
                    d.failed = true;
                    d.fail = "the expert source could not produce a blob";
                    d.fail_layer = d.layers;
                    d.fail_expert = e;
                    ++d.missing;
                    return;
                }
                jo = (int16_t) njobs++;
                ExpertJobMulti& nj = d.jobs_multi[(size_t) jo];
                nj.blob = b;
                nj.nt = 0;
                nj.fmt = (native && lay.mixed_experts) ? &lay.expert_fmt(d.layers, e) : nullptr;
                nj.expert_id = (int32_t) e;
                nj.moe_lora = layer_moe_lora;
                if (zc) {   // 149-cold mode 3: the gate rows are the blob; up and down at their distance in the mapping
                    if (d.zc_fmt.size() < d.jobs_multi.size()) d.zc_fmt.resize(d.jobs_multi.size());
                    slender::kernels::cpu::NativeFmt& f = d.zc_fmt[(size_t) jo];
                    f = lay.expert_fmt(d.layers, e);
                    f.up_off = (size_t) ((uintptr_t) zp[1] - (uintptr_t) zp[0]);     // modular: the tensors' order
                    f.down_off = (size_t) ((uintptr_t) zp[2] - (uintptr_t) zp[0]);   // in the file does not matter
                    nj.fmt = &f;
                    ++d.cold_zc;
                }
            }
            const int job_max_t = cpu_job_max_t(native, native ? &lay.expert_fmt(d.layers, e) : nullptr);
            if (d.jobs_multi[(size_t) jo].nt == job_max_t) {
                // a window of 9..16 rows routes more than job_max_t tokens to this expert: the kernels and the pool's scratch
                // take job_max_t tokens a job, so the rest are a further job over the same blob (each token's rows are its own,
                // so the split changes no value; the blob is read once more)
                const int16_t prev = jo;
                jo = (int16_t) njobs++;
                ExpertJobMulti& nj = d.jobs_multi[(size_t) jo];
                nj.blob = d.jobs_multi[(size_t) prev].blob;
                nj.fmt = d.jobs_multi[(size_t) prev].fmt;
                nj.expert_id = d.jobs_multi[(size_t) prev].expert_id;
                nj.moe_lora = d.jobs_multi[(size_t) prev].moe_lora;
                nj.nt = 0;
            }
            ExpertJobMulti& jb = d.jobs_multi[(size_t) jo];
            jb.act[jb.nt] = &d.act_multi[(size_t) t];
            const uint8_t etier = lay.expert_tier(d.layers, e);
            jb.nact[jb.nt] = native
                                 ? ((etier > 0 && tier_diff_act[etier])
                                        ? tier_act[etier].data() + (size_t) t * kNativeActBytes
                                        : d.nact_multi.data() + (size_t) t * kNativeActBytes)
                                 : nullptr;
            jb.x_f32[jb.nt] = layer_moe_lora != nullptr ? (x_f + (size_t) t * (size_t) h_dim) : nullptr;
            jb.out[jb.nt] = row;
            ++jb.nt;
            ++d.multi_entries;
        }
    if (npend == 0) break;
    // 149-cold: run this batch now (the ready experts, then each landed group), then wait for the next landing
    {
        const auto b0 = std::chrono::steady_clock::now();
        if (njobs > 0) {
            if (native) d.pool->run_split_multi_native(lay.fmt[(size_t) d.layers], d.jobs_multi.data(), njobs, arithmetic);
            else d.pool->run_split_multi(d.jobs_multi.data(), njobs);
            ++d.cold_batches;
        }
        const auto b1 = std::chrono::steady_clock::now();
        const double bm = std::chrono::duration<double, std::milli>(b1 - b0).count();
        run_ms_extra += bm;
        if (first_pass) { d.ms_cold_cr += bm; cr_ms = bm; }
        else d.ms_cold_cc += bm;
        if (first_pass) d.cold_ready += njobs;
        // the computed ones' job slots are free again (an expert is in one batch only)
        for (int jx = 0; jx < njobs; ++jx) d.jobs_multi[(size_t) jx].nt = 0;
        for (int64_t i = 0; i < n_tok * k; ++i)
            if (ids[i] >= 0 && ids[i] < d.n_expert) d.job_of[(size_t) ids[i]] = -1;
        if (!first_pass) for (uint8_t& s : mstate) if (s == 2) s = 3;
        njobs_all += njobs;
        njobs = 0;
        first_pass = false;
        want = 2;
        bool left = false;
        for (uint8_t s : mstate) left = left || s == 1 || s == 2;
        if (!left) break;
        if (std::none_of(mstate.begin(), mstate.end(), [](uint8_t s) { return s == 2; })) {
            const auto w0 = std::chrono::steady_clock::now();
            (void) d.src->wait_landed(d.layers, miss.data(), (int64_t) miss.size(), mstate.data());
            const auto atr_w1 = std::chrono::steady_clock::now();
            d.ms_cold_wait += std::chrono::duration<double, std::milli>(atr_w1 - w0).count();
            if (g_atr != nullptr) g_atr->emit(atrace::kWait, d.layers, -1, (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(atr_w1 - w0).count());
        }
    }
    }
    if (npend > 0) {
        const auto atr_e0 = g_atr != nullptr ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        d.src->prefetch_end();
        if (g_atr != nullptr) g_atr->emit(atrace::kEndWait, d.layers, -1, (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - atr_e0).count());
        const FileExpertSource* fs = dynamic_cast<const FileExpertSource*>(d.src);
        const double r_ms = d.cold_mode == 2 ? cold_r_ms : (fs != nullptr ? fs->async_fill_us() / 1e3 : 0.0);
        ++d.cold_layers;
        d.cold_pending += npend;
        d.ms_cold_r += r_ms;
        d.ms_cold_hide += std::min(r_ms, cr_ms);   // what an overlap can hide of this layer's reads at most
        njobs = njobs_all;
        d.ms_run += run_ms_extra;    // the batches ran inside the job loop: the pool's time stays the pool's
        d.ms_jobs -= run_ms_extra;
    }
    const auto c3 = std::chrono::steady_clock::now();
    if (d.plan != nullptr) d.plan->cpu_jobs = njobs + n_alt;   // (SLENDER_TAIL_ALT jobs run after, below)
    pt("run", njobs);
    if (njobs > 0 && npend == 0) {
        if (native) d.pool->run_split_multi_native(lay.fmt[(size_t) d.layers], d.jobs_multi.data(), njobs, arithmetic);
        else d.pool->run_split_multi(d.jobs_multi.data(), njobs);
    }
    if (n_alt > 0) {   // MIX-REAP SLENDER_TAIL_ALT: the alternate experts last, so their reads ran beside the work above
        for (int j = 0; j < n_alt; ++j)
            if (!ta->wait(j)) {
                d.failed = true;
                d.fail = "SLENDER_TAIL_ALT: an alternate expert read failed";
                d.fail_layer = d.layers;
                d.fail_expert = alt_e[j];
                return;
            }
        for (int64_t i = 0; i < n; ++i)
            if (ids[i] >= 0 && ids[i] < d.n_expert) d.job_of[(size_t) ids[i]] = -1;
        int na = 0;
        for (int64_t t = 0; t < n_tok; ++t)
            for (int64_t jj = 0; jj < k; ++jj) {
                const int64_t i = t * k + jj;
                if (kind[i] != -3) continue;
                const int64_t e = ids[i];
                float* row = out + (size_t) i * (size_t) h_dim;
                {
                    int16_t& ja = d.job_of[(size_t) e];
                    if (ja < 0) {
                        int j = 0;
                        while (j < n_alt && alt_e[j] != (int32_t) e) ++j;
                        ja = (int16_t) na++;
                        ExpertJobMulti& nj = d.jobs_multi[(size_t) ja];
                        nj.blob = ta->blob(j);
                        nj.nt = 0;
                        nj.fmt = &ta->fmt[(size_t) d.layers];
                        nj.expert_id = (int32_t) e;
                        nj.moe_lora = layer_moe_lora;
                    }
                    const int alt_max_t = cpu_job_max_t(true, &ta->fmt[(size_t) d.layers]);
                    if (d.jobs_multi[(size_t) ja].nt == alt_max_t) {
                        const int16_t prev = ja;
                        ja = (int16_t) na++;
                        ExpertJobMulti& nj = d.jobs_multi[(size_t) ja];
                        nj.blob = d.jobs_multi[(size_t) prev].blob;
                        nj.fmt = d.jobs_multi[(size_t) prev].fmt;
                        nj.expert_id = d.jobs_multi[(size_t) prev].expert_id;
                        nj.moe_lora = d.jobs_multi[(size_t) prev].moe_lora;
                        nj.nt = 0;
                    }
                    ExpertJobMulti& jb = d.jobs_multi[(size_t) ja];
                    jb.act[jb.nt] = &d.act_multi[(size_t) t];
                    jb.nact[jb.nt] = alt_act.data() + (size_t) t * kNativeActBytes;
                    jb.x_f32[jb.nt] = layer_moe_lora != nullptr ? (x_f + (size_t) t * (size_t) h_dim) : nullptr;
                    jb.out[jb.nt] = row;
                    ++jb.nt;
                    ++d.multi_entries;
                    continue;
                }
            }
        if (na > 0) d.pool->run_split_multi_native(lay.fmt[(size_t) d.layers], d.jobs_multi.data(), na, arithmetic);
    }
    if (d.remote_count > 0) {
        static thread_local std::string remote_error;
        for (int r = 0; r < d.remote_count; ++r)
            if (!d.remote[r]->finish(out, remote_error)) {
                d.failed = true; d.fail = remote_error.c_str(); d.fail_layer = d.layers; return;
            }
    }
    if (d.coproc != nullptr) {               // heterogeneous co-processor: collect rows into mapped host `out`
        std::string cerr;
        if (!d.coproc->finish(out, h_dim, cerr)) {
            std::fprintf(stderr, "slenderengine: %s (layer %lld)\n", cerr.c_str(), (long long) d.layers);
            d.failed = true;
            d.fail = "the co-processor GPU's experts failed";
            d.fail_layer = d.layers;
            return;
        }
    }
    if (d.peer != nullptr) {                 // multi-GPU: the second GPU's rows, into the same mapped rows
        std::string perr;
        if (!d.peer->finish(out, perr)) {
            std::fprintf(stderr, "slenderengine: %s (layer %lld)\n", perr.c_str(), (long long) d.layers);
            d.failed = true;
            d.fail = "the peer GPU's experts failed";
            d.fail_layer = d.layers;
            return;
        }
    }
    const auto c4 = std::chrono::steady_clock::now();
    if (g_atr != nullptr) g_atr->emit(atrace::kLayerEnd, d.layers, npend, (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(c4 - c0).count());
    pt("ran");
    // SLENDER_LAYER_TRACE=<path> (measurement only): one line per layer of a window, for offline scheduling models:
    // layer tokens experts start_us host_us cold_read_us cold_wait_us cold_landed_us, then per distinct expert id:kind:tier:entries:best_rank
    // kind 0 VRAM, 1 PCIe, 2 another GPU, -1 CPU, -2 skipped; tier V VRAM, R RAM, F file
    static std::FILE* layer_trace = [] {
        const char* v = std::getenv("SLENDER_LAYER_TRACE");
        std::FILE* f = v != nullptr && *v != 0 ? std::fopen(v, "w") : nullptr;
        if (f != nullptr) std::setvbuf(f, nullptr, _IOFBF, 1 << 20);
        return f;
    }();
    if (layer_trace != nullptr && n_tok * k <= kMaxWindowEntries) {
        static thread_local double tr_r = 0, tr_w = 0, tr_cc = 0;
        const double dr = d.ms_cold_r - tr_r, dw = d.ms_cold_wait - tr_w, dcc = d.ms_cold_cc - tr_cc;
        tr_r = d.ms_cold_r;
        tr_w = d.ms_cold_wait;
        tr_cc = d.ms_cold_cc;
        std::fprintf(layer_trace, "%lld %lld %lld %lld %.1f %.1f %.1f %.1f", (long long) d.layers, (long long) n_tok, (long long) k,
                     (long long) std::chrono::duration_cast<std::chrono::microseconds>(c0.time_since_epoch()).count(),
                     std::chrono::duration<double, std::micro>(c4 - c0).count(), dr * 1e3, dw * 1e3, dcc * 1e3);
        const int64_t total = n_tok * k;
        for (int64_t i = 0; i < total; ++i) {
            const int32_t e = ids[i];
            bool seen = false;
            for (int64_t j = 0; j < i && !seen; ++j) seen = ids[j] == e;
            if (seen || e < 0 || e >= d.n_expert) continue;
            int entries = 0, best = 99;
            for (int64_t j = i; j < total; ++j)
                if (ids[j] == e) { ++entries; best = std::min(best, (int) (j % k)); }
            const bool vram = d.host_res != nullptr && d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0;
            std::fprintf(layer_trace, " %d:%d:%c:%d:%d", (int) e, (int) kind[i], vram ? 'V' : d.src->in_ram_tier(d.layers, e) ? 'R' : 'F', entries, best);
        }
        std::fputc('\n', layer_trace);
        if (d.layers == 0) std::fflush(layer_trace);
    }
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    d.ms_plan += ms(c0, c1);
    d.ms_actq += ms(c1, c2);
    d.ms_jobs += ms(c2, c3);
    d.ms_run += ms(c3, c4);
    for (int64_t i = 0; i < n_tok * k; ++i) {
        const int64_t e = ids[i];
        if (e >= 0 && e < d.n_expert) d.job_of[(size_t) e] = -1;
    }
    d.multi_misses += njobs;
    ++d.layers;
    d.experts += n_tok * k;
}

void expert_hit_run(void* user, void* stream, HitPhase phase, const int32_t* ids, int64_t k) {
    ExpertDispatch& d = *(ExpertDispatch*) user;
    if (d.failed) return;
    cudaStream_t cs = (cudaStream_t) stream;

    if (phase == HitPhase::Launch) {
        d.decided = false;
        d.hit_pending = false;
        if (!d.hits_ready() || ids == nullptr || k <= 0) return;
        if ((int64_t) d.is_hit.size() < k) d.is_hit.resize((size_t) k);
        // SLENDER_EXPERT_NIBBLE=1: this split computes a resident expert with the GGUF-block kernels and admits + fills
        // a missed one with its GGUF blob - neither may meet a layer whose slots hold 4-bit codes (a native pack's
        // experts run in the verify windows, so this is the backstop, never the path)
#if SLENDER_EXPERT_NIBBLE_BUILT   // compiled out of every other build: nothing is added to the hit split there
        if (slender::core::nibble::layer(d.layers).on)
            slender::core::nibble::fatal(d.layers, "the expert source's hit split (expert_hit_run)",
                                        "it computes resident experts as GGUF blocks and fills slots with GGUF blobs");
#endif

        // ================================ THE DECISION, ONCE, ON THIS LAYER'S IDS ================================
        //
        // Every routed expert is asked of the cache.  Resident -> the GPU computes it.  Not resident -> it is
        // admitted and filled if there is room (which makes it a hit on THIS call, because the fill and the
        // kernel are on one stream in that order), and otherwise it stays a miss for the CPU.
        d.n_hits = 0;
        for (int64_t i = 0; i < k; ++i) {
            const int64_t e = ids[i];
            d.is_hit[(size_t) i] = 0;
            if (e < 0 || e >= d.n_expert) continue;   // out of range: the pool refuses it, with a message
            int32_t slot = d.cache->slot_of(d.layers, e);
            if (slot == kNotResident) {
                const int32_t cand = d.cache->admit(d.layers, e);
                if (cand == kNotResident) {
                    ++d.cache_refused;
                    continue;
                }
                // `blob` is asked ONLY for an expert about to be filled, so the source's read counter stays a
                // count of distinct experts moved rather than of looks.
                const uint8_t* b = d.src->blob(d.layers, e);
                std::string ferr;
                if (b == nullptr || !d.cache->fill_slot(cand, b, cs, ferr, (int64_t) slender::kernels::cpu::expert_layout().blob_bytes(d.layers, e))) {
                    d.failed = true;
                    d.fail = "the expert cache could not fill a slot";
                    d.fail_layer = d.layers;
                    d.fail_expert = e;
                    return;
                }
                d.src->note_async_read(b, cs);   // #1237: a page-locked stage buffer is not recycled under the queued copy
                ++d.cache_admitted;
                slot = cand;
            } else {
                ++d.cache_hits;
            }
            d.is_hit[(size_t) i] = 1;
            d.h_slot[(size_t) d.n_hits] = slot;
            d.h_dst[(size_t) d.n_hits] = (int32_t) i;
            ++d.n_hits;
        }
        d.decided = true;
        if (d.n_hits <= 0) return;   // nothing resident yet: no GPU work, and nothing for `Combine` to add

        const size_t list_bytes = (size_t) d.n_hits * sizeof(int32_t);
        // `hit_out` is ZEROED rather than overwritten: the kernel writes only the rows this layer's hits own,
        // so a row that was a hit last layer and a miss this one would still hold last layer's expert and
        // `add_inplace` would sum it in.  Finite, plausible, wrong.
        if (cudaMemsetAsync(d.hit_out, 0, (size_t) d.parts_elems * sizeof(float), cs) != cudaSuccess ||
            cudaMemcpyAsync(d.d_slot, d.h_slot.data(), list_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(d.d_dst, d.h_dst.data(), list_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            d.hit_fail = "the hit list could not be staged";
            d.failed = true;
            d.fail = d.hit_fail;
            return;
        }
        // The activation is quantized HERE rather than reused from `s.moe.x_q8_0`, which `post[l-1]` wrote from
        // the PREVIOUS layer's `mixed`.  `pre[l]` has since overwritten `mixed`, so that buffer is a layer stale
        // - and a stale activation produces a perfectly finite expert for the wrong input.
        // **R4.2h: THE SCALED QUANTIZER, SO A HIT REPRODUCES A MISS.**  The CPU pool quantizes this same
        // activation with `act_quant_q8_1` and multiplies by the fp32 `ActQ::scale`; `quantize_q8_0` writes
        // an fp16 `d` instead, and `bench/micro/act_quant_parity.cu` measured **80 of 80 chunks differing by
        // up to 4.761e-04 relative**.  `quantize_q8_0_scaled` adopts the CPU's rule and scale, and the kernel
        // takes the fp32 array.  Falling back to the old path would silently reintroduce the divergence, so
        // the scales are required here rather than optional.
        if (d.x_q8_0_hit_scale == nullptr) {
            d.failed = true;
            d.fail = "the hit path has no fp32 activation scales (R4.2h)";
            return;
        }
        const auto& lay = slender::kernels::cpu::expert_layout();
        const int64_t h_dim = (lay.native && d.layers >= 0 && (size_t) d.layers < lay.fmt.size() && lay.fmt[(size_t) d.layers].n_embd > 0)
                                  ? lay.fmt[(size_t) d.layers].n_embd
                                  : ((k > 0 && d.parts_elems > 0 && d.parts_elems % k == 0) ? (d.parts_elems / k)
                                                                                            : (int64_t) slender::kernels::cpu::H);
        slender::kernels::quantize_q8_0_scaled(d.mixed, d.x_q8_0_hit, d.x_q8_0_hit_scale, h_dim,
                                              cs);
        if (d.hit_cpu_order)
            slender::kernels::moe_hit_grouped_s2_cpu_order(d.cache_base, d.d_slot, d.d_dst, d.n_hits,
                d.cache_blob, d.x_q8_0_hit, d.hit_scratch, d.hit_out, cs, d.x_q8_0_hit_scale);
        else
            slender::kernels::moe_hit_grouped_s2(d.cache_base, d.d_slot, d.d_dst, d.n_hits, d.cache_blob,
                d.x_q8_0_hit, d.hit_scratch, d.hit_out, cs, d.x_q8_0_hit_scale);
        d.hit_pending = true;
        if (d.hit_done != nullptr) cudaEventRecord((cudaEvent_t) d.hit_done, cs);
        // The A/B arm: ONE driver entry here, and nothing else changes.  If the work was waiting for the host
        // to enter the driver, this is what lets it start while the pool runs.
        if (d.hit_poke && d.hit_done != nullptr) (void) cudaEventQuery((cudaEvent_t) d.hit_done);
        return;
    }

    // Combine: `parts += hit_out`, stream-ordered after the misses were copied into `parts`.
    if (!d.hit_pending) return;
    d.hit_pending = false;
    // Did the GPU get the hit work done while the CPU was in the pool?  This query is itself a driver entry,
    // so it is the LAST chance to observe a late start: a NOT-READY here means the work had not finished by the
    // time the pool returned, and with no poke in front of it that can only be because it began after.
    if (d.hit_done != nullptr) {
        if (cudaEventQuery((cudaEvent_t) d.hit_done) == cudaSuccess) ++d.hit_ready;
        else ++d.hit_late;
    }
    slender::kernels::add_inplace(d.parts_out, d.hit_out, d.parts_elems, cs);
}

// ================================ THE RESIDENT ARENA (R2.1) ================================

namespace {

void hash_u64(uint64_t& h, uint64_t v) {
    h = fnv1a64((const uint8_t*) &v, sizeof v, h);
}

void hash_text(uint64_t& h, const std::string& s) {
    h = fnv1a64((const uint8_t*) s.data(), (uint64_t) s.size(), h);
}

bool hash_small_file(const std::filesystem::path& path, uint64_t& h, std::string& err) {
    hash_text(h, path.filename().string());
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        hash_u64(h, 0);
        return true;
    }
    hash_u64(h, 1);
    std::vector<uint8_t> buf(64u << 10);
    for (;;) {
        f.read((char*) buf.data(), (std::streamsize) buf.size());
        const std::streamsize n = f.gcount();
        if (n > 0) h = fnv1a64(buf.data(), (uint64_t) n, h);
        if (f.eof()) break;
        if (!f) {
            err = "ArenaExpertSource: cannot hash pack metadata " + path.string();
            return false;
        }
    }
    return true;
}

bool hash_sampled_file(const std::filesystem::path& path, uint64_t& h, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "ArenaExpertSource: cannot sample pack source " + path.string();
        return false;
    }
    const std::streamoff end = f.tellg();
    if (end < 0) {
        err = "ArenaExpertSource: cannot size pack source " + path.string();
        return false;
    }
    const uint64_t bytes = (uint64_t) end;
    hash_text(h, path.filename().string());
    hash_u64(h, bytes);
    constexpr uint64_t sample = 64u << 10;
    const uint64_t starts[3] = {0, bytes / 2, bytes > sample ? bytes - sample : 0};
    std::vector<uint8_t> buf((size_t) std::min<uint64_t>(sample, bytes));
    for (uint64_t off : starts) {
        if (buf.empty()) break;
        const uint64_t at = std::min<uint64_t>(off, bytes - (uint64_t) buf.size());
        f.clear();
        f.seekg((std::streamoff) at);
        f.read((char*) buf.data(), (std::streamsize) buf.size());
        if ((size_t) f.gcount() != buf.size()) {
            err = "ArenaExpertSource: short read while hashing pack source " + path.string();
            return false;
        }
        hash_u64(h, at);
        h = fnv1a64(buf.data(), (uint64_t) buf.size(), h);
    }
    return true;
}

bool shared_arena_pack_hash(const std::string& pack_dir, const std::string& experts_path,
                            const std::string& gguf, const slender::kernels::cpu::ExpertLayout& lay,
                            uint64_t& out, std::string& err) {
    uint64_t h = 1469598103934665603ull;
    hash_text(h, "slender-shared-expert-arena-pack-v1");
    hash_u64(h, (uint64_t) lay.n_layers);
    hash_u64(h, (uint64_t) lay.n_expert);
    hash_u64(h, lay.total);
    hash_u64(h, lay.max_blob);
    hash_u64(h, lay.native ? 1 : 0);

    const std::filesystem::path pack(pack_dir);
    for (const char* name : {"manifest.json", "index.txt", "native_experts.txt"}) {
        if (!hash_small_file(pack / name, h, err)) return false;
    }

    if (std::filesystem::exists(experts_path)) {
        if (!hash_sampled_file(experts_path, h, err)) return false;
    } else if (!gguf.empty()) {
        // Native packs may read experts straight from one or more GGUF shards.  Sample every distinct source
        // file named by native_experts.txt; this keeps the fingerprint cheap while still tying it to the model
        // bytes rather than only to an equal-size layout.
        const std::filesystem::path first(gguf);
        std::vector<std::filesystem::path> sources{first};
        for (const std::string& name : lay.gguf_file) {
            if (name.empty()) continue;
            const std::filesystem::path p = first.parent_path() / name;
            if (std::find(sources.begin(), sources.end(), p) == sources.end()) sources.push_back(p);
        }
        for (const auto& p : sources) {
            if (!hash_sampled_file(p, h, err)) return false;
        }
    }

    out = h == 0 ? 1 : h;
    return true;
}

}  // namespace

namespace {
/// The GGUF file that holds role `r` (0 gate, 1 up, 2 down) of layer `l`: a name beside the --native shard
/// (native_experts.txt v3 per layer, v4 per role), or the --native shard itself.
std::string expert_gguf_file(const std::string& gguf, const slender::kernels::cpu::ExpertLayout& lay, int64_t l, int r) {
    const size_t i = (size_t) (3 * l + r);
    if (lay.gguf_file.size() <= i || lay.gguf_file[i].empty()) return gguf;
    const size_t cut = gguf.find_last_of("/\\");
    return (cut == std::string::npos ? std::string() : gguf.substr(0, cut + 1)) + lay.gguf_file[i];
}
}  // namespace

void ExpertSource::record_inputs(const std::string& pack_experts, const std::string& gguf,
                                 const slender::kernels::cpu::ExpertLayout& lay, bool from_gguf) {
    static const char* roles[3] = {"gate", "up", "down"};
    inputs_.clear();
    if (!from_gguf) { inputs_.push_back({"pack experts.bin", pack_experts}); return; }
    // the same resolution open_gguf / load_experts_gguf use: every (layer, role) tensor and the file it is read from
    for (int64_t l = 0; l < lay.n_layers; ++l)
        for (int r = 0; r < 3; ++r)
            inputs_.push_back({"expert blk." + std::to_string(l) + ".ffn_" + roles[r], expert_gguf_file(gguf, lay, l, r)});
}

bool check_experts_gguf(const std::string& gguf, const slender::kernels::cpu::ExpertLayout& lay, std::string& err) {
    static const char* roles[3] = {"gate", "up", "down"};
    if (lay.gguf_off.size() != (size_t) (3 * lay.n_layers)) {
        err = "native_experts.txt has no GGUF offsets (a pack older than v2): repack it with tools/iq_pack.py";
        return false;
    }
    try {
        std::map<std::string, std::unique_ptr<slender::GgufFile>> files;
        for (int64_t l = 0; l < lay.n_layers; ++l) {
            const auto& fm = lay.fmt[(size_t) l];
            const uint64_t blob = lay.bytes[(size_t) l];
            const uint64_t per[3] = {fm.up_off, fm.down_off - fm.up_off, blob - fm.down_off};
            for (int r = 0; r < 3; ++r) {
                const std::string path = expert_gguf_file(gguf, lay, l, r);
                auto& f = files[path];
                if (!f) f = std::make_unique<slender::GgufFile>(path);
                const std::string name = "blk." + std::to_string(l) + ".ffn_" + roles[r] + "_exps.weight";
                const slender::TensorInfo* t = f->find(name);
                const uint64_t want_type = (uint64_t) (r == 0 ? fm.gu_type : (r == 1 ? fm.eff_up_type() : fm.d_type));
                // GGUF order: dim 0 is the row (the input), dim 1 the rows, dim 2 the experts
                const uint64_t cols = (uint64_t) (r < 2 ? fm.n_embd : fm.n_ff);
                const uint64_t rows = (uint64_t) (r < 2 ? fm.n_ff : fm.n_embd);
                const uint64_t bytes = per[r] * (uint64_t) lay.n_expert;
                const uint64_t payload = f->file_size() - f->data_start();
                std::string why;
                if (t == nullptr) why = "is not in it";
                else if (t->type != want_type)
                    why = std::string("is ") + t->type_name() + ", the pack says type " + std::to_string(want_type);
                else if (t->shape.size() != 3 || t->shape[0] != cols || t->shape[1] != rows ||
                         t->shape[2] != (uint64_t) lay.n_expert)
                    why = "is not [" + std::to_string(cols) + ", " + std::to_string(rows) + ", " +
                          std::to_string(lay.n_expert) + "]";
                else if (slender::tensor_payload_bytes(*t) != bytes)
                    why = "is not " + std::to_string(per[r]) + " B per expert";
                else if (f->data_start() + t->offset != lay.gguf_off[(size_t) (3 * l + r)])
                    why = "starts at byte " + std::to_string(f->data_start() + t->offset) + ", the pack says " +
                          std::to_string(lay.gguf_off[(size_t) (3 * l + r)]);
                else if (t->offset > payload || bytes > payload - t->offset)
                    why = "runs past the end of the file (a truncated shard?)";
                if (!why.empty()) {
                    err = "the pack's native_experts.txt does not match the model: " + name + " in " + path + " " +
                          why + " - repack with tools/iq_pack.py from this model's shards";
                    return false;
                }
            }
        }
        return true;
    } catch (const std::exception& e) {
        err = std::string("native experts from the GGUF: ") + e.what();
        return false;
    }
}

// Plan v0.3 P6: the arena from the model's GGUF shards.  Each layer's gate, up and down tensors hold the 512
// experts one after another; they are read in chunks and each expert's slice lands at its place in the blob
// [gate rows | up rows | down rows] - the layout tools/iq_pack.py would have written to experts.bin.  Each role
// is read from its own file (native_experts.txt v4: a shard boundary can fall inside a layer; per role as in
// #255, gopinath87607).  The caller checks the spans first (check_experts_gguf).
// `unbuffered` (Windows, experts_unbuffered): each chunk's 4 KiB-aligned window is read with FILE_FLAG_NO_BUFFERING into
// an aligned buffer and scattered into the blobs - no copy through the file cache when the drive is read anyway.
LoadStats load_experts_gguf(const std::string& gguf, uint8_t* dst, const slender::kernels::cpu::ExpertLayout& lay,
                            int threads, bool unbuffered, const std::atomic<int>* ready, const PadMap* pad) {
    // where blob (l, e) goes in `dst`: packed (experts.bin) or the padded layout of pin by need
    auto dst_blob = [&lay, pad](int64_t l, int64_t e) -> uint64_t {
        return pad != nullptr ? pad->blob_off(l, e) : lay.blob_offset(l, e);
    };
    // `ready`: layer l is written only once *ready > l + 1 (a PinnedArena registering its slices meanwhile; the next
    // slice too, since its registration starts on the page that may hold this layer's tail)
    auto wait_ready = [ready](int64_t l) {
        if (ready != nullptr)
            while (ready->load(std::memory_order_acquire) <= l + 1) std::this_thread::yield();
    };
    LoadStats st;
    st.layers = (uint64_t) lay.n_layers;
    const auto t0 = std::chrono::steady_clock::now();
    std::atomic<int64_t> next{0};
    std::atomic<bool> bad{false};
#if defined(_WIN32)
    if (unbuffered) {
        uint64_t max_chunk = 0;
        for (int64_t l = 0; l < lay.n_layers; ++l) {
            const auto& fm = lay.fmt[(size_t) l];
            const uint64_t role_max = (std::max)(fm.up_off, (std::max)(fm.down_off - fm.up_off, lay.bytes[(size_t) l] - fm.down_off));
            max_chunk = (std::max)(max_chunk, role_max * 16);
        }
        std::mutex err_mu;
        std::string err;
        auto worker = [&]() {
            constexpr uint64_t kSector = 4096;
            const uint64_t cap = (max_chunk + 2 * kSector + kSector - 1) / kSector * kSector;
            uint8_t* buf = (uint8_t*) VirtualAlloc(nullptr, (size_t) cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            HANDLE h = INVALID_HANDLE_VALUE;
            std::string open_name;
            auto fail = [&](const std::string& what) {
                std::lock_guard<std::mutex> g(err_mu);
                if (err.empty()) err = what;
                bad = true;
            };
            if (buf == nullptr) fail("cannot allocate a read buffer");
            for (;;) {
                const int64_t l = next.fetch_add(1);
                if (l >= lay.n_layers || bad) break;
                wait_ready(l);
                const auto& fm = lay.fmt[(size_t) l];
                const uint64_t blob = lay.bytes[(size_t) l];
                const uint64_t per[3] = {fm.up_off, fm.down_off - fm.up_off, blob - fm.down_off};
                const uint64_t at[3] = {0, fm.up_off, fm.down_off};
                for (int r = 0; r < 3 && !bad; ++r) {
                    // the handle is kept while consecutive roles share a file (every layer of a v3 pack)
                    const std::string name = expert_gguf_file(gguf, lay, l, r);
                    if (name != open_name) {
                        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
                        const int wide = MultiByteToWideChar(CP_UTF8, 0, name.c_str(), -1, nullptr, 0);
                        std::vector<wchar_t> w((size_t) std::max(wide, 1), L'\0');
                        if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, name.c_str(), -1, w.data(), wide);
                        h = CreateFileW(w.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                        FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
                        if (h == INVALID_HANDLE_VALUE) {
                            fail("cannot open " + name + " (error " + std::to_string((unsigned long long) GetLastError()) + ")");
                            break;
                        }
                        open_name = name;
                    }
                    const uint64_t src = lay.gguf_off[(size_t) (3 * l + r)];
                    const uint64_t total = per[r] * (uint64_t) lay.n_expert;
                    const uint64_t chunk = per[r] * 16;           // 16 experts per read
                    for (uint64_t done = 0; done < total; done += chunk) {
                        const uint64_t n = std::min<uint64_t>(chunk, total - done);
                        const uint64_t a0 = (src + done) / kSector * kSector;
                        const uint64_t a1 = (src + done + n + kSector - 1) / kSector * kSector;
                        OVERLAPPED ov{};
                        ov.Offset = (DWORD) a0;
                        ov.OffsetHigh = (DWORD) (a0 >> 32);
                        DWORD got = 0;
                        // the window may run past the end of the file: only the tensor's own bytes have to arrive
                        if (!ReadFile(h, buf, (DWORD) (a1 - a0), &got, &ov) || (uint64_t) got < src + done - a0 + n) {
                            fail("short unbuffered read of layer " + std::to_string(l) + " in " + name + " (error " +
                                 std::to_string((unsigned long long) GetLastError()) + ")");
                            break;
                        }
                        const uint8_t* q = buf + (src + done - a0);
                        for (uint64_t k = 0; k < n / per[r]; ++k) {
                            const uint64_t e = done / per[r] + k;
                            std::memcpy(dst + dst_blob(l, (int64_t) e) + at[r], q + k * per[r], (size_t) per[r]);
                        }
                    }
                }
            }
            if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
            if (buf != nullptr) VirtualFree(buf, 0, MEM_RELEASE);
        };
        std::vector<std::thread> pool;
        for (int i = 1; i < threads; ++i) pool.emplace_back(worker);
        worker();
        for (auto& t : pool) t.join();
        if (bad) {
            st.seconds = -1.0;
            st.ok = false;
            st.error = err.empty() ? "unreadable shard while reading the experts from the GGUF" : err;
            return st;
        }
        st.bytes = lay.total;
        st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return st;
    }
#else
    (void) unbuffered;
#endif
    auto worker = [&]() {
        // #230: `fread` on a `FILE*`, as load_experts_ranges (#89): MSVC's `std::ifstream::read` splits a request
        // into 4095-byte freads, which took this path to 0.02 GiB/s on a Windows install without experts.bin.
        // The guard closes the handle on every return.
        struct Closer {
            FILE* f = nullptr;
            ~Closer() { if (f != nullptr) std::fclose(f); }
        } file;
        std::string open_name;
        std::vector<uint8_t> buf;
        for (;;) {
            const int64_t l = next.fetch_add(1);
            if (l >= lay.n_layers || bad) break;
            wait_ready(l);
            const auto& fm = lay.fmt[(size_t) l];
            const uint64_t blob = lay.bytes[(size_t) l];
            const uint64_t per[3] = {fm.up_off, fm.down_off - fm.up_off, blob - fm.down_off};
            const uint64_t at[3] = {0, fm.up_off, fm.down_off};
            for (int r = 0; r < 3; ++r) {
                // the handle is kept while consecutive roles share a file (every layer of a v3 pack)
                const std::string name = expert_gguf_file(gguf, lay, l, r);
                if (name != open_name) {
                    if (file.f != nullptr) std::fclose(file.f);
                    file.f = std::fopen(name.c_str(), "rb");
                    if (file.f == nullptr) { bad = true; return; }
                    open_name = name;
                }
                FILE* const f = file.f;
                const uint64_t src = lay.gguf_off[(size_t) (3 * l + r)];
                const uint64_t total = per[r] * (uint64_t) lay.n_expert;
                const uint64_t chunk = per[r] * 16;           // 16 experts per read
                buf.resize((size_t) chunk);
                for (uint64_t done = 0; done < total; done += chunk) {
                    const uint64_t n = std::min<uint64_t>(chunk, total - done);
                    // 64-bit seek: a shard is tens of GB
                    if (SLENDER_FSEEK64(f, src + done) != 0) { bad = true; return; }
                    if (std::fread(buf.data(), 1, (size_t) n, f) != (size_t) n) { bad = true; return; }
                    for (uint64_t k = 0; k < n / per[r]; ++k) {
                        const uint64_t e = done / per[r] + k;
                        std::memcpy(dst + dst_blob(l, (int64_t) e) + at[r], buf.data() + k * per[r], (size_t) per[r]);
                    }
                }
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i = 1; i < threads; ++i) pool.emplace_back(worker);
    worker();
    for (auto& t : pool) t.join();
    if (bad) {
        st.seconds = -1.0;
        st.ok = false;
        st.error = "short read or unreadable shard while reading the experts from the GGUF";
        return st;
    }
    st.bytes = lay.total;
    st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return st;
}

ArenaExpertSource::~ArenaExpertSource() { close(); }

bool ArenaExpertSource::open(const std::string& pack_dir, int64_t n_layers, int64_t n_expert, int threads,
                             std::string& err, uint64_t max_pinned_bytes,
                             const std::string& shared_arena_file) {
    close();
    const std::string path = pack_dir + "/experts.bin";
    // plan v0.3 P6: the layout (canonical, or a native pack's per-layer blobs) was loaded by the driver
    const slender::kernels::cpu::ExpertLayout& lay = slender::kernels::cpu::expert_layout();
    if (lay.n_layers != n_layers || lay.n_expert != n_expert) {
        err = "ArenaExpertSource: the expert layout was loaded for a different geometry";
        return false;
    }
    const int64_t blob = (int64_t) lay.max_blob;
    const uint64_t want = lay.total;

    // plan v0.3 P6: no experts.bin in a native pack -> the experts come straight from the GGUF
    const bool from_gguf = !std::ifstream(path, std::ios::binary) && lay.native && !lay.gguf_off.empty() && !gguf_.empty();
    // SIZE CHECK BEFORE THE ALLOCATION, not after.  A wrong pack should name the two numbers rather than spend
    // 34 GB and a minute of loading first.
    if (from_gguf) {
        // every (file, offset) of native_experts.txt must be the tensor it claims, of the pack's type and
        // dimensions and inside its file - before the allocation, so a pack of another model or a truncated
        // shard is a message rather than an arena of plausible wrong experts
        if (!check_experts_gguf(gguf_, lay, err)) { err = "ArenaExpertSource: " + err; return false; }
    } else {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) { err = "ArenaExpertSource: cannot open " + path; return false; }
        const uint64_t got = (uint64_t) f.tellg();
        if (got != want && got != want + (uint64_t) blob) {   // + one blob: SLENDER_ARENA_MMAP's padded file
            char buf[400];
            std::snprintf(buf, sizeof buf,
                          "ArenaExpertSource: %s is %llu B but %lld layers x %lld experts (blobs up to %lld B) "
                          "make %llu B - this is not the pack this geometry came from",
                          path.c_str(), (unsigned long long) got, (long long) n_layers, (long long) n_expert,
                          (long long) blob, (unsigned long long) want);
            err = buf;
            return false;
        }
    }

    // SLENDER_ARENA_MMAP=1 (a small-RAM machine whose GPUs hold most experts): the arena is the pack's experts.bin
    // mapped READ-ONLY - not locked, not pinned.  The page cache keeps what the CPU pool and the prompt path
    // actually read (the experts no VRAM cache holds) and gives back the rest under memory pressure; a page
    // dropped is re-read from the file, so a result never depends on what is resident.  The GPUs then get no
    // mapped alias: run with --pcie-frac 0.  The first start writes experts.bin (arena layout, padded by one blob
    // so a whole-slot copy may start at any expert), later ones map it.
#if defined(_WIN32)
    static const bool arena_mmap = false;   // POSIX mmap/madvise: Linux only for now
#else
    static const bool arena_mmap = [] { const char* v = std::getenv("SLENDER_ARENA_MMAP"); return v && v[0] == '1'; }();
    if (arena_mmap) {
        const uint64_t file_bytes = want + (uint64_t) blob;
        uint64_t have = 0;
        {
            std::ifstream f(path, std::ios::binary | std::ios::ate);
            if (f) have = (uint64_t) f.tellg();
        }
        if (have == file_bytes) {
            const int fd = ::open(path.c_str(), O_RDONLY);
            void* v = fd >= 0 ? mmap(nullptr, (size_t) file_bytes, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
            if (fd >= 0) ::close(fd);
            if (v == MAP_FAILED) { err = "ArenaExpertSource: mmap of " + path + " failed"; return false; }
            map_ = v;
            map_bytes_ = file_bytes;
            base_ = (const uint8_t*) v;
            pinned_bytes_ = 0;
            dev_slice_.clear();
            slice_bytes_ = 0;
            ranges_ = false;
            blobs_ = n_layers * n_expert;
            n_expert_ = n_expert;
            reads_ = 0;
            note_ = "mapped read-only from " + path + " (SLENDER_ARENA_MMAP: not locked, not pinned)";
            gib_per_s_ = 0.0;
            load_seconds_ = load_read_s_ = load_copy_s_ = 0.0;
            record_inputs(path, gguf_, lay, from_gguf);   // session files: the mapped experts.bin is a model input
            return true;
        }
    }
#endif

    // #633: THE RAM BEFORE THE ALLOCATION.  On Linux the arena is an anonymous mapping that succeeds whatever the host
    // has; its pages are committed as the load writes them, so a container whose memory limit is below the arena was
    // killed by the OOM killer part-way through the load, without a message.  A hard cgroup limit below it is
    // certain to end that way: refused, with the numbers.  Less RAM available than the arena (another program, an
    // engine still exiting) is only a warning - the OS may make room - per the recommend-not-force rule.
    ram_warning_.clear();
    ram_short_ = false;
    // (a shared arena, --shared-expert-arena, may already be in RAM for another engine: not checked)
    if (detail::HostMemory hm; shared_arena_file.empty() && detail::host_available_memory(hm)) {
        // --ram-keep-gib W: the arena is chosen only if W GiB stay free after it, so its need here is the arena plus W
        const uint64_t need = arena_need_with_keep(want + (uint64_t) blob, ram_keep_bytes);
        // under a hard limit the arena also needs the headroom (the engine's own memory comes on top of it, and the arena is never given back)
        const uint64_t limit_need = arena_hard_limit_need(want + (uint64_t) blob, ram_keep_bytes, hard_limit_headroom_bytes, fall_back_when_ram_short);
        const double gib = 1073741824.0;
        char buf[512];
        char keep_note[96] = "";
        if (ram_keep_bytes > 0)
            std::snprintf(keep_note, sizeof keep_note, ", with the %.2f GiB --ram-keep-gib asks to leave free", (double) ram_keep_bytes / gib);
        if (arena_ram_verdict(limit_need, ~uint64_t{0}, hm.cgroup_limit, fall_back_when_ram_short) != ArenaRamVerdict::Load) {
            if (fall_back_when_ram_short) {   // #4846: the caller reads the experts from the file instead of refusing
                std::snprintf(buf, sizeof buf, "it needs %.2f GiB (with the %.2f GiB the engine's own memory and the RAM to keep take on top of it) and this process's memory limit is %.2f GiB",
                              (double) limit_need / gib, (double) (limit_need - (want + (uint64_t) blob)) / gib, (double) hm.cgroup_limit / gib);
                err = buf;
                ram_short_ = true;
                return false;
            }
            std::snprintf(buf, sizeof buf,
                          "ArenaExpertSource: the expert arena needs %.2f GiB of RAM but this process's memory limit "
                          "(cgroup memory.max / memory.limit_in_bytes) is %.2f GiB: it would be killed while loading. "
                          "Raise the container's limit, or run with less RAM: --mmap-experts with "
                          "--resident-budget-gib N keeps only the hottest experts in RAM",
                          (double) need / gib, (double) hm.cgroup_limit / gib);
            err = buf;
            return false;
        }
        if (hm.available < need) {
            // #4051: the shortfall is often an engine that was still exiting (the code's own example), a few seconds
            // from giving its RAM back: wait for it, not for ever, and say so.  SLENDER_ARENA_RAM_WAIT_S changes the
            // seconds (0 loads at once, as before this wait).  Still short after it (and after the give-back below): the caller's
            // --mmap-experts fallback (#4846) when it asked for one, otherwise the load goes on and only warns.
            double wait_s = 20.0;
            if (const char* w = std::getenv("SLENDER_ARENA_RAM_WAIT_S"); w != nullptr && w[0] != '\0') {
                char* end = nullptr;
                const double v = std::strtod(w, &end);
                if (end != w && *end == '\0' && v >= 0.0 && v <= 3600.0) wait_s = v;
            }
            double waited = 0.0;
            uint64_t avail = hm.available;
            if (wait_s > 0.0) {
                const bool came = detail::wait_for_ram(
                    need, wait_s, 0.25, 5.0,
                    [](uint64_t& a) { detail::HostMemory h; if (!detail::host_available_memory(h)) return false; a = h.available; return true; },
                    [](double s) { std::this_thread::sleep_for(std::chrono::duration<double>(s)); },
                    [&](double w, uint64_t a) {
                        std::fprintf(stderr, "slenderengine: the expert arena needs %.2f GiB of RAM%s and %.2f GiB is "
                                             "available; waiting up to %.0f s for it (another engine still exiting?) - "
                                             "%.0f s so far (SLENDER_ARENA_RAM_WAIT_S changes this)\n",
                                     (double) need / gib, keep_note, (double) a / gib, wait_s, w);
                    },
                    waited, avail);
                if (came)
                    std::fprintf(stderr, "slenderengine: %.2f GiB of RAM is available now (after %.1f s): loading the "
                                         "expert arena\n", (double) avail / gib, waited);
                hm.available = avail;
            }
            if (hm.available < need && give_back_ram) {
                // #4846: the shortfall survived the wait.  A lock the engine took by itself (the PLE table's residency lock) is
                // given back before the registration starts: its pages stay cached, the OS may take them for the arena.
                const uint64_t freed = give_back_ram();
                if (freed > 0) {
                    detail::HostMemory h2;
                    if (detail::host_available_memory(h2)) {
                        std::fprintf(stderr, "slenderengine: the expert arena needs %.2f GiB of RAM and %.2f GiB was available: "
                                             "gave back %.2f GiB of locked RAM, %.2f GiB is available now\n",
                                     (double) need / gib, (double) hm.available / gib, (double) freed / gib, (double) h2.available / gib);
                        hm.available = h2.available;
                    }
                }
            }
            if (arena_ram_verdict(need, hm.available, ~uint64_t{0}, fall_back_when_ram_short) == ArenaRamVerdict::FallBack) {
                // #4846 (owner 11-01): still short after the wait and the give-back.  Registering anyway can stall the whole host in
                // reclaim until it is power-cycled: nothing is allocated, the caller takes the --mmap-experts source for this run.
                std::snprintf(buf, sizeof buf,
                              "it needs %.2f GiB%s and %.2f GiB is available (%.2f GiB short%s)",
                              (double) need / gib, keep_note, (double) hm.available / gib, (double) (need - hm.available) / gib,
                              waited > 0.0 ? ", after waiting" : "");
                err = buf;
                ram_short_ = true;
                return false;
            }
            if (hm.available < need) {
                std::snprintf(buf, sizeof buf,
                              "the expert arena needs %.2f GiB of RAM but %.2f GiB is available (%.2f GiB short%s): the "
                              "load may swap or be stopped by the OS%s. Close other programs, or run with less RAM: "
                              "--mmap-experts with --resident-budget-gib N",
                              (double) need / gib, (double) hm.available / gib, (double) (need - hm.available) / gib,
                              waited > 0.0 ? ", after waiting" : "",
                              hm.available < need / 2 ? " - with this little room the whole machine can stall in "
                                                        "memory reclaim until it is restarted (#4051); on Linux a "
                                                        "systemd MemoryHigh= below the RAM keeps one program from "
                                                        "taking all of it" : "");
                ram_warning_ = buf;
            }
        }
    }

    uint64_t pack_hash = 0;
    if (!shared_arena_file.empty() &&
        !shared_arena_pack_hash(pack_dir, path, gguf_, lay, pack_hash, err)) return false;

    // one layer per registration slice, so no expert straddles two registrations.  The arena is one blob
    // longer than the file: a copy of a whole VRAM slot (the largest blob) may then start at any expert.
    std::vector<uint64_t> bounds, loff, lbytes;
    for (int64_t l = 0; l < n_layers; ++l) {
        bounds.push_back(lay.layer_offset(l));
        loff.push_back(lay.layer_offset(l));
        lbytes.push_back(lay.layer_total_bytes(l));
    }
    bounds.push_back(want);
    // Pin by need: the arena gets a page-aligned blob STRIDE (blob rounded up to 4 KiB, ~+0.15 %), so every blob starts
    // on a page and any set of blobs can be registered exactly (a canonical blob is 337.5 pages: packed, an isolated
    // blob could never be registered without its neighbours' bytes).  Not with the mapped arena file (SLENDER_ARENA_MMAP
    // writes experts.bin from the arena) or per-expert mixed packs (variable blob sizes within a layer).  The file offsets
    // (loff) stay packed; only the destination moves.
    padded_ = false;
    pad_ = PadMap{};
    if (pin_by_need_ && !pin_pairs_.empty() && !arena_mmap && shared_arena_file.empty() && !lay.mixed_experts) {   // (a shared arena file has one layout for every process: the packed one)
        padded_ = true;
        uint64_t at = 0;
        for (int64_t l = 0; l < n_layers; ++l) {
            const uint64_t b = lay.blob_bytes(l), s = (b + 4095) & ~(uint64_t) 4095;
            pad_.dst_off.push_back(at);
            pad_.blob.push_back(b);
            pad_.stride.push_back(s);
            at += s * (uint64_t) n_expert;
        }
        pad_.total = at;
    }
    const uint64_t arena_bytes = padded_ ? pad_.total : want;   // the spare blob below comes on top, as before
    // Pin by need: the pairs set_pin_priority gave, as byte ranges in priority order.  Neighbours (adjacent blobs) merge
    // into one range that takes the best rank of its members, so the hottest experts are registered first and the
    // number of cudaHostRegister calls stays far below the number of pairs.
    std::vector<std::pair<uint64_t, uint64_t>> need_ranges;
    const bool by_need = padded_;
    if (by_need) {
        // every blob starts on a page and owns its whole stride (pad included), so a run of adjacent blobs is one exact
        // range: [first start, last start + stride).  The best rank of a run's members is its priority.
        struct Ext { uint64_t off, len; size_t rank; int tier; };
        std::vector<Ext> ex;
        ex.reserve(pin_pairs_.size());
        std::vector<uint8_t> seen((size_t) (n_layers * n_expert), 0);
        for (size_t i = 0; i < pin_pairs_.size(); ++i) {
            const int64_t l = pin_pairs_[i].first, e = pin_pairs_[i].second;
            if (l < 0 || l >= n_layers || e < 0 || e >= n_expert || seen[(size_t) (l * n_expert + e)]) continue;
            seen[(size_t) (l * n_expert + e)] = 1;
            ex.push_back({arena_off(l, e), pad_.stride[(size_t) l], i, i < pin_first_ ? 0 : 1});
        }
        std::sort(ex.begin(), ex.end(), [](const Ext& a, const Ext& b) { return a.off < b.off; });
        std::vector<Ext> merged;
        for (const Ext& x : ex) {
            if (!merged.empty() && merged.back().off + merged.back().len == x.off && merged.back().tier == x.tier) {
                merged.back().len += x.len;
                merged.back().rank = std::min(merged.back().rank, x.rank);
            } else {
                merged.push_back(x);
            }
        }
        std::stable_sort(merged.begin(), merged.end(), [](const Ext& a, const Ext& b) { return a.rank < b.rank; });
        for (const Ext& x : merged) need_ranges.emplace_back(x.off, x.len);
    }
    // #285: on Windows the per-layer registration runs on a thread ahead of the readers, which wait for their
    // layer's slice (the whole arena registered before the load cost ~2.5 s at 33 GiB of 4 KB pages, not hidden).
    // Only where the whole arena would be registered: no cap (SLENDER_ARENA_PIN_GIB, multi-GPU), no shared arena.
    // Linux keeps the whole-arena pin (#253). OPT-IN (SLENDER_DEFERRED_REGISTER=1): on the RTX 5070 / Windows the
    // arena registered per layer before it is filled decoded ~10% slower than the old order (whole-arena try, sliced
    // fallback after the load) with identical output; the start-time gain does not pay for that.
#ifdef _WIN32
    const char* defer_env = std::getenv("SLENDER_DEFERRED_REGISTER");
    const bool deferred = !by_need && max_pinned_bytes == 0 && arena_pin_cap_gib() == -1 && shared_arena_file.empty() &&
                          (defer_env != nullptr && defer_env[0] != 0 && defer_env[0] != '0');
#else
    const bool deferred = false;
#endif
    PinnedArena* a = by_need ? new PinnedArena(arena_bytes + (uint64_t) blob, PinnedArena::ByNeed{}, need_ranges,
                                               max_pinned_bytes, shared_arena_file, pack_hash)
                   : deferred ? new PinnedArena(want + (uint64_t) blob, bounds, PinnedArena::Deferred{})
                              : new PinnedArena(want + (uint64_t) blob, bounds, max_pinned_bytes,
                                                shared_arena_file, pack_hash);
    if (!a->valid()) {
        const std::string why = a->note;
        delete a;
        err = "ArenaExpertSource: the arena could not be reserved (" +
              std::to_string(want + (uint64_t) blob) + " B)" +
              (why.empty() ? std::string{} : ": " + why);
        return false;
    }
    // #285: unbuffered when the drive is read anyway and the file cache could not keep the experts for the next
    // start either (a 64 GB PC); otherwise the buffered readers, which a warm restart serves from the cache
    std::vector<std::string> files;
    if (from_gguf) {
        for (int64_t l = 0; l < n_layers; ++l)
            for (int r = 0; r < 3; ++r) {
                const std::string f = expert_gguf_file(gguf_, lay, l, r);
                if (std::find(files.begin(), files.end(), f) == files.end()) files.push_back(f);
            }
    } else {
        files.push_back(path);
    }
    std::string why;
    const bool unbuffered = experts_unbuffered(files, want + (uint64_t) blob, why);
    const int readers = unbuffered ? std::max(threads, 16) : threads;   // 16 keep a PCIe 5 drive's queue full
    LoadStats st;
    // A shared arena (--shared-expert-arena, the replicas): ONE engine reads the experts into it, the others wait and skip the
    // read.  The state word in the file's header says who: 0 nobody, a pid loading, ~0 filled.  An engine that finds a
    // pid that is gone takes the load over (the previous one died mid-read: the arena is read again from the start), so a
    // dead loader never leaves the others waiting, and an engine that waits too long loads it itself.
    constexpr uint64_t kArenaFilled = ~uint64_t{0};
    std::atomic<uint64_t>* arena_state = padded_ ? nullptr : a->shared_state;
    bool arena_leader = false, arena_skip = false;
    if (arena_state != nullptr) {
        const uint64_t me = arena_this_pid();
        const auto t_begin = std::chrono::steady_clock::now();
        bool said = false;
        for (;;) {
            uint64_t cur = arena_state->load(std::memory_order_acquire);
            if (cur == kArenaFilled) { arena_skip = true; break; }
            if (cur == 0 || cur == me) {
                if (arena_state->compare_exchange_strong(cur, me, std::memory_order_acq_rel)) { arena_leader = true; break; }
                continue;
            }
            const bool alive = arena_pid_alive(cur);
            if (!alive) {
                if (arena_state->compare_exchange_strong(cur, me, std::memory_order_acq_rel)) {
                    std::fprintf(stderr, "slenderengine: shared expert arena: engine %llu died while reading it; reading it again\n",
                                 (unsigned long long) cur);
                    arena_leader = true;
                    break;
                }
                continue;
            }
            if (std::chrono::steady_clock::now() - t_begin > std::chrono::minutes(45)) break;   // (loads it on its own)
            if (!said) {
                said = true;
                std::fprintf(stderr, "slenderengine: shared expert arena: engine %llu is reading the experts; waiting for it "
                                     "instead of reading them again\n", (unsigned long long) cur);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
    }
    std::atomic<int> ready{0};
    std::thread reg;
    if (deferred) {
        int dev = 0;
        cudaGetDevice(&dev);
        reg = std::thread([a, &ready, dev] {
            cudaSetDevice(dev);
            a->register_slices(ready);
        });
    }
    const std::atomic<int>* rp = deferred ? &ready : nullptr;
    if (arena_skip) {
        st.ok = true;
        st.bytes = want;
        st.seconds = 0.0;
        std::fprintf(stderr, "slenderengine: shared expert arena: already filled by another engine; the read is skipped\n");
    } else if (from_gguf) {
        st = load_experts_gguf(gguf_, a->data(), lay, readers, unbuffered, rp, padded_ ? &pad_ : nullptr);
    } else {
        if (unbuffered && !padded_) st = load_experts_direct(path, a->data(), loff, lbytes, readers, /*chunk=*/8u << 20, rp);
        if (!unbuffered || padded_ || (!st.ok && st.error.empty()))   // unaligned ranges / the padded layout: the buffered reader
            st = load_experts_ranges(path, a->data(), loff, lbytes, threads, /*chunk=*/8u << 20, rp, padded_ ? &pad_ : nullptr);
    }
    if (reg.joinable()) reg.join();
    std::fprintf(stderr, "slenderengine: expert arena read %s (%s)\n", unbuffered ? "unbuffered" : "through the file cache",
                 why.c_str());
    if (!st.ok) {
        if (arena_leader) arena_state->store(0, std::memory_order_release);   // (somebody else may try)
        delete a;
        err = "ArenaExpertSource: the expert load was refused: " + (st.error.empty() ? std::string("unknown") : st.error);
        return false;
    }
    if (st.bytes != want) {
        if (arena_leader) arena_state->store(0, std::memory_order_release);
        delete a;
        err = "ArenaExpertSource: the load read " + std::to_string(st.bytes) + " B of " + std::to_string(want);
        return false;
    }
    if (arena_leader) arena_state->store(kArenaFilled, std::memory_order_release);   // the others may use (and skip reading) it
    if (std::getenv("SLENDER_VERIFY_ARENA") != nullptr) {   // tests: the loaded arena's checksum, any loader
        std::fprintf(stderr, "slenderengine: expert arena checksum %016llx (%.2f GiB)\n",
                     (unsigned long long) fnv1a64(a->data(), want), (double) want / (1ull << 30));
    }
    // the first start: write experts.bin for the mapped starts after this one - only when the drive has room for it
    // and 2 GiB more (a full drive fails other writes too); otherwise this start says so and runs pinned as before
    std::error_code space_ec;
    const uint64_t free_disk = arena_mmap && from_gguf ? (uint64_t) std::filesystem::space(
        std::filesystem::path(path).parent_path(), space_ec).available : 0;
    const bool room = !space_ec && free_disk >= want + (uint64_t) blob + (2ull << 30);
    if (arena_mmap && from_gguf && !room)
        std::fprintf(stderr, "slenderengine: SLENDER_ARENA_MMAP: NOT writing %s - %.1f GiB free on that drive, it needs "
                             "%.1f GiB plus 2 GiB to spare; this start keeps the arena in RAM\n", path.c_str(),
                     (double) free_disk / 1073741824.0, (double) (want + (uint64_t) blob) / 1073741824.0);
    if (arena_mmap && from_gguf && room) {
        const std::string tmp = path + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        bool ok = f != nullptr && std::fwrite(a->data(), 1, (size_t) want, f) == (size_t) want;
        if (ok) {
            std::vector<uint8_t> pad((size_t) blob, 0);
            ok = std::fwrite(pad.data(), 1, pad.size(), f) == pad.size();
        }
        if (f) ok = std::fclose(f) == 0 && ok;
        if (ok) ok = std::rename(tmp.c_str(), path.c_str()) == 0;
        if (!ok) std::remove(tmp.c_str());
        std::fprintf(stderr, "slenderengine: SLENDER_ARENA_MMAP: %s %s (the next start maps it)\n",
                     ok ? "wrote" : "could NOT write", path.c_str());
    }
    arena_ = a;
    base_ = a->data();
    pinned_bytes_ = a->registered_bytes;
    // plan v0.3 P6: device aliases of the mapped registration, for the PCIe share of the misses
    dev_slice_.clear();
    slice_bytes_ = a->slice_bytes;
    pin_start_.clear(); pin_end_.clear(); pin_dev_.clear(); layer_pcie_.clear();
    ranges_ = false;
    if (a->by_need) {
        // device alias of each registered range's start (device_alias adds the blob's distance from it); one
        // refusal drops the whole table: no PCIe share rather than a wrong pointer
        ranges_ = true;
        for (const auto& r : a->pin_ranges) {
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, (void*) (base_ + r.first), 0) != cudaSuccess) {
                (void) cudaGetLastError();
                ranges_ = false;
                break;
            }
            pin_start_.push_back(r.first);
            pin_end_.push_back(r.first + r.second);
            pin_dev_.push_back((const uint8_t*) d);
            slender::core::dma_register_host_range(base_ + r.first, d, (size_t) r.second);
        }
        if (!ranges_) {
            for (uint64_t off : pin_start_) slender::core::dma_unregister_host_range(base_ + off);
            pin_start_.clear(); pin_end_.clear(); pin_dev_.clear();
            pinned_bytes_ = 0;
        } else {
            layer_pcie_.assign((size_t) n_layers, 0);
            n_expert_ = n_expert;   // pinned() reads it; the common tail below sets the same value
            for (int64_t l = 0; l < n_layers; ++l)
                for (int64_t e = 0; e < n_expert && !layer_pcie_[(size_t) l]; ++e)
                    layer_pcie_[(size_t) l] = pinned(l, e) ? 1 : 0;
        }
    } else if (a->registered_bytes > 0) {
        std::vector<uint64_t> starts = a->slice_bytes > 0 ? a->slice_starts : std::vector<uint64_t>{0};
        for (size_t si = 0; si < starts.size(); ++si) {
            const uint64_t off = starts[si];
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, (void*) (base_ + off), 0) != cudaSuccess) {
                (void) cudaGetLastError();
                for (size_t k = 0; k < dev_slice_.size(); ++k)
                    slender::core::dma_unregister_host_range(base_ + starts[k]);
                dev_slice_.clear();
                break;
            }
            dev_slice_.push_back((const uint8_t*) d);
            const uint64_t len = (si + 1 < starts.size()) ? (starts[si + 1] - off)
                                                          : (a->registered_bytes > off ? a->registered_bytes - off : 0);
            if (len > 0) slender::core::dma_register_host_range(base_ + off, d, (size_t) len);
        }
    }
    blobs_ = n_layers * n_expert;
    n_expert_ = n_expert;
    reads_ = 0;
    note_ = a->note;
    gib_per_s_ = st.gib_per_second();
    load_seconds_ = st.seconds;
    load_read_s_ = st.read_seconds;
    load_copy_s_ = st.copy_seconds;
    record_inputs(path, gguf_, lay, from_gguf);
    return true;
}

void ArenaExpertSource::close() {
    if (base_ != nullptr) {
        for (uint64_t off : pin_start_) slender::core::dma_unregister_host_range(base_ + off);
        if (arena_ != nullptr) {
            const auto* a = (const PinnedArena*) arena_;
            if (a->slice_bytes > 0) {
                for (uint64_t off : a->slice_starts) slender::core::dma_unregister_host_range(base_ + off);
            } else {
                slender::core::dma_unregister_host_range(base_);
            }
        }
    }
#if !defined(_WIN32)
    if (map_ != nullptr) munmap(map_, (size_t) map_bytes_);
#endif
    map_ = nullptr;
    map_bytes_ = 0;
    inputs_.clear();
    if (arena_ != nullptr) {
        delete (PinnedArena*) arena_;
        arena_ = nullptr;
    }
    base_ = nullptr;
    blobs_ = 0;
    n_expert_ = 0;
}

void ArenaExpertSource::prefetch(int64_t layer, int64_t expert) {
#if defined(_WIN32)
    (void) layer; (void) expert;
#else
    if (map_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return;
    const auto& lay = slender::kernels::cpu::expert_layout();
    const uint64_t off = lay.blob_offset(layer, expert) & ~(uint64_t) 4095;
    const uint64_t end = lay.blob_offset(layer, expert) + lay.blob_bytes(layer, expert);
    madvise((uint8_t*) map_ + off, (size_t) (end - off), MADV_WILLNEED);
#endif
}

// Only the pages wholly inside the blob: a page shared with a neighbour the CPU may still read stays.  MADV_DONTNEED
// unmaps them from this process; they stay in the page cache as clean, unmapped pages - the first the kernel takes
// back under pressure, and a minor fault away when the CPU needs the expert again (an adaptive swap evicts it).
// Dropping them from the cache too (POSIX_FADV_DONTNEED) made every eviction a re-read from the disk: ~200 major
// faults a second in decode, +8 ms a window.  The memory the arena used to hold was never the cache itself but
// ROCclr's pin-in-place locks on it (see main) - locked pages are the ones the kernel cannot take back.
uint64_t ArenaExpertSource::release(int64_t layer, int64_t expert) {
#if defined(_WIN32)
    (void) layer; (void) expert;
    return 0;
#else
    if (map_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return 0;
    const auto& lay = slender::kernels::cpu::expert_layout();
    const uint64_t off = (lay.blob_offset(layer, expert) + 4095) & ~(uint64_t) 4095;
    const uint64_t end = (lay.blob_offset(layer, expert) + lay.blob_bytes(layer, expert)) & ~(uint64_t) 4095;
    if (end <= off) return 0;
    if (madvise((uint8_t*) map_ + off, (size_t) (end - off), MADV_DONTNEED) != 0) return 0;
    return end - off;
#endif
}

int64_t ArenaExpertSource::pin_range_of(uint64_t off, uint64_t len) const {
    // last range starting at or before the blob; it must also end after it (a blob is inside ONE range: merged
    // neighbours are contiguous, and a blob split by a trimmed page is reported unpinned - the safe answer)
    const auto it = std::upper_bound(pin_start_.begin(), pin_start_.end(), off);
    if (it == pin_start_.begin()) return -1;
    const size_t i = (size_t) (it - pin_start_.begin()) - 1;
    return off + len <= pin_end_[i] ? (int64_t) i : -1;
}

uint64_t ArenaExpertSource::arena_off(int64_t layer, int64_t expert) const {
    return padded_ ? pad_.blob_off(layer, expert) : slender::kernels::cpu::expert_layout().blob_offset(layer, expert);
}

bool ArenaExpertSource::pcie_layer(int64_t layer) const {
    if (!ranges_) return device_alias(layer, 0) != nullptr;   // the prefix rule (ExpertSource's default)
    return layer >= 0 && (size_t) layer < layer_pcie_.size() && layer_pcie_[(size_t) layer] != 0;
}

bool ArenaExpertSource::pinned(int64_t layer, int64_t expert) const {
    if (base_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return false;
    const auto& lay = slender::kernels::cpu::expert_layout();
    if (ranges_) return pin_range_of(arena_off(layer, expert), lay.blob_bytes(layer, expert)) >= 0;   // the whole blob inside ONE registered range
    return lay.blob_offset(layer, expert) + lay.blob_bytes(layer, expert) <= pinned_bytes_;
}

const uint8_t* ArenaExpertSource::device_alias(int64_t layer, int64_t expert) const {
    if (ranges_) {   // pin by need: the range's device base + the blob's offset inside it
        if (base_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return nullptr;
        const auto& rl = slender::kernels::cpu::expert_layout();
        const uint64_t off = arena_off(layer, expert);
        const int64_t i = pin_range_of(off, rl.blob_bytes(layer, expert));
        return i < 0 ? nullptr : pin_dev_[(size_t) i] + (off - pin_start_[(size_t) i]);
    }
    if (dev_slice_.empty() || !pinned(layer, expert)) return nullptr;
    const auto& lay = slender::kernels::cpu::expert_layout();
    if (slice_bytes_ == 0) return dev_slice_[0] + lay.blob_offset(layer, expert);
    // one registration slice per layer
    if ((size_t) layer >= dev_slice_.size()) return nullptr;
    return dev_slice_[(size_t) layer] + (lay.blob_offset(layer, expert) - lay.layer_offset(layer));
}

const uint8_t* ArenaExpertSource::blob(int64_t layer, int64_t expert) {
    if (base_ == nullptr) return nullptr;
    if (layer < 0 || expert < 0 || expert >= n_expert_) return nullptr;
    const int64_t idx = layer * n_expert_ + expert;
    if (idx < 0 || idx >= blobs_) return nullptr;
    reads_.fetch_add(1, std::memory_order_relaxed);
    // Pointer arithmetic into resident memory.  No fault, no copy, no mapping - which is the entire point of
    // this class over `FileExpertSource`.
    return base_ + arena_off(layer, expert);
}

const uint8_t* ArenaExpertSource::blob_at(int64_t layer, int64_t expert) const {
    if (base_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return nullptr;
    const int64_t idx = layer * n_expert_ + expert;
    if (idx < 0 || idx >= blobs_) return nullptr;
    return base_ + arena_off(layer, expert);   // (the padded layout of pin by need too)
}

void slru_score_pool(const SlruPoolInput& pool, const SlruPlanConfig& cfg,
                     std::vector<uint8_t>& local_recency,
                     std::vector<SlruGraduation>& out_grads,
                     std::vector<SlruSwap>& out_core_swaps,
                     std::vector<SlruSwap>& out_tail_swaps) {
    if (pool.layers == nullptr || pool.layers->empty() || pool.cache == nullptr ||
        cfg.usage == nullptr || cfg.host_res == nullptr || cfg.profile_rank == nullptr || cfg.n_expert <= 0)
        return;

    const int64_t usable = std::min<int64_t>(pool.usable_slots, (int64_t) local_recency.size());
    auto is_tail_slot = [&](int32_t s) -> bool {
        return s >= 0 && s < usable && local_recency[(size_t) s] != 0;
    };
    auto is_core_slru_slot = [&](int32_t s) -> bool {
        return s >= 0 && s < usable && local_recency[(size_t) s] == 0;
    };

    // ---- Step A: Zero-copy graduation (recency tail -> protected LFU core metadata tag swap) ----
    if (usable >= 2 && cfg.tail_hits != nullptr && cfg.last_tick != nullptr) {
        struct GradEntry {
            float u;
            uint32_t tick;
            uint16_t hits;
            int32_t rank;
            int32_t layer;
            int32_t e;
            int32_t slot;
            int32_t idx;
            uint64_t room;
        };
        std::vector<GradEntry> grad_tail, grad_core;
        for (const int32_t l : *pool.layers) {
            const size_t base = (size_t) l * (size_t) cfg.n_expert;
            for (int32_t e = 0; e < (int32_t) cfg.n_expert; ++e) {
                const size_t idx = base + (size_t) e;
                if (idx >= cfg.total_experts) break;
                const int32_t s = cfg.host_res[idx];
                if (s < 0 || s >= usable) continue;
                const uint64_t room = pool.cache->slot_room(s);
                if (pool.exact_slot_room != 0 && room != pool.exact_slot_room) continue;
                if (is_tail_slot(s)) {
                    if (cfg.tail_hits[idx] >= 2) {
                        grad_tail.push_back({cfg.usage[idx], cfg.last_tick[idx], cfg.tail_hits[idx],
                                             cfg.profile_rank[idx], l, e, s, (int32_t) idx, room});
                    }
                } else if (is_core_slru_slot(s)) {
                    grad_core.push_back({cfg.usage[idx], cfg.last_tick[idx], 0,
                                         cfg.profile_rank[idx], l, e, s, (int32_t) idx, room});
                }
            }
        }
        if (!grad_tail.empty() && !grad_core.empty()) {
            std::sort(grad_tail.begin(), grad_tail.end(), [](const GradEntry& a, const GradEntry& b) {
                if (a.hits != b.hits) return a.hits > b.hits;
                if (a.u != b.u) return a.u > b.u;
                if (a.tick != b.tick) return a.tick > b.tick;
                if (a.rank != b.rank) return a.rank < b.rank;
                if (a.layer != b.layer) return a.layer < b.layer;
                return a.e < b.e;
            });
            std::sort(grad_core.begin(), grad_core.end(), [](const GradEntry& a, const GradEntry& b) {
                if (a.u != b.u) return a.u < b.u;
                if (a.tick != b.tick) return a.tick < b.tick;
                if (a.rank != b.rank) return a.rank > b.rank;
                if (a.layer != b.layer) return a.layer > b.layer;
                return a.e > b.e;
            });
            std::vector<uint8_t> core_used(grad_core.size(), 0);
            for (const GradEntry& gt : grad_tail) {
                for (size_t ci = 0; ci < grad_core.size(); ++ci) {
                    if (core_used[ci]) continue;
                    const GradEntry& gc = grad_core[ci];
                    // Exact size-class preservation: never alter the byte-size inventory of core vs tail.
                    if (gc.room != gt.room) continue;
                    // Only demote a core expert that is genuinely colder (or equally cold & older).
                    if (gt.u < gc.u) continue;
                    if (gt.u == gc.u && gt.tick < gc.tick) continue;
                    core_used[ci] = 1;
                    local_recency[(size_t) gt.slot] = 0;
                    local_recency[(size_t) gc.slot] = 1;
                    out_grads.push_back({pool.home, gt.slot, gc.slot, gt.idx, gc.idx});
                    break;
                }
            }
        }
    }

    // ---- Step B: Protected LFU core swaps (existing LFU-decay rule, never evicts core for a 1-hit miss) ----
    struct Entry {
        float u;
        uint32_t tick;
        uint16_t tail_hits;
        bool pcie_wt;
        int32_t rank;
        int32_t layer;
        int32_t e;
    };
    std::vector<Entry> core_cand, core_vict, tail_cand, tail_vict;
    std::vector<uint8_t> promoted_in_core;
    const size_t layer_stride = (size_t) cfg.n_expert;
    const auto& lay_slru = slender::kernels::cpu::expert_layout();

    for (const int32_t l : *pool.layers) {
        const size_t base = (size_t) l * layer_stride;
        for (int32_t e = 0; e < (int32_t) cfg.n_expert; ++e) {
            const size_t idx = base + (size_t) e;
            if (idx >= cfg.total_experts) break;
            const int32_t s = cfg.host_res[idx];
            const int32_t rk = cfg.profile_rank[idx];
            const float raw_u = cfg.usage[idx];
            const uint32_t tk = cfg.last_tick != nullptr ? cfg.last_tick[idx] : 0u;
            if (s < 0) {
                if (pool.exact_blob_bytes != 0 && lay_slru.blob_bytes(l, e) != pool.exact_blob_bytes) continue;
                if (cfg.skip_cand && cfg.skip_cand(l, e)) continue;
                const float eff_u = (cfg.ssd_boost != 1.0f && cfg.is_ssd && cfg.is_ssd(l, e))
                                        ? raw_u * cfg.ssd_boost : raw_u;
                const bool wt = cfg.write_through && cfg.pcie_tick != nullptr &&
                                cfg.pcie_tick[idx] > cfg.last_adapt_tick;
                if (eff_u >= cfg.cand_floor) {
                    core_cand.push_back({eff_u, tk, 0, wt, rk, l, e});
                }
                if (eff_u >= cfg.min_gain_tail || (wt && eff_u > 0.0f)) {
                    tail_cand.push_back({eff_u, tk, 0, wt, rk, l, e});
                }
            } else if ((pool.exact_slot_room != 0 && pool.cache->slot_room(s) == pool.exact_slot_room) ||
                       (pool.exact_slot_room == 0 && (pool.min_room == 0 || pool.cache->slot_room(s) >= pool.min_room))) {
                if (is_tail_slot(s)) {
                    const uint16_t th = cfg.tail_hits != nullptr ? cfg.tail_hits[idx] : 0u;
                    tail_vict.push_back({raw_u, tk, th, false, rk, l, e});
                } else {
                    core_vict.push_back({raw_u, tk, 0, false, rk, l, e});
                }
            }
        }
    }

    if (!core_cand.empty() && !core_vict.empty()) {
        std::sort(core_cand.begin(), core_cand.end(), [](const Entry& a, const Entry& b) {
            if (a.u != b.u) return a.u > b.u;
            if (a.rank != b.rank) return a.rank < b.rank;
            if (a.layer != b.layer) return a.layer < b.layer;
            return a.e < b.e;
        });
        const size_t nc = std::min(core_cand.size(), core_vict.size());
        std::partial_sort(core_vict.begin(), core_vict.begin() + (ptrdiff_t) nc, core_vict.end(),
                          [](const Entry& a, const Entry& b) {
                              if (a.u != b.u) return a.u < b.u;
                              if (a.rank != b.rank) return a.rank > b.rank;
                              if (a.layer != b.layer) return a.layer > b.layer;
                              return a.e > b.e;
                          });
        for (size_t i = 0; i < nc; ++i) {
            if (core_cand[i].u < core_vict[i].u + cfg.eff_min_gain) break;
            out_core_swaps.push_back({core_cand[i].u - core_vict[i].u, core_cand[i].layer,
                                      core_cand[i].e, core_vict[i].e, core_vict[i].layer,
                                      false, core_cand[i].pcie_wt, core_cand[i].tick});
            if (promoted_in_core.empty()) promoted_in_core.assign(cfg.total_experts, 0);
            const size_t cidx = (size_t) core_cand[i].layer * layer_stride + (size_t) core_cand[i].e;
            if (cidx < promoted_in_core.size()) promoted_in_core[cidx] = 1;
        }
    }

    // ---- Step C: Fast on-demand LRU recency-tail admission (evicts ONLY within the recency tail) ----
    if (!tail_cand.empty() && !tail_vict.empty()) {
        std::sort(tail_cand.begin(), tail_cand.end(), [](const Entry& a, const Entry& b) {
            if (a.pcie_wt != b.pcie_wt) return a.pcie_wt;   // write-through PCIe misses first
            if (a.tick != b.tick) return a.tick > b.tick;
            if (a.u != b.u) return a.u > b.u;
            if (a.rank != b.rank) return a.rank < b.rank;
            if (a.layer != b.layer) return a.layer < b.layer;
            return a.e < b.e;
        });
        std::sort(tail_vict.begin(), tail_vict.end(), [](const Entry& a, const Entry& b) {
            if (a.tick != b.tick) return a.tick < b.tick;   // LRU: oldest stamp first
            if (a.u != b.u) return a.u < b.u;
            if (a.tail_hits != b.tail_hits) return a.tail_hits < b.tail_hits;
            if (a.rank != b.rank) return a.rank > b.rank;
            if (a.layer != b.layer) return a.layer > b.layer;
            return a.e > b.e;
        });
        size_t vi = 0;
        for (size_t ci = 0; ci < tail_cand.size() && vi < tail_vict.size(); ++ci) {
            const Entry& c = tail_cand[ci];
            const size_t cidx = (size_t) c.layer * layer_stride + (size_t) c.e;
            if (!promoted_in_core.empty() && cidx < promoted_in_core.size() && promoted_in_core[cidx])
                continue;
            const Entry& v = tail_vict[vi];
            const bool beats_gain = c.u >= v.u + cfg.min_gain_tail;
            const bool lru_stale = v.tick < c.tick && v.tail_hits == 0 &&
                                   c.u >= v.u && (c.u >= cfg.min_gain_tail || c.pcie_wt);
            if (!beats_gain && !lru_stale) continue;
            const float gain = std::max(0.01f, c.u - v.u);
            out_tail_swaps.push_back({gain, c.layer, c.e, v.e, v.layer, true, c.pcie_wt, c.tick});
            ++vi;
        }
    }
}

void slru_merge_swaps(std::vector<SlruSwap>& core_swaps, std::vector<SlruSwap>& tail_swaps,
                      int max_swaps, std::vector<SlruSwap>& out_swaps) {
    out_swaps.clear();
    if (max_swaps <= 0) return;
    auto core_cmp = [](const SlruSwap& a, const SlruSwap& b) {
        if (a.gain != b.gain) return a.gain > b.gain;
        if (a.layer != b.layer) return a.layer < b.layer;
        if (a.in != b.in) return a.in < b.in;
        if (a.out_layer != b.out_layer) return a.out_layer < b.out_layer;
        return a.out < b.out;
    };
    auto tail_cmp = [](const SlruSwap& a, const SlruSwap& b) {
        if (a.pcie_wt != b.pcie_wt) return a.pcie_wt;
        if (a.cand_tick != b.cand_tick) return a.cand_tick > b.cand_tick;
        if (a.gain != b.gain) return a.gain > b.gain;
        if (a.layer != b.layer) return a.layer < b.layer;
        if (a.in != b.in) return a.in < b.in;
        if (a.out_layer != b.out_layer) return a.out_layer < b.out_layer;
        return a.out < b.out;
    };
    std::sort(core_swaps.begin(), core_swaps.end(), core_cmp);
    std::sort(tail_swaps.begin(), tail_swaps.end(), tail_cmp);

    const size_t cap = (size_t) max_swaps;
    const size_t tail_reserve = !tail_swaps.empty() ? std::min(tail_swaps.size(), std::max<size_t>(1, cap / 3)) : 0;
    const size_t core_take = std::min(core_swaps.size(), cap - tail_reserve);
    const size_t tail_take = std::min(tail_swaps.size(), cap - core_take);
    const size_t core_extra = std::min(core_swaps.size() - core_take, cap - core_take - tail_take);

    out_swaps.reserve(core_take + core_extra + tail_take);
    for (size_t i = 0; i < tail_take; ++i) out_swaps.push_back(tail_swaps[i]);
    for (size_t i = 0; i < core_take + core_extra; ++i) out_swaps.push_back(core_swaps[i]);
}

}  // namespace slender::core

// ---- Foresight swap space (see include/slender/core/foresight_swap.hpp) ------------------------------------------
namespace slender::core {

bool ForesightSwap::init(int slots_per_layer, int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
                         const std::vector<int>& devices, std::string& err) {
    slots = slots_per_layer;
    n_layers = layers;
    n_expert = experts;
    const size_t ns = (size_t) (layers * slots);
    slot.reset(new Slot[ns]);
    where.assign((size_t) (layers * experts), -1);
    miss_cnt.assign((size_t) (layers * experts), 0);
    miss_at.assign((size_t) (layers * experts), 0);
    layer_card = card_of_layer;
    layer_dev.resize((size_t) layers);
    card_dev = devices;
    card_stream.assign(devices.size(), nullptr);
    card_mem.assign(devices.size(), nullptr);
    card_round.assign(devices.size(), ~0ull);
    card_used.assign(devices.size(), 0);
    const auto& lay = slender::kernels::cpu::expert_layout();
    for (size_t c = 0; c < devices.size(); ++c) {
        uint64_t bytes = 0;
        for (int64_t l = 0; l < layers; ++l)
            if (card_of_layer[(size_t) l] == (int) c) bytes += (uint64_t) slots * (uint64_t) lay.blob_bytes(l);
        if (bytes == 0) continue;
        const OnDevice on(devices[c]);
        cudaStream_t s = nullptr;
        if (cudaMalloc(&card_mem[c], bytes) != cudaSuccess ||
            cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot allocate " + std::to_string(bytes >> 20) + " MiB on CUDA" + std::to_string(devices[c]) +
                  " (raise --vram-reserve-mib by about that much)";
            return false;
        }
        card_stream[c] = s;
        uint64_t off = 0;
        for (int64_t l = 0; l < layers; ++l) {
            if (card_of_layer[(size_t) l] != (int) c) continue;
            layer_dev[(size_t) l] = devices[c];
            const uint64_t bb = (uint64_t) lay.blob_bytes(l);
            for (int s2 = 0; s2 < slots; ++s2) {
                Slot& sl = slot[(size_t) (l * slots + s2)];
                sl.dptr = (unsigned long long) ((uint8_t*) card_mem[c] + off);
                sl.bytes = bb;
                cudaEvent_t ev = nullptr;
                if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
                    cudaGetLastError();
                    err = "cannot create the copy events";
                    return false;
                }
                sl.ev = ev;
                off += bb;
            }
        }
    }
    filler_ = std::thread([this] { fill_loop(); });
    return true;
}

ForesightSwap::~ForesightSwap() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (filler_.joinable()) filler_.join();
    for (size_t c = 0; c < card_dev.size(); ++c) {
        const OnDevice on(card_dev[c]);
        if (card_stream[c]) cudaStreamSynchronize((cudaStream_t) card_stream[c]);
        if (card_mem[c]) cudaFree(card_mem[c]);
        if (card_stream[c]) cudaStreamDestroy((cudaStream_t) card_stream[c]);
    }
    if (slot)
        for (int64_t i = 0; i < n_layers * slots; ++i)
            if (slot[(size_t) i].ev) cudaEventDestroy((cudaEvent_t) slot[(size_t) i].ev);
}

void ForesightSwap::fill_loop() {
    slender::platform::name_this_thread("slender-fill");
    int cur_dev = -1;
    for (;;) {
        int64_t idx;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            idx = queue_.front();
            queue_.pop_front();
        }
        Slot& sl = slot[(size_t) idx];
        const int64_t l = idx / slots;
        const int dev = layer_dev[(size_t) l];
        if (dev != cur_dev) { cudaSetDevice(dev); cur_dev = dev; }
        cudaStream_t s = (cudaStream_t) card_stream[(size_t) layer_card[(size_t) l]];
        if (cudaMemcpyAsync((void*) sl.dptr, sl.src, sl.bytes, cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaEventRecord((cudaEvent_t) sl.ev, s) != cudaSuccess) {
            cudaGetLastError();
            if (!failed.exchange(true)) std::fprintf(stderr, "slenderengine serve: foresight swap: a copy failed - swap space off\n");
            continue;   // never marked issued: the slot is never used
        }
        sl.issued.store(true, std::memory_order_release);
    }
}

bool ForesightSwap::take(int64_t layer, int32_t expert, unsigned long long& ptr) {
    std::lock_guard<std::mutex> smu_lk(smu_);
    const int s = where[(size_t) (layer * n_expert + expert)];
    if (s < 0) return false;
    Slot& sl = slot[(size_t) (layer * slots + s)];
    if (!sl.ready) {
        if (!sl.loading || !sl.issued.load(std::memory_order_acquire)) { ++pending; return false; }
        const cudaError_t q = cudaEventQuery((cudaEvent_t) sl.ev);
        if (q != cudaSuccess) {
            if (q != cudaErrorNotReady) cudaGetLastError();
            ++pending;
            return false;
        }
        sl.ready = true;
        sl.loading = false;
        if (verify) {   // test mode: the bytes the GPU will read must be the expert's own
            std::vector<uint8_t> back((size_t) sl.bytes);
            const OnDevice on(layer_dev[(size_t) layer]);
            const bool same = cudaMemcpy(back.data(), (const void*) sl.dptr, (size_t) sl.bytes, cudaMemcpyDeviceToHost) ==
                                  cudaSuccess && std::memcmp(back.data(), sl.src, (size_t) sl.bytes) == 0;
            if (same) ++verify_ok;
            else {
                cudaGetLastError();
                ++verify_bad;
                sl.ready = false;                           // never serve it
                where[(size_t) (layer * n_expert + expert)] = -1;
                sl.expert = -1;
                return false;
            }
        }
    }
    sl.last_ref = completed.load(std::memory_order_acquire);
    ptr = sl.dptr;
    ++hits;
    return true;
}

void ForesightSwap::hold(int64_t layer, int32_t expert) {
    if (layer < 0 || layer >= n_layers || expert < 0 || expert >= n_expert) return;
    std::lock_guard<std::mutex> smu_lk(smu_);
    const size_t key = (size_t) (layer * n_expert + expert);
    const int s = where[key];
    where[key] = kHeld;
    if (s < 0) return;
    Slot& sl = slot[(size_t) (layer * slots + s)];
    sl.expert = kDropped;   // `loading` and `last_ref` stay: a copy in flight and a window that read it are waited for
    sl.ready = false;
    ++dropped;
}

void ForesightSwap::unhold(int64_t layer, int32_t expert) {
    if (layer < 0 || layer >= n_layers || expert < 0 || expert >= n_expert) return;
    std::lock_guard<std::mutex> smu_lk(smu_);
    int16_t& w = where[(size_t) (layer * n_expert + expert)];
    if (w == kHeld) w = -1;
}

void ForesightSwap::note_miss(ExpertSource* src, int64_t layer, int32_t expert) {
    std::lock_guard<std::mutex> smu_lk(smu_);
    request_locked(src, layer, expert, false);
}

void ForesightSwap::predict(ExpertSource* src, int64_t layer, int32_t expert) {
    if (layer < 0 || layer >= n_layers || expert < 0 || expert >= n_expert) return;
    std::lock_guard<std::mutex> smu_lk(smu_);
    request_locked(src, layer, expert, true);
}

void ForesightSwap::request_locked(ExpertSource* src, int64_t layer, int32_t expert, bool predicted_copy) {
    if (failed.load(std::memory_order_relaxed)) return;
    const size_t key = (size_t) (layer * n_expert + expert);
    if (where[key] != -1) return;                       // already on its way, or held by an exchange (#2134)
    const uint64_t now = completed.load(std::memory_order_acquire);
    if (admit > 1 && !predicted_copy) {
        if (now > miss_at[key] + 4) miss_cnt[key] = 0;
        miss_at[key] = now;
        if (miss_cnt[key] < 255) ++miss_cnt[key];
        if (miss_cnt[key] < admit) return;
    }
    const int c = layer_card[(size_t) layer];
    if (card_round[(size_t) c] != now) { card_round[(size_t) c] = now; card_used[(size_t) c] = 0; }
    if (card_used[(size_t) c] >= budget) { ++over_budget; return; }
    if (src == nullptr || !src->pinned(layer, expert)) return;   // async copies need the pinned arena
    const uint8_t* b = src->blob(layer, expert);
    if (b == nullptr) return;
    int best = -1;
    uint64_t best_ref = ~0ull;
    for (int s = 0; s < slots; ++s) {   // an empty slot, else the one used longest ago that no window can still read
        Slot& sl = slot[(size_t) (layer * slots + s)];
        if (sl.loading) {   // copied in but never asked for since: landed long ago -> an ordinary candidate
            if (sl.last_ref + (uint64_t) depth > now || !sl.issued.load(std::memory_order_acquire)) continue;
            const cudaError_t q = cudaEventQuery((cudaEvent_t) sl.ev);
            if (q != cudaSuccess) { if (q != cudaErrorNotReady) cudaGetLastError(); continue; }
            sl.loading = false;
            sl.ready = true;
        }
        if (sl.expert == -1) { best = s; break; }      // never used (a dropped slot, kDropped, waits like a used one)
        if (sl.last_ref + (uint64_t) depth > now) continue;
        if (sl.last_ref < best_ref) { best_ref = sl.last_ref; best = s; }
    }
    if (best < 0) { ++busy; return; }
    Slot& sl = slot[(size_t) (layer * slots + best)];
    if (sl.expert >= 0) where[(size_t) (layer * n_expert + sl.expert)] = -1;
    sl.expert = expert;
    sl.ready = false;
    sl.loading = true;
    sl.issued.store(false, std::memory_order_relaxed);
    sl.src = b;
    sl.last_ref = now;
    where[key] = (int16_t) best;
    ++card_used[(size_t) c];
    ++copies;
    if (predicted_copy) ++predicted;
    {
        std::lock_guard<std::mutex> lk(mu_);
        queue_.push_back(layer * slots + best);
    }
    cv_.notify_one();
}

std::string ForesightSwap::report() const {
    std::lock_guard<std::mutex> smu_lk(const_cast<std::mutex&>(smu_));
    char buf[320];
    std::snprintf(buf, sizeof buf, "foresight swap: %llu experts served from the swap space, %llu copies (%llu from the "
                                   "router look-ahead), %llu not landed yet, %llu no free slot, %llu over budget%s",
                  (unsigned long long) hits, (unsigned long long) copies, (unsigned long long) predicted,
                  (unsigned long long) pending, (unsigned long long) busy, (unsigned long long) over_budget, verify ? "" : "");
    std::string r = buf;
    if (dropped > 0) r += ", " + std::to_string(dropped) + " dropped by exchanges";
    if (verify) r += ", verified " + std::to_string(verify_ok) + " ok / " + std::to_string(verify_bad) + " BAD";
    return r;
}

ForesightSwap* foresight_swap_from_env(int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
                                       const std::vector<int>& devices) {
    const char* v = std::getenv("SLENDER_FS_SLOTS");
    const int slots = v ? std::atoi(v) : 0;
    if (slots <= 0) return nullptr;
    if (const char* dp = std::getenv("SLENDER_VERIFY_DEVICE_PLAN"); dp && std::atoi(dp) != 0) {
        std::fprintf(stderr, "slenderengine serve: foresight swap: off beside SLENDER_VERIFY_DEVICE_PLAN (the device would plan "
                             "resident layers without the host)\n");
        return nullptr;
    }
    auto* f = new ForesightSwap();
    auto env_int = [](const char* name, int def, int lo) { const char* e = std::getenv(name); const int x = e ? std::atoi(e) : def; return x < lo ? lo : x; };
    f->budget = env_int("SLENDER_FS_BUDGET", 32, 1);
    f->admit = env_int("SLENDER_FS_ADMIT", 1, 1);
    f->depth = env_int("SLENDER_FS_DEPTH", 4, 2);
    f->verify = env_int("SLENDER_FS_VERIFY", 0, 0) != 0;
    std::string err;
    if (!f->init(std::min(slots, 64), layers, experts, card_of_layer, devices, err)) {
        std::fprintf(stderr, "slenderengine serve: foresight swap: %s - swap space off\n", err.c_str());
        delete f;
        return nullptr;
    }
    std::fprintf(stderr, "slenderengine serve: foresight swap: %d slots per layer on %zu card(s), up to %d copies per card and "
                         "window, admit after %d miss(es), reuse after %d windows\n",
                 f->slots, devices.size(), f->budget, f->admit, f->depth);
    return f;
}

}  // namespace slender::core
