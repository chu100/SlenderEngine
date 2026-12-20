#include "slender/core/conversation_memory.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "slender/platform/commit.hpp"
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

namespace slender::core {

namespace fs = std::filesystem;

namespace {

std::atomic<uint64_t> g_memory_limit_bytes{0};
// -1 = unset (read SLENDER_GDN_SPARSE_CKPT, default ON), 0 = explicitly disabled, 1 = explicitly enabled.
std::atomic<int> g_sparse_gdn_ckpt_override{-1};

bool parse_env_bool_default_true(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return true;
    std::string s(v);
    for (char& ch : s) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    if (s == "0" || s == "false" || s == "off" || s == "no") return false;
    return true;
}

// "<key> <n> kB", exactly once, nothing else on the line; the value in bytes.  Anything else is unknown.
std::optional<uint64_t> meminfo_kb_bytes(std::istream& meminfo, const char* wanted) {
    std::optional<uint64_t> result;
    std::string line;
    while (std::getline(meminfo, line)) {
        std::istringstream fields(line);
        std::string key, value, unit, extra;
        if (!(fields >> key) || key != wanted) continue;
        if (result || !(fields >> value >> unit) || unit != "kB" || (fields >> extra)) return {};
        uint64_t kb = 0;
        const auto parsed = std::from_chars(value.data(), value.data() + value.size(), kb);
        if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
            kb > std::numeric_limits<uint64_t>::max() / 1024) return {};
        result = kb * 1024;
    }
    if (meminfo.bad() || (meminfo.fail() && !meminfo.eof())) return {};
    return result;
}

// One cgroup control file: absent (no such file), a number, "max", or unusable (unreadable, empty, not a number).
struct Value {
    enum Kind { absent, bad, max, number } kind = absent;
    uint64_t n = 0;
};

Value read_value(const fs::path& path) {
    std::error_code ec;
    const bool there = fs::exists(path, ec);
    if (ec) return {Value::bad, 0};
    if (!there) return {};
    std::ifstream file(path);
    if (!file) return {Value::bad, 0};
    char buf[64];
    file.read(buf, sizeof buf);
    if (file.bad()) return {Value::bad, 0};
    size_t len = (size_t) file.gcount();
    if (len == sizeof buf) return {Value::bad, 0};
    while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r' || buf[len - 1] == ' ' || buf[len - 1] == '\t')) --len;
    if (len == 0) return {Value::bad, 0};
    if (len == 3 && std::string(buf, 3) == "max") return {Value::max, 0};
    Value v{Value::number, 0};
    const auto parsed = std::from_chars(buf, buf + len, v.n);
    if (parsed.ec != std::errc{} || parsed.ptr != buf + len) return {Value::bad, 0};
    return v;
}

// The one reclaimable kind that is credited: clean inactive file cache, from the same group's memory.stat
// (v2 inactive_file, v1 total_inactive_file), less its dirty and writeback pages when those are listed, and never
// more than the group's charged usage.  active_file (it holds mlocked pages) and shmem (pinned complements, the KV
// pool) are not credited.  A memory.stat that is missing or unparsable gives no credit - not an unknown sample.
uint64_t reclaimable_cache(const fs::path& dir, uint64_t current, bool v1) {
    std::ifstream stat(dir / "memory.stat");
    if (!stat) return 0;
    const char* inactive_key = v1 ? "total_inactive_file" : "inactive_file";
    const char* dirty_key = v1 ? "total_dirty" : "file_dirty";
    const char* writeback_key = v1 ? "total_writeback" : "file_writeback";
    std::optional<uint64_t> inactive;
    uint64_t dirty = 0, writeback = 0;
    std::string line;
    while (std::getline(stat, line)) {
        std::istringstream fields(line);
        std::string key, value, extra;
        if (!(fields >> key >> value) || (fields >> extra)) continue;
        uint64_t* target = key == dirty_key ? &dirty : key == writeback_key ? &writeback : nullptr;
        uint64_t n = 0;
        const auto parsed = std::from_chars(value.data(), value.data() + value.size(), n);
        const bool ok = parsed.ec == std::errc{} && parsed.ptr == value.data() + value.size();
        if (key == inactive_key) { if (!ok || inactive) return 0; inactive = n; }
        else if (target != nullptr) { if (!ok) return 0; *target = n; }
    }
    if (!inactive) return 0;
    uint64_t credit = std::min(*inactive, current);
    credit = dirty >= credit ? 0 : credit - dirty;
    credit = writeback >= credit ? 0 : credit - writeback;
    return credit;
}

// What the cgroup files say: every finite limit with the usage charged against it (and the cache credit of that
// group), and the usage and credit of the topmost visible group (the root of this namespace - what a container's own
// limit is measured over).
struct CgroupScan {
    struct Limit { uint64_t limit, current, credit; };
    std::vector<Limit> limits;
    std::optional<uint64_t> root_current;
    uint64_t root_credit = 0;
    bool any_files = false;
};

// `dirs` runs from the top visible group down to the process's own.  False when a file that is there cannot be used.
bool scan_levels(const std::vector<fs::path>& dirs, const char* const* limit_names, size_t n_limits,
                 const char* current_name, bool v1, CgroupScan& out) {
    for (size_t i = 0; i < dirs.size(); ++i) {
        const Value current = read_value(dirs[i] / current_name);
        std::vector<Value> limits;
        for (size_t k = 0; k < n_limits; ++k) limits.push_back(read_value(dirs[i] / limit_names[k]));
        bool unusable = current.kind == Value::bad || current.kind == Value::max;
        bool finite_limit = false;
        for (const Value& v : limits) {
            unusable = unusable || v.kind == Value::bad;
            finite_limit = finite_limit || v.kind == Value::number;
        }
        if (unusable) return false;
        if (current.kind == Value::absent) {
            if (finite_limit) return false;   // a limit with no usage beside it: the room cannot be told
            continue;                          // no memory controller at this level (e.g. the host's root group)
        }
        out.any_files = true;
        const uint64_t credit = reclaimable_cache(dirs[i], current.n, v1);
        if (i == 0) { out.root_current = current.n; out.root_credit = credit; }
        for (const Value& v : limits) {
            if (v.kind != Value::number) continue;
            if (v1 && v.n >= (1ull << 62)) continue;   // v1's "unlimited" is a number near 2^63
            out.limits.push_back({v.n, current.n, credit});
        }
    }
    return true;
}

// "/a/b/c" -> root, root/a, root/a/b, root/a/b/c, cut at the first one that is not a directory here: a container
// without its own cgroup namespace sees its group's host path in /proc/self/cgroup, but only its own subtree under
// the mount, so the deepest one that exists (at worst the mount itself) is the nearest group we can read.
bool group_dirs(const fs::path& root, const std::string& group, std::vector<fs::path>& dirs) {
    dirs.clear();
    std::vector<std::string> names;
    std::istringstream parts(group);
    for (std::string part; std::getline(parts, part, '/');) {
        if (part.empty()) continue;
        if (part == "." || part == "..") return false;   // never walk out of the mount, nor trust a path that tries
        names.push_back(part);
    }
    std::error_code ec;
    if (!fs::is_directory(root, ec)) return true;   // nothing mounted: no cgroup terms
    dirs.push_back(root);
    fs::path at = root;
    for (const std::string& part : names) {
        at /= part;
        if (!fs::is_directory(at, ec)) break;
        dirs.push_back(at);
    }
    return true;
}

bool scan_cgroups(const MemoryProbePaths& paths, CgroupScan& out) {
    std::optional<std::string> v2_group, v1_group;
    std::ifstream groups(paths.self_cgroup);
    if (!groups) {
        v2_group = "/";   // no /proc/self/cgroup: the mount's own top group is still readable
    } else {
        std::string line;
        while (std::getline(groups, line)) {
            const size_t c1 = line.find(':'), c2 = c1 == std::string::npos ? c1 : line.find(':', c1 + 1);
            if (c2 == std::string::npos) continue;
            const std::string controllers = line.substr(c1 + 1, c2 - c1 - 1), group = line.substr(c2 + 1);
            if (line.compare(0, c1, "0") == 0 && controllers.empty()) { v2_group = group; continue; }
            std::istringstream names(controllers);
            for (std::string name; std::getline(names, name, ',');)
                if (name == "memory") v1_group = group;
        }
    }
    std::vector<fs::path> dirs;
    if (v2_group) {
        if (!group_dirs(paths.cgroup_root, *v2_group, dirs)) return false;
        static const char* const names[] = {"memory.max", "memory.high"};
        if (!scan_levels(dirs, names, 2, "memory.current", false, out)) return false;
    }
    if (!out.any_files && v1_group) {   // cgroup v1: the memory controller's own tree
        if (!group_dirs(fs::path(paths.cgroup_root) / "memory", *v1_group, dirs)) return false;
        static const char* const names[] = {"memory.limit_in_bytes"};
        if (!scan_levels(dirs, names, 1, "memory.usage_in_bytes", true, out)) return false;
    }
    return true;
}

std::optional<HostMemoryReading> combine(std::optional<uint64_t> available, std::optional<uint64_t> total,
                                         const CgroupScan& cg, uint64_t explicit_limit) {
    if (!available) return {};
    HostMemoryReading r;
    r.mem_available = *available;
    r.available = *available;
    r.source = MemorySource::meminfo;
    r.limit = total.value_or(0);
    r.current = total && *total >= *available ? *total - *available : 0;
    for (const CgroupScan::Limit& l : cg.limits) {
        const uint64_t used = l.current - l.credit;   // credit <= current
        const uint64_t room = l.limit > used ? l.limit - used : 0;
        if (room < r.available) {
            r.available = room;
            r.source = MemorySource::cgroup;
            r.limit = l.limit;
            r.current = l.current;
            r.credit = l.credit;
        }
    }
    if (explicit_limit != 0) {
        uint64_t used = 0, credit = 0;
        if (cg.root_current) { used = *cg.root_current; credit = cg.root_credit; }
        else if (total && *total >= *available) used = *total - *available;
        else return {};
        const uint64_t net = used - credit;
        const uint64_t room = explicit_limit > net ? explicit_limit - net : 0;
        if (room <= r.available) {   // a tie goes to the operator's number: it is the one that names the real cap
            r.available = room;
            r.source = MemorySource::flag;
            r.limit = explicit_limit;
            r.current = used;
            r.credit = credit;
        }
    }
    return r;
}

} // namespace

const char* memory_source_name(MemorySource source) {
    switch (source) {
    case MemorySource::flag: return "flag";
    case MemorySource::cgroup: return "cgroup";
    default: return "meminfo";
    }
}

std::optional<uint64_t> conversation_mem_available(std::istream& meminfo) {
    return meminfo_kb_bytes(meminfo, "MemAvailable:");
}

void set_memory_limit_bytes(uint64_t bytes) { g_memory_limit_bytes.store(bytes, std::memory_order_relaxed); }
uint64_t memory_limit_bytes() { return g_memory_limit_bytes.load(std::memory_order_relaxed); }

std::optional<HostMemoryReading> sample_host_memory(const MemoryProbePaths& paths, uint64_t explicit_limit) {
    std::ifstream avail_file(paths.meminfo);
    if (!avail_file) return {};
    const std::optional<uint64_t> available = conversation_mem_available(avail_file);
    if (!available) return {};
    std::ifstream total_file(paths.meminfo);
    std::optional<uint64_t> total;
    if (total_file) total = meminfo_kb_bytes(total_file, "MemTotal:");
    CgroupScan cg;
    if (!scan_cgroups(paths, cg)) {
        // Without an operator cap the cgroup files are only an extra: the guard falls back to MemAvailable alone (what
        // 0.1.41 used), once-warned.  With a cap the usage cannot be told, so the sample stays unknown.
        if (explicit_limit != 0) return {};
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true))
            std::fprintf(stderr, "[server] memory guard: the cgroup memory files could not be read or parsed, using "
                                 "MemAvailable; set --memory-limit-mib to the container's limit\n");
        cg = CgroupScan{};
    }
    return combine(available, total, cg, explicit_limit);
}

std::optional<HostMemoryReading> sample_host_memory() {
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof status;
    // #1607: the commit limit (RAM + page file) refuses an allocation while physical RAM is still free
    if (!GlobalMemoryStatusEx(&status)) return {};
    // #5742: the commit with the room the page files may still grow by (a page file set to 8 GB initial and 32 GB
    // maximum read as 8 GB turned the automatic conversation cache off on a 40 GB machine)
    const uint64_t commit = slender::platform::commit_available((uint64_t) status.ullAvailPageFile,
                                                               slender::platform::commit_growth((uint64_t) status.ullTotalPhys));
    return combine((std::min)(static_cast<uint64_t>(status.ullAvailPhys), commit), status.ullTotalPhys, CgroupScan{}, memory_limit_bytes());
#elif defined(__linux__)
    return sample_host_memory(MemoryProbePaths{}, memory_limit_bytes());
#elif defined(__APPLE__)
    // The rule of metal/src/engine/arena_budget.h's arena_avail(): free + purgeable pages, plus the inactive and speculative
    // ones only up to the file-backed page count (other programs' inactive anonymous memory is what compresses or swaps).
    vm_statistics64_data_t vs{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vs, &count) != KERN_SUCCESS) return {};
    uint64_t total = 0;
    size_t len = sizeof total;
    if (sysctlbyname("hw.memsize", &total, &len, nullptr, 0) != 0 || total == 0) return {};
    const uint64_t pg = (uint64_t) vm_page_size;
    const uint64_t available = ((uint64_t) vs.free_count + vs.purgeable_count) * pg +
                               std::min<uint64_t>(((uint64_t) vs.inactive_count + vs.speculative_count) * pg,
                                                  (uint64_t) vs.external_page_count * pg);
    return combine(available, total, CgroupScan{}, memory_limit_bytes());
#else
    return {};
#endif
}

std::optional<uint64_t> available_host_bytes() {
    const auto reading = sample_host_memory();
    if (!reading) return {};
    return reading->available;
}

bool gdn_sparse_ckpt_enabled() {
    const int ov = g_sparse_gdn_ckpt_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return parse_env_bool_default_true("SLENDER_GDN_SPARSE_CKPT");
}

void set_gdn_sparse_ckpt_enabled(bool enabled) {
    g_sparse_gdn_ckpt_override.store(enabled ? 1 : 0, std::memory_order_relaxed);
}

SparseGdnCheckpointPolicy default_sparse_gdn_checkpoint_policy() {
    SparseGdnCheckpointPolicy p;
    p.enabled = gdn_sparse_ckpt_enabled();
    if (const char* stride_env = std::getenv("SLENDER_GDN_CKPT_STRIDE"); stride_env != nullptr && stride_env[0] != '\0') {
        const long long s = std::atoll(stride_env);
        if (s >= 64) p.checkpoint_stride = static_cast<int64_t>(s);
    }
    return p;
}

bool sparse_gdn_should_checkpoint(int64_t token_pos, int64_t last_ckpt_pos, bool is_prefix_boundary,
                                  const SparseGdnCheckpointPolicy& policy) {
    if (token_pos <= 0) return false;
    if (!policy.enabled) return true;
    if (is_prefix_boundary) return true;
    const int64_t stride = policy.checkpoint_stride > 0 ? policy.checkpoint_stride : 4096;
    if (token_pos < policy.min_prefix_tokens) return false;
    if (last_ckpt_pos <= 0) return token_pos >= stride;
    return (token_pos - last_ckpt_pos) >= stride;
}

bool sparse_gdn_should_checkpoint(int64_t token_pos, int64_t last_ckpt_pos, bool is_prefix_boundary) {
    return sparse_gdn_should_checkpoint(token_pos, last_ckpt_pos, is_prefix_boundary,
                                          default_sparse_gdn_checkpoint_policy());
}

std::vector<size_t> select_sparse_gdn_checkpoints(const SparseCheckpointMeta* metas, size_t n,
                                                  const SparseGdnCheckpointPolicy& policy) {
    std::vector<size_t> kept;
    if (metas == nullptr || n == 0) return kept;
    if (!policy.enabled) {
        kept.reserve(n);
        for (size_t i = 0; i < n; ++i) kept.push_back(i);
        return kept;
    }

    // Sort indices by ascending token length (preserving original order on ties).
    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return metas[a].tokens < metas[b].tokens; });

    const int64_t stride = policy.checkpoint_stride > 0 ? policy.checkpoint_stride : 4096;
    std::vector<uint8_t> keep(n, 0);

    // 1. Identify root anchor (shortest non-fallback checkpoint) and always keep pinned & explicit boundaries.
    size_t root_idx = SIZE_MAX;
    for (size_t idx : order) {
        if (!metas[idx].is_fallback_tip && metas[idx].tokens > 0) {
            root_idx = idx;
            break;
        }
    }
    int64_t last_kept_tokens = -1;
    size_t best_fallback = SIZE_MAX;

    for (size_t idx : order) {
        const auto& m = metas[idx];
        if (m.pinned) {
            keep[idx] = 1;
            if (m.tokens > last_kept_tokens) last_kept_tokens = m.tokens;
            continue;
        }
        if (m.is_fallback_tip) {
            // Keep track of the deepest fallback tip; only retain one at the end if no exact boundary matches it.
            if (best_fallback == SIZE_MAX || m.tokens >= metas[best_fallback].tokens) {
                best_fallback = idx;
            }
            continue;
        }
        if (idx == root_idx || m.sparse_boundary) {
            keep[idx] = 1;
            if (m.tokens > last_kept_tokens) last_kept_tokens = m.tokens;
            continue;
        }
        if (m.tokens >= policy.min_prefix_tokens &&
            (last_kept_tokens < 0 || (m.tokens - last_kept_tokens) >= stride)) {
            keep[idx] = 1;
            last_kept_tokens = m.tokens;
        }
    }

    if (policy.keep_fallback_tip && best_fallback != SIZE_MAX) {
        bool covered = false;
        for (size_t i = 0; i < n; ++i) {
            if (keep[i] && metas[i].tokens == metas[best_fallback].tokens) {
                covered = true;
                break;
            }
        }
        if (!covered) keep[best_fallback] = 1;
    }

    // Enforce max_sparse_checkpoints cap on non-pinned entries: drop _FALLBACK_TIP first, then oldest stride items.
    if (policy.max_sparse_checkpoints > 0) {
        auto non_pinned_count = [&] {
            size_t c = 0;
            for (size_t i = 0; i < n; ++i)
                if (keep[i] && !metas[i].pinned) ++c;
            return c;
        };
        while (non_pinned_count() > policy.max_sparse_checkpoints) {
            size_t victim = SIZE_MAX;
            // Tier 0: _FALLBACK_TIP first.
            for (size_t idx : order) {
                if (!keep[idx] || metas[idx].pinned || !metas[idx].is_fallback_tip) continue;
                victim = idx;
                break;
            }
            // Tier 1: non-root, non-boundary periodic checkpoints (oldest `used` first).
            if (victim == SIZE_MAX) {
                for (size_t idx : order) {
                    if (!keep[idx] || metas[idx].pinned || idx == root_idx || metas[idx].sparse_boundary) continue;
                    if (victim == SIZE_MAX || metas[idx].used < metas[victim].used) victim = idx;
                }
            }
            // Tier 2: non-root boundary checkpoints (oldest `used` first).
            if (victim == SIZE_MAX) {
                for (size_t idx : order) {
                    if (!keep[idx] || metas[idx].pinned || idx == root_idx) continue;
                    if (victim == SIZE_MAX || metas[idx].used < metas[victim].used) victim = idx;
                }
            }
            if (victim == SIZE_MAX) break;
            keep[victim] = 0;
        }
    }

    kept.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (keep[i]) kept.push_back(i);
    }
    return kept;
}

size_t select_eviction_victim_tiered(const EvictionCandidate* items, size_t n) {
    if (items == nullptr || n == 0) return SIZE_MAX;
    size_t best_idx = SIZE_MAX;
    int best_tier = 3;
    uint64_t best_stamp = 0;
    for (size_t i = 0; i < n; ++i) {
        const auto& c = items[i];
        if (c.pinned || c.guarded) continue;
        // Tier 0: _FALLBACK_TIP (evicted first)
        // Tier 1: ordinary unpinned entries
        // Tier 2: reused/shared prefix checkpoints (protected over fallback tips & cold entries)
        const int tier = c.is_fallback_tip ? 0 : (c.reused_prefix ? 2 : 1);
        if (best_idx == SIZE_MAX || tier < best_tier || (tier == best_tier && c.lru_stamp < best_stamp)) {
            best_idx = i;
            best_tier = tier;
            best_stamp = c.lru_stamp;
        }
    }
    return best_idx;
}

} // namespace slender::core
