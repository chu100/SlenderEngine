#pragma once

#include <cstddef>
#include <cstdint>
#include <istream>
#include <optional>
#include <string>
#include <vector>

namespace slender::core {

// The RAM a runtime allocation (parking a conversation, saving or restoring a session file) may still take.
//
// available_host_bytes() is the smallest of
//   * MemAvailable (Windows: the available physical memory);
//   * the room under every memory limit of this process's cgroup and of each ancestor visible under
//     /sys/fs/cgroup (cgroup v2: memory.max and memory.high, each minus usage; cgroup v1:
//     memory.limit_in_bytes minus memory.usage_in_bytes);
//   * the operator's own cap, when one is set (--memory-limit-mib / SLENDER_MEMORY_LIMIT_MIB): that many MiB minus
//     what the container uses now - the top visible cgroup's memory.current, or MemTotal - MemAvailable when the
//     cgroup files cannot be read.  For a container whose real limit sits on a parent cgroup it cannot see.
//
// Usage is memory.current as the kernel reports it, less one reclaimable kind: the clean inactive file cache of the
// same group (memory.stat inactive_file, v1 total_inactive_file, less dirty and writeback pages, never more than
// memory.current), which the kernel gives back at memory.high or the limit before it kills anything.  Nothing else is
// credited: active_file holds mlocked pages, and shmem is the pinned complements and the KV pool.  A memory.stat that
// is missing or unparsable gives no credit (it does not make the sample unknown).
// Pinned, locked and shared memory stays charged in full: a hard-limit kill is worse than a skipped park.
//
// Unknown telemetry is deliberately distinct from a measured zero.  A limit file that exists but cannot be parsed
// makes the sample unknown (fail closed); a file that is absent (no such controller, not mounted) is ignored.
// Not a reservation: other writers can take the room after the sample.

enum class MemorySource { meminfo, cgroup, flag };

const char* memory_source_name(MemorySource source);

/// One sample.  `available` is the smallest term; `source`, `limit` and `current` describe the term that was the
/// smallest (meminfo: MemTotal and MemTotal - MemAvailable; cgroup: that group's limit and memory.current; flag: the
/// operator's cap and the usage it was measured against).  `mem_available` is MemAvailable by itself (0 if unknown).
struct HostMemoryReading {
    uint64_t available = 0;
    MemorySource source = MemorySource::meminfo;
    uint64_t limit = 0;
    uint64_t current = 0;        ///< memory.current (meminfo: MemTotal - MemAvailable), before the credit
    uint64_t credit = 0;         ///< the clean inactive file cache counted as reclaimable (0 for meminfo)
    uint64_t mem_available = 0;
};

/// The files the sampler reads; the defaults are the real ones (tests point them at a fixture directory).
struct MemoryProbePaths {
    std::string meminfo = "/proc/meminfo";
    std::string self_cgroup = "/proc/self/cgroup";
    std::string cgroup_root = "/sys/fs/cgroup";
};

/// The operator's cap in bytes for the container/cgroup this engine runs in (0 = none).  Set once at start.
void set_memory_limit_bytes(uint64_t bytes);
uint64_t memory_limit_bytes();

/// Linux: reads `paths`.  `explicit_limit` 0 = no operator cap.  nullopt when the RAM cannot be determined.
std::optional<HostMemoryReading> sample_host_memory(const MemoryProbePaths& paths, uint64_t explicit_limit);

/// The real files (Windows: GlobalMemoryStatusEx) and the cap set by set_memory_limit_bytes().
std::optional<HostMemoryReading> sample_host_memory();

std::optional<uint64_t> available_host_bytes();

/// #3493: the conversation cache budget (MiB) --serve uses when --conversation-cache-mib was not given, from the RAM that is available
/// once the model is loaded: 40% of what is left above the parking floor, at most 8192 (four 100K-token agent conversations were
/// parked in 8 GiB in the report), in steps of 256, and 0 (off) when less than 1024 would be left to give.  Unknown telemetry: 0.
inline int64_t auto_conversation_cache_mib(std::optional<uint64_t> available, int64_t min_free_mib) {
    if (!available) return 0;
    const int64_t usable = (int64_t) (*available >> 20) - min_free_mib;
    if (usable <= 0) return 0;
    int64_t mib = usable * 2 / 5;
    if (mib > 8192) mib = 8192;
    mib -= mib % 256;
    return mib >= 1024 ? mib : 0;
}

std::optional<uint64_t> conversation_mem_available(std::istream& meminfo);

inline bool conversation_memory_admit(std::optional<uint64_t> available,
                                      uint64_t allocation, uint64_t floor) {
    return available && *available >= floor && allocation <= *available - floor;
}

// =================================================================================================
// Queue 6 Item 6.14: Sparse GDN Prefix Checkpoints & `_FALLBACK_TIP` Tiered LRU Eviction Policy
// =================================================================================================

/// Sparse GDN prefix checkpoint policy for parked GDN + QSA conversations.
/// Retains checkpoints at sparse prefix intervals (system prompt / tool-schema boundary / every
/// `checkpoint_stride` tokens) rather than dense intermediate states. Configurable via
/// `SLENDER_GDN_SPARSE_CKPT` (default ON for parked conversations) and `SLENDER_GDN_CKPT_STRIDE`.
struct SparseGdnCheckpointPolicy {
    bool enabled = true;               ///< SLENDER_GDN_SPARSE_CKPT (default ON)
    int64_t checkpoint_stride = 4096;  ///< retain periodic checkpoints spaced >= stride tokens apart
    int64_t min_prefix_tokens = 256;   ///< minimum prefix length for non-boundary stride checkpoints
    size_t max_sparse_checkpoints = 8; ///< cap on retained non-pinned sparse checkpoints per conversation
    bool keep_fallback_tip = true;     ///< retain at most one `_FALLBACK_TIP` tail snapshot
};

/// Returns whether sparse GDN prefix checkpointing is enabled (reads `SLENDER_GDN_SPARSE_CKPT`, default ON).
bool gdn_sparse_ckpt_enabled();
/// Process-wide override for `gdn_sparse_ckpt_enabled()` (useful for CLI/tests).
void set_gdn_sparse_ckpt_enabled(bool enabled);
/// Builds the default sparse checkpoint policy from environment (`SLENDER_GDN_SPARSE_CKPT`, `SLENDER_GDN_CKPT_STRIDE`).
SparseGdnCheckpointPolicy default_sparse_gdn_checkpoint_policy();

/// Decides whether `token_pos` should retain a sparse GDN checkpoint given the previous checkpoint at `last_ckpt_pos`.
bool sparse_gdn_should_checkpoint(int64_t token_pos, int64_t last_ckpt_pos, bool is_prefix_boundary,
                                  const SparseGdnCheckpointPolicy& policy);
bool sparse_gdn_should_checkpoint(int64_t token_pos, int64_t last_ckpt_pos, bool is_prefix_boundary = false);

/// Lightweight metadata view for selecting which checkpoints in a chain to keep under sparse GDN retention.
struct SparseCheckpointMeta {
    int64_t tokens = 0;
    bool pinned = false;
    bool is_fallback_tip = false;
    bool sparse_boundary = false;
    uint64_t used = 0;
};

/// Returns the ascending indices of checkpoints to retain under `policy`.
/// Preserves pinned checkpoints, explicit `sparse_boundary` anchors, the root checkpoint, periodic stride
/// checkpoints, and at most one `_FALLBACK_TIP` tail snapshot.
std::vector<size_t> select_sparse_gdn_checkpoints(const SparseCheckpointMeta* metas, size_t n,
                                                  const SparseGdnCheckpointPolicy& policy);

/// Tiered LRU eviction candidate (`_FALLBACK_TIP` deprioritization):
///   Tier 0 (evict FIRST):  `is_fallback_tip` entries (auto-saved decode tips; not pinned, not guarded)
///   Tier 1 (evict SECOND): ordinary unpinned, unguarded entries
///   Tier 2 (evict THIRD):  reused/shared prefix entries (`reused_prefix == true`; not pinned, not guarded)
///   Protected (never evicted): `pinned` or `guarded` entries.
/// Within each tier, evicts the least-recently-used item (smallest `lru_stamp`, tie-broken by lowest index).
struct EvictionCandidate {
    uint64_t lru_stamp = 0;
    bool pinned = false;
    bool guarded = false;
    bool is_fallback_tip = false;
    bool reused_prefix = false;
};

/// Selects the next eviction victim index, or `SIZE_MAX` if no entry can be evicted.
size_t select_eviction_victim_tiered(const EvictionCandidate* items, size_t n);

struct ConversationCheckpoint;
struct SavedConversation;

/// Tag a checkpoint with sparse GDN prefix boundary vs `_FALLBACK_TIP` metadata (implemented in conversation_snapshot.cpp).
void conversation_snapshot_tag_sparse_gdn(ConversationCheckpoint& checkpoint,
                                          int64_t last_boundary_tokens,
                                          bool is_prefix_boundary,
                                          bool is_fallback_tip);

/// Prune dense intermediate checkpoints and tag `_FALLBACK_TIP` metadata on a parked SavedConversation
/// (implemented in conversation_snapshot.cpp). Returns the number of dense intermediate checkpoints removed.
size_t conversation_snapshot_prepare_sparse_parked(SavedConversation& image,
                                                   const SparseGdnCheckpointPolicy& policy);
size_t conversation_snapshot_prepare_sparse_parked(SavedConversation& image);

} // namespace slender::core
