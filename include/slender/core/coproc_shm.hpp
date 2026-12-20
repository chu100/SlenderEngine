// include/slender/core/coproc_shm.hpp - Lock-free POSIX shared-memory doorbell protocol
// for a heterogeneous cold-expert GPU co-processor (e.g. NVIDIA CUDA primary + AMD HIP sidecar).
//
// Design:
//   - Primary GPU holds 100% of dense/GDN/QSA/KV/LM-head, runs 100% of prefill at full speed,
//     and caches the hottest experts in its VRAM.
//   - Sidecar GPU holds the next cold experts (strictly disjoint complement of primary) in its
//     own GDDR6 VRAM, eliminating DDR4 CPU misses without cross-vendor TP sync overhead.
//   - Per decode layer, primary sends ONLY T * H FP32 activations + small job list over lock-free
//     shared memory, sidecar executes native grouped MoE kernels on its VRAM slots, and returns
//     compact job output rows back into shared memory — overlapped concurrently with primary VRAM
//     hits and any remaining DDR4 CPU tail misses.
//
// Portability:
//   - Shared-memory helpers compile on POSIX (Linux/Unix); Windows MSVC builds get clean stubs.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace slender::core {

inline constexpr uint64_t kCoprocMagic = 0x534C4350524F4331ull;  // "SLCPROC1"
inline constexpr uint32_t kCoprocVersion = 1u;

// Generous static bounds covering Qwen4-35B (40x256, H=2048, K=8), Qwen3.5/3.6 (48x512, H=2048/2560),
// and wide verify windows (SLENDER_VERIFY_MAX_T up to 16, top-k up to 10 -> 160 entries).
inline constexpr int32_t kCoprocMaxTable = 65536;  // max n_layers * n_expert
inline constexpr int32_t kCoprocMaxT = 16;         // max tokens per verify window
inline constexpr int32_t kCoprocMaxJobs = 160;     // max routed entries per layer (16 * 10)
inline constexpr int32_t kCoprocMaxH = 4096;       // max hidden dim

inline void coproc_cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_pause();
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

/// Normalize a POSIX shared memory object name to start with a single '/'.
inline std::string coproc_normalize_shm_name(const std::string& raw) {
    if (raw.empty()) return {};
    std::string out;
    out.reserve(raw.size() + 1);
    out.push_back('/');
    size_t i = 0;
    while (i < raw.size() && raw[i] == '/') ++i;
    for (; i < raw.size(); ++i) {
        out.push_back(raw[i] == '/' ? '_' : raw[i]);
    }
    if (out.size() == 1) return {};
    return out;
}

struct CoprocJob {
    int32_t tok;        // 0 .. req_n_tok - 1
    int32_t expert;     // 0 .. n_expert - 1
    int32_t dst_entry;  // original routed entry index (0 .. n_tok * k - 1) on primary
    int32_t pad;
};
static_assert(sizeof(CoprocJob) == 16, "CoprocJob must be 16 bytes");

struct alignas(64) CoprocShm {
    // ---- Cache line 0: lifecycle & handshake ----
    uint64_t magic;
    uint32_t version;
    std::atomic<uint32_t> init_done;      // 1 once SHM creator finishes zeroing + header init
    std::atomic<uint32_t> primary_ready;  // 1 once primary publishes geometry + primary_has + ranked
    std::atomic<uint32_t> coproc_ready;   // 0=waiting, 1=ready, 2=failed
    std::atomic<uint32_t> shutdown;       // 1 when primary requests clean exit
    std::atomic<uint32_t> coproc_exited;  // 1 when coproc has finished cleanup and is exiting

    // ---- Model geometry & startup paths (written by primary before primary_ready=1) ----
    int32_t n_layers;
    int32_t n_expert;
    int32_t n_embd;
    int32_t n_ff;
    int32_t max_t;
    int32_t primary_slots;
    int32_t n_ranked;
    int32_t pad0;
    char model_path[512];
    char pack_path[512];

    // ---- Co-processor capabilities (written by coproc before coproc_ready=1) ----
    int32_t coproc_slots;
    int32_t coproc_device;
    double coproc_gib;
    char coproc_name[128];
    char coproc_err[256];

    // ---- Lock-free doorbell ring (separate cache lines to avoid false sharing) ----
    alignas(64) std::atomic<uint64_t> req_seq;
    alignas(64) std::atomic<uint64_t> done_seq;
    std::atomic<int32_t> req_status;  // 0=ok, non-zero=error

    // ---- Per-layer request payload (primary -> coproc; hot L2/L3 working set) ----
    alignas(64) int32_t req_layer;
    int32_t req_n_tok;
    int32_t req_n_jobs;
    int32_t req_h_dim;
    CoprocJob jobs[kCoprocMaxJobs];
    alignas(64) float x[kCoprocMaxT * kCoprocMaxH];

    // ---- Per-layer response payload (coproc -> primary; compact rows [0..req_n_jobs-1]) ----
    alignas(64) float out[kCoprocMaxJobs * kCoprocMaxH];

    // ---- Startup residency & priority tables (read-only after handshake) ----
    uint8_t primary_has[kCoprocMaxTable];    // 1 if primary holds (l, e), else 0
    int32_t ranked_layer[kCoprocMaxTable];   // priority order of (layer, expert)
    int32_t ranked_expert[kCoprocMaxTable];
    int32_t slot_of[kCoprocMaxTable];        // -1 = not on coproc, >= 0 = VRAM slot on coproc
};

static_assert(std::atomic<uint32_t>::is_always_lock_free, "uint32 atomic must be lock-free");
static_assert(std::atomic<uint64_t>::is_always_lock_free, "uint64 atomic must be lock-free");
static_assert(std::atomic<int32_t>::is_always_lock_free, "int32 atomic must be lock-free");

}  // namespace slender::core
