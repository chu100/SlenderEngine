// include/slender/core/coproc_client.hpp - Primary-engine client for a heterogeneous
// cold-expert GPU co-processor connected over lock-free POSIX shared memory.
#pragma once

#include "slender/core/coproc_shm.hpp"
#include "slender/core/expert_cache.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace slender::core {

/// Kind tag used in expert_pool_dispatch_multi for co-processor-served routed entries.
inline constexpr int32_t kKindCoproc = 3;

class CoprocClient {
public:
    CoprocClient() = default;
    ~CoprocClient();
    CoprocClient(const CoprocClient&) = delete;
    CoprocClient& operator=(const CoprocClient&) = delete;

    /// Attaches to (or creates) POSIX shared memory `shm_name`, publishes primary residency and
    /// expert priority ranking, and waits for the co-processor worker to load its cold experts
    /// into VRAM and publish `slot_of[]`.
    bool open(const std::string& shm_name, const std::vector<std::pair<int32_t, int32_t>>& ranked,
              const ExpertCache& primary, int64_t n_layers, int64_t n_expert, int64_t n_embd, int64_t n_ff,
              const std::string& model_path, const std::string& pack_path, int timeout_ms, std::string& err);

    /// Signals clean shutdown to the worker, unmaps shared memory, and unlinks the SHM object.
    void close();

    bool valid() const noexcept { return shm_ != nullptr && ready_; }

    /// Fast L1-cached residency check: whether the co-processor holds `(layer, expert)` in VRAM.
    bool has(int64_t layer, int64_t expert) const noexcept {
        if (!ready_ || layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return false;
        return res_[(size_t) (layer * n_expert_ + expert)] >= 0;
    }

    /// Asynchronously dispatches all `kind[i] == kKindCoproc` entries of `layer` to the co-processor.
    /// Returns immediately after ringing the SHM doorbell so the primary GPU + CPU pool overlap.
    bool launch(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind,
                int64_t h_dim, std::string& err);

    /// Waits on the lock-free SHM doorbell and copies the co-processor's computed rows into `out`.
    bool finish(float* out, int64_t h_dim, std::string& err);

    int64_t resident() const noexcept { return coproc_slots_; }
    double gib() const noexcept { return coproc_gib_; }
    const std::string& device_name() const noexcept { return device_name_; }
    int64_t entries() const noexcept { return entries_; }
    int64_t experts() const noexcept { return experts_; }
    int64_t layers_launched() const noexcept { return layers_launched_; }
    double ms_wait = 0.0;

private:
    CoprocShm* shm_ = nullptr;
    int shm_fd_ = -1;
    std::string shm_name_;
    bool ready_ = false;
    bool owns_unlink_ = false;

    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    int64_t n_embd_ = 0;
    int64_t n_ff_ = 0;
    int64_t coproc_slots_ = 0;
    double coproc_gib_ = 0.0;
    std::string device_name_;

    std::vector<int32_t> res_;  // local read-only copy of slot_of[L * E]

    uint64_t seq_ = 0;
    int32_t launched_jobs_ = 0;
    int32_t dst_entry_[kCoprocMaxJobs] = {};

    int64_t entries_ = 0;
    int64_t experts_ = 0;
    int64_t layers_launched_ = 0;
};

}  // namespace slender::core
