// src/core/coproc_client.cpp - Primary-engine client for heterogeneous cold-expert GPU co-processor.
#include "slender/core/coproc_client.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>

#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace slender::core {

CoprocClient::~CoprocClient() { close(); }

#if defined(_WIN32)

bool CoprocClient::open(const std::string&, const std::vector<std::pair<int32_t, int32_t>>&, const ExpertCache&,
                        int64_t, int64_t, int64_t, int64_t, const std::string&, const std::string&, int,
                        std::string& err) {
    err = "coproc: POSIX shared-memory co-processor is currently supported on Linux/POSIX only";
    return false;
}

void CoprocClient::close() {}

bool CoprocClient::launch(int64_t, const float*, const int32_t*, int64_t, int64_t, const int32_t*, int64_t,
                          std::string& err) {
    err = "coproc: unsupported on Windows";
    return false;
}

bool CoprocClient::finish(float*, int64_t, std::string& err) {
    err = "coproc: unsupported on Windows";
    return false;
}

#else

namespace {

bool map_or_create_shm(const std::string& norm_name, CoprocShm*& out_shm, int& out_fd, bool& out_created,
                       int timeout_ms, std::string& err) {
    out_shm = nullptr;
    out_fd = -1;
    out_created = false;

    int fd = ::shm_open(norm_name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd >= 0) {
        out_created = true;
        if (::ftruncate(fd, (off_t) sizeof(CoprocShm)) != 0) {
            err = "coproc: ftruncate(" + norm_name + ") failed: " + std::strerror(errno);
            ::close(fd);
            ::shm_unlink(norm_name.c_str());
            return false;
        }
    } else if (errno == EEXIST) {
        fd = ::shm_open(norm_name.c_str(), O_RDWR, 0600);
        if (fd < 0) {
            err = "coproc: shm_open(" + norm_name + ") failed: " + std::strerror(errno);
            return false;
        }
        // Wait briefly in case the peer just created the object and is running ftruncate.
        const auto t0 = std::chrono::steady_clock::now();
        struct stat st{};
        while (::fstat(fd, &st) == 0 && (size_t) st.st_size < sizeof(CoprocShm)) {
            if (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() >
                std::min(timeout_ms, 5000)) {
                err = "coproc: existing shared memory " + norm_name + " has wrong size (" +
                      std::to_string((long long) st.st_size) + " < " + std::to_string((long long) sizeof(CoprocShm)) +
                      "); remove stale /dev/shm" + norm_name;
                ::close(fd);
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    } else {
        err = "coproc: shm_open(" + norm_name + ") failed: " + std::strerror(errno);
        return false;
    }

    void* p = ::mmap(nullptr, sizeof(CoprocShm), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) {
        err = "coproc: mmap(" + norm_name + ") failed: " + std::strerror(errno);
        ::close(fd);
        if (out_created) ::shm_unlink(norm_name.c_str());
        return false;
    }

    auto* shm = static_cast<CoprocShm*>(p);
    if (out_created) {
        std::memset(p, 0, sizeof(CoprocShm));
        for (int32_t i = 0; i < kCoprocMaxTable; ++i) shm->slot_of[i] = kNotResident;
        shm->magic = kCoprocMagic;
        shm->version = kCoprocVersion;
        shm->init_done.store(1u, std::memory_order_release);
    } else {
        const auto t0 = std::chrono::steady_clock::now();
        while (shm->init_done.load(std::memory_order_acquire) == 0u) {
            if (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() >
                std::min(timeout_ms, 5000)) {
                err = "coproc: timed out waiting for shared memory " + norm_name + " header init";
                ::munmap(p, sizeof(CoprocShm));
                ::close(fd);
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (shm->magic != kCoprocMagic || shm->version != kCoprocVersion) {
            err = "coproc: shared memory " + norm_name + " magic/version mismatch (stale /dev/shm file?)";
            ::munmap(p, sizeof(CoprocShm));
            ::close(fd);
            return false;
        }
    }

    out_shm = shm;
    out_fd = fd;
    return true;
}

}  // namespace

bool CoprocClient::open(const std::string& shm_name, const std::vector<std::pair<int32_t, int32_t>>& ranked,
                        const ExpertCache& primary, int64_t n_layers, int64_t n_expert, int64_t n_embd, int64_t n_ff,
                        const std::string& model_path, const std::string& pack_path, int timeout_ms,
                        std::string& err) {
    close();
    const std::string norm = coproc_normalize_shm_name(shm_name);
    if (norm.empty()) {
        err = "coproc: empty shared-memory name";
        return false;
    }
    const int64_t total_experts = n_layers * n_expert;
    if (n_layers <= 0 || n_expert <= 0 || total_experts > kCoprocMaxTable) {
        err = "coproc: model table size " + std::to_string(total_experts) + " exceeds protocol limit " +
              std::to_string(kCoprocMaxTable);
        return false;
    }
    if (n_embd <= 0 || n_embd > kCoprocMaxH) {
        err = "coproc: n_embd " + std::to_string(n_embd) + " exceeds protocol limit " + std::to_string(kCoprocMaxH);
        return false;
    }

    bool created = false;
    if (!map_or_create_shm(norm, shm_, shm_fd_, created, timeout_ms > 0 ? timeout_ms : 120000, err)) {
        return false;
    }
    shm_name_ = norm;
    owns_unlink_ = true;

    // Reset per-session fields if attaching to an already-created waiting worker SHM.
    if (shm_->primary_ready.load(std::memory_order_acquire) != 0u) {
        err = "coproc: shared memory " + norm + " already has an active primary (remove stale /dev/shm" + norm + ")";
        owns_unlink_ = false;
        close();
        return false;
    }

    shm_->n_layers = (int32_t) n_layers;
    shm_->n_expert = (int32_t) n_expert;
    shm_->n_embd = (int32_t) n_embd;
    shm_->n_ff = (int32_t) n_ff;
    shm_->max_t = kCoprocMaxT;
    shm_->primary_slots = (int32_t) primary.resident();
    std::memset(shm_->model_path, 0, sizeof(shm_->model_path));
    std::memset(shm_->pack_path, 0, sizeof(shm_->pack_path));
    if (!model_path.empty()) std::snprintf(shm_->model_path, sizeof(shm_->model_path), "%s", model_path.c_str());
    if (!pack_path.empty()) std::snprintf(shm_->pack_path, sizeof(shm_->pack_path), "%s", pack_path.c_str());

    // Publish exact primary residency bitmap (strict disjoint complement on co-processor).
    std::memset(shm_->primary_has, 0, (size_t) total_experts);
    int32_t p_count = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        for (int64_t e = 0; e < n_expert; ++e) {
            if (primary.valid() && primary.slot_of(l, e) >= 0) {
                shm_->primary_has[(size_t) (l * n_expert + e)] = 1u;
                ++p_count;
            }
        }
    }
    shm_->primary_slots = p_count;

    // Publish priority ranking: ranked profile pairs first, then all remaining (l, e) pairs
    // striped across layers (expert-major) so the sidecar fills its entire free VRAM cleanly.
    std::vector<uint8_t> seen((size_t) total_experts, 0);
    int32_t nr = 0;
    for (const auto& pr : ranked) {
        if (pr.first < 0 || pr.first >= n_layers || pr.second < 0 || pr.second >= n_expert) continue;
        const size_t idx = (size_t) pr.first * (size_t) n_expert + (size_t) pr.second;
        if (seen[idx]) continue;
        seen[idx] = 1;
        shm_->ranked_layer[nr] = pr.first;
        shm_->ranked_expert[nr] = pr.second;
        ++nr;
    }
    for (int64_t e = 0; e < n_expert; ++e) {
        for (int64_t l = 0; l < n_layers; ++l) {
            const size_t idx = (size_t) l * (size_t) n_expert + (size_t) e;
            if (!seen[idx]) {
                seen[idx] = 1;
                shm_->ranked_layer[nr] = (int32_t) l;
                shm_->ranked_expert[nr] = (int32_t) e;
                ++nr;
            }
        }
    }
    shm_->n_ranked = nr;
    shm_->req_seq.store(0u, std::memory_order_relaxed);
    shm_->done_seq.store(0u, std::memory_order_relaxed);
    shm_->req_status.store(0, std::memory_order_relaxed);
    shm_->shutdown.store(0u, std::memory_order_relaxed);
    shm_->coproc_exited.store(0u, std::memory_order_relaxed);

    shm_->primary_ready.store(1u, std::memory_order_release);

    // Wait for HIP co-processor worker to load cold experts into VRAM and set coproc_ready.
    const int wait_ms = timeout_ms > 0 ? timeout_ms : 180000;
    const auto t0 = std::chrono::steady_clock::now();
    uint32_t st = 0;
    while ((st = shm_->coproc_ready.load(std::memory_order_acquire)) == 0u) {
        if (shm_->coproc_exited.load(std::memory_order_acquire) != 0u) {
            err = std::string("coproc: worker exited during startup") +
                  (shm_->coproc_err[0] != '\0' ? (std::string(": ") + shm_->coproc_err) : "");
            close();
            return false;
        }
        const auto elapsed =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        if (elapsed > wait_ms) {
            err = "coproc: timed out after " + std::to_string(wait_ms / 1000) +
                  " s waiting for sidecar worker on shm " + norm + " (start slenderengine-coproc-hip --shm " +
                  shm_name + " ...)";
            close();
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if (st != 1u) {
        err = std::string("coproc: worker failed to initialize") +
              (shm_->coproc_err[0] != '\0' ? (std::string(": ") + shm_->coproc_err) : "");
        close();
        return false;
    }

    n_layers_ = n_layers;
    n_expert_ = n_expert;
    n_embd_ = n_embd;
    n_ff_ = n_ff;
    coproc_slots_ = shm_->coproc_slots;
    coproc_gib_ = shm_->coproc_gib;
    device_name_ = shm_->coproc_name[0] != '\0' ? std::string(shm_->coproc_name) : std::string("HIP Co-Processor");

    res_.assign((size_t) total_experts, kNotResident);
    int64_t verified_slots = 0;
    for (int64_t i = 0; i < total_experts; ++i) {
        const int32_t sl = shm_->slot_of[i];
        if (sl >= 0) {
            // Enforce strict disjointness defensively even if worker misbehaved.
            if (shm_->primary_has[i] != 0u) continue;
            res_[(size_t) i] = sl;
            ++verified_slots;
        }
    }
    coproc_slots_ = verified_slots;
    seq_ = 0;
    launched_jobs_ = 0;
    ready_ = true;
    return true;
}

void CoprocClient::close() {
    if (shm_ != nullptr) {
        shm_->shutdown.store(1u, std::memory_order_release);
        if (ready_) {
            const auto t0 = std::chrono::steady_clock::now();
            while (shm_->coproc_exited.load(std::memory_order_acquire) == 0u) {
                if (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
                        .count() > 2000) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        ::munmap(shm_, sizeof(CoprocShm));
        shm_ = nullptr;
    }
    if (shm_fd_ >= 0) {
        ::close(shm_fd_);
        shm_fd_ = -1;
    }
    if (owns_unlink_ && !shm_name_.empty()) {
        ::shm_unlink(shm_name_.c_str());
    }
    shm_name_.clear();
    owns_unlink_ = false;
    ready_ = false;
    res_.clear();
    launched_jobs_ = 0;
}

bool CoprocClient::launch(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k,
                          const int32_t* kind, int64_t h_dim, std::string& err) {
    launched_jobs_ = 0;
    if (!ready_) return true;
    const int64_t n = n_tok * k;
    if (n_tok > kCoprocMaxT || n > kCoprocMaxJobs || h_dim > kCoprocMaxH) {
        err = "coproc: window exceeds SHM protocol bounds";
        return false;
    }

    // Collect coproc-assigned entries (kind == kKindCoproc).
    int32_t nj = 0;
    int32_t seen_exp[kCoprocMaxJobs];
    int32_t n_distinct = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (kind[i] != kKindCoproc) continue;
        const int32_t e = ids[i];
        shm_->jobs[nj].tok = (int32_t) (i / k);
        shm_->jobs[nj].expert = e;
        shm_->jobs[nj].dst_entry = (int32_t) i;
        shm_->jobs[nj].pad = 0;
        dst_entry_[nj] = (int32_t) i;
        ++nj;
        bool found = false;
        for (int32_t d = 0; d < n_distinct; ++d) {
            if (seen_exp[d] == e) { found = true; break; }
        }
        if (!found) seen_exp[n_distinct++] = e;
    }
    if (nj == 0) return true;

    shm_->req_layer = (int32_t) layer;
    shm_->req_n_tok = (int32_t) n_tok;
    shm_->req_n_jobs = nj;
    shm_->req_h_dim = (int32_t) h_dim;
    std::memcpy(shm_->x, x, (size_t) (n_tok * h_dim) * sizeof(float));

    launched_jobs_ = nj;
    entries_ += nj;
    experts_ += n_distinct;
    ++layers_launched_;

    ++seq_;
    shm_->req_seq.store(seq_, std::memory_order_release);
    return true;
}

bool CoprocClient::finish(float* out, int64_t h_dim, std::string& err) {
    if (launched_jobs_ == 0) return true;
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t spins = 0;
    while (shm_->done_seq.load(std::memory_order_acquire) < seq_) {
        if (shm_->coproc_exited.load(std::memory_order_acquire) != 0u) {
            launched_jobs_ = 0;
            err = std::string("coproc: worker exited unexpectedly during decode") +
                  (shm_->coproc_err[0] != '\0' ? (std::string(": ") + shm_->coproc_err) : "");
            return false;
        }
        coproc_cpu_relax();
        if ((++spins & 0x3FFFFFu) == 0u) {
            // Check 30 s watchdog only very rarely (~every 20+ ms) so hot spin stays fast.
            if (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - t0).count() > 30) {
                launched_jobs_ = 0;
                err = "coproc: timed out waiting for worker response";
                return false;
            }
        }
    }
    const int32_t status = shm_->req_status.load(std::memory_order_acquire);
    if (status != 0) {
        launched_jobs_ = 0;
        err = std::string("coproc: worker kernel error") +
              (shm_->coproc_err[0] != '\0' ? (std::string(": ") + shm_->coproc_err) : "");
        return false;
    }

    const size_t row_bytes = (size_t) h_dim * sizeof(float);
    for (int32_t r = 0; r < launched_jobs_; ++r) {
        std::memcpy(out + (size_t) dst_entry_[r] * (size_t) h_dim, shm_->out + (size_t) r * (size_t) h_dim, row_bytes);
    }
    ms_wait += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    launched_jobs_ = 0;
    return true;
}

#endif

}  // namespace slender::core
