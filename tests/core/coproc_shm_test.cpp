// tests/core/coproc_shm_test.cpp - Standalone unit test for the lock-free POSIX SHM
// cold-expert co-processor doorbell protocol (CoprocShm + CoprocClient).
#include "slender/core/coproc_client.hpp"
#include "slender/core/coproc_shm.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

// Stub minimal ExpertCache methods needed by CoprocClient::open without linking CUDA/HIP.
namespace slender::core {
void VmmRange::release() {}
ExpertCache::~ExpertCache() = default;
int32_t ExpertCache::slot_of(int64_t, int64_t) const { return kNotResident; }
}  // namespace slender::core

int main() {
#if defined(_WIN32)
    std::printf("coproc_shm_test: skipped on Windows\n");
    return 0;
#else
    using namespace slender::core;

    const std::string shm_name = "slender_coproc_unit_" + std::to_string((long long) ::getpid());
    const std::string norm = coproc_normalize_shm_name(shm_name);
    ::shm_unlink(norm.c_str());

    constexpr int64_t kL = 4;
    constexpr int64_t kE = 16;
    constexpr int64_t kH = 64;
    constexpr int64_t kFF = 32;

    // Mock worker thread: attaches to SHM, claims odd experts, answers 20 doorbell rounds.
    std::atomic<bool> worker_ok{true};
    std::thread worker([&]() {
        // Wait for primary to create SHM
        int fd = -1;
        for (int tries = 0; tries < 500 && fd < 0; ++tries) {
            fd = ::shm_open(norm.c_str(), O_RDWR, 0600);
            if (fd < 0) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (fd < 0) { worker_ok = false; return; }
        void* p = ::mmap(nullptr, sizeof(CoprocShm), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) { ::close(fd); worker_ok = false; return; }
        auto* shm = static_cast<CoprocShm*>(p);

        while (shm->init_done.load(std::memory_order_acquire) == 0u) coproc_cpu_relax();
        while (shm->primary_ready.load(std::memory_order_acquire) == 0u) coproc_cpu_relax();

        int32_t slot = 0;
        for (int64_t l = 0; l < kL; ++l) {
            for (int64_t e = 0; e < kE; ++e) {
                const size_t idx = (size_t) (l * kE + e);
                if (shm->primary_has[idx] == 0u && (e & 1) == 1) {
                    shm->slot_of[idx] = slot++;
                } else {
                    shm->slot_of[idx] = kNotResident;
                }
            }
        }
        shm->coproc_slots = slot;
        shm->coproc_gib = 0.25;
        std::snprintf(shm->coproc_name, sizeof(shm->coproc_name), "MockHIP-RX6600");
        shm->coproc_ready.store(1u, std::memory_order_release);

        uint64_t last = 0;
        while (shm->shutdown.load(std::memory_order_acquire) == 0u) {
            const uint64_t seq = shm->req_seq.load(std::memory_order_acquire);
            if (seq == last) {
                coproc_cpu_relax();
                continue;
            }
            const int32_t layer = shm->req_layer;
            const int32_t nj = shm->req_n_jobs;
            const int32_t hd = shm->req_h_dim;
            for (int32_t j = 0; j < nj; ++j) {
                const int32_t tok = shm->jobs[j].tok;
                const int32_t exp = shm->jobs[j].expert;
                const float scale = (float) (layer * 100 + exp);
                for (int32_t h = 0; h < hd; ++h) {
                    shm->out[(size_t) j * (size_t) hd + (size_t) h] =
                        shm->x[(size_t) tok * (size_t) hd + (size_t) h] * scale;
                }
            }
            shm->req_status.store(0, std::memory_order_relaxed);
            last = seq;
            shm->done_seq.store(seq, std::memory_order_release);
        }
        shm->coproc_exited.store(1u, std::memory_order_release);
        ::munmap(p, sizeof(CoprocShm));
        ::close(fd);
    });

    ExpertCache dummy_cache;
    std::vector<std::pair<int32_t, int32_t>> ranked;
    for (int32_t l = 0; l < kL; ++l)
        for (int32_t e = 0; e < kE; ++e) ranked.emplace_back(l, e);

    CoprocClient client;
    std::string err;
    if (!client.open(shm_name, ranked, dummy_cache, kL, kE, kH, kFF, "/tmp/m.gguf", "/tmp/p", 5000, err)) {
        std::fprintf(stderr, "FAIL: open: %s\n", err.c_str());
        worker.join();
        return 1;
    }

    if (client.resident() != kL * (kE / 2)) {
        std::fprintf(stderr, "FAIL: expected %lld resident, got %lld\n", (long long) (kL * (kE / 2)),
                     (long long) client.resident());
        client.close();
        worker.join();
        return 1;
    }

    // Run 20 rounds of T=4, K=4 dispatches and verify exact outputs.
    constexpr int64_t T = 4, K = 4;
    std::vector<float> x((size_t) (T * kH));
    std::vector<float> out((size_t) (T * K * kH), -999.0f);
    std::vector<int32_t> ids((size_t) (T * K));
    std::vector<int32_t> kind((size_t) (T * K));

    for (int round = 0; round < 20; ++round) {
        const int64_t layer = round % kL;
        for (size_t i = 0; i < x.size(); ++i) x[i] = 0.01f * (float) ((i + (size_t) round) % 97);
        std::fill(out.begin(), out.end(), -1.0f);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t j = 0; j < K; ++j) {
                const int64_t idx = t * K + j;
                const int32_t e = (int32_t) ((t * 3 + j + round) % kE);
                ids[(size_t) idx] = e;
                kind[(size_t) idx] = client.has(layer, e) ? kKindCoproc : -1;
            }
        }
        if (!client.launch(layer, x.data(), ids.data(), T, K, kind.data(), kH, err)) {
            std::fprintf(stderr, "FAIL: launch round %d: %s\n", round, err.c_str());
            client.close();
            worker.join();
            return 1;
        }
        if (!client.finish(out.data(), kH, err)) {
            std::fprintf(stderr, "FAIL: finish round %d: %s\n", round, err.c_str());
            client.close();
            worker.join();
            return 1;
        }
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t j = 0; j < K; ++j) {
                const int64_t idx = t * K + j;
                if (kind[(size_t) idx] != kKindCoproc) continue;
                const float scale = (float) (layer * 100 + ids[(size_t) idx]);
                for (int64_t h = 0; h < kH; ++h) {
                    const float got = out[(size_t) (idx * kH + h)];
                    const float ref = x[(size_t) (t * kH + h)] * scale;
                    if (std::fabs(got - ref) > 1e-6f) {
                        std::fprintf(stderr, "FAIL: round %d idx %lld h %lld got %f ref %f\n", round, (long long) idx,
                                     (long long) h, got, ref);
                        client.close();
                        worker.join();
                        return 1;
                    }
                }
            }
        }
    }

    client.close();
    worker.join();

    // Verify /dev/shm file was cleanly unlinked.
    const int check_fd = ::shm_open(norm.c_str(), O_RDONLY, 0600);
    if (check_fd >= 0) {
        ::close(check_fd);
        ::shm_unlink(norm.c_str());
        std::fprintf(stderr, "FAIL: SHM %s was not unlinked on close()\n", norm.c_str());
        return 1;
    }

    if (!worker_ok.load()) {
        std::fprintf(stderr, "FAIL: worker thread reported failure\n");
        return 1;
    }
    std::printf("coproc_shm_test: PASS (%lld entries, %lld distinct experts, %.3f ms total wait)\n",
                (long long) client.entries(), (long long) client.experts(), client.ms_wait);
    return 0;
#endif
}
