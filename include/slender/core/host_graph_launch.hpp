#pragma once

#include <cuda_runtime.h>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace slender::core {

// Persistent worker thread for launching CUDA/HIP graphs outside the doorbell service thread.
// Eliminates per-token std::thread spawn/join + hipSetDevice/cudaSetDevice overhead (especially
// severe under Windows WDDM) and optionally executes a post-launch hook (e.g. queuing GPU head
// sampling + WDDM command-buffer flush on the same stream strictly after cudaGraphLaunch).
class HostGraphLauncher {
public:
    HostGraphLauncher() = default;
    HostGraphLauncher(const HostGraphLauncher&) = delete;
    HostGraphLauncher& operator=(const HostGraphLauncher&) = delete;

    ~HostGraphLauncher() { shutdown(); }

    void submit(cudaGraphExec_t graph, cudaStream_t stream, int device,
                std::function<void()> after_launch = {}) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this] { return !busy_; });
        ensure_started_locked();
        graph_ = graph;
        stream_ = stream;
        device_ = device;
        after_launch_ = std::move(after_launch);
        error_ = cudaSuccess;
        pending_.store(true, std::memory_order_release);
        busy_ = true;
        cv_work_.notify_one();
    }

    bool pending() const { return pending_.load(std::memory_order_acquire); }

    cudaError_t status() const { return pending() ? cudaSuccess : error_; }

    cudaError_t query(cudaStream_t stream) const {
        if (pending()) return cudaErrorNotReady;
        if (error_ != cudaSuccess) return error_;
        return cudaStreamQuery(stream);
    }

    cudaError_t finish() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this] { return !busy_; });
        return error_;
    }

    void shutdown() {
        std::thread to_join;
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (!worker_.joinable()) return;
            cv_done_.wait(lk, [this] { return !busy_; });
            stop_ = true;
            cv_work_.notify_one();
            to_join = std::move(worker_);
        }
        if (to_join.joinable()) to_join.join();
    }

    // Fallback pool of persistent workers for legacy HostGraphLaunch callers that do not pass
    // an explicit HostGraphLauncher instance (e.g. unit tests or transient call sites).
    static HostGraphLauncher* acquire_shared() {
        auto& pool = shared_pool();
        std::lock_guard<std::mutex> lk(pool.mu);
        if (!pool.free_list.empty()) {
            HostGraphLauncher* l = pool.free_list.back();
            pool.free_list.pop_back();
            return l;
        }
        pool.owned.push_back(std::make_unique<HostGraphLauncher>());
        return pool.owned.back().get();
    }

    static void release_shared(HostGraphLauncher* l) {
        if (l == nullptr) return;
        auto& pool = shared_pool();
        std::lock_guard<std::mutex> lk(pool.mu);
        pool.free_list.push_back(l);
    }

private:
    struct SharedPool {
        std::mutex mu;
        std::vector<std::unique_ptr<HostGraphLauncher>> owned;
        std::vector<HostGraphLauncher*> free_list;
        ~SharedPool() {
            for (auto& p : owned) {
                if (p) p->shutdown();
            }
        }
    };

    static SharedPool& shared_pool() {
        static SharedPool p;
        return p;
    }

    void ensure_started_locked() {
        if (worker_.joinable()) return;
        stop_ = false;
        worker_ = std::thread([this] { worker_loop(); });
    }

    void worker_loop() {
        int cached_device = -1;
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_work_.wait(lk, [this] { return stop_ || busy_; });
            if (stop_ && !busy_) break;
            const cudaGraphExec_t graph = graph_;
            const cudaStream_t stream = stream_;
            const int device = device_;
            std::function<void()> after = std::move(after_launch_);
            lk.unlock();

            cudaError_t err = cudaSuccess;
            if (device < 0 || device != cached_device) {
                err = cudaSetDevice(device);
                cached_device = (err == cudaSuccess) ? device : -1;
            }
            if (err == cudaSuccess) {
                err = cudaGraphLaunch(graph, stream);
                if (err == cudaSuccess && after) {
                    after();
                }
            }
            after = {};
            error_ = err;
            pending_.store(false, std::memory_order_release);

            lk.lock();
            busy_ = false;
            cv_done_.notify_all();
        }
    }

    mutable std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::thread worker_;
    bool stop_ = false;
    bool busy_ = false;
    cudaGraphExec_t graph_ = nullptr;
    cudaStream_t stream_ = nullptr;
    int device_ = -1;
    std::function<void()> after_launch_;
    std::atomic<bool> pending_{false};
    cudaError_t error_ = cudaSuccess;
};

// Instrumented or WDDM cudaGraphLaunch/hipGraphLaunch may block until device work completes.
// A graph which waits for CPU doorbells must therefore launch outside its service thread.
// The caller still services exactly the same graph and observes the real launch error before
// synchronizing or publishing its output.
class HostGraphLaunch {
public:
    HostGraphLaunch(HostGraphLauncher& launcher, cudaGraphExec_t graph, cudaStream_t stream, int device,
                    bool threaded, std::function<void()> release_waits,
                    std::function<void()> after_launch = {})
        : stream_(stream), release_waits_(std::move(release_waits)) {
        start(&launcher, false, graph, device, threaded, std::move(after_launch));
    }

    HostGraphLaunch(cudaGraphExec_t graph, cudaStream_t stream, int device,
                    bool threaded, std::function<void()> release_waits,
                    std::function<void()> after_launch = {})
        : stream_(stream), release_waits_(std::move(release_waits)) {
        start(nullptr, true, graph, device, threaded, std::move(after_launch));
    }

    HostGraphLaunch(const HostGraphLaunch&) = delete;
    HostGraphLaunch& operator=(const HostGraphLaunch&) = delete;

    ~HostGraphLaunch() {
        // On an early service failure, release the GPU's mapped waits before
        // waiting on a launcher that may be blocked behind those waits.
        if (launcher_ != nullptr && !finished_) {
            if (release_waits_) release_waits_();
            (void) finish();
        }
    }

    bool pending() const { return launcher_ != nullptr && !finished_ && launcher_->pending(); }

    cudaError_t status() const {
        if (launcher_ != nullptr && !finished_) return launcher_->status();
        return error_;
    }

    cudaError_t query() const {
        if (launcher_ != nullptr && !finished_) return launcher_->query(stream_);
        if (error_ != cudaSuccess) return error_;
        return cudaStreamQuery(stream_);
    }

    cudaError_t finish() {
        if (!finished_) {
            if (launcher_ != nullptr) {
                error_ = launcher_->finish();
                if (owns_shared_) {
                    HostGraphLauncher::release_shared(launcher_);
                    owns_shared_ = false;
                }
                launcher_ = nullptr;
            }
            finished_ = true;
        }
        return error_;
    }

private:
    void start(HostGraphLauncher* launcher, bool use_shared, cudaGraphExec_t graph, int device,
               bool threaded, std::function<void()> after_launch) {
        if (threaded) {
            if (launcher == nullptr && use_shared) {
                launcher_ = HostGraphLauncher::acquire_shared();
                owns_shared_ = true;
            } else {
                launcher_ = launcher;
            }
            launcher_->submit(graph, stream_, device, std::move(after_launch));
        } else {
            error_ = cudaGraphLaunch(graph, stream_);
            if (error_ == cudaSuccess && after_launch) {
                after_launch();
            }
            finished_ = true;
        }
    }

    cudaStream_t stream_;
    std::function<void()> release_waits_;
    HostGraphLauncher* launcher_ = nullptr;
    bool owns_shared_ = false;
    cudaError_t error_ = cudaSuccess;
    bool finished_ = false;
};

} // namespace slender::core
