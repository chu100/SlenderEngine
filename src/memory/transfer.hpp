// src/memory/transfer.hpp - the prompt's expert stream from pageable host memory (MR-5).
//
// ExpertStreamer moved verbatim out of src/qwen35/q36_engine.cu.  Its methods are all defined in the struct body
// (that is how the engine had them), so the whole struct is the header: a copier thread takes each layer's copy
// list, host runs go through a ring of pinned chunks filled by `threads` memcpy threads and sent by DMA on the
// copy stream, and the engine thread waits only when it needs a layer (stream_take).  Same bytes into the same
// staging buffer as the direct copies.
#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#include "memory/detail.hpp"

namespace slender::memory {

/// The prompt's expert stream from a PAGEABLE arena (the file-mapped blob cache, or the malloc'd copy): a
/// cudaMemcpyAsync from pageable memory is done by the calling thread (HIP on Windows measured 4.5 s of a 7.4 s
/// 2048-row chunk inside stream_kick, ~3.9 GB/s, with the GPU's work queued behind it). Here a copier thread takes
/// each layer's copy list: device-resident runs as device-to-device copies, host runs through a ring of pinned chunks
/// (filled by `threads` memcpy threads, sent by DMA on the copy stream, each chunk reused after its copy's event).
/// The engine thread only waits when it needs a layer (stream_take). Same bytes into the same staging buffer.
/// SLENDER_Q36_RING=0 keeps the direct copies; SLENDER_Q36_RING_MIB (16) and SLENDER_Q36_RING_THREADS (3) tune it.
struct ExpertStreamer {
    struct Seg {
        uint8_t* dst;
        const uint8_t* src;
        size_t n;
        bool dev;
    };
    struct Job {
        uint64_t id;
        std::vector<Seg> segs;
        cudaEvent_t wait_ev;   // recorded by the engine before the job: the staging buffer's last reader
        cudaEvent_t done_ev;   // recorded here after the job's copies: the engine's stream waits on it
    };
    cudaStream_t cst = nullptr;
    cudaStream_t cst2 = nullptr;   // a second copy stream (SLENDER_Q36_RING_STREAMS=2): ring chunks alternate between them
    cudaEvent_t join_ev = nullptr;
    size_t chunk = 0;
    std::vector<uint8_t*> ring;
    std::vector<cudaEvent_t> ring_ev;
    std::vector<char> ring_busy;
    size_t next = 0;
    std::thread th;
    std::mutex mu;
    std::condition_variable cv, cv_done;
    std::deque<Job> q;
    uint64_t submitted = 0, done = 0;
    bool stop = false;
    // the parallel memcpy (the copier thread takes a share too)
    std::vector<std::thread> helpers;
    std::mutex hm;
    std::condition_variable hcv, hdone;
    uint8_t* h_dst = nullptr;
    const uint8_t* h_src = nullptr;
    size_t h_n = 0, h_part = 0;
    uint64_t h_gen = 0;
    int h_left = 0;

    ExpertStreamer(cudaStream_t s, size_t chunk_bytes, int n_ring, int threads, int streams) : cst(s), chunk(chunk_bytes) {
        if (streams > 1) {
            CK(cudaStreamCreateWithFlags(&cst2, cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&join_ev, cudaEventDisableTiming));
        }
        for (int i = 0; i < n_ring; ++i) {
            uint8_t* p = nullptr;
            CK(cudaHostAlloc((void**) &p, chunk, cudaHostAllocDefault));
            ring.push_back(p);
            cudaEvent_t e;
            CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
            ring_ev.push_back(e);
            ring_busy.push_back(0);
        }
        for (int i = 1; i < threads; ++i) helpers.emplace_back([this, i, threads] { helper(i, threads); });
        th = std::thread([this, threads] { run(threads); });
    }
    ~ExpertStreamer() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        if (th.joinable()) th.join();
        {
            std::lock_guard<std::mutex> lk(hm);
            h_n = 0;
            ++h_gen;
            h_dst = nullptr;
        }
        hcv.notify_all();
        for (auto& t : helpers) t.join();
    }
    uint64_t submit(std::vector<Seg> segs, cudaEvent_t wait_ev, cudaEvent_t done_ev) {
        std::lock_guard<std::mutex> lk(mu);
        Job j{++submitted, std::move(segs), wait_ev, done_ev};
        q.push_back(std::move(j));
        cv.notify_one();
        return submitted;
    }
    void wait(uint64_t id) {   // the job's copies are queued on cst and done_ev is recorded
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&] { return done >= id; });
    }

  private:
    void helper(int i, int n) {
        uint64_t seen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lk(hm);
            hcv.wait(lk, [&] { return h_gen != seen; });
            seen = h_gen;
            if (!h_dst) return;   // the destructor's wake-up
            uint8_t* d = h_dst;
            const uint8_t* s = h_src;
            const size_t len = h_n, part = h_part;
            lk.unlock();
            const size_t b = (size_t) i * part, e = std::min(len, b + part);
            if (b < e) std::memcpy(d + b, s + b, e - b);
            lk.lock();
            if (--h_left == 0) hdone.notify_one();
        }
    }
    void par_copy(uint8_t* d, const uint8_t* s, size_t n, int threads) {
        if (threads <= 1 || n < ((size_t) 1 << 20)) {
            std::memcpy(d, s, n);
            return;
        }
        const size_t part = (n / (size_t) threads + 4095) & ~(size_t) 4095;
        {
            std::lock_guard<std::mutex> lk(hm);
            h_dst = d; h_src = s; h_n = n; h_part = part;
            h_left = threads - 1;
            ++h_gen;
        }
        hcv.notify_all();
        std::memcpy(d, s, std::min(n, part));   // share 0
        std::unique_lock<std::mutex> lk(hm);
        hdone.wait(lk, [&] { return h_left == 0; });
    }
    void run(int threads) {
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop || !q.empty(); });
                if (stop && q.empty()) return;
                j = std::move(q.front());
                q.pop_front();
            }
            CK(cudaStreamWaitEvent(cst, j.wait_ev, 0));
            if (cst2) CK(cudaStreamWaitEvent(cst2, j.wait_ev, 0));
            int alt = 0;
            for (const Seg& sg : j.segs) {
                if (sg.dev) {
                    CK(cudaMemcpyAsync(sg.dst, sg.src, sg.n, cudaMemcpyDefault, cst));   // VRAM, or pinned host (V-TIER)
                    continue;
                }
                for (size_t off = 0; off < sg.n; off += chunk) {
                    const size_t n = std::min(chunk, sg.n - off);
                    const size_t r = next;
                    next = (next + 1) % ring.size();
                    if (ring_busy[r]) CK(cudaEventSynchronize(ring_ev[r]));
                    par_copy(ring[r], sg.src + off, n, threads);
                    cudaStream_t cs = (cst2 && (alt++ & 1)) ? cst2 : cst;
                    CK(cudaMemcpyAsync(sg.dst + off, ring[r], n, cudaMemcpyHostToDevice, cs));
                    CK(cudaEventRecord(ring_ev[r], cs));
                    ring_busy[r] = 1;
                }
            }
            if (cst2) {   // the job is done when both streams' copies are
                CK(cudaEventRecord(join_ev, cst2));
                CK(cudaStreamWaitEvent(cst, join_ev, 0));
            }
            CK(cudaEventRecord(j.done_ev, cst));
            {
                std::lock_guard<std::mutex> lk(mu);
                done = j.id;
            }
            cv_done.notify_all();
        }
    }
};

}  // namespace slender::memory
