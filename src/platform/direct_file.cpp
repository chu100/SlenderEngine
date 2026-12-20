// src/platform/direct_file.cpp - see include/slender/platform/direct_file.hpp.
#include "slender/platform/direct_file.hpp"
#include "slender/platform/aux_cpus.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace slender::platform {

double now_us() {
    using namespace std::chrono;
    return (double) duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count() / 1000.0;
}

void* DirectFile::alloc_aligned(size_t bytes) {
#if defined(_WIN32)
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void* p = nullptr;
    return posix_memalign(&p, alignment(), bytes) == 0 ? p : nullptr;
#endif
}

void DirectFile::free_aligned(void* p) {
    if (p == nullptr) return;
#if defined(_WIN32)
    VirtualFree(p, 0, MEM_RELEASE);
#else
    std::free(p);
#endif
}

namespace {
/// A queued read: `submit` only queues it; the pool's threads issue it (perf-review C-4 / F-2).  One thread
/// issuing every read was the limit of the n-gram table's prompt reads: ~12 us of kernel time per read, ~80K
/// reads/s, while an NVMe drive serves several times that at depth.
struct Pending {
    uint64_t offset;
    void* buffer;
    uint32_t length;
    uint64_t tag;
};

/// The number of issuing threads: SLENDER_IO_THREADS, else 4..8 (Windows: overlapped submits) / 16 (Linux: each
/// thread does one blocking pread, so the thread count is the queue depth).
int io_threads(int dflt) {
    const char* v = std::getenv("SLENDER_IO_THREADS");
    const int n = v ? std::atoi(v) : dflt;
    return std::clamp(n, 1, 64);
}

inline void cpu_relax() {
#if defined(_WIN32)
    YieldProcessor();
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

/// Bounded lock-free MPMC ring (Vyukov sequence numbers) to eliminate per-read mutex contention on both
/// Windows IOCP submission and POSIX pread submission/completion hot paths.
template <typename T, size_t Cap>
struct LockFreeRing {
    static_assert((Cap & (Cap - 1)) == 0, "LockFreeRing capacity must be a power of 2");
    static constexpr size_t kMask = Cap - 1;

    struct Slot {
        std::atomic<size_t> seq;
        T item;
    };

    std::unique_ptr<Slot[]> slots;
    alignas(64) std::atomic<size_t> head{0};
    alignas(64) std::atomic<size_t> tail{0};

    LockFreeRing() : slots(new Slot[Cap]) {
        for (size_t i = 0; i < Cap; ++i) slots[i].seq.store(i, std::memory_order_relaxed);
    }

    void reset() {
        head.store(0, std::memory_order_relaxed);
        tail.store(0, std::memory_order_relaxed);
        for (size_t i = 0; i < Cap; ++i) slots[i].seq.store(i, std::memory_order_relaxed);
    }

    bool try_push(const T& v) {
        size_t pos = tail.load(std::memory_order_relaxed);
        for (;;) {
            Slot& s = slots[pos & kMask];
            const size_t seq = s.seq.load(std::memory_order_acquire);
            const ptrdiff_t diff = (ptrdiff_t) (seq - pos);
            if (diff == 0) {
                if (tail.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
                    s.item = v;
                    s.seq.store(pos + 1, std::memory_order_release);
                    return true;
                }
            } else if (diff < 0) {
                return false;   // full
            } else {
                pos = tail.load(std::memory_order_relaxed);
            }
        }
    }

    bool try_pop(T& out) {
        size_t pos = head.load(std::memory_order_relaxed);
        for (;;) {
            Slot& s = slots[pos & kMask];
            const size_t seq = s.seq.load(std::memory_order_acquire);
            const ptrdiff_t diff = (ptrdiff_t) (seq - (pos + 1));
            if (diff == 0) {
                if (head.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
                    out = s.item;
                    s.seq.store(pos + Cap, std::memory_order_release);
                    return true;
                }
            } else if (diff < 0) {
                return false;   // empty
            } else {
                pos = head.load(std::memory_order_relaxed);
            }
        }
    }
};

constexpr size_t kRingCap = 2048;

/// One message for both platforms' `submit`: the read contract is that offset, length and buffer address are
/// multiples of alignment(), and a zero-length read is refused.  All four values are named so a bad reader (a custom
/// repack whose record size is not a multiple of alignment(), say) is diagnosable from the error alone.
std::string unaligned_request_message(uint64_t offset, const void* buffer, uint32_t length, uint32_t align) {
    char buf[320];
    std::snprintf(buf, sizeof buf,
                  "DirectFile: unaligned request (offset %llu, length %u, buffer 0x%llx, alignment %u; offset, length "
                  "and buffer address must be multiples of %u)",
                  (unsigned long long) offset, (unsigned) length, (unsigned long long) (uintptr_t) buffer,
                  (unsigned) align, (unsigned) align);
    return std::string(buf);
}
}  // namespace

#if defined(_WIN32)
// ------------------------------------------------------------------------------------------------ Windows
namespace {
constexpr uint32_t kReqPoolCap = 2048;
constexpr uint32_t kInvalidReqIdx = 0xFFFFFFFFu;

/// One in-flight request. The OVERLAPPED must be the first member so a completion packet's OVERLAPPED*
/// converts back to the request.
struct Req {
    OVERLAPPED ov;
    uint64_t tag;
    uint32_t next_free;
    uint32_t pool_idx;
};
static_assert(offsetof(Req, ov) == 0, "OVERLAPPED must be the first member of Req");

/// A failed `CreateFileW`: the system's own text (FormatMessageA, trailing CR/LF/whitespace trimmed), a plain-language
/// meaning for the three errors users actually hit so the fix is clear without decoding a Win32 number, and the code.
/// Final form: `DirectFile: cannot open <path>: <human text> (Win32 error <code>)`; if FormatMessageA fails, the
/// message falls back to `DirectFile: cannot open <path>: Win32 error <code>`.
std::string win_open_error(const std::string& path, DWORD e) {
    char* msg = nullptr;
    const DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS | FORMAT_MESSAGE_ALLOCATE_BUFFER,
                                   nullptr, e, 0, (LPSTR) &msg, 0, nullptr);
    std::string human;
    if (n > 0 && msg != nullptr) human.assign(msg, (size_t) n);
    if (msg != nullptr) LocalFree(msg);
    while (!human.empty() && (human.back() == '\r' || human.back() == '\n' || human.back() == ' ' || human.back() == '\t'))
        human.pop_back();
    const char* meaning = nullptr;
    switch (e) {
        case ERROR_FILE_NOT_FOUND:
            meaning = "file not found: no file exists at this path - check the spelling, the folder and that the drive is connected";
            break;
        case ERROR_PATH_NOT_FOUND:
            meaning = "path not found: a folder in the path does not exist - check the spelling and that the drive is connected";
            break;
        case ERROR_ACCESS_DENIED:
            meaning = "access denied: the file cannot be read - check its permissions, whether another program has it open, or whether the path is a folder";
            break;
        default: break;
    }
    std::string out = "DirectFile: cannot open " + path + ": ";
    if (human.empty()) {
        out += "Win32 error " + std::to_string((unsigned long) e);
    } else {
        out += human;
        if (meaning != nullptr) { out += " ("; out += meaning; out += ")"; }
        out += " (Win32 error " + std::to_string((unsigned long) e) + ")";
    }
    return out;
}
}  // namespace

struct DirectFile::Impl {
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE port = nullptr;
    uint64_t size = 0;

    // Pre-allocated Req slot array + ABA-safe lock-free free-list (32-bit generation | 32-bit index).
    std::unique_ptr<Req[]> req_pool;
    alignas(64) std::atomic<uint64_t> free_head{0};

    // Lock-free submission ring + overflow fallback (only touched if > kRingCap queued at once).
    LockFreeRing<Pending, kRingCap> ring;
    std::mutex wake_mu;
    std::condition_variable cv;
    std::deque<Pending> overflow_queue;
    std::atomic<uint32_t> overflow_count{0};
    alignas(64) std::atomic<int64_t> pending_count{0};
    alignas(64) std::atomic<uint32_t> sleepers{0};
    std::atomic<bool> stop{false};

    // Immediate completions (EOF / failed ReadFile before IOCP packet); guarded by imm_mu, bypassed via atomic count.
    std::mutex imm_mu;
    std::deque<Completion> immediate;
    std::atomic<uint32_t> immediate_count{0};

    std::vector<std::thread> pool;

    Impl() : req_pool(new Req[kReqPoolCap]) {
        for (uint32_t i = 0; i < kReqPoolCap; ++i) {
            req_pool[i].pool_idx = i;
            req_pool[i].next_free = (i + 1u < kReqPoolCap) ? (i + 1u) : kInvalidReqIdx;
        }
        free_head.store(0ull, std::memory_order_relaxed);
    }

    Req* alloc_req() {
        uint64_t head = free_head.load(std::memory_order_acquire);
        for (;;) {
            const uint32_t idx = (uint32_t) (head & 0xFFFFFFFFull);
            if (idx == kInvalidReqIdx) {
                Req* r = new Req();
                r->next_free = kInvalidReqIdx;
                r->pool_idx = kInvalidReqIdx;
                return r;
            }
            const uint32_t next = req_pool[idx].next_free;
            const uint64_t next_head = (((head >> 32) + 1ull) << 32) | (uint64_t) next;
            if (free_head.compare_exchange_weak(head, next_head, std::memory_order_acq_rel, std::memory_order_acquire)) {
                return &req_pool[idx];
            }
        }
    }

    void free_req(Req* r) {
        if (r->pool_idx == kInvalidReqIdx) {
            delete r;
            return;
        }
        free_req_chain(r->pool_idx, r->pool_idx);
    }

    void free_req_chain(uint32_t first_idx, uint32_t last_idx) {
        uint64_t head = free_head.load(std::memory_order_relaxed);
        for (;;) {
            req_pool[last_idx].next_free = (uint32_t) (head & 0xFFFFFFFFull);
            const uint64_t new_head = (((head >> 32) + 1ull) << 32) | (uint64_t) first_idx;
            if (free_head.compare_exchange_weak(head, new_head, std::memory_order_release, std::memory_order_relaxed)) {
                return;
            }
        }
    }

    void issue(const Pending& p) {
        Req* r = alloc_req();
        std::memset(&r->ov, 0, sizeof r->ov);
        r->ov.Offset = (DWORD) (p.offset & 0xFFFFFFFFull);
        r->ov.OffsetHigh = (DWORD) (p.offset >> 32);
        r->tag = p.tag;
        if (!ReadFile(file, p.buffer, p.length, nullptr, &r->ov)) {
            const DWORD e = GetLastError();
            if (e != ERROR_IO_PENDING) {
                free_req(r);
                {
                    std::lock_guard<std::mutex> lk(imm_mu);
                    // at or past end of file: a zero-byte completion; anything else: a failed one
                    immediate.push_back(Completion{p.tag, 0, e == ERROR_HANDLE_EOF});
                    immediate_count.fetch_add(1, std::memory_order_release);
                }
                PostQueuedCompletionStatus(port, 0, 0, nullptr);   // wake a waiter to collect it
            }
        }
    }

    bool try_take_pending_locked(Pending& p) {
        if (ring.try_pop(p)) {
            pending_count.fetch_sub(1, std::memory_order_seq_cst);
            return true;
        }
        if (!overflow_queue.empty()) {
            p = overflow_queue.front();
            overflow_queue.pop_front();
            overflow_count.fetch_sub(1, std::memory_order_release);
            pending_count.fetch_sub(1, std::memory_order_seq_cst);
            return true;
        }
        return false;
    }

    bool try_take_pending(Pending& p) {
        if (ring.try_pop(p)) {
            pending_count.fetch_sub(1, std::memory_order_seq_cst);
            return true;
        }
        if (overflow_count.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(wake_mu);
            return try_take_pending_locked(p);
        }
        return false;
    }

    void worker() {
        Pending p;
        for (;;) {
            if (try_take_pending(p)) {
                issue(p);
                continue;
            }
            bool got = false;
            for (int spin = 0; spin < 32; ++spin) {
                if (try_take_pending(p)) { got = true; break; }
                if (stop.load(std::memory_order_acquire)) break;
                cpu_relax();
            }
            if (got) {
                issue(p);
                continue;
            }
            std::unique_lock<std::mutex> lk(wake_mu);
            sleepers.fetch_add(1, std::memory_order_seq_cst);
            if (!stop.load(std::memory_order_seq_cst) && pending_count.load(std::memory_order_seq_cst) <= 0) {
                cv.wait(lk, [&] {
                    return stop.load(std::memory_order_acquire) ||
                           pending_count.load(std::memory_order_acquire) > 0;
                });
            }
            sleepers.fetch_sub(1, std::memory_order_relaxed);
            if (stop.load(std::memory_order_acquire)) {
                if (!try_take_pending_locked(p)) return;
                lk.unlock();
                issue(p);
                continue;
            }
            lk.unlock();
        }
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(wake_mu);
            stop.store(true, std::memory_order_seq_cst);
        }
        cv.notify_all();
        for (std::thread& t : pool) t.join();
        pool.clear();
        stop.store(false, std::memory_order_relaxed);
    }
};

DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() {
    close();
    delete impl_;
}

bool DirectFile::open(const std::string& path, std::string& err) {
    close();
    const int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::wstring wpath((size_t) (wlen > 0 ? wlen : 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);
    // NO_BUFFERING: the cache manager never holds these pages, so the table cannot grow into RAM.
    // RANDOM_ACCESS: no read-ahead. OVERLAPPED: many reads in flight, completed through the port below.
    impl_->file = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (impl_->file == INVALID_HANDLE_VALUE) {
        const DWORD e = GetLastError();   // (the failed CreateFileW's error: capture it before anything else runs)
        err = win_open_error(path, e);
        return false;
    }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(impl_->file, &sz)) {
        err = "DirectFile: cannot size " + path;
        close();
        return false;
    }
    impl_->size = (uint64_t) sz.QuadPart;
    impl_->port = CreateIoCompletionPort(impl_->file, nullptr, 0, 1);
    if (impl_->port == nullptr) {
        err = "DirectFile: CreateIoCompletionPort failed (error " + std::to_string(GetLastError()) + ")";
        close();
        return false;
    }
    // Completions of reads that finish synchronously are still queued to the port, so every issued read
    // produces exactly one packet; `wait` is the only completion path.
    const int default_win_thr = std::clamp((int) (std::thread::hardware_concurrency() / 2u), 4, 8);
    const int n = io_threads(default_win_thr);
    for (int i = 0; i < n; ++i) impl_->pool.emplace_back([this] { slender::aux_cpus::pin_current_thread(); impl_->worker(); });
    return true;
}

void DirectFile::close() {
    impl_->stop_pool();
    if (impl_->port != nullptr) CloseHandle(impl_->port);
    if (impl_->file != INVALID_HANDLE_VALUE) CloseHandle(impl_->file);
    impl_->port = nullptr;
    impl_->file = INVALID_HANDLE_VALUE;
    impl_->size = 0;
    {
        std::lock_guard<std::mutex> lk(impl_->imm_mu);
        impl_->immediate.clear();
        impl_->immediate_count.store(0, std::memory_order_relaxed);
    }
    {
        std::lock_guard<std::mutex> lk(impl_->wake_mu);
        impl_->overflow_queue.clear();
        impl_->overflow_count.store(0, std::memory_order_relaxed);
    }
    impl_->ring.reset();
    impl_->pending_count.store(0, std::memory_order_relaxed);
}

bool DirectFile::is_open() const { return impl_->file != INVALID_HANDLE_VALUE; }
uint64_t DirectFile::size() const { return impl_->size; }

bool DirectFile::submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
    if (!is_open()) { err = "DirectFile: not open"; return false; }
    if (offset % alignment() || length % alignment() || ((uintptr_t) buffer) % alignment() || length == 0) {
        err = unaligned_request_message(offset, buffer, length, alignment());
        return false;
    }
    const Pending p{offset, buffer, length, tag};
    if (impl_->ring.try_push(p)) {
        impl_->pending_count.fetch_add(1, std::memory_order_seq_cst);
    } else {
        std::lock_guard<std::mutex> lk(impl_->wake_mu);
        impl_->overflow_queue.push_back(p);
        impl_->overflow_count.fetch_add(1, std::memory_order_release);
        impl_->pending_count.fetch_add(1, std::memory_order_seq_cst);
    }
    if (impl_->sleepers.load(std::memory_order_seq_cst) > 0) {
        {
            std::lock_guard<std::mutex> lk(impl_->wake_mu);
        }
        impl_->cv.notify_one();
    }
    return true;
}

int DirectFile::wait(Completion* out, int max, int timeout_ms) {
    if (max <= 0) return 0;
    int n = 0;
    if (impl_->immediate_count.load(std::memory_order_acquire) > 0) {
        std::lock_guard<std::mutex> lk(impl_->imm_mu);
        while (n < max && !impl_->immediate.empty()) {
            out[n++] = impl_->immediate.front();
            impl_->immediate.pop_front();
            impl_->immediate_count.fetch_sub(1, std::memory_order_relaxed);
        }
    }
    if (n == max || !is_open()) return n;
    constexpr ULONG kMaxEntries = 128;
    OVERLAPPED_ENTRY entries[kMaxEntries];
    const ULONG want = (ULONG) (max - n < (int) kMaxEntries ? max - n : (int) kMaxEntries);
    ULONG got = 0;
    const DWORD t = timeout_ms < 0 ? INFINITE : (DWORD) timeout_ms;
    if (!GetQueuedCompletionStatusEx(impl_->port, entries, want, &got, n > 0 ? 0 : t, FALSE)) return n;
    bool saw_wake = false;
    uint32_t chain_first = kInvalidReqIdx;
    uint32_t chain_last = kInvalidReqIdx;
    for (ULONG i = 0; i < got; ++i) {
        if (entries[i].lpOverlapped == nullptr) {   // a wake() packet (or an immediate completion's nudge)
            saw_wake = true;
            continue;
        }
        Req* r = (Req*) entries[i].lpOverlapped;
        const uint32_t status = (uint32_t) r->ov.Internal;   // an NTSTATUS
        Completion c;
        c.tag = r->tag;
        c.bytes = entries[i].dwNumberOfBytesTransferred;
        // STATUS_END_OF_FILE (0xC0000011) is a legal short read at the table's last page.
        c.ok = status == 0 || status == 0xC0000011u;
        out[n++] = c;
        if (r->pool_idx == kInvalidReqIdx) {
            delete r;
        } else {
            const uint32_t idx = r->pool_idx;
            r->next_free = chain_first;
            chain_first = idx;
            if (chain_last == kInvalidReqIdx) chain_last = idx;
        }
    }
    if (chain_first != kInvalidReqIdx) impl_->free_req_chain(chain_first, chain_last);
    if (saw_wake && impl_->immediate_count.load(std::memory_order_acquire) > 0 && n < max) {
        std::lock_guard<std::mutex> lk(impl_->imm_mu);
        while (n < max && !impl_->immediate.empty()) {
            out[n++] = impl_->immediate.front();
            impl_->immediate.pop_front();
            impl_->immediate_count.fetch_sub(1, std::memory_order_relaxed);
        }
    }
    if (saw_wake && n < max) out[n++] = Completion{WAKE_TAG, 0, true};
    return n;
}

void DirectFile::wake() {
    if (impl_->port != nullptr) PostQueuedCompletionStatus(impl_->port, 0, 0, nullptr);
}

#else
// ------------------------------------------------------------------------------------------------ POSIX
// perf-review F-2: a pool of threads, each doing blocking O_DIRECT preads, so reads run in parallel (the thread
// count is the queue depth).  Lock-free submission and completion rings avoid global mutex contention across all
// 16 I/O threads during large prefill PLE batches.
struct DirectFile::Impl {
    int fd = -1;
    uint64_t size = 0;

    LockFreeRing<Pending, kRingCap> ring;
    std::mutex work_mu;
    std::condition_variable cv_work;
    std::deque<Pending> overflow_queue;
    std::atomic<uint32_t> overflow_count{0};
    alignas(64) std::atomic<int64_t> pending_count{0};
    alignas(64) std::atomic<uint32_t> work_sleepers{0};
    std::atomic<bool> stop{false};

    LockFreeRing<Completion, kRingCap> done_ring;
    std::mutex done_mu;
    std::condition_variable cv_done;
    std::deque<Completion> done_overflow;
    std::atomic<uint32_t> done_overflow_count{0};
    alignas(64) std::atomic<int64_t> done_count{0};
    alignas(64) std::atomic<uint32_t> done_waiters{0};

    std::vector<std::thread> pool;

    bool try_take_pending_locked(Pending& p) {
        if (ring.try_pop(p)) {
            pending_count.fetch_sub(1, std::memory_order_seq_cst);
            return true;
        }
        if (!overflow_queue.empty()) {
            p = overflow_queue.front();
            overflow_queue.pop_front();
            overflow_count.fetch_sub(1, std::memory_order_release);
            pending_count.fetch_sub(1, std::memory_order_seq_cst);
            return true;
        }
        return false;
    }

    bool try_take_pending(Pending& p) {
        if (ring.try_pop(p)) {
            pending_count.fetch_sub(1, std::memory_order_seq_cst);
            return true;
        }
        if (overflow_count.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(work_mu);
            return try_take_pending_locked(p);
        }
        return false;
    }

    void push_done(const Completion& c, bool wake_all = false) {
        if (done_ring.try_push(c)) {
            done_count.fetch_add(1, std::memory_order_seq_cst);
        } else {
            std::lock_guard<std::mutex> lk(done_mu);
            done_overflow.push_back(c);
            done_overflow_count.fetch_add(1, std::memory_order_release);
            done_count.fetch_add(1, std::memory_order_seq_cst);
        }
        if (done_waiters.load(std::memory_order_seq_cst) > 0) {
            {
                std::lock_guard<std::mutex> lk(done_mu);
            }
            if (wake_all) cv_done.notify_all();
            else cv_done.notify_one();
        }
    }

    int drain_done(Completion* out, int max) {
        int n = 0;
        while (n < max && done_ring.try_pop(out[n])) {
            done_count.fetch_sub(1, std::memory_order_seq_cst);
            ++n;
        }
        if (n < max && done_overflow_count.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(done_mu);
            while (n < max && !done_overflow.empty()) {
                out[n++] = done_overflow.front();
                done_overflow.pop_front();
                done_overflow_count.fetch_sub(1, std::memory_order_release);
                done_count.fetch_sub(1, std::memory_order_seq_cst);
            }
        }
        return n;
    }

    void worker() {
        Pending p;
        for (;;) {
            if (try_take_pending(p)) {
                const ssize_t got = pread(fd, p.buffer, p.length, (off_t) p.offset);
                push_done(Completion{p.tag, got < 0 ? 0u : (uint32_t) got, got >= 0});
                continue;
            }
            bool got_work = false;
            for (int spin = 0; spin < 32; ++spin) {
                if (try_take_pending(p)) { got_work = true; break; }
                if (stop.load(std::memory_order_acquire)) break;
                cpu_relax();
            }
            if (got_work) {
                const ssize_t got = pread(fd, p.buffer, p.length, (off_t) p.offset);
                push_done(Completion{p.tag, got < 0 ? 0u : (uint32_t) got, got >= 0});
                continue;
            }
            std::unique_lock<std::mutex> lk(work_mu);
            work_sleepers.fetch_add(1, std::memory_order_seq_cst);
            if (!stop.load(std::memory_order_seq_cst) && pending_count.load(std::memory_order_seq_cst) <= 0) {
                cv_work.wait(lk, [&] {
                    return stop.load(std::memory_order_acquire) ||
                           pending_count.load(std::memory_order_acquire) > 0;
                });
            }
            work_sleepers.fetch_sub(1, std::memory_order_relaxed);
            if (stop.load(std::memory_order_acquire)) {
                if (!try_take_pending_locked(p)) return;
                lk.unlock();
                const ssize_t got = pread(fd, p.buffer, p.length, (off_t) p.offset);
                push_done(Completion{p.tag, got < 0 ? 0u : (uint32_t) got, got >= 0});
                continue;
            }
            lk.unlock();
        }
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(work_mu);
            stop.store(true, std::memory_order_seq_cst);
        }
        cv_work.notify_all();
        for (std::thread& t : pool) t.join();
        pool.clear();
        stop.store(false, std::memory_order_relaxed);
    }
};

DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() { close(); delete impl_; }

bool DirectFile::open(const std::string& path, std::string& err) {
    close();
#if defined(__APPLE__)   // macOS has no O_DIRECT: F_NOCACHE keeps the reads out of the unified buffer cache
    impl_->fd = ::open(path.c_str(), O_RDONLY);
    if (impl_->fd >= 0 && fcntl(impl_->fd, F_NOCACHE, 1) != 0) { ::close(impl_->fd); impl_->fd = -1; }
#else
    impl_->fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
#endif
    if (impl_->fd < 0) {
        const int e = errno;   // (the failed open()'s error - or, on macOS, the failed fcntl(F_NOCACHE)'s)
        err = "DirectFile: cannot open " + path + ": " + std::strerror(e) + " (errno " + std::to_string(e) + ")";
#if !defined(__APPLE__)
        // O_DIRECT is the Linux flag: EINVAL on open() means the mount itself refused direct I/O (the flag is not
        // supported there), not that the file is bad.  Name the usual filesystems so the fix is to move the bank/pack.
        if (e == EINVAL)
            err += "; the filesystem/mount may not support O_DIRECT (for example tmpfs, WSL 9p, overlayfs or some "
                   "containers) - move the bank/pack to a local ext4/xfs/NVMe path and try again";
#endif
        return false;
    }
    struct stat st;
    if (fstat(impl_->fd, &st) != 0) { err = "DirectFile: cannot size " + path; close(); return false; }
    impl_->size = (uint64_t) st.st_size;
    const int n = io_threads(16);
    for (int i = 0; i < n; ++i) impl_->pool.emplace_back([this] { slender::aux_cpus::pin_current_thread(); impl_->worker(); });
    return true;
}

void DirectFile::close() {
    impl_->stop_pool();
    if (impl_->fd >= 0) ::close(impl_->fd);
    impl_->fd = -1;
    impl_->size = 0;
    {
        std::lock_guard<std::mutex> lk(impl_->work_mu);
        impl_->overflow_queue.clear();
        impl_->overflow_count.store(0, std::memory_order_relaxed);
    }
    impl_->ring.reset();
    impl_->pending_count.store(0, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(impl_->done_mu);
        impl_->done_overflow.clear();
        impl_->done_overflow_count.store(0, std::memory_order_relaxed);
    }
    impl_->done_ring.reset();
    impl_->done_count.store(0, std::memory_order_relaxed);
}

bool DirectFile::is_open() const { return impl_->fd >= 0; }
uint64_t DirectFile::size() const { return impl_->size; }

bool DirectFile::submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
    if (!is_open()) { err = "DirectFile: not open"; return false; }
    if (offset % alignment() || length % alignment() || ((uintptr_t) buffer) % alignment() || length == 0) {
        err = unaligned_request_message(offset, buffer, length, alignment());
        return false;
    }
    const Pending p{offset, buffer, length, tag};
    if (impl_->ring.try_push(p)) {
        impl_->pending_count.fetch_add(1, std::memory_order_seq_cst);
    } else {
        std::lock_guard<std::mutex> lk(impl_->work_mu);
        impl_->overflow_queue.push_back(p);
        impl_->overflow_count.fetch_add(1, std::memory_order_release);
        impl_->pending_count.fetch_add(1, std::memory_order_seq_cst);
    }
    if (impl_->work_sleepers.load(std::memory_order_seq_cst) > 0) {
        {
            std::lock_guard<std::mutex> lk(impl_->work_mu);
        }
        impl_->cv_work.notify_one();
    }
    return true;
}

void DirectFile::wake() {
    impl_->push_done(Completion{WAKE_TAG, 0, true}, /*wake_all=*/true);
}

int DirectFile::wait(Completion* out, int max, int timeout_ms) {
    int n = impl_->drain_done(out, max);
    if (n > 0 || timeout_ms == 0 || max <= 0) return n;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(impl_->done_mu);
            impl_->done_waiters.fetch_add(1, std::memory_order_seq_cst);
            bool ready = impl_->done_count.load(std::memory_order_seq_cst) > 0;
            if (!ready) {
                auto pred = [&] { return impl_->done_count.load(std::memory_order_acquire) > 0; };
                if (timeout_ms < 0) {
                    impl_->cv_done.wait(lk, pred);
                    ready = true;
                } else {
                    ready = impl_->cv_done.wait_for(lk, std::chrono::milliseconds(timeout_ms), pred);
                }
            }
            impl_->done_waiters.fetch_sub(1, std::memory_order_relaxed);
            if (!ready) return 0;
        }
        n = impl_->drain_done(out, max);
        if (n > 0 || timeout_ms >= 0) return n;
    }
}
#endif

}  // namespace slender::platform
