#include "slender/core/emulate.hpp"
#include "slender/core/native_head.hpp"
#include "slender/core/spill_gate.hpp"
#include "slender/artifact/gguf_reader.hpp"
#include "slender/kernels/bf16_gemv.hpp"
#include "slender/kernels/iq_kernels.hpp"
#include "slender/kernels/native_mmvq.hpp"
#include "slender/kernels/q80_bitplane_head.hpp"
#include "slender/kernels/vhead_bitplane.hpp"
#include "slender/platform/memory.hpp"

#include <cuda_runtime.h>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
namespace slender::kernels {
void q80_bp_get_thread_nonfinite(uint32_t** out_nonfinite, int* nonfinite_stride) noexcept;   // q80_bitplane_head.cu
}
#endif

namespace slender::core {

// SLENDER_HEAD_FAST_LOAD=1 (default ON; 0 reverts to pageable cudaMemcpy): upload the output head through two
// pinned 16 MiB buffers filled by 4 threads (parallel page faults / Windows unbuffered direct reads) overlapped
// with async H2D PCIe transfers instead of one single-threaded pageable cudaMemcpy.
namespace {
bool head_fast_load() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_HEAD_FAST_LOAD");
        return v == nullptr || v[0] == '\0' ? true : std::atoi(v) != 0;
    }();
    return on;
}

constexpr size_t kChunk = (size_t) 16 << 20;
constexpr int kThreads = 4;
std::mutex upload_mu;
void* buf[2] = {};   // ponytail: kept for the process (32 MiB pinned), freed by the driver at exit
cudaEvent_t done[2] = {};
cudaStream_t st = nullptr;
int st_dev = -1;

// Must be called with upload_mu held.
cudaError_t ensure_buffers_locked() {
    int cur_dev = 0;
    if (cudaError_t e = cudaGetDevice(&cur_dev); e != cudaSuccess) return e;
    if (st != nullptr && st_dev != cur_dev) {
        const int prev_dev = st_dev;
        if (prev_dev >= 0 && cudaSetDevice(prev_dev) == cudaSuccess) {
            (void) cudaStreamSynchronize(st);
            (void) cudaStreamDestroy(st);
            for (int b = 0; b < 2; ++b) {
                if (done[b] != nullptr) { (void) cudaEventDestroy(done[b]); done[b] = nullptr; }
            }
        } else {
            for (int b = 0; b < 2; ++b) done[b] = nullptr;
        }
        st = nullptr;
        st_dev = -1;
        if (cudaError_t e = cudaSetDevice(cur_dev); e != cudaSuccess) return e;
    }
    if (st != nullptr) return cudaSuccess;
    for (int b = 0; b < 2; ++b) {
        if (buf[b] == nullptr)
            if (cudaError_t e = cudaHostAlloc(&buf[b], kChunk, cudaHostAllocPortable); e != cudaSuccess) return e;
        if (done[b] == nullptr)
            if (cudaError_t e = cudaEventCreateWithFlags(&done[b], cudaEventDisableTiming); e != cudaSuccess) return e;
    }
    if (cudaError_t e = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking); e != cudaSuccess) return e;
    st_dev = cur_dev;
    return cudaSuccess;
}

cudaError_t upload_pinned(void* dst, const uint8_t* src, uint64_t bytes) {
    std::lock_guard<std::mutex> lk(upload_mu);
    if (cudaError_t e = ensure_buffers_locked(); e != cudaSuccess) return e;
    for (uint64_t at = 0, i = 0; at < bytes; at += kChunk, ++i) {
        const int b = (int) (i & 1);
        const size_t n = (size_t) (std::min<uint64_t>)(kChunk, bytes - at);
        cudaEventSynchronize(done[b]);   // the buffer's last copy has left it
        std::vector<std::thread> ts;
        const size_t part = (n + kThreads - 1) / kThreads;
        for (int t = 0; t < kThreads; ++t) {
            const size_t o = (size_t) t * part;
            if (o >= n) break;
            ts.emplace_back([=] { std::memcpy((uint8_t*) buf[b] + o, src + at + o, (std::min)(part, n - o)); });
        }
        for (auto& t : ts) t.join();
        if (cudaError_t e = cudaMemcpyAsync((uint8_t*) dst + at, buf[b], n, cudaMemcpyHostToDevice, st); e != cudaSuccess) return e;
        cudaEventRecord(done[b], st);
    }
    return cudaStreamSynchronize(st);
}

#if defined(_WIN32)
// The head's bytes [off, off + bytes) of `path` read unbuffered (4 threads, 4 MiB each, sector-aligned around the
// tensor) into the pinned buffers: no page cache, so the speed does not depend on whether the head's pages are still
// in RAM (by page faults from disk the upload took 340-380 ms) and the reload does not fill the standby list.
// False: not done (the caller copies from the mapping).
bool upload_direct(void* dst, const std::string& path, uint64_t off, uint64_t bytes) {
    std::lock_guard<std::mutex> lk(upload_mu);
    constexpr uint64_t kSector = 4096;
    if (ensure_buffers_locked() != cudaSuccess) { (void) cudaGetLastError(); return false; }
    HANDLE h[kThreads];
    int opened = 0;
    for (; opened < kThreads; ++opened) {
        h[opened] = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h[opened] == INVALID_HANDLE_VALUE) break;
    }
    bool ok = opened == kThreads;
    const uint64_t end = off + bytes;
    const uint64_t a_end = (end + kSector - 1) & ~(kSector - 1);
    for (uint64_t c0 = off & ~(kSector - 1), i = 0; ok && c0 < end; c0 += kChunk, ++i) {
        const int b = (int) (i & 1);
        const uint64_t c1 = (std::min<uint64_t>)(c0 + kChunk, a_end);
        const uint64_t part = ((c1 - c0) / kThreads + kSector - 1) & ~(kSector - 1);
        if (cudaEventSynchronize(done[b]) != cudaSuccess) { ok = false; break; }   // the buffer's last copy has left it
        std::atomic<bool> good{true};
        std::vector<std::thread> ts;
        for (int t = 0; t < kThreads; ++t) {
            const uint64_t s = c0 + (uint64_t) t * part;
            if (s >= c1) break;
            const uint64_t n = (std::min<uint64_t>)(part, c1 - s);
            ts.emplace_back([&, t, s, n] {
                OVERLAPPED ov = {};
                ov.Offset = (DWORD) (s & 0xffffffffu);
                ov.OffsetHigh = (DWORD) (s >> 32);
                DWORD got = 0;
                // a read that reaches the end of the file returns fewer bytes: enough when they cover the tensor
                if (!ReadFile(h[t], (uint8_t*) buf[b] + (s - c0), (DWORD) n, &got, &ov) ||
                    s + got < (std::min<uint64_t>)(s + n, end))
                    good = false;
            });
        }
        for (auto& t : ts) t.join();
        if (!good) { ok = false; break; }
        const uint64_t s = (std::max<uint64_t>)(c0, off), e = (std::min<uint64_t>)(c1, end);   // the tensor's part
        if (cudaMemcpyAsync((uint8_t*) dst + (s - off), (uint8_t*) buf[b] + (s - c0), e - s, cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaEventRecord(done[b], st) != cudaSuccess)
            ok = false;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) ok = false;
    for (int t = 0; t < opened; ++t) CloseHandle(h[t]);
    if (!ok) (void) cudaGetLastError();
    return ok;
}
#endif

// Multi-threaded direct/pread copy of [off, off + bytes) from `path` into host memory `dst`.
// Windows: FILE_FLAG_NO_BUFFERING avoids NTFS standby-list pollution and single-threaded mmap faults.
// POSIX: shared-fd multi-threaded pread avoids mmap minor-fault contention across threads.
bool read_direct_to_host(void* dst, const std::string& path, uint64_t off, uint64_t bytes) {
    if (bytes == 0) return true;
    if (dst == nullptr || path.empty()) return false;
#if defined(_WIN32)
    constexpr uint64_t kSector = 4096;
    constexpr uint64_t kBufChunk = 4ull << 20;
    const unsigned hw = std::thread::hardware_concurrency();
    const int nt = (std::min<int>)(8, (std::max<int>)(4, hw > 0 ? (int) (hw / 2) : 4));
    const int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wlen <= 0) return false;
    std::wstring wpath((size_t) wlen, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);
    std::vector<HANDLE> hs;
    hs.reserve((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h == INVALID_HANDLE_VALUE) break;
        hs.push_back(h);
    }
    struct HandleGuard {
        std::vector<HANDLE>& hs;
        ~HandleGuard() { for (HANDLE h : hs) CloseHandle(h); }
    } hguard{hs};
    if (hs.empty()) return false;
    const int n_thr = (int) hs.size();
    const uint64_t end = off + bytes;
    const bool direct_aligned = (off % kSector == 0) && (bytes % kSector == 0) && (((uintptr_t) dst) % kSector == 0);
    const uint64_t part = (((bytes + (uint64_t) n_thr - 1) / (uint64_t) n_thr) + kSector - 1) & ~(kSector - 1);
    std::atomic<bool> ok{true};
    std::vector<std::thread> ts;
    ts.reserve((size_t) n_thr);
    for (int t = 0; t < n_thr; ++t) {
        const uint64_t rel0 = (uint64_t) t * part;
        if (rel0 >= bytes) break;
        const uint64_t rel1 = (std::min<uint64_t>)(bytes, rel0 + part);
        ts.emplace_back([&, t, rel0, rel1]() {
            const HANDLE h = hs[(size_t) t];
            const uint64_t f0 = off + rel0;
            const uint64_t f1 = off + rel1;
            if (direct_aligned) {
                for (uint64_t cur = f0; cur < f1 && ok.load(std::memory_order_relaxed); ) {
                    const uint64_t n = (std::min<uint64_t>)(kBufChunk, f1 - cur);
                    OVERLAPPED ov = {};
                    ov.Offset = (DWORD) (cur & 0xffffffffu);
                    ov.OffsetHigh = (DWORD) (cur >> 32);
                    DWORD got = 0;
                    if (!ReadFile(h, (uint8_t*) dst + (cur - off), (DWORD) n, &got, &ov) || got != (DWORD) n) {
                        ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                    cur += n;
                }
                return;
            }
            uint8_t* tmp = (uint8_t*) VirtualAlloc(nullptr, (SIZE_T) kBufChunk, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            if (tmp == nullptr) {
                ok.store(false, std::memory_order_relaxed);
                return;
            }
            struct BufFree { uint8_t* p; ~BufFree() { VirtualFree(p, 0, MEM_RELEASE); } } bfree{tmp};
            const uint64_t a0_start = f0 & ~(kSector - 1);
            const uint64_t a1_end = (f1 + kSector - 1) & ~(kSector - 1);
            for (uint64_t cur = a0_start; cur < f1 && ok.load(std::memory_order_relaxed); cur += kBufChunk) {
                const uint64_t n = (std::min<uint64_t>)(kBufChunk, a1_end - cur);
                OVERLAPPED ov = {};
                ov.Offset = (DWORD) (cur & 0xffffffffu);
                ov.OffsetHigh = (DWORD) (cur >> 32);
                DWORD got = 0;
                if (!ReadFile(h, tmp, (DWORD) n, &got, &ov) || cur + (uint64_t) got < (std::min<uint64_t>)(cur + n, end)) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
                const uint64_t s = (std::max<uint64_t>)(cur, f0);
                const uint64_t e = (std::min<uint64_t>)(cur + n, f1);
                if (e > s) std::memcpy((uint8_t*) dst + (s - off), tmp + (s - cur), (size_t) (e - s));
            }
        });
    }
    for (auto& th : ts) th.join();
    return ok.load(std::memory_order_relaxed);
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct FdGuard { int fd; ~FdGuard() { ::close(fd); } } fguard{fd};
    const unsigned hw = std::thread::hardware_concurrency();
    const int max_t = (std::min<int>)(8, (std::max<int>)(4, hw > 0 ? (int) (hw / 2) : 4));
    const int nt = (int) (std::min<uint64_t>)((uint64_t) max_t, (bytes + (4ull << 20) - 1) / (4ull << 20));
    const uint64_t part = (bytes + (uint64_t) nt - 1) / (uint64_t) nt;
    std::atomic<bool> ok{true};
    auto read_slice = [&](uint64_t rel0, uint64_t rel1) {
        uint64_t done = 0;
        const uint64_t len = rel1 - rel0;
        while (done < len && ok.load(std::memory_order_relaxed)) {
            const size_t want = (size_t) (std::min<uint64_t>)(len - done, 1ull << 30);
            const ssize_t got = ::pread(fd, (uint8_t*) dst + rel0 + done, want, (off_t) (off + rel0 + done));
            if (got < 0) {
                if (errno == EINTR) continue;
                ok.store(false, std::memory_order_relaxed);
                return;
            }
            if (got == 0) {
                ok.store(false, std::memory_order_relaxed);
                return;
            }
            done += (uint64_t) got;
        }
    };
    std::vector<std::thread> ts;
    ts.reserve(nt > 1 ? (size_t) (nt - 1) : 0);
    for (int t = 1; t < nt; ++t) {
        const uint64_t rel0 = (uint64_t) t * part;
        if (rel0 >= bytes) break;
        const uint64_t rel1 = (std::min<uint64_t>)(bytes, rel0 + part);
        ts.emplace_back(read_slice, rel0, rel1);
    }
    read_slice(0, (std::min<uint64_t>)(bytes, part));
    for (auto& th : ts) th.join();
    return ok.load(std::memory_order_relaxed);
#endif
}
}   // namespace

NativeHead::~NativeHead() {
    unload();
}

void NativeHead::unload() {
    if (room_bp_host_) {
        if (room_bp_pinned_) cudaFreeHost(room_bp_host_);
        else std::free(room_bp_host_);
        room_bp_host_ = nullptr;
        room_bp_pinned_ = false;
    }
    if (vhead_bp_) { slender::kernels::vhead_bitplane_destroy(vhead_bp_); vhead_bp_ = nullptr; }
    if (bp_hi_) { slender::kernels::q80_bp_release(bp_hi_); cudaFree(bp_hi_); }
    if (bp_inplace_ && weights_) slender::kernels::q80_bp_release(weights_);
    if (bp_scratch_) cudaFree(bp_scratch_);
    if (bp_xq_) cudaFree(bp_xq_);
    bp_hi_ = nullptr;
    bp_scratch_ = nullptr;
    bp_xq_ = nullptr;
    bp_vram_bytes_ = 0;
    bp_inplace_ = false;
    if (weights_) slender::kernels::native_q6_k_unpack(weights_);
    if (weights_) slender::kernels::native_q8_0_sm60_release(weights_);
    if (scratch_) cudaFree(scratch_);
    if (host_) cudaFreeHost(host_);   // the mapped-host fallback (weights_ is its device alias)
    else if (weights_) cudaFree(weights_);
    scratch_ = nullptr;
    weights_ = nullptr;
    host_ = nullptr;
}

bool NativeHead::load(const std::vector<std::string>& shards, int64_t n_in, int64_t n_out, std::string& err) {
    if (loaded()) { err = "native head is already loaded"; return false; }
    if (n_in <= 0 || n_out <= 0 || n_in > INT_MAX || n_out > INT_MAX || n_in % 256) {
        err = "native head requires positive int32 dimensions and whole 256-value rows";
        return false;
    }
    try {
        // The architecture is the metadata shard's; output.weight comes from whichever shard holds it (shard 2
        // of Unsloth's UD-Q4_K_XL, whose shard 1 holds no tensor).  GgufModel refuses a duplicate across shards.
        const auto t0 = std::chrono::steady_clock::now();
        // (not kept between loads: a kept mapping holds the head's ~0.5 GB of faulted pages in the working set, which
        // on a full 32 GB machine cost 30 % prefill and 10 % decode; the parse itself is ~17 ms)
        const slender::GgufModel model(shards);
        const auto t1 = std::chrono::steady_clock::now();
        err = slender::check_engine_architecture(model.meta());
        if (!err.empty()) return false;
        size_t at = 0;
        const slender::TensorInfo* tensor = model.find("output.weight", &at);
        const slender::GgufFile& gguf = model.shard(at);
        const bool is_bf16 = tensor != nullptr && (int) tensor->type == 30;
        if (!tensor || (!is_bf16 && !slender::kernels::native_mmvq_supported((int) tensor->type)) ||
            tensor->shape.size() != 2 ||
            tensor->shape[0] != (uint64_t) n_in || tensor->shape[1] != (uint64_t) n_out) {
            err = "native head: expected a natively supported output.weight with the canonical head dimensions";
            return false;
        }
        const uint64_t bytes = is_bf16
            ? ((uint64_t) n_in * (uint64_t) n_out * 2u)
            : slender::kernels::native_mmvq_weight_bytes((int) tensor->type, (int) n_in, (int) n_out);
        const uint64_t payload = gguf.file_size() - gguf.data_start();
        if (tensor->offset > payload || bytes > payload - tensor->offset) {
            err = "native head: truncated output.weight payload";
            return false;
        }
        void* weights = nullptr;
        void* scratch = nullptr;
        void* host = nullptr;
        // SHORT OF VRAM: the head in mapped pinned host memory.  The head (about 0.4 GiB) is the one buffer a card that holds its sessions and weights but not this can
        // spill whole; every logits row then reads it over PCIe (about 18 ms per row at 28 GB/s), so decode is slower, but the start works.  Taken only when the
        // allocation in VRAM fails (or SLENDER_HEAD_HOST=1 asks for it); the GEMV kernels read the same pointer either way.  Q5_K and the plain MMVQ types: the
        // repacked Q6_K / SM60 layouts rewrite the weights in place and stay in VRAM.
        const bool ask_host = std::getenv("SLENDER_HEAD_HOST") != nullptr;
        cudaError_t status = ask_host ? cudaErrorMemoryAllocation : cudaMalloc(&weights, bytes);
        bool discrete = false;
        { int d = 0; cudaDeviceProp pr{}; if (cudaGetDevice(&d) == cudaSuccess && cudaGetDeviceProperties(&pr, d) == cudaSuccess) discrete = slender::spill_allowed(slender::kSpillMetalBuild, pr.integrated != 0); else (void) cudaGetLastError(); }
        if (status != cudaSuccess && discrete && std::getenv("SLENDER_HEAD_HOST_OFF") == nullptr && !slender::kernels::native_q6_k_packed_enabled()) {
            (void) cudaGetLastError();
            void* hp = nullptr;
            void* dp = nullptr;
            if (cudaHostAlloc(&hp, bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess && cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess) {
                std::memcpy(hp, gguf.tensor_data(*tensor), bytes);
                host = hp;
                weights = dp;
                status = cudaSuccess;
                std::fprintf(stderr, "slenderengine: short of GPU memory: the output head (%llu MiB) stays in pinned host memory and is read over PCIe for every logits row: "
                                     "decode is slower%s", (unsigned long long) (bytes >> 20), "\n");
            } else {
                if (hp) cudaFreeHost(hp);
                (void) cudaGetLastError();
            }
        }
        if (status == cudaSuccess && !is_bf16)
            status = cudaMalloc(&scratch, slender::kernels::native_q8_1_bytes((int) n_in, 1));
        if (!head_fast_load()) slender::platform::advise_willneed(gguf.tensor_data(*tensor), bytes);
#if defined(_WIN32)
        bool direct = false;   // SLENDER_HEAD_FAST_LOAD: unbuffered reads first (see upload_direct)
        if (status == cudaSuccess && host == nullptr && head_fast_load())
            direct = upload_direct(weights, gguf.path(), gguf.data_start() + tensor->offset, bytes);
        if (direct) {
        } else
#endif
        if (status == cudaSuccess && host == nullptr && head_fast_load()) {
            status = upload_pinned(weights, gguf.tensor_data(*tensor), bytes);
            if (status != cudaSuccess) {   // no pinned buffers: the plain copy
                (void) cudaGetLastError();
                status = cudaMemcpy(weights, gguf.tensor_data(*tensor), bytes, cudaMemcpyHostToDevice);
            }
        } else if (status == cudaSuccess && host == nullptr) {   // (upstream: a head spilled to pinned host memory is already in place)
            status = cudaMemcpy(weights, gguf.tensor_data(*tensor), bytes, cudaMemcpyHostToDevice);
        }
        if (head_fast_load())
            std::fprintf(stderr, "slenderengine: native head: parse %.1f ms, upload %.1f ms (%.0f MiB)\n",
                         std::chrono::duration<double, std::milli>(t1 - t0).count(),
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count(),
                         bytes / 1048576.0);
        if (status != cudaSuccess) {
            if (host) cudaFreeHost(host);
            weights = host ? nullptr : weights;
            if (scratch) cudaFree(scratch);
            if (weights) cudaFree(weights);
            err = std::string("native head upload: ") + cudaGetErrorString(status);
            return false;
        }
        weights_ = weights;
        host_ = host;
        shards_ = shards;
        { int d = -1; if (cudaGetDevice(&d) == cudaSuccess) device_ = d; }
        scratch_ = scratch;
        bytes_ = bytes;
        n_in_ = (int) n_in;
        n_out_ = (int) n_out;
        type_ = (int) tensor->type;
        // SLENDER_VHEAD_BITPLANE=1 asked for explicitly: the exact bit-plane head wins over the SLENDER_Q6_PACKED copy
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
        const char* vh_req_env = std::getenv("SLENDER_VHEAD_BITPLANE");
        const bool vh_req = vh_req_env != nullptr && vh_req_env[0] != '\0' && std::atoi(vh_req_env) != 0 &&
                            slender::kernels::vhead_bitplane_enabled();
#else
        const bool vh_req = false;
#endif
        if (type_ == 14 && slender::kernels::native_q6_k_packed_enabled() && !vh_req)   // SLENDER_Q6_PACKED=1
            slender::kernels::native_q6_k_pack(weights_, n_in_, n_out_, "output head");
        if (type_ == 8)   // SLENDER_Q8_SM60=1 (a no-op otherwise); the MTP draft head reads the same matrix
            slender::kernels::native_q8_0_sm60_pack(weights_, n_in_, n_out_, "output head");
#if !defined(SLENDER_HIP_GFX906)
        // Item D2: 2-stage 0-ULP exact Q8_0 bit-plane LM head (CUDA sm_75+ and HIP wave32 RDNA2/3/4, N=2048 or 2560).
        // Keeps `weights_` intact as standard GGUF Q8_0 so verify.cpp / mtp.cpp / dflash2.cpp stay compatible,
        // allocating only the 26 B/block hi_plane + scratch when >= 512 MiB VRAM headroom remains.
        {
            const char* bp_env = std::getenv("SLENDER_Q80_BP_HEAD");
            const bool bp_explicit = (bp_env != nullptr && bp_env[0] != '\0');
            const bool bp_wanted = bp_explicit ? (std::atoi(bp_env) != 0) : true;
            if (bp_wanted && type_ == 8 && host_ == nullptr && std::getenv("SLENDER_Q8_SM60") == nullptr &&
                slender::kernels::q80_bp_supported(n_in_, 1)) {
                cudaDeviceProp prop{};
                int dev = device_ >= 0 ? device_ : 0;
#if defined(SLENDER_USE_HIP)
                const bool arch_ok = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.warpSize == 32);
#else
                const bool arch_ok = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                                      (slender::cc_major_of(prop.major) * 10 + slender::cc_minor_of(prop.minor)) >= 75);
#endif
                if (!arch_ok) (void) cudaGetLastError();
                if (arch_ok) {
                    const size_t hi_b = slender::kernels::q80_bp_hi_bytes(n_in_, n_out_);
                    const size_t sc_b = slender::kernels::q80_bp_scratch_bytes(n_out_, slender::kernels::kQ80BpMaxCols);
                    const size_t xq_b = slender::kernels::native_q8_1_bytes(n_in_, slender::kernels::kQ80BpMaxCols);
                    const uint64_t need = (uint64_t) hi_b + (uint64_t) sc_b + (uint64_t) xq_b;
                    size_t free_b = 0, total_b = 0;
                    const bool have_free = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
                    // Only allocate the 393-492 MiB sidecar automatically on >= 22 GiB GPUs (or when explicitly
                    // requested via SLENDER_Q80_BP_HEAD=1) so 8/12/16 GB GPUs never lose expert cache slots.
                    const bool vram_ok = bp_explicit ? ((uint64_t) free_b > need + ((uint64_t) 512 << 20))
                                                     : ((uint64_t) total_b >= ((uint64_t) 22 << 30) &&
                                                        (uint64_t) free_b > need + ((uint64_t) 1024 << 20));
                    if (have_free && vram_ok) {
                        void* hi = nullptr;
                        void* sc = nullptr;
                        void* xq = nullptr;
                        if (cudaMalloc(&hi, hi_b) == cudaSuccess &&
                            cudaMalloc(&sc, sc_b) == cudaSuccess &&
                            cudaMalloc(&xq, xq_b) == cudaSuccess) {
                            try {
                                slender::kernels::q80_bp_pack_hi(weights_, hi, n_in_, n_out_, nullptr);
                                if (cudaDeviceSynchronize() == cudaSuccess) {
                                    bp_hi_ = hi;
                                    bp_scratch_ = sc;
                                    bp_xq_ = xq;
                                    bp_vram_bytes_ = need + slender::kernels::q80_bp_svd_vram_bytes(hi);
                                    const int s0_bits = slender::kernels::q80_bp_svd_rank(hi);
                                    std::fprintf(stderr,
                                                 "slenderengine: native head: 2-stage exact Q8_0 bit-plane ready "
                                                 "(N=%d, V=%d, %.1f MiB hi-plane, Stage-0 WHT=%db)\n",
                                                 n_in_, n_out_, (double) hi_b / 1048576.0, s0_bits);
                                } else {
                                    (void) cudaGetLastError();
                                    slender::kernels::q80_bp_release(hi);
                                    cudaFree(hi); cudaFree(sc); cudaFree(xq);
                                }
                            } catch (const std::exception&) {
                                (void) cudaGetLastError();
                                slender::kernels::q80_bp_release(hi);
                                cudaFree(hi); cudaFree(sc); cudaFree(xq);
                            }
                        } else {
                            (void) cudaGetLastError();
                            if (hi) cudaFree(hi);
                            if (sc) cudaFree(sc);
                            if (xq) cudaFree(xq);
                        }
                    } else {
                        (void) cudaGetLastError();
                        if (bp_env != nullptr && bp_env[0] == '1') {
                            std::fprintf(stderr,
                                         "slenderengine: native head: SLENDER_Q80_BP_HEAD=1 skipped (%.0f MiB free, needs %.0f MiB + 512 MiB headroom)\n",
                                         have_free ? (double) free_b / 1048576.0 : 0.0, (double) need / 1048576.0);
                        }
                    }
                }
            }
        }
#if !defined(SLENDER_USE_HIP)
        // Wave E2: 4-bit nibble-packed Q4_K (12) / Q5_K (13) / Q6_K (14) 2-stage exact bit-plane LM head on CUDA sm_80+.
        // Keeps q80_bitplane_head above intact for Q8_0 (8), and keeps weights_ intact as standard GGUF blocks.
        {
            const char* vh_env = std::getenv("SLENDER_VHEAD_BITPLANE");
            const bool vh_explicit = (vh_env != nullptr && vh_env[0] != '\0');
            if ((type_ == 12 || type_ == 13 || type_ == 14) && host_ == nullptr &&
                (vh_req || !(type_ == 14 && slender::kernels::native_q6_k_packed_enabled())) &&
                slender::kernels::vhead_bitplane_enabled() && n_in_ >= 256 && (n_in_ & 255) == 0) {
                const size_t vh_b = slender::kernels::vhead_bitplane_estimate_bytes(type_, n_in_, n_out_);
                const int max_cols = (std::max)(slender::kernels::kQ80BpMaxCols, slender::kernels::kVheadBpMaxT);
                const size_t xq_b = slender::kernels::native_q8_1_bytes(n_in_, max_cols);
                const uint64_t need = (uint64_t) vh_b + (uint64_t) xq_b;
                size_t free_b = 0, total_b = 0;
                const bool have_free = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
                const bool vram_ok = vh_explicit ? ((uint64_t) free_b > need + ((uint64_t) 512 << 20))
                                                 : ((uint64_t) total_b >= ((uint64_t) 22 << 30) &&
                                                    (uint64_t) free_b > need + ((uint64_t) 1024 << 20));
                if (have_free && vh_b > 0 && vram_ok) {
                    void* xq = nullptr;
                    if (cudaMalloc(&xq, xq_b) == cudaSuccess) {
                        auto* vh = slender::kernels::vhead_bitplane_create(type_, weights_, n_in_, n_out_);
                        if (vh != nullptr) {
                            vhead_bp_ = vh;
                            bp_xq_ = xq;
                            bp_vram_bytes_ = (uint64_t) slender::kernels::vhead_bitplane_bytes(vh) + (uint64_t) xq_b;
                            const char* tname = type_ == 12 ? "Q4_K" : type_ == 13 ? "Q5_K" : "Q6_K";
                            std::fprintf(stderr,
                                         "slenderengine: native head: 4-bit exact bit-plane LM head ready "
                                         "(%s, N=%d, V=%d, +%.1f MiB VRAM; SLENDER_VHEAD_BITPLANE=0 disables)\n",
                                         tname, n_in_, n_out_, (double) bp_vram_bytes_ / 1048576.0);
                        } else {
                            (void) cudaGetLastError();
                            cudaFree(xq);
                        }
                    } else {
                        (void) cudaGetLastError();
                    }
                } else {
                    (void) cudaGetLastError();
                    if (vh_env != nullptr && vh_env[0] == '1') {
                        std::fprintf(stderr,
                                     "slenderengine: native head: SLENDER_VHEAD_BITPLANE=1 skipped "
                                     "(%.0f MiB free, needs %.0f MiB + 512 MiB headroom)\n",
                                     have_free ? (double) free_b / 1048576.0 : 0.0, (double) need / 1048576.0);
                    }
                }
            }
        }
#endif
#endif
        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
}

bool NativeHead::to_host(std::string& err) {
    if (weights_ == nullptr || host_ != nullptr || bp_inplace_ || (type_ == 14 && slender::kernels::native_q6_k_packed_enabled()) || (type_ == 8 && std::getenv("SLENDER_Q8_SM60") != nullptr)) return false;   // (repacked in place: those stay in VRAM)
    { int d = 0; cudaDeviceProp pr{}; if (cudaGetDevice(&d) != cudaSuccess || cudaGetDeviceProperties(&pr, d) != cudaSuccess || !slender::spill_allowed(slender::kSpillMetalBuild, pr.integrated != 0)) { (void) cudaGetLastError(); return false; } }   // (Q6_K / Q8_0 may be repacked in place: those stay)
    if (vhead_bp_) { slender::kernels::vhead_bitplane_destroy(vhead_bp_); vhead_bp_ = nullptr; }
    if (bp_hi_) { slender::kernels::q80_bp_release(bp_hi_); cudaFree(bp_hi_); bp_hi_ = nullptr; }
    if (bp_scratch_) { cudaFree(bp_scratch_); bp_scratch_ = nullptr; }
    if (bp_xq_) { cudaFree(bp_xq_); bp_xq_ = nullptr; }
    bp_vram_bytes_ = 0;
    void* hp = nullptr;
    void* dp = nullptr;
    if (cudaHostAlloc(&hp, bytes_, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "native head: no pinned host memory for the head";
        return false;
    }
    if (cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess || cudaMemcpy(hp, weights_, bytes_, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFreeHost(hp);
        err = "native head: the head could not be moved to host memory";
        return false;
    }
    cudaFree(weights_);
    weights_ = dp;
    host_ = hp;
    return true;
}

namespace {
// SLENDER_DF2_ROOM_VERIFY: a checksum of the head's VRAM bytes (one pass over a host copy; opt-in, a byte check of the reload)
uint64_t device_sum(const void* d, uint64_t bytes) {
    std::vector<uint64_t> h((size_t) (bytes / 8));
    if (h.empty() || cudaMemcpy(h.data(), d, h.size() * 8, cudaMemcpyDeviceToHost) != cudaSuccess) { (void) cudaGetLastError(); return 0; }
    uint64_t a = 1469598103934665603ull, b = 0;
    for (size_t i = 0; i < h.size(); ++i) { a = (a ^ h[i]) * 1099511628211ull; b += h[i] * (2 * i + 1); }
    return a ^ (b << 1);
}
bool room_verify() {
    static const bool on = [] { const char* v = std::getenv("SLENDER_DF2_ROOM_VERIFY"); return v && v[0] == '1'; }();
    return on;
}
bool head_mmvq_il_on() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_MMVQ_IL");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}
bool keep_room_host_copy() {
    static const bool keep = [] {
        if (const char* v = std::getenv("SLENDER_KEEP_ROOM_HOST"); v != nullptr && v[0] != '\0')
            return std::atoi(v) != 0;
        const uint64_t ram = slender::platform::total_physical_memory();
        return !(ram > 0 && ram <= (36ull << 30));
    }();
    return keep;
}
}  // namespace

uint8_t* NativeHead::room_base() const {
    if (weights_ == nullptr || host_ != nullptr) return nullptr;
    if (!bp_inplace_ && shards_.empty()) return nullptr;
    if ((type_ == 14 && slender::kernels::native_q6_k_packed_enabled()) || (type_ == 8 && std::getenv("SLENDER_Q8_SM60") != nullptr)) return nullptr;   // repacked in place (non-bp)
    return (uint8_t*) weights_;
}

bool NativeHead::room_lend(std::string& err) {
    if (room_lent_) return true;
    if (room_base() == nullptr) { err = "native head room: the head is not VRAM-resident and lendable"; return false; }
    // the head's last kernels (decode, a window) are done before a prompt writes a byte into it
    if (cudaDeviceSynchronize() != cudaSuccess) { err = std::string("native head room: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    if (room_verify() && room_sum_ == 0) room_sum_ = device_sum(weights_, bytes_);
    if (bp_inplace_ && room_bp_host_ == nullptr) {
        void* hp = nullptr;
        if (cudaMallocHost(&hp, bytes_) == cudaSuccess) {
            room_bp_host_ = static_cast<uint8_t*>(hp);
            room_bp_pinned_ = true;
        } else {
            (void) cudaGetLastError();
            room_bp_host_ = static_cast<uint8_t*>(std::malloc(bytes_));
            room_bp_pinned_ = false;
        }
        if (room_bp_host_ == nullptr) {
            err = "native head room: no host RAM for bit-plane snapshot";
            return false;
        }
        if (cudaMemcpy(room_bp_host_, weights_, bytes_, cudaMemcpyDeviceToHost) != cudaSuccess) {
            if (room_bp_pinned_) cudaFreeHost(room_bp_host_);
            else std::free(room_bp_host_);
            room_bp_host_ = nullptr;
            room_bp_pinned_ = false;
            err = std::string("native head room: bit-plane snapshot failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    room_lent_ = true;
    return true;
}

bool NativeHead::room_reclaim(std::string& err) {
    if (!room_lent_) return true;
    const auto t0 = std::chrono::steady_clock::now();
    if (bp_inplace_) {
        if (room_bp_host_ == nullptr) {
            err = "native head room: missing bit-plane host snapshot";
            return false;
        }
        if (cudaMemcpy(weights_, room_bp_host_, bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = std::string("native head room: bit-plane restore failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = std::string("native head room: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (!keep_room_host_copy() && room_bp_host_ != nullptr) {
            if (room_bp_pinned_) cudaFreeHost(room_bp_host_);
            else std::free(room_bp_host_);
            room_bp_host_ = nullptr;
            room_bp_pinned_ = false;
        }
    } else {
        try {
            const slender::GgufModel model(shards_);
            size_t at = 0;
            const slender::TensorInfo* tensor = model.find("output.weight", &at);
            const slender::GgufFile& gguf = model.shard(at);
            if (tensor == nullptr || (int) tensor->type != type_) { err = "native head room: output.weight changed in the model file"; return false; }
            bool direct = false;
#if defined(_WIN32)
            direct = upload_direct(weights_, gguf.path(), gguf.data_start() + tensor->offset, bytes_);   // unbuffered: no page cache filled
#endif
            if (!direct && cudaMemcpy(weights_, gguf.tensor_data(*tensor), bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = std::string("native head room: the head's reload failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        } catch (const std::exception& e) {
            err = std::string("native head room: ") + e.what();
            return false;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) { err = std::string("native head room: ") + cudaGetErrorString(cudaGetLastError()); return false; }
        if (bp_hi_ != nullptr) {
            try {
                slender::kernels::q80_bp_pack_hi(weights_, bp_hi_, n_in_, n_out_, nullptr);
                if (cudaDeviceSynchronize() != cudaSuccess) {
                    err = std::string("native head room: bit-plane repack failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            } catch (const std::exception& e) {
                err = std::string("native head room: bit-plane repack failed: ") + e.what();
                return false;
            }
        }
    }
    room_lent_ = false;
    ms_room_reclaim += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (room_verify()) {
        const uint64_t now = device_sum(weights_, bytes_);
        std::fprintf(stderr, "slenderengine: native head room: SLENDER_DF2_ROOM_VERIFY: the reloaded head %s the head as loaded (%016llx)\n",
                     now == room_sum_ && now != 0 ? "matches" : "DOES NOT MATCH", (unsigned long long) now);
        if (now != room_sum_ || now == 0) { err = "native head room: the reloaded head differs from the one loaded"; return false; }
    }
    return true;
}

bool NativeHead::run(const float* mixed, float* logits, void* stream, std::string& err) const {
    if (!loaded() || !mixed || !logits || !stream) {
        err = "native head requires loaded weights, device buffers and an explicit stream";
        return false;
    }
    if (room_lent_) {
        err = "native head: run() while the head is lent to a prompt (SLENDER_DF2_ROOM_HEAD)";
        return false;
    }
    try {
        if (type_ == 30) {
            slender::kernels::bf16_gemv_fp32_mmvf(mixed, static_cast<const uint16_t*>(weights_), logits, n_in_, n_out_, stream);
        } else if (bp_inplace_) {
            slender::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, stream);
            slender::kernels::q80_bp_mmvq_inplace(weights_, scratch_, logits, n_in_, n_out_, 1, stream);
        } else if (head_mmvq_il_on() && slender::kernels::native_mmvq_il_supported(type_, 1, n_out_)) {
            // T == 1 reads plain q8_1 blocks directly from scratch_ (no interleave buffer needed; 0-ULP bitwise native_mmvq).
            slender::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, stream);
            slender::kernels::native_mmvq_il(type_, weights_, scratch_, scratch_, logits, n_in_, n_out_, 1, stream);
        } else if (type_ == 13) {
            slender::kernels::native_q5_k_f32(weights_, mixed, scratch_, logits, n_in_, n_out_, 1, stream);
        } else {
            slender::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, stream);
            slender::kernels::native_mmvq(type_, weights_, scratch_, logits, n_in_, n_out_, 1, stream);
        }
    } catch (const std::exception& error) {
        err = std::string("native head launch: ") + error.what();
        return false;
    }
    const cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) {
        err = std::string("native head launch: ") + cudaGetErrorString(status);
        return false;
    }
    return true;
}

void NativeHead::configure_bitplane_plan(int max_cols, int planned_wht_bits) noexcept {
    if (max_cols > 0) {
        const int clamped = (std::min)(max_cols, slender::kernels::kQ80BpMaxCols);
        if (bp_scratch_ == nullptr) {
            bp_max_cols_ = clamped;
        }
    }
    if (planned_wht_bits == 0 || planned_wht_bits == 2 || planned_wht_bits == 3) {
        bp_planned_wht_bits_ = planned_wht_bits;
    } else {
        bp_planned_wht_bits_ = -1;
    }
}

uint64_t NativeHead::estimate_inplace_bitplane_bytes(int max_cols, int wht_bits,
                                                     uint64_t* out_scratch_meta,
                                                     uint64_t* out_wht) const noexcept {
    if (out_scratch_meta) *out_scratch_meta = 0;
    if (out_wht) *out_wht = 0;
    if (!loaded() || host_ != nullptr || bp_inplace_ || type_ != 8 ||
        std::getenv("SLENDER_Q8_SM60") != nullptr ||
        !slender::kernels::q80_bp_supported(n_in_, 1)) {
        return 0;
    }
    const int mc = (max_cols > 0)
        ? (std::min)(max_cols, slender::kernels::kQ80BpMaxCols)
        : slender::kernels::kQ80BpMaxCols;
    const uint64_t sc_b = (uint64_t) slender::kernels::q80_bp_scratch_bytes(n_out_, mc);
    const uint64_t xq_b = (uint64_t) slender::kernels::native_q8_1_bytes(n_in_, mc);
    const uint64_t meta_b = (uint64_t) slender::kernels::q80_bp_meta_vram_bytes(n_out_);
    const uint64_t sm_b = sc_b + xq_b + meta_b;
    const uint64_t wht_b = (uint64_t) slender::kernels::q80_bp_wht_estimate_bytes(n_in_, n_out_, wht_bits);
    if (out_scratch_meta) *out_scratch_meta = sm_b;
    if (out_wht) *out_wht = wht_b;
    return sm_b + wht_b;
}

bool NativeHead::enable_bitplane_inplace(std::string& err) {
    if (!loaded() || host_ != nullptr || room_lent_) {
        err = "native head bitplane inplace: requires VRAM-resident unlent weights";
        return false;
    }
    if (bp_inplace_) return true;
    if (type_ != 8 || !slender::kernels::q80_bp_supported(n_in_, 1)) {
        err = "native head bitplane inplace: requires Q8_0 with N=2048 or N=2560";
        return false;
    }
    if (std::getenv("SLENDER_Q8_SM60") != nullptr) {
        err = "native head bitplane inplace: incompatible with SLENDER_Q8_SM60";
        return false;
    }
    const int alloc_cols = (bp_max_cols_ > 0 && bp_scratch_ == nullptr && bp_xq_ == nullptr)
        ? (std::min)(bp_max_cols_, slender::kernels::kQ80BpMaxCols)
        : slender::kernels::kQ80BpMaxCols;
    if (bp_scratch_ == nullptr && bp_xq_ == nullptr) {
        bp_max_cols_ = alloc_cols;
    } else if (bp_max_cols_ <= 0) {
        bp_max_cols_ = slender::kernels::kQ80BpMaxCols;
    }
    const size_t sc_b = slender::kernels::q80_bp_scratch_bytes(n_out_, alloc_cols);
    const size_t xq_b = slender::kernels::native_q8_1_bytes(n_in_, alloc_cols);
    if (bp_hi_ != nullptr) {
        slender::kernels::q80_bp_release(bp_hi_);
        cudaFree(bp_hi_);
        bp_hi_ = nullptr;
        bp_vram_bytes_ = (bp_scratch_ ? sc_b : 0) + (bp_xq_ ? xq_b : 0);
    }
    if (bp_scratch_ == nullptr && cudaMalloc(&bp_scratch_, sc_b) != cudaSuccess) {
        err = std::string("native head bitplane inplace: scratch alloc failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (bp_xq_ == nullptr && cudaMalloc(&bp_xq_, xq_b) != cudaSuccess) {
        err = std::string("native head bitplane inplace: xq alloc failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    try {
        slender::kernels::q80_bp_set_planned_wht_bits(bp_planned_wht_bits_);
        // Use a dedicated non-blocking stream so WHT build + bit-plane repack overlap cleanly with any
        // concurrent post-prefill async_lent H2D copies instead of stalling the whole device.
        cudaStream_t pack_stream = nullptr;
        const bool own_stream = (cudaStreamCreateWithFlags(&pack_stream, cudaStreamNonBlocking) == cudaSuccess);
        if (!own_stream) {
            (void) cudaGetLastError();
            pack_stream = nullptr;
        }
        struct StreamGuard {
            cudaStream_t s;
            bool own;
            ~StreamGuard() { if (own && s != nullptr) (void) cudaStreamDestroy(s); }
        } s_guard{pack_stream, own_stream};
        slender::kernels::q80_bp_pack_inplace(weights_, n_in_, n_out_, pack_stream);
        const cudaError_t sync_err = own_stream ? cudaStreamSynchronize(pack_stream) : cudaDeviceSynchronize();
        if (sync_err != cudaSuccess) {
            err = std::string("native head bitplane inplace: pack sync failed: ") + cudaGetErrorString(sync_err);
            return false;
        }
    } catch (const std::exception& e) {
        err = std::string("native head bitplane inplace: ") + e.what();
        return false;
    }
    bp_inplace_ = true;
    room_sum_ = 0;   // bytes in weights_ changed from raw Q8_0 to 4+2+2 bit-planes
    const uint64_t s0_b = (uint64_t) slender::kernels::q80_bp_svd_vram_bytes(weights_);
    const int s0_bits = slender::kernels::q80_bp_svd_rank(weights_);
    bp_vram_bytes_ = (uint64_t) sc_b + (uint64_t) xq_b + s0_b;
    std::fprintf(stderr,
                 "slenderengine: native head: Q8_0 bit-plane repacked IN PLACE (N=%d, V=%d, max_cols=%d, 0 extra weight VRAM, %.1f MiB scratch, Stage-0 WHT=%db [%.1f MiB])\n",
                 n_in_, n_out_, alloc_cols, (double) (sc_b + xq_b) / 1048576.0, s0_bits, (double) s0_b / 1048576.0);
    return true;
}

bool NativeHead::run_argmax_bitplane(const float* mixed, int ncols, int32_t* out_ids, float* out_logits,
                                     void* stream, std::string& err) const {
    if (!loaded() || !bitplane_ready() || !mixed || !out_ids || !stream) {
        err = "native head bitplane: requires loaded bit-plane head, device buffers, and an explicit stream";
        return false;
    }
    if (room_lent_) {
        err = "native head bitplane: called while head is lent to a prompt (SLENDER_DF2_ROOM_HEAD)";
        return false;
    }
    const bool ok_shape = (vhead_bp_ != nullptr)
                              ? (n_in_ >= 256 && (n_in_ & 255) == 0 && ncols >= 1 && ncols <= slender::kernels::kVheadBpMaxT)
                              : (slender::kernels::q80_bp_supported(n_in_, ncols) && (bp_max_cols_ <= 0 || ncols <= bp_max_cols_));
    if (!ok_shape) {
        err = "native head bitplane: unsupported ncols or n_in";
        return false;
    }
    try {
        slender::kernels::native_quantize_q8_1(mixed, bp_xq_, n_in_, ncols, stream);
    } catch (const std::exception& error) {
        err = std::string("native head bitplane quantize: ") + error.what();
        return false;
    }
    return run_argmax_bitplane_q8_1(bp_xq_, ncols, out_ids, out_logits, stream, err);
}

bool NativeHead::run_argmax_bitplane_q8_1(const void* x_q8_1, int ncols, int32_t* out_ids, float* out_logits,
                                          void* stream, std::string& err,
                                          uint32_t* out_nonfinite, int nonfinite_stride) const {
    if (!loaded() || !bitplane_ready() || !x_q8_1 || !out_ids || !stream) {
        err = "native head bitplane: requires loaded bit-plane head, device buffers, and an explicit stream";
        return false;
    }
    if (room_lent_) {
        err = "native head bitplane: called while head is lent to a prompt (SLENDER_DF2_ROOM_HEAD)";
        return false;
    }
    if (vhead_bp_ != nullptr) {
        if (n_in_ < 256 || (n_in_ & 255) != 0 || ncols < 1 || ncols > slender::kernels::kVheadBpMaxT) {
            err = "native head bitplane: unsupported ncols or n_in";
            return false;
        }
        uint32_t* nf_out = out_nonfinite;   // #879: explicit arg or the verifier's m_nf_ rows armed per thread
        int nf_stride = nonfinite_stride;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
        if (nf_out == nullptr) slender::kernels::q80_bp_get_thread_nonfinite(&nf_out, &nf_stride);
#endif
        if (!slender::kernels::vhead_bitplane_argmax(vhead_bp_, x_q8_1, ncols, out_ids, stream,
                                                    nf_out, nf_stride, out_logits)) {
            err = "native head bitplane launch: vhead_bitplane_argmax failed";
            return false;
        }
        return true;
    }
    if (!slender::kernels::q80_bp_supported(n_in_, ncols) ||
        (bp_max_cols_ > 0 && ncols > bp_max_cols_)) {
        err = "native head bitplane: unsupported ncols or n_in";
        return false;
    }
    try {
        if (bp_inplace_) {
            slender::kernels::q80_bp_argmax_inplace(weights_, x_q8_1, n_in_, n_out_, ncols, bp_scratch_,
                                                   out_ids, out_logits, stream, out_nonfinite, nonfinite_stride);
        } else {
            slender::kernels::q80_bp_argmax_with_q80(bp_hi_, weights_, x_q8_1, n_in_, n_out_, ncols, bp_scratch_,
                                                    out_ids, out_logits, stream, out_nonfinite, nonfinite_stride);
        }
    } catch (const std::exception& error) {
        err = std::string("native head bitplane launch: ") + error.what();
        return false;
    }
    const cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) {
        err = std::string("native head bitplane launch: ") + cudaGetErrorString(status);
        return false;
    }
    return true;
}

// ================================ plan v0.3 P6: THE NATIVE EMBEDDING ================================

namespace {
const NativeEmbed* g_embed = nullptr;
}
void set_native_embed(const NativeEmbed* e) { g_embed = e; }
const NativeEmbed* native_embed() { return g_embed; }

NativeEmbed::~NativeEmbed() {
    if (host_) cudaFreeHost(host_);
    else if (dev_) cudaFree(const_cast<void*>(dev_));   // the VRAM fallback below
}

bool NativeEmbed::load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, std::string& err) {
    try {
        const slender::GgufModel model(shards);
        // --embd-gguf's one-tensor file (tools/embd_bf16_pack.py) says "slender-embd": only its tensor is checked
        const slender::MetaValue* arch = model.meta().get("general.architecture");
        err = arch != nullptr && arch->s == "slender-embd" ? std::string() : slender::check_engine_architecture(model.meta());
        if (!err.empty()) { err = "native embedding: " + err; return false; }
        size_t at = 0;
        const slender::TensorInfo* t = model.find("token_embd.weight", &at);
        const slender::GgufFile& gguf = model.shard(at);
        if (!t || t->shape.size() != 2 || t->shape[0] != (uint64_t) n_embd || t->shape[1] != (uint64_t) n_vocab ||
            !slender::kernels::embed_type_supported((int) t->type) || n_embd % 256) {
            err = "native embedding: token_embd.weight is absent, of another shape, or of a type without a GPU "
                  "dequantizer";
            return false;
        }
        row_ = slender::kernels::iq_row_bytes((int) t->type, n_embd);
        bytes_ = (uint64_t) row_ * (uint64_t) n_vocab;
        // the table is copied out of the mapping below: a truncated shard must be an error, not a read past EOF
        if (!model.in_bounds(*t, at) || slender::tensor_payload_bytes(*t) != bytes_) {
            err = "native embedding: token_embd.weight's payload is truncated or not " + std::to_string(bytes_) +
                  " B (" + gguf.path() + ")";
            bytes_ = 0;
            return false;
        }
        // SLENDER_EMBED_VRAM=1: the table in the current device's VRAM instead of mapped host memory. The same
        // bytes, read by the same gather kernels through dev_ (bitwise the same rows); what changes is where a
        // prompt's scattered row reads go: over a PCIe Gen2 x4 link they cost more than the table's size in VRAM
        // is worth. Taken only with the table plus 512 MiB free; otherwise, or when the upload fails, the mapped
        // placement below is used as before (and the fallback is said).
        if (const char* ev = std::getenv("SLENDER_EMBED_VRAM"); ev != nullptr && ev[0] == '1') {
            size_t free_b = 0, total_b = 0;
            const bool have_free = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
            void* d = nullptr;
            if (have_free && (uint64_t) free_b > bytes_ + ((uint64_t) 512 << 20) &&
                cudaMalloc(&d, bytes_) == cudaSuccess) {
                slender::platform::advise_willneed(gguf.tensor_data(*t), bytes_);
                if (cudaMemcpy(d, gguf.tensor_data(*t), bytes_, cudaMemcpyHostToDevice) == cudaSuccess) {
                    std::fprintf(stderr, "slenderengine: native embedding: SLENDER_EMBED_VRAM=1: %llu MiB placed in VRAM "
                                         "(%llu MiB were free)\n",
                                 (unsigned long long) (bytes_ >> 20), (unsigned long long) (free_b >> 20));
                    dev_ = d;   // host_ stays null: the destructor frees dev_
                    type_ = (int) t->type;
                    n_embd_ = n_embd;
                    n_vocab_ = n_vocab;
                    return true;
                }
                (void) cudaFree(d);
            }
            (void) cudaGetLastError();
            std::fprintf(stderr, "slenderengine: native embedding: SLENDER_EMBED_VRAM=1 not taken (%llu MiB free, the table "
                                 "needs %llu MiB plus 512 MiB): kept in mapped host memory\n",
                         (unsigned long long) (have_free ? free_b >> 20 : 0), (unsigned long long) (bytes_ >> 20));
        }
        cudaError_t host_err = cudaHostAlloc(&host_, bytes_, cudaHostAllocMapped | cudaHostAllocPortable);
        if (host_err != cudaSuccess) {
            // Under WSL2 the driver's pinned/mapped host budget (~1 GiB) can be spent by the GPU contexts
            // themselves (three cards). The table is only gathered from, so keep it in the current device's VRAM
            // instead: it costs its size there and reads faster than over PCIe.
            cudaGetLastError();
            host_ = nullptr;
            void* d = nullptr;
            slender::platform::advise_willneed(gguf.tensor_data(*t), bytes_);
            if (cudaMalloc(&d, bytes_) != cudaSuccess ||
                cudaMemcpy(d, gguf.tensor_data(*t), bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
                if (d) cudaFree(d);
                cudaGetLastError();
                err = "native embedding: cannot pin " + std::to_string(bytes_ >> 20) + " MiB: " +
                      cudaGetErrorString(host_err) + ", nor place it in VRAM";
                return false;
            }
            std::fprintf(stderr, "slenderengine: native embedding: cannot pin %llu MiB, kept in VRAM instead\n",
                         (unsigned long long) (bytes_ >> 20));
            dev_ = d;
        } else {
            const bool direct_ok = head_fast_load() &&
                                   read_direct_to_host(host_, gguf.path(), gguf.data_start() + t->offset, bytes_);
            if (!direct_ok) {
                slender::platform::advise_willneed(gguf.tensor_data(*t), bytes_);
                std::memcpy(host_, gguf.tensor_data(*t), bytes_);
            }
            void* d = nullptr;
#if defined(SLENDER_USE_HIP)
            // #325: the Windows HIP stack can refuse the device alias of a mapped allocation (and, when it gives
            // one, it is the host address itself - unified addressing; kernels read it correctly there, a
            // device-to-device copy into it does not land: tests/hip/mapped_alias). The table is only gathered from,
            // so without an alias it goes into VRAM like the unpinnable case above, instead of failing the start.
            if (cudaHostGetDevicePointer(&d, host_, 0) != cudaSuccess || d == nullptr) {
                cudaGetLastError();
                d = nullptr;
                if (cudaMalloc(&d, bytes_) != cudaSuccess ||
                    cudaMemcpy(d, host_, bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
                    if (d) cudaFree(d);
                    cudaGetLastError();
                    err = "native embedding: no device alias for the mapped table, and no VRAM to copy it into";
                    return false;
                }
                cudaFreeHost(host_);   // the destructor frees dev_ when host_ is null
                host_ = nullptr;
                std::fprintf(stderr, "slenderengine: native embedding: no device alias for the mapped table, kept in VRAM\n");
            }
#else
            if (cudaHostGetDevicePointer(&d, host_, 0) != cudaSuccess) {
                err = "native embedding: no device alias for the mapped table";
                return false;
            }
#endif
            dev_ = d;
        }
        type_ = (int) t->type;
        n_embd_ = n_embd;
        n_vocab_ = n_vocab;
        return true;
    } catch (const std::exception& e) {
        err = std::string("native embedding: ") + e.what();
        return false;
    }
}

void NativeEmbed::gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const {
    slender::kernels::iq_embed_rows(type_, dev_, row_, tokens, n_tok, n_embd_, out, stream);
}

void NativeEmbed::gather_one(int64_t token, float* out, void* stream) const {
    slender::kernels::iq_dequant_f32(type_, (const uint8_t*) dev_ + (size_t) token * row_, n_embd_, out, stream);
}

}  // namespace slender::core
