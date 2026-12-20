#include "slender/core/native_dense.hpp"
#include <cstdlib>
#include "slender/core/weights.hpp"
#include "slender/artifact/gguf_reader.hpp"
#include "slender/kernels/fused_gr.hpp"
#include "slender/kernels/gfx_arch.hpp"
#if defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
#include "slender/kernels/hip_hc_q8.hpp"
#endif
#include "slender/kernels/native_mmvq.hpp"
#include "slender/platform/memory.hpp"
#include "slender/platform/slender_env.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <set>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

namespace slender::core {
namespace {
// `load` makes one cudaMalloc per projection matrix, and the driver backs each call with 2 MiB granules
// (measured on the RTX 5060: 300 buffers of 6.73 MiB asked 2019 MiB and cost 2400).  So a stage's real
// footprint is the granule-rounded sum, not the payload sum.  This rule - a granule for every matrix of a
// MiB or more, the payload for the rest - prices the iq3_s pack's 300 matrices at 2255 MiB where they
// really take 2238 (+0.8%).  It over-prices, which is the safe side.  (Pricing every matrix at a granule is
// far worse, 2378 MiB: the driver packs the sub-MiB matrices into the slack of the rounded ones.)
constexpr uint64_t kAllocGranule = 2ull << 20;
constexpr uint64_t kSmallAlloc = 1ull << 20;
uint64_t alloc_bytes(uint64_t bytes) {
    return bytes < kSmallAlloc ? bytes : (bytes + kAllocGranule - 1) / kAllocGranule * kAllocGranule;
}
int g_layer_lb = -1, g_layer_le = -1;   // set_layer_range; -1: every layer
bool in_range(const std::string& name) {
    if (g_layer_lb < 0 || name.rfind("blk.", 0) != 0) return true;
    const int l = std::atoi(name.c_str() + 4);
    return l >= g_layer_lb && l < g_layer_le;
}
// S23 experiment (SLENDER_HC_Q8=1): the hyper-connection projections' Q8_0 bytes for the verify read
std::atomic<bool> g_hc_q8_auto{false};   // set_hc_q8_auto; used when SLENDER_HC_Q8 is unset / auto
bool hc_q8_env() {
    // SLENDER_HC_Q8: 1 = on (the GGUF's own Q8_0 projections, or - a bf16 pack - a Q8_0 copy quantized at load); 0 = off;
    // unset / auto = g_hc_q8_auto (default false on CUDA; caller may enable on <= 12 GB GPUs), or on for HIP gfx12 (RDNA4)
    // unless SLENDER_GFX12_DEFAULTS=0 and gfx1151 (Strix Halo, SLENDER_HC_Q8=0 turns it off)
    const char* v = std::getenv("SLENDER_HC_Q8");
    if (v != nullptr && v[0] == '1') return true;
    if (v != nullptr && v[0] != '\0' && std::strcmp(v, "auto") != 0) return false;
    if (g_hc_q8_auto.load(std::memory_order_relaxed)) return true;
#if defined(SLENDER_USE_HIP)
    static const bool hip_auto = [] {
        {   // Strix Halo (gfx1151): on by default (decode +9.5%, json/code/tool/chat/agent +7.9..+10.7%); the answers differ in
            // near-tie tokens by about the size of the engine's own CPU-vs-GPU expert rounding (docs/AMD_HIP.md);
            // SLENDER_HC_Q8=0 keeps the bf16 read
            int dev1151 = 0;
            cudaDeviceProp p1151;
            const bool g1151 = cudaGetDevice(&dev1151) == cudaSuccess && cudaGetDeviceProperties(&p1151, dev1151) == cudaSuccess &&
                               slender::kernels::gfx_arch_is_gfx1151(p1151.gcnArchName);
            (void) cudaGetLastError();
            if (g1151) {
                std::fprintf(stderr, "slenderengine: Strix Halo (gfx1151): 8-bit hyper-connection weights are on (decode about 9%% faster, "
                                     "answers can differ in near-tie tokens); SLENDER_HC_Q8=0 keeps the bf16 read\n");
                return true;
            }
        }
        const char* d103 = std::getenv("SLENDER_GFX103_DEFAULTS");
        const bool g103_allow = !(d103 != nullptr && d103[0] == '0');
        const char* d = std::getenv("SLENDER_GFX12_DEFAULTS");
        const bool g12_allow = !(d != nullptr && d[0] == '0');
        int dev = 0;
        cudaDeviceProp p;
        const bool got_prop = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        (void) cudaGetLastError();
        if (!got_prop) return false;
        if (g103_allow && std::strncmp(p.gcnArchName, "gfx103", 6) == 0) {
            std::fprintf(stderr, "slenderengine: gfx103 (RDNA2): 8-bit hyper-connection weights are on (frees ~335 MiB VRAM for expert cache & accelerates decode); SLENDER_HC_Q8=0 keeps the bf16 read\n");
            return true;
        }
        const bool g12 = g12_allow && slender::kernels::gfx_arch_is_gfx12(p.gcnArchName);
        if (g12) std::fprintf(stderr, "slenderengine: gfx12 (RDNA4): the hyper-connection projections are read as Q8_0 (quantized at load, "
                                      "decode faster, answers differ slightly); SLENDER_HC_Q8=0 keeps the bf16 read\n");
        return g12;
    }();
    return hip_auto;
#else
    return false;
#endif
}
bool hc_q8_inject_env() {
    static const bool on = [] { const char* v = std::getenv("SLENDER_HC_Q8_INJECT"); return v != nullptr && v[0] == '1'; }();
    return on;
}
bool hc_q8_name(const std::string& name) {
    if (name == "output_hc_down.weight" || name == "output_hc_up.weight") return true;   // S25: the final mixer too
    if (name.rfind("blk.", 0) != 0) return false;
    static const char* suffixes[] = {".hc_attn_down.weight", ".hc_attn_up.weight", ".hc_attn_inject.weight",
                                     ".hc_ffn_down.weight", ".hc_ffn_up.weight", ".hc_ffn_inject.weight"};
    for (const char* suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
}
// S25: the GGUF keeps the inject rows as F32 - quantized here to Q8_0 (ggml's reference rounding) so the Q8_0 read
// covers every hc projection
uint16_t half_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {                                   // subnormal or zero
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const uint32_t shift = (uint32_t) (14 - e);
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return (uint16_t) (sign | h);
    }
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    uint32_t h = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) (sign | h);
}
std::vector<uint8_t> q8_0_of(const float* x, uint64_t n) {
    std::vector<uint8_t> out((size_t) (n / 32 * 34));
    for (uint64_t b = 0; b < n / 32; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = (std::max)(amax, std::fabs(x[b * 32 + j]));
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t* o = out.data() + b * 34;
        const uint16_t hb = half_bits(d);
        std::memcpy(o, &hb, 2);
        for (int j = 0; j < 32; ++j) o[2 + j] = (uint8_t) (int8_t) std::lround(x[b * 32 + j] * id);
    }
    return out;
}
// A bf16 matrix (the pack file's values) as Q8_0, ggml's reference rounding; the blocks are independent, so a few threads
std::vector<uint8_t> q8_0_of_bf16(const uint16_t* x, uint64_t n) {
    std::vector<uint8_t> out((size_t) (n / 32 * 34));
    const uint64_t nb = n / 32;
    auto work = [&](uint64_t b0, uint64_t b1) {
        for (uint64_t b = b0; b < b1; ++b) {
            float v[32], amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const uint32_t u = (uint32_t) x[b * 32 + j] << 16;
                std::memcpy(&v[j], &u, 4);
                amax = (std::max)(amax, std::fabs(v[j]));
            }
            const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            uint8_t* o = out.data() + b * 34;
            const uint16_t hb = half_bits(d);
            std::memcpy(o, &hb, 2);
            for (int j = 0; j < 32; ++j) o[2 + j] = (uint8_t) (int8_t) std::lround(v[j] * id);
        }
    };
    const unsigned nt = (std::min)(8u, (std::max)(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < nt; ++i) pool.emplace_back(work, nb * i / nt, nb * (i + 1) / nt);
    for (auto& th : pool) th.join();
    return out;
}
int64_t trunk_layers_from_gguf(const slender::GgufFile& gguf) {
    const auto* arch = gguf.get("general.architecture");
    if (!arch || arch->s.empty()) return -1;
    const std::string p = arch->s + ".";
    const auto* bc = gguf.get(p + "block_count");
    const auto* nextn = gguf.get(p + "nextn_predict_layers");
    if (!bc || !nextn || !bc->is_num() || !nextn->is_num()) return -1;
    const int64_t total = (int64_t) bc->u;
    const int64_t nm = (int64_t) nextn->u;
    if (nm > 0 && total > nm) return total - nm;
    return -1;
}
int64_t blk_layer_of(const std::string& name) {
    if (name.rfind("blk.", 0) != 0) return -1;
    char* end = nullptr;
    const long l = std::strtol(name.c_str() + 4, &end, 10);
    if (end == name.c_str() + 4 || *end != '.' || l < 0) return -1;
    return (int64_t) l;
}
bool is_mtp_layer(const std::string& name, int64_t trunk_layers) {
    if (trunk_layers < 0) return false;
    const int64_t l = blk_layer_of(name);
    return l >= trunk_layers;
}
bool split_qkv_gate_names(const std::string& name, std::string& qkv_name, std::string& gate_name) {
    static constexpr const char kSuffix[] = ".attn_qkv_gate.weight";
    static constexpr size_t kSuffixLen = sizeof(kSuffix) - 1;
    if (name.rfind("blk.", 0) != 0 || !name.ends_with(kSuffix)) return false;
    const std::string prefix = name.substr(0, name.size() - kSuffixLen);
    qkv_name = prefix + ".attn_qkv.weight";
    gate_name = prefix + ".attn_gate.weight";
    return true;
}
bool split_hc_down_inject_names(const std::string& name, std::string& down_name, std::string& inject_name) {
    if (name.rfind("blk.", 0) != 0) return false;
    static constexpr const char kAttn[] = ".hc_attn_down_inject.weight";
    static constexpr const char kFfn[] = ".hc_ffn_down_inject.weight";
    if (name.ends_with(kAttn)) {
        const std::string prefix = name.substr(0, name.size() - (sizeof(kAttn) - 1));
        down_name = prefix + ".hc_attn_down.weight";
        inject_name = prefix + ".hc_attn_inject.weight";
        return true;
    }
    if (name.ends_with(kFfn)) {
        const std::string prefix = name.substr(0, name.size() - (sizeof(kFfn) - 1));
        down_name = prefix + ".hc_ffn_down.weight";
        inject_name = prefix + ".hc_ffn_inject.weight";
        return true;
    }
    return false;
}
bool eligible(const slender::TensorInfo& tensor, bool include_ple_key) {
    const auto& name = tensor.name;
    if (name.rfind("blk.", 0) != 0) return false;
    // Match the native PLE kernel: Q2_0, IQ3_XXS, IQ4_XS, Q8_0, Q5_K, Q6_K, Q4_K, Q3_K, IQ3_S and IQ4_NL.
    // Other keys retain the packed BF16 fallback.
    if (name == "blk.1.ple_key.weight")
        return include_ple_key &&
               (tensor.type == 42 || tensor.type == 18 || tensor.type == 23 || tensor.type == 8 ||
                tensor.type == 13 || tensor.type == 14 || tensor.type == 12 || tensor.type == 11 ||
                tensor.type == 21 || tensor.type == 20);
    static const char* suffixes[] = {".attn_qkv_gate.weight", ".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight",
        ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
        ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight"};
    for (const char* suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
}
// #4741: a native-eligible projection a pack keeps unquantized (BF16, GGUF type 30; Heretic v2 IQ4_NL has its layer-0 attn_gate so)
// has no native kernel.  Its siblings are Q8_0, so it is served as Q8_0 made from the file's BF16 values (ggml's rounding), and
// the dispatchers that need a native projection find one.  The pack's BF16 copy stays where it is.
bool bf16_as_q8_0_slice(const slender::TensorInfo& tensor, const WeightRef& ref) {
    return tensor.type == 30 && tensor.name != "blk.1.ple_key.weight" && tensor.shape.size() == 2 &&
           !ref.quantized() && ref.kind == WeightKind::Bf16InF32 &&
           ref.ne0 > 0 && ref.ne0 <= INT_MAX && ref.ne1 > 0 && ref.ne1 <= INT_MAX && ref.ne0 % 32 == 0 &&
           tensor.shape[0] == (uint64_t) ref.ne0;
}
bool bf16_as_q8_0(const slender::TensorInfo& tensor, const WeightRef& ref) {
    return bf16_as_q8_0_slice(tensor, ref) && tensor.shape[1] == (uint64_t) ref.ne1;
}
// SLENDER_DENSE_ARENA (default ON on CUDA and HIP): the matrices are carved from one allocation instead of one
// cudaMalloc each, so the 2 MiB granule rounding above is paid once, not per matrix.  The bytes, their 256-byte
// alignment (cudaMalloc's) and every kernel are unchanged; only the addresses differ.  The arenas' ranges are kept
// here so that no carved pointer is ever handed to cudaFree.
bool dense_arena_env() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_DENSE_ARENA");
        if (v != nullptr && v[0] != '\0' && std::strcmp(v, "auto") != 0) return v[0] == '1';
        return true;
    }();
    return on;
}
constexpr uint64_t kArenaAlign = 256;
uint64_t arena_round(uint64_t b) { return (b + kArenaAlign - 1) / kArenaAlign * kArenaAlign; }
std::mutex g_arena_mu;
std::vector<std::pair<uintptr_t, uintptr_t>> g_arenas;   // [lo, hi) of every live arena
bool in_arena(const void* p) {
    std::lock_guard<std::mutex> lk(g_arena_mu);
    const uintptr_t a = (uintptr_t) p;
    for (const auto& r : g_arenas) if (a >= r.first && a < r.second) return true;
    return false;
}
struct DeviceFree { void operator()(void* p) const { if (p && !in_arena(p)) cudaFree(p); } };
using DevicePtr = std::unique_ptr<void, DeviceFree>;
struct Pending {
    WeightRef* ref;
    int type;
    uint64_t bytes;
    DevicePtr data;
    DevicePtr packed;   // SLENDER_Q8_PACKED=1 copy, or null
    bool allow_soa = false;
};

bool dense_fast_load() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_DENSE_FAST_LOAD");
        return v == nullptr || v[0] == '\0' ? true : std::atoi(v) != 0;
    }();
    return on;
}

// Per-shard unbuffered / pread file reader for NativeDense::load.
// Windows: FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED avoids standby-list pollution and serial handle locks.
// POSIX: shared-fd pread avoids single-threaded mmap minor-fault overhead across worker threads.
struct ShardDirectReader {
#if defined(_WIN32)
    static constexpr uint64_t kSector = 4096;
    static constexpr uint64_t kBounceBytes = 4ull << 20;
#endif

    struct ThreadState {
#if defined(_WIN32)
        HANDLE ev = nullptr;
        uint8_t* bounce = nullptr;
        ThreadState() {
            ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            bounce = (uint8_t*) VirtualAlloc(nullptr, (SIZE_T) kBounceBytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        }
        ~ThreadState() {
            if (bounce != nullptr) VirtualFree(bounce, 0, MEM_RELEASE);
            if (ev != nullptr) CloseHandle(ev);
        }
        ThreadState(const ThreadState&) = delete;
        ThreadState& operator=(const ThreadState&) = delete;
#endif
    };

#if defined(_WIN32)
    std::vector<HANDLE> handles;
#else
    std::vector<int> fds;
#endif
    std::vector<uint64_t> sizes;

    ~ShardDirectReader() {
#if defined(_WIN32)
        for (HANDLE h : handles)
            if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
#else
        for (int fd : fds)
            if (fd >= 0) ::close(fd);
#endif
    }

    void open_shards(const std::vector<std::unique_ptr<slender::GgufFile>>& gguf_shards) {
        sizes.resize(gguf_shards.size(), 0);
#if defined(_WIN32)
        handles.assign(gguf_shards.size(), INVALID_HANDLE_VALUE);
        for (size_t i = 0; i < gguf_shards.size(); ++i) {
            const std::string& path = gguf_shards[i]->path();
            sizes[i] = gguf_shards[i]->file_size();
            if (path.empty() || sizes[i] == 0) continue;
            const int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
            if (wlen <= 0) continue;
            std::wstring wpath((size_t) wlen, L'\0');
            MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);
            handles[i] = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                     FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        }
#else
        fds.assign(gguf_shards.size(), -1);
        for (size_t i = 0; i < gguf_shards.size(); ++i) {
            const std::string& path = gguf_shards[i]->path();
            sizes[i] = gguf_shards[i]->file_size();
            if (path.empty() || sizes[i] == 0) continue;
            fds[i] = ::open(path.c_str(), O_RDONLY);
        }
#endif
    }

    bool has(int shard_idx) const {
        if (shard_idx < 0) return false;
        const size_t i = (size_t) shard_idx;
#if defined(_WIN32)
        return i < handles.size() && handles[i] != INVALID_HANDLE_VALUE;
#else
        return i < fds.size() && fds[i] >= 0;
#endif
    }

    bool read_at(int shard_idx, uint64_t file_off, uint8_t* dst, uint64_t bytes, ThreadState& ts) const {
        if (bytes == 0) return true;
        if (!has(shard_idx) || dst == nullptr) return false;
        const size_t i = (size_t) shard_idx;
        if (file_off > sizes[i] || bytes > sizes[i] - file_off) return false;
#if defined(_WIN32)
        if (ts.ev == nullptr) return false;
        const HANDLE h = handles[i];
        const uint64_t end = file_off + bytes;
        const bool aligned = (file_off % kSector == 0) && (((uintptr_t) dst) % kSector == 0) && (bytes % kSector == 0);
        auto read_ov = [&](uint64_t off, uint8_t* out, uint64_t len, DWORD& got) -> bool {
            ResetEvent(ts.ev);
            OVERLAPPED ov = {};
            ov.Offset = (DWORD) (off & 0xffffffffu);
            ov.OffsetHigh = (DWORD) (off >> 32);
            ov.hEvent = ts.ev;
            if (!ReadFile(h, out, (DWORD) len, nullptr, &ov)) {
                const DWORD err_code = GetLastError();
                if (err_code != ERROR_IO_PENDING) return false;
            }
            got = 0;
            return GetOverlappedResult(h, &ov, &got, TRUE) != 0;
        };
        if (aligned) {
            for (uint64_t done = 0; done < bytes;) {
                const uint64_t n = (std::min<uint64_t>)(kBounceBytes, bytes - done);
                DWORD got = 0;
                if (!read_ov(file_off + done, dst + done, n, got) || got != (DWORD) n) return false;
                done += n;
            }
            return true;
        }
        if (ts.bounce == nullptr) return false;
        const uint64_t a0 = file_off & ~(kSector - 1);
        const uint64_t a1 = (end + kSector - 1) & ~(kSector - 1);
        for (uint64_t cur = a0; cur < end; cur += kBounceBytes) {
            const uint64_t n = (std::min<uint64_t>)(kBounceBytes, a1 - cur);
            DWORD got = 0;
            if (!read_ov(cur, ts.bounce, n, got) || cur + (uint64_t) got < (std::min<uint64_t>)(cur + n, end))
                return false;
            const uint64_t s = (std::max<uint64_t>)(cur, file_off);
            const uint64_t e = (std::min<uint64_t>)(cur + n, end);
            if (e > s) std::memcpy(dst + (s - file_off), ts.bounce + (s - cur), (size_t) (e - s));
        }
        return true;
#else
        (void) ts;
        const int fd = fds[i];
        uint64_t done = 0;
        while (done < bytes) {
            const size_t want = (size_t) (std::min<uint64_t>)(bytes - done, 1ull << 30);
            const ssize_t got = ::pread(fd, dst + done, want, (off_t) (file_off + done));
            if (got < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (got == 0) return false;
            done += (uint64_t) got;
        }
        return true;
#endif
    }
};

struct ArenaCopyItem {
    uint64_t dst_off;
    int shard_idx;
    uint64_t file_off;
    const uint8_t* mmap_src;
    uint64_t bytes;
};

// Double-buffered pinned staging + multi-threaded direct/pread reader + async H2D upload.
// Falls back cleanly to pageable staging + sync cudaMemcpy when pinned alloc is unavailable or on Metal.
bool upload_arena_fast(void* arena_base, const std::vector<ArenaCopyItem>& items, const ShardDirectReader& reader,
                       std::string& err, const char* label) {
    if (items.empty()) return true;
    uint64_t max_item = 0;
    uint64_t total_span = 0;
    for (const auto& sc : items) {
        max_item = (std::max)(max_item, sc.bytes);
        total_span = (std::max)(total_span, sc.dst_off + sc.bytes);
    }
    if (total_span > items.front().dst_off) total_span -= items.front().dst_off;
    constexpr uint64_t kMaxStageChunk = 16ull << 20;
    uint64_t chunk_cap = (std::min<uint64_t>)(kMaxStageChunk, (std::max<uint64_t>)(max_item, total_span));
    chunk_cap = (std::max<uint64_t>)(4096ull, (chunk_cap + 4095ull) & ~4095ull);

    struct StageCtx {
        cudaStream_t st = nullptr;
        uint8_t* pin[2] = {nullptr, nullptr};
        cudaEvent_t ev[2] = {nullptr, nullptr};
        bool pinned = false;
        ~StageCtx() {
            if (st != nullptr) {
                (void) cudaStreamSynchronize(st);
                (void) cudaStreamDestroy(st);
            }
            for (int b = 0; b < 2; ++b) {
                if (ev[b] != nullptr) (void) cudaEventDestroy(ev[b]);
                if (pin[b] != nullptr) (void) cudaFreeHost(pin[b]);
            }
        }
    } ctx;

#if !defined(SLENDER_GPU_METAL)
    if (dense_fast_load() && cudaStreamCreateWithFlags(&ctx.st, cudaStreamNonBlocking) == cudaSuccess) {
        bool ok_pin = true;
        for (int b = 0; b < 2 && ok_pin; ++b) {
            if (cudaHostAlloc((void**) &ctx.pin[b], (size_t) chunk_cap, cudaHostAllocPortable) != cudaSuccess ||
                cudaEventCreateWithFlags(&ctx.ev[b], cudaEventDisableTiming) != cudaSuccess) {
                ok_pin = false;
            }
        }
        if (ok_pin) {
            ctx.pinned = true;
        } else {
            (void) cudaGetLastError();
            for (int b = 0; b < 2; ++b) {
                if (ctx.ev[b] != nullptr) { (void) cudaEventDestroy(ctx.ev[b]); ctx.ev[b] = nullptr; }
                if (ctx.pin[b] != nullptr) { (void) cudaFreeHost(ctx.pin[b]); ctx.pin[b] = nullptr; }
            }
            (void) cudaStreamDestroy(ctx.st);
            ctx.st = nullptr;
        }
    } else if (dense_fast_load()) {
        (void) cudaGetLastError();
    }
#endif

    std::vector<uint8_t> page_stage(ctx.pinned ? 0 : (size_t) chunk_cap);
    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned nt = (std::min)(8u, (std::max)(4u, hw > 0 ? hw / 2u : 4u));

    // Persistent worker team for this arena upload so threads & per-thread Win32 bounce buffers are created once.
    struct Team {
        std::mutex mu;
        std::condition_variable cv_work;
        std::condition_variable cv_done;
        std::function<void(unsigned, ShardDirectReader::ThreadState&)> job;
        uint64_t gen = 0;
        unsigned remaining = 0;
        bool stop = false;
        std::vector<std::thread> workers;
        ShardDirectReader::ThreadState main_ts;

        explicit Team(unsigned n_threads) {
            workers.reserve(n_threads > 1 ? n_threads - 1 : 0);
            for (unsigned tid = 1; tid < n_threads; ++tid) {
                workers.emplace_back([this, tid]() {
                    ShardDirectReader::ThreadState ts;
                    uint64_t my_gen = 0;
                    for (;;) {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [&] { return stop || gen != my_gen; });
                        if (stop) return;
                        my_gen = gen;
                        lk.unlock();
                        job(tid, ts);
                        lk.lock();
                        if (--remaining == 0) cv_done.notify_one();
                    }
                });
            }
        }
        ~Team() {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_work.notify_all();
            for (auto& th : workers) th.join();
        }
        void run(std::function<void(unsigned, ShardDirectReader::ThreadState&)> fn) {
            if (workers.empty()) {
                fn(0, main_ts);
                return;
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                job = std::move(fn);
                remaining = (unsigned) workers.size();
                ++gen;
            }
            cv_work.notify_all();
            job(0, main_ts);
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&] { return remaining == 0; });
        }
    } team(nt);

    auto read_range = [&](int shard_idx, uint64_t file_off, const uint8_t* mmap_src, uint8_t* dst, uint64_t bytes,
                          ShardDirectReader::ThreadState& ts) {
        if (bytes == 0) return;
        if (!reader.read_at(shard_idx, file_off, dst, bytes, ts)) {
            std::memcpy(dst, mmap_src, (size_t) bytes);
        }
    };

    int b = 0;
    bool ev_live[2] = {false, false};
    auto acquire_stage = [&]() -> uint8_t* {
        if (!ctx.pinned) return page_stage.data();
        if (ev_live[b]) {
            const cudaError_t ce = cudaEventSynchronize(ctx.ev[b]);
            if (ce != cudaSuccess) {
                err = std::string(label) + ": " + cudaGetErrorString(ce);
                return nullptr;
            }
        }
        return ctx.pin[b];
    };
    auto submit_stage = [&](uint64_t dst_off, const uint8_t* src, uint64_t n_bytes) -> bool {
        if (ctx.pinned) {
            const cudaError_t ce = cudaMemcpyAsync((uint8_t*) arena_base + dst_off, src, (size_t) n_bytes,
                                                   cudaMemcpyHostToDevice, ctx.st);
            if (ce != cudaSuccess) {
                err = std::string(label) + ": " + cudaGetErrorString(ce);
                return false;
            }
            const cudaError_t ee = cudaEventRecord(ctx.ev[b], ctx.st);
            if (ee != cudaSuccess) {
                err = std::string(label) + ": " + cudaGetErrorString(ee);
                return false;
            }
            ev_live[b] = true;
            b ^= 1;
            return true;
        }
        const cudaError_t ce = cudaMemcpy((uint8_t*) arena_base + dst_off, src, (size_t) n_bytes,
                                          cudaMemcpyHostToDevice);
        if (ce != cudaSuccess) {
            err = std::string(label) + ": " + cudaGetErrorString(ce);
            return false;
        }
        return true;
    };

    size_t i = 0;
    while (i < items.size()) {
        const auto& first = items[i];
        if (first.bytes > chunk_cap) {
            for (uint64_t sub = 0; sub < first.bytes; sub += chunk_cap) {
                const uint64_t sub_n = (std::min<uint64_t>)(chunk_cap, first.bytes - sub);
                uint8_t* stage_ptr = acquire_stage();
                if (stage_ptr == nullptr) return false;
                const uint64_t slice = (((sub_n + nt - 1) / nt) + 4095ull) & ~4095ull;
                team.run([&](unsigned tid, ShardDirectReader::ThreadState& ts) {
                    const uint64_t rel0 = (uint64_t) tid * slice;
                    if (rel0 >= sub_n) return;
                    const uint64_t rel1 = (std::min<uint64_t>)(sub_n, rel0 + slice);
                    read_range(first.shard_idx, first.file_off + sub + rel0, first.mmap_src + sub + rel0,
                               stage_ptr + rel0, rel1 - rel0, ts);
                });
                if (!submit_stage(first.dst_off + sub, stage_ptr, sub_n)) return false;
            }
            ++i;
            continue;
        }
        const uint64_t chunk_base = first.dst_off;
        size_t j = i + 1;
        while (j < items.size()) {
            const uint64_t next_end = items[j].dst_off + items[j].bytes;
            if (items[j].dst_off < chunk_base || next_end - chunk_base > chunk_cap) break;
            ++j;
        }
        const uint64_t span = items[j - 1].dst_off + items[j - 1].bytes - chunk_base;
        uint8_t* stage_ptr = acquire_stage();
        if (stage_ptr == nullptr) return false;
        if (j - i == 1) {
            if (first.bytes >= (1ull << 20)) {
                const uint64_t slice = (((first.bytes + nt - 1) / nt) + 4095ull) & ~4095ull;
                team.run([&](unsigned tid, ShardDirectReader::ThreadState& ts) {
                    const uint64_t rel0 = (uint64_t) tid * slice;
                    if (rel0 >= first.bytes) return;
                    const uint64_t rel1 = (std::min<uint64_t>)(first.bytes, rel0 + slice);
                    read_range(first.shard_idx, first.file_off + rel0, first.mmap_src + rel0,
                               stage_ptr + rel0, rel1 - rel0, ts);
                });
            } else {
                read_range(first.shard_idx, first.file_off, first.mmap_src, stage_ptr, first.bytes, team.main_ts);
            }
        } else {
            std::atomic<size_t> next_sc{i};
            team.run([&](unsigned, ShardDirectReader::ThreadState& ts) {
                for (size_t idx; (idx = next_sc.fetch_add(1, std::memory_order_relaxed)) < j;) {
                    const auto& sc = items[idx];
                    const uint64_t rel = sc.dst_off - chunk_base;
                    read_range(sc.shard_idx, sc.file_off, sc.mmap_src, stage_ptr + rel, sc.bytes, ts);
                    if (idx + 1 < j) {
                        const uint64_t gap_start = rel + sc.bytes;
                        const uint64_t gap_end = items[idx + 1].dst_off - chunk_base;
                        if (gap_end > gap_start)
                            std::memset(stage_ptr + gap_start, 0, (size_t) (gap_end - gap_start));
                    }
                }
            });
        }
        if (!submit_stage(chunk_base, stage_ptr, span)) return false;
        i = j;
    }

    if (ctx.pinned) {
        const cudaError_t ce = cudaStreamSynchronize(ctx.st);
        if (ce != cudaSuccess) {
            err = std::string(label) + ": " + cudaGetErrorString(ce);
            return false;
        }
    }
    return true;
}
}

bool NativeDense::served_names(const std::vector<std::string>& shards, bool include_ple_key,
                               std::set<std::string>& out, std::string& err) {
    try {
        int64_t trunk_layers = -1;
        for (const auto& path : shards) {
            slender::GgufFile gguf(path);
            if (trunk_layers < 0) trunk_layers = trunk_layers_from_gguf(gguf);
            for (const auto& tensor : gguf.tensors()) {
                if (is_mtp_layer(tensor.name, trunk_layers)) continue;
                if (eligible(tensor, include_ple_key) && slender::kernels::native_mmvq_supported(tensor.type) &&
                    tensor.shape.size() == 2) {
                    std::string qkv_name, gate_name;
                    if (split_qkv_gate_names(tensor.name, qkv_name, gate_name)) {
                        out.insert(qkv_name);
                        out.insert(gate_name);
                    } else {
                        out.insert(tensor.name);
                    }
                }
            }
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

void NativeDense::set_layer_range(int lb, int le) { g_layer_lb = lb; g_layer_le = le; }
// The byte walk `load` does for the layers [lb, le), without the allocations: the same filters in the same order,
// reading the GGUF headers and the canonical table only, so it needs no device.  A later stage's projections are not
// on the card when the split search prices that stage, and `load` runs one cudaMalloc per matrix (#1238).  The two
// have to stay in step.  A repeated name is skipped rather than refused (`load` refuses it).
bool NativeDense::weight_bytes_for(const std::vector<std::string>& shards, WeightTable& table, bool include_ple_key,
                                   int64_t lb, int64_t le, uint64_t& out, std::string& err) {
    out = 0;
    try {
        std::set<std::string> seen;
        const bool use_arena = dense_arena_env();
        uint64_t total = 0;
        uint64_t arena_total = 0;
        int64_t trunk_layers = -1;
        for (const auto& path : shards) {
            slender::GgufFile gguf(path);
            if (trunk_layers < 0) trunk_layers = trunk_layers_from_gguf(gguf);
            for (const auto& tensor : gguf.tensors()) {
                if (!eligible(tensor, include_ple_key)) continue;
                if (is_mtp_layer(tensor.name, trunk_layers)) continue;
                if (tensor.name.rfind("blk.", 0) == 0) {
                    const long l = std::strtol(tensor.name.c_str() + 4, nullptr, 10);
                    if (l < lb || l >= le) continue;
                }
                std::string qkv_name, gate_name;
                if (split_qkv_gate_names(tensor.name, qkv_name, gate_name)) {
                    const bool ins_a = seen.insert(qkv_name).second;
                    const bool ins_b = seen.insert(gate_name).second;
                    if (!ins_a || !ins_b) continue;
                    auto fa = table.table_.find(qkv_name);
                    if (fa == table.table_.end()) {
                        err = "native dense: tensor absent from canonical table: " + qkv_name;
                        return false;
                    }
                    auto fb = table.table_.find(gate_name);
                    if (fb == table.table_.end()) {
                        err = "native dense: tensor absent from canonical table: " + gate_name;
                        return false;
                    }
                    const auto& ref_a = fa->second;
                    const auto& ref_b = fb->second;
                    if (bf16_as_q8_0_slice(tensor, ref_a) && bf16_as_q8_0_slice(tensor, ref_b) &&
                        tensor.shape[1] == (uint64_t) ref_a.ne1 + (uint64_t) ref_b.ne1) {
                        total += alloc_bytes((uint64_t) ref_a.ne0 / 32 * 34 * (uint64_t) ref_a.ne1);
                        total += alloc_bytes((uint64_t) ref_b.ne0 / 32 * 34 * (uint64_t) ref_b.ne1);
                        continue;
                    }
                    if (!slender::kernels::native_mmvq_supported(tensor.type)) continue;
                    if (!ref_a.quantized() || !ref_b.quantized() || tensor.shape.size() != 2 ||
                        ref_a.ne0 <= 0 || ref_a.ne0 > INT_MAX || ref_a.ne1 <= 0 || ref_a.ne1 > INT_MAX ||
                        ref_b.ne0 <= 0 || ref_b.ne0 > INT_MAX || ref_b.ne1 <= 0 || ref_b.ne1 > INT_MAX ||
                        tensor.shape[0] != (uint64_t) ref_a.ne0 || tensor.shape[0] != (uint64_t) ref_b.ne0 ||
                        tensor.shape[1] != (uint64_t) ref_a.ne1 + (uint64_t) ref_b.ne1) {
                        err = "native dense: incompatible matrix " + tensor.name;
                        return false;
                    }
                    const uint64_t ba = slender::kernels::native_mmvq_weight_bytes(tensor.type, (int) ref_a.ne0, (int) ref_a.ne1);
                    const uint64_t bb = slender::kernels::native_mmvq_weight_bytes(tensor.type, (int) ref_b.ne0, (int) ref_b.ne1);
                    if (use_arena) {
                        arena_total += arena_round(ba) + arena_round(bb);
                    } else {
                        total += alloc_bytes(ba) + alloc_bytes(bb);
                    }
                    continue;
                }
                if (!seen.insert(tensor.name).second) continue;
                auto found = table.table_.find(tensor.name);
                if (found == table.table_.end()) {
                    err = "native dense: tensor absent from canonical table: " + tensor.name;
                    return false;
                }
                const auto& ref = found->second;
                if (bf16_as_q8_0(tensor, ref)) {   // #4741
                    total += alloc_bytes((uint64_t) ref.ne0 / 32 * 34 * (uint64_t) ref.ne1);
                    continue;
                }
                if (!slender::kernels::native_mmvq_supported(tensor.type)) continue;
                if (tensor.name == "blk.1.ple_key.weight" && !ref.quantized()) continue;
                if (!ref.quantized() || tensor.shape.size() != 2 ||
                    ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 || ref.ne1 > INT_MAX ||
                    tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1) {
                    err = "native dense: incompatible matrix " + tensor.name;
                    return false;
                }
                const uint64_t b = slender::kernels::native_mmvq_weight_bytes(tensor.type, (int) ref.ne0, (int) ref.ne1);
                if (use_arena) {
                    arena_total += arena_round(b);
                } else {
                    total += alloc_bytes(b);
                }
            }
        }
        if (arena_total > 0) {
            total += (arena_total + kAllocGranule - 1) / kAllocGranule * kAllocGranule;
        }
        out = total;
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}
bool NativeDense::keep_unquantized_ple_key(const std::string& pack_dir, std::set<std::string>& skip,
                                           std::string& err) {
    const std::string key = "blk.1.ple_key.weight";
    if (!skip.count(key)) return true;
    int code_bits = -1;
    if (!WeightTable::index_code_bits(pack_dir, key, code_bits, err)) return false;
    if (code_bits == 0) skip.erase(key);
    return true;
}

// SLENDER_HC_Q8 without a bf16 copy: the dequantization scratches of `hc_bf16_view`, per device.
// Wave 6 W6-B: allocated lazily on first actual fallback call (on sm_80+ with SLENDER_HC_Q8_TC=1, prefill
// uses Q8_0 Tensor Core GEMM directly and Verifier decode reads Q8_0 natively, saving ~16 MiB upfront VRAM).
static std::mutex g_hc_scratch_mu;
static void* g_hc_scratch[64][2][2] = {};         // [device][class][slot]
static uint64_t g_hc_scratch_bytes[64][2][2] = {};
static uint64_t g_hc_scratch_hint[64] = {};       // max bf16 matrix bytes seen on device at load
static std::vector<std::pair<const NativeDense*, int>> g_hc_owners;
static cudaEvent_t g_hc_ev[64][2] = {};           // [device][slot]: the prompt path's last reader of the slot
static bool g_hc_ev_set[64][2] = {};

NativeDense::~NativeDense() {
    {
        std::lock_guard<std::mutex> lk(g_hc_scratch_mu);
        std::vector<int> released_devs;
        for (auto it = g_hc_owners.begin(); it != g_hc_owners.end();) {
            if (it->first == this) {
                released_devs.push_back(it->second);
                it = g_hc_owners.erase(it);
            } else {
                ++it;
            }
        }
        for (int dev : released_devs) {
            bool still_owned = false;
            for (const auto& kv : g_hc_owners)
                if (kv.second == dev) { still_owned = true; break; }
            if (!still_owned && dev >= 0 && dev < 64) {
                int prev_dev = -1;
                const bool restore_dev = cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != dev;
                if (!restore_dev || cudaSetDevice(dev) == cudaSuccess) {
                    for (int c = 0; c < 2; ++c)
                        for (int i = 0; i < 2; ++i) {
                            if (g_hc_scratch[dev][c][i] != nullptr) {
                                cudaFree(g_hc_scratch[dev][c][i]);
                                g_hc_scratch[dev][c][i] = nullptr;
                                g_hc_scratch_bytes[dev][c][i] = 0;
                            }
                        }
                    if (restore_dev) (void) cudaSetDevice(prev_dev);
                }
                g_hc_scratch_hint[dev] = 0;
                g_hc_ev_set[dev][0] = false;
                g_hc_ev_set[dev][1] = false;
            }
        }
    }
    for (const void* p : packed_keys_) slender::kernels::native_q8_0_packed_unregister(p);
    if (scratch_) cudaFree(scratch_);
    for (void* p : weights_) if (!in_arena(p)) cudaFree(p);
    if (arena_ != nullptr) {
        {
            std::lock_guard<std::mutex> lk(g_arena_mu);
            g_arenas.erase(std::remove(g_arenas.begin(), g_arenas.end(),
                                       std::make_pair((uintptr_t) arena_, (uintptr_t) arena_ + (uintptr_t) arena_bytes_)), g_arenas.end());
        }
        cudaFree(arena_);
    }
    if (hc_arena_ != nullptr) {
        {
            std::lock_guard<std::mutex> lk(g_arena_mu);
            g_arenas.erase(std::remove(g_arenas.begin(), g_arenas.end(),
                                       std::make_pair((uintptr_t) hc_arena_, (uintptr_t) hc_arena_ + (uintptr_t) hc_arena_bytes_)), g_arenas.end());
        }
        cudaFree(hc_arena_);
    }
}

bool NativeDense::load(const std::vector<std::string>& shards, WeightTable& table, std::string& err,
                       bool include_ple_key, int64_t layer_lo, int64_t layer_hi) {
    int64_t trunk_layers = -1;
    auto outside = [&](const std::string& name) {   // a blk.<l>. tensor of another stage's layers or in-file MTP
        if (is_mtp_layer(name, trunk_layers)) return true;
        if (layer_hi < 0 || name.rfind("blk.", 0) != 0) return false;
        const long l = std::strtol(name.c_str() + 4, nullptr, 10);
        return l < layer_lo || l >= layer_hi;
    };
    if (scratch_ || arena_ || hc_arena_ || !weights_.empty()) { err = "native dense: already loaded"; return false; }
    if (shards.empty()) { err = "native dense: at least one GGUF shard is required"; return false; }
    try {
        std::vector<WeightRef*> hc_published;
        std::vector<void**> hc_scratch_published;
        bool committed = false;
        struct RollbackGuard {
            NativeDense* self;
            std::vector<WeightRef*>& hc_pub;
            std::vector<void**>& scratch_pub;
            bool& committed;
            ~RollbackGuard() {
                if (committed) return;
                for (WeightRef* r : hc_pub) r->hc_q8 = nullptr;
                for (void** s : scratch_pub) *s = nullptr;
                for (void* p : self->weights_) if (!in_arena(p)) cudaFree(p);
                self->weights_.clear();
                if (self->arena_ != nullptr) {
                    {
                        std::lock_guard<std::mutex> lk(g_arena_mu);
                        g_arenas.erase(std::remove(g_arenas.begin(), g_arenas.end(),
                                                   std::make_pair((uintptr_t) self->arena_, (uintptr_t) self->arena_ + (uintptr_t) self->arena_bytes_)), g_arenas.end());
                    }
                    cudaFree(self->arena_);
                    self->arena_ = nullptr;
                    self->arena_bytes_ = 0;
                }
                if (self->hc_arena_ != nullptr) {
                    {
                        std::lock_guard<std::mutex> lk(g_arena_mu);
                        g_arenas.erase(std::remove(g_arenas.begin(), g_arenas.end(),
                                                   std::make_pair((uintptr_t) self->hc_arena_, (uintptr_t) self->hc_arena_ + (uintptr_t) self->hc_arena_bytes_)), g_arenas.end());
                    }
                    cudaFree(self->hc_arena_);
                    self->hc_arena_ = nullptr;
                    self->hc_arena_bytes_ = 0;
                }
            }
        } rollback{this, hc_published, hc_scratch_published, committed};
        std::vector<Pending> pending;
        std::set<std::string> seen;
        int max_in = 0;
        uint64_t total = 0, hc_q8_bytes = 0, allocated = 0;
        uint64_t split_count = 0, split_tensors = 0;
        std::set<uint64_t> split_numbers;
        bool have_architecture = false;
        const bool want_dense_arena = dense_arena_env();
        const bool want_hc_q8 = hc_q8_env();
        // Open and parse all GGUF shards ONCE (shared across arena sizing pre-pass and upload pass).
        std::vector<std::unique_ptr<slender::GgufFile>> gguf_shards;
        gguf_shards.reserve(shards.size());
        for (const auto& path : shards) {
            gguf_shards.push_back(std::make_unique<slender::GgufFile>(path));
        }
        ShardDirectReader direct_reader;
        if (dense_fast_load()) {
            direct_reader.open_shards(gguf_shards);
        }
        // Contiguous arena pre-pass:
        // - SLENDER_DENSE_ARENA (default ON on CUDA): exact sum of arena_round(bytes) for every plain native matrix,
        //   carved from one cudaMalloc `arena_` so the 2 MiB granule rounding is paid once instead of per matrix.
        // - SLENDER_HC_Q8: exact sum of arena_round(bytes) across all GGUF hc_q8 matrices (split + individual),
        //   all BF16-pack quantized hc_q8 matrices, and the 4 hc_bf16_view dequant scratches, carved from one
        //   contiguous `hc_arena_`. Any matrix that would not fit falls back to its own cudaMalloc safely.
        uint64_t arena_off = 0, arena_payload = 0, arena_granules = 0;
        uint64_t hc_arena_off = 0, hc_arena_payload = 0, hc_arena_granules = 0;
        if (want_dense_arena || want_hc_q8) {
            std::set<std::string> pre_seen;
            std::set<std::string> hc_pre_seen;
            uint64_t need = 0;
            uint64_t hc_need = 0;
            const bool q8_inject = hc_q8_inject_env();
            for (size_t si = 0; si < gguf_shards.size(); ++si) {
                const slender::GgufFile& gguf = *gguf_shards[si];
                if (trunk_layers < 0) trunk_layers = trunk_layers_from_gguf(gguf);
                if (want_dense_arena) {
                    for (const auto& tensor : gguf.tensors()) {
                        if (!eligible(tensor, include_ple_key) || outside(tensor.name)) continue;
                        if (!in_range(tensor.name) && tensor.name.find("ple") == std::string::npos) continue;
                        std::string qkv_name, gate_name;
                        if (split_qkv_gate_names(tensor.name, qkv_name, gate_name)) {
                            const bool ins_a = pre_seen.insert(qkv_name).second;
                            const bool ins_b = pre_seen.insert(gate_name).second;
                            if (!ins_a || !ins_b) continue;
                            auto fa = table.table_.find(qkv_name);
                            auto fb = table.table_.find(gate_name);
                            if (fa == table.table_.end() || fb == table.table_.end()) continue;
                            const auto& ref_a = fa->second;
                            const auto& ref_b = fb->second;
                            if (ref_a.native_data || ref_b.native_data) continue;
                            if (bf16_as_q8_0_slice(tensor, ref_a) && bf16_as_q8_0_slice(tensor, ref_b) &&
                                tensor.shape[1] == (uint64_t) ref_a.ne1 + (uint64_t) ref_b.ne1) continue;
                            if (!slender::kernels::native_mmvq_supported(tensor.type)) continue;
                            if (!ref_a.quantized() || !ref_b.quantized() || tensor.shape.size() != 2 ||
                                ref_a.ne0 <= 0 || ref_a.ne0 > INT_MAX || ref_a.ne1 <= 0 || ref_a.ne1 > INT_MAX ||
                                ref_b.ne0 <= 0 || ref_b.ne0 > INT_MAX || ref_b.ne1 <= 0 || ref_b.ne1 > INT_MAX ||
                                tensor.shape[0] != (uint64_t) ref_a.ne0 || tensor.shape[0] != (uint64_t) ref_b.ne0 ||
                                tensor.shape[1] != (uint64_t) ref_a.ne1 + (uint64_t) ref_b.ne1) continue;
                            const uint64_t ba = slender::kernels::native_mmvq_weight_bytes(tensor.type, (int) ref_a.ne0, (int) ref_a.ne1);
                            const uint64_t bb = slender::kernels::native_mmvq_weight_bytes(tensor.type, (int) ref_b.ne0, (int) ref_b.ne1);
                            need += arena_round(ba) + arena_round(bb);
                            arena_granules += alloc_bytes(ba) + alloc_bytes(bb);
                            continue;
                        }
                        if (!pre_seen.insert(tensor.name).second) continue;
                        auto found = table.table_.find(tensor.name);
                        if (found == table.table_.end()) continue;
                        const auto& ref = found->second;
                        if (ref.native_data || bf16_as_q8_0(tensor, ref)) continue;
                        if (!slender::kernels::native_mmvq_supported(tensor.type)) continue;
                        if (tensor.name == "blk.1.ple_key.weight" && !ref.quantized()) continue;
                        if (!ref.quantized() || tensor.shape.size() != 2 || ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 || ref.ne1 > INT_MAX ||
                            tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1) continue;
                        const uint64_t b = slender::kernels::native_mmvq_weight_bytes(tensor.type, (int) ref.ne0, (int) ref.ne1);
                        need += arena_round(b);
                        arena_granules += alloc_bytes(b);
                    }
                }
                if (want_hc_q8) {
                    for (const auto& tensor : gguf.tensors()) {
                        if (outside(tensor.name) || !in_range(tensor.name)) continue;
                        std::string down_name, inject_name;
                        if (split_hc_down_inject_names(tensor.name, down_name, inject_name)) {
                            if (tensor.type != 8 || tensor.shape.size() != 2) continue;
                            auto fd = table.table_.find(down_name);
                            auto fi = table.table_.find(inject_name);
                            if (fd == table.table_.end() || fi == table.table_.end()) continue;
                            const auto& ref_down = fd->second;
                            const auto& ref_inject = fi->second;
                            if (ref_down.ne0 <= 0 || ref_down.ne1 <= 0 || ref_inject.ne0 <= 0 || ref_inject.ne1 <= 0 ||
                                tensor.shape[0] != (uint64_t) ref_down.ne0 || tensor.shape[0] != (uint64_t) ref_inject.ne0 ||
                                tensor.shape[1] != (uint64_t) ref_down.ne1 + (uint64_t) ref_inject.ne1 ||
                                ref_down.ne0 % 32 != 0) continue;
                            const uint64_t bytes_down = (uint64_t) ref_down.ne0 / 32 * 34 * (uint64_t) ref_down.ne1;
                            const uint64_t bytes_inject = (uint64_t) ref_inject.ne0 / 32 * 34 * (uint64_t) ref_inject.ne1;
                            if (ref_down.hc_q8 == nullptr && hc_pre_seen.insert(down_name).second) {
                                hc_need += arena_round(bytes_down);
                                hc_arena_granules += alloc_bytes(bytes_down);
                            }
                            if (ref_inject.hc_q8 == nullptr && hc_pre_seen.insert(inject_name).second) {
                                hc_need += arena_round(bytes_inject);
                                hc_arena_granules += alloc_bytes(bytes_inject);
                            }
                            continue;
                        }
                        const bool f32_inject = q8_inject && tensor.type == 0 && tensor.name.ends_with("_inject.weight");
                        if ((tensor.type != 8 && !f32_inject) || !hc_q8_name(tensor.name) || tensor.shape.size() != 2) continue;
                        auto found = table.table_.find(tensor.name);
                        if (found == table.table_.end() || found->second.hc_q8 != nullptr) continue;
                        const auto& ref = found->second;
                        if (ref.ne0 <= 0 || ref.ne1 <= 0 ||
                            tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1 ||
                            ref.ne0 % 32 != 0) continue;
                        if (!hc_pre_seen.insert(tensor.name).second) continue;
                        const uint64_t bytes = (uint64_t) ref.ne0 / 32 * 34 * (uint64_t) ref.ne1;
                        hc_need += arena_round(bytes);
                        hc_arena_granules += alloc_bytes(bytes);
                    }
                }
            }
            if (want_dense_arena && need > 0) {
                if (cudaMalloc(&arena_, need) == cudaSuccess) {
                    arena_bytes_ = need;
                    std::lock_guard<std::mutex> lk(g_arena_mu);
                    g_arenas.emplace_back((uintptr_t) arena_, (uintptr_t) arena_ + (uintptr_t) need);
                } else {
                    (void) cudaGetLastError();
                    arena_ = nullptr;
                    std::fprintf(stderr, "native dense: SLENDER_DENSE_ARENA: one %.1f MiB allocation failed; one per matrix as before\n",
                                 (double) need / 1048576.0);
                }
            }
            if (want_hc_q8) {
                for (const auto& [name, ref] : table.table_) {
                    if (ref.hc_q8 != nullptr || hc_pre_seen.count(name) || name.rfind("blk.", 0) != 0 || outside(name) || !in_range(name) ||
                        !hc_q8_name(name) || !(name.ends_with("_down.weight") || name.ends_with("_up.weight"))) continue;
                    const bool skipped = ref.data == nullptr;
                    if (skipped && ref.resident) continue;
                    if (ref.ne0 <= 0 || ref.ne1 <= 0 || ref.ne0 % 32 != 0 || ref.elements != ref.ne0 * ref.ne1 ||
                        (!skipped && ref.bytes != (uint64_t) ref.elements * 2)) continue;
                    const uint64_t bytes = (uint64_t) ref.elements / 32 * 34;
                    hc_pre_seen.insert(name);
                    hc_need += arena_round(bytes);
                    hc_arena_granules += alloc_bytes(bytes);
                }
                // Wave 6 W6-B: hc_bf16_view dequant scratches are allocated lazily on demand (not carved upfront).
                if (hc_need > 0) {
                    if (cudaMalloc(&hc_arena_, hc_need) == cudaSuccess) {
                        hc_arena_bytes_ = hc_need;
                        std::lock_guard<std::mutex> lk(g_arena_mu);
                        g_arenas.emplace_back((uintptr_t) hc_arena_, (uintptr_t) hc_arena_ + (uintptr_t) hc_need);
                    } else {
                        (void) cudaGetLastError();
                        hc_arena_ = nullptr;
                        std::fprintf(stderr, "native dense: hc_q8 arena: one %.1f MiB allocation failed; one per matrix as before\n",
                                     (double) hc_need / 1048576.0);
                    }
                }
            }
        }
        std::vector<ArenaCopyItem> shard_copies;
        std::vector<ArenaCopyItem> hc_copies;
        auto alloc_hc_buf = [&](uint64_t bytes, bool& carved, cudaError_t& status) -> DevicePtr {
            void* raw = nullptr;
            carved = hc_arena_ != nullptr && hc_arena_off + arena_round(bytes) <= hc_arena_bytes_;
            status = cudaSuccess;
            if (carved) {
                raw = (uint8_t*) hc_arena_ + hc_arena_off;
                hc_arena_off += arena_round(bytes);
                hc_arena_payload += bytes;
            } else {
                status = cudaMalloc(&raw, bytes);
            }
            return DevicePtr(raw);
        };
        auto upload_hc_q8 = [&](WeightRef& ref, const std::string& label, const uint8_t* src_ptr, int shard_idx,
                                uint64_t file_off, uint64_t bytes) -> bool {
            if (ref.hc_q8 != nullptr) return true;
            bool carved = false;
            cudaError_t st = cudaSuccess;
            const uint64_t my_off = hc_arena_off;
            DevicePtr p = alloc_hc_buf(bytes, carved, st);
            if (st == cudaSuccess) {
                if (carved && shard_idx >= 0) {
                    hc_copies.push_back({my_off, shard_idx, file_off, src_ptr, bytes});
                } else {
                    st = cudaMemcpy(p.get(), src_ptr, bytes, cudaMemcpyHostToDevice);
                }
            }
            if (st != cudaSuccess) {
                err = "native dense (SLENDER_HC_Q8) upload " + label; return false;
            }
            ref.hc_q8 = p.get();
            hc_published.push_back(&ref);
            weights_.push_back(p.release());
            hc_q8_bytes += bytes;
            if (!carved) allocated += alloc_bytes(bytes);
            return true;
        };
        auto upload_bf16_as_q8_0_slice = [&](WeightRef& ref, const std::string& label, const uint16_t* src_ptr) -> bool {
            const uint64_t n = (uint64_t) ref.ne0 * (uint64_t) ref.ne1;
            const std::vector<uint8_t> q8 = q8_0_of_bf16(src_ptr, n);
            void* allocation = nullptr;
            auto status = cudaMalloc(&allocation, q8.size());
            DevicePtr data(allocation);
            if (status == cudaSuccess) status = cudaMemcpy(data.get(), q8.data(), q8.size(), cudaMemcpyHostToDevice);
            if (status != cudaSuccess) {
                err = "native dense upload " + label + ": " + cudaGetErrorString(status); return false;
            }
            max_in = (std::max)(max_in, (int) ref.ne0);
            total += q8.size();
            allocated += alloc_bytes(q8.size());
            std::fprintf(stderr, "native dense: %s is BF16 in the file: served as Q8_0 like its siblings (#4741)\n",
                         label.c_str());
            const bool allow_soa = (label != "blk.1.ple_key.weight") &&
                                   (label.find("_shexp.weight") == std::string::npos);
            pending.push_back(Pending{&ref, 8, (uint64_t) q8.size(), std::move(data), DevicePtr(), allow_soa});
            return true;
        };
        auto upload_native_slice = [&](WeightRef& ref, const std::string& label, const uint8_t* src_ptr, int shard_idx,
                                       uint64_t file_off, uint32_t tensor_type) -> bool {
            const auto bytes = slender::kernels::native_mmvq_weight_bytes(tensor_type, (int) ref.ne0, (int) ref.ne1);
            void* allocation = nullptr;
            const bool carved = arena_ != nullptr && arena_off + arena_round(bytes) <= arena_bytes_;
            cudaError_t status = cudaSuccess;
            if (carved) {
                const uint64_t my_off = arena_off;
                allocation = (uint8_t*) arena_ + my_off;
                arena_off += arena_round(bytes);
                arena_payload += bytes;
                shard_copies.push_back({my_off, shard_idx, file_off, src_ptr, bytes});
            } else {
                status = cudaMalloc(&allocation, bytes);
                if (status == cudaSuccess)
                    status = cudaMemcpy(allocation, src_ptr, bytes, cudaMemcpyHostToDevice);
            }
            DevicePtr data(allocation);
            if (status != cudaSuccess) {
                err = "native dense upload " + label + ": " + cudaGetErrorString(status); return false;
            }
            max_in = (std::max)(max_in, (int) ref.ne0);
            total += bytes;
            if (!carved) allocated += alloc_bytes(bytes);
            // SLENDER_Q8_PACKED=1: a second, packed copy of an eligible Q8_0 matrix for the decode MMVQ (the GGUF
            // copy stays: the prompt path's GEMMs read it).
            DevicePtr packed;
            if (tensor_type == 8 && label != "blk.1.ple_key.weight" &&   // the PLE has its own kernel
                slender::kernels::native_q8_0_packed_enabled() &&
                slender::kernels::native_q8_0_packed_eligible((int) ref.ne0, (int) ref.ne1)) {
                std::vector<uint8_t> host(bytes);
                slender::kernels::native_q8_0_pack_host(src_ptr, host.data(), (int) ref.ne0, (int) ref.ne1);
                void* packed_allocation = nullptr;
                auto packed_status = cudaMalloc(&packed_allocation, bytes);
                packed.reset(packed_allocation);
                if (packed_status == cudaSuccess)
                    packed_status = cudaMemcpy(packed.get(), host.data(), bytes, cudaMemcpyHostToDevice);
                if (packed_status != cudaSuccess) {
                    err = "native dense packed upload " + label + ": " + cudaGetErrorString(packed_status);
                    return false;
                }
            }
            const bool allow_soa = (tensor_type == 8) &&
                                   (label != "blk.1.ple_key.weight") &&
                                   (label.find("_shexp.weight") == std::string::npos);
            pending.push_back(Pending{&ref, (int) tensor_type, bytes, std::move(data), std::move(packed), allow_soa});
            return true;
        };
        for (size_t si = 0; si < gguf_shards.size(); ++si) {
            const slender::GgufFile& gguf = *gguf_shards[si];
            const int shard_idx = (int) si;
            if (trunk_layers < 0) trunk_layers = trunk_layers_from_gguf(gguf);
            const auto* count = gguf.get("split.count");
            const auto* number = gguf.get("split.no");
            const auto* tensors = gguf.get("split.tensors.count");
            const bool ple_only_shard =
                gguf.tensors().size() == 1 && gguf.tensors()[0].name == "per_layer_token_embd.weight";
            if (gguf.get("general.architecture") && (!number || number->u == 0)) {
                // splitter may copy general.architecture into every shard (Huihui abliterated re-split)
                err = slender::check_engine_architecture(gguf);
                if (!err.empty()) return false;
                have_architecture = true;
                if (count && number && tensors && number->u == 0 && count->u > 1) {
                    split_count = count->u;
                    split_tensors = tensors->u;
                }
            } else if (!have_architecture || !split_count || !count || !number ||
                       count->u != split_count || number->u == 0 || number->u >= split_count ||
                       (!ple_only_shard && (!tensors || tensors->u != split_tensors))) {
                err = "native dense: additional shard must match the architecture-validated first shard's split metadata";
                return false;
            }
            if (number && !split_numbers.insert(number->u).second) {
                err = "native dense: duplicate split shard number"; return false;
            }
            std::vector<uint64_t> offsets;
            for (const auto& tensor : gguf.tensors()) offsets.push_back(tensor.offset);
            std::sort(offsets.begin(), offsets.end());
            if (std::adjacent_find(offsets.begin(), offsets.end()) != offsets.end()) {
                err = "native dense: tensor payload offsets overlap"; return false;
            }
            // Validate every directory span, including tensors we do not upload:
            // an ignored tensor must not overlap the native matrix that follows it.
            const uint64_t payload = gguf.file_size() - gguf.data_start();
            const bool use_direct_shard = direct_reader.has(shard_idx);
            for (const auto& tensor : gguf.tensors()) {
                int block_elements = 0, block_bytes = 0;
                uint64_t elements = 1;
                if (tensor.shape.empty() || !slender::block_geometry(tensor.type, block_elements, block_bytes) ||
                    tensor.shape[0] % (uint64_t) block_elements != 0) {
                    err = "native dense: invalid block geometry " + tensor.name; return false;
                }
                for (uint64_t dimension : tensor.shape) {
                    if (!dimension || elements > (std::numeric_limits<uint64_t>::max)() / dimension) {
                        err = "native dense: invalid tensor extent " + tensor.name; return false;
                    }
                    elements *= dimension;
                }
                const uint64_t blocks = elements / (uint64_t) block_elements;
                if (blocks > (std::numeric_limits<uint64_t>::max)() / (uint64_t) block_bytes) {
                    err = "native dense: tensor byte count overflow " + tensor.name; return false;
                }
                const uint64_t bytes = blocks * (uint64_t) block_bytes;
                if (tensor.offset > payload || bytes > payload - tensor.offset) {
                    err = "native dense: truncated payload " + tensor.name; return false;
                }
                const auto next = std::upper_bound(offsets.begin(), offsets.end(), tensor.offset);
                if (next != offsets.end() && bytes > *next - tensor.offset) {
                    err = "native dense: overlapping payload " + tensor.name; return false;
                }
                // Skip mmap readahead when reading payloads via direct/pread handles.
                if (!use_direct_shard && eligible(tensor, include_ple_key) && !outside(tensor.name) &&
                    slender::kernels::native_mmvq_supported(tensor.type))
                    slender::platform::advise_willneed(gguf.tensor_data(tensor), bytes);
            }
            for (const auto& tensor : gguf.tensors()) {
                if (!eligible(tensor, include_ple_key) || outside(tensor.name)) continue;
                if (!in_range(tensor.name) && tensor.name.find("ple") == std::string::npos) continue;
                std::string qkv_name, gate_name;
                if (split_qkv_gate_names(tensor.name, qkv_name, gate_name)) {
                    if (!seen.insert(qkv_name).second) {
                        err = "native dense: duplicate tensor " + qkv_name; return false;
                    }
                    if (!seen.insert(gate_name).second) {
                        err = "native dense: duplicate tensor " + gate_name; return false;
                    }
                    auto fa = table.table_.find(qkv_name);
                    if (fa == table.table_.end()) {
                        err = "native dense: tensor absent from canonical table: " + qkv_name; return false;
                    }
                    auto fb = table.table_.find(gate_name);
                    if (fb == table.table_.end()) {
                        err = "native dense: tensor absent from canonical table: " + gate_name; return false;
                    }
                    auto& ref_a = fa->second;
                    auto& ref_b = fb->second;
                    if (ref_a.native_data || ref_b.native_data) {
                        err = "native dense: override already attached"; return false;
                    }
                    if (bf16_as_q8_0_slice(tensor, ref_a) && bf16_as_q8_0_slice(tensor, ref_b) &&
                        tensor.shape[1] == (uint64_t) ref_a.ne1 + (uint64_t) ref_b.ne1) {
                        const uint16_t* base = (const uint16_t*) gguf.tensor_data(tensor);
                        const uint64_t elems_a = (uint64_t) ref_a.ne0 * (uint64_t) ref_a.ne1;
                        if (!upload_bf16_as_q8_0_slice(ref_a, qkv_name, base)) return false;
                        if (!upload_bf16_as_q8_0_slice(ref_b, gate_name, base + elems_a)) return false;
                        continue;
                    }
                    if (!slender::kernels::native_mmvq_supported(tensor.type)) continue;
                    if (!ref_a.quantized() || !ref_b.quantized() || tensor.shape.size() != 2 ||
                        ref_a.ne0 <= 0 || ref_a.ne0 > INT_MAX || ref_a.ne1 <= 0 || ref_a.ne1 > INT_MAX ||
                        ref_b.ne0 <= 0 || ref_b.ne0 > INT_MAX || ref_b.ne1 <= 0 || ref_b.ne1 > INT_MAX ||
                        tensor.shape[0] != (uint64_t) ref_a.ne0 || tensor.shape[0] != (uint64_t) ref_b.ne0 ||
                        tensor.shape[1] != (uint64_t) ref_a.ne1 + (uint64_t) ref_b.ne1) {
                        err = "native dense: incompatible matrix " + tensor.name; return false;
                    }
                    const uint64_t bytes_a = slender::kernels::native_mmvq_weight_bytes(tensor.type, (int) ref_a.ne0, (int) ref_a.ne1);
                    const uint8_t* base = gguf.tensor_data(tensor);
                    const uint64_t file_base = gguf.data_start() + tensor.offset;
                    if (!upload_native_slice(ref_a, qkv_name, base, shard_idx, file_base, tensor.type)) return false;
                    if (!upload_native_slice(ref_b, gate_name, base + bytes_a, shard_idx, file_base + bytes_a, tensor.type)) return false;
                    continue;
                }
                if (!seen.insert(tensor.name).second) {
                    err = "native dense: duplicate tensor " + tensor.name; return false;
                }
                auto found = table.table_.find(tensor.name);
                if (found == table.table_.end()) {
                    err = "native dense: tensor absent from canonical table: " + tensor.name; return false;
                }
                auto& ref = found->second;
                if (ref.native_data) { err = "native dense: override already attached"; return false; }
                if (bf16_as_q8_0(tensor, ref)) {   // #4741: a BF16 projection of the pack, served as Q8_0
                    if (!upload_bf16_as_q8_0_slice(ref, tensor.name, (const uint16_t*) gguf.tensor_data(tensor))) return false;
                    continue;
                }
                if (!slender::kernels::native_mmvq_supported(tensor.type)) continue;
                // #326: the pack keeps an unquantized (--compat-bf16) key, which the PLE reads from the arena
                if (tensor.name == "blk.1.ple_key.weight" && !ref.quantized()) continue;
                if (!ref.quantized() || tensor.shape.size() != 2 ||
                    ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 || ref.ne1 > INT_MAX ||
                    tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1) {
                    err = "native dense: incompatible matrix " + tensor.name; return false;
                }
                if (!upload_native_slice(ref, tensor.name, gguf.tensor_data(tensor), shard_idx,
                                         gguf.data_start() + tensor.offset, tensor.type)) return false;
            }
            if (want_hc_q8)
                for (const auto& tensor : gguf.tensors()) {
                    if (outside(tensor.name) || !in_range(tensor.name)) continue;
                    std::string down_name, inject_name;
                    if (split_hc_down_inject_names(tensor.name, down_name, inject_name)) {
                        if (tensor.type != 8 || tensor.shape.size() != 2) continue;
                        auto fd = table.table_.find(down_name);
                        auto fi = table.table_.find(inject_name);
                        if (fd == table.table_.end() || fi == table.table_.end()) continue;
                        auto& ref_down = fd->second;
                        auto& ref_inject = fi->second;
                        if (ref_down.ne0 <= 0 || ref_down.ne1 <= 0 || ref_inject.ne0 <= 0 || ref_inject.ne1 <= 0 ||
                            tensor.shape[0] != (uint64_t) ref_down.ne0 || tensor.shape[0] != (uint64_t) ref_inject.ne0 ||
                            tensor.shape[1] != (uint64_t) ref_down.ne1 + (uint64_t) ref_inject.ne1 ||
                            ref_down.ne0 % 32 != 0) {
                            err = "native dense (SLENDER_HC_Q8): incompatible matrix " + tensor.name; return false;
                        }
                        const uint64_t bytes_down = (uint64_t) ref_down.ne0 / 32 * 34 * (uint64_t) ref_down.ne1;
                        const uint64_t bytes_inject = (uint64_t) ref_inject.ne0 / 32 * 34 * (uint64_t) ref_inject.ne1;
                        const uint8_t* base = gguf.tensor_data(tensor);
                        const uint64_t file_base = gguf.data_start() + tensor.offset;
                        if (!upload_hc_q8(ref_down, down_name, base, shard_idx, file_base, bytes_down)) return false;
                        if (!upload_hc_q8(ref_inject, inject_name, base + bytes_down, shard_idx, file_base + bytes_down,
                                          bytes_inject)) return false;
                        continue;
                    }
                    // S25: the F32 inject rows hold BF16-exact values: the read takes the pack's BF16 rows unless
                    // SLENDER_HC_Q8_INJECT=1 asks for a Q8_0 copy
                    const bool f32_inject = hc_q8_inject_env() && tensor.type == 0 && tensor.name.ends_with("_inject.weight");
                    if ((tensor.type != 8 && !f32_inject) || !hc_q8_name(tensor.name) || tensor.shape.size() != 2) continue;
                    auto found = table.table_.find(tensor.name);
                    if (found == table.table_.end() || found->second.hc_q8 != nullptr) continue;
                    auto& ref = found->second;
                    if (ref.ne0 <= 0 || ref.ne1 <= 0 ||
                        tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1 || ref.ne0 % 32 != 0) {
                        err = "native dense (SLENDER_HC_Q8): incompatible matrix " + tensor.name; return false;
                    }
                    const uint64_t bytes = (uint64_t) ref.ne0 / 32 * 34 * (uint64_t) ref.ne1;
                    std::vector<uint8_t> q8;
                    if (f32_inject) q8 = q8_0_of((const float*) gguf.tensor_data(tensor), (uint64_t) ref.ne0 * (uint64_t) ref.ne1);
                    if (!upload_hc_q8(ref, tensor.name, f32_inject ? q8.data() : gguf.tensor_data(tensor),
                                      f32_inject ? -1 : shard_idx, f32_inject ? 0 : gguf.data_start() + tensor.offset,
                                      bytes)) return false;
                }
        }
        if (!shard_copies.empty()) {
            if (!upload_arena_fast(arena_, shard_copies, direct_reader, err, "native dense batch upload")) return false;
            shard_copies.clear();
        }
        if (!hc_copies.empty()) {
            if (!upload_arena_fast(hc_arena_, hc_copies, direct_reader, err, "native dense (SLENDER_HC_Q8) batch upload")) return false;
            hc_copies.clear();
        }
        if (want_hc_q8) {
            // a bf16 pack stores no Q8_0 copy: quantize the layers' down / up projections. A row the arena kept
            // (--keep-canonical, a layer split) is quantized on the GPU from the arena's bf16; a skipped row (the
            // single-GPU default: add_hc_skip) from the pack file on the host, and has no bf16 copy at all. The
            // inject rows stay bf16 (82 KB), the final mixer stays bf16 (it runs once a window).
            uint64_t made = 0;
            for (auto& [name, ref] : table.table_) {
                if (ref.hc_q8 != nullptr || name.rfind("blk.", 0) != 0 || outside(name) || !in_range(name) ||
                    !hc_q8_name(name) || !(name.ends_with("_down.weight") || name.ends_with("_up.weight"))) continue;
                const bool skipped = ref.data == nullptr;
                if (skipped && ref.resident) continue;
                if (ref.ne0 <= 0 || ref.ne1 <= 0 || ref.ne0 % 32 != 0 || ref.elements != ref.ne0 * ref.ne1 ||
                    (!skipped && ref.bytes != (uint64_t) ref.elements * 2)) {
                    err = "native dense (SLENDER_HC_Q8): " + name + " is not a bf16 matrix"; return false;
                }
                const uint64_t nb = (uint64_t) ref.elements / 32, bytes = nb * 34;
                bool carved = false;
                cudaError_t st = cudaSuccess;
                DevicePtr p = alloc_hc_buf(bytes, carved, st);
                if (st != cudaSuccess) { err = "native dense (SLENDER_HC_Q8) alloc " + name; return false; }
                if (skipped) {
                    std::vector<uint16_t> host;
                    if (!table.read_bf16_host(name, host, err)) return false;
                    const std::vector<uint8_t> q8 = q8_0_of_bf16(host.data(), (uint64_t) host.size());
                    if (cudaMemcpy(p.get(), q8.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "native dense (SLENDER_HC_Q8) upload " + name; return false;
                    }
                } else {
                    slender::kernels::fused_gr_quantize_q8_0((const uint16_t*) ref.data, (uint8_t*) p.get(), (int64_t) nb, nullptr);
                }
                ref.hc_q8 = p.get();
                hc_published.push_back(&ref);
                weights_.push_back(p.release());
                hc_q8_bytes += bytes;
                if (!carved) allocated += alloc_bytes(bytes);
                ++made;
            }
            if (made && (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess)) {
                err = "native dense (SLENDER_HC_Q8): quantizing the projections failed"; return false;
            }
        }
        int hc_owner_dev = -1;
        if (want_hc_q8) {   // Wave 6 W6-B: record max hc_bf16_view size hint + sync events; allocate scratch on first fallback use
            uint64_t elems = 0;
            for (const auto& [name, ref] : table.table_)
                if (ref.hc_q8 != nullptr && ref.data == nullptr) elems = (std::max)(elems, (uint64_t) ref.elements);
            int dev = 0;
            if (elems != 0 && cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
                hc_owner_dev = dev;
                {
                    std::lock_guard<std::mutex> lk(g_hc_scratch_mu);
                    g_hc_scratch_hint[dev] = (std::max)(g_hc_scratch_hint[dev], elems * 2);
                }
                for (int i = 0; i < 2; ++i)
                    if (g_hc_ev[dev][i] == nullptr && cudaEventCreateWithFlags(&g_hc_ev[dev][i], cudaEventDisableTiming) != cudaSuccess) {
                        err = "native dense (SLENDER_HC_Q8): scratch event"; return false;
                    }
            }
        }
        if (pending.empty()) { err = "native dense: no supported GDN/QSA matrices in supplied shards"; return false; }
        void* allocation = nullptr;
        const auto status = cudaMalloc(&allocation, slender::kernels::native_q8_1_bytes(max_in));
        DevicePtr scratch(allocation);
        if (status != cudaSuccess) { err = std::string("native dense scratch: ") + cudaGetErrorString(status); return false; }
        // All checks and allocations finish before publishing any reference.
        weights_.reserve(pending.size());
        uint64_t packed_bytes = 0;
        size_t packed_count = 0;
        const bool want_soa_inplace = slender::kernels::native_q8s_inplace_enabled();
        const bool want_hc_soa = want_soa_inplace &&
#if defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
                                 slender::kernels::hip_hc_q8_enabled();
#else
                                 slender::kernels::fused_gr_hc_v4_enabled();
#endif
        auto hc_soa_eligible = [](const WeightRef& r) -> bool {
            if (r.hc_q8 == nullptr || ((uintptr_t) r.hc_q8 & 15u) != 0) return false;
#if defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
            return (r.ne0 == 8192 && r.ne1 == 256) || (r.ne0 == 256 && r.ne1 == 8192) ||
                   (r.ne0 == 8192 && r.ne1 == 4) ||
                   (r.ne0 == 10240 && r.ne1 == 320) || (r.ne0 == 320 && r.ne1 == 10240) ||
                   (r.ne0 == 10240 && r.ne1 == 4);
#else
            return (r.ne0 == 8192 && r.ne1 == 256) || (r.ne0 == 256 && r.ne1 == 8192) ||
                   (r.ne0 == 8192 && r.ne1 == 4);
#endif
        };
        // S05: Allocate ONE temporary GPU scratch buffer (<= ~18 MiB) for fast in-place AOS->SoA repack, freed
        // immediately after the loop so persistent VRAM overhead is strictly 0 bytes.
        // On HIP/ROCm, hipMalloc/hipFree of a 18 MiB temp buffer leaves ~4 MiB cached in the HSA memory pool,
        // costing 3-4 expert cache slots when hipMemGetInfo sizes the cache right after; use host-staged repack
        // on HIP so temporary GPU allocation is strictly 0 bytes and 0 expert cache slots are lost!
        void* soa_tmp = nullptr;
        uint64_t soa_tmp_bytes = 0;
#if !defined(SLENDER_USE_HIP)
        if (want_soa_inplace) {
            for (const auto& item : pending) {
                if (!item.packed && item.allow_soa && item.type == 8 && item.ref->ne0 >= 256 &&
                    (item.ref->ne0 % 32) == 0 && item.ref->ne1 >= 256) {
                    soa_tmp_bytes = (std::max)(soa_tmp_bytes, item.bytes);
                }
            }
            if (want_hc_soa) {
                for (const WeightRef* hr : hc_published) {
                    if (hr && hc_soa_eligible(*hr)) {
                        const uint64_t hb = (uint64_t) (hr->ne0 / 32) * (uint64_t) hr->ne1 * 34ull;
                        soa_tmp_bytes = (std::max)(soa_tmp_bytes, hb);
                    }
                }
            }
            if (soa_tmp_bytes > 0) {
                if (cudaMalloc(&soa_tmp, (size_t) soa_tmp_bytes) != cudaSuccess) {
                    (void) cudaGetLastError();
                    soa_tmp = nullptr;
                    soa_tmp_bytes = 0;
                }
            }
        }
#endif
        size_t soa_inplace_count = 0;
        size_t soa_hc_count = 0;
        for (auto& item : pending) {
            item.ref->native_data = item.data.get();
            item.ref->native_type = item.type;
            item.ref->native_q8_1 = scratch.get();
            if (item.packed) {
                slender::kernels::native_q8_0_packed_register(item.data.get(), item.packed.get(), (int) item.ref->ne0,
                                                             (int) item.ref->ne1);
                packed_keys_.push_back(item.data.get());
                packed_bytes += item.bytes;
                ++packed_count;
                weights_.push_back(item.packed.release());
            } else if (want_soa_inplace && item.allow_soa && item.type == 8 && item.ref->ne0 >= 256 &&
                       (item.ref->ne0 % 32) == 0 && item.ref->ne1 >= 256) {
                bool ok_soa = false;
                if (soa_tmp != nullptr) {
                    ok_soa = slender::kernels::native_q8_0_soa_pack_in_place_gpu(
                        item.data.get(), (int) item.ref->ne0, (int) item.ref->ne1, soa_tmp, (size_t) soa_tmp_bytes, nullptr);
                }
                if (!ok_soa) {
                    ok_soa = slender::kernels::native_q8_0_soa_pack_in_place(
                        item.data.get(), (int) item.ref->ne0, (int) item.ref->ne1);
                }
                if (ok_soa) {
                    packed_keys_.push_back(item.data.get());
                    ++soa_inplace_count;
                }
            }
            weights_.push_back(item.data.release());
        }
        if (want_hc_soa) {
            for (WeightRef* hr : hc_published) {
                if (!hr || !hc_soa_eligible(*hr)) continue;
                void* hc_mut = const_cast<void*>(hr->hc_q8);
                bool ok_soa = false;
                if (soa_tmp != nullptr) {
                    ok_soa = slender::kernels::native_q8_0_soa_pack_in_place_gpu(
                        hc_mut, (int) hr->ne0, (int) hr->ne1, soa_tmp, (size_t) soa_tmp_bytes, nullptr);
                }
                if (!ok_soa) {
                    ok_soa = slender::kernels::native_q8_0_soa_pack_in_place(
                        hc_mut, (int) hr->ne0, (int) hr->ne1);
                }
                if (ok_soa) {
                    packed_keys_.push_back(hr->hc_q8);
                    ++soa_hc_count;
                }
            }
        }
        if (soa_tmp != nullptr) {
            (void) cudaStreamSynchronize(nullptr);
            cudaFree(soa_tmp);
            soa_tmp = nullptr;
        }
        if (soa_inplace_count || soa_hc_count)
            std::fprintf(stderr, "native dense: SLENDER_Q8S_INPLACE=1 repacked %zu dense + %zu HC Q8_0 matrices in-place (+0 MiB VRAM)\n",
                         soa_inplace_count, soa_hc_count);
        if (packed_count)
            std::fprintf(stderr, "native dense: SLENDER_Q8_PACKED=1 packed %zu Q8_0 matrices for decode (+%.1f MiB)\n",
                         packed_count, packed_bytes / 1048576.0);
        scratch_ = scratch.release();
        bytes_ = total + hc_q8_bytes;
        if (arena_ != nullptr) {
            allocated += alloc_bytes(arena_bytes_);
            if (slender::env_verbose())
                std::fprintf(stderr, "native dense: dense arena: %.1f MiB of matrices in one %.1f MiB allocation (%.1f MiB carved); "
                                     "one allocation per matrix would take about %.1f MiB\n",
                             (double) arena_payload / 1048576.0, (double) arena_bytes_ / 1048576.0, (double) arena_off / 1048576.0,
                             (double) arena_granules / 1048576.0);
        }
        if (hc_arena_ != nullptr) {
            allocated += alloc_bytes(hc_arena_bytes_);
            if (slender::env_verbose())
                std::fprintf(stderr, "native dense: hc_q8 arena: %.1f MiB of matrices in one %.1f MiB allocation (%.1f MiB carved); "
                                     "one allocation per matrix would take about %.1f MiB\n",
                             (double) hc_arena_payload / 1048576.0, (double) hc_arena_bytes_ / 1048576.0,
                             (double) hc_arena_off / 1048576.0, (double) hc_arena_granules / 1048576.0);
        }
        allocated_ = allocated;
        if (want_hc_q8 && slender::env_verbose())
            std::fprintf(stderr, "slenderengine: Q8_0 hyper-connection projections (%.2f GiB, SLENDER_HC_Q8=1)\n",
                         (double) hc_q8_bytes / 1073741824.0);
        if (hc_owner_dev >= 0) {
            std::lock_guard<std::mutex> lk(g_hc_scratch_mu);
            g_hc_owners.emplace_back(this, hc_owner_dev);
        }
        committed = true;
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}
void NativeDense::set_hc_q8_auto(bool on) { g_hc_q8_auto.store(on, std::memory_order_relaxed); }
bool NativeDense::hc_q8_requested() { return hc_q8_env(); }

bool NativeDense::add_hc_skip(const std::string& pack_dir, std::set<std::string>& skip) {
    std::FILE* f = std::fopen((pack_dir + "/index.txt").c_str(), "rb");
    if (!f) return false;
    char line[1024], name[256];
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#' || std::sscanf(line, "%255s", name) != 1) continue;
        const std::string n = name;
        if (n.rfind("blk.", 0) == 0 && hc_q8_name(n) && (n.ends_with("_down.weight") || n.ends_with("_up.weight"))) skip.insert(n);
    }
    std::fclose(f);
    return true;
}

const uint16_t* NativeDense::hc_bf16_view(const WeightRef& w, void* stream, int slot, int cls) {
    if (w.data != nullptr) return (const uint16_t*) w.data;
    if (w.hc_q8 == nullptr || w.elements <= 0) return nullptr;
    // the device's scratch (lazily allocated per [dev][cls][slot] on first fallback call): the prompt path and
    // the single-token read run one after the other on a device, and each use is stream-ordered after the previous GEMM
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || slot < 0 || slot > 1 || cls < 0 || cls > 1) return nullptr;
    const uint64_t need_bytes = (uint64_t) w.elements * 2;
    void* buf = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_hc_scratch_mu);
        buf = g_hc_scratch[dev][cls][slot];
        if (buf == nullptr || g_hc_scratch_bytes[dev][cls][slot] < need_bytes) {
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            if (stream != nullptr && cudaStreamIsCapturing((cudaStream_t) stream, &cap_st) == cudaSuccess &&
                cap_st != cudaStreamCaptureStatusNone)
                return nullptr;
            const uint64_t alloc_sz = (std::max)(need_bytes, g_hc_scratch_hint[dev]);
            void* fresh = nullptr;
            if (cudaMalloc(&fresh, (size_t) alloc_sz) != cudaSuccess) {
                (void) cudaGetLastError();
                return nullptr;
            }
            if (buf != nullptr) {
                if (cls == 0 && g_hc_ev_set[dev][slot] && g_hc_ev[dev][slot] != nullptr)
                    (void) cudaEventSynchronize(g_hc_ev[dev][slot]);
                cudaFree(buf);
            }
            g_hc_scratch[dev][cls][slot] = fresh;
            g_hc_scratch_bytes[dev][cls][slot] = alloc_sz;
            buf = fresh;
        }
    }
    // the prompt path: the scratch may still be read by a GEMM another stream enqueued (batch serving: several slots' prompts)
    if (cls == 0 && g_hc_ev_set[dev][slot]) cudaStreamWaitEvent((cudaStream_t) stream, g_hc_ev[dev][slot], 0);
    slender::kernels::fused_gr_dequant_q8_0((const uint8_t*) w.hc_q8, (uint16_t*) buf, w.elements / 32, stream);
    return (const uint16_t*) buf;
}

void NativeDense::hc_bf16_release(void* stream, int slot, int cls) {
    int dev = 0;
    if (cls != 0 || slot < 0 || slot > 1 || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || g_hc_ev[dev][slot] == nullptr) return;
    cudaEventRecord(g_hc_ev[dev][slot], (cudaStream_t) stream);
    g_hc_ev_set[dev][slot] = true;
}
} // namespace slender::core
