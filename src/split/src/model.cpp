#include "model.hpp"
#include "exl3_pack.hpp"
#include "card_check.hpp"
#include "env.hpp"
#include "kernels.hpp"
#include "rope_gguf.hpp"
#include "tensor_convert.hpp"
#include "win_compat.hpp"

#include "store.hpp"
#if FNX_HIP
#include "hip/selftest_policy.hpp"
#include "selftest.hpp"
#endif
#if FNX_QWEN4 && defined(FNX_DF2) && FNX_DF2 && !FNX_HIP
#include "slender/kernels/q80_screen.hpp"
#endif
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
#include "slender/kernels/split_cuda_peer.hpp"
#endif
#if !FNX_HIP && !FNX_27B
#define FNX_SPLIT_WHT_BUILD_IMPL
#include "split_wht_head.cuh"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <functional>
#include <sstream>
#include <type_traits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "fnx_ns.hpp"
namespace FNX_NS {

bool qsa_kv_hshard() {
    static const bool on = [] {
        if constexpr (FNX_27B || (NCARD != 2 && NCARD != 4) || (NQH % NCARD) != 0 || (NCARD % NKVH) != 0) return false;
        // Default-ON when NKVH == NCARD (TP2: 1 KV + NQH/2 Q heads/card, 0 KV duplication, 0 attention P2P merges).
        // Opt-in (SLENDER_QSA_HSHARD=1) when NKVH < NCARD (TP4: duplicates KV across card pairs, +470 MiB/card at 163K
        // and 2x per-card QSA KV reads past 2K, though wins at short context <= 8K).
        const long long v = env_int("FNX_QSA_HSHARD", (NKVH == NCARD) ? 1 : 0);
        if (v != 0 && v != 1) throw std::runtime_error("FNX_QSA_HSHARD: 0 or 1, got " + std::to_string(v));
        return v != 0;
    }();
    return on;
}

bool qsa_hshard_eff() { return qsa_kv_hshard() || qsa_hshard(); }

bool qsa_pix2d() {
    static const bool on = [] {
#if FNX_HIP
        return false;
#else
        if constexpr (FNX_27B || NCARD != 4 || NKVH != 2 || (NQH % 4) != 0) return false;
        if (qsa_kv_hshard() || qsa_hshard()) return false;
        const long long v = env_int("FNX_QSA_PIX2D", 1);
        if (v != 0 && v != 1) throw std::runtime_error("FNX_QSA_PIX2D: 0 or 1, got " + std::to_string(v));
        return v != 0;
#endif
    }();
    return on;
}

namespace {
std::atomic<int> g_mtp_live{0};
}  // namespace

int fnx_mtp_live_count() { return g_mtp_live.load(std::memory_order_acquire); }

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

#if !FNX_HOSTRING && !defined(_WIN32)
// a card's PCI address in sysfs's spelling
std::string card_bdf(int dev) {
    char bus[32];
    ck(cudaDeviceGetPCIBusId(bus, sizeof bus, dev), "cudaDeviceGetPCIBusId");
    try {
        return sysfs_bdf(bus);
    } catch (const std::exception& e) {
        throw std::runtime_error("card " + std::to_string(dev) + ": " + e.what());
    }
}
// the ring stores straight into the next card's memory: with translated IOMMU domains every such write faults
// (dmesg: "DMAR: ... PTE Write access is not set") and the first window ends in a ring timeout that names nothing.
// Each card's IOMMU group must be identity (boot with iommu=pt); a card whose iommu_group link is absent has no IOMMU
// in the way. Only absent: a link that cannot be read or points nowhere (iommu_groups hidden from this process) is
// refused, as a translated domain behind it would look the same
void require_identity_iommu(int dev, const std::string& dir) {
    if (access(dir.c_str(), F_OK) != 0)
        throw std::runtime_error("card " + std::to_string(dev) + ": no " + dir + " to read its IOMMU group from");
    const std::string link = dir + "/iommu_group", path = link + "/type";
    struct stat st;
    if (lstat(link.c_str(), &st) != 0) {
        if (errno == ENOENT) return;
        throw std::runtime_error("card " + std::to_string(dev) + ": cannot read " + link + ": " + std::strerror(errno));
    }
    std::FILE* f = std::fopen(path.c_str(), "r");
    char type[64] = {0};
    if (!f || !std::fgets(type, sizeof type, f)) {
        if (f) std::fclose(f);
        throw std::runtime_error("card " + std::to_string(dev) + ": cannot read " + path);
    }
    std::fclose(f);
    std::string t(type);
    while (!t.empty() && (t.back() == '\n' || t.back() == ' ')) t.pop_back();
    if (t != "identity")
        throw std::runtime_error("card " + std::to_string(dev) + " is in an IOMMU group of type '" + t + "' (" + path +
                                 "): the ring's writes between cards need identity domains; boot with iommu=pt");
}
// the card's BAR1 from sysfs, held to its memory (require_bar1_covers)
void check_bar1(int dev, const std::string& bdf, const std::string& dir, const cudaDeviceProp& prop) {
    const std::string path = dir + "/resource";
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (!f) throw std::runtime_error("card " + std::to_string(dev) + ": cannot open " + path + " to read its BAR1 from");
    std::string text;
    char buf[4096];
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, n);
    const bool bad = std::ferror(f);
    std::fclose(f);
    if (bad) throw std::runtime_error("card " + std::to_string(dev) + ": cannot read " + path);
    require_bar1_covers(dev, bdf, prop.name, bar1_bytes(text, path), prop.totalGlobalMem, NCARD);
}
#endif
// the Makefile passes the arch the kernels were compiled for (ARCH): a default here would let a card of another one
// run them through the driver's PTX compiler unchecked
#ifndef FNX_ARCH
#error "FNX_ARCH is unset: build through the Makefile (make ARCH=70 or 86)"
#endif
// The cards are checked before anything is placed on them (src/card_check.hpp has the rules): a card that fails one
// would otherwise take the whole load first and then fail far from the cause, an sm_70 build on 24 GB cards out of
// memory, a short BAR1 as a ring that never completes. The IOMMU check comes before BAR1's, as it is the one that
// refuses a card with no sysfs directory: BAR1's would only say it cannot open the file
void check_cards() {
    const bool skip_bar1 = env_flag("FNX_SKIP_BAR1_CHECK");
    if (skip_bar1) std::fprintf(stderr, "slenderengine: FNX_SKIP_BAR1_CHECK=1: the cards' BAR1 is not checked against their memory\n");
    for (int dev = 0; dev < NCARD; ++dev) {
        cudaDeviceProp prop;
        ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
#if FNX_HIP
        // the code objects in the binary: gfx1201 (R9700, RX 9070; run), gfx1200 (RX 9060) and gfx1100..1103 (RDNA3; not run on a multi-card PC): the card's gfx name, not a
        // compute capability. Any other card would find no kernels
        {
            bool built = false;
            for (const char* a : {"gfx1201", "gfx1200", "gfx1100", "gfx1101", "gfx1102", "gfx1103"})
                if (std::strncmp(prop.gcnArchName, a, 7) == 0) built = true;
            if (!built)
                throw std::runtime_error("card " + std::to_string(dev) + " (" + prop.name + ") is " + prop.gcnArchName +
                                         " and this build has kernels for gfx1201, gfx1200 and gfx1100..gfx1103 only");
        }
        (void) FNX_ARCH;
#else
#ifdef FNX_ARCH_LIST
        require_card_arch_in_list(dev, prop.name, prop.major, prop.minor, FNX_ARCH_LIST);
#else
        require_card_arch(dev, prop.name, prop.major, prop.minor, FNX_ARCH);
#endif
#endif
        (void) probe_card_cap(dev);
#if FNX_HOSTRING || defined(_WIN32)
        (void) skip_bar1;   // no card writes into another: the identity-domain and BAR1 requirements do not apply
#else
        const std::string bdf = card_bdf(dev), dir = "/sys/bus/pci/devices/" + bdf;
        require_identity_iommu(dev, dir);
        if (!skip_bar1) check_bar1(dev, bdf, dir, prop);
#endif
    }
#if FNX_HIP
    // a card Slender has not run the split on (anything but gfx1201): say so once, then check its kernels against a scalar reference before the model is loaded (hip/selftest_policy.hpp)
    {
        cudaDeviceProp prop;
        ck(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
        const SelftestDecision d = selftest_decide(prop.gcnArchName, env_raw("FNX_SELFTEST"), env_raw("FNX_SELFTEST_FAIL"), [&](std::string& covered) {
            for (int dev = 0; dev < NCARD; ++dev) {
                std::string c;
                const std::string bad = selftest_card(dev, c);
                if (!bad.empty()) return "card " + std::to_string(dev) + ": " + bad;
                covered += (covered.empty() ? "" : "; ") + c;
            }
            return std::string();
        });
        for (const std::string& line : d.lines) std::fprintf(stderr, "slenderengine: %s\n", line.c_str());
        if (!d.ok) throw std::runtime_error("the kernel self-test failed on " + std::string(prop.gcnArchName).substr(0, std::string(prop.gcnArchName).find(':')) + ", the split engine does not run on this card");
    }
#endif
}

float f16_to_f32(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s << 31;
        else {
            int ee = 0;
            uint32_t mm = m;
            while (!(mm & 1024)) { mm <<= 1; --ee; }
            u = (s << 31) | ((uint32_t) (ee + 127 - 14) << 23) | ((mm & 1023) << 13);
        }
    } else if (e == 31) u = (s << 31) | 0x7f800000u | (m << 13);
    else u = (s << 31) | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_f16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int e = (int) ((u >> 23) & 0xff) - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    if (e <= 0) {   // subnormal or zero in f16
        if (e < -10) return (uint16_t) s;
        m |= 0x800000u;
        const int shift = 14 - e;
        uint32_t h = m >> shift;
        if ((m >> (shift - 1)) & 1u && ((m & ((1u << (shift - 1)) - 1)) || (h & 1u))) ++h;
        return (uint16_t) (s | h);
    }
    if (e >= 31) return (uint16_t) (s | 0x7c00u);
    uint32_t h = ((uint32_t) e << 10) | (m >> 13);
    if ((m >> 12) & 1u && ((m & 0xfffu) || (h & 1u))) ++h;   // nearest, ties to even
    return (uint16_t) (s | h);
}

uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// an F32 tensor's first n values, read on the host
const float* f32_data(const Tensor& t, size_t n) {
    if (t.type != T_F32) throw std::runtime_error(t.name + " is not F32");
    if (t.nbytes < n * sizeof(float)) throw std::runtime_error(t.name + " holds fewer than " + std::to_string(n) + " values");
    return (const float*) t.data;
}

// a tensor's range of the mapping locked, LOCKERS threads each faulting in a part: one thread faults a cold file in
// readahead-sized pieces (1.1 GB/s from the NVMe), 16 side by side reached 2.3 (tools/stage_test.cpp)
void lock_in_ram(const Tensor& t) {
    constexpr int LOCKERS = 16;
    constexpr uintptr_t PG = 4096;
    const uintptr_t a = (uintptr_t) t.data / PG * PG, e = (uintptr_t) t.data + t.nbytes;
    const uintptr_t part = ((e - a) / LOCKERS + PG - 1) / PG * PG;
    std::vector<int> err(LOCKERS, 0);
    std::vector<std::thread> th;
    for (int i = 0; i < LOCKERS; ++i)
        th.emplace_back([&, i] {
            const uintptr_t lo = (std::min)(e, a + (uintptr_t) i * part), hi = (std::min)(e, lo + part);
#if defined(_WIN32)
            volatile unsigned char sink = 0;
            for (uintptr_t p = lo; p < hi; p += PG) sink = sink + *(const volatile unsigned char*) p;
            (void) sink;
#else
            if (hi > lo && mlock((const void*) lo, hi - lo) != 0) {
                err[(size_t) i] = errno;
#if FNX_HIP || FNX_QWEN4
                // HIP / Qwen4: a user's RLIMIT_MEMLOCK is often 8 MiB and cannot be raised without root. The table then stays in the page
                // cache unlocked (it is a file mapping: an evicted page is read again); the 16 threads still fault it in side by side
                volatile unsigned char sink = 0;
                for (uintptr_t p = lo; p < hi; p += PG) sink = sink + *(const volatile unsigned char*) p;
                (void) sink;
#endif
            }
#endif
        });
    for (auto& x : th) x.join();
#if defined(_WIN32)
    (void) err;
    return;
#endif
#if FNX_HIP || FNX_QWEN4
    for (int en : err)
        if (en) {
            std::fprintf(stderr, "slenderengine: mlock of %s (%zu MiB) failed: %s; the table stays unlocked in the page cache (raise RLIMIT_MEMLOCK to lock it)\n",
                         t.name.c_str(), (size_t) (t.nbytes >> 20), std::strerror(en));
            break;
        }
    return;
#endif
    for (int en : err)
        if (en)
            throw std::runtime_error("slenderengine: mlock of " + t.name + " (" + std::to_string(t.nbytes >> 20) + " MiB) failed: " + std::strerror(en) +
                                     "; run with RLIMIT_MEMLOCK raised (systemd-run -p LimitMEMLOCK=infinity)");
}

// the stager's groups for load_card: group l every tensor of layer l, group NL the output head's. The head is read
// through the page cache: the draft layer (Mtp) takes its rows of output.weight from the mapping after the load
std::vector<Stager::Group> stage_groups(const Gguf& g, bool skip_routed_experts = false) {
#if FNX_27B
    (void) skip_routed_experts;
    // and group NL + 1 the draft layer, blk.NL (Flash-Next's comes from separate files, Mtp)
    std::vector<Stager::Group> gs(NL + 2);
    for (const auto& kv : g.tensors()) {
        int l = -1, n = 0;
        if (std::sscanf(kv.first.c_str(), "blk.%d.%n", &l, &n) == 1 && n > 0 && l >= 0 && l <= NL)
            gs[(size_t) (l < NL ? l : NL + 1)].names.push_back(kv.first);
    }
    gs[NL].names = {"output_norm.weight", "output.weight"};
#else
    std::vector<Stager::Group> gs(NL + 1);
    for (const auto& kv : g.tensors()) {
        int l = -1, n = 0;
        if (std::sscanf(kv.first.c_str(), "blk.%d.%n", &l, &n) == 1 && n > 0 && l >= 0 && l < NL) {
            if (skip_routed_experts && kv.first.find("_exps.weight") != std::string::npos &&
                kv.first.find("shexp") == std::string::npos) {
                continue;
            }
            gs[(size_t) l].names.push_back(kv.first);
        }
    }
    gs[NL].names = {"output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", "output.weight"};
#endif
    gs[NL].cached = true;
    return gs;
}

// the column slicers take block indices that the callers count in 32-value blocks (ff0 / 32, HS / 32, HD / 32)
TypeInfo block32(const Tensor& t) {
    const TypeInfo ti = type_info(t.type);
    if (ti.block != 32) throw std::runtime_error(t.name + ": sliced by columns, which needs 32-value blocks, not " + std::to_string(ti.block));
    return ti;
}

struct Up {
    static constexpr size_t PIN_BYTES = 16u << 20;   // 16 MiB double-buffered pinned host staging per card
    CardW& c;
    Store* store = nullptr;               // the lab's holder: the shared memory instead of cudaMalloc / cudaHostAlloc
    std::vector<void*>* track = nullptr;  // a worker placing its experts: what it allocates (Model::free_experts)
    cudaStream_t st_ = nullptr;
    uint8_t* pin_[2] = {nullptr, nullptr};
    cudaEvent_t ev_[2] = {nullptr, nullptr};
    int slot_ = 0;
    bool pin_ready_ = false;
    bool pin_failed_ = false;

    Up(CardW& cw, Store* st = nullptr, std::vector<void*>* tr = nullptr) : c(cw), store(st), track(tr) {}
    Up(const Up&) = delete;
    Up& operator=(const Up&) = delete;
    ~Up() {
        if (st_) {
            (void) cudaSetDevice(c.dev);
            (void) cudaStreamSynchronize(st_);
            for (int k = 0; k < 2; ++k) {
                if (ev_[k]) (void) cudaEventDestroy(ev_[k]);
                if (pin_[k]) (void) cudaFreeHost(pin_[k]);
            }
            (void) cudaStreamDestroy(st_);
        }
    }
    void sync() {
        if (st_) ck(cudaStreamSynchronize(st_), "upload stream sync");
    }
    bool ensure_pin() {
        if (store) return false;
        if (pin_ready_) return true;
        if (pin_failed_) return false;
        if (cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            st_ = nullptr;
            pin_failed_ = true;
            return false;
        }
        for (int k = 0; k < 2; ++k) {
            if (cudaHostAlloc((void**) &pin_[k], PIN_BYTES, cudaHostAllocDefault) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_[k], cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                for (int j = 0; j < 2; ++j) {
                    if (ev_[j]) { (void) cudaEventDestroy(ev_[j]); ev_[j] = nullptr; }
                    if (pin_[j]) { (void) cudaFreeHost(pin_[j]); pin_[j] = nullptr; }
                }
                (void) cudaStreamDestroy(st_);
                st_ = nullptr;
                pin_failed_ = true;
                return false;
            }
        }
        pin_ready_ = true;
        return true;
    }
    uint8_t* next_pin() {
        slot_ ^= 1;
        ck(cudaEventSynchronize(ev_[slot_]), "upload pin wait");
        return pin_[slot_];
    }
    void* alloc_dev(size_t bytes) {
        void* d = nullptr;
        if (store) d = store->dev(c.dev, bytes);
        else ck(cudaMalloc(&d, bytes), "cudaMalloc");
        if (track) track->push_back(d);
        c.bytes += bytes;
        return d;
    }
    void upload_bytes(void* d, const void* host, size_t bytes) {
        if (bytes == 0) return;
        if (store || !ensure_pin()) {
            ck(cudaMemcpy(d, host, bytes, cudaMemcpyDefault), "upload");
            return;
        }
        const uint8_t* src = static_cast<const uint8_t*>(host);
        uint8_t* dst = static_cast<uint8_t*>(d);
        size_t off = 0;
        while (off < bytes) {
            const size_t chunk = (std::min)(PIN_BYTES, bytes - off);
            uint8_t* pb = next_pin();
            std::memcpy(pb, src + off, chunk);
            ck(cudaMemcpyAsync(dst + off, pb, chunk, cudaMemcpyHostToDevice, st_), "upload async");
            ck(cudaEventRecord(ev_[slot_], st_), "upload event");
            off += chunk;
        }
    }
    template <typename T> T* put(const void* host, size_t bytes) {
        void* d = alloc_dev(bytes);
        upload_bytes(d, host, bytes);
        return (T*) d;
    }
    // a norm as the window reads it: exactly n floats. A tensor of another width would feed garbage rows silently;
    // the whole tensor must match, so extra rows fail too (the window never reads them)
    float* f32(const Tensor& t, size_t n) {
        if (t.type == T_F32) {
            if (t.nbytes != n * 4)
                throw std::runtime_error(t.name + " holds " + std::to_string(t.nbytes / 4) + " floats, not the " + std::to_string(n) +
                                         " the window reads it at");
            return put<float>(t.data, t.nbytes);
        }
        size_t total = 1;
        for (int d = 0; d < 4; ++d) total *= (size_t) t.ne[d];
        if (total != n)
            throw std::runtime_error(t.name + " holds " + std::to_string(total) + " values, not the " + std::to_string(n) +
                                     " the window reads it at");
        std::vector<float> h(n);
        conv::dequantize(t.type, t.data, n, h.data());
        return put<float>(h.data(), h.size() * 4);
    }
    // where a tensor's routed experts are assembled: with an ExpertCache (host_of) their mapped page-locked host copy,
    // else tmp
    uint8_t* expert_buf(size_t bytes, const char** host_of, std::vector<uint8_t>& tmp) {
        if (!host_of) {
            tmp.resize(bytes);
            return tmp.data();
        }
        void* hp = nullptr;
        const cudaError_t err = store ? (hp = store->host(c.dev, bytes), cudaSuccess) : cudaHostAlloc(&hp, bytes, cudaHostAllocMapped);
        if (err != cudaSuccess)
            throw std::runtime_error("place: " + std::to_string(bytes >> 20) + " MiB of page-locked host memory for experts: " +
                                     cudaGetErrorString(err));
        c.host_bytes += bytes;
        return (uint8_t*) hp;
    }
    // routed experts (h from expert_buf: every expert's matrix, stride bytes apart): to VRAM at p, or with an
    // ExpertCache each one's address in host_of (the layer's row of the card's host addresses)
    void place(DW& w, const uint8_t* h, size_t bytes, size_t stride, const char** host_of) {
        if (!host_of) {
            w.p = put<uint8_t>(h, bytes);
            return;
        }
        void* dp = nullptr;
        if (store) dp = (void*) h;   // the shared host memory has one address for the CPU and the cards
        else ck(cudaHostGetDevicePointer(&dp, (void*) h, 0), "place: mapped pointer");
        for (size_t e = 0; e < bytes / stride; ++e) host_of[e] = (const char*) dp + e * stride;
    }
    // the card's ExpertCache: a slot for each resident expert (res) in its size's pool, filled from its host copy; the
    // layers' tables. With arena_score (FNX_ARENA) the largest pool's slots go coldest first and are neither allocated
    // nor filled here: the engine puts them in its arena (Engine::arena_fill); until then its experts point at RAM
    void expert_cache(const std::vector<std::vector<char>>& res, const std::vector<const char*>& hgu, const std::vector<const char*>& hdn,
                      const std::vector<double>* arena_score) {
        ExpertCache& ec = c.ec;
        std::vector<std::pair<size_t, size_t>> sizes;   // each pool's (gate|up, down) bytes
        for (int l = 0; l < NL; ++l) {
            const LayerW& L = c.L[(size_t) l];
            if (L.gu_e_stride % 16 || L.down_e_stride % 16) throw std::runtime_error("expert cache: expert strides not in 16-byte units");
            const std::pair<size_t, size_t> s{L.gu_e_stride, L.down_e_stride};
            auto it = std::find(sizes.begin(), sizes.end(), s);
            if (it == sizes.end()) {
                if (sizes.size() == EC_POOLS) throw std::runtime_error("expert cache: more than " + std::to_string(EC_POOLS) + " expert sizes");
                sizes.push_back(s);
                it = sizes.end() - 1;
            }
            ec.pool_of[l] = (int) (it - sizes.begin());
        }
        ec.n_pools = (int) sizes.size();
        if (arena_score) {   // the largest pool by bytes
            size_t most = 0;
            for (int p = 0; p < ec.n_pools; ++p) {
                size_t b = 0;
                for (int l = 0; l < NL; ++l) b += ec.pool_of[l] == p ? (size_t) NEXP * (sizes[(size_t) p].first + sizes[(size_t) p].second) : 0;
                if (b > most) most = b, ec.arena_pool = p;
            }
        }
        std::vector<int> owner, slot_of((size_t) NL * NEXP, -1);
        for (int p = 0; p < ec.n_pools; ++p) {
            ec.s0[p] = (int) owner.size();
            for (int l = 0; l < NL; ++l)
                if (ec.pool_of[l] == p)
                    for (int e = 0; e < NEXP; ++e)
                        if (res[(size_t) l][(size_t) e]) owner.push_back(l * NEXP + e);
            if (p == ec.arena_pool)
                std::stable_sort(owner.begin() + ec.s0[p], owner.end(),
                                 [&](int a, int b) { return (*arena_score)[(size_t) a] < (*arena_score)[(size_t) b]; });
            for (int s = ec.s0[p]; s < (int) owner.size(); ++s) slot_of[(size_t) owner[(size_t) s]] = s;
            ec.n[p] = (int) owner.size() - ec.s0[p];
            if (ec.n[p] < 2 * MAXT * TOPK)
                throw std::runtime_error("expert cache: pool " + std::to_string(p) + " has " + std::to_string(ec.n[p]) + " slots, a window needs " +
                                         std::to_string(2 * MAXT * TOPK) + " (fewer experts in RAM)");
            ec.dn_off[p] = sizes[(size_t) p].first;
            ec.slot_bytes[p] = sizes[(size_t) p].first + sizes[(size_t) p].second;
            if (p == ec.arena_pool) continue;
            ck(cudaMalloc(&ec.pool[p], (size_t) ec.n[p] * ec.slot_bytes[p]), "expert cache: slots");
            if (track) track->push_back(ec.pool[p]);
            c.bytes += (size_t) ec.n[p] * ec.slot_bytes[p];
        }
        ec.n_slots = (int) owner.size();
        ec.arena_full = arena_score && ec.n_slots == NL * NEXP;
        std::vector<const char*> epg(hgu), epd(hdn);
        for (int s = 0; s < ec.n_slots; ++s) {
            const int i = owner[(size_t) s], p = ec.pool_of[i / NEXP];
            if (p == ec.arena_pool) continue;
            const LayerW& L = c.L[(size_t) (i / NEXP)];
            char* at = ec.pool[p] + (size_t) (s - ec.s0[p]) * ec.slot_bytes[p];
            ck(cudaMemcpy(at, hgu[(size_t) i], L.gu_e_stride, cudaMemcpyDefault), "expert cache: fill");
            ck(cudaMemcpy(at + ec.dn_off[p], hdn[(size_t) i], L.down_e_stride, cudaMemcpyDefault), "expert cache: fill");
            epg[(size_t) i] = at;
            epd[(size_t) i] = at + ec.dn_off[p];
        }
        ec.ep_gu = put<const char*>(epg.data(), epg.size() * sizeof(char*));
        ec.ep_dn = put<const char*>(epd.data(), epd.size() * sizeof(char*));
        ec.host_gu = put<const char*>(hgu.data(), hgu.size() * sizeof(char*));
        ec.host_dn = put<const char*>(hdn.data(), hdn.size() * sizeof(char*));
        c.ec_host_gu = hgu;
        c.ec_host_dn = hdn;
        ec.slot_of = put<int>(slot_of.data(), slot_of.size() * sizeof(int));
        c.ec_owner0 = owner;
        c.ec_slot0 = slot_of;
        ec.owner = put<int>(owner.data(), owner.size() * sizeof(int));
        const std::vector<unsigned char> ref((size_t) ec.n_slots, 0);
        ec.ref = put<unsigned char>(ref.data(), ref.size());
        ec.hand = put<int>(ec.s0, sizeof ec.s0);   // each pool's hand at its first slot
        const int none[EC_POOLS] = {};
        ec.lent = put<int>(none, sizeof none);
        for (int l = 0; l < NL; ++l) {
            c.L[(size_t) l].gu_e.ep = ec.ep_gu + (size_t) l * NEXP;
            c.L[(size_t) l].down_e.ep = ec.ep_dn + (size_t) l * NEXP;
        }
    }
    // row r of t (counting every matrix's rows, in order), which must be one of its rows: a row list made from the model's
    // geometry would otherwise read the next tensor's bytes from the mapping when a GGUF's tensor is shorter than it
    static const uint8_t* row_of(const Tensor& t, int r, size_t row_bytes) {
        if (r < 0 || r >= t.nrows())
            throw std::runtime_error(t.name + ": row " + std::to_string(r) + " asked for, it has " + std::to_string(t.nrows()));
        return t.data + (size_t) r * row_bytes;
    }
    // rows `rows` of a 2-D F32 tensor (ne1 indexes rows)
    float* f32_rows(const Tensor& t, const std::vector<int>& rows, size_t row_floats) {
        if (t.type != T_F32) throw std::runtime_error(t.name + " is not F32");
        if ((size_t) t.ne[0] != row_floats)
            throw std::runtime_error(t.name + " is " + std::to_string(t.ne[0]) + " floats a row, not the " + std::to_string(row_floats) +
                                     " its reader takes");
        std::vector<float> h(rows.size() * (size_t) t.ne[0]);
        for (size_t i = 0; i < rows.size(); ++i)
            std::memcpy(&h[i * t.ne[0]], row_of(t, rows[i], (size_t) t.ne[0] * 4), (size_t) t.ne[0] * 4);
        return put<float>(h.data(), h.size() * 4);
    }
    // Q8_0 -> bf16, the whole tensor; F32 -> bf16 likewise
    uint16_t* bf16(const Tensor& t) {
        const size_t n = (size_t) (t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]);
        std::vector<uint16_t> h(n);
        if (t.type == T_F32) {
            const float* f = (const float*) t.data;
            for (size_t i = 0; i < n; ++i) h[i] = f32_to_bf16(f[i]);
        } else if (t.type == T_Q8_0) {
            for (size_t b = 0; b < n / 32; ++b) {
                const uint8_t* blk = t.data + b * 34;
                uint16_t dh;
                std::memcpy(&dh, blk, 2);
                const float d = f16_to_f32(dh);
                for (int j = 0; j < 32; ++j) h[b * 32 + j] = f32_to_bf16(d * (float) (int8_t) blk[2 + j]);
            }
        } else if (t.type == T_BF16) {
            std::memcpy(h.data(), t.data, n * 2);
        } else {
            std::vector<float> f(n);
            conv::dequantize(t.type, t.data, n, f.data());
            for (size_t i = 0; i < n; ++i) h[i] = f32_to_bf16(f[i]);
        }
        return put<uint16_t>(h.data(), h.size() * 2);
    }
    // rows [r0, r1) of a 2-D tensor as bf16 (e.g. inject rows sliced from merged hc_*_down_inject.weight)
    uint16_t* bf16_rows(const Tensor& t, int r0, int r1) {
        row_range(t, r0, r1);
        const size_t cols = (size_t) t.ne[0], nr = (size_t) (r1 - r0), n = nr * cols;
        const size_t rb = t.row_bytes();
        std::vector<uint16_t> h(n);
        if (t.type == T_BF16) {
            std::memcpy(h.data(), t.data + (size_t) r0 * rb, n * 2);
        } else {
            std::vector<float> f(n);
            conv::dequantize(t.type, t.data + (size_t) r0 * rb, n, f.data());
            for (size_t i = 0; i < n; ++i) h[i] = f32_to_bf16(f[i]);
        }
        return put<uint16_t>(h.data(), h.size() * 2);
    }
    // rows [r0, r1) of a 2-D tensor as split Q8_0 (e.g. down rows sliced from merged hc_*_down_inject.weight)
    Q8S q8split_rows(const Tensor& t, int r0, int r1) {
        row_range(t, r0, r1);
        const size_t cols = (size_t) t.ne[0], nr = (size_t) (r1 - r0), n = nr * cols;
        if (cols % 32) throw std::runtime_error(t.name + ": q8split_rows needs row width multiple of 32");
        const size_t rb = t.row_bytes();
        const uint8_t* src = t.data + (size_t) r0 * rb;
        if (t.type == T_Q8_0) {
            std::vector<int8_t> q(n);
            std::vector<uint16_t> d(n / 32);
            for (size_t b = 0; b < n / 32; ++b) {
                const uint8_t* blk = src + b * 34;
                std::memcpy(&d[b], blk, 2);
                std::memcpy(&q[b * 32], blk + 2, 32);
            }
            Q8S s;
            s.q = put<int8_t>(q.data(), q.size());
            s.d = put<uint16_t>(d.data(), d.size() * 2);
            return s;
        }
        if (t.type == T_BF16) return q8split_bf16(reinterpret_cast<const uint16_t*>(src), n);
        std::vector<float> f(n);
        conv::dequantize(t.type, src, n, f.data());
        std::vector<uint8_t> q8(n / 32 * 34);
        conv::quantize_q8_0(f.data(), n, q8.data());
        std::vector<int8_t> q(n);
        std::vector<uint16_t> d(n / 32);
        for (size_t b = 0; b < n / 32; ++b) {
            std::memcpy(&d[b], &q8[b * 34], 2);
            std::memcpy(&q[b * 32], &q8[b * 34 + 2], 32);
        }
        Q8S s;
        s.q = put<int8_t>(q.data(), q.size());
        s.d = put<uint16_t>(d.data(), d.size() * 2);
        return s;
    }
    // a dense matrix for q8s_gemv: Q8_0 slices move to the split layout (other types stay as they are).
    // Note: rows()/rows2()/rows3()/cols() already upload T_Q8_0 directly into w.s.q/w.s.d via pinned DMA,
    // eliminating the legacy H2D -> D2H -> cudaFree -> H2D round-trip completely.
    DW dense(DW w) {
        if (w.type != T_Q8_0 || w.s.q != nullptr) return w;
        const size_t bytes = (size_t) w.n_out * w.row_bytes, nblk = bytes / 34;
        std::vector<uint8_t> h(bytes);
        sync();
        ck(cudaMemcpy(h.data(), w.p, bytes, cudaMemcpyDeviceToHost), "dense: download");
        if (store) store->free_dev(c.dev, w.p, bytes);   // the upload just before: its room is used again
        else ck(cudaFree(w.p), "dense: free");
        if (track) track->erase(std::remove(track->begin(), track->end(), (void*) w.p), track->end());   // not freed twice
        c.bytes -= bytes;
        std::vector<int8_t> q(nblk * 32);
        std::vector<uint16_t> d(nblk);
        for (size_t b = 0; b < nblk; ++b) {
            std::memcpy(&d[b], &h[b * 34], 2);
            std::memcpy(&q[b * 32], &h[b * 34 + 2], 32);
        }
        w.p = nullptr;
        w.s.q = put<int8_t>(q.data(), q.size());
        w.s.d = put<uint16_t>(d.data(), d.size() * 2);
        return w;
    }
    // Stream Q8_0 rows directly into split device buffers (dq, dd) through double-buffered pinned host staging.
    void stream_q8s_rows(const Tensor& t, const std::vector<int>& rs, size_t& blk_off, int8_t* dq, uint16_t* dd) {
        const size_t rb = t.row_bytes();
        const size_t blks_per_row = rb / 34u;
        if (rs.empty() || blks_per_row == 0) return;
        if (store || !ensure_pin()) {
            const size_t nblk = rs.size() * blks_per_row;
            std::vector<int8_t> q(nblk * 32u);
            std::vector<uint16_t> d(nblk);
            size_t bi = 0;
            for (int r : rs) {
                const uint8_t* src = row_of(t, r, rb);
                for (size_t b = 0; b < blks_per_row; ++b, ++bi) {
                    std::memcpy(&d[bi], src + b * 34u, 2u);
                    std::memcpy(&q[bi * 32u], src + b * 34u + 2u, 32u);
                }
            }
            upload_bytes(dq + blk_off * 32u, q.data(), q.size());
            upload_bytes(dd + blk_off, d.data(), d.size() * 2u);
            blk_off += nblk;
            return;
        }
        const size_t max_rows = (std::max)(size_t{1}, (PIN_BYTES / 34u) / blks_per_row);
        for (size_t i0 = 0; i0 < rs.size(); i0 += max_rows) {
            const size_t nr = (std::min)(max_rows, rs.size() - i0);
            const size_t cblks = nr * blks_per_row;
            uint8_t* pb = next_pin();
            int8_t* pq = reinterpret_cast<int8_t*>(pb);
            uint16_t* pd = reinterpret_cast<uint16_t*>(pb + cblks * 32u);
            size_t bi = 0;
            for (size_t k = 0; k < nr; ++k) {
                const uint8_t* src = row_of(t, rs[i0 + k], rb);
                for (size_t b = 0; b < blks_per_row; ++b, ++bi) {
                    std::memcpy(&pd[bi], src + b * 34u, 2u);
                    std::memcpy(&pq[bi * 32u], src + b * 34u + 2u, 32u);
                }
            }
            ck(cudaMemcpyAsync(dq + blk_off * 32u, pq, cblks * 32u, cudaMemcpyHostToDevice, st_), "q8s rows q");
            ck(cudaMemcpyAsync(dd + blk_off, pd, cblks * 2u, cudaMemcpyHostToDevice, st_), "q8s rows d");
            ck(cudaEventRecord(ev_[slot_], st_), "q8s rows ev");
            blk_off += cblks;
        }
    }
    // bf16 values [n] as the split int8 layout (per 32 values: d = amax / 127, ggml's rounding)
    Q8S q8split_bf16(const uint16_t* v, size_t n) {
        std::vector<int8_t> q(n);
        std::vector<uint16_t> d(n / 32);
        for (size_t b = 0; b < n / 32; ++b) {
            float x[32], amax = 0.f;
            for (int j = 0; j < 32; ++j) {
                const uint32_t u = (uint32_t) v[b * 32 + j] << 16;
                std::memcpy(&x[j], &u, 4);
                amax = std::max(amax, std::fabs(x[j]));
            }
            const float dd = amax / 127.0f, id = dd > 0.f ? 1.0f / dd : 0.f;
            for (int j = 0; j < 32; ++j) q[b * 32 + j] = (int8_t) std::lround(x[j] * id);
            d[b] = f32_to_f16(dd);
        }
        Q8S s;
        s.q = put<int8_t>(q.data(), q.size());
        s.d = put<uint16_t>(d.data(), d.size() * 2);
        return s;
    }
    // a whole Q8_0 tensor as int8 values and f16 scales
    Q8S q8split(const Tensor& t) {
        if (t.type != T_Q8_0) throw std::runtime_error(t.name + ": q8split needs Q8_0");
        const size_t n = (size_t) (t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]);
        std::vector<int8_t> q(n);
        std::vector<uint16_t> d(n / 32);
        for (size_t b = 0; b < n / 32; ++b) {
            const uint8_t* blk = t.data + b * 34;
            std::memcpy(&d[b], blk, 2);
            std::memcpy(&q[b * 32], blk + 2, 32);
        }
        Q8S s;
        s.q = put<int8_t>(q.data(), q.size());
        s.d = put<uint16_t>(d.data(), d.size() * 2);
        return s;
    }
    // whole rows of a quantized 2-D tensor (or of matrix `mat` of a 3-D one).
    // For T_Q8_0, splits directly into pinned staging -> w.s.q / w.s.d with zero H2D->D2H->H2D round-trip.
    DW rows(const Tensor& t, const std::vector<int>& rows) {
        DW w;
        w.type = t.type;
        w.n_in = (int) t.ne[0];
        w.n_out = (int) rows.size();
        w.row_bytes = t.row_bytes();
        if (t.type == T_Q8_0) {
            const size_t nblk = rows.size() * (w.row_bytes / 34u);
            w.s.q = static_cast<int8_t*>(alloc_dev(nblk * 32u));
            w.s.d = static_cast<uint16_t*>(alloc_dev(nblk * 2u));
            size_t off = 0;
            stream_q8s_rows(t, rows, off, w.s.q, w.s.d);
            return w;
        }
        std::vector<uint8_t> h(rows.size() * w.row_bytes);
        for (size_t i = 0; i < rows.size(); ++i) std::memcpy(&h[i * w.row_bytes], row_of(t, rows[i], w.row_bytes), w.row_bytes);
        w.p = put<uint8_t>(h.data(), h.size());
        return w;
    }
    // rows r1 of t1 then rows r2 of t2 (same type and row width), one matrix
    DW rows2(const Tensor& t1, const std::vector<int>& r1, const Tensor& t2, const std::vector<int>& r2) {
        if (t1.type != t2.type || t1.ne[0] != t2.ne[0]) throw std::runtime_error(t1.name + " and " + t2.name + " do not stack");
        DW w;
        w.type = t1.type;
        w.n_in = (int) t1.ne[0];
        w.n_out = (int) (r1.size() + r2.size());
        w.row_bytes = t1.row_bytes();
        if (t1.type == T_Q8_0) {
            const size_t nblk = (size_t) w.n_out * (w.row_bytes / 34u);
            w.s.q = static_cast<int8_t*>(alloc_dev(nblk * 32u));
            w.s.d = static_cast<uint16_t*>(alloc_dev(nblk * 2u));
            size_t off = 0;
            stream_q8s_rows(t1, r1, off, w.s.q, w.s.d);
            stream_q8s_rows(t2, r2, off, w.s.q, w.s.d);
            return w;
        }
        std::vector<uint8_t> h((size_t) w.n_out * w.row_bytes);
        size_t o = 0;
        for (int r : r1) { std::memcpy(&h[o], row_of(t1, r, w.row_bytes), w.row_bytes); o += w.row_bytes; }
        for (int r : r2) { std::memcpy(&h[o], row_of(t2, r, w.row_bytes), w.row_bytes); o += w.row_bytes; }
        w.p = put<uint8_t>(h.data(), h.size());
        return w;
    }
#if FNX_27B
    // rows r1 of t1, r2 of t2, then r3 of t3, one matrix
    DW rows3(const Tensor& t1, const std::vector<int>& r1, const Tensor& t2, const std::vector<int>& r2, const Tensor& t3,
             const std::vector<int>& r3) {
        for (const Tensor* t : {&t2, &t3})
            if (t1.type != t->type || t1.ne[0] != t->ne[0]) throw std::runtime_error(t1.name + " and " + t->name + " do not stack");
        DW w;
        w.type = t1.type;
        w.n_in = (int) t1.ne[0];
        w.n_out = (int) (r1.size() + r2.size() + r3.size());
        w.row_bytes = t1.row_bytes();
        if (t1.type == T_Q8_0) {
            const size_t nblk = (size_t) w.n_out * (w.row_bytes / 34u);
            w.s.q = static_cast<int8_t*>(alloc_dev(nblk * 32u));
            w.s.d = static_cast<uint16_t*>(alloc_dev(nblk * 2u));
            size_t off = 0;
            stream_q8s_rows(t1, r1, off, w.s.q, w.s.d);
            stream_q8s_rows(t2, r2, off, w.s.q, w.s.d);
            stream_q8s_rows(t3, r3, off, w.s.q, w.s.d);
            return w;
        }
        std::vector<uint8_t> h((size_t) w.n_out * w.row_bytes);
        size_t o = 0;
        for (const auto& [t, rs] : {std::pair{&t1, &r1}, std::pair{&t2, &r2}, std::pair{&t3, &r3}})
            for (int r : *rs) { std::memcpy(&h[o], row_of(*t, r, w.row_bytes), w.row_bytes); o += w.row_bytes; }
        w.p = put<uint8_t>(h.data(), h.size());
        return w;
    }
#endif
    // rows `rows` of a single 2-D tensor as f32 (F32, Q8_0, BF16, etc.)
    float* f32_rows_any(const Tensor& t, const std::vector<int>& rows, size_t row_floats) {
        const size_t n = (size_t) t.ne[0];
        if (n != row_floats)
            throw std::runtime_error(t.name + " is " + std::to_string(n) + " floats a row, not the " + std::to_string(row_floats) +
                                     " its reader takes");
        const size_t rb = t.row_bytes();
        std::vector<float> h(rows.size() * n);
        for (size_t i = 0; i < rows.size(); ++i) {
            const uint8_t* row = row_of(t, rows[i], rb);
            conv::dequantize(t.type, row, n, &h[i * n]);
        }
        return put<float>(h.data(), h.size() * 4);
    }
    // rows `rows` of t1 then of t2 as f32 (F32 rows as they are, Q8_0 rows dequantized)
    float* f32_rows2(const Tensor& t1, const Tensor& t2, const std::vector<int>& rows, size_t row_floats) {
        std::vector<float> h;
        for (const Tensor* t : {&t1, &t2}) {
            const size_t n = (size_t) t->ne[0];
            if (n != row_floats)
                throw std::runtime_error(t->name + " is " + std::to_string(n) + " floats a row, not the " + std::to_string(row_floats) +
                                         " its reader takes");
            for (int r : rows) {
                if (t->type == T_F32) {
                    const float* row = (const float*) row_of(*t, r, n * 4);
                    h.insert(h.end(), row, row + n);
                } else if (t->type == T_Q8_0 && n % 32 == 0) {
                    const uint8_t* row = row_of(*t, r, t->row_bytes());
                    for (size_t b = 0; b < n / 32; ++b) {
                        uint16_t dh;
                        std::memcpy(&dh, row + b * 34, 2);
                        const float d = f16_to_f32(dh);
                        for (int j = 0; j < 32; ++j) h.push_back(d * (float) (int8_t) row[b * 34 + 2 + j]);
                    }
                } else {
                    throw std::runtime_error(t->name + " is neither F32 nor Q8_0");
                }
            }
        }
        return put<float>(h.data(), h.size() * 4);
    }
    // every row, keeping input blocks `blocks` (block indices along ne0) of each: a column slice.
    // For T_Q8_0, splits directly into pinned staging -> w.s.q / w.s.d with zero H2D->D2H->H2D round-trip.
    DW cols(const Tensor& t, const std::vector<int>& blocks) {
        const TypeInfo ti = block32(t);
        DW w;
        w.type = t.type;
        w.n_in = (int) blocks.size() * ti.block;
        w.n_out = (int) t.ne[1];
        w.row_bytes = blocks.size() * ti.bytes;
        const size_t src_row = t.row_bytes();
        for (int b : blocks)
            if (b < 0 || (size_t) (b + 1) * ti.bytes > src_row)
                throw std::runtime_error(t.name + ": block " + std::to_string(b) + " asked for, a row has " + std::to_string(src_row / ti.bytes));
        if (t.type == T_Q8_0) {
            const size_t blks_per_row = blocks.size();
            const size_t nblk = (size_t) w.n_out * blks_per_row;
            w.s.q = static_cast<int8_t*>(alloc_dev(nblk * 32u));
            w.s.d = static_cast<uint16_t*>(alloc_dev(nblk * 2u));
            if (store || !ensure_pin()) {
                std::vector<int8_t> q(nblk * 32u);
                std::vector<uint16_t> d(nblk);
                size_t bi = 0;
                for (int r = 0; r < w.n_out; ++r) {
                    const uint8_t* sr = t.data + (size_t) r * src_row;
                    for (size_t b = 0; b < blks_per_row; ++b, ++bi) {
                        const uint8_t* sb = sr + (size_t) blocks[b] * 34u;
                        std::memcpy(&d[bi], sb, 2u);
                        std::memcpy(&q[bi * 32u], sb + 2u, 32u);
                    }
                }
                upload_bytes(w.s.q, q.data(), q.size());
                upload_bytes(w.s.d, d.data(), d.size() * 2u);
                return w;
            }
            const size_t max_rows = (std::max)(size_t{1}, (PIN_BYTES / 34u) / (std::max)(size_t{1}, blks_per_row));
            size_t blk_off = 0;
            for (int r0 = 0; r0 < w.n_out; r0 += (int) max_rows) {
                const int nr = (std::min)((int) max_rows, w.n_out - r0);
                const size_t cblks = (size_t) nr * blks_per_row;
                uint8_t* pb = next_pin();
                int8_t* pq = reinterpret_cast<int8_t*>(pb);
                uint16_t* pd = reinterpret_cast<uint16_t*>(pb + cblks * 32u);
                size_t bi = 0;
                for (int k = 0; k < nr; ++k) {
                    const uint8_t* sr = t.data + (size_t) (r0 + k) * src_row;
                    for (size_t b = 0; b < blks_per_row; ++b, ++bi) {
                        const uint8_t* sb = sr + (size_t) blocks[b] * 34u;
                        std::memcpy(&pd[bi], sb, 2u);
                        std::memcpy(&pq[bi * 32u], sb + 2u, 32u);
                    }
                }
                ck(cudaMemcpyAsync(w.s.q + blk_off * 32u, pq, cblks * 32u, cudaMemcpyHostToDevice, st_), "q8s cols q");
                ck(cudaMemcpyAsync(w.s.d + blk_off, pd, cblks * 2u, cudaMemcpyHostToDevice, st_), "q8s cols d");
                ck(cudaEventRecord(ev_[slot_], st_), "q8s cols ev");
                blk_off += cblks;
            }
            return w;
        }
        std::vector<uint8_t> h((size_t) w.n_out * w.row_bytes);
        for (int r = 0; r < w.n_out; ++r)
            for (size_t b = 0; b < blocks.size(); ++b)
                std::memcpy(&h[(size_t) r * w.row_bytes + b * ti.bytes], t.data + (size_t) r * src_row + (size_t) blocks[b] * ti.bytes, ti.bytes);
        w.p = put<uint8_t>(h.data(), h.size());
        return w;
    }
    // per expert: rows [r0, r1) (gate / up), expert-major
    static void row_range(const Tensor& t, int r0, int r1) {
        if (r0 < 0 || r1 <= r0 || r1 > t.ne[1])
            throw std::runtime_error(t.name + ": rows [" + std::to_string(r0) + ", " + std::to_string(r1) + ") asked for, it has " +
                                     std::to_string(t.ne[1]) + " a matrix");
    }
    DW expert_rows(const Tensor& t, int r0, int r1, size_t& stride) {
        row_range(t, r0, r1);
        DW w;
        w.type = t.type;
        w.n_in = (int) t.ne[0];
        w.n_out = r1 - r0;
        w.row_bytes = t.row_bytes();
        stride = (size_t) w.n_out * w.row_bytes;
        const size_t src_mat = (size_t) t.ne[1] * w.row_bytes;
        std::vector<uint8_t> h((size_t) t.ne[2] * stride);
        for (int64_t e = 0; e < t.ne[2]; ++e) std::memcpy(&h[e * stride], t.data + e * src_mat + (size_t) r0 * w.row_bytes, stride);
        w.p = put<uint8_t>(h.data(), h.size());
        return w;
    }
    // per expert: rows [r0, r1) of t1 then of t2 (gate; up), expert-major.
    // When gate and up have different quant types (standard llama.cpp Q4_K_M / Q5_K_M / IQ3_M recipes),
    // upcast at load time into unified Q8_0 (verbatim memcpy for any half already Q8_0, dequant+Q8_0 for the other).
    DW expert_rows2(const Tensor& t1, const Tensor& t2, int r0, int r1, size_t& stride, const char** host_of = nullptr) {
        if (t1.ne[0] != t2.ne[0] || t1.ne[2] != t2.ne[2]) throw std::runtime_error(t1.name + " and " + t2.name + " do not stack");
        row_range(t1, r0, r1);
        row_range(t2, r0, r1);
        if (t1.type != t2.type) {
            if (t1.ne[0] % 32 != 0)
                throw std::runtime_error(t1.name + " and " + t2.name + ": mixed gate/up width is not a multiple of 32");
            DW w;
            w.type = T_Q8_0;
            w.n_in = (int) t1.ne[0];
            w.n_out = 2 * (r1 - r0);
            w.row_bytes = (size_t) (w.n_in / 32) * 34;
            stride = (size_t) w.n_out * w.row_bytes;
            std::vector<uint8_t> tmp;
            const size_t bytes = (size_t) t1.ne[2] * stride;
            uint8_t* h = expert_buf(bytes, host_of, tmp);
            conv::pack_mixed_expert_rows2_q8_0(t1, t2, r0, r1, h, w.row_bytes, stride);
            place(w, h, bytes, stride, host_of);
            return w;
        }
        DW w;
        w.type = t1.type;
        w.n_in = (int) t1.ne[0];
        w.n_out = 2 * (r1 - r0);
        w.row_bytes = t1.row_bytes();
        stride = (size_t) w.n_out * w.row_bytes;
        const size_t half = (size_t) (r1 - r0) * w.row_bytes, src_mat = (size_t) t1.ne[1] * w.row_bytes;
        std::vector<uint8_t> tmp;
        const size_t bytes = (size_t) t1.ne[2] * stride;
        uint8_t* h = expert_buf(bytes, host_of, tmp);
        for (int64_t e = 0; e < t1.ne[2]; ++e) {
            std::memcpy(&h[e * stride], t1.data + e * src_mat + (size_t) r0 * w.row_bytes, half);
            std::memcpy(&h[e * stride + half], t2.data + e * src_mat + (size_t) r0 * w.row_bytes, half);
        }
        place(w, h, bytes, stride, host_of);
        return w;
    }
    // per expert from merged ffn_gate_up_exps [N, 2*FF, NEXP]: rows [r0, r1) then [FF + r0, FF + r1), expert-major
    DW expert_rows_gu(const Tensor& t, int r0, int r1, size_t& stride, const char** host_of = nullptr) {
        if (t.ne[1] != 2 * FF)
            throw std::runtime_error(t.name + ": expected " + std::to_string(2 * FF) + " merged gate+up rows, got " + std::to_string(t.ne[1]));
        row_range(t, r0, r1);
        row_range(t, FF + r0, FF + r1);
        DW w;
        w.type = t.type;
        w.n_in = (int) t.ne[0];
        w.n_out = 2 * (r1 - r0);
        w.row_bytes = t.row_bytes();
        stride = (size_t) w.n_out * w.row_bytes;
        const size_t half = (size_t) (r1 - r0) * w.row_bytes, src_mat = (size_t) t.ne[1] * w.row_bytes;
        std::vector<uint8_t> tmp;
        const size_t bytes = (size_t) t.ne[2] * stride;
        uint8_t* h = expert_buf(bytes, host_of, tmp);
        for (int64_t e = 0; e < t.ne[2]; ++e) {
            std::memcpy(&h[e * stride], t.data + e * src_mat + (size_t) r0 * w.row_bytes, half);
            std::memcpy(&h[e * stride + half], t.data + e * src_mat + (size_t) (FF + r0) * w.row_bytes, half);
        }
        place(w, h, bytes, stride, host_of);
        return w;
    }
    // f32 tensors' rows one after another
    float* f32_cat(const Tensor& t1, const Tensor& t2, size_t row_floats) {
        if (t1.type != T_F32 || t2.type != T_F32 || t1.ne[0] != t2.ne[0]) throw std::runtime_error(t1.name + " and " + t2.name + " do not stack");
        if ((size_t) t1.ne[0] != row_floats)
            throw std::runtime_error(t1.name + " is " + std::to_string(t1.ne[0]) + " floats a row, not the " + std::to_string(row_floats) +
                                     " its reader takes");
        std::vector<float> h((const float*) t1.data, (const float*) t1.data + t1.ne[0] * t1.ne[1]);
        h.insert(h.end(), (const float*) t2.data, (const float*) t2.data + t2.ne[0] * t2.ne[1]);
        return put<float>(h.data(), h.size() * 4);
    }
    // Row-sharded exact FP32 router: rows [r0, r0 + nr) of t1 followed by all rows of t2 (shared expert gate)
    float* f32_cat_shard(const Tensor& t1, int r0, int nr, const Tensor& t2, size_t row_floats) {
        if (t1.type != T_F32 || t2.type != T_F32 || t1.ne[0] != t2.ne[0]) throw std::runtime_error(t1.name + " and " + t2.name + " do not stack");
        if ((size_t) t1.ne[0] != row_floats || r0 < 0 || nr <= 0 || r0 + nr > t1.ne[1])
            throw std::runtime_error(t1.name + ": invalid router shard [" + std::to_string(r0) + ", +" + std::to_string(nr) + ")");
        const float* p1 = (const float*) t1.data + (size_t) r0 * row_floats;
        std::vector<float> h(p1, p1 + (size_t) nr * row_floats);
        h.insert(h.end(), (const float*) t2.data, (const float*) t2.data + (size_t) t2.ne[0] * t2.ne[1]);
        return put<float>(h.data(), h.size() * 4);
    }
    uint16_t* bf16_cat(const Tensor& t1, const Tensor& t2, size_t row_floats) {
        if (t1.ne[0] != t2.ne[0] || (size_t) t1.ne[0] != row_floats)
            throw std::runtime_error(t1.name + " and " + t2.name + " do not stack as bf16");
        const size_t n1 = (size_t) (t1.ne[0] * t1.ne[1]), n2 = (size_t) (t2.ne[0] * t2.ne[1]);
        std::vector<uint16_t> h(n1 + n2);
        auto fill = [&](const Tensor& t, size_t dst_off, size_t cnt) {
            if (t.type == T_BF16) {
                std::memcpy(h.data() + dst_off, t.data, cnt * 2);
            } else if (t.type == T_F32) {
                const float* f = (const float*) t.data;
                for (size_t i = 0; i < cnt; ++i) h[dst_off + i] = f32_to_bf16(f[i]);
            } else {
                std::vector<float> f(cnt);
                conv::dequantize(t.type, t.data, cnt, f.data());
                for (size_t i = 0; i < cnt; ++i) h[dst_off + i] = f32_to_bf16(f[i]);
            }
        };
        fill(t1, 0, n1);
        fill(t2, n1, n2);
        return put<uint16_t>(h.data(), h.size() * 2);
    }
    // per expert: every row, input blocks [b0, b1) (in 32-value units) (down), expert-major.
    // Supports both 32-value block types (direct slice) and 256-value super-block types (direct slice when
    // aligned to the super-block, e.g. Qwen4 TP2 ffs=256; lossless Q8_0 slice conversion when unaligned, e.g. TP4 ffs=128).
    DW expert_cols(const Tensor& t, int b0, int b1, size_t& stride, const char** host_of = nullptr) {
        const TypeInfo ti = type_info(t.type);
        const int c0 = b0 * 32, c1 = b1 * 32;
        if (c0 < 0 || c1 <= c0 || c1 > t.ne[0])
            throw std::runtime_error(t.name + ": columns [" + std::to_string(c0) + ", " + std::to_string(c1) + ") asked for, a row has " +
                                     std::to_string(t.ne[0]));
        const size_t src_row = t.row_bytes(), src_mat = (size_t) t.ne[1] * src_row;
        if (c0 % ti.block == 0 && c1 % ti.block == 0) {
            const int sb0 = c0 / ti.block, sb1 = c1 / ti.block;
            DW w;
            w.type = t.type;
            w.n_in = c1 - c0;
            w.n_out = (int) t.ne[1];
            w.row_bytes = (size_t) (sb1 - sb0) * ti.bytes;
            stride = (size_t) w.n_out * w.row_bytes;
            std::vector<uint8_t> tmp;
            const size_t bytes = (size_t) t.ne[2] * stride;
            uint8_t* h = expert_buf(bytes, host_of, tmp);
            for (int64_t e = 0; e < t.ne[2]; ++e)
                for (int r = 0; r < w.n_out; ++r)
                    std::memcpy(&h[e * stride + (size_t) r * w.row_bytes],
                                t.data + e * src_mat + (size_t) r * src_row + (size_t) sb0 * ti.bytes, w.row_bytes);
            place(w, h, bytes, stride, host_of);
            return w;
        }
        // Unaligned column slice of a 256-weight super-block quant (e.g. Q4_K/Q5_K/IQ4_XS with ffs=128 on TP4):
        // Default ON (FNX_DOWN_128=1): 0-ULP bit-exact 128-element half-superblocks (exact FP32 d*sc*d8, zero FP16 sub-block loss):
        //   - Q4_K -> Q4_K_128 (80 B/128w, same size as lossy Q4_1, -16.7% vs Q5_1)
        //   - Q5_K -> Q5_K_128 (96 B/128w, same size as lossy Q5_1)
        //   - IQ4_XS -> IQ4_XS_128 (72 B/128w, same size as lossy IQ4_NL)
        // Opt-out FNX_DOWN_128=0 falls back to legacy 32-block slice repackers; FNX_SLICE_Q8=1 forces Q8_0.
        static const bool force_q8 = env_flag("FNX_SLICE_Q8");
        static const bool down_128 = env_int("FNX_DOWN_128", 1) != 0;
        if (!force_q8 && down_128 && (c0 % 128 == 0 && c1 % 128 == 0) &&
            (t.type == T_Q4_K || t.type == T_Q5_K || t.type == T_IQ4_XS)) {
            DW w;
            if (t.type == T_Q4_K) w.type = T_Q4_K_128;
            else if (t.type == T_Q5_K) w.type = T_Q5_K_128;
            else w.type = T_IQ4_XS_128;
            const size_t blk_b = (w.type == T_Q4_K_128) ? sizeof(conv::block_q4_K_128)
                                                        : (w.type == T_Q5_K_128 ? sizeof(conv::block_q5_K_128) : sizeof(conv::block_iq4_xs_128));
            w.n_in = c1 - c0;
            w.n_out = (int) t.ne[1];
            w.row_bytes = (size_t) (w.n_in / 128) * blk_b;
            stride = (size_t) w.n_out * w.row_bytes;
            std::vector<uint8_t> tmp;
            const size_t bytes = (size_t) t.ne[2] * stride;
            uint8_t* h = expert_buf(bytes, host_of, tmp);
            for (int64_t e = 0; e < t.ne[2]; ++e) {
                for (int r = 0; r < w.n_out; ++r) {
                    const uint8_t* sr = t.data + e * src_mat + (size_t) r * src_row;
                    uint8_t* dr = &h[e * stride + (size_t) r * w.row_bytes];
                    if (t.type == T_Q4_K) conv::slice_q4k_to_q4k_128(sr, c0, c1, dr);
                    else if (t.type == T_Q5_K) conv::slice_q5k_to_q5k_128(sr, c0, c1, dr);
                    else conv::slice_iq4xs_to_iq4xs_128(sr, c0, c1, dr);
                }
            }
            place(w, h, bytes, stride, host_of);
            return w;
        }
        static const bool down_q41 = env_int("FNX_DOWN_Q41", 0) != 0;
        if (!force_q8 && (t.type == T_Q4_K || t.type == T_Q5_K || t.type == T_IQ4_XS)) {
            DW w;
            if (t.type == T_IQ4_XS) w.type = T_IQ4_NL;
            else if (t.type == T_Q4_K && down_q41) w.type = T_Q4_1;
            else w.type = T_Q5_1;
            const size_t blk_b = (w.type == T_IQ4_NL) ? 18 : (w.type == T_Q4_1 ? 20 : 24);
            w.n_in = c1 - c0;
            w.n_out = (int) t.ne[1];
            w.row_bytes = (size_t) (w.n_in / 32) * blk_b;
            stride = (size_t) w.n_out * w.row_bytes;
            std::vector<uint8_t> tmp;
            const size_t bytes = (size_t) t.ne[2] * stride;
            uint8_t* h = expert_buf(bytes, host_of, tmp);
            for (int64_t e = 0; e < t.ne[2]; ++e) {
                for (int r = 0; r < w.n_out; ++r) {
                    const uint8_t* sr = t.data + e * src_mat + (size_t) r * src_row;
                    uint8_t* dr = &h[e * stride + (size_t) r * w.row_bytes];
                    if (t.type == T_Q4_K) {
                        if (down_q41) conv::slice_q4k_to_q4_1(sr, c0, w.n_in, dr);
                        else conv::slice_q4k_to_q5_1(sr, c0, c1, dr);
                    } else if (t.type == T_Q5_K) conv::slice_q5k_to_q5_1(sr, c0, c1, dr);
                    else conv::slice_iq4xs_to_iq4_nl(sr, c0, c1, dr);
                }
            }
            place(w, h, bytes, stride, host_of);
            return w;
        }
        DW w;
        w.type = T_Q8_0;
        w.n_in = c1 - c0;
        w.n_out = (int) t.ne[1];
        w.row_bytes = (size_t) (w.n_in / 32) * 34;
        stride = (size_t) w.n_out * w.row_bytes;
        std::vector<uint8_t> tmp;
        const size_t bytes = (size_t) t.ne[2] * stride;
        uint8_t* h = expert_buf(bytes, host_of, tmp);
        std::vector<float> rowf((size_t) t.ne[0]);
        for (int64_t e = 0; e < t.ne[2]; ++e)
            for (int r = 0; r < w.n_out; ++r) {
                conv::dequantize(t.type, t.data + e * src_mat + (size_t) r * src_row, (size_t) t.ne[0], rowf.data());
                conv::quantize_q8_0(rowf.data() + c0, (size_t) w.n_in, &h[e * stride + (size_t) r * w.row_bytes]);
            }
        place(w, h, bytes, stride, host_of);
        return w;
    }
};

std::vector<int> range(int a, int b) {
    std::vector<int> v;
    for (int i = a; i < b; ++i) v.push_back(i);
    return v;
}

#if FNX_27B
// The 27B's layers on a card, from load_card's channel lists: the recurrent layers as Flash-Next's; attention split by
// heads (K/V too: each card keeps its own heads' cache, src/s27_attn.cuh), q | gate, K and V stacked in one matrix;
// the dense FFN by FF width; then the head, and the draft layer (blk.NL, stage group NL + 1). Every matrix q8s reads
// is Q8_0: the 27B's path has no other matvec
void load_layers_27b(Stager& st, CardW& c, Up& up, const std::vector<int>& conv_rows, const std::vector<int>& zrows,
                     const std::vector<int>& vblocks, const std::vector<int>& qrows, const std::vector<int>& kvrows,
                     const std::vector<int>& woblocks) {
    auto L = [&](int l, const char* s) -> const Tensor& { return st.t(l, "blk." + std::to_string(l) + "." + s); };
    auto L_opt = [&](int l, const char* s) -> const Tensor* { return st.find(l, "blk." + std::to_string(l) + "." + s); };
    const std::vector<int>& vheads = c.vheads;
    auto q8 = [](const DW& d, const std::string& what) {
        if (!d.s.q) throw std::runtime_error("27b: " + what + " is not Q8_0 (the 27B's matvecs read Q8_0 only)");
    };
    // the shape the window writes and reads it at (rows are the output stride; a wrong one would land at another)
    auto shape = [](const DW& d, int out, int in, const std::string& what) {
        if (d.n_out != out || d.n_in != in)
            throw std::runtime_error("27b: " + what + " is " + std::to_string(d.n_out) + " x " + std::to_string(d.n_in) + ", not " +
                                     std::to_string(out) + " x " + std::to_string(in));
    };
    const int ffs = c.fd1 - c.fd0, qkv = c.nq * 2 * HD + 2 * c.nkv * HD;
    auto attn = [&](LayerW& w, auto&& T) {
        w.wq = up.dense(up.rows3(T("attn_q.weight"), qrows, T("attn_k.weight"), kvrows, T("attn_v.weight"), kvrows));
        w.wo = up.dense(up.cols(T("attn_output.weight"), woblocks));
        w.q_norm = up.f32(T("attn_q_norm.weight"), HD);
        w.k_norm = up.f32(T("attn_k_norm.weight"), HD);
    };
    auto ffn = [&](LayerW& w, auto&& T) {
        w.attn_norm = up.f32(T("attn_norm.weight"), N);
        w.ffn_norm = up.f32(T("post_attention_norm.weight"), N);
        w.ffn_gu = up.dense(up.rows2(T("ffn_gate.weight"), range(c.fd0, c.fd1), T("ffn_up.weight"), range(c.fd0, c.fd1)));
        w.ffn_down = up.dense(up.cols(T("ffn_down.weight"), range(c.fd0 / 32, c.fd1 / 32)));
    };
    c.L.resize(NL);
    for (int l = 0; l < NL; ++l) {
        LayerW& w = c.L[l];
        auto T = [&](const char* s) -> const Tensor& { return L(l, s); };
        if (!is_attn(l)) {
            w.qkvz = up.dense(up.rows2(T("attn_qkv.weight"), conv_rows, T("attn_gate.weight"), zrows));
            w.ab = up.f32_rows2(T("ssm_alpha.weight"), T("ssm_beta.weight"), vheads, N);
            w.ssm_out = up.dense(up.cols(T("ssm_out.weight"), vblocks));
            w.conv = up.f32_rows(T("ssm_conv1d.weight"), conv_rows, 4);
            std::vector<float> a, dt;
            const size_t nh = (size_t) *std::max_element(vheads.begin(), vheads.end()) + 1;
            const float* af = f32_data(T("ssm_a"), nh);
            const float* df = f32_data(T("ssm_dt.bias"), nh);
            for (int h : vheads) { a.push_back(af[h]); dt.push_back(df[h]); }
            w.ssm_a = up.put<float>(a.data(), a.size() * 4);
            w.dt_bias = up.put<float>(dt.data(), dt.size() * 4);
            w.ssm_norm = up.f32(T("ssm_norm.weight"), HS);
            q8(w.qkvz, "layer " + std::to_string(l) + "'s qkv | gate"), q8(w.ssm_out, "layer " + std::to_string(l) + "'s ssm_out");
            shape(w.qkvz, c.conv_ch() + c.nv() * HS, N, "layer " + std::to_string(l) + "'s qkv | gate");
            shape(w.ssm_out, N, c.nv() * HS, "layer " + std::to_string(l) + "'s ssm_out");
        } else {
            attn(w, T);
            q8(w.wq, "layer " + std::to_string(l) + "'s q | k | v"), q8(w.wo, "layer " + std::to_string(l) + "'s attn_output");
            shape(w.wq, qkv, N, "layer " + std::to_string(l) + "'s q | k | v");
            shape(w.wo, N, c.nq * HD, "layer " + std::to_string(l) + "'s attn_output");
        }
        ffn(w, T);
        q8(w.ffn_gu, "layer " + std::to_string(l) + "'s gate | up"), q8(w.ffn_down, "layer " + std::to_string(l) + "'s down");
        shape(w.ffn_gu, 2 * ffs, N, "layer " + std::to_string(l) + "'s gate | up");
        shape(w.ffn_down, N, ffs, "layer " + std::to_string(l) + "'s down");
        st.done(l);
    }
    c.out_norm = up.f32(st.t(NL, "output_norm.weight"), N);
    c.out = up.dense(up.rows(st.t(NL, "output.weight"), range(c.v0, c.v1)));
    q8(c.out, "output.weight");
    shape(c.out, c.v1 - c.v0, N, "output.weight's rows");
    st.done(NL);
    {
        auto T = [&](const char* s) -> const Tensor& { return st.t(NL + 1, "blk." + std::to_string(NL) + "." + s); };
        attn(c.mtp, T);
        ffn(c.mtp, T);
        c.mtp_eh = up.dense(up.rows(T("nextn.eh_proj.weight"), range(0, N)));   // every card the whole of it
        c.mtp_enorm = up.f32(T("nextn.enorm.weight"), N);
        c.mtp_hnorm = up.f32(T("nextn.hnorm.weight"), N);
        c.mtp_head_norm = up.f32(T("nextn.shared_head_norm.weight"), N);
        for (const DW* d : {&c.mtp.wq, &c.mtp.wo, &c.mtp.ffn_gu, &c.mtp.ffn_down, &c.mtp_eh}) q8(*d, "a draft layer matrix");
        shape(c.mtp.wq, qkv, N, "the draft layer's q | k | v");
        shape(c.mtp.wo, N, c.nq * HD, "the draft layer's attn_output");
        shape(c.mtp.ffn_gu, 2 * ffs, N, "the draft layer's gate | up");
        shape(c.mtp.ffn_down, N, ffs, "the draft layer's down");
        shape(c.mtp_eh, N, 2 * N, "the draft layer's eh_proj");
        st.done(NL + 1);
    }
}
#endif

// Replicated-weight staging & PLX P2P broadcast coordinator:
// Card 0 packs all replicated tensors once into a single contiguous 256B-aligned host slab,
// uploads once to GPU 0 via double-buffered pinned DMA, and broadcasts across all cards via
// the PLX 2-hop P2P tree (GPU0 -> GPU2, then GPU0 -> GPU1 || GPU2 -> GPU3).
struct RepStage {
    std::vector<uint8_t> host;
    std::vector<std::function<void(CardW&, uint8_t*)>> binds;

    static size_t align256(size_t n) { return (n + 255u) & ~size_t{255u}; }

    size_t append_raw(const void* src, size_t bytes) {
        const size_t off = align256(host.size());
        host.resize(off + bytes);
        if (bytes > 0) std::memcpy(host.data() + off, src, bytes);
        return off;
    }

    size_t pack_f32(const Tensor& t, size_t n) {
        if (t.type == T_F32) {
            if (t.nbytes != n * 4)
                throw std::runtime_error(t.name + " holds " + std::to_string(t.nbytes / 4) + " floats, not the " + std::to_string(n) +
                                         " the window reads it at");
            return append_raw(t.data, t.nbytes);
        }
        size_t total = 1;
        for (int d = 0; d < 4; ++d) total *= (size_t) t.ne[d];
        if (total != n)
            throw std::runtime_error(t.name + " holds " + std::to_string(total) + " values, not the " + std::to_string(n) +
                                     " the window reads it at");
        std::vector<float> h(n);
        conv::dequantize(t.type, t.data, n, h.data());
        return append_raw(h.data(), h.size() * 4u);
    }

    size_t pack_bf16(const Tensor& t) {
        const size_t n = (size_t) (t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]);
        const size_t off = align256(host.size());
        host.resize(off + n * 2u);
        uint16_t* dst = reinterpret_cast<uint16_t*>(host.data() + off);
        if (t.type == T_F32) {
            const float* f = reinterpret_cast<const float*>(t.data);
            for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(f[i]);
        } else if (t.type == T_Q8_0) {
            for (size_t b = 0; b < n / 32; ++b) {
                const uint8_t* blk = t.data + b * 34;
                uint16_t dh;
                std::memcpy(&dh, blk, 2);
                const float d = f16_to_f32(dh);
                for (int j = 0; j < 32; ++j) dst[b * 32 + j] = f32_to_bf16(d * (float) (int8_t) blk[2 + j]);
            }
        } else if (t.type == T_BF16) {
            std::memcpy(dst, t.data, n * 2u);
        } else {
            std::vector<float> f(n);
            conv::dequantize(t.type, t.data, n, f.data());
            for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(f[i]);
        }
        return off;
    }

    size_t pack_bf16_rows(const Tensor& t, int r0, int r1) {
        Up::row_range(t, r0, r1);
        const size_t cols = (size_t) t.ne[0], nr = (size_t) (r1 - r0), n = nr * cols;
        const size_t rb = t.row_bytes();
        const size_t off = align256(host.size());
        host.resize(off + n * 2u);
        uint16_t* dst = reinterpret_cast<uint16_t*>(host.data() + off);
        if (t.type == T_BF16) {
            std::memcpy(dst, t.data + (size_t) r0 * rb, n * 2u);
        } else {
            std::vector<float> f(n);
            conv::dequantize(t.type, t.data + (size_t) r0 * rb, n, f.data());
            for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(f[i]);
        }
        return off;
    }

    std::pair<size_t, size_t> pack_q8split_raw(const uint8_t* src, size_t n) {
        const size_t nblk = n / 32u;
        const size_t off_q = align256(host.size());
        host.resize(off_q + n);
        const size_t off_d = align256(host.size());
        host.resize(off_d + nblk * 2u);
        int8_t* pq = reinterpret_cast<int8_t*>(host.data() + off_q);
        uint16_t* pd = reinterpret_cast<uint16_t*>(host.data() + off_d);
        for (size_t b = 0; b < nblk; ++b) {
            const uint8_t* blk = src + b * 34u;
            std::memcpy(&pd[b], blk, 2u);
            std::memcpy(&pq[b * 32u], blk + 2u, 32u);
        }
        return {off_q, off_d};
    }

    std::pair<size_t, size_t> pack_q8split(const Tensor& t) {
        if (t.type != T_Q8_0) throw std::runtime_error(t.name + ": q8split needs Q8_0");
        const size_t n = (size_t) (t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]);
        return pack_q8split_raw(t.data, n);
    }

    std::pair<size_t, size_t> pack_q8split_rows(const Tensor& t, int r0, int r1) {
        Up::row_range(t, r0, r1);
        const size_t cols = (size_t) t.ne[0], nr = (size_t) (r1 - r0), n = nr * cols;
        if (cols % 32) throw std::runtime_error(t.name + ": q8split_rows needs row width multiple of 32");
        const uint8_t* src = t.data + (size_t) r0 * t.row_bytes();
        if (t.type == T_Q8_0) return pack_q8split_raw(src, n);
        if (t.type == T_BF16) {
            const uint16_t* v = reinterpret_cast<const uint16_t*>(src);
            const size_t nblk = n / 32u;
            const size_t off_q = align256(host.size());
            host.resize(off_q + n);
            const size_t off_d = align256(host.size());
            host.resize(off_d + nblk * 2u);
            int8_t* pq = reinterpret_cast<int8_t*>(host.data() + off_q);
            uint16_t* pd = reinterpret_cast<uint16_t*>(host.data() + off_d);
            for (size_t b = 0; b < nblk; ++b) {
                float x[32], amax = 0.f;
                for (int j = 0; j < 32; ++j) {
                    const uint32_t u = (uint32_t) v[b * 32 + j] << 16;
                    std::memcpy(&x[j], &u, 4);
                    amax = std::max(amax, std::fabs(x[j]));
                }
                const float dd = amax / 127.0f, id = dd > 0.f ? 1.0f / dd : 0.f;
                for (int j = 0; j < 32; ++j) pq[b * 32 + j] = (int8_t) std::lround(x[j] * id);
                pd[b] = f32_to_f16(dd);
            }
            return {off_q, off_d};
        }
        std::vector<float> f(n);
        conv::dequantize(t.type, src, n, f.data());
        std::vector<uint8_t> q8(n / 32u * 34u);
        conv::quantize_q8_0(f.data(), n, q8.data());
        return pack_q8split_raw(q8.data(), n);
    }

    size_t pack_bf16_cat(const Tensor& t1, const Tensor& t2, size_t row_floats) {
        if (t1.ne[0] != t2.ne[0] || (size_t) t1.ne[0] != row_floats)
            throw std::runtime_error(t1.name + " and " + t2.name + " do not stack as bf16");
        const size_t n1 = (size_t) (t1.ne[0] * t1.ne[1]), n2 = (size_t) (t2.ne[0] * t2.ne[1]);
        const size_t off = align256(host.size());
        host.resize(off + (n1 + n2) * 2u);
        uint16_t* dst = reinterpret_cast<uint16_t*>(host.data() + off);
        auto fill = [&](const Tensor& t, size_t dst_off, size_t cnt) {
            if (t.type == T_BF16) {
                std::memcpy(dst + dst_off, t.data, cnt * 2u);
            } else if (t.type == T_F32) {
                const float* f = reinterpret_cast<const float*>(t.data);
                for (size_t i = 0; i < cnt; ++i) dst[dst_off + i] = f32_to_bf16(f[i]);
            } else {
                std::vector<float> f(cnt);
                conv::dequantize(t.type, t.data, cnt, f.data());
                for (size_t i = 0; i < cnt; ++i) dst[dst_off + i] = f32_to_bf16(f[i]);
            }
        };
        fill(t1, 0, n1);
        fill(t2, n1, n2);
        return off;
    }

    size_t pack_f32_cat(const Tensor& t1, const Tensor& t2, size_t row_floats) {
        if (t1.type != T_F32 || t2.type != T_F32 || t1.ne[0] != t2.ne[0])
            throw std::runtime_error(t1.name + " and " + t2.name + " do not stack");
        if ((size_t) t1.ne[0] != row_floats)
            throw std::runtime_error(t1.name + " is " + std::to_string(t1.ne[0]) + " floats a row, not the " + std::to_string(row_floats) +
                                     " its reader takes");
        const size_t b1 = (size_t) (t1.ne[0] * t1.ne[1]) * 4u, b2 = (size_t) (t2.ne[0] * t2.ne[1]) * 4u;
        const size_t off = align256(host.size());
        host.resize(off + b1 + b2);
        std::memcpy(host.data() + off, t1.data, b1);
        std::memcpy(host.data() + off + b1, t2.data, b2);
        return off;
    }

    void broadcast(std::vector<CardW>& cards, bool is_2x2_pix, const int pix_peer[4], const int pxb_peer[4]) {
        if (host.empty()) return;
        const auto t0 = std::chrono::steady_clock::now();
        const size_t total = align256(host.size());
        host.resize(total, 0);
        std::vector<uint8_t*> slabs((size_t) NCARD, nullptr);
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(cards[c].dev), "rep slab set device");
            void* p = nullptr;
            ck(cudaMalloc(&p, total), "rep slab cudaMalloc");
            slabs[(size_t) c] = static_cast<uint8_t*>(p);
            cards[c].bytes += total;
        }
        // Upload ONCE from CPU to Card 0 using double-buffered pinned DMA.
        {
            ck(cudaSetDevice(cards[0].dev), "rep upload set device");
            Up up0{cards[0], nullptr, nullptr};
            up0.upload_bytes(slabs[0], host.data(), total);
            up0.sync();
        }
        // Broadcast Card 0 -> Cards 1..NCARD-1 over PLX P2P tree.
        if (NCARD == 4) {
            const int p1 = is_2x2_pix ? pix_peer[0] : 1;
            const int q0 = is_2x2_pix ? pxb_peer[0] : 2;
            const int q1 = is_2x2_pix ? pix_peer[q0] : 3;
            cudaStream_t st0 = nullptr, stq0 = nullptr;
            cudaEvent_t ev02 = nullptr;
            ck(cudaSetDevice(cards[0].dev), "rep p2p set dev0");
            ck(cudaStreamCreateWithFlags(&st0, cudaStreamNonBlocking), "rep p2p st0");
            ck(cudaEventCreateWithFlags(&ev02, cudaEventDisableTiming), "rep p2p ev02");
            ck(cudaSetDevice(cards[q0].dev), "rep p2p set devq0");
            ck(cudaStreamCreateWithFlags(&stq0, cudaStreamNonBlocking), "rep p2p stq0");
            // Hop 1: GPU0 -> GPU[q0] (PXB)
            ck(cudaSetDevice(cards[0].dev), "rep p2p set dev0");
            ck(cudaMemcpyPeerAsync(slabs[(size_t) q0], cards[q0].dev, slabs[0], cards[0].dev, total, st0), "rep p2p hop1");
            ck(cudaEventRecord(ev02, st0), "rep p2p ev02 record");
            // Hop 2 (parallel PIX): GPU0 -> GPU[p1] || GPU[q0] -> GPU[q1]
            ck(cudaMemcpyPeerAsync(slabs[(size_t) p1], cards[p1].dev, slabs[0], cards[0].dev, total, st0), "rep p2p hop2a");
            ck(cudaSetDevice(cards[q0].dev), "rep p2p set devq0");
            ck(cudaStreamWaitEvent(stq0, ev02, 0), "rep p2p wait ev02");
            ck(cudaMemcpyPeerAsync(slabs[(size_t) q1], cards[q1].dev, slabs[(size_t) q0], cards[q0].dev, total, stq0), "rep p2p hop2b");
            ck(cudaSetDevice(cards[0].dev), "rep p2p sync dev0");
            ck(cudaStreamSynchronize(st0), "rep p2p sync st0");
            ck(cudaSetDevice(cards[q0].dev), "rep p2p sync devq0");
            ck(cudaStreamSynchronize(stq0), "rep p2p sync stq0");
            (void) cudaStreamDestroy(stq0);
            ck(cudaSetDevice(cards[0].dev), "rep p2p clean dev0");
            (void) cudaEventDestroy(ev02);
            (void) cudaStreamDestroy(st0);
        } else if (NCARD >= 2) {
            cudaStream_t st0 = nullptr;
            ck(cudaSetDevice(cards[0].dev), "rep p2p set dev0");
            ck(cudaStreamCreateWithFlags(&st0, cudaStreamNonBlocking), "rep p2p st0");
            for (int c = 1; c < NCARD; ++c) {
                ck(cudaMemcpyPeerAsync(slabs[(size_t) c], cards[c].dev, slabs[0], cards[0].dev, total, st0), "rep p2p copy");
            }
            ck(cudaStreamSynchronize(st0), "rep p2p sync");
            (void) cudaStreamDestroy(st0);
        }
        for (int c = 0; c < NCARD; ++c) {
            for (const auto& fn : binds) fn(cards[c], slabs[(size_t) c]);
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "slenderengine: PLX P2P broadcast %.1f MiB replicated weights across %d cards in %.1f ms\n",
                     (double) total / 1048576.0, NCARD, ms);
    }
};

// The tensors come from st: group l is layer l's, group NL the output head's (stage_groups); each group is given back
// once this card is through with it.
// host_experts: every routed expert to a host copy (an ExpertCache, or the lab's holder); store: the holder's shared memory
void load_card(Stager& st, CardW& c, const std::vector<std::vector<char>>& resident, const std::vector<double>* arena_score,
               Store* store, bool host_experts, int card_idx = 0, RepStage* rep_src = nullptr, bool rep_skip = false,
               bool skip_routed_experts = false) {
    ck(cudaSetDevice(c.dev), "cudaSetDevice");
    Up up{c, store};
    auto L = [&](int l, const char* s) -> const Tensor& { return st.t(l, "blk." + std::to_string(l) + "." + s); };
    auto L_opt = [&](int l, const char* s) -> const Tensor* { return st.find(l, "blk." + std::to_string(l) + "." + s); };
    // recurrent channel lists: q, k for this card's key heads; v for its value heads (s * NKH + k)
    std::vector<int> qch, kch, vch, vblocks;
    const std::vector<int>& vheads = c.vheads;
    for (int k = c.k0; k < c.k0 + c.nk; ++k)
        for (int i = 0; i < HS; ++i) { qch.push_back(k * HS + i); kch.push_back(NKH * HS + k * HS + i); }
    {
        std::vector<int> vmap;
        std::vector<bool> seen(c.nk, false);
        for (int h : vheads) {
            const int kl = h % NKH - c.k0;
            if (kl < 0 || kl >= c.nk) throw std::runtime_error("slenderengine: a value head whose key head is not on its card");
            vmap.push_back(kl | (seen[kl] ? 0 : 1 << 8));
            seen[kl] = true;
            for (int i = 0; i < HS; ++i) vch.push_back(2 * NKH * HS + h * HS + i);
            for (int b = 0; b < HS / 32; ++b) vblocks.push_back(h * HS / 32 + b);
        }
        for (int kl = 0; kl < c.nk; ++kl)
            if (!seen[kl]) throw std::runtime_error("slenderengine: a key head with no value head on its card");
        c.vmap = up.put<int>(vmap.data(), vmap.size() * 4);
    }
    std::vector<int> conv_rows = qch;
    conv_rows.insert(conv_rows.end(), kch.begin(), kch.end());
    conv_rows.insert(conv_rows.end(), vch.begin(), vch.end());
    std::vector<int> zrows;
    for (int ch : vch) zrows.push_back(ch - 2 * NKH * HS);
    // attention rows: q heads (q + gate, 2 * HD rows each), KV heads; wo input blocks of the q heads
    std::vector<int> qrows, kvrows, woblocks;
    for (int h = c.q0; h < c.q0 + c.nq; ++h) {
        for (int i = 0; i < 2 * HD; ++i) qrows.push_back(h * 2 * HD + i);
        for (int b = 0; b < HD / 32; ++b) woblocks.push_back(h * HD / 32 + b);
    }
    for (int h = c.kv0; h < c.kv0 + c.nkv; ++h)
        for (int i = 0; i < HD; ++i) kvrows.push_back(h * HD + i);
#if FNX_27B
    (void) resident, (void) arena_score, (void) host_experts;
    load_layers_27b(st, c, up, conv_rows, zrows, vblocks, qrows, kvrows, woblocks);
    return;
#endif
    // the K/V cache is split by position: every card projects q for every head and k/v for both KV heads
    std::vector<int> qrows_all, kvrows_all, qrows_pair;
    for (int i = 0; i < NQH * 2 * HD; ++i) qrows_all.push_back(i);
    for (int i = 0; i < NKVH * HD; ++i) kvrows_all.push_back(i);
    for (int h = c.kv0 * (NQH / NKVH); h < (c.kv0 + 1) * (NQH / NKVH); ++h)
        for (int i = 0; i < 2 * HD; ++i) qrows_pair.push_back(h * 2 * HD + i);
    c.L.resize(NL);
    std::vector<const char*> hgu(host_experts ? (size_t) NL * NEXP : 0), hdn(hgu.size());   // the experts' host copies
    for (int l = 0; l < NL; ++l) {
        LayerW& w = c.L[l];
        const char** hg = host_experts ? hgu.data() + (size_t) l * NEXP : nullptr;
        const char** hd = host_experts ? hdn.data() + (size_t) l * NEXP : nullptr;
        const char* hp[2] = {"hc_attn_", "hc_ffn_"};
        if (rep_src) {
            for (int h = 0; h < 2; ++h) {
                const size_t on = rep_src->pack_f32(L(l, (std::string(hp[h]) + "norm.weight").c_str()), D);
                rep_src->binds.push_back([l, h, on](CardW& cw, uint8_t* base) { cw.L[l].hc_norm[h] = reinterpret_cast<const float*>(base + on); });
                std::pair<size_t, size_t> od;
                size_t oi = 0;
                if (const Tensor* dn = L_opt(l, (std::string(hp[h]) + "down.weight").c_str())) {
                    od = rep_src->pack_q8split(*dn);
                    oi = rep_src->pack_bf16(L(l, (std::string(hp[h]) + "inject.weight").c_str()));
                } else {
                    const Tensor& di = L(l, (std::string(hp[h]) + "down_inject.weight").c_str());
                    if (di.ne[0] != D || di.ne[1] != LR + HC)
                        throw std::runtime_error("slenderengine: " + di.name + " is [" + std::to_string(di.ne[0]) + ", " +
                                                 std::to_string(di.ne[1]) + "], expected [" + std::to_string(D) + ", " +
                                                 std::to_string(LR + HC) + "]");
                    od = rep_src->pack_q8split_rows(di, 0, LR);
                    oi = rep_src->pack_bf16_rows(di, LR, LR + HC);
                }
                const auto ou = rep_src->pack_q8split(L(l, (std::string(hp[h]) + "up.weight").c_str()));
                rep_src->binds.push_back([l, h, od, oi, ou](CardW& cw, uint8_t* base) {
                    cw.L[l].hc_down[h] = Q8S{reinterpret_cast<int8_t*>(base + od.first), reinterpret_cast<uint16_t*>(base + od.second)};
                    cw.L[l].hc_inj[h] = reinterpret_cast<uint16_t*>(base + oi);
                    cw.L[l].hc_up[h] = Q8S{reinterpret_cast<int8_t*>(base + ou.first), reinterpret_cast<uint16_t*>(base + ou.second)};
                });
            }
        } else if (!rep_skip) {
            for (int h = 0; h < 2; ++h) {
                w.hc_norm[h] = up.f32(L(l, (std::string(hp[h]) + "norm.weight").c_str()), D);
                if (const Tensor* dn = L_opt(l, (std::string(hp[h]) + "down.weight").c_str())) {
                    w.hc_down[h] = up.q8split(*dn);
                    w.hc_inj[h] = up.bf16(L(l, (std::string(hp[h]) + "inject.weight").c_str()));
                } else {
                    const Tensor& di = L(l, (std::string(hp[h]) + "down_inject.weight").c_str());
                    if (di.ne[0] != D || di.ne[1] != LR + HC)
                        throw std::runtime_error("slenderengine: " + di.name + " is [" + std::to_string(di.ne[0]) + ", " +
                                                 std::to_string(di.ne[1]) + "], expected [" + std::to_string(D) + ", " +
                                                 std::to_string(LR + HC) + "]");
                    w.hc_down[h] = up.q8split_rows(di, 0, LR);
                    w.hc_inj[h] = up.bf16_rows(di, LR, LR + HC);
                }
                w.hc_up[h] = up.q8split(L(l, (std::string(hp[h]) + "up.weight").c_str()));
            }
        }
        {
            const Tensor& gi = L(l, "ffn_gate_inp.weight");
            const Tensor& gs = L(l, "ffn_gate_inp_shexp.weight");
            if (gi.ne[1] != NEXP || gs.ne[1] != 1)
                throw std::runtime_error("slenderengine: " + gi.name + " holds " + std::to_string(gi.ne[1]) + " rows and " + gs.name + " " +
                                         std::to_string(gs.ne[1]) + ", not the " + std::to_string(NEXP) +
                                         " gate rows and 1 shared row k_router_route reads");
            const bool router_bf16 = env_int("FNX_ROUTER_BF16", 0) != 0;
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
            const char* no_p2p = env_raw("SLENDER_NO_P2P");
            const bool router_shard = !router_bf16 && (NEXP % NCARD == 0) &&
                                      env_int("FNX_ROUTER_SHARD", 1) != 0 &&
                                      env_int("FNX_PEER", 1) != 0 &&
                                      !(no_p2p && std::strcmp(no_p2p, "1") == 0);
#else
            const bool router_shard = false;
#endif
            if (router_shard) {
                constexpr int nr = NEXP / NCARD;
                w.router_r0 = card_idx * nr;
                w.router_nr = nr;
                w.router = up.f32_cat_shard(gi, w.router_r0, w.router_nr, gs, N);
            } else if (rep_src) {
                if (router_bf16) {
                    const size_t orot = rep_src->pack_bf16_cat(gi, gs, N);
                    rep_src->binds.push_back([l, orot](CardW& cw, uint8_t* base) { cw.L[l].router_bf16 = reinterpret_cast<uint16_t*>(base + orot); });
                } else {
                    const size_t orot = rep_src->pack_f32_cat(gi, gs, N);
                    rep_src->binds.push_back([l, orot](CardW& cw, uint8_t* base) { cw.L[l].router = reinterpret_cast<float*>(base + orot); });
                }
            } else if (!rep_skip) {
                if (router_bf16) w.router_bf16 = up.bf16_cat(gi, gs, N);
                else w.router = up.f32_cat(gi, gs, N);
            }
        }
        if (!is_attn(l)) {
            if (const Tensor* t_qkv = L_opt(l, "attn_qkv.weight")) {
                w.qkvz = up.dense(up.rows2(*t_qkv, conv_rows, L(l, "attn_gate.weight"), zrows));
            } else {
                const Tensor& t_qkvg = L(l, "attn_qkv_gate.weight");
                const int qkv_total = 2 * NKH * HS + NVH * HS;
                if (t_qkvg.ne[0] != N || t_qkvg.ne[1] != qkv_total + NVH * HS)
                    throw std::runtime_error("slenderengine: " + t_qkvg.name + " is [" + std::to_string(t_qkvg.ne[0]) + ", " +
                                             std::to_string(t_qkvg.ne[1]) + "], expected [" + std::to_string(N) + ", " +
                                             std::to_string(qkv_total + NVH * HS) + "]");
                std::vector<int> qkvz_rows = conv_rows;
                for (int r : zrows) qkvz_rows.push_back(qkv_total + r);
                w.qkvz = up.dense(up.rows(t_qkvg, qkvz_rows));
            }
            if (const Tensor* t_alpha = L_opt(l, "ssm_alpha.weight")) {
                w.ab = up.f32_rows2(*t_alpha, L(l, "ssm_beta.weight"), vheads, N);
            } else {
                // Qwen4 merged ssm_beta_alpha.weight: rows [0, NVH) are beta, rows [NVH, 2*NVH) are alpha.
                // gdn_core.cuh expects ab = [alpha (nv rows); beta (nv rows)], so load alpha FIRST then beta SECOND.
                const Tensor& t_ba = L(l, "ssm_beta_alpha.weight");
                if (t_ba.ne[0] != N || t_ba.ne[1] != 2 * NVH)
                    throw std::runtime_error("slenderengine: " + t_ba.name + " is [" + std::to_string(t_ba.ne[0]) + ", " +
                                             std::to_string(t_ba.ne[1]) + "], expected [" + std::to_string(N) + ", " +
                                             std::to_string(2 * NVH) + "]");
                std::vector<int> ab_rows;
                ab_rows.reserve(2 * vheads.size());
                for (int h : vheads) ab_rows.push_back(NVH + h);   // alpha first
                for (int h : vheads) ab_rows.push_back(h);         // beta second
                w.ab = up.f32_rows_any(t_ba, ab_rows, N);
            }
            w.ssm_out = up.dense(up.cols(L(l, "ssm_out.weight"), vblocks));
            w.conv = up.f32_rows(L(l, "ssm_conv1d.weight"), conv_rows, 4);
            std::vector<float> a, dt;
            const size_t nh = (size_t) *std::max_element(vheads.begin(), vheads.end()) + 1;
            const float* af = f32_data(L(l, "ssm_a"), nh);
            const float* df = f32_data(L(l, "ssm_dt.bias"), nh);
            for (int h : vheads) { a.push_back(af[h]); dt.push_back(df[h]); }
            w.ssm_a = up.put<float>(a.data(), a.size() * 4);
            w.dt_bias = up.put<float>(dt.data(), dt.size() * 4);
            w.ssm_norm = up.f32(L(l, "ssm_norm.weight"), HS);
        } else {
            const std::vector<int>& qr = qsa_hshard_eff() ? qrows : (qsa_pix2d() ? qrows_pair : qrows_all);
            const std::vector<int>& kvr = (qsa_kv_hshard() || qsa_pix2d()) ? kvrows : kvrows_all;
            if (const Tensor* tq = L_opt(l, "attn_q.weight")) {
                w.wq = up.dense(up.rows(*tq, qr));
                w.wk = up.dense(up.rows(L(l, "attn_k.weight"), kvr));
                w.wv = up.dense(up.rows(L(l, "attn_v.weight"), kvr));
            } else {
                const Tensor& tqkv = L(l, "attn_qkv.weight");
                const int rq = NQH * 2 * HD, rk = NKVH * HD;
                std::vector<int> k_rows, v_rows;
                k_rows.reserve(kvr.size());
                v_rows.reserve(kvr.size());
                for (int r : kvr) {
                    k_rows.push_back(rq + r);
                    v_rows.push_back(rq + rk + r);
                }
                w.wq = up.dense(up.rows(tqkv, qr));
                w.wk = up.dense(up.rows(tqkv, k_rows));
                w.wv = up.dense(up.rows(tqkv, v_rows));
            }
            w.wo = up.dense(up.cols(L(l, "attn_output.weight"), woblocks));
            if (rep_src) {
                const size_t oqn = rep_src->pack_f32(L(l, "attn_q_norm.weight"), HD);
                const size_t okn = rep_src->pack_f32(L(l, "attn_k_norm.weight"), HD);
                const Tensor& iq = L(l, "indexer.q_proj.weight");
                const Tensor& ik = L(l, "indexer.k_proj.weight");
                if (iq.ne[1] != QSA_HEADS * QSA_KEY || iq.ne[0] != N || ik.ne[1] != QSA_KEY || ik.ne[0] != N)
                    throw std::runtime_error("slenderengine: " + iq.name + " is " + std::to_string(iq.ne[0]) + " by " + std::to_string(iq.ne[1]) +
                                             " and " + ik.name + " is " + std::to_string(ik.ne[0]) + " by " + std::to_string(ik.ne[1]) +
                                             ", not the " + std::to_string(N) + " by " + std::to_string(QSA_HEADS * QSA_KEY) + " and " +
                                             std::to_string(N) + " by " + std::to_string(QSA_KEY) + " k_idx_proj reads");
                const size_t oiq = rep_src->pack_bf16(iq);
                const size_t oik = rep_src->pack_bf16(ik);
                const size_t oiqn = rep_src->pack_f32(L(l, "indexer.q_norm.weight"), QSA_KEY);
                const size_t oikn = rep_src->pack_f32(L(l, "indexer.k_norm.weight"), QSA_KEY);
                rep_src->binds.push_back([l, oqn, okn, oiq, oik, oiqn, oikn](CardW& cw, uint8_t* base) {
                    cw.L[l].q_norm = reinterpret_cast<float*>(base + oqn);
                    cw.L[l].k_norm = reinterpret_cast<float*>(base + okn);
                    cw.L[l].idx_wq = reinterpret_cast<uint16_t*>(base + oiq);
                    cw.L[l].idx_wk = reinterpret_cast<uint16_t*>(base + oik);
                    cw.L[l].idx_qn = reinterpret_cast<float*>(base + oiqn);
                    cw.L[l].idx_kn = reinterpret_cast<float*>(base + oikn);
                });
            } else if (!rep_skip) {
                w.q_norm = up.f32(L(l, "attn_q_norm.weight"), HD);
                w.k_norm = up.f32(L(l, "attn_k_norm.weight"), HD);
                const Tensor& iq = L(l, "indexer.q_proj.weight");
                const Tensor& ik = L(l, "indexer.k_proj.weight");
                if (iq.ne[1] != QSA_HEADS * QSA_KEY || iq.ne[0] != N || ik.ne[1] != QSA_KEY || ik.ne[0] != N)
                    throw std::runtime_error("slenderengine: " + iq.name + " is " + std::to_string(iq.ne[0]) + " by " + std::to_string(iq.ne[1]) +
                                             " and " + ik.name + " is " + std::to_string(ik.ne[0]) + " by " + std::to_string(ik.ne[1]) +
                                             ", not the " + std::to_string(N) + " by " + std::to_string(QSA_HEADS * QSA_KEY) + " and " +
                                             std::to_string(N) + " by " + std::to_string(QSA_KEY) + " k_idx_proj reads");
                w.idx_wq = up.bf16(iq);
                w.idx_wk = up.bf16(ik);
                w.idx_qn = up.f32(L(l, "indexer.q_norm.weight"), QSA_KEY);
                w.idx_kn = up.f32(L(l, "indexer.k_norm.weight"), QSA_KEY);
            }
        }
        if (!skip_routed_experts) {
            if (const Tensor* t_ge = L_opt(l, "ffn_gate_exps.weight")) {
                w.gu_e = up.expert_rows2(*t_ge, L(l, "ffn_up_exps.weight"), c.ff0, c.ff1, w.gu_e_stride, hg);
            } else {
                w.gu_e = up.expert_rows_gu(L(l, "ffn_gate_up_exps.weight"), c.ff0, c.ff1, w.gu_e_stride, hg);
            }
            w.down_e = up.expert_cols(L(l, "ffn_down_exps.weight"), c.ff0 / 32, c.ff1 / 32, w.down_e_stride, hd);
        }
        w.sh_gu = up.dense(up.rows2(L(l, "ffn_gate_shexp.weight"), range(c.ff0, c.ff1), L(l, "ffn_up_shexp.weight"), range(c.ff0, c.ff1)));
        w.sh_down = up.dense(up.cols(L(l, "ffn_down_shexp.weight"), range(c.ff0 / 32, c.ff1 / 32)));
        if (!w.sh_gu.s.q || !w.sh_down.s.q) throw std::runtime_error("slenderengine: the shared expert is not Q8_0");
        if (l == PLE_LAYER) {
            if (rep_src) {
                const Tensor& pk = L(l, "ple_key.weight");
                const Tensor& pv = L(l, "ple_value.weight");
                if (pk.ne[0] != N || pk.ne[1] != D)
                    throw std::runtime_error("slenderengine: " + pk.name + " is " + std::to_string(pk.ne[0]) + " by " + std::to_string(pk.ne[1]) +
                                             ", not the " + std::to_string(N) + " by " + std::to_string(D) + " its dense into the ple_key rows reads");
                if (pv.ne[0] != N || pv.ne[1] != N)
                    throw std::runtime_error("slenderengine: " + pv.name + " is " + std::to_string(pv.ne[0]) + " by " + std::to_string(pv.ne[1]) +
                                             ", not the " + std::to_string(N) + " by " + std::to_string(N) + " its dense into the ple_val rows reads");
                DW dk_meta{}, dv_meta{};
                dk_meta.type = pk.type; dk_meta.n_in = (int) pk.ne[0]; dk_meta.n_out = (int) pk.ne[1]; dk_meta.row_bytes = pk.row_bytes();
                dv_meta.type = pv.type; dv_meta.n_in = (int) pv.ne[0]; dv_meta.n_out = (int) pv.ne[1]; dv_meta.row_bytes = pv.row_bytes();
                const bool pk_q8 = (pk.type == T_Q8_0);
                const bool pv_q8 = (pv.type == T_Q8_0);
                const auto opk_q8 = pk_q8 ? rep_src->pack_q8split(pk) : std::pair<size_t, size_t>{rep_src->append_raw(pk.data, pk.nbytes), 0};
                const auto opv_q8 = pv_q8 ? rep_src->pack_q8split(pv) : std::pair<size_t, size_t>{rep_src->append_raw(pv.data, pv.nbytes), 0};
                const size_t onk = rep_src->pack_f32(L(l, "ple_norm_key.weight"), D);
                const size_t onq = rep_src->pack_f32(L(l, "ple_norm_query.weight"), D);
                const size_t onc = rep_src->pack_f32(L(l, "ple_norm_conv.weight"), D);
                const Tensor& pc = L(l, "ple_conv1d.weight");
                if (pc.ne[0] != 4 || pc.ne[1] != D)
                    throw std::runtime_error("slenderengine: " + pc.name + " is " + std::to_string(pc.ne[0]) + " by " + std::to_string(pc.ne[1]) +
                                             ", not the 4 by " + std::to_string(D) + " k_ple_conv reads");
                const size_t opc = rep_src->pack_f32(pc, 4 * D);
                rep_src->binds.push_back([dk_meta, dv_meta, pk_q8, pv_q8, opk_q8, opv_q8, onk, onq, onc, opc](CardW& cw, uint8_t* base) {
                    cw.ple_key = dk_meta;
                    if (pk_q8) cw.ple_key.s = Q8S{reinterpret_cast<int8_t*>(base + opk_q8.first), reinterpret_cast<uint16_t*>(base + opk_q8.second)};
                    else cw.ple_key.p = base + opk_q8.first;
                    cw.ple_value = dv_meta;
                    if (pv_q8) cw.ple_value.s = Q8S{reinterpret_cast<int8_t*>(base + opv_q8.first), reinterpret_cast<uint16_t*>(base + opv_q8.second)};
                    else cw.ple_value.p = base + opv_q8.first;
                    cw.ple_norm_key = reinterpret_cast<float*>(base + onk);
                    cw.ple_norm_query = reinterpret_cast<float*>(base + onq);
                    cw.ple_norm_conv = reinterpret_cast<float*>(base + onc);
                    cw.ple_conv = reinterpret_cast<float*>(base + opc);
                });
            } else if (!rep_skip) {
                const Tensor& pk = L(l, "ple_key.weight");
                const Tensor& pv = L(l, "ple_value.weight");
                // dense() reads N-wide xq rows and writes D-float rows into b->ple_key, N-float into b->ple_val
                if (pk.ne[0] != N || pk.ne[1] != D)
                    throw std::runtime_error("slenderengine: " + pk.name + " is " + std::to_string(pk.ne[0]) + " by " + std::to_string(pk.ne[1]) +
                                             ", not the " + std::to_string(N) + " by " + std::to_string(D) + " its dense into the ple_key rows reads");
                if (pv.ne[0] != N || pv.ne[1] != N)
                    throw std::runtime_error("slenderengine: " + pv.name + " is " + std::to_string(pv.ne[0]) + " by " + std::to_string(pv.ne[1]) +
                                             ", not the " + std::to_string(N) + " by " + std::to_string(N) + " its dense into the ple_val rows reads");
                c.ple_key = up.dense(up.rows(pk, range(0, (int) pk.ne[1])));
                c.ple_value = up.dense(up.rows(pv, range(0, (int) pv.ne[1])));
                c.ple_norm_key = up.f32(L(l, "ple_norm_key.weight"), D);
                c.ple_norm_query = up.f32(L(l, "ple_norm_query.weight"), D);
                c.ple_norm_conv = up.f32(L(l, "ple_norm_conv.weight"), D);
                const Tensor& pc = L(l, "ple_conv1d.weight");   // k_ple_conv reads w[ch * 4 + k]: 4 a row, D of them
                if (pc.ne[0] != 4 || pc.ne[1] != D)
                    throw std::runtime_error("slenderengine: " + pc.name + " is " + std::to_string(pc.ne[0]) + " by " + std::to_string(pc.ne[1]) +
                                             ", not the 4 by " + std::to_string(D) + " k_ple_conv reads");
                c.ple_conv = up.f32(pc, 4 * D);
            }
        }
        st.done(l);
    }
    if (rep_src) {
        const size_t ohn = rep_src->pack_f32(st.t(NL, "output_hc_norm.weight"), D);
        const auto ohd = rep_src->pack_q8split(st.t(NL, "output_hc_down.weight"));
        const auto ohu = rep_src->pack_q8split(st.t(NL, "output_hc_up.weight"));
        rep_src->binds.push_back([ohn, ohd, ohu](CardW& cw, uint8_t* base) {
            cw.head_norm = reinterpret_cast<const float*>(base + ohn);
            cw.head_down = Q8S{reinterpret_cast<int8_t*>(base + ohd.first), reinterpret_cast<uint16_t*>(base + ohd.second)};
            cw.head_up = Q8S{reinterpret_cast<int8_t*>(base + ohu.first), reinterpret_cast<uint16_t*>(base + ohu.second)};
        });
    } else if (!rep_skip) {
        c.head_norm = up.f32(st.t(NL, "output_hc_norm.weight"), D);
        c.head_down = up.q8split(st.t(NL, "output_hc_down.weight"));
        c.head_up = up.q8split(st.t(NL, "output_hc_up.weight"));
    }
    c.out = up.dense(up.rows(st.t(NL, "output.weight"), range(c.v0, c.v1)));
#if FNX_QWEN4 && defined(FNX_DF2) && FNX_DF2 && !FNX_HIP
    if (store == nullptr && c.out.s.q != nullptr && slender::kernels::q80_screen_supported(N) &&
        env_int("FNX_DF2_SHARD_HEAD", 1) != 0) {
        up.sync();
        const int64_t n_rows = (int64_t) (c.v1 - c.v0);
        const size_t sb = slender::kernels::q80_screen_bytes(N, n_rows);
        void* sp = nullptr;
        if (cudaMalloc(&sp, sb) == cudaSuccess && sp != nullptr) {
            slender::kernels::q8s_screen_pack(c.out.s.q, c.out.s.d, N, n_rows, sp, nullptr);
            ck(cudaDeviceSynchronize(), "q8s_screen_pack");
            c.head_screen = sp;
            c.head_screen_bytes = sb;
            c.bytes += sb;
        } else {
            (void) cudaGetLastError();
        }
    }
#endif
#if !FNX_HIP && !FNX_27B
    if (store == nullptr && c.out.s.q != nullptr && (N == 2048 || N == 2560) &&
        env_int("FNX_SPLIT_WHT_HEAD", 1) != 0) {
        up.sync();
        const auto tw0 = std::chrono::steady_clock::now();
        SplitWhtHead* wh = split_wht_build(c.out.s.q, c.out.s.d, N, c.v1 - c.v0, c.v0, nullptr);
        if (wh != nullptr) {
            c.head_wht = wh;
            c.head_wht_bytes = wh->vram_bytes;
            c.bytes += wh->vram_bytes;
            if (c.v0 == 0) {
                const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
                std::fprintf(stderr, "slenderengine: split LM head WHT-256 2b+2b built (N=%d, V/card=%d, %.1f MiB/card, %.1f ms)\n",
                             N, c.v1 - c.v0, (double) wh->vram_bytes / 1048576.0, wms);
            }
        }
    }
#endif
    st.done(NL);
    if (!resident.empty()) {   // tracked, so the engine can place them again with more in RAM (Engine: VRAM short)
        const size_t before = c.bytes;
        Up ue{c, store, &c.expert_mem};
        ue.expert_cache(resident, hgu, hdn, arena_score);
        c.expert_bytes = c.bytes - before;
    } else if (host_experts) c.ec_host_gu = hgu, c.ec_host_dn = hdn;   // the holder: placed by a worker
}

// ---------------------------------------------------------------- the draft layer
// Slender's runtime files: dense.txt lines "name kind rows cols offset bytes" into dense.bin (kind q8_0 | bf16 | f32)
struct MtpFiles {
    std::map<std::string, Tensor> t;
    FnxMmap map;
    std::vector<uint8_t> gate_b, up_b, down_b;   // the experts' blocks: [512][640][2560], [512][640][2560], [512][2560][640]
    uint32_t etype = T_Q4_0;
    Tensor gate, up, down;
    explicit MtpFiles(const std::string& dir) {
        std::string merr;
        if (!map.open(dir + "/dense.bin", merr, false)) throw std::runtime_error("mtp: " + merr);
        std::ifstream idx(dir + "/dense.txt");
        if (!idx) throw std::runtime_error("mtp: cannot open " + dir + "/dense.txt");
        std::string line;
        while (std::getline(idx, line)) {
            if (line.empty()) continue;
            std::istringstream is(line);
            std::string name, kind;
            int64_t rows, cols;
            uint64_t off, bytes;
            if (!(is >> name >> kind >> rows >> cols >> off >> bytes)) throw std::runtime_error("mtp: dense.txt: " + line);
            Tensor x;
            x.name = name;
            x.type = kind == "q8_0" ? T_Q8_0 : kind == "bf16" ? T_BF16 : kind == "f32" ? T_F32 : 0xffffffffu;
            if (x.type == 0xffffffffu) throw std::runtime_error("mtp: dense.txt: kind " + kind);
            x.ne[0] = cols;
            x.ne[1] = rows;
            x.n_dims = 2;
            x.data = (const uint8_t*) map.data + off;
            x.nbytes = bytes;
            if (off + bytes > map.size || x.row_bytes() * rows != bytes) throw std::runtime_error("mtp: dense.txt: " + name + " does not fit");
            t[name] = x;
        }
        // FNX_MTP_EXPERTS: q2_0 is Slender's experts.bin (unpacked to Q4_0 blocks), q4_0 is tools/mtp_experts.py's
        // experts-q4_0.bin, made from the BF16 checkpoint; the same VRAM either way. Q8_0 drafted exactly as Q4_0 did
        // for ~420 MiB more a card, which the arena's reserve does not count: not offered.
        const char* ex_s = env_raw("FNX_MTP_EXPERTS");
        const std::string ex = ex_s ? ex_s : "q2_0";   // slender-split: Slender's draft-layer files (mtp/rt), no download; FNX_MTP_EXPERTS=q4_0 for sFNX's
        if (ex == "q2_0") experts(dir + "/experts.bin");
        else if (ex == "q4_0") experts_blocks(dir + "/experts-q4_0.bin", T_Q4_0, 18);
        else throw std::runtime_error("mtp: FNX_MTP_EXPERTS=" + ex + ": q2_0 or q4_0");
        std::fprintf(stderr, "slenderengine: draft layer experts %s\n", ex.c_str());
        views();
    }
    ~MtpFiles() = default;
    const Tensor& operator[](const std::string& n) const {
        const auto it = t.find(n);
        if (it == t.end()) throw std::runtime_error("mtp: " + n + " is missing");
        return it->second;
    }
    // experts.bin: per expert codes (gate/up rows interleaved, 640 B each; then 2560 down rows of 160 B), then the
    // fp16 scales (gate/up rows, 40 each; down rows, 10 each). Q2_0: value j of a 64-value block is code j (byte j / 4,
    // bits 2 (j % 4)) minus one, times the scale. Q4_0 keeps 32 values per block: nibble = code + 7 (value i low,
    // i + 16 high), the same scale for both halves of a Q2_0 block.
    void experts(const std::string& path) {
        constexpr int H = N, F = FF, NE = NEXP;
        constexpr size_t ROW_GU = H / 4, ROW_D = F / 4, SC_GU = H / 64, SC_D = F / 64;
        constexpr size_t O_D = 2ull * F * ROW_GU, O_GS = O_D + (size_t) H * ROW_D, O_DS = O_GS + 2ull * F * SC_GU * 2;
        constexpr size_t BLOB = O_DS + (size_t) H * SC_D * 2;
#if !FNX_27B && !FNX_QWEN4
        static_assert(BLOB == 1382400, "Slender's Q2_0 expert blob");
#endif
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("mtp: cannot open " + path);
        const size_t qrow_gu = (size_t) H / 32 * 18, qrow_d = (size_t) F / 32 * 18;
        gate_b.resize((size_t) NE * F * qrow_gu);
        up_b.resize((size_t) NE * F * qrow_gu);
        down_b.resize((size_t) NE * H * qrow_d);
        etype = T_Q4_0;
        std::vector<uint8_t> blob(BLOB);
        // one row of n values: codes (n / 4 bytes) and n / 64 scales -> n / 32 Q4_0 blocks
        auto row = [](const uint8_t* codes, const uint8_t* scales, int n, uint8_t* out) {
            for (int b = 0; b < n / 64; ++b) {
                uint16_t d;
                std::memcpy(&d, scales + b * 2, 2);
                const uint8_t* c = codes + b * 16;
                auto code = [&](int j) { return (c[j / 4] >> (2 * (j % 4))) & 3; };
                for (int h = 0; h < 2; ++h) {
                    uint8_t* o = out + (size_t) (2 * b + h) * 18;
                    std::memcpy(o, &d, 2);
                    for (int i = 0; i < 16; ++i)
                        o[2 + i] = (uint8_t) ((code(32 * h + i) + 7) | ((code(32 * h + 16 + i) + 7) << 4));
                }
            }
        };
        for (int e = 0; e < NE; ++e) {
            if (std::fread(blob.data(), 1, BLOB, f) != BLOB) {
                std::fclose(f);
                throw std::runtime_error("mtp: experts.bin is truncated");
            }
            for (int r = 0; r < F; ++r) {
                row(&blob[(2 * r) * ROW_GU], &blob[O_GS + (2 * r) * SC_GU * 2], H, &gate_b[((size_t) e * F + r) * qrow_gu]);
                row(&blob[(2 * r + 1) * ROW_GU], &blob[O_GS + (2 * r + 1) * SC_GU * 2], H, &up_b[((size_t) e * F + r) * qrow_gu]);
            }
            for (int r = 0; r < H; ++r)
                row(&blob[O_D + r * ROW_D], &blob[O_DS + r * SC_D * 2], F, &down_b[((size_t) e * H + r) * qrow_d]);
        }
        std::fclose(f);
    }
    // experts-q4_0.bin / experts-q8_0.bin: gate, up, down, each [512][rows] rows of 32-value blocks of `bb` bytes
    void experts_blocks(const std::string& path, uint32_t type, size_t bb) {
        const size_t qrow_gu = (size_t) N / 32 * bb, qrow_d = (size_t) FF / 32 * bb;
        gate_b.resize((size_t) NEXP * FF * qrow_gu);
        up_b.resize((size_t) NEXP * FF * qrow_gu);
        down_b.resize((size_t) NEXP * N * qrow_d);
        etype = type;
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("mtp: cannot open " + path + " (tools/mtp_experts.py makes it)");
        const bool ok = std::fread(gate_b.data(), 1, gate_b.size(), f) == gate_b.size() &&
                        std::fread(up_b.data(), 1, up_b.size(), f) == up_b.size() &&
                        std::fread(down_b.data(), 1, down_b.size(), f) == down_b.size() && std::fgetc(f) == EOF;
        std::fclose(f);
        if (!ok) throw std::runtime_error("mtp: " + path + " is not " + std::to_string(gate_b.size() * 2 + down_b.size()) + " bytes");
    }
    void views() {
        constexpr int H = N, F = FF;
        auto view = [this](const char* name, std::vector<uint8_t>& v, int64_t cols, int64_t rows) {
            Tensor x;
            x.name = name;
            x.type = etype;
            x.ne[0] = cols;
            x.ne[1] = rows;
            x.ne[2] = NEXP;
            x.n_dims = 3;
            x.data = v.data();
            x.nbytes = v.size();
            return x;
        };
        gate = view("mtp gate", gate_b, H, F);
        up = view("mtp up", up_b, H, F);
        down = view("mtp down", down_b, F, H);
    }
};

void free_mtp_cards(std::vector<MtpCard>& cards) {
    for (MtpCard& mc : cards) {
        if (mc.allocs.empty()) continue;
        if (cudaSetDevice(mc.dev) != cudaSuccess) std::fprintf(stderr, "mtp: cudaSetDevice(%d) failed while freeing\n", mc.dev);
        for (size_t i = 0; i < mc.allocs.size(); ++i) {
            const cudaError_t e = cudaFree(mc.allocs[i]);
            if (e == cudaSuccess) continue;
            cudaGetLastError();
            cudaPointerAttributes at{};
            const cudaError_t ea = cudaPointerGetAttributes(&at, mc.allocs[i]);
            cudaGetLastError();
            std::fprintf(stderr, "mtp: card %d: cudaFree of allocation %zu of %zu (%p) failed: %s (%s); the pointer: %s, type %d, device %d\n",
                         mc.dev, i, mc.allocs.size(), mc.allocs[i], cudaGetErrorName(e), cudaGetErrorString(e),
                         ea == cudaSuccess ? "known" : cudaGetErrorName(ea), (int) at.type, at.device);
        }
        mc.allocs.clear();
    }
}

void load_mtp_card(const Model& m, const MtpFiles& f, const CardW& c, const std::vector<int>& vocab, MtpCard& mc) {
    ck(cudaSetDevice(c.dev), "cudaSetDevice");
    CardW sink;   // Up counts bytes into a CardW
    sink.dev = c.dev;
    mc.dev = c.dev;
    Up up{sink, nullptr, &mc.allocs};
    auto bf16_of = [&](const Tensor& t) {
        if (t.type != T_BF16) throw std::runtime_error("mtp: " + t.name + " is not bf16");
        return (const uint16_t*) t.data;
    };
    auto q8 = [&](const char* name) { return up.q8split_bf16(bf16_of(f[name]), (size_t) f[name].ne[0] * f[name].ne[1]); };
    std::vector<int> qrows, kvrows, woblocks;
    for (int h = c.q0; h < c.q0 + c.nq; ++h) {
        for (int i = 0; i < 2 * HD; ++i) qrows.push_back(h * 2 * HD + i);
        for (int b = 0; b < HD / 32; ++b) woblocks.push_back(h * HD / 32 + b);
    }
    for (int h = c.kv0; h < c.kv0 + c.nkv; ++h)
        for (int i = 0; i < HD; ++i) kvrows.push_back(h * HD + i);
    // the K/V cache is split by position: every card projects q for every head and k/v for both KV heads
    std::vector<int> qrows_all, kvrows_all, qrows_pair;
    for (int i = 0; i < NQH * 2 * HD; ++i) qrows_all.push_back(i);
    for (int i = 0; i < NKVH * HD; ++i) kvrows_all.push_back(i);
    for (int h = c.kv0 * (NQH / NKVH); h < (c.kv0 + 1) * (NQH / NKVH); ++h)
        for (int i = 0; i < 2 * HD; ++i) qrows_pair.push_back(h * 2 * HD + i);
    LayerW& w = mc.L;
    const char* hp[2] = {"attn_hyper_connection.", "mlp_hyper_connection."};
    for (int h = 0; h < 2; ++h) {
        const std::string p = hp[h];
        w.hc_norm[h] = up.f32(f[p + "hc_norm.weight"], D);
        w.hc_down[h] = q8((p + "input_mix_weight_down.weight").c_str());
        w.hc_up[h] = q8((p + "input_mix_weight_up.weight").c_str());
        const Tensor& inj = f[p + "block_inject_weight.weight"];
        w.hc_inj[h] = up.put<uint16_t>(bf16_of(inj), inj.nbytes);
    }
    {   // the router's rows, then the shared expert's gate, as f32
        const Tensor &r = f["mlp.gate.weight"], &sg = f["mlp.shared_expert_gate.weight"];
        if (r.ne[1] != NEXP || r.ne[0] != N)
            throw std::runtime_error("mtp: mlp.gate.weight is " + std::to_string(r.ne[0]) + " by " + std::to_string(r.ne[1]) +
                                     ", not the " + std::to_string(N) + " by " + std::to_string(NEXP) + " the router reads");
        if (sg.ne[0] != N || sg.ne[1] != 1)
            throw std::runtime_error("mtp: mlp.shared_expert_gate.weight is " + std::to_string(sg.ne[0]) + " by " +
                                     std::to_string(sg.ne[1]) + ", not the " + std::to_string(N) + " by 1 it reads");
        if (env_int("FNX_ROUTER_BF16", 0) != 0) {
            std::vector<uint16_t> h((size_t) (NEXP + 1) * N);
            std::memcpy(h.data(), bf16_of(r), (size_t) NEXP * N * 2);
            std::memcpy(h.data() + (size_t) NEXP * N, bf16_of(sg), (size_t) N * 2);
            w.router_bf16 = up.put<uint16_t>(h.data(), h.size() * 2);
        } else {
            std::vector<float> h((size_t) (NEXP + 1) * N);
            const uint16_t* a = bf16_of(r);
            for (size_t i = 0; i < (size_t) NEXP * N; ++i) { const uint32_t u = (uint32_t) a[i] << 16; std::memcpy(&h[i], &u, 4); }
            const uint16_t* b = bf16_of(sg);
            for (size_t i = 0; i < (size_t) N; ++i) { const uint32_t u = (uint32_t) b[i] << 16; std::memcpy(&h[(size_t) NEXP * N + i], &u, 4); }
            w.router = up.put<float>(h.data(), h.size() * 4);
        }
    }
    w.wq = up.dense(up.rows(f["self_attn.q_proj.weight"], qsa_hshard_eff() ? qrows : (qsa_pix2d() ? qrows_pair : qrows_all)));
    w.wk = up.dense(up.rows(f["self_attn.k_proj.weight"], (qsa_kv_hshard() || qsa_pix2d()) ? kvrows : kvrows_all));
    w.wv = up.dense(up.rows(f["self_attn.v_proj.weight"], (qsa_kv_hshard() || qsa_pix2d()) ? kvrows : kvrows_all));
    w.wo = up.dense(up.cols(f["self_attn.o_proj.weight"], woblocks));
    w.q_norm = up.f32(f["self_attn.q_norm.weight"], HD);
    w.k_norm = up.f32(f["self_attn.k_norm.weight"], HD);
    const Tensor& iqk = f["self_attn.indexer.index_qk_proj.weight"];
    if (iqk.ne[1] != (QSA_HEADS + 1) * QSA_KEY || iqk.ne[0] != N)
        throw std::runtime_error("mtp: " + iqk.name + " is " + std::to_string(iqk.ne[0]) + " by " + std::to_string(iqk.ne[1]) + ", not the " +
                                 std::to_string(N) + " by " + std::to_string((QSA_HEADS + 1) * QSA_KEY) + " (queries then key) it reads");
    w.idx_qk = up.dense(up.rows(iqk, range(0, (QSA_HEADS + 1) * QSA_KEY)));
    w.idx_qn = up.f32(f["self_attn.indexer.q_layernorm.weight"], QSA_KEY);
    w.idx_kn = up.f32(f["self_attn.indexer.k_layernorm.weight"], QSA_KEY);
    w.gu_e = up.expert_rows2(f.gate, f.up, c.ff0, c.ff1, w.gu_e_stride);
    w.down_e = up.expert_cols(f.down, c.ff0 / 32, c.ff1 / 32, w.down_e_stride);
    w.sh_gu = up.dense(up.rows2(f["mlp.shared_expert.gate_proj.weight"], range(c.ff0, c.ff1), f["mlp.shared_expert.up_proj.weight"],
                                range(c.ff0, c.ff1)));
    w.sh_down = up.dense(up.cols(f["mlp.shared_expert.down_proj.weight"], range(c.ff0 / 32, c.ff1 / 32)));
    mc.fc_emb = up.dense(up.rows(f["fc_embedding.weight"], range(0, N)));
    mc.fc_hid = up.dense(up.rows(f["fc_hidden.weight"], range(0, N)));
    mc.norm_emb = up.f32(f["pre_fc_norm_embedding.weight"], N);
    mc.norm_hid = up.f32(f["pre_fc_norm_hidden.weight"], D);
    mc.mix_norm = up.f32(f["hyper_connection_mixer.hc_norm.weight"], D);
    mc.mix_down = q8("hyper_connection_mixer.input_mix_weight_down.weight");
    mc.mix_up = q8("hyper_connection_mixer.input_mix_weight_up.weight");
    std::vector<int> rows(vocab.begin() + mc.dv0, vocab.begin() + mc.dv1);
    mc.head = up.dense(up.rows(*m.g.find("output.weight"), rows));
    for (const DW* d : {&mc.head, &w.wq, &w.wk, &w.wv, &w.wo, &w.idx_qk, &w.sh_gu, &w.sh_down, &mc.fc_emb, &mc.fc_hid})
        if (!d->s.q) throw std::runtime_error("mtp: a projection is not Q8_0");
}

bool is_gguf_path_s(const std::string& p) {
    if (p.size() < 5) return false;
    const std::string ext = p.substr(p.size() - 5);
    return (ext == ".gguf" || ext == ".GGUF");
}

std::string detect_mtp_block_prefix(const Gguf& g) {
    auto find_sfx = [&](const char* wanted) -> std::string {
        const size_t wlen = std::strlen(wanted);
        for (const auto& kv : g.tensors()) {
            const std::string& n = kv.first;
            if (n.rfind("blk.", 0) != 0) continue;
            const size_t dot = n.find('.', 4);
            if (dot == std::string::npos || dot == 4) continue;
            bool digits = true;
            for (size_t i = 4; i < dot; ++i)
                if (n[i] < '0' || n[i] > '9') { digits = false; break; }
            if (!digits) continue;
            if (n.size() - (dot + 1) == wlen && n.compare(dot + 1, wlen, wanted) == 0)
                return n.substr(0, dot + 1);
        }
        return {};
    };
    std::string p = find_sfx("nextn.eh_proj.weight");
    if (!p.empty()) return p;
    return find_sfx("nextn.enorm.weight");
}

std::string resolve_draft_vocab_path(const std::string& dir, const std::string& vocab_file, bool gguf_mode) {
    auto try_en = []() -> std::string {
        const std::string p1 = std::string(FNX_DIR) + "/data/draft_vocab_en.bin";
        if (fnx_file_readable(p1.c_str())) return p1;
        const std::string p2 = "data/draft_vocab_en.bin";
        if (fnx_file_readable(p2.c_str())) return p2;
        return p1;
    };
    if (vocab_file == "en") return try_en();
    if (!vocab_file.empty()) return vocab_file;
    if (gguf_mode) return try_en();
    return dir + "/draft_vocab.bin";
}

// Load a Qwen4-style GGUF MTP draft block (blk.40.* from either the main model GGUF when --mtp nextn
// or a standalone mtp-*.gguf) onto one card, matching src/core/mtp.cpp's exact tensor layout and math.
void load_mtp_gguf_card(const Model& m, const Gguf& mg, const std::string& prefix, const CardW& c,
                        const std::vector<int>& vocab, MtpCard& mc) {
    ck(cudaSetDevice(c.dev), "cudaSetDevice");
    CardW sink;
    sink.dev = c.dev;
    mc.dev = c.dev;
    Up up{sink, nullptr, &mc.allocs};
    auto T = [&](const std::string& sfx) -> const Tensor& { return mg.t(prefix + sfx); };
    auto T_opt = [&](const std::string& sfx) -> const Tensor* { return mg.find(prefix + sfx); };

    std::vector<int> qrows, kvrows, woblocks, qrows_all, kvrows_all, qrows_pair;
    for (int h = c.q0; h < c.q0 + c.nq; ++h) {
        for (int i = 0; i < 2 * HD; ++i) qrows.push_back(h * 2 * HD + i);
        for (int b = 0; b < HD / 32; ++b) woblocks.push_back(h * HD / 32 + b);
    }
    for (int h = c.kv0; h < c.kv0 + c.nkv; ++h)
        for (int i = 0; i < HD; ++i) kvrows.push_back(h * HD + i);
    for (int h = c.kv0 * (NQH / NKVH); h < (c.kv0 + 1) * (NQH / NKVH); ++h)
        for (int i = 0; i < 2 * HD; ++i) qrows_pair.push_back(h * 2 * HD + i);
    for (int i = 0; i < NQH * 2 * HD; ++i) qrows_all.push_back(i);
    for (int i = 0; i < NKVH * HD; ++i) kvrows_all.push_back(i);

    LayerW& w = mc.L;
    const char* hp[2] = {"hc_attn_", "hc_ffn_"};
    for (int h = 0; h < 2; ++h) {
        const std::string hs = hp[h];
        w.hc_norm[h] = up.f32(T(hs + "norm.weight"), D);
        if (const Tensor* dn = T_opt(hs + "down.weight")) {
            w.hc_down[h] = up.q8split_rows(*dn, 0, LR);
            w.hc_inj[h] = up.bf16(T(hs + "inject.weight"));
        } else {
            const Tensor& di = T(hs + "down_inject.weight");
            if (di.ne[0] != D || di.ne[1] != LR + HC)
                throw std::runtime_error("mtp: " + di.name + " shape mismatch");
            w.hc_down[h] = up.q8split_rows(di, 0, LR);
            w.hc_inj[h] = up.bf16_rows(di, LR, LR + HC);
        }
        w.hc_up[h] = up.q8split_rows(T(hs + "up.weight"), 0, D);
    }
    {
        const Tensor& gi = T("ffn_gate_inp.weight");
        const Tensor& gs = T("ffn_gate_inp_shexp.weight");
        if (gi.ne[1] != NEXP || gi.ne[0] != N || gs.ne[1] != 1 || gs.ne[0] != N)
            throw std::runtime_error("mtp: router weight shape mismatch");
        if (env_int("FNX_ROUTER_BF16", 0) != 0) {
            w.router_bf16 = up.bf16_cat(gi, gs, N);
        } else {
            std::vector<float> rbuf((size_t) (NEXP + 1) * N);
            conv::dequantize(gi.type, gi.data, (size_t) NEXP * N, rbuf.data());
            conv::dequantize(gs.type, gs.data, (size_t) N, rbuf.data() + (size_t) NEXP * N);
            w.router = up.put<float>(rbuf.data(), rbuf.size() * 4);
        }
    }
    const std::vector<int>& qr = qsa_hshard_eff() ? qrows : (qsa_pix2d() ? qrows_pair : qrows_all);
    const std::vector<int>& kvr = (qsa_kv_hshard() || qsa_pix2d()) ? kvrows : kvrows_all;
    if (const Tensor* tq = T_opt("attn_q.weight")) {
        w.wq = up.dense(up.rows(*tq, qr));
        w.wk = up.dense(up.rows(T("attn_k.weight"), kvr));
        w.wv = up.dense(up.rows(T("attn_v.weight"), kvr));
    } else {
        const Tensor& tqkv = T("attn_qkv.weight");
        const int rq = NQH * 2 * HD, rk = NKVH * HD;
        std::vector<int> k_rows, v_rows;
        k_rows.reserve(kvr.size());
        v_rows.reserve(kvr.size());
        for (int r : kvr) {
            k_rows.push_back(rq + r);
            v_rows.push_back(rq + rk + r);
        }
        w.wq = up.dense(up.rows(tqkv, qr));
        w.wk = up.dense(up.rows(tqkv, k_rows));
        w.wv = up.dense(up.rows(tqkv, v_rows));
    }
    w.wo = up.dense(up.cols(T("attn_output.weight"), woblocks));
    w.q_norm = up.f32(T("attn_q_norm.weight"), HD);
    w.k_norm = up.f32(T("attn_k_norm.weight"), HD);
    // Optional indexer on draft block (Qwen4 blk.40 runs dense attention when indexer tensors are absent).
    if (const Tensor* iq = T_opt("indexer.q_proj.weight")) {
        const Tensor& ik = T("indexer.k_proj.weight");
        w.idx_wq = up.bf16(*iq);
        w.idx_wk = up.bf16(ik);
        w.idx_qn = up.f32(T("indexer.q_norm.weight"), QSA_KEY);
        w.idx_kn = up.f32(T("indexer.k_norm.weight"), QSA_KEY);
    }
    if (const Tensor* t_ge = T_opt("ffn_gate_exps.weight")) {
        w.gu_e = up.expert_rows2(*t_ge, T("ffn_up_exps.weight"), c.ff0, c.ff1, w.gu_e_stride);
    } else {
        w.gu_e = up.expert_rows_gu(T("ffn_gate_up_exps.weight"), c.ff0, c.ff1, w.gu_e_stride);
    }
    w.down_e = up.expert_cols(T("ffn_down_exps.weight"), c.ff0 / 32, c.ff1 / 32, w.down_e_stride);
    w.sh_gu = up.dense(up.rows2(T("ffn_gate_shexp.weight"), range(c.ff0, c.ff1),
                                T("ffn_up_shexp.weight"), range(c.ff0, c.ff1)));
    w.sh_down = up.dense(up.cols(T("ffn_down_shexp.weight"), range(c.ff0 / 32, c.ff1 / 32)));
    // nextn.eh_proj.weight [2*N, N]: columns [0, N) -> fc_embedding, columns [N, 2*N) -> fc_hidden
    {
        const Tensor& eh = T("nextn.eh_proj.weight");
        if (eh.ne[0] != 2 * N || eh.ne[1] != N)
            throw std::runtime_error("mtp: " + eh.name + " is [" + std::to_string(eh.ne[0]) + ", " +
                                     std::to_string(eh.ne[1]) + "], expected [" + std::to_string(2 * N) + ", " + std::to_string(N) + "]");
        mc.fc_emb = up.dense(up.cols(eh, range(0, N / 32)));
        mc.fc_hid = up.dense(up.cols(eh, range(N / 32, 2 * N / 32)));
    }
    mc.norm_emb = up.f32(T("nextn.enorm.weight"), N);
    mc.norm_hid = up.f32(T("nextn.hnorm.weight"), D);
    mc.mix_norm = up.f32(T("nextn.hc_head_norm.weight"), D);
    mc.mix_down = up.q8split_rows(T("nextn.hc_head_down.weight"), 0, LR);
    mc.mix_up = up.q8split_rows(T("nextn.hc_head_up.weight"), 0, D);
    std::vector<int> rows(vocab.begin() + mc.dv0, vocab.begin() + mc.dv1);
    mc.head = up.dense(up.rows(*m.g.find("output.weight"), rows));
    for (const DW* d : {&mc.head, &w.wq, &w.wk, &w.wv, &w.wo, &w.sh_gu, &w.sh_down, &mc.fc_emb, &mc.fc_hid})
        if (!d->s.q) throw std::runtime_error("mtp: a GGUF draft projection is not Q8_0");
}

}  // namespace

#if FNX_27B
// the 27B's draft head: this card's rows of output.weight for its share of the draft vocabulary (the layer itself came
// with the model). dir names where the layer comes from, so a Flash-Next runtime directory in a 27B config fails here
Mtp::Mtp(const Model& m, const std::string& dir, const std::string& vocab_file) {
    if (dir != "nextn") throw std::runtime_error("mtp: the 27B's draft layer is the GGUF's own: its directory is \"nextn\", not \"" + dir + "\"");
    if (vocab_file.empty()) throw std::runtime_error("mtp: the 27B needs a draft vocabulary file");
    {
        std::FILE* f = std::fopen(vocab_file.c_str(), "rb");
        if (!f) throw std::runtime_error("mtp: cannot open " + vocab_file);
        uint64_t fsz = 0;
        if (!fnx_file_size_from_fp(f, fsz) || fsz % 4 != 0) {
            std::fclose(f);
            throw std::runtime_error("mtp: " + vocab_file + " is not whole int32 token ids (" + std::to_string((unsigned long long) fsz) + " bytes)");
        }
        int32_t id;
        while (std::fread(&id, 4, 1, f) == 1) vocab.push_back(id);
        const bool io_bad = std::ferror(f) != 0;
        std::fclose(f);
        if (io_bad || vocab.size() * 4 != (size_t) fsz)
            throw std::runtime_error("mtp: " + vocab_file + " stopped at " + std::to_string(vocab.size() * 4) +
                                     " of its " + std::to_string((unsigned long long) fsz) + " bytes");
        if (vocab.empty()) throw std::runtime_error("mtp: " + vocab_file + " is empty");
        for (int id2 : vocab)
            if (id2 < 0 || id2 >= m.vocab) throw std::runtime_error("mtp: " + vocab_file + " holds a token outside the vocabulary");
    }
    cards.resize(NCARD);
    if (m.tp_weights.size() == (size_t) NCARD && !tp_weights_are_uniform(m.tp_weights)) {
        const auto vparts = partition_vocab(m.tp_weights, (int) vocab.size(), 32);
        for (int c = 0; c < NCARD; ++c) {
            cards[c].dv0 = vparts[(size_t) c].first;
            cards[c].dv1 = vparts[(size_t) c].second;
        }
    } else {
        const int step = ((int) vocab.size() + NCARD - 1) / NCARD;
        for (int c = 0; c < NCARD; ++c) {
            cards[c].dv0 = (std::min)((int) vocab.size(), c * step);
            cards[c].dv1 = (std::min)((int) vocab.size(), (c + 1) * step);
        }
    }
    std::vector<std::thread> th;
    std::vector<std::string> errs(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        th.emplace_back([&, c] {
            try {
                MtpCard& mc = cards[c];
                ck(cudaSetDevice(m.cards[c].dev), "cudaSetDevice");
                CardW sink;   // Up counts bytes into a CardW
                sink.dev = mc.dev = m.cards[c].dev;
                Up up{sink, nullptr, &mc.allocs};
                mc.head = up.dense(up.rows(*m.g.find("output.weight"), std::vector<int>(vocab.begin() + mc.dv0, vocab.begin() + mc.dv1)));
                if (!mc.head.s.q) throw std::runtime_error("mtp: output.weight is not Q8_0");
            } catch (const std::exception& e) { errs[c] = e.what(); }
        });
    }
    for (auto& t : th) t.join();
    for (int c = 0; c < NCARD; ++c)
        if (!errs[c].empty()) {
            free_mtp_cards(cards);
            throw std::runtime_error("mtp card " + std::to_string(c) + ": " + errs[c]);
        }
    g_mtp_live.fetch_add(1, std::memory_order_release);
}
#else
Mtp::Mtp(const Model& m, const std::string& dir, const std::string& vocab_file) {
    const bool gguf_mode = (dir == "nextn" || is_gguf_path_s(dir));
    {
        const std::string vf = resolve_draft_vocab_path(dir, vocab_file, gguf_mode);
        std::FILE* f = std::fopen(vf.c_str(), "rb");
        if (!f) throw std::runtime_error("mtp: cannot open " + vf);
        uint64_t fsz = 0;
        if (!fnx_file_size_from_fp(f, fsz) || fsz % 4 != 0) {
            std::fclose(f);
            throw std::runtime_error("mtp: " + vf + " is not whole int32 token ids (" + std::to_string((unsigned long long) fsz) + " bytes)");
        }
        int32_t id;
        while (std::fread(&id, 4, 1, f) == 1) vocab.push_back(id);
        const bool io_bad = std::ferror(f) != 0;
        std::fclose(f);
        if (io_bad || vocab.size() * 4 != (size_t) fsz)
            throw std::runtime_error("mtp: " + vf + " stopped at " + std::to_string(vocab.size() * 4) +
                                     " of its " + std::to_string((unsigned long long) fsz) + " bytes");
        if (vocab.empty()) throw std::runtime_error("mtp: " + vf + " is empty");
        for (int id2 : vocab)
            if (id2 < 0 || id2 >= m.vocab) throw std::runtime_error("mtp: " + vf + " holds a token outside the vocabulary");
    }
    cards.resize(NCARD);
    if (m.tp_weights.size() == (size_t) NCARD && !tp_weights_are_uniform(m.tp_weights)) {
        const auto vparts = partition_vocab(m.tp_weights, (int) vocab.size(), 32);
        for (int c = 0; c < NCARD; ++c) {
            cards[c].dv0 = vparts[(size_t) c].first;
            cards[c].dv1 = vparts[(size_t) c].second;
        }
    } else {
        const int step = ((int) vocab.size() + NCARD - 1) / NCARD;
        for (int c = 0; c < NCARD; ++c) {
            cards[c].dv0 = (std::min)((int) vocab.size(), c * step);
            cards[c].dv1 = (std::min)((int) vocab.size(), (c + 1) * step);
        }
    }
    std::vector<std::thread> th;
    std::vector<std::string> errs(NCARD);
    if (gguf_mode) {
        std::unique_ptr<Gguf> ext_g;
        const Gguf* mg = &m.g;
        if (dir != "nextn") {
            ext_g = std::make_unique<Gguf>(dir);
            mg = ext_g.get();
        }
        const std::string prefix = detect_mtp_block_prefix(*mg);
        if (prefix.empty())
            throw std::runtime_error("mtp: no blk.<id>.nextn.eh_proj.weight found in " + (dir == "nextn" ? std::string("main GGUF") : dir));
        std::fprintf(stderr, "slenderengine: loading GGUF MTP draft block %s from %s (%zu draft vocab tokens)\n",
                     prefix.c_str(), dir == "nextn" ? "main GGUF" : dir.c_str(), vocab.size());
        for (int c = 0; c < NCARD; ++c)
            th.emplace_back([&, c] {
                try { load_mtp_gguf_card(m, *mg, prefix, m.cards[c], vocab, cards[c]); } catch (const std::exception& e) { errs[c] = e.what(); }
            });
        for (auto& t : th) t.join();
    } else {
        const MtpFiles files(dir);
        for (int c = 0; c < NCARD; ++c)
            th.emplace_back([&, c] {
                try { load_mtp_card(m, files, m.cards[c], vocab, cards[c]); } catch (const std::exception& e) { errs[c] = e.what(); }
            });
        for (auto& t : th) t.join();
    }
    for (int c = 0; c < NCARD; ++c)
        if (!errs[c].empty()) {
            free_mtp_cards(cards);   // no destructor runs for a constructor that throws
            throw std::runtime_error("mtp card " + std::to_string(c) + ": " + errs[c]);
        }
    g_mtp_live.fetch_add(1, std::memory_order_release);
}
#endif

Mtp::~Mtp() {
    g_mtp_live.fetch_sub(1, std::memory_order_release);
    free_mtp_cards(cards);
}

// Block-FP8 (F8_E4M3 + FP32 weight_scale_inv) tensor-type and metadata recognition (non-breaking; preserves all
// existing GGUF/IQ/Q8 paths).  Matches slender::kernels::fp8blk::kGgmlTypeFp8Block (43) and raw 1-byte I8 (24)
// paired with `<name>_scale_inv`.
namespace {
constexpr uint32_t kGgmlTypeI8Raw = 24;
constexpr uint32_t kGgmlTypeFp8Block = 43;

bool is_fp8_scale_inv_name(const std::string& name) {
    constexpr const char* kSuf = "_scale_inv";
    constexpr size_t kLen = 10;
    return name.size() >= kLen && name.compare(name.size() - kLen, kLen, kSuf) == 0;
}

bool is_fp8_e4m3_tensor(const Tensor& t, const Gguf& g) {
    if (t.type == kGgmlTypeFp8Block) return true;
    if (t.type == kGgmlTypeI8Raw) {
        const Tensor* s = g.find(t.name + "_scale_inv");
        if (s != nullptr && s->type == T_F32) return true;
    }
    return false;
}

struct Fp8BlockMeta {
    bool detected = false;
    int block_n = 128;
    int block_k = 128;
    size_t weight_tensors = 0;
    size_t scale_inv_tensors = 0;
    bool embed_tokens_fp8 = false;
};

Fp8BlockMeta detect_fp8_block_meta(const Gguf& g) {
    Fp8BlockMeta meta;
    auto read_dim = [&](const char* k1, const char* k2, int& dst) {
        for (const char* k : {k1, k2}) {
            if (!g.has(k)) continue;
            try {
                const int64_t v = g.i(k);
                if (v > 0 && v <= 4096) {
                    dst = (int) v;
                    return;
                }
            } catch (const std::exception&) {
            }
        }
    };
    read_dim("general.quantization_block_n", "quantization.fp8.block_n", meta.block_n);
    read_dim("general.quantization_block_k", "quantization.fp8.block_k", meta.block_k);

    for (const auto& kv : g.tensors()) {
        const std::string& name = kv.first;
        const Tensor& t = kv.second;
        if (is_fp8_scale_inv_name(name)) {
            if (t.type == T_F32) ++meta.scale_inv_tensors;
            continue;
        }
        if (is_fp8_e4m3_tensor(t, g)) {
            ++meta.weight_tensors;
            if (name == "token_embd.weight" || name == "model.embed_tokens.weight" ||
                name == "model.language_model.embed_tokens.weight") {
                meta.embed_tokens_fp8 = true;
            }
            if (const Tensor* sc = g.find(name + "_scale_inv"); sc != nullptr) {
                if (sc->type != T_F32) {
                    throw std::runtime_error("slenderengine: Block-FP8 scale tensor " + sc->name + " is ggml type " +
                                             std::to_string(sc->type) + ", expected F32");
                }
                const int64_t exp_k = (t.ne[0] + meta.block_k - 1) / meta.block_k;
                const int64_t exp_n = (t.ne[1] + meta.block_n - 1) / meta.block_n;
                const bool scalar_ok = (sc->ne[0] == 1 && sc->ne[1] == 1);
                const bool block_ok = (sc->ne[0] == exp_k && sc->ne[1] == exp_n && sc->ne[2] == t.ne[2]);
                if (!scalar_ok && !block_ok) {
                    throw std::runtime_error("slenderengine: Block-FP8 scale tensor " + sc->name + " shape [" +
                                             std::to_string(sc->ne[0]) + ", " + std::to_string(sc->ne[1]) +
                                             "] does not match F8_E4M3 weight " + name + " [" +
                                             std::to_string(t.ne[0]) + ", " + std::to_string(t.ne[1]) +
                                             "] with block [" + std::to_string(meta.block_n) + ", " +
                                             std::to_string(meta.block_k) + "]");
                }
            }
        }
    }
    meta.detected = (meta.weight_tensors > 0 || meta.scale_inv_tensors > 0);
    return meta;
}
}  // namespace

// A file whose routed experts the engine has no kernel for is refused here, in one plain line, before anything is read into RAM or placed on
// the cards (the app's rule, slender_control/split_engine.py, refuses it earlier; this is the same check for a start that skipped the rule). The
// server then starts the normal layer split. Q2_0 is not listed: the Gguf has already repacked it to Q4_0.
static void check_supported(const Gguf& g) {
    const Fp8BlockMeta fp8 = detect_fp8_block_meta(g);
    if (fp8.detected) {
        std::fprintf(stderr,
                     "slenderengine: detected Block-FP8 F8_E4M3 metadata (%zu weight tensors, %zu weight_scale_inv tensors, "
                     "block [%d, %d], embed_fp8=%d)\n",
                     fp8.weight_tensors, fp8.scale_inv_tensors, fp8.block_n, fp8.block_k,
                     fp8.embed_tokens_fp8 ? 1 : 0);
    }
    const uint32_t ok[] = {T_Q4_K, T_Q5_K, T_Q4_1, T_Q5_1, T_Q8_0, T_Q4_0, T_IQ4_NL, T_IQ4_XS, T_IQ3_S, T_IQ3_XXS, T_IQ2_S};
    for (const auto& kv : g.tensors()) {
        const std::string& n = kv.first;
        if (is_fp8_scale_inv_name(n)) continue;
        if (n.find("_exps.weight") == std::string::npos || n.find("shexp") != std::string::npos) continue;
        if (is_fp8_e4m3_tensor(kv.second, g)) {
            throw std::runtime_error("the all-cards split engine detected Block-FP8 F8_E4M3 routed experts (" + n +
                                     ", block [" + std::to_string(fp8.block_n) + ", " + std::to_string(fp8.block_k) +
                                     "]); use the normal layer split Block-FP8 path");
        }
        if (std::find(std::begin(ok), std::end(ok), kv.second.type) == std::end(ok))
            throw std::runtime_error("the all-cards split engine does not read this model's routed experts (" + n + " is ggml type " +
                                     std::to_string(kv.second.type) + "); use the normal layer split");
    }
}

Model::Model(const std::string& path, Load how, Store* store, const std::string* image, const std::string& ple_gguf,
             const std::string& pack_dir)
    : g(path, ple_gguf.empty() ? Gguf::OpenMode::AllShards : Gguf::OpenMode::AllowMissingPle) {
    const bool use_exl3_pack = !pack_dir.empty();
    if (use_exl3_pack && !exl3_pack_dir_is_exl3(pack_dir)) {
        throw std::runtime_error("slenderengine: --pack " + pack_dir +
                                 " is not a native EXL3 pack (missing EXL3 native_experts.txt)");
    }
    const bool exl3_ep_mode = use_exl3_pack &&
                              (env_int("FNX_SPLIT_EXL3_EP", 0) != 0 || env_int("FNX_EXL3_EP", 0) != 0);
    // the cards first: reading the embeddings into RAM below takes seconds on a cold cache
    {
        int ndev = 0;
        ck(cudaGetDeviceCount(&ndev), "cudaGetDeviceCount");
        // a build for another count than the cards it is given is a config or build mistake (a 2-card binary on
        // prod's three would serve, slower): CUDA_VISIBLE_DEVICES (the config's "gpu") must name exactly NCARD
        if (ndev != NCARD)
            throw std::runtime_error("slenderengine: built for " + std::to_string(NCARD) + " cards (FNX_NCARD), " + std::to_string(ndev) +
                                     " visible: set CUDA_VISIBLE_DEVICES (a config's \"gpu\") to " + std::to_string(NCARD) +
                                     " of them, or build for " + std::to_string(ndev) + " (make FNX_NCARD=" + std::to_string(ndev) + ")");
        check_cards();
        caps.resize(NCARD);
        for (int c = 0; c < NCARD; ++c) caps[(size_t) c] = card_cap(c);
    }
    if (!use_exl3_pack) check_supported(g);
#if FNX_27B
    const std::string p = "qwen35.";
    // block_count holds the draft (nextn) layer too
    if (g.i(p + "block_count") != NL + g.i(p + "nextn_predict_layers") || g.i(p + "nextn_predict_layers") != 1 ||
        g.i(p + "embedding_length") != N || g.i(p + "feed_forward_length") != FFD || g.i(p + "ssm.group_count") != NKH ||
        g.i(p + "ssm.time_step_rank") != NVH || g.i(p + "attention.head_count") != NQH ||
        g.i(p + "attention.head_count_kv") != NKVH || g.i(p + "full_attention_interval") != 4 ||
        g.i(p + "attention.key_length") != HD || g.i(p + "attention.value_length") != HD || g.i(p + "ssm.state_size") != HS ||
        g.i(p + "ssm.inner_size") != NVH * HS || g.i(p + "ssm.conv_kernel") != 4 || g.i(p + "rope.dimension_count") != NROT)
        throw std::runtime_error("27b: this GGUF's geometry is not Qwen3.8-27B's");
#else
    const std::string p = "qwen4exp.";
#if FNX_QWEN4
    const int64_t bc = g.i(p + "block_count");
    if ((bc != NL && bc != NL + 1) || g.i(p + "embedding_length") != N || g.i(p + "expert_count") != NEXP ||
        g.i(p + "ssm.group_count") != NKH || g.i(p + "ssm.time_step_rank") != NVH || g.i(p + "attention.head_count") != NQH ||
        g.i(p + "attention.head_count_kv") != NKVH || g.i(p + "hyper_connection.count") != HC ||
        g.i(p + "hyper_connection.low_rank") != LR || g.i(p + "expert_feed_forward_length") != FF ||
        g.i(p + "attention.indexer.head_count") != QSA_HEADS || g.i(p + "attention.indexer.key_length") != QSA_KEY ||
        g.i(p + "attention.indexer.top_k") != QSA_TOP_K || g.i(p + "expert_used_count") != TOPK ||
        g.i(p + "rope.dimension_count") != NROT)
        throw std::runtime_error("slenderengine: this GGUF's geometry is not Qwen4-35B-A3B's");
#else
    if (g.i(p + "block_count") != NL || g.i(p + "embedding_length") != N || g.i(p + "expert_count") != NEXP ||
        g.i(p + "ssm.group_count") != NKH || g.i(p + "ssm.time_step_rank") != NVH || g.i(p + "attention.head_count") != NQH ||
        g.i(p + "attention.head_count_kv") != NKVH || g.i(p + "hyper_connection.count") != HC ||
        g.i(p + "hyper_connection.low_rank") != LR || g.i(p + "expert_feed_forward_length") != FF ||
        g.i(p + "attention.indexer.head_count") != QSA_HEADS || g.i(p + "attention.indexer.key_length") != QSA_KEY ||
        g.i(p + "attention.indexer.top_k") != QSA_TOP_K || g.i(p + "expert_used_count") != TOPK ||
        g.i(p + "rope.dimension_count") != NROT)
        throw std::runtime_error("slenderengine: this GGUF's geometry is not Flash-Next's");
#endif
    // the shared expert is split by the routed experts' ff ranges (CardW ff0, ff1)
    for (int l = 0; l < NL; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        if (g.t(b + "ffn_gate_shexp.weight").ne[1] != FF || g.t(b + "ffn_up_shexp.weight").ne[1] != FF || g.t(b + "ffn_down_shexp.weight").ne[0] != FF)
            throw std::runtime_error("slenderengine: layer " + std::to_string(l) + "'s shared expert is not " + std::to_string(FF) + " wide");
    }
#endif
    eps = (float) g.f(p + "attention.layer_norm_rms_epsilon");
    rope_base = (float) g.f(p + "rope.freq_base");
    // the trained length bounds the context (Engine refuses past it, or past it x FNX_ROPE_SCALE), so a model must name it
    {
        const int64_t n = g.i(p + "context_length");
        if (n <= 0 || n > INT32_MAX) throw std::runtime_error("slenderengine: " + p + "context_length " + std::to_string(n) + " is not a context length");
        ctx_train = (int) n;
    }
    // the model's own rotary scaling, which Engine runs by default (choose_rope); what sFNX cannot follow throws here
    {
        const ModelRope mr = model_rope(g, p);
        yarn_factor = mr.yarn_factor;
        yarn_orig = mr.yarn_orig;
    }
    tok_embd = &g.t("token_embd.weight");
#if FNX_27B
    if (tok_embd->type != T_Q8_0) throw std::runtime_error("27b: token_embd.weight is not Q8_0 (the host's embedding reads Q8_0)");
    vocab = (int) tok_embd->ne[1];
    if (g.t("output.weight").ne[1] != vocab || g.t("output.weight").ne[0] != N)
        throw std::runtime_error("27b: output.weight is not [" + std::to_string(N) + "][" + std::to_string(vocab) + "] (token_embd's vocabulary)");
    {   // the host gathers its rows every window: a row read from the disk costs milliseconds, so keep it in RAM
        const auto t0 = std::chrono::steady_clock::now();
        lock_in_ram(*tok_embd);
        std::fprintf(stderr, "27b: %s (%.1f GB) locked in RAM in %.1f s\n", tok_embd->name.c_str(), tok_embd->nbytes / 1e9,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
#else
    if (!ple_gguf.empty()) {
        ple_g = std::make_unique<Gguf>(ple_gguf, Gguf::OpenMode::SingleFile);
        ple_table = &ple_g->t("per_layer_token_embd.weight");
        std::fprintf(stderr, "slenderengine: using external PLE table from %s\n", ple_gguf.c_str());
    } else {
        ple_table = &g.t("per_layer_token_embd.weight");
    }
    if (tok_embd->type != T_Q8_0) throw std::runtime_error("slenderengine: token_embd.weight is not Q8_0 (the host's embedding reads Q8_0)");
    {
        const uint32_t pt = ple_table->type;
        const bool ple_ok = pt == T_IQ4_NL || pt == T_Q8_0 || pt == T_Q5_0 || pt == T_Q5_1 ||
                            pt == T_Q4_0 || pt == T_Q4_1 || pt == T_BF16 || pt == T_F16 || pt == T_F32;
        if (!ple_ok)
            throw std::runtime_error("slenderengine: per_layer_token_embd.weight has unsupported ggml type " + std::to_string(pt) +
                                     " (supported: IQ4_NL, Q8_0, Q5_0, Q5_1, Q4_0, Q4_1, BF16, F16, F32)");
    }
    vocab = (int) tok_embd->ne[1];
    // Overlap RAM locking of token_embd & ple_table (11.5+ GB in Shard 2) with GPU shard loading
    // on plain loads (SLENDER_PLE_LOCK_ASYNC=0 restores synchronous pre-load locking).
    std::thread ple_lock_thr;
    std::exception_ptr ple_lock_err;
    double ple_lock_s = 0.0;
    struct JoinGuard {
        std::thread& t;
        ~JoinGuard() { if (t.joinable()) t.join(); }
    } ple_lock_guard{ple_lock_thr};
    const bool async_ple_lock = (how == Load::PLAIN && env_int("FNX_PLE_LOCK_ASYNC", 1) != 0);
    if (async_ple_lock) {
        const Tensor* te_p = tok_embd;
        const Tensor* pt_p = ple_table;
        ple_lock_thr = std::thread([te_p, pt_p, &ple_lock_err, &ple_lock_s] {
            try {
                const auto t0 = std::chrono::steady_clock::now();
                lock_in_ram(*te_p);
                lock_in_ram(*pt_p);
                ple_lock_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            } catch (...) {
                ple_lock_err = std::current_exception();
            }
        });
    } else {
        const auto t0 = std::chrono::steady_clock::now();
        for (const Tensor* t : {tok_embd, ple_table}) lock_in_ram(*t);
        std::fprintf(stderr, "slenderengine: %s and %s (%.1f GB) locked in RAM in %.1f s\n", tok_embd->name.c_str(), ple_table->name.c_str(),
                     (tok_embd->nbytes + ple_table->nbytes) / 1e9, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    for (int64_t v : g.ia(p + "ple.layer_multipliers")) ple_mult.push_back((uint64_t) v);
    for (int64_t v : g.ia(p + "ple.head_offsets")) ple_off.push_back((uint64_t) v);
    for (int64_t v : g.ia(p + "ple.head_vocab_sizes")) ple_vocab.push_back((uint64_t) v);
    // the gather reads ple_mult[0..PLE_ORDERS) and a head h at mixed % ple_vocab[h] + ple_off[h]: the arrays must be that
    // long and every head's range must stay inside the table, or the gather reads rows (or zero-modulo) the metadata invented
    if (ple_mult.size() != PLE_ORDERS || ple_off.size() != PLE_HEADS || ple_vocab.size() != PLE_HEADS)
        throw std::runtime_error("slenderengine: the PLE metadata holds " + std::to_string(ple_mult.size()) + " multipliers and " +
                                 std::to_string(ple_off.size()) + " offsets and " + std::to_string(ple_vocab.size()) +
                                 " vocab sizes, want " + std::to_string(PLE_ORDERS) + " and " + std::to_string(PLE_HEADS) + " and " +
                                 std::to_string(PLE_HEADS));
    {
        // a zero multiplier drops its n-gram from the hash silently: the gather still runs, on fewer orders than the model trained with
        for (int j = 0; j < PLE_ORDERS; ++j)
            if (!ple_mult[j]) throw std::runtime_error("slenderengine: PLE multiplier " + std::to_string(j) + " is 0, which drops that n-gram from the hash");
        static_assert(PLE_HEADS * PLE_DIM == N, "the gather tiles PLE_HEADS rows of PLE_DIM into one embedding row");
        if (ple_table->ne[0] != PLE_DIM)
            throw std::runtime_error("slenderengine: " + ple_table->name + " is " + std::to_string(ple_table->ne[0]) + " a row, not the " +
                                     std::to_string(PLE_DIM) + " the gather tiles into the embedding");
        const uint64_t rows = (uint64_t) ple_table->ne[1];   // the gather reads rows of per_layer_token_embd, not the layer's key table
        for (int h = 0; h < PLE_HEADS; ++h) {
            // head h gathers rows [off, off+vocab): bound each side on its own so a negative offset (which wraps huge)
            // trips the check instead of slipping past a summed top
            if (!ple_vocab[h]) throw std::runtime_error("slenderengine: PLE head " + std::to_string(h) + " has an empty vocabulary");
            if (ple_off[h] >= rows || ple_vocab[h] > rows - ple_off[h])
                throw std::runtime_error("slenderengine: PLE head " + std::to_string(h) + " gathers from row " + std::to_string((int64_t) ple_off[h]) +
                                         " for " + std::to_string(ple_vocab[h]) + ", past " + ple_table->name + "'s " + std::to_string(rows));
        }
    }
    ple_eos = g.has(p + "ple.eos_token_id")
                  ? g.i(p + "ple.eos_token_id")
                  : (g.has("tokenizer.ggml.eos_token_id") ? g.i("tokenizer.ggml.eos_token_id") : 248044);
    ple_image = g.has(p + "ple.image_token_id") ? g.i(p + "ple.image_token_id") : 248056;
#endif
    cards.resize(NCARD);
    // Estimate sharded vs fixed-per-card VRAM for BW/VRAM-weighted TP auto-sizing (exclude RAM-resident embeddings).
    double sharded_bytes = use_exl3_pack ? (double) exl3_pack_experts_file_bytes(pack_dir) : 0.0;
    double fixed_per_card = 2.0 * (double) (1ull << 30);   // baseline CUDA context + KV + scratch per card
    for (const auto& kv : g.tensors()) {
        const std::string& nm = kv.first;
        const double nb = (double) kv.second.nbytes;
        if (nm == "token_embd.weight" || nm == "per_layer_token_embd.weight") continue;
        if (use_exl3_pack && nm.find("_exps.weight") != std::string::npos && nm.find("shexp") == std::string::npos) continue;
        if (nm == "output.weight" ||
            nm.find("ffn_gate") != std::string::npos || nm.find("ffn_up") != std::string::npos ||
            nm.find("ffn_down") != std::string::npos || nm.find("attn_qkv") != std::string::npos ||
            nm.find("ssm_out") != std::string::npos || nm.find("ssm_in") != std::string::npos ||
            nm.find("attn_q.") != std::string::npos || nm.find("attn_output.") != std::string::npos) {
            sharded_bytes += nb;
        } else {
            fixed_per_card += nb;
        }
    }
    const char* tp_w_env = env_raw("FNX_TP_WEIGHTS");
    const std::string tp_w_spec = tp_w_env ? std::string(tp_w_env) : std::string("auto");
    tp_weights = compute_tp_weights(caps, sharded_bytes, fixed_per_card, tp_w_spec, FF, FF_CARD_MAX);
    const bool asym_tp = !tp_weights_are_uniform(tp_weights);

    // key heads per card (their q and k), value heads (numbered s * NKH + k, listed ascending: the order the card's
    // slices are laid out in), FF slices, and output vocabulary slices.
    int kparts[NCARD][2], ffparts[NCARD][2], vrange[NCARD][2];
    std::vector<std::vector<int>> vparts(NCARD);
    if (asym_tp) {
        const auto ffp = partition_ff(tp_weights, FF, FF_CARD_MAX);
        const auto gp = partition_gdn_heads(tp_weights, NKH, VPK);
        const auto vp = partition_vocab(tp_weights, vocab, 32);
        for (int c = 0; c < NCARD; ++c) {
            ffparts[c][0] = ffp[(size_t) c].first;
            ffparts[c][1] = ffp[(size_t) c].second;
            kparts[c][0] = gp.kparts[(size_t) c].first;
            kparts[c][1] = gp.kparts[(size_t) c].second;
            vparts[(size_t) c] = gp.vparts[(size_t) c];
            vrange[c][0] = vp[(size_t) c].first;
            vrange[c][1] = vp[(size_t) c].second;
        }
        std::string ws, ffs_s, kh_s, vs;
        for (int c = 0; c < NCARD; ++c) {
            char buf[32];
            std::snprintf(buf, sizeof buf, "%.3f", tp_weights[(size_t) c]);
            ws += (c ? ", " : "") + std::string(buf);
            ffs_s += (c ? ", " : "") + std::to_string(ffparts[c][1] - ffparts[c][0]);
            kh_s += (c ? ", " : "") + std::to_string(kparts[c][1]);
            vs += (c ? ", " : "") + std::to_string(vrange[c][1] - vrange[c][0]);
        }
        std::fprintf(stderr, "slenderengine: asymmetric TP%d weights [%s] -> FF [%s], GDN kh [%s], vocab [%s]\n",
                     NCARD, ws.c_str(), ffs_s.c_str(), kh_s.c_str(), vs.c_str());
    } else {
        for (int c = 0; c < NCARD; ++c) {
            kparts[c][0] = khead_first(NCARD, c);
            kparts[c][1] = khead_count(NCARD, c);
            ffparts[c][0] = ff_lo(NCARD, c);
            ffparts[c][1] = ff_hi(NCARD, c);
        }
        for (int v = 0; v < NVH; ++v) vparts[(size_t) vhead_card(NCARD, v)].push_back(v);
        const int vstep = (vocab + NCARD - 1) / NCARD;
        for (int c = 0; c < NCARD; ++c) {
            vrange[c][0] = c * vstep;
            vrange[c][1] = (std::min)(vocab, (c + 1) * vstep);
        }
    }
    if (use_exl3_pack && !exl3_ep_mode) {
        bool ff_128_ok = true;
        for (int c = 0; c < NCARD; ++c) {
            if ((ffparts[c][0] % 128) != 0 || (ffparts[c][1] % 128) != 0 || ffparts[c][1] <= ffparts[c][0]) {
                ff_128_ok = false;
                break;
            }
        }
        if (!ff_128_ok) {
            for (int c = 0; c < NCARD; ++c) {
                ffparts[c][0] = ff_lo(NCARD, c);
                ffparts[c][1] = ff_hi(NCARD, c);
            }
            for (int c = 0; c < NCARD; ++c) {
                if ((ffparts[c][0] % 128) != 0 || (ffparts[c][1] % 128) != 0 || ffparts[c][1] <= ffparts[c][0]) {
                    throw std::runtime_error("slenderengine: EXL3 TP sharding requires 128-aligned FF slices (H_128); "
                                             "set SLENDER_SPLIT_EXL3_EP=1 for expert-parallel mode");
                }
            }
        }
    }
    for (int c = 0; c < NCARD; ++c) {
        const std::string slice = "card " + std::to_string(c) + "'s FF slice [" + std::to_string(ffparts[c][0]) + ", " +
                                  std::to_string(ffparts[c][1]) + ")";
        if (ffparts[c][0] % 32 || ffparts[c][1] % 32) throw std::runtime_error("slenderengine: " + slice + " is not whole 32-value blocks");
        if (ffparts[c][1] - ffparts[c][0] > FF_CARD_MAX)
            throw std::runtime_error("slenderengine: " + slice + " is wider than FF_CARD_MAX (" + std::to_string(FF_CARD_MAX) + ")");
        if (ffparts[c][0] != (c ? ffparts[c - 1][1] : 0)) throw std::runtime_error("slenderengine: " + slice + " does not start where the last ended");
    }
    if (ffparts[NCARD - 1][1] != FF) throw std::runtime_error("slenderengine: the cards' FF slices do not cover the FF width");
    {   // every value head on exactly one card, beside its key head (value head v belongs to key head v % NKH)
        std::vector<int> seen(NVH, 0);
        for (int c = 0; c < NCARD; ++c)
            for (const int v : vparts[(size_t) c]) {
                if (v < 0 || v >= NVH) throw std::runtime_error("slenderengine: card " + std::to_string(c) + " lists value head " + std::to_string(v));
                ++seen[(size_t) v];
                const int k = v % NKH;
                if (k < kparts[c][0] || k >= kparts[c][0] + kparts[c][1])
                    throw std::runtime_error("slenderengine: card " + std::to_string(c) + " has value head " + std::to_string(v) + " without its key head " +
                                             std::to_string(k));
            }
        for (int v = 0; v < NVH; ++v)
            if (seen[(size_t) v] != 1)
                throw std::runtime_error("slenderengine: value head " + std::to_string(v) + " is on " + std::to_string(seen[(size_t) v]) + " cards");
    }
    for (int c = 0; c < NCARD; ++c) {
        CardW& cw = cards[c];
        cw.dev = c;
        cw.k0 = kparts[c][0];
        cw.nk = kparts[c][1];
        cw.vheads = vparts[c];
        cw.q0 = c * (NQH / NCARD);
        cw.nq = NQH / NCARD;
        cw.kv0 = cw.q0 / (NQH / NKVH);
        cw.nkv = (cw.q0 + cw.nq - 1) / (NQH / NKVH) - cw.kv0 + 1;
        cw.ff0 = ffparts[c][0];
        cw.ff1 = ffparts[c][1];
        cw.v0 = vrange[c][0];
        cw.v1 = vrange[c][1];
    }
#if FNX_27B
    for (int c = 0; c < NCARD; ++c) cards[c].fd0 = ffd_lo(NCARD, c), cards[c].fd1 = ffd_lo(NCARD, c + 1);
    if (cards[NCARD - 1].fd1 != FFD) throw std::runtime_error("27b: the cards' dense FF slices do not cover its width");
    {   // the image-pad token, whose runs in a prompt are a picture's cells (tools/sfnx.cpp, GENI)
        const std::vector<std::string>& toks = g.tokens();
        const auto it = std::find(toks.begin(), toks.end(), "<|image_pad|>");
        if (it == toks.end()) throw std::runtime_error("27b: the tokenizer has no <|image_pad|> token");
        ple_image = it - toks.begin();
        // the ids the engine process stops and starts turns on (tools/sfnx.cpp's EOS and 248045, front/engine_limits.py's
        // EOS_IDS), which are Flash-Next's tokenizer's: a GGUF tokenized otherwise would run past its turns' ends
        for (const auto& [id, want] : {std::pair{248044, "<|endoftext|>"}, std::pair{248045, "<|im_start|>"}, std::pair{248046, "<|im_end|>"}})
            if ((size_t) id >= toks.size() || toks[(size_t) id] != want)
                throw std::runtime_error("27b: token " + std::to_string(id) + " is '" + ((size_t) id < toks.size() ? toks[(size_t) id] : "") +
                                         "', the engine stops on it as " + want);
    }
    if (how != Load::PLAIN) throw std::runtime_error("27b: plain loads only (the lab's holder does not hold the 27B)");
#endif
    if (how == Load::ATTACH) {   // a lab worker: the holder's weights are mapped already; take its tables, place the experts
        if (!image) throw std::runtime_error("slenderengine: attaching needs the holder's image");
        if (!store) throw std::runtime_error("slenderengine: attaching needs the store the holder's memory is mapped in");
        restore(*image, *store);
        place_experts();
        return;
    }
    if (how == Load::HOLD && !store) throw std::runtime_error("slenderengine: holding needs a store");
#if !FNX_27B
    if (how == Load::PLAIN && !use_exl3_pack) choose_residency();   // the holder leaves that to its workers; EXL3 keeps all routed experts in VRAM
#endif
    const auto t0 = std::chrono::steady_clock::now();
    // Early PLX P2P initialization so replicated model weights broadcast GPU0 -> peers over PLX P2P
    // instead of 4x redundant CPU conversion + CPU->GPU uplink traffic.
    bool p2p_bcast = false;
    bool is_2x2_pix = false;
    int pix_peer[4] = {-1, -1, -1, -1};
    int pxb_peer[4] = {-1, -1, -1, -1};
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP && !FNX_27B
    if (how == Load::PLAIN && NCARD >= 2 && env_int("FNX_P2P_LOAD", 1) != 0) {
        std::vector<int> devs;
        for (int c = 0; c < NCARD; ++c) devs.push_back(cards[c].dev);
        std::string peer_why;
        if (slender::kernels::slender_cuda_peer_enable_and_probe(devs, peer_why)) {
            p2p_bcast = true;
            if (NCARD == 4) {
                is_2x2_pix = slender::kernels::slender_cuda_peer_detect_2x2_pix(devs, pix_peer, pxb_peer);
            }
        }
    }
#endif
    RepStage rep_stage;
    Stager st(g, stage_groups(g, use_exl3_pack), NCARD);
    std::vector<std::thread> th;
    std::vector<std::string> errs(NCARD);
    for (int c = 0; c < NCARD; ++c)
        th.emplace_back([&, c] {
            try {
                load_card(st, cards[c], resident, arena ? &score : nullptr, how == Load::HOLD ? store : nullptr,
                          how == Load::HOLD || !resident.empty(), c,
                          (p2p_bcast && c == 0) ? &rep_stage : nullptr,
                          (p2p_bcast && c > 0), use_exl3_pack);
            } catch (const std::exception& e) {
                errs[c] = e.what();
                st.abort("card " + std::to_string(c) + " failed");   // the other cards wait on groups no one gives back
            }
        });
    for (auto& t : th) t.join();
    for (int c = 0; c < NCARD; ++c)
        if (!errs[c].empty()) throw std::runtime_error("card " + std::to_string(c) + ": " + errs[c]);
    if (p2p_bcast) {
        rep_stage.broadcast(cards, is_2x2_pix, pix_peer, pxb_peer);
    }
    if (use_exl3_pack) {
        exl3_pack = Exl3SplitPack::load(pack_dir, cards, exl3_ep_mode);
        for (int c = 0; c < NCARD; ++c) cards[c].bytes += exl3_pack->card_bytes(c);
    }
#if !FNX_27B
    if (ple_lock_thr.joinable()) {
        ple_lock_thr.join();
        if (ple_lock_err) std::rethrow_exception(ple_lock_err);
        std::fprintf(stderr, "slenderengine: %s and %s (%.1f GB) locked in RAM in %.1f s (overlapped with weight load)\n",
                     tok_embd->name.c_str(), ple_table->name.c_str(), (tok_embd->nbytes + ple_table->nbytes) / 1e9, ple_lock_s);
    }
#endif
    // the disk rate only when the disk gave nearly all of it (tools/lab.sh estimates its next cold loads from it)
    const double disk = st.disk_bytes() / 1e9, cache = st.cache_bytes() / 1e9;
    char rate[64] = "";
    if (cache < 0.05 * (disk + cache)) std::snprintf(rate, sizeof rate, " at %.2f GB/s", disk / st.read_seconds());
    std::fprintf(stderr, "slenderengine: weights read in %.1f s of reading (%.1f GB from the disk%s, %.1f GB from the page cache), placed in %.1f s\n",
                 st.read_seconds(), disk, rate, cache, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

void Model::choose_residency() {
    resident.clear();
    score.clear();
    // prod's settings are the defaults: the arena, the coldest 3 GiB of experts in RAM, ranked by
    // data/expert-routes.bin (expert use tallied over an agentic code-review panel).
    // FNX_ARENA=0 and FNX_EXPERT_RAM_GIB=off together: every expert in VRAM, no expert cache
    const char* ram_s = env_raw("FNX_EXPERT_RAM_GIB");
    const char* arena_s = env_raw("FNX_ARENA");
    if (arena_s && std::strcmp(arena_s, "0") && std::strcmp(arena_s, "1"))
        throw std::runtime_error(std::string("slenderengine: FNX_ARENA: 0 or 1, not '") + arena_s + "'");
#if FNX_QWEN4
    // Qwen4-35B-A3B fits all experts in VRAM on TP2/TP4: default to all-resident (no Flash-Next 48x512 route profile needed)
    // unless FNX_ARENA=1 or FNX_EXPERT_RAM_GIB=<GiB> is explicitly requested.
    arena = arena_s && !std::strcmp(arena_s, "1");
    const bool cache = ram_s && std::strcmp(ram_s, "off") != 0;
#else
    arena = !arena_s || !std::strcmp(arena_s, "1");
    const bool cache = !(ram_s && !std::strcmp(ram_s, "off"));
#endif
    double ram_gib = 3.0;
    if (ram_s && cache) {
        char* end = nullptr;
        ram_gib = std::strtod(ram_s, &end);
        if (end == ram_s || *end || ram_gib < 0)
            throw std::runtime_error(std::string("slenderengine: FNX_EXPERT_RAM_GIB: GiB (0 or more) or off, not '") + ram_s + "'");
    }
    if (arena && !cache) throw std::runtime_error("slenderengine: FNX_EXPERT_RAM_GIB=off needs FNX_ARENA=0 (the arena lends the cache's slots)");
    if (cache) {
        const double want = ram_gib * (double) (1ull << 30);
        const char* prof_s = env_raw("FNX_EXPERT_PROFILE");
        const std::string prof_d = std::string(FNX_DIR) + "/data/expert-routes.bin";
        const char* prof = prof_s ? prof_s : prof_d.c_str();
        std::vector<unsigned> cnt((size_t) 2 * NL * NEXP);
        {
            std::FILE* f = std::fopen(prof, "rb");
            if (!f || std::fread(cnt.data(), sizeof(unsigned), cnt.size(), f) != cnt.size() || std::fgetc(f) != EOF)
                throw std::runtime_error(std::string("slenderengine: FNX_EXPERT_PROFILE ") + prof + ": not " + std::to_string(cnt.size()) + " tallies");
            std::fclose(f);
        }
        // decode and prompt picks weighted equally (each kind's share of its total), per byte; the coldest go to RAM
        double td = 0, tp = 0;
        for (int i = 0; i < NL * NEXP; ++i) { td += cnt[(size_t) i]; tp += cnt[(size_t) (NL * NEXP + i)]; }
        std::vector<double> bytes(NL);
        score.assign((size_t) NL * NEXP, 0.0);
        for (int l = 0; l < NL; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            const size_t gu_bytes = g.find(b + "ffn_gate_exps.weight")
                ? (g.t(b + "ffn_gate_exps.weight").nbytes + g.t(b + "ffn_up_exps.weight").nbytes)
                : g.t(b + "ffn_gate_up_exps.weight").nbytes;
            bytes[(size_t) l] = (double) (gu_bytes + g.t(b + "ffn_down_exps.weight").nbytes) / NEXP;
            for (int e = 0; e < NEXP; ++e) {
                const size_t i = (size_t) l * NEXP + e;
                score[i] = (cnt[i] / std::max(1.0, td) + cnt[(size_t) NL * NEXP + i] / std::max(1.0, tp)) / bytes[(size_t) l];
            }
        }
        std::vector<int> order((size_t) NL * NEXP);
        for (int i = 0; i < NL * NEXP; ++i) order[(size_t) i] = i;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[(size_t) a] < score[(size_t) b]; });
        resident.assign(NL, std::vector<char>(NEXP, 1));
        double moved = 0;
        int n = 0, extra = 0;
        for (int i : order) {
            if (moved >= want && extra++ >= ram_extra) break;
            resident[(size_t) (i / NEXP)][(size_t) (i % NEXP)] = 0;
            moved += bytes[(size_t) (i / NEXP)];
            ++n;
        }
        std::fprintf(stderr, "slenderengine: %d of %d routed experts (%.1f GiB) in RAM, ranked by %s%s\n", n, NL * NEXP, moved / (1ull << 30), prof,
                     ram_extra ? (" (" + std::to_string(ram_extra) + " of them because VRAM was short)").c_str() : "");
    }
}

namespace {
template <typename F>
void each_card(std::vector<CardW>& cards, F f) {
    std::vector<std::thread> th;
    std::vector<std::string> errs(NCARD);
    for (int c = 0; c < NCARD; ++c)
        th.emplace_back([&, c] {
            try {
                ck(cudaSetDevice(cards[c].dev), "cudaSetDevice");
                f(cards[c]);
            } catch (const std::exception& e) { errs[c] = e.what(); }
        });
    for (auto& t : th) t.join();
    for (int c = 0; c < NCARD; ++c)
        if (!errs[c].empty()) throw std::runtime_error("card " + std::to_string(c) + ": " + errs[c]);
}
}  // namespace

void Model::place_experts() {
    choose_residency();
    each_card(cards, [&](CardW& c) {
        if (c.ec_host_gu.size() != (size_t) NL * NEXP) throw std::runtime_error("slenderengine: placing experts needs their host copies");
        const size_t before = c.bytes;
        Up up{c, nullptr, &c.expert_mem};
        if (resident.empty()) {   // every expert in VRAM: each layer's host copy is one block
            for (int l = 0; l < NL; ++l) {
                LayerW& L = c.L[(size_t) l];
                L.gu_e.p = up.put<uint8_t>(c.ec_host_gu[(size_t) l * NEXP], (size_t) NEXP * L.gu_e_stride);
                L.down_e.p = up.put<uint8_t>(c.ec_host_dn[(size_t) l * NEXP], (size_t) NEXP * L.down_e_stride);
            }
        } else {
            const std::vector<const char*> hgu = c.ec_host_gu, hdn = c.ec_host_dn;
            up.expert_cache(resident, hgu, hdn, arena ? &score : nullptr);
        }
        c.expert_bytes = c.bytes - before;
    });
}

void Model::free_experts() {
    each_card(cards, [&](CardW& c) {
        for (void* p : c.expert_mem) ck(cudaFree(p), "free experts");
        c.expert_mem.clear();
        c.bytes -= c.expert_bytes;
        c.expert_bytes = 0;
        c.ec = ExpertCache{};
        c.ec_owner0.clear();
        c.ec_slot0.clear();
        for (LayerW& L : c.L) {
            L.gu_e.p = L.down_e.p = nullptr;
            L.gu_e.ep = L.down_e.ep = nullptr;
        }
    });
}

// ---------------------------------------------------------------- the holder's tables for a worker
// Per card what load_card stored (the geometry the constructor sets again): its pointers, the layers, the experts'
// host copies. card_fields lists them once for both directions; a field added to CardW without it fails the size check.
namespace {
static_assert(std::is_trivially_copyable<LayerW>::value && std::is_trivially_copyable<DW>::value, "layers copied as bytes");
struct Img {
    std::string s;
    size_t at = 0;
    template <typename T> void put(const T& v) { s.append((const char*) &v, sizeof v); }
    template <typename T> void get(T& v) {
        if (at + sizeof v > s.size()) throw std::runtime_error("slenderengine: the holder's image is short");
        std::memcpy((void*) &v, s.data() + at, sizeof v);
        at += sizeof v;
    }
    template <typename T> void put_vec(const std::vector<T>& v) {
        put((uint64_t) v.size());
        s.append((const char*) v.data(), v.size() * sizeof(T));
    }
    template <typename T> void get_vec(std::vector<T>& v) {
        uint64_t n = 0;
        get(n);
        if (at + n * sizeof(T) > s.size()) throw std::runtime_error("slenderengine: the holder's image is short");
        v.resize(n);
        std::memcpy((void*) v.data(), s.data() + at, n * sizeof(T));
        at += n * sizeof(T);
    }
};
template <typename F>
void card_fields(CardW& c, F f) {
    f(c.vmap), f(c.head_norm), f(c.head_down), f(c.head_up), f(c.out), f(c.head_screen), f(c.head_screen_bytes),
        f(c.head_wht), f(c.head_wht_bytes),
        f(c.ple_key), f(c.ple_value), f(c.ple_norm_key), f(c.ple_norm_query), f(c.ple_norm_conv), f(c.ple_conv),
        f(c.bytes), f(c.host_bytes);
}
#if !FNX_27B   // the 27B has no holder (plain loads only)
static_assert(sizeof(CardW) == (FNX_QWEN4 ? 896 : 928), "CardW changed: put what load_card stores in card_fields, then update this size");
#endif
// every address load_card stores, in a card and in a layer: a worker moves them to where it mapped the holder's memory
template <typename F>
void card_ptrs(CardW& c, F f) {
    auto q8 = [&](Q8S& s) { f(s.q), f(s.d); };
    auto dw = [&](DW& d) { f(d.p), q8(d.s), f(d.ep); };
    f(c.vmap), f(c.head_norm), q8(c.head_down), q8(c.head_up), dw(c.out), dw(c.ple_key), dw(c.ple_value), f(c.ple_norm_key),
        f(c.ple_norm_query), f(c.ple_norm_conv), f(c.ple_conv);
    for (LayerW& w : c.L) {
        for (int h = 0; h < 2; ++h) f(w.hc_norm[h]), q8(w.hc_down[h]), q8(w.hc_up[h]), f(w.hc_inj[h]);
        f(w.router), f(w.router_bf16), dw(w.qkv), dw(w.z), dw(w.ssm_out), dw(w.qkvz), f(w.ab), f(w.conv), f(w.alpha), f(w.beta), f(w.ssm_a),
            f(w.dt_bias), f(w.ssm_norm);
        dw(w.wq), dw(w.wk), dw(w.wv), dw(w.wo), f(w.q_norm), f(w.k_norm), f(w.idx_wq), f(w.idx_wk), dw(w.idx_qk), f(w.idx_qn),
            f(w.idx_kn);
        dw(w.gu_e), dw(w.down_e), dw(w.sh_gu), dw(w.sh_down);
    }
    for (const char*& p : c.ec_host_gu) f(p);
    for (const char*& p : c.ec_host_dn) f(p);
}
#if !FNX_27B
static_assert(sizeof(LayerW) == 968, "LayerW changed: put its new addresses in card_ptrs, then update this size");
#endif
}  // namespace

std::string Model::image() const {
    Img m;
    m.put((uint32_t) 0x31474d49);   // "IMG1"
    for (const CardW& cc : cards) {
        CardW& c = const_cast<CardW&>(cc);
        card_fields(c, [&](auto& v) { m.put(v); });
        m.put_vec(c.L);
        m.put_vec(c.ec_host_gu);
        m.put_vec(c.ec_host_dn);
    }
    return m.s;
}

void Model::restore(const std::string& image, const Store& store) {
    Img m{image};
    uint32_t magic = 0;
    m.get(magic);
    if (magic != 0x31474d49) throw std::runtime_error("slenderengine: not a holder's image");
    for (CardW& c : cards) {
        card_fields(c, [&](auto& v) { m.get(v); });
        m.get_vec(c.L);
        m.get_vec(c.ec_host_gu);
        m.get_vec(c.ec_host_dn);
        if (c.L.size() != (size_t) NL) throw std::runtime_error("slenderengine: the holder's image has another layer count");
        card_ptrs(c, [&](auto& p) { store.move_ptr(p); });
    }
    if (m.at != image.size()) throw std::runtime_error("slenderengine: the holder's image is longer than its cards");
}

}  // namespace fnx
