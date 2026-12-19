// src/program/coproc_hip_main.cpp - Standalone AMD ROCm/HIP cold-expert co-processor worker
// (`slenderengine-coproc-hip`).
//
// Connects to a primary `slenderengine` process (e.g. NVIDIA RTX 5060 Ti CUDA) over a lock-free
// POSIX shared-memory doorbell ring, loads the top M cold experts NOT resident on the primary
// straight into AMD GDDR6 VRAM, and executes native RDNA wave32 `moe_decode_kq_hip` kernels
// (`native_expert_grouped`) overlapped concurrently with the primary GPU and DDR4 CPU pool.
#include "slender/artifact/gguf_reader.hpp"
#include "slender/artifact/gguf_split.hpp"
#include "slender/core/coproc_shm.hpp"
#include "slender/core/expert_cache.hpp"
#include "slender/core/expert_source.hpp"
#include "slender/core/geometry.hpp"
#include "slender/kernels/cpu/expert_layout.hpp"
#include "slender/kernels/cpu/hadamard.hpp"
#include "slender/kernels/elementwise.hpp"
#include "slender/kernels/hip_moe_decode.hpp"
#include "slender/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

std::atomic<bool> g_stop_signal{false};

void handle_signal(int) {
    g_stop_signal.store(true, std::memory_order_relaxed);
}

struct CoprocOpts {
    std::string shm_name;
    std::string model_path;
    std::string pack_path;
    int device = 0;
    int vram_reserve_mib = 384;
    int64_t max_slots = 0;
    int timeout_s = 180;
    bool quiet = false;
};

struct CoprocMeta {
    unsigned long long ptr[slender::core::kCoprocMaxJobs];
    int32_t start[slender::core::kCoprocMaxJobs + 1];
    int32_t dst[slender::core::kCoprocMaxJobs];
    int32_t tok[slender::core::kCoprocMaxJobs];
    int32_t count[4];
};

struct alignas(64) CoprocInputBuf {
    CoprocMeta meta;
    alignas(64) float x[slender::core::kCoprocMaxT * slender::core::kCoprocMaxH];
};

bool ck_gpu(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

void print_usage(const char* argv0) {
    std::fprintf(stderr,
                 "Usage: %s --shm <name> [--model <gguf>] [--pack <dir>] [options]\n"
                 "Options:\n"
                 "  --shm <name>              POSIX shared memory name (or SLENDER_COPROC_SHM)\n"
                 "  --model, -m <gguf>        GGUF model file (defaults to path sent by primary)\n"
                 "  --pack <dir>              Native pack directory (defaults to path sent by primary)\n"
                 "  --device <N>              HIP device index (default 0)\n"
                 "  --vram-reserve-mib <N>    VRAM headroom to leave free in MiB (default 384)\n"
                 "  --max-slots <N>           Cap cold expert slots loaded (0 = fill available VRAM)\n"
                 "  --timeout-s <N>           Seconds to wait for primary handshake (default 180)\n"
                 "  --quiet                   Reduce startup logging\n",
                 argv0);
}

#if !defined(_WIN32)
bool attach_or_create_shm(const std::string& norm_name, slender::core::CoprocShm*& out_shm, int& out_fd,
                          bool& out_created, int timeout_ms, std::string& err) {
    out_shm = nullptr;
    out_fd = -1;
    out_created = false;

    int fd = ::shm_open(norm_name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd >= 0) {
        out_created = true;
        if (::ftruncate(fd, (off_t) sizeof(slender::core::CoprocShm)) != 0) {
            err = "ftruncate(" + norm_name + ") failed: " + std::strerror(errno);
            ::close(fd);
            ::shm_unlink(norm_name.c_str());
            return false;
        }
    } else if (errno == EEXIST) {
        fd = ::shm_open(norm_name.c_str(), O_RDWR, 0600);
        if (fd < 0) {
            err = "shm_open(" + norm_name + ") failed: " + std::strerror(errno);
            return false;
        }
        const auto t0 = Clock::now();
        struct stat st{};
        while (::fstat(fd, &st) == 0 && (size_t) st.st_size < sizeof(slender::core::CoprocShm)) {
            if (std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count() >
                std::min(timeout_ms, 5000)) {
                err = "existing shared memory " + norm_name + " has wrong size (" +
                      std::to_string((long long) st.st_size) + " bytes)";
                ::close(fd);
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    } else {
        err = "shm_open(" + norm_name + ") failed: " + std::strerror(errno);
        return false;
    }

    void* p = ::mmap(nullptr, sizeof(slender::core::CoprocShm), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) {
        err = "mmap(" + norm_name + ") failed: " + std::strerror(errno);
        ::close(fd);
        if (out_created) ::shm_unlink(norm_name.c_str());
        return false;
    }

    auto* shm = static_cast<slender::core::CoprocShm*>(p);
    if (out_created) {
        std::memset(p, 0, sizeof(slender::core::CoprocShm));
        for (int32_t i = 0; i < slender::core::kCoprocMaxTable; ++i) shm->slot_of[i] = slender::core::kNotResident;
        shm->magic = slender::core::kCoprocMagic;
        shm->version = slender::core::kCoprocVersion;
        shm->init_done.store(1u, std::memory_order_release);
    } else {
        const auto t0 = Clock::now();
        while (shm->init_done.load(std::memory_order_acquire) == 0u) {
            if (std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count() >
                std::min(timeout_ms, 5000)) {
                err = "timed out waiting for shared memory header init on " + norm_name;
                ::munmap(p, sizeof(slender::core::CoprocShm));
                ::close(fd);
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (shm->magic != slender::core::kCoprocMagic || shm->version != slender::core::kCoprocVersion) {
            err = "shared memory " + norm_name + " magic/version mismatch";
            ::munmap(p, sizeof(slender::core::CoprocShm));
            ::close(fd);
            return false;
        }
    }

    out_shm = shm;
    out_fd = fd;
    return true;
}
#endif

}  // namespace

int main(int argc, char** argv) {
#if defined(_WIN32)
    (void) argc;
    (void) argv;
    std::fprintf(stderr, "slenderengine-coproc-hip: POSIX shared-memory co-processor requires Linux/POSIX.\n");
    return 1;
#else
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    CoprocOpts o;
    if (const char* env = std::getenv("SLENDER_COPROC_SHM"); env != nullptr && env[0] != '\0') {
        o.shm_name = env;
    }
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "slenderengine-coproc-hip: missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (a == "--shm") {
            o.shm_name = next("--shm");
        } else if (a == "--model" || a == "-m" || a == "--native") {
            o.model_path = next(a.c_str());
        } else if (a == "--pack") {
            o.pack_path = next("--pack");
        } else if (a == "--device") {
            o.device = std::atoi(next("--device"));
        } else if (a == "--vram-reserve-mib") {
            o.vram_reserve_mib = std::atoi(next("--vram-reserve-mib"));
        } else if (a == "--max-slots") {
            o.max_slots = std::atoll(next("--max-slots"));
        } else if (a == "--timeout-s") {
            o.timeout_s = std::atoi(next("--timeout-s"));
        } else if (a == "--quiet") {
            o.quiet = true;
        } else {
            std::fprintf(stderr, "slenderengine-coproc-hip: unknown argument '%s'\n", a.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (o.shm_name.empty()) {
        std::fprintf(stderr, "slenderengine-coproc-hip: --shm <name> (or SLENDER_COPROC_SHM) is required\n");
        return 2;
    }

    // 1. Probe and initialize HIP device early so driver errors surface immediately.
    int dev_count = 0;
    std::string err;
    if (!ck_gpu(cudaGetDeviceCount(&dev_count), "hipGetDeviceCount", err) || dev_count <= 0) {
        std::fprintf(stderr, "slenderengine-coproc-hip: no HIP device available (%s)\n", err.c_str());
        return 1;
    }
    if (o.device < 0 || o.device >= dev_count) {
        std::fprintf(stderr, "slenderengine-coproc-hip: device %d out of range (%d HIP device%s)\n", o.device,
                     dev_count, dev_count == 1 ? "" : "s");
        return 1;
    }
    if (!ck_gpu(cudaSetDevice(o.device), "hipSetDevice", err)) {
        std::fprintf(stderr, "slenderengine-coproc-hip: %s\n", err.c_str());
        return 1;
    }
    cudaDeviceProp prop{};
    (void) cudaGetDeviceProperties(&prop, o.device);
    size_t free0 = 0, total0 = 0;
    (void) cudaMemGetInfo(&free0, &total0);
    std::string dev_label = prop.name[0] != '\0' ? std::string(prop.name) : std::string("AMD HIP GPU");
    if (prop.gcnArchName[0] != '\0') {
        dev_label += " (";
        dev_label += prop.gcnArchName;
        dev_label += ")";
    }
    if (!o.quiet) {
        std::fprintf(stderr,
                     "slenderengine-coproc-hip: device %d = %s, VRAM %.2f / %.2f GiB free, native RDNA MoE kernels %s\n",
                     o.device, dev_label.c_str(), (double) free0 / 1073741824.0, (double) total0 / 1073741824.0,
#if defined(SLENDER_USE_HIP)
                     slender::kernels::hip_native_moe_enabled() ? "ON" : "OFF"
#else
                     "N/A"
#endif
        );
    }

    // 2. Attach to or create POSIX shared memory and wait for primary handshake.
    const std::string norm_shm = slender::core::coproc_normalize_shm_name(o.shm_name);
    slender::core::CoprocShm* shm = nullptr;
    int shm_fd = -1;
    bool shm_created = false;
    if (!attach_or_create_shm(norm_shm, shm, shm_fd, shm_created, o.timeout_s * 1000, err)) {
        std::fprintf(stderr, "slenderengine-coproc-hip: %s\n", err.c_str());
        return 1;
    }

    auto fail_and_exit = [&](const std::string& msg) -> int {
        std::fprintf(stderr, "slenderengine-coproc-hip: error: %s\n", msg.c_str());
        std::snprintf(shm->coproc_err, sizeof(shm->coproc_err), "%s", msg.c_str());
        shm->coproc_ready.store(2u, std::memory_order_release);
        shm->coproc_exited.store(1u, std::memory_order_release);
        ::munmap(shm, sizeof(slender::core::CoprocShm));
        ::close(shm_fd);
        return 1;
    };

    if (!o.quiet) {
        std::fprintf(stderr, "slenderengine-coproc-hip: attached to shm %s; waiting for primary engine...\n",
                     norm_shm.c_str());
        std::fflush(stderr);
    }

    const auto wait_t0 = Clock::now();
    while (shm->primary_ready.load(std::memory_order_acquire) == 0u) {
        if (g_stop_signal.load(std::memory_order_relaxed) || shm->shutdown.load(std::memory_order_acquire) != 0u) {
            shm->coproc_exited.store(1u, std::memory_order_release);
            ::munmap(shm, sizeof(slender::core::CoprocShm));
            ::close(shm_fd);
            if (shm_created) ::shm_unlink(norm_shm.c_str());
            return 0;
        }
        if (std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - wait_t0).count() > o.timeout_s) {
            return fail_and_exit("timed out waiting for primary engine on shm " + norm_shm);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }

    const int64_t n_layers = shm->n_layers;
    const int64_t n_expert = shm->n_expert;
    const int64_t n_embd = shm->n_embd;
    const int64_t n_ff = shm->n_ff;
    const int64_t n_ranked = shm->n_ranked;
    const int64_t total_experts = n_layers * n_expert;

    if (n_layers <= 0 || n_expert <= 0 || total_experts > slender::core::kCoprocMaxTable || n_embd <= 0 ||
        n_embd > slender::core::kCoprocMaxH) {
        return fail_and_exit("invalid model geometry from primary");
    }

    const std::string model_path = !o.model_path.empty() ? o.model_path : std::string(shm->model_path);
    const std::string pack_path = !o.pack_path.empty() ? o.pack_path : std::string(shm->pack_path);
    if (pack_path.empty()) {
        return fail_and_exit("missing --pack directory (and primary did not publish one)");
    }

    // 3. Load expert layout & open FileExpertSource (reuses exact native layout + GGUF reader).
    if (!slender::kernels::cpu::expert_layout_load(pack_path, n_layers, n_expert, err, n_embd, n_ff)) {
        return fail_and_exit("expert_layout_load(" + pack_path + "): " + err);
    }
    const auto& lay = slender::kernels::cpu::expert_layout();
    if (!lay.native) {
        return fail_and_exit("only native GGUF/pack expert layouts are supported by coproc");
    }
    for (int64_t l = 0; l < n_layers; ++l) {
        const auto& f = lay.fmt[(size_t) l];
        if (!slender::kernels::native_expert_supported(f.gu_type, f.eff_up_type(), f.d_type, f.n_embd, f.n_ff)) {
            return fail_and_exit("layer " + std::to_string(l) + " expert types are not supported on HIP");
        }
    }

    slender::core::FileExpertSource src;
    if (!model_path.empty()) src.set_gguf(model_path);
    if (!src.open(pack_path, n_layers, n_expert, err)) {
        return fail_and_exit("FileExpertSource::open: " + err);
    }

    // 4. Allocate HIP runtime buffers FIRST so cudaMemGetInfo reports exact VRAM available for experts.
    int64_t max_ff = n_ff;
    for (const auto& f : lay.fmt) max_ff = std::max<int64_t>(max_ff, f.n_ff);
    const size_t scratch_bytes =
        slender::kernels::native_expert_scratch_bytes(slender::core::kCoprocMaxJobs, max_ff);

    cudaStream_t stream = nullptr;
    CoprocInputBuf* h_in = nullptr;
    float* h_out = nullptr;
    CoprocInputBuf* d_in = nullptr;
    float* d_out = nullptr;
    uint8_t* d_q8 = nullptr;
    void* d_scratch = nullptr;
    const float* d_sx = nullptr;
    const float* d_sh = nullptr;

    auto free_runtime = [&]() {
        if (stream) {
            (void) cudaStreamSynchronize(stream);
            (void) cudaStreamDestroy(stream);
            stream = nullptr;
        }
        if (d_in) (void) cudaFree(d_in);
        if (d_out) (void) cudaFree(d_out);
        if (d_q8) (void) cudaFree(d_q8);
        if (d_scratch) (void) cudaFree(d_scratch);
        if (h_in) (void) cudaFreeHost(h_in);
        if (h_out) (void) cudaFreeHost(h_out);
        d_in = nullptr;
        d_out = nullptr;
        d_q8 = nullptr;
        d_scratch = nullptr;
        h_in = nullptr;
        h_out = nullptr;
    };

    // Transfer mode (SLENDER_COPROC_ZERO_COPY):
    //   0 = single-shot packed H2D (meta+x in 1 DMA) + VRAM compute + coalesced D2H out (default)
    //   1 = full zero-copy mapped host (inputs + output)
    //   2 = hybrid zero-copy inputs (mapped meta+x, VRAM d_out + coalesced D2H)
    const int zc_mode = [] {
        const char* v = std::getenv("SLENDER_COPROC_ZERO_COPY");
        return v != nullptr && v[0] != '\0' ? std::atoi(v) : 0;
    }();
    const bool want_zc = zc_mode != 0;
    const bool profile_stages = [] {
        const char* v = std::getenv("SLENDER_COPROC_PROFILE");
        return v != nullptr && v[0] == '1';
    }();
    const unsigned int host_flags = want_zc ? (cudaHostAllocMapped | cudaHostAllocPortable) : cudaHostAllocDefault;
    const bool alloc_ok =
        ck_gpu(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream", err) &&
        ck_gpu(cudaHostAlloc((void**) &h_in, sizeof(CoprocInputBuf), host_flags), "h_in", err) &&
        ck_gpu(cudaHostAlloc((void**) &h_out, (size_t) slender::core::kCoprocMaxJobs * (size_t) n_embd * sizeof(float),
                             host_flags),
               "h_out", err) &&
        ck_gpu(cudaMalloc((void**) &d_in, sizeof(CoprocInputBuf)), "d_in", err) &&
        ck_gpu(cudaMalloc((void**) &d_out, (size_t) slender::core::kCoprocMaxJobs * (size_t) n_embd * sizeof(float)),
               "d_out", err) &&
        ck_gpu(cudaMalloc((void**) &d_q8, (size_t) slender::core::kCoprocMaxT * (size_t) (n_embd / 32) * 36u), "d_q8",
               err) &&
        ck_gpu(cudaMalloc(&d_scratch, scratch_bytes), "d_scratch", err);
    if (!alloc_ok) {
        free_runtime();
        return fail_and_exit("GPU runtime buffer allocation failed: " + err);
    }

    CoprocInputBuf* zc_in_buf = nullptr;
    float* zc_out = nullptr;
    bool zero_copy = false;
    if (want_zc &&
        cudaHostGetDevicePointer((void**) &zc_in_buf, h_in, 0) == cudaSuccess &&
        cudaHostGetDevicePointer((void**) &zc_out, h_out, 0) == cudaSuccess) {
        zero_copy = true;
    } else {
        (void) cudaGetLastError();
    }

    if (slender::kernels::cpu::hadamard_spec().any()) {
        d_sx = slender::kernels::hadamard_device_signs(slender::kernels::cpu::hadamard_signs((int) n_embd), (int) n_embd);
        d_sh = slender::kernels::hadamard_device_signs(slender::kernels::cpu::hadamard_signs((int) max_ff), (int) max_ff);
    }

    // 5. Select top M cold experts strictly disjoint from primary (`primary_has[l*E+e] == 0`).
    size_t free_b = 0, total_b = 0;
    if (!ck_gpu(cudaMemGetInfo(&free_b, &total_b), "hipMemGetInfo", err)) {
        free_runtime();
        return fail_and_exit(err);
    }
    const uint64_t reserve = (uint64_t) std::max(o.vram_reserve_mib, 128) << 20;
    const uint64_t budget = free_b > reserve ? free_b - reserve : 0;

    std::vector<std::pair<int32_t, int32_t>> pick;
    std::vector<int64_t> sizes;
    std::vector<uint8_t> picked((size_t) total_experts, 0);
    uint64_t used = 0;

    for (int64_t i = 0; i < n_ranked; ++i) {
        const int32_t l = shm->ranked_layer[i];
        const int32_t e = shm->ranked_expert[i];
        if (l < 0 || l >= n_layers || e < 0 || e >= n_expert) continue;
        const size_t idx = (size_t) l * (size_t) n_expert + (size_t) e;
        if (shm->primary_has[idx] != 0u || picked[idx] != 0u) continue;
        if (lay.is_cold(l, e)) continue;
        const uint64_t b = lay.blob_bytes(l, e);
        const uint64_t b256 = (b + 255ull) & ~255ull;
        if (used + b256 > budget) break;
        if (o.max_slots > 0 && (int64_t) pick.size() >= o.max_slots) break;
        picked[idx] = 1u;
        used += b256;
        pick.emplace_back(l, e);
        sizes.push_back((int64_t) b);
    }

    if (pick.empty()) {
        free_runtime();
        return fail_and_exit("no free VRAM or no cold experts left for co-processor");
    }

    // 6. Open ExpertCache on HIP device and pre-fill cold experts into GDDR6 VRAM.
    const auto fill_t0 = Clock::now();
    slender::core::ExpertCache cache;
    if (!cache.open_sized(sizes, n_layers, n_expert, err)) {
        free_runtime();
        return fail_and_exit("ExpertCache::open_sized: " + err);
    }
    if (!ck_gpu(cudaDeviceSynchronize(), "arena zero sync", err)) {
        cache.close();
        free_runtime();
        return fail_and_exit(err);
    }

    // Stage through a small pinned host buffer in batches for fast PCIe DMA into RX 6600 VRAM.
    constexpr size_t kStageBatch = 32;
    const size_t max_blob = (size_t) lay.max_blob;
    uint8_t* stage_buf = nullptr;
    if (!ck_gpu(cudaHostAlloc((void**) &stage_buf, kStageBatch * max_blob, cudaHostAllocDefault), "stage_buf", err)) {
        cache.close();
        free_runtime();
        return fail_and_exit(err);
    }

    std::vector<int32_t> slot_table((size_t) total_experts, slender::core::kNotResident);
    std::vector<int32_t> slots(pick.size(), slender::core::kNotResident);
    for (size_t i = 0; i < pick.size(); ++i) {
        slots[i] = cache.admit(pick[i].first, pick[i].second);
        if (slots[i] < 0) {
            (void) cudaFreeHost(stage_buf);
            cache.close();
            free_runtime();
            return fail_and_exit("cache.admit failed at index " + std::to_string(i));
        }
        slot_table[(size_t) pick[i].first * (size_t) n_expert + (size_t) pick[i].second] = slots[i];
    }

    for (size_t base = 0; base < pick.size(); base += kStageBatch) {
        const size_t cnt = std::min(kStageBatch, pick.size() - base);
        int32_t ls[kStageBatch], es[kStageBatch];
        uint8_t* ds[kStageBatch];
        for (size_t k = 0; k < cnt; ++k) {
            ls[k] = pick[base + k].first;
            es[k] = pick[base + k].second;
            ds[k] = stage_buf + k * max_blob;
        }
        if (!src.copy_blobs(ls, es, ds, cnt)) {
            (void) cudaFreeHost(stage_buf);
            cache.close();
            free_runtime();
            return fail_and_exit("src.copy_blobs failed during VRAM prefill");
        }
        for (size_t k = 0; k < cnt; ++k) {
            const int32_t sl = slots[base + k];
            const size_t bb = (size_t) sizes[base + k];
            if (!ck_gpu(cudaMemcpyAsync(cache.device_slot(sl), ds[k], bb, cudaMemcpyHostToDevice, stream),
                        "prefill H2D", err)) {
                (void) cudaFreeHost(stage_buf);
                cache.close();
                free_runtime();
                return fail_and_exit(err);
            }
        }
        if (!ck_gpu(cudaStreamSynchronize(stream), "prefill batch sync", err)) {
            (void) cudaFreeHost(stage_buf);
            cache.close();
            free_runtime();
            return fail_and_exit(err);
        }
    }
    cache.note_external_fills((int64_t) pick.size());
    (void) cudaFreeHost(stage_buf);
    stage_buf = nullptr;

    // Byte-for-byte readback verification of slot 0 (guarantees layout + DMA integrity).
    {
        std::vector<uint8_t> ref((size_t) sizes[0]);
        if (!src.copy_blob(pick[0].first, pick[0].second, ref.data()) ||
            !cache.verify_slot(slots[0], ref.data(), err, sizes[0])) {
            cache.close();
            free_runtime();
            return fail_and_exit("verify_slot(0) failed: " + err);
        }
    }
    const double fill_s = std::chrono::duration<double>(Clock::now() - fill_t0).count();

    // 7. Publish slot_of[] and signal coproc_ready = 1!
    std::memcpy(shm->slot_of, slot_table.data(), (size_t) total_experts * sizeof(int32_t));
    shm->coproc_slots = (int32_t) pick.size();
    shm->coproc_device = o.device;
    shm->coproc_gib = cache.gib();
    std::snprintf(shm->coproc_name, sizeof(shm->coproc_name), "%s", dev_label.c_str());
    shm->coproc_err[0] = '\0';
    shm->coproc_ready.store(1u, std::memory_order_release);

    if (!o.quiet) {
        const int64_t combined = (int64_t) shm->primary_slots + (int64_t) pick.size();
        std::fprintf(stderr,
                     "slenderengine-coproc-hip: loaded %zu cold experts (%.2f GiB) in %.2f s (%.0f MB/s, slot 0 "
                     "verified) -> combined %lld/%lld (%.1f%%) in VRAM; zero-copy=%s; entering doorbell loop\n",
                     pick.size(), cache.gib(), fill_s, fill_s > 0.0 ? (double) used / 1e6 / fill_s : 0.0,
                     (long long) combined, (long long) total_experts,
                     100.0 * (double) combined / (double) total_experts, zero_copy ? "ON" : "OFF");
        std::fflush(stderr);
    }

    // 8. Low-latency lock-free doorbell execution loop.
    uint64_t last_seq = 0;
    uint64_t idle_spins = 0;
    int64_t total_dispatches = 0;
    int64_t total_jobs = 0;
    int64_t total_groups = 0;
    double total_compute_ms = 0.0;
    double prof_h2d_ms = 0.0, prof_quant_ms = 0.0, prof_moe_ms = 0.0, prof_d2h_ms = 0.0;

    while (!g_stop_signal.load(std::memory_order_relaxed)) {
        const uint64_t seq = shm->req_seq.load(std::memory_order_acquire);
        if (seq == last_seq) {
            if (shm->shutdown.load(std::memory_order_acquire) != 0u) break;
            slender::core::coproc_cpu_relax();
            if (++idle_spins > 200000u) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            continue;
        }
        idle_spins = 0;
        const auto t_req0 = Clock::now();

        const int32_t layer = shm->req_layer;
        const int32_t n_tok = shm->req_n_tok;
        const int32_t n_jobs = shm->req_n_jobs;
        const int32_t h_dim = shm->req_h_dim;

        bool ok = true;
        if (layer < 0 || layer >= n_layers || n_tok <= 0 || n_tok > slender::core::kCoprocMaxT || n_jobs <= 0 ||
            n_jobs > slender::core::kCoprocMaxJobs || h_dim != n_embd) {
            err = "invalid request bounds (layer=" + std::to_string(layer) + " n_tok=" + std::to_string(n_tok) +
                  " n_jobs=" + std::to_string(n_jobs) + " h_dim=" + std::to_string(h_dim) + ")";
            ok = false;
        }

        int32_t groups = 0;
        if (ok) {
            // Group jobs by distinct expert so weights are read ONCE across all tokens in the verify window.
            CoprocMeta& m = h_in->meta;
            int32_t rows = 0;
            uint8_t used_job[slender::core::kCoprocMaxJobs] = {};
            for (int32_t i = 0; i < n_jobs; ++i) {
                if (used_job[i]) continue;
                const int32_t exp = shm->jobs[i].expert;
                if (exp < 0 || exp >= n_expert) {
                    err = "expert id out of range";
                    ok = false;
                    break;
                }
                const int32_t sl = slot_table[(size_t) layer * (size_t) n_expert + (size_t) exp];
                if (sl < 0) {
                    err = "requested expert (" + std::to_string(layer) + "," + std::to_string(exp) +
                          ") is not resident on coproc";
                    ok = false;
                    break;
                }
                m.ptr[groups] = (unsigned long long) cache.device_slot(sl);
                m.start[groups] = rows;
                for (int32_t j = i; j < n_jobs; ++j) {
                    if (!used_job[j] && shm->jobs[j].expert == exp) {
                        used_job[j] = 1;
                        m.dst[rows] = j;  // write directly to row j of d_out (job order)
                        m.tok[rows] = shm->jobs[j].tok;
                        ++rows;
                    }
                }
                ++groups;
            }
            if (ok) {
                m.start[groups] = rows;
                m.count[0] = groups;
                m.count[1] = rows;
                m.count[2] = 0;
                m.count[3] = 0;

                const size_t x_bytes = (size_t) n_tok * (size_t) h_dim * sizeof(float);
                const size_t out_bytes = (size_t) n_jobs * (size_t) h_dim * sizeof(float);
                std::memcpy(h_in->x, shm->x, x_bytes);

                const bool zc_in = zero_copy && (zc_mode == 1 || zc_mode == 2);
                const bool zc_write = zero_copy && (zc_mode == 1);
                const float* x_in_dev = d_in->x;
                CoprocMeta* meta_dev = &d_in->meta;
                float* out_dev = d_out;
                if (zc_in) {
                    x_in_dev = zc_in_buf->x;
                    meta_dev = &zc_in_buf->meta;
                } else {
                    const auto p0 = profile_stages ? Clock::now() : Clock::time_point{};
                    const size_t in_bytes = offsetof(CoprocInputBuf, x) + x_bytes;
                    ok = ck_gpu(cudaMemcpyAsync(d_in, h_in, in_bytes, cudaMemcpyHostToDevice, stream), "H2D in", err);
                    if (profile_stages && ok) {
                        (void) cudaStreamSynchronize(stream);
                        prof_h2d_ms += std::chrono::duration<double, std::milli>(Clock::now() - p0).count();
                    }
                }
                if (zc_write) out_dev = zc_out;
                if (ok) {
                    const auto& f = lay.fmt[(size_t) layer];
                    const auto p1 = profile_stages ? Clock::now() : Clock::time_point{};
                    if (f.had_gu) {
                        slender::kernels::hadamard_rows(x_in_dev, d_in->x, n_tok, h_dim, f.had_block, d_sx, stream);
                        x_in_dev = d_in->x;
                    }
                    slender::kernels::quantize_q8_1_rows(x_in_dev, n_tok, h_dim, d_q8, stream);
                    if (profile_stages) {
                        (void) cudaStreamSynchronize(stream);
                        prof_quant_ms += std::chrono::duration<double, std::milli>(Clock::now() - p1).count();
                    }
                    auto L = slender::kernels::native_expert_layout(f.gu_type, f.eff_up_type(), f.d_type, f.n_embd,
                                                                   f.n_ff);
                    if (f.had_d) {
                        L.had_block = f.had_block;
                        L.d_signs = d_sh;
                    }
                    const auto p2 = profile_stages ? Clock::now() : Clock::time_point{};
                    // On HIP, native_expert_grouped automatically invokes Wave 1-2 native RDNA wave32
                    // hip_moe_gu_swiglu_kq + hip_moe_down_kq for Q4_K / Q5_K / Q6_K / Q8_0 / IQ4_XS!
                    slender::kernels::native_expert_grouped(L, meta_dev->ptr, meta_dev->start, meta_dev->count,
                                                           meta_dev->dst, meta_dev->tok, groups, rows, d_q8, d_scratch,
                                                           out_dev, stream, groups);
                    if (profile_stages) {
                        (void) cudaStreamSynchronize(stream);
                        prof_moe_ms += std::chrono::duration<double, std::milli>(Clock::now() - p2).count();
                    }
                    if (!zc_write) {
                        const auto p3 = profile_stages ? Clock::now() : Clock::time_point{};
                        ok = ck_gpu(cudaMemcpyAsync(h_out, d_out, out_bytes, cudaMemcpyDeviceToHost, stream), "D2H out",
                                    err);
                        if (profile_stages && ok) {
                            (void) cudaStreamSynchronize(stream);
                            prof_d2h_ms += std::chrono::duration<double, std::milli>(Clock::now() - p3).count();
                        }
                    }
                }
                if (ok) {
                    cudaError_t qe = cudaErrorNotReady;
                    while ((qe = cudaStreamQuery(stream)) == cudaErrorNotReady) {
                        slender::core::coproc_cpu_relax();
                    }
                    ok = ck_gpu(qe, "stream sync", err);
                }
                if (ok) {
                    std::memcpy(shm->out, h_out, out_bytes);
                }
            }
        }

        if (!ok) {
            std::snprintf(shm->coproc_err, sizeof(shm->coproc_err), "%s", err.c_str());
            shm->req_status.store(1, std::memory_order_release);
        } else {
            shm->req_status.store(0, std::memory_order_relaxed);
        }
        last_seq = seq;
        shm->done_seq.store(seq, std::memory_order_release);

        if (ok) {
            ++total_dispatches;
            total_jobs += n_jobs;
            total_groups += groups;
            total_compute_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_req0).count();
        } else {
            std::fprintf(stderr, "slenderengine-coproc-hip: dispatch error: %s\n", err.c_str());
            break;
        }
    }

    if (!o.quiet) {
        std::fprintf(stderr,
                     "slenderengine-coproc-hip: shutting down (%lld layer dispatches, %lld routed jobs, %lld distinct "
                     "experts, avg %.3f ms/dispatch)\n",
                     (long long) total_dispatches, (long long) total_jobs, (long long) total_groups,
                     total_dispatches > 0 ? total_compute_ms / (double) total_dispatches : 0.0);
        if (profile_stages && total_dispatches > 0) {
            const double inv = 1000.0 / (double) total_dispatches;
            std::fprintf(stderr,
                         "slenderengine-coproc-hip: profile avg/dispatch: h2d %.1f us, quant %.1f us, moe %.1f us, "
                         "d2h %.1f us (total %.1f us)\n",
                         prof_h2d_ms * inv, prof_quant_ms * inv, prof_moe_ms * inv, prof_d2h_ms * inv,
                         total_compute_ms * inv);
        }
    }

    cache.close();
    free_runtime();
    shm->coproc_exited.store(1u, std::memory_order_release);
    ::munmap(shm, sizeof(slender::core::CoprocShm));
    ::close(shm_fd);
    return 0;
#endif
}
