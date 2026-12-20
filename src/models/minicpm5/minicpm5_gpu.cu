// src/models/minicpm5/minicpm5_gpu.cu - MiniCPM5-15B-A2.5B GPU forward, hot-expert cache & DSpark speculative decode.
//
// Full multi-quant support (all 25 GGML quant types, including mixed per-tensor & per-layer quants such as
// Q4_K_M / UD-Q4_K_XL / IQ4_XS / MXFP4 / NVFP4 / Q8_0 / BF16 / F16 / F32) with ZERO regression on the pure Q8_0
// fast path, plus full GTX 1650 (sm_75 Turing, 4 GB VRAM, NO Tensor Cores) compatibility and WDDM-safe 3-tier pinning.

#include "models/minicpm5/minicpm5_gpu.hpp"
#include "models/minicpm5/minicpm5.hpp"
#include "models/minicpm5/mcpm5_kernels.hpp"
#include "models/minicpm5/mcpm5_attn_prompt.hpp"
#include "models/minicpm5/mcpm5_dspark.hpp"
#include "memory/detail.hpp"
#include "slender/artifact/dequant.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <new>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace slender::mcpm5gpu {
namespace {

constexpr int kMaxVerify = 8;
constexpr int kMaxBuckets = 8;  // split buckets: 1, 2, 4, 8, 16, 32, 64, 128 (supports kFlashSplitKeys=512 up to 64K ctx)
constexpr uint32_t kGgmlTypeF32 = 0;
constexpr uint32_t kGgmlTypeF16 = 1;
constexpr uint32_t kGgmlTypeQ8_0 = 8;
constexpr uint32_t kGgmlTypeBF16 = 30;

inline bool is_float_quant(uint32_t t) {
    return t == kGgmlTypeF32 || t == kGgmlTypeF16 || t == kGgmlTypeBF16;
}

inline size_t align256(size_t v) {
    return (v + 255u) & ~static_cast<size_t>(255u);
}

inline int bucket_index_for(int64_t n_k) {
    const int s = flash_decode_splits(n_k);
    int b = 0;
    while (b + 1 < kMaxBuckets && (1 << b) < s) ++b;
    return b;
}

inline int splits_for_bucket(int bucket) {
    const int s = 1 << bucket;
    return s > kFlashMaxSplits ? kFlashMaxSplits : s;
}

inline bool env_flag_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

inline bool file_exists(const std::string& p) {
    if (p.empty()) return false;
    std::ifstream f(p, std::ios::binary);
    return f.good();
}

inline std::string dirname_of(const std::string& path) {
    const size_t pos = path.find_last_of("/\\");
    if (pos == std::string::npos) return ".";
    if (pos == 0) return "/";
    return path.substr(0, pos);
}

inline std::string locate_dspark_gguf(const std::string& model_path, const std::string& override_path) {
    if (!override_path.empty()) {
        return file_exists(override_path) ? override_path : std::string{};
    }
    const std::string dir = dirname_of(model_path);
    const std::string candidates[3] = {
        dir + "/MiniCPM5-15B-A2.5B-DSpark.gguf",
        dir + "/../minicpm5-15b-a2.5b-dspark/MiniCPM5-15B-A2.5B-DSpark.gguf",
        "/data/models/minicpm5-15b-a2.5b-dspark/MiniCPM5-15B-A2.5B-DSpark.gguf",
    };
    for (const std::string& c : candidates) {
        if (file_exists(c)) return c;
    }
    return {};
}

inline bool try_cuda(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "CUDA error in %s: %s", what, cudaGetErrorString(e));
    err = buf;
    return false;
}

inline bool try_cublas(cublasStatus_t st, const char* what, std::string& err) {
    if (st == CUBLAS_STATUS_SUCCESS) return true;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "cuBLAS error in %s: status=%d", what, static_cast<int>(st));
    err = buf;
    return false;
}

inline bool query_host_ram(size_t& total_bytes, size_t& avail_bytes) {
    total_bytes = 0;
    avail_bytes = 0;
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        total_bytes = static_cast<size_t>(ms.ullTotalPhys);
        avail_bytes = static_cast<size_t>(ms.ullAvailPhys);
        return true;
    }
    return false;
#else
    const long ps = sysconf(_SC_PAGESIZE);
    const long tot = sysconf(_SC_PHYS_PAGES);
    if (ps > 0 && tot > 0) total_bytes = static_cast<size_t>(tot) * static_cast<size_t>(ps);
    std::ifstream f("/proc/meminfo");
    if (f.good()) {
        std::string key;
        uint64_t kb = 0;
        std::string unit;
        while (f >> key >> kb >> unit) {
            if (key == "MemAvailable:") {
                avail_bytes = static_cast<size_t>(kb) * 1024u;
                break;
            }
        }
    }
    if (avail_bytes == 0 && ps > 0) {
        const long av = sysconf(_SC_AVPHYS_PAGES);
        if (av > 0) avail_bytes = static_cast<size_t>(av) * static_cast<size_t>(ps);
    }
    return total_bytes > 0;
#endif
}

inline size_t compute_safe_pin_cap() {
    if (const char* env_cap = std::getenv("SLENDER_MCPM5_PIN_CAP_MIB")) {
        if (*env_cap) {
            const double mib = std::strtod(env_cap, nullptr);
            if (mib >= 0.0) return static_cast<size_t>(mib * 1024.0 * 1024.0);
        }
    }
    size_t total_ram = 0, avail_ram = 0;
    if (!query_host_ram(total_ram, avail_ram)) return ~static_cast<size_t>(0);
    size_t cap = ~static_cast<size_t>(0);
#if defined(_WIN32)
    // Windows WDDM caps GPU-pinned shared host memory at ~50% of physical RAM; leave >= 2.5 GiB headroom.
    constexpr size_t kMinHeadroom = 2560ULL << 20;
    if (total_ram > 0) {
        const size_t wddm_half = total_ram / 2;
        cap = (std::min)(cap, wddm_half > (512ULL << 20) ? (wddm_half - (512ULL << 20)) : 0u);
    }
    if (avail_ram > 0) {
        cap = (std::min)(cap, avail_ram > kMinHeadroom ? (avail_ram - kMinHeadroom) : 0u);
    }
#else
    constexpr size_t kMinHeadroom = 1536ULL << 20;
    if (avail_ram > 0) {
        cap = (std::min)(cap, avail_ram > kMinHeadroom ? (avail_ram - kMinHeadroom) : 0u);
    }
#endif
    return cap;
}

/// Validates any supported GGML quantized matrix (2D `[K, rows]` or 3D `[K, rows, exps]`).
inline bool check_quant_tensor(const slender::mcpm5::Mcpm5Tensor& t, const char* name,
                               int expected_k, int expected_rows, int expected_exps,
                               size_t& row_bytes_out, size_t& slice_bytes_out, std::string& err) {
    if (!t.valid()) {
        err = std::string("minicpm5_gpu: missing required tensor '") + name + "'";
        return false;
    }
    int be = 0, bb = 0;
    if (!slender::mcpm5::quant_type_supported(t.type) || !slender::mcpm5::block_geometry_host(t.type, be, bb)) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "minicpm5_gpu: unsupported ggml type %u (%s) for tensor '%s'",
                      t.type, slender::ggml_type_name(t.type), name);
        err = buf;
        return false;
    }
    if ((expected_k % be) != 0) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "minicpm5_gpu: tensor '%s' K=%d not multiple of block size %d (type %u)",
                      name, expected_k, be, t.type);
        err = buf;
        return false;
    }
    const size_t rb = static_cast<size_t>(expected_k / be) * static_cast<size_t>(bb);
    const size_t sb = rb * static_cast<size_t>(expected_rows);
    const size_t expected_bytes = sb * static_cast<size_t>(expected_exps);
    if (t.bytes != expected_bytes || t.row_bytes != rb) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "minicpm5_gpu: tensor '%s' byte size mismatch (%llu vs expected %zu, rb=%llu vs %zu)",
                      name, (unsigned long long) t.bytes, expected_bytes,
                      (unsigned long long) t.row_bytes, rb);
        err = buf;
        return false;
    }
    row_bytes_out = rb;
    slice_bytes_out = sb;
    return true;
}

/// Converts a 1D or 2D GGUF tensor of ANY supported GGML quant type to contiguous FP32 and uploads to VRAM.
bool upload_f32_tensor(const slender::mcpm5::Mcpm5Tensor& t, const char* name, size_t expected_elems,
                       float*& dev_out, size_t& vram_acc, std::string& err) {
    if (!t.valid()) {
        err = std::string("minicpm5_gpu: missing required tensor '") + name + "'";
        return false;
    }
    size_t n_elems = 1;
    for (int d = 0; d < t.n_dims; ++d) n_elems *= static_cast<size_t>(t.ne[d]);
    if (n_elems != expected_elems) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "minicpm5_gpu: tensor '%s' element count mismatch (%zu vs expected %zu)",
                      name, n_elems, expected_elems);
        err = buf;
        return false;
    }
    std::vector<float> tmp;
    const float* src_f32 = nullptr;
    if (t.type == kGgmlTypeF32) {
        src_f32 = reinterpret_cast<const float*>(t.data);
    } else {
        tmp.resize(n_elems);
        const int row_elems = static_cast<int>(t.ne[0]);
        const size_t n_rows = (row_elems > 0) ? (n_elems / static_cast<size_t>(row_elems)) : 0;
        for (size_t r = 0; r < n_rows; ++r) {
            if (!slender::mcpm5::dequantize_row_host(t.type, t.data + r * t.row_bytes,
                                                    tmp.data() + r * static_cast<size_t>(row_elems),
                                                    row_elems)) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "minicpm5_gpu: failed to dequantize type %u for FP32 tensor '%s'", t.type, name);
                err = buf;
                return false;
            }
        }
        src_f32 = tmp.data();
    }

    const size_t bytes = n_elems * sizeof(float);
    if (!try_cuda(cudaMalloc((void**) &dev_out, bytes), name, err)) return false;
    if (!try_cuda(cudaMemcpy(dev_out, src_f32, bytes, cudaMemcpyHostToDevice), name, err)) {
        cudaFree(dev_out);
        dev_out = nullptr;
        return false;
    }
    vram_acc += bytes;
    return true;
}

struct QuantMat {
    uint8_t* dev = nullptr;
    uint32_t type = 0;
    size_t row_bytes = 0;
    size_t bytes = 0;
};

bool upload_quant_mat(const slender::mcpm5::Mcpm5Tensor& t, const char* name, int expected_k, int expected_rows,
                      QuantMat& out, size_t& vram_acc, std::string& err) {
    size_t rb = 0, sb = 0;
    if (!check_quant_tensor(t, name, expected_k, expected_rows, 1, rb, sb, err)) return false;
    if (!try_cuda(cudaMalloc((void**) &out.dev, sb), name, err)) return false;
    if (!try_cuda(cudaMemcpy(out.dev, t.data, sb, cudaMemcpyHostToDevice), name, err)) {
        cudaFree(out.dev);
        out.dev = nullptr;
        return false;
    }
    out.type = t.type;
    out.row_bytes = rb;
    out.bytes = sb;
    vram_acc += sb;
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Hot-Expert VRAM Cache + Prompt-Loan Manager (per-layer mixed quant geometry, contiguous d_hits, 0 graph inval)
// ---------------------------------------------------------------------------------------------------------------
class Mcpm5ExpertCache {
public:
    static constexpr int kRebalancePeriod = 32;

    struct LayerDesc {
        int layer_idx = -1;
        const uint8_t* host_base = nullptr;  // host slab: gate[160] | up[160] | dn[160]
        const uint8_t* uva_base = nullptr;   // device-mapped UVA pointer (nullptr if pageable fallback)
        size_t gate_slice = 0;
        size_t up_slice = 0;
        size_t dn_slice = 0;
        size_t layer_exp_bytes = 0;
        bool is_pageable = false;
    };

    ~Mcpm5ExpertCache() { close(); }

    bool open(const std::vector<LayerDesc>& pinned,
              uint8_t* pool_dev, int pool_cap,
              uint8_t* stage_dev, size_t stage_bytes,
              size_t slot_stride,
              int total_moe_layers, int whole_vram_layers,
              cudaStream_t stream, std::string& err) {
        close();
        n_managed_ = static_cast<int>(pinned.size());
        total_moe_layers_ = total_moe_layers;
        whole_vram_layers_ = whole_vram_layers;
        slot_stride_ = slot_stride;
        pool_dev_ = pool_dev;
        stage_dev_ = stage_dev;
        stage_bytes_ = stage_bytes;
        loan_allowed_ = !env_flag_on("SLENDER_MCPM5_NO_PROMPT_LOAN");

        if (n_managed_ == 0) return true;

        const int stage_cap_slots = (stage_dev_ != nullptr && slot_stride_ > 0)
                                        ? static_cast<int>(stage_bytes_ / slot_stride_)
                                        : 0;

        total_managed_experts_ = n_managed_ * kNExp;
        pool_cap_ = (std::min)(pool_cap, total_managed_experts_);
        loan_cap_ = (loan_allowed_ && stage_dev_ != nullptr)
                        ? (std::min)(stage_cap_slots, (std::max)(0, total_managed_experts_ - pool_cap_))
                        : 0;
        // Fast path: 1 pinned layer (160 experts) fits 100% contiguously inside stage_dev!
        single_layer_stage_loan_ = (n_managed_ == 1 && stage_dev_ != nullptr && loan_allowed_ &&
                                    stage_bytes_ >= pinned[0].layer_exp_bytes);
        if (single_layer_stage_loan_) {
            pool_cap_ = 0;
            loan_cap_ = kNExp;
        }
        all_fit_on_loan_ = (pool_cap_ + loan_cap_ >= total_managed_experts_);

        // Contiguous device hit counters [n_managed][kNExp] + pinned host readback mirror + device ptr array.
        const size_t hits_bytes = static_cast<size_t>(n_managed_) * kNExp * sizeof(uint32_t);
        if (!try_cuda(cudaMalloc((void**) &d_hits_all_, hits_bytes), "d_hits_all", err)) return false;
        if (!try_cuda(cudaMemsetAsync(d_hits_all_, 0, hits_bytes, stream), "d_hits_all zero", err)) return false;
        if (!try_cuda(cudaHostAlloc((void**) &h_hits_all_, hits_bytes, cudaHostAllocDefault), "h_hits_all", err)) {
            return false;
        }
        if (!try_cuda(cudaMalloc((void**) &d_hits_ptrs_, static_cast<size_t>(n_managed_) * sizeof(uint32_t*)),
                      "d_hits_ptrs", err)) {
            return false;
        }

        std::vector<uint32_t*> h_hits_ptrs(static_cast<size_t>(n_managed_));
        layers_.resize(static_cast<size_t>(n_managed_));
        for (int m = 0; m < n_managed_; ++m) {
            ManagedLayer& M = layers_[static_cast<size_t>(m)];
            const LayerDesc& D = pinned[static_cast<size_t>(m)];
            M.layer_idx = D.layer_idx;
            M.gate_slice = D.gate_slice;
            M.up_slice = D.up_slice;
            M.dn_slice = D.dn_slice;
            M.layer_exp_bytes = D.layer_exp_bytes;
            M.is_pageable = D.is_pageable;
            M.host_gate = D.host_base;
            M.host_up   = M.host_gate + static_cast<size_t>(kNExp) * M.gate_slice;
            M.host_dn   = M.host_up + static_cast<size_t>(kNExp) * M.up_slice;
            if (D.uva_base != nullptr) {
                M.uva_gate = D.uva_base;
                M.uva_up   = M.uva_gate + static_cast<size_t>(kNExp) * M.gate_slice;
                M.uva_dn   = M.uva_up + static_cast<size_t>(kNExp) * M.up_slice;
            }
            M.d_hits = d_hits_all_ + static_cast<size_t>(m) * kNExp;
            h_hits_ptrs[static_cast<size_t>(m)] = M.d_hits;

            const size_t pt_bytes = static_cast<size_t>(kNExp) * sizeof(const uint8_t*);
            if (!try_cuda(cudaMalloc((void**) &M.d_gate_ptrs, pt_bytes), "d_gate_ptrs", err)) return false;
            if (!try_cuda(cudaMalloc((void**) &M.d_up_ptrs, pt_bytes), "d_up_ptrs", err)) return false;
            if (!try_cuda(cudaMalloc((void**) &M.d_dn_ptrs, pt_bytes), "d_dn_ptrs", err)) return false;

            M.h_gate_ptrs.resize(static_cast<size_t>(kNExp));
            M.h_up_ptrs.resize(static_cast<size_t>(kNExp));
            M.h_dn_ptrs.resize(static_cast<size_t>(kNExp));
            M.slot_of.assign(static_cast<size_t>(kNExp), -1);
            M.heat.resize(static_cast<size_t>(kNExp));
            for (int e = 0; e < kNExp; ++e) {
                M.h_gate_ptrs[static_cast<size_t>(e)] = M.uva_gate ? (M.uva_gate + static_cast<size_t>(e) * M.gate_slice) : nullptr;
                M.h_up_ptrs[static_cast<size_t>(e)]   = M.uva_up ? (M.uva_up + static_cast<size_t>(e) * M.up_slice) : nullptr;
                M.h_dn_ptrs[static_cast<size_t>(e)]   = M.uva_dn ? (M.uva_dn + static_cast<size_t>(e) * M.dn_slice) : nullptr;
                M.heat[static_cast<size_t>(e)] = 1e-4f * static_cast<float>(kNExp - e) / static_cast<float>(kNExp);
            }
            M.dirty = true;
        }
        if (!try_cuda(cudaMemcpyAsync(d_hits_ptrs_, h_hits_ptrs.data(),
                                      static_cast<size_t>(n_managed_) * sizeof(uint32_t*),
                                      cudaMemcpyHostToDevice, stream),
                      "d_hits_ptrs upload", err)) {
            return false;
        }

        if (!single_layer_stage_loan_) {
            slots_.assign(static_cast<size_t>(pool_cap_ + loan_cap_), SlotOwner{});
            for (int s = 0; s < loan_cap_; ++s) slots_[static_cast<size_t>(pool_cap_ + s)].is_loan = true;
            if (pool_cap_ > 0) {
                fill_or_rebalance(stream, pool_cap_, /*hysteresis=*/1.0f);
            } else {
                sync_ptrs(stream);
            }
        } else {
            sync_ptrs(stream);
        }
        return true;
    }

    void close() {
        for (ManagedLayer& M : layers_) {
            if (M.d_gate_ptrs) cudaFree(M.d_gate_ptrs);
            if (M.d_up_ptrs) cudaFree(M.d_up_ptrs);
            if (M.d_dn_ptrs) cudaFree(M.d_dn_ptrs);
        }
        layers_.clear();
        slots_.clear();
        if (d_hits_ptrs_) { cudaFree(d_hits_ptrs_); d_hits_ptrs_ = nullptr; }
        if (d_hits_all_) { cudaFree(d_hits_all_); d_hits_all_ = nullptr; }
        if (h_hits_all_) { cudaFreeHost(h_hits_all_); h_hits_all_ = nullptr; }
        n_managed_ = 0;
        pool_cap_ = loan_cap_ = 0;
        active_pool_slots_ = active_loan_slots_ = 0;
        loan_active_ = in_decode_ = prefill_hits_pending_ = false;
        single_layer_stage_loan_ = all_fit_on_loan_ = false;
        committed_tokens_ = 0;
        total_lookups_ = vram_hits_ = total_promotions_ = 0;
    }

    int n_managed() const { return n_managed_; }
    int pool_cap() const { return pool_cap_; }
    int loan_cap() const { return loan_cap_; }

    const uint8_t* const* gate_ptrs(int m) const { return layers_[static_cast<size_t>(m)].d_gate_ptrs; }
    const uint8_t* const* up_ptrs(int m) const { return layers_[static_cast<size_t>(m)].d_up_ptrs; }
    const uint8_t* const* dn_ptrs(int m) const { return layers_[static_cast<size_t>(m)].d_dn_ptrs; }
    const uint8_t* host_gate_ptr(int m, int e) const {
        const ManagedLayer& M = layers_[static_cast<size_t>(m)];
        return M.host_gate + static_cast<size_t>(e) * M.gate_slice;
    }
    const uint8_t* host_up_ptr(int m, int e) const {
        const ManagedLayer& M = layers_[static_cast<size_t>(m)];
        return M.host_up + static_cast<size_t>(e) * M.up_slice;
    }
    const uint8_t* host_dn_ptr(int m, int e) const {
        const ManagedLayer& M = layers_[static_cast<size_t>(m)];
        return M.host_dn + static_cast<size_t>(e) * M.dn_slice;
    }
    const uint8_t* gpu_gate_ptr(int m, int e) const { return layers_[static_cast<size_t>(m)].h_gate_ptrs[static_cast<size_t>(e)]; }
    const uint8_t* gpu_up_ptr(int m, int e) const { return layers_[static_cast<size_t>(m)].h_up_ptrs[static_cast<size_t>(e)]; }
    const uint8_t* gpu_dn_ptr(int m, int e) const { return layers_[static_cast<size_t>(m)].h_dn_ptrs[static_cast<size_t>(e)]; }
    // slot_of_expert() omitted (unused)
    uint32_t* hits_dev(int m) const { return layers_[static_cast<size_t>(m)].d_hits; }
    uint32_t* const* hits_ptrs_dev() const { return d_hits_ptrs_; }

    void mark_prefill_hits() { prefill_hits_pending_ = true; }

    void begin_prefill(cudaStream_t stream, int& staged_layer) {
        if (n_managed_ == 0) return;
        if (in_decode_) {
            harvest_hits(stream, /*update_heat=*/true, /*count_decode_stats=*/true);
            in_decode_ = false;
        }
        invalidate_loan(stream, staged_layer);
        CK(cudaMemsetAsync(d_hits_all_, 0, static_cast<size_t>(n_managed_) * kNExp * sizeof(uint32_t), stream));
        prefill_hits_pending_ = false;
    }

    void begin_decode(cudaStream_t stream, int& staged_layer, bool& copy_in_flight, cudaEvent_t ev_copied) {
        if (n_managed_ == 0 || in_decode_) return;
        if (copy_in_flight) {
            CK(cudaStreamWaitEvent(stream, ev_copied, 0));
            copy_in_flight = false;
        }
        if (prefill_hits_pending_) {
            harvest_hits(stream, /*update_heat=*/true, /*count_decode_stats=*/false);
            prefill_hits_pending_ = false;
        }
        if (single_layer_stage_loan_) {
            ManagedLayer& M = layers_[0];
            if (staged_layer != M.layer_idx) {
                CK(cudaMemcpyAsync(stage_dev_, M.host_gate, M.layer_exp_bytes, cudaMemcpyHostToDevice, stream));
                staged_layer = M.layer_idx;
                total_promotions_ += static_cast<uint64_t>(kNExp);
            }
            const uint8_t* sg = stage_dev_;
            const uint8_t* su = sg + static_cast<size_t>(kNExp) * M.gate_slice;
            const uint8_t* sd = su + static_cast<size_t>(kNExp) * M.up_slice;
            for (int e = 0; e < kNExp; ++e) {
                M.h_gate_ptrs[static_cast<size_t>(e)] = sg + static_cast<size_t>(e) * M.gate_slice;
                M.h_up_ptrs[static_cast<size_t>(e)]   = su + static_cast<size_t>(e) * M.up_slice;
                M.h_dn_ptrs[static_cast<size_t>(e)]   = sd + static_cast<size_t>(e) * M.dn_slice;
                M.slot_of[static_cast<size_t>(e)] = e;
            }
            M.dirty = true;
            loan_active_ = true;
            active_pool_slots_ = 0;
            active_loan_slots_ = kNExp;
            sync_ptrs(stream);
            in_decode_ = true;
            return;
        }

        if (!loan_active_ && loan_cap_ > 0) {
            loan_active_ = true;
            staged_layer = -1;
        }
        const int budget = pool_cap_ + (loan_active_ ? loan_cap_ : 0);
        if (budget > 0) {
            fill_or_rebalance(stream, budget, /*hysteresis=*/1.0f);
        } else {
            sync_ptrs(stream);
        }
        in_decode_ = true;
    }

    int window_limit() const {
        if (n_managed_ == 0 || (loan_active_ && all_fit_on_loan_)) return 1024;
        const int rem = kRebalancePeriod - (committed_tokens_ % kRebalancePeriod);
        return rem > 0 ? rem : kRebalancePeriod;
    }

    void on_committed_tokens(int n_committed, cudaStream_t stream) {
        if (n_managed_ == 0 || n_committed <= 0) return;
        const int prev_bucket = committed_tokens_ / kRebalancePeriod;
        committed_tokens_ += n_committed;
        const int next_bucket = committed_tokens_ / kRebalancePeriod;
        if (next_bucket == prev_bucket) return;
        if (loan_active_ && all_fit_on_loan_) return;

        harvest_hits(stream, /*update_heat=*/true, /*count_decode_stats=*/true);
        fill_or_rebalance(stream, /*max_promotions=*/8, /*hysteresis=*/1.10f);
    }

    void reset_stats(cudaStream_t stream) {
        if (n_managed_ == 0) return;
        CK(cudaMemsetAsync(d_hits_all_, 0, static_cast<size_t>(n_managed_) * kNExp * sizeof(uint32_t), stream));
        committed_tokens_ = 0;
        total_lookups_ = 0;
        vram_hits_ = 0;
        total_promotions_ = 0;
        prefill_hits_pending_ = false;
    }

    void print_stats(cudaStream_t stream) {
        const int total_exp = total_moe_layers_ * kNExp;
        const int whole_exp = whole_vram_layers_ * kNExp;
        if (n_managed_ == 0) {
            std::fprintf(stderr,
                         "mcpm5gpu CACHE: resident=%d/%d (whole=%d pool=0 loan=0) spilled=0 | 100.00%% VRAM\n",
                         whole_exp, total_exp, whole_exp);
            return;
        }
        if (in_decode_) {
            harvest_hits(stream, /*update_heat=*/false, /*count_decode_stats=*/true);
        }
        const int hot_vram = whole_exp + active_pool_slots_ + active_loan_slots_;
        const int cold_uva = total_exp - hot_vram;
        const double pinned_hit_pct =
            total_lookups_ > 0 ? (100.0 * static_cast<double>(vram_hits_) / static_cast<double>(total_lookups_)) : 100.0;
        const double managed_l = static_cast<double>(n_managed_);
        const double resident_l = static_cast<double>(whole_vram_layers_);
        const double all_l = static_cast<double>(total_moe_layers_);
        const double overall_hit_pct =
            (total_lookups_ > 0 && all_l > 0.0)
                ? (100.0 * (resident_l * static_cast<double>(total_lookups_) / (std::max)(managed_l, 1.0) + static_cast<double>(vram_hits_)) /
                   (all_l * static_cast<double>(total_lookups_) / (std::max)(managed_l, 1.0)))
                : 100.0;
        std::fprintf(stderr,
                     "mcpm5gpu CACHE: resident=%d/%d (whole=%d pool=%d loan=%d) spilled=%d | "
                     "pinned_hit=%.2f%% (%llu/%llu) overall_%dL_hit=%.2f%% promotions=%llu\n",
                     hot_vram, total_exp, whole_exp, active_pool_slots_, active_loan_slots_, cold_uva,
                     pinned_hit_pct, (unsigned long long) vram_hits_, (unsigned long long) total_lookups_,
                     total_moe_layers_, overall_hit_pct, (unsigned long long) total_promotions_);
    }

private:
    struct SlotOwner {
        int m = -1;
        int expert = -1;
        bool is_loan = false;
    };

    struct ManagedLayer {
        int layer_idx = -1;
        size_t gate_slice = 0;
        size_t up_slice = 0;
        size_t dn_slice = 0;
        size_t layer_exp_bytes = 0;
        bool is_pageable = false;

        const uint8_t* host_gate = nullptr;
        const uint8_t* host_up = nullptr;
        const uint8_t* host_dn = nullptr;
        const uint8_t* uva_gate = nullptr;
        const uint8_t* uva_up = nullptr;
        const uint8_t* uva_dn = nullptr;

        const uint8_t** d_gate_ptrs = nullptr;
        const uint8_t** d_up_ptrs = nullptr;
        const uint8_t** d_dn_ptrs = nullptr;
        uint32_t* d_hits = nullptr;

        std::vector<const uint8_t*> h_gate_ptrs;
        std::vector<const uint8_t*> h_up_ptrs;
        std::vector<const uint8_t*> h_dn_ptrs;
        std::vector<int> slot_of;
        std::vector<float> heat;
        bool dirty = false;
    };

    uint8_t* slot_addr(int slot_idx) const {
        if (slot_idx < pool_cap_) {
            return pool_dev_ + static_cast<size_t>(slot_idx) * slot_stride_;
        }
        return stage_dev_ + static_cast<size_t>(slot_idx - pool_cap_) * slot_stride_;
    }

    void sync_ptrs(cudaStream_t stream) {
        const size_t bytes = static_cast<size_t>(kNExp) * sizeof(const uint8_t*);
        for (ManagedLayer& M : layers_) {
            if (!M.dirty) continue;
            CK(cudaMemcpyAsync(M.d_gate_ptrs, M.h_gate_ptrs.data(), bytes, cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(M.d_up_ptrs, M.h_up_ptrs.data(), bytes, cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(M.d_dn_ptrs, M.h_dn_ptrs.data(), bytes, cudaMemcpyHostToDevice, stream));
            M.dirty = false;
        }
    }

    void invalidate_loan(cudaStream_t stream, int& staged_layer) {
        if (!loan_active_) return;
        if (single_layer_stage_loan_) {
            ManagedLayer& M = layers_[0];
            for (int e = 0; e < kNExp; ++e) {
                M.h_gate_ptrs[static_cast<size_t>(e)] = M.uva_gate ? (M.uva_gate + static_cast<size_t>(e) * M.gate_slice) : nullptr;
                M.h_up_ptrs[static_cast<size_t>(e)]   = M.uva_up ? (M.uva_up + static_cast<size_t>(e) * M.up_slice) : nullptr;
                M.h_dn_ptrs[static_cast<size_t>(e)]   = M.uva_dn ? (M.uva_dn + static_cast<size_t>(e) * M.dn_slice) : nullptr;
                M.slot_of[static_cast<size_t>(e)] = -1;
            }
            M.dirty = true;
            loan_active_ = false;
            active_loan_slots_ = 0;
            sync_ptrs(stream);
            return;
        }
        for (int s = pool_cap_; s < pool_cap_ + loan_cap_; ++s) {
            SlotOwner& so = slots_[static_cast<size_t>(s)];
            if (so.m >= 0) {
                ManagedLayer& M = layers_[static_cast<size_t>(so.m)];
                M.h_gate_ptrs[static_cast<size_t>(so.expert)] = M.uva_gate ? (M.uva_gate + static_cast<size_t>(so.expert) * M.gate_slice) : nullptr;
                M.h_up_ptrs[static_cast<size_t>(so.expert)]   = M.uva_up ? (M.uva_up + static_cast<size_t>(so.expert) * M.up_slice) : nullptr;
                M.h_dn_ptrs[static_cast<size_t>(so.expert)]   = M.uva_dn ? (M.uva_dn + static_cast<size_t>(so.expert) * M.dn_slice) : nullptr;
                M.slot_of[static_cast<size_t>(so.expert)] = -1;
                M.dirty = true;
                so.m = -1;
                so.expert = -1;
            }
        }
        loan_active_ = false;
        active_loan_slots_ = 0;
        staged_layer = -1;
        sync_ptrs(stream);
    }

    void harvest_hits(cudaStream_t stream, bool update_heat, bool count_decode_stats) {
        if (n_managed_ == 0) return;
        const size_t hits_bytes = static_cast<size_t>(n_managed_) * kNExp * sizeof(uint32_t);
        CK(cudaMemcpyAsync(h_hits_all_, d_hits_all_, hits_bytes, cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemsetAsync(d_hits_all_, 0, hits_bytes, stream));

        constexpr float kDecay = 0.9375f;
        for (int m = 0; m < n_managed_; ++m) {
            ManagedLayer& M = layers_[static_cast<size_t>(m)];
            const uint32_t* mh = h_hits_all_ + static_cast<size_t>(m) * kNExp;
            for (int e = 0; e < kNExp; ++e) {
                const uint32_t c = mh[e];
                if (count_decode_stats) {
                    total_lookups_ += c;
                    if (M.slot_of[static_cast<size_t>(e)] >= 0) vram_hits_ += c;
                }
                if (update_heat) {
                    M.heat[static_cast<size_t>(e)] = M.heat[static_cast<size_t>(e)] * kDecay + static_cast<float>(c);
                }
            }
        }
    }

    void promote_into_slot(int m, int e, int slot, cudaStream_t stream) {
        ManagedLayer& M = layers_[static_cast<size_t>(m)];
        uint8_t* dst = slot_addr(slot);
        const size_t up_off = align256(M.gate_slice);
        const size_t dn_off = align256(up_off + M.up_slice);
        uint8_t* dst_up = dst + up_off;
        uint8_t* dst_dn = dst + dn_off;
        CK(cudaMemcpyAsync(dst, M.host_gate + static_cast<size_t>(e) * M.gate_slice, M.gate_slice, cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(dst_up, M.host_up + static_cast<size_t>(e) * M.up_slice, M.up_slice, cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(dst_dn, M.host_dn + static_cast<size_t>(e) * M.dn_slice, M.dn_slice, cudaMemcpyHostToDevice, stream));
        M.h_gate_ptrs[static_cast<size_t>(e)] = dst;
        M.h_up_ptrs[static_cast<size_t>(e)]   = dst_up;
        M.h_dn_ptrs[static_cast<size_t>(e)]   = dst_dn;
        M.slot_of[static_cast<size_t>(e)] = slot;
        M.dirty = true;
        slots_[static_cast<size_t>(slot)].m = m;
        slots_[static_cast<size_t>(slot)].expert = e;
        ++total_promotions_;
    }

    void fill_or_rebalance(cudaStream_t stream, int max_promotions, float hysteresis) {
        if (n_managed_ == 0) return;
        const int avail_slots = pool_cap_ + (loan_active_ ? loan_cap_ : 0);
        if (avail_slots <= 0) {
            sync_ptrs(stream);
            return;
        }

        struct Cand {
            int m;
            int expert;
            float heat;
            bool in_vram;
        };
        std::vector<Cand> cands;
        cands.reserve(static_cast<size_t>(total_managed_experts_));
        for (int m = 0; m < n_managed_; ++m) {
            const ManagedLayer& M = layers_[static_cast<size_t>(m)];
            for (int e = 0; e < kNExp; ++e) {
                cands.push_back(Cand{m, e, M.heat[static_cast<size_t>(e)], M.slot_of[static_cast<size_t>(e)] >= 0});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.heat != b.heat) return a.heat > b.heat;
            if (a.m != b.m) return a.m < b.m;
            return a.expert < b.expert;
        });

        std::vector<int> free_slots;
        for (int s = 0; s < avail_slots; ++s) {
            if (slots_[static_cast<size_t>(s)].m < 0) free_slots.push_back(s);
        }

        int promoted = 0;
        for (const Cand& c : cands) {
            if (free_slots.empty() || promoted >= max_promotions) break;
            if (c.in_vram) continue;
            const int slot = free_slots.back();
            free_slots.pop_back();
            promote_into_slot(c.m, c.expert, slot, stream);
            ++promoted;
        }

        if (free_slots.empty() && promoted < max_promotions && avail_slots < total_managed_experts_) {
            std::vector<int> res_slots;
            res_slots.reserve(static_cast<size_t>(avail_slots));
            for (int s = 0; s < avail_slots; ++s) {
                if (slots_[static_cast<size_t>(s)].m >= 0) res_slots.push_back(s);
            }
            auto slot_heat = [&](int s) -> float {
                const SlotOwner& so = slots_[static_cast<size_t>(s)];
                return layers_[static_cast<size_t>(so.m)].heat[static_cast<size_t>(so.expert)];
            };
            std::sort(res_slots.begin(), res_slots.end(), [&](int a, int b) { return slot_heat(a) < slot_heat(b); });

            size_t vic_i = 0;
            for (const Cand& c : cands) {
                if (promoted >= max_promotions || vic_i >= res_slots.size()) break;
                if (layers_[static_cast<size_t>(c.m)].slot_of[static_cast<size_t>(c.expert)] >= 0) continue;
                const int vic_slot = res_slots[vic_i];
                const float vh = slot_heat(vic_slot);
                if (c.heat <= vh * hysteresis + 1e-6f) break;
                ++vic_i;

                const SlotOwner old = slots_[static_cast<size_t>(vic_slot)];
                ManagedLayer& Mold = layers_[static_cast<size_t>(old.m)];
                Mold.h_gate_ptrs[static_cast<size_t>(old.expert)] = Mold.uva_gate ? (Mold.uva_gate + static_cast<size_t>(old.expert) * Mold.gate_slice) : nullptr;
                Mold.h_up_ptrs[static_cast<size_t>(old.expert)]   = Mold.uva_up ? (Mold.uva_up + static_cast<size_t>(old.expert) * Mold.up_slice) : nullptr;
                Mold.h_dn_ptrs[static_cast<size_t>(old.expert)]   = Mold.uva_dn ? (Mold.uva_dn + static_cast<size_t>(old.expert) * Mold.dn_slice) : nullptr;
                Mold.slot_of[static_cast<size_t>(old.expert)] = -1;
                Mold.dirty = true;

                promote_into_slot(c.m, c.expert, vic_slot, stream);
                ++promoted;
            }
        }

        active_pool_slots_ = 0;
        active_loan_slots_ = 0;
        for (int s = 0; s < avail_slots; ++s) {
            if (slots_[static_cast<size_t>(s)].m >= 0) {
                if (s < pool_cap_) ++active_pool_slots_;
                else ++active_loan_slots_;
            }
        }
        sync_ptrs(stream);
    }

    int n_managed_ = 0;
    int total_moe_layers_ = 0;
    int whole_vram_layers_ = 0;
    int total_managed_experts_ = 0;
    int pool_cap_ = 0;
    int loan_cap_ = 0;
    int active_pool_slots_ = 0;
    int active_loan_slots_ = 0;
    size_t slot_stride_ = 0;
    size_t stage_bytes_ = 0;

    uint8_t* pool_dev_ = nullptr;
    uint8_t* stage_dev_ = nullptr;
    uint32_t* d_hits_all_ = nullptr;
    uint32_t* h_hits_all_ = nullptr;
    uint32_t** d_hits_ptrs_ = nullptr;

    bool loan_allowed_ = true;
    bool loan_active_ = false;
    bool single_layer_stage_loan_ = false;
    bool all_fit_on_loan_ = false;
    bool in_decode_ = false;
    bool prefill_hits_pending_ = false;

    std::vector<ManagedLayer> layers_;
    std::vector<SlotOwner> slots_;

    int committed_tokens_ = 0;
    uint64_t total_lookups_ = 0;
    uint64_t vram_hits_ = 0;
    uint64_t total_promotions_ = 0;
};

struct StepArgsPinned {
    int32_t argmax[kMaxVerify];
};

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// GpuModel::Impl
// ---------------------------------------------------------------------------------------------------------------
struct GpuModel::Impl {
    struct LayerGpu {
        bool is_moe = false;
        int managed_idx = -1;  // >= 0 if pinned/cached MoE layer, -1 if dense or whole-VRAM MoE

        // Attention (VRAM)
        float* attn_norm = nullptr;
        bool qkvg_fused_q8 = false;
        uint8_t* qkvg = nullptr;  // fused Q[4096] | K[256] | V[256] | attn_gate[4096] (when all 4 are Q8_0)
        QuantMat wq, wk, wv, wgate;  // used when qkvg_fused_q8 == false
        QuantMat wo;

        // FFN norm (VRAM)
        float* ffn_norm = nullptr;

        // Dense lead FFN (VRAM)
        bool ffn_gu_fused_q8 = false;
        uint8_t* ffn_gu = nullptr;  // fused gate[8192] | up[8192] (when both are Q8_0)
        QuantMat ffn_gate, ffn_up;
        QuantMat ffn_down;

        // MoE router & shared expert (VRAM)
        float* ffn_gate_inp = nullptr;  // [160, 2048] FP32
        float* exp_probs_b = nullptr;   // [160] FP32 (optional)
        bool sh_gu_fused_q8 = false;
        uint8_t* sh_gu = nullptr;       // fused sh_gate[512] | sh_up[512] (when both are Q8_0)
        QuantMat sh_gate, sh_up;
        QuantMat sh_down;

        // Per-layer MoE expert quant metadata
        uint32_t exp_gate_type = 0, exp_up_type = 0, exp_dn_type = 0;
        size_t exp_gate_rb = 0, exp_up_rb = 0, exp_dn_rb = 0;
        size_t exp_gate_slice = 0, exp_up_slice = 0, exp_dn_slice = 0;
        size_t exp_one_bytes = 0;     // gate_slice + up_slice + dn_slice
        size_t exp_slot_bytes = 0;    // aligned [gate | up | dn] slot bytes
        size_t exp_layer_bytes = 0;   // kNExp * exp_one_bytes
        bool exp_all_q8 = false;
        bool exp_is_pageable = false;

        // Whole-VRAM MoE experts (contiguous allocation)
        uint8_t* d_exps = nullptr;
        const uint8_t* d_gate_exps = nullptr;
        const uint8_t* d_up_exps = nullptr;
        const uint8_t* d_dn_exps = nullptr;

        // Spilled host MoE experts (pinned UVA or pageable fallback)
        uint8_t* pinned_host = nullptr;
        uint8_t* pinned_uva = nullptr;
    };

    slender::mcpm5::Mcpm5Hparams hp;
    int vocab = 0;
    int max_context = 32768;
    int max_cols = 512;
    int spec_max = 1;
    int pos = 0;

    // Device capability flags
    bool has_sm80_tc = true;
    bool no_tensor_cores = false;
    bool all_pure_q8 = true;
    bool need_cublas_fp16 = false;
    bool any_pageable = false;

    // Streams & events
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t ev_copied = nullptr;
    cudaEvent_t ev_consumed = nullptr;
    bool copy_in_flight = false;
    int staged_layer = -1;

    // cuBLAS handle & FP16 dequant scratch (allocated only when !has_sm80_tc || !all_pure_q8)
    cublasHandle_t cublas = nullptr;
    uint16_t* d_f16_act = nullptr;      // [max_cols][kNFFDense] FP16
    uint16_t* d_f16_w_tile = nullptr;   // bounded FP16 weight dequant tile (16 MiB on <=4.5G, 32 MiB on >4.5G)
    int64_t f16_w_tile_elems = 0;
    int32_t* h_moe_bounds = nullptr;    // pinned [kNExp + 1] for FP16 cuBLAS MoE prefill

    // Host-mapped embedding (0 MiB VRAM) + optional pageable fallback
    uint32_t tok_embd_type = kGgmlTypeQ8_0;
    size_t tok_embd_row_bytes = 0;
    uint8_t* h_tok_embd = nullptr;
    uint8_t* d_tok_embd_uva = nullptr;
    uint8_t* d_tok_embd_stage = nullptr;
    bool tok_embd_pageable = false;
    size_t host_embd_bytes = 0;

    // Output norm & head (VRAM)
    float* d_output_norm = nullptr;
    QuantMat output_mat;

    // Layers
    std::vector<LayerGpu> layers;
    std::vector<int> pinned_layers;
    int n_vram_whole = 0;
    int n_pinned = 0;
    int n_pageable = 0;

    // Max expert geometry across layers (supports mixed-layer quants in shared pool/stage!)
    size_t max_slot_stride = 0;
    size_t max_layer_exp_bytes = 0;

    // Staging slab & permanent VRAM expert pool
    uint8_t* stage_dev = nullptr;
    size_t stage_bytes = 0;
    uint8_t* pool_dev = nullptr;
    int pool_cap = 0;

    // Pageable-host-fallback transient staging buffers (allocated ONLY when any_pageable == true)
    uint8_t* d_pageable_exp_stage = nullptr;  // kTopK * max_slot_stride (decode) / 1 slot (prefill without stage_dev)
    const uint8_t** d_pageable_gate_ptrs = nullptr;
    const uint8_t** d_pageable_up_ptrs = nullptr;
    const uint8_t** d_pageable_dn_ptrs = nullptr;
    int32_t* h_pageable_ids = nullptr;
    std::vector<const uint8_t*> h_tmp_gate_ptrs;
    std::vector<const uint8_t*> h_tmp_up_ptrs;
    std::vector<const uint8_t*> h_tmp_dn_ptrs;

    // KV Cache (single contiguous VRAM slab)
    uint8_t* kv_slab = nullptr;
    std::vector<uint8_t*> k_cache;
    std::vector<uint8_t*> v_cache;

    // Persistent workspace buffers (VRAM)
    float* d_cur = nullptr;
    float* d_norm = nullptr;
    uint8_t* d_q8_act = nullptr;
    uint8_t* d_q8_1 = nullptr;
    uint8_t* d_q8_1_ff = nullptr;
    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
    float* d_logits = nullptr;
    int32_t* d_argmax = nullptr;
    int32_t* d_toks = nullptr;
    int32_t* d_toks_prefill = nullptr;
    int d_toks_prefill_cap = 0;
    int32_t* d_pos0 = nullptr;
    void* d_flash_partial = nullptr;
    int32_t* d_verify_ids_all = nullptr;

    // Phase-shared union slab
    uint8_t* d_phase_slab = nullptr;
    float* d_q = nullptr;
    float* d_k = nullptr;
    float* d_v = nullptr;
    float* d_gate = nullptr;
    float* d_attn = nullptr;
    float* d_ffn_g = nullptr;
    float* d_ffn_u = nullptr;
    float* d_sh_g = nullptr;
    float* d_sh_u = nullptr;
    float* d_shared_out = nullptr;
    void* d_moe_scratch = nullptr;
    size_t moe_prefill_scratch_sz = 0;
    size_t moe_decode_scratch_sz = 0;

    // Pinned host staging for step scalar D2H readback
    StepArgsPinned* h_step_args = nullptr;

    // Hot-expert cache
    Mcpm5ExpertCache expert_cache;

    // DSpark speculative drafter
    std::unique_ptr<Mcpm5Dspark> dspark;
    bool spec_on = false;
    float* d_taps_slab = nullptr;
    float* d_taps[Mcpm5Dspark::kNumTaps] = {};
    int tap_slot_of_layer[64] = {};

    // CUDA Graph cache: indexed by [M (1..8)][bucket (0..7)]
    bool no_graph = false;
    cudaGraphExec_t graph_execs[kMaxVerify + 1][kMaxBuckets] = {};
    uint64_t graph_captures = 0;
    uint64_t graph_replays = 0;
    uint64_t eager_steps = 0;

    // Speculative decode policy & stats
    float spec_ema_match = 3.0f;
    uint64_t spec_steps = 0;
    uint64_t spec_drafted = 0;
    uint64_t spec_accepted = 0;
    double spec_draft_ms = 0.0;
    double spec_verify_ms = 0.0;
    double spec_commit_ms = 0.0;

    // Memory accounting
    size_t vram_dense = 0;
    size_t vram_kv = 0;
    size_t vram_ws = 0;
    size_t vram_dspark = 0;
    size_t vram_experts = 0;
    size_t vram_stage = 0;
    size_t vram_pool = 0;

    ~Impl() {
        if (stream) cudaStreamSynchronize(stream);
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        for (int m = 0; m <= kMaxVerify; ++m) {
            for (int b = 0; b < kMaxBuckets; ++b) {
                if (graph_execs[m][b]) {
                    cudaGraphExecDestroy(graph_execs[m][b]);
                    graph_execs[m][b] = nullptr;
                }
            }
        }
        expert_cache.close();
        if (dspark) {
            dspark->close();
            dspark.reset();
        }
        if (d_taps_slab) cudaFree(d_taps_slab);
        if (h_step_args) cudaFreeHost(h_step_args);
        if (h_moe_bounds) cudaFreeHost(h_moe_bounds);
        if (h_pageable_ids) cudaFreeHost(h_pageable_ids);
        if (d_pageable_gate_ptrs) cudaFree(d_pageable_gate_ptrs);
        if (d_pageable_up_ptrs) cudaFree(d_pageable_up_ptrs);
        if (d_pageable_dn_ptrs) cudaFree(d_pageable_dn_ptrs);
        if (d_pageable_exp_stage) cudaFree(d_pageable_exp_stage);
        if (d_f16_w_tile) cudaFree(d_f16_w_tile);
        if (d_f16_act) cudaFree(d_f16_act);
        if (cublas) cublasDestroy(cublas);
        if (d_phase_slab) cudaFree(d_phase_slab);
        if (d_verify_ids_all) cudaFree(d_verify_ids_all);
        if (d_flash_partial) cudaFree(d_flash_partial);
        if (d_pos0) cudaFree(d_pos0);
        if (d_toks_prefill) cudaFree(d_toks_prefill);
        if (d_toks) cudaFree(d_toks);
        if (d_argmax) cudaFree(d_argmax);
        if (d_logits) cudaFree(d_logits);
        if (d_wts) cudaFree(d_wts);
        if (d_ids) cudaFree(d_ids);
        if (d_q8_1_ff) cudaFree(d_q8_1_ff);
        if (d_q8_1) cudaFree(d_q8_1);
        if (d_q8_act) cudaFree(d_q8_act);
        if (d_norm) cudaFree(d_norm);
        if (d_cur) cudaFree(d_cur);
        if (kv_slab) cudaFree(kv_slab);
        if (pool_dev) cudaFree(pool_dev);
        if (stage_dev) cudaFree(stage_dev);
        for (LayerGpu& L : layers) {
            if (L.attn_norm) cudaFree(L.attn_norm);
            if (L.qkvg) cudaFree(L.qkvg);
            if (L.wq.dev) cudaFree(L.wq.dev);
            if (L.wk.dev) cudaFree(L.wk.dev);
            if (L.wv.dev) cudaFree(L.wv.dev);
            if (L.wgate.dev) cudaFree(L.wgate.dev);
            if (L.wo.dev) cudaFree(L.wo.dev);
            if (L.ffn_norm) cudaFree(L.ffn_norm);
            if (L.ffn_gu) cudaFree(L.ffn_gu);
            if (L.ffn_gate.dev) cudaFree(L.ffn_gate.dev);
            if (L.ffn_up.dev) cudaFree(L.ffn_up.dev);
            if (L.ffn_down.dev) cudaFree(L.ffn_down.dev);
            if (L.ffn_gate_inp) cudaFree(L.ffn_gate_inp);
            if (L.exp_probs_b) cudaFree(L.exp_probs_b);
            if (L.sh_gu) cudaFree(L.sh_gu);
            if (L.sh_gate.dev) cudaFree(L.sh_gate.dev);
            if (L.sh_up.dev) cudaFree(L.sh_up.dev);
            if (L.sh_down.dev) cudaFree(L.sh_down.dev);
            if (L.d_exps) cudaFree(L.d_exps);
            if (L.pinned_host) {
                if (L.exp_is_pageable) delete[] L.pinned_host;
                else cudaFreeHost(L.pinned_host);
            }
        }
        if (output_mat.dev) cudaFree(output_mat.dev);
        if (d_output_norm) cudaFree(d_output_norm);
        if (d_tok_embd_stage) cudaFree(d_tok_embd_stage);
        if (h_tok_embd) {
            if (tok_embd_pageable) delete[] h_tok_embd;
            else cudaFreeHost(h_tok_embd);
        }
        if (ev_consumed) cudaEventDestroy(ev_consumed);
        if (ev_copied) cudaEventDestroy(ev_copied);
        if (copy_stream) cudaStreamDestroy(copy_stream);
        if (stream) cudaStreamDestroy(stream);
    }

    // cuBLAS FP16 GEMM: Y[T, N] (FP32, stride ldy) = X_f16[T, K] * W_f16[N, K]^T
    void cublas_f16_gemm(const uint16_t* X_f16, const uint16_t* W_f16, float* Y,
                         int T, int N, int K, int ldy) {
        if (T <= 0 || N <= 0 || K <= 0) return;
        const float alpha = 1.0f;
        const float beta = 0.0f;
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, T, K, &alpha,
            W_f16, CUDA_R_16F, K,
            X_f16, CUDA_R_16F, K,
            &beta,
            Y, CUDA_R_32F, ldy,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st == CUBLAS_STATUS_INTERNAL_ERROR) {
            st = cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                N, T, K, &alpha,
                W_f16, CUDA_R_16F, K,
                X_f16, CUDA_R_16F, K,
                &beta,
                Y, CUDA_R_32F, ldy,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_ALGO2);
        }
        if (st != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "mcpm5gpu: cublasGemmEx f16 failed (status=%d, T=%d N=%d K=%d)\n",
                         static_cast<int>(st), T, N, K);
            std::exit(1);
        }
    }

    // Tiled dequant-to-FP16 + cuBLAS FP16 GEMM for any quantized weight matrix W[N, K]
    void prefill_gemm_any(uint32_t w_type, const uint8_t* w_dev, size_t w_rb,
                          const uint16_t* X_f16, float* Y, int T, int N, int K) {
        if (T <= 0 || N <= 0 || K <= 0) return;
        if (w_type == kGgmlTypeF16) {
            cublas_f16_gemm(X_f16, reinterpret_cast<const uint16_t*>(w_dev), Y, T, N, K, N);
            return;
        }
        int max_rows = static_cast<int>(f16_w_tile_elems / static_cast<int64_t>(K));
        if (max_rows > 16) max_rows &= ~15;
        if (max_rows < 1) max_rows = 1;
        for (int n0 = 0; n0 < N; n0 += max_rows) {
            const int cn = (N - n0 < max_rows) ? (N - n0) : max_rows;
            dequant_to_f16_any(w_type, w_dev + static_cast<size_t>(n0) * w_rb,
                               static_cast<int64_t>(cn) * static_cast<int64_t>(K), d_f16_w_tile, stream);
            cublas_f16_gemm(X_f16, d_f16_w_tile, Y + n0, T, cn, K, N);
        }
    }

    // Embed `n_rows` tokens from either UVA host-mapped table or pageable fallback
    void run_embed_rows(const int32_t* d_tok_ids, const int32_t* h_tok_ids_opt, int n_rows) {
        if (!tok_embd_pageable) {
            embed_rows_any(tok_embd_type, tok_embd_row_bytes, d_tok_embd_uva, d_tok_ids, d_cur, n_rows, kNE, stream);
            return;
        }
        // Pageable embedding fallback: copy only the `n_rows` requested rows to tiny device staging buffer.
        std::vector<int32_t> h_ids;
        const int32_t* ids_ptr = h_tok_ids_opt;
        if (ids_ptr == nullptr) {
            h_ids.resize(static_cast<size_t>(n_rows));
            CK(cudaMemcpyAsync(h_ids.data(), d_tok_ids, static_cast<size_t>(n_rows) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
            CK(cudaStreamSynchronize(stream));
            ids_ptr = h_ids.data();
        }
        for (int i = 0; i < n_rows; ++i) {
            const int32_t tok = clamp_tok(ids_ptr[i]);
            CK(cudaMemcpyAsync(d_tok_embd_stage + static_cast<size_t>(i) * tok_embd_row_bytes,
                               h_tok_embd + static_cast<size_t>(tok) * tok_embd_row_bytes,
                               tok_embd_row_bytes, cudaMemcpyHostToDevice, stream));
        }
        dequant_to_f32_any(tok_embd_type, d_tok_embd_stage, static_cast<int64_t>(n_rows) * kNE, d_cur, stream);
    }

    /// Executes the full 28-layer decode/verify forward + LM head + argmax + optional DSpark taps
    /// using device-resident `d_toks[0..M-1]` and `d_pos0` (100% CUDA-graph-capturable when !any_pageable).
    void forward_decode_verify_body(int M, int n_splits, bool verify_mode) {
        run_embed_rows(d_toks, nullptr, M);

        for (int l = 0; l < hp.n_layer; ++l) {
            const LayerGpu& L = layers[static_cast<size_t>(l)];

            // 1. Attention: RMSNorm -> Q8_1 (and optional F32 if float weights) -> Q/K/V/Gate -> RoPE+KV -> FlashDecode -> Wo
            const bool attn_needs_f32 = !L.qkvg_fused_q8 &&
                                        (is_float_quant(L.wq.type) || is_float_quant(L.wk.type) ||
                                         is_float_quant(L.wv.type) || is_float_quant(L.wgate.type));
            rmsnorm_f32_q8_1(d_cur, L.attn_norm, attn_needs_f32 ? d_norm : nullptr, d_q8_1, M, kNE, hp.rms_eps, stream);
            if (L.qkvg_fused_q8) {
                const OutSeg qkvg_segs[4] = {
                    {d_q,    0,                 kNQ},
                    {d_k,    kNQ,               kNKV},
                    {d_v,    kNQ + kNKV,        kNKV},
                    {d_gate, kNQ + kNKV + kNKV, kNQ},
                };
                gemv_q8_multi_segs(L.qkvg, d_q8_1, qkvg_segs, 4, kNQ + kNKV + kNKV + kNQ, kNE, M, stream);
            } else {
                const float* xf = attn_needs_f32 ? d_norm : nullptr;
                gemv_any_multi(L.wq.type, L.wq.dev, L.wq.row_bytes, d_q8_1, xf, d_q, kNQ, kNE, M, stream);
                gemv_any_multi(L.wk.type, L.wk.dev, L.wk.row_bytes, d_q8_1, xf, d_k, kNKV, kNE, M, stream);
                gemv_any_multi(L.wv.type, L.wv.dev, L.wv.row_bytes, d_q8_1, xf, d_v, kNKV, kNE, M, stream);
                gemv_any_multi(L.wgate.type, L.wgate.dev, L.wgate.row_bytes, d_q8_1, xf, d_gate, kNQ, kNE, M, stream);
            }
            neox_rope_kv_store_q8(d_q, d_k, d_v, k_cache[static_cast<size_t>(l)], v_cache[static_cast<size_t>(l)],
                                  M, 0, d_pos0, hp.rope_theta, stream);
            const bool wo_f32 = is_float_quant(L.wo.type);
            gqa_flash_decode_q8(d_q, k_cache[static_cast<size_t>(l)], v_cache[static_cast<size_t>(l)],
                                d_gate, wo_f32 ? d_attn : nullptr, d_q8_1,
                                n_splits > 1 ? d_flash_partial : nullptr,
                                M, 0, d_pos0, n_splits, stream);
            gemv_any_multi(L.wo.type, L.wo.dev, L.wo.row_bytes, d_q8_1, wo_f32 ? d_attn : nullptr,
                           d_norm, kNE, kNQ, M, stream);
            add_inplace(d_cur, d_norm, M * kNE, stream);

            // 2. FFN (Dense lead layer 0 vs MoE layers 1..27)
            if (!L.is_moe) {
                const bool gu_f32 = !L.ffn_gu_fused_q8 &&
                                    (is_float_quant(L.ffn_gate.type) || is_float_quant(L.ffn_up.type));
                rmsnorm_f32_q8_1(d_cur, L.ffn_norm, gu_f32 ? d_norm : nullptr, d_q8_1, M, kNE, hp.rms_eps, stream);
                if (L.ffn_gu_fused_q8) {
                    const OutSeg gu_segs[2] = {
                        {d_ffn_g, 0,         kNFFDense},
                        {d_ffn_u, kNFFDense, kNFFDense},
                    };
                    gemv_q8_multi_segs(L.ffn_gu, d_q8_1, gu_segs, 2, 2 * kNFFDense, kNE, M, stream);
                } else {
                    const float* xf = gu_f32 ? d_norm : nullptr;
                    gemv_any_multi(L.ffn_gate.type, L.ffn_gate.dev, L.ffn_gate.row_bytes, d_q8_1, xf, d_ffn_g, kNFFDense, kNE, M, stream);
                    gemv_any_multi(L.ffn_up.type, L.ffn_up.dev, L.ffn_up.row_bytes, d_q8_1, xf, d_ffn_u, kNFFDense, kNE, M, stream);
                }
                if (is_float_quant(L.ffn_down.type)) {
                    swiglu_mul(d_ffn_g, d_ffn_u, d_ffn_g, M * kNFFDense, stream);
                    gemv_any_multi(L.ffn_down.type, L.ffn_down.dev, L.ffn_down.row_bytes, d_q8_1_ff, d_ffn_g,
                                   d_norm, kNE, kNFFDense, M, stream);
                } else {
                    swiglu_mul_q8_1(d_ffn_g, d_ffn_u, d_q8_1_ff, M, kNFFDense, stream);
                    gemv_any_multi(L.ffn_down.type, L.ffn_down.dev, L.ffn_down.row_bytes, d_q8_1_ff, nullptr,
                                   d_norm, kNE, kNFFDense, M, stream);
                }
                add_inplace(d_cur, d_norm, M * kNE, stream);
            } else {
                rmsnorm_f32_q8_1(d_cur, L.ffn_norm, d_norm, d_q8_1, M, kNE, hp.rms_eps, stream);
                int32_t* ids_dst = (verify_mode && L.managed_idx >= 0)
                                       ? (d_verify_ids_all + static_cast<size_t>(L.managed_idx) * (kMaxVerify * kTopK))
                                       : d_ids;
                router_sigmoid_topk16(d_norm, L.ffn_gate_inp, L.exp_probs_b, ids_dst, d_wts,
                                      M, kNExp, kTopK, hp.expert_weights_scale, hp.expert_weights_norm, stream);

                // Shared expert
                if (L.sh_gu_fused_q8) {
                    const OutSeg sh_segs[2] = {
                        {d_sh_g, 0,       kNFFExp},
                        {d_sh_u, kNFFExp, kNFFExp},
                    };
                    gemv_q8_multi_segs(L.sh_gu, d_q8_1, sh_segs, 2, 2 * kNFFExp, kNE, M, stream);
                } else {
                    gemv_any_multi(L.sh_gate.type, L.sh_gate.dev, L.sh_gate.row_bytes, d_q8_1, d_norm, d_sh_g, kNFFExp, kNE, M, stream);
                    gemv_any_multi(L.sh_up.type, L.sh_up.dev, L.sh_up.row_bytes, d_q8_1, d_norm, d_sh_u, kNFFExp, kNE, M, stream);
                }
                if (is_float_quant(L.sh_down.type)) {
                    swiglu_mul(d_sh_g, d_sh_u, d_sh_g, M * kNFFExp, stream);
                    gemv_any_multi(L.sh_down.type, L.sh_down.dev, L.sh_down.row_bytes, d_q8_1_ff, d_sh_g,
                                   d_shared_out, kNE, kNFFExp, M, stream);
                } else {
                    swiglu_mul_q8_1(d_sh_g, d_sh_u, d_q8_1_ff, M, kNFFExp, stream);
                    gemv_any_multi(L.sh_down.type, L.sh_down.dev, L.sh_down.row_bytes, d_q8_1_ff, nullptr,
                                   d_shared_out, kNE, kNFFExp, M, stream);
                }

                // Routed MoE + fused shared_out + residual add into d_cur.
                if (L.managed_idx >= 0) {
                    uint32_t* hits_arg = verify_mode ? nullptr : expert_cache.hits_dev(L.managed_idx);
                    if (!L.exp_is_pageable) {
                        moe_any_decode_verify(L.exp_gate_type, L.exp_gate_rb,
                                              expert_cache.gate_ptrs(L.managed_idx), nullptr, 0,
                                              L.exp_up_type, L.exp_up_rb,
                                              expert_cache.up_ptrs(L.managed_idx), nullptr, 0,
                                              L.exp_dn_type, L.exp_dn_rb,
                                              expert_cache.dn_ptrs(L.managed_idx), nullptr, 0,
                                              ids_dst, d_wts, d_q8_1,
                                              d_shared_out, d_cur, d_cur,
                                              hits_arg, d_moe_scratch, moe_decode_scratch_sz,
                                              M, stream);
                    } else {
                        // Pageable host RAM fallback (WDDM pin limit reached): stage only cold active experts.
                        const int n_jobs = M * kTopK;
                        CK(cudaMemcpyAsync(h_pageable_ids, ids_dst, static_cast<size_t>(n_jobs) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream));
                        CK(cudaStreamSynchronize(stream));
                        for (int e = 0; e < kNExp; ++e) {
                            h_tmp_gate_ptrs[static_cast<size_t>(e)] = expert_cache.gpu_gate_ptr(L.managed_idx, e);
                            h_tmp_up_ptrs[static_cast<size_t>(e)]   = expert_cache.gpu_up_ptr(L.managed_idx, e);
                            h_tmp_dn_ptrs[static_cast<size_t>(e)]   = expert_cache.gpu_dn_ptr(L.managed_idx, e);
                        }
                        int stage_slot = 0;
                        const size_t up_off = align256(L.exp_gate_slice);
                        const size_t dn_off = align256(up_off + L.exp_up_slice);
                        for (int j = 0; j < n_jobs; ++j) {
                            const int e = h_pageable_ids[j];
                            if (e < 0 || e >= kNExp) continue;
                            if (h_tmp_gate_ptrs[static_cast<size_t>(e)] != nullptr) continue;  // already in VRAM or staged
                            uint8_t* dst = d_pageable_exp_stage + static_cast<size_t>(stage_slot++) * max_slot_stride;
                            CK(cudaMemcpyAsync(dst, expert_cache.host_gate_ptr(L.managed_idx, e), L.exp_gate_slice, cudaMemcpyHostToDevice, stream));
                            CK(cudaMemcpyAsync(dst + up_off, expert_cache.host_up_ptr(L.managed_idx, e), L.exp_up_slice, cudaMemcpyHostToDevice, stream));
                            CK(cudaMemcpyAsync(dst + dn_off, expert_cache.host_dn_ptr(L.managed_idx, e), L.exp_dn_slice, cudaMemcpyHostToDevice, stream));
                            h_tmp_gate_ptrs[static_cast<size_t>(e)] = dst;
                            h_tmp_up_ptrs[static_cast<size_t>(e)]   = dst + up_off;
                            h_tmp_dn_ptrs[static_cast<size_t>(e)]   = dst + dn_off;
                        }
                        const size_t pt_b = static_cast<size_t>(kNExp) * sizeof(const uint8_t*);
                        CK(cudaMemcpyAsync(d_pageable_gate_ptrs, h_tmp_gate_ptrs.data(), pt_b, cudaMemcpyHostToDevice, stream));
                        CK(cudaMemcpyAsync(d_pageable_up_ptrs, h_tmp_up_ptrs.data(), pt_b, cudaMemcpyHostToDevice, stream));
                        CK(cudaMemcpyAsync(d_pageable_dn_ptrs, h_tmp_dn_ptrs.data(), pt_b, cudaMemcpyHostToDevice, stream));
                        moe_any_decode_verify(L.exp_gate_type, L.exp_gate_rb,
                                              d_pageable_gate_ptrs, nullptr, 0,
                                              L.exp_up_type, L.exp_up_rb,
                                              d_pageable_up_ptrs, nullptr, 0,
                                              L.exp_dn_type, L.exp_dn_rb,
                                              d_pageable_dn_ptrs, nullptr, 0,
                                              ids_dst, d_wts, d_q8_1,
                                              d_shared_out, d_cur, d_cur,
                                              hits_arg, d_moe_scratch, moe_decode_scratch_sz,
                                              M, stream);
                    }
                } else {
                    moe_any_decode_verify(L.exp_gate_type, L.exp_gate_rb,
                                          nullptr, L.d_gate_exps, L.exp_gate_slice,
                                          L.exp_up_type, L.exp_up_rb,
                                          nullptr, L.d_up_exps, L.exp_up_slice,
                                          L.exp_dn_type, L.exp_dn_rb,
                                          nullptr, L.d_dn_exps, L.exp_dn_slice,
                                          ids_dst, d_wts, d_q8_1,
                                          d_shared_out, d_cur, d_cur,
                                          nullptr, d_moe_scratch, moe_decode_scratch_sz,
                                          M, stream);
                }
            }

            // 3. DSpark tap capture (0-based target layer outputs [1, 7, 13, 19, 25]).
            if (spec_on) {
                const int ti = tap_slot_of_layer[l];
                if (ti >= 0) {
                    CK(cudaMemcpyAsync(d_taps[ti], d_cur, static_cast<size_t>(M) * kNE * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
                }
            }
        }

        // 4. Final norm + LM head + deterministic argmax.
        const bool out_f32 = is_float_quant(output_mat.type);
        rmsnorm_f32_q8_1(d_cur, d_output_norm, out_f32 ? d_norm : nullptr, d_q8_1, M, kNE, hp.rms_eps, stream);
        gemv_any_multi(output_mat.type, output_mat.dev, output_mat.row_bytes, d_q8_1,
                       out_f32 ? d_norm : nullptr, d_logits, vocab, kNE, M, stream);
        argmax_rows(d_logits, d_argmax, M, vocab, stream);
    }

    // Multi-quant & sm_75 (non-TC) grouped MoE prefill via FP16 tile dequant + cuBLAS FP16 GEMM.
    void run_moe_prefill_fp16(const LayerGpu& L, int sub, const uint8_t* staged_base) {
        // Fast dp4a path for tiny prefill chunks (sub <= 8) when experts are GPU-accessible.
        if (sub <= kMaxVerify && (!L.exp_is_pageable || staged_base != nullptr)) {
            quantize_q8_1(d_norm, d_q8_1, sub, kNE, stream);
            if (staged_base != nullptr) {
                const size_t g_all = static_cast<size_t>(kNExp) * L.exp_gate_slice;
                const size_t u_all = static_cast<size_t>(kNExp) * L.exp_up_slice;
                moe_any_decode_verify(L.exp_gate_type, L.exp_gate_rb, nullptr, staged_base, L.exp_gate_slice,
                                      L.exp_up_type, L.exp_up_rb, nullptr, staged_base + g_all, L.exp_up_slice,
                                      L.exp_dn_type, L.exp_dn_rb, nullptr, staged_base + g_all + u_all, L.exp_dn_slice,
                                      d_ids, d_wts, d_q8_1, d_shared_out, d_cur, d_cur,
                                      nullptr, d_moe_scratch, moe_decode_scratch_sz, sub, stream);
            } else if (L.managed_idx >= 0) {
                moe_any_decode_verify(L.exp_gate_type, L.exp_gate_rb, expert_cache.gate_ptrs(L.managed_idx), nullptr, 0,
                                      L.exp_up_type, L.exp_up_rb, expert_cache.up_ptrs(L.managed_idx), nullptr, 0,
                                      L.exp_dn_type, L.exp_dn_rb, expert_cache.dn_ptrs(L.managed_idx), nullptr, 0,
                                      d_ids, d_wts, d_q8_1, d_shared_out, d_cur, d_cur,
                                      nullptr, d_moe_scratch, moe_decode_scratch_sz, sub, stream);
            } else {
                moe_any_decode_verify(L.exp_gate_type, L.exp_gate_rb, nullptr, L.d_gate_exps, L.exp_gate_slice,
                                      L.exp_up_type, L.exp_up_rb, nullptr, L.d_up_exps, L.exp_up_slice,
                                      L.exp_dn_type, L.exp_dn_rb, nullptr, L.d_dn_exps, L.exp_dn_slice,
                                      d_ids, d_wts, d_q8_1, d_shared_out, d_cur, d_cur,
                                      nullptr, d_moe_scratch, moe_decode_scratch_sz, sub, stream);
            }
            return;
        }

        const size_t n_jobs = static_cast<size_t>(sub) * kTopK;
        uint8_t* p = static_cast<uint8_t*>(d_moe_scratch);
        size_t off = 0;
        auto take = [&](size_t bytes) -> void* {
            void* r = p + off;
            off = align256(off + bytes);
            return r;
        };

        auto* bounds   = static_cast<int32_t*>(take(static_cast<size_t>(kNExp + 1) * sizeof(int32_t)));
        auto* tile_off = static_cast<int32_t*>(take(static_cast<size_t>(kNExp + 1) * sizeof(int32_t)));
        auto* tok_idx  = static_cast<int32_t*>(take(n_jobs * sizeof(int32_t)));
        auto* dst_ids  = static_cast<int32_t*>(take(n_jobs * sizeof(int32_t)));
        auto* parts_f16 = static_cast<uint16_t*>(take(n_jobs * kNE * sizeof(uint16_t)));
        auto* exp_x_f16 = static_cast<uint16_t*>(take(static_cast<size_t>(sub) * kNE * sizeof(uint16_t)));
        auto* exp_gu_f32 = static_cast<float*>(take(static_cast<size_t>(sub) * (2 * kNFFExp) * sizeof(float)));
        auto* exp_h_f16 = static_cast<uint16_t*>(take(static_cast<size_t>(sub) * kNFFExp * sizeof(uint16_t)));
        auto* exp_out_f32 = static_cast<float*>(take(static_cast<size_t>(sub) * kNE * sizeof(float)));

        moe_plan_160(d_ids, sub, bounds, tile_off, tok_idx, dst_ids, stream);
        f32_to_f16(d_norm, d_f16_act, static_cast<int64_t>(sub) * kNE, stream);
        CK(cudaMemcpyAsync(h_moe_bounds, bounds, static_cast<size_t>(kNExp + 1) * sizeof(int32_t),
                           cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));

        const size_t g_all = static_cast<size_t>(kNExp) * L.exp_gate_slice;
        const size_t u_all = static_cast<size_t>(kNExp) * L.exp_up_slice;
        const size_t up_slot_off = align256(L.exp_gate_slice);
        const size_t dn_slot_off = align256(up_slot_off + L.exp_up_slice);

        // d_f16_w_tile holds >= 8M halves (16 MiB); 1 expert Gate+Up = 2M halves (4 MiB), Down = 1M halves (2 MiB).
        uint16_t* w_g_f16 = d_f16_w_tile;
        uint16_t* w_u_f16 = d_f16_w_tile + static_cast<size_t>(kNFFExp) * kNE;

        for (int e = 0; e < kNExp; ++e) {
            const int b0 = h_moe_bounds[e];
            const int cnt = h_moe_bounds[e + 1] - b0;
            if (cnt <= 0) continue;

            const uint8_t* gp = nullptr;
            const uint8_t* up = nullptr;
            const uint8_t* dp = nullptr;
            if (staged_base != nullptr) {
                gp = staged_base + static_cast<size_t>(e) * L.exp_gate_slice;
                up = staged_base + g_all + static_cast<size_t>(e) * L.exp_up_slice;
                dp = staged_base + g_all + u_all + static_cast<size_t>(e) * L.exp_dn_slice;
            } else if (L.managed_idx < 0) {
                gp = L.d_gate_exps + static_cast<size_t>(e) * L.exp_gate_slice;
                up = L.d_up_exps + static_cast<size_t>(e) * L.exp_up_slice;
                dp = L.d_dn_exps + static_cast<size_t>(e) * L.exp_dn_slice;
            } else {
                gp = expert_cache.gpu_gate_ptr(L.managed_idx, e);
                up = expert_cache.gpu_up_ptr(L.managed_idx, e);
                dp = expert_cache.gpu_dn_ptr(L.managed_idx, e);
                if (gp == nullptr) {
                    // Pageable fallback without stage_dev: copy this 1 expert to transient device buffer.
                    uint8_t* dst = d_pageable_exp_stage;
                    CK(cudaMemcpyAsync(dst, expert_cache.host_gate_ptr(L.managed_idx, e), L.exp_gate_slice, cudaMemcpyHostToDevice, stream));
                    CK(cudaMemcpyAsync(dst + up_slot_off, expert_cache.host_up_ptr(L.managed_idx, e), L.exp_up_slice, cudaMemcpyHostToDevice, stream));
                    CK(cudaMemcpyAsync(dst + dn_slot_off, expert_cache.host_dn_ptr(L.managed_idx, e), L.exp_dn_slice, cudaMemcpyHostToDevice, stream));
                    gp = dst;
                    up = dst + up_slot_off;
                    dp = dst + dn_slot_off;
                }
            }

            moe_gather_f16_rows(d_f16_act, tok_idx, b0, cnt, kNE, exp_x_f16, stream);
            dequant_to_f16_any(L.exp_gate_type, gp, static_cast<int64_t>(kNFFExp) * kNE, w_g_f16, stream);
            dequant_to_f16_any(L.exp_up_type, up, static_cast<int64_t>(kNFFExp) * kNE, w_u_f16, stream);
            cublas_f16_gemm(exp_x_f16, w_g_f16, exp_gu_f32, cnt, 2 * kNFFExp, kNE, 2 * kNFFExp);
            moe_swiglu_split_to_f16(exp_gu_f32, exp_h_f16, cnt, kNFFExp, stream);
            dequant_to_f16_any(L.exp_dn_type, dp, static_cast<int64_t>(kNE) * kNFFExp, w_g_f16, stream);
            cublas_f16_gemm(exp_h_f16, w_g_f16, exp_out_f32, cnt, kNE, kNFFExp, kNE);
            moe_scatter_f32_to_f16_parts(exp_out_f32, dst_ids, b0, cnt, kNE, parts_f16, stream);
        }

        moe_combine_f16_rank16(parts_f16, d_wts, d_shared_out, d_cur, d_cur, sub, stream);
    }

    void run_decode_verify(int M, int bucket, bool verify_mode) {
        const int n_splits = splits_for_bucket(bucket);
        if (no_graph) {
            forward_decode_verify_body(M, n_splits, verify_mode);
            ++eager_steps;
            return;
        }
        cudaGraphExec_t& ex = graph_execs[M][bucket];
        if (ex == nullptr) {
            cudaGraph_t g = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                forward_decode_verify_body(M, n_splits, verify_mode);
                if (cudaStreamEndCapture(stream, &g) == cudaSuccess && g != nullptr) {
                    cudaGraphExec_t inst = nullptr;
                    if (cudaGraphInstantiate(&inst, g, nullptr, nullptr, 0) == cudaSuccess && inst != nullptr) {
                        ex = inst;
                        ++graph_captures;
                    }
                    cudaGraphDestroy(g);
                } else {
                    (void) cudaGetLastError();
                }
            } else {
                (void) cudaGetLastError();
            }
            if (ex == nullptr) {
                forward_decode_verify_body(M, n_splits, verify_mode);
                ++eager_steps;
                return;
            }
        }
        CK(cudaGraphLaunch(ex, stream));
        ++graph_replays;
    }

    int32_t clamp_tok(int32_t tok) const {
        if (tok >= 0 && tok < vocab) return tok;
        int32_t r = tok % vocab;
        return r < 0 ? r + vocab : r;
    }

    int32_t step_internal(int32_t tok, int pos_arg, float* logits_out, bool sync_argmax) {
        expert_cache.begin_decode(stream, staged_layer, copy_in_flight, ev_copied);
        const int32_t h_tok = clamp_tok(tok);
        const int32_t h_pos0 = pos_arg;
        CK(cudaMemcpyAsync(d_toks, &h_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(d_pos0, &h_pos0, sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        const int bucket = bucket_index_for(static_cast<int64_t>(pos_arg) + 1);
        run_decode_verify(/*M=*/1, bucket, /*verify_mode=*/false);

        if (logits_out != nullptr) {
            CK(cudaMemcpyAsync(logits_out, d_logits, static_cast<size_t>(vocab) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
        if (sync_argmax) {
            CK(cudaMemcpyAsync(&h_step_args->argmax[0], d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        }
        if (spec_on) {
            const float* tp[Mcpm5Dspark::kNumTaps] = {d_taps[0], d_taps[1], d_taps[2], d_taps[3], d_taps[4]};
            dspark->commit_context(tp, 1, pos_arg, stream);
        }
        expert_cache.on_committed_tokens(1, stream);
        if (logits_out != nullptr || sync_argmax) {
            CK(cudaStreamSynchronize(stream));
        }
        pos = pos_arg + 1;
        return sync_argmax ? h_step_args->argmax[0] : -1;
    }
};

// ---------------------------------------------------------------------------------------------------------------
// GpuModel Public API
// ---------------------------------------------------------------------------------------------------------------
GpuModel::GpuModel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GpuModel::~GpuModel() = default;

std::unique_ptr<GpuModel> GpuModel::open(const slender::mcpm5::Mcpm5Model& host, const GpuOptions& opt,
                                         std::string& err) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        err = "no CUDA device available";
        return nullptr;
    }

    // Enable host-mapped memory before context allocations (ignore if context already active).
    (void) cudaSetDeviceFlags(cudaDeviceMapHost);
    (void) cudaGetLastError();

    const slender::mcpm5::Mcpm5Hparams& hp = host.hp;
    if (hp.n_layer != 28 || hp.n_layer_dense_lead != 1 || hp.n_embd != kNE ||
        hp.n_head != kNH || hp.n_head_kv != kNKVH || hp.head_dim != kHD || hp.n_rot != kHD ||
        hp.n_ff_dense != kNFFDense || hp.n_ff_exp != kNFFExp || hp.n_exp != kNExp ||
        hp.n_exp_used != kTopK || hp.n_exp_shared != 1 || hp.vocab_size <= 0 ||
        static_cast<int>(host.layers.size()) != hp.n_layer) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "minicpm5_gpu: unsupported hparams (L=%d dense=%d ne=%d nh=%d nkv=%d hd=%d ff=%d ffe=%d exp=%d k=%d sh=%d vocab=%d)",
                      hp.n_layer, hp.n_layer_dense_lead, hp.n_embd, hp.n_head, hp.n_head_kv, hp.head_dim,
                      hp.n_ff_dense, hp.n_ff_exp, hp.n_exp, hp.n_exp_used, hp.n_exp_shared, hp.vocab_size);
        err = buf;
        return nullptr;
    }

    auto impl = std::make_unique<Impl>();
    impl->hp = hp;
    impl->vocab = hp.vocab_size;
    impl->max_context = (std::max)(64, opt.max_context);
    impl->spec_max = (std::max)(1, (std::min)(kMaxVerify, opt.spec_max));
    impl->no_graph = env_flag_on("SLENDER_MCPM5_NO_GRAPH");
    impl->has_sm80_tc = mcpm5_device_has_sm80_tc();
    impl->no_tensor_cores = mcpm5_device_no_tensor_cores();
    for (int i = 0; i < 64; ++i) impl->tap_slot_of_layer[i] = -1;

    // Pre-load CUDA modules & dynamic SMEM attributes before any capture.
    mcpm5_kernels_warmup();
    mcpm5_attn_prompt_warmup();

    if (!try_cuda(cudaStreamCreateWithFlags(&impl->stream, cudaStreamNonBlocking), "stream", err)) return nullptr;
    if (!try_cuda(cudaStreamCreateWithFlags(&impl->copy_stream, cudaStreamNonBlocking), "copy_stream", err)) return nullptr;
    if (!try_cuda(cudaEventCreateWithFlags(&impl->ev_copied, cudaEventDisableTiming), "ev_copied", err)) return nullptr;
    if (!try_cuda(cudaEventCreateWithFlags(&impl->ev_consumed, cudaEventDisableTiming), "ev_consumed", err)) return nullptr;

    // Determine effective VRAM budget (handles 4 GB GTX 1650 & --vram-budget / SLENDER_MCPM5_VRAM_MIB).
    size_t free_b = 0, total_b = 0;
    if (!try_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo", err)) return nullptr;
    double vram_budget_gib = opt.vram_budget_gib;
    if (vram_budget_gib <= 0.0) {
        if (const char* vmib = std::getenv("SLENDER_MCPM5_VRAM_MIB")) {
            if (*vmib) vram_budget_gib = std::strtod(vmib, nullptr) / 1024.0;
        }
    }
    size_t vram_budget_bytes = 0;
    if (vram_budget_gib > 0.0) {
        vram_budget_bytes = static_cast<size_t>(vram_budget_gib * static_cast<double>(1ULL << 30));
    }
    const size_t effective_vram = (vram_budget_bytes > 0) ? (std::min)(total_b, vram_budget_bytes) : total_b;
    const bool tight_vram = (effective_vram <= (4608ULL << 20));  // <= 4.5 GiB (4 GB GTX 1650 class!)
    const size_t reserve_bytes = tight_vram ? (192ULL << 20) : (256ULL << 20);

    const size_t safe_pin_cap = compute_safe_pin_cap();
    size_t host_pinned_used = 0;

    // -----------------------------------------------------------------------------------------------------------
    // 1. Validate & allocate pinned host-mapped token_embd.weight (0 MiB VRAM, with WDDM pageable fallback)
    // -----------------------------------------------------------------------------------------------------------
    size_t embd_rb = 0, embd_bytes = 0;
    if (!check_quant_tensor(host.token_embd, "token_embd.weight", kNE, impl->vocab, 1, embd_rb, embd_bytes, err)) {
        return nullptr;
    }
    impl->tok_embd_type = host.token_embd.type;
    impl->tok_embd_row_bytes = embd_rb;
    if (impl->tok_embd_type != kGgmlTypeQ8_0) impl->all_pure_q8 = false;

    bool embd_pinned_ok = false;
    if (host_pinned_used + embd_bytes <= safe_pin_cap) {
        if (cudaHostAlloc((void**) &impl->h_tok_embd, embd_bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
            impl->h_tok_embd != nullptr) {
            if (cudaHostGetDevicePointer((void**) &impl->d_tok_embd_uva, impl->h_tok_embd, 0) == cudaSuccess &&
                impl->d_tok_embd_uva != nullptr) {
                embd_pinned_ok = true;
                host_pinned_used += embd_bytes;
            } else {
                cudaFreeHost(impl->h_tok_embd);
                impl->h_tok_embd = nullptr;
                impl->d_tok_embd_uva = nullptr;
                (void) cudaGetLastError();
            }
        } else {
            (void) cudaGetLastError();
        }
    }
    if (!embd_pinned_ok) {
        impl->h_tok_embd = new (std::nothrow) uint8_t[embd_bytes];
        if (impl->h_tok_embd == nullptr) {
            err = "minicpm5_gpu: out of host RAM for token_embd.weight";
            return nullptr;
        }
        impl->tok_embd_pageable = true;
        impl->any_pageable = true;
        impl->no_graph = true;
    }
    std::memcpy(impl->h_tok_embd, host.token_embd.data, embd_bytes);
    impl->host_embd_bytes = embd_bytes;

    // -----------------------------------------------------------------------------------------------------------
    // 2. Upload VRAM Dense Weights (supports pure Q8_0 fused slabs AND arbitrary mixed quant types!)
    // -----------------------------------------------------------------------------------------------------------
    if (!upload_f32_tensor(host.output_norm, "output_norm.weight", static_cast<size_t>(kNE),
                           impl->d_output_norm, impl->vram_dense, err)) {
        return nullptr;
    }
    if (!upload_quant_mat(host.output, "output.weight", kNE, impl->vocab,
                          impl->output_mat, impl->vram_dense, err)) {
        return nullptr;
    }
    if (impl->output_mat.type != kGgmlTypeQ8_0) impl->all_pure_q8 = false;

    const size_t q_q8_bytes    = static_cast<size_t>(kNQ) * q8_0_row_bytes(kNE);
    const size_t kv_q8_bytes   = static_cast<size_t>(kNKV) * q8_0_row_bytes(kNE);
    const size_t qkvg_q8_bytes = q_q8_bytes + kv_q8_bytes + kv_q8_bytes + q_q8_bytes;
    const size_t dff_q8_bytes  = static_cast<size_t>(kNFFDense) * q8_0_row_bytes(kNE);
    const size_t sh_q8_bytes   = static_cast<size_t>(kNFFExp) * q8_0_row_bytes(kNE);

    impl->layers.resize(static_cast<size_t>(hp.n_layer));
    size_t total_all_moe_bytes = 0;

    for (int l = 0; l < hp.n_layer; ++l) {
        const slender::mcpm5::Mcpm5Layer& HL = host.layers[static_cast<size_t>(l)];
        Impl::LayerGpu& DL = impl->layers[static_cast<size_t>(l)];
        DL.is_moe = HL.is_moe;

        char nm[64];
        std::snprintf(nm, sizeof(nm), "blk.%d.attn_norm", l);
        if (!upload_f32_tensor(HL.attn_norm, nm, static_cast<size_t>(kNE), DL.attn_norm, impl->vram_dense, err)) return nullptr;
        std::snprintf(nm, sizeof(nm), "blk.%d.ffn_norm", l);
        if (!upload_f32_tensor(HL.ffn_norm, nm, static_cast<size_t>(kNE), DL.ffn_norm, impl->vram_dense, err)) return nullptr;

        // Attention Q/K/V/Gate: preserve fused Q8_0 slab whenever all 4 are Q8_0 (0% regression!).
        const bool all_qkvg_q8 = (HL.attn_q.type == kGgmlTypeQ8_0 && HL.attn_k.type == kGgmlTypeQ8_0 &&
                                  HL.attn_v.type == kGgmlTypeQ8_0 && HL.attn_gate.type == kGgmlTypeQ8_0);
        if (all_qkvg_q8) {
            size_t rb = 0, sb = 0;
            std::snprintf(nm, sizeof(nm), "blk.%d.attn_q", l);
            if (!check_quant_tensor(HL.attn_q, nm, kNE, kNQ, 1, rb, sb, err)) return nullptr;
            std::snprintf(nm, sizeof(nm), "blk.%d.attn_k", l);
            if (!check_quant_tensor(HL.attn_k, nm, kNE, kNKV, 1, rb, sb, err)) return nullptr;
            std::snprintf(nm, sizeof(nm), "blk.%d.attn_v", l);
            if (!check_quant_tensor(HL.attn_v, nm, kNE, kNKV, 1, rb, sb, err)) return nullptr;
            std::snprintf(nm, sizeof(nm), "blk.%d.attn_gate", l);
            if (!check_quant_tensor(HL.attn_gate, nm, kNE, kNQ, 1, rb, sb, err)) return nullptr;

            if (!try_cuda(cudaMalloc((void**) &DL.qkvg, qkvg_q8_bytes), "qkvg", err)) return nullptr;
            if (!try_cuda(cudaMemcpy(DL.qkvg, HL.attn_q.data, q_q8_bytes, cudaMemcpyHostToDevice), "attn_q", err)) return nullptr;
            if (!try_cuda(cudaMemcpy(DL.qkvg + q_q8_bytes, HL.attn_k.data, kv_q8_bytes, cudaMemcpyHostToDevice), "attn_k", err)) return nullptr;
            if (!try_cuda(cudaMemcpy(DL.qkvg + q_q8_bytes + kv_q8_bytes, HL.attn_v.data, kv_q8_bytes, cudaMemcpyHostToDevice), "attn_v", err)) return nullptr;
            if (!try_cuda(cudaMemcpy(DL.qkvg + q_q8_bytes + 2 * kv_q8_bytes, HL.attn_gate.data, q_q8_bytes, cudaMemcpyHostToDevice), "attn_gate", err)) return nullptr;
            DL.qkvg_fused_q8 = true;
            impl->vram_dense += qkvg_q8_bytes;
        } else {
            impl->all_pure_q8 = false;
            std::snprintf(nm, sizeof(nm), "blk.%d.attn_q", l);
            if (!upload_quant_mat(HL.attn_q, nm, kNE, kNQ, DL.wq, impl->vram_dense, err)) return nullptr;
            std::snprintf(nm, sizeof(nm), "blk.%d.attn_k", l);
            if (!upload_quant_mat(HL.attn_k, nm, kNE, kNKV, DL.wk, impl->vram_dense, err)) return nullptr;
            std::snprintf(nm, sizeof(nm), "blk.%d.attn_v", l);
            if (!upload_quant_mat(HL.attn_v, nm, kNE, kNKV, DL.wv, impl->vram_dense, err)) return nullptr;
            std::snprintf(nm, sizeof(nm), "blk.%d.attn_gate", l);
            if (!upload_quant_mat(HL.attn_gate, nm, kNE, kNQ, DL.wgate, impl->vram_dense, err)) return nullptr;
        }

        std::snprintf(nm, sizeof(nm), "blk.%d.attn_output", l);
        if (!upload_quant_mat(HL.attn_output, nm, kNQ, kNE, DL.wo, impl->vram_dense, err)) return nullptr;
        if (DL.wo.type != kGgmlTypeQ8_0) impl->all_pure_q8 = false;

        if (!HL.is_moe) {
            if (HL.ffn_gate.type == kGgmlTypeQ8_0 && HL.ffn_up.type == kGgmlTypeQ8_0) {
                size_t rb = 0, sb = 0;
                std::snprintf(nm, sizeof(nm), "blk.%d.ffn_gate", l);
                if (!check_quant_tensor(HL.ffn_gate, nm, kNE, kNFFDense, 1, rb, sb, err)) return nullptr;
                std::snprintf(nm, sizeof(nm), "blk.%d.ffn_up", l);
                if (!check_quant_tensor(HL.ffn_up, nm, kNE, kNFFDense, 1, rb, sb, err)) return nullptr;

                if (!try_cuda(cudaMalloc((void**) &DL.ffn_gu, 2 * dff_q8_bytes), "ffn_gu", err)) return nullptr;
                if (!try_cuda(cudaMemcpy(DL.ffn_gu, HL.ffn_gate.data, dff_q8_bytes, cudaMemcpyHostToDevice), "ffn_gate", err)) return nullptr;
                if (!try_cuda(cudaMemcpy(DL.ffn_gu + dff_q8_bytes, HL.ffn_up.data, dff_q8_bytes, cudaMemcpyHostToDevice), "ffn_up", err)) return nullptr;
                DL.ffn_gu_fused_q8 = true;
                impl->vram_dense += 2 * dff_q8_bytes;
            } else {
                impl->all_pure_q8 = false;
                std::snprintf(nm, sizeof(nm), "blk.%d.ffn_gate", l);
                if (!upload_quant_mat(HL.ffn_gate, nm, kNE, kNFFDense, DL.ffn_gate, impl->vram_dense, err)) return nullptr;
                std::snprintf(nm, sizeof(nm), "blk.%d.ffn_up", l);
                if (!upload_quant_mat(HL.ffn_up, nm, kNE, kNFFDense, DL.ffn_up, impl->vram_dense, err)) return nullptr;
            }
            std::snprintf(nm, sizeof(nm), "blk.%d.ffn_down", l);
            if (!upload_quant_mat(HL.ffn_down, nm, kNFFDense, kNE, DL.ffn_down, impl->vram_dense, err)) return nullptr;
            if (DL.ffn_down.type != kGgmlTypeQ8_0) impl->all_pure_q8 = false;
        } else {
            std::snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp", l);
            if (!upload_f32_tensor(HL.ffn_gate_inp, nm, static_cast<size_t>(kNExp) * kNE,
                                   DL.ffn_gate_inp, impl->vram_dense, err)) {
                return nullptr;
            }
            if (HL.exp_probs_b.valid()) {
                std::snprintf(nm, sizeof(nm), "blk.%d.exp_probs_b", l);
                if (!upload_f32_tensor(HL.exp_probs_b, nm, static_cast<size_t>(kNExp),
                                       DL.exp_probs_b, impl->vram_dense, err)) {
                    return nullptr;
                }
            }
            if (HL.ffn_gate_shexp.type == kGgmlTypeQ8_0 && HL.ffn_up_shexp.type == kGgmlTypeQ8_0) {
                size_t rb = 0, sb = 0;
                std::snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_shexp", l);
                if (!check_quant_tensor(HL.ffn_gate_shexp, nm, kNE, kNFFExp, 1, rb, sb, err)) return nullptr;
                std::snprintf(nm, sizeof(nm), "blk.%d.ffn_up_shexp", l);
                if (!check_quant_tensor(HL.ffn_up_shexp, nm, kNE, kNFFExp, 1, rb, sb, err)) return nullptr;

                if (!try_cuda(cudaMalloc((void**) &DL.sh_gu, 2 * sh_q8_bytes), "sh_gu", err)) return nullptr;
                if (!try_cuda(cudaMemcpy(DL.sh_gu, HL.ffn_gate_shexp.data, sh_q8_bytes, cudaMemcpyHostToDevice), "sh_gate", err)) return nullptr;
                if (!try_cuda(cudaMemcpy(DL.sh_gu + sh_q8_bytes, HL.ffn_up_shexp.data, sh_q8_bytes, cudaMemcpyHostToDevice), "sh_up", err)) return nullptr;
                DL.sh_gu_fused_q8 = true;
                impl->vram_dense += 2 * sh_q8_bytes;
            } else {
                impl->all_pure_q8 = false;
                std::snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_shexp", l);
                if (!upload_quant_mat(HL.ffn_gate_shexp, nm, kNE, kNFFExp, DL.sh_gate, impl->vram_dense, err)) return nullptr;
                std::snprintf(nm, sizeof(nm), "blk.%d.ffn_up_shexp", l);
                if (!upload_quant_mat(HL.ffn_up_shexp, nm, kNE, kNFFExp, DL.sh_up, impl->vram_dense, err)) return nullptr;
            }
            std::snprintf(nm, sizeof(nm), "blk.%d.ffn_down_shexp", l);
            if (!upload_quant_mat(HL.ffn_down_shexp, nm, kNFFExp, kNE, DL.sh_down, impl->vram_dense, err)) return nullptr;
            if (DL.sh_down.type != kGgmlTypeQ8_0) impl->all_pure_q8 = false;

            // Validate MoE expert 3D tensors (arbitrary per-layer mixed quant types supported!).
            std::snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_exps", l);
            if (!check_quant_tensor(HL.ffn_gate_exps, nm, kNE, kNFFExp, kNExp,
                                    DL.exp_gate_rb, DL.exp_gate_slice, err)) return nullptr;
            std::snprintf(nm, sizeof(nm), "blk.%d.ffn_up_exps", l);
            if (!check_quant_tensor(HL.ffn_up_exps, nm, kNE, kNFFExp, kNExp,
                                    DL.exp_up_rb, DL.exp_up_slice, err)) return nullptr;
            std::snprintf(nm, sizeof(nm), "blk.%d.ffn_down_exps", l);
            if (!check_quant_tensor(HL.ffn_down_exps, nm, kNFFExp, kNE, kNExp,
                                    DL.exp_dn_rb, DL.exp_dn_slice, err)) return nullptr;

            DL.exp_gate_type = HL.ffn_gate_exps.type;
            DL.exp_up_type   = HL.ffn_up_exps.type;
            DL.exp_dn_type   = HL.ffn_down_exps.type;
            DL.exp_all_q8 = (DL.exp_gate_type == kGgmlTypeQ8_0 &&
                             DL.exp_up_type == kGgmlTypeQ8_0 &&
                             DL.exp_dn_type == kGgmlTypeQ8_0);
            if (!DL.exp_all_q8) impl->all_pure_q8 = false;

            DL.exp_one_bytes = DL.exp_gate_slice + DL.exp_up_slice + DL.exp_dn_slice;
            DL.exp_slot_bytes = align256(align256(DL.exp_gate_slice) + align256(DL.exp_up_slice) + DL.exp_dn_slice);
            DL.exp_layer_bytes = static_cast<size_t>(kNExp) * DL.exp_one_bytes;

            impl->max_slot_stride = (std::max)(impl->max_slot_stride, DL.exp_slot_bytes);
            impl->max_layer_exp_bytes = (std::max)(impl->max_layer_exp_bytes, DL.exp_layer_bytes);
            total_all_moe_bytes += DL.exp_layer_bytes;
        }
    }

    impl->need_cublas_fp16 = (!impl->has_sm80_tc || !impl->all_pure_q8);

    // -----------------------------------------------------------------------------------------------------------
    // 3. Open DSpark BEFORE expert placement so its exact VRAM is deducted automatically
    // -----------------------------------------------------------------------------------------------------------
    if (impl->spec_max > 1 && !impl->tok_embd_pageable) {
        const std::string ds_path = locate_dspark_gguf(host.model_path, opt.dspark_path);
        if (ds_path.empty()) {
            std::fprintf(stderr,
                         "mcpm5gpu: DSpark GGUF not found for --spec %d%s%s; running with speculative decoding disabled\n",
                         impl->spec_max, opt.dspark_path.empty() ? "" : " at ",
                         opt.dspark_path.empty() ? "" : opt.dspark_path.c_str());
        } else {
            auto ds = std::make_unique<Mcpm5Dspark>();
            std::string ds_err;
            if (!ds->open(ds_path, impl->output_mat.dev, impl->vocab, impl->max_context, ds_err,
                          impl->output_mat.type, impl->output_mat.row_bytes)) {
                std::fprintf(stderr,
                             "mcpm5gpu: DSpark open failed (%s); running with speculative decoding disabled\n",
                             ds_err.c_str());
            } else {
                impl->vram_dspark = ds->vram_bytes();
                const int* tl = ds->tap_layers();
                for (int ti = 0; ti < Mcpm5Dspark::kNumTaps; ++ti) {
                    if (tl[ti] >= 0 && tl[ti] < hp.n_layer) {
                        impl->tap_slot_of_layer[tl[ti]] = ti;
                    }
                }
                impl->dspark = std::move(ds);
                impl->spec_on = true;
                std::fprintf(stderr,
                             "mcpm5gpu: DSpark ready (%s, %.1f MiB VRAM, %.1f MiB pinned host, spec_max=%d)\n",
                             ds_path.c_str(), static_cast<double>(impl->vram_dspark) / (1024.0 * 1024.0),
                             static_cast<double>(impl->dspark->host_bytes()) / (1024.0 * 1024.0), impl->spec_max);
            }
        }
    }

    // -----------------------------------------------------------------------------------------------------------
    // 4. KV Cache (28 layers x 2 KV heads x 128 x Q8_0 = 272 B/row each for K & V)
    // -----------------------------------------------------------------------------------------------------------
    const size_t kv_one_bytes = align256(static_cast<size_t>(impl->max_context) * kKvRowBytes);
    impl->vram_kv = static_cast<size_t>(hp.n_layer) * 2u * kv_one_bytes;
    if (!try_cuda(cudaMalloc((void**) &impl->kv_slab, impl->vram_kv), "kv_slab", err)) return nullptr;
    impl->k_cache.resize(static_cast<size_t>(hp.n_layer));
    impl->v_cache.resize(static_cast<size_t>(hp.n_layer));
    for (int l = 0; l < hp.n_layer; ++l) {
        impl->k_cache[static_cast<size_t>(l)] = impl->kv_slab + static_cast<size_t>(2 * l + 0) * kv_one_bytes;
        impl->v_cache[static_cast<size_t>(l)] = impl->kv_slab + static_cast<size_t>(2 * l + 1) * kv_one_bytes;
    }

    // -----------------------------------------------------------------------------------------------------------
    // 5. Adaptive max_cols & Prefill/Decode Workspace (4 GB GTX 1650 aware!)
    // -----------------------------------------------------------------------------------------------------------
    int cols = opt.max_cols;
    if (cols <= 0) {
        if (const char* env_c = std::getenv("SLENDER_MCPM5_COLS")) {
            if (*env_c) cols = std::atoi(env_c);
        }
    }
    if (cols <= 0) {
        if (effective_vram >= (14ULL << 30)) cols = 1024;
        else if (effective_vram >= (6ULL << 30)) cols = 512;
        else if (effective_vram >= (3800ULL << 20)) cols = 128;
        else cols = 64;
    }
    impl->max_cols = (std::max)(32, (std::min)(2048, cols));

    auto alloc_ws = [&](void** ptr, size_t bytes, const char* name) -> bool {
        if (!try_cuda(cudaMalloc(ptr, bytes), name, err)) return false;
        impl->vram_ws += bytes;
        return true;
    };

    const size_t cur_bytes      = static_cast<size_t>(impl->max_cols) * kNE * sizeof(float);
    const size_t q8_act_sz      = impl->has_sm80_tc ? q8_act_bytes(impl->max_cols, kNFFDense) : 0u;
    const size_t q8_1_sz        = q8_1_bytes(kNFFDense, kMaxVerify);
    const size_t ids_bytes      = static_cast<size_t>(impl->max_cols) * kTopK * sizeof(int32_t);
    const size_t wts_bytes      = static_cast<size_t>(impl->max_cols) * kTopK * sizeof(float);
    const size_t logits_bytes   = static_cast<size_t>(kMaxVerify) * static_cast<size_t>(impl->vocab) * sizeof(float);
    const int max_bucket        = bucket_index_for(static_cast<int64_t>(impl->max_context) + kMaxVerify);
    const int max_splits        = splits_for_bucket(max_bucket);
    const size_t flash_part_sz  = flash_decode_partial_bytes(max_splits, kMaxVerify);

    if (!alloc_ws((void**) &impl->d_cur, cur_bytes, "d_cur")) return nullptr;
    if (!alloc_ws((void**) &impl->d_norm, cur_bytes, "d_norm")) return nullptr;
    if (q8_act_sz > 0) {
        if (!alloc_ws((void**) &impl->d_q8_act, q8_act_sz, "d_q8_act")) return nullptr;
    }
    if (!alloc_ws((void**) &impl->d_q8_1, q8_1_sz, "d_q8_1")) return nullptr;
    if (!alloc_ws((void**) &impl->d_q8_1_ff, q8_1_sz, "d_q8_1_ff")) return nullptr;
    if (!alloc_ws((void**) &impl->d_ids, ids_bytes, "d_ids")) return nullptr;
    if (!alloc_ws((void**) &impl->d_wts, wts_bytes, "d_wts")) return nullptr;
    if (!alloc_ws((void**) &impl->d_logits, logits_bytes, "d_logits")) return nullptr;
    if (!alloc_ws((void**) &impl->d_argmax, static_cast<size_t>(kMaxVerify) * sizeof(int32_t), "d_argmax")) return nullptr;
    if (!alloc_ws((void**) &impl->d_toks, static_cast<size_t>(kMaxVerify) * sizeof(int32_t), "d_toks")) return nullptr;
    impl->d_toks_prefill_cap = (std::max)(impl->max_cols, impl->max_context);
    if (!alloc_ws((void**) &impl->d_toks_prefill,
                  static_cast<size_t>(impl->d_toks_prefill_cap) * sizeof(int32_t), "d_toks_prefill")) {
        return nullptr;
    }
    if (!alloc_ws((void**) &impl->d_pos0, sizeof(int32_t), "d_pos0")) return nullptr;
    if (!alloc_ws(&impl->d_flash_partial, flash_part_sz, "d_flash_partial")) return nullptr;

    if (impl->tok_embd_pageable) {
        if (!alloc_ws((void**) &impl->d_tok_embd_stage,
                      static_cast<size_t>(impl->max_cols) * impl->tok_embd_row_bytes, "d_tok_embd_stage")) {
            return nullptr;
        }
    }

    if (impl->need_cublas_fp16) {
        if (!try_cublas(cublasCreate(&impl->cublas), "cublasCreate", err)) return nullptr;
        if (!try_cublas(cublasSetStream(impl->cublas, impl->stream), "cublasSetStream", err)) return nullptr;
        if (impl->no_tensor_cores) {
            (void) cublasSetMathMode(impl->cublas, CUBLAS_DEFAULT_MATH);
        }
        const size_t f16_act_b = static_cast<size_t>(impl->max_cols) * kNFFDense * sizeof(uint16_t);
        if (!alloc_ws((void**) &impl->d_f16_act, f16_act_b, "d_f16_act")) return nullptr;
        // 16 MiB tile on <= 4.5 GiB cards, 32 MiB on larger cards (always >= 6 MiB for 1 MoE expert GU+Down!).
        impl->f16_w_tile_elems = tight_vram ? (8LL * 1024LL * 1024LL) : (16LL * 1024LL * 1024LL);
        const size_t f16_tile_b = static_cast<size_t>(impl->f16_w_tile_elems) * sizeof(uint16_t);
        if (!alloc_ws((void**) &impl->d_f16_w_tile, f16_tile_b, "d_f16_w_tile")) return nullptr;
        if (!try_cuda(cudaHostAlloc((void**) &impl->h_moe_bounds,
                                    static_cast<size_t>(kNExp + 1) * sizeof(int32_t), cudaHostAllocDefault),
                      "h_moe_bounds", err)) {
            return nullptr;
        }
    }

    // Phase-shared union slab (non-overlapping within each phase).
    const size_t q_act_sz  = align256(static_cast<size_t>(impl->max_cols) * kNQ * sizeof(float));
    const size_t kv_act_sz = align256(static_cast<size_t>(impl->max_cols) * kNKV * sizeof(float));
    const size_t attn_phase_bytes = q_act_sz + kv_act_sz + kv_act_sz + q_act_sz + q_act_sz;

    const size_t dff_act_sz = align256(static_cast<size_t>(impl->max_cols) * kNFFDense * sizeof(float));
    const size_t dense_ffn_phase_bytes = 2u * dff_act_sz;

    const size_t sh_act_sz = align256(static_cast<size_t>(impl->max_cols) * kNFFExp * sizeof(float));
    const size_t sh_out_sz = align256(static_cast<size_t>(impl->max_cols) * kNE * sizeof(float));

    const size_t n_jobs_max = static_cast<size_t>(impl->max_cols) * kTopK;
    size_t fp16_moe_pf_sz = 0;
    if (impl->need_cublas_fp16) {
        fp16_moe_pf_sz = align256(static_cast<size_t>(kNExp + 1) * sizeof(int32_t)) * 2u +
                         align256(n_jobs_max * sizeof(int32_t)) * 2u +
                         align256(n_jobs_max * kNE * sizeof(uint16_t)) +
                         align256(static_cast<size_t>(impl->max_cols) * kNE * sizeof(uint16_t)) +
                         align256(static_cast<size_t>(impl->max_cols) * (2 * kNFFExp) * sizeof(float)) +
                         align256(static_cast<size_t>(impl->max_cols) * kNFFExp * sizeof(uint16_t)) +
                         align256(static_cast<size_t>(impl->max_cols) * kNE * sizeof(float));
    }

    impl->moe_prefill_scratch_sz = (std::max)(moe_q8_prefill_scratch_bytes(impl->max_cols), fp16_moe_pf_sz);
    impl->moe_decode_scratch_sz  = impl->all_pure_q8 ? moe_q8_decode_scratch_bytes(kMaxVerify)
                                                     : moe_any_decode_scratch_bytes(kMaxVerify);
    const size_t moe_scratch_sz = (std::max)(impl->moe_prefill_scratch_sz, impl->moe_decode_scratch_sz);
    const size_t moe_ffn_phase_bytes = sh_act_sz + sh_act_sz + sh_out_sz + align256(moe_scratch_sz);

    const size_t phase_slab_bytes = (std::max)(attn_phase_bytes, (std::max)(dense_ffn_phase_bytes, moe_ffn_phase_bytes));
    if (!alloc_ws((void**) &impl->d_phase_slab, phase_slab_bytes, "d_phase_slab")) return nullptr;

    impl->d_q    = reinterpret_cast<float*>(impl->d_phase_slab);
    impl->d_k    = reinterpret_cast<float*>(impl->d_phase_slab + q_act_sz);
    impl->d_v    = reinterpret_cast<float*>(impl->d_phase_slab + q_act_sz + kv_act_sz);
    impl->d_gate = reinterpret_cast<float*>(impl->d_phase_slab + q_act_sz + 2u * kv_act_sz);
    impl->d_attn = reinterpret_cast<float*>(impl->d_phase_slab + 2u * q_act_sz + 2u * kv_act_sz);

    impl->d_ffn_g = reinterpret_cast<float*>(impl->d_phase_slab);
    impl->d_ffn_u = reinterpret_cast<float*>(impl->d_phase_slab + dff_act_sz);

    impl->d_sh_g        = reinterpret_cast<float*>(impl->d_phase_slab);
    impl->d_sh_u        = reinterpret_cast<float*>(impl->d_phase_slab + sh_act_sz);
    impl->d_shared_out  = reinterpret_cast<float*>(impl->d_phase_slab + 2u * sh_act_sz);
    impl->d_moe_scratch = impl->d_phase_slab + 2u * sh_act_sz + sh_out_sz;

    if (impl->spec_on) {
        const size_t tap_one = align256(static_cast<size_t>(impl->max_cols) * kNE * sizeof(float));
        const size_t taps_total = static_cast<size_t>(Mcpm5Dspark::kNumTaps) * tap_one;
        if (!alloc_ws((void**) &impl->d_taps_slab, taps_total, "d_taps_slab")) return nullptr;
        for (int ti = 0; ti < Mcpm5Dspark::kNumTaps; ++ti) {
            impl->d_taps[ti] = reinterpret_cast<float*>(
                reinterpret_cast<uint8_t*>(impl->d_taps_slab) + static_cast<size_t>(ti) * tap_one);
            CK(cudaMemsetAsync(impl->d_taps[ti], 0, static_cast<size_t>(kNE) * sizeof(float), impl->stream));
        }
        const float* tp[Mcpm5Dspark::kNumTaps] = {
            impl->d_taps[0], impl->d_taps[1], impl->d_taps[2], impl->d_taps[3], impl->d_taps[4]};
        impl->dspark->commit_context(tp, 1, 0, impl->stream);
        int32_t warm_drafts[Mcpm5Dspark::kMaxDrafts] = {};
        float warm_confs[Mcpm5Dspark::kMaxDrafts] = {};
        impl->dspark->draft_block(0, 1, 1, impl->d_tok_embd_uva, impl->output_mat.dev,
                                  warm_drafts, warm_confs, impl->stream,
                                  impl->tok_embd_type, impl->tok_embd_row_bytes,
                                  impl->output_mat.type, impl->output_mat.row_bytes);
        if (!try_cuda(cudaStreamSynchronize(impl->stream), "dspark warmup sync", err)) return nullptr;
        impl->dspark->reset();
    }

    if (!try_cuda(cudaHostAlloc((void**) &impl->h_step_args, sizeof(StepArgsPinned), cudaHostAllocDefault),
                  "h_step_args", err)) {
        return nullptr;
    }
    std::memset(impl->h_step_args, 0, sizeof(StepArgsPinned));

    // -----------------------------------------------------------------------------------------------------------
    // 6. Expert Placement (whole VRAM layers + staging/Prompt-Loan + permanent pool + WDDM-safe host layers)
    // -----------------------------------------------------------------------------------------------------------
    if (!try_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo post-ws", err)) return nullptr;
    size_t expert_budget = (free_b > reserve_bytes) ? (free_b - reserve_bytes) : 0u;

    const size_t vram_used_pre_exp = impl->vram_dense + impl->vram_kv + impl->vram_ws + impl->vram_dspark;
    if (vram_budget_bytes > 0) {
        const size_t budget_rem = (vram_budget_bytes > vram_used_pre_exp + reserve_bytes)
                                      ? (vram_budget_bytes - vram_used_pre_exp - reserve_bytes)
                                      : 0u;
        if (budget_rem < expert_budget) {
            expert_budget = budget_rem;
            std::fprintf(stderr, "mcpm5gpu: total VRAM capped to %.2f GiB (expert budget %.2f GiB)\n",
                         vram_budget_gib, static_cast<double>(expert_budget) / static_cast<double>(1ULL << 30));
        }
    }

    double expert_cap_gib = opt.expert_vram_gib;
    if (expert_cap_gib <= 0.0) {
        if (const char* cap_env = std::getenv("SLENDER_MCPM5_EXPERT_VRAM_GIB")) {
            if (*cap_env) expert_cap_gib = std::strtod(cap_env, nullptr);
        }
    }
    if (expert_cap_gib > 0.0) {
        const size_t cap_b = static_cast<size_t>(expert_cap_gib * static_cast<double>(1ULL << 30));
        if (cap_b < expert_budget) {
            expert_budget = cap_b;
            std::fprintf(stderr, "mcpm5gpu: expert VRAM capped to %.2f GiB\n", expert_cap_gib);
        }
    }

    const int n_moe = hp.n_layer - hp.n_layer_dense_lead;  // 27
    bool need_stage = false;
    if (expert_budget >= total_all_moe_bytes) {
        impl->n_vram_whole = n_moe;
        impl->n_pinned = 0;
        impl->pool_cap = 0;
    } else {
        size_t rem = expert_budget;
        if (impl->max_layer_exp_bytes > 0 && rem >= impl->max_layer_exp_bytes) {
            need_stage = true;
            rem -= impl->max_layer_exp_bytes;
        }
        int whole = 0;
        for (int l = 0; l < hp.n_layer && whole < n_moe - 1; ++l) {
            const Impl::LayerGpu& DL = impl->layers[static_cast<size_t>(l)];
            if (!DL.is_moe) continue;
            if (rem >= DL.exp_layer_bytes) {
                rem -= DL.exp_layer_bytes;
                ++whole;
            } else {
                break;
            }
        }
        impl->n_vram_whole = whole;
        impl->n_pinned = n_moe - impl->n_vram_whole;
        impl->pool_cap = (impl->max_slot_stride > 0) ? static_cast<int>(rem / impl->max_slot_stride) : 0;
        if (impl->n_pinned == 1 && need_stage && !env_flag_on("SLENDER_MCPM5_NO_PROMPT_LOAN")) {
            impl->pool_cap = 0;
        }
        impl->pool_cap = (std::min)(impl->pool_cap, impl->n_pinned * kNExp);
    }

    if (need_stage) {
        if (!try_cuda(cudaMalloc((void**) &impl->stage_dev, impl->max_layer_exp_bytes), "stage_dev", err)) return nullptr;
        impl->stage_bytes = impl->max_layer_exp_bytes;
        impl->vram_stage = impl->stage_bytes;
    }
    if (impl->pool_cap > 0) {
        const size_t pool_bytes = static_cast<size_t>(impl->pool_cap) * impl->max_slot_stride;
        if (!try_cuda(cudaMalloc((void**) &impl->pool_dev, pool_bytes), "pool_dev", err)) return nullptr;
        impl->vram_pool = pool_bytes;
    }

    std::vector<Mcpm5ExpertCache::LayerDesc> pinned_descs;
    pinned_descs.reserve(static_cast<size_t>(impl->n_pinned));

    int moe_seen = 0;
    for (int l = 0; l < hp.n_layer; ++l) {
        const slender::mcpm5::Mcpm5Layer& HL = host.layers[static_cast<size_t>(l)];
        Impl::LayerGpu& DL = impl->layers[static_cast<size_t>(l)];
        if (!HL.is_moe) continue;

        const size_t g_all = static_cast<size_t>(kNExp) * DL.exp_gate_slice;
        const size_t u_all = static_cast<size_t>(kNExp) * DL.exp_up_slice;
        const size_t d_all = static_cast<size_t>(kNExp) * DL.exp_dn_slice;

        if (moe_seen < impl->n_vram_whole) {
            if (!try_cuda(cudaMalloc((void**) &DL.d_exps, DL.exp_layer_bytes), "d_exps", err)) return nullptr;
            if (!try_cuda(cudaMemcpy(DL.d_exps, HL.ffn_gate_exps.data, g_all, cudaMemcpyHostToDevice), "gate_exps", err)) return nullptr;
            if (!try_cuda(cudaMemcpy(DL.d_exps + g_all, HL.ffn_up_exps.data, u_all, cudaMemcpyHostToDevice), "up_exps", err)) return nullptr;
            if (!try_cuda(cudaMemcpy(DL.d_exps + g_all + u_all, HL.ffn_down_exps.data, d_all, cudaMemcpyHostToDevice), "down_exps", err)) return nullptr;
            DL.d_gate_exps = DL.d_exps;
            DL.d_up_exps   = DL.d_exps + g_all;
            DL.d_dn_exps   = DL.d_exps + g_all + u_all;
            DL.managed_idx = -1;
            impl->vram_experts += DL.exp_layer_bytes;
        } else {
            bool pinned_ok = false;
            if (host_pinned_used + DL.exp_layer_bytes <= safe_pin_cap) {
                if (cudaHostAlloc((void**) &DL.pinned_host, DL.exp_layer_bytes,
                                  cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                    DL.pinned_host != nullptr) {
                    if (cudaHostGetDevicePointer((void**) &DL.pinned_uva, DL.pinned_host, 0) == cudaSuccess &&
                        DL.pinned_uva != nullptr) {
                        pinned_ok = true;
                        host_pinned_used += DL.exp_layer_bytes;
                    } else {
                        cudaFreeHost(DL.pinned_host);
                        DL.pinned_host = nullptr;
                        DL.pinned_uva = nullptr;
                        (void) cudaGetLastError();
                    }
                } else {
                    (void) cudaGetLastError();
                }
            }
            if (!pinned_ok) {
                DL.pinned_host = new (std::nothrow) uint8_t[DL.exp_layer_bytes];
                if (DL.pinned_host == nullptr) {
                    err = "minicpm5_gpu: out of host RAM for spilled MoE experts";
                    return nullptr;
                }
                DL.pinned_uva = nullptr;
                DL.exp_is_pageable = true;
                impl->any_pageable = true;
                impl->no_graph = true;
                ++impl->n_pageable;
            }
            std::memcpy(DL.pinned_host, HL.ffn_gate_exps.data, g_all);
            std::memcpy(DL.pinned_host + g_all, HL.ffn_up_exps.data, u_all);
            std::memcpy(DL.pinned_host + g_all + u_all, HL.ffn_down_exps.data, d_all);

            DL.managed_idx = static_cast<int>(impl->pinned_layers.size());
            impl->pinned_layers.push_back(l);
            pinned_descs.push_back(Mcpm5ExpertCache::LayerDesc{
                l, DL.pinned_host, DL.pinned_uva,
                DL.exp_gate_slice, DL.exp_up_slice, DL.exp_dn_slice,
                DL.exp_layer_bytes, DL.exp_is_pageable});
        }
        ++moe_seen;
    }

    if (impl->n_pageable > 0) {
        // Pageable fallback: cap decode staging to 16 active experts (M=1 eager decode; disable spec if active).
        impl->spec_on = false;
        impl->spec_max = 1;
        const size_t stage_b = static_cast<size_t>(kTopK) * impl->max_slot_stride;
        if (!alloc_ws((void**) &impl->d_pageable_exp_stage, stage_b, "d_pageable_exp_stage")) return nullptr;
        const size_t pt_b = static_cast<size_t>(kNExp) * sizeof(const uint8_t*);
        if (!alloc_ws((void**) &impl->d_pageable_gate_ptrs, pt_b, "d_pageable_gate_ptrs")) return nullptr;
        if (!alloc_ws((void**) &impl->d_pageable_up_ptrs, pt_b, "d_pageable_up_ptrs")) return nullptr;
        if (!alloc_ws((void**) &impl->d_pageable_dn_ptrs, pt_b, "d_pageable_dn_ptrs")) return nullptr;
        if (!try_cuda(cudaHostAlloc((void**) &impl->h_pageable_ids,
                                    static_cast<size_t>(kTopK) * sizeof(int32_t), cudaHostAllocDefault),
                      "h_pageable_ids", err)) {
            return nullptr;
        }
        impl->h_tmp_gate_ptrs.resize(static_cast<size_t>(kNExp));
        impl->h_tmp_up_ptrs.resize(static_cast<size_t>(kNExp));
        impl->h_tmp_dn_ptrs.resize(static_cast<size_t>(kNExp));
    }

    if (impl->n_pinned > 0) {
        const size_t vids_bytes = static_cast<size_t>(impl->n_pinned) * kMaxVerify * kTopK * sizeof(int32_t);
        if (!alloc_ws((void**) &impl->d_verify_ids_all, vids_bytes, "d_verify_ids_all")) return nullptr;

        if (!impl->expert_cache.open(pinned_descs, impl->pool_dev, impl->pool_cap,
                                     impl->stage_dev, impl->stage_bytes, impl->max_slot_stride,
                                     n_moe, impl->n_vram_whole, impl->stream, err)) {
            return nullptr;
        }
        if (!try_cuda(cudaStreamSynchronize(impl->stream), "expert_cache open sync", err)) return nullptr;
    }

    const int decode_vram_exp = impl->n_vram_whole * kNExp + impl->expert_cache.pool_cap() + impl->expert_cache.loan_cap();
    const int total_exp = n_moe * kNExp;
    const double vram_total_gib = static_cast<double>(impl->vram_dense + impl->vram_kv + impl->vram_ws +
                                                      impl->vram_dspark + impl->vram_experts + impl->vram_stage + impl->vram_pool) /
                                  static_cast<double>(1ULL << 30);
    std::fprintf(stderr,
                 "mcpm5gpu: ready (%.2f GiB VRAM: dense=%.2f kv=%.2f ws=%.2f dspark=%.2f exps=%.2f stage=%.2f pool=%.2f; "
                 "max_ctx=%d max_cols=%d mode=%s%s | MoE %d/%d whole + %d host(%d pageable) -> decode VRAM %d/%d experts [pool=%d loan=%d])\n",
                 vram_total_gib,
                 static_cast<double>(impl->vram_dense) / static_cast<double>(1ULL << 30),
                 static_cast<double>(impl->vram_kv) / static_cast<double>(1ULL << 30),
                 static_cast<double>(impl->vram_ws) / static_cast<double>(1ULL << 30),
                 static_cast<double>(impl->vram_dspark) / static_cast<double>(1ULL << 30),
                 static_cast<double>(impl->vram_experts) / static_cast<double>(1ULL << 30),
                 static_cast<double>(impl->vram_stage) / static_cast<double>(1ULL << 30),
                 static_cast<double>(impl->vram_pool) / static_cast<double>(1ULL << 30),
                 impl->max_context, impl->max_cols,
                 impl->all_pure_q8 ? "Q8_0" : "multi-quant",
                 impl->has_sm80_tc ? "+TC" : "+SIMT(sm_75)",
                 impl->n_vram_whole, n_moe, impl->n_pinned, impl->n_pageable,
                 decode_vram_exp, total_exp,
                 impl->expert_cache.pool_cap(), impl->expert_cache.loan_cap());

    return std::unique_ptr<GpuModel>(new GpuModel(std::move(impl)));
}

void GpuModel::reset() {
    CK(cudaStreamSynchronize(impl_->stream));
    CK(cudaStreamSynchronize(impl_->copy_stream));
    impl_->copy_in_flight = false;
    impl_->pos = 0;
    if (impl_->dspark) impl_->dspark->reset();
    impl_->expert_cache.reset_stats(impl_->stream);
    impl_->spec_ema_match = 3.0f;
    impl_->spec_steps = 0;
    impl_->spec_drafted = 0;
    impl_->spec_accepted = 0;
    impl_->spec_draft_ms = 0.0;
    impl_->spec_verify_ms = 0.0;
    impl_->spec_commit_ms = 0.0;
    impl_->graph_replays = 0;
    impl_->eager_steps = 0;
}

void GpuModel::prefill(const int32_t* tokens, int n_tokens, float* logits_out) {
    if (n_tokens <= 0 || tokens == nullptr) return;
    if (n_tokens == 1) {
        impl_->step_internal(tokens[0], impl_->pos, logits_out, /*sync_argmax=*/false);
        return;
    }

    Impl& I = *impl_;
    I.expert_cache.begin_prefill(I.stream, I.staged_layer);

    std::vector<int32_t> clamped(static_cast<size_t>(n_tokens));
    for (int i = 0; i < n_tokens; ++i) clamped[static_cast<size_t>(i)] = I.clamp_tok(tokens[i]);
    const bool bulk_uploaded = (n_tokens <= I.d_toks_prefill_cap);
    if (bulk_uploaded) {
        CK(cudaMemcpyAsync(I.d_toks_prefill, clamped.data(), static_cast<size_t>(n_tokens) * sizeof(int32_t),
                           cudaMemcpyHostToDevice, I.stream));
    }

    int t0 = 0;
    while (t0 < n_tokens) {
        const int sub = (std::min)(I.max_cols, n_tokens - t0);
        const bool last_chunk = (t0 + sub == n_tokens);
        const int pos0 = I.pos;

        if (sub == 1) {
            I.step_internal(clamped[static_cast<size_t>(t0)], pos0, last_chunk ? logits_out : nullptr, /*sync_argmax=*/false);
            t0 += 1;
            continue;
        }

        const int32_t* chunk_toks_dev = nullptr;
        if (bulk_uploaded) {
            chunk_toks_dev = I.d_toks_prefill + t0;
        } else {
            CK(cudaMemcpyAsync(I.d_toks_prefill, clamped.data() + t0, static_cast<size_t>(sub) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, I.stream));
            chunk_toks_dev = I.d_toks_prefill;
        }
        I.run_embed_rows(chunk_toks_dev, clamped.data() + t0, sub);

        // Start overlapped copy_stream prefetch of first spilled layer AFTER embedding.
        if (I.n_pinned > 0 && I.stage_dev != nullptr) {
            const int first_p = I.pinned_layers[0];
            if (I.staged_layer != first_p) {
                CK(cudaEventRecord(I.ev_consumed, I.stream));
                CK(cudaStreamWaitEvent(I.copy_stream, I.ev_consumed, 0));
                CK(cudaMemcpyAsync(I.stage_dev, I.layers[static_cast<size_t>(first_p)].pinned_host,
                                   I.layers[static_cast<size_t>(first_p)].exp_layer_bytes,
                                   cudaMemcpyHostToDevice, I.copy_stream));
                CK(cudaEventRecord(I.ev_copied, I.copy_stream));
                I.staged_layer = first_p;
                I.copy_in_flight = true;
            }
        }

        const size_t q_q8_bytes  = static_cast<size_t>(kNQ) * q8_0_row_bytes(kNE);
        const size_t kv_q8_bytes = static_cast<size_t>(kNKV) * q8_0_row_bytes(kNE);
        const size_t dff_q8_bytes = static_cast<size_t>(kNFFDense) * q8_0_row_bytes(kNE);
        const size_t sh_q8_bytes  = static_cast<size_t>(kNFFExp) * q8_0_row_bytes(kNE);

        for (int l = 0; l < I.hp.n_layer; ++l) {
            const Impl::LayerGpu& L = I.layers[static_cast<size_t>(l)];

            // 1. Attention
            if (I.has_sm80_tc && L.qkvg_fused_q8) {
                rmsnorm_quantize_q8_act(I.d_cur, L.attn_norm, I.hp.rms_eps, I.d_q8_act, sub, kNE, I.stream);
                const OutSeg qkvg_segs[4] = {
                    {I.d_q,    0,                 kNQ},
                    {I.d_k,    kNQ,               kNKV},
                    {I.d_v,    kNQ + kNKV,        kNKV},
                    {I.d_gate, kNQ + kNKV + kNKV, kNQ},
                };
                gemm_q8_0_multi(L.qkvg, I.d_q8_act, sub, kNQ + kNKV + kNKV + kNQ, kNE, qkvg_segs, 4, I.stream);
            } else {
                rmsnorm_f32(I.d_cur, L.attn_norm, I.d_norm, sub, kNE, I.hp.rms_eps, I.stream);
                f32_to_f16(I.d_norm, I.d_f16_act, static_cast<int64_t>(sub) * kNE, I.stream);
                if (L.qkvg_fused_q8) {
                    const size_t rb = q8_0_row_bytes(kNE);
                    I.prefill_gemm_any(kGgmlTypeQ8_0, L.qkvg, rb, I.d_f16_act, I.d_q, sub, kNQ, kNE);
                    I.prefill_gemm_any(kGgmlTypeQ8_0, L.qkvg + q_q8_bytes, rb, I.d_f16_act, I.d_k, sub, kNKV, kNE);
                    I.prefill_gemm_any(kGgmlTypeQ8_0, L.qkvg + q_q8_bytes + kv_q8_bytes, rb, I.d_f16_act, I.d_v, sub, kNKV, kNE);
                    I.prefill_gemm_any(kGgmlTypeQ8_0, L.qkvg + q_q8_bytes + 2 * kv_q8_bytes, rb, I.d_f16_act, I.d_gate, sub, kNQ, kNE);
                } else {
                    I.prefill_gemm_any(L.wq.type, L.wq.dev, L.wq.row_bytes, I.d_f16_act, I.d_q, sub, kNQ, kNE);
                    I.prefill_gemm_any(L.wk.type, L.wk.dev, L.wk.row_bytes, I.d_f16_act, I.d_k, sub, kNKV, kNE);
                    I.prefill_gemm_any(L.wv.type, L.wv.dev, L.wv.row_bytes, I.d_f16_act, I.d_v, sub, kNKV, kNE);
                    I.prefill_gemm_any(L.wgate.type, L.wgate.dev, L.wgate.row_bytes, I.d_f16_act, I.d_gate, sub, kNQ, kNE);
                }
            }
            neox_rope_kv_store_q8(I.d_q, I.d_k, I.d_v, I.k_cache[static_cast<size_t>(l)], I.v_cache[static_cast<size_t>(l)],
                                  sub, static_cast<int64_t>(pos0), nullptr, I.hp.rope_theta, I.stream);
            mcpm5_attn_prompt_q8_tc(I.d_q, I.k_cache[static_cast<size_t>(l)], I.v_cache[static_cast<size_t>(l)],
                                    I.d_gate, I.d_attn, sub, static_cast<int64_t>(pos0), I.stream);
            if (I.has_sm80_tc && L.wo.type == kGgmlTypeQ8_0) {
                quantize_q8_act(I.d_attn, I.d_q8_act, sub, kNQ, I.stream);
                gemm_q8_0(L.wo.dev, I.d_q8_act, I.d_norm, sub, kNE, kNQ, I.stream);
            } else {
                f32_to_f16(I.d_attn, I.d_f16_act, static_cast<int64_t>(sub) * kNQ, I.stream);
                I.prefill_gemm_any(L.wo.type, L.wo.dev, L.wo.row_bytes, I.d_f16_act, I.d_norm, sub, kNE, kNQ);
            }
            add_inplace(I.d_cur, I.d_norm, sub * kNE, I.stream);

            // 2. FFN
            if (!L.is_moe) {
                if (I.has_sm80_tc && L.ffn_gu_fused_q8) {
                    rmsnorm_quantize_q8_act(I.d_cur, L.ffn_norm, I.hp.rms_eps, I.d_q8_act, sub, kNE, I.stream);
                    const OutSeg gu_segs[2] = {
                        {I.d_ffn_g, 0,         kNFFDense},
                        {I.d_ffn_u, kNFFDense, kNFFDense},
                    };
                    gemm_q8_0_multi(L.ffn_gu, I.d_q8_act, sub, 2 * kNFFDense, kNE, gu_segs, 2, I.stream);
                } else {
                    rmsnorm_f32(I.d_cur, L.ffn_norm, I.d_norm, sub, kNE, I.hp.rms_eps, I.stream);
                    f32_to_f16(I.d_norm, I.d_f16_act, static_cast<int64_t>(sub) * kNE, I.stream);
                    if (L.ffn_gu_fused_q8) {
                        const size_t rb = q8_0_row_bytes(kNE);
                        I.prefill_gemm_any(kGgmlTypeQ8_0, L.ffn_gu, rb, I.d_f16_act, I.d_ffn_g, sub, kNFFDense, kNE);
                        I.prefill_gemm_any(kGgmlTypeQ8_0, L.ffn_gu + dff_q8_bytes, rb, I.d_f16_act, I.d_ffn_u, sub, kNFFDense, kNE);
                    } else {
                        I.prefill_gemm_any(L.ffn_gate.type, L.ffn_gate.dev, L.ffn_gate.row_bytes, I.d_f16_act, I.d_ffn_g, sub, kNFFDense, kNE);
                        I.prefill_gemm_any(L.ffn_up.type, L.ffn_up.dev, L.ffn_up.row_bytes, I.d_f16_act, I.d_ffn_u, sub, kNFFDense, kNE);
                    }
                }
                if (I.has_sm80_tc && L.ffn_down.type == kGgmlTypeQ8_0) {
                    swiglu_mul_q8_act(I.d_ffn_g, I.d_ffn_u, I.d_q8_act, sub, kNFFDense, I.stream);
                    gemm_q8_0(L.ffn_down.dev, I.d_q8_act, I.d_norm, sub, kNE, kNFFDense, I.stream);
                } else {
                    swiglu_mul(I.d_ffn_g, I.d_ffn_u, I.d_ffn_g, sub * kNFFDense, I.stream);
                    f32_to_f16(I.d_ffn_g, I.d_f16_act, static_cast<int64_t>(sub) * kNFFDense, I.stream);
                    I.prefill_gemm_any(L.ffn_down.type, L.ffn_down.dev, L.ffn_down.row_bytes, I.d_f16_act, I.d_norm, sub, kNE, kNFFDense);
                }
                add_inplace(I.d_cur, I.d_norm, sub * kNE, I.stream);
            } else {
                rmsnorm_f32(I.d_cur, L.ffn_norm, I.d_norm, sub, kNE, I.hp.rms_eps, I.stream);
                router_sigmoid_topk16(I.d_norm, L.ffn_gate_inp, L.exp_probs_b, I.d_ids, I.d_wts,
                                      sub, kNExp, kTopK, I.hp.expert_weights_scale, I.hp.expert_weights_norm, I.stream);

                // Shared expert
                if (I.has_sm80_tc && L.sh_gu_fused_q8) {
                    quantize_q8_act(I.d_norm, I.d_q8_act, sub, kNE, I.stream);
                    const OutSeg sh_segs[2] = {
                        {I.d_sh_g, 0,       kNFFExp},
                        {I.d_sh_u, kNFFExp, kNFFExp},
                    };
                    gemm_q8_0_multi(L.sh_gu, I.d_q8_act, sub, 2 * kNFFExp, kNE, sh_segs, 2, I.stream);
                } else {
                    f32_to_f16(I.d_norm, I.d_f16_act, static_cast<int64_t>(sub) * kNE, I.stream);
                    if (L.sh_gu_fused_q8) {
                        const size_t rb = q8_0_row_bytes(kNE);
                        I.prefill_gemm_any(kGgmlTypeQ8_0, L.sh_gu, rb, I.d_f16_act, I.d_sh_g, sub, kNFFExp, kNE);
                        I.prefill_gemm_any(kGgmlTypeQ8_0, L.sh_gu + sh_q8_bytes, rb, I.d_f16_act, I.d_sh_u, sub, kNFFExp, kNE);
                    } else {
                        I.prefill_gemm_any(L.sh_gate.type, L.sh_gate.dev, L.sh_gate.row_bytes, I.d_f16_act, I.d_sh_g, sub, kNFFExp, kNE);
                        I.prefill_gemm_any(L.sh_up.type, L.sh_up.dev, L.sh_up.row_bytes, I.d_f16_act, I.d_sh_u, sub, kNFFExp, kNE);
                    }
                }
                if (I.has_sm80_tc && L.sh_down.type == kGgmlTypeQ8_0) {
                    swiglu_mul_q8_act(I.d_sh_g, I.d_sh_u, I.d_q8_act, sub, kNFFExp, I.stream);
                    gemm_q8_0(L.sh_down.dev, I.d_q8_act, I.d_shared_out, sub, kNE, kNFFExp, I.stream);
                } else {
                    swiglu_mul(I.d_sh_g, I.d_sh_u, I.d_sh_g, sub * kNFFExp, I.stream);
                    f32_to_f16(I.d_sh_g, I.d_f16_act, static_cast<int64_t>(sub) * kNFFExp, I.stream);
                    I.prefill_gemm_any(L.sh_down.type, L.sh_down.dev, L.sh_down.row_bytes, I.d_f16_act, I.d_shared_out, sub, kNE, kNFFExp);
                }

                // Routed MoE
                const bool use_q8_tc_moe = (I.has_sm80_tc && L.exp_all_q8);
                if (L.managed_idx >= 0) {
                    verify_commit_hits(I.d_ids, I.expert_cache.hits_ptrs_dev() + L.managed_idx,
                                       1, sub, kTopK, I.stream, sub * kTopK);
                    I.expert_cache.mark_prefill_hits();

                    if (I.stage_dev != nullptr) {
                        if (I.copy_in_flight) {
                            CK(cudaStreamWaitEvent(I.stream, I.ev_copied, 0));
                            I.copy_in_flight = false;
                        }
                        if (use_q8_tc_moe) {
                            const size_t g_all = static_cast<size_t>(kNExp) * L.exp_gate_slice;
                            const size_t u_all = static_cast<size_t>(kNExp) * L.exp_up_slice;
                            moe_q8_prefill_grouped(nullptr, I.stage_dev, L.exp_gate_slice,
                                                   nullptr, I.stage_dev + g_all, L.exp_up_slice,
                                                   nullptr, I.stage_dev + g_all + u_all, L.exp_dn_slice,
                                                   I.d_ids, I.d_wts, I.d_norm,
                                                   I.d_shared_out, I.d_cur, I.d_cur,
                                                   I.d_moe_scratch, I.moe_prefill_scratch_sz,
                                                   sub, I.stream);
                        } else {
                            I.run_moe_prefill_fp16(L, sub, I.stage_dev);
                        }

                        if (I.n_pinned >= 2) {
                            const int next_pi = L.managed_idx + 1;
                            int next_p = -1;
                            if (next_pi < I.n_pinned) {
                                next_p = I.pinned_layers[static_cast<size_t>(next_pi)];
                            } else if (!last_chunk && (n_tokens - (t0 + sub)) >= 2) {
                                next_p = I.pinned_layers[0];
                            }
                            if (next_p >= 0) {
                                CK(cudaEventRecord(I.ev_consumed, I.stream));
                                CK(cudaStreamWaitEvent(I.copy_stream, I.ev_consumed, 0));
                                CK(cudaMemcpyAsync(I.stage_dev, I.layers[static_cast<size_t>(next_p)].pinned_host,
                                                   I.layers[static_cast<size_t>(next_p)].exp_layer_bytes,
                                                   cudaMemcpyHostToDevice, I.copy_stream));
                                CK(cudaEventRecord(I.ev_copied, I.copy_stream));
                                I.staged_layer = next_p;
                                I.copy_in_flight = true;
                            }
                        }
                    } else {
                        if (use_q8_tc_moe && !L.exp_is_pageable) {
                            moe_q8_prefill_grouped(I.expert_cache.gate_ptrs(L.managed_idx), nullptr, 0,
                                                   I.expert_cache.up_ptrs(L.managed_idx), nullptr, 0,
                                                   I.expert_cache.dn_ptrs(L.managed_idx), nullptr, 0,
                                                   I.d_ids, I.d_wts, I.d_norm,
                                                   I.d_shared_out, I.d_cur, I.d_cur,
                                                   I.d_moe_scratch, I.moe_prefill_scratch_sz,
                                                   sub, I.stream);
                        } else {
                            I.run_moe_prefill_fp16(L, sub, nullptr);
                        }
                    }
                } else {
                    if (use_q8_tc_moe) {
                        moe_q8_prefill_grouped(nullptr, L.d_gate_exps, L.exp_gate_slice,
                                               nullptr, L.d_up_exps, L.exp_up_slice,
                                               nullptr, L.d_dn_exps, L.exp_dn_slice,
                                               I.d_ids, I.d_wts, I.d_norm,
                                               I.d_shared_out, I.d_cur, I.d_cur,
                                               I.d_moe_scratch, I.moe_prefill_scratch_sz,
                                               sub, I.stream);
                    } else {
                        I.run_moe_prefill_fp16(L, sub, nullptr);
                    }
                }
            }

            // 3. DSpark tap capture
            if (I.spec_on) {
                const int ti = I.tap_slot_of_layer[l];
                if (ti >= 0) {
                    CK(cudaMemcpyAsync(I.d_taps[ti], I.d_cur, static_cast<size_t>(sub) * kNE * sizeof(float),
                                       cudaMemcpyDeviceToDevice, I.stream));
                }
            }
        }

        if (I.spec_on) {
            const float* tp[Mcpm5Dspark::kNumTaps] = {I.d_taps[0], I.d_taps[1], I.d_taps[2], I.d_taps[3], I.d_taps[4]};
            I.dspark->commit_context(tp, sub, pos0, I.stream);
        }

        if (last_chunk && logits_out != nullptr) {
            const bool out_f32 = is_float_quant(I.output_mat.type);
            rmsnorm_f32_q8_1(I.d_cur + static_cast<size_t>(sub - 1) * kNE, I.d_output_norm,
                             out_f32 ? I.d_norm : nullptr, I.d_q8_1, 1, kNE, I.hp.rms_eps, I.stream);
            gemv_any_multi(I.output_mat.type, I.output_mat.dev, I.output_mat.row_bytes, I.d_q8_1,
                           out_f32 ? I.d_norm : nullptr, I.d_logits, I.vocab, kNE, 1, I.stream);
            CK(cudaMemcpyAsync(logits_out, I.d_logits, static_cast<size_t>(I.vocab) * sizeof(float),
                               cudaMemcpyDeviceToHost, I.stream));
            CK(cudaStreamSynchronize(I.stream));
        }

        I.pos += sub;
        t0 += sub;
    }
}

void GpuModel::step(int32_t tok, int pos, float* logits_out) {
    impl_->step_internal(tok, pos, logits_out, /*sync_argmax=*/false);
}

int GpuModel::spec_step(int32_t tok, int pos, int32_t* out_tokens, int max_out, float* logits_out) {
    Impl& I = *impl_;
    if (out_tokens == nullptr || max_out <= 0) return 0;

    if (!I.spec_on || max_out <= 1) {
        out_tokens[0] = I.step_internal(tok, pos, logits_out, /*sync_argmax=*/true);
        return 1;
    }

    I.expert_cache.begin_decode(I.stream, I.staged_layer, I.copy_in_flight, I.ev_copied);

    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    const int ds_max_drafts = I.dspark->sample_from_anchor()
                                  ? (std::min)(Mcpm5Dspark::kMaxDrafts, I.dspark->block_size())
                                  : (std::min)(Mcpm5Dspark::kMaxDrafts, I.dspark->block_size() - 1);
    int max_m = (std::min)((std::min)(max_out, I.spec_max),
                           (std::min)(ds_max_drafts + 1, (std::max)(1, I.max_context - pos)));

    if (pos < kFlashSplitKeys && pos + max_m > kFlashSplitKeys) {
        max_m = kFlashSplitKeys - pos;
    }
    const int wlim = I.expert_cache.window_limit();
    if (wlim > 0 && wlim < max_m) max_m = wlim;

    if (max_m <= 1) {
        out_tokens[0] = I.step_internal(tok, pos, logits_out, /*sync_argmax=*/true);
        return 1;
    }

    const int max_k = max_m - 1;
    static const bool fixed_k = env_flag_on("SLENDER_MCPM5_SPEC_FIXED");
    int K = max_k;
    if (!fixed_k && max_k >= 3) {
        const int adapt_k = static_cast<int>(std::lround(I.spec_ema_match)) + 1;
        K = (std::max)(2, (std::min)(max_k, adapt_k));
    }

    const int32_t anchor = I.clamp_tok(tok);
    int32_t h_drafts[Mcpm5Dspark::kMaxDrafts] = {};
    float h_confs[Mcpm5Dspark::kMaxDrafts] = {};
    I.dspark->draft_block(anchor, pos, K, I.d_tok_embd_uva, I.output_mat.dev, h_drafts, h_confs, I.stream,
                          I.tok_embd_type, I.tok_embd_row_bytes, I.output_mat.type, I.output_mat.row_bytes);
    const auto t1 = Clock::now();

    static const float conf_thresh = []() -> float {
        const char* e = std::getenv("SLENDER_MCPM5_CONF_THRESH");
        return (e != nullptr && e[0] != '\0') ? std::strtof(e, nullptr) : 0.25f;
    }();
    int K_eff = K;
    if (!fixed_k && conf_thresh > 0.0f && K > 0) {
        int keep = 0;
        for (int i = 0; i < K; ++i) {
            if (h_confs[i] < conf_thresh) break;
            keep = i + 1;
        }
        K_eff = keep;
    }
    const int M = K_eff + 1;
    const bool verify_mode = (M > 1);

    int32_t h_toks[kMaxVerify] = {};
    h_toks[0] = anchor;
    for (int i = 0; i < K_eff; ++i) h_toks[i + 1] = I.clamp_tok(h_drafts[i]);
    const int32_t h_pos0 = pos;
    CK(cudaMemcpyAsync(I.d_toks, h_toks, static_cast<size_t>(M) * sizeof(int32_t),
                       cudaMemcpyHostToDevice, I.stream));
    CK(cudaMemcpyAsync(I.d_pos0, &h_pos0, sizeof(int32_t), cudaMemcpyHostToDevice, I.stream));

    const int bucket = bucket_index_for(static_cast<int64_t>(pos) + M);
    I.run_decode_verify(M, bucket, verify_mode);

    CK(cudaMemcpyAsync(I.h_step_args->argmax, I.d_argmax, static_cast<size_t>(M) * sizeof(int32_t),
                       cudaMemcpyDeviceToHost, I.stream));
    CK(cudaStreamSynchronize(I.stream));
    const auto t2 = Clock::now();

    int a = 0;
    if (K_eff == 0) {
        out_tokens[a++] = I.h_step_args->argmax[0];
    } else {
        for (int i = 0; i < K_eff; ++i) {
            out_tokens[a++] = I.h_step_args->argmax[i];
            if (I.h_step_args->argmax[i] != h_drafts[i]) break;
        }
        if (a == K_eff && I.h_step_args->argmax[K_eff - 1] == h_drafts[K_eff - 1]) {
            out_tokens[a++] = I.h_step_args->argmax[K_eff];
        }
    }
    const int m_match = a - 1;

    static const bool dbg_spec = env_flag_on("SLENDER_MCPM5_DSPARK_DEBUG");
    if (dbg_spec && I.spec_steps < 6) {
        std::fprintf(stderr, "mcpm5gpu DSPARK_DBG step=%llu pos=%d anchor=%d match=%d/%d (K=%d) | draft=[",
                     (unsigned long long) I.spec_steps, pos, anchor, m_match, K_eff, K);
        for (int i = 0; i < K_eff; ++i) std::fprintf(stderr, "%d(%.2f)%s", h_drafts[i], h_confs[i], i + 1 < K_eff ? "," : "");
        std::fprintf(stderr, "] target=[");
        for (int i = 0; i < M; ++i) std::fprintf(stderr, "%d%s", I.h_step_args->argmax[i], i + 1 < M ? "," : "");
        std::fprintf(stderr, "]\n");
    }

    if (logits_out != nullptr) {
        CK(cudaMemcpyAsync(logits_out, I.d_logits + static_cast<size_t>(a - 1) * static_cast<size_t>(I.vocab),
                           static_cast<size_t>(I.vocab) * sizeof(float), cudaMemcpyDeviceToHost, I.stream));
    }

    if (verify_mode && I.expert_cache.n_managed() > 0) {
        verify_commit_hits(I.d_verify_ids_all, I.expert_cache.hits_ptrs_dev(),
                           I.expert_cache.n_managed(), a, kTopK, I.stream, kMaxVerify * kTopK);
    }
    const float* tp[Mcpm5Dspark::kNumTaps] = {I.d_taps[0], I.d_taps[1], I.d_taps[2], I.d_taps[3], I.d_taps[4]};
    I.dspark->commit_context(tp, a, pos, I.stream);
    I.expert_cache.on_committed_tokens(a, I.stream);
    if (logits_out != nullptr) {
        CK(cudaStreamSynchronize(I.stream));
    }
    I.pos = pos + a;
    const auto t3 = Clock::now();

    ++I.spec_steps;
    I.spec_drafted += static_cast<uint64_t>(K_eff);
    I.spec_accepted += static_cast<uint64_t>(a);
    I.spec_ema_match = 0.75f * I.spec_ema_match + 0.25f * static_cast<float>(m_match);
    I.spec_draft_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    I.spec_verify_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
    I.spec_commit_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
    return a;
}

bool GpuModel::spec_active() const {
    return impl_->spec_on;
}

int GpuModel::vocab_size() const {
    return impl_->vocab;
}

void GpuModel::print_stats() const {
    Impl& I = *impl_;
    I.expert_cache.print_stats(I.stream);
    std::fprintf(stderr,
                 "mcpm5gpu GRAPH: captures=%llu replays=%llu eager=%llu%s\n",
                 (unsigned long long) I.graph_captures,
                 (unsigned long long) I.graph_replays,
                 (unsigned long long) I.eager_steps,
                 I.no_graph ? " (eager)" : "");
    if (I.spec_on && I.spec_steps > 0) {
        const double steps = static_cast<double>(I.spec_steps);
        const double mean_acc = static_cast<double>(I.spec_accepted) / steps;
        const double acc_rate =
            I.spec_drafted > 0 ? (100.0 * static_cast<double>(I.spec_accepted - I.spec_steps) / static_cast<double>(I.spec_drafted)) : 0.0;
        const double total_ms = I.spec_draft_ms + I.spec_verify_ms + I.spec_commit_ms;
        std::fprintf(stderr,
                     "mcpm5gpu DSPARK: %llu verify steps, %llu drafted, %llu accepted (%.2f tok/step, %.1f%% draft accept); "
                     "draft %.2f ms + verify %.2f ms + commit %.2f ms = %.2f ms/step (%.1f eff tok/s)\n",
                     (unsigned long long) I.spec_steps, (unsigned long long) I.spec_drafted,
                     (unsigned long long) I.spec_accepted, mean_acc, acc_rate,
                     I.spec_draft_ms / steps, I.spec_verify_ms / steps, I.spec_commit_ms / steps,
                     total_ms / steps, total_ms > 1e-6 ? (1000.0 * static_cast<double>(I.spec_accepted) / total_ms) : 0.0);
    }
}

}  // namespace slender::mcpm5gpu
