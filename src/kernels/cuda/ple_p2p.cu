// src/kernels/cuda/ple_p2p.cu - Queue 7 Item 7.2: VRAM-Sharded PLX P2P Engram Pool.
//
// Compiles cleanly on:
//   * CUDA (sm_89, sm_120, and sm_75+): full PLX P2P direct gather+dequant kernel + automatic
//     portable pinned-host staging fallback when P2P is unavailable (`p2p_ok == false`).
//   * HIP (`#if defined(__HIPCC__)`): clean warning-free stubs.
#include "slender/kernels/ple_p2p.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <utility>

#if defined(__HIPCC__)

namespace slender::kernels {

struct PleP2pShardPool::Impl {
    PleShard empty_shard{};
    PleQuantFormat fmt = PleQuantFormat::IQ4_NL;
    int head_dim = 0;
    uint32_t row_bytes = 0;
    uint64_t total_rows = 0;
    uint64_t resident_rows = 0;
    const uint8_t* host_fallback = nullptr;
};

PleP2pShardPool::PleP2pShardPool() : impl_(new Impl) {}
PleP2pShardPool::~PleP2pShardPool() { delete impl_; }

PleP2pShardPool::PleP2pShardPool(PleP2pShardPool&& other) noexcept : impl_(other.impl_) {
    other.impl_ = new Impl;
}

PleP2pShardPool& PleP2pShardPool::operator=(PleP2pShardPool&& other) noexcept {
    if (this != &other) {
        delete impl_;
        impl_ = other.impl_;
        other.impl_ = new Impl;
    }
    return *this;
}

bool PleP2pShardPool::init(const uint8_t* host_table, uint64_t total_rows, int head_dim, PleQuantFormat fmt,
                           const PleP2pConfig& cfg, std::string& err, const slender::core::P2PMatrix* p2p) {
    (void) host_table;
    (void) total_rows;
    (void) head_dim;
    (void) fmt;
    (void) cfg;
    (void) p2p;
    err = "PleP2pShardPool is not enabled on HIP builds (use /dev/shm or mmap PLE table)";
    return false;
}

bool PleP2pShardPool::init_from_table(const PleTable& table, const PleP2pConfig& cfg, std::string& err,
                                      const slender::core::P2PMatrix* p2p, const std::string& gguf_path) {
    (void) table;
    (void) cfg;
    (void) p2p;
    (void) gguf_path;
    err = "PleP2pShardPool is not enabled on HIP builds (use /dev/shm or mmap PLE table)";
    return false;
}

bool PleP2pShardPool::init_from_gguf(const std::string& gguf_path, const PleP2pConfig& cfg, std::string& err,
                                     const slender::core::P2PMatrix* p2p, const uint8_t* host_fallback) {
    (void) gguf_path;
    (void) cfg;
    (void) p2p;
    (void) host_fallback;
    err = "PleP2pShardPool is not enabled on HIP builds (use /dev/shm or mmap PLE table)";
    return false;
}

void PleP2pShardPool::reset() {}
bool PleP2pShardPool::valid() const { return false; }
bool PleP2pShardPool::is_full_table() const { return false; }
int PleP2pShardPool::num_shards() const { return 0; }
const PleShard& PleP2pShardPool::shard(int idx) const {
    (void) idx;
    return impl_->empty_shard;
}
PleP2pShardTable PleP2pShardPool::shard_table() const { return PleP2pShardTable{}; }
uint64_t PleP2pShardPool::total_rows() const { return impl_->total_rows; }
uint64_t PleP2pShardPool::resident_rows() const { return impl_->resident_rows; }
int PleP2pShardPool::head_dim() const { return impl_->head_dim; }
uint32_t PleP2pShardPool::row_bytes() const { return impl_->row_bytes; }
PleQuantFormat PleP2pShardPool::format() const { return impl_->fmt; }
bool PleP2pShardPool::p2p_can(int local_dev, int owner_dev) const { return local_dev == owner_dev; }
bool PleP2pShardPool::p2p_ready_for(int local_dev) const {
    (void) local_dev;
    return false;
}
int PleP2pShardPool::owner_shard_for_row(uint64_t row_id) const {
    (void) row_id;
    return -1;
}
int PleP2pShardPool::owner_device_for_row(uint64_t row_id) const {
    (void) row_id;
    return -1;
}
void PleP2pShardPool::set_host_fallback(const uint8_t* host_table) { impl_->host_fallback = host_table; }
const uint8_t* PleP2pShardPool::host_fallback() const { return impl_->host_fallback; }

bool PleP2pShardPool::gather_dequant(int local_dev, const uint32_t* h_rows, int64_t n_rows, float* d_out,
                                     void* stream) const {
    (void) local_dev;
    (void) h_rows;
    (void) n_rows;
    (void) d_out;
    (void) stream;
    return false;
}

bool PleP2pShardPool::gather_dequant_device_rows(int local_dev, const uint32_t* d_rows, int64_t n_rows, float* d_out,
                                                 void* stream) const {
    (void) local_dev;
    (void) d_rows;
    (void) n_rows;
    (void) d_out;
    (void) stream;
    return false;
}

std::string PleP2pShardPool::summary() const { return "ple_p2p: disabled (HIP stub)"; }

void ple_p2p_gather_dequant_launch(const PleP2pShardTable& table, const uint32_t* d_rows, int64_t n_rows,
                                   int head_dim, PleQuantFormat fmt, float* d_out, void* stream) {
    (void) table;
    (void) d_rows;
    (void) n_rows;
    (void) head_dim;
    (void) fmt;
    (void) d_out;
    (void) stream;
}

}  // namespace slender::kernels

#else  // !defined(__HIPCC__) - CUDA implementation

#include "slender/artifact/gguf_reader.hpp"
#include "slender/core/p2p.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace slender::kernels {
namespace {

struct ScopedCudaDev {
    int prev = 0;
    bool restore = false;
    explicit ScopedCudaDev(int dev) {
        if (dev >= 0 && cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
            if (cudaSetDevice(dev) == cudaSuccess) {
                restore = true;
            } else {
                cudaGetLastError();
            }
        }
    }
    ~ScopedCudaDev() {
        if (restore) {
            if (cudaSetDevice(prev) != cudaSuccess) cudaGetLastError();
        }
    }
    ScopedCudaDev(const ScopedCudaDev&) = delete;
    ScopedCudaDev& operator=(const ScopedCudaDev&) = delete;
};

__constant__ int8_t kPleP2pIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// Shared device dequantization helper used by BOTH the direct P2P kernel and the non-P2P staged
// fallback kernel, guaranteeing bitwise-identical F32 outputs on P2P and non-P2P motherboards.
__device__ __forceinline__ float ple_p2p_dequant_elem(const uint8_t* row_buf, int e, PleQuantFormat fmt) {
    if (fmt == PleQuantFormat::Q8_0) {
        const int b = e >> 5;
        const int j = e & 31;
        const uint8_t* blk = row_buf + b * 34;
        const unsigned short dbits = (unsigned short) ((uint16_t) blk[0] | ((uint16_t) blk[1] << 8));
        const float d = __half2float(__ushort_as_half(dbits));
        return d * (float) (int8_t) blk[2 + j];
    }
    if (fmt == PleQuantFormat::IQ4_NL) {
        const int b = e >> 5;
        const int j = e & 31;
        const uint8_t* blk = row_buf + b * 18;
        const unsigned short dbits = (unsigned short) ((uint16_t) blk[0] | ((uint16_t) blk[1] << 8));
        const float d = __half2float(__ushort_as_half(dbits));
        const uint8_t q = blk[2 + (j & 15)];
        return d * (float) kPleP2pIq4Nl[j < 16 ? (q & 15) : (q >> 4)];
    }
    const uint32_t bits = (uint32_t) row_buf[2 * e] | ((uint32_t) row_buf[2 * e + 1] << 8);
    return __uint_as_float(bits << 16);
}

// Single-kernel PLX P2P gather + dequant:
//   * 1 CTA per requested row (`blockIdx.x` in `[0, n_rows)`).
//   * Resolves the owning GPU shard via `tab.shard_ptrs[0..n_shards-1]` (up to 8 GPUs).
//   * Stages the quantized row once through shared memory so peer PCIe reads are coalesced.
//   * Dequantizes `Q8_0` (136/170 B), `IQ4_NL` (72/90 B), or `BF16` (256/320 B) directly into `out`.
__global__ void ple_p2p_gather_dequant_kernel(PleP2pShardTable tab,
                                              const uint32_t* __restrict__ d_rows,
                                              int64_t n_rows,
                                              int head_dim,
                                              uint32_t row_bytes,
                                              PleQuantFormat fmt,
                                              float* __restrict__ out) {
    const int64_t r = (int64_t) blockIdx.x;
    if (r >= n_rows) return;

    const uint64_t row_id = (uint64_t) d_rows[r];
    const uint8_t* src = nullptr;
#pragma unroll
    for (int s = 0; s < PleP2pShardTable::kMaxShards; ++s) {
        if (s < tab.n_shards && row_id >= tab.row_begin[s] && row_id < tab.row_end[s]) {
            src = tab.shard_ptrs[s] + (row_id - tab.row_begin[s]) * (uint64_t) row_bytes;
            break;
        }
    }

    float* row_out = out + r * (int64_t) head_dim;
    if (src == nullptr) {
        for (int e = (int) threadIdx.x; e < head_dim; e += (int) blockDim.x) {
            row_out[e] = 0.0f;
        }
        return;
    }

    __shared__ uint8_t s_row[PLE_ROW_BYTES_MAX];
    for (uint32_t off = (uint32_t) threadIdx.x; off < row_bytes; off += (uint32_t) blockDim.x) {
        s_row[off] = src[off];
    }
    __syncthreads();

    for (int e = (int) threadIdx.x; e < head_dim; e += (int) blockDim.x) {
        row_out[e] = ple_p2p_dequant_elem(s_row, e, fmt);
    }
}

// Local dequantization kernel for the non-P2P pinned-host staging fallback path.
__global__ void ple_staged_dequant_kernel(const uint8_t* __restrict__ staged_raw,
                                          int64_t n_rows,
                                          int head_dim,
                                          uint32_t row_bytes,
                                          PleQuantFormat fmt,
                                          float* __restrict__ out) {
    const int64_t r = (int64_t) blockIdx.x;
    if (r >= n_rows) return;

    const uint8_t* row_src = staged_raw + r * (int64_t) row_bytes;
    float* row_out = out + r * (int64_t) head_dim;
    for (int e = (int) threadIdx.x; e < head_dim; e += (int) blockDim.x) {
        row_out[e] = ple_p2p_dequant_elem(row_src, e, fmt);
    }
}

inline unsigned ple_threads_for_head_dim(int head_dim) {
    if (head_dim <= 128) return 128u;
    if (head_dim <= 160) return 160u;
    if (head_dim <= 256) return (unsigned) ((head_dim + 31) & ~31);
    return 256u;
}

// Fill one quantized row slot with canonical bytes that decode to +0.0f (never -0.0f).
void fill_zero_quant_row(uint8_t* dst, PleQuantFormat fmt, int head_dim, uint32_t row_bytes) {
    if (fmt == PleQuantFormat::IQ4_NL) {
        // Code 8 has codebook value +1, so FP16 scale 0.0 * (+1) = +0.0f (0x00 nibbles would yield -0.0f).
        const int n_blk = head_dim / 32;
        for (int b = 0; b < n_blk; ++b) {
            uint8_t* blk = dst + (size_t) b * 18;
            blk[0] = 0;
            blk[1] = 0;
            std::memset(blk + 2, 0x88, 16);
        }
    } else {
        std::memset(dst, 0, row_bytes);
    }
}

bool format_from_ple_format(PleFormat in, PleQuantFormat& out) {
    switch (in) {
        case PleFormat::IQ4_NL:
            out = PleQuantFormat::IQ4_NL;
            return true;
        case PleFormat::Q8_0:
            out = PleQuantFormat::Q8_0;
            return true;
        case PleFormat::BF16:
            out = PleQuantFormat::BF16;
            return true;
        default:
            return false;
    }
}

struct LocalStaging {
    static constexpr int kRowsRing = 4;
    int device = -1;

    // P2P host-rows async upload ring (4 slots -> back-to-back async launches never stall).
    uint32_t* h_rows_ring[kRowsRing] = {};
    uint32_t* d_rows_ring[kRowsRing] = {};
    cudaEvent_t rows_done_ev[kRowsRing] = {};
    bool rows_pending[kRowsRing] = {};
    int rows_slot = 0;
    int64_t rows_cap = 0;

    // Non-P2P pinned-host + local-device staging buffers.
    uint8_t* h_stage_raw = nullptr;
    uint8_t* d_stage_raw = nullptr;
    cudaEvent_t stage_consumed_ev = nullptr;
    bool stage_consumed_pending = false;
    int64_t stage_cap = 0;

    void destroy() {
        if (device < 0) return;
        ScopedCudaDev on(device);
        for (int k = 0; k < kRowsRing; ++k) {
            if (rows_done_ev[k]) {
                if (rows_pending[k]) cudaEventSynchronize(rows_done_ev[k]);
                cudaEventDestroy(rows_done_ev[k]);
                rows_done_ev[k] = nullptr;
            }
            rows_pending[k] = false;
            if (d_rows_ring[k]) {
                cudaFree(d_rows_ring[k]);
                d_rows_ring[k] = nullptr;
            }
            if (h_rows_ring[k]) {
                cudaFreeHost(h_rows_ring[k]);
                h_rows_ring[k] = nullptr;
            }
        }
        rows_cap = 0;
        if (stage_consumed_ev) {
            if (stage_consumed_pending) cudaEventSynchronize(stage_consumed_ev);
            cudaEventDestroy(stage_consumed_ev);
            stage_consumed_ev = nullptr;
        }
        stage_consumed_pending = false;
        if (d_stage_raw) {
            cudaFree(d_stage_raw);
            d_stage_raw = nullptr;
        }
        if (h_stage_raw) {
            cudaFreeHost(h_stage_raw);
            h_stage_raw = nullptr;
        }
        stage_cap = 0;
        device = -1;
    }

    bool ensure_rows_ring(int dev, int64_t need_rows) {
        if (device < 0) device = dev;
        if (need_rows <= rows_cap && d_rows_ring[0] != nullptr) return true;
        ScopedCudaDev on(dev);
        for (int k = 0; k < kRowsRing; ++k) {
            if (rows_done_ev[k] && rows_pending[k]) {
                cudaEventSynchronize(rows_done_ev[k]);
                rows_pending[k] = false;
            }
        }
        const int64_t new_cap = std::max<int64_t>(need_rows, std::max<int64_t>(256, rows_cap * 2));
        uint32_t* new_h[kRowsRing] = {};
        uint32_t* new_d[kRowsRing] = {};
        bool ok = true;
        for (int k = 0; k < kRowsRing && ok; ++k) {
            if (cudaHostAlloc((void**) &new_h[k], (size_t) new_cap * sizeof(uint32_t), cudaHostAllocPortable) !=
                cudaSuccess) {
                cudaGetLastError();
                ok = false;
                break;
            }
            if (cudaMalloc((void**) &new_d[k], (size_t) new_cap * sizeof(uint32_t)) != cudaSuccess) {
                cudaGetLastError();
                ok = false;
                break;
            }
            if (!rows_done_ev[k]) {
                if (cudaEventCreateWithFlags(&rows_done_ev[k], cudaEventDisableTiming) != cudaSuccess) {
                    cudaGetLastError();
                    ok = false;
                    break;
                }
            }
        }
        if (!ok) {
            for (int k = 0; k < kRowsRing; ++k) {
                if (new_h[k]) cudaFreeHost(new_h[k]);
                if (new_d[k]) cudaFree(new_d[k]);
            }
            return false;
        }
        for (int k = 0; k < kRowsRing; ++k) {
            if (h_rows_ring[k]) cudaFreeHost(h_rows_ring[k]);
            if (d_rows_ring[k]) cudaFree(d_rows_ring[k]);
            h_rows_ring[k] = new_h[k];
            d_rows_ring[k] = new_d[k];
        }
        rows_cap = new_cap;
        return true;
    }

    bool ensure_stage(int dev, int64_t need_rows, uint32_t row_bytes) {
        if (device < 0) device = dev;
        ScopedCudaDev on(dev);
        if (stage_consumed_ev && stage_consumed_pending) {
            cudaEventSynchronize(stage_consumed_ev);
            stage_consumed_pending = false;
        }
        if (need_rows <= stage_cap && h_stage_raw != nullptr && d_stage_raw != nullptr) return true;

        const int64_t new_cap = std::max<int64_t>(need_rows, std::max<int64_t>(256, stage_cap * 2));
        const size_t raw_bytes = (size_t) new_cap * (size_t) row_bytes;
        uint8_t* new_h = nullptr;
        uint8_t* new_d = nullptr;
        if (cudaHostAlloc((void**) &new_h, raw_bytes, cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (cudaMalloc((void**) &new_d, raw_bytes) != cudaSuccess) {
            cudaGetLastError();
            cudaFreeHost(new_h);
            return false;
        }
        if (!stage_consumed_ev) {
            if (cudaEventCreateWithFlags(&stage_consumed_ev, cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                cudaFree(new_d);
                cudaFreeHost(new_h);
                return false;
            }
        }
        if (h_stage_raw) cudaFreeHost(h_stage_raw);
        if (d_stage_raw) cudaFree(d_stage_raw);
        h_stage_raw = new_h;
        d_stage_raw = new_d;
        stage_cap = new_cap;
        return true;
    }
};

}  // namespace

struct PleP2pShardPool::Impl {
    std::vector<PleShard> shards;
    std::vector<cudaStream_t> owner_streams;
    std::vector<cudaEvent_t> owner_done_events;
    PleShard empty_shard{};

    uint64_t total_rows = 0;
    uint64_t resident_rows = 0;
    int head_dim = 0;
    uint32_t row_bytes = 0;
    PleQuantFormat fmt = PleQuantFormat::IQ4_NL;
    const uint8_t* host_fallback = nullptr;
    int64_t initial_staging_rows = 256;

    slender::core::P2PMatrix p2p_matrix;
    bool has_explicit_p2p = false;

    mutable std::mutex stage_mu;
    mutable std::vector<LocalStaging> local_staging;

    LocalStaging& staging_for(int dev) const {
        for (auto& ls : local_staging) {
            if (ls.device == dev) return ls;
        }
        local_staging.emplace_back();
        local_staging.back().device = dev;
        return local_staging.back();
    }

    int find_shard(uint64_t row_id) const {
        for (size_t s = 0; s < shards.size(); ++s) {
            if (row_id >= shards[s].row_begin && row_id < shards[s].row_end) return (int) s;
        }
        return -1;
    }

    bool p2p_can_pair(int local_dev, int owner_dev) const {
        if (local_dev == owner_dev) return true;
        int li = -1, oi = -1;
        for (size_t i = 0; i < p2p_matrix.devs.size(); ++i) {
            if (p2p_matrix.devs[i] == local_dev) li = (int) i;
            if (p2p_matrix.devs[i] == owner_dev) oi = (int) i;
        }
        if (li >= 0 && oi >= 0) return p2p_matrix.can(li, oi);
        if (!has_explicit_p2p) return slender::core::p2p_verified(local_dev, owner_dev);
        return false;
    }

    // Allocate device shards across `cfg.devs` and configure P2P matrix without uploading data yet.
    bool alloc_shards(uint64_t total_rows_in, int head_dim_in, PleQuantFormat fmt_in,
                      const PleP2pConfig& cfg, const slender::core::P2PMatrix* p2p,
                      const uint8_t* host_fallback_in, std::string& err) {
        const uint32_t rb = ple_quant_row_bytes(fmt_in, head_dim_in);
        if (total_rows_in == 0 || rb == 0 || rb > (uint32_t) PLE_ROW_BYTES_MAX) {
            err = "PleP2pShardPool::init: invalid total_rows, head_dim, or PleQuantFormat";
            return false;
        }
        if (cfg.devs.empty() || (int) cfg.devs.size() > PleP2pShardPool::kMaxShards) {
            err = "PleP2pShardPool::init: devs must contain 1.." + std::to_string(PleP2pShardPool::kMaxShards) + " GPUs";
            return false;
        }
        if (!cfg.per_gpu_budget_bytes.empty() && cfg.per_gpu_budget_bytes.size() != cfg.devs.size()) {
            err = "PleP2pShardPool::init: per_gpu_budget_bytes size must match devs size";
            return false;
        }

        int dev_count = 0;
        if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
            cudaGetLastError();
            err = "PleP2pShardPool::init: no CUDA devices available";
            return false;
        }
        for (size_t i = 0; i < cfg.devs.size(); ++i) {
            if (cfg.devs[i] < 0 || cfg.devs[i] >= dev_count) {
                err = "PleP2pShardPool::init: invalid CUDA device ordinal " + std::to_string(cfg.devs[i]);
                return false;
            }
            for (size_t j = i + 1; j < cfg.devs.size(); ++j) {
                if (cfg.devs[i] == cfg.devs[j]) {
                    err = "PleP2pShardPool::init: duplicate device ordinal " + std::to_string(cfg.devs[i]);
                    return false;
                }
            }
        }

        const size_t n_devs = cfg.devs.size();
        std::vector<uint64_t> cap_rows(n_devs, 0);
        uint64_t sum_cap_rows = 0;
        for (size_t i = 0; i < n_devs; ++i) {
            uint64_t budget = 0;
            if (!cfg.per_gpu_budget_bytes.empty()) {
                budget = cfg.per_gpu_budget_bytes[i];
            } else {
                ScopedCudaDev on(cfg.devs[i]);
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                    cudaGetLastError();
                    err = "PleP2pShardPool::init: cudaMemGetInfo failed on GPU " + std::to_string(cfg.devs[i]);
                    return false;
                }
                budget = (uint64_t) free_b > cfg.reserve_bytes_per_gpu ? (uint64_t) free_b - cfg.reserve_bytes_per_gpu : 0;
            }
            cap_rows[i] = budget / rb;
            if (sum_cap_rows > std::numeric_limits<uint64_t>::max() - cap_rows[i]) {
                sum_cap_rows = std::numeric_limits<uint64_t>::max();
            } else {
                sum_cap_rows += cap_rows[i];
            }
        }

        if (sum_cap_rows == 0) {
            err = "PleP2pShardPool::init: no GPU VRAM available after reserve for PLE sharding";
            return false;
        }
        if (sum_cap_rows < total_rows_in && !cfg.allow_partial) {
            char buf[256];
            std::snprintf(buf, sizeof buf,
                          "PleP2pShardPool::init: table requires %.2f GiB (%llu rows x %u B) but GPUs offer %.2f GiB "
                          "(set allow_partial=true for hot-row sharding)",
                          (double) (total_rows_in * (uint64_t) rb) / (1ull << 30), (unsigned long long) total_rows_in, rb,
                          (double) (sum_cap_rows * (uint64_t) rb) / (1ull << 30));
            err = buf;
            return false;
        }

        const uint64_t target_rows = std::min<uint64_t>(total_rows_in, sum_cap_rows);
        std::vector<uint64_t> assign(n_devs, 0);
        if (target_rows == sum_cap_rows) {
            assign = cap_rows;
        } else {
            uint64_t assigned = 0;
            for (size_t i = 0; i < n_devs; ++i) {
                const long double frac = (long double) cap_rows[i] / (long double) sum_cap_rows;
                uint64_t r = (uint64_t) (frac * (long double) target_rows);
                if (r > cap_rows[i]) r = cap_rows[i];
                assign[i] = r;
                assigned += r;
            }
            uint64_t rem = target_rows > assigned ? target_rows - assigned : 0;
            while (rem > 0) {
                bool progress = false;
                for (size_t i = 0; i < n_devs && rem > 0; ++i) {
                    if (assign[i] < cap_rows[i]) {
                        const uint64_t give = std::min<uint64_t>(rem, cap_rows[i] - assign[i]);
                        const uint64_t step = rem <= n_devs ? 1ull : give;
                        assign[i] += step;
                        rem -= step;
                        progress = true;
                    }
                }
                if (!progress) break;
            }
        }

        if (p2p != nullptr) {
            p2p_matrix = *p2p;
            has_explicit_p2p = true;
        } else {
            p2p_matrix = slender::core::enable_p2p_matrix(cfg.devs, /*probe_bw=*/false);
            has_explicit_p2p = false;
        }

        total_rows = total_rows_in;
        head_dim = head_dim_in;
        row_bytes = rb;
        fmt = fmt_in;
        host_fallback = host_fallback_in;
        initial_staging_rows = std::max<int64_t>(16, cfg.initial_staging_rows);

        uint64_t cursor = 0;
        for (size_t i = 0; i < n_devs; ++i) {
            if (assign[i] == 0) continue;
            const int dev = cfg.devs[i];
            const uint64_t r0 = cursor;
            const uint64_t r1 = cursor + assign[i];
            const uint64_t bytes_u64 = assign[i] * (uint64_t) rb;
            if (bytes_u64 > (uint64_t) std::numeric_limits<size_t>::max()) {
                err = "PleP2pShardPool::init: shard size exceeds size_t on GPU " + std::to_string(dev);
                return false;
            }
            const size_t bytes = (size_t) bytes_u64;

            ScopedCudaDev on(dev);
            uint8_t* d_ptr = nullptr;
            cudaError_t ce = cudaMalloc((void**) &d_ptr, bytes);
            if (ce != cudaSuccess) {
                cudaGetLastError();
                err = "PleP2pShardPool::init: cudaMalloc(" + std::to_string(bytes >> 20) + " MiB) failed on GPU " +
                      std::to_string(dev) + ": " + cudaGetErrorString(ce);
                return false;
            }
            cudaStream_t st = nullptr;
            ce = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
            if (ce != cudaSuccess) {
                cudaGetLastError();
                cudaFree(d_ptr);
                err = "PleP2pShardPool::init: cudaStreamCreateWithFlags failed on GPU " + std::to_string(dev);
                return false;
            }
            cudaEvent_t ev = nullptr;
            ce = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
            if (ce != cudaSuccess) {
                cudaGetLastError();
                cudaStreamDestroy(st);
                cudaFree(d_ptr);
                err = "PleP2pShardPool::init: cudaEventCreateWithFlags failed on GPU " + std::to_string(dev);
                return false;
            }

            PleShard sh;
            sh.device = dev;
            sh.row_begin = r0;
            sh.row_end = r1;
            sh.dev_ptr = d_ptr;
            sh.bytes = bytes;
            shards.push_back(sh);
            owner_streams.push_back(st);
            owner_done_events.push_back(ev);
            cursor = r1;
        }
        resident_rows = cursor;
        return !shards.empty();
    }
};

PleP2pShardPool::PleP2pShardPool() : impl_(new Impl) {}

PleP2pShardPool::~PleP2pShardPool() {
    reset();
    delete impl_;
}

PleP2pShardPool::PleP2pShardPool(PleP2pShardPool&& other) noexcept : impl_(other.impl_) {
    other.impl_ = new Impl;
}

PleP2pShardPool& PleP2pShardPool::operator=(PleP2pShardPool&& other) noexcept {
    if (this != &other) {
        reset();
        delete impl_;
        impl_ = other.impl_;
        other.impl_ = new Impl;
    }
    return *this;
}

void PleP2pShardPool::reset() {
    if (!impl_) return;
    {
        std::lock_guard<std::mutex> lk(impl_->stage_mu);
        for (auto& ls : impl_->local_staging) ls.destroy();
        impl_->local_staging.clear();
    }
    for (size_t s = 0; s < impl_->shards.size(); ++s) {
        const int dev = impl_->shards[s].device;
        ScopedCudaDev on(dev);
        if (s < impl_->owner_done_events.size() && impl_->owner_done_events[s]) {
            cudaEventDestroy(impl_->owner_done_events[s]);
        }
        if (s < impl_->owner_streams.size() && impl_->owner_streams[s]) {
            cudaStreamDestroy(impl_->owner_streams[s]);
        }
        if (impl_->shards[s].dev_ptr) {
            cudaFree(impl_->shards[s].dev_ptr);
        }
    }
    impl_->shards.clear();
    impl_->owner_streams.clear();
    impl_->owner_done_events.clear();
    impl_->total_rows = 0;
    impl_->resident_rows = 0;
    impl_->head_dim = 0;
    impl_->row_bytes = 0;
    impl_->host_fallback = nullptr;
    impl_->p2p_matrix = slender::core::P2PMatrix{};
    impl_->has_explicit_p2p = false;
}

bool PleP2pShardPool::init(const uint8_t* host_table, uint64_t total_rows, int head_dim, PleQuantFormat fmt,
                           const PleP2pConfig& cfg, std::string& err, const slender::core::P2PMatrix* p2p) {
    reset();
    if (!impl_->alloc_shards(total_rows, head_dim, fmt, cfg, p2p, host_table, err)) {
        reset();
        return false;
    }

    const uint32_t rb = impl_->row_bytes;
    constexpr size_t kCopyChunk = 256ull << 20;  // 256 MiB per H2D chunk
    for (const auto& sh : impl_->shards) {
        ScopedCudaDev on(sh.device);
        if (host_table != nullptr) {
            const uint8_t* src = host_table + sh.row_begin * (uint64_t) rb;
            size_t copied = 0;
            while (copied < sh.bytes) {
                const size_t chunk = std::min<size_t>(kCopyChunk, sh.bytes - copied);
                const cudaError_t ce = cudaMemcpy(sh.dev_ptr + copied, src + copied, chunk, cudaMemcpyHostToDevice);
                if (ce != cudaSuccess) {
                    cudaGetLastError();
                    err = "PleP2pShardPool::init: H2D upload failed on GPU " + std::to_string(sh.device) + ": " +
                          cudaGetErrorString(ce);
                    reset();
                    return false;
                }
                copied += chunk;
            }
        } else {
            (void) cudaMemset(sh.dev_ptr, 0, sh.bytes);
        }
    }
    return !impl_->shards.empty();
}

bool PleP2pShardPool::init_from_gguf(const std::string& gguf_path, const PleP2pConfig& cfg, std::string& err,
                                     const slender::core::P2PMatrix* p2p, const uint8_t* host_fallback) {
    reset();
    if (gguf_path.empty()) {
        err = "PleP2pShardPool::init_from_gguf: empty GGUF path";
        return false;
    }

    // Parse GGUF header in a narrow scope so any internal mmap is unmapped BEFORE streaming reads
    // (critical when the process also holds a Direct-I/O PleReader handle on the same file).
    uint64_t table_file_offset = 0;
    uint64_t total_rows_u64 = 0;
    int head_dim_i = 0;
    PleQuantFormat qfmt = PleQuantFormat::IQ4_NL;
    uint32_t rb = 0;
    try {
        slender::GgufFile gf(gguf_path);
        const slender::TensorInfo* t = gf.find("per_layer_token_embd.weight");
        if (t == nullptr) {
            err = "PleP2pShardPool::init_from_gguf: per_layer_token_embd.weight not found in " + gguf_path;
            return false;
        }
        const char* tname = t->type_name();
        if (std::strcmp(tname, "Q8_0") == 0) {
            qfmt = PleQuantFormat::Q8_0;
        } else if (std::strcmp(tname, "IQ4_NL") == 0) {
            qfmt = PleQuantFormat::IQ4_NL;
        } else if (std::strcmp(tname, "BF16") == 0) {
            qfmt = PleQuantFormat::BF16;
        } else {
            err = std::string("PleP2pShardPool::init_from_gguf: unsupported PLE format ") + tname +
                  " (supported: Q8_0, IQ4_NL, BF16)";
            return false;
        }
        if (t->shape.size() != 2 || t->shape[0] == 0 || t->shape[1] == 0) {
            err = "PleP2pShardPool::init_from_gguf: unexpected per_layer_token_embd.weight shape";
            return false;
        }
        head_dim_i = (int) t->shape[0];
        total_rows_u64 = t->shape[1];
        rb = ple_quant_row_bytes(qfmt, head_dim_i);
        if (rb == 0 || rb > (uint32_t) PLE_ROW_BYTES_MAX ||
            total_rows_u64 > std::numeric_limits<uint64_t>::max() / (uint64_t) rb ||
            gf.data_start() > gf.file_size()) {
            err = "PleP2pShardPool::init_from_gguf: invalid PLE table geometry or offset in " + gguf_path;
            return false;
        }
        const uint64_t need = total_rows_u64 * (uint64_t) rb;
        const uint64_t have = gf.file_size() - gf.data_start();
        if (t->offset > have || need > have - t->offset) {
            err = "PleP2pShardPool::init_from_gguf: PLE table exceeds file bounds in " + gguf_path;
            return false;
        }
        table_file_offset = gf.data_start() + t->offset;
    } catch (const std::exception& e) {
        err = std::string("PleP2pShardPool::init_from_gguf: ") + e.what();
        return false;
    }

    // Without a host backing pointer, partial sharding cannot serve cold rows; require full table residency.
    PleP2pConfig eff_cfg = cfg;
    if (host_fallback == nullptr) eff_cfg.allow_partial = false;
    if (!impl_->alloc_shards(total_rows_u64, head_dim_i, qfmt, eff_cfg, p2p, host_fallback, err)) {
        reset();
        return false;
    }

    // Stream 16 MiB chunks directly from file -> single reusable pinned host buffer -> each GPU shard.
    constexpr size_t kStreamChunk = 16ull << 20;
    uint8_t* h_buf = nullptr;
    bool h_pinned = false;
    std::vector<uint8_t> h_vec;
    if (cudaHostAlloc((void**) &h_buf, kStreamChunk, cudaHostAllocDefault) == cudaSuccess) {
        h_pinned = true;
    } else {
        cudaGetLastError();
        h_vec.resize(kStreamChunk);
        h_buf = h_vec.data();
    }
    auto free_stage = [&]() {
        if (h_pinned && h_buf != nullptr) {
            cudaFreeHost(h_buf);
            h_buf = nullptr;
            h_pinned = false;
        }
    };

#if !defined(_WIN32)
    const int fd = ::open(gguf_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        free_stage();
        err = "PleP2pShardPool::init_from_gguf: failed to open " + gguf_path + ": " + std::strerror(errno);
        reset();
        return false;
    }
    auto read_exact = [&](uint64_t file_off, uint8_t* dst, size_t len) -> bool {
        size_t got = 0;
        while (got < len) {
            const ssize_t n = ::pread(fd, dst + got, len - got, (off_t) (file_off + got));
            if (n < 0) {
                if (errno == EINTR) continue;
                err = "PleP2pShardPool::init_from_gguf: pread failed on " + gguf_path + ": " + std::strerror(errno);
                return false;
            }
            if (n == 0) {
                err = "PleP2pShardPool::init_from_gguf: unexpected EOF reading " + gguf_path;
                return false;
            }
            got += (size_t) n;
        }
        return true;
    };
#else
    std::ifstream ifs(gguf_path, std::ios::binary);
    if (!ifs) {
        free_stage();
        err = "PleP2pShardPool::init_from_gguf: failed to open " + gguf_path;
        reset();
        return false;
    }
    auto read_exact = [&](uint64_t file_off, uint8_t* dst, size_t len) -> bool {
        ifs.seekg((std::streamoff) file_off, std::ios::beg);
        ifs.read(reinterpret_cast<char*>(dst), (std::streamsize) len);
        if (!ifs || (size_t) ifs.gcount() != len) {
            err = "PleP2pShardPool::init_from_gguf: read failed on " + gguf_path;
            return false;
        }
        return true;
    };
#endif

    for (const auto& sh : impl_->shards) {
        ScopedCudaDev on(sh.device);
        const uint64_t shard_file_base = table_file_offset + sh.row_begin * (uint64_t) rb;
        size_t copied = 0;
        while (copied < sh.bytes) {
            const size_t chunk = std::min<size_t>(kStreamChunk, sh.bytes - copied);
            const uint64_t file_off = shard_file_base + copied;
            if (!read_exact(file_off, h_buf, chunk)) {
#if !defined(_WIN32)
                ::close(fd);
#endif
                free_stage();
                reset();
                return false;
            }
            const cudaError_t ce = cudaMemcpy(sh.dev_ptr + copied, h_buf, chunk, cudaMemcpyHostToDevice);
            if (ce != cudaSuccess) {
                cudaGetLastError();
#if !defined(_WIN32)
                ::close(fd);
#endif
                free_stage();
                err = "PleP2pShardPool::init_from_gguf: H2D upload failed on GPU " + std::to_string(sh.device) +
                      ": " + cudaGetErrorString(ce);
                reset();
                return false;
            }
#if defined(__linux__)
            (void) ::posix_fadvise(fd, (off_t) file_off, (off_t) chunk, POSIX_FADV_DONTNEED);
#endif
            copied += chunk;
        }
    }

#if !defined(_WIN32)
    ::close(fd);
#endif
    free_stage();
    return !impl_->shards.empty();
}

bool PleP2pShardPool::init_from_table(const PleTable& table, const PleP2pConfig& cfg, std::string& err,
                                      const slender::core::P2PMatrix* p2p, const std::string& gguf_path) {
    if (!table.is_open()) {
        err = "PleP2pShardPool::init_from_table: PleTable is not open";
        return false;
    }
    PleQuantFormat qfmt = PleQuantFormat::IQ4_NL;
    if (!format_from_ple_format(table.format_id(), qfmt)) {
        err = std::string("PleP2pShardPool::init_from_table: unsupported PLE format ") + table.format() +
              " (supported: Q8_0, IQ4_NL, BF16)";
        return false;
    }
    const uint8_t* raw = table.raw_data();
    if (raw != nullptr) {
        return init(raw, table.rows(), table.head_dim(), qfmt, cfg, err, p2p);
    }
    if (!gguf_path.empty()) {
        return init_from_gguf(gguf_path, cfg, err, p2p, nullptr);
    }
    err = "PleP2pShardPool::init_from_table: PleTable is in Direct mode (raw_data() == nullptr); "
          "pass gguf_path or call init_from_gguf()";
    return false;
}

bool PleP2pShardPool::valid() const { return impl_ && !impl_->shards.empty() && impl_->row_bytes > 0; }
bool PleP2pShardPool::is_full_table() const { return valid() && impl_->resident_rows >= impl_->total_rows; }
int PleP2pShardPool::num_shards() const { return impl_ ? (int) impl_->shards.size() : 0; }

const PleShard& PleP2pShardPool::shard(int idx) const {
    if (!impl_ || idx < 0 || (size_t) idx >= impl_->shards.size()) return impl_->empty_shard;
    return impl_->shards[(size_t) idx];
}

PleP2pShardTable PleP2pShardPool::shard_table() const {
    PleP2pShardTable tab{};
    if (!impl_) return tab;
    const int n = std::min<int>((int) impl_->shards.size(), kMaxShards);
    tab.n_shards = n;
    for (int i = 0; i < n; ++i) {
        tab.shard_ptrs[i] = impl_->shards[(size_t) i].dev_ptr;
        tab.row_begin[i] = impl_->shards[(size_t) i].row_begin;
        tab.row_end[i] = impl_->shards[(size_t) i].row_end;
    }
    return tab;
}

uint64_t PleP2pShardPool::total_rows() const { return impl_ ? impl_->total_rows : 0; }
uint64_t PleP2pShardPool::resident_rows() const { return impl_ ? impl_->resident_rows : 0; }
int PleP2pShardPool::head_dim() const { return impl_ ? impl_->head_dim : 0; }
uint32_t PleP2pShardPool::row_bytes() const { return impl_ ? impl_->row_bytes : 0; }
PleQuantFormat PleP2pShardPool::format() const { return impl_ ? impl_->fmt : PleQuantFormat::IQ4_NL; }

bool PleP2pShardPool::p2p_can(int local_dev, int owner_dev) const {
    return impl_ ? impl_->p2p_can_pair(local_dev, owner_dev) : (local_dev == owner_dev);
}

bool PleP2pShardPool::p2p_ready_for(int local_dev) const {
    if (!valid()) return false;
    for (const auto& sh : impl_->shards) {
        if (!impl_->p2p_can_pair(local_dev, sh.device)) return false;
    }
    return true;
}

int PleP2pShardPool::owner_shard_for_row(uint64_t row_id) const {
    return impl_ ? impl_->find_shard(row_id) : -1;
}

int PleP2pShardPool::owner_device_for_row(uint64_t row_id) const {
    const int s = owner_shard_for_row(row_id);
    return s >= 0 ? impl_->shards[(size_t) s].device : -1;
}

void PleP2pShardPool::set_host_fallback(const uint8_t* host_table) {
    if (impl_) impl_->host_fallback = host_table;
}

const uint8_t* PleP2pShardPool::host_fallback() const {
    return impl_ ? impl_->host_fallback : nullptr;
}

void ple_p2p_gather_dequant_launch(const PleP2pShardTable& table, const uint32_t* d_rows, int64_t n_rows,
                                   int head_dim, PleQuantFormat fmt, float* d_out, void* stream) {
    if (n_rows <= 0 || !d_rows || !d_out) return;
    const uint32_t rb = ple_quant_row_bytes(fmt, head_dim);
    if (rb == 0 || rb > (uint32_t) PLE_ROW_BYTES_MAX) {
        throw std::invalid_argument("ple_p2p_gather_dequant_launch: invalid head_dim or format");
    }
    const unsigned threads = ple_threads_for_head_dim(head_dim);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    // Chunk only if n_rows exceeds CUDA's 2^31-1 gridDim.x limit.
    constexpr int64_t kMaxGrid = 1ll << 30;
    int64_t done = 0;
    while (done < n_rows) {
        const int64_t chunk = std::min<int64_t>(kMaxGrid, n_rows - done);
        ple_p2p_gather_dequant_kernel<<<(unsigned) chunk, threads, 0, st>>>(
            table, d_rows + done, chunk, head_dim, rb, fmt, d_out + done * (int64_t) head_dim);
        done += chunk;
    }
}

bool PleP2pShardPool::gather_dequant(int local_dev, const uint32_t* h_rows, int64_t n_rows, float* d_out,
                                     void* stream) const {
    if (!valid() || !d_out || n_rows < 0) return false;
    if (n_rows == 0) return true;
    if (!h_rows) return false;

    const bool p2p_ok = p2p_ready_for(local_dev);
    bool needs_host_fallback = false;
    if (!is_full_table() && impl_->host_fallback != nullptr) {
        for (int64_t r = 0; r < n_rows; ++r) {
            const uint64_t row_id = (uint64_t) h_rows[r];
            if (row_id >= impl_->resident_rows && row_id < impl_->total_rows) {
                needs_host_fallback = true;
                break;
            }
        }
    }

    cudaStream_t local_st = static_cast<cudaStream_t>(stream);
    std::lock_guard<std::mutex> lk(impl_->stage_mu);
    LocalStaging& ls = impl_->staging_for(local_dev);

    // ---- Fast P2P path: upload tiny row-id array + ONE direct PLX P2P gather-dequant kernel ----
    if (p2p_ok && !needs_host_fallback) {
        if (!ls.ensure_rows_ring(local_dev, std::max<int64_t>(n_rows, impl_->initial_staging_rows))) {
            return false;
        }
        ScopedCudaDev on(local_dev);
        const int slot = ls.rows_slot;
        ls.rows_slot = (ls.rows_slot + 1) % LocalStaging::kRowsRing;
        if (ls.rows_pending[slot]) {
            if (cudaEventSynchronize(ls.rows_done_ev[slot]) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            ls.rows_pending[slot] = false;
        }
        const size_t idx_bytes = (size_t) n_rows * sizeof(uint32_t);
        std::memcpy(ls.h_rows_ring[slot], h_rows, idx_bytes);
        if (cudaMemcpyAsync(ls.d_rows_ring[slot], ls.h_rows_ring[slot], idx_bytes, cudaMemcpyHostToDevice,
                            local_st) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        ple_p2p_gather_dequant_launch(shard_table(), ls.d_rows_ring[slot], n_rows, impl_->head_dim, impl_->fmt,
                                      d_out, stream);
        if (cudaGetLastError() != cudaSuccess) return false;
        // Record completion AFTER the gather kernel so cross-stream callers never overwrite d_rows_ring[slot]
        // while a prior launch on another stream is still reading it.
        if (cudaEventRecord(ls.rows_done_ev[slot], local_st) == cudaSuccess) {
            ls.rows_pending[slot] = true;
        } else {
            cudaGetLastError();
        }
        return true;
    }

    // ---- Non-P2P fallback (and partial-table host-fallback): pinned host staging D2H -> H2D -> local dequant ----
    const uint32_t rb = impl_->row_bytes;
    if (!ls.ensure_stage(local_dev, std::max<int64_t>(n_rows, impl_->initial_staging_rows), rb)) {
        return false;
    }

    struct RowCopy {
        int64_t dst_row;
        const uint8_t* src_ptr;
    };
    const size_t n_shards = impl_->shards.size();
    std::vector<std::vector<RowCopy>> remote_copies(n_shards);
    std::vector<RowCopy> local_copies;
    local_copies.reserve((size_t) n_rows);
    bool any_host_or_remote = false;

    for (int64_t r = 0; r < n_rows; ++r) {
        const uint64_t row_id = (uint64_t) h_rows[r];
        const int s = impl_->find_shard(row_id);
        if (s >= 0) {
            const PleShard& sh = impl_->shards[(size_t) s];
            const uint8_t* src = sh.dev_ptr + (row_id - sh.row_begin) * (uint64_t) rb;
            if (sh.device == local_dev) {
                local_copies.push_back(RowCopy{r, src});
            } else {
                remote_copies[(size_t) s].push_back(RowCopy{r, src});
                any_host_or_remote = true;
            }
        } else if (row_id < impl_->total_rows && impl_->host_fallback != nullptr) {
            std::memcpy(ls.h_stage_raw + (size_t) r * rb, impl_->host_fallback + row_id * (uint64_t) rb, rb);
            any_host_or_remote = true;
        } else {
            fill_zero_quant_row(ls.h_stage_raw + (size_t) r * rb, impl_->fmt, impl_->head_dim, rb);
            any_host_or_remote = true;
        }
    }

    // Issue async D2H copies on each remote owner GPU's own stream into the portable pinned host staging buffer.
    std::vector<size_t> touched_shards;
    for (size_t s = 0; s < n_shards; ++s) {
        if (remote_copies[s].empty()) continue;
        ScopedCudaDev on(impl_->shards[s].device);
        cudaStream_t owner_st = impl_->owner_streams[s];
        for (const auto& rc : remote_copies[s]) {
            if (cudaMemcpyAsync(ls.h_stage_raw + (size_t) rc.dst_row * rb, rc.src_ptr, rb,
                                cudaMemcpyDeviceToHost, owner_st) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
        }
        if (cudaEventRecord(impl_->owner_done_events[s], owner_st) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        touched_shards.push_back(s);
    }

    // Switch to `local_dev`, wait for all remote owner D2H events, upload pinned staging H2D,
    // copy any local shard rows D2D, and run the bitwise-identical local GPU dequant kernel.
    ScopedCudaDev on(local_dev);
    for (size_t s : touched_shards) {
        if (cudaStreamWaitEvent(local_st, impl_->owner_done_events[s], 0) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
    }
    if (any_host_or_remote) {
        if (cudaMemcpyAsync(ls.d_stage_raw, ls.h_stage_raw, (size_t) n_rows * (size_t) rb,
                            cudaMemcpyHostToDevice, local_st) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
    }
    for (const auto& lc : local_copies) {
        if (cudaMemcpyAsync(ls.d_stage_raw + (size_t) lc.dst_row * rb, lc.src_ptr, rb,
                            cudaMemcpyDeviceToDevice, local_st) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
    }

    const unsigned threads = ple_threads_for_head_dim(impl_->head_dim);
    constexpr int64_t kMaxGrid = 1ll << 30;
    int64_t done = 0;
    while (done < n_rows) {
        const int64_t chunk = std::min<int64_t>(kMaxGrid, n_rows - done);
        ple_staged_dequant_kernel<<<(unsigned) chunk, threads, 0, local_st>>>(
            ls.d_stage_raw + (size_t) done * rb, chunk, impl_->head_dim, rb, impl_->fmt,
            d_out + done * (int64_t) impl_->head_dim);
        done += chunk;
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    // Always record after ple_staged_dequant_kernel so both h_stage_raw and d_stage_raw stay protected
    // across calls on different streams (e.g. decode ple_p2p_stream_ vs prefill stream).
    if (cudaEventRecord(ls.stage_consumed_ev, local_st) == cudaSuccess) {
        ls.stage_consumed_pending = true;
    } else {
        cudaGetLastError();
    }
    return true;
}

bool PleP2pShardPool::gather_dequant_device_rows(int local_dev, const uint32_t* d_rows, int64_t n_rows,
                                                 float* d_out, void* stream) const {
    if (!valid() || !d_out || n_rows < 0) return false;
    if (n_rows == 0) return true;
    if (!d_rows) return false;

    // Pure single-kernel P2P fast path: ZERO host round-trips, CUDA-graph capture safe.
    if (p2p_ready_for(local_dev) && (is_full_table() || impl_->host_fallback == nullptr)) {
        ScopedCudaDev on(local_dev);
        ple_p2p_gather_dequant_launch(shard_table(), d_rows, n_rows, impl_->head_dim, impl_->fmt, d_out, stream);
        return cudaGetLastError() == cudaSuccess;
    }

    // Non-P2P (or partial-table with host fallback): fetch row indices to pinned host buffer and run fallback.
    std::vector<uint32_t> h_rows_copy((size_t) n_rows);
    {
        ScopedCudaDev on(local_dev);
        cudaStream_t local_st = static_cast<cudaStream_t>(stream);
        if (cudaMemcpyAsync(h_rows_copy.data(), d_rows, (size_t) n_rows * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, local_st) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (cudaStreamSynchronize(local_st) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
    }
    return gather_dequant(local_dev, h_rows_copy.data(), n_rows, d_out, stream);
}

std::string PleP2pShardPool::summary() const {
    if (!valid()) return "ple_p2p: uninitialized";
    const int d0 = impl_->shards[0].device;
    const bool p2p = p2p_ready_for(d0);
    const double res_gib = (double) (impl_->resident_rows * (uint64_t) impl_->row_bytes) / (1ull << 30);
    const double tot_gib = (double) (impl_->total_rows * (uint64_t) impl_->row_bytes) / (1ull << 30);
    const char* fmt_name = impl_->fmt == PleQuantFormat::Q8_0
                               ? "Q8_0"
                               : (impl_->fmt == PleQuantFormat::IQ4_NL ? "IQ4_NL" : "BF16");
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "ple_p2p: %d shard(s), %s head_dim=%d (%u B/row), %.2f/%.2f GiB resident (%llu/%llu rows), "
                  "path=%s",
                  (int) impl_->shards.size(), fmt_name, impl_->head_dim, impl_->row_bytes, res_gib, tot_gib,
                  (unsigned long long) impl_->resident_rows, (unsigned long long) impl_->total_rows,
                  p2p ? "PLX-P2P direct" : "pinned-host staging fallback");
    return buf;
}

}  // namespace slender::kernels

#endif  // defined(__HIPCC__)
