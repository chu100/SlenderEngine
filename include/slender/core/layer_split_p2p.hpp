#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace slender::core::layer_split_p2p {

#if defined(SLENDER_USE_CUDA) || (!defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL))
#define SLENDER_LAYER_SPLIT_P2P_CUDA 1
#else
#define SLENDER_LAYER_SPLIT_P2P_CUDA 0
#endif

#if SLENDER_LAYER_SPLIT_P2P_CUDA

/// Returns false if disabled by SLENDER_NO_P2P=1, SLENDER_PEER_NO_P2P=1,
/// SLENDER_NO_P2P_HANDOFF=1, or SLENDER_LAYER_SPLIT_P2P=0.
bool enabled_by_env();

/// Enable CUDA peer access across `devs` (also populating slender::core::p2p_verified),
/// verify real direct-store 128-bit P2P payload + system-scoped device-VRAM flag
/// (st.release.sys / ld.acquire.sys) handshakes across adjacent stage links, and measure
/// 1-way handoff latency. Never leaves a sticky CUDA error.
bool enable_and_probe(const std::vector<int>& devs, std::string& summary);

/// True iff direct kernel P2P store + device-VRAM release/acquire flag between
/// `src_dev` -> `dst_dev` passed verification (or src_dev == dst_dev).
bool direct_p2p_verified(int src_dev, int dst_dev);

/// Measured 1-way direct-store + device-VRAM flag latency in microseconds (0 if unmeasured).
double direct_p2p_latency_us(int src_dev, int dst_dev);

/// Allocate a 64-byte zeroed device-VRAM handoff flag on `dev`. Returns nullptr on failure.
uint32_t* alloc_device_flag(int dev);

/// Free a device-VRAM handoff flag allocated by `alloc_device_flag` on `dev`.
void free_device_flag(int dev, uint32_t* flag);

/// Reset a device-VRAM handoff flag to 0 asynchronously on `stream` (error recovery only).
void reset_device_flag_async(uint32_t* dev_flag, void* stream);

/// Zero-copy direct stage handoff publish: writes (src_R, src_bo, src_inj) from current GPU
/// directly into peer GPU's (dst_R, dst_bo, dst_inj) VRAM via coalesced 128-bit stores,
/// issues __threadfence_system(), and optionally signals `dst_flag` (peer device VRAM) via
/// st.release.sys.global.u32 (unless `drop != nullptr && *drop != 0`).
void publish_direct(float* dst_R, const float* src_R, int64_t nR,
                    float* dst_bo, const float* src_bo, int64_t nbo,
                    float* dst_inj, const float* src_inj, int64_t ninj,
                    uint32_t* counter, uint32_t* dst_flag, const uint32_t* drop,
                    void* stream);

/// Packed P2P stage handoff publish: writes (src_R, src_bo, src_inj) contiguously into
/// `dst_packed` (peer device VRAM) via coalesced 128-bit stores, and optionally signals
/// `dst_flag` (peer device VRAM) via st.release.sys.global.u32.
void publish_packed(float* dst_packed,
                    const float* src_R, int64_t nR,
                    const float* src_bo, int64_t nbo,
                    const float* src_inj, int64_t ninj,
                    uint32_t* counter, uint32_t* dst_flag, const uint32_t* drop,
                    void* stream);

/// Local-VRAM vectorized 128-bit unpack from contiguous `src_packed` into
/// (dst_R, dst_bo, dst_inj) in a single kernel launch.
void unpack_packed(float* dst_R, float* dst_bo, float* dst_inj,
                   const float* src_packed, int64_t nR, int64_t nbo, int64_t ninj,
                   void* stream);

/// Device-VRAM handoff wait: spins on local VRAM `dev_flag` using ld.acquire.sys.global.u32
/// (zero PCIe traffic while spinning), self-resets `*dev_flag = 0` on arrival, and checks
/// `abort_host_flag` + `timeout_ns` only on long waits (every 4096 spins) for watchdog safety.
void wait_flag(uint32_t* dev_flag, uint32_t value, const uint32_t* abort_host_flag,
               uint32_t* err_mapped, unsigned long long timeout_ns, void* stream);

#else

inline bool enabled_by_env() { return false; }
inline bool enable_and_probe(const std::vector<int>&, std::string& summary) {
    summary = "CUDA P2P unavailable on this backend";
    return false;
}
inline bool direct_p2p_verified(int src_dev, int dst_dev) { return src_dev == dst_dev; }
inline double direct_p2p_latency_us(int, int) { return 0.0; }
inline uint32_t* alloc_device_flag(int) { return nullptr; }
inline void free_device_flag(int, uint32_t*) {}
inline void reset_device_flag_async(uint32_t*, void*) {}
inline void publish_direct(float*, const float*, int64_t, float*, const float*, int64_t,
                           float*, const float*, int64_t, uint32_t*, uint32_t*,
                           const uint32_t*, void*) {}
inline void publish_packed(float*, const float*, int64_t, const float*, int64_t,
                           const float*, int64_t, uint32_t*, uint32_t*,
                           const uint32_t*, void*) {}
inline void unpack_packed(float*, float*, float*, const float*, int64_t, int64_t, int64_t, void*) {}
inline void wait_flag(uint32_t*, uint32_t, const uint32_t*, uint32_t*, unsigned long long, void*) {}

#endif

}  // namespace slender::core::layer_split_p2p
