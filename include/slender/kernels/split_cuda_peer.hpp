#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace slender::kernels {

// Enable CUDA peer access between every directed pair in `devs` and verify real
// 4 MiB peer kernel stores, full local compare on the receiver, full remote
// readback on the sender, and a 200-trip system-scoped volatile flag ping-pong.
// Respects SLENDER_NO_P2P=1, SLENDER_PEER_NO_P2P=1, FNX_PEER=0, and
// FNX_PEER_PROBE_FAIL=1.
// Returns true iff every directed pair passes (filling `why` with measured
// bandwidth and round-trip latency); returns false with the reason in `why`
// when P2P is disabled, unavailable, or fails verification.
bool slender_cuda_peer_enable_and_probe(const std::vector<int>& devs, std::string& why);

// Allocate zeroed device memory on the current CUDA device for peer push
// mailboxes. Returns nullptr on failure (leaving no sticky CUDA error).
void* slender_cuda_peer_alloc(size_t bytes);

// Free device memory allocated by slender_cuda_peer_alloc on the current device.
void slender_cuda_peer_free(void* p);

// Detect 2x2 PIX-paired PCIe topology among 4 CUDA devices (two switch-local PIX pairs bridged over PXB).
// On success, fills pix_peer[0..3] (same-switch partner) and pxb_peer[0..3] (cross-switch partner, paired so
// (c < pix_peer[c]) == (pxb_peer[c] < pix_peer[pxb_peer[c]])) and returns true.
bool slender_cuda_peer_detect_2x2_pix(const std::vector<int>& devs, int pix_peer[4], int pxb_peer[4]);

}  // namespace slender::kernels
