#pragma once

#include <cstddef>
#include <cstdint>

namespace slender::ink2gpu {

/// Runtime probe: true when active GPU is sm_80+ (Ampere/Ada sm_89/Hopper/Blackwell sm_120) and
/// SLENDER_INK2_NO_TC_PREFILL is not set.
bool attn_prompt_tc_available();

/// Pre-load CUDA module and configure dynamic SMEM attribute at model open.
void attn_prompt_warmup();

/// Tensor-Core FlashAttention-2 prefill for Inkling-2-Mini (HD=128, NHEADS=24, NKVH=8, GQA 3:1,
/// RELLEN=16, RELEXT=1024, virtual sink, KV_MODE_Q8 Q8_0 cache).
/// Portable across sm_80+ (sm_89 RTX 4070 Ti and sm_120 RTX 5060 Ti; zero TMA / sm_120a ops).
///
/// Full attention (window == 0): `k_cache`/`v_cache` hold all keys 0..(pos0 + rows - 1) contiguously;
/// pass `k_chunk = v_chunk = nullptr`.
/// SWA attention (window > 0): `k_cache`/`v_cache` hold pre-chunk ring history (cap = kSwaRing) for
/// keys < pos0, and `k_chunk`/`v_chunk` hold this chunk's `rows` Q8_0 keys/values contiguously at [0..rows-1].
void attention_prompt_q8_tc(const float* q, const float* r, const float* sink, const float* relbias,
                            const void* k_cache, const void* v_cache, int cache_cap,
                            const void* k_chunk, const void* v_chunk,
                            int pos0, int rows, int window, float* out, void* stream);

/// Copy the trailing `min(rows, ring_cap)` Q8_0 rows from contiguous chunk staging (`k_chunk`/`v_chunk`)
/// into the SWA ring (`k_ring`/`v_ring`) at slot `(pos0 + i) % ring_cap`.
void kv_stage_to_ring_q8(void* k_ring, void* v_ring, const void* k_chunk, const void* v_chunk,
                         int pos0, int rows, int ring_cap, void* stream);

}  // namespace slender::ink2gpu
