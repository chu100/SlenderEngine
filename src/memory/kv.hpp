// src/memory/kv.hpp - the KV cache's cells: the mode, its element size and the KV_RAM window (MR-5).
//
// Moved verbatim out of src/qwen35/q36_engine.cu.  The mode is a process-wide switch (SLENDER_Q36_KV / _KV_F16),
// the bytes are the row arithmetic every cache allocation and every cache kernel launch agrees on, and KvRam is
// the segment window of SLENDER_Q36_KV_RAM.
#pragma once

#include <cstddef>

namespace slender::memory {

// ------------------------------------------------------------------------------------------------ the engine
/// The KV cache's cells: SLENDER_Q36_KV = f16 (the default: half f32's VRAM per context token), f32, q8_0 (llama.cpp's
/// block: 32 int8 values and one f16 scale, 0.53 of f16's bytes) or int8 (one f16 scale per 256-value cell row, 0.5 of
/// f16's).  The older switch SLENDER_Q36_KV_F16=0 means f32.  The 8-bit caches keep a layer's values, then its scales
/// (see k_attn_part_q8).
enum KvMode { KV_F32, KV_F16, KV_Q8 };
struct KvCfg {
    KvMode mode;
    int qb;   // the 8-bit caches' block: 32 (q8_0) or 256 (int8)
};

const KvCfg& kv_cfg();
bool kv16();
bool kvq8();
int kv_qb();
bool kv_dot8();
const char* kv_name();
size_t kv_bytes(size_t n);

/// SLENDER_Q36_KV_RAM=1 (opt-in, an 8-bit cache, one session): the cache in segments of kSeg cells (KvTab). The first
/// `win` cells (SLENDER_Q36_KV_WINDOW, default 32768) are in VRAM, the rest in pinned host memory the GPU reads over
/// PCIe, allocated as the context reaches it. The prompt attention's FP16 operands hold `win` cells; a longer context
/// runs it in blocks of that many cells (an online softmax across them). A context up to the window computes exactly
/// what the plain cache computes.
struct KvRam {
    bool on = false;
    int win = 32768;
    static constexpr int kShift = 12, kSeg = 1 << kShift;   // 4096 cells a segment
};

const KvRam& kv_ram();

}  // namespace slender::memory
