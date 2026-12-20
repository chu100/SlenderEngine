// src/memory/kv.cu - the KV cache geometry of src/memory/kv.hpp, moved verbatim out of src/qwen35/q36_engine.cu
// (MR-5).
#include "memory/kv.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "memory/detail.hpp"

namespace slender::memory {

const KvCfg& kv_cfg() {
    static const KvCfg c = [] {
        KvCfg r{KV_F32, 32};   // SlenderEngine: f32 by default (f16 rounds the cache: over the loss line until a KL check passes)
        if (const char* v = std::getenv("SLENDER_Q36_KV_F16"); v && v[0] == '0') r.mode = KV_F32;
        if (const char* v = std::getenv("SLENDER_Q36_KV")) {
            const std::string k(v);
            if (k == "f32") r.mode = KV_F32;
            else if (k == "f16") r.mode = KV_F16;
            else if (k == "q8_0" || k == "q8") r = {KV_Q8, 32};
            else if (k == "int8" || k == "i8") r = {KV_Q8, 256};
            else {
                std::fprintf(stderr, "slenderengine: SLENDER_Q36_KV=%s: use f16, f32, q8_0 or int8\n", v);
                std::exit(1);
            }
        }
        return r;
    }();
    return c;
}
bool kv16() { return kv_cfg().mode == KV_F16; }
bool kvq8() { return kv_cfg().mode == KV_Q8; }
int kv_qb() { return kv_cfg().qb; }
/// SLENDER_Q36_KV_DOT8 (default 1): an 8-bit cache's decode scores as int8 x int8 dp4a (k_attn_part_q8); =0 scales the
/// cells against the float query.
bool kv_dot8() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_Q36_KV_DOT8");
        return !(v && v[0] == '0');
    }();
    return on;
}
const char* kv_name() { return kvq8() ? (kv_qb() == 32 ? "q8_0" : "int8") : kv16() ? "f16" : "f32"; }
/// The bytes of n cache elements (whole cells: n a multiple of the 8-bit block)
size_t kv_bytes(size_t n) { return kvq8() ? n + n / (size_t) kv_qb() * 2 : n * (kv16() ? 2 : 4); }

const KvRam& kv_ram() {
    static const KvRam r = [] {
        KvRam k;
        const char* v = std::getenv("SLENDER_Q36_KV_RAM");
        k.on = v && v[0] == '1';
        if (const char* w = std::getenv("SLENDER_Q36_KV_WINDOW")) k.win = std::max(KvRam::kSeg, std::atoi(w) / KvRam::kSeg * KvRam::kSeg);
        return k;
    }();
    return r;
}

}  // namespace slender::memory
