// include/slender/kernels/cpu/expert_layout.hpp - plan v0.3 P6: where each routed expert lives in experts.bin.
//
// A Q2_0 pack (tools/slender_pack.py) has one blob size for every layer, `BLOB`, in the Slender expert form.  A
// native pack (tools/iq_pack.py, the IQ2_XS / IQ3_XXS files) keeps each expert's raw GGUF slices, so the blob
// size and the formats change from layer to layer; `native_experts.txt` says how.  Everything that touches an
// expert blob - the arena, the VRAM tier, the prompt path, the CPU pool, the GPU window - asks this table.
#pragma once

#include "slender/kernels/cpu/expert.hpp"
#include "slender/kernels/cpu/native_expert.hpp"
#include "slender/kernels/exl3_common.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace slender::kernels::cpu {

/// Maximum per-expert quantization tiers within a single layer (v6 = 2 tiers, v7 = 3 tiers, v8 = up to 4 tiers).
inline constexpr int kMaxExpertTiers = 4;

struct ExpertLayout {
    bool native = false;
    int64_t n_layers = 0, n_expert = NE;
    std::vector<NativeFmt> fmt;           ///< per layer (native packs)
    std::vector<uint64_t> offset, bytes;  ///< per layer: where its 512 blobs start, bytes per blob
    /// Plan v0.3 P6: per layer, the absolute offsets of the gate / up / down tensors in their GGUF files, so the
    /// arena can be filled from the GGUF itself when the pack has no experts.bin (3 x n_layers, 0 = unknown).
    std::vector<uint64_t> gguf_off;
    /// Per layer PER ROLE (3 x n_layers, `3 * layer + role`, matching `gguf_off`), the GGUF file - a name beside
    /// the --native shard - that holds that role's tensor.  Empty = the --native shard itself.  Per role because a
    /// shard boundary can fall inside a layer: Unsloth's UD-Q4_K_XL has layer 11's down in shard 2 and its gate
    /// and up in shard 3 (native_experts.txt v4, the `gate,up,down` shard column).
    std::vector<std::string> gguf_file;
    int version = 0;                      ///< native_experts.txt's header version (0 = none given)
    uint64_t max_blob = BLOB;
    uint64_t total = 0;                   ///< experts.bin size

    /// v6/v7: per-expert mixed quant (v6: tier 0 = hot, tier 1 = cold; v7: tier 0 = hot, tier 1 = warm, tier 2 = cold).
    /// Packed contiguously in experts.bin with per-expert exact offsets and `expert_quants.bin` tier IDs.
    bool mixed_experts = false;
    std::vector<NativeFmt> cold_fmt;                                        ///< per layer: tier 1 (v6) or tier 2 (v7)
    std::vector<std::array<NativeFmt, kMaxExpertTiers>> tier_fmt;           ///< per layer: [0..layer_tiers[l]-1]
    std::vector<uint8_t> layer_tiers;                                       ///< per layer: number of tiers (1..kMaxExpertTiers)
    std::vector<uint8_t> expert_class;                                      ///< [n_layers * n_expert]: tier ID in [0, layer_tiers[l])
    std::vector<uint64_t> expert_off;                                       ///< [n_layers * n_expert]: exact byte offset in experts.bin
    std::vector<uint64_t> layer_bytes_total;                                ///< per layer: exact total bytes across all n_expert blobs

    /// v8: true when any layer/tier uses native EXL3 trellis experts (self-contained Exl3ExpertHeader + suh/svh + trellises).
    bool has_exl3 = false;

    bool is_exl3() const noexcept { return has_exl3; }
    bool is_exl3_layer(int64_t layer) const noexcept {
        if (!native || layer < 0 || (size_t) layer >= fmt.size()) return false;
        return slender::kernels::is_exl3_type(fmt[(size_t) layer].gu_type);
    }
    bool is_exl3_expert(int64_t layer, int64_t expert) const noexcept {
        if (!native || layer < 0 || (size_t) layer >= fmt.size()) return false;
        return slender::kernels::is_exl3_type(expert_fmt(layer, expert).gu_type);
    }

    int num_tiers(int64_t layer) const {
        if (!mixed_experts || layer < 0 || (size_t) layer >= layer_tiers.size()) return 1;
        return (int) layer_tiers[(size_t) layer];
    }
    bool has_cold(int64_t layer) const {
        return num_tiers(layer) > 1;
    }
    uint8_t expert_tier(int64_t layer, int64_t expert) const {
        if (!mixed_experts) return 0;
        const size_t idx = (size_t) layer * (size_t) n_expert + (size_t) expert;
        return idx < expert_class.size() ? expert_class[idx] : 0;
    }
    bool is_cold(int64_t layer, int64_t expert) const {
        return expert_tier(layer, expert) != 0;
    }
    const NativeFmt& tier_format(int64_t layer, int tier) const {
        if (!mixed_experts || tier <= 0 || (size_t) layer >= tier_fmt.size() || tier >= num_tiers(layer))
            return fmt[(size_t) layer];
        return tier_fmt[(size_t) layer][(size_t) tier];
    }
    const NativeFmt& expert_fmt(int64_t layer, int64_t expert) const {
        return tier_format(layer, (int) expert_tier(layer, expert));
    }
    /// Per-layer maximum blob size across all tiers (used for VRAM slot / staging slot sizing so any tier fits safely).
    uint64_t blob_bytes(int64_t layer) const { return native ? bytes[(size_t) layer] : (uint64_t) BLOB; }
    uint64_t blob_bytes(int64_t layer, int64_t expert) const {
        if (!native) return (uint64_t) BLOB;
        return (uint64_t) expert_fmt(layer, expert).bytes;
    }
    uint64_t layer_total_bytes(int64_t layer) const {
        if (!native) return (uint64_t) n_expert * (uint64_t) BLOB;
        if (mixed_experts) return layer_bytes_total[(size_t) layer];
        return (uint64_t) n_expert * bytes[(size_t) layer];
    }
    uint64_t layer_offset(int64_t layer) const {
        return native ? offset[(size_t) layer] : (uint64_t) layer * (uint64_t) n_expert * (uint64_t) BLOB;
    }
    uint64_t blob_offset(int64_t layer, int64_t expert) const {
        if (mixed_experts) return expert_off[(size_t) layer * (size_t) n_expert + (size_t) expert];
        return layer_offset(layer) + (uint64_t) expert * blob_bytes(layer);
    }
};

/// Plan v0.3 P6: whether this CPU (and its OS) runs the AVX-512 kernels (F, BW, VL, VNNI, VBMI).  Probed in a
/// file compiled without AVX-512, so asking is safe everywhere; SLENDER_FORCE_AVX2=1 answers no (for tests).
bool cpu_avx512_ok();
/// Whether this CPU runs AVX-512F + AVX-512BW + AVX-512VL + AVX-512DQ (e.g. Skylake-X i9-9920X) for iq_avx512.cpp.
bool cpu_avx512bw_ok();
/// Whether this CPU (and its OS) runs the AVX2 kernels (AVX, AVX2, FMA, F16C): the floor of every expert kernel
/// (q2_avx2.cpp, iq_avx2.cpp, and ggml-cpu in the portable build).  SLENDER_FORCE_AVX2 does not change it.
bool cpu_avx2_ok();
/// Whether this CPU (and its OS) runs AVX (Sandy Bridge and newer): the AVX1 router dot (kq_avx1.cpp) and ggml-cpu in
/// a SLENDER_ISA_FLOOR=avx build.  The other expert rows then run on ggml-cpu (experimental, slow).
bool cpu_avx1_ok();
/// SSE4.2 + POPCNT: ggml-cpu in a SLENDER_ISA_FLOOR=none build.
bool cpu_sse42_ok();
/// SLENDER_FORCE_ISA=avx2|avx|sse caps the probes above (3 = no cap, 2 = AVX2, 1 = AVX, 0 = SSE4.2), so the older-CPU
/// paths run on any PC: tests and the experimental builds' checks.  ggml-cpu keeps what it was compiled for.
int cpu_isa_cap();
/// The experimental older-CPU build this engine is ("avx", "sse4.2"), or "" for the normal build (AVX2 floor).
const char* isa_floor_build();
/// SLENDER_IQ256_GATHER, the AVX-2 i-quant kernels' gathered grid decode (iq_avx2.cpp): -1 unset (auto, see
/// cpu_gather_fast_here), 0 the scalar decode on every core, 1 the gathered one on every core.
int iq256_gather_setting();
/// Whether this CPU's performance cores gather the IQ grid entries faster than they assemble them from scalar loads:
/// an Intel CPU with AVX-VNNI, i.e. Alder Lake / Sapphire Rapids or newer, and not one of the E-core-only parts.
/// The older Intel cores gather slowly (Haswell, Broadwell) or under the Downfall (GDS) microcode (Skylake to Tiger
/// Lake), AMD Zen 2/3 gather slowly, and Zen 4/5 run the AVX-512 kernels.  SLENDER_FORCE_ISA answers no.
bool cpu_gather_fast();
/// cpu_gather_fast() and the CALLING THREAD runs on a performance core: CPUID 1Ah core type 40h on a hybrid CPU (its
/// E-cores, 20h, gather slower than they assemble).  Probed once per thread: the pool pins each worker to one core.
bool cpu_gather_fast_here();
/// Whether the AVX-2 expert kernels take their AVX-VNNI forms (vpdpwssd / vpdpbusd: Alder Lake, Sapphire Rapids and
/// later, P- and E-cores alike; the same integer sums): cpu_avx2_ok() and CPUID 7.1:EAX[4], not capped by
/// SLENDER_FORCE_ISA, and not an older-CPU build (SLENDER_ISA_FLOOR, which stays on its floor and AVX2).
/// SLENDER_NO_AVXVNNI=1 answers no.
bool cpu_avxvnni_ok();
/// Whether a native pack's layer of this ggml type runs on Slender's own Q2_0 kernels (AVX2 / AVX-512).  On a
/// CPU without AVX2 (a native, non-portable build: ggml-cpu compiled for this CPU's SSE) a Q2_0 layer takes
/// ggml-cpu's own Q2_0 vec_dot like every other native type: slower, but it runs.
inline bool q2_native_kernels(int type) { return type == 42 && cpu_avx2_ok(); }
/// The CPU's brand string (CPUID 0x80000002..4), for messages; "unknown" when it has none.
std::string cpu_name();
/// Q2_0 GGUF rows / activation quantizer on the kernels this CPU has.
void q2_rows_any(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt, float* const* out,
                 int r0, int r1);
void act_quant_any(const float* x, int n, ActQ& a);
/// The same dispatch, always the pre-bit-plane kernel (tests and A/B; the bit-plane switch off by construction).
void q2_rows_any_legacy(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt, float* const* out,
                        int r0, int r1);

/// The process-wide layout (canonical Q2_0 until `expert_layout_load` finds a native pack).
const ExpertLayout& expert_layout();
/// Reads `<pack_dir>/native_experts.txt` when it exists (a native pack), else sets the canonical layout.
/// Versions up to kExpertLayoutVersion are read; a newer one is refused (a newer packer wrote it).
bool expert_layout_load(const std::string& pack_dir, int64_t n_layers, int64_t n_expert, std::string& err,
                        int64_t n_embd = H, int64_t n_ff = FF);
/// The newest native_experts.txt this engine reads.  v4 = v3 plus the per-role shard column `gate,up,down`,
/// written only when some layer's roles are in different shards (every other pack stays v3, byte for byte).
/// v5 = v4 plus `hadamard.txt` beside it: Hadamard-folded experts (hadamard.hpp), written only for such models,
/// so an engine that cannot rotate the activations refuses the pack instead of running it wrong.
/// v6 = per-expert mixed quant (2-tier: hot + cold formats per layer in `experts.bin`, `expert_quants.bin` tier IDs).
/// v7 = per-expert 3-tier mixed quant (hot + warm + cold formats per layer in `experts.bin`, `expert_quants.bin` tier IDs 0/1/2).
/// v8 = EXL3 trellis experts & general variable-tier per-layer packs (1..kMaxExpertTiers tiers per layer; `expert_quants.bin`
///      present iff any layer has >1 tier; supports numeric type IDs 238..248 or `EXL3_*` names).
inline constexpr int kExpertLayoutVersion = 8;

}  // namespace slender::kernels::cpu
