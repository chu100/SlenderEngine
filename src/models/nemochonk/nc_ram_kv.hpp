// src/models/nemochonk/nc_ram_kv.hpp - Phase 3B.5c Task 3: pinned-RAM FP8 KV for the 8 sparse layers.
//
// 150K flatness: the 8 sparse layers' FP8 KV (E4M3 + one FP32 scale per 128-element block, no zero points) is
// 528 B/row/layer = 4,224 B/tok; at ctx=155,648 that is 627 MiB of VRAM (~196 expert slots) that would otherwise
// sit in VRAM next to the experts.  This header holds the CPU-only policy / geometry / layout helpers (unit-tested
// without a GPU), shared by the engine and the E-core gather pool:
//   - SLENDER_NC_RAM_KV policy: auto ON when the effective max context > 36,864; "1" forces ON, "0" forces OFF,
//     invalid values warn and fall back to auto.
//   - The pinned-RAM KV layout: per sparse layer K[cap*256] + V[cap*256] + Kscales[cap*2] + Vscales[cap*2], 256-B
//     aligned regions, so know where each region starts on both the pinned host arena and the VRAM prefill mirror.
//   - The 4-region compact staging / VRAM scratch layout (2,048 rows max, fixed region offsets): K[2048*256] at +0,
//     V[2048*256] at +524288, Ksc[2048*2] at +1048576, Vsc[2048*2] at +1064960 = 1,081,344 B.  One bulk H2D per sparse
//     layer; the existing full-cache sparse-attention kernels read the staged rows via a static VRAM iota `selected`
//     (s = i -> row i = the i-th ascending selected key), which is bitwise identical to reading selected[i] from the
//     full cache (same rows, same order, same dot/softmax order).
//   - The auto-VRAM-slot add-back rule: the prefill VRAM mirror is allocated at open, so for long-context RAM-KV runs
//     its bytes are added back to the free-VRAM budget before dividing by the record size; explicitly forced RAM_KV at
//     ctx <= 36,864 does NOT add back, so short-context slot counts match RAM_KV=0.
#pragma once

#include <cstdint>
#include <cstring>

namespace slender::nemochonk {

/// Auto rule threshold: RAM KV is auto-enabled iff the effective maximum context is strictly greater than this.
/// 4K (default cap 8192) and 32K (`--ctx 36864`) runs therefore stay on VRAM KV; `--ctx 155648` (or 153600) turns it on.
inline constexpr int64_t kNcRamKvAutoMinContext = 36864;
/// Maximum selected rows staged per sparse layer; fixed by the compact 4-region layout (dsa_topk = 2048 on 95B).
inline constexpr int kNcRamKvSelRows = 2048;
/// Every region of the pinned KV layout, mirror and 4-region staging buffer starts on a 256-B boundary.
inline constexpr int64_t kNcRamKvAlign = 256;

/// Resolved SLENDER_NC_RAM_KV policy for one effective max context.  "1" -> forced ON; "0" -> explicit OFF;
/// anything else -> invalid (caller warns) and auto; unset/empty -> auto.  `geometry_ok=false` forces OFF (e.g. the
/// synth model's 2x32 geometry or the tensor-dump path); the caller logs the reason.
struct NcRamKvPolicy {
    bool enabled = false;       ///< effective decision after env + auto + geometry gating
    bool forced = false;        ///< explicit SLENDER_NC_RAM_KV=1
    bool explicit_off = false;  ///< explicit SLENDER_NC_RAM_KV=0
    bool auto_on = false;       ///< effective_context > 36,864
    bool invalid_env = false;   ///< unrecognised env value (warn; treated as auto)
    bool env_present = false;   ///< env value was non-empty
};

/// Pure policy resolver: SLENDER_NC_RAM_KV value + effective max context -> decision.  `env_value` may be nullptr.
inline NcRamKvPolicy nc_ram_kv_policy(const char* env_value, int64_t effective_context, bool geometry_ok = true) {
    NcRamKvPolicy p;
    p.auto_on = effective_context > kNcRamKvAutoMinContext;
    p.env_present = env_value != nullptr && env_value[0] != '\0';
    if (p.env_present) {
        if (std::strcmp(env_value, "1") == 0) {
            p.forced = true;
            p.enabled = true;
        } else if (std::strcmp(env_value, "0") == 0) {
            p.explicit_off = true;
            p.enabled = false;
        } else {
            p.invalid_env = true;
            p.enabled = p.auto_on;
        }
    } else {
        p.enabled = p.auto_on;
    }
    if (!geometry_ok) p.enabled = false;
    return p;
}

inline int64_t nc_ram_kv_align_up(int64_t v, int64_t align = kNcRamKvAlign) {
    if (align <= 1) return v;
    return ((v + align - 1) / align) * align;
}

/// Layout of the pinned-RAM KV arena, the VRAM prefill mirror and the 4-region compact staging/scratch buffer for
/// one 95B-style geometry (`cap` rows, `n_sparse` sparse layers, `head_dim` K/V dim, `kv_block` FP8 block size,
/// `dsa_topk` selected rows).  All offsets are in bytes and 256-B aligned.
struct NcRamKvGeometry {
    int64_t cap = 0;
    int n_sparse = 0;
    int head_dim = 0;
    int kv_block = 0;
    int nblocks = 0;  ///< head_dim / kv_block = FP32 scales per KV row (2 on 95B)
    int idx_dim = 0;  ///< DSA indexer key dim (128 on 95B); indexer K stays in VRAM
    int dsa_topk = 0; ///< selected rows per sparse layer (2048 on 95B -> staging/scratch rows)

    // Per sparse layer, in the pinned arena (and identically in the VRAM mirror): K, V, K scales, V scales.
    int64_t off_k = 0, off_v = 0, off_ksc = 0, off_vsc = 0;
    int64_t layer_bytes = 0;

    // 4-region compact staging buffer / VRAM scratch (fixed 2,048-row layout; see the file header).
    int64_t st_off_k = 0, st_off_v = 0, st_off_ksc = 0, st_off_vsc = 0;
    int64_t stage_bytes = 0;

    int64_t kv_per_tok_per_layer = 0;  ///< 528 B on 95B (2*256 + 2*2*4)
    int64_t kv_per_tok = 0;            ///< 4,224 B on 95B (8 sparse layers)
    int64_t idx_per_tok = 0;           ///< 1,056 B on 95B (8 sparse layers, indexer K stays in VRAM)
    int64_t idx_total_bytes = 0;       ///< 156.75 MiB @155,648 (indexer K stays in VRAM)
    int64_t pinned_kv_bytes = 0;       ///< n_sparse * layer_bytes (== mirror bytes)
    int64_t mirror_bytes = 0;          ///< VRAM prefill mirror size (same layout as the pinned arena)
    int64_t sel_bytes = 0;             ///< mapped selected publish buffer: dsa_topk * 4 = 8 KiB
    int64_t pinned_total_bytes = 0;    ///< pinned KV + staging + selected (the extra pinned RAM, outside the 10 GiB cache)

    int nblocks_ok() const { return kv_block > 0 && head_dim > 0 && (head_dim % kv_block) == 0; }
};

/// Builds the layout for `cap` rows of `n_sparse` sparse layers.  For 95B geometry:
///   layer_bytes = 528 * cap (155,648 -> 82,182,144 B); pinned/mirror = 8 layers * 528 * cap = 4,224 * cap
///   (155,648 -> 657,457,152 B = 627.00 MiB; 153,600 -> 648,806,400 B = 618.75 MiB);
///   staging = 1,081,344 B; selected = 8,192 B; indexer K (VRAM) = 1,056 * cap (156.75 MiB @155,648).
inline NcRamKvGeometry nc_ram_kv_geometry(int64_t cap, int n_sparse, int head_dim, int kv_block, int idx_dim,
                                          int dsa_topk) {
    NcRamKvGeometry g;
    g.cap = cap;
    g.n_sparse = n_sparse;
    g.head_dim = head_dim;
    g.kv_block = kv_block;
    g.idx_dim = idx_dim;
    g.dsa_topk = dsa_topk;
    g.nblocks = (kv_block > 0) ? (head_dim / kv_block) : 0;
    if (cap < 0) cap = 0;
    const int64_t k_bytes = cap * (int64_t) head_dim;
    const int64_t sc_bytes = cap * (int64_t) g.nblocks * 4;
    g.off_k = 0;
    g.off_v = nc_ram_kv_align_up(k_bytes);
    g.off_ksc = nc_ram_kv_align_up(g.off_v + k_bytes);
    g.off_vsc = nc_ram_kv_align_up(g.off_ksc + sc_bytes);
    g.layer_bytes = nc_ram_kv_align_up(g.off_vsc + sc_bytes);
    g.pinned_kv_bytes = g.layer_bytes * (int64_t) n_sparse;
    g.mirror_bytes = g.pinned_kv_bytes;
    g.idx_per_tok = (int64_t) n_sparse * ((int64_t) idx_dim + 4);
    g.idx_total_bytes = g.idx_per_tok * cap;
    // 4-region staging/scratch: fixed 2,048-row layout with region offsets 0 / rows*256 / rows*512 / rows*512+rows*8.
    const int64_t rows = (dsa_topk > 0) ? dsa_topk : 0;
    g.st_off_k = 0;
    g.st_off_v = nc_ram_kv_align_up(rows * (int64_t) head_dim);
    g.st_off_ksc = nc_ram_kv_align_up(g.st_off_v + rows * (int64_t) head_dim);
    g.st_off_vsc = nc_ram_kv_align_up(g.st_off_ksc + rows * (int64_t) g.nblocks * 4);
    g.stage_bytes = nc_ram_kv_align_up(g.st_off_vsc + rows * (int64_t) g.nblocks * 4);
    g.kv_per_tok_per_layer = 2 * (int64_t) head_dim + 2 * (int64_t) g.nblocks * 4;
    g.kv_per_tok = g.kv_per_tok_per_layer * (int64_t) n_sparse;
    g.sel_bytes = rows * 4;
    g.pinned_total_bytes = g.pinned_kv_bytes + g.stage_bytes + g.sel_bytes;
    return g;
}

/// Auto VRAM-slot budget adjustment (signed bytes) when RAM KV is on.  The prefill mirror is carved from a reserved
/// tail of the pager's VRAM slot block at the first batched prefill (not extra VRAM) and the reservation is released
/// back to the expert cache before decode, so there is no mirror add-back/subtraction:
///   - always: add back the RAM-KV-only VRAM overhead over the native path, i.e. the 4-region scratch + static iota
///     (~1.04 MiB), so the budget is `(free_VRAM - 0.75 GiB)` with the scratch/iota not costing expert slots.
///   - long context (effective ctx > 36,864): no KV subtraction.  The native sparse-layer KV (4,224 B/tok =
///     627.00 MiB @155,648) is absent from VRAM at alloc_state, so the auto formula yields ~1,246-1,252 slots
///     (1251 measured; ~1,049-1,056 with native VRAM KV).  The mirror is reserved from those slots while prefill
///     runs and released to the cache at the first decode `forward()`.
///   - short context (effective ctx <= 36,864): subtract the removed native main-KV bytes (pinned_kv_bytes, 4,224
///     B/tok) so the decode slot count equals RAM_KV=0 exactly (4K/32K parity: 1,292/1,237 slots -> same seed set
///     and execution path).  The mirror is carved from the tail during prefill and released before decode.
inline int64_t nc_ram_kv_slot_budget_adjust_bytes(const NcRamKvGeometry& geo, bool ram_kv_enabled,
                                                  int64_t effective_context) {
    if (!ram_kv_enabled) return 0;
    int64_t adj = geo.stage_bytes + geo.sel_bytes;
    if (effective_context <= kNcRamKvAutoMinContext) adj -= (int64_t) geo.pinned_kv_bytes;
    return adj;
}

/// Number of tail VRAM slots reserved for the prefill mirror: the mirror is carved from the pager slot block
/// (8 layers x 528 B/row = 4,224 B/tok), rounded up to whole records.  At 155,648: 657,457,152 B / 3,342,336 B =
/// 196.71 -> 197 reserved slots (658,440,192 B of slot block; 627.00 MiB mirror); at 4K: 34,603,008 / 3,342,336 =
/// 10.35 -> 11 slots; at 32K: 155,713,536 / 3,342,336 = 46.59 -> 47 slots.  Zero when the mirror/record is zero.
inline int nc_ram_kv_mirror_reserved_slots(const NcRamKvGeometry& geo, int64_t record_bytes) {
    if (geo.mirror_bytes <= 0 || record_bytes <= 0) return 0;
    return (int) ((geo.mirror_bytes + record_bytes - 1) / record_bytes);
}

/// Auto VRAM cache slots from post-alloc_state free VRAM: `floor((free - reserve + addback) / record_bytes)`,
/// clamped to [1, max_slots]; a zero budget falls back to 32 slots like the original auto rule.  `addback_bytes` is
/// the signed budget adjustment from nc_ram_kv_slot_budget_adjust_bytes() (0 when RAM KV is off); the caller clamps
/// the adjusted budget at 0.
inline int nc_ram_kv_auto_slots(uint64_t free_bytes, uint64_t reserve_bytes, uint64_t addback_bytes,
                                uint64_t record_bytes, int max_slots) {
    if (record_bytes == 0 || max_slots < 1) return 32;
    uint64_t budget = (free_bytes > reserve_bytes) ? (free_bytes - reserve_bytes) : 0;
    budget += addback_bytes;
    uint64_t slots = budget / record_bytes;
    if (slots == 0) slots = 32;
    if (slots > (uint64_t) max_slots) slots = (uint64_t) max_slots;
    if (slots < 1) slots = 1;
    return (int) slots;
}

/// Staging gather (pure CPU, E-core worker slice): copies selected rows `i in [i0, i1)` from one sparse layer's
/// pinned host KV arrays into the 4-region staging buffer:
///   row ids[i] -> K row at staging + st_off_k + i*head_dim        (head_dim bytes)
///                 V row at staging + st_off_v + i*head_dim        (head_dim bytes)
///                 K scales at staging + st_off_ksc + i*nblocks*4   (nblocks*4 bytes)
///                 V scales at staging + st_off_vsc + i*nblocks*4   (nblocks*4 bytes)
/// `ids` is the ascending top-k id list (or the identity 0..n-1 on the indexer-bypass path).  With the staged rows
/// and `selected = iota` (s = i), the existing full-cache kernels compute the same values in the same order as with
/// `selected = ids[i]` on the full cache, so the attention output is bitwise identical.
void nc_ram_kv_gather_rows_range(const uint8_t* k, const uint8_t* v, const float* ksc, const float* vsc,
                                 const int32_t* ids, int i0, int i1, const NcRamKvGeometry& geo, uint8_t* staging);

inline void nc_ram_kv_gather_rows(const uint8_t* k, const uint8_t* v, const float* ksc, const float* vsc,
                                  const int32_t* ids, int n, const NcRamKvGeometry& geo, uint8_t* staging) {
    nc_ram_kv_gather_rows_range(k, v, ksc, vsc, ids, 0, n, geo, staging);
}

}  // namespace slender::nemochonk
