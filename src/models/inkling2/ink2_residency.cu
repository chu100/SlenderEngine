// src/models/inkling2/ink2_residency.cu - the placement MR-7b / Queue 3 describes, as code.
//
// The rules are in ink2_residency.hpp.  What matters here is the ordering, the accounting, and host RAM safety:
//   * adaptive staging is sized first (0 when all 24 layers fit whole, 548 MiB for >= 7,800 MiB, 256 MiB for
//     >= 6,500 MiB, 128 MiB for < 6,500 MiB) so contiguous staging is never starved or fragmented;
//   * the loop core (L6..L17) is placed next; on 8 GB cards where not all 12 core layers fit whole, the loop breaks
//     cleanly and the remaining core layers spill to the pinned mapped host arena (managed by `ExpertCache`);
//   * then L20, L21, L22, L23, L0..L5, L18, L19 in that order (when the core fit whole), each whole or pinned;
//   * any remaining sub-layer VRAM slack is claimed by `pool_dev_` for per-expert caching;
//   * spilled layers are placed in host RAM with 3-tier resilience:
//       1) one contiguous `cudaHostAllocMapped` arena (when within safe RAM / WDDM pin budget),
//       2) per-layer `cudaHostAllocMapped` (beats Windows WDDM contiguous pinning fragmentation),
//       3) pageable host fallback (`new (std::nothrow) uint8_t[]`, `L.devmap = nullptr`, staged via H2D copies)
//          so WDDM pin exhaustion NEVER crashes or OOMs with `0xC0000005`.
#include "ink2_residency.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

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

#include <cuda_runtime.h>

#include <slender/artifact/gguf_reader.hpp>

#include "ink2_kernels.hpp"
#include "ink2_native_load_api.hpp"
#include "memory/detail.hpp"

namespace slender::ink2gpu {
namespace {

/// The placement order for the outer layers: L20/L21 first (Q5_K/Q5_0, no fast CPU dot), then L22 (Q4_K gu is on
/// kq256, its Q5_0 down is not), then L23, then the NVFP4 head and tail of the model.
constexpr int kOuterOrder[] = {20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 18, 19};
constexpr int kOuterCount = (int) (sizeof(kOuterOrder) / sizeof(kOuterOrder[0]));

std::string layer_name(int phys, const char* what) {
    return "blk." + std::to_string(phys) + "." + what;
}

/// Safe pinning ceiling for spilled host layers, respecting OS/WDDM limits and leaving headroom for runtime buffers.
size_t compute_safe_pin_cap(size_t avail_ram, size_t total_ram) {
    size_t cap = ~size_t(0);
#if defined(_WIN32)
    // Windows WDDM caps GPU-pinned (shared) host memory at ~50% of physical RAM; also keep >= 2.5 GiB unpinned
    // for OS + WDDM driver + CUDA runtime + decode scratch so commit charge never hits 100%.
    constexpr size_t kMinHeadroom = 2560ULL << 20;  // 2.5 GiB
    if (total_ram > 0) {
        const size_t wddm_half = total_ram / 2;
        cap = (std::min)(cap, wddm_half > (512ULL << 20) ? (wddm_half - (512ULL << 20)) : 0);
    }
    if (avail_ram > 0) {
        cap = (std::min)(cap, avail_ram > kMinHeadroom ? (avail_ram - kMinHeadroom) : 0);
    }
#else
    constexpr size_t kMinHeadroom = 1536ULL << 20;  // 1.5 GiB
    if (avail_ram > 0) {
        cap = (std::min)(cap, avail_ram > kMinHeadroom ? (avail_ram - kMinHeadroom) : 0);
    }
    (void) total_ram;
#endif
    if (const char* env = std::getenv("SLENDER_INK2_PIN_MIB")) {
        const size_t lim = (size_t) std::strtoull(env, nullptr, 10) << 20;
        if (lim > 0 && lim < cap) cap = lim;
    }
    return cap;
}

}  // namespace

bool query_host_ram(size_t& avail_bytes, size_t& total_bytes) {
    avail_bytes = 0;
    total_bytes = 0;
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) return false;
    total_bytes = (size_t) ms.ullTotalPhys;
    const size_t avail_phys = (size_t) ms.ullAvailPhys;
    const size_t avail_commit = (size_t) ms.ullAvailPageFile;
    avail_bytes = (avail_commit > 0 && avail_commit < avail_phys) ? avail_commit : avail_phys;
    return total_bytes > 0;
#else
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        size_t mem_total_kb = 0, mem_avail_kb = 0;
        while (std::fgets(line, sizeof(line), f)) {
            unsigned long long v = 0;
            if (std::sscanf(line, "MemTotal: %llu kB", &v) == 1) mem_total_kb = (size_t) v;
            else if (std::sscanf(line, "MemAvailable: %llu kB", &v) == 1) mem_avail_kb = (size_t) v;
        }
        std::fclose(f);
        if (mem_total_kb > 0) {
            total_bytes = mem_total_kb << 10;
            avail_bytes = mem_avail_kb << 10;
            return true;
        }
    }
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long avail = sysconf(_SC_AVPHYS_PAGES);
    const long ps = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && ps > 0) {
        total_bytes = (size_t) pages * (size_t) ps;
        avail_bytes = avail > 0 ? (size_t) avail * (size_t) ps : 0;
        return true;
    }
    return false;
#endif
}

void* ResidencyMap::pin(size_t bytes) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    // PORTABLE so every context in the process may map it, MAPPED so a kernel can read it directly.  The device flags
    // have to allow host mapping first: without cudaDeviceMapHost the driver returns the HOST address from
    // cudaHostGetDevicePointer, and a kernel handed that address reads nothing (silently - no fault).
    (void) cudaSetDeviceFlags(cudaDeviceMapHost);
    (void) cudaGetLastError();
    if (cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess || p == nullptr) {
        (void) cudaGetLastError();
        return nullptr;
    }
    // and the mapping must be confirmed, not assumed: a pointer the GPU cannot reach is worse than a refusal
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, p, 0) != cudaSuccess || d == nullptr) {
        (void) cudaGetLastError();
        cudaFreeHost(p);
        return nullptr;
    }
    return p;
}

void ResidencyMap::unpin(void* p, size_t bytes) {
    (void) bytes;
    if (p) cudaFreeHost(p);
}

bool ResidencyMap::open(const slender::GgufModel& gm, size_t room, std::string& why) {
    close();
    layers_.assign((size_t) NPHYS, LayerExperts{});
    for (int phys = 0; phys < NPHYS; ++phys) {
        LayerExperts& L = layers_[(size_t) phys];
        size_t sh_gu = 0, sh_dn = 0;
        const slender::TensorInfo* tgu = gm.find(layer_name(phys, "ffn_gate_up_exps.weight"), &sh_gu);
        const slender::TensorInfo* tdn = gm.find(layer_name(phys, "ffn_down_exps.weight"), &sh_dn);
        if (!tgu || !tdn) {
            L.where = Residency::Missing;
            continue;
        }
        L.gu_type = (int) tgu->type;
        L.dn_type = (int) tdn->type;
        L.row_gu = row_bytes(L.gu_type, (int64_t) tgu->shape[0]);
        L.row_dn = row_bytes(L.dn_type, (int64_t) tdn->shape[0]);
        if (L.row_gu == 0 || L.row_dn == 0) {
            why = "layer " + std::to_string(phys) + " has unsupported expert quant types (" +
                  std::to_string(L.gu_type) + "/" + std::to_string(L.dn_type) + ")";
            close();
            return false;
        }
        const uint64_t rows_all_gu = tgu->elements() / (uint64_t) tgu->shape[0];
        const uint64_t rows_all_dn = tdn->elements() / (uint64_t) tdn->shape[0];
        L.gu_bytes = L.row_gu * (size_t) rows_all_gu;
        L.dn_bytes = L.row_dn * (size_t) rows_all_dn;
        L.gu_out = (int) (rows_all_gu / (uint64_t) NEXP);
        L.dn_out = (int) (rows_all_dn / (uint64_t) NEXP);
        L.where = Residency::Pinned;
        L.s_dev = false;
    }
    return open_planned(room, why);
}

bool ResidencyMap::open(const slender::inkling2native::NativeSource& ns, size_t room, std::string& why) {
    close();
    layers_.assign((size_t) NPHYS, LayerExperts{});
    for (int phys = 0; phys < NPHYS; ++phys) {
        LayerExperts& L = layers_[(size_t) phys];
        const slender::TensorInfo* tgu = ns.find(layer_name(phys, "ffn_gate_up_exps.weight"));
        const slender::TensorInfo* tdn = ns.find(layer_name(phys, "ffn_down_exps.weight"));
        if (!tgu || !tdn) {
            L.where = Residency::Missing;
            continue;
        }
        L.gu_type = (int) tgu->type;
        L.dn_type = (int) tdn->type;
        L.row_gu = row_bytes(L.gu_type, (int64_t) tgu->shape[0]);
        L.row_dn = row_bytes(L.dn_type, (int64_t) tdn->shape[0]);
        if (L.row_gu == 0 || L.row_dn == 0) {
            why = "layer " + std::to_string(phys) + " has unsupported expert quant types (" +
                  std::to_string(L.gu_type) + "/" + std::to_string(L.dn_type) + ")";
            close();
            return false;
        }
        const uint64_t rows_all_gu = tgu->elements() / (uint64_t) tgu->shape[0];
        const uint64_t rows_all_dn = tdn->elements() / (uint64_t) tdn->shape[0];
        L.gu_bytes = L.row_gu * (size_t) rows_all_gu;
        L.dn_bytes = L.row_dn * (size_t) rows_all_dn;
        L.gu_out = (int) (rows_all_gu / (uint64_t) NEXP);
        L.dn_out = (int) (rows_all_dn / (uint64_t) NEXP);
        L.where = Residency::Pinned;
        L.s_dev = false;
    }
    return open_planned(room, why);
}

bool ResidencyMap::open_planned(size_t room, std::string& why) {
    stage_base_ = nullptr;
    stage_[0] = stage_[1] = nullptr;
    vram_experts_ = pinned_experts_ = pinned_arena_ = pageable_experts_ = vram_staging_ = 0;
    pool_dev_ = nullptr;
    pool_slots_ = 0;
    pool_bytes_ = 0;
    nvfp4_expert_bytes_ = 0;
    has_pinned_core_ = false;
    has_pageable_layers_ = false;
    prompt_arena_dev_ = nullptr;
    prompt_arena_bytes_ = 0;
    arena_base_ = nullptr;
    vram_layers_.clear();
    pinned_layers_.clear();
    note_.clear();

    // MR-7c P8 Step 4: optional --expert-vram <GiB> / SLENDER_INK2_EXPERT_VRAM_GIB budget cap
    // (lets a 16 GB card simulate a 12 GB RTX 4070 Ti via `--expert-vram 9.0` cleanly).
    if (const char* cap_gib = std::getenv("SLENDER_INK2_EXPERT_VRAM_GIB")) {
        const double gib = std::atof(cap_gib);
        if (gib > 0.0) {
            const size_t cap_bytes = (size_t) (gib * (double) (1ULL << 30));
            if (cap_bytes < room) {
                room = cap_bytes;
                char nb[96];
                std::snprintf(nb, sizeof nb, "expert VRAM capped to %.2f GiB; ", gib);
                note_ += nb;
            }
        }
    }

    // ---- 2. adaptive staging buffers, sized by VRAM room before placing layers ----
    size_t total_all = 0;
    for (int phys = 0; phys < NPHYS; ++phys) {
        const LayerExperts& L = layers_[(size_t) phys];
        if (L.where == Residency::Missing) continue;
        total_all += L.gu_bytes + L.dn_bytes;
    }

    size_t used = 0;
    auto alloc_staging = [&](size_t pair_bytes) {
        if (pair_bytes == 0 || used + 2 * pair_bytes > room) return;
        if (cudaMalloc(&stage_base_, 2 * pair_bytes) == cudaSuccess) {
            stage_[0] = stage_base_;
            stage_[1] = stage_base_ + pair_bytes;
            vram_staging_ = 2 * pair_bytes;
        } else {
            (void) cudaGetLastError();
            stage_base_ = nullptr;
            for (int i = 0; i < 2; ++i) {
                if (cudaMalloc(&stage_[i], pair_bytes) != cudaSuccess) {
                    (void) cudaGetLastError();
                    stage_[i] = nullptr;
                }
            }
            if (!stage_[0] && stage_[1]) {
                stage_[0] = stage_[1];
                stage_[1] = nullptr;
            }
            vram_staging_ = (size_t) ((stage_[0] != nullptr) + (stage_[1] != nullptr)) * pair_bytes;
        }
        used += vram_staging_;
    };

    constexpr size_t kRoomLargeBytes = 7800ULL << 20;  // 12-16 GB: 548 MiB (2 x 274 MiB, 1-DMA whole-layer prefill)
    constexpr size_t kRoomMidBytes = 6500ULL << 20;    // 10 GB:    256 MiB (2 x 128 MiB, 59 Prompt-Loan slots)
    size_t staging_pair_bytes = 0;
    if (total_all <= room) {
        staging_pair_bytes = 0;                        // all 24 layers fit whole -> 0 staging needed
    } else if (room >= kRoomLargeBytes) {
        staging_pair_bytes = kStageMiB << 20;          // 274 MiB x 2 = 548 MiB (128 Prompt-Loan slots, fits 546.75 MiB)
    } else if (room >= kRoomMidBytes) {
        staging_pair_bytes = 128ULL << 20;             // 128 MiB x 2 = 256 MiB (59 Prompt-Loan slots)
    } else {
        staging_pair_bytes = 64ULL << 20;              // 64 MiB x 2  = 128 MiB (saves 420 MiB on 8 GB cards!)
    }
    if (2 * staging_pair_bytes > room) {
        if ((256ULL << 20) <= room) staging_pair_bytes = 128ULL << 20;
        else if ((128ULL << 20) <= room) staging_pair_bytes = 64ULL << 20;
        else staging_pair_bytes = 0;
    }
    alloc_staging(staging_pair_bytes);

    // ---- 3. the loop core (L6..L17), placed first; excess core layers spill cleanly to host RAM ----
    bool core_spilled = false;
    for (int phys = CORE0; phys < CORE1; ++phys) {
        LayerExperts& L = layers_[(size_t) phys];
        if (L.where == Residency::Missing) continue;
        const size_t need = L.gu_bytes + L.dn_bytes;
        if (used + need > room) {
            core_spilled = true;
            break;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, need) != cudaSuccess) {
            (void) cudaGetLastError();
            core_spilled = true;
            break;
        }
        L.dev = p;
        L.where = Residency::Vram;
        used += need;
        vram_experts_ += need;
        vram_layers_.push_back(phys);
    }
    if (!core_spilled) {
        for (int phys = CORE0; phys < CORE1; ++phys) {
            if (layers_[(size_t) phys].where == Residency::Pinned) {
                core_spilled = true;
                break;
            }
        }
    }

    // ---- 4. the outer layers, in priority order, each one whole (skipped when core spilled) ----
    if (!core_spilled) {
        for (int i = 0; i < kOuterCount; ++i) {
            const int phys = kOuterOrder[i];
            LayerExperts& L = layers_[(size_t) phys];
            if (L.where == Residency::Missing) continue;
            const size_t need = L.gu_bytes + L.dn_bytes;
            if (used + need > room) continue;
            void* p = nullptr;
            if (cudaMalloc(&p, need) != cudaSuccess) {
                (void) cudaGetLastError();
                continue;                 // this one spills; a smaller one later may still fit
            }
            L.dev = p;
            L.where = Residency::Vram;
            used += need;
            vram_experts_ += need;
            vram_layers_.push_back(phys);
        }
    }

    // Defense-in-depth: if `total_all <= room` skipped upfront staging but a driver refusal spilled a layer,
    // carve staging out of whatever slack remains before building the per-expert pool.
    if (vram_staging_ == 0 && room > used) {
        bool any_pinned = false;
        for (int phys = 0; phys < NPHYS; ++phys) {
            if (layers_[(size_t) phys].where == Residency::Pinned) {
                any_pinned = true;
                break;
            }
        }
        if (any_pinned) {
            const size_t rem = room - used;
            size_t fb_pair = 0;
            if (rem >= (2 * (kStageMiB << 20))) fb_pair = kStageMiB << 20;
            else if (rem >= (256ULL << 20)) fb_pair = 128ULL << 20;
            else if (rem >= (128ULL << 20)) fb_pair = 64ULL << 20;
            alloc_staging(fb_pair);
        }
    }

    // ---- 4b. MR-7c P8 Step 4: permanent per-expert VRAM cache pool from any sub-layer VRAM slack ----
    {
        int total_pinned_nvfp4_experts = 0;
        bool uniform_nvfp4 = true;
        for (int phys = 0; phys < NPHYS; ++phys) {
            const LayerExperts& L = layers_[(size_t) phys];
            if (L.where != Residency::Pinned) continue;
            if (L.gu_type == 40 && L.dn_type == 40) {
                const size_t eb = (L.gu_bytes + L.dn_bytes) / (size_t) NEXP;
                if (nvfp4_expert_bytes_ == 0) nvfp4_expert_bytes_ = eb;
                else if (nvfp4_expert_bytes_ != eb) uniform_nvfp4 = false;
                total_pinned_nvfp4_experts += NEXP;
            }
        }
        if (!uniform_nvfp4) nvfp4_expert_bytes_ = 0;
        if (nvfp4_expert_bytes_ > 0 && total_pinned_nvfp4_experts > 0 && room > used) {
            const size_t slack = room - used;
            const size_t cap_slots = slack / nvfp4_expert_bytes_;
            const int want_slots = (int) (std::min)((size_t) total_pinned_nvfp4_experts, cap_slots);
            if (want_slots > 0) {
                const size_t bytes = (size_t) want_slots * nvfp4_expert_bytes_;
                if (cudaMalloc(&pool_dev_, bytes) == cudaSuccess) {
                    pool_slots_ = want_slots;
                    pool_bytes_ = bytes;
                    used += bytes;
                    vram_experts_ += bytes;
                } else {
                    (void) cudaGetLastError();
                    pool_dev_ = nullptr;
                }
            }
        }
    }

    // ---- 5. host storage for spilled layers (3-tier: monolithic pin -> per-layer pin -> pageable fallback) ----
    std::vector<int> spill_order;
    for (int phys = CORE0; phys < CORE1; ++phys) {
        if (layers_[(size_t) phys].where == Residency::Pinned) spill_order.push_back(phys);
    }
    for (int i = 0; i < kOuterCount; ++i) {
        const int phys = kOuterOrder[i];
        if (layers_[(size_t) phys].where == Residency::Pinned) spill_order.push_back(phys);
    }

    size_t spill_bytes = 0;
    for (int phys : spill_order) {
        const LayerExperts& L = layers_[(size_t) phys];
        spill_bytes += L.gu_bytes + L.dn_bytes;
    }

    if (spill_bytes > 0) {
        size_t avail_ram = 0, total_ram = 0;
        (void) query_host_ram(avail_ram, total_ram);
        const size_t safe_pin_cap = compute_safe_pin_cap(avail_ram, total_ram);
        if (std::getenv("SLENDER_INK2_PIN_MIB") != nullptr) {
            note_ += "pinned arena capped by SLENDER_INK2_PIN_MIB; ";
        }

        // Tier 1: try one contiguous `cudaHostAllocMapped` arena when within the safe pinning cap.
        bool monolithic_ok = false;
        if (spill_bytes <= safe_pin_cap) {
            void* arena = pin(spill_bytes);
            if (arena != nullptr) {
                bool map_ok = true;
                uint8_t* at = static_cast<uint8_t*>(arena);
                for (int phys = 0; phys < NPHYS; ++phys) {
                    LayerExperts& L = layers_[(size_t) phys];
                    if (L.where != Residency::Pinned) continue;
                    const size_t need = L.gu_bytes + L.dn_bytes;
                    void* d = nullptr;
                    if (cudaHostGetDevicePointer(&d, at, 0) != cudaSuccess || d == nullptr) {
                        (void) cudaGetLastError();
                        map_ok = false;
                        break;
                    }
                    L.host = at;
                    L.devmap = static_cast<const uint8_t*>(d);
                    at += need;
                }
                if (map_ok) {
                    pinned_allocs_.push_back(arena);
                    arena_base_ = static_cast<const uint8_t*>(arena);
                    pinned_arena_ = spill_bytes;
                    pinned_experts_ = spill_bytes;
                    for (int phys = 0; phys < NPHYS; ++phys) {
                        if (layers_[(size_t) phys].where == Residency::Pinned) pinned_layers_.push_back(phys);
                    }
                    monolithic_ok = true;
                } else {
                    for (int phys = 0; phys < NPHYS; ++phys) {
                        LayerExperts& L = layers_[(size_t) phys];
                        if (L.where == Residency::Pinned) {
                            L.host = nullptr;
                            L.devmap = nullptr;
                        }
                    }
                    unpin(arena, spill_bytes);
                }
            }
        }

        // Tier 2 & 3: per-layer `cudaHostAllocMapped` up to `safe_pin_cap`, then pageable host fallback.
        if (!monolithic_ok) {
            size_t pinned_so_far = 0;
            for (int phys : spill_order) {
                LayerExperts& L = layers_[(size_t) phys];
                const size_t need = L.gu_bytes + L.dn_bytes;
                void* p = nullptr;
                void* d = nullptr;
                if (pinned_so_far + need <= safe_pin_cap) {
                    p = pin(need);
                    if (p != nullptr) {
                        if (cudaHostGetDevicePointer(&d, p, 0) != cudaSuccess || d == nullptr) {
                            (void) cudaGetLastError();
                            unpin(p, need);
                            p = nullptr;
                            d = nullptr;
                        }
                    }
                }
                if (p != nullptr && d != nullptr) {
                    pinned_allocs_.push_back(p);
                    L.host = static_cast<const uint8_t*>(p);
                    L.devmap = static_cast<const uint8_t*>(d);
                    if (arena_base_ == nullptr) arena_base_ = L.host;
                    pinned_so_far += need;
                    pinned_arena_ += need;
                    pinned_experts_ += need;
                    pinned_layers_.push_back(phys);
                    continue;
                }
                // Tier 3: pageable host RAM fallback (`L.devmap = nullptr`, staged via H2D copies).
                uint8_t* pg = new (std::nothrow) uint8_t[need];
                if (pg == nullptr) {
                    why = "host memory allocation of " + std::to_string(need >> 20) +
                          " MiB failed for spilled layer " + std::to_string(phys) +
                          " (insufficient system RAM)";
                    close();
                    return false;
                }
                pageable_allocs_.push_back(pg);
                L.host = pg;
                L.devmap = nullptr;
                pageable_experts_ += need;
                pinned_experts_ += need;
                has_pageable_layers_ = true;
                pinned_layers_.push_back(phys);
            }
            if (has_pageable_layers_) {
                char pbuf[160];
                std::snprintf(pbuf, sizeof pbuf,
                              "pageable host fallback for %zu MiB (WDDM/RAM pin cap %zu MiB); ",
                              pageable_experts_ >> 20, safe_pin_cap >> 20);
                note_ += pbuf;
            }
        }
    }

    int vram_core = 0, pinned_core = 0;
    for (int phys = CORE0; phys < CORE1; ++phys) {
        const Residency w = layers_[(size_t) phys].where;
        if (w == Residency::Vram) ++vram_core;
        else if (w == Residency::Pinned) ++pinned_core;
    }
    has_pinned_core_ = (pinned_core > 0);

    std::sort(vram_layers_.begin(), vram_layers_.end());
    std::sort(pinned_layers_.begin(), pinned_layers_.end());
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "placement: %zu MiB resident (%zu layers + %d pool slots), %zu MiB pinned (%zu layers), arena %zu MiB, "
                  "staging %zu MiB%s (%d Prompt-Loan slots)",
                  vram_experts_ >> 20, vram_layers_.size(), pool_slots_,
                  pinned_experts_ >> 20, pinned_layers_.size(), pinned_arena_ >> 20, vram_staging_ >> 20,
                  stage_[1] ? " double-buffered" : stage_[0] ? " single" : " none", loan_slots_cap());
    std::string diag;
    if (has_pinned_core_) {
        char cbuf[160];
        std::snprintf(cbuf, sizeof cbuf, "loop-core spilled: %d/%d resident, %d/%d pinned (ExpertCache managed)",
                      vram_core, CORE1 - CORE0, pinned_core, CORE1 - CORE0);
        diag = cbuf;
    }
    note_ = std::string(buf) + (diag.empty() ? "" : "; " + diag) + (note_.empty() ? "" : "; " + note_);
    return true;
}

void ResidencyMap::stage_layer(int phys, int which, void* stream) const {
    const LayerExperts& L = layers_[(size_t) phys];
    uint8_t* dst = stage_[which];
    if (!dst || !L.host) return;
    const size_t n = L.gu_bytes + L.dn_bytes;
    CK(cudaMemcpyAsync(dst, L.host, n, cudaMemcpyHostToDevice, (cudaStream_t) stream));
}

void ResidencyMap::close() {
    for (LayerExperts& L : layers_)
        if (L.dev) {
            cudaFree(L.dev);
            L.dev = nullptr;
        }
    if (stage_base_) {
        cudaFree(stage_base_);
        stage_base_ = nullptr;
        stage_[0] = stage_[1] = nullptr;
    } else {
        for (int i = 0; i < 2; ++i) {
            if (stage_[i]) {
                cudaFree(stage_[i]);
                stage_[i] = nullptr;
            }
        }
    }
    if (pool_dev_) {
        cudaFree(pool_dev_);
        pool_dev_ = nullptr;
        pool_slots_ = 0;
        pool_bytes_ = 0;
    }
    for (void* p : pinned_allocs_) {
        if (p) unpin(p, 0);
    }
    pinned_allocs_.clear();
    for (uint8_t* pg : pageable_allocs_) {
        delete[] pg;
    }
    pageable_allocs_.clear();
    pinned_arena_ = 0;
    pageable_experts_ = 0;
    layers_.clear();
    vram_experts_ = pinned_experts_ = vram_staging_ = 0;
    nvfp4_expert_bytes_ = 0;
    has_pinned_core_ = false;
    has_pageable_layers_ = false;
    prompt_arena_dev_ = nullptr;
    prompt_arena_bytes_ = 0;
    arena_base_ = nullptr;
    vram_layers_.clear();
    pinned_layers_.clear();
}

}  // namespace slender::ink2gpu
