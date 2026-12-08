#pragma once
// src/split/src/fnx_ns.hpp - Namespace isolation & NCARD-independent kernel sharing for src/split.
//
// When compiled standalone (unit tests, fnx_run, standalone slenderengine-split-*), FNX_NS defaults to `fnx`
// and FNX_SHARED_NS defaults to FNX_NS (zero behavioral change).
//
// When embedded into the unified `slenderengine` binary, each TP variant gets its own FNX_NS
// (e.g. fnx_q4_2, fnx_q4_4, fnx_fnx_2) with FNX_IS_NAMESPACED=1, while NCARD-independent structs and
// kernel wrappers (KPART 1, 2, 3, 4, 6, 7, 8 + moe_mma.cu + q8_twins) live in FNX_SHARED_NS
// (e.g. fnx_q4_sh, fnx_fnx_sh) with FNX_USE_SHARED_KERNELS=1 so heavy CUDA kernels are compiled ONCE
// per model family rather than once per card count.
//
// NOTE: `fnx::df2` (df2_bridge.cpp) always stays in `::fnx::df2` and is aliased into `FNX_NS::df2`
// when FNX_IS_NAMESPACED=1.
#ifndef FNX_NS
#define FNX_NS fnx
#endif

#ifndef FNX_SHARED_NS
#define FNX_SHARED_NS FNX_NS
#endif

#ifndef FNX_IS_NAMESPACED
#define FNX_IS_NAMESPACED 0
#endif

#ifndef FNX_USE_SHARED_KERNELS
#define FNX_USE_SHARED_KERNELS 0
#endif

#if FNX_IS_NAMESPACED
namespace FNX_NS {
namespace fnx = ::FNX_NS;
}
#if FNX_USE_SHARED_KERNELS
namespace FNX_SHARED_NS {
namespace fnx = ::FNX_SHARED_NS;
}
#endif
#endif
