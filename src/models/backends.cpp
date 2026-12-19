// src/models/backends.cpp - the manifest of model families this build runs.
//
// One line per family.  A family's backend implements strata::runtime::ModelBackend/Session and exports a factory;
// this file names the GGUF architecture it answers to.  Nothing else in the runtime or in another backend changes
// when a family is added (MR-8's test asserts it).
//
// MR-5: the factories moved with their code - qwen36_open to src/models/qwen36/qwen36_engine.cu, inkling2_open to
// src/models/inkling2/inkling2.cu, each in its own library.  This file is still the only place that says a family is
// in the build; the sentinel both factories return (kNeedsLegacyPath) now lives in the manifest header, so neither
// family's library has to link the other's.
#include "strata/models/backends.hpp"

#ifdef STRATA_HAVE_GEMMA4  // a HIP build takes each of these families only when asked (CMakeLists.txt)
#include "strata/models/gemma4.hpp"
#endif
#ifdef STRATA_HAVE_NEMOCHONK
#include "strata/models/nemochonk.hpp"
#endif
#ifdef STRATA_HAVE_MINICPM5
#include "strata/models/minicpm5.hpp"
#endif
#ifdef STRATA_HAVE_INKLING2
#include "strata/models/inkling2.hpp"
#endif
#include "strata/models/qwen36.hpp"
#include "strata/runtime/registry.hpp"

namespace strata::models {

void register_backends() {
    strata::runtime::register_backend({{"qwen35moe", "Qwen3.6-35B-A3B"}, &qwen36_open});
#ifdef STRATA_HAVE_INKLING2
    strata::runtime::register_backend({{"inkling2", "Inkling 2 Mini"}, &inkling2_open});
#endif
#ifdef STRATA_HAVE_MINICPM5
    strata::runtime::register_backend({{"minicpm5_moe", "MiniCPM5-15B-A2.5B"}, &minicpm5_open});
#endif
#ifdef STRATA_HAVE_GEMMA4
    // MM2b-3 (G1a): Gemma 4 26B-A4B.  Its own module owns the loader and the exact forward; this line is the whole
    // registration, and the family answers to `general.architecture = gemma4`.
    strata::runtime::register_backend({{"gemma4", "Gemma 4 26B-A4B"}, &gemma4_open});
#endif
#ifdef STRATA_HAVE_NEMOCHONK
    strata::runtime::register_backend({{"nemochonk", "NemoChonk-Nano-95B-A7B-Preview"}, &nemochonk_open});
#endif
    // The next families: one line here plus their module (and the pair in kFamilyManifest, which a CPU-only test reads).
}

}  // namespace strata::models
