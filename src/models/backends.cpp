// src/models/backends.cpp - the manifest of model families this build runs.
//
// One line per family.  A family's backend implements slender::runtime::ModelBackend/Session and exports a factory;
// this file names the GGUF architecture it answers to.  Nothing else in the runtime or in another backend changes
// when a family is added (MR-8's test asserts it).
//
// The factories live in their own family modules: inkling2_open in src/models/inkling2/inkling2.cu, minicpm5_open in
// src/models/minicpm5/minicpm5.cu, gemma4_open in src/models/gemma4/g4_backend.cpp, nemochonk_open in
// src/models/nemochonk/nc_backend.cpp.  This file is still the only place that says a family is in the build; the
// sentinel a factory can return (kNeedsLegacyPath) lives in the manifest header so no family's library has to link
// another's.  The Qwen3.6-35B-A3B family (qwen35moe) is retired from this build: its engine and the standalone
// slender-q36 binary are gone.
#include "slender/models/backends.hpp"

#ifdef SLENDER_HAVE_GEMMA4  // a HIP build takes each of these families only when asked (CMakeLists.txt)
#include "slender/models/gemma4.hpp"
#endif
#ifdef SLENDER_HAVE_NEMOCHONK
#include "slender/models/nemochonk.hpp"
#endif
#ifdef SLENDER_HAVE_MUSE_GLIMMER
#include "models/muse_glimmer/mg_model.hpp"
#endif
#ifdef SLENDER_HAVE_MINICPM5
#include "slender/models/minicpm5.hpp"
#endif
#ifdef SLENDER_HAVE_INKLING2
#include "slender/models/inkling2.hpp"
#endif
#include "slender/runtime/registry.hpp"

namespace slender::models {

void register_backends() {
#ifdef SLENDER_HAVE_INKLING2
    slender::runtime::register_backend({{"inkling2", "Inkling 2 Mini"}, &inkling2_open});
#endif
#ifdef SLENDER_HAVE_MINICPM5
    slender::runtime::register_backend({{"minicpm5_moe", "MiniCPM5-15B-A2.5B"}, &minicpm5_open});
#endif
#ifdef SLENDER_HAVE_GEMMA4
    // MM2b-3 (G1a): Gemma 4 26B-A4B.  Its own module owns the loader and the exact forward; this line is the whole
    // registration, and the family answers to `general.architecture = gemma4`.
    slender::runtime::register_backend({{"gemma4", "Gemma 4 26B-A4B"}, &gemma4_open});
#endif
#ifdef SLENDER_HAVE_NEMOCHONK
    slender::runtime::register_backend({{"nemochonk", "NemoChonk-Nano-95B-A7B-Preview"}, &nemochonk_open});
#endif
#ifdef SLENDER_HAVE_MUSE_GLIMMER
    slender::runtime::register_backend({{"muse_glimmer", "Muse Glimmer 1.5 30B"}, &muse_glimmer_open});
#endif
    // The next families: one line here plus their module (and the pair in kFamilyManifest, which a CPU-only test reads).
}

}  // namespace slender::models
