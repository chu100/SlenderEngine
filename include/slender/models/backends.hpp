// include/slender/models/backends.hpp - the one place that says which model families this build runs (MR-3).
//
// `slender`'s family switch (src/program/generate.cpp) calls register_backends() before dispatching through
// slender::runtime::run_backend(); the other entry points reach the same table through the runner.  Adding a family
// adds one line to src/models/backends.cpp - no runtime file and no other backend changes; tests/runtime/registry_test.cpp
// and the MR-8 echo backend are the proof.
#pragma once

namespace slender::models {

/// The GGUF architectures this build's manifest registers, in registration order, as "arch\0Title\0...\0" - the exact
/// pairs src/models/backends.cpp passes to register_backend, kept here so a CPU-only test can pin the manifest without
/// linking four GPU libraries.  The legacy `qwen4exp` path is not a registry family (it stays in `slender` itself), and
/// the retired Qwen3.6-35B-A3B family (`qwen35moe`) is no longer part of this build.
inline constexpr const char* kFamilyManifest =
    "inkling2\0Inkling 2 Mini\0"
    "minicpm5_moe\0MiniCPM5-15B-A2.5B\0"
    "gemma4\0Gemma 4 26B-A4B\0"
    "nemochonk\0NemoChonk-Nano-95B-A7B-Preview\0"
    "muse_glimmer\0Muse Glimmer 1.5 30B\0";

/// Registers every backend this build links.  Idempotent; safe to call from any entry point.
void register_backends();

/// The error a factory returns when the request needs a capability the runtime contract has no hook for, so the
/// caller should take the model's own direct path instead (MR-3: MTP drafting, vision, checkpoints, batch windows).
///
/// MR-5: this moved here from include/slender/models/qwen36.hpp.  The two factories that used to return it now build as
/// separate libraries; the sentinel belongs to the manifest header rather than to one family's - a constant, no
/// behaviour.  The retired Qwen3.6 factory was its main caller; the runner (src/runtime/runner.cpp) still recognizes
/// the sentinel and reports that the model's own direct path is required, and the INK-0 reference harness now runs its
/// direct load inside inkling2_open instead of returning this.
inline constexpr const char* kNeedsLegacyPath = "needs the model's direct path";

}  // namespace slender::models
