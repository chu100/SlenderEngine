// include/strata/models/backends.hpp - the one place that says which model families this build runs (MR-3).
//
// Every entry point calls register_backends() before dispatching (strata-q36 and `strata` both reach it through
// strata::qwen35::run).  Adding a family adds one line to src/models/backends.cpp - no runtime file and no other
// backend changes; tests/runtime/registry_test.cpp and the MR-8 echo backend are the proof.
#pragma once

namespace strata::models {

/// The GGUF architectures this build's manifest registers, in registration order, as "arch\0Title\0...\0" - the exact
/// pairs src/models/backends.cpp passes to register_backend, kept here so a CPU-only test can pin the manifest without
/// linking four GPU libraries.  U1: the four families the unified `strata` binary runs.
inline constexpr const char* kFamilyManifest =
    "qwen35moe\0Qwen3.6-35B-A3B\0"
    "inkling2\0Inkling 2 Mini\0"
    "minicpm5_moe\0MiniCPM5-15B-A2.5B\0"
    "gemma4\0Gemma 4 26B-A4B\0"
    "nemochonk\0NemoChonk-Nano-95B-A7B-Preview\0";

/// Registers every backend this build links.  Idempotent; safe to call from any entry point.
void register_backends();

/// The error a factory returns when the request needs a capability the runtime contract has no hook for, so the
/// caller should take the model's own direct path instead (MR-3: MTP drafting, vision, checkpoints, batch windows).
///
/// MR-5: this moved here from include/strata/models/qwen36.hpp.  Both factories return it (qwen36_open for the plain
/// modes that still decode in run(), inkling2_open for the INK-0 harness), and the two backends now build as separate
/// libraries, so the sentinel belongs to the manifest header rather than to one family's - a constant, no behaviour.
inline constexpr const char* kNeedsLegacyPath = "needs the model's direct path";

}  // namespace strata::models
