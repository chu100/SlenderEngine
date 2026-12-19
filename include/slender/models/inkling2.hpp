// include/slender/models/inkling2.hpp - the Inkling 2 Mini backend's factory (MR-4).
//
// The backend lives beside the host forward in src/models/inkling2/inkling2.cu (namespace ink2 + InkBackend/InkSession,
// moved there by MR-5).  Its Session runs the whole-sequence host forward: correct, slow, and the reference the state
// work (MR-6) is checked against.
#pragma once

#include <memory>
#include <string>

#include "slender/runtime/backend.hpp"

namespace slender::models {

/// Opens an inkling2 file from the process's command line (`--model`).  The INK-0 reference harness
/// (SLENDER_INK2_IDS) stays on the model's own path and gets kNeedsLegacyPath.
std::unique_ptr<slender::runtime::ModelBackend> inkling2_open(const slender::runtime::OpenRequest& req, std::string& err);

}  // namespace slender::models
