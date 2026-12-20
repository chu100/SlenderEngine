// src/models/inkling2/inkling2.hpp - the Inkling 2 module's seam to the shared loader (MR-5).
//
// The family dispatch in the engine's load() reads general.architecture and hands an inkling2 file here.  The
// forward itself stays behind the backend (InkBackend/InkSession, inkling2_open in include/slender/models/inkling2.hpp);
// this is only the loader the dispatch needs before a backend exists.
#pragma once

#include <string>

#include "models/model_types.hpp"

namespace slender::models {

/// Geometry, the 694-tensor check, then (with SLENDER_INK2_IDS) the native host forward.  On success it does not
/// return: the INK-0 harness runs the forward and exits (MR-4 keeps that as the reference path).
bool load_inkling2(Model& m, std::string& err);

}  // namespace slender::models
