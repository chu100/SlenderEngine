// include/strata/models/nemochonk.hpp - NemoChonk-Nano-95B-A7B (MistralLarge5) backend factory.
#pragma once

#include <memory>
#include <string>

#include "strata/runtime/backend.hpp"

namespace strata::models {

/// Opens a native NemoChonk checkpoint directory (`params.json` + `consolidated.safetensors.index.json`) from
/// `--model`. Phase 1 is a skeleton: the factory returns a backend whose forward methods report that Phase 2 is not
/// implemented yet.
std::unique_ptr<strata::runtime::ModelBackend> nemochonk_open(const strata::runtime::OpenRequest& req, std::string& err);

}  // namespace strata::models
