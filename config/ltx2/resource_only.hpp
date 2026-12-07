// LTX-2's work that a resource-only operation refuses: a dry run reports the model files, and
// neither generates nor restarts.
#pragma once

#include "config/model.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config::ltx2 {

// Whether the effective values, or a restart, ask to generate: a prompt, the unconditional prompt,
// a restart, or saved text conditioning.
bool generation_requested(const Model& model, const text::Value& effective, bool restart);

// For LTX-2, a dry run that the effective values, or a restart, also ask to generate is refused.
void refuse_resource_only_work(const Model& model, const text::Value& effective, bool restart);

}  // namespace kinomtl::config::ltx2
