// LTX-2's record rules, the checks of the merged values, which come before KinoMTL's own refusals:
// the VAE tiling, HDR references and sources, the unconditional prompt, AdaIN, temporal
// coherence, the draft and the refiner,
// sparse attention steps against each stage's schedule, image frames and keyframe slots against
// the frames, the settings' signpost log, and the model settings' own rules.
#pragma once

#include "config/model.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config::ltx2 {

// The record rules applied once the layers are merged, each with its record's location.
void check_records(const Model& model, const text::Value& values);

}  // namespace kinomtl::config::ltx2
