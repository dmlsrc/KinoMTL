// LTX-2's VAE tiling rules: a tile value alone selects custom tiling, a tile size beside auto or
// single tiling is refused, and the geometry a mode does not use is dropped from the effective
// values.
#pragma once

#include "config/admission.hpp"

namespace kinomtl::config::ltx2 {

// source: a tile value alone means custom; beside auto or single, a tile size contradicts it.
void tiling_input_rule(const Admission& a, text::Value& layer);

// effective: the tile sizes that the tiling mode ignores dropped, under auto or single tiling.
void drop_inactive_tiling(text::Value& values);

// after implications: tile values without a mode select custom; auto and single drop them.
void tiling_selection(text::Value& layer);

}  // namespace kinomtl::config::ltx2
