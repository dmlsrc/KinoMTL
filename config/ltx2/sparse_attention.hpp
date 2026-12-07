// LTX-2's sparse video self-attention as a run's configuration sets it: each stage's schedule
// resolved against the stage's steps, its sigmas' (stage 1's as stage1_sigmas gives them, the
// draft's steps' among them, stage 2's as stage2_sigmas does) or the distilled schedule's
// (recipe.hpp), with its dense layers and the refinement both stages share.
#pragma once

#include <array>
#include <string>

#include "config/model.hpp"
#include "kinomtl/ltx2/options.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config::ltx2 {

// Both stages' sparse attention from `values`, each field given or at its default. Throws
// ConfigError for a schedule its stage cannot take.
std::array<kinomtl::ltx2::StageSparseAttention, 2> stage_sparse_attention(
    const Model& model, const text::Value& values);

// A stage's sparse attention as the run's log shows it: each step's tau or dense,
// then its dense layers and any refinement but off: "1, 1.25, 1.5; dense layers 0; refinement
// routing".
std::string sparse_attention_text(const kinomtl::ltx2::StageSparseAttention& stage);

}  // namespace kinomtl::config::ltx2
