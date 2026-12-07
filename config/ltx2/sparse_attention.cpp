#include "config/ltx2/sparse_attention.hpp"

#include <cstdint>
#include <format>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "config/generate_config.hpp"
#include "config/grammars.hpp"
#include "config/ltx2/draft.hpp"
#include "config/ltx2/refiner.hpp"
#include "config/restart_selection.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "kinomtl/text/strings.hpp"

namespace kinomtl::config::ltx2 {

std::array<kinomtl::ltx2::StageSparseAttention, 2> stage_sparse_attention(
    const Model& model, const text::Value& values) {
    const std::string refinement_name =
        value_or_default(model, values, "sparse_attention_refinement"_option).as_string();
    const std::optional<kinomtl::ltx2::SparseRefinement> refinement =
        kinomtl::ltx2::SparseRefinement::parse(refinement_name);
    if (!refinement) {
        throw ConfigError("sparse_attention_refinement: no refinement " + refinement_name);
    }
    struct Stage {
        int number;
        std::string_view schedule, layers;
        std::int64_t distilled_steps;
    };
    const std::array<Stage, 2> stages{
        {{1, "stage1_sparse_attention"_option, "stage1_dense_layers"_option,
          static_cast<std::int64_t>(std::size(kinomtl::ltx2::kStage1Sigmas)) - 1},
         {2, "stage2_sparse_attention"_option, "stage2_dense_layers"_option,
          static_cast<std::int64_t>(std::size(kinomtl::ltx2::kStage2Sigmas)) - 1}}};
    std::array<kinomtl::ltx2::StageSparseAttention, 2> out;
    for (std::size_t i = 0; i < out.size(); ++i) {
        const Stage& s = stages[i];
        // Each stage's schedule as its recipe may imply it: stage 1's the draft's steps', stage
        // 2's a one-step refine's.
        std::int64_t steps = s.distilled_steps;
        if (const std::vector<double> given =
                s.number == 1 ? stage1_sigmas(values) : stage2_sigmas(values);
            !given.empty()) {
            steps = static_cast<std::int64_t>(given.size()) - 1;
        }
        try {
            out[i].taus = resolve_step_schedule(
                parse_step_schedule(value_or_default(model, values, s.schedule).as_string()), steps,
                std::string(s.schedule), s.number);
            out[i].dense_layers =
                parse_layer_ranges(value_or_default(model, values, s.layers).as_string());
        } catch (const GrammarError& error) {
            throw ConfigError(error.message);
        }
        out[i].refinement = *refinement;
    }
    return out;
}

std::string sparse_attention_text(const kinomtl::ltx2::StageSparseAttention& stage) {
    std::vector<std::string> steps;
    for (const std::optional<double>& tau : stage.taus) {
        steps.push_back(tau ? std::format("{}", *tau) : std::string("dense"));
    }
    std::string out =
        text::join(steps, ", ") + "; dense layers " + layer_ranges_text(stage.dense_layers);
    if (stage.refinement.error_routing || stage.refinement.first_order) {
        out += "; refinement " + std::string(stage.refinement.name());
    }
    return out;
}

}  // namespace kinomtl::config::ltx2
