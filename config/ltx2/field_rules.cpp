#include "config/ltx2/field_rules.hpp"

#include <map>

#include "config/generate_config.hpp"
#include "config/ltx2/adapter_records.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "kinomtl/ltx2/sigma_window.hpp"

namespace kinomtl::config::ltx2 {

namespace {

constexpr std::string_view kDraftWindow = "draft_adapter_sigma_window"_option;
constexpr std::string_view kRefinerWindow = "refiner_adapter_sigma_window"_option;
constexpr std::string_view kDraftSteps = "draft_adapter_step_strengths"_option;
constexpr std::string_view kRefinerSteps = "refiner_adapter_step_strengths"_option;
constexpr std::string_view kDraftTiming[] = {"draft_noise"_option, kDraftWindow, kDraftSteps};
constexpr std::string_view kRefinerTiming[] = {kRefinerWindow, kRefinerSteps};

}  // namespace

void check_value(const Admission& a, const GenerateField& field, const std::string& where,
                 const text::Value& value) {
    const std::string_view path = field.path;
    if (path == kDraftWindow || path == kRefinerWindow) {
        admit_adapter_member(a, "sigma_window", value, where);
    }
    if (path == kDraftSteps || path == kRefinerSteps) {
        admit_adapter_member(a, path == kDraftSteps ? "stage1_steps" : "stage2_steps", value,
                             where);
    }
    if (value.is(VKind::integer)) {
        const __int128 n = value.as_integer();
        // Each latent covers 32 pixels. The half-size stage is checked after the layers merge.
        if ((path == "width"_option || path == "height"_option) &&
            n % kinomtl::ltx2::kVideoSpaceScale != 0) {
            refuse_value(a, where, "a multiple of 32 for one stage or 64 for two", value);
        }
        // A latent frame holds 8 frames after the first.
        if (path == "frames"_option && (n - 1) % 8 != 0) {
            refuse_value(a, where, "one more than a multiple of 8, such as 121", value);
        }
        // The draft's and the refine's step counts, each a recipe's.
        if (path == "draft_steps"_option && n != 8 && n != 4 && n != 2) {
            refuse_value(a, where, "8, 4 or 2", value);
        }
        if (path == "refiner_steps"_option && n != 3 && n != 1) {
            refuse_value(a, where, "\"auto\", 3 or 1", value);
        }
        // The region window: odd, centered on its token.
        if (path == "adain_region_window"_option && n % 2 == 0) {
            refuse_value(a, where, "an odd number of tokens from 3 to 15", value);
        }
        // Temporal coherence's window: odd, centered on its frame away from the clip's ends.
        if (path == "coherence_frames"_option && n % 2 == 0) {
            refuse_value(a, where, "\"all\", or an odd number of latent frames from 3", value);
        }
        struct Grid {
            std::string_view path;
            int grid, nonzero_minimum;
        };
        static constexpr Grid grids[] = {{"vae_temporal_tile_frames"_option, 8, 16},
                                         {"vae_temporal_overlap_frames"_option, 8, 0}};
        for (const Grid& g : grids) {
            if (path == g.path && n != 0 && (n < g.nonzero_minimum || n % g.grid != 0)) {
                const std::string multiple = "a multiple of " + std::to_string(g.grid);
                refuse_value(a, where,
                             g.nonzero_minimum == 0 ? multiple
                                                    : "0, or " + multiple + " of at least " +
                                                          std::to_string(g.nonzero_minimum),
                             value);
            }
        }
    }
}

FieldGrammar grammar_of(std::string_view path) {
    using K = GrammarKind;
    static const std::map<std::string_view, FieldGrammar> grammars = {
        {"stage1_sigmas"_option, {K::sigma_schedule}},
        {"stage2_sigmas"_option, {K::sigma_schedule}},
        {kDraftSteps, {K::adapter_step_strengths}},
        {kRefinerSteps, {K::adapter_step_strengths}},
        {"stage1_sparse_attention"_option, {K::sparse_attention_steps}},
        {"stage2_sparse_attention"_option, {K::sparse_attention_steps}},
        {"stage1_dense_layers"_option, {K::layer_ranges}},
        {"stage2_dense_layers"_option, {K::layer_ranges}}};
    const auto found = grammars.find(path);
    return found == grammars.end() ? FieldGrammar{} : found->second;
}

std::span<const std::string_view> stage_adapter_timing_options(int stage) {
    if (stage == 1) {
        return kDraftTiming;
    }
    return kRefinerTiming;
}

std::string_view stage_adapter_timing_option(const text::Value& values, int stage) {
    std::string_view authored;
    for (const std::string_view option : stage_adapter_timing_options(stage)) {
        if (given(values, option) == nullptr) {
            continue;
        }
        if (!authored.empty()) {
            throw ConfigError(std::string(authored) + " and " + std::string(option) +
                              " both set the stage adapter's timing in the same layer");
        }
        authored = option;
    }
    return authored;
}

void stage_adapter_window_spelling(text::Value& layer) {
    for (const std::string_view option : {kDraftWindow, kRefinerWindow}) {
        if (text::Value* window = layer.find(option);
            window != nullptr && window->is(VKind::string)) {
            *window = text::Value::from_string(
                kinomtl::ltx2::sigma_window_text(kinomtl::ltx2::parse_sigma_window(
                    window->as_string(), kinomtl::ltx2::BandValue::strength)));
        }
    }
}

}  // namespace kinomtl::config::ltx2
