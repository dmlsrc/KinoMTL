#include "config/ltx2/stage_locks.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "config/defaults.hpp"
#include "config/generate_config.hpp"
#include "config/ltx2/adain.hpp"
#include "config/ltx2/adapter_records.hpp"
#include "config/ltx2/binding.hpp"
#include "config/ltx2/chunks.hpp"
#include "config/ltx2/coherence.hpp"
#include "config/ltx2/draft.hpp"
#include "config/ltx2/duration.hpp"
#include "config/ltx2/image_conditions.hpp"
#include "config/ltx2/known_adapters.hpp"
#include "config/ltx2/noise_levels.hpp"
#include "config/ltx2/reference_video.hpp"
#include "config/ltx2/refiner.hpp"
#include "config/ltx2/sparse_attention.hpp"
#include "config/ltx2/stage_adapters.hpp"
#include "config/restart_selection.hpp"
#include "config/user_paths.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/frame_rate.hpp"
#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "kinomtl/text/strings.hpp"

namespace kinomtl::config::ltx2 {

namespace {

// The image profile the stage uses, including the legacy shorthand in author order.
text::Value image_profile(const text::Value& values, int stage) {
    text::Value out = text::Value::make_array();
    const std::vector<ImageCondition> images = configured_images(values);
    if (images.empty()) {
        return out;
    }
    const std::optional<std::int64_t> frames = resolved_frames(values);
    const auto layout = chunked_choice(values);
    const auto chunk_index = [&](std::int64_t frame) {
        return layout ? kinomtl::ltx2::clip_chunk_index(frame, layout->frames, layout->carry_frames)
                      : std::size_t(0);
    };
    const auto reached =
        layout && !frames ? std::nullopt : std::optional(chunk_index(frames.value_or(1) - 1) + 1);
    for (const ImageCondition& image : images) {
        text::Value entry = text::Value::make_array();
        entry.items().push_back(text::Value::from_string(image.path.string()));
        const std::string key = frame_position_key(image.frame_index);
        const bool local_last = image.each_chunk && reached != 1 && key == "last";
        const auto frame = frames && !local_last
                               ? std::optional(resolve_frame_position(key, *frames))
                               : std::nullopt;
        entry.items().push_back(text::Value::from_bool(image.each_chunk));
        entry.items().push_back(frame ? text::Value::from_integer(*frame)
                                      : text::Value::from_string(key));
        entry.items().push_back(text::Value::from_real(image.strength_for_stage(stage)));
        // Compare the entries the stage can actually use. A clip-time record takes one entry
        // from its owning chunk. An every-chunk record never uses entries past the last chunk.
        std::span<const double> biases = image.attention_bias;
        if (!image.each_chunk && !biases.empty() && (frame || key.starts_with('-'))) {
            const std::size_t owner = frame ? chunk_index(*frame) : 0;
            biases = biases.subspan(std::min(owner, biases.size() - 1), 1);
        } else if (reached) {
            biases = biases.first(std::min(*reached, biases.size()));
        }
        // Identical trailing values extend the same schedule. A zero alone gives no bias.
        std::size_t n = biases.size();
        while (n > 1 && biases[n - 1] == biases[n - 2]) {
            --n;
        }
        text::Value schedule = text::Value::make_array();
        if (n > 1 || (n == 1 && biases.front() != 0.0)) {
            for (std::size_t i = 0; i < n; ++i) {
                schedule.items().push_back(text::Value::from_real(biases[i]));
            }
        }
        entry.items().push_back(std::move(schedule));
        out.items().push_back(std::move(entry));
    }
    return out;
}

// Canonical target terms, so that attn1.gate and gate.attn1, or @0-3+4-7 and @0-7, lock alike.
text::Value adapter_terms(const std::vector<std::string>& terms) {
    text::Value list = text::Value::make_array();
    for (const std::string& term : canonical_adapter_terms(terms)) {
        list.items().push_back(text::Value::from_string(term));
    }
    return list;
}

// A selected adapter's identity, strength, and authored timing for one stage. A stage-owned
// entry stays selected at zero strength. An explicit record targets the stages with nonzero base
// strength, including those where an all-zero list turns the adapter off for every step.
text::Value adapter_entry(const text::Value& values, const text::Value& record, int stage,
                          const KnownAdapter* owner = nullptr) {
    const auto selection = adapter_selection(record);
    const bool distilled = is_distilled(record);
    if (distilled && stage == 2 && refiner_of(values) != kinomtl::ltx2::RefinerKind::distilled) {
        return text::Value::make_null();
    }
    text::Value strength = text::Value::from_real(selection.strength_for_stage(stage));
    if (distilled && record.find("strength") == nullptr &&
        record.find(stage == 1 ? "stage1_strength" : "stage2_strength") == nullptr) {
        const text::Value* generation = given(values, "model_generation"_option);
        strength =
            generation == nullptr || !generation->is(VKind::string)
                ? text::Value::make_null()
                : text::Value::from_real(kinomtl::ltx2::distilled_adapter_strength(
                      generation->as_string() == "2.3" ? kinomtl::ltx2::ModelGeneration::ltx23
                                                       : kinomtl::ltx2::ModelGeneration::ltx25));
    }
    if (owner == nullptr && strength.is(VKind::real) && strength.as_real() == 0.0) {
        return text::Value::make_null();
    }
    text::Value identity;
    if (const std::string keyword = keyword_of(record); !keyword.empty()) {
        identity.set("name", text::Value::from_string(keyword));
    } else {
        identity.set("path", text::Value::from_string(selection.path.string()));
        if (owner != nullptr) {
            // A recipe's file choice keeps the catalog adapter's profile even for a custom path.
            identity.set("name", text::Value::from_string(owner->keyword));
        }
    }
    if (distilled) {
        identity.set("distilled", text::Value::from_bool(true));
    }
    identity.set("exclude", adapter_terms(selection.exclude));
    identity.set("include", adapter_terms(selection.include));
    text::Value entry;
    entry.set("identity", std::move(identity));
    entry.set("strength", std::move(strength));
    const auto cutoff = owner != nullptr && stage == 1 ? draft_adapter_noise(values) : std::nullopt;
    if (cutoff) {
        entry.set("cutoff", text::Value::from_real(static_cast<float>(cutoff->level)));
    } else if (const auto& window = selection.window_for_stage(stage); !window.empty()) {
        entry.set("window", sigma_window_value(window));
    }
    if (const auto& listed = selection.steps_for_stage(stage); !listed.empty()) {
        text::Value steps = text::Value::make_array();
        for (const double step : listed) {
            steps.items().push_back(text::Value::from_real(step));
        }
        entry.set("steps", std::move(steps));
    }
    return entry;
}

struct AdapterProfile {
    text::Value owned = text::Value::make_null();
    std::vector<text::Value> records;
    std::size_t insertion = 0;

    std::vector<text::Value> ordered() const {
        auto out = records;
        if (!owned.is(VKind::null)) {
            out.insert(out.begin() + static_cast<std::ptrdiff_t>(insertion), owned);
        }
        return out;
    }
};

// The selected entries in engine order. Stage options insert their entry after distillation,
// or first when there is no distilled entry (add_stage_adapters).
AdapterProfile adapter_profile(const text::Value& values, int stage) {
    AdapterProfile out;
    if (const text::Value* records = given(values, "adapters"_option)) {
        for (const text::Value& record : records->items()) {
            text::Value entry = adapter_entry(values, record, stage);
            if (!entry.is(VKind::null)) {
                out.records.push_back(std::move(entry));
            }
            if (is_distilled(record)) {
                out.insertion = out.records.size();
            }
        }
    }
    const auto owned = stage_adapter_records(values, stage == 1, stage == 2);
    if (!owned.empty()) {
        out.owned = adapter_entry(values, owned.front().record, stage,
                                  stage_adapter_choice(values, stage).adapter);
    }
    return out;
}

struct AdapterField {
    std::string_view key;
    std::string_view member;
};

constexpr AdapterField kDraftAdapterFields[] = {{"draft_adapter"_option, "identity"},
                                                {"draft_strength"_option, "strength"},
                                                {"draft_noise"_option, "cutoff"},
                                                {"draft_adapter_sigma_window"_option, "window"},
                                                {"draft_adapter_step_strengths"_option, "steps"}};
constexpr AdapterField kRefinerAdapterFields[] = {
    {"refiner_adapter"_option, "identity"},
    {"refiner_strength"_option, "strength"},
    {"refiner_adapter_sigma_window"_option, "window"},
    {"refiner_adapter_step_strengths"_option, "steps"}};

bool adapter_field(std::string_view path) {
    return path == "adapters"_option ||
           std::ranges::contains(kDraftAdapterFields, path, &AdapterField::key) ||
           std::ranges::contains(kRefinerAdapterFields, path, &AdapterField::key);
}

std::vector<std::string_view> adapter_changes(const text::Value& current, const text::Value& parent,
                                              int stage) {
    const AdapterProfile now = adapter_profile(current, stage);
    const AdapterProfile then = adapter_profile(parent, stage);
    if (now.ordered() == then.ordered()) {
        return {};
    }
    // Name the options the user can edit. The comparison above allows different scopes when
    // they describe the same selection and timing, including a recipe and its LV shortcut.
    std::vector<std::string_view> changed;
    const auto fields = stage == 1 ? std::span<const AdapterField>(kDraftAdapterFields)
                                   : std::span<const AdapterField>(kRefinerAdapterFields);
    for (const AdapterField& field : fields) {
        const text::Value* a = now.owned.find(field.member);
        const text::Value* b = then.owned.find(field.member);
        if (field.member == "strength") {
            if ((a != nullptr ? a->as_real() : 1.0) != (b != nullptr ? b->as_real() : 1.0)) {
                changed.push_back(field.key);
            }
        } else if ((a == nullptr) != (b == nullptr) || (a != nullptr && *a != *b)) {
            changed.push_back(field.key);
        }
    }
    if (now.records != then.records || changed.empty()) {
        changed.push_back("adapters"_option);
    }
    return changed;
}

// A sparse attention field as a restart compares it, by its effect on the stages a restart keeps:
// a stage's schedule as its steps' taus, an empty list for a
// dense stage however it is spelled; its dense layers, and the refinement, only for a stage that
// ran sparse, null otherwise. A stage-2 restart keeps stage 1's, a decode both stages'. Nullopt for
// any other field.
std::optional<text::Value> sparse_value(const Model& model, const text::Value& values,
                                        std::string_view path, std::string_view stage) {
    const bool schedule =
        path == "stage1_sparse_attention"_option || path == "stage2_sparse_attention"_option;
    const bool layers =
        path == "stage1_dense_layers"_option || path == "stage2_dense_layers"_option;
    if (!schedule && !layers && path != "sparse_attention_refinement"_option) {
        return std::nullopt;
    }
    const auto stages = stage_sparse_attention(model, values);
    const kinomtl::ltx2::StageSparseAttention& own =
        path == "stage1_sparse_attention"_option || path == "stage1_dense_layers"_option
            ? stages[0]
            : stages[1];
    if (schedule) {
        text::Value taus = text::Value::make_array();
        if (own.active()) {
            for (const std::optional<double>& tau : own.taus) {
                taus.items().push_back(tau ? text::Value::from_real(*tau)
                                           : text::Value::make_null());
            }
        }
        return taus;
    }
    if (layers) {
        if (!own.active()) {
            return text::Value::make_null();
        }
        text::Value out = text::Value::make_array();
        for (const std::int64_t layer : own.dense_layers) {
            out.items().push_back(text::Value::from_integer(layer));
        }
        return out;
    }
    const auto refinement = [](const kinomtl::ltx2::StageSparseAttention& s) {
        return s.active() ? text::Value::from_string(s.refinement.name())
                          : text::Value::make_null();
    };
    if (stage == "stage-2") {
        return refinement(stages[0]);
    }
    return text::Value::make_array({refinement(stages[0]), refinement(stages[1])});
}

// A field's value as a restart compares it: its default where none is given, a number as a float, a
// path with its leading ~ expanded and its remaining bytes kept,
// the frames a duration resolves to, whether the run chunks (chunks_run), the frame rate as its
// float, the images through the
// profile of each completed stage, sparse attention and temporal coherence's window, frames and
// conditions by their effect (sparse_value, coherence_stage_value), and the stages
// as they resolve (resolved_stages), and each stage's schedule and sampler, the refine's noise
// level, refiner, step count, AdaIN factor, anchored background, and audio as they resolve
// (stage1_sigmas, stage2_sigmas, recipe_sampler, refiner_noise, compared_refiner, refine_steps,
// adain_stage_value, adain_background_stage_value,
// refiner_audio), so that a recipe's implied schedule, sampler, level, steps, factor, background or
// audio equals the same written out, and lv-1step at strength 1 on its own file equals
// refiner_steps 1.
text::Value stage_value(const Model& model, const text::Value& values, const GenerateField& field,
                        std::string_view stage) {
    if (field.path == "images"_option) {
        if (stage == "stage-2") {
            return image_profile(values, 1);
        }
        return text::Value::make_array({image_profile(values, 1), image_profile(values, 2)});
    }
    // The shorthand fields take part in the same image comparison as explicit records.
    if (field.path == "reference_image"_option || field.path == "reference_image_strength"_option ||
        field.path == "reference_attention_bias"_option) {
        return text::Value::make_null();
    }
    if (field.path == "frames"_option) {
        const std::optional<std::int64_t> frames = resolved_frames(values);
        return frames ? text::Value::from_integer(*frames) : text::Value::make_null();
    }
    // Whether the run chunks, so that a layout given beside chunked = false is no change, and
    // --no-chunked over a chunked run's layout, which turns it off, is one.
    if (field.path == "chunked"_option) {
        return text::Value::from_bool(chunks_run(values));
    }
    if (field.path == "fps"_option) {
        const FrameRate rate = rate_of(value_or_default(model, values, field.path));
        return text::Value::from_real(static_cast<double>(rate.numerator) /
                                      static_cast<double>(rate.denominator));
    }
    if (field.path == "stage1_sigmas"_option || field.path == "stage2_sigmas"_option) {
        text::Value levels = text::Value::make_array();
        for (const double level :
             field.path == "stage1_sigmas"_option ? stage1_sigmas(values) : stage2_sigmas(values)) {
            levels.items().push_back(text::Value::from_real(level));
        }
        return levels;
    }
    // The refine's noise level as it resolves, so that a ladder name and its level are one,
    // and auto compares as its recipe's level.
    if (field.path == "refiner_noise"_option) {
        return text::Value::from_real(refiner_noise_choice(values).level);
    }
    // The refine's steps as they resolve, auto among them; the refiner as compared_refiner gives
    // it, lv-1step the distilled stage 2 in one step that refiner_steps 1 runs.
    if (field.path == "refiner_steps"_option) {
        return text::Value::from_integer(refine_steps(values));
    }
    if (field.path == "refiner"_option) {
        return text::Value::from_string(compared_refiner(refiner_value(values)));
    }
    // Stage 2's AdaIN factor and audio as they resolve, so that writing out the refiner's is no
    // change; anchored's background too, draft the factor 1 it is.
    if (field.path == "adain"_option) {
        return adain_stage_value(values);
    }
    if (field.path == "adain_background"_option) {
        return adain_background_stage_value(values);
    }
    if (field.path == "refiner_audio"_option) {
        return text::Value::from_string(kinomtl::ltx2::refiner_audio_name(refiner_audio(values)));
    }
    // A sampler at auto as its stage's recipe implies it, so that writing it out is no change.
    if (field.path == "stage1_sampler"_option || field.path == "stage2_sampler"_option) {
        const text::Value value = value_or_default(model, values, field.path);
        const std::optional<Sampler> recipe =
            recipe_sampler(values, field.path == "stage1_sampler"_option ? 1 : 2);
        if (recipe && value.is(VKind::string) && value.as_string() == "auto") {
            return text::Value::from_string(*recipe == Sampler::ancestral ? "ancestral"
                                                                          : "deterministic");
        }
        return value;
    }
    if (std::optional<text::Value> sparse = sparse_value(model, values, field.path, stage)) {
        return *std::move(sparse);
    }
    // Temporal coherence's window, frames and conditions by their effect on the kept stages.
    if (std::optional<text::Value> coherence = coherence_stage_value(values, field.path, stage)) {
        return *std::move(coherence);
    }
    // The video as it resolves: unset, on.
    if (field.path == "generate_video"_option) {
        return text::Value::from_bool(!text_to_audio(values));
    }
    // The stages an unset value resolves to, an LTX-2.5 conversion's 1.
    if (field.path == "stages"_option) {
        const std::optional<std::int64_t> stages = resolved_stages(values);
        return stages ? text::Value::from_integer(*stages) : text::Value::make_null();
    }
    const text::Value value = value_or_default(model, values, field.path);
    if (value.is(VKind::null)) {
        return value;
    }
    if (field.path == "reference_video"_option) {
        return text::Value::from_string(absolute_path(expand_user(value.as_string())).string());
    }
    return typed(field, value);
}

// Whether `field` is the same in `current` and `parent` as a restart from `stage` compares it: its
// value, or for temporal coherence's strengths and windows the taus they give each step
// (coherence_effect), so that a change that gives each step the same tau is none.
bool unchanged(const Model& model, const text::Value& current, const text::Value& parent,
               const GenerateField& field, std::string_view stage,
               std::span<const std::string_view> draft_adapters = {},
               std::span<const std::string_view> refiner_adapters = {}) {
    if (adapter_field(field.path)) {
        return !std::ranges::contains(draft_adapters, field.path) &&
               !std::ranges::contains(refiner_adapters, field.path);
    }
    if ((field.path == "draft"_option && draft_adapters.empty()) ||
        (field.path == "refiner"_option && refiner_adapters.empty() &&
         refiner_of(current) == refiner_of(parent))) {
        return true;
    }
    // A chunked run's exposure left to auto at a restart replays the saved run's
    // (chunk_exposure in chunks.hpp), whatever its run log spells.
    if (field.path == "chunk_exposure"_option) {
        const text::Value exposure = value_or_default(model, current, field.path);
        if (exposure.is(VKind::string) && exposure.as_string() == "auto") {
            return true;
        }
    }
    if (stage_value(model, current, field, stage) == stage_value(model, parent, field, stage)) {
        return true;
    }
    const std::optional<text::Value> effect = coherence_effect(current, field.path);
    return effect && effect == coherence_effect(parent, field.path);
}

}  // namespace

// Each field the restart's stage locks whose value differs between this invocation and the saved
// run, refused by path in its policy's words; a draft's stop after stage 1, which a restart starts
// after; and a list of seeds, since a restart runs one.
void refuse_restart_changes(const Model& model, const text::Value& current,
                            const text::Value& parent, std::string_view stage) {
    const text::Value stop = value_or_default(model, current, "stop_after"_option);
    if (stop.is(VKind::string) && stop.as_string() == "stage-1") {
        throw ConfigError("restart: " + std::string(stage) +
                          " restart: stop_after stage-1 ends a run after stage 1, which a restart "
                          "does not run");
    }
    if (given(current, "seeds"_option) != nullptr) {
        throw ConfigError("restart: " + std::string(stage) +
                          " restart: seeds lists several seeds, and a restart runs one");
    }
    if (!resolved_frames(current)) {
        throw ConfigError("restart: " + std::string(stage) +
                          " restart: auto_duration runs the duration head, and a restart takes "
                          "the frames its run recorded; leave it out");
    }
    const auto draft_adapters = stage == "stage-2" || stage == "decode"
                                    ? adapter_changes(current, parent, 1)
                                    : std::vector<std::string_view>();
    const auto refiner_adapters =
        stage == "decode" ? adapter_changes(current, parent, 2) : std::vector<std::string_view>();
    std::vector<std::string> changed;
    for (const GenerateField& field : model.fields()) {
        const StagePolicy policy = field.at_restart(stage);
        if (policy.mode != StageMode::locked ||
            unchanged(model, current, parent, field, stage, draft_adapters, refiner_adapters)) {
            continue;
        }
        changed.push_back(field.path + " belongs to an earlier stage: " + policy.reason);
    }
    if (changed.empty()) {
        return;
    }
    std::sort(changed.begin(), changed.end());
    throw ConfigError("restart: " + std::string(stage) + " restart: " + text::join(changed, "; "));
}

std::vector<std::string> stage2_changes(const Model& model, const text::Value& current,
                                        const text::Value& parent,
                                        std::span<const std::string_view> except) {
    const auto refiner_adapters = adapter_changes(current, parent, 2);
    std::vector<std::string> out;
    for (const GenerateField& field : model.fields()) {
        if (field.path == "reference_video"_option ||
            std::ranges::contains(kReferenceVideoModifiers, field.path)) {
            continue;
        }
        if ((field.at_restart("decode").mode == StageMode::locked ||
             field.path == "generate_audio"_option) &&
            !std::ranges::contains(except, field.path) &&
            !unchanged(model, current, parent, field, "decode", {}, refiner_adapters)) {
            out.push_back(field.path);
        }
    }
    // Compare what stage 2 takes: both and 2 are equivalent, and a disabled or stage-1
    // guide has no effect on a refine.
    const auto stage2_reference = [](const text::Value& values) {
        auto reference = reference_video_choice(values);
        if (reference && (reference->stage == 1 || reference->strength == 0.0)) {
            reference.reset();
        }
        return reference;
    };
    const auto now = stage2_reference(current);
    const auto then = stage2_reference(parent);
    if (now.has_value() != then.has_value() ||
        (now && (now->path != then->path || now->strength != then->strength ||
                 now->fit != then->fit || now->filter != then->filter))) {
        out.emplace_back("reference_video"_option);
    }
    return out;
}

std::vector<std::string> stage2_noise_changes(const Model& model, const text::Value& current,
                                              const text::Value& parent) {
    std::vector<std::string> out;
    for (const std::string_view path : {"seed"_option, "noise_stream"_option}) {
        if (!unchanged(model, current, parent, *model.find_field(path), "stage-2")) {
            out.emplace_back(path);
        }
    }
    return out;
}

}  // namespace kinomtl::config::ltx2
