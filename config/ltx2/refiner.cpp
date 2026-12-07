#include "config/ltx2/refiner.hpp"

#include <algorithm>
#include <format>
#include <utility>

#include "config/generate_config.hpp"
#include "config/ltx2/adapter_records.hpp"
#include "config/ltx2/binding.hpp"
#include "config/ltx2/coherence.hpp"
#include "config/ltx2/draft.hpp"
#include "config/ltx2/stage_adapters.hpp"
#include "config/restart_selection.hpp"
#include "config/user_paths.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/text/write.hpp"

namespace kinomtl::config::ltx2 {

namespace {

using RefinerKind = kinomtl::ltx2::RefinerKind;

// Whether `values` give `path` a schedule of at least one level.
bool given_schedule(const text::Value& values, std::string_view path) {
    const text::Value* sigmas = given(values, path);
    return sigmas != nullptr && sigmas->is(VKind::array) && !sigmas->items().empty();
}

// refiner_noise as `values` give it, other than auto; null for auto or none.
const text::Value* given_noise(const text::Value& values) {
    const text::Value* noise = given(values, "refiner_noise"_option);
    return noise != nullptr && !(noise->is(VKind::string) && noise->as_string() == "auto")
               ? noise
               : nullptr;
}

// An explicit schedule sets the effective step count on the distilled transformer. The full
// SoL models keep their recipe's sampler and audio defaults with a custom schedule.
bool one_step_defaults(RefinerKind kind, std::int64_t recipe_steps, std::size_t sigmas) {
    return kind == RefinerKind::distilled && sigmas != 0 ? sigmas == 2 : recipe_steps == 1;
}

bool one_step_defaults(const text::Value& values) {
    const text::Value* sigmas = given(values, "stage2_sigmas"_option);
    const std::size_t count =
        sigmas != nullptr && sigmas->is(VKind::array) ? sigmas->items().size() : 0;
    return one_step_defaults(refiner_of(values), refine_steps(values), count);
}

bool one_step_defaults(const GenerateOptions& options) {
    return one_step_defaults(options.refiner.kind, options.refiner.steps,
                             options.stage2_sigmas.size());
}

bool active_refine_adapter(const GenerateOptions& options, std::string_view keyword) {
    const std::vector<float> sigmas = stage_schedule(options, 2);
    for (std::size_t index = 0; index < options.adapters.size(); ++index) {
        const KnownAdapter* adapter = known_adapter_entry(options, index);
        if (adapter != nullptr && adapter->keyword == keyword &&
            std::ranges::any_of(options.adapters[index].step_strengths(2, sigmas),
                                [](double strength) { return strength != 0.0; })) {
            return true;
        }
    }
    return false;
}

}  // namespace

bool is_one_step_adapter(const KnownAdapter* adapter) {
    return adapter != nullptr && adapter->keyword == kOneStepAdapter;
}

std::string refiner_value(const text::Value& values) {
    const text::Value* refiner = given(values, "refiner"_option);
    return refiner != nullptr && refiner->is(VKind::string) ? refiner->as_string() : "distilled";
}

std::string compared_refiner(std::string_view refiner) {
    return is_one_step_adapter(known_refiner_adapter(refiner))
               ? std::string(kinomtl::ltx2::refiner_name(RefinerKind::distilled))
               : std::string(refiner);
}

RefinerKind refiner_of(const text::Value& values) {
    const std::string refiner = refiner_value(values);
    for (const RefinerKind kind : {RefinerKind::sol23, RefinerKind::sol25}) {
        if (refiner == kinomtl::ltx2::refiner_name(kind)) {
            return kind;
        }
    }
    return RefinerKind::distilled;
}

const KnownAdapter* refiner_adapter_of(const text::Value& values) {
    return known_refiner_adapter(refiner_value(values));
}

std::int64_t refine_steps(const text::Value& values) {
    const text::Value* steps = given(values, "refiner_steps"_option);
    if (steps != nullptr && steps->is(VKind::integer)) {
        return static_cast<std::int64_t>(steps->as_integer());
    }
    return refiner_value(values) == "distilled" ? 3 : 1;
}

double refiner_strength(const text::Value& values) {
    const text::Value* strength = given(values, "refiner_strength"_option);
    return strength != nullptr ? strength->as_real() : 1.0;
}

NoiseLevel refiner_noise_choice(const text::Value& values) {
    if (const text::Value* noise = given_noise(values)) {
        return noise_level(*noise);
    }
    // auto: high for the distilled stage 2, a refiner adapter's own level, mid for the whole
    // SoL refiners; the data file's levels are ladder names (read_known_adapters).
    std::string_view name = "high";
    if (const KnownAdapter* adapter = refiner_adapter_of(values)) {
        name = adapter->refiner_noise;
    } else if (refiner_of(values) != RefinerKind::distilled) {
        name = "mid";
    }
    return NoiseLevel{*ladder_level(name), std::string(name)};
}

std::optional<NoiseLevel> refiner_noise(const text::Value& values) {
    if (refine_steps(values) != 1 || given_schedule(values, "stage2_sigmas"_option)) {
        return std::nullopt;
    }
    return refiner_noise_choice(values);
}

std::vector<double> stage2_sigmas(const text::Value& values) {
    std::vector<double> out;
    if (given_schedule(values, "stage2_sigmas"_option)) {
        for (const text::Value& level : given(values, "stage2_sigmas"_option)->items()) {
            out.push_back(level.as_real());
        }
    } else if (const auto noise = refiner_noise(values)) {
        out = {noise->level, 0.0};
    }
    return out;
}

std::optional<Sampler> recipe_sampler(const text::Value& values, int stage) {
    if (stage == 1 && two_step_adapter_drafts(values)) {
        return Sampler::ancestral;
    }
    if (stage == 2 && one_step_defaults(values)) {
        return Sampler::euler;
    }
    return std::nullopt;
}

std::string sigma_source(const text::Value& values, int stage) {
    if (given_schedule(values, stage == 1 ? "stage1_sigmas"_option : "stage2_sigmas"_option)) {
        return "explicit";
    }
    if (stage == 1 && draft_steps(values) != 8) {
        return "draft-steps";
    }
    if (stage == 2 && refiner_noise(values)) {
        return "refiner-noise";
    }
    return "distilled-literal";
}

std::optional<kinomtl::ltx2::RefinerAudio> refiner_audio_given(const text::Value& values) {
    using kinomtl::ltx2::RefinerAudio;
    const text::Value* audio = given(values, "refiner_audio"_option);
    if (audio == nullptr || !audio->is(VKind::string)) {
        return std::nullopt;
    }
    for (const RefinerAudio mode :
         {RefinerAudio::frozen, RefinerAudio::refined, RefinerAudio::isolated}) {
        if (audio->as_string() == kinomtl::ltx2::refiner_audio_name(mode)) {
            return mode;
        }
    }
    return std::nullopt;  // auto
}

kinomtl::ltx2::RefinerAudio refiner_audio(const text::Value& values) {
    return refiner_audio_given(values).value_or(one_step_defaults(values)
                                                    ? kinomtl::ltx2::RefinerAudio::frozen
                                                    : kinomtl::ltx2::RefinerAudio::refined);
}

kinomtl::ltx2::RefinerAudio refiner_audio(const GenerateOptions& options) {
    return options.refiner.audio.value_or(one_step_defaults(options)
                                              ? kinomtl::ltx2::RefinerAudio::frozen
                                              : kinomtl::ltx2::RefinerAudio::refined);
}

bool stage2_runs(const GenerateOptions& options) {
    return options.generate_video && !options.stop_after_stage1 &&
           options.stages.value_or(2) == 2 &&
           !(options.restart && options.restart->stage == "decode");
}

bool upscales_stage2(const GenerateOptions& options) {
    return stage2_runs(options) && (!options.restart || options.restart->stage2_start.empty());
}

std::optional<std::string> refiner_audio_warning(const GenerateOptions& options) {
    using kinomtl::ltx2::RefinerAudio;
    if (!stage2_runs(options) || !options.generate_audio) {
        return std::nullopt;
    }
    const RefinerAudio audio = refiner_audio(options);
    const bool full_refiner = options.refiner.kind != RefinerKind::distilled;
    const bool one_step = one_step_defaults(options);
    if (audio == RefinerAudio::refined) {
        if (full_refiner || (one_step && active_refine_adapter(options, "sol25"))) {
            return "The refiner's stage refines the audio with the video (--refiner-audio "
                   "refined), where NVIDIA's recipe refines the video alone";
        }
        if (one_step && active_refine_adapter(options, kOneStepAdapter)) {
            return "Stage 2 refines the audio with the video in its one step (--refiner-audio "
                   "refined), where lv-1step, which leaves the audio alone, keeps stage 1's";
        }
    }
    if (!full_refiner && !one_step && audio == RefinerAudio::isolated) {
        return "Stage 2 refines the video without the audio it plays with (--refiner-audio "
               "isolated), where the distilled recipe refines both";
    }
    return std::nullopt;
}

text::Value refiner_noise_record(const text::Value& values) {
    const auto noise = refiner_noise(values);
    if (!noise) {
        return text::Value::make_null();
    }
    text::Value out;
    const text::Value* given_noise = given(values, "refiner_noise"_option);
    out.set("given", given_noise != nullptr ? *given_noise : text::Value::from_string("auto"));
    out.set("preset",
            noise->name.empty() ? text::Value::make_null() : text::Value::from_string(noise->name));
    out.set("level", text::Value::from_real(noise->level));
    return out;
}

void check_refiner(const Model& model, const text::Value& values) {
    const std::string value = refiner_value(values);
    const std::string refiner = "refiner " + value;
    const bool full_refiner = refiner_of(values) != RefinerKind::distilled;
    if (full_refiner) {
        for (const std::string_view option :
             {"refiner_adapter"_option, "refiner_strength"_option,
              "refiner_adapter_step_strengths"_option, "refiner_adapter_sigma_window"_option}) {
            if (given(values, option) != nullptr) {
                throw ConfigError(std::string(option) + " cannot be used with the full " + refiner +
                                  ". Use the stage-2 fields on an explicit adapters record to "
                                  "apply a compatible adapter");
            }
        }
    } else {
        check_stage_adapter_controls(values, 2, stage_adapter_choice(values, 2));
    }
    const KnownAdapter* recipe_adapter = refiner_adapter_of(values);
    const std::int64_t steps = refine_steps(values);
    if ((full_refiner || is_one_step_adapter(recipe_adapter)) && steps != 1) {
        throw ConfigError("refiner_steps " + std::to_string(steps) + " is unavailable because " +
                          refiner +
                          " refines in one step. Set refiner_steps to auto or 1, or select "
                          "distilled or sol25-adapter");
    }
    if (steps == 1 && given_noise(values) != nullptr &&
        given_schedule(values, "stage2_sigmas"_option)) {
        throw ConfigError("refiner_noise and stage2_sigmas both set " + refiner +
                          "'s schedule: give one of them");
    }
    if ((full_refiner || (recipe_adapter != nullptr && !is_one_step_adapter(recipe_adapter))) &&
        resolved_stages(values) == 1) {
        throw ConfigError(refiner +
                          " refines stage 1's draft in stage 2, and stages 1 runs no stage 2: "
                          "leave stages at 2, or the refiner at distilled");
    }
    if (!full_refiner) {
        return;
    }
    if (given(values, "hdr"_option) != nullptr) {
        throw ConfigError(refiner +
                          " is not built for an HDR run: leave hdr out, or the refiner at "
                          "distilled");
    }
    if (const __int128 keyframes =
            value_or_default(model, values, "generated_keyframes"_option).as_integer();
        keyframes > 0) {
        throw ConfigError(refiner +
                          " has no keyframe embedding, so it cannot carry generated_keyframes "
                          "into stage 2: leave generated_keyframes at 0, or the refiner at "
                          "distilled");
    }
    if (const text::Value* records = given(values, "adapters"_option)) {
        for (std::size_t i = 0; i < records->items().size(); ++i) {
            const text::Value& record = records->items()[i];
            const text::Value* second = record.find("stage2_strength");
            if (is_distilled(record) && second != nullptr && second->as_real() != 0.0) {
                throw ConfigError(
                    "adapters[" + std::to_string(i) +
                    "] is the distilled adapter, whose distillation " + refiner +
                    " replaces in stage 2; its stage2_strength " +
                    text::toml_float(second->as_real()) +
                    " would distill the refiner again: leave it unset or 0 (--adapter-distilled "
                    "true --adapter-stage2-strength 0)");
            }
        }
    }
}

bool refiner_runs(const GenerateOptions& options) {
    return options.refiner.kind != RefinerKind::distilled && !options.stop_after_stage1 &&
           !(options.restart && options.restart->stage == "decode");
}

std::vector<std::string> refiner_warnings(const GenerateOptions& options,
                                          const kinomtl::ltx2::ModelFiles& files,
                                          const kinomtl::ltx2::RefinerFiles& refiner) {
    std::vector<std::string> out;
    const std::size_t applied =
        kinomtl::ltx2::adapter_profile_for_stage(options.adapters, 2).size();
    if (applied > 0) {
        std::string warning = std::format(
            "The refiner's stage applies {} adapter{} at {} stage-2 strength{}, and NVIDIA's "
            "recipe runs the refiner without adapters",
            applied, applied == 1 ? "" : "s", applied == 1 ? "its" : "their",
            applied == 1 ? "" : "s");
        if (files.generation != refiner.generation) {
            warning += std::format(
                "; {} made for LTX-{}, the run's generation, not the "
                "refiner's LTX-{}",
                applied == 1 ? "it was" : "they were",
                kinomtl::ltx2::generation_name(files.generation),
                kinomtl::ltx2::generation_name(refiner.generation));
        }
        out.push_back(std::move(warning));
    }
    // The run's own text for a refiner of the other generation, whose recipe encodes the prompt
    // with its own generation's stock text. LTX-2.5 follows LTX-2.3's text poorly.
    if (refiner_text_source(options, files.generation) == RefinerTextSource::run &&
        files.generation != refiner.generation) {
        const bool ltx23 = refiner.generation == kinomtl::ltx2::ModelGeneration::ltx23;
        out.push_back(std::format(
            "The refiner's text is the run's own LTX-{} text conditioning, where its recipe "
            "encodes the prompt with {} (--refiner-text auto){}",
            kinomtl::ltx2::generation_name(files.generation),
            ltx23 ? "Gemma 3 and LTX-2.3's connectors" : "Gemma 4 and LTX-2.5's connectors",
            ltx23 ? "" : "; LTX-2.5 follows LTX-2.3's text poorly"));
    }
    return out;
}

RefinerTextSource refiner_text_source(const GenerateOptions& options,
                                      kinomtl::ltx2::ModelGeneration generation) {
    if (!options.refiner.text_conditioning.empty()) {
        return RefinerTextSource::station;
    }
    return options.refiner.recipe_text && options.refiner.kind != RefinerKind::distilled &&
                   generation != kinomtl::ltx2::refiner_generation(options.refiner.kind)
               ? RefinerTextSource::encoded
               : RefinerTextSource::run;
}

std::string_view refiner_text_source_name(RefinerTextSource source) noexcept {
    switch (source) {
        case RefinerTextSource::station:
            return "station";
        case RefinerTextSource::encoded:
            return "encoded";
        case RefinerTextSource::run:
            break;
    }
    return "run";
}

text::Value refiner_report(const GenerateOptions& options,
                           const kinomtl::ltx2::RefinerFiles& refiner,
                           kinomtl::ltx2::ModelGeneration generation,
                           const kinomtl::ltx2::RefinerTextFiles* text) {
    using text::Value;
    Value out;
    out.set("refiner", Value::from_string(kinomtl::ltx2::refiner_name(options.refiner.kind)));
    out.set("transformer", Value::from_string(refiner.transformer.string()));
    out.set("model_generation",
            Value::from_string(kinomtl::ltx2::generation_name(refiner.generation)));
    out.set("revision",
            refiner.revision.empty() ? Value::make_null() : Value::from_string(refiner.revision));
    Value sigmas = Value::make_array();
    for (const double level : options.stage2_sigmas) {
        sigmas.items().push_back(Value::from_real(level));
    }
    out.set("stage_2_sigmas", std::move(sigmas));
    Value noise = Value::make_null();
    if (const auto& level = options.refiner.noise) {
        noise = Value();
        noise.set("preset",
                  level->name.empty() ? Value::make_null() : Value::from_string(level->name));
        noise.set("level", Value::from_real(level->level));
    }
    out.set("noise", std::move(noise));
    // The run's audio in its stage, isolated in a run without audio.
    out.set("audio", Value::from_string(kinomtl::ltx2::refiner_audio_name(
                         options.generate_audio ? refiner_audio(options)
                                                : kinomtl::ltx2::RefinerAudio::isolated)));
    // Its text: a station, the prompt encoded again with the recipe's files, or the run's own.
    const RefinerTextSource source = refiner_text_source(options, generation);
    out.set("text_source", Value::from_string(refiner_text_source_name(source)));
    out.set("text_conditioning",
            source == RefinerTextSource::station
                ? Value::from_string(options.refiner.text_conditioning.string())
                : Value::make_null());
    out.set("text_encoder",
            text != nullptr ? Value::from_string(text->text_encoder.string()) : Value::make_null());
    out.set("text_connectors", text != nullptr ? Value::from_string(text->text_connectors.string())
                                               : Value::make_null());
    return out;
}

}  // namespace kinomtl::config::ltx2
