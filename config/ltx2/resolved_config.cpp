#include "config/ltx2/resolved_config.hpp"

#include <algorithm>
#include <cstdlib>
#include <set>
#include <utility>

#include "config/admission.hpp"
#include "config/defaults.hpp"
#include "config/generate_config.hpp"
#include "config/layer_rules.hpp"
#include "config/ltx2/image_conditions.hpp"
#include "config/ltx2/reference_video.hpp"
#include "config/model.hpp"
#include "config/serialization.hpp"
#include "config/user_paths.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/frame_rate.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/ltx2/options.hpp"
#include "kinomtl/sampling.hpp"
#include "kinomtl/text/write.hpp"

namespace kinomtl::config::ltx2 {

namespace {

// The options written only when given: the tiling's, whose mode and sizes the effective rules keep
// only as given, the HDR reference's, the frozen video's and the frozen audio's; the refiner's
// noise level, which a configuration read back beside a stage2_sigmas would otherwise give with
// it, a pair that is refused; the draft's and the refiner's adapter options, which a draft or a
// refiner that names no adapter refuses; AdaIN's sub-options, which a run without a stage 2,
// a factor (the target, and the offset's measured, which only a stage-2 restart takes), no region
// levels (the window and the saturation restore) or adain other than anchored (anchored's own)
// refuses; and temporal coherence's, which text to audio refuses, and whose windows, frames and
// conditions a strength of 0 refuses.
constexpr std::string_view kGivenOnly[] = {"vae_tiling"_option,
                                           "vae_temporal_tile_frames"_option,
                                           "vae_temporal_overlap_frames"_option,
                                           "hdr_reference"_option,
                                           "hdr_reference_strength"_option,
                                           "hdr_reference_fit"_option,
                                           "frozen_video"_option,
                                           "frozen_video_fit"_option,
                                           "frozen_audio"_option,
                                           "refiner_noise"_option,
                                           "draft_adapter"_option,
                                           "draft_noise"_option,
                                           "draft_strength"_option,
                                           "refiner_adapter"_option,
                                           "refiner_strength"_option,
                                           "adain_target"_option,
                                           "adain_offset"_option,
                                           "adain_spread"_option,
                                           "adain_guard"_option,
                                           "adain_region"_option,
                                           "adain_region_window"_option,
                                           "adain_region_saturation"_option,
                                           "adain_detail"_option,
                                           "adain_background"_option,
                                           "adain_fallback"_option,
                                           "draft_coherence"_option,
                                           "refiner_coherence"_option,
                                           "draft_coherence_sigma_window"_option,
                                           "refiner_coherence_sigma_window"_option,
                                           "coherence_frames"_option,
                                           "coherence_conditions"_option};

// The restart's options, which the run's restart selection writes after the rest.
constexpr std::string_view kRestartOptions[] = {"restart"_option, "restart_from"_option,
                                                "latent_stage"_option, "restart_latents"_option,
                                                "stage2_start"_option};

std::string_view rank26_name(const GenerateOptions& o) {
    return kinomtl::ltx2::Rank26Products{o.rank26_feed_forward, o.rank26_projections}.name();
}

std::string_view sampler_text(StageSampler sampler) {
    switch (sampler) {
        case StageSampler::deterministic:
            return "deterministic";
        case StageSampler::ancestral:
            return "ancestral";
        case StageSampler::automatic:
            break;
    }
    return "auto";
}

}  // namespace

std::string effective_config(const GenerateConfiguration& configuration,
                             const GenerateOptions& options, const std::filesystem::path& video,
                             kinomtl::ltx2::ModelGeneration generation) {
    text::Value values = effective_record(configuration, options, video, generation);
    if (options.output.empty()) {
        // A generated name keeps its inputs. A seed run may have expanded an explicit prefix.
        values.erase("output"_option);
        if (!options.output_prefix.empty()) {
            values.set("output_prefix"_option, text::Value::from_string(options.output_prefix));
        }
    }
    for (const auto& [name, value] : configuration.intent.members()) {
        if (value.is(VKind::null) && values.find(name) == nullptr) {
            values.set(name, value);
        }
    }
    return text::dump_config(encode_config_values(configuration, std::move(values)),
                             {std::string("prompt"_option)},
                             {std::string("seed"_option), std::string("seeds"_option)});
}

text::Value effective_record(const GenerateConfiguration& configuration,
                             const GenerateOptions& options, const std::filesystem::path& video,
                             kinomtl::ltx2::ModelGeneration generation) {
    const text::Value& values = configuration.effective;
    const GenerateOptions& o = options;
    // Each option's record value: the run's own for what KinoMTL resolves, else the value given,
    // else its default; nothing when there is none.
    const auto record = [&](std::string_view path) -> text::Value {
        const GenerateField& field = *configuration.model->find_field(path);
        if (path == "prompt"_option) {
            return text::Value::from_string(o.prompt.text.value_or(""));
        }
        if (path == "frames"_option) {
            return text::Value::from_integer(o.frames);
        }
        if (path == "duration"_option || path == "seeds"_option) {
            return text::Value::make_null();
        }
        // An automatic duration's bounds, which a run of given frames ignores.
        if ((path == "auto_duration_min"_option || path == "auto_duration_max"_option) &&
            !o.auto_duration) {
            return text::Value::make_null();
        }
        // The rate exactly: a whole one as its number, any other as its fraction, N/D, since a
        // float's long decimal, such as 29.97002997002997 for 30000/1001, reads back as another.
        if (path == "fps"_option) {
            if (o.fps.denominator == 1) {
                return text::Value::from_real(static_cast<double>(o.fps.numerator));
            }
            return text::Value::from_string(std::to_string(o.fps.numerator) + "/" +
                                            std::to_string(o.fps.denominator));
        }
        if (path == "seed"_option) {
            return text::Value::from_integer(static_cast<__int128>(o.seed));
        }
        if (path == "noise_stream"_option) {
            return text::Value::from_string(o.noise_backend == NoiseBackend::mlx ? "mlx"
                                                                                 : "torch-mps");
        }
        if (path == "stage1_sampler"_option) {
            return text::Value::from_string(sampler_text(o.stage1_sampler));
        }
        if (path == "stage2_sampler"_option) {
            return text::Value::from_string(sampler_text(o.stage2_sampler));
        }
        if (path == "generate_audio"_option) {
            return text::Value::from_bool(o.generate_audio);
        }
        if (path == "generate_video"_option) {
            return text::Value::from_bool(o.generate_video);
        }
        // Whether the run chunked, which a layout chunks without chunked = true.
        if (path == "chunked"_option) {
            return text::Value::from_bool(o.chunks.has_value());
        }
        if (path == "first_frame_marker"_option) {
            return text::Value::from_string(o.mark_first_frame ? "always" : "with-slots");
        }
        if (path == "output"_option) {
            return text::Value::from_string(video.string());
        }
        if (path == "output_dir"_option) {
            return text::Value::from_string(output_directory(o).string());
        }
        if (path == "encode_quality"_option) {
            return text::Value::from_real(o.encode_quality);
        }
        if (path == "hf_home"_option) {
            return text::Value::from_string(o.model.hf_home.string());
        }
        if (path == "model_generation"_option) {
            return text::Value::from_string(generation_name(generation));
        }
        if (path == "rank26"_option) {
            return text::Value::from_string(rank26_name(o));
        }
        if (path == "dry_run"_option) {
            return text::Value::from_bool(o.dry_run);
        }
        if (path == "reference_video"_option) {
            return o.reference_video ? text::Value::from_string(o.reference_video->path.string())
                                     : text::Value::make_null();
        }
        // The stages the run resolved against its generation.
        if (path == "stages"_option && o.stages) {
            return text::Value::from_integer(*o.stages);
        }
        if (const text::Value* v = given(values, path)) {
            return typed(field, *v);
        }
        return default_of(field);
    };
    // The images: each record's members as given, its path expanded and its frame as text.
    const auto images = [&]() {
        text::Value items = text::Value::make_array();
        if (const text::Value* given_images = given(values, "images"_option)) {
            for (const text::Value& item : given_images->items()) {
                text::Value written;
                for (const char* member : {"path", "frame_index", "strength", "stage1_strength",
                                           "stage2_strength", "each_chunk", "attention_bias"}) {
                    if (const text::Value* m = item.find(member)) {
                        if (std::string_view(member) == "frame_index") {
                            written.set(member, text::Value::from_string(
                                                    frame_index_text(Admission{}, *m, "")));
                        } else if (std::string_view(member) == "path") {
                            written.set(member, text::Value::from_string(
                                                    expand_user(m->as_string()).string()));
                        } else if (std::string_view(member) == "each_chunk" ||
                                   std::string_view(member) == "attention_bias") {
                            written.set(member, *m);
                        } else {
                            written.set(member, text::Value::from_real(m->as_real()));
                        }
                    }
                }
                items.items().push_back(std::move(written));
            }
        }
        return items;
    };
    text::Value root;
    for (const GenerateField& field : configuration.model->fields()) {
        const std::string_view path = field.path;
        if (field.source_only) {
            continue;  // read into the option it stands for
        }
        if (path == "model"_option) {
            root.set(path, text::Value::from_string(configuration.model->name()));
            continue;
        }
        if (std::find(std::begin(kRestartOptions), std::end(kRestartOptions), path) !=
            std::end(kRestartOptions)) {
            continue;
        }
        if (path == "images"_option) {
            root.set(path, images());
            continue;
        }
        // A selected guide records its defaults too. A run without a clip has no modifiers.
        if (!o.reference_video && std::ranges::contains(kReferenceVideoModifiers, path)) {
            continue;
        }
        if (std::find(std::begin(kGivenOnly), std::end(kGivenOnly), path) != std::end(kGivenOnly)) {
            if (const text::Value* v = given(values, path)) {
                root.set(path, typed(field, *v));
            }
            continue;
        }
        text::Value v = record(path);
        if (!v.is(VKind::null)) {
            root.set(path, std::move(v));
        }
    }
    // A restart's selection as its manifest holds it: the run log, absolute, the stage, and the
    // latent stage and latents the request named.
    if (const std::optional<RestartPlan>& restart = o.restart) {
        set_at(root, "restart"_option, text::Value::from_string(restart->source_run.string()));
        set_at(root, "restart_from"_option, text::Value::from_string(restart->stage));
        if (restart->latent_stage_given) {
            set_at(root, "latent_stage"_option, text::Value::from_string(restart->latent_stage));
        }
        if (!restart->stage2_start.empty() ||
            (restart->stage == "stage-2" && given(values, "stage2_start"_option))) {
            set_at(root, "stage2_start"_option,
                   text::Value::from_string(
                       restart->stage2_start.empty() ? "auto" : restart->stage2_start.string()));
        }
        if (restart->latents_given) {
            set_at(root, "restart_latents"_option,
                   text::Value::from_string(restart->latents.string()));
        }
    }
    return root;
}

text::Value run_configuration(const GenerateConfiguration& configuration,
                              const text::Value& resolved, const GenerateOptions& options) {
    text::Value values = configuration.intent;
    values.set("seed"_option, *resolved.find("seed"_option));
    values.set("seeds"_option, text::Value::make_null());
    // A duration has already selected its frame count. An automatic duration is resolved later;
    // the finished run's video shape supplies that count when restarting.
    if (const text::Value* frames = resolved.find("frames"_option);
        frames != nullptr && frames->as_integer() > 0) {
        values.set("frames"_option, *frames);
        values.set("duration"_option, text::Value::make_null());
    }
    apply_rules(*configuration.model, Admission{}, values, nullptr, false);
    for (const std::string_view option : kResolvedRestartOptions) {
        values.set(option, *resolved.find(option));
    }
    // A restart opens the same guide even when invoked from another directory. Keep its
    // resolved modifiers alongside the absolute path.
    if (const text::Value* path = resolved.find("reference_video"_option)) {
        values.set("reference_video"_option, *path);
        for (const std::string_view modifier : kReferenceVideoModifiers) {
            values.set(modifier, *resolved.find(modifier));
        }
    }
    // A layout alone can select chunking. Save both the mode and its resolved exposure so an
    // interrupted run can replay them before it has a completed report.
    if (options.chunks) {
        values.set("chunked"_option, text::Value::from_bool(true));
        values.set("chunk_exposure"_option,
                   text::Value::from_string(
                       std::string(kinomtl::ltx2::chunk_exposure_name(options.chunks->exposure))));
    }
    return values;
}

}  // namespace kinomtl::config::ltx2
