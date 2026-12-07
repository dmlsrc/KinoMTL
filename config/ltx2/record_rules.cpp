#include "config/ltx2/record_rules.hpp"

#include <utility>

#include "config/generate_config.hpp"
#include "config/ltx2/adain.hpp"
#include "config/ltx2/binding.hpp"
#include "config/ltx2/coherence.hpp"
#include "config/ltx2/draft.hpp"
#include "config/ltx2/duration.hpp"
#include "config/ltx2/image_conditions.hpp"
#include "config/ltx2/reference_video.hpp"
#include "config/ltx2/refiner.hpp"
#include "config/ltx2/sparse_attention.hpp"
#include "config/ltx2/text_to_audio.hpp"
#include "config/restart_selection.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "kinomtl/text/unicode.hpp"
#include "kinomtl/text/write.hpp"

namespace kinomtl::config::ltx2 {

// The record rules applied once the layers are merged, each with its record's location.
void check_records(const Model& model, const text::Value& values) {
    // Text to audio's refusals first, which name what it lacks before another rule would.
    check_text_to_audio(model, values);
    check_reference_video(values);
    const auto text_of = [&](std::string_view path) {
        const text::Value v = value_or_default(model, values, path);
        return v.is(VKind::string) ? v.as_string() : std::string();
    };
    const auto flag = [&](std::string_view path) {
        const text::Value v = value_or_default(model, values, path);
        return v.is(VKind::boolean) && v.as_bool();
    };

    // vae_tiling, on the tiling the effective rules leave.
    {
        const std::string mode = text_of("vae_tiling"_option);
        const text::Value* temporal_given = given(values, "vae_temporal_tile_frames"_option);
        std::optional<__int128> temporal;
        if (temporal_given != nullptr) {
            temporal = temporal_given->as_integer();
        } else if (mode == "custom") {
            temporal = 256;
        }
        const __int128 temporal_overlap =
            value_or_default(model, values, "vae_temporal_overlap_frames"_option).as_integer();
        if (temporal && *temporal != 0 && temporal_overlap >= *temporal) {
            throw ConfigError("vae_temporal_overlap_frames must be smaller than the temporal tile");
        }
        if (mode == "custom" && temporal == 0) {
            throw ConfigError("custom VAE tiling needs a temporal tile size");
        }
    }
    // vae_sharpen: the diffusion decoder's alone, which sharpens its final stage's context.
    if (const double sharpen = value_or_default(model, values, "vae_sharpen"_option).as_real();
        sharpen != 0.0 && text_of("video_vae"_option) != "diffusion") {
        throw ConfigError("vae_sharpen, " + text::toml_float(sharpen) +
                          ", sharpens the diffusion decoder's context, and the conv decoder "
                          "decodes this run: decode with --video-vae diffusion, or leave "
                          "vae_sharpen at 0");
    }
    // The HDR reference's strength and fit need the reference, and the frozen video's fit the
    // video.
    for (const auto& [member, owner] :
         {std::pair<std::string_view, std::string_view>{"hdr_reference_strength"_option,
                                                        "hdr_reference"_option},
          std::pair<std::string_view, std::string_view>{"hdr_reference_fit"_option,
                                                        "hdr_reference"_option},
          std::pair<std::string_view, std::string_view>{"frozen_video_fit"_option,
                                                        "frozen_video"_option}}) {
        if (given(values, member) != nullptr && given(values, owner) == nullptr) {
            throw ConfigError(std::string(member) + " needs " + std::string(owner));
        }
    }
    if (const text::Value* bias = given(values, "reference_attention_bias"_option);
        bias != nullptr && !bias->items().empty() &&
        given(values, "reference_image"_option) == nullptr) {
        throw ConfigError("reference_attention_bias needs reference_image");
    }
    // stages 1: stage 1 alone at the output size, which a draft would stop at half size. An
    // LTX-2.5 conversion's default stage waits for the model files when the generation is theirs,
    // and the runner checks it then.
    const auto stages = resolved_stages(values);
    if (stages == 2) {
        check_two_stage_size(
            static_cast<std::int64_t>(value_or_default(model, values, "width"_option).as_integer()),
            static_cast<std::int64_t>(
                value_or_default(model, values, "height"_option).as_integer()));
    }
    if (stages == 1 && text_of("stop_after"_option) == "stage-1") {
        throw ConfigError(
            "stages 1 runs stage 1 alone at the output size, and stop_after stage-1 makes a draft "
            "of it at half size: a run is one or the other");
    }
    // prompt_unconditional: no prompt beside it.
    if (flag("prompt_unconditional"_option) && !text_of("prompt"_option).empty()) {
        throw ConfigError(
            "prompt_unconditional cannot be combined with prompt or "
            "prompt_file");
    }
    // AdaIN: the upscaled latent's restyle, which one stage, with no upscale, has none of; then
    // its options' own refusals.
    if (const std::string_view option = given_adain_option(values);
        !option.empty() && stages == 1) {
        throw adain_refusal(option, "stages 1 runs no upscale", "stages at 2");
    }
    check_adain(values);
    // Temporal coherence's refusals.
    check_coherence(values);
    // The draft's refusals, then the refiner's.
    check_draft(values);
    check_refiner(model, values);
    // Sparse attention steps, against each stage's schedule.
    (void)stage_sparse_attention(model, values);
    const std::optional<std::int64_t> frames = resolved_frames(values);
    // Only one clip-time condition can target an output frame.
    if (const text::Value* images = given(values, "images"_option)) {
        const std::vector<ImageCondition> conditions = images_of(*images);
        try {
            if (frames) {
                resolve_frame_positions(conditions, *frames);
            } else {
                // Without a count, the duplicates that need none: frame 0 twice, or a name twice.
                std::vector<std::pair<std::string, std::string>> seen;  // frame, as written
                for (const ImageCondition& image : conditions) {
                    const std::string frame = frame_position_key(image.frame_index);
                    if (image.each_chunk || frame.starts_with('-')) {
                        continue;
                    }
                    for (const auto& [earlier_frame, earlier] : seen) {
                        if (earlier_frame == frame) {
                            refuse_repeated_frame(frame, earlier, image.frame_index);
                        }
                    }
                    seen.emplace_back(frame, image.frame_index);
                }
            }
        } catch (const ConfigError&) {
            throw;
        } catch (const Error& error) {
            throw ConfigError(error.what());
        }
    }
    // generated_keyframes: no more slots than the frames provide.
    const __int128 keyframes =
        value_or_default(model, values, "generated_keyframes"_option).as_integer();
    if (frames && keyframes > 0) {
        try {
            kinomtl::ltx2::generated_keyframe_frames(*frames, static_cast<std::int64_t>(keyframes));
        } catch (const Error& error) {
            std::string_view message = error.what();
            message.remove_prefix(message.starts_with("LTX conditioning: ") ? 18 : 0);
            throw ConfigError(std::string(message));
        }
    }
    // auto_duration_min and auto_duration_max: the shortest no longer than the longest.
    const double shortest = value_or_default(model, values, "auto_duration_min"_option).as_real();
    const double longest = value_or_default(model, values, "auto_duration_max"_option).as_real();
    if (longest < shortest) {
        throw ConfigError("auto_duration_max, " + text::toml_float(longest) +
                          ", is shorter than auto_duration_min, " + text::toml_float(shortest));
    }
    // hdr: EXR images and an HDR reference need an explicit HDR mode.
    const bool hdr = given(values, "hdr"_option) != nullptr;
    if (const text::Value* images = given(values, "images"_option); images != nullptr && !hdr) {
        for (const text::Value& item : images->items()) {
            const std::string extension = text::ascii_lower(
                std::filesystem::path(item.find("path")->as_string()).extension().string());
            if (extension == ".exr") {
                throw ConfigError(
                    "EXR conditioning requires an explicit --hdr signal "
                    "interpretation");
            }
        }
    }
    if (given(values, "hdr_reference"_option) != nullptr && !hdr) {
        throw ConfigError("hdr_reference requires an explicit HDR output mode");
    }
    // An HDR run starts from EXR images, never from a prompt alone, and every image is one. A
    // restart takes its images from the saved run.
    if (hdr && given(values, "restart"_option) == nullptr &&
        given(values, "hdr_reference"_option) == nullptr) {
        const text::Value* images = given(values, "images"_option);
        if (images == nullptr || images->items().empty()) {
            throw ConfigError(
                "LTX-2.5 native HDR is image-to-video from an EXR on frame 0, which sets the "
                "ACEScct working signal; a run from a prompt alone stays SDR");
        }
        for (const text::Value& item : images->items()) {
            const std::string path = item.find("path")->as_string();
            if (text::ascii_lower(std::filesystem::path(path).extension().string()) != ".exr") {
                throw ConfigError("an HDR run's images are EXRs, whose samples --hdr describes; " +
                                  path + " is not one");
            }
        }
    }
    // An HDR run's frames are EXRs, and HEIC stills on request; PNGs would show its codes as SDR.
    if (hdr && flag("save_vae_frames"_option)) {
        throw ConfigError(
            "save_vae_frames writes SDR PNGs; an HDR run writes its frames as EXRs, STEM_exr/");
    }
    if (flag("save_hdr_heic_frames"_option) && !hdr) {
        throw ConfigError("save_hdr_heic_frames writes an HDR run's frames; it needs --hdr");
    }
    // A signpost log requires signposts.
    if (given(values, "profile_signpost_log"_option) != nullptr &&
        !flag("profile_signposts"_option)) {
        throw ConfigError("profile_signpost_log requires profile_signposts = true");
    }
    // A layer tape copies the video feed-forward's hidden rows, which its dense products alone
    // hold for every token.
    if (const std::string rank26 = text_of("rank26"_option);
        given(values, "layer_tap"_option) != nullptr && rank26 != "off" &&
        rank26 != "projections") {
        throw ConfigError(
            "layer_tap copies the video feed-forward's hidden rows, which its rank-26 products "
            "never hold, and rank26 is \"" +
            rank26 +
            "\": give rank26 = \"projections\" or \"off\" (--rank26 projections), or leave "
            "layer_tap out");
    }
    // A layer tape is one run's, in a directory that holds no other: several seeds, a run each,
    // would share it.
    if (const text::Value* seeds = given(values, "seeds"_option);
        given(values, "layer_tap"_option) != nullptr && seeds != nullptr &&
        seeds->items().size() > 1) {
        throw ConfigError(
            "layer_tap writes one run's tape into a directory that must hold none, and seeds "
            "lists " +
            std::to_string(seeds->items().size()) +
            " seeds, a run each: tape each seed in a run of its own, or leave layer_tap out");
    }
}

}  // namespace kinomtl::config::ltx2
