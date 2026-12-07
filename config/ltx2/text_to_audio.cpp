#include "config/ltx2/text_to_audio.hpp"

#include <filesystem>
#include <string>
#include <string_view>
#include <utility>

#include "config/generate_config.hpp"
#include "config/ltx2/adain.hpp"
#include "config/ltx2/binding.hpp"
#include "config/ltx2/coherence.hpp"
#include "config/ltx2/draft.hpp"
#include "config/ltx2/refiner.hpp"
#include "config/ltx2/sparse_attention.hpp"
#include "config/restart_selection.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/ltx2/refiner.hpp"
#include "kinomtl/text/unicode.hpp"

namespace kinomtl::config::ltx2 {

void check_text_to_audio(const Model& model, const text::Value& values) {
    const bool audio_only = text_to_audio(values);
    // An exact output names the file the run writes: its MP4, or a text-to-audio run's M4A.
    if (const text::Value* output = given(values, "output"_option);
        output != nullptr && output->is(VKind::string)) {
        const std::string extension =
            text::ascii_lower(std::filesystem::path(output->as_string()).extension().string());
        if (audio_only && extension != ".m4a") {
            throw ConfigError(
                "output names a text-to-audio run's M4A (generate_video = false): end it in .m4a, "
                "not " +
                extension);
        }
        if (!audio_only && extension != ".mp4") {
            throw ConfigError(
                "output names the MP4 of a run with video: end it in .mp4; an .m4a is a "
                "text-to-audio run's (generate_video = false)");
        }
    }
    if (!audio_only) {
        return;
    }
    // `option` does `what`, which a text-to-audio run has none of.
    const auto refuse = [](std::string_view option, std::string_view what,
                           std::string_view lacking) {
        throw ConfigError(std::string(option) + " " + std::string(what) +
                          ", and a text-to-audio run (generate_video = false) " +
                          std::string(lacking) + ": leave " + std::string(option) +
                          " out, or generate the video");
    };
    const auto flag = [&](std::string_view path) {
        const text::Value v = value_or_default(model, values, path);
        return v.is(VKind::boolean) && v.as_bool();
    };
    if (const text::Value* audio = given(values, "generate_audio"_option);
        audio != nullptr && audio->is(VKind::boolean) && !audio->as_bool()) {
        throw ConfigError(
            "generate_audio = false leaves nothing to generate in a text-to-audio run "
            "(generate_video = false), which generates the audio alone");
    }
    // Each refused only when it asks for something: at its default it does nothing, and a run's
    // records write the defaults out.
    const auto text_of = [&](std::string_view path) {
        const text::Value v = value_or_default(model, values, path);
        return v.is(VKind::string) ? v.as_string() : std::string();
    };
    if (const text::Value* images = given(values, "images"_option);
        images != nullptr && !images->items().empty()) {
        refuse("images"_option, "condition video frames", "has none");
    }
    if (given(values, "reference_image"_option) != nullptr) {
        refuse("reference_image"_option, "guides the generated video", "has none");
    }
    if (text_of("first_frame_mode"_option) == "guide") {
        refuse("first_frame_mode"_option, "guide guides the video's first frame to an image",
               "has none");
    }
    if (text_of("first_frame_marker"_option) == "always") {
        refuse("first_frame_marker"_option, "always marks the video's first frame", "has none");
    }
    if (value_or_default(model, values, "generated_keyframes"_option).as_integer() > 0) {
        refuse("generated_keyframes"_option, "adds generated video frames", "has none");
    }
    if (given(values, "hdr"_option) != nullptr) {
        refuse("hdr"_option, "makes the video HDR", "has no video");
    }
    if (given(values, "hdr_reference"_option) != nullptr) {
        refuse("hdr_reference"_option, "converts a video to HDR", "has no video");
    }
    if (given(values, "reference_video"_option) != nullptr) {
        refuse("reference_video"_option, "guides the generated video", "has no video");
    }
    for (const std::string_view frames : {"save_vae_frames"_option, "save_frames"_option}) {
        if (flag(frames)) {
            refuse(frames, "writes the decoded video's frames", "decodes no video");
        }
    }
    if (const std::string refiner = refiner_value(values); refiner != "distilled") {
        refuse("refiner"_option,
               refiner + (refiner_of(values) != kinomtl::ltx2::RefinerKind::distilled
                              ? " runs stage 2 in place of the run's transformer"
                              : " adds its adapter to stage 2"),
               "is one audio stage");
    }
    if (const text::Value* steps = given(values, "refiner_steps"_option);
        steps != nullptr && steps->is(VKind::integer) && steps->as_integer() == 1) {
        refuse("refiner_steps"_option, "1 refines stage 2 in one step", "has no stage 2");
    }
    if (const KnownAdapter* adapter = draft_adapter_of(values); adapter != nullptr) {
        refuse("draft"_option, adapter->draft + " adds a video adapter to the draft",
               "has no video");
    }
    for (const std::string_view option :
         {"draft_adapter"_option, "draft_strength"_option, "draft_noise"_option,
          "draft_adapter_step_strengths"_option, "draft_adapter_sigma_window"_option}) {
        if (given(values, option) != nullptr) {
            refuse(option, "sets the video draft's adapter", "has no video");
        }
    }
    for (const std::string_view option :
         {"refiner_adapter"_option, "refiner_strength"_option,
          "refiner_adapter_step_strengths"_option, "refiner_adapter_sigma_window"_option}) {
        if (given(values, option) != nullptr) {
            refuse(option, "sets the refine's adapter", "has no stage 2");
        }
    }
    if (const text::Value* sigmas = given(values, "stage2_sigmas"_option);
        sigmas != nullptr && sigmas->is(VKind::array) && !sigmas->items().empty()) {
        refuse("stage2_sigmas"_option, "sets stage 2's schedule", "has no stage 2");
    }
    if (text_of("stage2_sampler"_option) != "auto") {
        refuse("stage2_sampler"_option, "sets stage 2's sampler", "has no stage 2");
    }
    if (text_of("refiner_audio"_option) != "auto") {
        refuse("refiner_audio"_option, "sets stage 2's audio", "has no stage 2");
    }
    // Given at all, even 0: a text-to-audio run has no upscaled latent to restyle.
    if (const std::string_view option = given_adain_option(values); !option.empty()) {
        refuse(option,
               option == "adain"_option ? "restyles stage 2's upscaled latent"
                                        : "shapes stage 2's AdaIN, which restyles its upscaled "
                                          "latent",
               "has no stage 2");
    }
    // Temporal coherence steadies the video: a strength above 0, or any of the options that shape
    // it.
    if (const std::string_view option = asking_coherence_option(values); !option.empty()) {
        refuse(option, "steadies the video's frames over time", "has no video");
    }
    if (const text::Value* stages = given(values, "stages"_option);
        stages != nullptr && stages->is(VKind::integer) && stages->as_integer() != 1) {
        refuse("stages"_option, "2 runs a stage 2", "is one audio stage");
    }
    if (text_of("stop_after"_option) == "stage-1") {
        refuse("stop_after"_option, "stage-1 makes a draft of a run with video",
               "is its one audio stage, decoded");
    }
    const auto sparse = stage_sparse_attention(model, values);
    if (sparse[0].active()) {
        refuse("stage1_sparse_attention"_option, "makes the video's self-attention sparse",
               "has no video");
    }
    if (sparse[1].active()) {
        refuse("stage2_sparse_attention"_option, "makes stage 2's video attention sparse",
               "has no stage 2");
    }
}

}  // namespace kinomtl::config::ltx2
