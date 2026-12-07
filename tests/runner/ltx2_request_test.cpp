// The request a run's options make (runner/ltx2/request.hpp). Its text encoder: a run that encodes
// its prompt takes the model files', and so does a run from a text station with chunk prompts,
// whose engine encodes with it each chunk prompt the station holds no encoding of; a station run
// without chunk prompts and a decode restart, which encode nothing, take none (check_text_encoder).
// With its media conditioning saved, a run with images writes each stage's sidecar where that
// stage encodes the images: a run from noise both; a video restart, which runs stage 1 from noise
// and encodes its images there again, both; a stage-2 restart stage 2's alone; and a draft, which
// runs no stage 2, stage 1's alone (check_media_sidecars).
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "cli/generate_arguments.hpp"
#include "config/generate_config.hpp"
#include "config/ltx2/binding.hpp"
#include "config/ltx2/image_conditions.hpp"
#include "config/ltx2/options.hpp"
#include "config/output_paths.hpp"
#include "kinomtl/ltx2/generate.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "runner/ltx2/request.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using Sidecars = std::pair<std::filesystem::path, std::filesystem::path>;

void check_text_encoder() {
    ltx2::ModelFiles files;
    files.transformer = files.connectors = "/models/transformer.safetensors";
    files.text_encoder = "/models/gemma.safetensors";
    // The text encoder of the request a run of `arguments` makes, admitted as `admitted` says.
    const auto encoder = [&](const std::vector<std::string_view>& arguments,
                             const runner::ltx2::Admitted& admitted) {
        const config::GenerateConfiguration configuration = cli::compose_generate(arguments);
        config::ltx2::GenerateOptions options = config::ltx2::bind_options(configuration);
        config::ltx2::resolve_stages(options, files.generation);
        if (admitted.decode_restart) {
            options.restart = config::ltx2::RestartPlan{.stage = "decode"};
        }
        return runner::ltx2::request_for(options, files, admitted, nullptr).text_encoder;
    };
    const std::vector<std::string_view> station = {"--text-conditioning", "run_text.safetensors"};
    std::vector<std::string_view> chunked = station;
    chunked.insert(chunked.end(), {"--chunked", "--chunk-prompts", "The fox runs into the snow."});
    KINOMTL_EXPECT(encoder({"--prompt", "A fox."}, {.prompt = "A fox."}) == files.text_encoder,
                   "a run that encodes its prompt takes the text encoder");
    KINOMTL_EXPECT(encoder(chunked, {}) == files.text_encoder,
                   "a run from a text station with chunk prompts takes the text encoder, for a "
                   "chunk prompt the station holds no encoding of");
    KINOMTL_EXPECT(encoder(station, {}).empty(),
                   "a run from a text station without chunk prompts encodes nothing");
    KINOMTL_EXPECT(encoder(chunked, {.decode_restart = true}).empty(),
                   "a decode restart encodes nothing, chunk prompts or not");
}

// Stage 1's and stage 2's media-conditioning sidecars a run with images selects when it saves
// them: at a restart of `restart`'s stage, else from noise; a draft when `draft`.
Sidecars media_sidecars(const config::OutputBundle& bundle,
                        const std::optional<std::string>& restart, bool draft = false) {
    config::ltx2::GenerateOptions options;
    options.stop_after_stage1 = draft;
    runner::ltx2::Admitted admitted{.media_sidecars = true};
    if (restart) {
        options.restart = config::ltx2::RestartPlan{.stage = *restart};
        admitted.stage2_restart = *restart == "stage-2";
        admitted.video_restart = *restart == "video";
    }
    ltx2::GenerateRequest request;
    request.images.push_back({.path = "frame.png"});
    request.stop_after_stage1 = draft;
    runner::ltx2::select_sidecars(request, options, bundle, admitted);
    return {request.stage1_conditioning, request.stage2_conditioning};
}

void check_media_sidecars() {
    const config::OutputBundle bundle = config::output_bundle("renders/clip.mp4");
    const Sidecars both{bundle.stage1_conditioning, bundle.stage2_conditioning};
    const Sidecars stage2{{}, bundle.stage2_conditioning};
    const Sidecars stage1{bundle.stage1_conditioning, {}};
    KINOMTL_EXPECT(media_sidecars(bundle, std::nullopt) == both,
                   "a run from noise writes both stages' media conditioning");
    KINOMTL_EXPECT(media_sidecars(bundle, "video") == both,
                   "a video restart encodes stage 1's images again and writes their sidecar, and "
                   "stage 2's");
    KINOMTL_EXPECT(media_sidecars(bundle, "stage-2") == stage2,
                   "a stage-2 restart encodes stage 2's images alone and writes their sidecar");
    KINOMTL_EXPECT(media_sidecars(bundle, std::nullopt, true) == stage1,
                   "a draft writes stage 1's sidecar alone");
}

void check_image_records() {
    const std::vector<std::string_view> arguments{"--frames",
                                                  "17",
                                                  "--image",
                                                  "lead.png@-9223372036854775808:0.5:0.25",
                                                  "--image-attention-bias",
                                                  "-1.5,0.5",
                                                  "--image",
                                                  "repeat.png@last:0.75",
                                                  "--image-each-chunk",
                                                  "--image-attention-bias",
                                                  "0,2",
                                                  "--image",
                                                  "tail.png@last",
                                                  "--no-image-each-chunk",
                                                  "--reference-image",
                                                  "legacy.png",
                                                  "--reference-image-strength",
                                                  "0.6",
                                                  "--reference-attention-bias",
                                                  "3,0",
                                                  "--save-media-conditioning"};
    config::ltx2::GenerateOptions options =
        config::ltx2::bind_options(cli::compose_generate(arguments));
    const ltx2::ModelFiles files;
    config::ltx2::resolve_stages(options, files.generation);
    const runner::ltx2::Admitted admitted{
        .image_frames = config::ltx2::resolve_frame_positions(options.images, options.frames),
        .media_sidecars = config::ltx2::media_conditioning_selected(options)};
    ltx2::GenerateRequest request = runner::ltx2::request_for(options, files, admitted, nullptr);
    const config::OutputBundle bundle = config::output_bundle("renders/clip.mp4");
    runner::ltx2::select_sidecars(request, options, bundle, admitted);
    if (!KINOMTL_EXPECT(request.images.size() == 4 && request.anchor_first_frame &&
                            request.stage1_conditioning == bundle.stage1_conditioning &&
                            request.stage2_conditioning == bundle.stage2_conditioning,
                        "the generation request and both sidecar outputs take one image list")) {
        return;
    }
    const auto& lead = request.images.at(0);
    const auto& repeat = request.images.at(1);
    const auto& tail = request.images.at(2);
    const auto& legacy = request.images.at(3);
    KINOMTL_EXPECT(lead.path.filename() == "lead.png" &&
                       lead.frame == std::numeric_limits<std::int64_t>::min() && !lead.each_chunk &&
                       lead.stage1_strength == 0.5 && lead.stage2_strength == 0.25 &&
                       lead.attention_bias == std::vector<double>({-1.5, 0.5}),
                   "a signed clip-time position and its own boost reach generation intact");
    KINOMTL_EXPECT(repeat.path.filename() == "repeat.png" && repeat.each_chunk && repeat.last &&
                       repeat.attention_bias == std::vector<double>({0.0, 2.0}) &&
                       tail.path.filename() == "tail.png" && !tail.each_chunk && !tail.last &&
                       tail.frame == 16,
                   "each-chunk last stays local while clip-time last resolves against the clip");
    KINOMTL_EXPECT(legacy.path.filename() == "legacy.png" && legacy.each_chunk && !legacy.last &&
                       legacy.frame == 0 && legacy.stage1_strength == 0.6 &&
                       legacy.stage2_strength == 0.6 &&
                       legacy.attention_bias == std::vector<double>({3.0, 0.0}),
                   "the shorthand becomes the latest each-chunk guide at local frame zero");
}

void check_reference_video() {
    const config::OutputBundle bundle = config::output_bundle("renders/clip.mp4");
    const ltx2::ModelFiles files{.video_vae = "/models/diffusion_vae.safetensors"};
    const auto make_request = [&](std::vector<std::string_view> arguments,
                                  const std::optional<std::string>& restart = {}) {
        arguments.insert(arguments.begin(),
                         {"--reference-video", "some guide.mp4", "--reference-video-fit", "pad",
                          "--video-vae", "diffusion", "--save-all-sidecars"});
        config::ltx2::GenerateOptions options =
            config::ltx2::bind_options(cli::compose_generate(arguments));
        runner::ltx2::Admitted admitted;
        if (restart) {
            options.restart = config::ltx2::RestartPlan{.stage = *restart};
            admitted.decode_restart = *restart == "decode";
            admitted.stage2_restart = *restart == "stage-2";
            if (admitted.stage2_restart) {
                options.restart->stage2_start = "saved_start.safetensors";
            }
        }
        config::ltx2::resolve_stages(options, files.generation);
        admitted.media_sidecars = config::ltx2::media_conditioning_selected(options);
        ltx2::GenerateRequest request =
            runner::ltx2::request_for(options, files, admitted, nullptr);
        runner::ltx2::select_sidecars(request, options, bundle, admitted);
        return request;
    };
    const auto both = make_request({"--reference-video-strength", "0.75"});
    const auto path = std::filesystem::current_path() / "some guide.mp4";
    KINOMTL_EXPECT(both.reference_video && both.reference_video->path == path &&
                       both.reference_video->strength == 0.75 &&
                       both.reference_video->fit == ltx2::ReferenceFit::pad &&
                       both.reference_video->stage == 0 && both.generate_audio &&
                       both.video_decoder == ltx2::VideoDecoderKind::diffusion &&
                       both.video_vae == files.video_vae &&
                       both.stage1_conditioning == bundle.stage1_conditioning &&
                       both.stage2_conditioning == bundle.stage2_conditioning,
                   "a guided SDR run uses its chosen VAE checkpoint, audio and both sidecars");
    const auto draft = make_request({"--stop-after", "stage-1"});
    KINOMTL_EXPECT(draft.reference_video && draft.reference_video->stage == 1 &&
                       draft.stage1_conditioning == bundle.stage1_conditioning &&
                       draft.stage2_conditioning.empty(),
                   "a draft with a shared guide encodes and saves stage 1 alone");
    const auto refine = make_request({}, "stage-2");
    KINOMTL_EXPECT(refine.reference_video && refine.reference_video->stage == 2 &&
                       refine.stage2_start == "saved_start.safetensors" &&
                       refine.stage1_conditioning.empty() &&
                       refine.stage2_conditioning == bundle.stage2_conditioning,
                   "a stage-2 restart applies the guide alongside its saved start latent");
    const auto decode = make_request({}, "decode");
    KINOMTL_EXPECT(!decode.reference_video && decode.stage1_conditioning.empty() &&
                       decode.stage2_conditioning.empty(),
                   "a decode restart makes no request to read a saved guide");
    const auto off = make_request({"--reference-video-strength", "0"});
    KINOMTL_EXPECT(
        !off.reference_video && off.stage1_conditioning.empty() && off.stage2_conditioning.empty(),
        "zero strength leaves the guide and its sidecars out of the run");
}

}  // namespace

int main() {
    return test::run("ltx2_request", [] {
        check_text_encoder();
        check_media_sidecars();
        check_image_records();
        check_reference_video();
    });
}
