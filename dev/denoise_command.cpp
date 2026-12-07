// `kinomtl-dev denoise`: denoising steps, each from its own saved latents.
#include <cstdio>
#include <string>
#include <vector>

#include "dev/commands.hpp"
#include "kinomtl/ltx2/options.hpp"
#include "kinomtl/text/print.hpp"

namespace kinomtl::dev {

namespace {

constexpr std::string_view kArguments = "CHECKPOINT INPUT OUTPUT";
constexpr std::string_view kAbout =
    "Runs denoising steps, each from its own saved latents, with the transformer of CHECKPOINT, "
    "a native checkpoint or transformer file or a Diffusers transformer folder (a transformer/ "
    "folder holding diffusion_pytorch_model.safetensors.index.json and its shards, or "
    "diffusion_pytorch_model.safetensors). "
    "INPUT names the run in its metadata (seed, sampler, fps, steps) and each step NN in "
    "step_NN_shape (F,H,W), step_NN_stage, step_NN_transition, "
    "step_NN_sigma and step_NN_sigma_next, and holds its latents, step_NN_video and "
    "step_NN_audio, token-major [tokens, 128]; without step_NN_audio in any step, the steps "
    "denoise the video alone, as a run without audio does. An ancestral step draws its renoise "
    "where its "
    "stage's stream stands at that transition. OUTPUT, a new safetensors file, gets each step's "
    "latents after it under the same names, F16, and the positions it used, "
    "step_NN_video_positions and step_NN_audio_positions; for a conditioned stage, the mask each "
    "step took, step_NN_video_mask.";

std::vector<cli::Option> options(DenoiseRunRequest& r) {
    return {
        cli::required(cli::path("--text-conditioning", "STATION",
                                "the prompt tensors, a text station", r.text)),
        cli::value(
            "--media-conditioning", "SIDECAR",
            "condition the stage the media-conditioning sidecar names on its images, as "
            "generate does: its steps' video holds the stream's tokens, the latent's and "
            "then a block for each appended condition; at most one for each stage, the "
            "option given once for each",
            [&r](std::string_view text) { r.media_conditioning.emplace_back(std::string(text)); }),
        cli::count("--generated-keyframes", "N",
                   "reserve LTX-2.5's N generated keyframe slots as generate does: a block for "
                   "each after the conditions', and the keyframe marker",
                   r.generated_keyframes),
        cli::choice("--first-frame-marker",
                    "always marks latent frame 0 in every step, as generate's does; with-slots, "
                    "the default, only with slots",
                    {{"with-slots", false}, {"always", true}}, r.mark_first_frame),
        cli::value("--adapter", "PATH",
                   "an adapter fused into the weights as they bind, at strength 1, as generate "
                   "fuses a stage's; repeatable, in order; steps without audio fuse none of its "
                   "audio targets, as a run without audio does",
                   [&r](std::string_view text) { r.adapters.emplace_back(text); }),
        rank26_option(r.rank26_feed_forward, r.rank26_projections),
    };
}

std::string help() {
    DenoiseRunRequest scratch;
    return cli::command_help("kinomtl-dev", "denoise", kArguments, kAbout, options(scratch));
}

int run(std::span<const std::string_view> arguments, Leftovers* leftovers) {
    DenoiseRunRequest request = read_denoise(arguments);
    request.leftovers = leftovers;
    const DenoiseRunReport report = run_denoise_steps(request);
    kinomtl::text::print(
        stdout,
        "steps: {:d}\nmax_video_tokens: {:d}\naudio_tokens: {:d}\ncontext_rows: {:d}\nrank26: "
        "{}\nbind_seconds: {:.3f}\n",
        report.steps, static_cast<long long>(report.max_video_tokens),
        static_cast<long long>(report.audio_tokens), static_cast<long long>(report.context_rows),
        std::string(
            ltx2::Rank26Products{report.rank26_feed_forward, report.rank26_projections}.name())
            .c_str(),
        report.bind_seconds);
    for (std::size_t i = 0; i < report.timings.size(); ++i) {
        kinomtl::text::print(stdout, "step: {:d} wall {:.3f} gpu {:.3f}\n", i,
                             report.timings[i].wall_seconds, report.timings[i].gpu_seconds);
    }
    return 0;
}

}  // namespace

DenoiseRunRequest read_denoise(std::span<const std::string_view> arguments) {
    DenoiseRunRequest request;
    const std::vector<std::string_view> positionals =
        cli::parse("denoise", arguments, options(request));
    cli::expect_positionals("denoise", positionals, {"CHECKPOINT", "INPUT", "OUTPUT"});
    request.checkpoint = std::string(positionals[0]);
    request.input = std::string(positionals[1]);
    request.output = std::string(positionals[2]);
    return request;
}

extern const Command kDenoise{
    .name = "denoise",
    .summary = "denoising steps, each from its own saved latents",
    .help = help,
    .run = run,
};

}  // namespace kinomtl::dev
