// `kinomtl-dev encode-video`: an HDR conversion's reference latent for a stage.
#include <cstdio>
#include <string>
#include <vector>

#include "cli/usage.hpp"
#include "dev/commands.hpp"
#include "kinomtl/text/print.hpp"

namespace kinomtl::dev {

namespace {

constexpr std::string_view kArguments = "VAE VIDEO OUTPUT";
constexpr std::string_view kAbout =
    "Encodes the first --frames frames of VIDEO, an SDR video, as an HDR conversion's reference "
    "for a stage of --width x --height (multiples of 32), with the conv video encoder of VAE (an "
    "LTX-2.3 checkpoint or a conv VAE file): its decoded codes as the model generation's adapter "
    "takes them, fitted to the stage, into latent [1, 128, 1 + (frames - 1) / 8, H / 32, W / 32], "
    "F32, of OUTPUT, a new safetensors file.";

std::vector<cli::Option> options(VideoEncodeRequest& r) {
    return {
        cli::required(cli::count("--width", "W", "the stage's width, a multiple of 32", r.width)),
        cli::required(
            cli::count("--height", "H", "the stage's height, a multiple of 32", r.height)),
        cli::required(cli::count("--frames", "F", "the run's frames, 1 + 8 k", r.frames)),
        cli::choice("--model-generation",
                    "the generation whose HDR adapter takes the codes: 2.5 (the default), "
                    "re-encoded as ACEScct, or 2.3, as decoded, for its LogC3 adapter",
                    {{"2.3", kernels::HdrWorking::logc3}, {"2.5", kernels::HdrWorking::acescct}},
                    r.working),
        cli::choice("--fit",
                    "pad (the default), the frames inside the stage without upscaling and padded "
                    "below and to the right; or crop, cover-resized and "
                    "center-cropped as an image is",
                    {{"pad", kernels::ReferenceFit::pad}, {"crop", kernels::ReferenceFit::crop}},
                    r.fit),
        cli::flag("--pixels",
                  "also write pixels [1, 3, F, H, W], F16, the encoder's input in [-1, 1]",
                  r.pixels),
        cli::choice("--fp32-transforms",
                    "the layers that keep Winograd-transformed inputs in FP32: none (the "
                    "default), output (the output convolution) or all",
                    {{"none", ltx2::Fp32Transforms::none},
                     {"output", ltx2::Fp32Transforms::output},
                     {"all", ltx2::Fp32Transforms::all}},
                    r.fp32_transforms),
    };
}

std::string help() {
    VideoEncodeRequest scratch;
    return cli::command_help("kinomtl-dev", "encode-video", kArguments, kAbout, options(scratch));
}

int run(std::span<const std::string_view> arguments, Leftovers* leftovers) {
    VideoEncodeRequest request = read_encode_video(arguments);
    request.leftovers = leftovers;
    const VideoEncodeReport report = run_video_encode(request);
    kinomtl::text::print(stdout,
                         "frames: {:d} x {:d}\nbind_seconds: {:.3f}\nencode_seconds: "
                         "{:.3f}\nscratch_bytes: {:d}\n",
                         static_cast<long long>(report.frame_width),
                         static_cast<long long>(report.frame_height), report.bind_seconds,
                         report.encode_seconds, report.scratch_bytes);
    return 0;
}

}  // namespace

VideoEncodeRequest read_encode_video(std::span<const std::string_view> arguments) {
    VideoEncodeRequest request;
    const std::vector<std::string_view> positionals =
        cli::parse("encode-video", arguments, options(request));
    cli::expect_positionals("encode-video", positionals, {"VAE", "VIDEO", "OUTPUT"});
    if (request.width == 0 || request.height == 0 || request.frames == 0) {
        throw cli::UsageError("encode-video needs a --width, a --height and --frames above 0");
    }
    request.vae = std::string(positionals[0]);
    request.video = std::string(positionals[1]);
    request.output = std::string(positionals[2]);
    return request;
}

extern const Command kEncodeVideo{
    .name = "encode-video",
    .summary = "an HDR conversion's reference latent for a stage",
    .help = help,
    .run = run,
};

}  // namespace kinomtl::dev
