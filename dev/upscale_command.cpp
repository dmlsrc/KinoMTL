// `kinomtl-dev upscale`: the spatial x2 upscaler on a saved stage-1 latent.
#include <cstdio>
#include <string>
#include <vector>

#include "dev/commands.hpp"
#include "kinomtl/text/print.hpp"

namespace kinomtl::dev {

namespace {

constexpr std::string_view kArguments = "UPSCALER VAE INPUT OUTPUT";
constexpr std::string_view kAbout =
    "Runs the spatial x2 upscaler UPSCALER on video_latent of INPUT, [1, C, F, H, W] as a "
    "stage-1 station holds it, with the latent statistics of VAE (an LTX-2.3 checkpoint or a "
    "conv VAE file), into video_latent [1, C, F, 2H, 2W], F16, of OUTPUT.";

std::string help() { return cli::command_help("kinomtl-dev", "upscale", kArguments, kAbout, {}); }

int run(std::span<const std::string_view> arguments, Leftovers* leftovers) {
    UpscaleRunRequest request = read_upscale(arguments);
    request.leftovers = leftovers;
    const UpscaleRunReport report = run_upscale(request);
    kinomtl::text::print(stdout, "latent: {:d} x {:d} x {:d}\nseconds: {:.3f}\n",
                         static_cast<long long>(report.frames),
                         static_cast<long long>(report.height),
                         static_cast<long long>(report.width), report.seconds);
    return 0;
}

}  // namespace

UpscaleRunRequest read_upscale(std::span<const std::string_view> arguments) {
    const std::vector<std::string_view> positionals = cli::parse("upscale", arguments, {});
    cli::expect_positionals("upscale", positionals, {"UPSCALER", "VAE", "INPUT", "OUTPUT"});
    UpscaleRunRequest request;
    request.upscaler = std::string(positionals[0]);
    request.vae = std::string(positionals[1]);
    request.input = std::string(positionals[2]);
    request.output = std::string(positionals[3]);
    return request;
}

extern const Command kUpscale{
    .name = "upscale",
    .summary = "the spatial x2 upscaler on a saved stage-1 latent",
    .help = help,
    .run = run,
};

}  // namespace kinomtl::dev
