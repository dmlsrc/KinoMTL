// `kinomtl-dev encode-image`: one image's condition latent, as generate encodes an image for a
// stage.
#include <cstdio>
#include <string>
#include <vector>

#include "cli/usage.hpp"
#include "dev/commands.hpp"
#include "kinomtl/text/print.hpp"

namespace kinomtl::dev {

namespace {

constexpr std::string_view kArguments = "VAE IMAGE OUTPUT";
constexpr std::string_view kAbout =
    "Encodes IMAGE as generate encodes an image condition for a stage of --width x --height "
    "(multiples of 32), with the conv video encoder of VAE (an LTX-2.3 checkpoint or a conv VAE "
    "file): its first image, shown through its EXIF orientation, cover-resized and cropped, "
    "into latent [1, 128, 1, H / 32, W / 32], F32, of OUTPUT, a new "
    "safetensors file, as a media-conditioning sidecar holds it. An EXR, with --hdr, is taken as "
    "the ACEScct codes an HDR run encodes.";

std::vector<cli::Option> options(ImageEncodeRequest& r) {
    return {
        cli::required(cli::count("--width", "W", "the stage's width, a multiple of 32", r.width)),
        cli::required(
            cli::count("--height", "H", "the stage's height, a multiple of 32", r.height)),
        cli::flag("--pixels",
                  "also write pixels [1, 3, 1, H, W], F16, the encoder's input in [-1, 1]",
                  r.pixels),
        cli::choice("--hdr",
                    "what an EXR's samples hold, as generate's --hdr: SRGB_LINEAR (linear "
                    "Rec.709 light), ACESCG (linear ACEScg light) or ACESCCT (ACEScct codes)",
                    {{"SRGB_LINEAR", std::optional(kernels::HdrAuthoring::srgb_linear)},
                     {"ACESCG", std::optional(kernels::HdrAuthoring::acescg)},
                     {"ACESCCT", std::optional(kernels::HdrAuthoring::acescct)}},
                    r.hdr),
    };
}

std::string help() {
    ImageEncodeRequest scratch;
    return cli::command_help("kinomtl-dev", "encode-image", kArguments, kAbout, options(scratch));
}

int run(std::span<const std::string_view> arguments, Leftovers* leftovers) {
    ImageEncodeRequest request = read_encode_image(arguments);
    request.leftovers = leftovers;
    const ImageEncodeReport report = run_image_encode(request);
    kinomtl::text::print(
        stdout,
        "stored: {:d} x {:d}, orientation {:d}\nread_seconds: {:.3f}\nbind_seconds: "
        "{:.3f}\nencode_seconds: {:.3f}\nscratch_bytes: {:d}\n",
        static_cast<long long>(report.stored_width), static_cast<long long>(report.stored_height),
        report.orientation, report.read_seconds, report.bind_seconds, report.encode_seconds,
        report.scratch_bytes);
    return 0;
}

}  // namespace

ImageEncodeRequest read_encode_image(std::span<const std::string_view> arguments) {
    ImageEncodeRequest request;
    const std::vector<std::string_view> positionals =
        cli::parse("encode-image", arguments, options(request));
    cli::expect_positionals("encode-image", positionals, {"VAE", "IMAGE", "OUTPUT"});
    if (request.width == 0 || request.height == 0) {
        throw cli::UsageError("encode-image needs a --width and a --height above 0");
    }
    request.vae = std::string(positionals[0]);
    request.image = std::string(positionals[1]);
    request.output = std::string(positionals[2]);
    return request;
}

extern const Command kEncodeImage{
    .name = "encode-image",
    .summary = "one image's condition latent, as generate encodes an image for a stage",
    .help = help,
    .run = run,
};

}  // namespace kinomtl::dev
