// `kinomtl-dev noise`: draws of a noise stream, torch-mps's or MLX's keyed stream.
#include <string>
#include <vector>

#include "cli/usage.hpp"
#include "dev/commands.hpp"
#include "kinomtl/sampling.hpp"

namespace kinomtl::dev {

namespace {

constexpr std::string_view kArguments = "OUTPUT";
constexpr std::string_view kAbout =
    "Draws normals of the stream of --seed, one draw per count of --counts, into draw_0, "
    "draw_1, ... (F32, or F16 with --f16) of OUTPUT, a new safetensors file, with the stream's "
    "position after them in its metadata: torch-mps's from Philox block --offset, or with "
    "--backend mlx MLX's keyed stream as MLX draws it in BF16, or F16 with --f16, its key split "
    "once for each of --draws draws before them. With --patches, every draw is a "
    "[channels, frames, height, width] tensor in that element order, written patchified as "
    "[frames * height * width / patch^2, channels * patch^2] rows, channel "
    "c * patch^2 + (x % patch) * patch + y % patch.";

std::vector<cli::Option> options(NoiseRunRequest& r) {
    return {
        cli::required(cli::count("--seed", "S", "the stream's seed", r.seed)),
        cli::count("--offset", "BLOCKS", "torch-mps's first Philox block (default 0)",
                   r.philox_blocks),
        cli::choice("--backend", "the stream: torch-mps (the default) or mlx",
                    {{"torch-mps", NoiseBackend::torch_mps}, {"mlx", NoiseBackend::mlx}},
                    r.backend),
        cli::count("--draws", "D",
                   "MLX's stream: the draws before these, its key's splits (default 0)", r.draws),
        cli::flag("--f16",
                  "F16 draws: torch-mps's values rounded once, MLX's drawn in F16 as "
                  "mx.random.normal(shape, float16) draws them",
                  r.f16),
        cli::value("--patches", "C,F,H,W,P",
                   "each draw a [C, F, H, W] tensor patchified by P (default: in order)",
                   [&r](std::string_view list) {
                       std::int64_t* const sides[] = {&r.channels, &r.frames, &r.height, &r.width,
                                                      &r.patch};
                       for (std::int64_t* side : sides) {
                           if (list.empty()) {
                               throw cli::UsageError("--patches takes C,F,H,W,P");
                           }
                           const std::size_t comma = list.find(',');
                           *side =
                               cli::read_count<std::int64_t>("--patches", list.substr(0, comma));
                           if (*side == 0) {
                               throw cli::UsageError("--patches takes five positive sides");
                           }
                           list = comma == std::string_view::npos ? std::string_view()
                                                                  : list.substr(comma + 1);
                       }
                       if (!list.empty()) {
                           throw cli::UsageError("--patches takes C,F,H,W,P");
                       }
                   }),
        cli::required(cli::value(
            "--counts", "N[,N...]", "each draw's normals, in order; given again, its counts follow",
            [&r](std::string_view list) {
                while (!list.empty()) {
                    const std::size_t comma = list.find(',');
                    r.counts.push_back(
                        cli::read_count<std::int64_t>("--counts", list.substr(0, comma)));
                    list = comma == std::string_view::npos ? std::string_view()
                                                           : list.substr(comma + 1);
                }
            })),
    };
}

std::string help() {
    NoiseRunRequest scratch;
    return cli::command_help("kinomtl-dev", "noise", kArguments, kAbout, options(scratch));
}

int run(std::span<const std::string_view> arguments, Leftovers* leftovers) {
    NoiseRunRequest request = read_noise(arguments);
    request.leftovers = leftovers;
    run_noise(request);
    return 0;
}

}  // namespace

NoiseRunRequest read_noise(std::span<const std::string_view> arguments) {
    NoiseRunRequest request;
    const std::vector<std::string_view> positionals =
        cli::parse("noise", arguments, options(request));
    cli::expect_positionals("noise", positionals, {"OUTPUT"});
    if (request.counts.empty()) {
        throw cli::UsageError("noise needs a count in --counts");
    }
    request.output = std::string(positionals[0]);
    return request;
}

extern const Command kNoise{
    .name = "noise",
    .summary = "draws of a noise stream, torch-mps's or MLX's keyed stream",
    .help = help,
    .run = run,
};

}  // namespace kinomtl::dev
