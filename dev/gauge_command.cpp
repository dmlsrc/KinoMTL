// `kinomtl-dev gauge`: the overdrive gauge's reading of saved latents.
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "dev/commands.hpp"
#include "kinomtl/text/print.hpp"

namespace kinomtl::dev {

namespace {

constexpr std::string_view kArguments = "LATENT [LATENT ...]";
constexpr std::string_view kAbout =
    "Reads video_latent of each LATENT, [1, C, F, H, W] as a station holds it, on the overdrive "
    "gauge AdaIN's auto and guard read: its channel means, measured on the GPU, projected on the "
    "direction from a natural full-size picture's encoding (0) to the same picture's half-size "
    "encoding (1), how much detail per token the latent claims. Prints one reading per file.";

std::string help() { return cli::command_help("kinomtl-dev", "gauge", kArguments, kAbout, {}); }

int run(std::span<const std::string_view> arguments, Leftovers*) {
    const std::vector<std::filesystem::path> latents = read_gauge(arguments);
    const std::vector<double> readings = run_gauge(latents);
    for (std::size_t i = 0; i < latents.size(); ++i) {
        kinomtl::text::print(stdout, "{}: {:.4f}\n", latents[i].string(), readings[i]);
    }
    return 0;
}

}  // namespace

std::vector<std::filesystem::path> read_gauge(std::span<const std::string_view> arguments) {
    const std::vector<std::string_view> positionals = cli::parse("gauge", arguments, {});
    if (positionals.empty()) {
        throw cli::UsageError("gauge: give at least one LATENT");
    }
    return {positionals.begin(), positionals.end()};
}

extern const Command kGauge{
    .name = "gauge",
    .summary = "the overdrive gauge's reading of saved latents",
    .help = help,
    .run = run,
};

}  // namespace kinomtl::dev
