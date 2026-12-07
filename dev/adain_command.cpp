// `kinomtl-dev adain`: a saved latent restyled to a reference latent's per-channel statistics, at a
// factor or anchored, as generate's --adain anchored restyles it.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

#include "cli/usage.hpp"
#include "dev/commands.hpp"
#include "kinomtl/ltx2/adain.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/print.hpp"

namespace kinomtl::dev {

namespace {

constexpr std::string_view kArguments = "REFERENCE LATENT OUTPUT";
constexpr std::string_view kAbout =
    "Restyles video_latent of LATENT, [1, C, F, H, W] as upscale writes it, toward the per-channel "
    "mean and unbiased standard deviation of video_latent of REFERENCE, such as the stage-1 "
    "station it was upscaled from (AdaIN, as the SoL refiner applies it before its refine step), "
    "its level moved by --factor and its spread by --spread, with the region levels of "
    "--region added, into video_latent of OUTPUT, F16 in LATENT's shape. With --anchored, each "
    "token at a factor of its own from REFERENCE's persistent texture, through generate's AdaIN "
    "stage as --adain anchored restyles it, on the calibration of the refine --refiner names. "
    "Reports both sides' tokens, the largest and mean change of the channels' means, the range "
    "of the standard deviations' ratios, and the overdrive gauge's readings of the reference and "
    "of the latent before and after; with --anchored, also its decision, its map's gate and GPU "
    "time, its start's forecast and its notices.";

// A factor or a strength from 0 to 4, for `flag`.
float factor_of(std::string_view flag, std::string_view text) {
    const std::optional<float> value = text::float_text(text);
    if (!value || !std::isfinite(*value) || *value < 0.0f || *value > 4.0f) {
        throw cli::UsageError(std::string(flag) + " takes a number from 0 to 4, not " +
                              std::string(text));
    }
    return *value;
}

// What the command line gives beside the request's values: whether --factor and --anchored were
// given, anchored's options, and the anchored options given, which need --anchored.
struct Given {
    bool factor = false;
    bool anchored = false;
    kinomtl::ltx2::AdainAnchored options;
    std::vector<std::string> anchored_options;
};

std::vector<cli::Option> options(AdainRunRequest& r, Given& g) {
    using kinomtl::ltx2::AdainBackground;
    using kinomtl::ltx2::AdainFallback;
    // An option of anchored's: given, it needs --anchored.
    const auto anchored_option = [&g](std::string_view name) {
        g.anchored_options.emplace_back(name);
    };
    return {
        cli::value("--factor", "F",
                   "the shared push: the level's factor, from 0 (the latent unchanged) to 4, 1 "
                   "(restyled; the default), past 1 an overshoot",
                   [&r, &g](std::string_view text) {
                       r.factor = factor_of("--factor", text);
                       g.factor = true;
                   }),
        cli::value("--spread", "F",
                   "the spread's factor, from 0 to 4; unset, --factor's, as AdaIN blends both",
                   [&r](std::string_view text) { r.spread = factor_of("--spread", text); }),
        cli::value("--region", "S",
                   "the region levels' strength, from 0 (none; the default) to 4; REFERENCE on "
                   "half LATENT's grid each side",
                   [&r](std::string_view text) { r.region = factor_of("--region", text); }),
        cli::value("--region-window", "K",
                   "the region window, an odd number of tokens from 3 to 15 (default 5)",
                   [&r](std::string_view text) {
                       const std::optional<std::int64_t> value = text::integer_text(text);
                       if (!value || *value < 3 || *value > 15 || *value % 2 == 0) {
                           throw cli::UsageError(
                               "--region-window takes an odd number from 3 to 15, not " +
                               std::string(text));
                       }
                       r.region_window = *value;
                   }),
        cli::flag("--anchored",
                  "in place of --factor and --spread, generate's --adain anchored: each token at a "
                  "factor of its own from REFERENCE's persistent texture, the calibration file's "
                  "texture estimate, through generate's AdaIN stage, its plan and forecast from "
                  "the gauge's readings on the calibration of the refine --refiner names; "
                  "REFERENCE on half LATENT's grid each side, in as many frames",
                  g.anchored),
        cli::value("--adain-detail", "D",
                   "with --anchored, how far above REFERENCE's own level its persistent texture is "
                   "pushed, in gauge units, 0 to 2 (default 0.75), as generate's",
                   [&g, anchored_option](std::string_view text) {
                       const std::optional<double> value = text::number_text(text);
                       if (!value || !std::isfinite(*value) || *value < 0.0 || *value > 2.0) {
                           throw cli::UsageError("--adain-detail takes a number from 0 to 2, not " +
                                                 std::string(text));
                       }
                       g.options.detail = *value;
                       anchored_option("--adain-detail");
                   }),
        cli::value("--adain-background", "draft|auto|F",
                   "with --anchored, every other token's factor: draft, 1 (the default); auto, "
                   "auto's factor capped at 2; or a factor from 0 to 4, as generate's",
                   [&g, anchored_option](std::string_view text) {
                       if (text == "draft") {
                           g.options.background = AdainBackground::draft;
                       } else if (text == "auto") {
                           g.options.background = AdainBackground::automatic;
                       } else {
                           const std::optional<double> value = text::number_text(text);
                           if (!value || !std::isfinite(*value) || *value < 0.0 || *value > 4.0) {
                               throw cli::UsageError(
                                   "--adain-background takes draft, auto or a number from 0 to "
                                   "4, not " +
                                   std::string(text));
                           }
                           g.options.background = AdainBackground::factor;
                           g.options.background_factor = *value;
                       }
                       anchored_option("--adain-background");
                   }),
        cli::value("--adain-fallback", "auto|off",
                   "with --anchored, auto (the default): auto's restyle where auto holds its floor "
                   "or anchored's own start forecasts a final past the refine's warning level; "
                   "off, anchored's own start always, as generate's",
                   [&g, anchored_option](std::string_view text) {
                       if (text != "auto" && text != "off") {
                           throw cli::UsageError("--adain-fallback takes auto or off, not " +
                                                 std::string(text));
                       }
                       g.options.fallback =
                           text == "off" ? AdainFallback::off : AdainFallback::automatic;
                       anchored_option("--adain-fallback");
                   }),
        cli::value("--refiner", "R",
                   "with --anchored, the refine whose calibration it takes, its target, "
                   "prediction and warning level, by the refiner value generate's --refiner "
                   "names: sol25-adapter (the default), sol23, sol25 or distilled",
                   [&r, anchored_option](std::string_view text) {
                       r.refiner = std::string(text);
                       anchored_option("--refiner");
                   }),
        cli::value("--refiner-steps", "N",
                   "with --anchored, that refine's steps, 1 (the default) or 3, the distilled "
                   "stage 2's",
                   [&r, anchored_option](std::string_view text) {
                       if (text != "1" && text != "3") {
                           throw cli::UsageError("--refiner-steps takes 1 or 3, not " +
                                                 std::string(text));
                       }
                       r.refiner_steps = text == "1" ? 1 : 3;
                       anchored_option("--refiner-steps");
                   }),
    };
}

std::string help() {
    AdainRunRequest scratch;
    Given given;
    return cli::command_help("kinomtl-dev", "adain", kArguments, kAbout, options(scratch, given));
}

// An anchored restyle's lines: its decision and, where they apply, its map's gate, its own
// start's forecast, its map's GPU time and its notices.
void print_anchored(const AdainRunReport& report) {
    const kinomtl::ltx2::AdainReport::Anchored& a = *report.anchored;
    kinomtl::text::print(
        stdout, "anchored: {}{}, background {:g}, auto's factor {:.4g}{}\n", a.decision,
        a.fallback_reason.empty() ? "" : " (" + a.fallback_reason + ")", a.background_factor,
        a.auto_factor, a.auto_limit.empty() ? "" : " (at its " + a.auto_limit + ")");
    if (a.texture_factor) {
        kinomtl::text::print(stdout, "texture factor: {:.4g}\n", *a.texture_factor);
    }
    if (a.gate_mean) {
        kinomtl::text::print(stdout,
                             "gate: mean {:.4f}, open on {:.1f}% of the tokens, full on {:.1f}%\n",
                             *a.gate_mean, 100.0 * a.gate_share.value_or(0.0),
                             100.0 * a.gate_full_share.value_or(0.0));
    }
    if (a.anchored_start && a.forecast) {
        kinomtl::text::print(stdout, "anchored start: {:.4f}, forecasting {:.4f}\n",
                             *a.anchored_start, *a.forecast);
    }
    if (a.map_gpu_seconds > 0.0) {
        kinomtl::text::print(stdout, "map GPU seconds: {:.6f}\n", a.map_gpu_seconds);
    }
    for (const std::string& notice : report.notices) {
        kinomtl::text::print(stdout, "notice: {}\n", notice);
    }
}

int run(std::span<const std::string_view> arguments, Leftovers* leftovers) {
    AdainRunRequest request = read_adain(arguments);
    request.leftovers = leftovers;
    const AdainRunReport report = run_adain(request);
    const ltx2::LatentAdainReport& a = report.adain;
    kinomtl::text::print(
        stdout,
        "reference tokens: {:d}\nlatent tokens: {:d}\nchannels: {:d}\nfactor: {:g}\n"
        "largest mean shift: {:.6g} (channel {:d})\nmean mean shift: {:.6g}\n"
        "std ratio: {:.6g} to {:.6g}\ngauge: reference {:.4f}, latent {:.4f}, restyled {:.4f}\n",
        static_cast<long long>(a.reference_tokens), static_cast<long long>(a.latent_tokens),
        static_cast<long long>(a.channels), static_cast<double>(a.factor), a.largest_mean_shift,
        static_cast<long long>(a.largest_mean_shift_channel), a.mean_mean_shift, a.smallest_scale,
        a.largest_scale, report.reference_reading, report.latent_reading, report.restyled_reading);
    if (report.anchored) {
        print_anchored(report);
    }
    kinomtl::text::print(stdout, "seconds: {:.3f}\n", report.seconds);
    return 0;
}

}  // namespace

AdainRunRequest read_adain(std::span<const std::string_view> arguments) {
    AdainRunRequest request;
    Given given;
    const std::vector<std::string_view> positionals =
        cli::parse("adain", arguments, options(request, given));
    cli::expect_positionals("adain", positionals, {"REFERENCE", "LATENT", "OUTPUT"});
    if (!given.anchored && !given.anchored_options.empty()) {
        throw cli::UsageError(given.anchored_options.front() + " needs --anchored");
    }
    if (given.anchored && given.factor) {
        throw cli::UsageError(
            "--anchored gives each token a factor of its own, which --factor would replace");
    }
    if (given.anchored && request.spread) {
        throw cli::UsageError(
            "--anchored scales each token's whole correction by its factor, which a --spread of "
            "its own would split");
    }
    if (given.anchored) {
        request.anchored = given.options;
    }
    request.reference = std::string(positionals[0]);
    request.latent = std::string(positionals[1]);
    request.output = std::string(positionals[2]);
    return request;
}

extern const Command kAdain{
    .name = "adain",
    .summary = "a saved latent restyled to a reference latent's per-channel statistics",
    .help = help,
    .run = run,
};

}  // namespace kinomtl::dev
