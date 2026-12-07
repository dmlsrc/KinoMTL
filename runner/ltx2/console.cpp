#include "runner/ltx2/console.hpp"

#include <cstddef>
#include <format>
#include <string>
#include <vector>

#include "kinomtl/ltx2/coherence.hpp"
#include "kinomtl/ltx2/prompt_weights.hpp"
#include "kinomtl/ltx2/report.hpp"
#include "kinomtl/text/console.hpp"
#include "kinomtl/text/strings.hpp"
#include "kinomtl/text/write.hpp"

namespace kinomtl::runner::ltx2 {

namespace {

using kinomtl::ltx2::GenerateEvent;
using kinomtl::ltx2::Phase;

// The phases whose start is a header and whose lines follow it.
bool announced(Phase phase) {
    return phase == Phase::denoise || phase == Phase::decode_video ||
           phase == Phase::encode_prompt || phase == Phase::predict_duration;
}

// Gemma's time and the encoder's each include the reads and binds they stream; then each weighted
// phrase's context rows, on a line of its own.
std::string prompt_line(const kinomtl::ltx2::PromptReport& p) {
    std::string line = "  " + std::to_string(p.tokens) + " tokens in " +
                       text::format_phase(p.seconds) + ": tokenize " +
                       text::format_phase(p.tokenize_seconds) + ", " + p.gemma_name + " " +
                       text::format_phase(p.gemma.seconds) + ", projection and connectors " +
                       text::format_phase(p.encoder.encode_seconds);
    for (const kinomtl::ltx2::PromptWeightReport& weight : p.weights) {
        const std::string streams =
            weight.streams == kinomtl::ltx2::WeightedStreams::both
                ? std::string()
                : std::format(" ({} only)", kinomtl::ltx2::weighted_streams_name(weight.streams));
        line += std::format("\n  \"{}\" {:+g}{}: ", weight.phrase, weight.weight, streams) +
                (weight.first_row == weight.end_row
                     ? std::string("no rows, cut with the tokens past the most")
                 : weight.end_row - weight.first_row == 1
                     ? std::format("context row {}", weight.first_row)
                     : std::format("context rows {} to {}", weight.first_row, weight.end_row - 1));
    }
    return line;
}

// An anchored restyle's words after its factor: what its map did, or why every token took one
// factor, with the forecast of anchored's own start where it read one.
std::string anchored_words(const kinomtl::ltx2::AdainReport::Anchored& n) {
    const std::string forecast =
        n.forecast ? std::format(", the start forecasting {:.2f}", *n.forecast) : std::string();
    if (n.decision == "pushed") {
        return std::format(
            " (anchored, the tokens' mean): texture up to {:.3g} on {:.0f}% of the tokens, full "
            "on {:.0f}%, gate mean {:.2f}, the rest at {:g}{}",
            *n.texture_factor, 100.0 * *n.gate_share, 100.0 * n.gate_full_share.value_or(0.0),
            *n.gate_mean, n.background_factor, forecast);
    }
    if (n.decision == "fallback") {
        return n.fallback_reason == "forecast"
                   ? std::format(" (anchored, as auto: its own start forecast {:.2f})",
                                 n.forecast.value_or(0.0))
                   : std::string(" (anchored, as auto at its floor)");
    }
    if (n.decision == "flat") {
        return " (anchored, the background's: no texture push for a stage-1 latent no higher than "
               "the upscaled one" +
               forecast + ")";
    }
    return std::format(" (anchored, the background's: the texture's factor {:.3g} is no higher{})",
                       n.texture_factor.value_or(0.0), forecast);
}

// A restyle's factor, given or picked, and the gauge's readings of the upscaled latent, the
// stage-1 latent, the start and the final predicted, on a line of their own.
std::string adain_line(const kinomtl::ltx2::AdainReport& a) {
    std::string line = std::format("\n  AdaIN {:.3g}", a.factor);
    if (a.anchored) {
        line += anchored_words(*a.anchored);
    } else if (a.automatic) {
        line += a.target ? std::format(" (auto, target {:g}", *a.target) : " (auto";
        line += a.limit.empty() ? ")" : ", at its " + a.limit + ")";
    } else if (a.target) {
        line += std::format(" (the guard's retry, target {:g})", *a.target);
    }
    if (a.gauge) {
        line += std::format(
            ": the gauge reads the upscaled latent {:.2f}, the stage-1 latent {:.2f}, the start "
            "{:.2f}, the final predicted {:.2f}",
            a.gauge->upscaled, a.gauge->stage1, a.gauge->start, a.gauge->predicted);
    }
    return line;
}

// The final's reading and the guard's verdict, on a line of their own.
std::string gauge_line(const kinomtl::ltx2::AdainReport& a) {
    std::string line = std::format("\n  final {:.2f} on the gauge", *a.gauge->final);
    if (a.warning_level) {
        line += std::format(", the guard's level {:.2f}: {}", *a.warning_level, a.guard);
    }
    return line;
}

std::optional<std::string> ended_line(const GenerateEvent& event) {
    const auto count = static_cast<std::size_t>(event.count);
    switch (event.phase) {
        case Phase::denoise:
            return "  " + text::phase_result(event.seconds, count, "step");
        case Phase::decode_video:
            return "  " + text::phase_result(event.seconds, count, "frame") + ", " +
                   std::to_string(event.tiles) + (event.tiles == 1 ? " tile" : " tiles");
        case Phase::encode_prompt:
            if (event.prompt == nullptr) {
                return std::nullopt;
            }
            return prompt_line(*event.prompt);
        case Phase::predict_duration:
            if (event.duration == nullptr) {
                return std::nullopt;
            }
            return std::format("  {:.2f} s: {} frames, in ", event.duration->seconds,
                               event.duration->frames) +
                   text::format_phase(event.seconds);
        case Phase::restyle_latent:
            if (event.adain == nullptr) {
                return text::phase_summary(event.name, event.seconds);
            }
            return text::phase_summary(event.name, event.seconds) + adain_line(*event.adain);
        case Phase::read_gauge:
            if (event.adain == nullptr || !event.adain->gauge || !event.adain->gauge->final) {
                return text::phase_summary(event.name, event.seconds);
            }
            return text::phase_summary(event.name, event.seconds) + gauge_line(*event.adain);
        default:
            return text::phase_summary(event.name, event.seconds);
    }
}

}  // namespace

std::optional<std::string> console_line(const GenerateEvent& event) {
    switch (event.kind) {
        case GenerateEvent::Kind::adapter:
            if (!event.adapter) {
                return std::nullopt;
            }
            {
                std::string line = "Stage " + std::to_string(event.stage) + " adapter " +
                                   text::shown(event.adapter->path.filename().string()) + ": " +
                                   std::to_string(event.adapter->selected_targets) +
                                   " selected targets, ";
                // Feed-forward biases the transformer lacks, which its updates start from zero.
                if (event.adapter->added_biases > 0) {
                    line += std::to_string(event.adapter->added_biases) +
                            " biases the transformer lacks, ";
                }
                // An entry whose strength goes by step, by a sigma window or a list: its
                // strength at each of the stage's steps.
                if (event.adapter->step_strengths.empty()) {
                    return line + "strength " + text::toml_float(event.adapter->strength);
                }
                std::vector<std::string> steps;
                for (const double strength : event.adapter->step_strengths) {
                    steps.push_back(text::toml_float(strength));
                }
                return line + "step strengths " + text::join(steps, ", ");
            }
        case GenerateEvent::Kind::started:
            if (!announced(event.phase)) {
                return std::nullopt;
            }
            return std::string(event.name);
        case GenerateEvent::Kind::advanced:
        case GenerateEvent::Kind::warning:  // the run's handler warns
            return std::nullopt;
        case GenerateEvent::Kind::step: {
            std::string line = "  step " + std::to_string(event.step + 1) + "/" +
                               std::to_string(event.total.value_or(0)) + ": " +
                               text::format_phase(event.timing.wall_seconds);
            // Temporal coherence's gains over the step's blocks.
            if (const std::optional<kinomtl::ltx2::CoherenceGains>& c = event.timing.coherence) {
                const kinomtl::ltx2::GainSpread spread = kinomtl::ltx2::gain_spread(c->gains);
                line += std::format(", coherence tau {:g}: gain {:.3f} to {:.3f}, median {:.3f}",
                                    c->tau, spread.least, spread.largest, spread.median);
            }
            return line;
        }
        case GenerateEvent::Kind::ended:
            return ended_line(event);
    }
    return std::nullopt;
}

}  // namespace kinomtl::runner::ltx2
