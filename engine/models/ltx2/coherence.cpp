#include "kinomtl/ltx2/coherence.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "kinomtl/error.hpp"
#include "kinomtl/text/numbers.hpp"

namespace kinomtl::ltx2 {

std::string_view coherence_conditions_name(CoherenceConditions conditions) noexcept {
    return conditions == CoherenceConditions::keep ? "keep" : "scale";
}

std::optional<CoherenceConditions> parse_coherence_conditions(std::string_view name) noexcept {
    if (name == "scale") {
        return CoherenceConditions::scale;
    }
    if (name == "keep") {
        return CoherenceConditions::keep;
    }
    return std::nullopt;
}

std::vector<double> StageCoherence::step_taus(std::span<const float> sigmas) const {
    return step_values(sigma_window, strength, sigmas);
}

const StageCoherence& CoherenceRequest::stage(int stage) const {
    if (stage != 1 && stage != 2) {
        throw Error("LTX-2 coherence: a stage is 1 or 2, not " + std::to_string(stage));
    }
    return stage == 1 ? stage1 : stage2;
}

bool coherence_tau_fits(double tau, std::int64_t frames) noexcept {
    // As the gain's parameters narrow them: a double past FP32's largest becomes infinity.
    const float narrow = static_cast<float>(tau);
    return std::isfinite(narrow) && std::isfinite(narrow + static_cast<float>(frames));
}

void check_coherence_request(const CoherenceRequest& request, std::span<const float> stage1,
                             std::span<const float> stage2) {
    constexpr Require require("LTX-2 coherence: ");
    require(request.frames == 0 || (request.frames >= 3 && request.frames % 2 == 1),
            "the window is an odd number of latent frames from 3, or 0 for the whole clip, not " +
                std::to_string(request.frames));
    for (const int stage : {1, 2}) {
        const StageCoherence& own = request.stage(stage);
        const std::string name = "stage " + std::to_string(stage) + "'s";
        require(std::isfinite(own.strength) && own.strength >= 0.0,
                name + " strength, tau, is a finite number from 0, not " +
                    std::to_string(own.strength));
        for (const SigmaBand& band : own.sigma_window) {
            require(
                band.low >= 0.0 && band.low <= band.high && band.high <= 1.0 &&
                    (!band.strength || (std::isfinite(*band.strength) && *band.strength >= 0.0)),
                name + " sigma window band " + sigma_window_text(std::span(&band, 1)) +
                    " takes levels from 0 to 1, its low end at most its high end, and a finite "
                    "tau from 0");
        }
        const std::span<const float> sigmas = stage == 1 ? stage1 : stage2;
        require(sigmas.empty() || own.strength == 0.0 || own.sigma_window.empty() ||
                    holds_a_step(own.sigma_window, sigmas),
                name + " sigma window " + sigma_window_text(own.sigma_window) +
                    " holds no level a step starts from (" + step_levels_text(sigmas) +
                    "), so it applies nowhere; its bands fit other schedules");
        // Each step's tau as the GPU takes it, in FP32 with the window's frames.
        if (!sigmas.empty()) {
            const std::vector<double> taus = own.step_taus(sigmas);
            for (std::size_t step = 0; step < taus.size(); ++step) {
                require(taus[step] == 0.0 || coherence_tau_fits(taus[step], request.frames),
                        name + " tau at step " + std::to_string(step + 1) + ", " +
                            text::shortest(taus[step]) +
                            ", is past FP32's range, which the gain is computed in");
            }
        }
    }
}

GainSpread gain_spread(std::span<const float> gains) {
    if (gains.empty()) {
        return {};
    }
    std::vector<float> sorted(gains.begin(), gains.end());
    std::ranges::sort(sorted);
    const std::size_t n = sorted.size();
    const double median =
        n % 2 == 1
            ? static_cast<double>(sorted[n / 2])
            : 0.5 * (static_cast<double>(sorted[n / 2 - 1]) + static_cast<double>(sorted[n / 2]));
    return {sorted.front(), median, sorted.back()};
}

}  // namespace kinomtl::ltx2
