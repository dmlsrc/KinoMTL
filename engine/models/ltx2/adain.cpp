#include "kinomtl/ltx2/adain.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>

#include "engine/models/ltx2/kernels/adain.h"
#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

constexpr Require require("AdaIN: ");

std::string number(double value) { return std::to_string(value); }

}  // namespace

double gauge_reading(const DetailGauge& gauge, std::span<const double> means) {
    require(!gauge.full.empty() && gauge.full.size() == gauge.half.size(),
            "the gauge's two encodings hold " + std::to_string(gauge.full.size()) + " and " +
                std::to_string(gauge.half.size()) + " channel means");
    require(means.size() == gauge.full.size(),
            "the gauge reads " + std::to_string(gauge.full.size()) + " channel means, not " +
                std::to_string(means.size()));
    double along = 0.0, length = 0.0;
    for (std::size_t c = 0; c < means.size(); ++c) {
        const double direction = gauge.half[c] - gauge.full[c];
        require(std::isfinite(means[c]) && std::isfinite(direction),
                "channel " + std::to_string(c) + " has a mean that is not finite");
        along += (means[c] - gauge.full[c]) * direction;
        length += direction * direction;
    }
    require(length > 0.0, "the gauge's two encodings have the same channel means");
    return along / length;
}

std::string_view adain_guard_name(AdainGuard guard) noexcept {
    switch (guard) {
        case AdainGuard::off:
            return "off";
        case AdainGuard::warn:
            return "warn";
        case AdainGuard::retry:
            break;
    }
    return "retry";
}

std::string_view adain_limit_name(AdainChoice::Limit limit) noexcept {
    switch (limit) {
        case AdainChoice::Limit::floor:
            return "floor";
        case AdainChoice::Limit::cap:
            return "cap";
        case AdainChoice::Limit::flat:
            return "flat";
        case AdainChoice::Limit::none:
            break;
    }
    return "";
}

AdainChoice choose_adain_factor(double upscaled, double stage1, const AdainCalibration& calibration,
                                double offset) {
    const AdainCalibration& c = calibration;
    require(
        std::isfinite(upscaled) && std::isfinite(stage1),
        "the gauge's readings must be finite, not " + number(upscaled) + " and " + number(stage1));
    require(std::isfinite(c.target) && std::isfinite(offset),
            "auto's target and offset must be finite");
    require(std::isfinite(c.slope) && c.slope > 0.0,
            "auto's slope must be above 0, not " + number(c.slope));
    require(std::isfinite(c.floor) && std::isfinite(c.cap) && c.floor >= 0.0 && c.floor <= c.cap,
            "auto's floor, " + number(c.floor) + ", must be from 0 to its cap, " + number(c.cap));
    const double gap = stage1 - upscaled;
    AdainChoice choice;
    if (!(gap > 0.0)) {
        // No factor moves the start's reading up: the floor, today's default at auto's.
        choice.factor = c.floor;
        choice.limit = AdainChoice::Limit::flat;
    } else {
        // The start the target asks for, then the factor that gives that start.
        const double start = (c.target - offset) / c.slope;
        const double factor = (start - upscaled) / gap;
        choice.factor = std::clamp(factor, c.floor, c.cap);
        choice.limit = factor < c.floor ? AdainChoice::Limit::floor
                       : factor > c.cap ? AdainChoice::Limit::cap
                                        : AdainChoice::Limit::none;
    }
    choice.start = upscaled + choice.factor * gap;
    choice.predicted = offset + c.slope * choice.start;
    return choice;
}

double measured_adain_offset(const AdainCalibration& calibration, double start, double final,
                             double region) {
    return final - calibration.region_share * region - calibration.slope * start;
}

std::string adain_texture_problem(const AdainTexture& t) {
    const std::size_t count = 3 * std::size_t{adain::kTextureChannels};
    if (t.coefficients.size() != count) {
        return "it holds " + std::to_string(t.coefficients.size()) +
               " coefficients, not 384, three features of 128 channels";
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(t.coefficients[i])) {
            return "coefficient " + std::to_string(i) + " is not finite";
        }
    }
    for (const float value :
         {t.bias, t.square_scale, t.square_cap, t.logit_low, t.logit_high, t.floor, t.luma_scale,
          t.ramp_low, t.ramp_high, t.support_low, t.support_high}) {
        if (!std::isfinite(value)) {
            return "a constant is not finite";
        }
    }
    if (!(t.logit_low < t.logit_high) || !(t.ramp_low < t.ramp_high) ||
        !(t.support_low < t.support_high)) {
        return "the logit's clamp or a ramp does not run from a lower end to a higher one";
    }
    if (!(t.floor >= 0.0f && t.floor < 1.0f) || !(t.luma_scale > 0.0f) ||
        !(t.square_scale > 0.0f) || !(t.square_cap > 0.0f)) {
        return "the floor is not from 0 to below 1, or the luma scale, the square's scale or its "
               "cap not above 0";
    }
    const auto window = [](std::int64_t taps) {
        return taps >= 1 && taps <= 2 * std::int64_t{adain::kMaxTextureRadius} + 1 && taps % 2 == 1;
    };
    if (!window(t.box_window) || !window(t.support_window) || !window(t.persistence_window)) {
        return "a window is not an odd number of tokens from 1 to 7";
    }
    if (!(t.texture_cap >= 1.0 && t.texture_cap <= 4.0) ||
        !(t.background_auto_cap >= 1.0 && t.background_auto_cap <= 4.0)) {
        return "a cap is not from 1 to 4";
    }
    return {};
}

std::string_view adain_background_name(AdainBackground background) noexcept {
    switch (background) {
        case AdainBackground::draft:
            return "draft";
        case AdainBackground::automatic:
            return "auto";
        case AdainBackground::factor:
            break;
    }
    return "factor";
}

std::string_view adain_fallback_name(AdainFallback fallback) noexcept {
    return fallback == AdainFallback::off ? "off" : "auto";
}

std::string_view anchored_decision_name(AnchoredPlan::Decision decision) noexcept {
    switch (decision) {
        case AnchoredPlan::Decision::fallback:
            return "fallback";
        case AnchoredPlan::Decision::flat:
            return "flat";
        case AnchoredPlan::Decision::background:
            return "background";
        case AnchoredPlan::Decision::pushed:
            break;
    }
    return "pushed";
}

AnchoredPlan plan_anchored(double upscaled, double stage1, const AdainCalibration& calibration,
                           double offset, const AdainAnchored& anchored) {
    require(std::isfinite(anchored.detail) && anchored.detail >= 0.0,
            "anchored's detail must be finite and at least 0, not " + number(anchored.detail));
    AnchoredPlan plan;
    plan.choice = choose_adain_factor(upscaled, stage1, calibration, offset);
    switch (anchored.background) {
        case AdainBackground::draft:
            plan.background = 1.0;
            break;
        case AdainBackground::automatic:
            plan.background = std::min(plan.choice.factor, anchored.texture.background_auto_cap);
            break;
        case AdainBackground::factor:
            plan.background = anchored.background_factor;
            break;
    }
    const double gap = stage1 - upscaled;
    if (plan.choice.limit == AdainChoice::Limit::floor &&
        anchored.fallback == AdainFallback::automatic) {
        plan.decision = AnchoredPlan::Decision::fallback;
        plan.factor = plan.choice.factor;
        return plan;
    }
    plan.factor = plan.background;
    if (!(gap > 0.0)) {
        plan.decision = AnchoredPlan::Decision::flat;
        return plan;
    }
    plan.texture = std::min(anchored.texture.texture_cap, 1.0 + anchored.detail / gap);
    plan.decision = *plan.texture > plan.background ? AnchoredPlan::Decision::pushed
                                                    : AnchoredPlan::Decision::background;
    return plan;
}

AnchoredForecast anchored_forecast(double start, const AdainCalibration& calibration, double offset,
                                   const AdainAnchored& anchored) {
    require(std::isfinite(start) && std::isfinite(offset) && std::isfinite(calibration.slope),
            "the anchored start's reading, the offset and the slope must be finite");
    AnchoredForecast forecast;
    forecast.final = offset + calibration.slope * start;
    forecast.falls_back = anchored.fallback == AdainFallback::automatic &&
                          calibration.warning_level.has_value() &&
                          forecast.final > *calibration.warning_level;
    return forecast;
}

}  // namespace kinomtl::ltx2
