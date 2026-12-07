#include "engine/models/ltx2/adain_stage.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <optional>
#include <string>
#include <vector>

#include "engine/models/ltx2/kernels/adain.hpp"
#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

constexpr Require require("AdaIN: ");

bool within(double value) { return std::isfinite(value) && value >= 0.0 && value <= 4.0; }

// The notices of an anchored plan before its map: one that falls back to auto at its floor or
// pushes no texture, and one that pushes texture where auto stays at its floor, with the fallback
// off.
std::vector<std::string> anchored_notices(const AnchoredPlan& plan, const AdainReport::Gauge& gauge,
                                          const AdainRequest& request) {
    const double target = request.calibration.target;
    switch (plan.decision) {
        case AnchoredPlan::Decision::fallback:
            return {std::format(
                "AdaIN anchored falls back to auto, at its floor, factor {:g}: the stage-1 latent "
                "reads {:.2f} on the gauge, and the final is predicted to read {:.2f} at that "
                "factor, already above auto's target {:g}; a texture push repainted takes dense "
                "with texture in testing, and --adain-fallback off applies the map anyway",
                plan.factor, gauge.stage1, plan.choice.predicted, target)};
        case AnchoredPlan::Decision::flat:
            return {std::format(
                "AdaIN anchored pushes no texture: the stage-1 latent reads {:.2f} on the gauge, "
                "no higher than the upscaled latent's {:.2f}, so every token takes the "
                "background's factor {:g}",
                gauge.stage1, gauge.upscaled, plan.factor)};
        case AnchoredPlan::Decision::background:
            return {std::format(
                "AdaIN anchored pushes no texture above the background: the texture's factor "
                "{:.3g}, for --adain-detail {:g}, is no higher than the background's {:g}, which "
                "every token takes",
                *plan.texture, request.anchored->detail, plan.factor)};
        case AnchoredPlan::Decision::pushed:
            break;
    }
    if (plan.choice.limit == AdainChoice::Limit::floor) {
        return {std::format(
            "AdaIN anchored applies its map although auto stays at its floor (--adain-fallback "
            "off): the stage-1 latent reads {:.2f} on the gauge, and the final is predicted to "
            "read {:.2f} at factor {:g}, already above auto's target {:g}; a texture push "
            "repainted takes dense with texture in testing",
            gauge.stage1, plan.choice.predicted, plan.choice.factor, target)};
    }
    return {};
}

// The notice of an anchored start, its map's or its one factor's, that forecasts a final past
// the warning level: the run falls back to auto at its factor, or with the fallback off applies
// that start anyway.
std::string forecast_notice(const AnchoredPlan& plan, double start,
                            const AnchoredForecast& forecast, const AdainRequest& request) {
    const double level = *request.calibration.warning_level;
    const bool map = plan.decision == AnchoredPlan::Decision::pushed;
    const std::string own = map ? std::string("its map") : std::format("factor {:g}", plan.factor);
    if (forecast.falls_back) {
        return std::format(
            "AdaIN anchored falls back to auto, factor {:.3g}: {} reads {:.2f} on the gauge, "
            "which forecasts a final of {:.2f}, past the refine's warning level {:g}, where a "
            "one-step refine draws a fine grid on smooth surfaces; --adain-fallback off applies {} "
            "anyway",
            plan.choice.factor, map ? std::string("its map's start") : "its start at " + own, start,
            forecast.final, level, own);
    }
    return std::format(
        "AdaIN anchored applies {} although its start, reading {:.2f} on the gauge, forecasts a "
        "final of {:.2f}, past the refine's warning level {:g} (--adain-fallback off)",
        own, start, forecast.final, level);
}

}  // namespace

std::string anchored_guard_advice(const AdainReport::Anchored& anchored, double factor) {
    if (anchored.decision == "fallback") {
        return anchored.fallback_reason == "floor"
                   ? std::format(
                         "; this anchored run restyled as ordinary auto at its floor, factor {:g}, "
                         "where the stage-1 latent's own level reads this high, which no anchored "
                         "option changes",
                         factor)
                   : std::format(
                         "; this anchored run restyled as ordinary auto, factor {:.3g}, its own "
                         "start having forecast a final past the level; a lower --adain-target "
                         "lowers auto's push",
                         factor);
    }
    if (anchored.decision == "pushed") {
        return "; a lower --adain-detail or --adain-background lowers its anchored push";
    }
    return std::format("; a lower --adain-background lowers its one factor, {:g}", factor);
}

void check_adain_request(const AdainRequest& request) {
    const AdainRequest& r = request;
    require(within(r.factor),
            "the shared push's factor must be 0 to 4, not " + std::to_string(r.factor));
    require(!r.spread || within(*r.spread),
            "the spread's factor must be 0 to 4, not " + std::to_string(r.spread.value_or(0.0)));
    require(within(r.region),
            "the region strength must be 0 to 4, not " + std::to_string(r.region));
    require(r.region_window >= 3 && r.region_window <= 15 && r.region_window % 2 == 1,
            "the region window is an odd number of tokens from 3 to 15, not " +
                std::to_string(r.region_window));
    require(r.gauge.has_value() || (!r.automatic && r.guard == AdainGuard::off),
            "auto and the guard read the gauge, which the request does not give");
    if (r.anchored) {
        const AdainAnchored& a = *r.anchored;
        require(r.gauge.has_value(), "anchored reads the gauge, which the request does not give");
        require(!r.automatic,
                "anchored gives each token a factor of its own and auto one for the clip: a "
                "request asks for one of them");
        require(!r.spread,
                "anchored scales each token's whole correction by its factor, and a spread of its "
                "own would split it");
        require(r.guard != AdainGuard::retry,
                "anchored's guard warns or stays off: a retry re-picks one shared push");
        require(std::isfinite(a.detail) && a.detail >= 0.0 && a.detail <= 2.0,
                "anchored's detail must be 0 to 2, not " + std::to_string(a.detail));
        require(within(a.background_factor), "anchored's background factor must be 0 to 4, not " +
                                                 std::to_string(a.background_factor));
        const std::string problem = adain_texture_problem(a.texture);
        require(problem.empty(),
                "anchored's texture estimate is not one the kernels take: " + problem);
    }
    const AdainCalibration& c = r.calibration;
    require(std::isfinite(c.target) && std::isfinite(c.offset) && std::isfinite(c.slope) &&
                c.slope > 0.0,
            "the calibration's target, offset and slope must be finite, the slope above 0");
    require(within(c.floor) && within(c.cap) && c.floor <= c.cap,
            "auto's floor and cap must be from 0 to 4, the floor at most the cap, not " +
                std::to_string(c.floor) + " and " + std::to_string(c.cap));
    require(!c.warning_level || std::isfinite(*c.warning_level),
            "the guard's warning level must be finite");
    require(std::isfinite(c.region_share) && c.region_share >= 0.0,
            "the region levels' share must be finite and at least 0");
}

AdainStage::AdainStage(runtime::Gpu& gpu, const AdainRequest& request)
    : request_(request), adain_(gpu) {
    check_adain_request(request);
}

std::vector<std::string> AdainStage::restyle(std::span<const Chunk> chunks,
                                             std::optional<double> factor, double offset,
                                             AdainReport& report) {
    require(!chunks.empty(), "a restyle needs a chunk");
    const AdainRequest& r = request_;
    // Every chunk's statistics first, kept for its restyle; the means pooled over the chunks,
    // each chunk's weighted by its tokens. A restyle matches each channel's deviation too, which
    // takes two tokens or more and a channel that varies; a request that only reads the gauge
    // takes the channel means alone, which one token and a flat channel give.
    const bool restyles = factor.has_value() || r.restyles();
    std::vector<LatentAdain::Measured> measured;
    std::vector<LatentAdainReport> statistics;
    measured.reserve(chunks.size());
    statistics.reserve(chunks.size());
    for (const Chunk& chunk : chunks) {
        if (restyles) {
            measured.push_back(adain_.measure(chunk.upscaled, chunk.stage1));
            statistics.push_back(measured.back().report);
        } else {
            statistics.push_back(adain_.measure_means(chunk.upscaled, chunk.stage1));
        }
    }
    const std::size_t channels = statistics.front().latent_means.size();
    std::vector<double> upscaled(channels, 0.0), stage1(channels, 0.0);
    double upscaled_tokens = 0.0, stage1_tokens = 0.0;
    for (const LatentAdainReport& own : statistics) {
        const auto latent_tokens = static_cast<double>(own.latent_tokens);
        const auto reference_tokens = static_cast<double>(own.reference_tokens);
        for (std::size_t k = 0; k < channels; ++k) {
            upscaled[k] += latent_tokens * own.latent_means[k];
            stage1[k] += reference_tokens * own.reference_means[k];
        }
        upscaled_tokens += latent_tokens;
        stage1_tokens += reference_tokens;
    }
    for (std::size_t k = 0; k < channels; ++k) {
        upscaled[k] /= upscaled_tokens;
        stage1[k] /= stage1_tokens;
    }
    std::optional<AdainReport::Gauge> gauge;
    if (r.gauge) {
        gauge = AdainReport::Gauge{.upscaled = gauge_reading(*r.gauge, upscaled),
                                   .stage1 = gauge_reading(*r.gauge, stage1)};
    }

    // The shared push for the clip: a retry's, auto's, or the one given; anchored, the plan's
    // factor for every token, or the background's under its map.
    std::vector<std::string> notices;
    double push = r.factor;
    std::string limit;
    std::optional<AnchoredPlan> plan;
    require(!(factor && r.anchored), "anchored runs no retry of one shared push");
    if (factor) {
        push = *factor;
    } else if (r.anchored) {
        plan = plan_anchored(gauge->upscaled, gauge->stage1, r.calibration, offset, *r.anchored);
        push = plan->factor;
        notices = anchored_notices(*plan, *gauge, r);
    } else if (r.automatic) {
        const AdainChoice choice =
            choose_adain_factor(gauge->upscaled, gauge->stage1, r.calibration, offset);
        push = choice.factor;
        limit = adain_limit_name(choice.limit);
        const double target = r.calibration.target;
        switch (choice.limit) {
            case AdainChoice::Limit::floor:
                notices.push_back(std::format(
                    "AdaIN auto stays at its floor, factor {:g}: there the final is predicted to "
                    "read {:.2f} on the gauge, already above its target {:g}, and auto never "
                    "picks a softer push",
                    push, choice.predicted, target));
                break;
            case AdainChoice::Limit::cap:
                notices.push_back(std::format(
                    "AdaIN auto stops at its cap, factor {:g}: there the final is predicted to "
                    "read {:.2f} on the gauge, under its target {:g}",
                    push, choice.predicted, target));
                break;
            case AdainChoice::Limit::flat:
                notices.push_back(std::format(
                    "AdaIN auto keeps factor {:g}: the stage-1 latent reads {:.2f} on the gauge, "
                    "no higher than the upscaled latent's {:.2f}, so no push raises the start's "
                    "reading",
                    push, gauge->stage1, gauge->upscaled));
                break;
            case AdainChoice::Limit::none:
                break;
        }
    }
    require(within(push), "the shared push's factor must be 0 to 4, not " + std::to_string(push));

    // The statistics' report over the chunks, however they are restyled: the largest change, the
    // widest range of scales, none without a restyle, and their mean shifts' mean.
    double mean_shifts = 0.0;
    for (std::size_t chunk = 0; chunk < chunks.size(); ++chunk) {
        const LatentAdainReport& own = statistics[chunk];
        if (chunk == 0 || own.largest_mean_shift > report.largest_mean_shift) {
            report.largest_mean_shift = own.largest_mean_shift;
            report.largest_mean_shift_channel = own.largest_mean_shift_channel;
        }
        if (restyles) {
            report.smallest_scale = chunk == 0
                                        ? own.smallest_scale
                                        : std::min(*report.smallest_scale, own.smallest_scale);
            report.largest_scale =
                chunk == 0 ? own.largest_scale : std::max(*report.largest_scale, own.largest_scale);
        }
        mean_shifts += own.mean_mean_shift;
    }

    // An anchored plan that applies a start of its own (pushed: each chunk's map; background and
    // flat: one uniform factor): that start's reading, forecast on auto's line. A map's start is
    // measured, its channel means pooled over the chunks by their tokens, since it can read above
    // or below what its mean factor gives; where the fallback may still take it back to auto (the
    // fallback automatic and a warning level to forecast against), each chunk's start is restyled
    // into a buffer of its own first, through the chunk's map, and the upscaled latents stay as
    // they are until the forecast decides; otherwise each is restyled in place at once. A uniform
    // start's reading follows from the statistics, as auto's does, and each chunk is restyled in
    // place once the forecast decides, at the uniform factor or as auto restyles it.
    AdainParts parts{
        .level = static_cast<float>(push),
        .spread = r.spread ? std::optional(static_cast<float>(*r.spread)) : std::nullopt,
        .region = static_cast<float>(r.region),
        .window = r.region_window};
    std::optional<AnchoredPlan::Decision> decision;
    std::string fallback_reason;
    if (plan) {
        decision = plan->decision;
        fallback_reason = plan->decision == AnchoredPlan::Decision::fallback ? "floor" : "";
    }
    const bool textured = decision == AnchoredPlan::Decision::pushed;
    const bool own = textured || decision == AnchoredPlan::Decision::background ||
                     decision == AnchoredPlan::Decision::flat;
    const bool may_fall_back = own && r.anchored->fallback == AdainFallback::automatic &&
                               r.calibration.warning_level.has_value();
    bool mapped = textured;  // each token at its map's factor, not one push
    bool restyled = false;   // the chunks restyled in place at the start chosen
    double gate_sum = 0.0, share_sum = 0.0, full_sum = 0.0, factor_sum = 0.0, map_seconds = 0.0;
    std::optional<double> start;
    std::optional<AnchoredForecast> forecast;
    std::vector<FactorMap> maps;
    // The channel means of a chunk's start, added to `pooled` by its tokens.
    const auto add_means = [&](std::vector<double>& pooled, const std::vector<double>& means,
                               std::size_t chunk) {
        const auto tokens = static_cast<double>(statistics[chunk].latent_tokens);
        for (std::size_t k = 0; k < channels; ++k) {
            pooled[k] += tokens * means[k];
        }
    };
    // The reading of pooled channel means.
    const auto reading = [&](std::vector<double> pooled) {
        for (double& mean : pooled) {
            mean /= upscaled_tokens;
        }
        return gauge_reading(*r.gauge, pooled);
    };
    // Every chunk restyled in place at the start chosen: its map, or the one push.
    const auto restyle_chunks = [&] {
        for (std::size_t chunk = 0; chunk < chunks.size(); ++chunk) {
            const Chunk& c = chunks[chunk];
            if (mapped) {
                adain_.restyle(c.upscaled, c.stage1, measured[chunk], parts, &c.grid, maps[chunk]);
            } else {
                adain_.restyle(c.upscaled, c.stage1, measured[chunk], parts, &c.grid);
            }
        }
    };
    if (textured) {
        std::vector<double> pooled(channels, 0.0);
        for (std::size_t chunk = 0; chunk < chunks.size(); ++chunk) {
            const Chunk& c = chunks[chunk];
            const bool context = c.context != MapContext{};
            require(!context || c.context_stage1.rank != 0,
                    "a chunk's map context needs its stage-1 latent with the frames beside it");
            maps.push_back(adain_.factor_map(context ? c.context_stage1 : c.stage1, c.grid,
                                             r.anchored->texture, static_cast<float>(plan->factor),
                                             static_cast<float>(*plan->texture), c.context));
            const FactorMap& map = maps.back();
            const auto tokens = static_cast<double>(map.tokens);
            gate_sum += tokens * map.gate_mean;
            share_sum += tokens * map.gate_share;
            full_sum += tokens * map.full_share;
            factor_sum += tokens * map.mean_factor;
            map_seconds += map.gpu_seconds;
            if (may_fall_back) {
                add_means(pooled,
                          adain_.map_start_means(c.upscaled, c.stage1, measured[chunk], parts,
                                                 &c.grid, map),
                          chunk);
            } else {
                adain_.restyle(c.upscaled, c.stage1, measured[chunk], parts, &c.grid, map);
                add_means(pooled, adain_.channel_means(c.upscaled), chunk);
            }
        }
        start = reading(pooled);
    } else if (own) {
        // AdaIN's mean shift is linear in the push, and the region levels average to zero over
        // each chunk, so a uniform start's channel means are the upscaled ones moved by its factor.
        start = gauge->upscaled + plan->factor * (gauge->stage1 - gauge->upscaled);
    }
    if (own) {
        forecast = anchored_forecast(*start, r.calibration, offset, *r.anchored);
        if (r.calibration.warning_level && forecast->final > *r.calibration.warning_level) {
            // A fallback's notice says what the run does instead, in place of the plan's.
            if (forecast->falls_back) {
                notices.clear();
            }
            notices.push_back(forecast_notice(*plan, *start, *forecast, r));
        }
        restyled = textured && !may_fall_back;
        if (forecast->falls_back) {
            mapped = false;
            decision = AnchoredPlan::Decision::fallback;
            fallback_reason = "forecast";
            push = plan->choice.factor;
            parts.level = static_cast<float>(push);
            require(within(push), "auto's factor must be 0 to 4, not " + std::to_string(push));
        } else if (!restyled) {
            restyle_chunks();
            restyled = true;
        }
    }
    // Every chunk at the one push, toward its own stage-1 latent, unless its anchored start
    // restyled it; an anchored run measures that start too.
    if (restyles && !restyled) {
        restyle_chunks();
        if (plan) {
            std::vector<double> pooled(channels, 0.0);
            for (std::size_t chunk = 0; chunk < chunks.size(); ++chunk) {
                add_means(pooled, adain_.channel_means(chunks[chunk].upscaled), chunk);
            }
            if (gauge) {
                gauge->start = reading(pooled);
            }
        }
    }
    report.mean_mean_shift = mean_shifts / static_cast<double>(chunks.size());
    report.factor = !restyles ? 0.0 : mapped ? factor_sum / upscaled_tokens : push;
    report.spread = r.spread;
    report.region = r.region;
    report.region_window = r.region > 0.0 ? r.region_window : 0;
    report.automatic = r.automatic && !factor;
    report.limit = limit;
    if (gauge) {
        if (restyled && own) {
            gauge->start = *start;
        } else if (!plan) {
            // AdaIN's mean shift is linear in the shared push, and the region levels average to
            // zero over each chunk, so the start's channel means are the upscaled ones moved by
            // the push.
            gauge->start = gauge->upscaled + report.factor * (gauge->stage1 - gauge->upscaled);
        }
        gauge->predicted = offset + r.calibration.slope * gauge->start;
    }
    report.gauge = gauge;
    if (plan) {
        AdainReport::Anchored& a = report.anchored.emplace();
        a.detail = r.anchored->detail;
        a.background = std::string(adain_background_name(r.anchored->background));
        a.background_factor = plan->background;
        a.fallback = std::string(adain_fallback_name(r.anchored->fallback));
        a.decision = std::string(anchored_decision_name(*decision));
        a.fallback_reason = fallback_reason;
        a.auto_factor = plan->choice.factor;
        a.auto_limit = std::string(adain_limit_name(plan->choice.limit));
        a.texture_factor = plan->texture;
        if (textured) {
            a.gate_mean = gate_sum / upscaled_tokens;
            a.gate_share = share_sum / upscaled_tokens;
            a.gate_full_share = full_sum / upscaled_tokens;
        }
        a.anchored_start = start;
        if (forecast) {
            a.forecast = forecast->final;
        }
        a.mean_factor = report.factor;
        a.map_gpu_seconds = map_seconds;
    }
    return notices;
}

double AdainStage::read(const runtime::TensorView& latent) {
    require(request_.gauge.has_value(), "a reading needs the gauge");
    return gauge_reading(*request_.gauge, adain_.channel_means(latent));
}

AdainStage::Verdict AdainStage::judge(const AdainReport& report, double final) const {
    const AdainRequest& r = request_;
    const AdainCalibration& c = r.calibration;
    Verdict verdict;
    if (c.warning_level) {
        verdict.level = *c.warning_level + c.region_share * r.region;
        verdict.past = final > *verdict.level;
    }
    if (r.guard == AdainGuard::retry && verdict.past && report.gauge) {
        verdict.offset = measured_adain_offset(c, report.gauge->start, final, r.region);
        const AdainChoice choice =
            choose_adain_factor(report.gauge->upscaled, report.gauge->stage1, c, verdict.offset);
        // Only a lower push that moves the start's reading down is worth stage 2 again.
        if (choice.limit != AdainChoice::Limit::flat && choice.factor < report.factor - 1e-6) {
            verdict.retry = choice.factor;
        }
    }
    return verdict;
}

}  // namespace kinomtl::ltx2
