// The overdrive gauge and auto's arithmetic (kinomtl/ltx2/adain.hpp), on the CPU. The gauge reads
// the full-size encoding's means 0 and the half-size one's 1, halfway between them 0.5, and a
// latent off the direction by its projection alone; it refuses means of another length, two
// encodings of different lengths or the same means, and a mean that is not finite. Auto's factor
// is the line through the readings solved for the target: the start it gives, and the final
// predicted from it at the offset, land the target; the floor and the cap hold it and say so, and a
// stage-1 latent that reads no higher than the upscaled one keeps the floor, flat. A measured
// final's offset, its region levels' share left out, puts a run at that start back on its final,
// and the factor auto then picks for its target from that offset. Refusals of a slope that is not
// above 0, a floor above the cap and readings that are not finite. A request restyles at auto, a
// factor, a spread or a region strength above 0, and only then. The names the records use.
#include <cmath>
#include <limits>
#include <vector>

#include "kinomtl/ltx2/adain.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

constexpr double kNear = 1e-12;

bool near(double a, double b) { return std::fabs(a - b) <= kNear * (1.0 + std::fabs(b)); }

ltx2::DetailGauge gauge() {
    ltx2::DetailGauge g{std::vector<double>(128), std::vector<double>(128)};
    for (std::size_t c = 0; c < 128; ++c) {
        g.full[c] = 0.01 * static_cast<double>(c % 11) - 0.05;
        g.half[c] = g.full[c] + 0.03 * static_cast<double>(static_cast<int>(c % 7) - 3) + 0.002;
    }
    return g;
}

void check_reading() {
    const ltx2::DetailGauge g = gauge();
    std::vector<double> halfway(128), off(128);
    double length = 0.0;
    for (std::size_t c = 0; c < 128; ++c) {
        halfway[c] = 0.5 * (g.full[c] + g.half[c]);
        length += (g.half[c] - g.full[c]) * (g.half[c] - g.full[c]);
    }
    // A latent at the full-size encoding plus a vector across the direction plus 0.25 along it.
    double across_dot = 0.0;
    std::vector<double> across(128);
    for (std::size_t c = 0; c < 128; ++c) {
        across[c] = c % 2 == 0 ? 0.3 : -0.3;
        across_dot += across[c] * (g.half[c] - g.full[c]);
    }
    for (std::size_t c = 0; c < 128; ++c) {
        const double direction = g.half[c] - g.full[c];
        off[c] = g.full[c] + across[c] - across_dot / length * direction + 0.25 * direction;
    }
    KINOMTL_EXPECT(
        near(ltx2::gauge_reading(g, g.full), 0.0) && near(ltx2::gauge_reading(g, g.half), 1.0) &&
            near(ltx2::gauge_reading(g, halfway), 0.5) && near(ltx2::gauge_reading(g, off), 0.25),
        "the gauge reads the full-size encoding 0, the half-size one 1, and a latent "
        "by its projection on their direction");
    test::expect_refused([&] { ltx2::gauge_reading(g, std::vector<double>(64)); },
                         "means of another length", "the gauge reads 128 channel means, not 64");
    test::expect_refused([&] { ltx2::gauge_reading({g.full, std::vector<double>(64)}, g.full); },
                         "two encodings of different lengths",
                         "the gauge's two encodings hold 128 and 64");
    test::expect_refused([&] { ltx2::gauge_reading({g.full, g.full}, g.full); },
                         "two encodings with the same means", "the same channel means");
    std::vector<double> broken = g.full;
    broken[9] = std::numeric_limits<double>::quiet_NaN();
    test::expect_refused([&] { ltx2::gauge_reading(g, broken); }, "a mean that is not finite",
                         "channel 9 has a mean that is not finite");
}

void check_choice() {
    const ltx2::AdainCalibration c{
        .target = 0.6, .slope = 0.68, .offset = 0.10, .floor = 1.0, .cap = 4.0};
    // Upscaled -0.61, stage 1 0.19: the start reads -0.61 + 0.80 per unit of factor.
    const ltx2::AdainChoice choice = ltx2::choose_adain_factor(-0.61, 0.19, c, 0.10);
    const double start = (0.6 - 0.10) / 0.68;
    KINOMTL_EXPECT(near(choice.factor, (start + 0.61) / 0.80) && near(choice.start, start) &&
                       near(choice.predicted, 0.6) &&
                       choice.limit == ltx2::AdainChoice::Limit::none,
                   "auto solves the line for the target: its start predicts the target exactly");
    // A take that reads high at the floor: the restaurant's 30 s, 0.73 predicted at AdaIN 1.
    const ltx2::AdainChoice floor = ltx2::choose_adain_factor(0.13, 0.71, c, 0.24);
    KINOMTL_EXPECT(floor.factor == 1.0 && floor.limit == ltx2::AdainChoice::Limit::floor &&
                       near(floor.start, 0.71) && near(floor.predicted, 0.24 + 0.68 * 0.71) &&
                       floor.predicted > 0.6,
                   "auto never picks below its floor, and says the floor held it");
    const ltx2::AdainChoice cap = ltx2::choose_adain_factor(-0.61, -0.55, c, 0.10);
    KINOMTL_EXPECT(
        cap.factor == 4.0 && cap.limit == ltx2::AdainChoice::Limit::cap && cap.predicted < 0.6,
        "auto stops at its cap below its target");
    const ltx2::AdainChoice flat = ltx2::choose_adain_factor(0.2, 0.2, c, 0.10);
    KINOMTL_EXPECT(
        flat.factor == 1.0 && flat.limit == ltx2::AdainChoice::Limit::flat &&
            ltx2::choose_adain_factor(0.3, 0.1, c, 0.10).limit == ltx2::AdainChoice::Limit::flat,
        "a stage-1 latent that reads no higher than the upscaled one keeps the floor");
    // A first run picked with the refine's offset lands at 0.80 for a target of 0.6, so its offset
    // was 0.30; the measured offset puts that start back on that final, and the factor auto then
    // picks lands the target.
    const double measured = ltx2::measured_adain_offset(c, choice.start, 0.80, 0.0);
    const ltx2::AdainChoice again = ltx2::choose_adain_factor(-0.61, 0.19, c, measured);
    KINOMTL_EXPECT(near(measured + 0.68 * choice.start, 0.80) && near(again.predicted, 0.6) &&
                       again.factor < choice.factor,
                   "a measured final's offset predicts its own final, and a lower push for the "
                   "target");
    ltx2::AdainCalibration shared = c;
    shared.region_share = 0.11;
    KINOMTL_EXPECT(near(ltx2::measured_adain_offset(shared, 1.0, 0.90, 2.0), 0.90 - 0.22 - 0.68),
                   "a measured offset leaves out the region levels' share of the final");
    ltx2::AdainCalibration bad = c;
    bad.slope = 0.0;
    test::expect_refused([&] { ltx2::choose_adain_factor(0.0, 1.0, bad, 0.1); }, "a slope of 0",
                         "auto's slope must be above 0");
    bad = c;
    bad.floor = 3.0;
    bad.cap = 2.0;
    test::expect_refused([&] { ltx2::choose_adain_factor(0.0, 1.0, bad, 0.1); },
                         "a floor above the cap",
                         "auto's floor, 3.000000, must be from 0 to its cap");
    test::expect_refused(
        [&] { ltx2::choose_adain_factor(std::numeric_limits<double>::infinity(), 1.0, c, 0.1); },
        "a reading that is not finite", "the gauge's readings must be finite");
}

void check_request_and_names() {
    ltx2::AdainRequest request;
    const bool none = !request.restyles();
    request.factor = 1.0;
    const bool factor = request.restyles();
    request = {};
    request.automatic = true;
    const bool automatic = request.restyles();
    request = {};
    request.spread = 2.0;
    const bool spread = request.restyles();
    request = {};
    request.spread = 0.0;
    const bool zero_spread = !request.restyles();
    request = {};
    request.region = 0.5;
    const bool region = request.restyles();
    KINOMTL_EXPECT(none && factor && automatic && spread && zero_spread && region,
                   "a request restyles at auto, a factor, a spread or a region strength above 0");
    KINOMTL_EXPECT(ltx2::adain_guard_name(ltx2::AdainGuard::off) == "off" &&
                       ltx2::adain_guard_name(ltx2::AdainGuard::warn) == "warn" &&
                       ltx2::adain_guard_name(ltx2::AdainGuard::retry) == "retry" &&
                       ltx2::adain_limit_name(ltx2::AdainChoice::Limit::none).empty() &&
                       ltx2::adain_limit_name(ltx2::AdainChoice::Limit::floor) == "floor" &&
                       ltx2::adain_limit_name(ltx2::AdainChoice::Limit::cap) == "cap" &&
                       ltx2::adain_limit_name(ltx2::AdainChoice::Limit::flat) == "flat",
                   "the guard's and the limits' names, as the options and records spell them");
    request = {};
    request.anchored.emplace();
    KINOMTL_EXPECT(
        request.restyles() &&
            ltx2::adain_background_name(ltx2::AdainBackground::draft) == "draft" &&
            ltx2::adain_background_name(ltx2::AdainBackground::automatic) == "auto" &&
            ltx2::adain_background_name(ltx2::AdainBackground::factor) == "factor" &&
            ltx2::adain_fallback_name(ltx2::AdainFallback::automatic) == "auto" &&
            ltx2::adain_fallback_name(ltx2::AdainFallback::off) == "off" &&
            ltx2::anchored_decision_name(ltx2::AnchoredPlan::Decision::pushed) == "pushed" &&
            ltx2::anchored_decision_name(ltx2::AnchoredPlan::Decision::fallback) == "fallback" &&
            ltx2::anchored_decision_name(ltx2::AnchoredPlan::Decision::flat) == "flat" &&
            ltx2::anchored_decision_name(ltx2::AnchoredPlan::Decision::background) == "background",
        "an anchored request restyles; anchored's names, as the options and records "
        "spell them");
}

// Anchored's plan from the readings: the texture's factor pushes a uniform start `detail` above
// the stage-1 latent's own level, at most texture_cap; the background draft, auto's factor at most
// background_auto_cap, or a factor; auto at its floor falls back, and with the fallback off the
// map applies; a stage-1 latent no higher than the upscaled one, flat; a texture factor no higher
// than the background's, the background. The forecast of a map's start, auto's line from it, falls
// back past the warning level only with the fallback automatic and a level to compare.
void check_anchored_plan() {
    const ltx2::AdainCalibration c{.target = 0.6,
                                   .slope = 0.68,
                                   .offset = 0.10,
                                   .floor = 1.0,
                                   .cap = 4.0,
                                   .warning_level = 0.85};
    ltx2::AdainAnchored anchored;
    // The walking take's readings: upscaled -0.344, stage 1 0.346, auto 1.563.
    const ltx2::AnchoredPlan walk = ltx2::plan_anchored(-0.3445, 0.3464, c, 0.10, anchored);
    const double gap = 0.3464 + 0.3445;
    KINOMTL_EXPECT(walk.decision == ltx2::AnchoredPlan::Decision::pushed &&
                       walk.background == 1.0 && walk.factor == 1.0 &&
                       near(*walk.texture, 1.0 + 0.75 / gap) &&
                       near(-0.3445 + *walk.texture * gap, 0.3464 + 0.75) &&
                       walk.choice.limit == ltx2::AdainChoice::Limit::none,
                   "the texture's factor starts a uniform push 0.75 above the stage-1 latent's "
                   "own level, the rest at the draft's, factor 1");
    anchored.detail = 2.0;
    KINOMTL_EXPECT(ltx2::plan_anchored(0.0, 0.2, c, 0.10, anchored).texture == 4.0,
                   "the texture's factor stops at its cap, 4");
    anchored.detail = 0.75;
    anchored.background = ltx2::AdainBackground::automatic;
    const ltx2::AnchoredPlan capped = ltx2::plan_anchored(0.0, 0.1, c, 0.10, anchored);
    const ltx2::AnchoredPlan below = ltx2::plan_anchored(-0.3445, 0.3464, c, 0.10, anchored);
    KINOMTL_EXPECT(capped.choice.factor > 2.0 && capped.background == 2.0 &&
                       near(below.background, below.choice.factor) && below.choice.factor < 2.0,
                   "background auto takes auto's factor, at most 2");
    anchored.background = ltx2::AdainBackground::factor;
    anchored.background_factor = 3.0;
    const ltx2::AnchoredPlan background = ltx2::plan_anchored(0.0, 0.5, c, 0.10, anchored);
    KINOMTL_EXPECT(background.decision == ltx2::AnchoredPlan::Decision::background &&
                       background.factor == 3.0 && near(*background.texture, 2.5),
                   "a texture factor no higher than the background's leaves every token at the "
                   "background's");
    anchored = {};
    // The birch's: stage 1 1.468, upscaled 0.631, auto held at its floor.
    const ltx2::AnchoredPlan birch = ltx2::plan_anchored(0.6315, 1.4681, c, 0.10, anchored);
    anchored.fallback = ltx2::AdainFallback::off;
    const ltx2::AnchoredPlan pushed = ltx2::plan_anchored(0.6315, 1.4681, c, 0.10, anchored);
    KINOMTL_EXPECT(birch.decision == ltx2::AnchoredPlan::Decision::fallback &&
                       birch.factor == 1.0 && !birch.texture &&
                       birch.choice.limit == ltx2::AdainChoice::Limit::floor &&
                       pushed.decision == ltx2::AnchoredPlan::Decision::pushed &&
                       near(*pushed.texture, 1.0 + 0.75 / (1.4681 - 0.6315)),
                   "auto at its floor falls back to auto's factor; with the fallback off the map "
                   "applies");
    anchored = {};
    const ltx2::AnchoredPlan flat = ltx2::plan_anchored(0.3, 0.2, c, 0.10, anchored);
    KINOMTL_EXPECT(
        flat.decision == ltx2::AnchoredPlan::Decision::flat && flat.factor == 1.0 && !flat.texture,
        "a stage-1 latent no higher than the upscaled one pushes no texture");
    // The canal lock's map start, 1.199386, forecasts 0.915582, past 0.85; the tidal inlet's
    // forecast, 0.538185, is not.
    const ltx2::AnchoredForecast canal = ltx2::anchored_forecast(1.199386, c, 0.10, anchored);
    const ltx2::AnchoredForecast tidal =
        ltx2::anchored_forecast((0.538185 - 0.10) / 0.68, c, 0.10, anchored);
    ltx2::AdainCalibration unleveled = c;
    unleveled.warning_level.reset();
    ltx2::AdainAnchored off;
    off.fallback = ltx2::AdainFallback::off;
    KINOMTL_EXPECT(near(canal.final, 0.10 + 0.68 * 1.199386) && canal.falls_back &&
                       near(tidal.final, 0.538185) && !tidal.falls_back &&
                       !ltx2::anchored_forecast(1.199386, unleveled, 0.10, anchored).falls_back &&
                       !ltx2::anchored_forecast(1.199386, c, 0.10, off).falls_back &&
                       near(ltx2::anchored_forecast(1.0, c, -0.2, anchored).final, 0.48),
                   "a map's start forecasts auto's line with the run's offset, and falls back "
                   "past the warning level, only with a level and the fallback automatic");
}

}  // namespace

int main() {
    return test::run("adain_gauge", [] {
        check_reading();
        check_choice();
        check_request_and_names();
        check_anchored_plan();
    });
}
