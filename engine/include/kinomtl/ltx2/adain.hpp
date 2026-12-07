// Stage 2's AdaIN as a run asks for it (GenerateRequest::adain), and the overdrive gauge it reads.
//
// AdaIN restyles the upscaled latent toward the stage-1 latent it was upscaled from, in three
// parts that each take a strength of their own: the shared push, which moves every channel's level
// by its factor times the gap between the two latents' channel means, the part that sharpens and,
// past a level the draft sets, grids on smooth surfaces after a one-step refine; the spread, which
// scales each channel's deviation toward the stage-1 latent's; and the region levels, which move
// each window's level toward the stage-1 latent's there, less that correction's mean over the
// clip, for regional contrast. The shared push's factor is given, or picked per run at auto.
//
// The overdrive gauge reads how much detail per token a latent's channel levels claim: its channel
// means projected on the direction from a natural full-size picture's encoding to the same
// picture's half-size encoding, scaled so that the full-size picture reads 0 and the half-size one
// 1. Auto picks the factor whose final it predicts at a target reading; the guard reads the final
// latent against a warning level.
//
// Anchored AdaIN gives each token a factor of its own instead of one shared push: tokens where the
// stage-1 latent holds persistent texture, by a frozen estimate of its decoded fine detail from
// the latent alone that persists into the neighboring latent frames, take the factor that pushes
// the stage-1 latent's level a given distance up the gauge, and every other token a background
// factor, by default the stage-1 latent's own levels, factor 1. Unless the run asks otherwise, it
// falls back to restyling as auto does where auto is the safer start: a stage-1 latent that
// already reads past auto's target at factor 1, or an anchored start whose forecast final reads
// past the refine's warning level.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kinomtl::ltx2 {

// The gauge's scale: the per-channel means of two encodings of one natural picture, `full` at its
// size and `half` shrunk to half its size. A latent whose channel means are m reads
// (m - full) . r / (r . r), r = half - full.
struct DetailGauge {
    std::vector<double> full;
    std::vector<double> half;
};

// The reading of the channel means `means` on `gauge`. Throws kinomtl::Error for a gauge whose two
// encodings differ in length or are the same, means of another length, or a value that is not
// finite.
double gauge_reading(const DetailGauge& gauge, std::span<const double> means);

// What the guard does when the final latent reads past its warning level: nothing, a warning, or
// stage 2 once more at a lower shared push.
enum class AdainGuard : std::uint8_t { off, warn, retry };

// "off", "warn" or "retry", as --adain-guard spells them.
std::string_view adain_guard_name(AdainGuard guard) noexcept;

// The numbers auto and the guard read for the refine a run runs, from the configuration's
// calibration: the reading auto aims the final at, and a retry too; the final's predicted reading,
// offset + slope x the start's reading; the factors auto picks between; the reading past which the
// guard acts, none when none is known; the share of the final's reading each unit of region
// strength adds, which raises the warning level and which a measured offset leaves out; and why
// the warning level is provisional for the run, which the guard's warnings name, empty when it
// was measured for it.
struct AdainCalibration {
    double target = 0.6;
    double slope = 0.68;
    double offset = 0.10;
    double floor = 1.0;
    double cap = 4.0;
    std::optional<double> warning_level;
    double region_share = 0.0;
    std::string provisional;
};

// Anchored AdaIN's texture estimate and gate, frozen constants the configuration's calibration
// carries with their provenance. The estimate predicts each stage-1 token's decoded fine-luma
// energy from the stage-1 latent alone: per channel the features x, square_scale x min(x^2,
// square_cap), and the distance of x from its mean over the box_window square of tokens around
// the token within its latent frame, its coordinates held to the frame's edges; against
// `coefficients`, the 128 channels' first features, then their second, then their third, plus
// `bias`, a logit clamped to [logit_low, logit_high]; the energy exp(logit) - floor, clamped to [0,
// 1]. Upsampled to the upscaled latent's grid (bilinear at 2x, half-pixel centers, edges held),
// q = smoothstep(luma_scale x energy, ramp_low, ramp_high), and the spatial support q times the
// smoothstep of q's mean over the support_window square from support_low to support_high. The
// gate is the support, at most the largest support over the persistence_window square around the
// token in each neighboring latent frame that exists. texture_cap holds the texture's factor;
// background_auto_cap holds auto's factor where the background takes it.
struct AdainTexture {
    std::vector<float> coefficients;
    float bias = 0.0f;
    float square_scale = 0.5f;
    float square_cap = 16.0f;
    std::int64_t box_window = 3;
    float logit_low = -9.0f;
    float logit_high = 0.0f;
    float floor = 0.003f;
    float luma_scale = 255.0f;
    float ramp_low = 4.0f;
    float ramp_high = 8.0f;
    std::int64_t support_window = 3;
    float support_low = 0.25f;
    float support_high = 0.70f;
    std::int64_t persistence_window = 3;
    double texture_cap = 4.0;
    double background_auto_cap = 2.0;
};

// What keeps `texture` from being an estimate and gate the kernels take, empty when nothing does:
// 384 finite coefficients, three features of 128 channels; finite constants, the logit's clamp and
// each ramp running from a lower end to a higher one, a floor from 0 to below 1, a positive luma
// scale, square scale and square cap; each window an odd number of tokens from 1 to 7; and both
// caps from 1 to 4.
std::string adain_texture_problem(const AdainTexture& texture);

// The factor anchored AdaIN gives the tokens outside persistent texture: `draft`, 1, the stage-1
// latent's own levels; `automatic`, auto's factor for the run, at most the texture estimate's
// background_auto_cap; or `factor`, one given.
enum class AdainBackground : std::uint8_t { draft, automatic, factor };

// "draft", "auto" or "factor", as the records name them.
std::string_view adain_background_name(AdainBackground background) noexcept;

// Where anchored AdaIN falls back to ordinary auto, the safer start: `automatic`, restyling as auto
// does where auto's factor for the run is held at its floor (a stage-1 latent that already reads
// past auto's target at factor 1) and where the anchored start forecasts a final past the refine's
// warning level; or `off`, never.
enum class AdainFallback : std::uint8_t { automatic, off };

// "auto" or "off", as --adain-fallback spells them.
std::string_view adain_fallback_name(AdainFallback fallback) noexcept;

// Anchored AdaIN as a request asks for it: how far above the stage-1 latent's own level its
// persistent texture is pushed, in gauge units, from 0 to 2; the background, with its factor for
// AdainBackground::factor, from 0 to 4; the fallback to auto; and the texture estimate.
struct AdainAnchored {
    double detail = 0.75;
    AdainBackground background = AdainBackground::draft;
    double background_factor = 1.0;
    AdainFallback fallback = AdainFallback::automatic;
    AdainTexture texture;
};

struct AdainRequest {
    // The shared push: at auto, the factor choose_adain_factor picks from the gauge's readings of
    // the upscaled latent and the stage-1 latent; else `factor`, from 0 to 4. Anchored (below),
    // each token's own factor, `automatic` and `factor` left at false and 0.
    bool automatic = false;
    double factor = 0.0;
    // The spread's factor, from 0 to 4; unset, the shared push's, as AdaIN's lerp blends both.
    std::optional<double> spread;
    // The region levels' strength, from 0 to 4, 0 for none, and their window, an odd number of
    // tokens from 3 to 15 square within each latent frame.
    double region = 0.0;
    std::int64_t region_window = 5;
    AdainGuard guard = AdainGuard::off;
    // The gauge, which auto and a guard other than off need; without one, nothing is read.
    std::optional<DetailGauge> gauge;
    AdainCalibration calibration;
    // Anchored AdaIN (plan_anchored): each token's own factor in place of one shared push, the
    // spread following each token's factor and the guard never retrying. Last, after the fields a
    // caller may give in order, so that a positional initializer keeps its meaning.
    std::optional<AdainAnchored> anchored;

    // Whether the request restyles: auto, anchored, or a shared push, a spread or a region
    // strength above 0. A request that does not leaves the upscaled latent as it is, as factor 0
    // always has.
    bool restyles() const noexcept {
        return automatic || anchored.has_value() || factor > 0.0 || spread.value_or(0.0) > 0.0 ||
               region > 0.0;
    }
};

// What auto picks: the factor, the start's reading at it, and the final's predicted reading; and
// whether the floor or the cap held it, or `flat`, a stage-1 latent that reads no higher than the
// upscaled latent, so that no factor moves the start's reading up, which keeps the floor.
struct AdainChoice {
    enum class Limit : std::uint8_t { none, floor, cap, flat };
    double factor = 0.0;
    double start = 0.0;
    double predicted = 0.0;
    Limit limit = Limit::none;
};

// "floor", "cap", "flat", or "" for none.
std::string_view adain_limit_name(AdainChoice::Limit limit) noexcept;

// The factor that lands the final at `calibration.target`, from the gauge's readings of the
// upscaled latent and of the stage-1 latent, with `offset` in place of the calibration's when a
// measured final gives one. AdaIN's mean shift is linear in the factor, so the start reads
// upscaled + factor x (stage1 - upscaled), and the final is predicted as offset + slope x start;
// the factor is that line solved for the target, held from the calibration's floor to its cap.
// Throws kinomtl::Error for a reading that is not finite, a slope that is not above 0, or a floor
// above the cap.
AdainChoice choose_adain_factor(double upscaled, double stage1, const AdainCalibration& calibration,
                                double offset);

// The offset a measured final gives, for a start that read `start` and a final that read `final`
// with region levels at `region`: final - region_share x region - slope x start.
double measured_adain_offset(const AdainCalibration& calibration, double start, double final,
                             double region);

// What anchored AdaIN does over a clip before its map, from the gauge's readings of the upscaled
// latent and of the stage-1 latent: auto's choice for the run, choose_adain_factor with
// `calibration` and `offset`, which the fallback and an automatic background read; the
// background's factor; and the decision:
// - fallback: auto is held at its floor and the run falls back to auto, so every token takes
//   auto's factor, as an --adain auto run restyles;
// - flat: the stage-1 latent reads no higher than the upscaled one, so no factor raises the
//   start's reading, and every token takes the background's;
// - background: the texture's factor, 1 + detail / (stage1 - upscaled) at most texture_cap, the
//   one whose uniform push would start the clip `detail` above the stage-1 latent's own level, is
//   no higher than the background's, which every token takes;
// - pushed: each token takes the background's factor plus its gate times the texture's less it,
//   unless the start that gives forecasts a final past the warning level (anchored_forecast).
// `factor` is every token's for the first three, the background's for pushed; `texture` the
// texture's factor where the decision computes it, background and pushed.
struct AnchoredPlan {
    enum class Decision : std::uint8_t { pushed, fallback, flat, background };
    Decision decision = Decision::pushed;
    AdainChoice choice;
    double background = 1.0;
    std::optional<double> texture;
    double factor = 1.0;
};

// "pushed", "fallback", "flat" or "background", as the records name them.
std::string_view anchored_decision_name(AnchoredPlan::Decision decision) noexcept;

// The plan for readings `upscaled` and `stage1`. Throws as choose_adain_factor does, and
// kinomtl::Error for a detail that is not finite and at least 0.
AnchoredPlan plan_anchored(double upscaled, double stage1, const AdainCalibration& calibration,
                           double offset, const AdainAnchored& anchored);

// The forecast of a pushed plan's start, which read `start` on the gauge: the final auto's line
// predicts from it, offset + slope x start, with the `offset` auto takes for the run; and whether
// the run falls back to auto for it: the fallback automatic, a calibration with a warning level,
// and the forecast above that level (the region levels raise the forecast and the guard's level
// alike, so they leave the comparison as it is).
struct AnchoredForecast {
    double final = 0.0;
    bool falls_back = false;
};
AnchoredForecast anchored_forecast(double start, const AdainCalibration& calibration, double offset,
                                   const AdainAnchored& anchored);

}  // namespace kinomtl::ltx2
