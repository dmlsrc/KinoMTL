// LTX's temporal coherence: Enhance-A-Video's gain on the video self-attention (Luo et al.,
// "Enhance-A-Video: Better Generated Video for Free", arXiv 2502.07508). In every block of a step
// that takes it, the softmax over latent frames of each frame's query against the keys at the same
// grid position, after their norm and RoPE, gives the mean weight a frame puts on the others,
// within a window of n latent frames: the W of the window centered on it, the W on its inner side
// near an end of the clip, or the whole clip when it has fewer than W. Its mean over the stage's
// grid, every head and every frame, is the cross-frame intensity (CFI), and the block's
// self-attention output is multiplied by max(1, (tau + n) x CFI) before it joins the residual
// stream. The window keeps the measure local on long clips, where frames attend mostly near
// themselves; the whole clip is the paper's own form. The result is steadier and a little softer,
// and including the first steps of a draft can change the take.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "kinomtl/ltx2/sigma_window.hpp"

namespace kinomtl::ltx2 {

// What the gain does to the conditioning tokens' attention output, every video token whose denoise
// mask is below 1: an anchored first frame, appended condition blocks, an HDR conversion's
// reference, a reference image and a chunk's carried frames. scale: as the generated tokens'; keep:
// left as it is. Generated keyframe slots are generated content, always scaled. The measure is the
// same either way: the stage's grid, an anchored frame and carried frames among it.
enum class CoherenceConditions : std::uint8_t { scale, keep };

// "scale" or "keep".
std::string_view coherence_conditions_name(CoherenceConditions conditions) noexcept;
std::optional<CoherenceConditions> parse_coherence_conditions(std::string_view name) noexcept;

// A stage's coherence: its strength, tau, 0 for none; and its sigma window, the bands of noise
// levels its steps take it at, each band's value a tau in place of the strength (sigma_window.hpp),
// empty for every step.
struct StageCoherence {
    double strength = 0.0;
    std::vector<SigmaBand> sigma_window;

    // tau at each step of `sigmas`, the stage's schedule (step_values): 0 for a step that runs
    // without the gain.
    std::vector<double> step_taus(std::span<const float> sigmas) const;
    bool operator==(const StageCoherence&) const = default;
};

// The default window, in latent frames: about 3 s of video.
inline constexpr std::int64_t kCoherenceFrames = 9;

// A run's coherence: each stage's, the window, and the conditioning tokens' treatment.
struct CoherenceRequest {
    StageCoherence stage1;
    StageCoherence stage2;
    // The window in latent frames, odd from 3; 0 for the whole clip, W then its frames.
    std::int64_t frames = kCoherenceFrames;
    CoherenceConditions conditions = CoherenceConditions::scale;

    const StageCoherence& stage(int stage) const;
    bool operator==(const CoherenceRequest&) const = default;
};

// Whether the GPU can take `tau` with a window of `frames` latent frames: tau, and tau plus the
// frames, finite in FP32, as the gain's (tau + n) x CFI narrows them. The window of the whole clip
// is 0 frames here; a clip's own frames cannot push past FP32 a tau that fits.
bool coherence_tau_fits(double tau, std::int64_t frames) noexcept;

// Refuses a request no run can take: a strength or a band's tau that is not finite or is below 0,
// a band whose levels are not from 0 to 1 or whose low end is above its high, a window that is
// neither odd from 3 nor 0; a stage whose strength is above 0 with a window that holds no level a
// step of its schedule starts from, `stage1` or `stage2`, each empty for a stage the run does not
// denoise; and a step's tau over that schedule that the GPU cannot take (coherence_tau_fits).
void check_coherence_request(const CoherenceRequest& request, std::span<const float> stage1,
                             std::span<const float> stage2);

// The least, median and largest of a step's gains, one a block; the median of an even count the
// mean of its middle two. All 1 for none.
struct GainSpread {
    double least = 1.0;
    double median = 1.0;
    double largest = 1.0;
};
GainSpread gain_spread(std::span<const float> gains);

}  // namespace kinomtl::ltx2
