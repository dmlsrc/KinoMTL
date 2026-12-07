// Stage 2's AdaIN over a run's chunks (GenerateRequest::adain, kinomtl/ltx2/adain.hpp): the
// statistics of each chunk's upscaled latent and stage-1 latent; the gauge's readings of the two,
// pooled over the chunks; one shared push for the clip, given, auto's from those readings, or a
// retry's; each chunk restyled at it toward its own stage-1 latent, its region levels within the
// chunk; or anchored, one plan for the clip from those readings (plan_anchored), each chunk's
// tokens at their own factors from the chunk's own texture map, whose gate is the clip's; the
// final latent's reading; and the guard's verdict on it.
#pragma once

#include <optional>
#include <span>
#include <string>
#include <vector>

#include "engine/models/ltx2/latent_adain.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/ltx2/adain.hpp"
#include "kinomtl/ltx2/report.hpp"

namespace kinomtl::ltx2 {

// Refuses a request outside its ranges, and auto or a guard without a gauge, before any GPU work.
// Throws kinomtl::Error.
void check_adain_request(const AdainRequest& request);

// What the warning of a final past the guard's level advises after an anchored restyle, by what
// the restyle applied (`anchored`, AdainReport::anchored) at `factor`: after a fallback, that the
// run restyled as ordinary auto, at its floor for the floor's, whose push no anchored option
// changes; after a map, that a lower --adain-detail or --adain-background lowers it; after one
// factor of anchored's own, that a lower --adain-background does.
std::string anchored_guard_advice(const AdainReport::Anchored& anchored, double factor);

class AdainStage {
   public:
    // A chunk's latents: its upscaled latent, restyled in place, on `grid`; and the stage-1
    // latent it was upscaled from, half each side. For a chunk of a chunked run, also its stage-1
    // latent with the clip's frames beside it that the anchored map's persistence reads, the frame
    // before the chunk and the frame after it where the clip has them, `context` saying how many
    // of each: the chunk's gate is then the clip's on every frame. Empty, with no context, the
    // chunk's stage-1 latent alone, as the clip's in a run of one pass.
    struct Chunk {
        runtime::TensorView upscaled;
        runtime::TensorView stage1;
        AdainGrid grid;
        runtime::TensorView context_stage1 = {};
        MapContext context = {};
    };

    // Builds the restyle's pipelines (LatentAdain). `request` is kept by reference. Throws as
    // check_adain_request does.
    AdainStage(runtime::Gpu& gpu, const AdainRequest& request);

    // Measures every chunk, then restyles each at one shared push when the request restyles:
    // `factor` when given, a retry's; else auto's, choose_adain_factor from the pooled readings
    // with `offset`; else the request's. A request that only reads the gauge measures the channel
    // means alone (LatentAdain::measure_means), so a chunk of one token or with a flat channel
    // reads, and its report has no scales. An anchored request takes plan_anchored's plan from the
    // pooled readings with `offset`: a uniform restyle at its factor, the same as a restyle given
    // that factor, its start read from the statistics as auto's is; or for a plan that pushes
    // texture each chunk's factor map (LatentAdain::factor_map, from the chunk's context when it
    // gives one) and the restyle at it, its start measured from the restyled chunks' channel
    // means, pooled. Either start is forecast on auto's line (anchored_forecast), and one past the
    // warning level restyles as auto when the fallback is on. Fills `report`'s factor, parts,
    // statistics, gauge (with the final predicted from `offset`), limit and anchored record, and
    // returns the notices a run shows: auto held at its floor, its cap, or by a stage-1 latent
    // that reads no higher than the upscaled one; an anchored plan that pushes no texture, or
    // pushes it past auto's floor; a start forecast past the warning level. Throws as LatentAdain
    // does.
    std::vector<std::string> restyle(std::span<const Chunk> chunks, std::optional<double> factor,
                                     double offset, AdainReport& report);

    // The gauge's reading of `latent`, dense F16 [tokens, channels]: its channel means, measured
    // on the GPU and read back, projected. Throws kinomtl::Error without a gauge.
    double read(const runtime::TensorView& latent);

    // The guard's verdict on a final that read `final` after a restyle that filled `report`: the
    // warning level as it applies, the calibration's raised by the region levels' share, unset
    // when the calibration has none; whether the final read past it; and for a guard that
    // retries, the shared push a retry runs at, auto's factor for the target from the offset the
    // measured final gives, when it is lower than the push that ran, else none.
    struct Verdict {
        std::optional<double> level;
        bool past = false;
        std::optional<double> retry;
        double offset = 0.0;  // the measured final's
    };
    Verdict judge(const AdainReport& report, double final) const;

   private:
    const AdainRequest& request_;
    LatentAdain adain_;
};

}  // namespace kinomtl::ltx2
