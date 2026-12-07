// An LTX-2 run's request as the command makes it from its options: what the run takes before it
// starts, the request it makes, and the sidecars its flags select.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "config/ltx2/options.hpp"
#include "config/output_paths.hpp"
#include "kinomtl/leftovers.hpp"
#include "kinomtl/ltx2/generate.hpp"
#include "kinomtl/ltx2/hdr_recipe.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/ltx2/refiner.hpp"

namespace kinomtl::runner::ltx2 {

// The refiner's files, for a run that runs its stage: its transformer, and, when its text is
// the recipe's encoding, the recipe's text files and the prompt it encodes.
struct RefinerAdmitted {
    std::optional<kinomtl::ltx2::RefinerFiles> files;
    std::optional<kinomtl::ltx2::RefinerTextFiles> text;
    std::optional<std::string> prompt;
};

// What a run takes before it starts.
struct Admitted {
    std::optional<std::string> prompt;       // the prompt it encodes, if any
    std::vector<std::int64_t> image_frames;  // each image condition's frame
    bool decode_restart = false;
    bool stage2_restart = false;
    bool audio_restart = false;   // the saved run's video held, its audio generated again
    bool video_restart = false;   // the saved run's audio held, a video generated to it
    bool media_sidecars = false;  // the media conditioning stations it writes
    // An HDR conversion's recipe, once the model files name the generation
    // (config::ltx2::resolve_conversion).
    std::optional<kinomtl::ltx2::HdrConversion> conversion;
    // The refiner's files and prompt, for a run that runs its stage.
    RefinerAdmitted refiner;
};

// The request the options, the admitted prompt and images and the model files make. Its text
// encoder, the model files', encodes the run's prompt, and each chunk prompt that the run's text
// station holds no encoding of, which the engine tells when it reads the station: a run with chunk
// prompts takes it beside a text station too, but a decode restart, which encodes nothing. The
// engine refuses a chunk prompt it must encode when the model files hold no text encoder.
kinomtl::ltx2::GenerateRequest request_for(const config::ltx2::GenerateOptions& options,
                                           const kinomtl::ltx2::ModelFiles& files,
                                           const Admitted& admitted, Leftovers* leftovers);

// The sidecars the flags select, in the request: what the stage writes, a decode restart again the
// latents it read. Media conditioning is saved in the stages that encode it. A video restart
// re-encodes stage 1's media. A stage-2 restart encodes only stage 2's media.
void select_sidecars(kinomtl::ltx2::GenerateRequest& request,
                     const config::ltx2::GenerateOptions& options,
                     const config::OutputBundle& bundle, const Admitted& admitted);

}  // namespace kinomtl::runner::ltx2
