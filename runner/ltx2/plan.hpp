// An LTX-2 run's plan, shown before the run starts: its sections, its prompt and the model files it
// takes; and the outputs it plans.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "cli/progress.hpp"
#include "config/ltx2/options.hpp"
#include "config/output_paths.hpp"
#include "kinomtl/ltx2/generate.hpp"
#include "kinomtl/ltx2/hdr_recipe.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/ltx2/refiner.hpp"

namespace kinomtl::runner::ltx2 {

// Outputs by their artifact names.
using Named = std::vector<std::pair<std::string, std::filesystem::path>>;

// The execution sidecars a run writes.
struct Sidecars {
    bool run_log = false;
    bool console_log = false;
    bool effective_config = false;
};

// The path, fit, strength, and executed stage scope of an SDR token guide.
std::string reference_video_text(const kinomtl::ltx2::GenerateRequest::ReferenceVideo& reference);

// The model files a run takes, as the plan's Resources and Components sections show them; a file
// that was not found reads as missing. The text encoder when the run encodes text, the audio VAE
// when it makes audio, and an HDR conversion's IC-LoRA when `conversion` takes the one it found,
// not one an adapter given to the run declares; the refiner's transformer and its cached revision
// when the run runs the refiner's stage (`refiner`), and the files its recipe encodes its text
// with when it does (`refiner_text`).
void show_resources(cli::ProgressLog& log, const config::ltx2::GenerateOptions& options,
                    const kinomtl::ltx2::ModelFiles& files, bool text_encoder, bool audio,
                    const kinomtl::ltx2::HdrConversion* conversion,
                    const kinomtl::ltx2::RefinerFiles* refiner = nullptr,
                    const kinomtl::ltx2::RefinerTextFiles* refiner_text = nullptr);

// The warning of a run whose transformer is a Diffusers transformer folder with its pipeline's
// own connectors folder beside it, which is not read: which connectors encode its prompts instead;
// nothing for any other run.
std::optional<std::string> unread_connectors_warning(const kinomtl::ltx2::ModelFiles& files);

// The run's plan in its sections, before it starts; its frames the duration head's when
// `duration`, an automatic duration's prediction, is given; an HDR conversion's recipe from
// `conversion` when the run resolved one; the refiner's stage from `refiner` when it runs one,
// with its recipe's text files `refiner_text` when it encodes its text.
void show_plan(cli::ProgressLog& log, const config::ltx2::GenerateOptions& options,
               const kinomtl::ltx2::GenerateRequest& request,
               const kinomtl::ltx2::ModelFiles& files, const Named& planned_outputs,
               const kinomtl::ltx2::DurationReport* duration = nullptr,
               const kinomtl::ltx2::HdrConversion* conversion = nullptr,
               const kinomtl::ltx2::RefinerFiles* refiner = nullptr,
               const kinomtl::ltx2::RefinerTextFiles* refiner_text = nullptr);

// Planned or written outputs, using the artifact names found in the run record.
void show_outputs(cli::ProgressLog& log, std::string_view heading, const Named& outputs);

// The tensor stations a run writes, by their artifact names, sorted as its planned outputs list
// them.
Named stations_of(const kinomtl::ltx2::GenerateRequest& request);

// The planned outputs: the video, the stations, the selected execution sidecars, the WAV and the
// PNGs; KinoMTL's frames file last.
Named planned_outputs(const kinomtl::ltx2::GenerateRequest& request,
                      const config::OutputBundle& bundle, const Sidecars& sidecars);

// Whether a regular file is at `path`.
bool file_at(const std::filesystem::path& path);

}  // namespace kinomtl::runner::ltx2
