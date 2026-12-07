// What an LTX-2 run records of its configuration: its resolved configuration, and the run log's
// configuration.
#pragma once

#include <filesystem>
#include <string>

#include "config/generate_config.hpp"
#include "config/ltx2/options.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config::ltx2 {

// The resolved configuration as reusable STEM_config.toml. Each option uses its effective value
// where the run resolves it. An exact output keeps the reserved `video` path (or M4A). A generated
// name keeps its directory, per-run prefix if given, and suffix.
std::string effective_config(const GenerateConfiguration& configuration,
                             const GenerateOptions& options, const std::filesystem::path& video,
                             kinomtl::ltx2::ModelGeneration generation);

// The run log's effective_config holds the resolved settings, the reserved path, and the output
// naming fields as JSON.
text::Value effective_record(const GenerateConfiguration& configuration,
                             const GenerateOptions& options, const std::filesystem::path& video,
                             kinomtl::ltx2::ModelGeneration generation);

// These runtime selections must be recorded explicitly, rather than inferred from current
// defaults when restarting a saved run.
inline constexpr std::string_view kResolvedRestartOptions[] = {"seed"_option,
                                                               "noise_stream"_option,
                                                               "generate_audio"_option,
                                                               "model_generation"_option,
                                                               "rank26"_option,
                                                               "sparse_attention_refinement"_option,
                                                               "first_frame_marker"_option};

// The prepared flat configuration for a restart. `resolved` is this run's effective_record, whose
// kResolvedRestartOptions it records; and a chunked run's exposure as `options` resolved it
// (chunk_exposure in chunks.hpp), keep or off, which every record of the run then holds, an
// interrupted or failed run's too, for a restart to replay. A run log written before that records
// the exposure in a completed run's report alone.
text::Value run_configuration(const GenerateConfiguration& configuration,
                              const text::Value& resolved, const GenerateOptions& options);

}  // namespace kinomtl::config::ltx2
