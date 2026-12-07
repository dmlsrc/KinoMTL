// LTX's stations as a run's report and a restart read them: where a noise stream stands.
#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>

namespace kinomtl::ltx2 {

// The header metadata of a saved station, checked by the station reader without loading tensors.
std::map<std::string, std::string, std::less<>> station_metadata(const std::filesystem::path& path);

// A text station's tensors of a prompt's row weights in each stream's text attention
// (prompt_weights.hpp), F32 [1, T] beside its encodings and prefixed as they are, each present
// when it holds a nonzero weight; and the metadata key of a station whose prompts' weights were
// read, "true" when they were.
inline constexpr std::string_view kVideoPromptWeightsTensor = "video_prompt_weights";
inline constexpr std::string_view kAudioPromptWeightsTensor = "audio_prompt_weights";
inline constexpr std::string_view kPromptWeightsMetadata = "prompt_weights";

// A noise stream where a run left it.
struct NoiseState {
    std::string backend;  // kTorchMpsBackend or kMlxBackend
    std::string profile;  // its compatibility profile
    std::uint64_t seed = 0;
    std::int64_t draws = 0;
    std::int64_t elements = 0;
    std::uint64_t philox_blocks = 0;
};

}  // namespace kinomtl::ltx2
