// The WAV sidecar: the audio as an IEEE float32 WAV through AVAudioFile, from the samples' own
// memory (an AVAudioPCMBuffer over it, no copy). The file is written beside `path` as a partial,
// NAME.partial-HEX, registered with the run's leftovers host (StagedFile), and moved there only
// when complete.
#pragma once

#include <filesystem>

#include "engine/media/audio_samples.hpp"
#include "kinomtl/leftovers.hpp"

namespace kinomtl::media {

// Writes `audio` to `path`, which must not exist. Throws kinomtl::Error if it cannot.
void write_wav(const std::filesystem::path& path, Leftovers* leftovers, const AudioSamples& audio);

}  // namespace kinomtl::media
