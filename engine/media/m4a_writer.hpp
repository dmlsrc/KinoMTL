// A text-to-audio run's output: the audio alone in an MPEG-4 audio file, M4A, through
// AVAssetWriter, its one track the MP4's audio track (audio_track.hpp), Apple Lossless with a
// 24-bit hint. The movie counts in the sample rate, and the session runs from 0 to the last
// sample's end, so the file lasts exactly as long as its samples. The file is written beside
// `path` as a partial, NAME.partial-HEX, registered with the run's leftovers host (StagedFile),
// and moved there only when complete.
#pragma once

#include <filesystem>

#include "engine/media/audio_samples.hpp"
#include "kinomtl/leftovers.hpp"

namespace kinomtl::media {

// Writes `audio` to `path`, which must not exist. Throws kinomtl::Error if it cannot, leaving
// nothing behind.
void write_m4a(const std::filesystem::path& path, Leftovers* leftovers, const AudioSamples& audio);

}  // namespace kinomtl::media
