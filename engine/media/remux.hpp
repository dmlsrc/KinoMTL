// A video with a new sound track, its picture untouched: the first video track of a file passed
// through AVAssetWriter into an MP4 as it is stored, neither decoded nor encoded, beside an
// Apple Lossless track of the given audio, as VideoWriter writes it
// (audio_track.hpp). Each packet keeps its bytes, presentation time, decode time and duration.
// AVAssetWriter represents the compressed format in the MP4 sample entry. A sample cursor
// reads the packets the edits hide as well.
// The track keeps its timescale, transform, display size and edits, so a trimmed source shows
// the same frames at the same times.
//
// The session runs over the source's movie from its start, where the audio starts, to the video
// track's end, so the video keeps its place in it: audio shorter than the video leaves its end
// silent, and audio longer is cut there. The source's sound track, its other tracks and its
// metadata are not kept. An MP4 holds H.264 or HEVC video but not ProRes, which AVAssetWriter
// refuses.
#pragma once

#include <filesystem>

#include "engine/media/audio_samples.hpp"
#include "kinomtl/leftovers.hpp"

namespace kinomtl::media {

// Writes `path`, which must not exist: the first video track of `source` with its samples
// passed through as they are, neither decoded nor encoded, and `audio` as its sound track,
// Apple Lossless as VideoWriter writes it (audio_track.hpp). The video keeps its format,
// timing and orientation; the session runs from the video's start to its end, so audio
// shorter than the video leaves its end silent and audio longer is cut there. The partial
// NAME.partial-HEX.mp4 is registered with `leftovers` and moved to `path` on success.
// Throws kinomtl::Error for a source probe_video
// refuses, an existing path, audio without its samples, or a writer failure.
void remux_with_audio(const std::filesystem::path& source, const std::filesystem::path& path,
                      Leftovers* leftovers, const AudioSamples& audio);

}  // namespace kinomtl::media
