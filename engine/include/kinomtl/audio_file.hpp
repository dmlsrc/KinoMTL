// A sound file as a run reads it before it starts: its first audio track's rate, its channels as
// read and as stored, and the frames it holds from its start, counted to at most a cap
// (media::probe_audio).
#pragma once

#include <cstdint>
#include <filesystem>

namespace kinomtl {

struct AudioFileInfo {
    std::int64_t frames = 0;  // from its start, at most ceil(max_seconds x rate)
    int sample_rate = 0;      // Hz, the track's own
    int channels = 0;         // as read: 1, or 2 for a stereo or mixed track
    int stored_channels = 0;  // as stored, in the richest format decoded: HE-AAC v2's 2
};

// Throws kinomtl::Error for a max_seconds that is not positive, a path that is not a file, a file
// with no audio track or one AVFoundation cannot read, a rate that is not a whole number of Hz, and
// a file cut short.
AudioFileInfo audio_file_info(const std::filesystem::path& path, double max_seconds);

}  // namespace kinomtl
