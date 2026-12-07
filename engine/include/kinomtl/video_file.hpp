// A video file as a run reads it before it starts: its first video track's frames, frame rate
// and size, from the file's samples without decoding them (media::probe_video).
#pragma once

#include <cstdint>
#include <filesystem>

#include "kinomtl/frame_rate.hpp"

namespace kinomtl {

struct VideoFileInfo {
    std::int64_t frames = 0;
    FrameRate rate;  // its nominal frame rate as a fraction
    std::int64_t width = 0;
    std::int64_t height = 0;
};

// Throws kinomtl::Error for a path that is not a file, a file with no video track, or one
// AVFoundation cannot read.
VideoFileInfo video_file_info(const std::filesystem::path& path);

}  // namespace kinomtl
