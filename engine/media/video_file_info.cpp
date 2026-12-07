#include "engine/media/video_probe.hpp"
#include "kinomtl/video_file.hpp"

namespace kinomtl {

VideoFileInfo video_file_info(const std::filesystem::path& path) {
    const media::VideoInfo info = media::probe_video(path);
    return {.frames = info.frames, .rate = info.rate, .width = info.width, .height = info.height};
}

}  // namespace kinomtl
