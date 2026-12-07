#include "engine/media/audio_reader.hpp"
#include "kinomtl/audio_file.hpp"

namespace kinomtl {

AudioFileInfo audio_file_info(const std::filesystem::path& path, double max_seconds) {
    const media::AudioInfo info = media::probe_audio(path, max_seconds);
    return {.frames = info.frames,
            .sample_rate = info.sample_rate,
            .channels = info.channels,
            .stored_channels = info.stored_channels};
}

}  // namespace kinomtl
