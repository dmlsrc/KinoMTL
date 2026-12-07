// Audio for the writers: interleaved F32 PCM in memory that `owner` keeps alive. A writer hands it
// to AVFoundation without a copy and holds an owner for as long as the framework may read it,
// which can be after the writer returns and on another thread.
#pragma once

#include <cstdint>
#include <memory>
#include <span>

namespace kinomtl::media {

struct AudioSamples {
    std::shared_ptr<const void> owner;
    std::span<const float> data;  // [frames][channels]
    std::int64_t frames = 0;
    int channels = 0;
    int sample_rate = 0;
};

}  // namespace kinomtl::media
