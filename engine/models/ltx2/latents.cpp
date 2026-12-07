#include "engine/models/ltx2/latents.hpp"

#include <algorithm>
#include <cmath>
#include <string>

#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "kinomtl/text/numbers.hpp"

namespace kinomtl::ltx2 {

namespace {

constexpr Require require("LTX latents: ");

}  // namespace

VideoLatentShape video_latent_shape(std::int64_t frames, std::int64_t height, std::int64_t width) {
    require(frames >= 1 && (frames - 1) % kVideoTimeScale == 0,
            "a video's frames must be 8k + 1, not " + std::to_string(frames));
    require(
        height > 0 && width > 0 && height % kVideoSpaceScale == 0 && width % kVideoSpaceScale == 0,
        "a video's sides must be positive multiples of 32, not " + std::to_string(width) + " x " +
            std::to_string(height));
    return {(frames - 1) / kVideoTimeScale + 1, height / kVideoSpaceScale,
            width / kVideoSpaceScale};
}

std::int64_t audio_latent_frames(std::int64_t frames, double fps) {
    require(frames >= 1 && std::isfinite(fps) && fps > 0.0,
            "audio for " + std::to_string(frames) + " frames at " + text::shortest(fps) + " fps");
    // The duration * (16000 / 160 / 4), both in double.
    const double latents_per_second = static_cast<double>(kAudioSampleRate) /
                                      static_cast<double>(kAudioHop) /
                                      static_cast<double>(kAudioLatentScale);
    return static_cast<std::int64_t>(
        std::ceil(static_cast<double>(frames) / fps * latents_per_second));
}

std::vector<float> video_positions(const VideoLatentShape& shape, double fps) {
    require(shape.tokens() > 0 && std::isfinite(fps) && fps > 0.0, "an empty video latent");
    const std::int64_t tokens = shape.tokens();
    std::vector<float> positions(static_cast<std::size_t>(3 * tokens * 2));
    // MLX divides the FP32 coordinates by the frame rate rounded to FP32.
    const auto rate = static_cast<float>(fps);
    for (std::int64_t f = 0; f < shape.frames; ++f) {
        const auto start = static_cast<float>(
            std::max<std::int64_t>(f * kVideoTimeScale + 1 - kVideoTimeScale, 0));
        const auto end = static_cast<float>((f + 1) * kVideoTimeScale + 1 - kVideoTimeScale);
        for (std::int64_t y = 0; y < shape.height; ++y) {
            for (std::int64_t x = 0; x < shape.width; ++x) {
                const std::int64_t token = (f * shape.height + y) * shape.width + x;
                const auto at = [&](int axis, int edge) -> float& {
                    return positions[static_cast<std::size_t>((axis * tokens + token) * 2 + edge)];
                };
                at(0, 0) = start / rate;
                at(0, 1) = end / rate;
                at(1, 0) = static_cast<float>(y * kVideoSpaceScale);
                at(1, 1) = static_cast<float>((y + 1) * kVideoSpaceScale);
                at(2, 0) = static_cast<float>(x * kVideoSpaceScale);
                at(2, 1) = static_cast<float>((x + 1) * kVideoSpaceScale);
            }
        }
    }
    return positions;
}

std::vector<float> audio_positions(std::int64_t frames) {
    require(frames > 0, "an empty audio latent");
    std::vector<float> positions(static_cast<std::size_t>(frames * 2));
    // In FP32: mel frames times the hop, over the sample rate.
    const auto seconds = [](std::int64_t t) {
        const auto mel = static_cast<float>(
            std::max<std::int64_t>(t * kAudioLatentScale + 1 - kAudioLatentScale, 0));
        const float samples = mel * static_cast<float>(kAudioHop);
        return samples / static_cast<float>(kAudioSampleRate);
    };
    for (std::int64_t t = 0; t < frames; ++t) {
        positions[static_cast<std::size_t>(t * 2)] = seconds(t);
        positions[static_cast<std::size_t>(t * 2 + 1)] = seconds(t + 1);
    }
    return positions;
}

}  // namespace kinomtl::ltx2
