// LTX's latent geometry: a video's latent shape and its audio's length, and each token's
// positions, as the transformer takes them, computed as LTX's latent tools compute them.
//
// Latents are token-major, [tokens, 128]: video tokens run over frames, rows and columns of the
// latent grid, with its channels as features; audio tokens over latent frames, with its 8 channels
// times 16 mel bins as features, channel major.
#pragma once

#include <cstdint>
#include <vector>

namespace kinomtl::ltx2 {

// A run of a stream's tokens: [first, first + count).
struct TokenRange {
    std::int64_t first = 0;
    std::int64_t count = 0;

    bool operator==(const TokenRange&) const = default;
};

// A video latent's frames, rows and columns.
struct VideoLatentShape {
    std::int64_t frames = 0;
    std::int64_t height = 0;
    std::int64_t width = 0;

    std::int64_t tokens() const noexcept { return frames * height * width; }
    bool operator==(const VideoLatentShape&) const = default;
};

// The latent of `frames` frames of height x width pixels. Throws kinomtl::Error unless frames is
// 8k + 1 and both sides are positive multiples of 32.
VideoLatentShape video_latent_shape(std::int64_t frames, std::int64_t height, std::int64_t width);

// The audio latent frames of a video of `frames` frames at `fps`: ceil(frames / fps * 25), so the
// decoded audio reaches the video's end.
std::int64_t audio_latent_frames(std::int64_t frames, double fps);

// Each video token's start and end on time, in seconds, and on height and width, in pixels:
// F32 [3, tokens, 2]. A latent frame f spans pixel frames max(8 f - 7, 0) to 8 f + 1, the causal
// VAE's first frame alone, divided by the frame rate in FP32.
std::vector<float> video_positions(const VideoLatentShape& shape, double fps);

// Each audio token's start and end in seconds, F32 [1, frames, 2]: latent frame t spans mel frames
// max(4 t - 3, 0) to 4 t + 1, at 160 samples of 16 kHz each.
std::vector<float> audio_positions(std::int64_t frames);

}  // namespace kinomtl::ltx2
