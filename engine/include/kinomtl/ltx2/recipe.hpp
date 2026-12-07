// LTX's distilled recipe as numbers: its schedules, its ancestral stages' seeds, the latent
// geometry of its VAEs, and where its generated keyframe slots fall.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace kinomtl::ltx2 {

// The distilled recipe's schedules, each value rounded to FP32 as LTX's sigma tensor holds it:
// stage 1 from pure noise in eight steps, stage 2 from 0.909375 in three.
inline constexpr float kStage1Sigmas[] = {1.0f,      0.99375f, 0.9875f,   0.98125f, 0.975f,
                                          0.909375f, 0.725f,   0.421875f, 0.0f};
inline constexpr float kStage2Sigmas[] = {0.909375f, 0.725f, 0.421875f, 0.0f};

// An ancestral stage's renoise stream is seeded at the request's seed plus this, as ltx-pipelines
// seeds them, so neither stage reuses the initial noise or the other's.
inline constexpr std::uint64_t kAncestralSeedOffsets[] = {10000, 20000};

// LTX-2.5's SDR-to-HDR conversion counts its video positions' time at no more than this frame
// rate, min(fps, 30), as Lightricks trained its IC-LoRA; LTX-2.3's
// conversion, and every other run, at the run's own.
inline constexpr double kHdrConversionPositionFps = 30.0;

// The video VAE's compression: 8 frames in time, 32 pixels in space.
inline constexpr std::int64_t kVideoTimeScale = 8;
inline constexpr std::int64_t kVideoSpaceScale = 32;
// The audio VAE's: 16 kHz, 160 samples a mel frame, 4 mel frames a latent frame.
inline constexpr std::int64_t kAudioSampleRate = 16000;
inline constexpr std::int64_t kAudioHop = 160;
inline constexpr std::int64_t kAudioLatentScale = 4;
inline constexpr std::int64_t kAudioChannels = 8;
inline constexpr std::int64_t kAudioBins = 16;

// The generated keyframe frames: `count` evenly spaced interior pixel frames of a video of
// `pixel_frames`, i (pixel_frames - 1) / (count + 1) for i from 1, in double, rounded half to even.
// Throws kinomtl::Error for a negative count, more slots than the pixel_frames - 2 interior frames,
// or frames that are not unique and interior.
std::vector<std::int64_t> generated_keyframe_frames(std::int64_t pixel_frames, std::int64_t count);

// Index of the chunk that owns a clip frame. Pre-clip guides use chunk 0. The caller bounds
// nonnegative frames by the clip's length. Throws kinomtl::Error for invalid chunk sizes or carry.
std::size_t clip_chunk_index(std::int64_t frame, std::int64_t chunk_frames,
                             std::int64_t carry_frames);

}  // namespace kinomtl::ltx2
