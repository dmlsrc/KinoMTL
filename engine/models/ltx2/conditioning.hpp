// LTX's image conditions on a stage's video stream, in author order:
//
//   anchor    a condition on pixel frame 0 under --first-frame-mode anchor: its tokens become the
//             clean latent of latent frame 0, whose tokens' mask is 1 - strength
//   appended  any other: a block of the latent grid's tokens after the base ones, latent zeros,
//             clean latent the image's tokens, mask 1 - strength, its time the one pixel frame
//             [k / fps, (k + 1) / fps] of its signed frame k, its space the grid's
//
// then a reference image: one frame's block of tokens, latent zeros, clean latent the image's
// tokens, mask 1 - strength, its time latent frame 0's [0, 1 / fps] and its space the grid's,
// unmarked, as the Lightricks reference appends a one-frame reference latent
// (VideoConditionByReferenceLatent); a chunk takes it in every window;
//
// then a reference video's block: the latent grid's tokens, its clean latent the encoded video
// (an HDR conversion starts its noisy latent there too), mask 1 - strength, its positions the base
// tokens' own, unmarked;
//
// then LTX-2.5's generated keyframe slots: one block per slot, every token generated, its time the
// one pixel frame [f / fps, (f + 1) / fps] of its interior frame f, divided in double and narrowed,
// its space the grid's. With slots, the transformer adds its learned keyframe marker to latent
// frame 0's tokens and to the slots'; without, to no token, or, when asked, to latent frame 0's
// alone, as the Lightricks reference marks it in every LTX-2.5 run (ltx_core's tools.py,
// _first_frame_keyframes_mask).
//
// so the stream is [base tokens | one block per appended condition | the reference image | the
// reference | one block per slot]. A chunk's carried latent frames, the earlier chunk's last, hold
// the stream's first base tokens fixed: their clean latent is the earlier chunk's tokens and their
// mask 0, as the reference pins them (VideoConditionByLatentIndex at strength 1). Every other
// token is generated: mask 1. A stage drops the appended blocks, the reference image, the
// reference and the slots when it ends.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "engine/models/ltx2/latents.hpp"

namespace kinomtl::ltx2 {

// One condition of a stage: the pixel frame it conditions, the strength this stage gives it, and
// whether it replaces latent frame 0 (anchor) or is appended.
struct StageCondition {
    std::int64_t frame = 0;
    double strength = 1.0;
    bool anchor = false;
};

// A stage's conditioned video stream: its base tokens, the latent's, then the appended blocks,
// then the reference video, then the generated keyframe slots.
struct ConditionedVideo {
    std::int64_t base_tokens = 0;
    std::int64_t tokens = 0;
    std::vector<float> positions;          // [3, tokens, 2], as video_positions() writes them
    std::vector<float> mask;               // [tokens]
    std::vector<std::int64_t> first_rows;  // each condition's first token, in author order
    TokenRange carried;                    // a chunk's carried tokens, the base's first; or none
    TokenRange reference_image;            // the reference image's tokens, one frame's; or none
    TokenRange reference;                  // the reference's tokens, base_tokens of them; or none
    TokenRange slots;                      // the generated keyframe slots' tokens, frame by frame
    // The tokens the keyframe marker marks: latent frame 0's, then the slots'; without slots,
    // none, or latent frame 0's when the stream marks it in every run.
    std::vector<TokenRange> keyframes;
};

// The stream of `conditions` over a latent of `shape` at `fps`, its tokens' masks f32(1 - s) with
// the difference taken in double; with `reference_strength`, the reference's block at that
// strength; then a slot for each pixel frame of `keyframe_frames`, as generated_keyframe_frames()
// gives them; `mark_first_frame` marks latent frame 0's tokens without slots too; the first
// `carried_frames` latent frames held fixed, a chunk's; and with `reference_image_strength`, the
// reference image's block at that strength. Throws kinomtl::Error for an anchor on a frame other
// than 0, two anchors, an anchor in a chunk that carries frames in, carried frames that leave no
// latent frame to generate, a guide after the latent's final pixel frame, or a strength outside
// [0, 1]. A guide before frame 0 retains its negative time.
ConditionedVideo condition_video(const VideoLatentShape& shape, double fps,
                                 std::span<const StageCondition> conditions,
                                 std::span<const std::int64_t> keyframe_frames = {},
                                 bool mark_first_frame = false,
                                 std::optional<double> reference_strength = std::nullopt,
                                 std::int64_t carried_frames = 0,
                                 std::optional<double> reference_image_strength = std::nullopt);

}  // namespace kinomtl::ltx2
