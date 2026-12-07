#include "engine/models/ltx2/conditioning.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <string>

#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "kinomtl/text/numbers.hpp"

namespace kinomtl::ltx2 {

namespace {

constexpr Require require("LTX conditioning: ");

}  // namespace

std::vector<std::int64_t> generated_keyframe_frames(std::int64_t pixel_frames, std::int64_t count) {
    require(pixel_frames >= 1, "pixel_frames must be a positive integer");
    require(count >= 0, "generated keyframe count must be a non-negative integer");
    std::vector<std::int64_t> frames;
    if (count == 0) {
        return frames;
    }
    const std::int64_t available = pixel_frames - 2;
    require(available >= count, std::to_string(pixel_frames) + " frames provide only " +
                                    std::to_string(std::max<std::int64_t>(0, available)) +
                                    " interior keyframe slots");
    const double denominator = static_cast<double>(count + 1);
    for (std::int64_t i = 1; i <= count; ++i) {
        // To nearest, ties to even: nearbyint in the default rounding mode.
        const double value = static_cast<double>(i * (pixel_frames - 1)) / denominator;
        frames.push_back(static_cast<std::int64_t>(std::nearbyint(value)));
    }
    const std::set<std::int64_t> unique(frames.begin(), frames.end());
    require(static_cast<std::int64_t>(unique.size()) == count &&
                std::all_of(frames.begin(), frames.end(),
                            [&](std::int64_t f) { return f > 0 && f < pixel_frames - 1; }),
            "generated keyframe request does not map to unique interior frames");
    return frames;
}

ConditionedVideo condition_video(const VideoLatentShape& shape, double fps,
                                 std::span<const StageCondition> conditions,
                                 std::span<const std::int64_t> keyframe_frames,
                                 bool mark_first_frame, std::optional<double> reference_strength,
                                 std::int64_t carried_frames,
                                 std::optional<double> reference_image_strength) {
    const std::int64_t base = shape.tokens();
    const std::int64_t frame_tokens = shape.height * shape.width;
    const std::int64_t pixel_frames = (shape.frames - 1) * kVideoTimeScale + 1;
    ConditionedVideo video;
    video.base_tokens = base;
    video.tokens = base;
    require(carried_frames >= 0 && carried_frames < shape.frames,
            "a chunk carries in fewer than its " + std::to_string(shape.frames) +
                " latent frames, not " + std::to_string(carried_frames));
    video.carried = {0, carried_frames * frame_tokens};
    bool anchored = false;
    for (const StageCondition& condition : conditions) {
        require(condition.frame < pixel_frames, "frame " + std::to_string(condition.frame) +
                                                    " is outside the latent's " +
                                                    std::to_string(pixel_frames) + " frames");
        require(condition.strength >= 0.0 && condition.strength <= 1.0,
                "a condition's strength must be between 0 and 1, not " +
                    text::shortest(condition.strength));
        if (condition.anchor) {
            require(condition.frame == 0,
                    "an anchor conditions frame 0, not frame " + std::to_string(condition.frame));
            require(!anchored, "two conditions replace latent frame 0");
            require(carried_frames == 0,
                    "a chunk that carries frames in holds its first latent frames fixed, so no "
                    "condition replaces latent frame 0");
            anchored = true;
            video.first_rows.push_back(0);
        } else {
            video.first_rows.push_back(video.tokens);
            video.tokens += frame_tokens;
        }
    }
    if (reference_image_strength) {
        require(*reference_image_strength >= 0.0 && *reference_image_strength <= 1.0,
                "the reference image's strength must be between 0 and 1, not " +
                    text::shortest(*reference_image_strength));
        video.reference_image = {video.tokens, frame_tokens};
        video.tokens += frame_tokens;
    }
    if (reference_strength) {
        require(*reference_strength >= 0.0 && *reference_strength <= 1.0,
                "the reference's strength must be between 0 and 1, not " +
                    text::shortest(*reference_strength));
        video.reference = {video.tokens, base};
        video.tokens += base;
    }
    for (const std::int64_t frame : keyframe_frames) {
        require(frame > 0 && frame < pixel_frames - 1,
                "a generated keyframe's frame must be interior to the latent's " +
                    std::to_string(pixel_frames) + " frames, not " + std::to_string(frame));
    }
    video.slots = {video.tokens, static_cast<std::int64_t>(keyframe_frames.size()) * frame_tokens};
    video.tokens += video.slots.count;
    if (!keyframe_frames.empty()) {
        video.keyframes = {{0, frame_tokens}, video.slots};
    } else if (mark_first_frame) {
        video.keyframes = {{0, frame_tokens}};
    }

    // The base positions, the reference's the same, then each appended block's, axis by axis.
    const std::vector<float> grid = video_positions(shape, fps);
    const auto rate = static_cast<float>(fps);
    video.positions.assign(static_cast<std::size_t>(3 * video.tokens * 2), 0.0f);
    for (int axis = 0; axis < 3; ++axis) {
        const auto source = grid.begin() + static_cast<std::ptrdiff_t>(axis * base * 2);
        std::copy(source, source + base * 2,
                  video.positions.begin() + static_cast<std::ptrdiff_t>(axis * video.tokens * 2));
        if (video.reference.count > 0) {
            std::copy(
                source, source + base * 2,
                video.positions.begin() +
                    static_cast<std::ptrdiff_t>((axis * video.tokens + video.reference.first) * 2));
        }
    }
    video.mask.assign(static_cast<std::size_t>(video.tokens), 1.0f);
    // The carried tokens held fixed: their mask 0, as strength 1 gives.
    std::fill_n(video.mask.begin(), video.carried.count, 0.0f);
    if (reference_strength) {
        const auto keep = static_cast<float>(1.0 - *reference_strength);
        std::fill_n(video.mask.begin() + static_cast<std::ptrdiff_t>(video.reference.first),
                    video.reference.count, keep);
    }
    // An appended frame's tokens from `first`: the time bounds [start, end), and latent frame 0's
    // spatial bounds, the grid's for row t / width, column t % width.
    const auto place_frame = [&](std::int64_t first, float start, float end) {
        const auto at = [&](int axis, std::int64_t token) {
            return static_cast<std::size_t>((axis * video.tokens + token) * 2);
        };
        for (std::int64_t t = 0; t < frame_tokens; ++t) {
            const std::int64_t token = first + t;
            video.positions[at(0, token)] = start;
            video.positions[at(0, token) + 1] = end;
            for (int axis = 1; axis < 3; ++axis) {
                const auto from = static_cast<std::size_t>((axis * base + t) * 2);
                video.positions[at(axis, token)] = grid[from];
                video.positions[at(axis, token) + 1] = grid[from + 1];
            }
        }
    };
    for (std::size_t i = 0; i < conditions.size(); ++i) {
        const StageCondition& condition = conditions[i];
        const std::int64_t first = video.first_rows[i];
        const auto keep = static_cast<float>(1.0 - condition.strength);
        for (std::int64_t t = first; t < first + frame_tokens; ++t) {
            video.mask[static_cast<std::size_t>(t)] = keep;
        }
        if (condition.anchor) {
            continue;
        }
        // In FP32, (start + k) / fps over the one pixel frame [0, 1).
        const auto k = static_cast<float>(condition.frame);
        const float start = (0.0f + k) / rate;
        const float end = (1.0f + k) / rate;
        place_frame(first, start, end);
    }
    // The reference image's block over latent frame 0's one pixel frame, as an appended
    // condition on frame 0 is placed, and its mask.
    if (reference_image_strength) {
        place_frame(video.reference_image.first, 0.0f / rate, 1.0f / rate);
        std::fill_n(video.mask.begin() + static_cast<std::ptrdiff_t>(video.reference_image.first),
                    video.reference_image.count,
                    static_cast<float>(1.0 - *reference_image_strength));
    }
    // Each slot's pixel frame, frame / fps in double narrowed to FP32, and latent frame 0's spatial
    // bounds; its tokens generated, mask 1 as initialized.
    for (std::size_t s = 0; s < keyframe_frames.size(); ++s) {
        const auto frame = static_cast<double>(keyframe_frames[s]);
        const auto start = static_cast<float>(frame / fps);
        const auto end = static_cast<float>((frame + 1.0) / fps);
        place_frame(video.slots.first + static_cast<std::int64_t>(s) * frame_tokens, start, end);
    }
    return video;
}

}  // namespace kinomtl::ltx2
