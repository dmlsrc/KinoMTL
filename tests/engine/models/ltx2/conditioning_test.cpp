// A stage's conditioned video stream (models/ltx2/conditioning.hpp): without conditions, the
// latent's tokens and positions alone, every mask 1; an anchor on frame 0 masks latent frame 0's
// tokens 1 - strength and appends nothing; any other condition, a guide on frame 0 among them,
// appends one latent frame's tokens after the base, in author order, at the one pixel frame
// [k / fps, (k + 1) / fps] and the grid's space, masked 1 - strength with the difference in double.
// A worked example (a start and a last frame at 768x448 x 121 frames) gives its token counts at
// both stages. A condition after the final frame, an anchor off frame 0, two anchors and a strength
// outside 0 to 1 are refused. LTX-2.5's generated keyframe slots: evenly spaced interior frames,
// rounded half to even, refused past the interior frames; each slot a block after the conditions'
// at its one pixel frame, the division in double then narrowed, every slot token generated, and the
// keyframe marker's runs, latent frame 0's tokens and the slots', present only with slots. An HDR
// conversion's reference: a block of the whole grid's tokens after the conditions' blocks and
// before the slots, at the base tokens' positions on every axis, masked 1 - strength, unmarked; a
// strength outside 0 to 1 refused. And the media-conditioning sidecar: each condition's encoding as
// F32 [1, C, 1, h, w], a reference's [1, C, F, h, w] as family hdr-reference, with its metadata,
// its numbers in the shortest spelling that reads back exactly, as 24 or 0.9; read back, the
// stage, the mode and each condition's frame, exact strength and encoding, token-major, in the
// file's order, a strength in any spelling of its double, as 1.0 or 1e-05, and in no looser form;
// another artifact or schema, a missing key, a value out of its form and a misshapen encoding
// refused.
#include "engine/models/ltx2/conditioning.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "engine/models/ltx2/latents.hpp"
#include "engine/models/ltx2/stations.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using ltx2::ConditionedVideo;
using ltx2::StageCondition;
using ltx2::VideoLatentShape;

// Element (axis, token, edge) of [3, tokens, 2] positions.
float position(const ConditionedVideo& video, int axis, std::int64_t token, int edge) {
    return video.positions[static_cast<std::size_t>((axis * video.tokens + token) * 2 + edge)];
}

// What conditioning `shape` with `conditions` throws: its message, or "none".
std::string refusal(const VideoLatentShape& shape, std::vector<StageCondition> conditions) {
    return test::thrown([&] { ltx2::condition_video(shape, 24.0, conditions); });
}

void check_plain() {
    const VideoLatentShape shape{3, 2, 2};
    const ConditionedVideo video = ltx2::condition_video(shape, 24.0, {});
    KINOMTL_EXPECT(video.base_tokens == 12 && video.tokens == 12 && video.first_rows.empty() &&
                       video.positions == ltx2::video_positions(shape, 24.0) &&
                       video.mask == std::vector<float>(12, 1.0f),
                   "no conditions: the latent's tokens and positions, every mask 1");
}

void check_layout() {
    const VideoLatentShape shape{3, 2, 2};  // 17 frames
    const std::vector<StageCondition> conditions = {
        {8, 0.9, false}, {0, 0.75, true}, {16, 1.0, false}};
    const ConditionedVideo video = ltx2::condition_video(shape, 24.0, conditions);
    KINOMTL_EXPECT(video.base_tokens == 12 && video.tokens == 20 &&
                       video.first_rows == std::vector<std::int64_t>({12, 0, 16}),
                   "the keyframes appended in author order, the anchor in place: " +
                       std::to_string(video.tokens) + " tokens");
    const auto keep = [](double strength) { return static_cast<float>(1.0 - strength); };
    bool masks = true;
    for (std::int64_t t = 0; t < 20; ++t) {
        const float expected = t < 4 ? keep(0.75) : t < 12 ? 1.0f : t < 16 ? keep(0.9) : keep(1.0);
        masks = masks && video.mask[static_cast<std::size_t>(t)] == expected;
    }
    KINOMTL_EXPECT(masks && keep(0.9) == 0.1f,
                   "masks: 1 - strength in double, rounded once, where conditioned, 1 elsewhere");
    const std::vector<float> base = ltx2::video_positions(shape, 24.0);
    bool kept = true;
    for (int axis = 0; axis < 3; ++axis) {
        for (std::int64_t t = 0; t < 12; ++t) {
            for (int edge = 0; edge < 2; ++edge) {
                kept = kept && position(video, axis, t, edge) ==
                                   base[static_cast<std::size_t>((axis * 12 + t) * 2 + edge)];
            }
        }
    }
    KINOMTL_EXPECT(kept, "the base tokens keep their positions");
    bool keyframes = true;
    for (const auto& [first, frame] : {std::pair{12, 8}, {16, 16}}) {
        for (std::int64_t t = 0; t < 4; ++t) {
            const std::int64_t token = first + t;
            keyframes = keyframes &&
                        position(video, 0, token, 0) == static_cast<float>(frame) / 24.0f &&
                        position(video, 0, token, 1) == static_cast<float>(frame + 1) / 24.0f &&
                        position(video, 1, token, 0) == static_cast<float>(t / 2 * 32) &&
                        position(video, 1, token, 1) == static_cast<float>(t / 2 * 32 + 32) &&
                        position(video, 2, token, 0) == static_cast<float>(t % 2 * 32) &&
                        position(video, 2, token, 1) == static_cast<float>(t % 2 * 32 + 32);
        }
    }
    KINOMTL_EXPECT(keyframes,
                   "an appended frame spans its one pixel frame [k, k + 1) / fps and "
                   "the grid's rows and columns");

    // At 24000/1001 fps, which FP32 does not hold: FP32 (k + 0) / f32(fps), not the double
    // quotient rounded, apart at frame 3.
    const double ntsc = 24000.0 / 1001.0;
    const ConditionedVideo drop =
        ltx2::condition_video(shape, ntsc, std::vector<StageCondition>{{3, 1.0, false}});
    const float rate = static_cast<float>(ntsc);
    KINOMTL_EXPECT(position(drop, 0, 12, 0) == 3.0f / rate &&
                       position(drop, 0, 12, 1) == 4.0f / rate &&
                       3.0f / rate != static_cast<float>(3.0 / ntsc),
                   "a keyframe's time in FP32 over the frame rate rounded to FP32");

    const ConditionedVideo guide =
        ltx2::condition_video(shape, 24.0, std::vector<StageCondition>{{0, 0.5, false}});
    KINOMTL_EXPECT(guide.tokens == 16 && guide.first_rows == std::vector<std::int64_t>({12}) &&
                       guide.mask[0] == 1.0f && guide.mask[12] == 0.5f &&
                       position(guide, 0, 12, 0) == 0.0f &&
                       position(guide, 0, 12, 1) == 1.0f / 24.0f,
                   "a guide on frame 0 appends [0, 1 / fps], latent frame 0 left generated");
}

void check_reference() {
    const VideoLatentShape shape{3, 2, 2};  // 17 frames, 12 tokens
    const std::vector<StageCondition> conditions = {{8, 0.9, false}};
    const std::vector<std::int64_t> slots = {4};
    const ConditionedVideo video =
        ltx2::condition_video(shape, 30.0, conditions, slots, false, 0.75);
    const ltx2::TokenRange reference{16, 12};
    const ltx2::TokenRange slot{28, 4};
    KINOMTL_EXPECT(video.tokens == 12 + 4 + 12 + 4 &&
                       video.first_rows == std::vector<std::int64_t>({12}) &&
                       video.reference == reference && video.slots == slot,
                   "the reference's block after the condition's and before the slots: " +
                       std::to_string(video.tokens) + " tokens");
    const std::vector<float> base = ltx2::video_positions(shape, 30.0);
    bool same = true;
    for (int axis = 0; axis < 3; ++axis) {
        for (std::int64_t t = 0; t < 12; ++t) {
            for (int edge = 0; edge < 2; ++edge) {
                same = same && position(video, axis, 16 + t, edge) ==
                                   base[static_cast<std::size_t>((axis * 12 + t) * 2 + edge)];
            }
        }
    }
    KINOMTL_EXPECT(same, "the reference's tokens at the base tokens' positions, every axis");
    bool masks = true;
    for (std::int64_t t = 16; t < 28; ++t) {
        masks = masks && video.mask[static_cast<std::size_t>(t)] == 0.25f;
    }
    KINOMTL_EXPECT(masks && video.mask[0] == 1.0f && video.mask[28] == 1.0f,
                   "the reference masked 1 - strength, the base and the slots generated");
    KINOMTL_EXPECT(video.keyframes == std::vector<ltx2::TokenRange>({{0, 4}, {28, 4}}),
                   "the keyframe marker on latent frame 0 and the slots, not the reference");
    const ConditionedVideo alone = ltx2::condition_video(shape, 24.0, {}, {}, false, 1.0);
    const ltx2::TokenRange after_base{12, 12};
    KINOMTL_EXPECT(alone.tokens == 24 && alone.reference == after_base && alone.mask[12] == 0.0f &&
                       alone.mask[11] == 1.0f &&
                       ltx2::condition_video(shape, 24.0, {}).reference.count == 0,
                   "a reference alone doubles the stream, strength 1 masks it 0; without one, no "
                   "block");
    KINOMTL_EXPECT(test::thrown([&] {
                       ltx2::condition_video(shape, 24.0, {}, {}, false, 1.5);
                   }).contains("the reference's strength must be between 0 and 1"),
                   "a reference strength above 1 is refused");
}

void check_guide_positions() {
    const VideoLatentShape shape{3, 2, 2};
    const std::int64_t distant = std::numeric_limits<std::int64_t>::min();
    const StageCondition signed_guides[] = {{-1, 0.5, false}, {distant, 1.0, false}};
    const ConditionedVideo signed_time = ltx2::condition_video(shape, 24.0, signed_guides);
    KINOMTL_EXPECT(signed_time.first_rows == std::vector<std::int64_t>({12, 16}) &&
                       position(signed_time, 0, 12, 0) == -1.0f / 24.0f &&
                       position(signed_time, 0, 12, 1) == 0.0f &&
                       position(signed_time, 0, 16, 0) == static_cast<float>(distant) / 24.0f &&
                       signed_time.mask[0] == 1.0f && signed_time.mask[12] == 0.5f,
                   "signed guides append at their negative times without changing base tokens");

    const StageCondition clip[] = {{8, 0.9, false}, {0, 1.0, true}};
    const StageCondition unified[] = {{8, 0.9, false}, {0, 1.0, true}, {0, 0.75, false}};
    const std::int64_t slots[] = {4};
    const ConditionedVideo shorthand =
        ltx2::condition_video(shape, 24000.0 / 1001.0, clip, slots, false, 0.5, 0, 0.75);
    const ConditionedVideo explicit_guide =
        ltx2::condition_video(shape, 24000.0 / 1001.0, unified, slots, false, 0.5);
    KINOMTL_EXPECT(explicit_guide.first_rows.back() == shorthand.reference_image.first &&
                       explicit_guide.positions == shorthand.positions &&
                       explicit_guide.mask == shorthand.mask &&
                       explicit_guide.reference == shorthand.reference &&
                       explicit_guide.keyframes == shorthand.keyframes,
                   "a local frame-zero guide matches the old reference image's placement, "
                   "positions, and mask beside the other conditions and keyframe slots");
}

void check_slots() {
    using ltx2::generated_keyframe_frames;
    using Frames = std::vector<std::int64_t>;
    KINOMTL_EXPECT(generated_keyframe_frames(121, 0).empty() &&
                       generated_keyframe_frames(121, 2) == Frames({40, 80}) &&
                       generated_keyframe_frames(121, 6) == Frames({17, 34, 51, 69, 86, 103}),
                   "evenly spaced interior frames, rounded");
    // 24 i / 16 = 1.5 i: every odd i is a tie, taken to the even frame.
    KINOMTL_EXPECT(generated_keyframe_frames(25, 15) ==
                       Frames({2, 3, 4, 6, 8, 9, 10, 12, 14, 15, 16, 18, 20, 21, 22}),
                   "ties rounded to even");
    const auto refused = [](std::int64_t frames, std::int64_t count, const std::string& saying) {
        try {
            generated_keyframe_frames(frames, count);
        } catch (const Error& error) {
            return std::string(error.what()).find(saying) != std::string::npos;
        }
        return false;
    };
    KINOMTL_EXPECT(refused(121, 120, "121 frames provide only 119 interior keyframe slots") &&
                       refused(1, 1, "1 frames provide only 0 interior keyframe slots") &&
                       refused(121, -1, "non-negative"),
                   "more slots than interior frames, and a negative count, refused");

    // Over a 17-frame latent of 2 x 2 tokens a frame: a keyframe appended at frame 8, then slots
    // at frames 5 and 11.
    const VideoLatentShape shape{3, 2, 2};
    const std::vector<StageCondition> conditions = {{8, 0.9, false}};
    const Frames frames = {5, 11};
    const ConditionedVideo video = ltx2::condition_video(shape, 24.0, conditions, frames);
    using ltx2::TokenRange;
    const TokenRange slot_tokens{16, 8};
    const std::vector<TokenRange> marked = {{0, 4}, {16, 8}};
    KINOMTL_EXPECT(video.tokens == 24 && video.slots == slot_tokens && video.keyframes == marked,
                   "the slots after the appended keyframe, marked with latent frame 0");
    bool slots = true;
    for (std::int64_t s = 0; s < 2; ++s) {
        const auto frame = static_cast<double>(frames[static_cast<std::size_t>(s)]);
        for (std::int64_t t = 0; t < 4; ++t) {
            const std::int64_t token = 16 + s * 4 + t;
            slots = slots && video.mask[static_cast<std::size_t>(token)] == 1.0f &&
                    position(video, 0, token, 0) == static_cast<float>(frame / 24.0) &&
                    position(video, 0, token, 1) == static_cast<float>((frame + 1.0) / 24.0) &&
                    position(video, 1, token, 0) == static_cast<float>(t / 2 * 32) &&
                    position(video, 2, token, 1) == static_cast<float>(t % 2 * 32 + 32);
        }
    }
    KINOMTL_EXPECT(slots, "each slot generated, at its one pixel frame and the grid's space");

    // At 24000/1001 fps, where FP32 division and the double quotient narrowed differ at frame 3,
    // a slot takes the double quotient, unlike an appended keyframe.
    const double ntsc = 24000.0 / 1001.0;
    const Frames frame3 = {3};
    const ConditionedVideo drop = ltx2::condition_video(shape, ntsc, {}, frame3);
    KINOMTL_EXPECT(position(drop, 0, 12, 0) == static_cast<float>(3.0 / ntsc) &&
                       position(drop, 0, 12, 1) == static_cast<float>(4.0 / ntsc) &&
                       static_cast<float>(3.0 / ntsc) != 3.0f / static_cast<float>(ntsc),
                   "a slot's time is the double quotient narrowed");
    const ConditionedVideo plain = ltx2::condition_video(shape, 24.0, conditions);
    const TokenRange no_slots{16, 0};
    KINOMTL_EXPECT(plain.keyframes.empty() && plain.slots == no_slots, "no marker without slots");
    // Marked in every run, as the Lightricks reference marks LTX-2.5's frame 0: latent frame 0's
    // four tokens alone without slots, and with slots the same runs as without asking.
    const ConditionedVideo first_marked = ltx2::condition_video(shape, 24.0, conditions, {}, true);
    const std::vector<TokenRange> frame0 = {{0, 4}};
    const ConditionedVideo slots_marked =
        ltx2::condition_video(shape, 24.0, conditions, frames, true);
    KINOMTL_EXPECT(first_marked.keyframes == frame0 && first_marked.tokens == plain.tokens &&
                       first_marked.positions == plain.positions &&
                       slots_marked.keyframes == marked && slots_marked.tokens == video.tokens,
                   "frame 0 marked without slots when asked, adding no token; with slots, the "
                   "same marked runs");
    bool edge = false;
    try {
        const Frames first = {0};
        ltx2::condition_video(shape, 24.0, {}, first);
    } catch (const Error&) {
        edge = true;
    }
    KINOMTL_EXPECT(edge, "a slot on frame 0 is refused");
}

void check_worked_example() {
    // A start image and an end image @last, anchor, at 768x448, 121 frames: their token counts.
    const std::vector<StageCondition> conditions = {{0, 1.0, true}, {120, 1.0, false}};
    const ConditionedVideo stage1 =
        ltx2::condition_video(ltx2::video_latent_shape(121, 224, 384), 24.0, conditions);
    const ConditionedVideo stage2 =
        ltx2::condition_video(ltx2::video_latent_shape(121, 448, 768), 24.0, conditions);
    KINOMTL_EXPECT(stage1.base_tokens == 1344 && stage1.tokens == 1428 &&
                       stage2.base_tokens == 5376 && stage2.tokens == 5712,
                   "1,344 + 84 tokens in stage 1 and 5,376 + 336 in stage 2");
    KINOMTL_EXPECT(position(stage2, 0, 5376, 0) == 120.0f / 24.0f &&
                       position(stage2, 0, 5376, 1) == 121.0f / 24.0f &&
                       position(stage2, 0, 5375, 0) == 113.0f / 24.0f &&
                       position(stage2, 0, 5375, 1) == 121.0f / 24.0f,
                   "the keyframe at [120, 121] / 24, the last latent frame at [113, 121] / 24");
}

void check_refusals() {
    const VideoLatentShape shape{3, 2, 2};
    KINOMTL_EXPECT(
        refusal(shape, {{17, 1.0, false}}).find("frame 17 is outside") != std::string::npos &&
            refusal(shape, {{8, 1.0, true}}).find("anchor conditions frame 0") !=
                std::string::npos &&
            refusal(shape, {{0, 1.0, true}, {0, 0.5, true}}).find("two conditions") !=
                std::string::npos &&
            refusal(shape, {{0, 1.5, false}}).find("strength") != std::string::npos &&
            refusal(shape, {{0, -0.25, false}}).find("strength") != std::string::npos,
        "frames outside, an anchor off frame 0, two anchors, strengths outside 0 to 1");
}

void check_sidecar(const std::filesystem::path& dir) {
    // Two conditions on a 2 x 3 grid of 4 channels.
    const std::vector<_Float16> first = test::normal_f16(24, 0.0f, 1.0f, 5);
    const std::vector<_Float16> second = test::normal_f16(24, 0.0f, 1.0f, 6);
    const auto view = [](const std::vector<_Float16>& values) {
        const std::int64_t shape[] = {6, 4};
        return runtime::TensorView::dense(runtime::DType::f16, shape, 0,
                                          runtime::HostBytes(std::as_bytes(std::span(values))));
    };
    // Author order puts the last frame first; the family follows the frame. An EXR condition
    // records what its samples hold, an SDR one none.
    const ltx2::MediaCondition conditions[] = {
        {"end.png", 120, 0.9, view(second), 2, 3},
        {"start.exr", 0, 1.0, view(first), 2, 3, ltx2::HdrAuthoring::acescct}};
    const std::filesystem::path path = dir / "stage1_conditioning.safetensors";
    write_media_conditioning(path, nullptr, 1, conditions, "anchor", 121, 384, 224, 24.0);
    const runtime::SafetensorsFile file(path);
    const auto& m = file.metadata();
    const auto value = [&](const std::string& key) {
        const auto found = m.find(key);
        return found == m.end() ? std::string("(none)") : found->second;
    };
    KINOMTL_EXPECT(value("schema_version") == "1" &&
                       value("artifact") == "ltx2_media_conditioning" && value("stage") == "1" &&
                       value("condition_count") == "2" && value("first_frame_mode") == "anchor" &&
                       value("frame_count") == "121" && value("width") == "384" &&
                       value("height") == "224" && value("fps") == "24",
                   "the stage's metadata, its keys and spellings");
    KINOMTL_EXPECT(
        value("condition_0_family") == "keyframe" &&
            value("condition_0_source_path") == "end.png" &&
            value("condition_0_frame_index") == "120" && value("condition_0_strength") == "0.9" &&
            value("condition_0_hdr_authoring") == "none" &&
            value("condition_0_tensor") == "condition_0_latent" &&
            value("condition_1_family") == "image" &&
            value("condition_1_source_path") == "start.exr" &&
            value("condition_1_frame_index") == "0" && value("condition_1_strength") == "1" &&
            value("condition_1_hdr_authoring") == "ACESCCT",
        "each condition's family, source, frame, strength, HDR authoring and tensor, in author "
        "order");
    KINOMTL_EXPECT(ltx2::hdr_authoring_name(ltx2::HdrAuthoring::srgb_linear) == "SRGB_LINEAR" &&
                       ltx2::hdr_authoring_name(ltx2::HdrAuthoring::acescg) == "ACESCG" &&
                       ltx2::hdr_authoring_name(ltx2::HdrAuthoring::acescct) == "ACESCCT",
                   "each authoring by its --hdr name");
    const runtime::TensorInfo& latent = file.tensor("condition_0_latent");
    bool transposed = latent.dtype == runtime::DType::f32 &&
                      latent.shape == std::vector<std::int64_t>({1, 4, 1, 2, 3});
    const auto planar = runtime::HostBytes(file.bytes(latent)).values<float>();
    for (std::int64_t t = 0; t < 6 && transposed; ++t) {
        for (std::int64_t c = 0; c < 4; ++c) {
            transposed =
                transposed && planar[c * 6 + t] ==
                                  static_cast<float>(second[static_cast<std::size_t>(t * 4 + c)]);
        }
    }
    KINOMTL_EXPECT(transposed, "each encoding F32 [1, C, 1, h, w], channels first");

    // A reference: two latent frames of the 2 x 3 grid, family hdr-reference, with no frame or HDR
    // authoring.
    const std::vector<_Float16> frames = test::normal_f16(48, 0.0f, 1.0f, 8);
    const std::int64_t reference_shape[] = {12, 4};
    const ltx2::MediaCondition references[] = {
        {.source = "clip.mp4",
         .strength = 0.5,
         .latent = runtime::TensorView::dense(runtime::DType::f16, reference_shape, 0,
                                              runtime::HostBytes(std::as_bytes(std::span(frames)))),
         .height = 2,
         .width = 3,
         .reference = ltx2::MediaCondition::Reference::hdr,
         .frames = 2}};
    const std::filesystem::path reference_path = dir / "reference_conditioning.safetensors";
    write_media_conditioning(reference_path, nullptr, 2, references, "anchor", 9, 96, 64, 24.0);
    const runtime::SafetensorsFile reference_file(reference_path);
    const auto& rm = reference_file.metadata();
    const auto reference_value = [&](const std::string& key) {
        const auto found = rm.find(key);
        return found == rm.end() ? std::string("(none)") : found->second;
    };
    KINOMTL_EXPECT(reference_value("condition_0_family") == "hdr-reference" &&
                       reference_value("condition_0_source_path") == "clip.mp4" &&
                       reference_value("condition_0_strength") == "0.5" &&
                       reference_value("condition_0_frame_index") == "(none)" &&
                       reference_value("condition_0_hdr_authoring") == "(none)",
                   "a reference's family, source and strength, no frame or authoring");
    const runtime::TensorInfo& reference_latent = reference_file.tensor("condition_0_latent");
    bool placed = reference_latent.shape == std::vector<std::int64_t>({1, 4, 2, 2, 3});
    const auto reference_planar =
        runtime::HostBytes(reference_file.bytes(reference_latent)).values<float>();
    for (std::int64_t t = 0; t < 12 && placed; ++t) {
        for (std::int64_t c = 0; c < 4; ++c) {
            placed = placed && reference_planar[c * 12 + t] ==
                                   static_cast<float>(frames[static_cast<std::size_t>(t * 4 + c)]);
        }
    }
    KINOMTL_EXPECT(placed, "a reference's encoding F32 [1, C, F, h, w], channels first");
    const ltx2::MediaCondition two_frame_image[] = {
        {.source = "still.png",
         .latent = runtime::TensorView::dense(runtime::DType::f16, reference_shape, 0,
                                              runtime::HostBytes(std::as_bytes(std::span(frames)))),
         .height = 2,
         .width = 3,
         .frames = 2}};
    KINOMTL_EXPECT(test::thrown([&] {
                       write_media_conditioning(dir / "image_frames.safetensors", nullptr, 1,
                                                two_frame_image, "anchor", 9, 96, 64, 24.0);
                   }).contains("an image holds one"),
                   "an image of two latent frames is refused");
}

void check_sidecar_reader(const std::filesystem::path& dir) {
    const std::vector<_Float16> first = test::normal_f16(24, 0.0f, 1.0f, 7);
    const std::vector<_Float16> second = test::normal_f16(24, 0.0f, 1.0f, 8);
    const auto view = [](const std::vector<_Float16>& values) {
        const std::int64_t shape[] = {6, 4};
        return runtime::TensorView::dense(runtime::DType::f16, shape, 0,
                                          runtime::HostBytes(std::as_bytes(std::span(values))));
    };
    const ltx2::MediaCondition conditions[] = {{"end.png", 120, 0.1 + 0.2, view(second), 2, 3},
                                               {"start.png", 0, 1.0, view(first), 2, 3}};
    const std::filesystem::path path = dir / "stage2_conditioning.safetensors";
    write_media_conditioning(path, nullptr, 2, conditions, "guide", 121, 768, 448, 24.0);
    const ltx2::StageMediaConditioning read = ltx2::read_media_conditioning(path);
    KINOMTL_EXPECT(read.stage == 2 && !read.anchor_first_frame && read.channels == 4 &&
                       read.conditions.size() == 2 && read.conditions[0].frame == 120 &&
                       read.conditions[0].strength == 0.1 + 0.2 && read.conditions[0].height == 2 &&
                       read.conditions[0].width == 3 && read.conditions[1].frame == 0 &&
                       read.conditions[1].strength == 1.0 && read.conditions[1].height == 2 &&
                       read.conditions[1].width == 3,
                   "the stage, the mode and each condition's frame, exact strength and grid, in "
                   "the file's order");
    bool latents = read.conditions.size() == 2;
    for (std::size_t i = 0; latents && i < 2; ++i) {
        const std::vector<_Float16>& values = i == 0 ? second : first;
        latents = read.conditions[i].latent.size() == values.size();
        for (std::size_t j = 0; latents && j < values.size(); ++j) {
            latents = read.conditions[i].latent[j] == static_cast<float>(values[j]);
        }
    }
    KINOMTL_EXPECT(latents, "each encoding token-major, every value");

    // One condition by hand, its metadata changed (an empty value removes the key).
    using Metadata = std::map<std::string, std::string, std::less<>>;
    const Metadata valid = {{"schema_version", "1"},
                            {"artifact", "ltx2_media_conditioning"},
                            {"stage", "1"},
                            {"condition_count", "1"},
                            {"first_frame_mode", "anchor"},
                            {"condition_0_family", "image"},
                            {"condition_0_frame_index", "0"},
                            {"condition_0_strength", "1.0"},
                            {"condition_0_tensor", "condition_0_latent"}};
    int written = 0;
    // The file by hand, its metadata changed, with one encoding of `shape` and `dtype`.
    const auto by_hand = [&](const Metadata& changes,
                             std::vector<std::int64_t> shape = {1, 4, 1, 2, 3},
                             runtime::DType dtype = runtime::DType::f32) {
        Metadata metadata = valid;
        for (const auto& [key, value] : changes) {
            if (value.empty()) {
                metadata.erase(key);
            } else {
                metadata[key] = value;
            }
        }
        std::int64_t count = 1;
        for (const std::int64_t extent : shape) {
            count *= extent;
        }
        const std::vector<float> values(static_cast<std::size_t>(count), 0.5f);
        const std::size_t bytes =
            static_cast<std::size_t>(count) * (dtype == runtime::DType::f32 ? 4 : 2);
        const runtime::TensorData tensors[] = {
            {"condition_0_latent", dtype, shape, std::as_bytes(std::span(values)).first(bytes)}};
        const std::filesystem::path file =
            dir / ("by_hand_" + std::to_string(written++) + ".safetensors");
        runtime::write_safetensors(file, nullptr, tensors, metadata);
        return file;
    };
    const auto reading = [&](const Metadata& changes,
                             std::vector<std::int64_t> shape = {1, 4, 1, 2, 3},
                             runtime::DType dtype = runtime::DType::f32) {
        try {
            (void)ltx2::read_media_conditioning(by_hand(changes, shape, dtype));
        } catch (const Error& error) {
            return std::string(error.what());
        }
        return std::string("(read)");
    };
    const auto says = [](const std::string& message, const char* part) {
        return message.find(part) != std::string::npos;
    };
    KINOMTL_EXPECT(reading({}) == "(read)", "the file by hand reads as it is");
    KINOMTL_EXPECT(
        says(reading({{"artifact", "ltx2_stage_latents"}}),
             "not a media-conditioning sidecar of schema 1") &&
            says(reading({{"schema_version", "2"}}),
                 "not a media-conditioning sidecar of schema 1") &&
            says(reading({{"stage", "3"}}), "stage must be 1 or 2") &&
            says(reading({{"first_frame_mode", "keep"}}),
                 "first_frame_mode must be anchor or guide, not keep") &&
            says(reading({{"condition_count", "0"}}), "condition_count must be at least 1") &&
            says(reading({{"condition_0_family", "hdr_reference"}}),
                 "condition_0_family must be image or keyframe, not hdr_reference") &&
            says(reading({{"condition_0_frame_index", "middle"}}),
                 "condition_0_frame_index must be an integer, not middle") &&
            says(reading({{"condition_0_strength", "strong"}}),
                 "condition_0_strength must be a number, not strong") &&
            says(reading({{"condition_0_frame_index", ""}}), "no metadata condition_0_frame_index"),
        "another artifact or schema, a stage, mode, count, family, frame or strength out of "
        "its form, a missing key");
    const ltx2::MediaCondition scoped[] = {
        {.source = "before.png", .frame = -1, .latent = view(first), .height = 2, .width = 3},
        {.source = "last.png",
         .latent = view(second),
         .height = 2,
         .width = 3,
         .each_chunk = true,
         .last = true}};
    const auto scoped_path = dir / "scoped.safetensors";
    write_media_conditioning(scoped_path, nullptr, 1, scoped, "anchor", 121, 768, 448, 24.0);
    const auto scoped_read = ltx2::read_media_conditioning(scoped_path);
    KINOMTL_EXPECT(scoped_read.conditions.size() == 2 && scoped_read.conditions[0].frame == -1 &&
                       !scoped_read.conditions[0].each_chunk &&
                       scoped_read.conditions[1].each_chunk && scoped_read.conditions[1].last,
                   "the sidecar retains signed guide positions and explicit chunk scope and last");
    bool exact = true;
    for (const auto& [text, number] : {std::pair{"1", 1.0},
                                       {"1.0", 1.0},
                                       {"0.9", 0.9},
                                       {"1e-05", 1e-05},
                                       {"0.30000000000000004", 0.1 + 0.2}}) {
        const ltx2::StageMediaConditioning read =
            ltx2::read_media_conditioning(by_hand({{"condition_0_strength", text}}));
        exact = exact && read.conditions.size() == 1 && read.conditions[0].strength == number;
    }
    KINOMTL_EXPECT(exact, "a strength in any spelling of its double, read exactly");
    KINOMTL_EXPECT(
        says(reading({{"condition_0_strength", " 0.5"}}), "must be a number, not  0.5") &&
            says(reading({{"condition_0_strength", "+0.5"}}), "must be a number, not +0.5") &&
            says(reading({{"condition_0_strength", "0_5"}}), "must be a number, not 0_5"),
        "a strength with a space, a plus sign or an underscore, refused");
    KINOMTL_EXPECT(
        says(reading({}, {1, 4, 2, 2, 3}), "must be F32 [1, C, 1, h, w]") &&
            says(reading({}, {1, 4, 1, 2, 3}, runtime::DType::f16), "must be F32 [1, C, 1, h, w]"),
        "an encoding of two frames, or not F32");

    // Two conditions of different channel counts.
    const std::vector<float> wide(24, 0.5f), narrow(12, 0.5f);
    Metadata metadata = valid;
    metadata["condition_count"] = "2";
    metadata["condition_1_family"] = "keyframe";
    metadata["condition_1_frame_index"] = "8";
    metadata["condition_1_strength"] = "0.5";
    metadata["condition_1_tensor"] = "condition_1_latent";
    const runtime::TensorData tensors[] = {{"condition_0_latent",
                                            runtime::DType::f32,
                                            {1, 4, 1, 2, 3},
                                            std::as_bytes(std::span(wide))},
                                           {"condition_1_latent",
                                            runtime::DType::f32,
                                            {1, 2, 1, 2, 3},
                                            std::as_bytes(std::span(narrow))}};
    const std::filesystem::path mixed = dir / "mixed_channels.safetensors";
    runtime::write_safetensors(mixed, nullptr, tensors, metadata);
    std::string message = "(read)";
    try {
        (void)ltx2::read_media_conditioning(mixed);
    } catch (const Error& error) {
        message = error.what();
    }
    KINOMTL_EXPECT(says(message, "one C for every condition"), "encodings of two channel counts");
}

}  // namespace

int main() {
    return test::run("conditioning", [] {
        check_plain();
        check_layout();
        check_reference();
        check_guide_positions();
        check_slots();
        check_worked_example();
        check_refusals();
        test::TemporaryDirectory dir;
        check_sidecar(dir.path);
        check_sidecar_reader(dir.path);
    });
}
