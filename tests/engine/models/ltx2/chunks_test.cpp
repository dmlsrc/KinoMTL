// A chunked run's plan, streams and seams (models/ltx2/chunks.hpp, chunk_seams.hpp,
// kernels/seam.hpp). The plan: a clip that fits in a chunk is one chunk; the Lightricks
// reference's own example, 233 frames in 97-frame chunks carrying 25, is two full chunks and one of
// 89, and 289 frames in chunks of 113 carrying 25 three full ones, each window starting 25 frames
// before the earlier ends, its latent frames the clip's from start / 8; counts off 8k + 1, a carry
// under three latent frames or not under a chunk, and blends over the carry or over a chunk's own
// frames are refused. Each clip frame belongs to the chunk whose own frames hold it. Each chunk's
// audio is a whole clip's of its frames, carrying a whole clip's of its carried frames, so at 24
// and 30 fps the stitched audio is the whole clip's; where a seam's advance is not a whole number
// of audio latent frames, as 113/25 at 24 fps, 97/25 at 48 and at NTSC's 24000/1001, a warning
// names how far the later chunk's carried sound plays late, repeating, or early, skipping, at each
// seam, and the advance that keeps it on time. A chunk's stream holds its carried tokens
// fixed, mask 0, and refuses an anchor beside them; a reference image appends one frame's block
// after the images' over latent frame 0's time and the grid's space, masked 1 - strength, never
// marked. The crossfade kernel blends a run of a seam's frames in place with the reference's
// weights, as the CPU computes them in FP32; the seams join three chunks' frames, fed in runs that
// cut across the seams, into the clip's frames in order, each seam's blended frames the crossfade
// of the two chunks' and every other frame its own chunk's; and the audio joins the chunks'
// samples, each part ending before its window as a causal decode's does, on the clip's time,
// halfway through each carried region, with an equal-power crossfade before each boundary. The
// exposure kernel shifts a frame's rows by its channels' four means as the CPU does in FP32, and
// the exposure keeper moves each of a chunk's new frames, its carried frames untouched, so that
// its channels' means are its start's plus what the refine moved the carried frames' by, its
// texture as it was, reporting each frame's mean shift; a chunk with no frames of its own is
// refused.
#include "engine/models/ltx2/chunks.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "engine/models/ltx2/chunk_exposure.hpp"
#include "engine/models/ltx2/chunk_seams.hpp"
#include "engine/models/ltx2/conditioning.hpp"
#include "engine/models/ltx2/kernels/seam.hpp"
#include "engine/models/ltx2/latents.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/process.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using ltx2::ChunkAudio;
using ltx2::ChunkLayout;
using ltx2::ConditionedVideo;
using ltx2::StageCondition;
using ltx2::VideoLatentShape;
using runtime::DType;

void check_plan() {
    const std::vector<ChunkLayout> one = ltx2::plan_chunks(81, 97, 25, 25);
    KINOMTL_EXPECT((one == std::vector<ChunkLayout>{{.frames = 81}}),
                   "a clip that fits in a chunk is one chunk of the clip");
    const std::vector<ChunkLayout> three = ltx2::plan_chunks(233, 97, 25, 25);
    KINOMTL_EXPECT(
        (three ==
         std::vector<ChunkLayout>{
             {.frames = 97, .start = 0, .carried_out = 25, .blend_out = 25},
             {.frames = 97, .start = 72, .carried_in = 25, .carried_out = 25, .blend_out = 25},
             {.frames = 89, .start = 144, .carried_in = 25}}),
        "233 frames in chunks of 97 carrying 25 are two full chunks and one of 89");
    const std::vector<ChunkLayout> windows = ltx2::plan_chunks(289, 113, 25, 0);
    KINOMTL_EXPECT(windows.size() == 3 && windows[1].start == 88 && windows[2].start == 176 &&
                       windows[2].frames == 113 && windows[1].blend_out == 0,
                   "289 frames in chunks of 113 carrying 25 are three full chunks");
    KINOMTL_EXPECT(windows[1].first_latent() == 11 && windows[2].first_latent() == 22 &&
                       windows[0].carried_latents() == 0 && windows[1].carried_latents() == 4 &&
                       windows[1].latent_frames() == 15 && windows[1].owned_first() == 113 &&
                       windows[1].owned_end() == 201,
                   "a chunk's latent frames start at its window's start / 8, the first 4 carried");
    test::expect_refused([] { ltx2::plan_chunks(240, 97, 25, 25); }, "240 frames", "8k + 1");
    test::expect_refused([] { ltx2::plan_chunks(233, 96, 25, 25); }, "a chunk of 96", "8k + 1");
    test::expect_refused([] { ltx2::plan_chunks(233, 97, 9, 9); }, "a carry of 9", "at least 17");
    test::expect_refused([] { ltx2::plan_chunks(233, 97, 97, 25); }, "a carry of a whole chunk",
                         "fewer than");
    test::expect_refused([] { ltx2::plan_chunks(233, 97, 25, 33); }, "a blend over the carry",
                         "blended frames");
    test::expect_refused([] { ltx2::plan_chunks(97, 33, 17, 17); }, "a blend over a chunk's own",
                         "chunk 1 owns");
}

void check_frames() {
    const std::vector<ChunkLayout> chunks = ltx2::plan_chunks(233, 97, 25, 25);
    const auto owner = [&](std::int64_t frame) { return ltx2::chunk_of_frame(chunks, frame); };
    const auto is = [&](std::int64_t frame, std::size_t chunk, std::int64_t local) {
        const std::optional<ltx2::ChunkFrame> found = owner(frame);
        return found.has_value() && found->chunk == chunk && found->local == local &&
               ltx2::clip_chunk_index(frame, 97, 25) == chunk;
    };
    KINOMTL_EXPECT(is(0, 0, 0) && is(96, 0, 96) && is(97, 1, 25) && is(168, 1, 96) &&
                       is(169, 2, 25) && is(232, 2, 88) && !owner(233).has_value() &&
                       !owner(-1).has_value(),
                   "each clip frame belongs to the chunk whose own frames hold it");
    const std::vector<ChunkLayout> irregular = {{.frames = 33},
                                                {.frames = 49, .start = 16, .carried_in = 17}};
    const auto irregular_owner = ltx2::chunk_of_frame(irregular, 64);
    KINOMTL_EXPECT(irregular_owner && irregular_owner->chunk == 1 && irregular_owner->local == 48,
                   "an explicit layout uses its own windows of differing lengths");
    const auto max = std::numeric_limits<std::int64_t>::max();
    KINOMTL_EXPECT(ltx2::clip_chunk_index(std::numeric_limits<std::int64_t>::min(), 97, 25) == 0 &&
                       ltx2::clip_chunk_index(max, 25, 17) == static_cast<std::size_t>(max / 8 - 2),
                   "pre-clip and extreme frame indices require no chunk table");
    test::expect_refused([] { ltx2::clip_chunk_index(97, 97, 97); }, "no chunk stride",
                         "fewer than");
}

void check_audio_plan() {
    const std::vector<ChunkLayout> chunks = ltx2::plan_chunks(233, 97, 25, 25);
    const std::vector<ChunkAudio> at24 = ltx2::plan_chunk_audio(chunks, 24.0);
    KINOMTL_EXPECT((at24 == std::vector<ChunkAudio>{{0, 102, 0}, {75, 102, 27}, {150, 93, 27}}),
                   "at 24 fps each chunk's audio is 102 or 93 frames, carrying 27");
    KINOMTL_EXPECT(ltx2::stitched_audio_frames(at24) == ltx2::audio_latent_frames(233, 24.0),
                   "at 24 fps the stitched audio is the whole clip's");
    const std::vector<ChunkAudio> at30 = ltx2::plan_chunk_audio(chunks, 30.0);
    KINOMTL_EXPECT(at30[1].first == 60 && at30[1].carried_in == 21 &&
                       ltx2::stitched_audio_frames(at30) == ltx2::audio_latent_frames(233, 30.0),
                   "at 30 fps too");
    KINOMTL_EXPECT(!ltx2::chunk_audio_slip_warning(chunks, at24, {24, 1}) &&
                       !ltx2::chunk_audio_slip_warning(chunks, at30, {30, 1}),
                   "a seam's advance of 72 frames is whole at 24 and 30 fps, and nothing warns");

    // 113/25 at 24 fps: each seam's 88 frames are 91.67 audio latent frames, and the audio
    // advances 91, so 721 frames' stitched audio is 747 latent frames, not the clip's 752.
    const std::vector<ChunkLayout> story = ltx2::plan_chunks(721, 113, 25, 25);
    const std::vector<ChunkAudio> story_audio = ltx2::plan_chunk_audio(story, 24.0);
    KINOMTL_EXPECT(story.size() == 8 && story_audio[1].first == 91 &&
                       ltx2::stitched_audio_frames(story_audio) == 747 &&
                       ltx2::audio_latent_frames(721, 24.0) == 752,
                   "113/25 at 24 fps: 8 chunks whose audio stitches to 747 latent frames");
    const std::string story_warning =
        "the chunks' audio slips against their video at each of the 7 seams: each chunk's window "
        "advances 88 frames, 91.67 audio latent frames at 24 fps, and its audio 91, so where the "
        "chunks join the later chunk plays the sound it carries in 26.7 ms later than the earlier "
        "chunk did, and 26.7 ms of it plays twice; a chunk advance, its frames less the carried "
        "ones, of a multiple of 24 frames keeps the audio on the video's time at 24 fps";
    const std::optional<std::string> warned =
        ltx2::chunk_audio_slip_warning(story, story_audio, {24, 1});
    KINOMTL_EXPECT(warned == story_warning, "113/25 at 24 fps warns: " + warned.value_or("none"));
    // 97/25 at 48 fps: 72 frames are 37.5 audio latent frames, and the audio advances 37.
    const std::optional<std::string> at48 =
        ltx2::chunk_audio_slip_warning(chunks, ltx2::plan_chunk_audio(chunks, 48.0), {48, 1});
    KINOMTL_EXPECT(at48 &&
                       at48->starts_with("the chunks' audio slips against their video at each "
                                         "of the 2 seams: each chunk's window advances 72 "
                                         "frames, 37.50 audio latent frames at 48 fps, and "
                                         "its audio 37") &&
                       at48->contains("20.0 ms later") &&
                       at48->ends_with("multiple of 48 frames "
                                       "keeps the audio on the "
                                       "video's time at 48 fps"),
                   "97/25 at 48 fps warns of 20 ms at each seam: " + at48.value_or("none"));
    // At NTSC's 24000/1001, 72 frames are 75.075 audio latent frames: no practical advance is
    // whole, so no advance is offered.
    const std::optional<std::string> ntsc = ltx2::chunk_audio_slip_warning(
        chunks, ltx2::plan_chunk_audio(chunks, 24000.0 / 1001.0), {24000, 1001});
    KINOMTL_EXPECT(ntsc && ntsc->contains("at 23.976 fps, and its audio 75") &&
                       ntsc->contains("3.0 ms later") && !ntsc->contains("multiple"),
                   "97/25 at 24000/1001 fps warns of 3 ms at each seam: " + ntsc.value_or("none"));
    // 33 frames in chunks of 25 carrying 17 at 24 fps: 8 frames are 8.33 audio latent frames, and
    // the audio advances 9, so the later chunk plays its carried sound early.
    const std::vector<ChunkLayout> short_clip = ltx2::plan_chunks(33, 25, 17, 17);
    const std::optional<std::string> early = ltx2::chunk_audio_slip_warning(
        short_clip, ltx2::plan_chunk_audio(short_clip, 24.0), {24, 1});
    KINOMTL_EXPECT(early &&
                       early->starts_with("the chunks' audio slips against their video at "
                                          "the seam: each chunk's window advances 8 frames, "
                                          "8.33 audio latent frames at 24 fps, and its "
                                          "audio 9") &&
                       early->contains("26.7 ms earlier than the earlier chunk did, and 26.7 ms "
                                       "of it is skipped"),
                   "an audio advance past the video's skips: " + early.value_or("none"));
    KINOMTL_EXPECT(!ltx2::chunk_audio_slip_warning(
                       ltx2::plan_chunks(81, 97, 25, 25),
                       ltx2::plan_chunk_audio(ltx2::plan_chunks(81, 97, 25, 25), 24.0), {24, 1}),
                   "one chunk has no seam");
}

void check_streams() {
    const VideoLatentShape grid{5, 2, 2};
    const ConditionedVideo carried =
        ltx2::condition_video(grid, 24.0, {}, {}, false, std::nullopt, 3);
    bool held = carried.carried == ltx2::TokenRange{0, 12} && carried.tokens == 20;
    for (std::size_t t = 0; t < carried.mask.size(); ++t) {
        held = held && carried.mask[t] == (t < 12 ? 0.0f : 1.0f);
    }
    KINOMTL_EXPECT(held, "a chunk's carried tokens are held fixed, mask 0, the rest generated");
    test::expect_refused(
        [&] {
            const StageCondition anchor[] = {{0, 1.0, true}};
            ltx2::condition_video(grid, 24.0, anchor, {}, false, std::nullopt, 3);
        },
        "an anchor beside carried frames", "no condition replaces latent frame 0");
    test::expect_refused([&] { ltx2::condition_video(grid, 24.0, {}, {}, false, std::nullopt, 5); },
                         "carrying every latent frame", "fewer than");

    const StageCondition guide[] = {{8, 0.5, false}};
    const ConditionedVideo referenced =
        ltx2::condition_video(grid, 24.0, guide, {}, true, std::nullopt, 0, 0.75);
    const ltx2::TokenRange reference = referenced.reference_image;
    bool placed = reference == ltx2::TokenRange{24, 4} && referenced.tokens == 28 &&
                  referenced.first_rows == std::vector<std::int64_t>{20};
    const auto at = [&](int axis, std::int64_t token, int edge) {
        return referenced
            .positions[static_cast<std::size_t>((axis * referenced.tokens + token) * 2 + edge)];
    };
    for (std::int64_t t = 0; t < 4; ++t) {
        const std::int64_t token = reference.first + t;
        placed = placed && referenced.mask[static_cast<std::size_t>(token)] == 0.25f &&
                 at(0, token, 0) == 0.0f && at(0, token, 1) == 1.0f / 24.0f;
        for (int axis = 1; axis < 3; ++axis) {
            placed = placed && at(axis, token, 0) == at(axis, t, 0) &&
                     at(axis, token, 1) == at(axis, t, 1);
        }
    }
    KINOMTL_EXPECT(placed,
                   "a reference image appends one frame's block after the images', over latent "
                   "frame 0's time and the grid's space, masked 1 - strength");
    KINOMTL_EXPECT((referenced.keyframes == std::vector<ltx2::TokenRange>{{0, 4}}),
                   "a reference image is never marked, frame 0 alone when asked");
    test::expect_refused(
        [&] { ltx2::condition_video(grid, 24.0, {}, {}, false, std::nullopt, 0, 1.5); },
        "a reference image's strength of 1.5", "between 0 and 1");
}

// A dense F16 [frames, height, width, 3] buffer holding `values`.
runtime::Buffer frames_buffer(runtime::Gpu& gpu, std::span<const _Float16> values) {
    runtime::Buffer buffer =
        gpu.new_buffer(values.size() * sizeof(_Float16), runtime::Storage::shared,
                       runtime::Residency::activations, "test frames");
    buffer.bytes().copy_from(std::as_bytes(values));
    return buffer;
}

// What the crossfade kernel computes for one value, in FP32: a + w (b - a), rounded to F16.
_Float16 blended(_Float16 a, _Float16 b, std::int64_t index, std::int64_t count) {
    const float weight = static_cast<float>(index + 1) / static_cast<float>(count + 1);
    const float from = static_cast<float>(a);
    return static_cast<_Float16>(std::fma(static_cast<float>(b) - from, weight, from));
}

void check_crossfade(runtime::Gpu& gpu) {
    const ltx2::SeamKernels kernels(gpu);
    const std::int64_t shape[] = {3, 2, 4, 3};
    const std::vector<_Float16> held = test::normal_f16(72, 0.0f, 0.6f, 31);
    const std::vector<_Float16> incoming = test::normal_f16(72, 0.1f, 0.6f, 32);
    runtime::Buffer held_buffer = frames_buffer(gpu, held);
    runtime::Buffer incoming_buffer = frames_buffer(gpu, incoming);
    const runtime::TensorView held_view = runtime::view(held_buffer, DType::f16, shape);
    const runtime::TensorView incoming_view = runtime::view(incoming_buffer, DType::f16, shape);
    runtime::CommandBuffer commands = gpu.begin("crossfade test");
    ltx2::encode_crossfade(kernels, commands, held_view, incoming_view, 2, 5);
    gpu.wait(gpu.commit(commands));
    const std::vector<float> out = runtime::read_floats(held_view);
    bool exact = true;
    for (std::size_t i = 0; i < out.size(); ++i) {
        const auto frame = static_cast<std::int64_t>(i / 24);
        exact = exact && out[i] == static_cast<float>(blended(held[i], incoming[i], 2 + frame, 5));
    }
    KINOMTL_EXPECT(exact, "the crossfade blends frames 2 to 4 of a 5-frame seam as the CPU does");
    test::expect_refused(
        [&] {
            runtime::CommandBuffer more = gpu.begin("crossfade test");
            ltx2::encode_crossfade(kernels, more, held_view, incoming_view, 3, 5);
        },
        "frames past the seam's", "not frames of a blend");
}

// A shared buffer holding `values`, the given type's.
template <class T>
runtime::Buffer values_buffer(runtime::Gpu& gpu, std::span<const T> values) {
    runtime::Buffer buffer = gpu.new_buffer(values.size() * sizeof(T), runtime::Storage::shared,
                                            runtime::Residency::activations, "test values");
    buffer.bytes().copy_from(std::as_bytes(values));
    return buffer;
}

void check_keep_exposure(runtime::Gpu& gpu) {
    const ltx2::SeamKernels kernels(gpu);
    constexpr std::int64_t kTokens = 5;
    constexpr std::int64_t kChannels = 8;
    const std::vector<_Float16> latent = test::normal_f16(kTokens * kChannels, 0.2f, 0.7f, 41);
    // The four means, a row of eight each, every row 32 bytes from the last: held output, held
    // start, frame start, frame output.
    std::vector<float> means;
    for (const _Float16 value : test::normal_f16(4 * kChannels, 0.0f, 0.4f, 42)) {
        means.push_back(static_cast<float>(value));
    }
    runtime::Buffer latent_buffer = values_buffer<_Float16>(gpu, latent);
    runtime::Buffer means_buffer = values_buffer<float>(gpu, means);
    const std::int64_t rows[] = {kTokens, kChannels};
    const std::int64_t row[] = {kChannels};
    const runtime::TensorView latent_view = runtime::view(latent_buffer, DType::f16, rows);
    const auto mean_view = [&](std::int64_t k) {
        return runtime::TensorView::dense(
            DType::f32, row,
            means_buffer.gpu_address() + static_cast<std::uint64_t>(k * kChannels * 4), {});
    };
    runtime::CommandBuffer commands = gpu.begin("exposure test");
    ltx2::encode_keep_exposure(kernels, commands, latent_view, mean_view(0), mean_view(1),
                               mean_view(2), mean_view(3));
    gpu.wait(gpu.commit(commands));
    const std::vector<float> out = runtime::read_floats(latent_view);
    bool exact = true;
    for (std::size_t i = 0; i < out.size(); ++i) {
        const std::size_t c = i % kChannels;
        const float carried = means[c] - means[kChannels + c];
        const float frame = means[2 * kChannels + c] - means[3 * kChannels + c];
        const auto expected =
            static_cast<_Float16>(static_cast<float>(latent[i]) + (carried + frame));
        exact = exact && out[i] == static_cast<float>(expected);
    }
    KINOMTL_EXPECT(exact,
                   "the exposure kernel shifts each value by its channel's four means as the CPU "
                   "does in FP32");
    const std::int64_t short_row[] = {kChannels - 4};
    test::expect_refused(
        [&] {
            runtime::CommandBuffer more = gpu.begin("exposure test");
            ltx2::encode_keep_exposure(
                kernels, more, latent_view, mean_view(0), mean_view(1), mean_view(2),
                runtime::TensorView::dense(DType::f32, short_row, means_buffer.gpu_address(), {}));
        },
        "means of the wrong width", "each mean must be");
}

// Each channel's mean over rows [first, first + count) of `values`, [tokens, channels], in double.
std::vector<double> channel_means(std::span<const float> values, std::int64_t channels,
                                  std::int64_t first, std::int64_t count) {
    std::vector<double> means(static_cast<std::size_t>(channels), 0.0);
    for (std::int64_t t = first; t < first + count; ++t) {
        for (std::int64_t c = 0; c < channels; ++c) {
            means[static_cast<std::size_t>(c)] +=
                static_cast<double>(values[static_cast<std::size_t>(t * channels + c)]);
        }
    }
    for (double& mean : means) {
        mean /= static_cast<double>(count);
    }
    return means;
}

void check_exposure_keeper(runtime::Gpu& gpu) {
    ltx2::ExposureKeeper keeper(gpu, 8);
    constexpr std::int64_t kChannels = 8;
    constexpr std::int64_t kFrame = 6;  // tokens a latent frame
    constexpr std::int64_t kFrames = 4;
    constexpr std::int64_t kHeld = 2;
    constexpr std::int64_t kTokens = kFrames * kFrame;
    // A start, a refined output that moved each frame's level differently, and the previous
    // chunk's output for the two carried frames.
    const std::vector<_Float16> start = test::normal_f16(kTokens * kChannels, 0.1f, 0.5f, 51);
    std::vector<_Float16> output = test::normal_f16(kTokens * kChannels, 0.0f, 0.5f, 52);
    for (std::size_t i = 0; i < output.size(); ++i) {
        const auto frame = static_cast<std::int64_t>(i) / (kFrame * kChannels);
        output[i] = static_cast<_Float16>(static_cast<float>(output[i]) + 0.25f * frame);
    }
    const std::vector<_Float16> held = test::normal_f16(kHeld * kFrame * kChannels, 0.3f, 0.5f, 53);
    runtime::Buffer output_buffer = values_buffer<_Float16>(gpu, output);
    runtime::Buffer start_buffer = values_buffer<_Float16>(gpu, start);
    runtime::Buffer held_buffer = values_buffer<_Float16>(gpu, held);
    const std::int64_t rows[] = {kTokens, kChannels};
    const std::int64_t held_rows[] = {kHeld * kFrame, kChannels};
    const runtime::TensorView output_view = runtime::view(output_buffer, DType::f16, rows);
    const runtime::TensorView start_view = runtime::view(start_buffer, DType::f16, rows);
    const runtime::TensorView held_view = runtime::view(held_buffer, DType::f16, held_rows);
    const std::vector<double> shifts =
        keeper.keep(output_view, start_view, held_view, kFrame, kHeld);

    std::vector<float> before;
    for (const _Float16 value : output) {
        before.push_back(static_cast<float>(value));
    }
    std::vector<float> starts;
    for (const _Float16 value : start) {
        starts.push_back(static_cast<float>(value));
    }
    std::vector<float> helds;
    for (const _Float16 value : held) {
        helds.push_back(static_cast<float>(value));
    }
    const std::vector<float> after = runtime::read_floats(output_view);
    const std::vector<double> held_output = channel_means(helds, kChannels, 0, kHeld * kFrame);
    const std::vector<double> held_start = channel_means(starts, kChannels, 0, kHeld * kFrame);
    bool carried_untouched = true;
    for (std::int64_t i = 0; i < kHeld * kFrame * kChannels; ++i) {
        carried_untouched = carried_untouched && after[static_cast<std::size_t>(i)] ==
                                                     before[static_cast<std::size_t>(i)];
    }
    KINOMTL_EXPECT(carried_untouched,
                   "the keeper leaves the frames a chunk carries in as they are");
    KINOMTL_EXPECT(shifts.size() == static_cast<std::size_t>(kFrames - kHeld),
                   "the keeper reports a shift for each of the chunk's own frames");
    double worst_mean = 0.0, worst_texture = 0.0, worst_report = 0.0;
    for (std::int64_t f = kHeld; f < kFrames; ++f) {
        const std::vector<double> frame_start =
            channel_means(starts, kChannels, f * kFrame, kFrame);
        const std::vector<double> frame_before =
            channel_means(before, kChannels, f * kFrame, kFrame);
        const std::vector<double> frame_after = channel_means(after, kChannels, f * kFrame, kFrame);
        double moved = 0.0;
        for (std::int64_t c = 0; c < kChannels; ++c) {
            const auto k = static_cast<std::size_t>(c);
            const double target = frame_start[k] + (held_output[k] - held_start[k]);
            worst_mean = std::max(worst_mean, std::abs(frame_after[k] - target));
            moved += std::abs(target - frame_before[k]);
            for (std::int64_t t = f * kFrame; t < (f + 1) * kFrame; ++t) {
                const auto at = static_cast<std::size_t>(t * kChannels + c);
                worst_texture = std::max(
                    worst_texture, std::abs((static_cast<double>(after[at]) - frame_after[k]) -
                                            (static_cast<double>(before[at]) - frame_before[k])));
            }
        }
        worst_report = std::max(worst_report, std::abs(shifts[static_cast<std::size_t>(f - kHeld)] -
                                                       moved / kChannels));
    }
    // F16 values of magnitude up to about 2.5 round to within 2^-10; the means are FP32 sums.
    KINOMTL_EXPECT(worst_mean < 2e-3,
                   "each new frame's channel means become its start's plus what the refine moved "
                   "the carried frames' by");
    KINOMTL_EXPECT(worst_texture < 4e-3,
                   "the keeper moves whole frames: each value's distance from its frame's mean "
                   "stays");
    KINOMTL_EXPECT(worst_report < 1e-5, "the keeper reports each frame's mean shift over channels");
    test::expect_refused(
        [&] { (void)keeper.keep(output_view, start_view, held_view, kFrame, kFrames); },
        "a chunk with no frames of its own", "has one of its own");
}

// Frames as a decode hands them on: each chunk's frames, every value of local frame l of chunk k
// k + l / 64, which F16 holds exactly.
_Float16 frame_value(std::size_t chunk, std::int64_t local) {
    return static_cast<_Float16>(static_cast<float>(chunk) + static_cast<float>(local) / 64.0f);
}

// What the seams pass on: each frame's first value, by clip frame.
class Collected : public ltx2::FrameSink {
   public:
    void consume(const runtime::TensorView& frames, std::int64_t first_frame) override {
        const std::vector<float> values = runtime::read_floats(frames);
        const auto per_frame = values.size() / static_cast<std::size_t>(frames.dim(0));
        for (std::int64_t f = 0; f < frames.dim(0); ++f) {
            bool uniform = true;
            const float first = values[static_cast<std::size_t>(f) * per_frame];
            for (std::size_t v = 0; v < per_frame; ++v) {
                uniform = uniform && values[static_cast<std::size_t>(f) * per_frame + v] == first;
            }
            in_order = in_order && first_frame + f == next;
            uniform_frames = uniform_frames && uniform;
            by_frame[first_frame + f] = first;
            ++next;
        }
    }
    std::map<std::int64_t, float> by_frame;
    std::int64_t next = 0;
    bool in_order = true;
    bool uniform_frames = true;
};

void check_seams(runtime::Gpu& gpu) {
    // 65 frames in chunks of 33 carrying 17, 9 of them blended: windows from 0, 16 and 32.
    const std::vector<ChunkLayout> chunks = ltx2::plan_chunks(65, 33, 17, 9);
    KINOMTL_EXPECT(chunks.size() == 3 && chunks[2].start == 32, "three chunks of 33");
    Collected collected;
    ltx2::ChunkSeams seams(gpu, collected, 2, 2, 9);
    for (std::size_t k = 0; k < chunks.size(); ++k) {
        seams.begin(chunks[k]);
        // In runs of 7 frames, which cut across the dropped, blended, own and held frames.
        for (std::int64_t first = 0; first < chunks[k].frames; first += 7) {
            const std::int64_t count = std::min<std::int64_t>(7, chunks[k].frames - first);
            std::vector<_Float16> values;
            for (std::int64_t f = 0; f < count; ++f) {
                values.insert(values.end(), 12, frame_value(k, first + f));
            }
            runtime::Buffer buffer = frames_buffer(gpu, values);
            const std::int64_t shape[] = {count, 2, 2, 3};
            seams.consume(runtime::view(buffer, DType::f16, shape), first);
        }
    }
    seams.finish();
    // The frame chunk k passes on at clip frame g: its own, or a seam's blend of the earlier
    // chunk's held frame into it.
    const auto expected = [&](std::int64_t g) -> float {
        for (std::size_t k = chunks.size(); k-- > 1;) {
            const ChunkLayout& chunk = chunks[k];
            const ChunkLayout& earlier = chunks[k - 1];
            const std::int64_t blend_from = chunk.start + chunk.carried_in - earlier.blend_out;
            if (g >= blend_from && g < chunk.start + chunk.carried_in) {
                const std::int64_t i = g - blend_from;
                return static_cast<float>(blended(frame_value(k - 1, g - earlier.start),
                                                  frame_value(k, g - chunk.start), i,
                                                  earlier.blend_out));
            }
            if (g >= chunk.start + chunk.carried_in) {
                return static_cast<float>(frame_value(k, g - chunk.start));
            }
        }
        return static_cast<float>(frame_value(0, g));
    };
    bool joined = collected.next == 65 && collected.in_order && collected.uniform_frames;
    for (std::int64_t g = 0; g < 65; ++g) {
        joined = joined && collected.by_frame.at(g) == expected(g);
    }
    KINOMTL_EXPECT(joined,
                   "the seams pass on the clip's 65 frames in order, each seam's 9 blended and "
                   "every other frame its own chunk's");
}

// A decoded part of `samples` samples of 2 channels at `rate`, every sample of channel c the value
// `value` + c.
ltx2::DecodedAudio audio_part(runtime::Gpu& gpu, std::int64_t samples, int rate, float value) {
    ltx2::DecodedAudio part;
    part.channels = 2;
    part.sample_rate = rate;
    part.samples = samples;
    part.pages = runtime::allocate_pages(static_cast<std::size_t>(samples * 2) * sizeof(float));
    part.pcm = gpu.wrap_memory(runtime::HostBytes(part.pages.bytes()), part.pages.memory,
                               runtime::Residency::activations, "test PCM");
    const std::span<float> data = part.data();
    for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] = value + static_cast<float>(i % 2);
    }
    return part;
}

void check_audio_seams(runtime::Gpu& gpu) {
    // 233 frames at 24 fps in chunks of 97 carrying 25, at 2400 samples a second: 100 samples a
    // frame, each part 30 samples shorter than its window, as a causal decode's ends before it.
    const std::vector<ChunkLayout> chunks = ltx2::plan_chunks(233, 97, 25, 25);
    const int rate = 2400;
    std::vector<ltx2::DecodedAudio> parts;
    for (std::size_t k = 0; k < chunks.size(); ++k) {
        parts.push_back(audio_part(gpu, chunks[k].frames * 100 - 30, rate,
                                   1000.0f * static_cast<float>(k + 1)));
    }
    const ltx2::DecodedAudio joined = ltx2::stitch_audio(gpu, parts, chunks, FrameRate{24, 1});
    const std::span<float> data = joined.data();
    const auto sample = [&](std::int64_t t, int c) {
        return data[static_cast<std::size_t>(t * 2 + c)];
    };
    const std::int64_t fade = 96;  // 40 ms
    bool placed = joined.samples == 14400 + 89 * 100 - 30 && joined.channels == 2;
    struct Seam {
        std::int64_t boundary;  // the later chunk's first own frame's sample
        int chunk;              // the earlier chunk, from 1
    };
    // Halfway through each carried region: (72 + 12.5) and (144 + 12.5) frames.
    for (const Seam seam : {Seam{8450, 1}, Seam{15650, 2}}) {
        const std::int64_t boundary = seam.boundary;
        const int k = seam.chunk;
        const auto left = 1000.0f * static_cast<float>(k);
        const auto right = 1000.0f * static_cast<float>(k + 1);
        placed = placed && sample(boundary - fade - 1, 0) == left &&
                 sample(boundary - fade - 1, 1) == left + 1.0f && sample(boundary, 0) == right &&
                 sample(boundary, 1) == right + 1.0f;
        for (std::int64_t i = 0; i < fade; ++i) {
            const double phase = static_cast<double>(i) / static_cast<double>(fade - 1);
            const auto out = static_cast<float>(std::cos(phase * std::numbers::pi / 2));
            const auto in = static_cast<float>(std::sin(phase * std::numbers::pi / 2));
            // Within FP32 rounding of the mix, which the compiler may fuse either way.
            placed = placed &&
                     std::abs(sample(boundary - fade + i, 0) - (left * out + right * in)) <= 1e-3f;
        }
    }
    KINOMTL_EXPECT(placed,
                   "the audio joins the chunks' samples on the clip's time, crossfaded over the "
                   "40 ms before halfway through each carried region");
    parts[1] = audio_part(gpu, 2000, rate, 2000.0f);
    test::expect_refused([&] { ltx2::stitch_audio(gpu, parts, chunks, FrameRate{24, 1}); },
                         "a part shorter than its span", "does not cover");
}

}  // namespace

int main() {
    return test::run("chunks", [] {
        check_plan();
        check_frames();
        check_audio_plan();
        check_streams();
        runtime::Gpu gpu;
        check_crossfade(gpu);
        check_keep_exposure(gpu);
        check_exposure_keeper(gpu);
        check_seams(gpu);
        check_audio_seams(gpu);
    });
}
