#include "engine/models/ltx2/kernels/vae.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

#include "engine/kernels/counts.hpp"
#include "engine/models/ltx2/kernels/vae.h"
#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

using kernels::checked_product;
using kernels::groups;
using kernels::i32;
using kernels::is_activation;
using kernels::is_f16_dense;
using kernels::u32;
namespace vd = vae;
using kernels::ChannelPlacement;
using kernels::VolumeShape;
using runtime::CommandBuffer;
using runtime::DType;
using runtime::TensorView;

constexpr std::uint32_t kMaxThreadsX = 256;
constexpr std::int64_t kU32 = std::numeric_limits<std::uint32_t>::max();

constexpr Require require("LTX VAE: ");

// Of three pipelines, the one for `dtype`, F32, BF16 or F16; nullptr for any other type.
const runtime::Pipeline* for_type(DType dtype, const runtime::Pipeline& f32,
                                  const runtime::Pipeline& bf16, const runtime::Pipeline& f16) {
    switch (dtype) {
        case DType::f32:
            return &f32;
        case DType::bf16:
            return &bf16;
        case DType::f16:
            return &f16;
        default:
            return nullptr;
    }
}

}  // namespace

VaeKernels::VaeKernels(runtime::Gpu& gpu, bool convolutions) : winograd(gpu, convolutions) {
    const runtime::PipelineRequest requests[] = {
        {&latent_in_f32, "ltx_vae_latent_in_f32"},
        {&latent_in_bf16, "ltx_vae_latent_in_bf16"},
        {&latent_in_f16, "ltx_vae_latent_in_f16"},
        {&audio_latent_in_f32, "ltx_audio_latent_in_f32"},
        {&audio_latent_in_bf16, "ltx_audio_latent_in_bf16"},
        {&audio_latent_in_f16, "ltx_audio_latent_in_f16"},
        {&audio_latent_out, "ltx_audio_latent_out"},
        {&blend, "ltx_vae_blend_frames"},
        {&place_tile, "ltx_vae_place_tile"},
        {&latent_out, "ltx_vae_latent_out"},
        {&space_to_depth_mean, "ltx_vae_space_to_depth_mean"},
        {&space_to_depth_mean_f32, "ltx_vae_space_to_depth_mean_f32"},
        {&upsample_phases_bf16, "ltx_upsample_phases_bf16"},
        {&upsample_phases_f16, "ltx_upsample_phases_f16"},
        {&upsample_phases_f32, "ltx_upsample_phases_f32"},
    };
    gpu.library("ltx2_vae").build(requests);
}

namespace {

// The channel and pixel strides of a [C, F, H, W] view whose pixels run densely at one stride,
// channels first (pixel stride 1) or token-major (channel stride 1); 0, 0 for any other layout.
std::pair<std::int64_t, std::int64_t> pixel_strides(const TensorView& latent) {
    constexpr auto maximum = std::numeric_limits<std::int64_t>::max();
    std::int64_t pixels = 1;
    for (int axis = 1; axis < 4; ++axis) {
        const auto extent = latent.dim(axis);
        if (extent <= 0 || pixels > maximum / extent) {
            return {0, 0};
        }
        pixels *= extent;
    }
    const auto channels = latent.dim(0);
    if (channels <= 0 || pixels > maximum / channels) {
        return {0, 0};
    }
    const std::int64_t pixel = latent.strides[3];
    if (pixel != 1 && pixel != channels) {
        return {0, 0};
    }
    if (latent.strides[2] != latent.dim(3) * pixel ||
        latent.strides[1] != latent.dim(2) * latent.dim(3) * pixel) {
        return {0, 0};
    }
    const std::int64_t channel = latent.strides[0];
    if ((pixel == 1 && channel == pixels) || (channel == 1 && pixel == latent.dim(0))) {
        return {channel, pixel};
    }
    return {0, 0};
}

}  // namespace

bool readable_latent(const TensorView& latent) noexcept {
    return latent.rank == 4 && latent.address != 0 && pixel_strides(latent).first > 0;
}

bool readable_audio_latent(const TensorView& latent) noexcept {
    if (latent.rank != 3 || latent.address == 0) {
        return false;
    }
    const auto channels = latent.dim(0), frames = latent.dim(1), bins = latent.dim(2);
    constexpr auto maximum = std::numeric_limits<std::int64_t>::max();
    if (channels <= 0 || frames <= 0 || bins <= 0 || channels > maximum / bins ||
        frames > maximum / (channels * bins)) {
        return false;
    }
    return latent.is_dense() || (latent.strides[2] == 1 && latent.strides[0] == latent.dim(2) &&
                                 latent.strides[1] == latent.dim(0) * latent.dim(2));
}

TensorView channels_first_view(const TensorView& tokens, std::int64_t frames, std::int64_t height,
                               std::int64_t width) {
    const auto pixels = checked_product({frames, height, width}, "latent pixels");
    require(tokens.rank == 2 && tokens.is_dense() && tokens.dim(0) == pixels,
            "a token-major latent must be dense [F * H * W, C], not " + tokens.describe() +
                " for " + std::to_string(frames) + " x " + std::to_string(height) + " x " +
                std::to_string(width));
    TensorView view = tokens;
    const std::int64_t channels = tokens.dim(1);
    view.rank = 4;
    view.shape = {channels, frames, height, width, 0, 0};
    view.strides = {1,
                    checked_product({height, width, channels}, "latent frame stride"),
                    checked_product({width, channels}, "latent row stride"),
                    channels,
                    0,
                    0};
    return view;
}

TensorView audio_channels_first_view(const TensorView& tokens, std::int64_t channels,
                                     std::int64_t bins) {
    const auto features = checked_product({channels, bins}, "audio latent features");
    require(tokens.rank == 2 && tokens.is_dense() && tokens.dim(1) == features,
            "a token-major audio latent must be dense [T, " + std::to_string(features) + "], not " +
                tokens.describe());
    TensorView view = tokens;
    view.rank = 3;
    view.shape = {channels, tokens.dim(0), bins, 0, 0, 0};
    view.strides = {bins, features, 1, 0, 0, 0};
    return view;
}

void encode_latent_in(const VaeKernels& kernels, CommandBuffer& commands, const TensorView& latent,
                      std::int64_t frame_start, const TensorView& statistics,
                      const TensorView& output) {
    require(readable_latent(latent),
            "the latent must be [C, F, H, W], dense or token-major, not " + latent.describe());
    const auto [channel_stride, pixel_stride] = pixel_strides(latent);
    const runtime::Pipeline* pipeline = for_type(latent.dtype, kernels.latent_in_f32,
                                                 kernels.latent_in_bf16, kernels.latent_in_f16);
    if (pipeline == nullptr) {
        require(false, "the latent must be F32, BF16 or F16, not " + latent.describe());
    }
    const std::int64_t channels = latent.dim(0);
    const std::int64_t source_frames = latent.dim(1);
    const std::int64_t height = latent.dim(2);
    const std::int64_t width = latent.dim(3);
    const std::int64_t frames = output.rank == 4 ? output.dim(0) : 0;
    require(frame_start >= 0 && frames >= 1 && frame_start <= source_frames &&
                frames <= source_frames - frame_start,
            std::to_string(frames) + " frames from " + std::to_string(frame_start) +
                " are not in a latent of " + std::to_string(source_frames));
    require(statistics.dtype == DType::f32 && statistics.rank == 2 && statistics.is_dense() &&
                statistics.dim(0) == 2 && statistics.dim(1) == channels,
            "the statistics must be F32 [2, " + std::to_string(channels) + "], not " +
                statistics.describe());
    require(is_f16_dense(output, 4) &&
                VolumeShape::of(output) == VolumeShape{frames, height, width, channels},
            "the output must be dense F16 [F, H, W, C] for a " + latent.describe() +
                " latent, not " + output.describe());
    require(latent.address % runtime::dtype_size(latent.dtype) == 0 && statistics.address % 4 == 0,
            "latent samples and statistics need scalar alignment");
    const auto frame_rows = u32(checked_product({frames, height}, "latent frames times rows"),
                                "latent frames times rows");
    const vd::LatentInParams params{u32(channels, "latent channels"),
                                    u32(frames, "latent frames"),
                                    u32(height, "latent height"),
                                    u32(width, "latent width"),
                                    u32(source_frames, "latent frames"),
                                    u32(frame_start, "the first latent frame"),
                                    u32(channel_stride, "the latent's channel stride"),
                                    u32(pixel_stride, "the latent's pixel stride")};
    const std::uint32_t per_group =
        static_cast<std::uint32_t>(std::min<std::int64_t>(channels, 128));
    commands.barrier();
    commands.bind(vd::kLatentInSource, latent.address);
    commands.bind(vd::kLatentInStatistics, statistics.address);
    commands.bind(vd::kLatentInOutput, output.address);
    commands.bind_constant(vd::kLatentInParams, params);
    commands.dispatch(*pipeline, {groups(channels, per_group), params.width, frame_rows},
                      {per_group, 1, 1});
}

void encode_audio_latent_in(const VaeKernels& kernels, CommandBuffer& commands,
                            const TensorView& latent, const TensorView& statistics,
                            const TensorView& output) {
    require(readable_audio_latent(latent),
            "the audio latent must be [C, T, M], dense or token-major, not " + latent.describe());
    const runtime::Pipeline* pipeline =
        for_type(latent.dtype, kernels.audio_latent_in_f32, kernels.audio_latent_in_bf16,
                 kernels.audio_latent_in_f16);
    if (pipeline == nullptr) {
        require(false, "the audio latent must be F32, BF16 or F16, not " + latent.describe());
    }
    const std::int64_t channels = latent.dim(0), frames = latent.dim(1), bins = latent.dim(2);
    const auto features = checked_product({channels, bins}, "audio latent features");
    require(statistics.dtype == DType::f32 && statistics.rank == 2 && statistics.is_dense() &&
                statistics.dim(0) == 2 && statistics.dim(1) == features,
            "the audio statistics must be F32 [2, " + std::to_string(features) + "], not " +
                statistics.describe());
    require(is_f16_dense(output, 4) &&
                VolumeShape::of(output) == VolumeShape{1, frames, bins, channels},
            "the denormalized audio latent must be dense F16 [1, T, M, C] for " +
                latent.describe() + ", not " + output.describe());
    require(latent.address % runtime::dtype_size(latent.dtype) == 0 && statistics.address % 4 == 0,
            "audio latent samples and statistics need scalar alignment");
    require(latent.numel() <= kU32,
            "an audio latent of " + latent.describe() + " exceeds the kernel's 32-bit indexing");
    const vd::AudioLatentInParams params{u32(channels, "audio channels"),
                                         u32(frames, "audio frames"), u32(bins, "audio bins"),
                                         u32(latent.strides[0], "the audio channel stride"),
                                         u32(latent.strides[1], "the audio frame stride")};
    commands.barrier();
    commands.bind(vd::kAudioLatentInSource, latent.address);
    commands.bind(vd::kAudioLatentInStatistics, statistics.address);
    commands.bind(vd::kAudioLatentInOutput, output.address);
    commands.bind_constant(vd::kAudioLatentInParams, params);
    commands.dispatch(*pipeline, {groups(channels, 8), params.bins, params.frames}, {8, 1, 1});
}

void encode_audio_latent_out(const VaeKernels& kernels, CommandBuffer& commands,
                             const TensorView& means, const TensorView& statistics,
                             const TensorView& latent) {
    require(means.dtype == DType::f32 && means.rank == 4 && means.is_dense() &&
                means.address != 0 && means.address % 4 == 0 && means.dim(0) == 1 &&
                means.numel() > 0,
            "the audio means must be dense F32 [1, T, M, C], not " + means.describe());
    const std::int64_t frames = means.dim(1), bins = means.dim(2), channels = means.dim(3);
    const auto features = checked_product({channels, bins}, "audio latent features");
    require(statistics.dtype == DType::f32 && statistics.rank == 2 && statistics.is_dense() &&
                statistics.address % 4 == 0 && statistics.dim(0) == 2 &&
                statistics.dim(1) == features,
            "the audio statistics must be F32 [2, " + std::to_string(features) + "], not " +
                statistics.describe());
    require(is_f16_dense(latent, 2) && latent.dim(0) == frames && latent.dim(1) == features,
            "the audio latent must be dense F16 [" + std::to_string(frames) + ", " +
                std::to_string(features) + "], not " + latent.describe());
    require(means.numel() <= kU32,
            "audio means of " + means.describe() + " exceed the kernel's 32-bit indexing");
    const vd::AudioLatentOutParams params{u32(channels, "audio channels"),
                                          u32(frames, "audio frames"), u32(bins, "audio bins")};
    const auto per_group = static_cast<std::uint32_t>(std::min<std::int64_t>(features, 128));
    commands.barrier();
    commands.bind(vd::kAudioLatentOutInput, means.address);
    commands.bind(vd::kAudioLatentOutStatistics, statistics.address);
    commands.bind(vd::kAudioLatentOutOutput, latent.address);
    commands.bind_constant(vd::kAudioLatentOutParams, params);
    commands.dispatch(kernels.audio_latent_out, {groups(features, per_group), params.frames, 1},
                      {per_group, 1, 1});
}

void encode_latent_out(const VaeKernels& kernels, CommandBuffer& commands, const TensorView& input,
                       const TensorView& statistics, const TensorView& output) {
    require(input.dtype == DType::f16 && input.rank >= 2 && input.is_dense() &&
                input.address != 0 && input.numel() > 0 && input.dim(-1) % 4 == 0,
            "the values to normalize must be dense F16 [..., C], C a multiple of 4, not " +
                input.describe());
    const std::int64_t channels = input.dim(-1);
    require(statistics.dtype == DType::f32 && statistics.rank == 2 && statistics.is_dense() &&
                statistics.dim(0) == 2 && statistics.dim(1) == channels,
            "the statistics must be F32 [2, " + std::to_string(channels) + "], not " +
                statistics.describe());
    require(output.dtype == DType::f16 && output.is_dense() && output.same_shape(input),
            "the normalized latent must be dense F16 " + input.describe() + ", not " +
                output.describe());
    require(input.address % 8 == 0 && output.address % 8 == 0 && statistics.address % 16 == 0,
            "latent normalization requires four-element vector alignment");
    const vd::LatentOutParams params{u32(input.numel() / channels, "pixels"),
                                     u32(channels, "latent channels")};
    const std::uint32_t vectors = params.channels / 4;
    const std::uint32_t width = std::min<std::uint32_t>(vectors, kMaxThreadsX);
    const std::uint32_t rows = kMaxThreadsX / width;
    commands.barrier();
    commands.bind(vd::kLatentOutInput, input.address);
    commands.bind(vd::kLatentOutStatistics, statistics.address);
    commands.bind(vd::kLatentOutOutput, output.address);
    commands.bind_constant(vd::kLatentOutParams, params);
    commands.dispatch(kernels.latent_out, {groups(vectors, width), groups(params.pixels, rows), 1},
                      {width, rows, 1});
}

void encode_blend_frames(const VaeKernels& kernels, CommandBuffer& commands,
                         const TensorView& first, const TensorView& second,
                         const TensorView& weights, const TensorView& output) {
    require(is_f16_dense(first, 2) && is_f16_dense(second, 2) && is_f16_dense(output, 2) &&
                first.same_shape(second) && first.same_shape(output),
            "blended frames must be dense F16 [n, E] of one shape, not " + first.describe() + ", " +
                second.describe() + " and " + output.describe());
    const std::int64_t frames = first.dim(0);
    const std::int64_t elements = first.dim(1);
    require(
        weights.dtype == DType::f32 && weights.rank == 2 && weights.is_dense() &&
            weights.dim(0) == 2 && weights.dim(1) == frames,
        "blend weights must be F32 [2, " + std::to_string(frames) + "], not " + weights.describe());
    require(weights.address % 4 == 0, "blend weights need float alignment");
    const vd::BlendParams params{u32(elements, "frame elements"), u32(frames, "frames")};
    commands.barrier();
    commands.bind(vd::kBlendFirst, first.address);
    commands.bind(vd::kBlendSecond, second.address);
    commands.bind(vd::kBlendWeights, weights.address);
    commands.bind(vd::kBlendOutput, output.address);
    commands.bind_constant(vd::kBlendParams, params);
    commands.dispatch(kernels.blend, {groups(elements, kMaxThreadsX), params.frames, 1},
                      {kMaxThreadsX, 1, 1});
}

void encode_place_tile(const VaeKernels& kernels, CommandBuffer& commands, const TensorView& tile,
                       std::int64_t rows, std::int64_t columns, const TileNeighbor& above,
                       const TileNeighbor& left, const TensorView& output, std::int64_t out_row,
                       std::int64_t out_col) {
    const auto frames_of = [](const TensorView& view) {
        return is_f16_dense(view, 4) && view.dim(3) == 3;
    };
    require(frames_of(tile) && frames_of(output) && output.dim(0) == tile.dim(0),
            "a placed tile and its output must be dense F16 RGB frames [F, H, W, 3] of one frame "
            "count, not " +
                tile.describe() + " and " + output.describe());
    const std::int64_t frames = tile.dim(0), height = tile.dim(1), width = tile.dim(2);
    require(rows >= 1 && rows <= height && columns >= 1 && columns <= width,
            "a tile places rows and columns it has, not " + std::to_string(rows) + " x " +
                std::to_string(columns) + " of " + tile.describe());
    require(above.extent == 0 || (frames_of(above.frames) && above.frames.dim(0) == frames &&
                                  above.frames.dim(2) == width &&
                                  above.extent <= above.frames.dim(1) && above.extent <= height),
            "the tile above must be frames as wide as the tile, holding its blended rows, not " +
                above.frames.describe());
    require(left.extent == 0 || (frames_of(left.frames) && left.frames.dim(0) == frames &&
                                 left.frames.dim(1) == height &&
                                 left.extent <= left.frames.dim(2) && left.extent <= width),
            "the tile to the left must be frames as tall as the tile, holding its blended columns, "
            "not " +
                left.frames.describe());
    const vd::PlaceParams params{
        u32(frames, "placed frames"),
        u32(rows, "placed rows"),
        u32(columns, "placed columns"),
        u32(height, "tile rows"),
        u32(width, "tile columns"),
        u32(above.extent > 0 ? above.frames.dim(1) : 0, "rows above"),
        u32(above.extent, "rows blended"),
        u32(left.extent > 0 ? left.frames.dim(2) : 0, "columns to the left"),
        u32(left.extent, "columns blended"),
        static_cast<std::int32_t>(i32(out_row, "the tile's row")),
        static_cast<std::int32_t>(i32(out_col, "the tile's column")),
        u32(output.dim(1), "output rows"),
        u32(output.dim(2), "output columns")};
    const std::uint32_t x = std::min<std::uint32_t>(params.columns, 64);
    commands.barrier();
    commands.bind(vd::kPlaceTile, tile.address);
    commands.bind(vd::kPlaceAbove, above.extent > 0 ? above.frames.address : tile.address);
    commands.bind(vd::kPlaceLeft, left.extent > 0 ? left.frames.address : tile.address);
    commands.bind(vd::kPlaceOutput, output.address);
    commands.bind_constant(vd::kPlaceParams, params);
    commands.dispatch(kernels.place_tile, {groups(params.columns, x), params.rows, params.frames},
                      {x, 1, 1});
}

void encode_causal_upsample_phases(const VaeKernels& kernels, CommandBuffer& commands,
                                   const TensorView& weight, const TensorView& phases) {
    require(weight.rank == 4 && weight.is_dense() && weight.address != 0 &&
                (weight.dtype == DType::bf16 || weight.dtype == DType::f16 ||
                 weight.dtype == DType::f32) &&
                weight.address % runtime::dtype_size(weight.dtype) == 0 && weight.dim(0) > 0 &&
                weight.dim(1) > 0 && weight.dim(2) == 3 && weight.dim(3) == 3,
            "an upsampler's weight must be dense BF16, F16 or F32 [COUT, CIN, 3, 3] on the GPU, "
            "not " +
                weight.describe());
    const std::int64_t out = weight.dim(0);
    const std::int64_t in = weight.dim(1);
    const std::int64_t stored = checked_product({4, out}, "upsampler phase channels");
    require(phases.dtype == DType::f32 && phases.rank == 4 && phases.is_dense() &&
                phases.address != 0 && phases.address % 4 == 0 && phases.dim(0) == stored &&
                phases.dim(1) == in && phases.dim(2) == 3 && phases.dim(3) == 3,
            "an upsampler's phases must be dense F32 [" + std::to_string(stored) + ", " +
                std::to_string(in) + ", 3, 3] on the GPU, not " + phases.describe());
    const vd::PhasesParams params{u32(out, "upsampler output channels"),
                                  u32(in, "upsampler input channels")};
    // The weight's type is checked above.
    const runtime::Pipeline& pipeline =
        *for_type(weight.dtype, kernels.upsample_phases_f32, kernels.upsample_phases_bf16,
                  kernels.upsample_phases_f16);
    commands.barrier();
    commands.bind(vd::kPhasesWeight, weight.address);
    commands.bind(vd::kPhasesOutput, phases.address);
    commands.bind_constant(vd::kPhasesParams, params);
    commands.dispatch(pipeline, {groups(in, 32), u32(stored, "upsampler phase channels"), 1},
                      {32, 1, 1});
}

void encode_space_to_depth_mean(const VaeKernels& kernels, CommandBuffer& commands,
                                const TensorView& input, const ChannelPlacement& placement,
                                const TensorView& output) {
    require(placement.kind == ChannelPlacement::Kind::space_to_depth,
            "a space-to-depth mean needs a space-to-depth placement");
    require(
        is_f16_dense(input, 4) && input.dim(0) > 0,
        "the space-to-depth mean's input must be dense F16 [F, H, W, C], not " + input.describe());
    const VolumeShape shape = VolumeShape::of(input);
    // Halving time takes the first frame once more, so F + 1 frames halve.
    const std::int64_t repeated = shape.frames + (placement.stride_t > 1 ? 1 : 0);
    require(repeated % placement.stride_t == 0,
            "the space-to-depth mean's " + std::to_string(shape.frames) +
                " frames do not halve with the first taken twice");
    const std::int64_t out_frames = repeated / placement.stride_t;
    const VolumeShape placed =
        placement.output_shape({1, shape.height, shape.width, shape.channels});
    require(is_activation(output, 4) && output.dim(0) == out_frames &&
                output.dim(1) == placed.height && output.dim(2) == placed.width &&
                output.dim(3) > 0 && placed.channels % output.dim(3) == 0,
            "the space-to-depth mean's output must be dense F16 or F32 [" +
                std::to_string(out_frames) + ", " + std::to_string(placed.height) + ", " +
                std::to_string(placed.width) + ", D] with D dividing " +
                std::to_string(placed.channels) + ", not " + output.describe());
    require(checked_product({shape.height, shape.width, shape.channels},
                            "VAE input frame elements") <= kU32 &&
                checked_product({placed.height, placed.width, output.dim(3)},
                                "VAE output frame elements") <= kU32,
            "a frame of " + shape.describe() + " exceeds the kernel's 32-bit offsets");
    const vd::SpaceToDepthMeanParams params{u32(shape.channels, "channels"),
                                            u32(shape.height, "height"),
                                            u32(shape.width, "width"),
                                            static_cast<std::uint32_t>(placement.stride_t),
                                            static_cast<std::uint32_t>(placement.stride_h),
                                            static_cast<std::uint32_t>(placement.stride_w),
                                            u32(placed.channels / output.dim(3), "group"),
                                            u32(output.dim(3), "output channels"),
                                            u32(shape.frames, "frames"),
                                            u32(out_frames, "output frames")};
    const auto per_group = static_cast<std::uint32_t>(std::min<std::int64_t>(output.dim(3), 64));
    commands.barrier();
    commands.bind(vd::kSpaceToDepthMeanInput, input.address);
    commands.bind(vd::kSpaceToDepthMeanOutput, output.address);
    commands.bind_constant(vd::kSpaceToDepthMeanParams, params);
    commands.dispatch(
        output.dtype == DType::f32 ? kernels.space_to_depth_mean_f32 : kernels.space_to_depth_mean,
        {groups(output.dim(3), per_group), u32(placed.width, "width"),
         u32(checked_product({out_frames, placed.height}, "output frames times height"),
             "output frames times height")},
        {per_group, 1, 1});
}

}  // namespace kinomtl::ltx2
